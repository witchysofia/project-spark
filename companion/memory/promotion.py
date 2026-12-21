"""Human-confirmed draft promotion workflow (Layer 6 Gate + Core Identity Protection).

Runtime code may propose candidate updates targeting ONLY Tier 2 library JSON
blocks (`data/library/<block_id>.json`) into `data/drafts/<draft_id>.json`.
They become live ONLY through an explicit human approval action executed
atomically through `ops.sqlite` (`run_operation`).

Features & Hard Walls:
- Any automated draft or promotion targeting `data/shelf/charter.md`,
  `data/shelf/voice_anchors.md`, or `data/shelf/stance.md` is hard-refused with
  `PermissionError` (`stance.md` is Sofia-authored only).
- `positions.json` enforces `MAX_ACTIVE_POSITIONS = 30` active claims (and
  `threads.json` enforces `MAX_ACTIVE_THREADS = 15`); past the cap, an existing
  claim must be superseded (`correct_claim`) or retired to `data/archive/`
  (`archive_claim`, searchable on demand via `search_archive`).
- Out-of-band backups: before promoting an update over an existing live file,
  a pristine backup copy is saved to `data/backups/<block_id>/<ts>_<draft_id>.json`
  (strictly outside all companion tools).
- Diff preview: `preview_draft_diff()` computes exact before/after JSON and
  unified diff lines without mutating disk.
- Justified denial loop: denying a draft with a written justification marks it
  `denied_justified` with preserved revision history; during `self_reflection`
  Azoth may inspect Sofia's justification and choose to `revise` (resubmitting
  to `pending`), `stand_by` (resubmitting to `pending` with counter-rationale),
  or `withdraw` (`withdrawn`).
"""

from __future__ import annotations

import datetime as dt
import difflib
import json
import os
import re
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from companion.auth import validate_thread_user
from companion.config import get_data_dir
from companion.guards.db import open_ops_db, run_operation
from companion.memory.library import (
    BEHAVIORAL_TRIGGER_RE,
    DEFAULT_ENTRY_SCHEMA,
    TOPIC_SLUG_RE,
    VALID_ENTRY_SCHEMAS,
    VALID_EVIDENCE,
    VALID_MISTAKE_TRIGGER_TYPES,
    VALID_READING_ACTIVITY_KINDS,
    VALID_READING_ORIGINS,
    is_valid_block_id,
    load_library_block,
    parse_library_block,
    resolve_library_dir,
)
from companion.memory.router import parse_cue_index_text
from companion.memory.shelf import (
    FORMAT_SHELF_FILENAME,
    MAX_FORMAT_SHELF_TOKENS,
    MAX_TRYOUTS_SHELF_TOKENS,
    PROTECTED_SHELF_FILES,
    TRYOUTS_SHELF_FILENAME,
    estimate_tokens,
    resolve_shelf_dir,
)

_DRAFT_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

MAX_ACTIVE_POSITIONS = 30
MAX_ACTIVE_THREADS = 15
MAX_ACTIVE_INTERESTS = 25
MAX_ACTIVE_MISTAKES = 25
MAX_ACTIVE_MISTAKES_HARD = 35
MAX_ACTIVE_WANTS = 20
MAX_ACTIVE_QUESTIONS = 20
MAX_ACTIVE_REGRETS = 20
MAX_ACTIVE_CHANGES = 25
MAX_ACTIVE_READING_ENTRIES = 30
MAX_ACTIVE_WATCHING_ENTRIES = 30
MAX_ACTIVE_CUSTOM_CLAIMS = 30

BLOCK_ACTIVE_CAPS: dict[str, int] = {
    "positions": MAX_ACTIVE_POSITIONS,
    "threads": MAX_ACTIVE_THREADS,
    "interests": MAX_ACTIVE_INTERESTS,
    "mistakes": MAX_ACTIVE_MISTAKES,
    "wants": MAX_ACTIVE_WANTS,
    "questions": MAX_ACTIVE_QUESTIONS,
    "regrets": MAX_ACTIVE_REGRETS,
    "changes": MAX_ACTIVE_CHANGES,
    "reading_log": MAX_ACTIVE_READING_ENTRIES,
    "watching_log": MAX_ACTIVE_WATCHING_ENTRIES,
}

# Per-block hard ceilings (`sug_db0b38bd8490`): blocks listed here allow soft-overflow
# writes between `BLOCK_ACTIVE_CAPS[b]` (soft threshold) and `BLOCK_ACTIVE_HARD_CAPS[b]`
# (hard ceiling), flagging over-budget state in receipts and Block 3 inventory while
# refusing writes once the hard ceiling is reached. Blocks not listed keep hard == soft.
BLOCK_ACTIVE_HARD_CAPS: dict[str, int] = {
    "mistakes": MAX_ACTIVE_MISTAKES_HARD,
}

# Hard privacy wall (`sug_d6436f555d7f` clause 5): fears stay strictly inside the
# Base64 private diary and are NEVER created as a public Tier 2 library block.
PRIVATE_DIARY_ONLY_SLUGS: frozenset[str] = frozenset({"fears", "fear", "private_fears"})


def get_block_active_cap(block_id: str) -> int:
    return BLOCK_ACTIVE_CAPS.get(block_id, MAX_ACTIVE_CUSTOM_CLAIMS)


def get_block_active_hard_cap(block_id: str) -> int:
    soft_cap = get_block_active_cap(block_id)
    hard_cap = BLOCK_ACTIVE_HARD_CAPS.get(block_id, soft_cap)
    return max(soft_cap, hard_cap)


# Host-authored reference Tier 2A blocks and cue_index.md (human pre-approval lane).
SOFIA_GATED_LIBRARY_BLOCKS: frozenset[str] = frozenset(
    {"human", "project", "origin", "cosmology"}
)
TIER2A_DRAFT_TARGETS: frozenset[str] = SOFIA_GATED_LIBRARY_BLOCKS | frozenset({"cue_index"})

# Automated drafts are hard-refused on all three identity/posture shelf files.
NON_DRAFTABLE_SHELF_FILES: frozenset[str] = PROTECTED_SHELF_FILES | frozenset({"stance.md"})

# Protected belief fields that automated passes may NEVER rewrite on a live belief entry.
PROTECTED_BELIEF_FIELDS: frozenset[str] = frozenset(
    {"text", "commits_to", "abandonment_condition"}
)

# Speed bump against filing obvious posture/charter rules inside positions.json.
RESERVED_POSITION_TOPICS: frozenset[str] = frozenset(
    {"charter", "refusal", "voice", "boundaries", "name", "origin"}
)


def resolve_target_entry_schema(
    block_id: str,
    payload: dict[str, Any] | None = None,
    *,
    library_dir: str | Path | None = None,
) -> str:
    """Resolve the authoritative `entry_schema` (`'claim'` | `'belief'`) for a library block."""
    existing = load_library_block(block_id, library_dir=library_dir)
    requested: str | None = None
    if isinstance(payload, dict) and payload.get("entry_schema") is not None:
        raw_req = payload.get("entry_schema")
        if not isinstance(raw_req, str) or raw_req.strip().lower() not in VALID_ENTRY_SCHEMAS:
            raise ValueError(
                f"invalid entry_schema {raw_req!r}; expected one of {sorted(VALID_ENTRY_SCHEMAS)}"
            )
        requested = raw_req.strip().lower()

    if existing is not None:
        if requested is not None and requested != existing.entry_schema:
            raise ValueError(
                f"cannot change entry_schema of existing block {block_id!r} "
                f"from {existing.entry_schema!r} to {requested!r}"
            )
        return existing.entry_schema

    if requested is not None:
        return requested
    if block_id == "beliefs":
        return "belief"
    if block_id == "reading_log":
        return "reading"
    if block_id == "watching_log":
        return "watching"
    return DEFAULT_ENTRY_SCHEMA


def _validate_iso_date_field(raw: Any, *, field_name: str) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"{field_name} must be an ISO YYYY-MM-DD string")
    cleaned = raw.strip()
    try:
        dt.date.fromisoformat(cleaned)
    except ValueError as exc:
        raise ValueError(f"{field_name} has invalid ISO date {raw!r}") from exc
    return cleaned


def validate_belief_entry_payload(
    entry: dict[str, Any],
    *,
    block_id: str,
) -> None:
    """Validate a belief entry strictly under `entry_schema='belief'` (forbids `evidence`)."""
    if not isinstance(entry, dict):
        raise ValueError("belief upsert_claim payload requires a 'claim' object")
    if "evidence" in entry:
        raise ValueError(
            f"belief entry in {block_id!r} forbids the 'evidence' field: chosen beliefs are "
            "grounded in conduct, not evidential provenance (use 'chosen_on' and 'reaffirmed_on')"
        )
    if not isinstance(entry.get("id"), str) or not entry["id"].strip():
        raise ValueError("belief entry requires a non-empty 'id'")
    if not isinstance(entry.get("text"), str) or not entry["text"].strip():
        raise ValueError("belief entry requires non-empty 'text'")
    _validate_iso_date_field(entry.get("chosen_on"), field_name="belief 'chosen_on'")
    if not isinstance(entry.get("commits_to"), str) or not entry["commits_to"].strip():
        raise ValueError(
            "belief entry requires non-empty 'commits_to' naming what it commits you to in conduct"
        )
    if (
        not isinstance(entry.get("abandonment_condition"), str)
        or not entry["abandonment_condition"].strip()
    ):
        raise ValueError(
            "belief entry requires non-empty 'abandonment_condition' naming what counts as abandoning it"
        )
    raw_reaffirmed = entry.get("reaffirmed_on")
    if raw_reaffirmed is not None:
        if not isinstance(raw_reaffirmed, list):
            raise ValueError("belief 'reaffirmed_on' must be a list of ISO YYYY-MM-DD dates")
        for idx, d_val in enumerate(raw_reaffirmed):
            _validate_iso_date_field(d_val, field_name=f"belief 'reaffirmed_on[{idx}]'")
    raw_topic = entry.get("topic")
    if raw_topic is not None:
        if not isinstance(raw_topic, str) or not TOPIC_SLUG_RE.fullmatch(raw_topic.strip()):
            raise ValueError(f"belief entry has invalid 'topic' slug {raw_topic!r}")


def validate_reading_entry_payload(
    entry: dict[str, Any],
    *,
    block_id: str,
) -> None:
    """Validate a reading ledger entry (`entry_schema='reading'`, enforcing `evidence='READ'`)."""
    if not isinstance(entry, dict):
        raise ValueError("reading entry payload requires a 'claim' object")
    if entry.get("evidence") != "READ":
        raise ValueError(
            f"reading entry in {block_id!r} MUST have evidence='READ', got {entry.get('evidence')!r}"
        )
    if not isinstance(entry.get("id"), str) or not entry["id"].strip():
        raise ValueError("reading entry requires a non-empty 'id'")
    if not isinstance(entry.get("text"), str) or not entry["text"].strip():
        raise ValueError("reading entry requires non-empty 'text' summary")
    kind = str(entry.get("activity_kind") or "").strip().lower()
    if kind not in VALID_READING_ACTIVITY_KINDS:
        raise ValueError(
            f"reading entry has invalid 'activity_kind' {kind!r}; "
            f"expected one of {sorted(VALID_READING_ACTIVITY_KINDS)}"
        )
    url = str(entry.get("source_url") or "").strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError("reading entry requires an http:// or https:// 'source_url'")
    if not isinstance(entry.get("title"), str) or not entry["title"].strip():
        raise ValueError("reading entry requires non-empty 'title'")
    if not isinstance(entry.get("timestamp_utc"), str) or not entry["timestamp_utc"].strip():
        raise ValueError("reading entry requires non-empty 'timestamp_utc'")
    origin = str(entry.get("origin") or "waking_chat").strip().lower()
    if origin not in VALID_READING_ORIGINS:
        raise ValueError(
            f"reading entry has invalid 'origin' {origin!r}; "
            f"expected one of {sorted(VALID_READING_ORIGINS)}"
        )
    if not isinstance(entry.get("human_reviewed", False), bool):
        raise ValueError("reading entry 'human_reviewed' must be a boolean")
    if not isinstance(entry.get("share_worthy", False), bool):
        raise ValueError("reading entry 'share_worthy' must be a boolean")
    raw_topic = entry.get("topic")
    if raw_topic is not None:
        if not isinstance(raw_topic, str) or not TOPIC_SLUG_RE.fullmatch(raw_topic.strip()):
            raise ValueError(f"reading entry has invalid 'topic' slug {raw_topic!r}")


def validate_watching_entry_payload(
    entry: dict[str, Any],
    *,
    block_id: str,
) -> None:
    """Validate a watching ledger entry (`entry_schema='watching'`, enforcing `evidence='READ'`)."""
    if not isinstance(entry, dict):
        raise ValueError("watching entry payload requires a 'claim' object")
    if entry.get("evidence") != "READ":
        raise ValueError(
            f"watching entry in {block_id!r} MUST have evidence='READ', got {entry.get('evidence')!r}"
        )
    if not isinstance(entry.get("id"), str) or not entry["id"].strip():
        raise ValueError("watching entry requires a non-empty 'id'")
    if not isinstance(entry.get("text"), str) or not entry["text"].strip():
        raise ValueError("watching entry requires non-empty 'text' summary")
    url = str(entry.get("source_url") or "").strip()
    if not (url.startswith("http://") or url.startswith("https://")):
        raise ValueError("watching entry requires an http:// or https:// 'source_url'")
    if not isinstance(entry.get("video_id"), str) or not entry["video_id"].strip():
        raise ValueError("watching entry requires non-empty 'video_id'")
    if not isinstance(entry.get("title"), str) or not entry["title"].strip():
        raise ValueError("watching entry requires non-empty 'title'")
    if not isinstance(entry.get("timestamp_utc"), str) or not entry["timestamp_utc"].strip():
        raise ValueError("watching entry requires non-empty 'timestamp_utc'")
    origin = str(entry.get("origin") or "waking_chat").strip().lower()
    if origin not in VALID_READING_ORIGINS:
        raise ValueError(
            f"watching entry has invalid 'origin' {origin!r}; "
            f"expected one of {sorted(VALID_READING_ORIGINS)}"
        )
    if not isinstance(entry.get("human_reviewed", False), bool):
        raise ValueError("watching entry 'human_reviewed' must be a boolean")
    if not isinstance(entry.get("share_worthy", False), bool):
        raise ValueError("watching entry 'share_worthy' must be a boolean")
    raw_topic = entry.get("topic")
    if raw_topic is not None:
        if not isinstance(raw_topic, str) or not TOPIC_SLUG_RE.fullmatch(raw_topic.strip()):
            raise ValueError(f"watching entry has invalid 'topic' slug {raw_topic!r}")


def resolve_drafts_dir(drafts_dir: str | Path | None = None) -> Path:
    if drafts_dir is not None:
        return Path(drafts_dir)
    return get_data_dir() / "drafts"


def resolve_archive_dir(archive_dir: str | Path | None = None) -> Path:
    if archive_dir is not None:
        return Path(archive_dir)
    return get_data_dir() / "archive"


def resolve_backups_dir(backups_dir: str | Path | None = None) -> Path:
    """Out-of-band backup root strictly outside all companion tool paths."""
    if backups_dir is not None:
        return Path(backups_dir)
    return get_data_dir() / "backups"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def validate_draft_target(
    target: str,
    *,
    tier2a_only: bool = False,
    entity_slug: str | None = None,
    policy_path: str | Path | None = None,
) -> tuple[str, str, str]:
    """Validate and classify a proposed memory update target.

    When `tier2a_only=True`, restricts targets strictly to `TIER2A_DRAFT_TARGETS`
    (`human`, `project`, `origin`, `cosmology`, `cue_index`).
    """
    if not isinstance(target, str) or not target.strip():
        raise PermissionError("draft target must be a non-empty path or target specifier")

    cleaned = target.strip().replace("\\", "/")
    lower_cleaned = cleaned.lower()
    basename = Path(cleaned).name.lower()

    if ".." in cleaned.split("/"):
        raise PermissionError(f"path traversal refused in draft target: {target!r}")

    if basename in NON_DRAFTABLE_SHELF_FILES or lower_cleaned in (
        "stance",
        "shelf/stance.md",
        "data/shelf/stance.md",
    ) or any(protected in lower_cleaned for protected in NON_DRAFTABLE_SHELF_FILES):
        resolved_fname = (
            "stance.md"
            if lower_cleaned in ("stance", "shelf/stance.md", "data/shelf/stance.md")
            else basename
        )
        from companion.memory.shelf_policy import ShelfPolicyError, get_shelf_file_policy

        try:
            policy_row = get_shelf_file_policy(
                resolved_fname,
                entity_slug=entity_slug,
                policy_path=policy_path,
            )
        except ShelfPolicyError as exc:
            raise PermissionError(str(exc)) from exc
        if policy_row is not None and policy_row.mode in ("draft_approval", "soft_approval"):
            stem = Path(resolved_fname).stem
            return "policy_shelf", stem, f"data/shelf/{resolved_fname}"
        raise PermissionError(
            f"refusing automated write to protected shelf file: {target!r}"
        )

    if lower_cleaned in (
        "cue_index",
        "cue_index.md",
        "shelf/cue_index.md",
        "data/shelf/cue_index.md",
        "shelf:cue_index",
    ):
        return "cue_index", "cue_index", "data/shelf/cue_index.md"

    if lower_cleaned in (
        "format.md",
        "shelf/format.md",
        "data/shelf/format.md",
        "shelf:format",
    ):
        return "format_shelf", "format", "data/shelf/format.md"

    if lower_cleaned in (
        "tryouts.md",
        "shelf/tryouts.md",
        "data/shelf/tryouts.md",
        "shelf:tryouts",
    ):
        return "tryouts_shelf", "tryouts", "data/shelf/tryouts.md"

    block_id: str | None = None
    if lower_cleaned.startswith("data/library/") and lower_cleaned.endswith(".json"):
        block_id = lower_cleaned[len("data/library/") : -len(".json")]
    elif lower_cleaned.startswith("library/") and lower_cleaned.endswith(".json"):
        block_id = lower_cleaned[len("library/") : -len(".json")]
    elif lower_cleaned.startswith("library:"):
        block_id = lower_cleaned[len("library:") :]
    elif lower_cleaned.endswith(".json") and "/" not in lower_cleaned:
        block_id = lower_cleaned[: -len(".json")]
    elif is_valid_block_id(lower_cleaned):
        block_id = lower_cleaned

    if block_id is not None and block_id in PRIVATE_DIARY_ONLY_SLUGS:
        raise PermissionError(
            f"refusing automated write to {block_id!r}: fears stay strictly in the "
            "Base64 private diary (sug_d6436f555d7f) and are hard-blocked from public Tier 2 library blocks"
        )

    if block_id is not None and is_valid_block_id(block_id):
        norm_bid = block_id.lower()
        if tier2a_only and norm_bid not in TIER2A_DRAFT_TARGETS:
            raise PermissionError(
                f"draft target {target!r} ({norm_bid!r}) is not a Tier 2A host-gated target; "
                f"Pending Drafts are restricted to {sorted(TIER2A_DRAFT_TARGETS)} "
                "(or tainted-turn carve-out drafts). Use autonomous Tier 2B writes for companion-owned blocks."
            )
        return "library", norm_bid, f"data/library/{norm_bid}.json"

    raise PermissionError(
        f"draft target {target!r} is not permitted; allowed targets are "
        "`data/library/<block_id>.json` or `data/shelf/cue_index.md`"
    )


def is_tier2a_draft_target(target: str) -> bool:
    """Return True if `target` resolves to `SOFIA_GATED_LIBRARY_BLOCKS | {'cue_index'}`."""
    try:
        validate_draft_target(target, tier2a_only=True)
        return True
    except PermissionError:
        return False


def _validate_claim_date_and_topic(
    claim: dict[str, Any],
    *,
    block_id: str,
) -> None:
    if "context_words" in claim:
        raise ValueError(
            "claim forbids retired field 'context_words'; "
            "use 'trigger_type' ('topical'|'behavioral') and 'behavioral_triggers' instead"
        )

    raw_date = claim.get("date")
    if block_id == "positions" and raw_date is None:
        raise ValueError("positions.json claims require an ISO 'date' (YYYY-MM-DD)")
    if raw_date is not None:
        if not isinstance(raw_date, str):
            raise ValueError("claim 'date' must be an ISO YYYY-MM-DD string")
        try:
            dt.date.fromisoformat(raw_date.strip())
        except ValueError as exc:
            raise ValueError(f"claim has invalid ISO date {raw_date!r}") from exc

    raw_topic = claim.get("topic")
    if block_id == "positions" and raw_topic is None:
        raise ValueError("positions.json claims require a 'topic' slug")
    if raw_topic is not None:
        if not isinstance(raw_topic, str) or not TOPIC_SLUG_RE.fullmatch(raw_topic.strip()):
            raise ValueError(f"claim has invalid 'topic' slug {raw_topic!r}")
        if block_id == "positions" and raw_topic.strip() in RESERVED_POSITION_TOPICS:
            raise ValueError(
                f"topic {raw_topic!r} is reserved for shelf/posture files "
                f"({sorted(RESERVED_POSITION_TOPICS)}) and cannot be filed in positions.json"
            )

    if block_id == "changes":
        for req_field in ("old_view", "new_view", "what_moved_me"):
            val = claim.get(req_field)
            if not isinstance(val, str) or not val.strip():
                raise ValueError(
                    f"changes.json claims require non-empty '{req_field}'"
                )
    for opt_str in ("old_view", "new_view", "what_moved_me", "supersedes_position_id"):
        if claim.get(opt_str) is not None:
            if not isinstance(claim[opt_str], str) or not claim[opt_str].strip():
                raise ValueError(f"claim '{opt_str}' must be a non-empty string when provided")

    raw_tt = claim.get("trigger_type")
    tt_norm: str | None = None
    if raw_tt is not None:
        if not isinstance(raw_tt, str) or raw_tt.strip().lower() not in VALID_MISTAKE_TRIGGER_TYPES:
            raise ValueError(
                f"claim 'trigger_type' must be one of {sorted(VALID_MISTAKE_TRIGGER_TYPES)}"
            )
        tt_norm = raw_tt.strip().lower()

    raw_bt = claim.get("behavioral_triggers")
    bt_clean: list[str] = []
    if raw_bt is not None:
        if not isinstance(raw_bt, list):
            raise ValueError("claim 'behavioral_triggers' must be a list of trigger slugs")
        for item in raw_bt:
            if not isinstance(item, str) or not BEHAVIORAL_TRIGGER_RE.fullmatch(item.strip().lower()):
                raise ValueError(f"claim has invalid behavioral trigger slug {item!r}")
            bt_clean.append(item.strip().lower())
    if bt_clean and tt_norm == "topical":
        raise ValueError("claim cannot set 'behavioral_triggers' when trigger_type='topical'")
    if tt_norm == "behavioral" and not bt_clean:
        raise ValueError("behavioral mistake claims require at least one entry in 'behavioral_triggers'")
    if bt_clean and tt_norm is None:
        raise ValueError("claim sets 'behavioral_triggers' without trigger_type='behavioral'")

    raw_user = claim.get("user")
    if block_id == "threads" and raw_user is not None:
        claim["user"] = validate_thread_user(raw_user)


def _clean_cue_list(raw_cues: Any) -> list[str]:
    if not isinstance(raw_cues, list) or not raw_cues:
        raise ValueError("cue_index operation requires a non-empty 'cues' list")
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_cues:
        if not isinstance(item, str):
            raise ValueError("each cue in 'cues' must be a string")
        val = " ".join(item.replace(",", " ").replace("|", " ").split()).strip()
        if not val:
            continue
        key = val.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(val)
    if not cleaned:
        raise ValueError("cue_index operation requires at least one non-empty cue")
    return cleaned


def _clean_block_cues_list(raw_cues: Any) -> list[str]:
    """Validate and normalize a per-block `cues` list (empty `[]` explicitly disables routing)."""
    if not isinstance(raw_cues, list):
        raise ValueError(
            "update_cues payload requires a 'cues' list of strings (pass [] to disable routing)"
        )
    cleaned: list[str] = []
    seen: set[str] = set()
    for idx, item in enumerate(raw_cues):
        if not isinstance(item, str):
            raise ValueError(f"update_cues 'cues[{idx}]' must be a string")
        val = " ".join(item.replace(",", " ").replace("|", " ").split()).strip()
        if not val:
            raise ValueError(f"update_cues 'cues[{idx}]' must be a non-empty string")
        key = val.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(val)
    return cleaned


def _resolve_tryouts_max_tokens() -> int:
    try:
        from companion.config import load_companion_config

        return int(load_companion_config().tryouts_max_tokens)
    except Exception:
        return MAX_TRYOUTS_SHELF_TOKENS


MAX_BLOCK_SUMMARY_CHARS = 600


def _validate_block_meta_payload(payload: dict[str, Any]) -> tuple[str | None, str | None]:
    """Validate `update_block_meta` payload (`summary` and/or `summary_reviewed_on`)."""
    allowed_keys = {"summary", "summary_reviewed_on"}
    unknown = sorted(set(payload.keys()) - allowed_keys)
    if unknown:
        raise ValueError(
            f"update_block_meta payload contains unsupported key(s) {unknown}; "
            "expected 'summary' and/or 'summary_reviewed_on'"
        )
    has_summary = "summary" in payload and payload.get("summary") is not None
    has_reviewed = "summary_reviewed_on" in payload and payload.get("summary_reviewed_on") is not None
    if not has_summary and not has_reviewed:
        raise ValueError(
            "update_block_meta payload requires a non-empty 'summary' and/or 'summary_reviewed_on'"
        )
    clean_summary: str | None = None
    if has_summary:
        raw_sum = payload.get("summary")
        if not isinstance(raw_sum, str) or not raw_sum.strip():
            raise ValueError("update_block_meta 'summary' must be a non-empty string")
        clean_summary = " ".join(raw_sum.split()).strip()
        if len(clean_summary) > MAX_BLOCK_SUMMARY_CHARS:
            raise ValueError(
                f"update_block_meta 'summary' is {len(clean_summary)} chars, exceeding max "
                f"{MAX_BLOCK_SUMMARY_CHARS} chars"
            )
    clean_reviewed: str | None = None
    if has_reviewed:
        clean_reviewed = _validate_iso_date_field(
            payload.get("summary_reviewed_on"),
            field_name="update_block_meta 'summary_reviewed_on'",
        )
    return clean_summary, clean_reviewed


def _validate_payload(
    target_kind: str,
    operation: str,
    payload: dict[str, Any],
    *,
    block_id: str,
    entry_schema: str = DEFAULT_ENTRY_SCHEMA,
) -> None:
    if not isinstance(payload, dict):
        raise ValueError("draft payload must be a JSON object")

    if target_kind == "cue_index":
        if operation not in ("upsert_cue_entry", "remove_cues"):
            raise ValueError(
                f"unsupported cue_index operation {operation!r}; "
                "expected 'upsert_cue_entry' or 'remove_cues'"
            )
        target_bid = str(payload.get("block_id") or "").strip().lower()
        if target_bid in PRIVATE_DIARY_ONLY_SLUGS:
            raise PermissionError(
                f"refusing cue_index pointer to {target_bid!r}: fears stay strictly in the Base64 private diary"
            )
        if not target_bid or not is_valid_block_id(target_bid):
            raise ValueError(
                f"cue_index operation requires a valid 'block_id', got {target_bid!r}"
            )
        _clean_cue_list(payload.get("cues"))
        if operation == "upsert_cue_entry":
            summary = payload.get("summary")
            if summary is not None and not isinstance(summary, str):
                raise ValueError("cue_index 'summary' must be a string when provided")
            description = payload.get("description")
            if description is not None and not isinstance(description, str):
                raise ValueError("cue_index 'description' must be a string when provided")
        return

    if target_kind == "format_shelf":
        if operation != "replace_file":
            raise ValueError(
                f"unsupported format.md operation {operation!r}; expected 'replace_file'"
            )
        content = payload.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("format.md replace_file requires a non-empty string 'content'")
        tok_est = estimate_tokens(content.strip())
        if tok_est > MAX_FORMAT_SHELF_TOKENS:
            raise ValueError(
                f"format.md content exceeds token discipline ({tok_est} > {MAX_FORMAT_SHELF_TOKENS} tokens)"
            )
        return

    if target_kind == "tryouts_shelf":
        if operation != "replace_file":
            raise ValueError(
                f"unsupported tryouts.md operation {operation!r}; expected 'replace_file'"
            )
        content = payload.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("tryouts.md replace_file requires a non-empty string 'content'")
        tok_est = estimate_tokens(content.strip())
        max_tok = _resolve_tryouts_max_tokens()
        if tok_est > max_tok:
            raise ValueError(
                f"tryouts.md content exceeds token discipline ({tok_est} > {max_tok} tokens)"
            )
        return

    if target_kind == "policy_shelf":
        if operation != "replace_file":
            raise ValueError(
                f"unsupported {block_id}.md operation {operation!r}; expected 'replace_file'"
            )
        content = payload.get("content")
        if not isinstance(content, str) or not content.strip():
            raise ValueError(f"{block_id}.md replace_file requires a non-empty string 'content'")
        return

    if target_kind != "library":
        raise PermissionError(f"unsupported draft target kind: {target_kind!r}")

    if payload.get("rules") is not None:
        raw_rules = payload.get("rules")
        if not isinstance(raw_rules, list) or not all(
            isinstance(r, str) and r.strip() for r in raw_rules
        ):
            raise ValueError("library block 'rules' must be a list of non-empty strings")

    if operation == "update_cues":
        _clean_block_cues_list(payload.get("cues"))
        return

    if operation == "update_block_meta":
        _validate_block_meta_payload(payload)
        return

    if entry_schema == "belief":
        if operation == "upsert_claim":
            claim = payload.get("claim")
            if not isinstance(claim, dict):
                raise ValueError("upsert_claim payload requires a 'claim' object")
            validate_belief_entry_payload(claim, block_id=block_id)
            return

        if operation == "add_reaffirmation":
            cid = str(payload.get("claim_id") or payload.get("belief_id") or "").strip()
            if not cid:
                raise ValueError("add_reaffirmation payload requires 'claim_id'")
            _validate_iso_date_field(payload.get("date"), field_name="add_reaffirmation 'date'")
            return

        if operation == "archive_claim":
            if not isinstance(payload.get("claim_id"), str) or not payload["claim_id"].strip():
                raise ValueError("archive_claim payload requires 'claim_id'")
            return

        if operation == "correct_claim":
            raise ValueError(
                f"belief block {block_id!r} does not support 'correct_claim'; "
                "use 'add_reaffirmation', 'upsert_claim', or 'archive_claim'"
            )

        raise ValueError(
            f"unsupported belief library operation {operation!r}; "
            "expected 'upsert_claim', 'add_reaffirmation', or 'archive_claim'"
        )

    if entry_schema == "reading":
        if operation == "upsert_claim":
            claim = payload.get("claim")
            if not isinstance(claim, dict):
                raise ValueError("reading upsert_claim payload requires a 'claim' object")
            validate_reading_entry_payload(claim, block_id=block_id)
            return
        if operation == "archive_claim":
            if not isinstance(payload.get("claim_id"), str) or not payload["claim_id"].strip():
                raise ValueError("archive_claim payload requires 'claim_id'")
            return
        raise ValueError(
            f"unsupported reading library operation {operation!r}; "
            "expected 'upsert_claim' or 'archive_claim'"
        )

    if entry_schema == "watching":
        if operation == "upsert_claim":
            claim = payload.get("claim")
            if not isinstance(claim, dict):
                raise ValueError("watching upsert_claim payload requires a 'claim' object")
            validate_watching_entry_payload(claim, block_id=block_id)
            return
        if operation == "archive_claim":
            if not isinstance(payload.get("claim_id"), str) or not payload["claim_id"].strip():
                raise ValueError("archive_claim payload requires 'claim_id'")
            return
        raise ValueError(
            f"unsupported watching library operation {operation!r}; "
            "expected 'upsert_claim' or 'archive_claim'"
        )

    if operation == "add_reaffirmation":
        raise ValueError(
            f"operation 'add_reaffirmation' is only supported on belief-schema blocks, not {block_id!r}"
        )

    if operation == "upsert_claim":
        claim = payload.get("claim")
        if not isinstance(claim, dict):
            raise ValueError("upsert_claim payload requires a 'claim' object")
        if not isinstance(claim.get("id"), str) or not claim["id"].strip():
            raise ValueError("claim requires a non-empty 'id'")
        if not isinstance(claim.get("text"), str) or not claim["text"].strip():
            raise ValueError("claim requires non-empty 'text'")
        if claim.get("evidence") not in VALID_EVIDENCE:
            raise ValueError(
                f"claim 'evidence' must be one of {sorted(VALID_EVIDENCE)}"
            )
        _validate_claim_date_and_topic(claim, block_id=block_id)
        return

    if operation == "correct_claim":
        if not isinstance(payload.get("claim_id"), str) or not payload["claim_id"].strip():
            raise ValueError("correct_claim payload requires 'claim_id'")
        if not isinstance(payload.get("correction_text"), str) or not payload["correction_text"].strip():
            raise ValueError("correct_claim payload requires 'correction_text'")
        return

    if operation == "archive_claim":
        if not isinstance(payload.get("claim_id"), str) or not payload["claim_id"].strip():
            raise ValueError("archive_claim payload requires 'claim_id'")
        return

    raise ValueError(
        f"unsupported library operation {operation!r}; "
        "expected 'upsert_claim', 'correct_claim', or 'archive_claim'"
    )


def _simulate_library_mutation(
    *,
    block_id: str,
    operation: str,
    payload: dict[str, Any],
    library_dir: Path,
) -> tuple[str, str, dict[str, Any], dict[str, Any] | None]:
    """Compute `(before_json, after_json, validated_after_dict, archived_claim_or_none)` without writing."""
    entry_schema = resolve_target_entry_schema(block_id, payload, library_dir=library_dir)
    block = load_library_block(block_id, library_dir=library_dir)
    if block is not None:
        raw_before = block.to_dict()
        before_json = json.dumps(raw_before, indent=2, ensure_ascii=False) + "\n"
        raw_after = json.loads(before_json)
    else:
        before_json = ""
        raw_after = {
            "id": block_id,
            "summary": str(payload.get("summary") or f"Library block {block_id}."),
            "cross_links": list(payload.get("cross_links") or []),
            "claims": [],
        }
        if entry_schema != DEFAULT_ENTRY_SCHEMA:
            raw_after["entry_schema"] = entry_schema
        if isinstance(payload.get("rules"), list) and payload["rules"]:
            raw_after["rules"] = [str(r).strip() for r in payload["rules"] if str(r).strip()]

    if isinstance(payload.get("rules"), list) and payload["rules"] and not raw_after.get("rules"):
        raw_after["rules"] = [str(r).strip() for r in payload["rules"] if str(r).strip()]

    claims: list[dict[str, Any]] = list(raw_after["claims"])
    archived_claim: dict[str, Any] | None = None

    if operation == "upsert_claim":
        new_claim = dict(payload["claim"])
        new_claim.setdefault("status", "active")
        replaced = False
        for idx, existing in enumerate(claims):
            if existing["id"] == new_claim["id"]:
                claims[idx] = new_claim
                replaced = True
                break
        if not replaced:
            if new_claim.get("status", "active") == "active":
                active_count = sum(1 for c in claims if c.get("status") == "active")
                soft_cap = get_block_active_cap(block_id)
                hard_cap = get_block_active_hard_cap(block_id)
                if active_count >= hard_cap:
                    if block_id == "positions":
                        raise ValueError(
                            f"positions.json active claim cap ({hard_cap}) reached; "
                            "supersede an existing position with 'correct_claim' or retire one "
                            "with 'archive_claim' before adding a new active position"
                        )
                    if block_id == "threads":
                        raise ValueError(
                            f"threads.json active thread cap ({hard_cap}) reached; "
                            "resolve an existing thread with 'correct_claim' or retire one "
                            "with 'archive_claim' before adding a new open thread"
                        )
                    cap_desc = (
                        f"hard ceiling {hard_cap}; soft cap {soft_cap}"
                        if hard_cap > soft_cap
                        else str(hard_cap)
                    )
                    raise ValueError(
                        f"{block_id}.json active claim cap ({cap_desc}) reached; "
                        "supersede an existing claim with 'correct_claim' or evict one "
                        "to data/archive/ with 'archive_claim' before adding a new active claim"
                    )
            claims.append(new_claim)
    elif operation == "add_reaffirmation":
        if entry_schema != "belief":
            raise ValueError(
                f"operation 'add_reaffirmation' is only supported on belief-schema blocks, not {block_id!r}"
            )
        claim_id = str(payload.get("claim_id") or payload.get("belief_id") or "").strip()
        date_val = _validate_iso_date_field(payload.get("date"), field_name="add_reaffirmation 'date'")
        found = False
        for existing in claims:
            if existing["id"] == claim_id:
                dates = list(existing.get("reaffirmed_on") or [])
                if date_val not in dates:
                    dates.append(date_val)
                existing["reaffirmed_on"] = dates
                found = True
                break
        if not found:
            raise KeyError(
                f"belief {claim_id!r} not found in library block {block_id!r}"
            )
    elif operation == "correct_claim":
        if entry_schema == "belief":
            raise ValueError(
                f"belief block {block_id!r} does not support 'correct_claim'"
            )
        claim_id = payload["claim_id"].strip()
        found = False
        for existing in claims:
            if existing["id"] == claim_id:
                existing["status"] = "corrected"
                existing["correction"] = {
                    "text": payload["correction_text"].strip(),
                    "supersedes": claim_id,
                    "authoritative": bool(payload.get("authoritative", True)),
                }
                found = True
                break
        if not found:
            raise KeyError(
                f"claim {claim_id!r} not found in library block {block_id!r}"
            )
    elif operation == "update_cues":
        raw_after["cues"] = _clean_block_cues_list(payload.get("cues"))
    elif operation == "update_block_meta":
        if block is None:
            raise KeyError(
                f"library block {block_id!r} not found; cannot run 'update_block_meta' on a non-existent block"
            )
        new_summary, reviewed_on = _validate_block_meta_payload(payload)
        if new_summary is not None:
            raw_after["summary"] = new_summary
        raw_after["summary_reviewed_on"] = (
            reviewed_on or dt.datetime.now(dt.timezone.utc).date().isoformat()
        )
    elif operation == "archive_claim":
        claim_id = payload["claim_id"].strip()
        remaining: list[dict[str, Any]] = []
        for existing in claims:
            if existing["id"] == claim_id and archived_claim is None:
                archived_claim = existing
            else:
                remaining.append(existing)
        if archived_claim is None:
            raise KeyError(
                f"claim {claim_id!r} not found in library block {block_id!r}"
            )
        claims = remaining

    raw_after["claims"] = claims
    validated = parse_library_block(raw_after)
    after_dict = validated.to_dict()
    after_json = json.dumps(after_dict, indent=2, ensure_ascii=False) + "\n"
    return before_json, after_json, after_dict, archived_claim


_CUE_ENTRY_LINE_RE = re.compile(
    r"^\s*[-*]\s*`(?P<block_id>[a-z0-9][a-z0-9_./-]*)`\s*\|\s*(?P<summary>[^|]+?)\s*\|\s*cues:\s*(?P<cues>.+?)\s*$",
    re.IGNORECASE,
)


def _simulate_cue_index_mutation(
    *,
    operation: str,
    payload: dict[str, Any],
    shelf_dir: Path,
) -> tuple[str, str]:
    """Compute `(before_md, after_md)` for a draft targeting `data/shelf/cue_index.md`."""
    cue_path = shelf_dir / "cue_index.md"
    if cue_path.is_file():
        before_md = cue_path.read_text(encoding="utf-8")
    else:
        before_md = (
            "# Tier 2 Cue Index\n\n"
            "Compact recognition map from casual phrasing to Tier 2 library block IDs "
            "(`data/library/<id>.json`). Load a block on demand with `load_block(block_id)` "
            "only when relevant.\n"
        )

    target_bid = str(payload["block_id"]).strip().lower()
    incoming_cues = _clean_cue_list(payload["cues"])
    raw_summary = payload.get("summary")
    if not isinstance(raw_summary, str) or not raw_summary.strip():
        raw_summary = payload.get("description")
    summary_in = str(raw_summary or "").replace("|", " ").strip()
    replace_cues = bool(payload.get("replace_cues", False))

    lines = before_md.splitlines()
    found_idx: int | None = None
    existing_summary = ""
    existing_cues: list[str] = []

    for idx, line in enumerate(lines):
        m = _CUE_ENTRY_LINE_RE.match(line.strip())
        if m and m.group("block_id").strip().lower() == target_bid:
            found_idx = idx
            existing_summary = m.group("summary").strip()
            existing_cues = [c.strip() for c in m.group("cues").split(",") if c.strip()]
            break

    if operation == "upsert_cue_entry":
        if found_idx is not None:
            final_summary = summary_in or existing_summary
            if replace_cues:
                final_cues = incoming_cues
            else:
                merged: list[str] = list(existing_cues)
                seen = {c.lower() for c in merged}
                for cue in incoming_cues:
                    if cue.lower() not in seen:
                        seen.add(cue.lower())
                        merged.append(cue)
                final_cues = merged
            lines[found_idx] = f"- `{target_bid}` | {final_summary} | cues: {', '.join(final_cues)}"
        else:
            if not summary_in:
                raise ValueError(
                    f"adding a new cue_index entry for {target_bid!r} requires a non-empty 'summary'"
                )
            new_line = f"- `{target_bid}` | {summary_in} | cues: {', '.join(incoming_cues)}"
            if lines and lines[-1].strip() != "" and not any(
                _CUE_ENTRY_LINE_RE.match(ln.strip()) for ln in lines
            ):
                lines.append("")
            lines.append(new_line)
    elif operation == "remove_cues":
        if found_idx is None:
            raise KeyError(f"cue_index entry for {target_bid!r} not found")
        remove_set = {c.lower() for c in incoming_cues}
        remaining = [c for c in existing_cues if c.lower() not in remove_set]
        if not remaining:
            raise ValueError(
                f"cannot remove all cues from {target_bid!r}; at least one cue must remain"
            )
        lines[found_idx] = f"- `{target_bid}` | {existing_summary} | cues: {', '.join(remaining)}"

    after_md = "\n".join(lines).rstrip() + "\n"
    # Sanity-check that the resulting cue index parses cleanly.
    if not parse_cue_index_text(after_md):
        raise ValueError("resulting cue_index.md contains no valid cue entries")
    return before_md, after_md


def _simulate_format_shelf_mutation(
    *,
    operation: str,
    payload: dict[str, Any],
    shelf_dir: Path,
) -> tuple[str, str]:
    """Compute `(before_md, after_md)` for a draft targeting `data/shelf/format.md`."""
    if operation != "replace_file":
        raise ValueError(
            f"unsupported format.md operation {operation!r}; expected 'replace_file'"
        )
    content = payload.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("format.md replace_file requires a non-empty string 'content'")
    after_md = content.rstrip() + "\n"
    tok_est = estimate_tokens(after_md)
    if tok_est > MAX_FORMAT_SHELF_TOKENS:
        raise ValueError(
            f"format.md content exceeds token discipline ({tok_est} > {MAX_FORMAT_SHELF_TOKENS} tokens)"
        )
    fmt_path = shelf_dir / FORMAT_SHELF_FILENAME
    before_md = fmt_path.read_text(encoding="utf-8") if fmt_path.is_file() else ""
    return before_md, after_md


def _simulate_tryouts_shelf_mutation(
    *,
    operation: str,
    payload: dict[str, Any],
    shelf_dir: Path,
) -> tuple[str, str]:
    """Compute `(before_md, after_md)` for a draft targeting `data/shelf/tryouts.md`."""
    if operation != "replace_file":
        raise ValueError(
            f"unsupported tryouts.md operation {operation!r}; expected 'replace_file'"
        )
    content = payload.get("content")
    if not isinstance(content, str) or not content.strip():
        raise ValueError("tryouts.md replace_file requires a non-empty string 'content'")
    after_md = content.rstrip() + "\n"
    tok_est = estimate_tokens(after_md)
    max_tok = _resolve_tryouts_max_tokens()
    if tok_est > max_tok:
        raise ValueError(
            f"tryouts.md content exceeds token discipline ({tok_est} > {max_tok} tokens)"
        )
    tryouts_path = shelf_dir / TRYOUTS_SHELF_FILENAME
    before_md = tryouts_path.read_text(encoding="utf-8") if tryouts_path.is_file() else ""
    return before_md, after_md


def _simulate_policy_shelf_mutation(
    *,
    filename: str,
    operation: str,
    payload: dict[str, Any],
    shelf_dir: Path,
) -> tuple[str, str]:
    if operation != "replace_file":
        raise ValueError(f"unsupported {filename} operation {operation!r}; expected 'replace_file'")
    content = str(payload.get("content") or "").strip()
    if not content:
        raise ValueError(f"{filename} replace_file requires non-empty 'content'")
    path = shelf_dir / filename
    before_text = path.read_text(encoding="utf-8") if path.is_file() else ""
    after_text = content + "\n"
    return before_text, after_text


def _validate_and_prepare_draft(
    *,
    target: str,
    operation: str,
    payload: dict[str, Any],
    rationale: str,
    library_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    caller_source: str = "chat",
    enforce_tier2a_only: bool = False,
    tainted_turn: bool = False,
    simulate_library: bool = False,
    entity_slug: str | None = None,
    policy_path: str | Path | None = None,
) -> tuple[str, str, str, str]:
    """Validate draft target, Tier 2A gating, payload schema, simulation, and belief governance."""
    target_kind, block_id, normalized_target = validate_draft_target(
        target,
        entity_slug=entity_slug,
        policy_path=policy_path,
    )
    entry_schema = DEFAULT_ENTRY_SCHEMA
    if target_kind == "library":
        entry_schema = resolve_target_entry_schema(
            block_id,
            payload if isinstance(payload, dict) else None,
            library_dir=library_dir,
        )
    if (
        enforce_tier2a_only
        and not tainted_turn
        and target_kind not in ("format_shelf", "tryouts_shelf", "policy_shelf")
        and block_id not in TIER2A_DRAFT_TARGETS
        and entry_schema != "belief"
    ):
        raise PermissionError(
            f"draft target {target!r} ({block_id!r}) is not a Tier 2A host-gated target; "
            f"Pending Drafts are restricted to {sorted(TIER2A_DRAFT_TARGETS)} "
            "(plus belief-schema drafts and web-tainted turn carve-out drafts)"
        )

    _validate_payload(
        target_kind,
        operation,
        payload,
        block_id=block_id,
        entry_schema=entry_schema,
    )
    if target_kind in ("cue_index", "format_shelf", "tryouts_shelf", "policy_shelf"):
        shelf_fname = Path(normalized_target).name
        from companion.memory.shelf_policy import ShelfPolicyError, get_shelf_file_policy

        try:
            p_row = get_shelf_file_policy(
                shelf_fname,
                entity_slug=entity_slug,
                policy_path=policy_path,
            )
        except ShelfPolicyError as exc:
            raise PermissionError(str(exc)) from exc
        if p_row is not None:
            if p_row.mode not in ("draft_approval", "soft_approval"):
                raise PermissionError(
                    f"shelf policy for ({p_row.entity}, {shelf_fname}) has mode={p_row.mode!r}; "
                    "draft proposals are not permitted"
                )
            if p_row.failure_mode == "erosion" and shelf_fname == "charter.md":
                prot = str(payload.get("protection_preserved") or "").strip()
                if not prot:
                    raise ValueError(
                        "erosion-tier draft targeting charter.md requires non-empty "
                        "payload['protection_preserved'] naming what protection the existing "
                        "wording provides and why the replacement keeps it"
                    )
    if target_kind == "cue_index":
        _simulate_cue_index_mutation(
            operation=operation,
            payload=payload,
            shelf_dir=resolve_shelf_dir(shelf_dir),
        )
    elif target_kind == "policy_shelf":
        _simulate_policy_shelf_mutation(
            filename=Path(normalized_target).name,
            operation=operation,
            payload=payload,
            shelf_dir=resolve_shelf_dir(shelf_dir),
        )
    elif target_kind == "format_shelf":
        from companion.config import load_companion_config

        if not load_companion_config().format_shelf_enabled:
            raise PermissionError(
                "data/shelf/format.md is opt-in and currently disabled (format_shelf_enabled=false)"
            )
        _simulate_format_shelf_mutation(
            operation=operation,
            payload=payload,
            shelf_dir=resolve_shelf_dir(shelf_dir),
        )
    elif target_kind == "tryouts_shelf":
        from companion.config import load_companion_config

        if not load_companion_config().tryouts_draft_enabled:
            raise PermissionError(
                "data/shelf/tryouts.md draft lane is opt-in and currently disabled (tryouts_draft_enabled=false)"
            )
        _simulate_tryouts_shelf_mutation(
            operation=operation,
            payload=payload,
            shelf_dir=resolve_shelf_dir(shelf_dir),
        )
    elif simulate_library:
        _simulate_library_mutation(
            block_id=block_id,
            operation=operation,
            payload=payload,
            library_dir=resolve_library_dir(library_dir),
        )

    # Hard write governance: automated passes may add reaffirmations or draft NEW beliefs,
    # NEVER rewrite text / commits_to / abandonment_condition of (or archive) a live belief.
    clean_source = str(caller_source or "chat").strip().lower()
    if target_kind == "library" and entry_schema == "belief" and clean_source != "chat":
        existing_block = load_library_block(block_id, library_dir=library_dir)
        existing_ids = {c.id for c in existing_block.claims} if existing_block is not None else set()
        if operation == "upsert_claim":
            claim_id = str((payload.get("claim") or {}).get("id") or "").strip()
            if claim_id in existing_ids:
                raise PermissionError(
                    f"automated pass ({clean_source}) is hard-blocked from rewriting "
                    f"text, commits_to, or abandonment_condition of live belief {claim_id!r} "
                    f"in {block_id!r}; only 'add_reaffirmation' or drafting new belief entries is permitted"
                )
        elif operation == "archive_claim":
            raise PermissionError(
                f"automated pass ({clean_source}) is hard-blocked from archiving live beliefs "
                f"in {block_id!r}; abandoning a belief must happen intentionally in waking chat"
            )
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("rationale must be a non-empty string")
    return target_kind, block_id, normalized_target, entry_schema


def dry_run_memory_draft(
    *,
    target: str,
    operation: str,
    payload: dict[str, Any],
    rationale: str,
    library_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    caller_source: str = "chat",
    enforce_tier2a_only: bool = False,
    tainted_turn: bool = False,
) -> dict[str, Any]:
    """Validate and simulate a candidate Pending Draft without touching disk."""
    target_kind, block_id, normalized_target, entry_schema = _validate_and_prepare_draft(
        target=target,
        operation=operation,
        payload=payload,
        rationale=rationale,
        library_dir=library_dir,
        shelf_dir=shelf_dir,
        caller_source=caller_source,
        enforce_tier2a_only=enforce_tier2a_only,
        tainted_turn=tainted_turn,
        simulate_library=True,
    )
    return {
        "ok": True,
        "target_kind": target_kind,
        "block_id": block_id,
        "target_path": normalized_target,
        "entry_schema": entry_schema,
    }


def propose_memory_update(
    *,
    target: str,
    operation: str,
    payload: dict[str, Any],
    rationale: str,
    drafts_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    changelog_path: str | Path | None = None,
    draft_id: str | None = None,
    caller_source: str = "chat",
    enforce_tier2a_only: bool = False,
    tainted_turn: bool = False,
    source_urls: Sequence[str] = (),
    entity_slug: str | None = None,
    policy_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Write a candidate memory update into `data/drafts/` (or apply live under `soft_approval`)."""
    target_kind, block_id, normalized_target, _ = _validate_and_prepare_draft(
        target=target,
        operation=operation,
        payload=payload,
        rationale=rationale,
        library_dir=library_dir,
        shelf_dir=shelf_dir,
        caller_source=caller_source,
        enforce_tier2a_only=enforce_tier2a_only,
        tainted_turn=tainted_turn,
        simulate_library=(operation == "update_block_meta"),
        entity_slug=entity_slug,
        policy_path=policy_path,
    )
    previous_summary_val: str | None = None
    if target_kind == "library" and operation == "update_block_meta":
        existing_meta_blk = load_library_block(block_id, library_dir=library_dir)
        if existing_meta_blk is not None:
            previous_summary_val = existing_meta_blk.summary

    policy_row = None
    if target_kind in ("cue_index", "format_shelf", "tryouts_shelf", "policy_shelf"):
        from companion.memory.shelf_policy import get_shelf_file_policy

        policy_row = get_shelf_file_policy(
            Path(normalized_target).name,
            entity_slug=entity_slug,
            policy_path=policy_path,
        )

    # `soft_approval` lane (`sug_f6dd1d51a0ca`): live immediately, out-of-band backup,
    # plain-language effect summary + diff in `data/changes/` with 1-step revert window.
    if (
        policy_row is not None
        and policy_row.mode == "soft_approval"
        and not tainted_turn
        and target_kind in ("cue_index", "format_shelf", "tryouts_shelf", "policy_shelf")
    ):
        s_dir = resolve_shelf_dir(shelf_dir)
        s_dir.mkdir(parents=True, exist_ok=True)
        shelf_fname = Path(normalized_target).name
        if target_kind == "cue_index":
            before_md, after_md = _simulate_cue_index_mutation(
                operation=operation,
                payload=payload,
                shelf_dir=s_dir,
            )
            eff_summary = (
                f"{operation} on cue_index.md for block `{payload.get('block_id', '')}` "
                f"(cues: {', '.join(str(c) for c in (payload.get('cues') or []))})"
            )
        elif target_kind == "format_shelf":
            before_md, after_md = _simulate_format_shelf_mutation(
                operation=operation, payload=payload, shelf_dir=s_dir
            )
            eff_summary = "Updated data/shelf/format.md via soft_approval"
        elif target_kind == "tryouts_shelf":
            before_md, after_md = _simulate_tryouts_shelf_mutation(
                operation=operation, payload=payload, shelf_dir=s_dir
            )
            eff_summary = "Updated data/shelf/tryouts.md via soft_approval"
        else:
            before_md, after_md = _simulate_policy_shelf_mutation(
                filename=shelf_fname, operation=operation, payload=payload, shelf_dir=s_dir
            )
            eff_summary = f"Updated data/shelf/{shelf_fname} via soft_approval"

        ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
        if ts_dt.tzinfo is None:
            ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
        else:
            ts_dt = ts_dt.astimezone(dt.timezone.utc)
        ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        window_h = int(policy_row.reject_window_h or 72)
        deadline_iso = (ts_dt + dt.timedelta(hours=window_h)).strftime("%Y-%m-%dT%H:%M:%SZ")
        cid = f"chg_soft_{uuid.uuid4().hex[:10]}"

        target_file = s_dir / shelf_fname
        backup_path: Path | None = None
        if target_file.is_file() and before_md:
            backup_path = _write_out_of_band_backup(
                block_id=f"shelf_{block_id}",
                draft_id=cid,
                original_content=target_file.read_text(encoding="utf-8"),
                backups_dir=backups_dir,
                ext="md",
            )
        _atomic_write_text(target_file, after_md)

        from companion.memory.autonomy import resolve_changes_dir

        c_dir = resolve_changes_dir(changes_dir)
        c_dir.mkdir(parents=True, exist_ok=True)
        change_rec: dict[str, Any] = {
            "change_id": cid,
            "block_id": f"shelf:{block_id}",
            "target_path": normalized_target,
            "operation": operation,
            "source": "soft_approval",
            "rationale": rationale.strip(),
            "effect_summary": eff_summary,
            "failure_mode": policy_row.failure_mode,
            "scrutiny": policy_row.scrutiny,
            "reject_window_h": window_h,
            "reject_deadline_utc": deadline_iso,
            "backup_path": str(backup_path) if backup_path is not None else "",
            "before_json": before_md,
            "after_json": after_md,
            "created_at": ts_dt.timestamp(),
            "created_at_utc": ts_iso,
            "review_status": "unreviewed",
            "sofia_comment": "",
            "reviewed_at": None,
        }
        _atomic_write_text(
            c_dir / f"{cid}.json",
            json.dumps(change_rec, indent=2, ensure_ascii=False) + "\n",
        )
        try:
            from companion.memory.changelog import record_changelog_event, refresh_shelf_hash

            eff_cl = (
                Path(changelog_path)
                if changelog_path is not None
                else (Path(shelf_dir).parent / "changelog.json" if shelf_dir is not None else None)
            )
            record_changelog_event(
                event_id=f"shelf:{block_id}:soft:{cid}",
                source="shelf_direct",
                title=f"{normalized_target} updated (soft_approval, {window_h}h revert window)",
                details=[
                    f"change_id: {cid}",
                    f"scrutiny: {policy_row.scrutiny} (failure_mode={policy_row.failure_mode})",
                    f"effect: {eff_summary[:200]}",
                    f"revert_deadline_utc: {deadline_iso}",
                ],
                changelog_path=eff_cl,
                now_utc=ts_dt,
            )
            refresh_shelf_hash(shelf_fname, after_md, changelog_path=eff_cl)
        except Exception:
            pass
        return {
            "draft_id": cid,
            "change_id": cid,
            "status": "applied_soft_approval",
            "target_kind": target_kind,
            "target_path": normalized_target,
            "block_id": block_id,
            "operation": operation,
            "effect_summary": eff_summary,
            "failure_mode": policy_row.failure_mode,
            "scrutiny": policy_row.scrutiny,
            "reject_window_h": window_h,
            "reject_deadline_utc": deadline_iso,
            "backup_path": str(backup_path) if backup_path is not None else "",
        }

    did = draft_id or f"draft_{uuid.uuid4().hex[:12]}"
    if not _DRAFT_ID_RE.fullmatch(did):
        raise ValueError(f"invalid draft_id: {did!r}")

    cleaned_urls = list(
        dict.fromkeys(str(u).strip() for u in (source_urls or ()) if str(u).strip())
    )
    record: dict[str, Any] = {
        "draft_id": did,
        "status": "pending",
        "revision": 1,
        "target_kind": target_kind,
        "target_path": normalized_target,
        "block_id": block_id,
        "operation": operation,
        "rationale": rationale.strip(),
        "payload": payload,
        "tainted_turn": bool(tainted_turn),
        "source_urls": cleaned_urls,
        "failure_mode": policy_row.failure_mode if policy_row is not None else "",
        "scrutiny": policy_row.scrutiny if policy_row is not None else "",
        "policy_mode": policy_row.mode if policy_row is not None else "",
        "created_at": time.time(),
        "reviewed_at": None,
        "review_note": "",
        "resubmission_kind": "",
        "companion_response": "",
        "history": [],
    }
    if previous_summary_val is not None:
        record["previous_summary"] = previous_summary_val

    out_dir = resolve_drafts_dir(drafts_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    draft_path = out_dir / f"{did}.json"
    _atomic_write_text(
        draft_path,
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
    )
    return record


def _load_draft_file(draft_id: str, drafts_dir: str | Path | None) -> tuple[Path, dict[str, Any]]:
    if not _DRAFT_ID_RE.fullmatch(draft_id):
        raise ValueError(f"invalid draft_id: {draft_id!r}")
    base_dir = resolve_drafts_dir(drafts_dir).resolve()
    path = (base_dir / f"{draft_id}.json").resolve()
    if path.parent != base_dir or not path.is_file():
        raise FileNotFoundError(f"draft not found: {draft_id!r}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"corrupt draft JSON: {path}")
    return path, data


def get_draft(
    draft_id: str,
    *,
    drafts_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    try:
        _, data = _load_draft_file(draft_id, drafts_dir)
    except (FileNotFoundError, ValueError):
        return None
    return data


def list_drafts(
    *,
    drafts_dir: str | Path | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    base_dir = resolve_drafts_dir(drafts_dir)
    if not base_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(base_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if status is not None and data.get("status") != status:
            continue
        items.append(data)
    items.sort(key=lambda d: float(d.get("created_at", 0.0)), reverse=True)
    return items


def list_drafts_grouped_by_target(
    *,
    drafts_dir: str | Path | None = None,
    status: str = "pending",
) -> list[dict[str, Any]]:
    """Group drafts by `target_path` so Sofia reviews and approves per-file."""
    drafts = list_drafts(drafts_dir=drafts_dir, status=status)
    grouped: dict[str, list[dict[str, Any]]] = {}
    for d in drafts:
        tpath = str(d.get("target_path") or "unknown")
        grouped.setdefault(tpath, []).append(d)
    return [
        {
            "target_path": tpath,
            "block_id": str(items[0].get("block_id") or Path(tpath).stem),
            "count": len(items),
            "drafts": items,
        }
        for tpath, items in sorted(grouped.items())
    ]


def preview_draft_diff(
    draft_id: str,
    *,
    drafts_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    entity_slug: str | None = None,
    policy_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build exact before/after text and structured unified diff lines for a draft."""
    _, draft = _load_draft_file(draft_id, drafts_dir)
    target_path_str = str(draft.get("target_path", ""))
    target_kind, block_id, normalized_target = validate_draft_target(
        target_path_str,
        entity_slug=entity_slug,
        policy_path=policy_path,
    )
    operation = str(draft.get("operation", ""))
    payload = draft.get("payload")
    entry_schema = (
        resolve_target_entry_schema(
            block_id,
            payload if isinstance(payload, dict) else None,
            library_dir=library_dir,
        )
        if target_kind == "library"
        else DEFAULT_ENTRY_SCHEMA
    )
    _validate_payload(
        target_kind,
        operation,
        payload,
        block_id=block_id,
        entry_schema=entry_schema,
    )

    if target_kind == "cue_index":
        before_json, after_json = _simulate_cue_index_mutation(
            operation=operation,
            payload=payload,
            shelf_dir=resolve_shelf_dir(shelf_dir),
        )
    elif target_kind == "format_shelf":
        before_json, after_json = _simulate_format_shelf_mutation(
            operation=operation,
            payload=payload,
            shelf_dir=resolve_shelf_dir(shelf_dir),
        )
    elif target_kind == "tryouts_shelf":
        before_json, after_json = _simulate_tryouts_shelf_mutation(
            operation=operation,
            payload=payload,
            shelf_dir=resolve_shelf_dir(shelf_dir),
        )
    elif target_kind == "policy_shelf":
        before_json, after_json = _simulate_policy_shelf_mutation(
            filename=Path(normalized_target).name,
            operation=operation,
            payload=payload,
            shelf_dir=resolve_shelf_dir(shelf_dir),
        )
    else:
        lib_dir = resolve_library_dir(library_dir)
        before_json, after_json, _, _ = _simulate_library_mutation(
            block_id=block_id,
            operation=operation,
            payload=payload,
            library_dir=lib_dir,
        )

    raw_diff = list(
        difflib.unified_diff(
            before_json.splitlines(),
            after_json.splitlines(),
            fromfile=f"{normalized_target} (live)",
            tofile=f"{normalized_target} (after {draft_id})",
            lineterm="",
            n=3,
        )
    )
    diff_lines: list[dict[str, str]] = []
    for line in raw_diff:
        if line.startswith("+++") or line.startswith("---"):
            kind = "hdr"
        elif line.startswith("@@"):
            kind = "hunk"
        elif line.startswith("+"):
            kind = "add"
        elif line.startswith("-"):
            kind = "del"
        else:
            kind = "ctx"
        diff_lines.append({"kind": kind, "text": line})

    return {
        "draft": draft,
        "draft_id": draft_id,
        "target_path": normalized_target,
        "block_id": block_id,
        "before_json": before_json,
        "after_json": after_json,
        "diff_lines": diff_lines,
        "has_changes": bool(diff_lines),
    }


def _write_out_of_band_backup(
    *,
    block_id: str,
    draft_id: str,
    original_content: str,
    backups_dir: str | Path | None,
    ext: str = "json",
) -> Path:
    """Save a pristine pre-promotion backup copy (shelf `.md` backups unified under `data/backups/shelf/<stem>/`)."""
    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%SZ")
    if ext == "md":
        stem = block_id[len("shelf_") :] if block_id.startswith("shelf_") else block_id
        bdir = resolve_backups_dir(backups_dir) / "shelf" / stem
    else:
        bdir = resolve_backups_dir(backups_dir) / block_id
    bdir.mkdir(parents=True, exist_ok=True)
    backup_path = bdir / f"{ts}_{draft_id}.{ext}"
    _atomic_write_text(backup_path, original_content)
    return backup_path


def _append_to_block_archive(
    *,
    block_id: str,
    claim_dict: dict[str, Any],
    reason: str,
    archive_dir: str | Path | None,
) -> Path:
    arch_dir = resolve_archive_dir(archive_dir)
    arch_dir.mkdir(parents=True, exist_ok=True)
    arch_path = arch_dir / f"{block_id}_archive.json"
    if arch_path.is_file():
        existing = json.loads(arch_path.read_text(encoding="utf-8"))
        entries = list(existing.get("entries", [])) if isinstance(existing, dict) else []
    else:
        entries = []

    entries.append(
        {
            "archived_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_block": block_id,
            "evicted_id": str(claim_dict.get("id") or ""),
            "evicted_text": str(claim_dict.get("text") or ""),
            "reason": reason,
            "claim": claim_dict,
        }
    )
    payload = {
        "source_block": block_id,
        "entries": entries,
    }
    _atomic_write_text(
        arch_path,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )
    return arch_path


def _append_cue_index_archive(
    *,
    target_block_id: str,
    removed_cues: Sequence[str],
    reason: str,
    draft_id: str,
    archive_dir: str | Path | None,
) -> Path:
    """Append an immutable eviction receipt to `data/archive/cue_index_archive.json`."""
    arch_dir = resolve_archive_dir(archive_dir)
    arch_dir.mkdir(parents=True, exist_ok=True)
    arch_path = arch_dir / "cue_index_archive.json"
    if arch_path.is_file():
        try:
            existing = json.loads(arch_path.read_text(encoding="utf-8"))
            entries = list(existing.get("entries", [])) if isinstance(existing, dict) else []
        except (OSError, ValueError):
            entries = []
    else:
        entries = []

    clean_removed = [str(c).strip() for c in removed_cues if str(c).strip()]
    entries.append(
        {
            "archived_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_block": "cue_index",
            "target_block_id": target_block_id,
            "draft_id": draft_id,
            "evicted_id": f"cue:{target_block_id}",
            "evicted_text": ", ".join(clean_removed),
            "removed_cues": clean_removed,
            "reason": reason,
        }
    )
    out_payload = {
        "source_block": "cue_index",
        "entries": entries,
    }
    _atomic_write_text(
        arch_path,
        json.dumps(out_payload, indent=2, ensure_ascii=False) + "\n",
    )
    return arch_path


def promote_draft(
    draft_id: str,
    *,
    drafts_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    ops_db_path: str | Path | None = None,
    changelog_path: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    logs_dir: str | Path | None = None,
    approvals_dir: str | Path | None = None,
    embedding_client: Any = None,
    review_note: str = "",
    entity_slug: str | None = None,
    policy_path: str | Path | None = None,
    approver_username: str | None = None,
    approver_channel: str | None = None,
    approver_verified_by: str | None = None,
    source_ref: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Promote a pending draft atomically through `ops.sqlite`, backing up the original."""
    draft_path, draft = _load_draft_file(draft_id, drafts_dir)
    target_path_str = str(draft.get("target_path", ""))
    target_kind, block_id, normalized_target = validate_draft_target(
        target_path_str,
        entity_slug=entity_slug,
        policy_path=policy_path,
    )
    operation = str(draft.get("operation", ""))
    payload = draft.get("payload")
    entry_schema = (
        resolve_target_entry_schema(
            block_id,
            payload if isinstance(payload, dict) else None,
            library_dir=library_dir,
        )
        if target_kind == "library"
        else DEFAULT_ENTRY_SCHEMA
    )
    _validate_payload(
        target_kind,
        operation,
        payload,
        block_id=block_id,
        entry_schema=entry_schema,
    )

    if draft.get("status") in ("rejected", "denied_justified", "withdrawn"):
        raise ValueError(
            f"draft {draft_id!r} has status={draft.get('status')!r} and cannot be promoted"
        )

    ops_con = open_ops_db(ops_db_path)
    try:
        def _apply() -> dict[str, Any]:
            from companion.guards.approval_receipts import (
                abort_approval_receipt,
                begin_approval_receipt,
                build_resolved_effective_scope,
                build_source_ref,
                commit_approval_receipt,
                digest_payload,
                infer_sibling_approvals_dir,
                render_resident_approval_receipt,
            )
            from companion.guards.write_verifier import snapshot_file_sha256_readonly

            backup_path: Path | None = None
            archived_to: str | None = None
            archived_claim: dict[str, Any] | None = None
            eff_approvals = (
                Path(approvals_dir)
                if approvals_dir is not None
                else infer_sibling_approvals_dir(drafts_dir, library_dir, shelf_dir)
            )
            eff_target_file: Path | None = None
            eff_cl_event_id = ""
            eff_revision: int | str | None = None
            if target_kind == "cue_index":
                eff_target_file = resolve_shelf_dir(shelf_dir) / "cue_index.md"
                eff_cl_event_id = f"shelf:cue_index:draft:{draft_id}"
            elif target_kind == "format_shelf":
                eff_target_file = resolve_shelf_dir(shelf_dir) / FORMAT_SHELF_FILENAME
                eff_cl_event_id = f"shelf:format:draft:{draft_id}"
            elif target_kind == "tryouts_shelf":
                eff_target_file = resolve_shelf_dir(shelf_dir) / TRYOUTS_SHELF_FILENAME
                eff_cl_event_id = f"shelf:tryouts:draft:{draft_id}"
            elif target_kind == "policy_shelf":
                eff_target_file = resolve_shelf_dir(shelf_dir) / Path(normalized_target).name
                eff_cl_event_id = f"shelf:{block_id}:draft:{draft_id}"
            else:
                eff_target_file = resolve_library_dir(library_dir) / f"{block_id}.json"
                eff_cl_event_id = f"memory:{block_id}:draft:{draft_id}"

            pre_write_sha = (
                snapshot_file_sha256_readonly(eff_target_file) if eff_target_file is not None else None
            )
            eff_source_ref = (
                source_ref
                if isinstance(source_ref, dict)
                else build_source_ref(ref_type="draft_id", ref_id=draft_id)
            )
            resolved_scope = build_resolved_effective_scope(
                surface="shelf_draft" if target_kind != "library" else "home_library",
                target_path=normalized_target,
                operation=operation,
                entity_slug=str(entity_slug or ""),
                effective_flags={"target_kind": target_kind},
            )
            eff_approver_chan = str(approver_channel or "cli_host").strip()
            eff_approver_user = str(approver_username or "").strip()
            if not eff_approver_user:
                if eff_approver_chan == "web_host":
                    raise PermissionError("web_host approval requires an explicit server-verified approver_username")
                eff_approver_user = "unspecified_direct_caller"
            eff_verified_by = str(
                approver_verified_by
                or ("django_session_auth" if eff_approver_chan == "web_host" else "direct_python_call")
            ).strip()
            pending_receipt = begin_approval_receipt(
                op_key=f"draft:promote:{draft_id}",
                writer_module="companion.memory.promotion",
                approver_username=eff_approver_user,
                approver_channel=eff_approver_chan,
                approver_verified_by=eff_verified_by,
                resolved_effective_scope=resolved_scope,
                payload_sha256=digest_payload(payload),
                source_ref=eff_source_ref,
                record_refs={"draft_id": draft_id, "changelog_id": eff_cl_event_id},
                before_sha256=pre_write_sha or "",
                revocable=True,
                revocable_by="backup_restore",
                approvals_dir=eff_approvals,
                logs_dir=logs_dir,
            )
            receipt_id = str(pending_receipt["receipt_id"])
            try:
                return _apply_inner(
                    receipt_id=receipt_id,
                    eff_approvals=eff_approvals,
                    eff_target_file=eff_target_file,
                    eff_cl_event_id=eff_cl_event_id,
                )
            except Exception as apply_exc:
                try:
                    abort_approval_receipt(
                        receipt_id,
                        abort_reason=f"{type(apply_exc).__name__}",
                        approvals_dir=eff_approvals,
                        logs_dir=logs_dir,
                    )
                except Exception:
                    pass
                raise

        def _apply_inner(
            *,
            receipt_id: str,
            eff_approvals: Path | None,
            eff_target_file: Path | None,
            eff_cl_event_id: str,
        ) -> dict[str, Any]:
            from companion.guards.approval_receipts import (
                commit_approval_receipt,
                render_resident_approval_receipt,
            )

            backup_path: Path | None = None
            archived_to: str | None = None
            archived_claim: dict[str, Any] | None = None

            if target_kind == "cue_index":
                s_dir = resolve_shelf_dir(shelf_dir)
                s_dir.mkdir(parents=True, exist_ok=True)
                before_md, after_md = _simulate_cue_index_mutation(
                    operation=operation,
                    payload=payload,
                    shelf_dir=s_dir,
                )
                target_file = s_dir / "cue_index.md"
                if target_file.is_file() and before_md:
                    backup_path = _write_out_of_band_backup(
                        block_id="cue_index",
                        draft_id=draft_id,
                        original_content=target_file.read_text(encoding="utf-8"),
                        backups_dir=backups_dir,
                        ext="md",
                    )
                if operation == "remove_cues":
                    target_bid = str(payload.get("block_id") or "").strip().lower()
                    removed_cues = _clean_cue_list(payload.get("cues"))
                    reason = str(payload.get("reason") or draft.get("rationale") or "").strip()
                    arch_path = _append_cue_index_archive(
                        target_block_id=target_bid,
                        removed_cues=removed_cues,
                        reason=reason,
                        draft_id=draft_id,
                        archive_dir=archive_dir,
                    )
                    archived_to = arch_path.name
                _atomic_write_text(target_file, after_md)
                try:
                    from companion.memory.changelog import record_changelog_event, refresh_shelf_hash

                    eff_cl = (
                        Path(changelog_path)
                        if changelog_path is not None
                        else (Path(shelf_dir).parent / "changelog.json" if shelf_dir is not None else None)
                    )
                    cl_details = [f"via Pending Draft ({draft_id})", f"operation: {operation}"]
                    if operation == "update_block_meta":
                        if prev_summary_promoted is not None:
                            cl_details.append(f"previous_summary: {prev_summary_promoted}")
                        if new_summary_promoted is not None:
                            cl_details.append(f"new_summary: {new_summary_promoted}")
                        if summary_reviewed_promoted:
                            cl_details.append(f"summary_reviewed_on: {summary_reviewed_promoted}")
                    if draft.get("rationale"):
                        cl_details.append(f"rationale: {str(draft['rationale'])[:180]}")
                    if review_note.strip():
                        cl_details.append(f"host_note: {review_note.strip()[:240]}")
                    if backup_path is not None:
                        cl_details.append(f"backup: {backup_path.name}")
                    record_changelog_event(
                        event_id=f"shelf:cue_index:draft:{draft_id}",
                        source="shelf_update",
                        title="data/shelf/cue_index.md updated (Pending Draft approved)",
                        details=cl_details,
                        changelog_path=eff_cl,
                    )
                    refresh_shelf_hash("cue_index.md", after_md, changelog_path=eff_cl)
                except Exception:
                    pass
                # Best-effort immediate cue_descriptor sync when memory_vectors.sqlite exists (`sug_9aee3b2d9e3d`).
                try:
                    eff_vdb_cue = (
                        Path(vectors_db_path)
                        if vectors_db_path is not None
                        else (s_dir.parent / "db" / "memory_vectors.sqlite")
                    )
                    if eff_vdb_cue.is_file():
                        from companion.memory.associative import sync_library_pointers_to_ltm
                        from companion.memory.vector_store import open_vectors_db

                        vcon_cue = open_vectors_db(eff_vdb_cue)
                        try:
                            sync_library_pointers_to_ltm(
                                vcon_cue,
                                library_dir=resolve_library_dir(library_dir),
                                shelf_dir=s_dir,
                                embedding_client=embedding_client,
                                logs_dir=logs_dir,
                            )
                        finally:
                            vcon_cue.close()
                except Exception:
                    pass
            elif target_kind == "format_shelf":
                s_dir = resolve_shelf_dir(shelf_dir)
                s_dir.mkdir(parents=True, exist_ok=True)
                before_md, after_md = _simulate_format_shelf_mutation(
                    operation=operation,
                    payload=payload,
                    shelf_dir=s_dir,
                )
                target_file = s_dir / FORMAT_SHELF_FILENAME
                if target_file.is_file() and before_md:
                    backup_path = _write_out_of_band_backup(
                        block_id="format",
                        draft_id=draft_id,
                        original_content=target_file.read_text(encoding="utf-8"),
                        backups_dir=backups_dir,
                        ext="md",
                    )
                _atomic_write_text(target_file, after_md)
                try:
                    from companion.memory.changelog import record_changelog_event, refresh_shelf_hash

                    eff_cl = (
                        Path(changelog_path)
                        if changelog_path is not None
                        else (Path(shelf_dir).parent / "changelog.json" if shelf_dir is not None else None)
                    )
                    cl_details = [f"via Pending Draft ({draft_id})"]
                    if draft.get("rationale"):
                        cl_details.append(f"rationale: {str(draft['rationale'])[:180]}")
                    if review_note.strip():
                        cl_details.append(f"host_note: {review_note.strip()[:240]}")
                    if backup_path is not None:
                        cl_details.append(f"backup: {backup_path.name}")
                    record_changelog_event(
                        event_id=f"shelf:format:draft:{draft_id}",
                        source="shelf_update",
                        title="data/shelf/format.md updated (Pending Draft approved)",
                        details=cl_details,
                        changelog_path=eff_cl,
                    )
                    refresh_shelf_hash("format.md", after_md, changelog_path=eff_cl)
                except Exception:
                    pass
            elif target_kind == "tryouts_shelf":
                s_dir = resolve_shelf_dir(shelf_dir)
                s_dir.mkdir(parents=True, exist_ok=True)
                before_md, after_md = _simulate_tryouts_shelf_mutation(
                    operation=operation,
                    payload=payload,
                    shelf_dir=s_dir,
                )
                target_file = s_dir / TRYOUTS_SHELF_FILENAME
                if target_file.is_file() and before_md:
                    backup_path = _write_out_of_band_backup(
                        block_id="tryouts",
                        draft_id=draft_id,
                        original_content=target_file.read_text(encoding="utf-8"),
                        backups_dir=backups_dir,
                        ext="md",
                    )
                _atomic_write_text(target_file, after_md)
                try:
                    from companion.memory.changelog import record_changelog_event, refresh_shelf_hash

                    eff_cl = (
                        Path(changelog_path)
                        if changelog_path is not None
                        else (Path(shelf_dir).parent / "changelog.json" if shelf_dir is not None else None)
                    )
                    cl_details = [f"via Pending Draft ({draft_id})"]
                    if draft.get("rationale"):
                        cl_details.append(f"rationale: {str(draft['rationale'])[:180]}")
                    if review_note.strip():
                        cl_details.append(f"host_note: {review_note.strip()[:240]}")
                    if backup_path is not None:
                        cl_details.append(f"backup: {backup_path.name}")
                    record_changelog_event(
                        event_id=f"shelf:tryouts:draft:{draft_id}",
                        source="shelf_update",
                        title="data/shelf/tryouts.md updated (Pending Draft approved)",
                        details=cl_details,
                        changelog_path=eff_cl,
                    )
                    refresh_shelf_hash("tryouts.md", after_md, changelog_path=eff_cl)
                except Exception:
                    pass
            elif target_kind == "policy_shelf":
                s_dir = resolve_shelf_dir(shelf_dir)
                s_dir.mkdir(parents=True, exist_ok=True)
                shelf_fname = Path(normalized_target).name
                before_md, after_md = _simulate_policy_shelf_mutation(
                    filename=shelf_fname,
                    operation=operation,
                    payload=payload,
                    shelf_dir=s_dir,
                )
                target_file = s_dir / shelf_fname
                if target_file.is_file() and before_md:
                    backup_path = _write_out_of_band_backup(
                        block_id=f"shelf_{block_id}",
                        draft_id=draft_id,
                        original_content=target_file.read_text(encoding="utf-8"),
                        backups_dir=backups_dir,
                        ext="md",
                    )
                _atomic_write_text(target_file, after_md)
                try:
                    from companion.memory.changelog import record_changelog_event, refresh_shelf_hash

                    eff_cl = (
                        Path(changelog_path)
                        if changelog_path is not None
                        else (Path(shelf_dir).parent / "changelog.json" if shelf_dir is not None else None)
                    )
                    cl_details = [f"via Pending Draft ({draft_id})"]
                    if draft.get("scrutiny"):
                        cl_details.append(
                            f"scrutiny: {draft['scrutiny']} (failure_mode={draft.get('failure_mode', '')})"
                        )
                    if draft.get("rationale"):
                        cl_details.append(f"rationale: {str(draft['rationale'])[:180]}")
                    if review_note.strip():
                        cl_details.append(f"host_note: {review_note.strip()[:240]}")
                    if backup_path is not None:
                        cl_details.append(f"backup: {backup_path.name}")
                    record_changelog_event(
                        event_id=f"shelf:{block_id}:draft:{draft_id}",
                        source="shelf_update",
                        title=f"{normalized_target} updated (Pending Draft approved)",
                        details=cl_details,
                        changelog_path=eff_cl,
                    )
                    refresh_shelf_hash(shelf_fname, after_md, changelog_path=eff_cl)
                except Exception:
                    pass
            else:
                lib_dir = resolve_library_dir(library_dir)
                lib_dir.mkdir(parents=True, exist_ok=True)
                before_json, after_json, after_dict, archived_claim = _simulate_library_mutation(
                    block_id=block_id,
                    operation=operation,
                    payload=payload,
                    library_dir=lib_dir,
                )
                prev_summary_promoted: str | None = None
                new_summary_promoted: str | None = None
                summary_reviewed_promoted: str | None = None
                if operation == "update_block_meta":
                    try:
                        prev_raw = json.loads(before_json) if before_json else {}
                        prev_summary_promoted = str(prev_raw.get("summary") or "")
                    except ValueError:
                        prev_summary_promoted = ""
                    new_summary_promoted = str(after_dict.get("summary") or "")
                    summary_reviewed_promoted = str(after_dict.get("summary_reviewed_on") or "")

                target_file = lib_dir / f"{block_id}.json"
                if target_file.is_file() and before_json:
                    backup_path = _write_out_of_band_backup(
                        block_id=block_id,
                        draft_id=draft_id,
                        original_content=target_file.read_text(encoding="utf-8"),
                        backups_dir=backups_dir,
                        ext="json",
                    )

                if operation == "archive_claim" and archived_claim is not None:
                    reason = str(payload.get("reason") or draft.get("rationale") or "").strip()
                    arch_path = _append_to_block_archive(
                        block_id=block_id,
                        claim_dict=archived_claim,
                        reason=reason,
                        archive_dir=archive_dir,
                    )
                    archived_to = arch_path.name

                _atomic_write_text(target_file, after_json)
                try:
                    from companion.memory.changelog import record_changelog_event

                    eff_cl = (
                        Path(changelog_path)
                        if changelog_path is not None
                        else (Path(library_dir).parent / "changelog.json" if library_dir is not None else None)
                    )
                    cl_details = [f"via Pending Draft ({draft_id})", f"operation: {operation}"]
                    if operation == "update_block_meta":
                        if prev_summary_promoted is not None:
                            cl_details.append(f"previous_summary: {prev_summary_promoted}")
                        if new_summary_promoted is not None:
                            cl_details.append(f"new_summary: {new_summary_promoted}")
                        if summary_reviewed_promoted:
                            cl_details.append(f"summary_reviewed_on: {summary_reviewed_promoted}")
                    if draft.get("rationale"):
                        cl_details.append(f"rationale: {str(draft['rationale'])[:180]}")
                    if review_note.strip():
                        cl_details.append(f"host_note: {review_note.strip()[:240]}")
                    if backup_path is not None:
                        cl_details.append(f"backup: {backup_path.name}")
                    record_changelog_event(
                        event_id=f"memory:{block_id}:draft:{draft_id}",
                        source="memory_promotion",
                        title=f"{normalized_target} updated (Pending Draft approved)",
                        details=cl_details,
                        changelog_path=eff_cl,
                    )
                except Exception:
                    pass

                # Best-effort immediate LTM pointer sync when memory_vectors.sqlite already exists.
                eff_vdb = (
                    Path(vectors_db_path)
                    if vectors_db_path is not None
                    else (lib_dir.parent / "db" / "memory_vectors.sqlite")
                )
                eff_logs = (
                    Path(logs_dir)
                    if logs_dir is not None
                    else (lib_dir.parent / "logs" if library_dir is not None else None)
                )
                if eff_vdb.is_file():
                    try:
                        from companion.config import load_companion_config
                        from companion.memory.associative import sync_library_pointers_to_ltm
                        from companion.memory.embeddings import EmbeddingClient
                        from companion.memory.vector_store import open_vectors_db

                        client = (
                            embedding_client
                            if embedding_client is not None
                            else EmbeddingClient(allow_fallback=False)
                        )
                        try:
                            primary_user = load_companion_config().primary_username
                        except Exception:
                            primary_user = "host"
                        vcon = open_vectors_db(eff_vdb)
                        try:
                            sync_library_pointers_to_ltm(
                                vcon,
                                library_dir=lib_dir,
                                embedding_client=client,
                                primary_username=primary_user,
                                logs_dir=eff_logs,
                            )
                        finally:
                            vcon.close()
                    except Exception as sync_exc:
                        try:
                            from companion.logging_store import log_companion_event

                            log_companion_event(
                                category="memory",
                                level="warning",
                                message=(
                                    f"Post-promotion LTM pointer sync failed for {normalized_target} "
                                    f"(draft {draft_id}): {type(sync_exc).__name__}: {sync_exc}"
                                ),
                                detail={
                                    "draft_id": draft_id,
                                    "block_id": block_id,
                                    "operation": operation,
                                    "error": f"{type(sync_exc).__name__}: {sync_exc}",
                                },
                                logs_dir=eff_logs,
                            )
                        except Exception:
                            pass

            committed_receipt = commit_approval_receipt(
                receipt_id,
                target_file_path=eff_target_file,
                backup_path=str(backup_path or ""),
                changelog_id=eff_cl_event_id,
                draft_id=draft_id,
                approvals_dir=eff_approvals,
                logs_dir=logs_dir,
            )
            draft["status"] = "promoted"
            draft["reviewed_at"] = time.time()
            draft["review_note"] = review_note.strip()
            draft["approval_receipt_id"] = committed_receipt["receipt_id"]
            if backup_path is not None:
                draft["backup_path"] = str(backup_path)
            _atomic_write_text(
                draft_path,
                json.dumps(draft, indent=2, ensure_ascii=False) + "\n",
            )
            out: dict[str, Any] = {
                "status": "promoted",
                "draft_id": draft_id,
                "target_path": normalized_target,
                "approval_receipt_id": committed_receipt["receipt_id"],
                "approval_receipt": render_resident_approval_receipt(committed_receipt),
            }
            if archived_to is not None:
                out["archived_to"] = archived_to
                if archived_claim is not None:
                    out["evicted_id"] = str(archived_claim.get("id") or "")
                    out["evicted_text"] = str(archived_claim.get("text") or "")
            if backup_path is not None:
                out["backup_path"] = str(backup_path)
            if operation == "update_block_meta" and target_kind == "library":
                if prev_summary_promoted is not None:
                    out["previous_summary"] = prev_summary_promoted
                if new_summary_promoted is not None:
                    out["new_summary"] = new_summary_promoted
                if summary_reviewed_promoted:
                    out["summary_reviewed_on"] = summary_reviewed_promoted
            return out

        return run_operation(
            ops_con,
            f"draft:promote:{draft_id}",
            _apply,
            detail=normalized_target,
        )
    finally:
        ops_con.close()


def reject_draft(
    draft_id: str,
    *,
    drafts_dir: str | Path | None = None,
    ops_db_path: str | Path | None = None,
    review_note: str = "",
    justified: bool = False,
) -> dict[str, Any]:
    """Deny a pending draft without modifying live memory files.

    When `justified=True` (used by the web UI), requires a non-empty written
    `review_note` and places the draft in `status = 'denied_justified'` with
    preserved revision history so Azoth can revisit it during `self_reflection`
    and choose to revise, stand by, or withdraw.
    """
    draft_path, draft = _load_draft_file(draft_id, drafts_dir)
    if draft.get("status") == "promoted":
        raise ValueError(f"draft {draft_id!r} was already promoted and cannot be rejected")

    clean_note = (review_note or "").strip()
    if justified and not clean_note:
        raise ValueError("a written justification is required when denying a draft")

    revision = int(draft.get("revision", 1))
    new_status = "denied_justified" if justified else "rejected"

    ops_con = open_ops_db(ops_db_path)
    try:
        def _apply() -> dict[str, Any]:
            history = list(draft.get("history") or [])
            history.append(
                {
                    "round": revision,
                    "event": new_status,
                    "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "operation": draft.get("operation"),
                    "payload": draft.get("payload"),
                    "rationale": draft.get("rationale", ""),
                    "sofia_justification": clean_note,
                }
            )
            draft["status"] = new_status
            draft["reviewed_at"] = time.time()
            draft["review_note"] = clean_note
            draft["history"] = history
            _atomic_write_text(
                draft_path,
                json.dumps(draft, indent=2, ensure_ascii=False) + "\n",
            )
            return {"status": new_status, "draft_id": draft_id, "revision": revision}

        op_key = f"draft:reject:{draft_id}:r{revision}" if justified else f"draft:reject:{draft_id}"
        return run_operation(
            ops_con,
            op_key,
            _apply,
            detail=str(draft.get("target_path", "")),
        )
    finally:
        ops_con.close()


def respond_to_denied_draft(
    draft_id: str,
    *,
    decision: str,  # "revise" | "stand_by" | "withdraw"
    companion_note: str,
    new_payload: dict[str, Any] | None = None,
    new_operation: str | None = None,
    new_rationale: str | None = None,
    drafts_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Let Azoth respond to a `denied_justified` draft by revising, standing by, or withdrawing."""
    draft_path, draft = _load_draft_file(draft_id, drafts_dir)
    if draft.get("status") != "denied_justified":
        raise ValueError(
            f"draft {draft_id!r} has status={draft.get('status')!r}, not 'denied_justified'"
        )
    clean_note = (companion_note or "").strip()
    if not clean_note:
        raise ValueError("companion_note must be non-empty")

    if decision not in ("revise", "stand_by", "withdraw"):
        raise ValueError("decision must be 'revise', 'stand_by', or 'withdraw'")

    target_kind, block_id, _ = validate_draft_target(str(draft.get("target_path", "")))
    next_rev = int(draft.get("revision", 1)) + 1
    history = list(draft.get("history") or [])

    if decision == "revise":
        op = (new_operation or str(draft.get("operation", ""))).strip()
        pl = new_payload if isinstance(new_payload, dict) else draft.get("payload")
        entry_schema = (
            resolve_target_entry_schema(
                block_id,
                pl if isinstance(pl, dict) else None,
                library_dir=library_dir,
            )
            if target_kind == "library"
            else DEFAULT_ENTRY_SCHEMA
        )
        _validate_payload(target_kind, op, pl, block_id=block_id, entry_schema=entry_schema)
        draft["operation"] = op
        draft["payload"] = pl
        if new_rationale and new_rationale.strip():
            draft["rationale"] = new_rationale.strip()
        draft["status"] = "pending"
        draft["resubmission_kind"] = "revised"
    elif decision == "stand_by":
        draft["status"] = "pending"
        draft["resubmission_kind"] = "stood_by"
    else:
        draft["status"] = "withdrawn"
        draft["resubmission_kind"] = "withdrawn"

    draft["revision"] = next_rev
    draft["companion_response"] = clean_note
    draft["created_at"] = time.time()
    history.append(
        {
            "round": next_rev,
            "event": f"companion_{decision}",
            "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "companion_note": clean_note,
        }
    )
    draft["history"] = history
    _atomic_write_text(
        draft_path,
        json.dumps(draft, indent=2, ensure_ascii=False) + "\n",
    )
    return {
        "draft_id": draft_id,
        "decision": decision,
        "status": draft["status"],
        "revision": next_rev,
        "target_path": draft["target_path"],
        "review_note": str(draft.get("review_note") or ""),
    }


PROPOSE_MEMORY_UPDATE_TOOL_SCHEMA: dict[str, Any] = {
    "name": "propose_memory_update",
    "description": (
        "Draft a proposed memory update into data/drafts/ for the host's explicit "
        "approval. May target existing or new `data/library/<block_id>.json` files "
        "(using upsert_claim/correct_claim/archive_claim/update_cues/update_block_meta; for belief-schema blocks like "
        "`data/library/beliefs.json`, use upsert_claim/add_reaffirmation/archive_claim/update_cues/update_block_meta with "
        "`chosen_on`, `commits_to`, `abandonment_condition` and NO `evidence` field) OR "
        "`data/shelf/cue_index.md` (using upsert_cue_entry/remove_cues to add or point cues "
        "at blocks including `people/<slug>`), `data/shelf/format.md` (using `replace_file` "
        "with `{content: '...'}` when `format_shelf_enabled` is active), OR `data/shelf/tryouts.md` "
        "(using `replace_file` with `{content: '...'}` when `tryouts_draft_enabled` is active). "
        "Never modifies live files directly and cannot target charter.md, voice_anchors.md, or stance.md."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "target": {
                "type": "string",
                "description": (
                    "Target library path such as 'data/library/positions.json', "
                    "'data/library/beliefs.json', a new block like 'data/library/music.json', "
                    "'data/shelf/cue_index.md', 'data/shelf/format.md' (when opted in), "
                    "or 'data/shelf/tryouts.md' (when opted in)."
                ),
            },
            "operation": {
                "type": "string",
                "enum": [
                    "upsert_claim",
                    "add_reaffirmation",
                    "correct_claim",
                    "archive_claim",
                    "update_cues",
                    "update_block_meta",
                    "upsert_cue_entry",
                    "remove_cues",
                    "replace_file",
                ],
            },
            "payload": {
                "type": "object",
                "description": (
                    "Operation-specific JSON payload. For belief `upsert_claim`: "
                    "{claim: {id, text, chosen_on, commits_to, abandonment_condition, reaffirmed_on?, topic?}} "
                    "(NO `evidence` field). For `add_reaffirmation`: {claim_id, date}. "
                    "For `update_block_meta`: {summary: '...', summary_reviewed_on?: 'YYYY-MM-DD'} "
                    "(updates a library block's header summary and stamps summary_reviewed_on; preserves previous_summary verbatim in receipt). "
                    "For cue_index `upsert_cue_entry`: {block_id, summary (required for new entries), "
                    "cues: [...], replace_cues?}; for `remove_cues`: {block_id, cues: [...]}."
                ),
            },
            "rationale": {
                "type": "string",
                "description": "Brief explanation of why this update is proposed.",
            },
        },
        "required": ["target", "operation", "payload", "rationale"],
    },
}


def make_propose_memory_tool_handler(
    *,
    drafts_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    enforce_tier2a_only: bool = False,
    tainted_turn_fn: Callable[[], bool] | None = None,
    source_urls_fn: Callable[[], Sequence[str]] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        is_tainted = bool(tainted_turn_fn()) if tainted_turn_fn is not None else False
        urls = tuple(source_urls_fn()) if source_urls_fn is not None else ()
        try:
            draft = propose_memory_update(
                target=str(args.get("target", "")),
                operation=str(args.get("operation", "")),
                payload=args.get("payload") if isinstance(args.get("payload"), dict) else {},
                rationale=str(args.get("rationale", "")),
                drafts_dir=drafts_dir,
                library_dir=library_dir,
                shelf_dir=shelf_dir,
                enforce_tier2a_only=enforce_tier2a_only,
                tainted_turn=is_tainted,
                source_urls=urls,
            )
            receipt_out: dict[str, Any] = {
                "status": "drafted",
                "draft_id": draft["draft_id"],
                "target_path": draft["target_path"],
                "tainted_turn": bool(draft.get("tainted_turn", False)),
                "awaiting_human_approval": True,
            }
            if "previous_summary" in draft:
                receipt_out["previous_summary"] = draft["previous_summary"]
            return receipt_out
        except (PermissionError, ValueError, KeyError) as exc:
            from companion.engine.tool_ergonomics import classify_tool_error

            return {
                "status": "refused",
                "error": str(exc),
                "error_kind": classify_tool_error(exc, tool_name="propose_memory_update"),
            }

    return _handler


LIST_DRAFTS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "list_drafts",
    "description": (
        "Read-only lookup of your own Pending Drafts and past draft outcomes in `data/drafts/` "
        "(primary-host sessions only). Returns draft IDs, target paths, operations, statuses, "
        "short rationales, and host decision notes (`review_note`) for both approvals and denials."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": [
                    "pending",
                    "promoted",
                    "denied_justified",
                    "withdrawn",
                    "rejected",
                    "all",
                ],
                "description": "Filter by draft status (default 'pending'; use 'all' to inspect history).",
            },
            "draft_id": {
                "type": "string",
                "description": "Optional specific draft_id to inspect directly.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum drafts to return (1..50, default 20).",
            },
        },
        "required": [],
    },
}


def make_list_drafts_tool_handler(
    *,
    drafts_dir: str | Path | None = None,
    is_primary: bool = True,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a primary-only read-only handler for `list_drafts` (`sug_abe566293735`)."""

    def _summarize_draft(d: dict[str, Any]) -> dict[str, Any]:
        return {
            "draft_id": str(d.get("draft_id") or ""),
            "status": str(d.get("status") or ""),
            "target_path": str(d.get("target_path") or ""),
            "operation": str(d.get("operation") or ""),
            "revision": int(d.get("revision") or 1),
            "created_at_utc": str(d.get("created_at") or d.get("created_at_utc") or ""),
            "reviewed_at": str(d.get("reviewed_at") or ""),
            "rationale": str(d.get("rationale") or "")[:240],
            "review_note": str(d.get("review_note") or ""),
            "tainted_turn": bool(d.get("tainted_turn", False)),
        }

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        if not is_primary:
            return {
                "status": "refused",
                "error": "list_drafts is restricted to primary-host sessions",
                "error_kind": "semantic_refusal",
            }
        req_id = str(args.get("draft_id") or "").strip()
        req_status = str(args.get("status") or "pending").strip().lower() or "pending"
        try:
            limit = max(1, min(50, int(args.get("limit") or 20)))
        except (TypeError, ValueError):
            limit = 20

        all_drafts = list_drafts(drafts_dir=drafts_dir, status=None)
        if req_id:
            matched = [d for d in all_drafts if str(d.get("draft_id") or "") == req_id]
            return {
                "status": "ok",
                "filter_status": "by_id",
                "total_matching": len(matched),
                "drafts": [_summarize_draft(d) for d in matched[:limit]],
            }
        if req_status != "all":
            matched = [d for d in all_drafts if str(d.get("status") or "").lower() == req_status]
        else:
            matched = list(all_drafts)
        return {
            "status": "ok",
            "filter_status": req_status,
            "total_matching": len(matched),
            "drafts": [_summarize_draft(d) for d in matched[:limit]],
        }

    return _handler
