"""Optimistic Tier-2 Autonomy & Post-Hoc Soft Review Feed (`data/changes/`).

Ownership Boundary:
- **Azoth's living Tier 2 mind (autonomous direct writes):**
  `threads`, `positions`, `interests`, `mistakes`, custom `<slug>` blocks, and
  `people/*` cards. Azoth writes directly without blocking on pre-approval,
  while EVERY write enforces:
  1. Active-claim caps (`positions`: 30, `threads`: 15, `interests`: 25,
     `mistakes`: 25, custom: 30, `people/*`: 30) and reserved position topics.
  2. Non-destructive cursor discipline (silent overwrites refused unless
     explicitly flagged for controlled revision/touch; updates preserve history
     via `correct_claim` or retire with echoed `evicted_text` receipts to
     `data/archive/<block>_archive.json`).
  3. Automatic out-of-band backup to `data/backups/<block>/<ts>_<change_id>.json`
     BEFORE mutating the live file atomically.
  4. Persistent audit entry in `data/changes/<change_id>.json` for Sofia's
     **Recent Changes / Soft Review Feed** (`unreviewed` -> `acknowledged`,
     `flagged_for_revision` with comment queued for Azoth's next reflection,
     or `reverted` via 1-click backup restore).
- **Sofia-authored reference & Tier 1 routing (STRICTLY REFUSED here):**
  `human`, `project`, `origin`, `cosmology`, and `data/shelf/*` (`charter.md`,
  `stance.md`, `voice_anchors.md`, `cue_index.md`) remain pre-approved via
  Pending Drafts (`promotion.py`) or Reverse Shelf Proposals (`shelf_proposals.py`).
"""

from __future__ import annotations

import datetime as dt
import difflib
import json
import os
import re
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from companion.auth import validate_thread_user
from companion.config import get_data_dir
from companion.memory.library import (
    VALID_EVIDENCE,
    is_valid_block_id,
    is_valid_person_block_id,
    load_library_block,
    parse_library_block,
    resolve_library_dir,
)
from companion.memory.people import MAX_ACTIVE_PERSON_CLAIMS
from companion.memory.promotion import (
    NON_DRAFTABLE_SHELF_FILES,
    PRIVATE_DIARY_ONLY_SLUGS,
    _clean_block_cues_list,
    _validate_claim_date_and_topic,
    _validate_iso_date_field,
    get_block_active_cap,
    get_block_active_hard_cap,
    resolve_archive_dir,
    resolve_backups_dir,
    resolve_target_entry_schema,
    validate_reading_entry_payload,
    validate_watching_entry_payload,
)

# Sofia-authored reference Tier 2 blocks: ALWAYS pre-approved in Pending Drafts.
SOFIA_GATED_LIBRARY_BLOCKS: frozenset[str] = frozenset(
    {"human", "project", "origin", "cosmology"}
)

# Core Azoth-owned Tier 2 blocks (custom <slug> and people/* are also autonomous).
AZOTH_AUTONOMOUS_CORE_BLOCKS: frozenset[str] = frozenset(
    {
        "threads",
        "positions",
        "interests",
        "mistakes",
        "wants",
        "questions",
        "regrets",
        "changes",
        "reading_log",
        "watching_log",
    }
)
COMPANION_AUTONOMOUS_CORE_BLOCKS: frozenset[str] = AZOTH_AUTONOMOUS_CORE_BLOCKS

_CHANGE_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_VALID_REVIEW_STATUSES: frozenset[str] = frozenset(
    {"unreviewed", "acknowledged", "flagged_for_revision", "reverted"}
)


def resolve_changes_dir(changes_dir: str | Path | None = None) -> Path:
    if changes_dir is not None:
        return Path(changes_dir)
    return get_data_dir() / "changes"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_bytes(content.encode("utf-8"))
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def normalize_autonomous_block_id(target: str) -> str:
    """Normalize a target path or block ID and enforce Tier-2 autonomy boundaries."""
    if not isinstance(target, str) or not target.strip():
        raise PermissionError("autonomous target must be a non-empty library block ID or path")

    cleaned = target.strip().replace("\\", "/")
    lower_cleaned = cleaned.lower()
    basename = Path(cleaned).name.lower()

    if (
        basename in NON_DRAFTABLE_SHELF_FILES
        or basename in ("format.md", "tryouts.md")
        or "cue_index" in lower_cleaned
        or "format.md" in lower_cleaned
        or "tryouts.md" in lower_cleaned
        or lower_cleaned == "shelf:format"
        or "shelf/" in lower_cleaned
        or any(protected in lower_cleaned for protected in NON_DRAFTABLE_SHELF_FILES)
    ):
        raise PermissionError(
            f"autonomous writes cannot target Tier 1 shelf file {target!r}; "
            "use Pending Drafts (for cue_index.md / format.md) or Reverse Shelf Proposals"
        )
    if ".." in cleaned.split("/"):
        raise PermissionError(f"path traversal refused in target: {target!r}")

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

    if not block_id or not is_valid_block_id(block_id):
        raise PermissionError(f"invalid Tier 2 library target for autonomous write: {target!r}")

    block_id = block_id.lower()
    if block_id in PRIVATE_DIARY_ONLY_SLUGS:
        raise PermissionError(
            f"refusing autonomous write to {block_id!r}: fears stay strictly in the "
            "Base64 private diary (sug_d6436f555d7f) and are hard-blocked from public Tier 2 library blocks"
        )
    if block_id in SOFIA_GATED_LIBRARY_BLOCKS:
        raise PermissionError(
            f"library block {block_id!r} is host-authored reference truth and requires "
            "Pending Drafts pre-approval via `propose_memory_update`"
        )
    return block_id


def is_autonomous_library_block(target: str) -> bool:
    """Return True if `target` belongs to Azoth's autonomous Tier 2 blocks."""
    try:
        normalize_autonomous_block_id(target)
        return True
    except PermissionError:
        return False


def _backup_key_for_block(block_id: str) -> str:
    return block_id.replace("/", "_")


def _archive_filename_for_block(block_id: str) -> str:
    return f"{block_id.replace('/', '_')}_archive.json"


def _write_backup(
    *,
    block_id: str,
    change_id: str,
    original_content: str,
    backups_dir: str | Path | None,
    now_utc: dt.datetime,
) -> Path:
    from companion.guards.write_verifier import _atomic_write_bytes_direct

    ts = now_utc.strftime("%Y%m%d_%H%M%SZ")
    bdir = resolve_backups_dir(backups_dir) / _backup_key_for_block(block_id)
    bdir.mkdir(parents=True, exist_ok=True)
    backup_path = bdir / f"{ts}_{change_id}.json"
    _atomic_write_bytes_direct(backup_path, original_content.encode("utf-8"))
    return backup_path


def _append_eviction_receipt(
    *,
    block_id: str,
    claim_dict: dict[str, Any],
    reason: str,
    resolution: str = "",
    archive_dir: str | Path | None,
    now_utc: dt.datetime,
) -> tuple[Path, dict[str, Any]]:
    arch_dir = resolve_archive_dir(archive_dir)
    arch_dir.mkdir(parents=True, exist_ok=True)
    arch_path = arch_dir / _archive_filename_for_block(block_id)
    if arch_path.is_file():
        try:
            existing = json.loads(arch_path.read_text(encoding="utf-8"))
            entries = list(existing.get("entries", [])) if isinstance(existing, dict) else []
        except (OSError, ValueError):
            entries = []
    else:
        entries = []

    receipt: dict[str, Any] = {
        "archived_at": now_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_block": block_id,
        "evicted_id": str(claim_dict.get("id") or ""),
        "evicted_text": str(claim_dict.get("text") or ""),
        "reason": reason,
        "claim": claim_dict,
    }
    if resolution:
        receipt["resolution"] = resolution
    entries.append(receipt)
    _atomic_write_text(
        arch_path,
        json.dumps({"source_block": block_id, "entries": entries}, indent=2, ensure_ascii=False)
        + "\n",
    )
    return arch_path, receipt


def _target_file_for_block(block_id: str, library_dir: Path) -> Path:
    base = library_dir.resolve()
    if is_valid_person_block_id(block_id):
        uname = block_id.split("/", 1)[1]
        people_dir = (base / "people").resolve()
        people_dir.mkdir(parents=True, exist_ok=True)
        target = (people_dir / f"{uname}.json").resolve()
        if target.parent != people_dir:
            raise PermissionError(f"path traversal refused: {block_id!r}")
        return target
    base.mkdir(parents=True, exist_ok=True)
    target = (base / f"{block_id}.json").resolve()
    if target.parent != base:
        raise PermissionError(f"path traversal refused: {block_id!r}")
    return target


def build_autonomous_change_record(
    *,
    change_id: str,
    block_id: str,
    target_path: str,
    operation: str,
    payload: dict[str, Any],
    rationale: str,
    source: str,
    before_json: str,
    after_json: str,
    backup_path: str | None,
    diff: dict[str, Any],
    evicted: dict[str, Any] | None = None,
    verification_receipt: dict[str, Any] | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Build the canonical Soft-Review change record written to `data/changes/`."""
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    clean_source = str(source or "self_reflection")
    rec: dict[str, Any] = {
        "change_id": change_id,
        "block_id": block_id,
        "target_path": target_path,
        "operation": operation,
        "payload": payload,
        "rationale": rationale,
        "source": clean_source,
        "timestamp_utc": ts_iso,
        "created_at": ts_dt.timestamp(),
        "before_json": before_json,
        "after_json": after_json,
        "backup_path": backup_path or None,
        "diff": diff,
        "evicted": evicted,
        "review_status": "unreviewed",
        "reviewed_at": None,
        "sofia_comment": "",
        "companion_response": "",
        "companion_decision": "",
        "history": [
            {
                "event": "applied_autonomously",
                "timestamp_utc": ts_iso,
                "source": clean_source,
                "rationale": rationale,
            }
        ],
    }
    if verification_receipt is not None:
        rec["verification_receipt"] = dict(verification_receipt)
    return rec


def _prepare_autonomous_library_change(
    *,
    block_id: str,
    operation: str,
    payload: dict[str, Any],
    rationale: str,
    allow_replace: bool = False,
    library_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Validate and simulate an autonomous Tier 2 library mutation without writing to disk."""
    norm_block = normalize_autonomous_block_id(block_id)
    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")
    clean_rationale = (rationale or "").strip()
    if not clean_rationale:
        raise ValueError("rationale must be a non-empty string")

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    today_iso = ts_dt.date().isoformat()

    lib_dir = resolve_library_dir(library_dir)
    entry_schema = resolve_target_entry_schema(norm_block, payload, library_dir=lib_dir)
    existing_block = load_library_block(norm_block, library_dir=lib_dir)

    if existing_block is not None:
        raw_before = existing_block.to_dict()
        before_json = json.dumps(raw_before, indent=2, ensure_ascii=False) + "\n"
        raw_after = json.loads(before_json)
    else:
        before_json = ""
        raw_after = {
            "id": norm_block,
            "summary": str(payload.get("summary") or f"Library block {norm_block}."),
            "cross_links": list(payload.get("cross_links") or []),
            "claims": [],
        }
        if entry_schema != "claim":
            raw_after["entry_schema"] = entry_schema

    claims: list[dict[str, Any]] = list(raw_after["claims"])
    cap = (
        MAX_ACTIVE_PERSON_CLAIMS
        if is_valid_person_block_id(norm_block)
        else get_block_active_cap(norm_block)
    )
    hard_cap = (
        MAX_ACTIVE_PERSON_CLAIMS
        if is_valid_person_block_id(norm_block)
        else get_block_active_hard_cap(norm_block)
    )
    diff_summary: dict[str, Any] = {}
    removed_claim: dict[str, Any] | None = None
    archive_reason = ""
    archive_resolution = ""
    op = (operation or "").strip()

    # Hard write governance for belief-schema blocks:
    # Automated/autonomous passes may ONLY call `add_reaffirmation`.
    # Rewriting `text`, `commits_to`, or `abandonment_condition` (or creating/archiving directly)
    # is hard-blocked on autonomous writes; new beliefs must go through Pending Drafts.
    if entry_schema == "belief":
        if op != "add_reaffirmation":
            raise PermissionError(
                f"automated/autonomous write ({op!r}) is hard-blocked on belief block {norm_block!r}: "
                "cannot create, archive, or rewrite text, commits_to, or abandonment_condition of "
                "beliefs autonomously; use 'add_reaffirmation' for reaffirmation dates or "
                "propose_memory_update (Pending Drafts) to draft new beliefs for human approval"
            )
        claim_id = str(payload.get("claim_id") or payload.get("belief_id") or "").strip()
        if not claim_id:
            raise ValueError("add_reaffirmation requires 'claim_id'")
        date_val = _validate_iso_date_field(
            payload.get("date") if payload.get("date") is not None else today_iso,
            field_name="add_reaffirmation 'date'",
        )
        found = False
        for ex in claims:
            if ex["id"] == claim_id:
                prior_dates = list(ex.get("reaffirmed_on") or [])
                new_dates = list(prior_dates)
                if date_val not in new_dates:
                    new_dates.append(date_val)
                ex["reaffirmed_on"] = new_dates
                diff_summary = {
                    "action": "reaffirmed",
                    "claim_id": claim_id,
                    "before": ", ".join(prior_dates) if prior_dates else None,
                    "after": ", ".join(new_dates),
                }
                found = True
                break
        if not found:
            raise KeyError(f"belief {claim_id!r} not found in library block {norm_block!r}")
    elif op == "add_reaffirmation":
        raise ValueError(
            f"operation 'add_reaffirmation' is only supported on belief-schema blocks, not {norm_block!r}"
        )
    elif op in ("add_claim", "upsert_claim"):
        claim = payload.get("claim")
        if not isinstance(claim, dict):
            raise ValueError(f"{op} requires a 'claim' object")
        claim_id = str(claim.get("id") or "").strip()
        text = str(claim.get("text") or "").strip()
        evidence = str(claim.get("evidence") or "")
        if not claim_id:
            raise ValueError("claim requires a non-empty 'id'")
        if not text:
            raise ValueError("claim requires non-empty 'text'")
        if entry_schema == "reading":
            new_claim = dict(claim)
            new_claim["id"] = claim_id
            new_claim["text"] = text
            new_claim.setdefault("status", "active")
            if not new_claim.get("date"):
                new_claim["date"] = today_iso
            validate_reading_entry_payload(new_claim, block_id=norm_block)
        elif entry_schema == "watching":
            new_claim = dict(claim)
            new_claim["id"] = claim_id
            new_claim["text"] = text
            new_claim.setdefault("status", "active")
            if not new_claim.get("date"):
                new_claim["date"] = today_iso
            validate_watching_entry_payload(new_claim, block_id=norm_block)
        else:
            if evidence not in VALID_EVIDENCE:
                raise ValueError(f"claim 'evidence' must be one of {sorted(VALID_EVIDENCE)}")

            new_claim = dict(claim)
            new_claim["id"] = claim_id
            new_claim["text"] = text
            new_claim["evidence"] = evidence
            new_claim.setdefault("status", "active")
            if not new_claim.get("date"):
                new_claim["date"] = today_iso
            if norm_block == "threads":
                new_claim["user"] = validate_thread_user(new_claim.get("user"))
            _validate_claim_date_and_topic(new_claim, block_id=norm_block)

        existing_idx = next((i for i, ex in enumerate(claims) if ex["id"] == claim_id), None)
        if existing_idx is not None:
            if not allow_replace:
                raise ValueError(
                    f"claim {claim_id!r} already exists in {norm_block!r}; "
                    "silent overwrites are refused. Use 'correct_claim' to supersede "
                    "with inline history, 'archive_claim' to retire it, or pick a new id."
                )
            prior_text = claims[existing_idx].get("text", "")
            claims[existing_idx] = new_claim
            diff_summary = {
                "action": "updated",
                "claim_id": claim_id,
                "before": prior_text,
                "after": text,
            }
        else:
            over_soft_cap_flag = False
            new_active_after_append = sum(1 for c in claims if c.get("status") == "active")
            if new_claim.get("status", "active") == "active":
                active_count = new_active_after_append
                if active_count >= hard_cap:
                    cap_desc = (
                        f"hard ceiling {hard_cap}; soft cap {cap}"
                        if hard_cap > cap
                        else str(hard_cap)
                    )
                    raise ValueError(
                        f"{norm_block}.json active claim cap ({cap_desc}) reached; "
                        "supersede an existing claim with 'correct_claim' or evict one "
                        "to data/archive/ with 'archive_claim' before adding a new active claim"
                    )
                new_active_after_append = active_count + 1
                if hard_cap > cap and new_active_after_append > cap:
                    over_soft_cap_flag = True
            claims.append(new_claim)
            diff_summary = {
                "action": "appended",
                "claim_id": claim_id,
                "before": None,
                "after": text,
            }
            if over_soft_cap_flag:
                diff_summary["over_soft_cap"] = True
                diff_summary["active_count"] = new_active_after_append
                diff_summary["soft_cap"] = cap
                diff_summary["hard_cap"] = hard_cap
    elif op == "correct_claim":
        claim_id = str(payload.get("claim_id") or "").strip()
        correction_text = str(payload.get("correction_text") or "").strip()
        if not claim_id:
            raise ValueError("correct_claim requires 'claim_id'")
        if not correction_text:
            raise ValueError("correct_claim requires 'correction_text'")
        found = False
        for ex in claims:
            if ex["id"] == claim_id:
                prior_eff = (
                    ex["correction"]["text"]
                    if isinstance(ex.get("correction"), dict) and ex["correction"].get("text")
                    else ex["text"]
                )
                ex["status"] = "corrected"
                ex["correction"] = {
                    "text": correction_text,
                    "supersedes": claim_id,
                    "authoritative": bool(payload.get("authoritative", True)),
                }
                diff_summary = {
                    "action": "superseded",
                    "claim_id": claim_id,
                    "before": prior_eff,
                    "after": correction_text,
                }
                found = True
                break
        if not found:
            raise KeyError(f"claim {claim_id!r} not found in library block {norm_block!r}")
    elif op == "update_cues":
        prev_cues = list(raw_after.get("cues")) if isinstance(raw_after.get("cues"), list) else None
        cleaned_cues = _clean_block_cues_list(payload.get("cues"))
        raw_after["cues"] = cleaned_cues
        diff_summary = {
            "action": "update_cues",
            "claim_id": "cues",
            "before": prev_cues,
            "after": cleaned_cues,
        }
    elif op == "update_block_meta":
        if existing_block is None:
            raise KeyError(
                f"library block {norm_block!r} not found; cannot run 'update_block_meta' on a non-existent block"
            )
        from companion.memory.promotion import _validate_block_meta_payload

        prev_summary = str(raw_after.get("summary") or "")
        new_summary, reviewed_on = _validate_block_meta_payload(payload)
        if new_summary is not None:
            raw_after["summary"] = new_summary
        effective_reviewed_on = reviewed_on or ts_dt.date().isoformat()
        raw_after["summary_reviewed_on"] = effective_reviewed_on
        diff_summary = {
            "action": "update_block_meta",
            "claim_id": "summary",
            "before": prev_summary,
            "after": raw_after["summary"],
            "summary_reviewed_on": effective_reviewed_on,
        }
    elif op == "archive_claim":
        claim_id = str(payload.get("claim_id") or "").strip()
        if not claim_id:
            raise ValueError("archive_claim requires 'claim_id'")
        archive_reason = str(payload.get("reason") or clean_rationale).strip()
        archive_resolution = str(payload.get("resolution") or "").strip()
        remaining: list[dict[str, Any]] = []
        for ex in claims:
            if ex["id"] == claim_id and removed_claim is None:
                removed_claim = ex
            else:
                remaining.append(ex)
        if removed_claim is None:
            raise KeyError(f"claim {claim_id!r} not found in library block {norm_block!r}")
        claims = remaining
    else:
        raise ValueError(
            f"unsupported library operation {op!r}; "
            "expected 'add_claim', 'upsert_claim', 'correct_claim', 'archive_claim', 'update_cues', or 'update_block_meta'"
        )

    raw_after["claims"] = claims
    validated = parse_library_block(raw_after)
    after_json = json.dumps(validated.to_dict(), indent=2, ensure_ascii=False) + "\n"
    return {
        "norm_block": norm_block,
        "op": op,
        "clean_rationale": clean_rationale,
        "ts_dt": ts_dt,
        "ts_iso": ts_iso,
        "lib_dir": lib_dir,
        "before_json": before_json,
        "after_json": after_json,
        "validated": validated,
        "diff_summary": diff_summary,
        "removed_claim": removed_claim,
        "archive_reason": archive_reason,
        "archive_resolution": archive_resolution,
    }


def dry_run_autonomous_library_change(
    *,
    block_id: str,
    operation: str,
    payload: dict[str, Any],
    rationale: str,
    allow_replace: bool = False,
    library_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Pre-commit dry-run validator for autonomous Tier 2 mutations (strictly zero disk writes).

    Closes pre-commit validation seams (including `correct_claim requires 'correction_text'`,
    missing `claim_id`, active claim caps, reserved position topics, belief hard-blocks, and
    Tier 1/2A target refusals) before any backup or live write executes.
    """
    prepared = _prepare_autonomous_library_change(
        block_id=block_id,
        operation=operation,
        payload=payload,
        rationale=rationale,
        allow_replace=allow_replace,
        library_dir=library_dir,
        now_utc=now_utc,
    )
    return {
        "ok": True,
        "block_id": prepared["norm_block"],
        "operation": prepared["op"],
        "claim_count": len(prepared["validated"].claims),
    }


def apply_autonomous_library_change(
    *,
    block_id: str,
    operation: str,
    payload: dict[str, Any],
    rationale: str,
    source: str = "self_reflection",
    allow_replace: bool = False,
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    change_id: str | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Apply a direct, backed-up, non-destructive write to an Azoth-owned Tier 2 block.

    Returns a summary dict containing `change_id`, `block_id`, `target_path`,
    `backup_path`, `diff`, and echoed `evicted` details (when archiving/closing).
    """
    cid = (change_id or "").strip() or f"chg_{uuid.uuid4().hex[:12]}"
    if not _CHANGE_ID_RE.fullmatch(cid):
        raise ValueError(f"invalid change_id: {cid!r}")

    prepared = _prepare_autonomous_library_change(
        block_id=block_id,
        operation=operation,
        payload=payload,
        rationale=rationale,
        allow_replace=allow_replace,
        library_dir=library_dir,
        now_utc=now_utc,
    )
    norm_block = prepared["norm_block"]
    op = prepared["op"]
    clean_rationale = prepared["clean_rationale"]
    ts_dt = prepared["ts_dt"]
    lib_dir = prepared["lib_dir"]
    before_json = prepared["before_json"]
    after_json = prepared["after_json"]
    validated = prepared["validated"]
    diff_summary = dict(prepared["diff_summary"])

    target_file = _target_file_for_block(norm_block, lib_dir)
    evicted_info: dict[str, Any] | None = None
    removed_claim = prepared["removed_claim"]
    if removed_claim is not None:
        reason = prepared["archive_reason"]
        resolution = prepared["archive_resolution"]
        arch_path, receipt = _append_eviction_receipt(
            block_id=norm_block,
            claim_dict=removed_claim,
            reason=reason,
            resolution=resolution,
            archive_dir=archive_dir,
            now_utc=ts_dt,
        )
        evicted_info = {
            "evicted_id": receipt["evicted_id"],
            "evicted_text": receipt["evicted_text"],
            "reason": reason,
            "archived_to": arch_path.name,
        }
        if resolution:
            evicted_info["resolution"] = resolution
        diff_summary = {
            "action": "archived",
            "claim_id": str(removed_claim.get("id") or ""),
            "evicted_id": receipt["evicted_id"],
            "evicted_text": receipt["evicted_text"],
            "before": receipt["evicted_text"],
            "after": None,
            "archived_to": arch_path.name,
        }
        if resolution:
            diff_summary["resolution"] = resolution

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
    from companion.guards.write_verifier import (
        format_verification_failure_message,
        record_typed_write_failure,
        restore_backup_and_verify,
        snapshot_file_sha256_readonly,
        verify_written_file,
    )

    # Always save a pristine out-of-band backup BEFORE touching the live file!
    backup_path_val: str | None = None
    before_sha256 = snapshot_file_sha256_readonly(target_file)
    if target_file.is_file():
        bpath = _write_backup(
            block_id=norm_block,
            change_id=cid,
            original_content=target_file.read_text(encoding="utf-8"),
            backups_dir=backups_dir,
            now_utc=ts_dt,
        )
        backup_path_val = str(bpath)

    target_path = f"data/library/{norm_block}.json"
    eff_approvals = infer_sibling_approvals_dir(library_dir, changes_dir, backups_dir)
    clean_src = str(source or "self_reflection")
    auto_resolved_scope = build_resolved_effective_scope(
        surface="home_library_autonomous",
        target_path=target_path,
        operation=op,
        effective_flags={"source": clean_src},
        now_utc=ts_dt,
    )
    pending_receipt = begin_approval_receipt(
        op_key=f"autonomy:{norm_block}:{cid}",
        writer_module="companion.memory.autonomy",
        approver_username=clean_src,
        approver_channel="autonomous_path",
        approver_verified_by="autonomous_engine",
        resolved_effective_scope=auto_resolved_scope,
        payload_sha256=digest_payload(payload),
        source_ref=build_source_ref(ref_type="change_id", ref_id=cid),
        record_refs={"change_id": cid},
        before_sha256=before_sha256 or "",
        revocable=True,
        revocable_by="revert_change_to_backup",
        caller_source=clean_src,
        approvals_dir=eff_approvals,
        now_utc=ts_dt,
    )
    auto_receipt_id = str(pending_receipt["receipt_id"])

    _atomic_write_text(target_file, after_json)

    verification = verify_written_file(
        target_file,
        after_json,
        target_label=target_path,
        before_sha256=before_sha256,
        require_valid_json=True,
        now_utc=ts_dt,
    )
    if not verification.verified:
        rollback_receipt = restore_backup_and_verify(
            target_path=target_file,
            backup_path=backup_path_val,
            target_label=target_path,
            require_valid_json=True,
            now_utc=ts_dt,
        )
        sibling_base = (
            Path(library_dir).parent
            if library_dir is not None and Path(library_dir).name == "library"
            else (Path(library_dir) if library_dir is not None else None)
        )
        eff_stats = sibling_base / "stats" if sibling_base is not None else None
        eff_logs = sibling_base / "logs" if sibling_base is not None else None
        try:
            abort_approval_receipt(
                auto_receipt_id,
                abort_reason=f"{verification.verdict}:{verification.error_code}",
                approvals_dir=eff_approvals,
                logs_dir=eff_logs,
                now_utc=ts_dt,
            )
        except Exception:
            pass
        record_typed_write_failure(
            engine="autonomy",
            operation=op,
            target_label=target_path,
            failure_class=verification.verdict,
            error_code=verification.error_code,
            expected_sha256=verification.expected_sha256,
            observed_sha256=verification.observed_sha256,
            rollback_receipt=rollback_receipt,
            stats_dir=eff_stats,
            logs_dir=eff_logs,
            now_utc=ts_dt,
        )
        raise RuntimeError(
            format_verification_failure_message(verification, rollback_receipt)
        )

    committed_receipt = commit_approval_receipt(
        auto_receipt_id,
        after_sha256=verification.observed_sha256,
        backup_path=backup_path_val or "",
        change_id=cid,
        revision=len(validated.claims),
        approvals_dir=eff_approvals,
        now_utc=ts_dt,
    )
    verification_dict = verification.to_dict()
    change_record = build_autonomous_change_record(
        change_id=cid,
        block_id=norm_block,
        target_path=target_path,
        operation=op,
        payload=payload,
        rationale=clean_rationale,
        source=clean_src,
        before_json=before_json,
        after_json=after_json,
        backup_path=backup_path_val,
        diff=diff_summary,
        evicted=evicted_info,
        verification_receipt=verification_dict,
        now_utc=ts_dt,
    )
    change_record["approval_receipt_id"] = committed_receipt["receipt_id"]

    cdir = resolve_changes_dir(changes_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        cdir / f"{cid}.json",
        json.dumps(change_record, indent=2, ensure_ascii=False) + "\n",
    )

    out: dict[str, Any] = {
        "status": "updated",
        "change_id": cid,
        "block_id": norm_block,
        "target_path": target_path,
        "operation": op,
        "claim_count": len(validated.claims),
        "backup_path": backup_path_val,
        "diff": diff_summary,
        "verification_receipt": verification_dict,
        "approval_receipt_id": committed_receipt["receipt_id"],
        "approval_receipt": render_resident_approval_receipt(committed_receipt),
    }
    if diff_summary.get("over_soft_cap"):
        out["over_soft_cap"] = True
        out["active_count"] = int(diff_summary.get("active_count") or 0)
        out["soft_cap"] = int(diff_summary.get("soft_cap") or 0)
        out["hard_cap"] = int(diff_summary.get("hard_cap") or 0)
    if op == "update_block_meta":
        out["previous_summary"] = str(diff_summary.get("before") or "")
        out["new_summary"] = str(diff_summary.get("after") or "")
        out["summary_reviewed_on"] = str(diff_summary.get("summary_reviewed_on") or "")
    if evicted_info is not None:
        out["evicted"] = evicted_info
        out["evicted_id"] = evicted_info["evicted_id"]
        out["evicted_text"] = evicted_info["evicted_text"]
        out["archived_to"] = evicted_info["archived_to"]
    return out


# ---------------------------------------------------------------------------
# Soft-Review Change Feed queries & Sofia / Azoth review actions
# ---------------------------------------------------------------------------


def _normalize_change_record(data: dict[str, Any]) -> dict[str, Any]:
    """Read-side normalizer exposing resident-neutral `companion_decision` / `companion_response` for legacy records."""
    rec = dict(data)
    rec["companion_decision"] = str(rec.get("companion_decision") or rec.get("azoth_decision") or "")
    rec["companion_response"] = str(rec.get("companion_response") or rec.get("azoth_response") or "")
    return rec


def _load_change_file(
    change_id: str,
    changes_dir: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    if not _CHANGE_ID_RE.fullmatch(change_id):
        raise ValueError(f"invalid change_id: {change_id!r}")
    base = resolve_changes_dir(changes_dir).resolve()
    path = (base / f"{change_id}.json").resolve()
    if path.parent != base or not path.is_file():
        raise FileNotFoundError(f"change record not found: {change_id!r}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"corrupt change record JSON: {path}")
    return path, _normalize_change_record(data)


def get_autonomous_change(
    change_id: str,
    *,
    changes_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    try:
        _, data = _load_change_file(change_id, changes_dir)
        return data
    except (FileNotFoundError, ValueError):
        return None


def list_autonomous_changes(
    *,
    changes_dir: str | Path | None = None,
    review_status: str | None = None,
    block_id: str | None = None,
    sources: Sequence[str] | None = None,
    since_ts: float | None = None,
    awaiting_companion_only: bool = False,
    awaiting_azoth_only: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    base = resolve_changes_dir(changes_dir)
    if not base.is_dir():
        return []
    only_awaiting = bool(awaiting_companion_only or awaiting_azoth_only)
    source_filter = {str(s).strip() for s in sources if str(s).strip()} if sources is not None else None
    items: list[dict[str, Any]] = []
    for path in sorted(base.glob("*.json")):
        try:
            raw_data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw_data, dict):
            continue
        data = _normalize_change_record(raw_data)
        if review_status is not None and data.get("review_status") != review_status:
            continue
        if block_id is not None and data.get("block_id") != block_id:
            continue
        if source_filter is not None and str(data.get("source") or "").strip() not in source_filter:
            continue
        if since_ts is not None and float(data.get("created_at", 0.0)) <= float(since_ts):
            continue
        if only_awaiting:
            rstat = data.get("review_status")
            if rstat not in ("flagged_for_revision", "reverted"):
                continue
            if data.get("companion_decision") or data.get("azoth_decision"):
                continue
        items.append(data)
    items.sort(key=lambda d: float(d.get("created_at", 0.0)), reverse=True)
    if limit is not None:
        return items[: max(0, int(limit))]
    return items


def preview_change_diff(
    change_id: str,
    *,
    changes_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Build structured unified diff lines for an autonomous Tier 2 change."""
    _, rec = _load_change_file(change_id, changes_dir)
    before_json = str(rec.get("before_json") or "")
    after_json = str(rec.get("after_json") or "")
    target_path = str(rec.get("target_path") or "")

    raw_diff = list(
        difflib.unified_diff(
            before_json.splitlines(),
            after_json.splitlines(),
            fromfile=f"{target_path} (before {change_id})",
            tofile=f"{target_path} (after {change_id})",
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
        "change": rec,
        "change_id": change_id,
        "target_path": target_path,
        "block_id": rec.get("block_id", ""),
        "before_json": before_json,
        "after_json": after_json,
        "diff_lines": diff_lines,
        "has_changes": bool(diff_lines),
    }


def acknowledge_change(
    change_id: str,
    *,
    note: str = "",
    changes_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Sofia marks an autonomous Tier 2 change as seen / acknowledged."""
    path, rec = _load_change_file(change_id, changes_dir)
    ts_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rec["review_status"] = "acknowledged"
    rec["reviewed_at"] = time.time()
    if note.strip():
        rec["sofia_comment"] = note.strip()
    hist = list(rec.get("history") or [])
    hist.append(
        {
            "event": "acknowledged",
            "timestamp_utc": ts_iso,
            "sofia_comment": note.strip(),
        }
    )
    rec["history"] = hist
    _atomic_write_text(path, json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    return rec


def flag_change_for_revision(
    change_id: str,
    *,
    comment: str,
    changes_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Sofia flags a live autonomous change with a soft comment for Azoth to revise later."""
    clean_comment = (comment or "").strip()
    if not clean_comment:
        raise ValueError("flagging a change for revision requires a non-empty comment")
    path, rec = _load_change_file(change_id, changes_dir)
    ts_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rec["review_status"] = "flagged_for_revision"
    rec["reviewed_at"] = time.time()
    rec["sofia_comment"] = clean_comment
    rec["companion_decision"] = ""
    rec["companion_response"] = ""
    rec.pop("azoth_decision", None)
    rec.pop("azoth_response", None)
    hist = list(rec.get("history") or [])
    hist.append(
        {
            "event": "flagged_for_revision",
            "timestamp_utc": ts_iso,
            "sofia_comment": clean_comment,
        }
    )
    rec["history"] = hist
    _atomic_write_text(path, json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    return rec


def revert_change_to_backup(
    change_id: str,
    *,
    reason: str,
    library_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    changelog_path: str | Path | None = None,
    approvals_dir: str | Path | None = None,
    approver_username: str | None = None,
    approver_channel: str | None = None,
    approver_verified_by: str | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """1-click restore from out-of-band backup (or remove brand-new file), queuing reason for Azoth."""
    clean_reason = (reason or "").strip()
    if not clean_reason:
        raise ValueError("reverting an autonomous change requires a written reason")
    path, rec = _load_change_file(change_id, changes_dir)
    block_id = str(rec.get("block_id") or "")

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    backup_path_str = str(rec.get("backup_path") or "").strip()
    before_json = str(rec.get("before_json") or "")

    if block_id.startswith("shelf:"):
        from companion.memory.shelf import resolve_shelf_dir

        shelf_stem = block_id.split(":", 1)[1].strip().lower()
        shelf_fname = f"{shelf_stem}.md" if not shelf_stem.endswith(".md") else shelf_stem
        deadline_iso = str(rec.get("reject_deadline_utc") or "").strip()
        if deadline_iso:
            try:
                norm_dl = deadline_iso[:-1] + "+00:00" if deadline_iso.endswith(("Z", "z")) else deadline_iso
                dl_dt = dt.datetime.fromisoformat(norm_dl)
                if dl_dt.tzinfo is None:
                    dl_dt = dl_dt.replace(tzinfo=dt.timezone.utc)
                if ts_dt > dl_dt.astimezone(dt.timezone.utc):
                    raise PermissionError(
                        f"soft_approval reject window expired at {deadline_iso}"
                    )
            except ValueError:
                pass

        target_shelf_file = resolve_shelf_dir(shelf_dir) / shelf_fname
        if target_shelf_file.is_file():
            bdir = resolve_backups_dir(backups_dir) / f"shelf_{shelf_stem}"
            bdir.mkdir(parents=True, exist_ok=True)
            _atomic_write_text(
                bdir / f"{ts_dt.strftime('%Y%m%d_%H%M%SZ')}_{change_id}_pre_revert.md",
                target_shelf_file.read_text(encoding="utf-8"),
            )
        restored = (
            Path(backup_path_str).read_text(encoding="utf-8")
            if backup_path_str and Path(backup_path_str).is_file()
            else before_json
        )
        if restored.strip():
            _atomic_write_text(target_shelf_file, restored)
            try:
                from companion.memory.changelog import record_changelog_event, refresh_shelf_hash

                eff_cl = (
                    Path(changelog_path)
                    if changelog_path is not None
                    else (
                        Path(shelf_dir).parent / "changelog.json"
                        if shelf_dir is not None
                        else (
                            Path(changes_dir).parent / "changelog.json"
                            if changes_dir is not None
                            else None
                        )
                    )
                )
                record_changelog_event(
                    event_id=f"shelf:{shelf_stem}:revert:{change_id}:{ts_dt.strftime('%Y%m%d%H%M%S')}",
                    source="shelf_direct",
                    title=f"data/shelf/{shelf_fname} reverted to backup",
                    details=[
                        f"change_id: {change_id}",
                        "reverted_by: host",
                        f"reason: {clean_reason[:180]}",
                    ],
                    changelog_path=eff_cl,
                    now_utc=ts_dt,
                )
                refresh_shelf_hash(
                    shelf_fname,
                    restored,
                    changelog_path=eff_cl,
                )
            except Exception:
                pass
    else:
        norm_block = normalize_autonomous_block_id(block_id)
        lib_dir = resolve_library_dir(library_dir)
        target_file = _target_file_for_block(norm_block, lib_dir)

        # Save a backup of the current live state before reverting so revert is itself reversible.
        if target_file.is_file():
            _write_backup(
                block_id=norm_block,
                change_id=f"{change_id}_pre_revert",
                original_content=target_file.read_text(encoding="utf-8"),
                backups_dir=backups_dir,
                now_utc=ts_dt,
            )

        if backup_path_str and Path(backup_path_str).is_file():
            restored_content = Path(backup_path_str).read_text(encoding="utf-8")
            # Validate restored JSON cleanly before writing live.
            parse_library_block(json.loads(restored_content))
            _atomic_write_text(target_file, restored_content)
        elif before_json.strip():
            parse_library_block(json.loads(before_json))
            _atomic_write_text(target_file, before_json)
        else:
            # The change created a brand-new custom block; remove it cleanly on revert.
            if target_file.is_file():
                target_file.unlink()

    rec["review_status"] = "reverted"
    rec["reviewed_at"] = time.time()
    rec["sofia_comment"] = clean_reason
    rec["companion_decision"] = ""
    rec["companion_response"] = ""
    rec.pop("azoth_decision", None)
    rec.pop("azoth_response", None)
    hist = list(rec.get("history") or [])
    hist.append(
        {
            "event": "reverted_to_backup",
            "timestamp_utc": ts_iso,
            "sofia_comment": clean_reason,
        }
    )
    rec["history"] = hist
    orig_rid = str(rec.get("approval_receipt_id") or "").strip()
    if orig_rid:
        try:
            from companion.guards.approval_receipts import (
                infer_sibling_approvals_dir,
                revoke_autonomous_change_receipt,
            )

            eff_approvals = (
                Path(approvals_dir)
                if approvals_dir is not None
                else infer_sibling_approvals_dir(library_dir, changes_dir, backups_dir, shelf_dir)
            )
            eff_chan = str(approver_channel or "cli_host").strip()
            eff_user = str(approver_username or "").strip() or (
                "unspecified_direct_caller" if eff_chan != "web_host" else ""
            )
            eff_vby = str(
                approver_verified_by
                or ("django_session_auth" if eff_chan == "web_host" else "direct_python_call")
            ).strip()
            rev = revoke_autonomous_change_receipt(
                orig_rid,
                change_id=change_id,
                approver_username=eff_user,
                approver_channel=eff_chan,
                approver_verified_by=eff_vby,
                approvals_dir=eff_approvals,
                now_utc=ts_dt,
            )
            rec["revocation_receipt_id"] = rev["receipt_id"]
        except Exception:
            pass
    _atomic_write_text(path, json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    return rec


def respond_to_flagged_change(
    change_id: str,
    *,
    decision: str,  # "revise" | "stand_by" | "archive" | "acknowledge_revert"
    companion_note: str | None = None,
    azoth_note: str | None = None,
    new_operation: str | None = None,
    new_payload: dict[str, Any] | None = None,
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Let the companion respond during `self_reflection` to the host's soft comment or revert reason."""
    clean_dec = (decision or "").strip().lower()
    if clean_dec not in ("revise", "stand_by", "archive", "acknowledge_revert"):
        raise ValueError(
            f"invalid decision {decision!r}; expected 'revise', 'stand_by', 'archive', or 'acknowledge_revert'"
        )
    raw_note = companion_note if companion_note is not None else azoth_note
    clean_note = (raw_note or "").strip()
    if not clean_note:
        raise ValueError("companion_note must be non-empty")

    path, rec = _load_change_file(change_id, changes_dir)
    if rec.get("review_status") not in ("flagged_for_revision", "reverted"):
        raise ValueError(
            f"change {change_id!r} has review_status={rec.get('review_status')!r} and is not awaiting revision"
        )

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    follow_up_change_id = ""
    if clean_dec in ("revise", "archive"):
        op_to_run = (new_operation or ("archive_claim" if clean_dec == "archive" else "correct_claim")).strip()
        if not isinstance(new_payload, dict) or not new_payload:
            raise ValueError(f"decision={clean_dec!r} requires a non-empty 'new_payload'")
        applied = apply_autonomous_library_change(
            block_id=str(rec["block_id"]),
            operation=op_to_run,
            payload=new_payload,
            rationale=f"Revision following host comment on {change_id}: {clean_note}",
            source="self_reflection_revision",
            allow_replace=(op_to_run in ("add_claim", "upsert_claim")),
            library_dir=library_dir,
            archive_dir=archive_dir,
            backups_dir=backups_dir,
            changes_dir=changes_dir,
            now_utc=ts_dt,
        )
        follow_up_change_id = str(applied.get("change_id") or "")

    rec["companion_decision"] = clean_dec
    rec["companion_response"] = clean_note
    rec.pop("azoth_decision", None)
    rec.pop("azoth_response", None)
    if follow_up_change_id:
        rec["follow_up_change_id"] = follow_up_change_id
    # If the companion revised or archived, return the record to unreviewed only via the new follow-up record
    # while marking this flagged record resolved cleanly; if they stood by, keep it visible to the host.
    if clean_dec in ("revise", "archive"):
        rec["review_status"] = "acknowledged"
    elif clean_dec == "stand_by":
        rec["review_status"] = "unreviewed"

    hist = list(rec.get("history") or [])
    hist.append(
        {
            "event": f"companion_{clean_dec}",
            "timestamp_utc": ts_iso,
            "companion_note": clean_note,
            "follow_up_change_id": follow_up_change_id,
        }
    )
    rec["history"] = hist
    _atomic_write_text(path, json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    return {
        "change_id": change_id,
        "decision": clean_dec,
        "review_status": rec["review_status"],
        "follow_up_change_id": follow_up_change_id,
    }


READ_RECENT_CHANGES_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_recent_changes",
    "description": (
        "Read-only primary-user tool: inspect your own autonomous `data/changes/` audit feed "
        "(Tier 2 blocks and `shelf:emotions`) including Sofia's host review status, review timestamps, "
        "host comments (`sofia_comment`), and your recorded responses — complementary to `read_changelog`."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "block_id": {
                "type": "string",
                "description": "Optional block filter (e.g. 'shelf:emotions', 'positions', 'threads', 'mistakes').",
            },
            "review_status": {
                "type": "string",
                "enum": ["all", "unreviewed", "acknowledged", "flagged_for_revision", "reverted"],
                "description": "Optional host review status filter (default 'all').",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum most recent records to return (1 to 30, default 10).",
            },
        },
    },
}


def make_read_recent_changes_tool_handler(
    *,
    changes_dir: str | Path | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        raw_bid = str(args.get("block_id") or "").strip() or None
        raw_status = str(args.get("review_status") or "all").strip()
        eff_status = None if not raw_status or raw_status == "all" else raw_status
        try:
            limit = max(1, min(30, int(args.get("limit", 10))))
        except (TypeError, ValueError):
            limit = 10

        all_matching = list_autonomous_changes(
            changes_dir=changes_dir,
            review_status=eff_status,
            block_id=raw_bid,
        )
        sliced = all_matching[:limit]
        out_rows: list[dict[str, Any]] = []
        for rec in sliced:
            rev_at_raw = rec.get("reviewed_at")
            rev_at_utc = ""
            if isinstance(rev_at_raw, (int, float)) and float(rev_at_raw) > 0:
                rev_at_utc = dt.datetime.fromtimestamp(
                    float(rev_at_raw), tz=dt.timezone.utc
                ).strftime("%Y-%m-%dT%H:%M:%SZ")
            diff_obj = rec.get("diff") if isinstance(rec.get("diff"), dict) else {}
            out_rows.append(
                {
                    "change_id": str(rec.get("change_id") or ""),
                    "block_id": str(rec.get("block_id") or ""),
                    "target_path": str(rec.get("target_path") or ""),
                    "operation": str(rec.get("operation") or ""),
                    "source": str(rec.get("source") or ""),
                    "timestamp_utc": str(rec.get("timestamp_utc") or ""),
                    "rationale": str(rec.get("rationale") or "")[:240],
                    "review_status": str(rec.get("review_status") or "unreviewed"),
                    "reviewed_at_utc": rev_at_utc,
                    "sofia_comment": str(rec.get("sofia_comment") or ""),
                    "companion_decision": str(rec.get("companion_decision") or rec.get("azoth_decision") or ""),
                    "diff_summary": {
                        "claim_id": str(diff_obj.get("claim_id") or ""),
                        "after": str(diff_obj.get("after") or "")[:200],
                    },
                }
            )
        return {
            "changes": out_rows,
            "returned": len(out_rows),
            "total_matching": len(all_matching),
        }

    return _handler
