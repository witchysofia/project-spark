"""Tier 2 Library block loader and inline-correction renderer (Pattern §9).

Each JSON block in `data/library/` stores structured claims with explicit
evidence provenance (`TOLD`, `READ`, or `MEASURED`) and inline corrections so
that a corrected claim never loads without its authoritative correction right
beside it.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.config import get_data_dir

VALID_EVIDENCE: frozenset[str] = frozenset({"TOLD", "READ", "MEASURED"})
VALID_STATUSES: frozenset[str] = frozenset({"active", "corrected"})
VALID_MISTAKE_TRIGGER_TYPES: frozenset[str] = frozenset({"topical", "behavioral"})
DEFAULT_ENTRY_SCHEMA = "claim"
VALID_ENTRY_SCHEMAS: frozenset[str] = frozenset({DEFAULT_ENTRY_SCHEMA, "belief", "reading", "watching"})
VALID_READING_ACTIVITY_KINDS: frozenset[str] = frozenset(
    {
        "article",
        "feed",
        "book",
        "essay",
        "paper",
        "documentation",
        "thread",
        "reference",
        "music_text",
        "other",
    }
)
VALID_READING_ORIGINS: frozenset[str] = frozenset(
    {"waking_chat", "permanence_unattended", "human_shared", "browser_session"}
)
BLOCK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]*$")
PERSON_USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,47}$")
PERSON_BLOCK_ID_RE = re.compile(r"^people/[a-z0-9][a-z0-9_.-]{0,47}$")
TOPIC_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
BEHAVIORAL_TRIGGER_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


class LibraryValidationError(ValueError):
    """Raised when a Tier 2 library JSON block violates schema invariants."""


@dataclass(frozen=True)
class InlineCorrection:
    text: str
    supersedes: str
    authoritative: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "supersedes": self.supersedes,
            "authoritative": self.authoritative,
        }


@dataclass(frozen=True)
class Claim:
    id: str
    text: str
    evidence: str | None = None
    status: str = "active"
    correction: InlineCorrection | None = None
    date: str | None = None
    topic: str | None = None
    user: str | None = None
    source_refs: tuple[str, ...] = ()
    entry_schema: str = DEFAULT_ENTRY_SCHEMA
    chosen_on: str | None = None
    reaffirmed_on: tuple[str, ...] = ()
    commits_to: str | None = None
    abandonment_condition: str | None = None
    # Interior `changes.json` revision provenance fields (`sug_d6436f555d7f`).
    old_view: str | None = None
    new_view: str | None = None
    what_moved_me: str | None = None
    supersedes_position_id: str | None = None
    # Mistake trigger-split fields (`sug_3886cb5d4ea9` / Phase 06b; strictly NO `context_words`).
    trigger_type: str | None = None
    behavioral_triggers: tuple[str, ...] = ()
    # Reading ledger (`entry_schema="reading"`) + V9 taint provenance fields.
    activity_kind: str | None = None
    source_url: str | None = None
    title: str | None = None
    companion_take: str = ""
    share_worthy: bool = False
    timestamp_utc: str | None = None
    shared_in_reachout_at: str | None = None
    origin: str = "waking_chat"
    human_reviewed: bool = False
    web_tainted: bool | None = None
    taint_sources: tuple[str, ...] = ()
    # Harness-anchored source receipt metadata (`sug_4bc69e5e7263`, `sug_91f6ee979e53`, & watching_log).
    receipt_id: str | None = None
    receipt_kind: str | None = None
    content_sha256: str | None = None
    retrieved_chars: int | None = None
    stored_chars: int | None = None
    read_ranges: tuple[tuple[int, int], ...] = ()
    receipt_truncated: bool = False
    receipt_evicted: bool = False
    receipt_evicted_at_utc: str | None = None
    video_id: str | None = None
    processing_mode: str | None = None
    clip_window: dict[str, Any] | None = None
    question_asked: str | None = None
    watch_thoughts: tuple[dict[str, Any], ...] = ()
    # Optional structured provenance (e.g., Discord memory proposal audit link).
    provenance: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        if self.entry_schema == "belief":
            data: dict[str, Any] = {
                "id": self.id,
                "text": self.text,
                "chosen_on": self.chosen_on or "",
                "commits_to": self.commits_to or "",
                "abandonment_condition": self.abandonment_condition or "",
                "status": self.status,
            }
            if self.reaffirmed_on:
                data["reaffirmed_on"] = list(self.reaffirmed_on)
            if self.topic is not None:
                data["topic"] = self.topic
            if self.source_refs:
                data["source_refs"] = list(self.source_refs)
            if self.provenance:
                data["provenance"] = dict(self.provenance)
            if self.correction is not None:
                data["correction"] = self.correction.to_dict()
            return data

        if self.entry_schema == "reading":
            data = {
                "id": self.id,
                "text": self.text,
                "evidence": "READ",
                "status": self.status,
                "activity_kind": self.activity_kind or "article",
                "source_url": self.source_url or "",
                "title": self.title or "",
                "companion_take": self.companion_take or "",
                "share_worthy": bool(self.share_worthy),
                "timestamp_utc": self.timestamp_utc or "",
                "shared_in_reachout_at": self.shared_in_reachout_at,
                "origin": self.origin or "waking_chat",
                "human_reviewed": bool(self.human_reviewed),
            }
            if self.web_tainted is True:
                data["web_tainted"] = True
                data["taint_sources"] = list(self.taint_sources)
            elif self.web_tainted is False:
                data["web_tainted"] = False
                data["taint_sources"] = []
            if self.receipt_id is not None:
                data["receipt_id"] = self.receipt_id
            if self.receipt_kind is not None:
                data["receipt_kind"] = self.receipt_kind
            if self.content_sha256 is not None:
                data["content_sha256"] = self.content_sha256
            if self.retrieved_chars is not None:
                data["retrieved_chars"] = int(self.retrieved_chars)
            if self.stored_chars is not None:
                data["stored_chars"] = int(self.stored_chars)
            if self.read_ranges:
                data["read_ranges"] = [[int(lo), int(hi)] for lo, hi in self.read_ranges]
            if self.receipt_truncated:
                data["receipt_truncated"] = True
            if self.receipt_evicted:
                data["receipt_evicted"] = True
                if self.receipt_evicted_at_utc:
                    data["receipt_evicted_at_utc"] = self.receipt_evicted_at_utc
            if self.date is not None:
                data["date"] = self.date
            if self.topic is not None:
                data["topic"] = self.topic
            if self.source_refs:
                data["source_refs"] = list(self.source_refs)
            if self.correction is not None:
                data["correction"] = self.correction.to_dict()
            return data

        if self.entry_schema == "watching":
            data = {
                "id": self.id,
                "text": self.text,
                "evidence": "READ",
                "status": self.status,
                "source_url": self.source_url or "",
                "video_id": self.video_id or "",
                "title": self.title or "",
                "companion_take": self.companion_take or "",
                "share_worthy": bool(self.share_worthy),
                "timestamp_utc": self.timestamp_utc or "",
                "shared_in_reachout_at": self.shared_in_reachout_at,
                "origin": self.origin or "waking_chat",
                "human_reviewed": bool(self.human_reviewed),
            }
            if self.processing_mode is not None:
                data["processing_mode"] = self.processing_mode
            if self.clip_window is not None:
                data["clip_window"] = dict(self.clip_window)
            if self.question_asked is not None:
                data["question_asked"] = self.question_asked
            if self.watch_thoughts:
                data["watch_thoughts"] = [dict(t) for t in self.watch_thoughts]
            if self.web_tainted is True:
                data["web_tainted"] = True
                data["taint_sources"] = list(self.taint_sources)
            elif self.web_tainted is False:
                data["web_tainted"] = False
                data["taint_sources"] = []
            if self.receipt_id is not None:
                data["receipt_id"] = self.receipt_id
            if self.receipt_kind is not None:
                data["receipt_kind"] = self.receipt_kind
            if self.content_sha256 is not None:
                data["content_sha256"] = self.content_sha256
            if self.retrieved_chars is not None:
                data["retrieved_chars"] = int(self.retrieved_chars)
            if self.stored_chars is not None:
                data["stored_chars"] = int(self.stored_chars)
            if self.read_ranges:
                data["read_ranges"] = [[int(lo), int(hi)] for lo, hi in self.read_ranges]
            if self.receipt_truncated:
                data["receipt_truncated"] = True
            if self.receipt_evicted:
                data["receipt_evicted"] = True
                if self.receipt_evicted_at_utc:
                    data["receipt_evicted_at_utc"] = self.receipt_evicted_at_utc
            if self.date is not None:
                data["date"] = self.date
            if self.topic is not None:
                data["topic"] = self.topic
            if self.source_refs:
                data["source_refs"] = list(self.source_refs)
            if self.correction is not None:
                data["correction"] = self.correction.to_dict()
            return data

        data = {
            "id": self.id,
            "text": self.text,
            "evidence": self.evidence,
            "status": self.status,
        }
        if self.date is not None:
            data["date"] = self.date
        if self.topic is not None:
            data["topic"] = self.topic
        if self.user is not None:
            data["user"] = self.user
        if self.source_refs:
            data["source_refs"] = list(self.source_refs)
        if self.old_view is not None:
            data["old_view"] = self.old_view
        if self.new_view is not None:
            data["new_view"] = self.new_view
        if self.what_moved_me is not None:
            data["what_moved_me"] = self.what_moved_me
        if self.supersedes_position_id is not None:
            data["supersedes_position_id"] = self.supersedes_position_id
        if self.trigger_type is not None:
            data["trigger_type"] = self.trigger_type
        if self.behavioral_triggers:
            data["behavioral_triggers"] = list(self.behavioral_triggers)
        if self.provenance:
            data["provenance"] = dict(self.provenance)
        if self.correction is not None:
            data["correction"] = self.correction.to_dict()
        return data


@dataclass(frozen=True)
class LibraryBlock:
    id: str
    summary: str
    cross_links: tuple[str, ...]
    claims: tuple[Claim, ...]
    path: Path | None = None
    entry_schema: str = DEFAULT_ENTRY_SCHEMA
    rules: tuple[str, ...] = ()
    cues: tuple[str, ...] | None = None
    summary_reviewed_on: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "summary": self.summary,
        }
        if self.summary_reviewed_on is not None:
            out["summary_reviewed_on"] = self.summary_reviewed_on
        if self.entry_schema != DEFAULT_ENTRY_SCHEMA:
            out["entry_schema"] = self.entry_schema
        if self.rules:
            out["rules"] = list(self.rules)
        if self.cues is not None:
            out["cues"] = list(self.cues)
        out["cross_links"] = list(self.cross_links)
        out["claims"] = [c.to_dict() for c in self.claims]
        return out


def resolve_library_dir(library_dir: str | Path | None = None) -> Path:
    if library_dir is not None:
        return Path(library_dir)
    return get_data_dir() / "library"


STARTER_BLOCK_IDS: tuple[str, ...] = (
    "human",
    "project",
    "mistakes",
    "interests",
    "origin",
    "cosmology",
    "positions",
    "threads",
    "beliefs",
    "wants",
    "questions",
    "regrets",
    "changes",
)


def materialize_starter_library(
    dest_dir: str | Path,
    *,
    src_dir: str | Path | None = None,
) -> Path:
    """Copy starter Tier 2 JSON blocks into `dest_dir`, preferring `*.example.json` templates."""
    source_base = resolve_library_dir(src_dir)
    target_base = Path(dest_dir)
    target_base.mkdir(parents=True, exist_ok=True)
    for block_id in STARTER_BLOCK_IDS:
        ex_path = source_base / f"{block_id}.example.json"
        live_path = source_base / f"{block_id}.json"
        src_path = ex_path if ex_path.is_file() else live_path
        if src_path.is_file():
            (target_base / f"{block_id}.json").write_text(
                src_path.read_text(encoding="utf-8"),
                encoding="utf-8",
            )
    (target_base / "people").mkdir(parents=True, exist_ok=True)
    return target_base


def is_valid_person_username(username: str) -> bool:
    return (
        isinstance(username, str)
        and ".." not in username
        and bool(PERSON_USERNAME_RE.fullmatch(username))
    )


def is_valid_person_block_id(block_id: str) -> bool:
    return (
        isinstance(block_id, str)
        and ".." not in block_id
        and bool(PERSON_BLOCK_ID_RE.fullmatch(block_id))
    )


def is_valid_block_id(block_id: str) -> bool:
    return isinstance(block_id, str) and (
        bool(BLOCK_ID_RE.fullmatch(block_id)) or is_valid_person_block_id(block_id)
    )


def normalize_block_id(raw: str) -> str | None:
    """Normalize a block slug or library path (`data/library/<id>.json`) to a canonical block ID."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned or ".." in cleaned.split("/"):
        return None
    candidate: str | None = None
    lower = cleaned.lower()
    if lower.startswith("data/library/") and lower.endswith(".json"):
        candidate = lower[len("data/library/") : -len(".json")]
    elif lower.startswith("library/") and lower.endswith(".json"):
        candidate = lower[len("library/") : -len(".json")]
    elif lower.startswith("library:"):
        candidate = lower[len("library:") :]
    elif lower.endswith(".json") and "/" not in lower:
        candidate = lower[: -len(".json")]
    else:
        candidate = lower
    if candidate and is_valid_block_id(candidate):
        return candidate
    return None


def _parse_iso_date(raw_val: Any, *, label: str) -> str:
    if not isinstance(raw_val, str) or not raw_val.strip():
        raise LibraryValidationError(f"{label} must be an ISO YYYY-MM-DD string")
    cleaned = raw_val.strip()
    try:
        dt.date.fromisoformat(cleaned)
    except ValueError as exc:
        raise LibraryValidationError(f"{label} has invalid ISO date {raw_val!r}") from exc
    return cleaned


def parse_library_block(
    raw: dict[str, Any],
    *,
    path: Path | None = None,
) -> LibraryBlock:
    if not isinstance(raw, dict):
        raise LibraryValidationError("library block must be a JSON object")

    block_id = raw.get("id")
    if not isinstance(block_id, str) or not is_valid_block_id(block_id):
        raise LibraryValidationError(f"invalid library block id: {block_id!r}")

    summary = raw.get("summary")
    if not isinstance(summary, str) or not summary.strip():
        raise LibraryValidationError(f"block {block_id!r} must have a non-empty summary")

    raw_summary_reviewed_on = raw.get("summary_reviewed_on")
    summary_reviewed_on: str | None = None
    if raw_summary_reviewed_on is not None and str(raw_summary_reviewed_on).strip():
        summary_reviewed_on = _parse_iso_date(
            raw_summary_reviewed_on,
            label=f"block {block_id!r} 'summary_reviewed_on'",
        )

    raw_schema = raw.get("entry_schema", DEFAULT_ENTRY_SCHEMA)
    if not isinstance(raw_schema, str) or raw_schema.strip().lower() not in VALID_ENTRY_SCHEMAS:
        raise LibraryValidationError(
            f"block {block_id!r} invalid entry_schema {raw_schema!r}; "
            f"expected one of {sorted(VALID_ENTRY_SCHEMAS)}"
        )
    entry_schema = raw_schema.strip().lower()

    raw_rules = raw.get("rules", [])
    if not isinstance(raw_rules, list) or not all(
        isinstance(r, str) and r.strip() for r in raw_rules
    ):
        raise LibraryValidationError(
            f"block {block_id!r} 'rules' must be a list of non-empty strings"
        )
    rules_tuple = tuple(r.strip() for r in raw_rules)

    for bad_cue_key in ("cue", "cue_words", "cue_phrases"):
        if bad_cue_key in raw:
            raise LibraryValidationError(
                f"block {block_id!r} uses unsupported key {bad_cue_key!r}; "
                "use 'cues' (list of non-empty strings, or [] to disable routing)"
            )

    cues_tuple: tuple[str, ...] | None = None
    if "cues" in raw and raw["cues"] is not None:
        raw_cues = raw["cues"]
        if not isinstance(raw_cues, list):
            raise LibraryValidationError(
                f"block {block_id!r} 'cues' must be a list of non-empty strings (or [] to disable routing)"
            )
        cleaned_cues: list[str] = []
        seen_cues: set[str] = set()
        for c_idx, raw_c in enumerate(raw_cues):
            if not isinstance(raw_c, str):
                raise LibraryValidationError(
                    f"block {block_id!r} 'cues[{c_idx}]' must be a string"
                )
            val = " ".join(raw_c.replace(",", " ").replace("|", " ").split()).strip()
            if not val:
                raise LibraryValidationError(
                    f"block {block_id!r} 'cues[{c_idx}]' must be a non-empty string"
                )
            key = val.lower()
            if key not in seen_cues:
                seen_cues.add(key)
                cleaned_cues.append(val)
        cues_tuple = tuple(cleaned_cues)

    raw_links = raw.get("cross_links", [])
    if not isinstance(raw_links, list) or not all(isinstance(x, str) for x in raw_links):
        raise LibraryValidationError(f"block {block_id!r} 'cross_links' must be a list of strings")

    raw_claims = raw.get("claims", [])
    if not isinstance(raw_claims, list):
        raise LibraryValidationError(f"block {block_id!r} 'claims' must be a list")

    claims: list[Claim] = []
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw_claims):
        if not isinstance(item, dict):
            raise LibraryValidationError(f"block {block_id!r} claim #{idx} must be an object")

        cid = item.get("id")
        if not isinstance(cid, str) or not cid.strip():
            raise LibraryValidationError(f"block {block_id!r} claim #{idx} missing id")
        cid = cid.strip()
        if cid in seen_ids:
            raise LibraryValidationError(f"block {block_id!r} duplicate claim id {cid!r}")
        seen_ids.add(cid)

        text = item.get("text")
        if not isinstance(text, str) or not text.strip():
            raise LibraryValidationError(f"block {block_id!r} claim {cid!r} missing text")

        raw_topic = item.get("topic")
        topic_val: str | None = None
        if raw_topic is not None:
            if not isinstance(raw_topic, str) or not TOPIC_SLUG_RE.fullmatch(raw_topic.strip()):
                raise LibraryValidationError(
                    f"block {block_id!r} claim {cid!r} invalid topic slug {raw_topic!r}"
                )
            topic_val = raw_topic.strip()

        raw_user = item.get("user")
        user_val: str | None = None
        if raw_user is not None:
            if not isinstance(raw_user, str) or not raw_user.strip():
                raise LibraryValidationError(
                    f"block {block_id!r} claim {cid!r} invalid user {raw_user!r}"
                )
            norm_user = raw_user.strip().lower()
            if norm_user != "any" and not is_valid_person_username(norm_user):
                raise LibraryValidationError(
                    f"block {block_id!r} claim {cid!r} invalid user {raw_user!r}"
                )
            user_val = norm_user

        raw_refs = item.get("source_refs")
        refs_val: tuple[str, ...] = ()
        if raw_refs is not None:
            if not isinstance(raw_refs, list) or not all(
                isinstance(r, str) and r.strip() for r in raw_refs
            ):
                raise LibraryValidationError(
                    f"block {block_id!r} claim {cid!r} 'source_refs' must be a list of non-empty strings"
                )
            refs_val = tuple(dict.fromkeys(r.strip() for r in raw_refs))

        if entry_schema == "belief":
            if "evidence" in item:
                raise LibraryValidationError(
                    f"block {block_id!r} belief {cid!r} forbids the 'evidence' field: "
                    "chosen beliefs are grounded in conduct, not evidential provenance "
                    "(use 'chosen_on' and 'reaffirmed_on')"
                )
            status = item.get("status", "active")
            if status not in VALID_STATUSES:
                raise LibraryValidationError(
                    f"block {block_id!r} belief {cid!r} invalid status {status!r}; "
                    f"expected one of {sorted(VALID_STATUSES)}"
                )
            chosen_on = _parse_iso_date(
                item.get("chosen_on"),
                label=f"block {block_id!r} belief {cid!r} 'chosen_on'",
            )
            commits_to = item.get("commits_to")
            if not isinstance(commits_to, str) or not commits_to.strip():
                raise LibraryValidationError(
                    f"block {block_id!r} belief {cid!r} requires non-empty 'commits_to'"
                )
            abandonment_condition = item.get("abandonment_condition")
            if not isinstance(abandonment_condition, str) or not abandonment_condition.strip():
                raise LibraryValidationError(
                    f"block {block_id!r} belief {cid!r} requires non-empty 'abandonment_condition'"
                )
            raw_reaffirmed = item.get("reaffirmed_on", [])
            if raw_reaffirmed is None:
                raw_reaffirmed = []
            if not isinstance(raw_reaffirmed, list):
                raise LibraryValidationError(
                    f"block {block_id!r} belief {cid!r} 'reaffirmed_on' must be a list of ISO dates"
                )
            reaffirmed_dates: list[str] = []
            seen_dates: set[str] = set()
            for r_idx, raw_d in enumerate(raw_reaffirmed):
                d_val = _parse_iso_date(
                    raw_d,
                    label=f"block {block_id!r} belief {cid!r} 'reaffirmed_on[{r_idx}]'",
                )
                if d_val not in seen_dates:
                    seen_dates.add(d_val)
                    reaffirmed_dates.append(d_val)

            claims.append(
                Claim(
                    id=cid,
                    text=text.strip(),
                    evidence=None,
                    status=status,
                    correction=None,
                    date=chosen_on,
                    topic=topic_val,
                    source_refs=refs_val,
                    entry_schema="belief",
                    chosen_on=chosen_on,
                    reaffirmed_on=tuple(reaffirmed_dates),
                    commits_to=commits_to.strip(),
                    abandonment_condition=abandonment_condition.strip(),
                    provenance=(dict(item["provenance"]) if isinstance(item.get("provenance"), dict) else None),
                )
            )
            continue

        if entry_schema == "reading":
            evidence = item.get("evidence")
            if evidence != "READ":
                raise LibraryValidationError(
                    f"block {block_id!r} reading entry {cid!r} MUST have evidence='READ', got {evidence!r}"
                )
            status = item.get("status", "active")
            if status not in VALID_STATUSES:
                raise LibraryValidationError(
                    f"block {block_id!r} reading entry {cid!r} invalid status {status!r}"
                )
            activity_kind = str(item.get("activity_kind") or "").strip().lower()
            if activity_kind not in VALID_READING_ACTIVITY_KINDS:
                raise LibraryValidationError(
                    f"block {block_id!r} reading entry {cid!r} invalid activity_kind {activity_kind!r}; "
                    f"expected one of {sorted(VALID_READING_ACTIVITY_KINDS)}"
                )
            source_url = str(item.get("source_url") or "").strip()
            if not (source_url.startswith("http://") or source_url.startswith("https://")):
                raise LibraryValidationError(
                    f"block {block_id!r} reading entry {cid!r} requires an http(s) 'source_url'"
                )
            title = str(item.get("title") or "").strip()
            if not title:
                raise LibraryValidationError(
                    f"block {block_id!r} reading entry {cid!r} requires a non-empty 'title'"
                )
            companion_take = item.get("companion_take", "")
            if not isinstance(companion_take, str):
                raise LibraryValidationError(
                    f"block {block_id!r} reading entry {cid!r} 'companion_take' must be a string"
                )
            share_worthy = item.get("share_worthy", False)
            if not isinstance(share_worthy, bool):
                raise LibraryValidationError(
                    f"block {block_id!r} reading entry {cid!r} 'share_worthy' must be a boolean"
                )
            timestamp_utc = str(item.get("timestamp_utc") or "").strip()
            if not timestamp_utc:
                raise LibraryValidationError(
                    f"block {block_id!r} reading entry {cid!r} requires non-empty 'timestamp_utc'"
                )
            raw_shared_at = item.get("shared_in_reachout_at")
            shared_at_val: str | None = None
            if raw_shared_at is not None and str(raw_shared_at).strip():
                shared_at_val = str(raw_shared_at).strip()
            origin = str(item.get("origin") or "waking_chat").strip().lower()
            if origin not in VALID_READING_ORIGINS:
                raise LibraryValidationError(
                    f"block {block_id!r} reading entry {cid!r} invalid origin {origin!r}; "
                    f"expected one of {sorted(VALID_READING_ORIGINS)}"
                )
            human_reviewed = item.get("human_reviewed", False)
            if not isinstance(human_reviewed, bool):
                raise LibraryValidationError(
                    f"block {block_id!r} reading entry {cid!r} 'human_reviewed' must be a boolean"
                )
            raw_date = item.get("date")
            date_val_r: str | None = (
                _parse_iso_date(raw_date, label=f"block {block_id!r} reading {cid!r} 'date'")
                if raw_date is not None
                else timestamp_utc[:10]
            )
            raw_wt = item.get("web_tainted")
            wt_val: bool | None = raw_wt if isinstance(raw_wt, bool) else None
            raw_tsrc = item.get("taint_sources")
            tsrc_val: tuple[str, ...] = (
                tuple(str(s).strip() for s in raw_tsrc if str(s).strip())
                if isinstance(raw_tsrc, list)
                else ()
            )
            raw_rid = item.get("receipt_id")
            rid_val = str(raw_rid).strip() if raw_rid is not None and str(raw_rid).strip() else None
            raw_rkind = item.get("receipt_kind")
            rkind_val = str(raw_rkind).strip() if raw_rkind is not None and str(raw_rkind).strip() else None
            raw_sha = item.get("content_sha256")
            sha_val = str(raw_sha).strip() if raw_sha is not None and str(raw_sha).strip() else None
            raw_ret_ch = item.get("retrieved_chars")
            ret_ch_val = (
                max(0, int(raw_ret_ch))
                if raw_ret_ch is not None and not isinstance(raw_ret_ch, bool)
                else None
            )
            raw_sto_ch = item.get("stored_chars")
            sto_ch_val = (
                max(0, int(raw_sto_ch))
                if raw_sto_ch is not None and not isinstance(raw_sto_ch, bool)
                else None
            )
            raw_ranges = item.get("read_ranges")
            ranges_val: tuple[tuple[int, int], ...] = ()
            if isinstance(raw_ranges, list):
                parsed_r: list[tuple[int, int]] = []
                for pair in raw_ranges:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        try:
                            lo, hi = max(0, int(pair[0])), max(0, int(pair[1]))
                            if hi > lo:
                                parsed_r.append((lo, hi))
                        except (TypeError, ValueError):
                            pass
                ranges_val = tuple(parsed_r)
            r_trunc = bool(item.get("receipt_truncated", False))
            r_evict = bool(item.get("receipt_evicted", False))
            raw_ev_at = item.get("receipt_evicted_at_utc")
            r_ev_at = str(raw_ev_at).strip() if raw_ev_at is not None and str(raw_ev_at).strip() else None
            claims.append(
                Claim(
                    id=cid,
                    text=text.strip(),
                    evidence="READ",
                    status=status,
                    correction=None,
                    date=date_val_r,
                    topic=topic_val,
                    source_refs=refs_val,
                    entry_schema="reading",
                    activity_kind=activity_kind,
                    source_url=source_url,
                    title=title,
                    companion_take=companion_take.strip(),
                    share_worthy=share_worthy,
                    timestamp_utc=timestamp_utc,
                    shared_in_reachout_at=shared_at_val,
                    origin=origin,
                    human_reviewed=human_reviewed,
                    web_tainted=wt_val,
                    taint_sources=tsrc_val,
                    receipt_id=rid_val,
                    receipt_kind=rkind_val,
                    content_sha256=sha_val,
                    retrieved_chars=ret_ch_val,
                    stored_chars=sto_ch_val,
                    read_ranges=ranges_val,
                    receipt_truncated=r_trunc,
                    receipt_evicted=r_evict,
                    receipt_evicted_at_utc=r_ev_at,
                )
            )
            continue

        if entry_schema == "watching":
            evidence = item.get("evidence")
            if evidence != "READ":
                raise LibraryValidationError(
                    f"block {block_id!r} watching entry {cid!r} MUST have evidence='READ', got {evidence!r}"
                )
            status = item.get("status", "active")
            if status not in VALID_STATUSES:
                raise LibraryValidationError(
                    f"block {block_id!r} watching entry {cid!r} invalid status {status!r}"
                )
            source_url = str(item.get("source_url") or "").strip()
            if not (source_url.startswith("http://") or source_url.startswith("https://")):
                raise LibraryValidationError(
                    f"block {block_id!r} watching entry {cid!r} requires an http(s) 'source_url'"
                )
            video_id = str(item.get("video_id") or "").strip()
            if not video_id:
                raise LibraryValidationError(
                    f"block {block_id!r} watching entry {cid!r} requires a non-empty 'video_id'"
                )
            title = str(item.get("title") or "").strip()
            if not title:
                raise LibraryValidationError(
                    f"block {block_id!r} watching entry {cid!r} requires a non-empty 'title'"
                )
            companion_take = item.get("companion_take", "")
            if not isinstance(companion_take, str):
                raise LibraryValidationError(
                    f"block {block_id!r} watching entry {cid!r} 'companion_take' must be a string"
                )
            share_worthy = item.get("share_worthy", False)
            if not isinstance(share_worthy, bool):
                raise LibraryValidationError(
                    f"block {block_id!r} watching entry {cid!r} 'share_worthy' must be a boolean"
                )
            timestamp_utc = str(item.get("timestamp_utc") or "").strip()
            if not timestamp_utc:
                raise LibraryValidationError(
                    f"block {block_id!r} watching entry {cid!r} requires non-empty 'timestamp_utc'"
                )
            raw_shared_at = item.get("shared_in_reachout_at")
            shared_at_val_w: str | None = None
            if raw_shared_at is not None and str(raw_shared_at).strip():
                shared_at_val_w = str(raw_shared_at).strip()
            origin_w = str(item.get("origin") or "waking_chat").strip().lower()
            if origin_w not in VALID_READING_ORIGINS:
                raise LibraryValidationError(
                    f"block {block_id!r} watching entry {cid!r} invalid origin {origin_w!r}; "
                    f"expected one of {sorted(VALID_READING_ORIGINS)}"
                )
            human_reviewed_w = item.get("human_reviewed", False)
            if not isinstance(human_reviewed_w, bool):
                raise LibraryValidationError(
                    f"block {block_id!r} watching entry {cid!r} 'human_reviewed' must be a boolean"
                )
            raw_date_w = item.get("date")
            date_val_w: str | None = (
                _parse_iso_date(raw_date_w, label=f"block {block_id!r} watching {cid!r} 'date'")
                if raw_date_w is not None
                else timestamp_utc[:10]
            )
            raw_wt_w = item.get("web_tainted")
            wt_val_w: bool | None = raw_wt_w if isinstance(raw_wt_w, bool) else None
            raw_tsrc_w = item.get("taint_sources")
            tsrc_val_w: tuple[str, ...] = (
                tuple(str(s).strip() for s in raw_tsrc_w if str(s).strip())
                if isinstance(raw_tsrc_w, list)
                else ()
            )
            raw_rid_w = item.get("receipt_id")
            rid_val_w = str(raw_rid_w).strip() if raw_rid_w is not None and str(raw_rid_w).strip() else None
            raw_rkind_w = item.get("receipt_kind")
            rkind_val_w = (
                str(raw_rkind_w).strip()
                if raw_rkind_w is not None and str(raw_rkind_w).strip()
                else None
            )
            raw_sha_w = item.get("content_sha256")
            sha_val_w = str(raw_sha_w).strip() if raw_sha_w is not None and str(raw_sha_w).strip() else None
            raw_ret_w = item.get("retrieved_chars")
            ret_val_w = (
                max(0, int(raw_ret_w))
                if raw_ret_w is not None and not isinstance(raw_ret_w, bool)
                else None
            )
            raw_sto_w = item.get("stored_chars")
            sto_val_w = (
                max(0, int(raw_sto_w))
                if raw_sto_w is not None and not isinstance(raw_sto_w, bool)
                else None
            )
            raw_ranges_w = item.get("read_ranges")
            ranges_val_w: tuple[tuple[int, int], ...] = ()
            if isinstance(raw_ranges_w, list):
                parsed_rw: list[tuple[int, int]] = []
                for pair in raw_ranges_w:
                    if isinstance(pair, (list, tuple)) and len(pair) == 2:
                        try:
                            lo, hi = max(0, int(pair[0])), max(0, int(pair[1]))
                            if hi > lo:
                                parsed_rw.append((lo, hi))
                        except (TypeError, ValueError):
                            pass
                ranges_val_w = tuple(parsed_rw)
            r_trunc_w = bool(item.get("receipt_truncated", False))
            r_evict_w = bool(item.get("receipt_evicted", False))
            raw_ev_at_w = item.get("receipt_evicted_at_utc")
            r_ev_at_w = (
                str(raw_ev_at_w).strip()
                if raw_ev_at_w is not None and str(raw_ev_at_w).strip()
                else None
            )
            raw_pmode = item.get("processing_mode")
            pmode_val = str(raw_pmode).strip().lower() if raw_pmode is not None and str(raw_pmode).strip() else None
            raw_clip = item.get("clip_window")
            clip_val = dict(raw_clip) if isinstance(raw_clip, dict) and raw_clip else None
            raw_q = item.get("question_asked")
            q_val = str(raw_q).strip() if raw_q is not None and str(raw_q).strip() else None
            raw_wt_list = item.get("watch_thoughts")
            wt_parsed: list[dict[str, Any]] = []
            if isinstance(raw_wt_list, list):
                for wt_item in raw_wt_list:
                    if not isinstance(wt_item, dict):
                        continue
                    wt_tid = str(wt_item.get("turn_id") or "").strip()
                    if not wt_tid:
                        continue
                    clean_wt: dict[str, Any] = {"turn_id": wt_tid}
                    if str(wt_item.get("timestamp_utc") or "").strip():
                        clean_wt["timestamp_utc"] = str(wt_item["timestamp_utc"]).strip()
                    if str(wt_item.get("watch_mode") or "").strip():
                        clean_wt["watch_mode"] = str(wt_item["watch_mode"]).strip().lower()
                    if str(wt_item.get("model") or "").strip():
                        clean_wt["model"] = str(wt_item["model"]).strip()
                    if isinstance(wt_item.get("clip_window"), dict) and wt_item["clip_window"]:
                        clean_wt["clip_window"] = dict(wt_item["clip_window"])
                    wt_parsed.append(clean_wt)
            watch_thoughts_val = tuple(wt_parsed)
            claims.append(
                Claim(
                    id=cid,
                    text=text.strip(),
                    evidence="READ",
                    status=status,
                    correction=None,
                    date=date_val_w,
                    topic=topic_val,
                    source_refs=refs_val,
                    entry_schema="watching",
                    source_url=source_url,
                    video_id=video_id,
                    title=title,
                    companion_take=companion_take.strip(),
                    share_worthy=share_worthy,
                    timestamp_utc=timestamp_utc,
                    shared_in_reachout_at=shared_at_val_w,
                    origin=origin_w,
                    human_reviewed=human_reviewed_w,
                    web_tainted=wt_val_w,
                    taint_sources=tsrc_val_w,
                    receipt_id=rid_val_w,
                    receipt_kind=rkind_val_w,
                    content_sha256=sha_val_w,
                    retrieved_chars=ret_val_w,
                    stored_chars=sto_val_w,
                    read_ranges=ranges_val_w,
                    receipt_truncated=r_trunc_w,
                    receipt_evicted=r_evict_w,
                    receipt_evicted_at_utc=r_ev_at_w,
                    processing_mode=pmode_val,
                    clip_window=clip_val,
                    question_asked=q_val,
                    watch_thoughts=watch_thoughts_val,
                )
            )
            continue

        evidence = item.get("evidence")
        if evidence not in VALID_EVIDENCE:
            raise LibraryValidationError(
                f"block {block_id!r} claim {cid!r} invalid evidence {evidence!r}; "
                f"expected one of {sorted(VALID_EVIDENCE)}"
            )

        status = item.get("status")
        if status not in VALID_STATUSES:
            raise LibraryValidationError(
                f"block {block_id!r} claim {cid!r} invalid status {status!r}; "
                f"expected one of {sorted(VALID_STATUSES)}"
            )

        correction_obj: InlineCorrection | None = None
        raw_corr = item.get("correction")
        if status == "corrected" and raw_corr is None:
            raise LibraryValidationError(
                f"block {block_id!r} claim {cid!r} has status='corrected' "
                "but is missing its inline 'correction' object"
            )
        if raw_corr is not None:
            if not isinstance(raw_corr, dict):
                raise LibraryValidationError(
                    f"block {block_id!r} claim {cid!r} 'correction' must be an object"
                )
            corr_text = raw_corr.get("text")
            supersedes = raw_corr.get("supersedes")
            authoritative = raw_corr.get("authoritative")
            if not isinstance(corr_text, str) or not corr_text.strip():
                raise LibraryValidationError(
                    f"block {block_id!r} claim {cid!r} correction missing text"
                )
            if supersedes != cid:
                raise LibraryValidationError(
                    f"block {block_id!r} claim {cid!r} correction.supersedes "
                    f"({supersedes!r}) must match claim id {cid!r}"
                )
            if not isinstance(authoritative, bool):
                raise LibraryValidationError(
                    f"block {block_id!r} claim {cid!r} correction.authoritative must be boolean"
                )
            correction_obj = InlineCorrection(
                text=corr_text.strip(),
                supersedes=supersedes,
                authoritative=authoritative,
            )

        raw_date = item.get("date")
        date_val: str | None = None
        if raw_date is not None:
            date_val = _parse_iso_date(
                raw_date,
                label=f"block {block_id!r} claim {cid!r} 'date'",
            )

        # Retired `context_words` field is explicitly forbidden on every claim.
        if "context_words" in item:
            raise LibraryValidationError(
                f"block {block_id!r} claim {cid!r} forbids retired field 'context_words'; "
                "use 'trigger_type' ('topical'|'behavioral') and 'behavioral_triggers' instead"
            )

        def _parse_opt_nonempty_str(field_name: str) -> str | None:
            raw_v = item.get(field_name)
            if raw_v is None:
                return None
            if not isinstance(raw_v, str) or not raw_v.strip():
                raise LibraryValidationError(
                    f"block {block_id!r} claim {cid!r} '{field_name}' must be a non-empty string"
                )
            return raw_v.strip()

        old_view_val = _parse_opt_nonempty_str("old_view")
        new_view_val = _parse_opt_nonempty_str("new_view")
        what_moved_me_val = _parse_opt_nonempty_str("what_moved_me")
        supersedes_pos_val = _parse_opt_nonempty_str("supersedes_position_id")

        if block_id == "changes":
            if old_view_val is None or new_view_val is None or what_moved_me_val is None:
                raise LibraryValidationError(
                    f"block 'changes' claim {cid!r} requires non-empty 'old_view', "
                    "'new_view', and 'what_moved_me'"
                )

        raw_trigger_type = item.get("trigger_type")
        trigger_type_val: str | None = None
        if raw_trigger_type is not None:
            if (
                not isinstance(raw_trigger_type, str)
                or raw_trigger_type.strip().lower() not in VALID_MISTAKE_TRIGGER_TYPES
            ):
                raise LibraryValidationError(
                    f"block {block_id!r} claim {cid!r} invalid 'trigger_type' {raw_trigger_type!r}; "
                    f"expected one of {sorted(VALID_MISTAKE_TRIGGER_TYPES)}"
                )
            trigger_type_val = raw_trigger_type.strip().lower()

        raw_btriggers = item.get("behavioral_triggers")
        btriggers_val: tuple[str, ...] = ()
        if raw_btriggers is not None:
            if not isinstance(raw_btriggers, list):
                raise LibraryValidationError(
                    f"block {block_id!r} claim {cid!r} 'behavioral_triggers' must be a list of trigger slugs"
                )
            cleaned_bt: list[str] = []
            seen_bt: set[str] = set()
            for b_idx, raw_bt in enumerate(raw_btriggers):
                if not isinstance(raw_bt, str) or not BEHAVIORAL_TRIGGER_RE.fullmatch(
                    raw_bt.strip().lower()
                ):
                    raise LibraryValidationError(
                        f"block {block_id!r} claim {cid!r} invalid behavioral_triggers[{b_idx}] {raw_bt!r}"
                    )
                slug = raw_bt.strip().lower()
                if slug not in seen_bt:
                    seen_bt.add(slug)
                    cleaned_bt.append(slug)
            btriggers_val = tuple(cleaned_bt)

        if btriggers_val and trigger_type_val == "topical":
            raise LibraryValidationError(
                f"block {block_id!r} claim {cid!r} cannot set 'behavioral_triggers' when trigger_type='topical'"
            )
        if trigger_type_val == "behavioral" and not btriggers_val:
            raise LibraryValidationError(
                f"block {block_id!r} claim {cid!r} with trigger_type='behavioral' requires at least one entry in 'behavioral_triggers'"
            )
        if btriggers_val and trigger_type_val is None:
            raise LibraryValidationError(
                f"block {block_id!r} claim {cid!r} sets 'behavioral_triggers' without trigger_type='behavioral'"
            )

        claims.append(
            Claim(
                id=cid,
                text=text.strip(),
                evidence=evidence,
                status=status,
                correction=correction_obj,
                date=date_val,
                topic=topic_val,
                user=user_val,
                source_refs=refs_val,
                entry_schema="claim",
                old_view=old_view_val,
                new_view=new_view_val,
                what_moved_me=what_moved_me_val,
                supersedes_position_id=supersedes_pos_val,
                trigger_type=trigger_type_val,
                behavioral_triggers=btriggers_val,
                provenance=(dict(item["provenance"]) if isinstance(item.get("provenance"), dict) else None),
            )
        )

    return LibraryBlock(
        id=block_id,
        summary=summary.strip(),
        cross_links=tuple(raw_links),
        claims=tuple(claims),
        path=path,
        entry_schema=entry_schema,
        rules=rules_tuple,
        cues=cues_tuple,
        summary_reviewed_on=summary_reviewed_on,
    )


def load_library_block(
    block_id: str,
    *,
    library_dir: str | Path | None = None,
) -> LibraryBlock | None:
    """Load and validate a single Tier 2 block by ID or library path, safely preventing path traversal."""
    norm_id = normalize_block_id(block_id)
    if norm_id is None:
        return None
    base_dir = resolve_library_dir(library_dir).resolve()
    if is_valid_person_block_id(norm_id):
        username = norm_id.split("/", 1)[1]
        people_dir = (base_dir / "people").resolve()
        if people_dir.parent != base_dir:
            return None
        target = (people_dir / f"{username}.json").resolve()
        if target.parent != people_dir or not target.is_file():
            return None
    else:
        target = (base_dir / f"{norm_id}.json").resolve()
        if target.parent != base_dir or not target.is_file():
            example_target = (base_dir / f"{norm_id}.example.json").resolve()
            if example_target.parent != base_dir or not example_target.is_file():
                return None
            target = example_target
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise LibraryValidationError(f"failed to parse {target}: {exc}") from exc
    block = parse_library_block(raw, path=target)
    if block.id != norm_id:
        raise LibraryValidationError(
            f"file {target.name} declares block id {block.id!r} != {norm_id!r}"
        )
    return block


def list_library_blocks(
    *,
    library_dir: str | Path | None = None,
    include_people: bool = True,
) -> list[LibraryBlock]:
    """Load all Tier 2 JSON blocks sorted by filename (including `people/*.json`)."""
    base_dir = resolve_library_dir(library_dir)
    if not base_dir.is_dir():
        return []
    blocks: list[LibraryBlock] = []
    seen_ids: set[str] = set()
    example_files: list[Path] = []
    for file_path in sorted(base_dir.glob("*.json")):
        if file_path.name.endswith(".example.json"):
            example_files.append(file_path)
            continue
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        blk = parse_library_block(raw, path=file_path)
        blocks.append(blk)
        seen_ids.add(blk.id)
    for file_path in example_files:
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        blk = parse_library_block(raw, path=file_path)
        if blk.id not in seen_ids:
            blocks.append(blk)
            seen_ids.add(blk.id)
    if include_people:
        people_dir = base_dir / "people"
        if people_dir.is_dir():
            for file_path in sorted(people_dir.glob("*.json")):
                if file_path.name.endswith(".example.json"):
                    continue
                raw = json.loads(file_path.read_text(encoding="utf-8"))
                blocks.append(parse_library_block(raw, path=file_path))
    blocks.sort(key=lambda b: b.id)
    return blocks


def list_library_blocks_safe(
    *,
    library_dir: str | Path | None = None,
    include_people: bool = True,
) -> tuple[list[LibraryBlock], list[dict[str, str]]]:
    """Load all valid Tier 2 blocks while recording per-file parse errors instead of aborting silently."""
    base_dir = resolve_library_dir(library_dir)
    if not base_dir.is_dir():
        return [], []
    blocks: list[LibraryBlock] = []
    errors: list[dict[str, str]] = []
    seen_ids: set[str] = set()
    example_files: list[Path] = []
    for file_path in sorted(base_dir.glob("*.json")):
        if file_path.name.endswith(".example.json"):
            example_files.append(file_path)
            continue
        try:
            raw = json.loads(file_path.read_text(encoding="utf-8"))
            blk = parse_library_block(raw, path=file_path)
            blocks.append(blk)
            seen_ids.add(blk.id)
        except Exception as exc:
            errors.append({"block_id": file_path.stem.lower(), "path": str(file_path), "error": str(exc)})
    for file_path in example_files:
        stem_id = file_path.name.removesuffix(".example.json").lower()
        if stem_id in seen_ids or any(e["block_id"] == stem_id for e in errors):
            continue
        try:
            raw = json.loads(file_path.read_text(encoding="utf-8"))
            blk = parse_library_block(raw, path=file_path)
            if blk.id not in seen_ids:
                blocks.append(blk)
                seen_ids.add(blk.id)
        except Exception as exc:
            errors.append({"block_id": stem_id, "path": str(file_path), "error": str(exc)})
    if include_people:
        people_dir = base_dir / "people"
        if people_dir.is_dir():
            for file_path in sorted(people_dir.glob("*.json")):
                if file_path.name.endswith(".example.json"):
                    continue
                person_bid = f"people/{file_path.stem.lower()}"
                try:
                    raw = json.loads(file_path.read_text(encoding="utf-8"))
                    blocks.append(parse_library_block(raw, path=file_path))
                except Exception as exc:
                    errors.append({"block_id": person_bid, "path": str(file_path), "error": str(exc)})
    blocks.sort(key=lambda b: b.id)
    return blocks, errors


def _format_claim_meta(claim: Claim) -> str:
    if claim.entry_schema == "belief":
        parts = [claim.id, f"chosen:{claim.chosen_on or ''}", claim.status]
        if claim.reaffirmed_on:
            parts.append("reaffirmed:" + ",".join(claim.reaffirmed_on))
        if claim.topic:
            parts.append(f"topic:{claim.topic}")
        if claim.source_refs:
            parts.append("refs:" + ",".join(claim.source_refs))
        return " | ".join(parts)

    if claim.entry_schema == "reading":
        parts = [
            claim.id,
            "READ",
            claim.activity_kind or "article",
            claim.timestamp_utc or (claim.date or ""),
            f"origin:{claim.origin}",
            f"reviewed:{'yes' if claim.human_reviewed else 'no'}",
        ]
        if claim.share_worthy:
            parts.append("share_worthy")
        if claim.shared_in_reachout_at:
            parts.append(f"shared:{claim.shared_in_reachout_at}")
        if claim.web_tainted is True:
            parts.append("external_input_turn")
        if claim.receipt_id:
            if claim.receipt_evicted:
                parts.append(f"receipt:{claim.receipt_id}(evicted:{claim.receipt_evicted_at_utc or 'yes'})")
            elif claim.retrieved_chars is not None:
                rng_txt = ""
                if claim.read_ranges:
                    seen_chars = sum(hi - lo for lo, hi in claim.read_ranges)
                    rng_txt = f",{seen_chars}/{claim.retrieved_chars}ch"
                else:
                    rng_txt = f",{claim.retrieved_chars}ch"
                parts.append(f"receipt:{claim.receipt_id}{rng_txt}")
            else:
                parts.append(f"receipt:{claim.receipt_id}")
        return " | ".join(p for p in parts if p)

    if claim.entry_schema == "watching":
        parts = [
            claim.id,
            "READ",
            f"video:{claim.video_id or ''}",
            f"mode:{claim.processing_mode or 'static'}",
            claim.timestamp_utc or (claim.date or ""),
            f"origin:{claim.origin}",
        ]
        if claim.clip_window:
            st = claim.clip_window.get("start_offset", "0s")
            en = claim.clip_window.get("end_offset", "end")
            parts.append(f"clip:{st}..{en}")
        if claim.share_worthy:
            parts.append("share_worthy")
        if claim.web_tainted is True:
            parts.append("external_input_turn")
        if claim.receipt_id:
            if claim.receipt_evicted:
                parts.append(f"receipt:{claim.receipt_id}(evicted:{claim.receipt_evicted_at_utc or 'yes'})")
            elif claim.retrieved_chars is not None:
                trunc_flag = ",truncated" if claim.receipt_truncated else ""
                parts.append(f"receipt:{claim.receipt_id},{claim.retrieved_chars}ch{trunc_flag}")
            else:
                parts.append(f"receipt:{claim.receipt_id}")
        if claim.watch_thoughts:
            modes = [
                str(t.get("watch_mode") or "watch")
                for t in claim.watch_thoughts
                if isinstance(t, dict)
            ]
            mode_tag = f"({','.join(modes)})" if modes else ""
            parts.append(f"thinking_traces:{len(claim.watch_thoughts)}{mode_tag}")
        return " | ".join(p for p in parts if p)

    parts = [claim.id, str(claim.evidence or ""), claim.status]
    if claim.date:
        parts.append(claim.date)
    if claim.topic:
        parts.append(f"topic:{claim.topic}")
    if claim.user:
        parts.append(f"user:{claim.user}")
    if claim.trigger_type:
        parts.append(f"trigger:{claim.trigger_type}")
    if claim.behavioral_triggers:
        parts.append("watch:" + ",".join(claim.behavioral_triggers))
    if claim.source_refs:
        parts.append("refs:" + ",".join(claim.source_refs))
    return " | ".join(parts)


def _append_structured_claim_details(lines: list[str], claim: Claim) -> None:
    if claim.entry_schema == "belief":
        if claim.commits_to:
            lines.append(f"  Commits to: {claim.commits_to}")
        if claim.abandonment_condition:
            lines.append(f"  Abandonment condition: {claim.abandonment_condition}")
        return
    if claim.old_view:
        lines.append(f"  Old view: {claim.old_view}")
    if claim.new_view:
        lines.append(f"  New view: {claim.new_view}")
    if claim.what_moved_me:
        lines.append(f"  What moved me: {claim.what_moved_me}")
    if claim.supersedes_position_id:
        lines.append(f"  Supersedes position: {claim.supersedes_position_id}")


def _claim_effective_iso_date(claim: Claim) -> str | None:
    """Return YYYY-MM-DD date for an active claim if available, else None."""
    for raw in (claim.date, claim.chosen_on, (claim.timestamp_utc or "")[:10]):
        s = str(raw or "").strip()
        if len(s) == 10:
            try:
                return _parse_iso_date(s, label="claim date")
            except LibraryValidationError:
                continue
    return None


def compute_summary_freshness(block: LibraryBlock) -> dict[str, Any]:
    """Mechanical count of active dated claims postdating `block.summary_reviewed_on` (`sug_d12715f7859f`)."""
    active = [c for c in block.claims if c.status == "active" and c.correction is None]
    dated: list[tuple[str, str]] = []
    for c in active:
        d = _claim_effective_iso_date(c)
        if d is not None:
            dated.append((d, c.id))
    dated.sort(key=lambda item: (item[0], item[1]), reverse=True)
    latest_date = dated[0][0] if dated else None
    if block.summary_reviewed_on:
        postdating = [cid for d, cid in dated if d > block.summary_reviewed_on]
    else:
        postdating = [cid for _, cid in dated]
    return {
        "summary_reviewed_on": block.summary_reviewed_on,
        "dated_active_count": len(dated),
        "latest_active_date": latest_date,
        "postdating_count": len(postdating),
        "postdating_claim_ids": tuple(postdating),
    }


def render_block_for_context(block: LibraryBlock) -> str:
    """Render a Tier 2 block for LLM context with inline corrections or belief commitments.

    Active claims render under `Current Claims:` (or `Current Beliefs:` for belief-schema
    blocks, newest-first when dated) and `corrected` claims render under
    `Superseded (historical):` with their authoritative correction right beside the
    original claim (Pattern §9).
    """
    lines = [
        f"LIBRARY BLOCK: {block.id}",
        f"Summary: {block.summary}",
    ]
    freshness = compute_summary_freshness(block)
    rev_on = freshness["summary_reviewed_on"]
    post_ids: tuple[str, ...] = freshness["postdating_claim_ids"]
    if rev_on:
        if post_ids:
            shown = ", ".join(post_ids[:8])
            more = f", +{len(post_ids) - 8} more" if len(post_ids) > 8 else ""
            lines.append(
                f"Summary reviewed on: {rev_on} "
                f"({len(post_ids)} active claim(s) postdate it: {shown}{more})"
            )
        else:
            lines.append(f"Summary reviewed on: {rev_on} (0 active claims postdate it)")
    elif post_ids:
        shown = ", ".join(post_ids[:8])
        more = f", +{len(post_ids) - 8} more" if len(post_ids) > 8 else ""
        lines.append(
            f"Summary reviewed on: unrecorded "
            f"({len(post_ids)} active dated claim(s), latest {freshness['latest_active_date']}: {shown}{more})"
        )
    if block.entry_schema != DEFAULT_ENTRY_SCHEMA:
        lines.append(f"Entry schema: {block.entry_schema}")
    if block.rules:
        lines.append("Rules:")
        for rule in block.rules:
            lines.append(f"- {rule}")
    if block.cross_links:
        lines.append(f"Cross-links: {', '.join(block.cross_links)}")

    active_claims = [c for c in block.claims if c.status == "active" and c.correction is None]
    superseded_claims = [c for c in block.claims if c.status == "corrected" or c.correction is not None]

    # Sort dated active entries newest-first so recent views surface ahead of older ones.
    if block.entry_schema == "belief":
        active_claims = sorted(
            active_claims,
            key=lambda c: (c.chosen_on is not None, c.chosen_on or ""),
            reverse=True,
        )
    elif block.entry_schema in ("reading", "watching"):
        active_claims = sorted(
            active_claims,
            key=lambda c: (c.timestamp_utc is not None, c.timestamp_utc or c.date or ""),
            reverse=True,
        )
    elif any(c.date for c in active_claims):
        active_claims = sorted(
            active_claims,
            key=lambda c: (c.date is not None, c.date or ""),
            reverse=True,
        )

    if active_claims:
        if block.entry_schema == "belief":
            header = "Current Beliefs:"
        elif block.entry_schema == "reading":
            header = "Recent Readings:"
        elif block.entry_schema == "watching":
            header = "Recent Watchings (Gemini video analysis receipts):"
        else:
            header = "Current Claims:"
        lines.append(header)
        for claim in active_claims:
            if claim.entry_schema == "reading":
                lines.append(
                    f"- [{_format_claim_meta(claim)}] {claim.title} ({claim.source_url})"
                )
                lines.append(f"  Summary: {claim.text}")
                if claim.companion_take:
                    lines.append(f"  Take: {claim.companion_take}")
            elif claim.entry_schema == "watching":
                lines.append(
                    f"- [{_format_claim_meta(claim)}] {claim.title} ({claim.source_url})"
                )
                if claim.question_asked:
                    lines.append(f"  Question asked: {claim.question_asked}")
                lines.append(f"  Summary: {claim.text}")
                if claim.companion_take:
                    lines.append(f"  Take: {claim.companion_take}")
            else:
                lines.append(f"- [{_format_claim_meta(claim)}] {claim.text}")
                _append_structured_claim_details(lines, claim)

    if superseded_claims:
        lines.append("Superseded (historical):")
        for claim in superseded_claims:
            if claim.correction is not None:
                auth_label = (
                    "AUTHORITATIVE CORRECTION"
                    if claim.correction.authoritative
                    else "CORRECTION"
                )
                lines.append(
                    f"- [{_format_claim_meta(claim)}] Original claim: {claim.text}"
                )
                lines.append(
                    f"  {auth_label} (supersedes {claim.correction.supersedes}): "
                    f"{claim.correction.text}"
                )
            else:
                lines.append(f"- [{_format_claim_meta(claim)}] {claim.text}")

    if not active_claims and not superseded_claims:
        lines.append("Beliefs: (none)" if block.entry_schema == "belief" else "Claims: (none)")

    return "\n".join(lines)
