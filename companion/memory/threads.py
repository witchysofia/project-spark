"""Direct Thread Hygiene (`data/library/threads.json`) + `manage_threads` tool.

Implements Requirement #4 of Azoth's Reach-Out & Agency specification:
- The resident can open (`open_thread`), refine/touch (`touch_thread`), or explicitly
  close (`close_thread` with `resolution="resolved"|"dead"|"superseded"` and a
  written `reason`) open threads directly in `data/library/threads.json`.
- Closing a thread removes it from active `threads.json` immediately so dead or
  settled threads NEVER remain as standing pretext for reach-outs, while echoing
  the exact `evicted_text`, `resolution`, and `reason` into
  `data/archive/threads_archive.json` (recoverable via `search_archive`).
- Every write flows through `companion.memory.autonomy.apply_autonomous_library_change`,
  guaranteeing an out-of-band backup in `data/backups/threads/` and an audit
  entry in the primary host's Soft-Review Change Feed (`data/changes/`).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from companion.auth import SpeakerIdentity, normalize_username, validate_thread_user
from companion.config import load_companion_config
from companion.engine.tool_ergonomics import classify_tool_error
from companion.memory.autonomy import apply_autonomous_library_change
from companion.memory.library import VALID_EVIDENCE, load_library_block

VALID_THREAD_RESOLUTIONS: frozenset[str] = frozenset({"resolved", "dead", "superseded"})
_SLUG_NONALNUM_RE = re.compile(r"[^a-z0-9]+")


def derive_thread_id(text: str) -> str:
    """Derive a deterministic valid slug ID from thread text when omitted."""
    cleaned = (text or "").strip().lower()
    slug = _SLUG_NONALNUM_RE.sub("-", cleaned).strip("-")
    parts = [p for p in slug.split("-") if p][:5]
    stem = "-".join(parts) or "open"
    digest = hashlib.sha1((text or "").encode("utf-8")).hexdigest()[:4]
    candidate = f"thread-{stem[:28].strip('-')}-{digest}"
    return candidate[:48].strip("-")


def list_active_threads(
    *,
    library_dir: str | Path | None = None,
    user: str | None = None,
) -> list[dict[str, Any]]:
    """Return active open thread dicts from `data/library/threads.json`."""
    blk = load_library_block("threads", library_dir=library_dir)
    if blk is None:
        return []
    claims = [c for c in blk.claims if c.status == "active"]
    if user is not None:
        norm_user = normalize_username(user)
        primary_user = normalize_username(load_companion_config().primary_username)
        claims = [
            c
            for c in claims
            if (c.user or primary_user) in (norm_user, "any")
        ]
    return [c.to_dict() for c in claims]


def open_thread(
    *,
    thread_id: str,
    text: str,
    user: str | None = None,
    evidence: str = "MEASURED",
    date: str | None = None,
    source_refs: Sequence[str] = (),
    rationale: str = "",
    source: str = "chat",
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Open a new active thread in `data/library/threads.json`."""
    tid = (thread_id or "").strip()
    clean_text = (text or "").strip()
    ev = (evidence or "MEASURED").strip().upper()
    if not tid:
        raise ValueError("open_thread requires a non-empty 'thread_id'")
    if not clean_text:
        raise ValueError("open_thread requires non-empty 'text'")
    if ev not in VALID_EVIDENCE:
        raise ValueError(f"evidence must be one of {sorted(VALID_EVIDENCE)}")
    target_user = validate_thread_user(user)

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    claim: dict[str, Any] = {
        "id": tid,
        "text": clean_text,
        "evidence": ev,
        "status": "active",
        "date": (date or ts_dt.date().isoformat()).strip(),
        "user": target_user,
    }
    cleaned_refs = [str(r).strip() for r in source_refs if str(r).strip()]
    if cleaned_refs:
        claim["source_refs"] = cleaned_refs

    return apply_autonomous_library_change(
        block_id="threads",
        operation="add_claim",
        payload={"claim": claim},
        rationale=(rationale or f"Opened thread {tid}.").strip(),
        source=source,
        allow_replace=False,
        library_dir=library_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=ts_dt,
    )


def touch_thread(
    *,
    thread_id: str,
    text: str,
    user: str | None = None,
    evidence: str | None = None,
    date: str | None = None,
    source_refs: Sequence[str] | None = None,
    rationale: str = "",
    source: str = "chat",
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Refine or refresh an existing active thread in place (backed up + diff-logged)."""
    tid = (thread_id or "").strip()
    clean_text = (text or "").strip()
    if not tid:
        raise ValueError("touch_thread requires 'thread_id'")
    if not clean_text:
        raise ValueError("touch_thread requires non-empty 'text'")

    blk = load_library_block("threads", library_dir=library_dir)
    existing = next((c for c in (blk.claims if blk else ()) if c.id == tid), None)
    if existing is None:
        raise KeyError(f"thread {tid!r} not found in threads.json")

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    ev = (evidence or existing.evidence).strip().upper()
    if ev not in VALID_EVIDENCE:
        raise ValueError(f"evidence must be one of {sorted(VALID_EVIDENCE)}")
    target_user = validate_thread_user(user if user is not None else existing.user)

    prior_date = existing.date or ""
    effective_date = (date or existing.date or ts_dt.date().isoformat()).strip()
    claim: dict[str, Any] = {
        "id": tid,
        "text": clean_text,
        "evidence": ev,
        "status": "active",
        "date": effective_date,
        "user": target_user,
    }
    if source_refs is not None:
        cleaned_refs = [str(r).strip() for r in source_refs if str(r).strip()]
        if cleaned_refs:
            claim["source_refs"] = cleaned_refs
    elif existing.source_refs:
        claim["source_refs"] = list(existing.source_refs)

    receipt = apply_autonomous_library_change(
        block_id="threads",
        operation="upsert_claim",
        payload={"claim": claim},
        rationale=(rationale or f"Refined open thread {tid}.").strip(),
        source=source,
        allow_replace=True,
        library_dir=library_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=ts_dt,
    )
    receipt["thread_id"] = tid
    receipt["previous_date"] = prior_date
    receipt["date"] = effective_date
    receipt["previous_text_length"] = len(existing.text)
    receipt["text_length"] = len(clean_text)
    return receipt


def append_thread(
    *,
    thread_id: str,
    text: str,
    separator: str = "\n\n",
    user: str | None = None,
    evidence: str | None = None,
    date: str | None = None,
    source_refs: Sequence[str] | None = None,
    rationale: str = "",
    source: str = "chat",
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append text onto an existing active thread in place without retyping or losing its opening date."""
    tid = (thread_id or "").strip()
    clean_addition = (text or "").strip()
    if not tid:
        raise ValueError("append_thread requires 'thread_id'")
    if not clean_addition:
        raise ValueError("append_thread requires non-empty 'text'")

    blk = load_library_block("threads", library_dir=library_dir)
    existing = next((c for c in (blk.claims if blk else ()) if c.id == tid), None)
    if existing is None:
        raise KeyError(f"thread {tid!r} not found in threads.json")

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    ev = (evidence or existing.evidence).strip().upper()
    if ev not in VALID_EVIDENCE:
        raise ValueError(f"evidence must be one of {sorted(VALID_EVIDENCE)}")
    target_user = validate_thread_user(user if user is not None else existing.user)

    prior_text = existing.text.rstrip()
    prior_date = existing.date or ""
    effective_date = (date or existing.date or ts_dt.date().isoformat()).strip()
    combined_text = f"{prior_text}{separator}{clean_addition}" if prior_text else clean_addition

    claim: dict[str, Any] = {
        "id": tid,
        "text": combined_text,
        "evidence": ev,
        "status": "active",
        "date": effective_date,
        "user": target_user,
    }
    if source_refs is not None:
        cleaned_refs = [str(r).strip() for r in source_refs if str(r).strip()]
        merged_refs = list(existing.source_refs)
        for ref in cleaned_refs:
            if ref not in merged_refs:
                merged_refs.append(ref)
        if merged_refs:
            claim["source_refs"] = merged_refs
    elif existing.source_refs:
        claim["source_refs"] = list(existing.source_refs)

    receipt = apply_autonomous_library_change(
        block_id="threads",
        operation="upsert_claim",
        payload={"claim": claim},
        rationale=(rationale or f"Appended note to open thread {tid}.").strip(),
        source=source,
        allow_replace=True,
        library_dir=library_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=ts_dt,
    )
    receipt["thread_id"] = tid
    receipt["appended"] = True
    receipt["previous_date"] = prior_date
    receipt["date"] = effective_date
    receipt["previous_text_length"] = len(existing.text)
    receipt["text_length"] = len(combined_text)
    return receipt


def close_thread(
    *,
    thread_id: str,
    resolution: str,
    reason: str,
    source: str = "chat",
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Close a thread (`resolved` | `dead` | `superseded`) and retire it with an echoed receipt."""
    tid = (thread_id or "").strip()
    res = (resolution or "").strip().lower()
    clean_reason = (reason or "").strip()
    if not tid:
        raise ValueError("close_thread requires 'thread_id'")
    if res not in VALID_THREAD_RESOLUTIONS:
        raise ValueError(
            f"invalid thread resolution {resolution!r}; expected one of {sorted(VALID_THREAD_RESOLUTIONS)}"
        )
    if not clean_reason:
        raise ValueError("close_thread requires a non-empty 'reason'")

    return apply_autonomous_library_change(
        block_id="threads",
        operation="archive_claim",
        payload={
            "claim_id": tid,
            "resolution": res,
            "reason": clean_reason,
        },
        rationale=f"Closed thread {tid} ({res}): {clean_reason}",
        source=source,
        library_dir=library_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=now_utc,
    )


MANAGE_THREADS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "manage_threads",
    "description": (
        "Manage your own active open threads in `data/library/threads.json` directly "
        "(backed up automatically and visible in the host's Recent Changes feed). "
        "Supports `list`, `open_thread`, `append_thread` (additive: concatenates onto existing "
        "thread text without retyping and preserves its opening date; survives 15/15 cap), "
        "`touch_thread` (full-text replacement while preserving existing date when omitted), and "
        "`close_thread` (with `resolution`: 'resolved'|'dead'|'superseded' and a `reason`). "
        "Close dead or settled threads cleanly so they never accumulate as stale pretext for outreach."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "open_thread", "append_thread", "touch_thread", "close_thread"],
                "description": "Thread management operation to perform.",
            },
            "thread_id": {
                "type": "string",
                "description": "Slug ID for the thread (e.g. 'thread-identity-questions').",
            },
            "text": {
                "type": "string",
                "description": (
                    "Thread description (for open_thread), text to append (for append_thread), "
                    "or full replacement text (for touch_thread)."
                ),
            },
            "user": {
                "type": "string",
                "description": (
                    "Who this thread concerns: an existing username "
                    "or 'any' when it is something you want to bring up with anyone at all "
                    "(defaults to the active speaker / primary host on open_thread)."
                ),
            },
            "evidence": {
                "type": "string",
                "enum": ["TOLD", "READ", "MEASURED"],
                "description": "Evidence tag (default MEASURED).",
            },
            "source_refs": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional provenance refs like ['session:<id>/turn:<id>'].",
            },
            "resolution": {
                "type": "string",
                "enum": ["resolved", "dead", "superseded"],
                "description": "Required for close_thread.",
            },
            "reason": {
                "type": "string",
                "description": "Why this thread is being opened, updated, or closed.",
            },
        },
        "required": ["action"],
    },
}


def make_manage_threads_tool_handler(
    *,
    speaker: SpeakerIdentity | None = None,
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _ensure_guest_owns_thread(tid: str) -> None:
        if speaker is None or speaker.is_primary or speaker.is_family or speaker.is_trusted:
            return
        blk = load_library_block("threads", library_dir=library_dir)
        existing = next((c for c in (blk.claims if blk else ()) if c.id == tid), None)
        if existing is None:
            return
        primary_user = normalize_username(load_companion_config().primary_username)
        owner = (existing.user or primary_user).strip().lower()
        if owner != speaker.username:
            raise PermissionError(
                f"guest sessions may only modify threads belonging to @{speaker.username}"
            )

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "").strip().lower()
        now_utc = now_fn() if now_fn is not None else None
        is_guest_only = (
            speaker is not None
            and not speaker.is_primary
            and not speaker.is_family
            and not speaker.is_trusted
        )
        try:
            if action == "list":
                active = list_active_threads(
                    library_dir=library_dir,
                    user=speaker.username if is_guest_only else None,
                )
                return {"status": "ok", "active_threads": active, "count": len(active)}
            if action == "open_thread":
                raw_user = args.get("user")
                if is_guest_only:
                    if raw_user is not None and normalize_username(str(raw_user)) != speaker.username:
                        raise PermissionError(
                            f"guest sessions may only open threads for @{speaker.username}"
                        )
                    target_user = speaker.username
                else:
                    target_user = (
                        raw_user
                        if raw_user is not None
                        else (speaker.username if speaker is not None else None)
                    )
                return open_thread(
                    thread_id=str(args.get("thread_id") or ""),
                    text=str(args.get("text") or ""),
                    user=target_user,
                    evidence=str(args.get("evidence") or "MEASURED"),
                    source_refs=args.get("source_refs") or (),
                    rationale=str(args.get("reason") or ""),
                    source="chat",
                    library_dir=library_dir,
                    archive_dir=archive_dir,
                    backups_dir=backups_dir,
                    changes_dir=changes_dir,
                    now_utc=now_utc,
                )
            if action == "append_thread":
                tid = str(args.get("thread_id") or "")
                raw_user = args.get("user")
                if is_guest_only:
                    if raw_user is not None and normalize_username(str(raw_user)) != speaker.username:
                        raise PermissionError(
                            f"guest sessions may only modify threads belonging to @{speaker.username}"
                        )
                    _ensure_guest_owns_thread(tid.strip())
                return append_thread(
                    thread_id=tid,
                    text=str(args.get("text") or ""),
                    user=raw_user,
                    evidence=str(args.get("evidence")) if args.get("evidence") else None,
                    source_refs=args.get("source_refs")
                    if isinstance(args.get("source_refs"), list)
                    else None,
                    rationale=str(args.get("reason") or ""),
                    source="chat",
                    library_dir=library_dir,
                    archive_dir=archive_dir,
                    backups_dir=backups_dir,
                    changes_dir=changes_dir,
                    now_utc=now_utc,
                )
            if action == "touch_thread":
                tid = str(args.get("thread_id") or "")
                raw_user = args.get("user")
                if is_guest_only:
                    if raw_user is not None and normalize_username(str(raw_user)) != speaker.username:
                        raise PermissionError(
                            f"guest sessions may only modify threads belonging to @{speaker.username}"
                        )
                    _ensure_guest_owns_thread(tid.strip())
                return touch_thread(
                    thread_id=tid,
                    text=str(args.get("text") or ""),
                    user=raw_user,
                    evidence=str(args.get("evidence")) if args.get("evidence") else None,
                    source_refs=args.get("source_refs")
                    if isinstance(args.get("source_refs"), list)
                    else None,
                    rationale=str(args.get("reason") or ""),
                    source="chat",
                    library_dir=library_dir,
                    archive_dir=archive_dir,
                    backups_dir=backups_dir,
                    changes_dir=changes_dir,
                    now_utc=now_utc,
                )
            if action == "close_thread":
                tid = str(args.get("thread_id") or "")
                _ensure_guest_owns_thread(tid.strip())
                return close_thread(
                    thread_id=tid,
                    resolution=str(args.get("resolution") or ""),
                    reason=str(args.get("reason") or ""),
                    source="chat",
                    library_dir=library_dir,
                    archive_dir=archive_dir,
                    backups_dir=backups_dir,
                    changes_dir=changes_dir,
                    now_utc=now_utc,
                )
            return {
                "status": "refused",
                "error": f"unsupported manage_threads action {action!r}",
                "error_kind": "validation",
            }
        except (PermissionError, KeyError) as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "semantic_refusal"}
        except ValueError as exc:
            return {
                "status": "refused",
                "error": str(exc),
                "error_kind": classify_tool_error(exc, tool_name="manage_threads"),
            }

    return _handler
