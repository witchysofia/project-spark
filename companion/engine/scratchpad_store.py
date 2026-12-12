"""Ephemeral, in-memory, cross-session resident Scratchpad (`manage_scratchpad`).

Design & Privacy Guarantees (`sug_18d53c5a6bf1`):
- Strictly in server RAM, keyed by `(entity_key, user:<owner_username>)` in live turns
  (or `(entity_key, session_id)` when `owner_username` is omitted) — NEVER written to
  SQLite, JSON files, `data/carryover.json`, logs, or raw model dumps. Survives across
  sessions within the same server process and clears on server restart.
- Accessible only to primary, family, and trusted speakers (refused on guest turns).
- Per-note non-renewable expiry set at creation (`default 1h`, hard clamp `24h`).
  `update` never extends expiry. Expired notes render on the next waking turn marked
  expired with their exact ISO expiry timestamp, and are swept at end of that turn
  using a start-of-turn snapshot so mid-turn expirations survive to be seen once.
- Configurable caps via `companion.json`: `scratchpad_max_notes` (default 10) and
  `scratchpad_max_chars_per_note` (default 600), with explicit, actionable errors and
  near-full notices.
- Completely hidden from the host unless `--scratchpad-debug` /
  `COMPANION_SCRATCHPAD_DEBUG=1` is enabled (honestly disclosed to the resident).
"""

from __future__ import annotations

import datetime as dt
import math
import os
import threading
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from typing import Any

DEFAULT_SCRATCHPAD_MAX_NOTES: int = 10
DEFAULT_SCRATCHPAD_MAX_CHARS_PER_NOTE: int = 600
DEFAULT_SCRATCHPAD_TTL_HOURS: float = 1.0
MAX_SCRATCHPAD_TTL_HOURS: float = 24.0
_MIN_SCRATCHPAD_TTL_HOURS: float = 1.0 / 60.0
VALID_SCRATCHPAD_KINDS: frozenset[str] = frozenset({"note", "commitment"})
_MAX_LABEL_CHARS: int = 48


def is_scratchpad_debug_enabled() -> bool:
    """Return True only when the server is launched with `--scratchpad-debug` (or env/setting)."""
    try:
        from django.conf import settings

        if settings.configured and hasattr(settings, "COMPANION_SCRATCHPAD_DEBUG"):
            return bool(settings.COMPANION_SCRATCHPAD_DEBUG)
    except ImportError:
        pass
    return os.environ.get("COMPANION_SCRATCHPAD_DEBUG", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


def _now_dt(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def _current_entity_bucket() -> str:
    from companion.entities import get_active_entity

    ent = get_active_entity()
    return ent.entity_id if ent is not None else "__default__"


def _estimate_tokens(text: str) -> int:
    return math.ceil(len(text) / 4) if text else 0


@dataclass
class _ScratchpadNote:
    note_id: str
    kind: str  # "note" | "commitment"
    text: str
    label: str
    created_at_utc: str
    expires_at_utc: str
    expires_at_ts: float
    origin_session_id: str = ""
    updated_at_utc: str = ""
    web_tainted: bool = False

    def is_expired(self, *, now_ts: float) -> bool:
        return now_ts >= self.expires_at_ts

    def to_dict(self, *, now_ts: float | None = None) -> dict[str, Any]:
        ref_ts = time.time() if now_ts is None else float(now_ts)
        return {
            "note_id": self.note_id,
            "kind": self.kind,
            "text": self.text,
            "label": self.label,
            "char_count": len(self.text),
            "created_at_utc": self.created_at_utc,
            "updated_at_utc": self.updated_at_utc,
            "expires_at_utc": self.expires_at_utc,
            "expired": self.is_expired(now_ts=ref_ts),
            "origin_session_id": self.origin_session_id,
            "web_tainted": self.web_tainted,
        }


@dataclass
class _SessionScratchpad:
    session_id: str
    owner_username: str = ""
    next_seq: int = 1
    notes: list[_ScratchpadNote] = field(default_factory=list)
    updated_at: float = 0.0


_LOCK = threading.Lock()
_PADS_BY_BUCKET: dict[tuple[str, str], _SessionScratchpad] = {}


def _clean_session_id(session_id: str) -> str:
    clean = str(session_id or "").strip()
    if not clean:
        raise ValueError("scratchpad requires a non-empty 'session_id'")
    return clean


def _resolve_scope_key(session_id: str, owner_username: str | None = None) -> str:
    owner = str(owner_username or "").strip().lower()
    if owner:
        return f"user:{owner}"
    return _clean_session_id(session_id)


def _normalize_lifetime_hours(lifetime_hours: float | int | str | None) -> float:
    if lifetime_hours is None or (isinstance(lifetime_hours, str) and not lifetime_hours.strip()):
        return DEFAULT_SCRATCHPAD_TTL_HOURS
    try:
        val = float(lifetime_hours)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"scratchpad 'lifetime_hours' must be a positive number (got {lifetime_hours!r})"
        ) from exc
    if not math.isfinite(val) or val <= 0:
        raise ValueError(
            f"scratchpad 'lifetime_hours' must be > 0 (got {lifetime_hours!r}; default 1h, max 24h)"
        )
    return max(_MIN_SCRATCHPAD_TTL_HOURS, min(MAX_SCRATCHPAD_TTL_HOURS, val))


def _normalize_kind(kind: str | None) -> str:
    clean = str(kind or "note").strip().lower() or "note"
    if clean not in VALID_SCRATCHPAD_KINDS:
        raise ValueError(
            f"invalid scratchpad note kind {kind!r}; expected 'note' or 'commitment'"
        )
    return clean


def _normalize_label(label: str | None) -> str:
    clean = " ".join(str(label or "").split()).strip()
    if len(clean) > _MAX_LABEL_CHARS:
        raise ValueError(
            f"scratchpad 'label' is {len(clean)} chars (max {_MAX_LABEL_CHARS} chars)"
        )
    return clean


def _validate_note_text(text: str | None, *, max_chars: int) -> str:
    clean = str(text or "").strip()
    if not clean:
        raise ValueError("scratchpad note 'text' must be a non-empty string")
    limit = max(1, int(max_chars))
    if len(clean) > limit:
        over = len(clean) - limit
        raise ValueError(
            f"scratchpad note is {len(clean)} chars, exceeding the configured max of {limit} "
            f"chars per note by {over} chars; shorten it by at least {over} chars "
            "(never silently clipped)"
        )
    return clean


def _capacity_info(count: int, max_notes: int) -> dict[str, Any]:
    cap = max(1, int(max_notes))
    cnt = max(0, int(count))
    remaining = max(0, cap - cnt)
    is_full = remaining == 0
    near_threshold = max(1, math.ceil(cap * 0.8))
    is_near_full = (not is_full) and (cnt >= near_threshold)
    return {
        "note_count": cnt,
        "max_notes": cap,
        "slots_remaining": remaining,
        "near_full": is_near_full,
        "full": is_full,
    }


def _pad_stats_locked(pad: _SessionScratchpad | None, *, max_notes: int) -> dict[str, Any]:
    notes = list(pad.notes) if pad is not None else []
    total_chars = sum(len(n.text) for n in notes)
    cap = _capacity_info(len(notes), max_notes)
    return {
        **cap,
        "total_chars": total_chars,
        "token_estimate": _estimate_tokens("\n".join(n.text for n in notes)),
    }


def add_scratchpad_note(
    session_id: str,
    text: str,
    *,
    kind: str = "note",
    label: str = "",
    lifetime_hours: float | int | str | None = None,
    max_notes: int = DEFAULT_SCRATCHPAD_MAX_NOTES,
    max_chars_per_note: int = DEFAULT_SCRATCHPAD_MAX_CHARS_PER_NOTE,
    entity_key: str | None = None,
    owner_username: str | None = None,
    web_tainted: bool = False,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append a note or commitment to the in-memory scratchpad with non-renewable expiry."""
    sid = str(session_id or "").strip()
    scope_key = _resolve_scope_key(sid, owner_username)
    eff_kind = _normalize_kind(kind)
    eff_label = _normalize_label(label)
    eff_text = _validate_note_text(text, max_chars=max_chars_per_note)
    eff_ttl_hours = _normalize_lifetime_hours(lifetime_hours)
    eff_max_notes = max(1, int(max_notes))
    bucket = entity_key if entity_key is not None else _current_entity_bucket()
    ts_dt = _now_dt(now_utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    exp_dt = ts_dt + dt.timedelta(hours=eff_ttl_hours)
    exp_iso = exp_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    with _LOCK:
        pad = _PADS_BY_BUCKET.get((bucket, scope_key))
        if pad is None:
            pad = _SessionScratchpad(
                session_id=sid or scope_key,
                owner_username=str(owner_username or "").strip(),
            )
            _PADS_BY_BUCKET[(bucket, scope_key)] = pad
        if len(pad.notes) >= eff_max_notes:
            raise PermissionError(
                f"scratchpad is full ({len(pad.notes)}/{eff_max_notes} notes); "
                "either remove an existing note (action='remove', note_id=...) or update an "
                "existing note (action='update', note_id=...) with what you want to add"
            )
        nid = f"sp_{pad.next_seq}"
        pad.next_seq += 1
        note = _ScratchpadNote(
            note_id=nid,
            kind=eff_kind,
            text=eff_text,
            label=eff_label,
            created_at_utc=ts_iso,
            expires_at_utc=exp_iso,
            expires_at_ts=exp_dt.timestamp(),
            origin_session_id=sid,
            updated_at_utc="",
            web_tainted=bool(web_tainted),
        )
        pad.notes.append(note)
        pad.updated_at = ts_dt.timestamp()
        stats = _pad_stats_locked(pad, max_notes=eff_max_notes)
    return {
        "status": "added",
        "note_id": nid,
        "kind": eff_kind,
        "label": eff_label,
        "created_at_utc": ts_iso,
        "expires_at_utc": exp_iso,
        "lifetime_hours": eff_ttl_hours,
        "web_tainted": bool(web_tainted),
        **stats,
    }


def update_scratchpad_note(
    session_id: str,
    note_id: str,
    text: str,
    *,
    kind: str | None = None,
    label: str | None = None,
    max_notes: int = DEFAULT_SCRATCHPAD_MAX_NOTES,
    max_chars_per_note: int = DEFAULT_SCRATCHPAD_MAX_CHARS_PER_NOTE,
    entity_key: str | None = None,
    owner_username: str | None = None,
    web_tainted: bool = False,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Explicitly update an existing scratchpad note while preserving `created_at_utc` and `expires_at_utc`."""
    scope_key = _resolve_scope_key(session_id, owner_username)
    clean_nid = str(note_id or "").strip()
    if not clean_nid:
        raise ValueError("scratchpad 'update' requires 'note_id'")
    eff_text = _validate_note_text(text, max_chars=max_chars_per_note)
    eff_kind = _normalize_kind(kind) if kind is not None and str(kind).strip() else None
    eff_label = _normalize_label(label) if label is not None else None
    bucket = entity_key if entity_key is not None else _current_entity_bucket()
    ts_dt = _now_dt(now_utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    with _LOCK:
        pad = _PADS_BY_BUCKET.get((bucket, scope_key))
        target = next((n for n in (pad.notes if pad else []) if n.note_id == clean_nid), None)
        if target is None:
            raise KeyError(f"scratchpad note {clean_nid!r} not found")
        target.text = eff_text
        if eff_kind is not None:
            target.kind = eff_kind
        if eff_label is not None:
            target.label = eff_label
        target.updated_at_utc = ts_iso
        if web_tainted:
            target.web_tainted = True
        assert pad is not None
        pad.updated_at = ts_dt.timestamp()
        stats = _pad_stats_locked(pad, max_notes=max_notes)
        out_kind = target.kind
        out_created = target.created_at_utc
        out_expires = target.expires_at_utc
    return {
        "status": "updated",
        "note_id": clean_nid,
        "kind": out_kind,
        "created_at_utc": out_created,
        "updated_at_utc": ts_iso,
        "expires_at_utc": out_expires,
        **stats,
    }


def remove_scratchpad_note(
    session_id: str,
    note_id: str,
    *,
    max_notes: int = DEFAULT_SCRATCHPAD_MAX_NOTES,
    entity_key: str | None = None,
    owner_username: str | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Explicitly delete one scratchpad note."""
    scope_key = _resolve_scope_key(session_id, owner_username)
    clean_nid = str(note_id or "").strip()
    if not clean_nid:
        raise ValueError("scratchpad 'remove' requires 'note_id'")
    bucket = entity_key if entity_key is not None else _current_entity_bucket()
    ts_dt = _now_dt(now_utc)

    with _LOCK:
        pad = _PADS_BY_BUCKET.get((bucket, scope_key))
        if pad is None:
            raise KeyError(f"scratchpad note {clean_nid!r} not found")
        idx = next((i for i, n in enumerate(pad.notes) if n.note_id == clean_nid), -1)
        if idx < 0:
            raise KeyError(f"scratchpad note {clean_nid!r} not found")
        pad.notes.pop(idx)
        pad.updated_at = ts_dt.timestamp()
        stats = _pad_stats_locked(pad, max_notes=max_notes)
    return {
        "status": "removed",
        "note_id": clean_nid,
        **stats,
    }


def clear_scratchpad(
    session_id: str,
    *,
    max_notes: int = DEFAULT_SCRATCHPAD_MAX_NOTES,
    entity_key: str | None = None,
    owner_username: str | None = None,
) -> dict[str, Any]:
    """Remove all scratchpad notes for the active scope."""
    scope_key = _resolve_scope_key(session_id, owner_username)
    bucket = entity_key if entity_key is not None else _current_entity_bucket()
    with _LOCK:
        pad = _PADS_BY_BUCKET.get((bucket, scope_key))
        removed_count = len(pad.notes) if pad is not None else 0
        if pad is not None:
            pad.notes.clear()
            pad.updated_at = time.time()
        cap = _capacity_info(0, max_notes)
    return {
        "status": "cleared",
        "removed_count": removed_count,
        "total_chars": 0,
        "token_estimate": 0,
        **cap,
    }


def list_scratchpad_notes(
    session_id: str,
    *,
    entity_key: str | None = None,
    owner_username: str | None = None,
    now_utc: dt.datetime | None = None,
) -> list[dict[str, Any]]:
    """Return ordered notes for the active scratchpad with computed expiry state."""
    if not str(owner_username or "").strip() and not str(session_id or "").strip():
        return []
    scope_key = _resolve_scope_key(session_id, owner_username)
    bucket = entity_key if entity_key is not None else _current_entity_bucket()
    ref_ts = _now_dt(now_utc).timestamp()
    with _LOCK:
        pad = _PADS_BY_BUCKET.get((bucket, scope_key))
        if pad is None:
            return []
        return [n.to_dict(now_ts=ref_ts) for n in pad.notes]


def sweep_expired_scratchpad_notes(
    session_id: str,
    *,
    snapshot_expired_ids: Iterable[str],
    entity_key: str | None = None,
    owner_username: str | None = None,
    now_utc: dt.datetime | None = None,
) -> list[str]:
    """Remove ONLY notes that were already expired in the start-of-turn snapshot (`sug_18d53c5a6bf1`)."""
    target_ids = {str(nid or "").strip() for nid in snapshot_expired_ids if str(nid or "").strip()}
    if not target_ids:
        return []
    if not str(owner_username or "").strip() and not str(session_id or "").strip():
        return []
    scope_key = _resolve_scope_key(session_id, owner_username)
    bucket = entity_key if entity_key is not None else _current_entity_bucket()
    ref_ts = _now_dt(now_utc).timestamp()
    removed: list[str] = []
    with _LOCK:
        pad = _PADS_BY_BUCKET.get((bucket, scope_key))
        if pad is None or not pad.notes:
            return []
        kept: list[_ScratchpadNote] = []
        for note in pad.notes:
            if note.note_id in target_ids and note.is_expired(now_ts=ref_ts):
                removed.append(note.note_id)
            else:
                kept.append(note)
        if removed:
            pad.notes = kept
            pad.updated_at = ref_ts
    return removed


def get_scratchpad_stats(
    session_id: str,
    *,
    max_notes: int = DEFAULT_SCRATCHPAD_MAX_NOTES,
    entity_key: str | None = None,
    owner_username: str | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Return lightweight note count / capacity / token stats for Block 3 inventory."""
    if not str(owner_username or "").strip() and not str(session_id or "").strip():
        return {**_capacity_info(0, max_notes), "total_chars": 0, "token_estimate": 0, "expired_count": 0}
    scope_key = _resolve_scope_key(session_id, owner_username)
    bucket = entity_key if entity_key is not None else _current_entity_bucket()
    ref_ts = _now_dt(now_utc).timestamp()
    with _LOCK:
        pad = _PADS_BY_BUCKET.get((bucket, scope_key))
        stats = _pad_stats_locked(pad, max_notes=max_notes)
        expired_count = sum(1 for n in (pad.notes if pad else []) if n.is_expired(now_ts=ref_ts))
        return {**stats, "expired_count": expired_count}


def render_scratchpad_for_prompt(
    session_id: str,
    *,
    max_notes: int = DEFAULT_SCRATCHPAD_MAX_NOTES,
    max_chars_per_note: int = DEFAULT_SCRATCHPAD_MAX_CHARS_PER_NOTE,
    entity_key: str | None = None,
    owner_username: str | None = None,
    now_utc: dt.datetime | None = None,
    expired_ids_out: list[str] | None = None,
) -> str:
    """Render the scratchpad into Block 3 (`""` when empty) and capture start-of-turn expired IDs."""
    notes = list_scratchpad_notes(
        session_id,
        entity_key=entity_key,
        owner_username=owner_username,
        now_utc=now_utc,
    )
    if expired_ids_out is not None:
        expired_ids_out.clear()
    if not notes:
        return ""
    cap = _capacity_info(len(notes), max_notes)
    cap_tag = ""
    if cap["full"]:
        cap_tag = " [FULL — remove or update a note before adding]"
    elif cap["near_full"]:
        cap_tag = f" [near full — {cap['slots_remaining']} slot(s) left]"

    header = (
        f"=== SCRATCHPAD (PRIVATE, IN-MEMORY RAM ONLY — "
        f"{len(notes)}/{cap['max_notes']} notes, max {int(max_chars_per_note)} chars/note)"
        f"{cap_tag} ==="
    )
    lines = [
        header,
        "Read before composing. Notes live in server RAM across sessions (cleared on server restart; never written to disk). "
        "Each note has a non-renewable expiry set at creation (default 1h, max 24h; `update` never extends expiry). "
        "Notes marked EXPIRED will clear at the end of this turn unless you promote or re-add them.",
    ]
    for item in notes:
        kind_tag = "COMMITMENT" if item["kind"] == "commitment" else "NOTE"
        head = f"{item['note_id']} | {kind_tag}"
        if item["label"]:
            head += f" | {item['label']}"
        if item.get("expired"):
            head += f" | EXPIRED {item['expires_at_utc']}"
            if expired_ids_out is not None:
                expired_ids_out.append(str(item["note_id"]))
        ts_str = item["created_at_utc"]
        if item["updated_at_utc"]:
            ts_str += f"; updated {item['updated_at_utc']}"
        if not item.get("expired"):
            ts_str += f"; expires {item['expires_at_utc']}"
        taint_str = " [written during web-tainted turn]" if item["web_tainted"] else ""
        lines.append(f"- [{head}] ({ts_str}){taint_str} {item['text']}")
    return "\n".join(lines)


def list_entity_scratchpads(
    *,
    entity_key: str | None = None,
    now_utc: dt.datetime | None = None,
) -> list[dict[str, Any]]:
    """Return non-empty scratchpads for the active entity (newest-updated first)."""
    bucket = entity_key if entity_key is not None else _current_entity_bucket()
    ref_ts = _now_dt(now_utc).timestamp()
    with _LOCK:
        items: list[tuple[float, dict[str, Any]]] = []
        for (b_key, scope_key), pad in _PADS_BY_BUCKET.items():
            if b_key != bucket or not pad.notes:
                continue
            notes_dicts = [n.to_dict(now_ts=ref_ts) for n in pad.notes]
            total_chars = sum(n["char_count"] for n in notes_dicts)
            items.append(
                (
                    pad.updated_at,
                    {
                        "session_id": pad.session_id,
                        "scope_key": scope_key,
                        "owner_username": pad.owner_username,
                        "note_count": len(notes_dicts),
                        "total_chars": total_chars,
                        "notes": notes_dicts,
                    },
                )
            )
    items.sort(key=lambda pair: pair[0], reverse=True)
    return [row for _, row in items]


def scratchpad_status_summary(*, entity_key: str | None = None) -> dict[str, Any]:
    """Return lightweight metadata for `--scratchpad-debug` drawer polling."""
    bucket = entity_key if entity_key is not None else _current_entity_bucket()
    with _LOCK:
        active_pads = [
            pad
            for (b_key, _sid), pad in _PADS_BY_BUCKET.items()
            if b_key == bucket and pad.notes
        ]
        if not active_pads:
            return {"session_count": 0, "note_count": 0, "sig": "0"}
        total_notes = sum(len(p.notes) for p in active_pads)
        latest = max(active_pads, key=lambda p: p.updated_at)
        sig = f"{len(active_pads)}:{total_notes}:{latest.session_id}:{latest.next_seq}"
        return {
            "session_count": len(active_pads),
            "note_count": total_notes,
            "sig": sig,
        }


def clear_all_scratchpads() -> None:
    """Clear all in-memory session scratchpads (simulates restart / test isolation)."""
    with _LOCK:
        _PADS_BY_BUCKET.clear()


MANAGE_SCRATCHPAD_TOOL_SCHEMA: dict[str, Any] = {
    "name": "manage_scratchpad",
    "description": (
        "Write, update, remove, clear, or list notes on your private, ephemeral, cross-session "
        "in-memory Scratchpad (primary, family, and trusted speakers only; persists across sessions "
        "in server RAM and clears on server restart; never written to disk). Each note gets a "
        "non-renewable expiry at creation (`lifetime_hours`: default 1h, hard max 24h; `update` "
        "never extends expiry). Expired notes stay visible for one final waking turn marked EXPIRED "
        "and clear after that turn. Hidden from the host unless `--scratchpad-debug` "
        "(`scratchpad_debug: on`) is active."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["add", "update", "remove", "clear", "list"],
                "description": "Operation to perform on your in-memory scratchpad.",
            },
            "text": {
                "type": "string",
                "description": (
                    "Note body (required for `add` and `update`, subject to configured max chars per note)."
                ),
            },
            "note_id": {
                "type": "string",
                "description": "Existing note ID (e.g. 'sp_1'; required for `update` and `remove`).",
            },
            "kind": {
                "type": "string",
                "enum": ["note", "commitment"],
                "description": (
                    "Optional marker (`note` default for loose working notes; `commitment` for fixed picks/decisions)."
                ),
            },
            "label": {
                "type": "string",
                "description": "Optional concise single-line tag for the note (max 48 chars).",
            },
            "lifetime_hours": {
                "type": "number",
                "description": (
                    "Optional non-renewable lifetime in hours on `add` (default 1.0, clamped to 24.0; "
                    "ignored on `update`)."
                ),
            },
        },
        "required": ["action"],
    },
}


def make_manage_scratchpad_tool_handler(
    *,
    session_id: str,
    is_eligible: bool = True,
    max_notes: int = DEFAULT_SCRATCHPAD_MAX_NOTES,
    max_chars_per_note: int = DEFAULT_SCRATCHPAD_MAX_CHARS_PER_NOTE,
    entity_key: str | None = None,
    owner_username: str | None = None,
    turn_taint: Any | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a `manage_scratchpad` handler refusing guests."""

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        if not is_eligible:
            return {
                "status": "refused",
                "error": "manage_scratchpad is not accessible in guest sessions",
                "error_kind": "semantic_refusal",
            }
        action = str(args.get("action") or "").strip().lower()
        tainted_now = bool(getattr(turn_taint, "web_tainted", False)) if turn_taint is not None else False
        now_utc = now_fn() if now_fn is not None else None
        try:
            if action == "add":
                return add_scratchpad_note(
                    session_id,
                    str(args.get("text") or ""),
                    kind=str(args.get("kind") or "note"),
                    label=str(args.get("label") or ""),
                    lifetime_hours=args.get("lifetime_hours"),
                    max_notes=max_notes,
                    max_chars_per_note=max_chars_per_note,
                    entity_key=entity_key,
                    owner_username=owner_username,
                    web_tainted=tainted_now,
                    now_utc=now_utc,
                )
            if action == "update":
                raw_kind = args.get("kind") if "kind" in args else None
                raw_label = args.get("label") if "label" in args else None
                return update_scratchpad_note(
                    session_id,
                    str(args.get("note_id") or ""),
                    str(args.get("text") or ""),
                    kind=str(raw_kind) if raw_kind is not None else None,
                    label=str(raw_label) if raw_label is not None else None,
                    max_notes=max_notes,
                    max_chars_per_note=max_chars_per_note,
                    entity_key=entity_key,
                    owner_username=owner_username,
                    web_tainted=tainted_now,
                    now_utc=now_utc,
                )
            if action == "remove":
                return remove_scratchpad_note(
                    session_id,
                    str(args.get("note_id") or ""),
                    max_notes=max_notes,
                    entity_key=entity_key,
                    owner_username=owner_username,
                    now_utc=now_utc,
                )
            if action == "clear":
                return clear_scratchpad(
                    session_id,
                    max_notes=max_notes,
                    entity_key=entity_key,
                    owner_username=owner_username,
                )
            if action == "list":
                notes = list_scratchpad_notes(
                    session_id,
                    entity_key=entity_key,
                    owner_username=owner_username,
                    now_utc=now_utc,
                )
                stats = get_scratchpad_stats(
                    session_id,
                    max_notes=max_notes,
                    entity_key=entity_key,
                    owner_username=owner_username,
                    now_utc=now_utc,
                )
                return {
                    "status": "ok",
                    "notes": notes,
                    **stats,
                }
            return {
                "status": "refused",
                "error": (
                    f"unsupported manage_scratchpad action {action!r}; "
                    "expected 'add', 'update', 'remove', 'clear', or 'list'"
                ),
                "error_kind": "validation",
            }
        except PermissionError as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "semantic_refusal"}
        except KeyError as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "semantic_refusal"}
        except ValueError as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "validation"}

    return _handler
