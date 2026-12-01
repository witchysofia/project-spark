"""Ephemeral, in-memory buffer for native model thinking traces.

Holds recent primary-user turn reasoning traces in process memory only—never
written to SQLite or disk—so the read-only sidebar inspector can display live
and recent model thinking without polluting chat history or persistent stores.
"""

from __future__ import annotations

import os
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Any

MAX_THINKING_ENTRIES = 20
_MAX_CHARS_PER_ROUND = 32_000


def is_native_thinking_debug_enabled() -> bool:
    """Return True only when the server is launched with `--native-thinking-debug` (or env/setting)."""
    try:
        from django.conf import settings

        if settings.configured and hasattr(settings, "COMPANION_NATIVE_THINKING_DEBUG"):
            return bool(settings.COMPANION_NATIVE_THINKING_DEBUG)
    except ImportError:
        pass
    return os.environ.get("COMPANION_NATIVE_THINKING_DEBUG", "0").strip().lower() in (
        "1",
        "true",
        "yes",
    )


@dataclass
class _ThinkingEntry:
    turn_id: str
    session_id: str
    chip_id: str
    model: str
    turn_mode: str
    started_at_utc: str
    is_summary: bool = False
    status: str = "streaming"
    rounds: dict[int, list[str]] = field(default_factory=dict)

    def snapshot(self) -> dict[str, Any]:
        round_rows: list[dict[str, Any]] = []
        total_chars = 0
        for idx in sorted(self.rounds):
            text = "".join(self.rounds[idx])
            if text:
                total_chars += len(text)
                round_rows.append(
                    {
                        "round_index": idx,
                        "round_number": idx + 1,
                        "text": text,
                    }
                )
        return {
            "turn_id": self.turn_id,
            "session_id": self.session_id,
            "chip_id": self.chip_id,
            "model": self.model,
            "turn_mode": self.turn_mode,
            "started_at_utc": self.started_at_utc,
            "is_summary": self.is_summary,
            "status": self.status,
            "total_chars": total_chars,
            "rounds": round_rows,
        }


_LOCK = threading.Lock()
_ENTRIES_BY_ENTITY: dict[str, deque[_ThinkingEntry]] = {}
_BY_TURN_ID_BY_ENTITY: dict[str, dict[str, _ThinkingEntry]] = {}


def _current_entity_bucket() -> str:
    from companion.entities import get_active_entity

    ent = get_active_entity()
    return ent.entity_id if ent is not None else "__default__"


def _bucket_locked(entity_key: str | None = None) -> tuple[deque[_ThinkingEntry], dict[str, _ThinkingEntry]]:
    key = entity_key if entity_key is not None else _current_entity_bucket()
    entries = _ENTRIES_BY_ENTITY.setdefault(key, deque(maxlen=MAX_THINKING_ENTRIES))
    by_turn = _BY_TURN_ID_BY_ENTITY.setdefault(key, {})
    return entries, by_turn


def _prune_index_locked(
    entries: deque[_ThinkingEntry],
    by_turn: dict[str, _ThinkingEntry],
) -> None:
    live_ids = {entry.turn_id for entry in entries}
    stale = [tid for tid in by_turn if tid not in live_ids]
    for tid in stale:
        del by_turn[tid]


def start_thinking_turn(
    *,
    turn_id: str,
    session_id: str,
    chip_id: str,
    model: str,
    turn_mode: str,
    started_at_utc: str = "",
    is_summary: bool = False,
) -> None:
    """Register or reset an in-memory thinking entry for a streaming turn."""
    with _LOCK:
        entries, by_turn = _bucket_locked()
        existing = by_turn.get(turn_id)
        if existing is not None:
            existing.chip_id = chip_id
            existing.model = model
            existing.turn_mode = turn_mode
            existing.started_at_utc = started_at_utc
            existing.is_summary = bool(is_summary)
            existing.status = "streaming"
            existing.rounds.clear()
            return
        entry = _ThinkingEntry(
            turn_id=turn_id,
            session_id=session_id,
            chip_id=chip_id,
            model=model,
            turn_mode=turn_mode,
            started_at_utc=started_at_utc,
            is_summary=bool(is_summary),
            status="streaming",
        )
        entries.append(entry)
        by_turn[turn_id] = entry
        _prune_index_locked(entries, by_turn)


def append_thinking_chunk(
    turn_id: str,
    *,
    round_index: int,
    text: str,
    is_summary: bool = False,
) -> None:
    """Append a native reasoning chunk for `turn_id` and `round_index` in RAM."""
    if not text:
        return
    with _LOCK:
        _entries, by_turn = _bucket_locked()
        entry = by_turn.get(turn_id)
        if entry is None:
            return
        if is_summary:
            entry.is_summary = True
        parts = entry.rounds.setdefault(int(round_index), [])
        cur_len = sum(len(p) for p in parts)
        if cur_len >= _MAX_CHARS_PER_ROUND:
            return
        remaining = _MAX_CHARS_PER_ROUND - cur_len
        parts.append(text[:remaining])


def finish_thinking_turn(turn_id: str) -> None:
    """Mark an in-memory thinking entry finished; drop empty entries."""
    with _LOCK:
        entries, by_turn = _bucket_locked()
        entry = by_turn.get(turn_id)
        if entry is None:
            return
        has_text = any("".join(parts).strip() for parts in entry.rounds.values())
        if not has_text:
            try:
                entries.remove(entry)
            except ValueError:
                pass
            by_turn.pop(turn_id, None)
            return
        entry.status = "done"


def list_thinking_entries(*, session_id: str | None = None) -> list[dict[str, Any]]:
    """Return newest-first snapshots of in-memory thinking traces for the active entity."""
    with _LOCK:
        entries, _by_turn = _bucket_locked()
        items = []
        for entry in reversed(entries):
            if session_id and entry.session_id != session_id:
                continue
            snap = entry.snapshot()
            if snap["rounds"] or snap["status"] == "streaming":
                items.append(snap)
        return items


def thinking_status_summary() -> dict[str, Any]:
    """Return lightweight metadata for live sidebar badge & change detection."""
    with _LOCK:
        entries, _by_turn = _bucket_locked()
        visible = [
            e
            for e in entries
            if e.status == "streaming" or any("".join(p).strip() for p in e.rounds.values())
        ]
        streaming = any(e.status == "streaming" for e in visible)
        if not visible:
            return {"count": 0, "streaming": False, "sig": "0"}
        latest = visible[-1]
        latest_chars = sum(len(p) for parts in latest.rounds.values() for p in parts)
        return {
            "count": len(visible),
            "streaming": streaming,
            "sig": f"{len(visible)}:{latest.turn_id}:{latest.status}:{latest_chars}",
        }


def clear_thinking_buffer() -> None:
    """Clear all in-memory thinking traces (primarily for test isolation)."""
    with _LOCK:
        _ENTRIES_BY_ENTITY.clear()
        _BY_TURN_ID_BY_ENTITY.clear()
