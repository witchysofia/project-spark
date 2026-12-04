"""Structured telemetry and runtime-inventory reporting for format failures, retries, and fallbacks (`sug_3adfb8c5b2fb`).

Records every parser rescue (`shadow_auto_closed`), pre-send assertion failure,
re-emit attempt, and fallback (fenced raw error fallback or emotion classifier fallback)
into `stats/format_failures.jsonl`.

Note on interpretation:
A nonzero fallback or format-failure count is diagnostic evidence of incomplete tag
discipline or missing parser coverage — never evidence of healthy steady-state operation.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from companion.memory.stats import resolve_stats_dir

FORMAT_FAILURES_FILENAME = "format_failures.jsonl"
DEFAULT_RECENT_WINDOW = 20
DEFAULT_MAX_AGE_HOURS = 72

_FORMAT_FAILURE_LOCK = threading.Lock()


def resolve_format_failures_path(stats_dir: str | Path | None = None) -> Path:
    return resolve_stats_dir(stats_dir) / FORMAT_FAILURES_FILENAME


def record_format_failure_event(
    *,
    turn_id: str,
    session_id: str,
    chip_id: str,
    model: str,
    failed_assertions: Sequence[str],
    primary_reason: str,
    reemit_attempted: bool,
    reemit_succeeded: bool,
    fallback_used: bool,
    rescued_by_parser: bool = False,
    discarded_draft_chars: int = 0,
    raw_output_chars: int = 0,
    status_after: str = "done",
    stats_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append one structured format failure / retry / fallback record to `format_failures.jsonl`."""
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)

    clean_assertions = [str(a).strip() for a in failed_assertions if str(a).strip()]
    clean_reason = str(primary_reason or (clean_assertions[0] if clean_assertions else "unknown")).strip()

    record: dict[str, Any] = {
        "timestamp_utc": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "turn_id": str(turn_id),
        "session_id": str(session_id),
        "chip_id": str(chip_id),
        "model": str(model),
        "failed_assertions": clean_assertions,
        "primary_reason": clean_reason,
        "reemit_attempted": bool(reemit_attempted),
        "reemit_succeeded": bool(reemit_succeeded),
        "fallback_used": bool(fallback_used),
        "rescued_by_parser": bool(rescued_by_parser),
        "discarded_draft_chars": max(0, int(discarded_draft_chars or 0)),
        "raw_output_chars": max(0, int(raw_output_chars or 0)),
        "status_after": str(status_after or "done"),
        "diagnostic_note": (
            "nonzero fallback/failure count signals incomplete tag discipline or parser defect, "
            "not healthy operation"
        ),
    }

    log_path = resolve_format_failures_path(stats_dir)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _FORMAT_FAILURE_LOCK:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
    return record


def load_format_failure_events(
    *,
    stats_dir: str | Path | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    log_path = resolve_format_failures_path(stats_dir)
    if not log_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for raw in log_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            events.append(item)
    if limit is not None and limit > 0:
        return events[-int(limit) :]
    return events


def _parse_iso_utc(raw_ts: Any) -> dt.datetime | None:
    s = str(raw_ts or "").strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(s)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def summarize_recent_format_failures(
    *,
    stats_dir: str | Path | None = None,
    window: int = DEFAULT_RECENT_WINDOW,
    max_age_hours: int = DEFAULT_MAX_AGE_HOURS,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Summarize recent format failures / rescues / fallbacks for Runtime Inventory."""
    ref_now = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=dt.timezone.utc)
    else:
        ref_now = ref_now.astimezone(dt.timezone.utc)

    cutoff = ref_now - dt.timedelta(hours=max(1, int(max_age_hours)))
    all_events = load_format_failure_events(stats_dir=stats_dir, limit=max(1, int(window)))
    recent: list[dict[str, Any]] = []
    for ev in all_events:
        ev_dt = _parse_iso_utc(ev.get("timestamp_utc"))
        if ev_dt is None or ev_dt >= cutoff:
            recent.append(ev)

    if not recent:
        return {
            "recent_count": 0,
            "fallback_count": 0,
            "reemit_count": 0,
            "last_turn_id": "",
            "last_reason": "",
            "last_timestamp_utc": "",
            "inventory_line": "format_failures_recent: 0",
        }

    fallback_count = sum(1 for ev in recent if ev.get("fallback_used"))
    reemit_count = sum(1 for ev in recent if ev.get("reemit_attempted"))
    last = recent[-1]
    last_turn = str(last.get("turn_id") or "")
    last_reason = str(last.get("primary_reason") or "format_error")
    short_turn = last_turn[:8] if last_turn else "unknown"
    line = (
        f"format_failures_recent: {len(recent)} "
        f"(last {short_turn}, {last_reason}; fallbacks={fallback_count}; nonzero=defect)"
    )
    return {
        "recent_count": len(recent),
        "fallback_count": fallback_count,
        "reemit_count": reemit_count,
        "last_turn_id": last_turn,
        "last_reason": last_reason,
        "last_timestamp_utc": str(last.get("timestamp_utc") or ""),
        "inventory_line": line,
    }
