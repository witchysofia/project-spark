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
    opened_line_reclassified_chars: int = 0,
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
        "opened_line_reclassified_chars": max(0, int(opened_line_reclassified_chars or 0)),
        "status_after": str(status_after or "done"),
        "diagnostic_note": (
            "logged format events include rescued/re-emitted turns; "
            "nonzero fallback_used count signals an unrecovered failure"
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
            "logged_count": 0,
            "fallback_count": 0,
            "rescued_count": 0,
            "reemit_count": 0,
            "last_turn_id": "",
            "last_reason": "",
            "last_timestamp_utc": "",
            "inventory_line": "format_failures_recent: 0 (logged=0; fallbacks=0; rescued=0)",
        }

    fallback_count = sum(1 for ev in recent if ev.get("fallback_used"))
    rescued_count = sum(1 for ev in recent if ev.get("rescued_by_parser"))
    reemit_count = sum(1 for ev in recent if ev.get("reemit_attempted"))
    last = recent[-1]
    last_turn = str(last.get("turn_id") or "")
    last_reason = str(last.get("primary_reason") or "format_error")
    last_assertions = [
        str(a).strip() for a in (last.get("failed_assertions") or []) if str(a).strip()
    ]
    extra_assertions = [a for a in last_assertions if a != last_reason]
    extra_marker = f" (+{len(extra_assertions)})" if extra_assertions else ""
    short_turn = last_turn[:8] if last_turn else "unknown"
    line = (
        f"format_failures_recent: {len(recent)} "
        f"(last {short_turn}, {last_reason}{extra_marker}; "
        f"logged={len(recent)}; fallbacks={fallback_count}; rescued={rescued_count})"
    )
    return {
        "recent_count": len(recent),
        "logged_count": len(recent),
        "fallback_count": fallback_count,
        "rescued_count": rescued_count,
        "reemit_count": reemit_count,
        "last_turn_id": last_turn,
        "last_reason": last_reason,
        "last_timestamp_utc": str(last.get("timestamp_utc") or ""),
        "inventory_line": line,
    }


def find_format_failure_for_turn(
    turn_id: str,
    *,
    stats_dir: str | Path | None = None,
    lookback: int = 50,
) -> dict[str, Any] | None:
    """Return a concise in-band notice dict if `turn_id` logged a format failure, else None."""
    target = str(turn_id or "").strip()
    if not target:
        return None
    recent = load_format_failure_events(stats_dir=stats_dir, limit=max(1, int(lookback)))
    match: dict[str, Any] | None = None
    for ev in reversed(recent):
        if str(ev.get("turn_id") or "").strip() == target:
            match = ev
            break
    if match is None:
        return None

    ts_utc = str(match.get("timestamp_utc") or "")
    reason = str(match.get("primary_reason") or "format_error").strip()
    assertions = [str(a) for a in (match.get("failed_assertions") or []) if str(a).strip()]
    rescued = bool(match.get("rescued_by_parser", False))
    fallback = bool(match.get("fallback_used", False))
    reemit_tried = bool(match.get("reemit_attempted", False))
    reemit_ok = bool(match.get("reemit_succeeded", False))
    assert_str = ",".join(assertions) if assertions else reason
    notice_line = (
        f"prev_turn_format_notice: your last reply ({target[:8]} at {ts_utc or 'unknown'}) "
        f"recorded {reason} (assertions={assert_str}; "
        f"rescued_by_parser={'true' if rescued else 'false'}; "
        f"fallback_used={'true' if fallback else 'false'}; "
        f"reemit_attempted={'true' if reemit_tried else 'false'}; entity-scoped)"
    )
    assertion_set = set(assertions) | {reason}
    action_hints: list[str] = []
    if "missing_emotion_tag" in assertion_set or "malformed_emotion_tag" in assertion_set:
        action_hints.append(
            "close this turn with `<emotion>label | brief reason</emotion>` on the final line"
        )
    if "missing_shadow_close" in assertion_set or "start_tag_reclassified_as_body" in assertion_set:
        action_hints.append(
            "close `</shadow>` BEFORE `opened: <slug>` and put `opened: <slug>` on its own line"
        )
    if "missing_opened_tag" in assertion_set or "invalid_opened_tag" in assertion_set:
        action_hints.append("emit `opened: <allowed_slug>` on its own line right after `</shadow>`")
    if not action_hints:
        action_hints.append(
            f"satisfy all turn-format assertions cleanly on this turn (prior issue: {assert_str})"
        )
    instruction_line = (
        f"Previous turn ({target[:8]} at {ts_utc or 'unknown'}) missed format ({assert_str}): "
        + "; ".join(action_hints)
        + "."
    )
    return {
        "turn_id": target,
        "timestamp_utc": ts_utc,
        "primary_reason": reason,
        "failed_assertions": assertions,
        "rescued_by_parser": rescued,
        "fallback_used": fallback,
        "reemit_attempted": reemit_tried,
        "reemit_succeeded": reemit_ok,
        "notice_line": notice_line,
        "instruction_line": instruction_line,
    }


def summarize_format_failures_for_tool(
    *,
    stats_dir: str | Path | None = None,
    recent_limit: int = 10,
    max_age_hours: int = DEFAULT_MAX_AGE_HOURS,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Summarize entity-scoped `format_failures.jsonl` for `read_telemetry_summary(stream='format')`."""
    all_events = load_format_failure_events(stats_dir=stats_dir)
    ref_now = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=dt.timezone.utc)
    else:
        ref_now = ref_now.astimezone(dt.timezone.utc)
    cutoff = ref_now - dt.timedelta(hours=max(1, int(max_age_hours)))

    by_reason: dict[str, int] = {}
    by_assertion: dict[str, int] = {}
    recent_72h = 0
    fallback_total = 0
    rescued_total = 0
    reemit_attempted_total = 0
    for ev in all_events:
        reason = str(ev.get("primary_reason") or "unknown")
        by_reason[reason] = by_reason.get(reason, 0) + 1
        seen_in_ev: set[str] = set()
        for a in ev.get("failed_assertions") or []:
            clean_a = str(a).strip()
            if clean_a and clean_a not in seen_in_ev:
                seen_in_ev.add(clean_a)
                by_assertion[clean_a] = by_assertion.get(clean_a, 0) + 1
        if ev.get("fallback_used"):
            fallback_total += 1
        if ev.get("rescued_by_parser"):
            rescued_total += 1
        if ev.get("reemit_attempted"):
            reemit_attempted_total += 1
        ev_dt = _parse_iso_utc(ev.get("timestamp_utc"))
        if ev_dt is None or ev_dt >= cutoff:
            recent_72h += 1

    limit = max(1, min(50, int(recent_limit or 10)))
    recent_rows = [
        {
            "timestamp_utc": str(ev.get("timestamp_utc") or ""),
            "turn_id": str(ev.get("turn_id") or ""),
            "session_id": str(ev.get("session_id") or ""),
            "chip_id": str(ev.get("chip_id") or ""),
            "model": str(ev.get("model") or ""),
            "primary_reason": str(ev.get("primary_reason") or ""),
            "failed_assertions": list(ev.get("failed_assertions") or []),
            "rescued_by_parser": bool(ev.get("rescued_by_parser", False)),
            "fallback_used": bool(ev.get("fallback_used", False)),
            "reemit_attempted": bool(ev.get("reemit_attempted", False)),
            "reemit_succeeded": bool(ev.get("reemit_succeeded", False)),
            "opened_line_reclassified_chars": max(0, int(ev.get("opened_line_reclassified_chars") or 0)),
            "status_after": str(ev.get("status_after") or "done"),
        }
        for ev in all_events[-limit:]
    ]
    return {
        "ok": True,
        "evidence": "MEASURED",
        "stream": "format",
        "entity_scoped": True,
        "summary": {
            "total_events": len(all_events),
            "recent_72h_count": recent_72h,
            "fallback_count": fallback_total,
            "rescued_by_parser_count": rescued_total,
            "reemit_attempted_count": reemit_attempted_total,
            "by_primary_reason": by_reason,
            "by_assertion": by_assertion,
        },
        "recent": recent_rows,
        "recent_returned": len(recent_rows),
    }
