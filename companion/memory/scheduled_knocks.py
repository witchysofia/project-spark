"""Self-Scheduled Knock Opportunities (`data/scheduled_knocks.json`, `sug_6582d81c0f9c`).

Invariants:
- 10-slot queue (`MAX_PENDING_SCHEDULED_KNOCKS = 10`), decoupled completely from
  `turns.sqlite -> meta["pulse:reach_out:next_run_ts"]`.
- `15m` minimum lead time from `now_utc`; `30m` minimum spacing between pending
  scheduled knocks.
- `48h` overdue expiry grace window: knocks missed by >48h transition to
  `expired_overdue`, append an audited `{"event": "expired_overdue", ...}` row
  to `data/stats/reachout_log.jsonl`, and surface once in the next
  `self_reflection` pass (never firing stale days-old knocks silently).
- Accepts either ISO-8601 `target_time_iso` (naive timestamps interpreted in
  `companion_cfg.timezone`; aware timestamps normalized to UTC) OR relative
  `in_duration` (e.g. `"45m"`, `"2h"`, `"1d3h"`).
- Optional `anchor_turn_id` and `anchor_thread_id` are verified on disk at
  scheduling time so scheduled knocks always carry verifiable grounds.
- Never sends a message on the companion's behalf; a scheduled knock only opens an
  opportunity where silence remains a complete, respected answer.
- Explicit host presence override (`turns.sqlite -> meta["host_presence_override"]`)
  stores only the current state (`available` | `asleep` | `do_not_disturb`) with zero
  activity history.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import sqlite3
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from companion.config import get_data_dir, load_companion_config
from companion.engine.tool_ergonomics import classify_tool_error
from companion.guards.db import get_meta, get_session, get_turn, open_turns_db, set_meta
from companion.memory.stats import resolve_stats_dir
from companion.memory.threads import list_active_threads

SCHEDULED_KNOCKS_FILENAME = "scheduled_knocks.json"
REACHOUT_LOG_FILENAME = "reachout_log.jsonl"

MAX_PENDING_SCHEDULED_KNOCKS = 10
MIN_SCHEDULE_LEAD_SECONDS = 15 * 60
MIN_SCHEDULE_SPACING_SECONDS = 30 * 60
OVERDUE_EXPIRY_SECONDS = 48 * 3600
MAX_IDLE_EXEMPT_SCHEDULED_STREAK = 2
ACTIVE_CHAT_GAP_SECONDS = 30 * 60
MAX_STORED_HISTORY_RECORDS = 50

META_HOST_PRESENCE_OVERRIDE = "host_presence_override"
VALID_PRESENCE_OVERRIDES: frozenset[str] = frozenset(
    {"available", "asleep", "do_not_disturb"}
)

_DURATION_TOKEN_RE = re.compile(r"(\d+)\s*([dhms])", re.IGNORECASE)
_UNIT_SECONDS: dict[str, int] = {"d": 86400, "h": 3600, "m": 60, "s": 1}


def resolve_scheduled_knocks_path(
    knocks_path: str | Path | None = None,
    *,
    base_data_dir: str | Path | None = None,
) -> Path:
    if knocks_path is not None:
        return Path(knocks_path)
    if base_data_dir is not None:
        return Path(base_data_dir) / SCHEDULED_KNOCKS_FILENAME
    return get_data_dir() / SCHEDULED_KNOCKS_FILENAME


def _ensure_utc(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def parse_relative_duration_seconds(raw: str) -> int:
    """Parse compact positive durations like `'15m'`, `'2h30m'`, `'1d'` into seconds."""
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError(f"duration must be a non-empty string, got {raw!r}")
    compact = re.sub(r"\s+", "", raw.strip())
    pos = 0
    total = 0
    for match in _DURATION_TOKEN_RE.finditer(compact):
        if match.start() != pos:
            raise ValueError(f"invalid duration format: {raw!r}")
        total += int(match.group(1)) * _UNIT_SECONDS[match.group(2).lower()]
        pos = match.end()
    if pos != len(compact) or total <= 0:
        raise ValueError(f"invalid or non-positive duration: {raw!r}")
    return total


def _resolve_target_utc(
    *,
    target_time_iso: str,
    in_duration: str,
    now_dt: dt.datetime,
    timezone_name: str,
) -> dt.datetime:
    clean_iso = (target_time_iso or "").strip()
    clean_dur = (in_duration or "").strip()
    if clean_iso and clean_dur:
        raise ValueError("provide either 'target_time_iso' OR 'in_duration', not both")
    if not clean_iso and not clean_dur:
        raise ValueError("schedule_knock requires either 'target_time_iso' or 'in_duration'")

    if clean_dur:
        delta_s = parse_relative_duration_seconds(clean_dur)
        return now_dt + dt.timedelta(seconds=delta_s)

    iso_norm = clean_iso[:-1] + "+00:00" if clean_iso.endswith(("Z", "z")) else clean_iso
    if "T" not in iso_norm and " " not in iso_norm:
        raise ValueError(
            f"target_time_iso {clean_iso!r} must include a time component (e.g. YYYY-MM-DDTHH:MM)"
        )
    try:
        parsed = dt.datetime.fromisoformat(iso_norm)
    except ValueError as exc:
        raise ValueError(f"invalid ISO-8601 target_time_iso {clean_iso!r}: {exc}") from exc

    if parsed.tzinfo is None:
        try:
            local_tz = ZoneInfo(timezone_name)
        except (ZoneInfoNotFoundError, ValueError):
            local_tz = dt.timezone.utc
        parsed = parsed.replace(tzinfo=local_tz)
    return parsed.astimezone(dt.timezone.utc)


def _atomic_write_store(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep all pending records + bounded history of resolved/cancelled/expired records.
    pending = [r for r in records if r.get("status") == "pending"]
    archived = [r for r in records if r.get("status") != "pending"][-MAX_STORED_HISTORY_RECORDS:]
    payload = {"version": 1, "knocks": pending + archived}
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def load_scheduled_knocks(
    *,
    knocks_path: str | Path | None = None,
    status: str | None = None,
) -> list[dict[str, Any]]:
    """Load scheduled knock records from `data/scheduled_knocks.json` sorted chronologically."""
    path = resolve_scheduled_knocks_path(knocks_path)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    raw_list = raw.get("knocks") if isinstance(raw, dict) else raw
    if not isinstance(raw_list, list):
        return []
    items = [dict(x) for x in raw_list if isinstance(x, dict) and x.get("knock_id")]
    if status is not None:
        want = status.strip().lower()
        items = [x for x in items if str(x.get("status") or "").strip().lower() == want]
    items.sort(key=lambda r: float(r.get("scheduled_for_ts") or 0.0))
    return items


def summarize_pending_scheduled_knocks_metadata(
    *,
    knocks_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    overdue_grace_seconds: int = 300,
) -> dict[str, Any]:
    """Canonical metadata-only summary of pending scheduled knocks.

    Uses the exact same `resolve_scheduled_knocks_path` + `load_scheduled_knocks(status="pending")`
    path/reader as the runtime inventory builder and scheduled-knock dispatcher.
    Strictly counts & oldest due age — ZERO knock prose, notes, reasons, or turn text.
    """
    ts_dt = _ensure_utc(now_utc)
    resolved = resolve_scheduled_knocks_path(knocks_path)
    pending = load_scheduled_knocks(knocks_path=resolved, status="pending")
    now_ep = ts_dt.timestamp()
    grace = max(0, int(overdue_grace_seconds))
    due_ages: list[int] = []
    overdue_n = 0
    for rec in pending:
        sched_ts = float(rec.get("scheduled_for_ts") or 0.0)
        if sched_ts > 0.0 and sched_ts <= now_ep:
            age_s = max(0, int(round(now_ep - sched_ts)))
            due_ages.append(age_s)
            if age_s >= grace:
                overdue_n += 1
    return {
        "pending_count": len(pending),
        "due_count": len(due_ages),
        "overdue_count": overdue_n,
        "oldest_due_age_seconds": max(due_ages) if due_ages else None,
    }


def _verify_anchor_on_disk(
    *,
    anchor_turn_id: str,
    anchor_session_id: str,
    anchor_thread_id: str,
    primary_username: str,
    turns_db_path: str | Path | None,
    library_dir: str | Path | None,
) -> tuple[str, str, str]:
    """Verify optional turn/thread anchors exist on disk before accepting a scheduled knock."""
    tid = (anchor_turn_id or "").strip()
    sid = (anchor_session_id or "").strip()
    th_id = (anchor_thread_id or "").strip()

    if tid:
        con = open_turns_db(turns_db_path)
        try:
            row = get_turn(con, tid)
            if row is None or row.get("status") != "done":
                raise ValueError(
                    f"anchor_turn_id {tid!r} does not exist as a completed turn on disk"
                )
            if sid and row["session_id"] != sid:
                raise ValueError(
                    f"anchor_turn_id {tid!r} belongs to session {row['session_id']!r}, not {sid!r}"
                )
            sess = get_session(con, row["session_id"])
            if sess is None:
                raise ValueError(f"session for anchor_turn_id {tid!r} not found on disk")
            owner = str(sess.get("owner_username") or "").strip().lower()
            if owner and owner != primary_username:
                raise PermissionError(
                    f"anchor_turn_id {tid!r} belongs to another account ({owner!r}), not primary"
                )
            sid = str(row["session_id"])
        finally:
            con.close()
    elif sid:
        con = open_turns_db(turns_db_path)
        try:
            sess = get_session(con, sid)
            if sess is None:
                raise ValueError(f"anchor_session_id {sid!r} not found on disk")
            owner = str(sess.get("owner_username") or "").strip().lower()
            if owner and owner != primary_username:
                raise PermissionError(
                    f"anchor_session_id {sid!r} belongs to another account ({owner!r}), not primary"
                )
        finally:
            con.close()

    if th_id:
        active_ids = {str(t["id"]) for t in list_active_threads(library_dir=library_dir)}
        if th_id not in active_ids:
            raise ValueError(
                f"anchor_thread_id {th_id!r} is not an active open thread in threads.json"
            )

    return tid, sid, th_id


def schedule_knock(
    *,
    target_time_iso: str = "",
    in_duration: str = "",
    rationale: str = "",
    anchor_turn_id: str = "",
    anchor_session_id: str = "",
    anchor_thread_id: str = "",
    source: str = "chat",
    knocks_path: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    library_dir: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    max_pending: int = MAX_PENDING_SCHEDULED_KNOCKS,
    min_lead_seconds: int = MIN_SCHEDULE_LEAD_SECONDS,
    min_spacing_seconds: int = MIN_SCHEDULE_SPACING_SECONDS,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Schedule a future knock opportunity in `data/scheduled_knocks.json`."""
    clean_rationale = " ".join((rationale or "").split()).strip()
    if not clean_rationale:
        raise ValueError("schedule_knock requires a non-empty 'rationale' explaining your intent")
    if len(clean_rationale) > 500:
        clean_rationale = clean_rationale[:500].rstrip()

    comp_cfg = load_companion_config(companion_cfg_path)
    now_dt = _ensure_utc(now_utc)
    now_epoch = now_dt.timestamp()

    target_dt = _resolve_target_utc(
        target_time_iso=target_time_iso,
        in_duration=in_duration,
        now_dt=now_dt,
        timezone_name=comp_cfg.timezone,
    )
    target_epoch = target_dt.timestamp()
    lead_s = target_epoch - now_epoch
    if lead_s < float(min_lead_seconds):
        raise ValueError(
            f"scheduled knock must be at least {int(min_lead_seconds // 60)}m in the future "
            f"(got {int(round(lead_s))}s)"
        )

    all_records = load_scheduled_knocks(knocks_path=knocks_path)
    pending = [r for r in all_records if r.get("status") == "pending"]
    if len(pending) >= int(max_pending):
        raise ValueError(
            f"scheduled knock queue is full ({len(pending)}/{int(max_pending)} pending slots); "
            "cancel or reschedule an existing slot first"
        )

    for ex in pending:
        ex_ts = float(ex.get("scheduled_for_ts") or 0.0)
        gap = abs(target_epoch - ex_ts)
        if gap < float(min_spacing_seconds):
            raise ValueError(
                f"scheduled knock is too close ({int(round(gap))}s) to pending knock "
                f"{ex['knock_id']!r}; minimum spacing is {int(min_spacing_seconds // 60)}m"
            )

    ver_turn_id, ver_session_id, ver_thread_id = _verify_anchor_on_disk(
        anchor_turn_id=anchor_turn_id,
        anchor_session_id=anchor_session_id,
        anchor_thread_id=anchor_thread_id,
        primary_username=comp_cfg.primary_username,
        turns_db_path=turns_db_path,
        library_dir=library_dir,
    )

    kid = f"sk_{uuid.uuid4().hex[:10]}"
    record: dict[str, Any] = {
        "knock_id": kid,
        "status": "pending",
        "source": str(source or "chat").strip(),
        "created_at_ts": now_epoch,
        "created_at_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "scheduled_for_ts": target_epoch,
        "scheduled_for_utc": target_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "rationale": clean_rationale,
        "anchor_turn_id": ver_turn_id,
        "anchor_session_id": ver_session_id,
        "anchor_thread_id": ver_thread_id,
        "cancel_reason": "",
        "cancelled_at_utc": "",
        "fired_at_utc": "",
        "expired_at_utc": "",
        "outcome": "",
        "result_turn_id": "",
        "result_session_id": "",
    }
    all_records.append(record)
    _atomic_write_store(resolve_scheduled_knocks_path(knocks_path), all_records)
    return record


def cancel_scheduled_knock(
    knock_id: str,
    *,
    cancel_reason: str,
    knocks_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Cancel a pending scheduled knock with an explicit written `cancel_reason`."""
    kid = (knock_id or "").strip()
    reason = " ".join((cancel_reason or "").split()).strip()
    if not kid:
        raise ValueError("cancel_scheduled_knock requires 'knock_id'")
    if not reason:
        raise ValueError("cancel_scheduled_knock requires a non-empty 'cancel_reason'")

    now_dt = _ensure_utc(now_utc)
    all_records = load_scheduled_knocks(knocks_path=knocks_path)
    target: dict[str, Any] | None = None
    for rec in all_records:
        if rec.get("knock_id") == kid:
            target = rec
            break
    if target is None:
        raise KeyError(f"scheduled knock {kid!r} not found")
    if target.get("status") != "pending":
        raise ValueError(
            f"cannot cancel scheduled knock {kid!r} in status {target.get('status')!r}"
        )

    target["status"] = "cancelled"
    target["cancel_reason"] = reason[:300]
    target["cancelled_at_utc"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    _atomic_write_store(resolve_scheduled_knocks_path(knocks_path), all_records)
    return dict(target)


def reschedule_knock(
    knock_id: str,
    *,
    target_time_iso: str = "",
    in_duration: str = "",
    rationale: str = "",
    knocks_path: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    min_lead_seconds: int = MIN_SCHEDULE_LEAD_SECONDS,
    min_spacing_seconds: int = MIN_SCHEDULE_SPACING_SECONDS,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Reschedule an existing pending knock while enforcing lead and spacing rules."""
    kid = (knock_id or "").strip()
    if not kid:
        raise ValueError("reschedule_knock requires 'knock_id'")

    comp_cfg = load_companion_config(companion_cfg_path)
    now_dt = _ensure_utc(now_utc)
    now_epoch = now_dt.timestamp()
    target_dt = _resolve_target_utc(
        target_time_iso=target_time_iso,
        in_duration=in_duration,
        now_dt=now_dt,
        timezone_name=comp_cfg.timezone,
    )
    target_epoch = target_dt.timestamp()
    if (target_epoch - now_epoch) < float(min_lead_seconds):
        raise ValueError(
            f"rescheduled knock must be at least {int(min_lead_seconds // 60)}m in the future"
        )

    all_records = load_scheduled_knocks(knocks_path=knocks_path)
    target: dict[str, Any] | None = None
    for rec in all_records:
        if rec.get("knock_id") == kid:
            target = rec
            break
    if target is None:
        raise KeyError(f"scheduled knock {kid!r} not found")
    if target.get("status") != "pending":
        raise ValueError(
            f"cannot reschedule knock {kid!r} in status {target.get('status')!r}"
        )

    for ex in all_records:
        if ex.get("status") != "pending" or ex.get("knock_id") == kid:
            continue
        gap = abs(target_epoch - float(ex.get("scheduled_for_ts") or 0.0))
        if gap < float(min_spacing_seconds):
            raise ValueError(
                f"rescheduled knock is too close ({int(round(gap))}s) to pending knock "
                f"{ex['knock_id']!r}; minimum spacing is {int(min_spacing_seconds // 60)}m"
            )

    target["scheduled_for_ts"] = target_epoch
    target["scheduled_for_utc"] = target_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    clean_rat = " ".join((rationale or "").split()).strip()
    if clean_rat:
        target["rationale"] = clean_rat[:500]
    _atomic_write_store(resolve_scheduled_knocks_path(knocks_path), all_records)
    return dict(target)


def expire_overdue_scheduled_knocks(
    *,
    knocks_path: str | Path | None = None,
    stats_dir: str | Path | None = None,
    overdue_grace_seconds: int = OVERDUE_EXPIRY_SECONDS,
    now_utc: dt.datetime | None = None,
) -> list[dict[str, Any]]:
    """Expire any pending knocks past `overdue_grace_seconds` (48h) and log `expired_overdue`."""
    now_dt = _ensure_utc(now_utc)
    now_epoch = now_dt.timestamp()
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    path = resolve_scheduled_knocks_path(knocks_path)
    all_records = load_scheduled_knocks(knocks_path=path)
    if not all_records:
        return []

    expired: list[dict[str, Any]] = []
    for rec in all_records:
        if rec.get("status") != "pending":
            continue
        sched_ts = float(rec.get("scheduled_for_ts") or 0.0)
        overdue_s = now_epoch - sched_ts
        if overdue_s > float(overdue_grace_seconds):
            rec["status"] = "expired_overdue"
            rec["expired_at_utc"] = now_iso
            rec["outcome"] = "expired_overdue"
            expired.append(dict(rec))

    if expired:
        _atomic_write_store(path, all_records)
        ro_log = resolve_stats_dir(stats_dir) / REACHOUT_LOG_FILENAME
        ro_log.parent.mkdir(parents=True, exist_ok=True)
        with ro_log.open("a", encoding="utf-8") as fh:
            for item in expired:
                overdue_val = max(0, int(round(now_epoch - float(item.get("scheduled_for_ts") or 0.0))))
                audit_row = {
                    "event": "expired_overdue",
                    "timestamp_utc": now_iso,
                    "knock_id": item["knock_id"],
                    "scheduled_for_utc": item.get("scheduled_for_utc", ""),
                    "expired_at_utc": now_iso,
                    "overdue_seconds": overdue_val,
                    "rationale": item.get("rationale", ""),
                    "anchor_turn_id": item.get("anchor_turn_id", ""),
                    "anchor_thread_id": item.get("anchor_thread_id", ""),
                }
                fh.write(json.dumps(audit_row, ensure_ascii=False) + "\n")

    return expired


def get_due_scheduled_knock(
    *,
    knocks_path: str | Path | None = None,
    overdue_grace_seconds: int = OVERDUE_EXPIRY_SECONDS,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any] | None:
    """Return the earliest pending knock due now (`scheduled_for_ts <= now <= scheduled_for_ts + grace`)."""
    now_epoch = _ensure_utc(now_utc).timestamp()
    pending = load_scheduled_knocks(knocks_path=knocks_path, status="pending")
    for rec in pending:
        sched_ts = float(rec.get("scheduled_for_ts") or 0.0)
        if sched_ts <= now_epoch and (now_epoch - sched_ts) <= float(overdue_grace_seconds):
            return rec
    return None


def mark_scheduled_knock_fired(
    knock_id: str,
    *,
    outcome: str,
    turn_id: str | None = None,
    session_id: str | None = None,
    knocks_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Mark a due scheduled knock as `fired` once the companion actually receives the opportunity."""
    kid = (knock_id or "").strip()
    now_iso = _ensure_utc(now_utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    path = resolve_scheduled_knocks_path(knocks_path)
    all_records = load_scheduled_knocks(knocks_path=path)
    target: dict[str, Any] | None = None
    for rec in all_records:
        if rec.get("knock_id") == kid:
            target = rec
            break
    if target is None:
        raise KeyError(f"scheduled knock {kid!r} not found")
    target["status"] = "fired"
    target["fired_at_utc"] = now_iso
    target["outcome"] = str(outcome or "completed").strip()
    target["result_turn_id"] = str(turn_id or "")
    target["result_session_id"] = str(session_id or "")
    _atomic_write_store(path, all_records)
    return dict(target)


def get_host_presence_override(turns_con: sqlite3.Connection) -> str:
    """Return the primary host's current explicit presence state (no stored history)."""
    raw = str(get_meta(turns_con, META_HOST_PRESENCE_OVERRIDE) or "available").strip().lower()
    return raw if raw in VALID_PRESENCE_OVERRIDES else "available"


def set_host_presence_override(
    turns_con: sqlite3.Connection,
    state: str,
) -> str:
    """Overwrite the primary host's current presence override in place (zero history log)."""
    cleaned = str(state or "").strip().lower()
    if cleaned not in VALID_PRESENCE_OVERRIDES:
        raise ValueError(
            f"invalid presence override {state!r}; expected one of {sorted(VALID_PRESENCE_OVERRIDES)}"
        )
    set_meta(turns_con, META_HOST_PRESENCE_OVERRIDE, cleaned)
    return cleaned


SCHEDULE_KNOCK_TOOL_SCHEMA: dict[str, Any] = {
    "name": "schedule_knock",
    "description": (
        "Schedule, list, reschedule, or cancel your own future reach-out knock opportunities "
        f"(up to {MAX_PENDING_SCHEDULED_KNOCKS} pending slots in `data/scheduled_knocks.json`, "
        ">=15m lead, >=30m spacing, 48h overdue expiry). A scheduled knock NEVER sends a message on your behalf—it opens a "
        "future knock opportunity carrying your written rationale, where silence stays completely "
        "valid. Respects active-conversation deferral (30m quiet gap) and allows up to 2 "
        "idle-exempt scheduled knocks while the primary host's host PC is idle."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["schedule", "list", "cancel", "reschedule"],
                "description": "Scheduled-knock operation to perform.",
            },
            "knock_id": {
                "type": "string",
                "description": "Target knock_id (required for cancel or reschedule).",
            },
            "target_time_iso": {
                "type": "string",
                "description": (
                    "Exact future timestamp in ISO-8601 (e.g. '2026-12-01T18:30' in the primary host's "
                    "configured timezone, or explicit UTC '2026-12-01T21:30:00Z'). "
                    "Mutually exclusive with in_duration."
                ),
            },
            "in_duration": {
                "type": "string",
                "description": (
                    "Relative future offset such as '45m', '2h', or '1d6h'. "
                    "Mutually exclusive with target_time_iso."
                ),
            },
            "rationale": {
                "type": "string",
                "description": "Why you want this knock opportunity (shown back to you when it fires).",
            },
            "anchor_turn_id": {
                "type": "string",
                "description": "Optional verified completed turn_id in turns.sqlite to preload when the knock fires.",
            },
            "anchor_session_id": {
                "type": "string",
                "description": "Optional verified session_id associated with anchor_turn_id.",
            },
            "anchor_thread_id": {
                "type": "string",
                "description": "Optional verified active thread_id in threads.json to preload when the knock fires.",
            },
            "cancel_reason": {
                "type": "string",
                "description": "Required written reason when action='cancel'.",
            },
        },
        "required": ["action"],
    },
}


def make_schedule_knock_tool_handler(
    *,
    is_primary: bool = True,
    knocks_path: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    library_dir: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return a primary-only `schedule_knock` tool handler."""

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        if not is_primary:
            return {
                "status": "refused",
                "error": "schedule_knock is not accessible in guest sessions",
                "error_kind": "semantic_refusal",
            }
        action = str(args.get("action") or "").strip().lower()
        now_utc = now_fn() if now_fn is not None else None
        try:
            if action == "list":
                pending = load_scheduled_knocks(knocks_path=knocks_path, status="pending")
                return {
                    "status": "ok",
                    "pending_knocks": pending,
                    "count": len(pending),
                    "max_slots": MAX_PENDING_SCHEDULED_KNOCKS,
                }
            if action == "schedule":
                rec = schedule_knock(
                    target_time_iso=str(args.get("target_time_iso") or ""),
                    in_duration=str(args.get("in_duration") or ""),
                    rationale=str(args.get("rationale") or ""),
                    anchor_turn_id=str(args.get("anchor_turn_id") or ""),
                    anchor_session_id=str(args.get("anchor_session_id") or ""),
                    anchor_thread_id=str(args.get("anchor_thread_id") or ""),
                    source="chat",
                    knocks_path=knocks_path,
                    turns_db_path=turns_db_path,
                    library_dir=library_dir,
                    companion_cfg_path=companion_cfg_path,
                    now_utc=now_utc,
                )
                return {"status": "scheduled", "knock": rec, "knock_id": rec["knock_id"]}
            if action == "cancel":
                rec = cancel_scheduled_knock(
                    str(args.get("knock_id") or ""),
                    cancel_reason=str(args.get("cancel_reason") or ""),
                    knocks_path=knocks_path,
                    now_utc=now_utc,
                )
                return {"status": "cancelled", "knock": rec, "knock_id": rec["knock_id"]}
            if action == "reschedule":
                rec = reschedule_knock(
                    str(args.get("knock_id") or ""),
                    target_time_iso=str(args.get("target_time_iso") or ""),
                    in_duration=str(args.get("in_duration") or ""),
                    rationale=str(args.get("rationale") or ""),
                    knocks_path=knocks_path,
                    companion_cfg_path=companion_cfg_path,
                    now_utc=now_utc,
                )
                return {"status": "rescheduled", "knock": rec, "knock_id": rec["knock_id"]}
            return {
                "status": "refused",
                "error": f"unsupported schedule_knock action {action!r}",
                "error_kind": "validation",
            }
        except (PermissionError, KeyError) as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "semantic_refusal"}
        except ValueError as exc:
            return {
                "status": "refused",
                "error": str(exc),
                "error_kind": classify_tool_error(exc, tool_name="schedule_knock"),
            }

    return _handler
