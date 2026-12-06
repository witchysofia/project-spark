"""30-day persistent native thinking store (`sug_d754e4361c95`, `sug_21dd1f7544f8`).

Design & Privacy Guarantees:
- Raw native thinking (`reasoning_content` / Gemini thought summaries) is saved per
  completed primary-user turn in `data/thinking/ephemeral/<turn_id>.json` with a
  strict **30-day retention window** from the turn timestamp.
- Unattached ephemeral traces older than 30 days are permanently discarded by
  `prune_expired_thinking()`.
- `attach_thinking(mistake_id, turn_ids)` copies still-in-retention turn traces into
  `data/thinking/pinned/<mistake_id>/<turn_id>.json`, exempting them permanently from
  the 30-day expiration sweep.
- `read_mistake_thinking(mistake_id, turn_id?)` **structurally requires** an existing
  `mistake_id` in `data/library/mistakes.json` and reads ONLY from
  `data/thinking/pinned/<mistake_id>/` (reaches any past session, survives retention).
- `read_session_thinking(turn_id?, count=1)` reads ephemeral traces strictly within
  the **current active session** (primary-only, never reaches other sessions, never
  injected automatically into context, every reach recorded in `companion.jsonl`).
- `data/thinking` remains hard-denied in `scaffold_read.py`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from companion.config import get_data_dir
from companion.logging_store import log_companion_event
from companion.memory.library import load_library_block

THINKING_RETENTION_DAYS: int = 30
THINKING_RETENTION_SECONDS: float = float(THINKING_RETENTION_DAYS * 86400)
MAX_SESSION_THINKING_COUNT: int = 20
MAX_TRACE_CHARS_PER_TURN: int = 8_000
MAX_SESSION_THINKING_TOTAL_CHARS: int = 24_000
MISSING_TRACE_MESSAGE: str = (
    "you don't remember what you thought in this turn, the trace was not kept"
)
_MAX_CHARS_PER_ROUND: int = 32_000
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,80}$")


def resolve_thinking_dir(thinking_dir: str | Path | None = None) -> Path:
    if thinking_dir is not None:
        return Path(thinking_dir)
    return get_data_dir() / "thinking"


def _ephemeral_dir(thinking_dir: str | Path | None = None) -> Path:
    return resolve_thinking_dir(thinking_dir) / "ephemeral"


def _pinned_dir(mistake_id: str, thinking_dir: str | Path | None = None) -> Path:
    return resolve_thinking_dir(thinking_dir) / "pinned" / mistake_id


def _now_dt(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _validate_safe_id(raw: str, *, field_name: str) -> str:
    clean = str(raw or "").strip()
    if not _SAFE_ID_RE.fullmatch(clean):
        raise ValueError(f"invalid {field_name}: {raw!r}")
    return clean


def _require_mistake_exists(
    mistake_id: str,
    *,
    library_dir: str | Path | None = None,
) -> str:
    mid = _validate_safe_id(mistake_id, field_name="mistake_id")
    blk = load_library_block("mistakes", library_dir=library_dir)
    if blk is None or not any(c.id == mid for c in blk.claims):
        raise KeyError(
            f"mistake_id {mid!r} does not exist in active mistakes.json; "
            "thinking can only be attached to or read through an existing mistake record"
        )
    return mid


def prune_expired_thinking(
    *,
    thinking_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> int:
    """Permanently delete unattached ephemeral thinking files older than 30 days."""
    eph = _ephemeral_dir(thinking_dir)
    if not eph.is_dir():
        return 0
    now_ts = _now_dt(now_utc).timestamp() if now_utc is not None else time.time()
    cutoff = now_ts - THINKING_RETENTION_SECONDS
    removed = 0
    for path in sorted(eph.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            created_at = float(raw.get("created_at") or 0.0) if isinstance(raw, dict) else 0.0
        except (OSError, ValueError, TypeError):
            created_at = 0.0
        if created_at <= 0.0:
            try:
                created_at = path.stat().st_mtime
            except OSError:
                continue
        if created_at < cutoff:
            try:
                path.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    return removed


def save_ephemeral_thinking(
    *,
    turn_id: str,
    session_id: str,
    chip_id: str,
    model: str,
    turn_mode: str = "chat",
    rounds: Sequence[dict[str, Any]],
    is_summary: bool = False,
    created_at: float | None = None,
    created_at_utc: str = "",
    thinking_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> Path | None:
    """Persist a completed primary-user turn's native thinking for 30 days."""
    tid = _validate_safe_id(turn_id, field_name="turn_id")
    clean_rounds: list[dict[str, Any]] = []
    total_chars = 0
    for item in rounds:
        if not isinstance(item, dict):
            continue
        raw_text = str(item.get("text") or "").strip()
        if not raw_text:
            continue
        clipped = raw_text[:_MAX_CHARS_PER_ROUND]
        r_idx = int(item.get("round_index", len(clean_rounds)))
        clean_rounds.append(
            {
                "round_index": r_idx,
                "round_number": int(item.get("round_number", r_idx + 1)),
                "text": clipped,
            }
        )
        total_chars += len(clipped)

    if not clean_rounds:
        return None

    ts_dt = _now_dt(now_utc)
    eff_created = float(created_at) if created_at is not None else ts_dt.timestamp()
    eff_iso = created_at_utc.strip() or dt.datetime.fromtimestamp(
        eff_created, tz=dt.timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")

    payload: dict[str, Any] = {
        "turn_id": tid,
        "session_id": str(session_id or ""),
        "chip_id": str(chip_id or ""),
        "model": str(model or ""),
        "turn_mode": str(turn_mode or "chat"),
        "is_summary": bool(is_summary),
        "created_at": eff_created,
        "created_at_utc": eff_iso,
        "total_chars": total_chars,
        "rounds": clean_rounds,
    }
    target = _ephemeral_dir(thinking_dir) / f"{tid}.json"
    _atomic_write_json(target, payload)
    prune_expired_thinking(thinking_dir=thinking_dir, now_utc=ts_dt)
    return target


def _classify_missing_turns(
    missing_ids: Sequence[str],
    *,
    turns_db_path: str | Path | None,
    primary_username: str,
    now_ts: float,
) -> dict[str, str]:
    """Classify why missing turn_ids lack an ephemeral thinking file without reading prose."""
    clean_ids = [str(t) for t in missing_ids if t]
    if not clean_ids or turns_db_path is None:
        return {}
    db_file = Path(turns_db_path)
    if not db_file.is_file():
        return {}

    from companion.guards.db import open_turns_db

    clean_primary = str(primary_username or "").strip().lower()
    reasons: dict[str, str] = {}
    con = open_turns_db(db_file)
    try:
        placeholders = ",".join("?" for _ in clean_ids)
        rows = con.execute(
            "SELECT t.turn_id, t.role, t.status, t.started_at, t.finished_at, s.owner_username "
            "FROM turns t "
            "LEFT JOIN sessions s ON t.session_id = s.session_id "
            f"WHERE t.turn_id IN ({placeholders})",
            clean_ids,
        ).fetchall()
    finally:
        con.close()

    by_id = {str(r["turn_id"]): dict(r) for r in rows}
    cutoff = now_ts - THINKING_RETENTION_SECONDS
    for tid in clean_ids:
        row = by_id.get(tid)
        if row is None:
            reasons[tid] = "unknown_turn_id"
            continue
        owner = str(row.get("owner_username") or "").strip().lower()
        role = str(row.get("role") or "").strip().lower()
        # Check non-primary session before role/timestamps so guest sessions disclose nothing beyond scope.
        if clean_primary and owner and owner != clean_primary:
            reasons[tid] = "non_primary_session"
            continue
        if role != "assistant":
            reasons[tid] = "not_companion_turn"
            continue
        ts_val = row.get("finished_at") or row.get("started_at")
        try:
            turn_ts = float(ts_val) if ts_val is not None else 0.0
        except (TypeError, ValueError):
            turn_ts = 0.0
        if turn_ts > 0.0 and turn_ts < cutoff:
            reasons[tid] = "expired_past_retention"
            continue
        reasons[tid] = "not_captured_on_turn"
    return reasons


def attach_thinking(
    mistake_id: str,
    turn_ids: Sequence[str] | str,
    *,
    thinking_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    primary_username: str = "",
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Pin one or more turns' native thinking permanently to an existing `mistake_id`."""
    mid = _require_mistake_exists(mistake_id, library_dir=library_dir)
    raw_list = [turn_ids] if isinstance(turn_ids, str) else list(turn_ids or ())
    clean_ids: list[str] = []
    for raw_tid in raw_list:
        tid = _validate_safe_id(str(raw_tid or ""), field_name="turn_id")
        if tid not in clean_ids:
            clean_ids.append(tid)
    if not clean_ids:
        raise ValueError("attach_thinking requires at least one turn_id")

    ts_dt = _now_dt(now_utc)
    prune_expired_thinking(thinking_dir=thinking_dir, now_utc=ts_dt)

    pin_dir = _pinned_dir(mid, thinking_dir)
    eph_dir = _ephemeral_dir(thinking_dir)
    attached: list[str] = []
    already_attached: list[str] = []
    missing_or_expired: list[str] = []

    for tid in clean_ids:
        pinned_path = pin_dir / f"{tid}.json"
        if pinned_path.is_file():
            already_attached.append(tid)
            continue
        eph_path = eph_dir / f"{tid}.json"
        if not eph_path.is_file():
            missing_or_expired.append(tid)
            continue
        try:
            rec = json.loads(eph_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            missing_or_expired.append(tid)
            continue
        if not isinstance(rec, dict):
            missing_or_expired.append(tid)
            continue
        pinned_rec = {
            **rec,
            "attached_to_mistake_id": mid,
            "attached_at_utc": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        _atomic_write_json(pinned_path, pinned_rec)
        attached.append(tid)

    now_ts = ts_dt.timestamp() if now_utc is not None else time.time()
    missing_reasons = _classify_missing_turns(
        missing_or_expired,
        turns_db_path=turns_db_path,
        primary_username=primary_username,
        now_ts=now_ts,
    )

    return {
        "status": "ok" if (attached or already_attached) else "not_found",
        "mistake_id": mid,
        "attached": attached,
        "already_attached": already_attached,
        "missing_or_expired": missing_or_expired,
        "missing_reasons": missing_reasons,
    }


def _load_unexpired_ephemeral(
    turn_id: str,
    *,
    thinking_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any] | None:
    """Load an ephemeral thinking record if present, non-empty, and within retention."""
    try:
        tid = _validate_safe_id(turn_id, field_name="turn_id")
    except ValueError:
        return None
    eph_path = _ephemeral_dir(thinking_dir) / f"{tid}.json"
    if not eph_path.is_file():
        return None
    try:
        raw = json.loads(eph_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    rounds = raw.get("rounds")
    if not isinstance(rounds, list) or not any(
        isinstance(r, dict) and str(r.get("text") or "").strip() for r in rounds
    ):
        return None
    now_ts = _now_dt(now_utc).timestamp() if now_utc is not None else time.time()
    try:
        created_at = float(raw.get("created_at") or 0.0)
    except (TypeError, ValueError):
        created_at = 0.0
    if created_at <= 0.0:
        try:
            created_at = eph_path.stat().st_mtime
        except OSError:
            return None
    if created_at < (now_ts - THINKING_RETENTION_SECONDS):
        return None
    return raw


def has_ephemeral_thinking(
    turn_id: str,
    *,
    thinking_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> bool:
    """Return True iff `turn_id` has an unexpired, non-empty ephemeral native-thinking trace."""
    return (
        _load_unexpired_ephemeral(
            turn_id,
            thinking_dir=thinking_dir,
            now_utc=now_utc,
        )
        is not None
    )


def _render_trace_text(rounds: Sequence[dict[str, Any]]) -> str:
    clean: list[tuple[int, str]] = []
    for idx, item in enumerate(rounds):
        if not isinstance(item, dict):
            continue
        txt = str(item.get("text") or "").strip()
        if not txt:
            continue
        rnum = int(item.get("round_number", idx + 1))
        clean.append((rnum, txt))
    if not clean:
        return ""
    if len(clean) == 1:
        return clean[0][1]
    return "\n\n".join(f"[Round {rnum}]\n{txt}" for rnum, txt in clean)


def _record_session_thinking_reach(
    *,
    active_turn_id: str,
    session_id: str,
    mode: str,
    requested_turn_id: str | None,
    requested_count: int | None,
    available_count: int | None,
    turns_read: list[dict[str, Any]],
    total_chars_returned: int,
    outcome: str,
    error: str = "",
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> None:
    """Write one audit line per `read_session_thinking` invocation (never logs raw prose)."""
    tid_prefix = f"[{active_turn_id}] " if active_turn_id else ""
    if outcome == "refused":
        msg = (
            f"{tid_prefix}read_session_thinking refused ({mode}): "
            f"requested_turn_id={requested_turn_id!r} requested_count={requested_count!r} — {error}"
        )
        lvl = "warning"
    else:
        if turns_read:
            parts = [
                (
                    f"{t['turn_id']}:{t['shown_chars']}/{t['full_char_count']}ch"
                    + ("(trunc)" if t.get("truncated") else "")
                    if t.get("status") == "found"
                    else f"{t['turn_id']}:not_kept"
                )
                for t in turns_read
            ]
            summary_str = ", ".join(parts)
        else:
            summary_str = "none"
        msg = (
            f"{tid_prefix}read_session_thinking ({mode}): "
            f"{summary_str} (total={total_chars_returned}ch)"
        )
        lvl = "info"

    try:
        log_companion_event(
            category="thinking_audit",
            level=lvl,
            message=msg,
            detail={
                "tool": "read_session_thinking",
                "active_turn_id": active_turn_id,
                "session_id": session_id,
                "mode": mode,
                "requested_turn_id": requested_turn_id,
                "requested_count": requested_count,
                "available_count": available_count,
                "turn_ids": [t["turn_id"] for t in turns_read],
                "turns_read": turns_read,
                "total_chars_returned": total_chars_returned,
                "outcome": outcome,
                **({"error": error} if error else {}),
            },
            logs_dir=logs_dir,
            now_utc=now_utc,
        )
    except Exception:
        pass


def read_session_thinking(
    *,
    session_id: str,
    turn_id: str | None = None,
    count: int | None = None,
    active_turn_id: str = "",
    turns_db_path: str | Path | None = None,
    thinking_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    max_trace_chars: int = MAX_TRACE_CHARS_PER_TURN,
    max_total_chars: int = MAX_SESSION_THINKING_TOTAL_CHARS,
) -> dict[str, Any]:
    """Read ephemeral native thinking traces bounded strictly to the active session.

    Dual addressing (`sug_21dd1f7544f8`):
    - Default (no args): immediately preceding assistant turn in `session_id`.
    - `count` (1..20; >20 clamped with notice): walks back N completed assistant turns.
    - `turn_id`: returns that exact turn iff it belongs to `session_id`.
    - `turn_id` and `count > 1` are mutually exclusive and refused if both supplied.
    """
    from companion.guards.db import get_turn, list_session_turns, open_turns_db

    ts_dt = _now_dt(now_utc)
    clean_session_id = str(session_id or "").strip()
    clean_active_tid = str(active_turn_id or "").strip()

    def _refuse(
        err: str,
        *,
        error_kind: str = "semantic_refusal",
        mode: str = "refused",
        req_tid: str | None = None,
        req_cnt: int | None = None,
        avail: int | None = None,
    ) -> dict[str, Any]:
        _record_session_thinking_reach(
            active_turn_id=clean_active_tid,
            session_id=clean_session_id,
            mode=mode,
            requested_turn_id=req_tid,
            requested_count=req_cnt,
            available_count=avail,
            turns_read=[],
            total_chars_returned=0,
            outcome="refused",
            error=err,
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
        return {
            "status": "refused",
            "error": err,
            "error_kind": error_kind,
        }

    if not clean_session_id:
        return _refuse(
            "read_session_thinking requires an active session_id",
            error_kind="validation",
        )

    # Validate count when supplied.
    parsed_count: int | None = None
    if count is not None:
        if isinstance(count, bool) or not isinstance(count, int):
            return _refuse(
                f"invalid count {count!r}: count must be a positive integer",
                error_kind="validation",
                req_tid=str(turn_id) if turn_id is not None else None,
            )
        if count < 1:
            return _refuse(
                f"invalid count {count}: count must be a positive integer >= 1 (negative or zero counts are not allowed)",
                error_kind="validation",
                req_tid=str(turn_id) if turn_id is not None else None,
                req_cnt=count,
            )
        parsed_count = count

    # Validate turn_id when supplied.
    clean_tid: str | None = None
    if turn_id is not None:
        if not isinstance(turn_id, str):
            return _refuse(
                f"malformed turn_id: {turn_id!r}",
                error_kind="validation",
                req_tid=str(turn_id),
                req_cnt=parsed_count,
            )
        stripped_tid = turn_id.strip()
        if not stripped_tid or not _SAFE_ID_RE.fullmatch(stripped_tid):
            return _refuse(
                f"malformed turn_id: {turn_id!r}",
                error_kind="validation",
                req_tid=stripped_tid or turn_id,
                req_cnt=parsed_count,
            )
        clean_tid = stripped_tid

    # Mutual exclusion: turn_id and count > 1.
    if clean_tid is not None and parsed_count is not None and parsed_count > 1:
        return _refuse(
            "turn_id and count > 1 are mutually exclusive; supply either a specific turn_id or a window count, not both",
            error_kind="semantic_refusal",
            mode="mutually_exclusive",
            req_tid=clean_tid,
            req_cnt=parsed_count,
        )

    prune_expired_thinking(thinking_dir=thinking_dir, now_utc=ts_dt)

    con = open_turns_db(turns_db_path)
    try:
        all_rows = list_session_turns(con, clean_session_id, limit=None)
        session_asst = [
            r
            for r in all_rows
            if r.get("role") == "assistant"
            and r.get("status") in ("done", "read_no_reply")
            and str(r.get("turn_id") or "") != clean_active_tid
        ]
        ordinal_by_id = {
            str(r["turn_id"]): idx + 1 for idx, r in enumerate(session_asst)
        }
        available = len(session_asst)

        def _build_entry(
            row: dict[str, Any],
            *,
            budget_left: int,
        ) -> tuple[dict[str, Any], int]:
            tid = str(row["turn_id"])
            rec = _load_unexpired_ephemeral(
                tid,
                thinking_dir=thinking_dir,
                now_utc=ts_dt,
            )
            if rec is None:
                return (
                    {
                        "turn_id": tid,
                        "session_ordinal": ordinal_by_id.get(tid),
                        "created_at_utc": str(row.get("created_at_utc") or ""),
                        "chip_id": str(row.get("chip_id") or ""),
                        "model": str(row.get("model") or ""),
                        "found": False,
                        "status": "not_kept",
                        "message": MISSING_TRACE_MESSAGE,
                        "shown_chars": 0,
                        "full_char_count": 0,
                        "truncated": False,
                    },
                    budget_left,
                )

            full_text = _render_trace_text(rec.get("rounds") or ())
            full_len = len(full_text)
            per_turn_cap = max(0, min(int(max_trace_chars), max(0, budget_left)))
            if full_len > per_turn_cap:
                shown_text = full_text[:per_turn_cap]
                truncated = True
                trunc_note = (
                    f"truncated: showing {len(shown_text)} of {full_len} chars (total call character budget reached)"
                    if budget_left <= 0
                    else f"truncated: showing {len(shown_text)} of {full_len} chars"
                )
            else:
                shown_text = full_text
                truncated = False
                trunc_note = ""

            entry: dict[str, Any] = {
                "turn_id": tid,
                "session_ordinal": ordinal_by_id.get(tid),
                "created_at_utc": str(rec.get("created_at_utc") or row.get("created_at_utc") or ""),
                "chip_id": str(rec.get("chip_id") or row.get("chip_id") or ""),
                "model": str(rec.get("model") or row.get("model") or ""),
                "is_summary": bool(rec.get("is_summary", False)),
                "found": True,
                "status": "found",
                "text": shown_text,
                "shown_chars": len(shown_text),
                "full_char_count": full_len,
                "truncated": truncated,
            }
            if truncated:
                entry["truncation_note"] = trunc_note
            return entry, max(0, budget_left - len(shown_text))

        # Mode A: Targeted turn_id lookup within active session.
        if clean_tid is not None:
            row = get_turn(con, clean_tid)
            if row is None:
                return _refuse(
                    f"unknown turn_id {clean_tid!r}: no such turn exists",
                    error_kind="semantic_refusal",
                    mode="unknown_turn_id",
                    req_tid=clean_tid,
                    req_cnt=parsed_count,
                    avail=available,
                )
            if str(row.get("session_id") or "") != clean_session_id:
                return _refuse(
                    f"that turn is not in this session (turn_id={clean_tid})",
                    error_kind="semantic_refusal",
                    mode="outside_session",
                    req_tid=clean_tid,
                    req_cnt=parsed_count,
                    avail=available,
                )
            if clean_tid == clean_active_tid or str(row.get("status") or "") == "pending":
                return _refuse(
                    f"turn {clean_tid!r} is still in progress and has no completed trace",
                    error_kind="semantic_refusal",
                    mode="in_progress",
                    req_tid=clean_tid,
                    req_cnt=parsed_count,
                    avail=available,
                )
            if str(row.get("role") or "") != "assistant":
                return _refuse(
                    f"turn {clean_tid!r} is a {row.get('role')!r} turn, not an assistant turn",
                    error_kind="validation",
                    mode="non_assistant_turn",
                    req_tid=clean_tid,
                    req_cnt=parsed_count,
                    avail=available,
                )

            entry, _rem = _build_entry(row, budget_left=int(max_total_chars))
            audit_rows = [
                {
                    "turn_id": entry["turn_id"],
                    "status": entry["status"],
                    "shown_chars": entry["shown_chars"],
                    "full_char_count": entry["full_char_count"],
                    "truncated": entry["truncated"],
                }
            ]
            _record_session_thinking_reach(
                active_turn_id=clean_active_tid,
                session_id=clean_session_id,
                mode="turn_id",
                requested_turn_id=clean_tid,
                requested_count=1,
                available_count=available,
                turns_read=audit_rows,
                total_chars_returned=int(entry["shown_chars"]),
                outcome="ok",
                logs_dir=logs_dir,
                now_utc=ts_dt,
            )
            return {
                "status": "ok",
                "mode": "turn_id",
                "session_id": clean_session_id,
                "turn_id": clean_tid,
                "found": bool(entry["found"]),
                "returned_count": 1,
                "found_count": 1 if entry["found"] else 0,
                "missing_count": 0 if entry["found"] else 1,
                "any_truncated": bool(entry["truncated"]),
                "total_chars_returned": int(entry["shown_chars"]),
                "total_chars_budget": int(max_total_chars),
                "traces": [entry],
            }

        # Mode B: Window count walk-back within active session (default count=1).
        requested_count = 1 if parsed_count is None else parsed_count
        capped = requested_count > MAX_SESSION_THINKING_COUNT
        effective_count = min(requested_count, MAX_SESSION_THINKING_COUNT)

        if capped and available < effective_count:
            availability_note = (
                f"requested {requested_count}, capped at {MAX_SESSION_THINKING_COUNT}, "
                f"available {available}"
            )
        elif capped:
            availability_note = f"requested {requested_count}, capped at {MAX_SESSION_THINKING_COUNT}"
        elif requested_count > available:
            availability_note = f"requested {requested_count}, available {available}"
        else:
            availability_note = ""

        target_rows = session_asst[-effective_count:] if available > 0 else []

        # Allocate character budget newest-first so recent traces are never starved by older ones.
        remaining_budget = int(max_total_chars)
        entries_rev: list[dict[str, Any]] = []
        for row in reversed(target_rows):
            entry, remaining_budget = _build_entry(row, budget_left=remaining_budget)
            entries_rev.append(entry)
        entries = list(reversed(entries_rev))

        found_count = sum(1 for e in entries if e["found"])
        missing_count = len(entries) - found_count
        any_truncated = any(bool(e["truncated"]) for e in entries)
        total_chars_returned = sum(int(e["shown_chars"]) for e in entries)

        audit_rows = [
            {
                "turn_id": e["turn_id"],
                "status": e["status"],
                "shown_chars": e["shown_chars"],
                "full_char_count": e["full_char_count"],
                "truncated": e["truncated"],
            }
            for e in entries
        ]
        _record_session_thinking_reach(
            active_turn_id=clean_active_tid,
            session_id=clean_session_id,
            mode="window",
            requested_turn_id=None,
            requested_count=requested_count,
            available_count=available,
            turns_read=audit_rows,
            total_chars_returned=total_chars_returned,
            outcome="ok",
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
        return {
            "status": "ok",
            "mode": "window",
            "session_id": clean_session_id,
            "order": "chronological",
            "requested_count": requested_count,
            "effective_count": effective_count,
            "capped_at": MAX_SESSION_THINKING_COUNT if capped else None,
            "available_count": available,
            "returned_count": len(entries),
            "found_count": found_count,
            "missing_count": missing_count,
            "availability_note": availability_note,
            "any_truncated": any_truncated,
            "total_chars_returned": total_chars_returned,
            "total_chars_budget": int(max_total_chars),
            "traces": entries,
        }
    finally:
        con.close()


def read_mistake_thinking(
    mistake_id: str,
    turn_id: str | None = None,
    *,
    thinking_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Retrieve pinned native thinking ONLY through an existing `mistake_id`."""
    mid = _require_mistake_exists(mistake_id, library_dir=library_dir)
    pin_dir = _pinned_dir(mid, thinking_dir)

    if turn_id is not None and str(turn_id).strip():
        tid = _validate_safe_id(str(turn_id), field_name="turn_id")
        target = pin_dir / f"{tid}.json"
        if not target.is_file():
            return {
                "status": "not_found",
                "found": False,
                "mistake_id": mid,
                "turn_id": tid,
                "artifacts": [],
            }
        rec = json.loads(target.read_text(encoding="utf-8"))
        return {
            "status": "ok",
            "found": True,
            "mistake_id": mid,
            "turn_id": tid,
            "artifacts": [rec],
        }

    artifacts: list[dict[str, Any]] = []
    if pin_dir.is_dir():
        for path in sorted(pin_dir.glob("*.json")):
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(rec, dict):
                artifacts.append(rec)
    artifacts.sort(key=lambda r: float(r.get("created_at") or 0.0))
    return {
        "status": "ok" if artifacts else "not_found",
        "found": bool(artifacts),
        "mistake_id": mid,
        "count": len(artifacts),
        "artifacts": artifacts,
    }


# Backward-compatible Python alias (the registered tool name is `read_mistake_thinking`).
read_thinking = read_mistake_thinking


ATTACH_THINKING_TOOL_SCHEMA: dict[str, Any] = {
    "name": "attach_thinking",
    "description": (
        "Pin one or more recent primary-session companion turns' raw native thinking traces "
        "(within the 30-day retention window) permanently onto an existing mistake record "
        "in mistakes.json so they survive expiration."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "mistake_id": {
                "type": "string",
                "description": "Existing mistake ID in mistakes.json (e.g. 'mistake-clock-guess').",
            },
            "turn_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "One or more turn_id values (from the 30-day retention window) to attach.",
            },
        },
        "required": ["mistake_id", "turn_ids"],
    },
}

READ_MISTAKE_THINKING_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_mistake_thinking",
    "description": (
        "Read raw native thinking traces attached to an existing mistake record in mistakes.json "
        "(reaches any past session and survives the 30-day retention cutoff, but requires mistake_id). "
        "Use `read_session_thinking` for free, unpinned traces bounded to the current active session."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "mistake_id": {
                "type": "string",
                "description": "Required existing mistake ID in mistakes.json.",
            },
            "turn_id": {
                "type": "string",
                "description": "Optional specific attached turn_id to inspect.",
            },
        },
        "required": ["mistake_id"],
    },
}

READ_SESSION_THINKING_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_session_thinking",
    "description": (
        "Read your own ephemeral native thinking traces from prior turns in the CURRENT active session only "
        "(free of mistake-gating, within the 30-day retention window, never reaches other sessions; every call is logged in `thinking_audit`). "
        "Default (no arguments) reads the immediately preceding assistant turn. Supply either `turn_id` (exact turn in this session) "
        "OR `count` (1–20, walks back N turns; >20 clamped with notice) — mutually exclusive (`turn_id` with `count > 1` is refused). "
        "Use `read_mistake_thinking` for pinned traces from earlier sessions attached to a mistake record."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "turn_id": {
                "type": "string",
                "description": (
                    "Optional specific assistant turn_id within the active session. "
                    "Mutually exclusive with `count > 1`."
                ),
            },
            "count": {
                "type": "integer",
                "description": (
                    "Optional number of preceding assistant turns in the active session to walk back "
                    "(default 1, hard-capped at 20 with notice). Mutually exclusive with `turn_id` when > 1."
                ),
            },
        },
        "required": [],
    },
}


def make_thinking_tool_handlers(
    *,
    is_primary: bool = True,
    session_id: str = "",
    active_turn_id: str = "",
    turns_db_path: str | Path | None = None,
    thinking_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    primary_username: str = "",
    now_fn: Callable[[], dt.datetime] | None = None,
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Build primary-only `attach_thinking`, `read_mistake_thinking`, and `read_session_thinking` handlers."""

    def _attach(args: dict[str, Any]) -> dict[str, Any]:
        if not is_primary:
            return {
                "status": "refused",
                "error": "attach_thinking is not accessible in guest sessions",
                "error_kind": "semantic_refusal",
            }
        try:
            raw_turns = args.get("turn_ids")
            if raw_turns is None and args.get("turn_id"):
                raw_turns = [str(args.get("turn_id"))]
            return attach_thinking(
                str(args.get("mistake_id") or ""),
                raw_turns or (),
                thinking_dir=thinking_dir,
                library_dir=library_dir,
                turns_db_path=turns_db_path,
                primary_username=primary_username,
                now_utc=now_fn() if now_fn is not None else None,
            )
        except (KeyError, ValueError) as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "semantic_refusal"}

    def _read_mistake(args: dict[str, Any]) -> dict[str, Any]:
        if not is_primary:
            return {
                "status": "refused",
                "error": "read_mistake_thinking is not accessible in guest sessions",
                "error_kind": "semantic_refusal",
            }
        try:
            tid = str(args.get("turn_id") or "").strip() or None
            return read_mistake_thinking(
                str(args.get("mistake_id") or ""),
                turn_id=tid,
                thinking_dir=thinking_dir,
                library_dir=library_dir,
            )
        except (KeyError, ValueError) as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "semantic_refusal"}

    def _read_session(args: dict[str, Any]) -> dict[str, Any]:
        if not is_primary:
            return {
                "status": "refused",
                "error": "read_session_thinking is not accessible in guest sessions",
                "error_kind": "semantic_refusal",
            }
        raw_tid = args.get("turn_id") if "turn_id" in args else None
        raw_count = args.get("count") if "count" in args else None
        return read_session_thinking(
            session_id=session_id,
            turn_id=raw_tid,
            count=raw_count,
            active_turn_id=active_turn_id,
            turns_db_path=turns_db_path,
            thinking_dir=thinking_dir,
            logs_dir=logs_dir,
            now_utc=now_fn() if now_fn is not None else None,
        )

    return {
        "attach_thinking": _attach,
        "read_mistake_thinking": _read_mistake,
        "read_session_thinking": _read_session,
    }
