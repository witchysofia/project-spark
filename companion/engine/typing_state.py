"""In-memory typing-cadence store, dispatch-delay superseder, and reassessment failsafe (`sug_268d3d954c48`).

Privacy & Boundary Guarantees:
- Strictly accepts ONLY integer `char_count` (clamped `0..100_000`) and boolean `enabled`.
  Draft prose is NEVER accepted, stored, logged, or sent to any LLM.
- Keyed in-memory by `(entity_slug, session_id, username)` under a thread lock so rapid
  debounced UI pings never touch SQLite locks or disk I/O.
- Only the measured read-time snapshot (`char_count` + `checked_at_utc`) is persisted on
  the turn record in `turns.sqlite`.
- Reassessment checks run in pure Python (0 LLM calls) while the user's count continues to
  increase, and cancel immediately when a new message is submitted.
"""

from __future__ import annotations

import datetime as dt
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

MAX_TYPING_CHAR_COUNT = 100_000
DEFAULT_TYPING_STALE_SECONDS = 60.0
ACTIVE_TYPING_IDLE_GRACE_SECONDS = 4.0


@dataclass(frozen=True)
class TypingSnapshot:
    enabled: bool
    char_count: int | None
    updated_at: float
    checked_at_utc: str
    stale: bool = False
    hold_note: str = ""

    def with_hold_note(self, note: str) -> "TypingSnapshot":
        return TypingSnapshot(
            enabled=self.enabled,
            char_count=self.char_count,
            updated_at=self.updated_at,
            checked_at_utc=self.checked_at_utc,
            stale=self.stale,
            hold_note=str(note or "").strip(),
        )

    def to_prompt_line(
        self,
        *,
        reassessment: dict[str, Any] | None = None,
    ) -> str:
        """Render a concise, factual Block 3 `<turn_context>` line (zero draft prose)."""
        if not self.enabled:
            base = f"composer_typing: disabled_by_user (checked {self.checked_at_utc})"
        elif self.stale or self.char_count is None:
            base = f"composer_typing: 0 chars in send box (checked {self.checked_at_utc}, no recent typing ping)"
        else:
            base = (
                f"composer_typing: {self.char_count} chars in send box "
                f"(checked {self.checked_at_utc})"
            )

        if self.hold_note and not reassessment:
            return f"{base} [{self.hold_note}]"

        if not reassessment:
            return base

        reason = str(reassessment.get("wake_reason") or "stalled").strip()
        prev_cnt = reassessment.get("prev_char_count")
        prev_ts = str(reassessment.get("prev_checked_at_utc") or "").strip()
        checks_done = int(reassessment.get("checks_done") or 0)
        max_checks = int(reassessment.get("max_checks") or 0)
        still_active = bool(reassessment.get("still_active", False))

        curr_num = self.char_count if (self.enabled and not self.stale and self.char_count is not None) else 0
        delta_part = ""
        if prev_cnt is not None:
            delta = curr_num - int(prev_cnt)
            sign = "+" if delta > 0 else ""
            delta_part = f"; prev_buffering_count={int(prev_cnt)} at {prev_ts} -> delta={sign}{delta}"

        if reason == "max_checks_reached" and curr_num > 0 and (
            still_active or (prev_cnt is not None and curr_num > int(prev_cnt))
        ):
            guidance = (
                "still_typing at max reassessment ceiling — you may either answer what was "
                "received or call mark_read_no_reply(silence_kind='buffering') to rest passively until send"
            )
        else:
            guidance = (
                "resolve now by answering what was received naturally without asking 'you there?', "
                "or call mark_read_no_reply if you deliberately choose silence"
            )

        return (
            f"{base} [reassessment wake={reason}, checks={checks_done}/{max_checks}"
            f"{delta_part}; {guidance}]"
        )


def _norm_key(entity_slug: str, session_id: str, username: str) -> tuple[str, str, str]:
    return (
        str(entity_slug or "default").strip().lower() or "default",
        str(session_id or "").strip(),
        str(username or "").strip().lower(),
    )


def _sess_key(entity_slug: str, session_id: str) -> tuple[str, str]:
    return (
        str(entity_slug or "default").strip().lower() or "default",
        str(session_id or "").strip(),
    )


def _format_utc(now_utc: dt.datetime | None = None) -> str:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=dt.timezone.utc)
    else:
        ts = ts.astimezone(dt.timezone.utc)
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


_LOCK = threading.Lock()
_TYPING_SIGNALS: dict[tuple[str, str, str], dict[str, Any]] = {}
_DISPATCH_WAITERS: dict[tuple[str, str], dict[str, threading.Event]] = {}
_BURST_COUNTDOWNS: dict[tuple[str, str], dict[str, Any]] = {}
_SUPERSEDED_TURNS: dict[tuple[str, str], float] = {}
_REASSESS_EVENTS: dict[tuple[str, str], threading.Event] = {}
_SUPERSEDED_TTL_SECONDS = 120.0


def update_typing_signal(
    entity_slug: str,
    session_id: str,
    username: str,
    *,
    char_count: int,
    enabled: bool = True,
    seq: int | None = None,
    now_epoch: float | None = None,
) -> TypingSnapshot:
    """Record live composer character count (integer only; zero text).

    When `seq` is provided, out-of-order stale pings (`seq < last_seq`) are ignored so
    in-flight pre-submit HTTP pings can never overwrite a post-submit reset.
    """
    clean_enabled = bool(enabled)
    raw_cnt = max(0, min(MAX_TYPING_CHAR_COUNT, int(char_count or 0)))
    effective_cnt: int | None = raw_cnt if clean_enabled else None
    ts_epoch = float(now_epoch) if now_epoch is not None else time.time()
    ts_iso = _format_utc(dt.datetime.fromtimestamp(ts_epoch, tz=dt.timezone.utc))
    clean_seq = int(seq) if seq is not None else None

    key = _norm_key(entity_slug, session_id, username)
    with _LOCK:
        existing = _TYPING_SIGNALS.get(key)
        if existing is not None and clean_seq is not None:
            prev_seq = existing.get("seq")
            if prev_seq is not None and clean_seq < int(prev_seq):
                return TypingSnapshot(
                    enabled=bool(existing["enabled"]),
                    char_count=existing["char_count"],
                    updated_at=float(existing["updated_at"]),
                    checked_at_utc=ts_iso,
                    stale=False,
                )
        next_seq = clean_seq
        if next_seq is None and existing is not None:
            next_seq = existing.get("seq")
        _TYPING_SIGNALS[key] = {
            "enabled": clean_enabled,
            "char_count": effective_cnt,
            "updated_at": ts_epoch,
            "updated_at_utc": ts_iso,
            "seq": next_seq,
        }
    return TypingSnapshot(
        enabled=clean_enabled,
        char_count=effective_cnt,
        updated_at=ts_epoch,
        checked_at_utc=ts_iso,
        stale=False,
    )


def reset_typing_signal_on_submit(
    entity_slug: str,
    session_id: str,
    username: str,
    *,
    min_seq: int | None = None,
    now_epoch: float | None = None,
) -> None:
    """Atomically reset `char_count` to 0 on message submit and advance the `seq` floor.

    Respects `enabled=False` (never re-enables a user who toggled Typing: Off).
    """
    ts_epoch = float(now_epoch) if now_epoch is not None else time.time()
    ts_iso = _format_utc(dt.datetime.fromtimestamp(ts_epoch, tz=dt.timezone.utc))
    key = _norm_key(entity_slug, session_id, username)
    with _LOCK:
        existing = _TYPING_SIGNALS.get(key)
        prev_enabled = bool(existing["enabled"]) if existing is not None else True
        prev_seq = int(existing["seq"]) if (existing is not None and existing.get("seq") is not None) else 0
        next_seq = max(prev_seq, int(min_seq)) if min_seq is not None else prev_seq
        _TYPING_SIGNALS[key] = {
            "enabled": prev_enabled,
            "char_count": 0 if prev_enabled else None,
            "updated_at": ts_epoch,
            "updated_at_utc": ts_iso,
            "seq": next_seq if (min_seq is not None or (existing is not None and existing.get("seq") is not None)) else None,
        }


def read_typing_snapshot(
    entity_slug: str,
    session_id: str,
    username: str,
    *,
    stale_after_seconds: float = DEFAULT_TYPING_STALE_SECONDS,
    now_utc: dt.datetime | None = None,
) -> TypingSnapshot:
    """Read the latest live typing snapshot for `(entity_slug, session_id, username)`."""
    now_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=dt.timezone.utc)
    else:
        now_dt = now_dt.astimezone(dt.timezone.utc)
    now_epoch = now_dt.timestamp()
    checked_iso = _format_utc(now_dt)

    key = _norm_key(entity_slug, session_id, username)
    with _LOCK:
        rec = dict(_TYPING_SIGNALS[key]) if key in _TYPING_SIGNALS else None

    if rec is None:
        return TypingSnapshot(
            enabled=True,
            char_count=0,
            updated_at=0.0,
            checked_at_utc=checked_iso,
            stale=True,
        )

    if not rec["enabled"]:
        return TypingSnapshot(
            enabled=False,
            char_count=None,
            updated_at=float(rec["updated_at"]),
            checked_at_utc=checked_iso,
            stale=False,
        )

    age_s = max(0.0, now_epoch - float(rec["updated_at"]))
    is_stale = age_s > float(stale_after_seconds)
    return TypingSnapshot(
        enabled=True,
        char_count=0 if is_stale else int(rec["char_count"] or 0),
        updated_at=float(rec["updated_at"]),
        checked_at_utc=checked_iso,
        stale=is_stale,
    )


def register_dispatch_waiter(entity_slug: str, session_id: str, turn_id: str) -> threading.Event:
    """Register an unstarted pending turn entering its dispatch delay; returns a cancel Event."""
    skey = _sess_key(entity_slug, session_id)
    ev = threading.Event()
    with _LOCK:
        _DISPATCH_WAITERS.setdefault(skey, {})[str(turn_id)] = ev
    return ev


def unregister_dispatch_waiter(entity_slug: str, session_id: str, turn_id: str) -> None:
    skey = _sess_key(entity_slug, session_id)
    with _LOCK:
        bucket = _DISPATCH_WAITERS.get(skey)
        if bucket is not None:
            bucket.pop(str(turn_id), None)
            if not bucket:
                _DISPATCH_WAITERS.pop(skey, None)


def supersede_dispatch_waiters(
    entity_slug: str,
    session_id: str,
    *,
    except_turn_id: str = "",
) -> list[str]:
    """Cancel any earlier unstarted pending turns still in dispatch delay for this session."""
    skey = _sess_key(entity_slug, session_id)
    ent_key = skey[0]
    now_m = time.monotonic()
    superseded: list[str] = []
    with _LOCK:
        bucket = _DISPATCH_WAITERS.get(skey)
        if bucket:
            for tid, ev in list(bucket.items()):
                if except_turn_id and tid == except_turn_id:
                    continue
                ev.set()
                _SUPERSEDED_TURNS[(ent_key, tid)] = now_m
                superseded.append(tid)
    return superseded


def mark_dispatch_superseded(entity_slug: str, turn_id: str) -> None:
    """Remember that `turn_id` was cancelled during dispatch delay before or during SSE connect."""
    ent_key = str(entity_slug or "default").strip().lower() or "default"
    tid = str(turn_id or "").strip()
    if not tid:
        return
    now_m = time.monotonic()
    with _LOCK:
        _SUPERSEDED_TURNS[(ent_key, tid)] = now_m
        if len(_SUPERSEDED_TURNS) > 256:
            cutoff = now_m - _SUPERSEDED_TTL_SECONDS
            stale_keys = [k for k, ts in _SUPERSEDED_TURNS.items() if ts < cutoff]
            for k in stale_keys:
                _SUPERSEDED_TURNS.pop(k, None)


def is_dispatch_superseded(entity_slug: str, turn_id: str) -> bool:
    """Return True if `turn_id` was recently superseded during dispatch delay."""
    ent_key = str(entity_slug or "default").strip().lower() or "default"
    tid = str(turn_id or "").strip()
    if not tid:
        return False
    now_m = time.monotonic()
    with _LOCK:
        ts = _SUPERSEDED_TURNS.get((ent_key, tid))
        if ts is None:
            return False
        if (now_m - ts) > _SUPERSEDED_TTL_SECONDS:
            _SUPERSEDED_TURNS.pop((ent_key, tid), None)
            return False
        return True


def cancel_buffering_reassessment(entity_slug: str, session_id: str) -> bool:
    """Cancel any active buffering reassessment watcher for `(entity_slug, session_id)`."""
    skey = _sess_key(entity_slug, session_id)
    with _LOCK:
        ev = _REASSESS_EVENTS.pop(skey, None)
    if ev is not None:
        ev.set()
        return True
    return False


def schedule_buffering_reassessment(
    *,
    entity_slug: str,
    session_id: str,
    username: str,
    initial_char_count: int,
    initial_checked_at_utc: str,
    reassess_delay_seconds: float,
    max_checks: int,
    resolve_fn: Callable[[TypingSnapshot, dict[str, Any]], None],
    stale_after_seconds: float = DEFAULT_TYPING_STALE_SECONDS,
) -> threading.Thread:
    """Spawn a cancellable background watcher that re-checks live char count (0 LLM calls while typing).

    Cancels immediately if `cancel_buffering_reassessment` is called (e.g. when a new user
    message arrives). Once typing stalls, clears to 0, is disabled by user, or hits `max_checks`,
    invokes `resolve_fn(final_snapshot, reassessment_meta)` once.
    """
    skey = _sess_key(entity_slug, session_id)
    cancel_ev = threading.Event()
    with _LOCK:
        old = _REASSESS_EVENTS.get(skey)
        if old is not None:
            old.set()
        _REASSESS_EVENTS[skey] = cancel_ev

    delay_s = max(0.05, float(reassess_delay_seconds))
    cap_checks = max(1, int(max_checks))

    def _worker() -> None:
        prev_count = max(0, int(initial_char_count or 0))
        prev_ts = str(initial_checked_at_utc or _format_utc())
        init_snap = read_typing_snapshot(
            entity_slug,
            session_id,
            username,
            stale_after_seconds=stale_after_seconds,
        )
        prev_updated_at = float(init_snap.updated_at)
        checks_done = 0
        try:
            while checks_done < cap_checks:
                if cancel_ev.wait(timeout=delay_s):
                    return
                checks_done += 1
                snap = read_typing_snapshot(
                    entity_slug,
                    session_id,
                    username,
                    stale_after_seconds=stale_after_seconds,
                )
                still_active = False
                if not snap.enabled:
                    wake_reason = "disabled_by_user"
                elif snap.stale or (snap.char_count or 0) <= 0:
                    wake_reason = "cleared_to_zero"
                elif (snap.char_count or 0) > prev_count or snap.updated_at > prev_updated_at:
                    still_active = True
                    if checks_done < cap_checks:
                        prev_count = int(snap.char_count or 0)
                        prev_updated_at = float(snap.updated_at)
                        prev_ts = snap.checked_at_utc
                        continue
                    wake_reason = "max_checks_reached"
                else:
                    wake_reason = "stalled"

                if cancel_ev.is_set():
                    return
                meta = {
                    "wake_reason": wake_reason,
                    "checks_done": checks_done,
                    "max_checks": cap_checks,
                    "prev_char_count": prev_count,
                    "prev_checked_at_utc": prev_ts,
                    "still_active": still_active,
                }
                resolve_fn(snap, meta)
                return
        finally:
            with _LOCK:
                if _REASSESS_EVENTS.get(skey) is cancel_ev:
                    _REASSESS_EVENTS.pop(skey, None)

    t = threading.Thread(
        target=_worker,
        name=f"typing-reassess-{entity_slug}-{session_id[:8]}",
        daemon=True,
    )
    t.start()
    return t


def advance_burst_countdown(
    entity_slug: str,
    session_id: str,
    *,
    base_delay_seconds: float,
    max_burst_seconds: float,
    is_continuation: bool,
    now_monotonic: float | None = None,
) -> dict[str, Any]:
    """Start or extend a diminishing-returns burst countdown for `(entity_slug, session_id)`.

    Message 1 starts counting down from `base_delay_seconds` (bounded by `max_burst_seconds`).
    Each subsequent message `k >= 2` in the same unstarted burst adds `base_delay_seconds * 0.5**(k-1)`,
    clamped so remaining wait never exceeds `base_delay_seconds` and the total burst span never
    exceeds `max_burst_seconds`.
    """
    skey = _sess_key(entity_slug, session_id)
    now_m = float(now_monotonic) if now_monotonic is not None else time.monotonic()
    base_s = max(0.0, float(base_delay_seconds))
    cap_s = max(base_s, float(max_burst_seconds))

    with _LOCK:
        existing = _BURST_COUNTDOWNS.get(skey) if is_continuation else None
        if existing is None:
            started_m = now_m
            ceiling_m = started_m + cap_s
            deadline_m = min(ceiling_m, now_m + base_s)
            rec = {
                "started_m": started_m,
                "ceiling_m": ceiling_m,
                "deadline_m": deadline_m,
                "count": 1,
                "last_added_s": base_s,
            }
            _BURST_COUNTDOWNS[skey] = rec
            return dict(rec)

        count = int(existing["count"]) + 1
        started_m = float(existing["started_m"])
        ceiling_m = float(existing["ceiling_m"])
        prev_deadline_m = float(existing["deadline_m"])
        remaining_s = max(0.0, prev_deadline_m - now_m)
        bonus_s = base_s * (0.5 ** (count - 1))
        next_remaining_s = min(base_s, remaining_s + bonus_s)
        next_deadline_m = min(ceiling_m, now_m + next_remaining_s)
        rec = {
            "started_m": started_m,
            "ceiling_m": ceiling_m,
            "deadline_m": next_deadline_m,
            "count": count,
            "last_added_s": round(max(0.0, next_deadline_m - prev_deadline_m), 4)
            if next_deadline_m > prev_deadline_m
            else 0.0,
        }
        _BURST_COUNTDOWNS[skey] = rec
        return dict(rec)


def get_burst_countdown(entity_slug: str, session_id: str) -> dict[str, Any] | None:
    """Return a copy of the active burst countdown for `(entity_slug, session_id)` if present."""
    skey = _sess_key(entity_slug, session_id)
    with _LOCK:
        rec = _BURST_COUNTDOWNS.get(skey)
        return dict(rec) if rec is not None else None


def clear_burst_countdown(entity_slug: str, session_id: str) -> None:
    """Clear the active burst countdown once a turn actually proceeds to read/run."""
    skey = _sess_key(entity_slug, session_id)
    with _LOCK:
        _BURST_COUNTDOWNS.pop(skey, None)


def clear_all_typing_state() -> None:
    """Test helper: cancel all active timers and clear in-memory state."""
    with _LOCK:
        for ev in _REASSESS_EVENTS.values():
            ev.set()
        _REASSESS_EVENTS.clear()
        for bucket in _DISPATCH_WAITERS.values():
            for ev in bucket.values():
                ev.set()
        _DISPATCH_WAITERS.clear()
        _BURST_COUNTDOWNS.clear()
        _SUPERSEDED_TURNS.clear()
        _TYPING_SIGNALS.clear()
