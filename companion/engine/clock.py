"""Deterministic runtime clock formatting shared by turn_loop and evals.

Takes `now_utc: dt.datetime` explicitly so both `run_turn(now_fn=...)` and
standalone evaluations (`evals/eval_voice.py`) can inject deterministic times
with zero global monkeypatching.
"""

from __future__ import annotations

import datetime as dt
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError


def format_elapsed(seconds: float) -> str:
    """Format a non-negative elapsed duration in compact human-readable form."""
    total = max(0, int(round(seconds)))
    if total < 60:
        return f"{total}s"
    minutes, rem_s = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m {rem_s}s" if rem_s else f"{minutes}m"
    hours, rem_m = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h {rem_m}m" if rem_m else f"{hours}h"
    days, rem_h = divmod(hours, 24)
    return f"{days}d {rem_h}h" if rem_h else f"{days}d"


RETRIEVED_RECORDS_CLOCK_CLAUSE: str = (
    "\n\n=== RETRIEVED RECORDS AND THE CLOCK ===\n"
    "Records pulled through tools (diary entries, source turns, archive hits, loaded blocks) "
    "carry their own timestamps and measured age (`age` / `age_hours`) and may predate "
    "`[RUNTIME CLOCK]` by hours or days. Before writing any sentence about the present, "
    "check each record's timestamp and age against `[RUNTIME CLOCK]`. Speak of retrieved "
    "events in the past tense with their distance from now, or omit present-tense framing; "
    "do not describe a recorded past state as the user's current live state. If the freshest "
    "record you can reach is well behind the clock, name that gap or choose silence."
)


def _parse_utc_timestamp(raw_ts: str | float | int | None) -> dt.datetime | None:
    """Parse an ISO-8601 datetime string (with time component) or Unix epoch into UTC.

    Returns `None` for date-only strings (`YYYY-MM-DD`) so we never fabricate midnight.
    """
    if raw_ts is None or isinstance(raw_ts, bool):
        return None
    if isinstance(raw_ts, (int, float)):
        val = float(raw_ts)
        if val <= 0.0:
            return None
        try:
            return dt.datetime.fromtimestamp(val, tz=dt.timezone.utc)
        except (OverflowError, OSError, ValueError):
            return None
    if not isinstance(raw_ts, str):
        return None
    text = raw_ts.strip()
    if not text or ("T" not in text and " " not in text):
        return None
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def compute_record_age(
    record_ts: str | float | int | None,
    *,
    now_utc: dt.datetime | None = None,
) -> tuple[str, float] | None:
    """Compute `(human_age_label, age_hours)` strictly via UTC epoch subtraction.

    Never subtracts calendar dates (preventing UTC midnight / day-boundary off-by-one bugs).
    Returns `None` when `record_ts` is missing or has no time component.
    """
    rec_dt = _parse_utc_timestamp(record_ts)
    if rec_dt is None:
        return None
    ref_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ref_dt.tzinfo is None:
        ref_dt = ref_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ref_dt = ref_dt.astimezone(dt.timezone.utc)

    delta_s = (ref_dt - rec_dt).total_seconds()
    if delta_s < -60.0:
        return f"in the future ({format_elapsed(abs(delta_s))})", round(delta_s / 3600.0, 2)
    if delta_s < 60.0:
        return "<1m ago", 0.0

    age_hours = round(delta_s / 3600.0, 2)
    total_mins = int(delta_s // 60)
    if total_mins < 60:
        return f"{total_mins}m ago", age_hours
    hours, rem_m = divmod(total_mins, 60)
    if hours < 24:
        label = f"{hours}h {rem_m}m ago" if rem_m else f"{hours}h ago"
        return label, age_hours
    days, rem_h = divmod(hours, 24)
    label = f"{days}d {rem_h}h ago" if rem_h else f"{days}d ago"
    return label, age_hours


def format_dual_timestamp(
    raw_ts: str | float | int | dt.datetime | None,
    timezone_name: str = "UTC",
) -> str:
    """Format a UTC timestamp as both explicit local time (`%Y-%m-%d %H:%M %z`) and UTC (`%Y-%m-%dT%H:%MZ`)."""
    if isinstance(raw_ts, dt.datetime):
        utc_dt = (
            raw_ts.replace(tzinfo=dt.timezone.utc)
            if raw_ts.tzinfo is None
            else raw_ts.astimezone(dt.timezone.utc)
        )
    else:
        utc_dt = _parse_utc_timestamp(raw_ts)
    if utc_dt is None:
        return ""
    try:
        tz = ZoneInfo(timezone_name)
    except (ZoneInfoNotFoundError, ValueError):
        tz = dt.timezone.utc
    local_dt = utc_dt.astimezone(tz)
    return f"{local_dt.strftime('%Y-%m-%d %H:%M %z')} / {utc_dt.strftime('%Y-%m-%dT%H:%MZ')}"


def build_clock_block(
    now_utc: dt.datetime,
    timezone_name: str,
    *,
    last_session_ts: float | None = None,
    last_overall_ts: float | None = None,
) -> str:
    """Build the `[RUNTIME CLOCK]` prompt section from an explicit UTC timestamp."""
    if now_utc.tzinfo is None:
        utc_dt = now_utc.replace(tzinfo=dt.timezone.utc)
    else:
        utc_dt = now_utc.astimezone(dt.timezone.utc)

    try:
        tz = ZoneInfo(timezone_name)
        tz_label = timezone_name
    except (ZoneInfoNotFoundError, ValueError):
        tz = dt.timezone.utc
        tz_label = "UTC"

    local_dt = utc_dt.astimezone(tz)
    now_epoch = utc_dt.timestamp()

    session_elapsed = (
        format_elapsed(now_epoch - last_session_ts)
        if last_session_ts is not None
        else "new_session"
    )
    overall_elapsed = (
        format_elapsed(now_epoch - last_overall_ts)
        if last_overall_ts is not None
        else "first_ever"
    )

    utc_str = utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    local_str = local_dt.strftime("%A, %Y-%m-%d %H:%M %z")

    return (
        "\n\n=== RUNTIME CLOCK (MEASURED) ===\n"
        f"utc: {utc_str}\n"
        f"local ({tz_label}): {local_str}\n"
        f"last_turn_in_session: {session_elapsed}\n"
        f"last_turn_overall: {overall_elapsed}\n"
        "Rules:\n"
        "- Treat this clock as MEASURED truth. Compute date intervals explicitly; never infer or guess time.\n"
        "- Do not volunteer the time, date, or elapsed duration unless time or scheduling actually matters to the exchange."
    )
