"""Zero-dependency host user-input idle detector for Reach-Out sleep/away pause.

On Windows, queries `user32.GetLastInputInfo` + `kernel32.GetTickCount64` via
stdlib `ctypes` (handling 32-bit `dwTime` wraparound cleanly) to determine how
long the host keyboard and mouse have been idle. When idle exceeds the
configured threshold (default 3 hours), the Reach-Out pulse pauses with ZERO
LLM calls so Azoth does not send reach-outs while Sofia is asleep or away.

On non-Windows hosts (or if the Win32 call is unavailable), gracefully falls
back to the last recorded authenticated primary-user web activity timestamp
stored in `turns.sqlite -> meta["last_primary_web_activity_ts"]`.
"""

from __future__ import annotations

import ctypes
import sys
import time
from collections.abc import Callable
from pathlib import Path

from companion.guards.db import get_meta, open_turns_db, set_meta

_META_LAST_WEB_ACTIVITY = "last_primary_web_activity_ts"


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [
        ("cbSize", ctypes.c_uint),
        ("dwTime", ctypes.c_uint),
    ]


def _get_windows_idle_seconds() -> float | None:
    """Return seconds since last Windows keyboard/mouse input, or None if unavailable."""
    if sys.platform != "win32":
        return None
    try:
        user32 = ctypes.windll.user32  # type: ignore[attr-defined]
        kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
        lii = _LASTINPUTINFO()
        lii.cbSize = ctypes.sizeof(_LASTINPUTINFO)
        if not user32.GetLastInputInfo(ctypes.byref(lii)):
            return None
        kernel32.GetTickCount64.restype = ctypes.c_ulonglong
        tick64 = int(kernel32.GetTickCount64())
        # dwTime is a 32-bit unsigned millisecond counter (wraps every ~49.7 days).
        elapsed_ms = (tick64 - int(lii.dwTime)) & 0xFFFFFFFF
        return max(0.0, float(elapsed_ms) / 1000.0)
    except Exception:
        return None


def record_primary_web_activity(
    *,
    turns_db_path: str | Path | None = None,
    now_epoch: float | None = None,
) -> None:
    """Record the latest authenticated primary-user HTTP activity timestamp."""
    ts = time.time() if now_epoch is None else float(now_epoch)
    try:
        con = open_turns_db(turns_db_path)
        try:
            set_meta(con, _META_LAST_WEB_ACTIVITY, str(ts))
        finally:
            con.close()
    except Exception:
        pass


def get_host_idle_seconds(
    *,
    turns_db_path: str | Path | None = None,
    now_epoch: float | None = None,
    idle_seconds_fn: Callable[[], float | None] | None = None,
) -> float | None:
    """Return host user-input idle duration in seconds (or None if unknown).

    Priority:
    1. Explicit `idle_seconds_fn` (for deterministic tests or custom hooks).
    2. Windows `GetLastInputInfo` via stdlib `ctypes`.
    3. Fallback to elapsed time since `turns.sqlite -> meta["last_primary_web_activity_ts"]`.
    """
    if idle_seconds_fn is not None:
        val = idle_seconds_fn()
        return max(0.0, float(val)) if val is not None else None

    win_idle = _get_windows_idle_seconds()
    if win_idle is not None:
        return win_idle

    now = time.time() if now_epoch is None else float(now_epoch)
    try:
        con = open_turns_db(turns_db_path)
        try:
            raw = get_meta(con, _META_LAST_WEB_ACTIVITY)
        finally:
            con.close()
        if raw is None:
            return None
        return max(0.0, now - float(raw))
    except Exception:
        return None
