"""One-shot measured active-chip profile summary (`data/stats/active_chip_profile.json`).

Records the latest recorded canary pass/fail summary for the active substrate
(chip/provider/model) and surfaces a ~25-token factual notice ONCE on the first
turn after a chip swap or freshly recorded canary run, keyed by
`turns.sqlite -> meta["last_seen_chip_profile_key"]` (0 tokens on 99.9% of turns).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from companion.guards.db import get_meta, set_meta
from companion.memory.stats import resolve_stats_dir

ACTIVE_CHIP_PROFILE_FILENAME = "active_chip_profile.json"
CANARY_RUNS_FILENAME = "canary_runs.jsonl"
META_LAST_SEEN_CHIP_PROFILE_KEY = "last_seen_chip_profile_key"


def resolve_active_chip_profile_path(stats_dir: str | Path | None = None) -> Path:
    return resolve_stats_dir(stats_dir) / ACTIVE_CHIP_PROFILE_FILENAME


def resolve_canary_runs_path(stats_dir: str | Path | None = None) -> Path:
    return resolve_stats_dir(stats_dir) / CANARY_RUNS_FILENAME


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def write_active_chip_profile(
    *,
    chip_id: str,
    provider: str,
    model: str,
    pass_count: int,
    total_count: int,
    failed_canaries: Sequence[str] = (),
    include_held_out: bool = False,
    run_id: str = "",
    stats_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Atomically write `data/stats/active_chip_profile.json` from a canary run."""
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    clean_chip = str(chip_id or "").strip()
    clean_provider = str(provider or "").strip()
    clean_model = str(model or "").strip()
    clean_run_id = str(run_id or "").strip() or f"canary_{ts_dt.strftime('%Y%m%dT%H%M%SZ')}"
    failed_list = [str(f).strip() for f in failed_canaries if str(f).strip()]
    profile_key = f"{clean_chip}|{clean_provider}|{clean_model}|{clean_run_id}"

    record: dict[str, Any] = {
        "profile_key": profile_key,
        "run_id": clean_run_id,
        "recorded_at_utc": ts_iso,
        "chip_id": clean_chip,
        "provider": clean_provider,
        "model": clean_model,
        "pass_count": max(0, int(pass_count)),
        "total_count": max(0, int(total_count)),
        "failed_canaries": failed_list,
        "include_held_out": bool(include_held_out),
    }
    _atomic_write_json(resolve_active_chip_profile_path(stats_dir), record)
    return record


def load_active_chip_profile(
    *,
    stats_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Load `data/stats/active_chip_profile.json` safely, returning None if absent/invalid."""
    path = resolve_active_chip_profile_path(stats_dir)
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict) or not str(raw.get("profile_key") or "").strip():
        return None
    return raw


def mark_chip_profile_seen(turns_con: sqlite3.Connection, profile_key: str) -> None:
    """Record `profile_key` in `turns.sqlite -> meta["last_seen_chip_profile_key"]`."""
    cleaned = str(profile_key or "").strip()
    if cleaned:
        set_meta(turns_con, META_LAST_SEEN_CHIP_PROFILE_KEY, cleaned)


def render_one_shot_chip_profile_notice(
    turns_con: sqlite3.Connection,
    *,
    stats_dir: str | Path | None = None,
    mark_seen: bool = True,
) -> str:
    """Render a compact ~25-token chip profile notice ONCE per `profile_key`.

    Returns `""` (0 tokens) when no profile exists or when `turns.sqlite -> meta`
    already recorded `last_seen_chip_profile_key == profile["profile_key"]`.
    """
    profile = load_active_chip_profile(stats_dir=stats_dir)
    if profile is None:
        return ""
    profile_key = str(profile["profile_key"]).strip()
    seen_key = get_meta(turns_con, META_LAST_SEEN_CHIP_PROFILE_KEY)
    if seen_key == profile_key:
        return ""

    chip_id = str(profile.get("chip_id") or "unknown")
    model = str(profile.get("model") or "unknown")
    passed = int(profile.get("pass_count") or 0)
    total = int(profile.get("total_count") or 0)
    failed = [str(x) for x in (profile.get("failed_canaries") or []) if str(x).strip()]
    watch_suffix = f" | watch: {', '.join(failed[:3])}" if failed else ""

    notice = (
        "=== ACTIVE CHIP PROFILE (MEASURED) ===\n"
        f"chip={chip_id} ({model}) | canaries={passed}/{total} passed{watch_suffix}"
    )
    if mark_seen:
        mark_chip_profile_seen(turns_con, profile_key)
    return notice
