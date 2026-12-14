"""Tests for per-entity `format_failure_warnings_enabled` config toggle."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from companion.auth import SpeakerIdentity
from companion.config import load_companion_config
from companion.engine.turn_loop import _build_runtime_inventory
from companion.memory.format_failures import record_format_failure_event
from companion.memory.shelf import load_shelf, materialize_starter_shelf


def test_format_failure_warnings_toggle_in_config_and_inventory(tmp_path: Path):
    stats_dir = tmp_path / "stats"
    shelf_dir = tmp_path / "shelf"
    materialize_starter_shelf(shelf_dir)
    now = dt.datetime(2026, 12, 14, 3, 0, 0, tzinfo=dt.timezone.utc)
    record_format_failure_event(
        turn_id="t_old",
        session_id="s_1",
        chip_id="cheap",
        model="deepseek-flash",
        failed_assertions=["missing_emotion_tag"],
        primary_reason="missing_emotion_tag",
        reemit_attempted=False,
        reemit_succeeded=False,
        fallback_used=True,
        rescued_by_parser=False,
        discarded_draft_chars=0,
        raw_output_chars=100,
        stats_dir=stats_dir,
        now_utc=now,
    )

    speaker = SpeakerIdentity(
        username="sofia",
        display_name="Sofia",
        is_primary=True,
        is_authenticated=True,
        trust_tier="primary_human",
    )

    cfg_on_path = tmp_path / "companion_on.json"
    cfg_on_path.write_text(
        json.dumps(
            {
                "name": "Morgana",
                "portrait_scale": 1,
                "shelf_token_cap": 6000,
                "format_failure_warnings_enabled": True,
            }
        ),
        encoding="utf-8",
    )
    cfg_on = load_companion_config(cfg_on_path)
    assert cfg_on.format_failure_warnings_enabled is True
    shelf = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_on_path)

    inv_on = _build_runtime_inventory(
        now_utc=now,
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="deepseek-flash",
        speaker=speaker,
        block_filter=lambda _b: True,
        companion_cfg=cfg_on,
        stats_dir=stats_dir,
    )
    assert "format_failures_recent:" in inv_on

    cfg_off_path = tmp_path / "companion_off.json"
    cfg_off_path.write_text(
        json.dumps(
            {
                "name": "Morgana",
                "portrait_scale": 1,
                "shelf_token_cap": 6000,
                "format_failure_warnings_enabled": False,
            }
        ),
        encoding="utf-8",
    )
    cfg_off = load_companion_config(cfg_off_path)
    assert cfg_off.format_failure_warnings_enabled is False

    inv_off = _build_runtime_inventory(
        now_utc=now,
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="deepseek-flash",
        speaker=speaker,
        block_filter=lambda _b: True,
        companion_cfg=cfg_off,
        stats_dir=stats_dir,
    )
    assert "format_failures_recent:" not in inv_off
