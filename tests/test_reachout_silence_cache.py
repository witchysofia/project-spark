"""Tests for the 8h `reach_out` silence fingerprint cache and nullable `pause_when_host_idle_after`."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from companion.engine.reachout import (
    load_reachout_config,
    reset_reachout_schedule_on_user_message,
    run_reachout_knock,
)
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import CompletionResult
from companion.memory.carryover import add_carryover_thought
from companion.memory.library import materialize_starter_library
from companion.memory.scheduled_knocks import schedule_knock, set_host_presence_override
from companion.memory.shelf import materialize_starter_shelf
from tests.test_commit5_engine import StrictScriptedLLMClient


def _silence_res(reason: str = "Nothing new.") -> CompletionResult:
    return CompletionResult(
        content=json.dumps({"decision": "silence", "skip_reason": reason}),
        tool_calls=(),
        chip_id="cheap",
        model="deepseek-chat",
        endpoint="https://example.invalid",
        prompt_tokens=100,
        completion_tokens=20,
    )


def test_reachout_silence_cache_holds_8h_and_invalidates_on_change(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    for sub in ("db", "stats", "logs", "switches", "diary", "backups", "changes", "archive"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    library_dir = materialize_starter_library(data_dir / "library")
    turns_db = data_dir / "db" / "turns.sqlite"
    locks_db = data_dir / "db" / "locks.sqlite"
    carryover_path = data_dir / "carryover.json"
    knocks_path = data_dir / "scheduled_knocks.json"

    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps({"name": "Azoth", "timezone": "UTC", "primary_username": "sofia", "primary_display_name": "Sofia"}),
        encoding="utf-8",
    )
    ro_cfg = tmp_path / "reachout.json"
    ro_cfg.write_text(
        json.dumps(
            {
                "enabled": True,
                "scope_sessions": 2,
                "scope_messages_per_session": 10,
                "normal_min_interval": "1h",
                "normal_max_interval": "3h",
                "after_reachout_min_interval": "2h",
                "after_reachout_max_interval": "8h",
                "pause_when_host_idle_after": None,
                "silence_cache_max_age": "8h",
            }
        ),
        encoding="utf-8",
    )

    parsed = load_reachout_config(ro_cfg)
    assert parsed.pause_when_host_idle_after is None
    assert parsed.pause_when_host_idle_seconds is None
    assert parsed.silence_cache_max_age == "8h"
    assert parsed.silence_cache_max_seconds == 28800

    t0 = dt.datetime(2026, 12, 2, 12, 0, 0, tzinfo=dt.timezone.utc)
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Chat", owner_username="sofia")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Hello",
            started_at=t0.timestamp() - 3600,
            finished_at=t0.timestamp() - 3600,
        )
    finally:
        con.close()

    client = StrictScriptedLLMClient([], [_silence_res("Quiet 1"), _silence_res("Quiet 2"), _silence_res("Quiet 3"), _silence_res("Quiet 4")])

    # 1. Even with 10 hours OS idle, nullable pause_when_host_idle_after does NOT pause!
    r1 = run_reachout_knock(
        trigger="pulse",
        client=client,
        reachout_cfg_path=ro_cfg,
        turns_db_path=turns_db,
        locks_db_path=locks_db,
        shelf_dir=shelf_dir,
        library_dir=library_dir,
        carryover_path=carryover_path,
        stats_dir=data_dir / "stats",
        logs_dir=data_dir / "logs",
        switches_dir=data_dir / "switches",
        companion_cfg_path=comp_cfg,
        idle_seconds_fn=lambda: 36000.0,
        now_fn=lambda: t0,
    )
    assert r1.ran is True
    assert r1.reason == "silence"
    assert len(client.complete_calls) == 1

    # 2. Manual `asleep` / `do_not_disturb` presence override STILL pauses randomized knocks!
    con = open_turns_db(turns_db)
    try:
        set_host_presence_override(con, "asleep")
    finally:
        con.close()
    r_asleep = run_reachout_knock(
        trigger="pulse",
        client=client,
        reachout_cfg_path=ro_cfg,
        turns_db_path=turns_db,
        locks_db_path=locks_db,
        shelf_dir=shelf_dir,
        library_dir=library_dir,
        carryover_path=carryover_path,
        stats_dir=data_dir / "stats",
        logs_dir=data_dir / "logs",
        switches_dir=data_dir / "switches",
        companion_cfg_path=comp_cfg,
        now_fn=lambda: t0 + dt.timedelta(minutes=30),
    )
    assert r_asleep.reason == "paused_presence_override"
    assert r_asleep.llm_calls == 0

    con = open_turns_db(turns_db)
    try:
        set_host_presence_override(con, "available")
    finally:
        con.close()

    # 3. 2 hours later with NO new turns/threads/carryover -> skipped_unchanged (0 LLM calls)!
    r2 = run_reachout_knock(
        trigger="pulse",
        client=client,
        reachout_cfg_path=ro_cfg,
        turns_db_path=turns_db,
        locks_db_path=locks_db,
        shelf_dir=shelf_dir,
        library_dir=library_dir,
        carryover_path=carryover_path,
        stats_dir=data_dir / "stats",
        logs_dir=data_dir / "logs",
        switches_dir=data_dir / "switches",
        companion_cfg_path=comp_cfg,
        now_fn=lambda: t0 + dt.timedelta(hours=2),
    )
    assert r2.ran is False
    assert r2.reason == "skipped_unchanged"
    assert r2.llm_calls == 0
    assert len(client.complete_calls) == 1

    # 4. A scheduled knock BYPASSES the silence cache!
    sched = schedule_knock(
        target_time_iso=(t0 + dt.timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        rationale="Check back later",
        knocks_path=knocks_path,
        now_utc=t0,
    )
    r_sched = run_reachout_knock(
        trigger="scheduled",
        client=client,
        reachout_cfg_path=ro_cfg,
        turns_db_path=turns_db,
        locks_db_path=locks_db,
        shelf_dir=shelf_dir,
        library_dir=library_dir,
        carryover_path=carryover_path,
        stats_dir=data_dir / "stats",
        logs_dir=data_dir / "logs",
        switches_dir=data_dir / "switches",
        companion_cfg_path=comp_cfg,
        scheduled_knock=sched,
        knocks_path=knocks_path,
        now_fn=lambda: t0 + dt.timedelta(hours=3),
    )
    assert r_sched.ran is True
    assert len(client.complete_calls) == 2

    # 5. Adding a carryover thought invalidates the fingerprint -> next pulse runs!
    add_carryover_thought(
        thought_id="c-new-1",
        text="New thought from idle_thoughts.",
        carryover_path=carryover_path,
        archive_dir=data_dir / "archive",
        now_utc=t0 + dt.timedelta(hours=4),
    )
    r3 = run_reachout_knock(
        trigger="pulse",
        client=client,
        reachout_cfg_path=ro_cfg,
        turns_db_path=turns_db,
        locks_db_path=locks_db,
        shelf_dir=shelf_dir,
        library_dir=library_dir,
        carryover_path=carryover_path,
        stats_dir=data_dir / "stats",
        logs_dir=data_dir / "logs",
        switches_dir=data_dir / "switches",
        companion_cfg_path=comp_cfg,
        now_fn=lambda: t0 + dt.timedelta(hours=4, minutes=10),
    )
    assert r3.ran is True
    assert len(client.complete_calls) == 3

    # 6. After 8h with no changes, the 8h cap expires and reach_out re-evaluates!
    r4 = run_reachout_knock(
        trigger="pulse",
        client=client,
        reachout_cfg_path=ro_cfg,
        turns_db_path=turns_db,
        locks_db_path=locks_db,
        shelf_dir=shelf_dir,
        library_dir=library_dir,
        carryover_path=carryover_path,
        stats_dir=data_dir / "stats",
        logs_dir=data_dir / "logs",
        switches_dir=data_dir / "switches",
        companion_cfg_path=comp_cfg,
        now_fn=lambda: t0 + dt.timedelta(hours=12, minutes=15),
    )
    assert r4.ran is True
    assert len(client.complete_calls) == 4

    # 7. User message clears the silence cache too
    reset_reachout_schedule_on_user_message(
        sess["session_id"],
        turns_db_path=turns_db,
        reachout_cfg_path=ro_cfg,
        stats_dir=data_dir / "stats",
        now_epoch=(t0 + dt.timedelta(hours=13)).timestamp(),
    )
