"""Tests for Phase 06c: 3-slot scheduled knocks, lead/spacing/48h expiry,
disk-verified anchors, 30m active-chat deferral, host-idle streak cap (2),
[SCHEDULED KNOCK CONTEXT] & anchor preload, G11 per-session breakdown,
independent 60s pulse tick dispatch, and explicit presence override.
"""

from __future__ import annotations

import datetime as dt
import json
import random
from pathlib import Path
from typing import Any

import pytest

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.pulse import run_pulse_tick
from companion.engine.reachout import (
    get_idle_scheduled_streak,
    load_reachout_config,
    reset_reachout_schedule_on_user_message,
    run_reachout_knock,
)
from companion.guards.db import (
    create_session,
    create_turn,
    get_meta,
    open_turns_db,
    set_meta,
)
from companion.llm.client import CompletionResult
from companion.memory.library import materialize_starter_library
from companion.memory.scheduled_knocks import (
    META_HOST_PRESENCE_OVERRIDE,
    cancel_scheduled_knock,
    expire_overdue_scheduled_knocks,
    get_due_scheduled_knock,
    get_host_presence_override,
    load_scheduled_knocks,
    make_schedule_knock_tool_handler,
    reschedule_knock,
    schedule_knock,
    set_host_presence_override,
)
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.threads import open_thread


class ScriptedReachoutLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> CompletionResult:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "messages": messages,
                "tools": tools,
            }
        )
        if not self._responses:
            raise AssertionError("ScriptedReachoutLLM ran out of responses")
        return CompletionResult(
            content=self._responses.pop(0),
            tool_calls=(),
            chip_id=tier.chip_id,
            model="fake-model",
            endpoint="http://127.0.0.1/fake",
            prompt_tokens=90,
            completion_tokens=30,
        )


def _models_cfg() -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="fake-cheap",
        endpoint="http://127.0.0.1/fake",
        api_key_env="",
    )
    return ModelsConfig(
        default_chat_tier="cheap",
        tiers={"cheap": cheap},
        background_jobs={"self_reflection": "cheap", "reach_out": "cheap"},
    )


def _setup_env(tmp_path: Path) -> dict[str, Path]:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = tmp_path / "data"
    shelf_dir = materialize_starter_shelf(
        data_dir / "shelf",
        src_dir=repo_root / "data" / "shelf",
    )
    lib_dir = materialize_starter_library(
        data_dir / "library",
        src_dir=repo_root / "data" / "library",
    )
    (lib_dir / "people").mkdir(parents=True, exist_ok=True)
    # Clean threads.json in tmp_path so tests start with known threads.
    (lib_dir / "threads.json").write_text(
        json.dumps(
            {
                "id": "threads",
                "summary": "Open threads.",
                "cross_links": [],
                "claims": [],
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    for sub in ("db", "archive", "backups", "changes", "diary", "stats", "logs", "switches"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)

    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps(
            {
                "name": "Companion",
                "last_name": "",
                "primary_username": "host",
                "primary_display_name": "Host",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 5000,
                "max_cue_autoload": 2,
            }
        ),
        encoding="utf-8",
    )
    return {
        "data_dir": data_dir,
        "turns_db": data_dir / "db" / "turns.sqlite",
        "locks_db": data_dir / "db" / "locks.sqlite",
        "knocks_path": data_dir / "scheduled_knocks.json",
        "shelf_dir": shelf_dir,
        "library_dir": lib_dir,
        "archive_dir": data_dir / "archive",
        "backups_dir": data_dir / "backups",
        "changes_dir": data_dir / "changes",
        "diary_dir": data_dir / "diary",
        "stats_dir": data_dir / "stats",
        "logs_dir": data_dir / "logs",
        "switches_dir": data_dir / "switches",
        "companion_cfg": comp_cfg,
    }


def test_queue_caps_lead_spacing_cancel_reschedule_and_anchors(tmp_path: Path) -> None:
    env = _setup_env(tmp_path)
    t0 = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)

    con = open_turns_db(env["turns_db"])
    try:
        sess = create_session(con, title="Main", owner_username="host", now=t0.timestamp() - 7200)
        u_turn = create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Remind me to check the benchmark tonight.",
            speaker="Host",
            started_at=t0.timestamp() - 7200,
            finished_at=t0.timestamp() - 7200,
        )
    finally:
        con.close()

    open_thread(
        thread_id="thread-bench-check",
        text="Benchmark comparison pending.",
        library_dir=env["library_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        now_utc=t0,
    )

    # Rejects < 15m lead.
    with pytest.raises(ValueError, match="15m"):
        schedule_knock(
            in_duration="10m",
            rationale="Too soon",
            knocks_path=env["knocks_path"],
            companion_cfg_path=env["companion_cfg"],
            now_utc=t0,
        )

    # Rejects nonexistent disk anchors.
    with pytest.raises(ValueError, match="anchor_turn_id"):
        schedule_knock(
            in_duration="1h",
            rationale="Bad turn anchor",
            anchor_turn_id="nonexistent_turn",
            knocks_path=env["knocks_path"],
            turns_db_path=env["turns_db"],
            companion_cfg_path=env["companion_cfg"],
            now_utc=t0,
        )
    with pytest.raises(ValueError, match="anchor_thread_id"):
        schedule_knock(
            in_duration="1h",
            rationale="Bad thread anchor",
            anchor_thread_id="nonexistent-thread",
            knocks_path=env["knocks_path"],
            library_dir=env["library_dir"],
            companion_cfg_path=env["companion_cfg"],
            now_utc=t0,
        )

    # Slot 1 with verified turn + thread anchors & relative duration.
    k1 = schedule_knock(
        in_duration="1h",
        rationale="Check benchmark results after evening run.",
        anchor_turn_id=u_turn["turn_id"],
        anchor_thread_id="thread-bench-check",
        knocks_path=env["knocks_path"],
        turns_db_path=env["turns_db"],
        library_dir=env["library_dir"],
        companion_cfg_path=env["companion_cfg"],
        now_utc=t0,
    )
    assert k1["anchor_session_id"] == sess["session_id"]

    # Rejects < 30m spacing against k1.
    with pytest.raises(ValueError, match="spacing"):
        schedule_knock(
            in_duration="1h15m",
            rationale="Too close to k1",
            knocks_path=env["knocks_path"],
            companion_cfg_path=env["companion_cfg"],
            now_utc=t0,
        )

    # Slots 2..10 (spacing >= 30m each).
    k2 = schedule_knock(
        in_duration="3h",
        rationale="Second slot",
        knocks_path=env["knocks_path"],
        companion_cfg_path=env["companion_cfg"],
        now_utc=t0,
    )
    k3 = schedule_knock(
        target_time_iso="2026-11-28T18:00:00Z",
        rationale="Third slot",
        knocks_path=env["knocks_path"],
        companion_cfg_path=env["companion_cfg"],
        now_utc=t0,
    )
    for slot_idx in range(4, 11):
        schedule_knock(
            in_duration=f"{slot_idx + 3}h",
            rationale=f"Slot {slot_idx}",
            knocks_path=env["knocks_path"],
            companion_cfg_path=env["companion_cfg"],
            now_utc=t0,
        )
    assert len(load_scheduled_knocks(knocks_path=env["knocks_path"], status="pending")) == 10

    # 11th slot refused.
    with pytest.raises(ValueError, match="full"):
        schedule_knock(
            in_duration="20h",
            rationale="Overflow",
            knocks_path=env["knocks_path"],
            companion_cfg_path=env["companion_cfg"],
            now_utc=t0,
        )

    # Reschedule k2 cleanly.
    k2_upd = reschedule_knock(
        k2["knock_id"],
        in_duration="4h",
        rationale="Shifted later",
        knocks_path=env["knocks_path"],
        companion_cfg_path=env["companion_cfg"],
        now_utc=t0,
    )
    assert k2_upd["rationale"] == "Shifted later"

    # Cancel k3 requires non-empty cancel_reason.
    with pytest.raises(ValueError, match="cancel_reason"):
        cancel_scheduled_knock(k3["knock_id"], cancel_reason="", knocks_path=env["knocks_path"])
    c3 = cancel_scheduled_knock(
        k3["knock_id"],
        cancel_reason="No longer needed",
        knocks_path=env["knocks_path"],
        now_utc=t0,
    )
    assert c3["status"] == "cancelled"
    assert len(load_scheduled_knocks(knocks_path=env["knocks_path"], status="pending")) == 9


def test_overdue_48h_expiry_logs_to_reachout_log(tmp_path: Path) -> None:
    env = _setup_env(tmp_path)
    t0 = dt.datetime(2026, 11, 20, 12, 0, tzinfo=dt.timezone.utc)
    k1 = schedule_knock(
        in_duration="1h",
        rationale="Follow up on evening patch.",
        knocks_path=env["knocks_path"],
        companion_cfg_path=env["companion_cfg"],
        now_utc=t0,
    )

    # At +49h after scheduled time (>48h grace): expires cleanly and logs expired_overdue.
    t_late = t0 + dt.timedelta(hours=50)
    assert get_due_scheduled_knock(knocks_path=env["knocks_path"], now_utc=t_late) is None
    expired = expire_overdue_scheduled_knocks(
        knocks_path=env["knocks_path"],
        stats_dir=env["stats_dir"],
        now_utc=t_late,
    )
    assert len(expired) == 1
    assert expired[0]["knock_id"] == k1["knock_id"]

    ro_log = env["stats_dir"] / "reachout_log.jsonl"
    assert ro_log.is_file()
    rows = [json.loads(ln) for ln in ro_log.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert rows[-1]["event"] == "expired_overdue"
    assert rows[-1]["knock_id"] == k1["knock_id"]


def test_active_chat_30m_deferral_and_host_idle_streak_2_and_anchor_preload(tmp_path: Path) -> None:
    env = _setup_env(tmp_path)
    ro_cfg = tmp_path / "reachout_3h.json"
    ro_cfg.write_text(json.dumps({"enabled": True, "pause_when_host_idle_after": "3h"}), encoding="utf-8")
    models_cfg = _models_cfg()
    t0 = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)

    con = open_turns_db(env["turns_db"])
    try:
        sess = create_session(con, title="Evening Chat", owner_username="host", now=t0.timestamp() - 600)
        t_anchor = create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Check back in an hour on the test suite.",
            speaker="Host",
            started_at=t0.timestamp() - 600,
            finished_at=t0.timestamp() - 600,
        )
    finally:
        con.close()

    k1 = schedule_knock(
        in_duration="1h",
        rationale="Check in on the test suite progress.",
        anchor_turn_id=t_anchor["turn_id"],
        knocks_path=env["knocks_path"],
        turns_db_path=env["turns_db"],
        companion_cfg_path=env["companion_cfg"],
        now_utc=t0,
    )

    # Active conversation deferral: host sent a message 15m ago (< 30m gap) -> 0 LLM calls, knock preserved pending!
    t_active = t0 + dt.timedelta(minutes=5)
    llm_unused = ScriptedReachoutLLM([])
    deferred = run_reachout_knock(
        trigger="scheduled",
        client=llm_unused,
        models_cfg=models_cfg,
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: t_active,
        idle_seconds_fn=lambda: 60.0,
        scheduled_knock=k1,
        knocks_path=env["knocks_path"],
    )
    assert deferred.reason == "deferred_active_conversation"
    assert deferred.llm_calls == 0
    still_pending = load_scheduled_knocks(knocks_path=env["knocks_path"], status="pending")
    assert len(still_pending) == 1 and still_pending[0]["rationale"] == k1["rationale"]

    # At +2h while host is IDLE >= 3h (14400s):
    # - Randomized knock is PAUSED (0 LLM calls).
    t_idle = t0 + dt.timedelta(hours=2)
    rand_paused = run_reachout_knock(
        trigger="pulse",
        client=llm_unused,
        models_cfg=models_cfg,
        reachout_cfg_path=ro_cfg,
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: t_idle,
        idle_seconds_fn=lambda: 14400.0,
        scheduled_knock=None,
        knocks_path=env["knocks_path"],
    )
    assert rand_paused.reason == "paused_host_idle"
    assert rand_paused.llm_calls == 0

    # - Scheduled knock #1 IS ALLOWED while idle (streak 0 -> 1), preloads [SCHEDULED KNOCK CONTEXT]
    #   & [SCHEDULED KNOCK ANCHOR CONTEXT], and schedules follow-up knock #2 via JSON!
    llm_ok = ScriptedReachoutLLM(
        [
            json.dumps(
                {
                    "decision": "silence",
                    "skip_reason": "Nothing urgent yet; scheduling one more check later.",
                    "close_threads": [],
                    "schedule_knock": {
                        "in_duration": "1h",
                        "rationale": "Second scheduled check while idle.",
                    },
                }
            )
        ]
    )
    res1 = run_reachout_knock(
        trigger="scheduled",
        client=llm_ok,
        models_cfg=models_cfg,
        reachout_cfg_path=ro_cfg,
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: t_idle,
        idle_seconds_fn=lambda: 14400.0,
        scheduled_knock=k1,
        knocks_path=env["knocks_path"],
    )
    assert res1.reason == "silence"
    assert res1.scheduled_knock_id == k1["knock_id"]
    assert res1.scheduled_followup_id.startswith("sk_")
    prompt_body = llm_ok.calls[0]["messages"][0]["content"]
    assert "SCHEDULED KNOCK CONTEXT" in prompt_body
    assert "SCHEDULED KNOCK ANCHOR CONTEXT" in prompt_body
    assert t_anchor["turn_id"] in prompt_body
    assert "unanswered_reachouts_by_session:" in prompt_body

    con = open_turns_db(env["turns_db"])
    try:
        assert get_idle_scheduled_streak(con) == 1
        # Simulate streak already at cap (2) -> 3rd idle scheduled knock is paused (0 LLM calls).
        set_meta(con, "reachout_idle_scheduled_streak", "2")
    finally:
        con.close()

    k2 = load_scheduled_knocks(knocks_path=env["knocks_path"], status="pending")[0]
    capped = run_reachout_knock(
        trigger="scheduled",
        client=llm_unused,
        models_cfg=models_cfg,
        reachout_cfg_path=ro_cfg,
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: t_idle + dt.timedelta(hours=2),
        idle_seconds_fn=lambda: 14400.0,
        scheduled_knock=k2,
        knocks_path=env["knocks_path"],
    )
    assert capped.reason == "paused_host_idle"
    assert capped.llm_calls == 0

    # Primary user message resets idle scheduled streak back to 0!
    reset_reachout_schedule_on_user_message(
        sess["session_id"],
        turns_db_path=env["turns_db"],
        stats_dir=env["stats_dir"],
        now_epoch=(t_idle + dt.timedelta(hours=3)).timestamp(),
    )
    con = open_turns_db(env["turns_db"])
    try:
        assert get_idle_scheduled_streak(con) == 0
    finally:
        con.close()


def test_pulse_tick_fires_due_scheduled_knock_independently_and_rerolls_next_run(tmp_path: Path) -> None:
    env = _setup_env(tmp_path)
    ro_cfg = tmp_path / "reachout_3h.json"
    ro_cfg.write_text(json.dumps({"enabled": True, "pause_when_host_idle_after": "3h"}), encoding="utf-8")
    models_cfg = _models_cfg()
    t0 = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)

    con = open_turns_db(env["turns_db"])
    try:
        sess = create_session(con, title="Pulse Test", owner_username="host", now=t0.timestamp() - 7200)
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Check back later.",
            speaker="Host",
            started_at=t0.timestamp() - 7200,
            finished_at=t0.timestamp() - 7200,
        )
        # Set randomized reach_out next_run_ts far in the future (+10h) to prove scheduled knocks
        # are decoupled from pulse:reach_out:next_run_ts!
        far_future = (t0 + dt.timedelta(hours=10)).timestamp()
        set_meta(con, "pulse:reach_out:next_run_ts", str(far_future))
    finally:
        con.close()

    k1 = schedule_knock(
        in_duration="30m",
        rationale="Independent pulse tick check.",
        knocks_path=env["knocks_path"],
        companion_cfg_path=env["companion_cfg"],
        now_utc=t0,
    )

    pulse_cfg = tmp_path / "pulse.json"
    pulse_cfg.write_text(
        json.dumps(
            {
                "enabled": True,
                "poll_interval_seconds": 60,
                "modules": {
                    "reach_out": {
                        "enabled": True,
                        "min_interval": "30m",
                        "max_interval": "2h",
                        "chip": "cheap",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    llm = ScriptedReachoutLLM(
        [json.dumps({"decision": "silence", "skip_reason": "Checked in, all quiet.", "close_threads": []})]
    )
    t_due = t0 + dt.timedelta(minutes=31)
    results = run_pulse_tick(
        pulse_cfg_path=pulse_cfg,
        client=llm,
        models_cfg=models_cfg,
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        diary_dir=env["diary_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: t_due,
        idle_seconds_fn=lambda: 120.0,
        rng=random.Random(7),
        knocks_path=env["knocks_path"],
    )
    assert len(results) == 1
    assert results[0].module == "reach_out"
    assert results[0].status == "executed"
    assert k1["knock_id"] in results[0].detail

    # Randomized next_run_ts was re-rolled cleanly into [t_due + 30m, t_due + 2h]!
    con = open_turns_db(env["turns_db"])
    try:
        rerolled = float(get_meta(con, "pulse:reach_out:next_run_ts") or "0")
    finally:
        con.close()
    assert t_due.timestamp() + 1800 <= rerolled <= t_due.timestamp() + 7200

    # Tool handler smoke test (guest blocked, primary allowed).
    guest_h = make_schedule_knock_tool_handler(
        is_primary=False,
        knocks_path=env["knocks_path"],
        companion_cfg_path=env["companion_cfg"],
    )
    assert guest_h({"action": "list"})["status"] == "refused"
    prim_h = make_schedule_knock_tool_handler(
        is_primary=True,
        knocks_path=env["knocks_path"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: t_due,
    )
    assert prim_h({"action": "list"})["count"] == 0
    assert prim_h({"action": "list"})["max_slots"] == 10
    assert load_reachout_config().max_pending_scheduled_knocks == 10


def test_presence_override_asleep_dnd_and_zero_activity_history(tmp_path: Path) -> None:
    """sug_d30c357bfe45: explicit asleep/DND overrides active keyboard; zero history stored."""
    env = _setup_env(tmp_path)
    ro_cfg = tmp_path / "reachout_3h.json"
    ro_cfg.write_text(json.dumps({"enabled": True, "pause_when_host_idle_after": "3h"}), encoding="utf-8")
    models_cfg = _models_cfg()
    t0 = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)

    con = open_turns_db(env["turns_db"])
    try:
        assert get_host_presence_override(con) == "available"
        assert set_host_presence_override(con, "asleep") == "asleep"
        assert get_host_presence_override(con) == "asleep"
        assert set_host_presence_override(con, "do_not_disturb") == "do_not_disturb"
        assert get_host_presence_override(con) == "do_not_disturb"
        # Overwrites single key in place; zero per-hour activity history keys created.
        rows = con.execute("SELECT key FROM meta WHERE key LIKE '%presence%'").fetchall()
        assert [r["key"] for r in rows] == [META_HOST_PRESENCE_OVERRIDE]
        with pytest.raises(ValueError):
            set_host_presence_override(con, "invalid_state")

        sess = create_session(con, title="Presence Test", owner_username="host", now=t0.timestamp() - 7200)
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Earlier question.",
            speaker="Host",
            started_at=t0.timestamp() - 7200,
            finished_at=t0.timestamp() - 7200,
        )
    finally:
        con.close()

    # Randomized knock pauses with 0 LLM calls even when keyboard idle is 0s!
    llm_unused = ScriptedReachoutLLM([])
    paused = run_reachout_knock(
        trigger="pulse",
        client=llm_unused,
        models_cfg=models_cfg,
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: t0,
        idle_seconds_fn=lambda: 0.0,
        scheduled_knock=None,
        knocks_path=env["knocks_path"],
    )
    assert paused.ran is False
    assert paused.reason == "paused_presence_override"
    assert paused.llm_calls == 0

    # Explicit "available" restores normal evaluation.
    con = open_turns_db(env["turns_db"])
    try:
        assert set_host_presence_override(con, "available") == "available"
    finally:
        con.close()

    llm_ok = ScriptedReachoutLLM(
        [json.dumps({"decision": "silence", "skip_reason": "Available again, staying quiet."})]
    )
    resumed = run_reachout_knock(
        trigger="pulse",
        client=llm_ok,
        models_cfg=models_cfg,
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: t0 + dt.timedelta(minutes=5),
        idle_seconds_fn=lambda: 0.0,
        scheduled_knock=None,
        knocks_path=env["knocks_path"],
    )
    assert resumed.ran is True
    assert resumed.reason == "silence"
    assert "host_presence_override: available" in llm_ok.calls[0]["messages"][0]["content"]


def test_prompts_and_changelog_interpolate_configured_knock_cap(tmp_path: Path) -> None:
    """sug_51a9f4a6cd9f: prompts, triage, and changelog fallback reflect live configured cap."""
    from companion.engine.reachout import _render_reachout_system_suffix
    from companion.engine.reflection import (
        _build_triage_prompt,
        _resolve_max_pending_scheduled_knocks,
    )
    from companion.memory.changelog import _sanitize_config_snapshot

    assert "up to 7 pending slots" in _render_reachout_system_suffix(7)
    assert "up to 3 pending slots" not in _render_reachout_system_suffix(7)

    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    comp_cfg = cfg_dir / "companion.json"
    comp_cfg.write_text("{}", encoding="utf-8")
    (cfg_dir / "reachout.json").write_text(
        json.dumps({"enabled": True, "max_pending_scheduled_knocks": 7}),
        encoding="utf-8",
    )
    assert _resolve_max_pending_scheduled_knocks(comp_cfg) == 7

    triage_sys, _ = _build_triage_prompt(
        shelf_rendered_text="SHELF",
        overview_text="OVERVIEW",
        diary_backlog_text="BACKLOG",
        compressed_digest_text="",
        verbatim_transcript_text="",
        max_pending_scheduled_knocks=7,
    )
    assert "max 7 pending slots" in triage_sys
    assert "max 10 pending slots" not in triage_sys

    ro_snap = _sanitize_config_snapshot("reachout.json", {"enabled": True})
    assert ro_snap["max_pending_scheduled_knocks"] == 10
