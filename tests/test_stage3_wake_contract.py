"""Offline tests for Stage 3 v1: PulseWakeContract, two-phase verified wake receipts,
end-to-end `self_reflection` cron wiring, rebuild cap = 1, proactive lookback guard,
due-but-not-fired/overdue visibility, pause-threshold digest, and metadata-only hygiene.
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

import pytest

from companion.config import (
    CompanionSettings,
    ModelTierConfig,
    ModelsConfig,
    load_models_config,
)
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.engine.pulse import run_pulse_tick
from companion.engine.wake_contract import (
    DEFAULT_PAUSE_DIGEST_SUPPRESSION_COUNT,
    DEFAULT_PAUSE_DIGEST_THRESHOLD_SECONDS,
    DEFAULT_WAKE_ALLOWED_LOOPS,
    PAUSE_DIGEST_TELEMETRY_FILENAME,
    PULSE_WAKE_CONTRACTS,
    WAKE_RECEIPTS_SUBDIR,
    WAKE_SCHEDULER_STATE_FILENAME,
    PulseWakeContract,
    assert_can_schedule_wake_from_inside_wake,
    assert_loop_allowed_to_wake,
    attempt_wake_rebuild,
    check_scheduler_budget_and_cooldown,
    classify_recheck_condition,
    clear_due_but_not_fired,
    close_wake_receipt,
    evaluate_pause_digest,
    evaluate_recheck_condition,
    evaluate_wake_stop_condition,
    get_wake_contract,
    list_wake_receipts,
    open_pending_wake_receipt,
    record_due_but_not_fired,
    record_preflight_skip,
    render_due_but_not_fired_home_line,
    render_wake_provenance_context,
)
from companion.guards.db import (
    arm_once,
    create_session,
    create_turn,
    open_locks_db,
    open_turns_db,
    set_meta,
    set_suppression_lease,
)
from companion.guards.workload_budgets import record_workload_usage
from companion.guards.tool_manifest import generate_home_chat_manifest
from companion.llm.client import CompletionResult, LLMClient


class _FakeLLMClient(LLMClient):
    """Offline fake LLM client that records captured prompts and runs an optional hook."""

    def __init__(
        self,
        responses: list[str],
        *,
        on_call: Any = None,
    ) -> None:
        super().__init__()
        self._responses = list(responses)
        self._on_call = on_call
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> CompletionResult:
        rec = {
            "tier": tier,
            "system_prompt": system_prompt,
            "messages": list(messages),
            "tools": tools,
        }
        self.calls.append(rec)
        if self._on_call is not None:
            self._on_call(rec)
        text = self._responses.pop(0) if self._responses else '{"actions": []}'
        return CompletionResult(
            text,
            (),
            tier.chip_id,
            tier.model,
            tier.endpoint,
            120,
            40,
        )


def _fake_models_cfg() -> ModelsConfig:
    return load_models_config()


def _setup_sandbox(tmp_path: Path) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    data_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    shelf_dir = data_dir / "shelf"
    library_dir = data_dir / "library"
    materialize_starter_shelf(shelf_dir)
    materialize_starter_library(library_dir)

    turns_db = data_dir / "db" / "turns.sqlite"
    locks_db = data_dir / "db" / "locks.sqlite"
    turns_db.parent.mkdir(parents=True, exist_ok=True)
    open_turns_db(turns_db).close()
    open_locks_db(locks_db).close()

    pulse_cfg = cfg_dir / "pulse.json"
    pulse_cfg.write_text(
        json.dumps(
            {
                "enabled": True,
                "tick_interval_seconds": 300,
                "modules": {
                    "self_reflection": {
                        "enabled": True,
                        "min_interval": "1h",
                        "max_interval": "2h",
                        "chip": "cheap",
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    companion_cfg = cfg_dir / "companion.json"
    companion_cfg.write_text(
        json.dumps(
            {
                "companion_name": "Azoth",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
                "timezone": "UTC",
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "data_dir": data_dir,
        "cfg_dir": cfg_dir,
        "shelf_dir": shelf_dir,
        "library_dir": library_dir,
        "turns_db": turns_db,
        "locks_db": locks_db,
        "pulse_cfg": pulse_cfg,
        "companion_cfg": companion_cfg,
        "stats_dir": data_dir / "stats",
        "logs_dir": data_dir / "logs",
        "diary_dir": data_dir / "diary",
        "drafts_dir": data_dir / "drafts",
        "changes_dir": data_dir / "changes",
        "backups_dir": data_dir / "backups",
        "archive_dir": data_dir / "archive",
        "objections_dir": data_dir / "objections",
        "suggestions_dir": data_dir / "suggestions",
        "switches_dir": data_dir / "switches",
    }


def _seed_unreflected_exchange(turns_db: Path, *, now_utc: dt.datetime, canary: str = "hello") -> None:
    con = open_turns_db(turns_db)
    try:
        try:
            create_session(con, session_id="sess_stage3", title="Stage 3", owner_username="sofia")
        except Exception:
            pass
        t0_ep = (now_utc - dt.timedelta(minutes=30)).timestamp()
        t1_ep = (now_utc - dt.timedelta(minutes=29)).timestamp()
        create_turn(
            con,
            session_id="sess_stage3",
            role="user",
            status="done",
            content=f"Checking in about {canary}",
            started_at=t0_ep,
            finished_at=t0_ep,
            speaker_username_at_turn="sofia",
        )
        create_turn(
            con,
            session_id="sess_stage3",
            role="assistant",
            status="done",
            content="Noted cleanly.",
            emotion="calm",
            started_at=t1_ep,
            finished_at=t1_ep,
            speaker_username_at_turn="azoth",
        )
        # Mark self_reflection as due right now for non-forced pulse ticks.
        set_meta(con, "pulse:self_reflection:next_run_ts", str((now_utc - dt.timedelta(minutes=5)).timestamp()))
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 1. End-to-End Cron Loop (`self_reflection`) Through PulseWakeContract
# ---------------------------------------------------------------------------


def test_self_reflection_preflight_empty_zero_llm_calls_and_skip_breakdown(tmp_path: Path) -> None:
    sb = _setup_sandbox(tmp_path)
    t0 = dt.datetime(2026, 12, 21, 12, 0, 0, tzinfo=dt.timezone.utc)
    con = open_turns_db(sb["turns_db"])
    try:
        set_meta(con, "pulse:self_reflection:next_run_ts", str((t0 - dt.timedelta(minutes=1)).timestamp()))
    finally:
        con.close()

    client = _FakeLLMClient(['{"actions": []}'])
    results = run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        client=client,
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        drafts_dir=sb["drafts_dir"],
        archive_dir=sb["archive_dir"],
        backups_dir=sb["backups_dir"],
        changes_dir=sb["changes_dir"],
        diary_dir=sb["diary_dir"],
        objections_dir=sb["objections_dir"],
        suggestions_dir=sb["suggestions_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t0,
    )
    assert len(results) == 1
    assert results[0].status == "skipped_empty"
    assert results[0].llm_called is False
    assert len(client.calls) == 0

    snap = list_wake_receipts(stats_dir=sb["stats_dir"], now_utc=t0)
    assert snap["receipts"] == []
    assert snap["pending_count"] == 0
    assert snap["preflight_skips"]["empty"] >= 1


def test_self_reflection_end_to_end_pending_before_wake_provenance_and_silence_cooldown(
    tmp_path: Path,
) -> None:
    sb = _setup_sandbox(tmp_path)
    t0 = dt.datetime(2026, 12, 21, 14, 0, 0, tzinfo=dt.timezone.utc)
    secret_canary = "SUPER_SECRET_DIARY_CANARY_9911"
    _seed_unreflected_exchange(sb["turns_db"], now_utc=t0, canary=secret_canary)

    observed_during_llm: dict[str, Any] = {}

    def _on_llm_call(call_kwargs: dict[str, Any]) -> None:
        # Phase 1 invariant: pending wake receipt MUST ALREADY EXIST on disk BEFORE LLM finishes!
        mid_snap = list_wake_receipts(stats_dir=sb["stats_dir"], now_utc=t0)
        observed_during_llm["pending_count"] = mid_snap["pending_count"]
        observed_during_llm["pending_ids"] = list(mid_snap["pending_wake_ids"])
        # Capture prompt text to verify wake provenance injection (no new tool required).
        msgs = call_kwargs.get("messages") or []
        observed_during_llm["prompt_joined"] = "\n".join(str(m.get("content") or "") for m in msgs)

    client = _FakeLLMClient(['{"actions": []}'], on_call=_on_llm_call)
    results = run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        client=client,
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        drafts_dir=sb["drafts_dir"],
        archive_dir=sb["archive_dir"],
        backups_dir=sb["backups_dir"],
        changes_dir=sb["changes_dir"],
        diary_dir=sb["diary_dir"],
        objections_dir=sb["objections_dir"],
        suggestions_dir=sb["suggestions_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t0,
    )
    assert len(results) == 1
    assert results[0].status == "executed"
    assert results[0].llm_called is True

    # Phase 1 verified: receipt was pending on disk when LLM ran.
    assert observed_during_llm["pending_count"] == 1
    wid = observed_during_llm["pending_ids"][0]
    prompt_text = observed_during_llm["prompt_joined"]
    assert "<wake_provenance " in prompt_text
    assert f'wake_id="{wid}"' in prompt_text
    assert 'loop="self_reflection"' in prompt_text
    assert 'shape="cron"' in prompt_text
    assert 'source="pulse_timer"' in prompt_text
    assert 'rebuild_cap="1"' in prompt_text
    assert 'silence_valid="true"' in prompt_text
    assert "budget_remaining=" in prompt_text

    # Phase 2 verified: receipt closed as silent_by_choice and cooldown advanced.
    after_snap = list_wake_receipts(stats_dir=sb["stats_dir"], now_utc=t0)
    assert after_snap["pending_count"] == 0
    assert len(after_snap["receipts"]) == 1
    rec = after_snap["receipts"][0]
    assert rec["status"] == "closed"
    assert rec["outcome"] == "silent_by_choice"
    assert rec["provenance"]["source_file_sha256"]
    assert after_snap["preflight_skips"]["silence_chosen"] >= 1

    # Next non-forced due tick inside silence cooldown MUST be skipped by scheduler (0 LLM calls)
    # and recorded in due_but_not_fired!
    t1 = t0 + dt.timedelta(minutes=5)
    _seed_unreflected_exchange(sb["turns_db"], now_utc=t1, canary="second_turn")
    client2 = _FakeLLMClient(['{"actions": []}'])
    res2 = run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        client=client2,
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        drafts_dir=sb["drafts_dir"],
        archive_dir=sb["archive_dir"],
        backups_dir=sb["backups_dir"],
        changes_dir=sb["changes_dir"],
        diary_dir=sb["diary_dir"],
        objections_dir=sb["objections_dir"],
        suggestions_dir=sb["suggestions_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t1,
    )
    assert res2[0].status == "suppressed_backoff"
    assert res2[0].llm_called is False
    assert len(client2.calls) == 0

    snap2 = list_wake_receipts(stats_dir=sb["stats_dir"], now_utc=t1)
    assert snap2["preflight_skips"]["cooldown"] >= 1
    assert snap2["due_but_not_fired_count"] == 1
    assert snap2["due_but_not_fired"][0]["loop_id"] == "self_reflection"
    assert snap2["due_but_not_fired"][0]["reason"] == "cooldown"

    # Metadata-only hygiene: ZERO canary text anywhere in wake receipts, scheduler state, or logs!
    for fpath in [
        sb["stats_dir"] / WAKE_SCHEDULER_STATE_FILENAME,
        *(sb["stats_dir"] / WAKE_RECEIPTS_SUBDIR).glob("*.json"),
        *(sb["logs_dir"].glob("*.jsonl") if sb["logs_dir"].is_dir() else []),
    ]:
        txt = fpath.read_text(encoding="utf-8")
        assert secret_canary not in txt


# ---------------------------------------------------------------------------
# 2. Pending-Before-Wake Crash Case & Expiry Visibility
# ---------------------------------------------------------------------------


def test_pending_before_wake_crash_remains_visible_and_flags_expiry(tmp_path: Path) -> None:
    stats_dir = tmp_path / "stats"
    contract = get_wake_contract("self_reflection")
    assert contract is not None
    t0 = dt.datetime(2026, 12, 21, 10, 0, 0, tzinfo=dt.timezone.utc)

    # Open pending receipt, then simulate crash before close_wake_receipt is ever called.
    rec = open_pending_wake_receipt(
        contract,
        source="pulse_timer",
        reason="cron_due_with_unreflected_work",
        tick_id="pulse_crash_test",
        what_changed_or_due={"unreflected_turns": 3},
        expiry_seconds=600,
        stats_dir=stats_dir,
        now_utc=t0,
    )
    wid = rec["wake_id"]

    # Immediately visible in default listing (no hidden pending state!).
    snap_now = list_wake_receipts(stats_dir=stats_dir, now_utc=t0 + dt.timedelta(minutes=2))
    assert snap_now["pending_count"] == 1
    assert snap_now["pending_wake_ids"] == [wid]
    assert snap_now["expired_pending_ids"] == []
    assert snap_now["receipts"][0]["status"] == "pending"
    assert snap_now["receipts"][0]["expired"] is False

    # Past expiry -> flagged in expired_pending_ids for reconciliation.
    snap_exp = list_wake_receipts(stats_dir=stats_dir, now_utc=t0 + dt.timedelta(minutes=15))
    assert snap_exp["pending_count"] == 1
    assert snap_exp["expired_pending_ids"] == [wid]
    assert snap_exp["receipts"][0]["expired"] is True


# ---------------------------------------------------------------------------
# 3. Due-But-Not-Fired, Overdue Flag, and Home Turn Context Reachability
# ---------------------------------------------------------------------------


def test_due_but_not_fired_overdue_flag_and_home_context_line(tmp_path: Path) -> None:
    sb = _setup_sandbox(tmp_path)
    t0 = dt.datetime(2026, 12, 21, 15, 0, 0, tzinfo=dt.timezone.utc)
    _seed_unreflected_exchange(sb["turns_db"], now_utc=t0)
    # Schedule due 30s before t0 (inside default 300s grace window).
    tcon = open_turns_db(sb["turns_db"])
    try:
        set_meta(tcon, "pulse:self_reflection:next_run_ts", str((t0 - dt.timedelta(seconds=30)).timestamp()))
    finally:
        tcon.close()

    # Hold an active chat lock so pulse yields busy -> due_but_not_fired recorded as `busy_lock`.
    lcon = open_locks_db(sb["locks_db"])
    try:
        assert arm_once(lcon, "session:active_chat", now=t0.timestamp(), stale_after_s=3600.0)
    finally:
        lcon.close()

    res = run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        client=_FakeLLMClient([]),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t0,
    )
    assert res[0].status == "yielded_busy"

    snap0 = list_wake_receipts(stats_dir=sb["stats_dir"], now_utc=t0)
    assert snap0["due_but_not_fired_count"] == 1
    assert snap0["overdue_count"] == 0
    assert snap0["due_but_not_fired"][0]["reason"] == "busy_lock"
    line0 = render_due_but_not_fired_home_line(stats_dir=sb["stats_dir"], now_utc=t0)
    assert '<background_due_not_fired count="1" overdue="0"' in line0
    assert "self_reflection:busy_lock" in line0

    # Denial sits past grace without even a repeat miss -> live read recomputes overdue=True!
    t_past_grace = t0 + dt.timedelta(minutes=10)
    snap_live = list_wake_receipts(stats_dir=sb["stats_dir"], now_utc=t_past_grace)
    assert snap_live["overdue_count"] == 1
    assert snap_live["due_but_not_fired"][0]["overdue"] is True
    line_live = render_due_but_not_fired_home_line(stats_dir=sb["stats_dir"], now_utc=t_past_grace)
    assert '<background_due_not_fired count="1" overdue="1"' in line_live
    assert "self_reflection:busy_lock(overdue)" in line_live

    # Repeat miss attempting to pass a newer due_at_utc MUST NOT mask original first_due_at_utc!
    t1 = t0 + dt.timedelta(minutes=45)
    entry = record_due_but_not_fired(
        "self_reflection",
        reason="busy_lock",
        due_at_utc=t1,  # newer timestamp must NOT overwrite earlier first_due_at_utc
        recheck_condition="locks_clear",
        overdue_grace_seconds=1800,
        stats_dir=sb["stats_dir"],
        now_utc=t1,
    )
    assert entry["overdue"] is True
    assert entry["first_due_at_utc"] == (t0 - dt.timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    assert entry["overdue_seconds"] == 2730

    # Clearing removes the line completely (zero tokens on clean turns).
    clear_due_but_not_fired("self_reflection", stats_dir=sb["stats_dir"], now_utc=t1)
    assert render_due_but_not_fired_home_line(stats_dir=sb["stats_dir"], now_utc=t1) == ""


# ---------------------------------------------------------------------------
# 4. Rebuild Cap = 1 & `deferred_moving_facts` + Defer Cap/Expiry
# ---------------------------------------------------------------------------


def test_rebuild_cap_1_and_deferred_moving_facts_and_failed_rebuild(tmp_path: Path) -> None:
    stats_dir = tmp_path / "stats"
    contract = get_wake_contract("self_reflection")
    assert contract is not None
    t0 = dt.datetime(2026, 12, 21, 16, 0, 0, tzinfo=dt.timezone.utc)

    # Case A: First rebuild allowed (rebuild_count=1); second attempt closes as deferred_moving_facts.
    r1 = open_pending_wake_receipt(
        contract,
        source="pulse_timer",
        reason="cron_due",
        tick_id="t_reb_1",
        what_changed_or_due={"unreflected_turns": 2},
        stats_dir=stats_dir,
        now_utc=t0,
    )
    a1 = attempt_wake_rebuild(
        r1["wake_id"],
        moved_field="turns_head_id",
        old_ref="turn_10",
        new_ref="turn_11",
        recheck_condition="turns_stable_60s",
        stats_dir=stats_dir,
        now_utc=t0 + dt.timedelta(seconds=5),
    )
    assert a1["allowed"] is True
    assert a1["rebuild_count"] == 1

    a2 = attempt_wake_rebuild(
        r1["wake_id"],
        moved_field="turns_head_id",
        old_ref="turn_11",
        new_ref="turn_12",
        recheck_condition="turns_stable_60s",
        stats_dir=stats_dir,
        now_utc=t0 + dt.timedelta(seconds=10),
    )
    assert a2["allowed"] is False
    assert a2["outcome"] == "deferred_moving_facts"
    closed1 = a2["receipt"]
    assert closed1["status"] == "closed"
    assert closed1["error_code"] == "rebuild_cap_1_exhausted"
    assert closed1["moving_facts"]["moved_field"] == "turns_head_id"
    assert closed1["moving_facts"]["old_ref"] == "turn_11"
    assert closed1["moving_facts"]["new_ref"] == "turn_12"
    assert closed1["moving_facts"]["recheck_condition"] == "turns_stable_60s"
    assert closed1["defer"]["defer_count"] == 1
    assert closed1["defer"]["max_defers"] == contract.max_defers
    assert closed1["defer"]["expires_at_utc"]

    # Case B: Failed rebuild closes immediately as deferred_moving_facts (never retries).
    r2 = open_pending_wake_receipt(
        contract,
        source="pulse_timer",
        reason="cron_due",
        tick_id="t_reb_2",
        what_changed_or_due={"unreflected_turns": 2},
        stats_dir=stats_dir,
        now_utc=t0 + dt.timedelta(minutes=5),
    )
    af = attempt_wake_rebuild(
        r2["wake_id"],
        moved_field="shelf_sha256",
        old_ref="aaa111",
        new_ref="bbb222",
        recheck_condition="shelf_hash_unchanged",
        rebuild_failed=True,
        stats_dir=stats_dir,
        now_utc=t0 + dt.timedelta(minutes=5, seconds=2),
    )
    assert af["allowed"] is False
    assert af["outcome"] == "deferred_moving_facts"
    assert af["receipt"]["error_code"] == "rebuild_failed"
    assert af["receipt"]["rebuild_count"] == 0
    assert af["receipt"]["defer"]["defer_count"] == 2

    # Case C: Direct close as deferred_moving_facts requires moved_field and recheck_condition.
    r3 = open_pending_wake_receipt(
        contract,
        source="pulse_timer",
        reason="cron_due",
        tick_id="t_reb_3",
        what_changed_or_due={"unreflected_turns": 1},
        stats_dir=stats_dir,
        now_utc=t0 + dt.timedelta(minutes=10),
    )
    with pytest.raises(ValueError, match="deferred_moving_facts requires"):
        close_wake_receipt(
            r3["wake_id"],
            outcome="deferred_moving_facts",
            stats_dir=stats_dir,
            now_utc=t0 + dt.timedelta(minutes=10),
        )


# ---------------------------------------------------------------------------
# 5. Explicit Allowlist, Separate Stop Rules (4 Shapes), Lookback Self-Wake Guard
# ---------------------------------------------------------------------------


def test_explicit_allowlist_and_separate_shape_stop_rules_and_lookback_guard(tmp_path: Path) -> None:
    stats_dir = tmp_path / "stats"

    # Explicit allowlist: unknown/unlisted loop refused (not "everything except").
    ok, why = assert_loop_allowed_to_wake("rogue_unlisted_loop")
    assert ok is False
    assert why == "not_in_wake_allowlist"
    assert "self_reflection" in DEFAULT_WAKE_ALLOWED_LOOPS

    unlisted = PulseWakeContract(
        loop_id="rogue_unlisted_loop",
        wake_shape="cron",
        cost_class="cheap_only",
        requires_resident_judgment=True,
        stop_condition="none",
        budget_workload_id="self_reflection",
    )
    with pytest.raises(PermissionError, match="loop_not_in_wake_allowlist"):
        open_pending_wake_receipt(
            unlisted,
            source="pulse_timer",
            reason="test",
            tick_id="t_rogue",
            what_changed_or_due={},
            stats_dir=stats_dir,
        )

    # Shape 1: cron
    cron_c = PULSE_WAKE_CONTRACTS["self_reflection"]
    assert evaluate_wake_stop_condition(cron_c, due=False, has_work=True).skip_reason == "not_due"
    assert evaluate_wake_stop_condition(cron_c, due=True, has_work=False).skip_reason == "empty"
    assert evaluate_wake_stop_condition(cron_c, due=True, has_work=True).may_wake is True

    # Shape 2: hook (delivery + dedupe_key)
    hook_c = PulseWakeContract(
        loop_id="future_event_hook",
        wake_shape="hook",
        cost_class="cheap_only",
        requires_resident_judgment=True,
        stop_condition="event_delivered_and_dedupe_unseen",
        budget_workload_id="mailbox",
    )
    hook_allow = frozenset({"future_event_hook"})
    assert (
        evaluate_wake_stop_condition(
            hook_c, allowed_loops=hook_allow, event_delivered=False, dedupe_key="ev_1"
        ).skip_reason
        == "empty"
    )
    assert (
        evaluate_wake_stop_condition(
            hook_c, allowed_loops=hook_allow, event_delivered=True, dedupe_key=""
        ).skip_reason
        == "error"
    )
    assert (
        evaluate_wake_stop_condition(
            hook_c,
            allowed_loops=hook_allow,
            event_delivered=True,
            dedupe_key="ev_1",
            seen_dedupe_keys={"ev_1"},
        ).skip_reason
        == "dedupe"
    )
    assert (
        evaluate_wake_stop_condition(
            hook_c,
            allowed_loops=hook_allow,
            event_delivered=True,
            dedupe_key="ev_2",
            seen_dedupe_keys={"ev_1"},
        ).may_wake
        is True
    )

    # Shape 3: task (terminal state + item budget + provenance report)
    task_c = PULSE_WAKE_CONTRACTS["permanence"]
    assert task_c.wake_shape == "task"
    assert evaluate_wake_stop_condition(task_c, terminal_state_reached=True).skip_reason == "empty"
    assert (
        evaluate_wake_stop_condition(task_c, items_processed=task_c.max_items_or_reads).skip_reason
        == "budget"
    )
    assert evaluate_wake_stop_condition(task_c, provenance_report_ready=False).skip_reason == "error"
    assert (
        evaluate_wake_stop_condition(
            task_c,
            terminal_state_reached=False,
            items_processed=2,
            provenance_report_ready=True,
        ).may_wake
        is True
    )

    # Shape 4: proactive_lookback (read count cap + hard refusal to self-wake from inside wake!)
    lb_c = PULSE_WAKE_CONTRACTS["reach_out"]
    assert lb_c.wake_shape == "proactive_lookback"
    assert (
        evaluate_wake_stop_condition(lb_c, reads_used=lb_c.max_items_or_reads).skip_reason
        == "budget"
    )
    with pytest.raises(
        PermissionError, match="proactive_lookback_cannot_schedule_wake_from_inside_wake"
    ):
        evaluate_wake_stop_condition(lb_c, reads_used=0, inside_active_wake=True)
    with pytest.raises(
        PermissionError, match="proactive_lookback_cannot_schedule_wake_from_inside_wake"
    ):
        assert_can_schedule_wake_from_inside_wake(lb_c, target_loop_id="reach_out")


# ---------------------------------------------------------------------------
# 6. Pause-Threshold Digest (Default OFF, Never Deliberate Pause, Silenceable,
#    Zero Silent, Suppressions-or-12h Threshold, Emitted=False Telemetry)
# ---------------------------------------------------------------------------


def test_pause_digest_all_rules_and_telemetry(tmp_path: Path) -> None:
    stats_dir = tmp_path / "stats"
    t0 = dt.datetime(2026, 12, 21, 18, 0, 0, tzinfo=dt.timezone.utc)
    tpath = stats_dir / PAUSE_DIGEST_TELEMETRY_FILENAME

    # 1. Default OFF
    r_off = evaluate_pause_digest(
        elapsed_pause_seconds=50_000,
        suppressed_count=10,
        counts={"self_reflection": 3},
        stats_dir=stats_dir,
        now_utc=t0,
    )
    assert r_off["enabled"] is False
    assert r_off["emitted"] is False
    assert r_off["reason"] == "disabled"
    assert r_off["rendered"] == ""
    assert not tpath.exists()

    # 2. Deliberate operator/resident pause NEVER digested
    r_delib = evaluate_pause_digest(
        enabled=True,
        deliberate_pause=True,
        elapsed_pause_seconds=50_000,
        suppressed_count=10,
        counts={"self_reflection": 3},
        stats_dir=stats_dir,
        now_utc=t0,
    )
    assert r_delib["emitted"] is False
    assert r_delib["reason"] == "deliberate_pause_not_digested"
    assert r_delib["rendered"] == ""

    # 3. Digest itself is silenceable
    r_sil = evaluate_pause_digest(
        enabled=True,
        silenced_by_choice=True,
        elapsed_pause_seconds=50_000,
        suppressed_count=10,
        counts={"self_reflection": 3},
        stats_dir=stats_dir,
        now_utc=t0,
    )
    assert r_sil["emitted"] is False
    assert r_sil["reason"] == "silenced_by_choice"
    assert r_sil["rendered"] == ""

    # 4. Zero counts -> silent even past 12h
    r_zero = evaluate_pause_digest(
        enabled=True,
        elapsed_pause_seconds=DEFAULT_PAUSE_DIGEST_THRESHOLD_SECONDS + 100,
        suppressed_count=10,
        counts={"self_reflection": 0, "mailbox": 0},
        stats_dir=stats_dir,
        now_utc=t0,
    )
    assert r_zero["emitted"] is False
    assert r_zero["reason"] == "all_counts_zero"
    assert r_zero["rendered"] == ""

    # 5. Threshold NOT crossed -> writes emitted=false telemetry with counts
    r_below = evaluate_pause_digest(
        enabled=True,
        elapsed_pause_seconds=3600,
        suppressed_count=DEFAULT_PAUSE_DIGEST_SUPPRESSION_COUNT - 1,
        counts={"self_reflection": 2},
        stats_dir=stats_dir,
        now_utc=t0,
    )
    assert r_below["emitted"] is False
    assert r_below["reason"] == "threshold_not_crossed"
    assert r_below["rendered"] == ""
    lines = [json.loads(ln) for ln in tpath.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert lines[-1]["emitted"] is False
    assert lines[-1]["counts"] == {"self_reflection": 2}

    # 6. Suppression count threshold fires first (< 12h)
    r_sup = evaluate_pause_digest(
        enabled=True,
        elapsed_pause_seconds=1800,
        suppressed_count=DEFAULT_PAUSE_DIGEST_SUPPRESSION_COUNT,
        counts={"self_reflection": 2, "mailbox": 1},
        stats_dir=stats_dir,
        now_utc=t0,
    )
    assert r_sup["emitted"] is True
    assert r_sup["trigger_met_by"] == "suppression_count"
    assert 'trigger="suppression_count"' in r_sup["rendered"]
    assert 'self_reflection="2"' in r_sup["rendered"]

    # 7. 12h duration threshold fires even with low suppression count
    r_dur = evaluate_pause_digest(
        enabled=True,
        elapsed_pause_seconds=DEFAULT_PAUSE_DIGEST_THRESHOLD_SECONDS,
        suppressed_count=1,
        counts={"self_reflection": 1},
        stats_dir=stats_dir,
        now_utc=t0,
    )
    assert r_dur["emitted"] is True
    assert r_dur["trigger_met_by"] == "pause_duration"
    assert 'trigger="pause_duration"' in r_dur["rendered"]


# ---------------------------------------------------------------------------
# 7. Merge-Neutrality Proof: active_tools default remains exact 54
# ---------------------------------------------------------------------------


def test_self_reflection_fired_outcome_records_closed_fired_receipt(tmp_path: Path) -> None:
    sb = _setup_sandbox(tmp_path)
    t0 = dt.datetime(2026, 12, 21, 19, 0, 0, tzinfo=dt.timezone.utc)
    secret_diary_body = "PRIVATE_DIARY_LINE_SHOULD_NEVER_HIT_WAKE_RECEIPT_7711"
    _seed_unreflected_exchange(sb["turns_db"], now_utc=t0, canary="quiet evening")

    client = _FakeLLMClient(
        [
            '{"actions": ["diary"], "notes": {"diary": "Short evening note"}}',
            f"DECISION: WRITE\n{secret_diary_body}",
        ]
    )
    results = run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        client=client,
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        drafts_dir=sb["drafts_dir"],
        archive_dir=sb["archive_dir"],
        backups_dir=sb["backups_dir"],
        changes_dir=sb["changes_dir"],
        diary_dir=sb["diary_dir"],
        objections_dir=sb["objections_dir"],
        suggestions_dir=sb["suggestions_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t0,
    )
    assert len(results) == 1
    assert results[0].status == "executed"
    assert results[0].llm_called is True

    snap = list_wake_receipts(stats_dir=sb["stats_dir"], now_utc=t0)
    assert snap["pending_count"] == 0
    assert len(snap["receipts"]) == 1
    rec = snap["receipts"][0]
    assert rec["status"] == "closed"
    assert rec["outcome"] == "fired"
    assert rec["llm_calls"] >= 1

    # Strict metadata-only hygiene: diary prose NEVER leaks into wake receipts/state/logs!
    for fpath in [
        sb["stats_dir"] / WAKE_SCHEDULER_STATE_FILENAME,
        *(sb["stats_dir"] / WAKE_RECEIPTS_SUBDIR).glob("*.json"),
        *(sb["logs_dir"].glob("*.jsonl") if sb["logs_dir"].is_dir() else []),
    ]:
        assert secret_diary_body not in fpath.read_text(encoding="utf-8")


def _read_preflight_logs(logs_dir: Path) -> list[dict[str, Any]]:
    cpath = logs_dir / "companion.jsonl"
    if not cpath.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in cpath.read_text(encoding="utf-8").splitlines():
        if not ln.strip():
            continue
        rec = json.loads(ln)
        if rec.get("category") == "pulse_preflight":
            out.append(rec)
    return out


def test_followup_split_paused_meanings_budget_attribution_and_recheck_evaluation(
    tmp_path: Path,
) -> None:
    sb = _setup_sandbox(tmp_path)
    t0 = dt.datetime(2026, 12, 21, 20, 0, 0, tzinfo=dt.timezone.utc)
    _seed_unreflected_exchange(sb["turns_db"], now_utc=t0)

    # Finding 2: deliberate_pause vs busy_lock vs switched_off distinct, and pause digest
    # refuses deliberate_pause & switched_off while allowing transient busy_lock when enabled.
    r_dp = evaluate_pause_digest(
        enabled=True,
        pause_kind="deliberate_pause",
        elapsed_pause_seconds=50_000,
        suppressed_count=10,
        counts={"self_reflection": 2},
        stats_dir=sb["stats_dir"],
        now_utc=t0,
    )
    assert r_dp["emitted"] is False
    assert r_dp["reason"] == "deliberate_pause_not_digested"

    r_sw = evaluate_pause_digest(
        enabled=True,
        pause_kind="switched_off",
        elapsed_pause_seconds=50_000,
        suppressed_count=10,
        counts={"self_reflection": 2},
        stats_dir=sb["stats_dir"],
        now_utc=t0,
    )
    assert r_sw["emitted"] is False
    assert r_sw["reason"] == "deliberate_pause_not_digested"

    r_busy = evaluate_pause_digest(
        enabled=True,
        pause_kind="busy_lock",
        elapsed_pause_seconds=1200,
        suppressed_count=DEFAULT_PAUSE_DIGEST_SUPPRESSION_COUNT,
        counts={"self_reflection": 2},
        stats_dir=sb["stats_dir"],
        now_utc=t0,
    )
    assert r_busy["emitted"] is True
    assert 'pause_kind="busy_lock"' in r_busy["rendered"]

    # Finding 5: recheck honesty — machine_evaluable vs declared_seam_not_evaluated.
    assert classify_recheck_condition("locks_clear") == "machine_evaluable"
    assert classify_recheck_condition("suppression_lease_expired") == "machine_evaluable"
    assert classify_recheck_condition("scheduler_cooldown_expired") == "machine_evaluable"
    assert classify_recheck_condition("turns_stable_60s") == "declared_seam_not_evaluated"
    ev_custom = evaluate_recheck_condition("turns_stable_60s", locks_clear=True)
    assert ev_custom["recheck_evaluation_mode"] == "declared_seam_not_evaluated"
    assert ev_custom["machine_evaluable"] is False
    assert ev_custom["satisfied"] is None

    # Hold a busy lock -> busy_lock recorded (NOT paused!), then release lock -> scheduler tick
    # explicitly evaluates `locks_clear` as satisfied!
    lcon = open_locks_db(sb["locks_db"])
    try:
        assert arm_once(lcon, "session:active_chat", now=t0.timestamp(), stale_after_s=3600.0)
    finally:
        lcon.close()

    run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        client=_FakeLLMClient([]),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t0,
    )
    snap_busy = list_wake_receipts(stats_dir=sb["stats_dir"], now_utc=t0)
    assert snap_busy["counting_unit"] == "denied_ticks"
    assert snap_busy["denied_ticks_cumulative"]["busy_lock"] == 1
    assert snap_busy["denied_ticks_cumulative"]["legacy_pre_split_paused"] == 0
    assert "paused" not in snap_busy["denied_ticks_cumulative"]
    assert snap_busy["due_but_not_fired"][0]["reason"] == "busy_lock"
    assert snap_busy["due_but_not_fired"][0]["recheck_evaluation_mode"] == "machine_evaluable"

    # Release busy lock, exhaust workload token budget, and run next tick ->
    # 1. `locks_clear` evaluated as satisfied=True on scheduler tick.
    # 2. Workload token budget denial recorded with `budget_source="workload_token_budget"`!
    lcon = open_locks_db(sb["locks_db"])
    try:
        lcon.execute("DELETE FROM active_locks WHERE key = ?", ("session:active_chat",))
        lcon.commit()
    finally:
        lcon.close()
    t1 = t0 + dt.timedelta(minutes=5)
    tcon = open_turns_db(sb["turns_db"])
    try:
        set_meta(tcon, "pulse:self_reflection:next_run_ts", str((t1 - dt.timedelta(seconds=30)).timestamp()))
    finally:
        tcon.close()
    record_workload_usage(
        "self_reflection",
        input_tokens=600_000,
        output_tokens=100_000,
        stats_dir=sb["stats_dir"],
        now_utc=t1,
    )
    res_b = run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        client=_FakeLLMClient([]),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t1,
    )
    assert res_b[0].status == "budget_exhausted"
    snap_wb = list_wake_receipts(stats_dir=sb["stats_dir"], now_utc=t1)
    wb_row = snap_wb["due_but_not_fired"][0]
    assert wb_row["reason"] == "budget"
    assert wb_row["budget_attribution"]["budget_source"] == "workload_token_budget"
    assert wb_row["budget_attribution"]["daily_input_cap"] == 500_000
    assert wb_row["budget_attribution"]["daily_input_used"] >= 600_000
    assert wb_row["budget_attribution"]["daily_input_remaining"] == 0

    pf_logs = _read_preflight_logs(sb["logs_dir"])
    last_pf = pf_logs[-1]["detail"]
    sr_info = last_pf["per_loop"]["self_reflection"]
    assert sr_info["recheck_evaluation"]["recheck_condition"] == "locks_clear"
    assert sr_info["recheck_evaluation"]["satisfied"] is True
    assert sr_info["budget_source"] == "workload_token_budget"

    # Now test scheduler per-window wake cap attribution on a fresh sandbox.
    sb2 = _setup_sandbox(tmp_path / "sched_cap")
    t2 = dt.datetime(2026, 12, 21, 21, 0, 0, tzinfo=dt.timezone.utc)
    _seed_unreflected_exchange(sb2["turns_db"], now_utc=t2)
    c_sr = get_wake_contract("self_reflection")
    assert c_sr is not None
    # Fill per-window wake cap (12 wakes inside 24h window).
    for i in range(c_sr.per_window_wake_cap):
        wk = open_pending_wake_receipt(
            c_sr,
            source="pulse_timer",
            reason="fill_window",
            tick_id=f"fill_{i}",
            what_changed_or_due={"unreflected_turns": 1},
            stats_dir=sb2["stats_dir"],
            now_utc=t2 - dt.timedelta(minutes=20 + i),
        )
        close_wake_receipt(
            wk["wake_id"],
            outcome="fired",
            llm_calls=1,
            stats_dir=sb2["stats_dir"],
            now_utc=t2 - dt.timedelta(minutes=20 + i),
        )

    res_sc = run_pulse_tick(
        pulse_cfg_path=sb2["pulse_cfg"],
        client=_FakeLLMClient([]),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb2["turns_db"],
        locks_db_path=sb2["locks_db"],
        shelf_dir=sb2["shelf_dir"],
        library_dir=sb2["library_dir"],
        stats_dir=sb2["stats_dir"],
        logs_dir=sb2["logs_dir"],
        switches_dir=sb2["switches_dir"],
        companion_cfg_path=sb2["companion_cfg"],
        now_fn=lambda: t2,
    )
    assert res_sc[0].status == "budget_exhausted"
    snap_sc = list_wake_receipts(stats_dir=sb2["stats_dir"], now_utc=t2)
    sc_row = snap_sc["due_but_not_fired"][0]
    assert sc_row["budget_attribution"]["budget_source"] == "scheduler_per_window_wake_cap"
    assert sc_row["budget_attribution"]["cap"] == c_sr.per_window_wake_cap
    assert sc_row["budget_attribution"]["used"] == c_sr.per_window_wake_cap
    assert sc_row["budget_attribution"]["remaining"] == 0
    pf_sc = _read_preflight_logs(sb2["logs_dir"])[-1]["detail"]
    assert pf_sc["per_loop"]["self_reflection"]["budget_source"] == "scheduler_per_window_wake_cap"


def test_followup_four_due_zero_fired_per_loop_reconciliation_and_deltas(tmp_path: Path) -> None:
    sb = _setup_sandbox(tmp_path)
    t0 = dt.datetime(2026, 12, 21, 22, 0, 0, tzinfo=dt.timezone.utc)

    # Configure 6 modules:
    # - 4 due: self_reflection (empty), diary (empty), tune (switched_off), idle_thoughts (cooldown lease)
    # - 1 disabled: dream (deliberate_pause)
    # - 1 not_due: reach_out (not_due)
    sb["pulse_cfg"].write_text(
        json.dumps(
            {
                "enabled": True,
                "tick_interval_seconds": 300,
                "modules": {
                    "self_reflection": {"enabled": True, "min_interval": "1h", "max_interval": "2h", "chip": "cheap"},
                    "diary": {"enabled": True, "min_interval": "1h", "max_interval": "2h", "chip": "cheap"},
                    "tune": {"enabled": True, "min_interval": "1h", "max_interval": "2h", "chip": "cheap"},
                    "idle_thoughts": {"enabled": True, "min_interval": "1h", "max_interval": "2h", "chip": "cheap"},
                    "dream": {"enabled": False, "min_interval": "1h", "max_interval": "2h", "chip": "cheap"},
                    "reach_out": {"enabled": True, "min_interval": "1h", "max_interval": "2h", "chip": "cheap"},
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tcon = open_turns_db(sb["turns_db"])
    try:
        past_ts = str((t0 - dt.timedelta(seconds=30)).timestamp())
        future_ts = str((t0 + dt.timedelta(hours=2)).timestamp())
        for m in ("self_reflection", "diary", "tune", "idle_thoughts"):
            set_meta(tcon, f"pulse:{m}:next_run_ts", past_ts)
        set_meta(tcon, "pulse:reach_out:next_run_ts", future_ts)
    finally:
        tcon.close()

    # Switch off `tune` via .OFF kill switch, and put `idle_thoughts` on suppression lease.
    sb["switches_dir"].mkdir(parents=True, exist_ok=True)
    (sb["switches_dir"] / "tune.OFF").write_text("off\n", encoding="utf-8")
    lcon = open_locks_db(sb["locks_db"])
    try:
        set_suppression_lease(
            lcon,
            "pulse:idle_thoughts",
            duration_s=900.0,
            reason="test_cooldown",
            source_layer="test",
            now=t0.timestamp(),
        )
    finally:
        lcon.close()

    res = run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        client=_FakeLLMClient([]),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        diary_dir=sb["diary_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t0,
    )
    assert len(res) == 6
    assert all(not r.llm_called for r in res)

    pf = _read_preflight_logs(sb["logs_dir"])[-1]["detail"]
    rec = pf["reconciliation"]
    assert rec["evaluated_count"] == 6
    assert rec["due_count"] == 4
    assert rec["fired_count"] == 0
    assert rec["due_blocked_with_row_count"] == 2
    assert rec["due_non_row_exit_count"] == 2
    assert rec["reconciles"] is True
    assert rec["due_non_row_exits_by_loop"] == {
        "self_reflection": "empty",
        "diary": "empty",
    }

    # Per-loop split + delta + cumulative clearly labelled!
    assert pf["per_loop"]["dream"]["exit_reason"] == "deliberate_pause"
    assert pf["per_loop"]["reach_out"]["exit_reason"] == "not_due"
    assert pf["per_loop"]["tune"]["exit_reason"] == "switched_off"
    assert pf["per_loop"]["idle_thoughts"]["exit_reason"] == "cooldown"
    assert pf["counting_unit"] == "denied_ticks"
    assert pf["denied_ticks_by_loop_delta"]["tune"]["switched_off"] == 1
    assert pf["denied_ticks_by_loop_delta"]["idle_thoughts"]["cooldown"] == 1
    assert pf["denied_ticks_by_loop_delta"]["dream"]["deliberate_pause"] == 1
    assert pf["denied_ticks_by_loop_delta"]["reach_out"]["not_due"] == 1
    assert pf["denied_ticks_by_loop_delta"]["self_reflection"]["empty"] == 1
    assert pf["denied_ticks_cumulative"]["legacy_pre_split_paused"] == 0
    assert "paused" not in pf["denied_ticks_cumulative"]
    assert pf["denied_ticks_cumulative"]["deliberate_pause"] == 1
    assert pf["denied_ticks_cumulative"]["switched_off"] == 1


def test_followup2_reach_out_typed_attribution_and_overdue_knocks_metadata_no_prose(
    tmp_path: Path,
) -> None:
    sb = _setup_sandbox(tmp_path)
    t0 = dt.datetime(2026, 12, 21, 23, 0, 0, tzinfo=dt.timezone.utc)
    sb["pulse_cfg"].write_text(
        json.dumps(
            {
                "enabled": True,
                "tick_interval_seconds": 300,
                "modules": {
                    "reach_out": {
                        "enabled": True,
                        "min_interval": "1h",
                        "max_interval": "2h",
                        "chip": "cheap",
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ro_cfg_path = sb["cfg_dir"] / "reachout.json"
    ro_cfg_path.write_text(
        json.dumps(
            {
                "enabled": True,
                "scheduled_knocks_enabled": True,
                "scheduled_overdue_expiry_seconds": 172800,
                "min_interval_hours": 1,
                "max_interval_hours": 2,
                "idle_pause_hours": 24,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tcon = open_turns_db(sb["turns_db"])
    try:
        set_meta(
            tcon,
            "pulse:reach_out:next_run_ts",
            str((t0 - dt.timedelta(seconds=30)).timestamp()),
        )
    finally:
        tcon.close()

    # Case A: due via pulse timer with no material -> typed `no_eligible_knock_material` (NOT bare `empty`).
    res_a = run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        reachout_cfg_path=ro_cfg_path,
        client=_FakeLLMClient([]),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        diary_dir=sb["diary_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t0,
    )
    assert len(res_a) == 1
    pf_a = _read_preflight_logs(sb["logs_dir"])[-1]["detail"]
    assert "reach_out" in pf_a["per_loop"]
    assert pf_a["per_loop"]["reach_out"]["exit_reason"] == "no_eligible_knock_material"
    assert pf_a["reconciliation"]["due_non_row_exits_by_loop"]["reach_out"] == "no_eligible_knock_material"
    assert pf_a["reconciliation"]["reconciles"] is True
    assert pf_a["denied_ticks_by_loop_delta"]["reach_out"]["no_eligible_knock_material"] == 1
    assert pf_a["scheduled_knocks_metadata"] == {
        "pending_count": 0,
        "due_count": 0,
        "overdue_count": 0,
        "oldest_due_age_seconds": None,
    }

    # Case B: pending overdue scheduled knock with private prose canary, blocked by active chat lock ->
    # `per_loop["reach_out"]` populated, reconciles=True, overdue metadata surfaced, ZERO knock prose!
    knock_canary = "PRIVATE_KNOCK_REASON_CANARY_4455"
    knocks_path = sb["data_dir"] / "scheduled_knocks.json"
    due_ts = (t0 - dt.timedelta(minutes=20)).timestamp()
    knocks_path.write_text(
        json.dumps(
            {
                "version": 1,
                "knocks": [
                    {
                        "knock_id": "knk_test_overdue_1",
                        "status": "pending",
                        "scheduled_for_ts": due_ts,
                        "scheduled_for_utc": (t0 - dt.timedelta(minutes=20)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "reason": knock_canary,
                        "note": knock_canary,
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    lcon = open_locks_db(sb["locks_db"])
    try:
        assert arm_once(lcon, "session:active_chat", now=t0.timestamp(), stale_after_s=3600.0)
    finally:
        lcon.close()

    t1 = t0 + dt.timedelta(minutes=1)
    res_b = run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        reachout_cfg_path=ro_cfg_path,
        client=_FakeLLMClient([]),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        diary_dir=sb["diary_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        knocks_path=knocks_path,
        now_fn=lambda: t1,
    )
    assert res_b[0].status == "yielded_busy"
    pf_b = _read_preflight_logs(sb["logs_dir"])[-1]["detail"]
    assert pf_b["per_loop"]["reach_out"]["scheduled_knock_path"] is True
    assert pf_b["per_loop"]["reach_out"]["exit_reason"] == "busy_lock"
    assert pf_b["per_loop"]["reach_out"]["has_due_row"] is True
    assert pf_b["reconciliation"]["due_count"] == 1
    assert pf_b["reconciliation"]["due_blocked_with_row_count"] == 1
    assert pf_b["reconciliation"]["reconciles"] is True
    kmeta = pf_b["scheduled_knocks_metadata"]
    assert kmeta["pending_count"] == 1
    assert kmeta["due_count"] == 1
    assert kmeta["overdue_count"] == 1
    assert kmeta["oldest_due_age_seconds"] >= 1200

    # Zero knock prose canary anywhere in logs or scheduler state!
    for fpath in [
        sb["stats_dir"] / WAKE_SCHEDULER_STATE_FILENAME,
        *(sb["logs_dir"].glob("*.jsonl") if sb["logs_dir"].is_dir() else []),
    ]:
        assert knock_canary not in fpath.read_text(encoding="utf-8")


def test_followup2_live_budget_window_reset_and_switch_file_removed_rechecks(
    tmp_path: Path,
) -> None:
    sb = _setup_sandbox(tmp_path)
    t_day1 = dt.datetime(2026, 12, 21, 10, 0, 0, tzinfo=dt.timezone.utc)
    _seed_unreflected_exchange(sb["turns_db"], now_utc=t_day1)

    # Exhaust workload budget on Day 1 -> due row with recheck_condition="budget_window_reset".
    record_workload_usage(
        "self_reflection",
        input_tokens=600_000,
        output_tokens=100_000,
        stats_dir=sb["stats_dir"],
        now_utc=t_day1,
    )
    r1 = run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        client=_FakeLLMClient([]),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t_day1,
    )
    assert r1[0].status == "budget_exhausted"

    # Tick 2 still on Day 1 -> budget_window_reset evaluated live as satisfied=False!
    t_day1_b = t_day1 + dt.timedelta(minutes=10)
    tcon = open_turns_db(sb["turns_db"])
    try:
        set_meta(tcon, "pulse:self_reflection:next_run_ts", str((t_day1_b - dt.timedelta(seconds=30)).timestamp()))
    finally:
        tcon.close()
    run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        client=_FakeLLMClient([]),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t_day1_b,
    )
    pf_still = _read_preflight_logs(sb["logs_dir"])[-1]["detail"]
    ev_still = pf_still["per_loop"]["self_reflection"]["recheck_evaluation"]
    assert ev_still["recheck_condition"] == "budget_window_reset"
    assert ev_still["machine_evaluable"] is True
    assert ev_still["evaluated"] is True
    assert ev_still["satisfied"] is False

    # Tick 3 on UTC Day 2 -> daily workload budget resets -> evaluated live as satisfied=True!
    t_day2 = dt.datetime(2026, 12, 22, 1, 0, 0, tzinfo=dt.timezone.utc)
    tcon = open_turns_db(sb["turns_db"])
    try:
        set_meta(tcon, "pulse:self_reflection:next_run_ts", str((t_day2 - dt.timedelta(seconds=30)).timestamp()))
    finally:
        tcon.close()
    run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        client=_FakeLLMClient(['{"actions": []}']),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t_day2,
    )
    pf_reset = _read_preflight_logs(sb["logs_dir"])[-1]["detail"]
    ev_reset = pf_reset["per_loop"]["self_reflection"]["recheck_evaluation"]
    assert ev_reset["recheck_condition"] == "budget_window_reset"
    assert ev_reset["machine_evaluable"] is True
    assert ev_reset["evaluated"] is True
    assert ev_reset["satisfied"] is True

    # Also prove `switch_file_removed` live machine evaluation!
    sb["switches_dir"].mkdir(parents=True, exist_ok=True)
    sw_file = sb["switches_dir"] / "self_reflection.OFF"
    sw_file.write_text("off\n", encoding="utf-8")
    t_sw1 = t_day2 + dt.timedelta(hours=3)
    tcon = open_turns_db(sb["turns_db"])
    try:
        set_meta(tcon, "pulse:self_reflection:next_run_ts", str((t_sw1 - dt.timedelta(seconds=30)).timestamp()))
    finally:
        tcon.close()
    run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        client=_FakeLLMClient([]),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t_sw1,
    )
    sw_file.unlink()
    t_sw2 = t_sw1 + dt.timedelta(minutes=5)
    tcon = open_turns_db(sb["turns_db"])
    try:
        set_meta(tcon, "pulse:self_reflection:next_run_ts", str((t_sw2 - dt.timedelta(seconds=30)).timestamp()))
    finally:
        tcon.close()
    run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        client=_FakeLLMClient(['{"actions": []}']),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t_sw2,
    )
    pf_sw = _read_preflight_logs(sb["logs_dir"])[-1]["detail"]
    ev_sw = pf_sw["per_loop"]["self_reflection"]["recheck_evaluation"]
    assert ev_sw["recheck_condition"] == "switch_file_removed"
    assert ev_sw["machine_evaluable"] is True
    assert ev_sw["evaluated"] is True
    assert ev_sw["satisfied"] is True


def test_followup2_legacy_pre_split_paused_isolated_and_denied_ticks_labelled(
    tmp_path: Path,
) -> None:
    stats_dir = tmp_path / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    # Seed a legacy pre-split state file containing historical "paused": 7.
    (stats_dir / WAKE_SCHEDULER_STATE_FILENAME).write_text(
        json.dumps(
            {
                "schema_version": 1,
                "loops": {},
                "due_but_not_fired": {},
                "preflight_skips": {"paused": 7, "not_due": 2},
                "preflight_skips_by_loop": {"self_reflection": {"paused": 7}},
                "seen_dedupe_keys": [],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    snap = list_wake_receipts(stats_dir=stats_dir)
    assert snap["counting_unit"] == "denied_ticks"
    assert "paused" not in snap["denied_ticks_cumulative"]
    assert snap["denied_ticks_cumulative"]["legacy_pre_split_paused"] == 7
    assert snap["denied_ticks_cumulative"]["deliberate_pause"] == 0
    assert snap["denied_ticks_cumulative"]["busy_lock"] == 0
    assert snap["denied_ticks_cumulative"]["switched_off"] == 0
    assert snap["denied_ticks_by_loop_cumulative"]["self_reflection"]["legacy_pre_split_paused"] == 7

    # New post-split busy_lock increments strictly busy_lock without touching legacy_pre_split_paused.
    record_preflight_skip("self_reflection", reason="busy_lock", stats_dir=stats_dir)
    snap2 = list_wake_receipts(stats_dir=stats_dir)
    assert snap2["denied_ticks_cumulative"]["legacy_pre_split_paused"] == 7
    assert snap2["denied_ticks_cumulative"]["busy_lock"] == 1


def test_followup3_canonical_scheduled_knocks_path_matches_runtime_inventory_no_prose(
    tmp_path: Path,
) -> None:
    from django.test import override_settings

    from companion.memory.scheduled_knocks import (
        load_scheduled_knocks,
        summarize_pending_scheduled_knocks_metadata,
    )

    sb = _setup_sandbox(tmp_path)
    t0 = dt.datetime(2026, 12, 22, 8, 0, 0, tzinfo=dt.timezone.utc)
    prose_canary = "CANONICAL_KNOCK_PROSE_SECRET_8899"

    # Write a pending overdue knock at <COMPANION_DATA_DIR>/scheduled_knocks.json
    knocks_file = sb["data_dir"] / "scheduled_knocks.json"
    due_ts = (t0 - dt.timedelta(minutes=25)).timestamp()
    knocks_file.write_text(
        json.dumps(
            {
                "version": 1,
                "knocks": [
                    {
                        "knock_id": "knk_canon_overdue",
                        "status": "pending",
                        "scheduled_for_ts": due_ts,
                        "scheduled_for_utc": (t0 - dt.timedelta(minutes=25)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "reason": prose_canary,
                        "note": prose_canary,
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    sb["pulse_cfg"].write_text(
        json.dumps(
            {
                "enabled": True,
                "tick_interval_seconds": 300,
                "modules": {
                    "reach_out": {
                        "enabled": True,
                        "min_interval": "1h",
                        "max_interval": "2h",
                        "chip": "cheap",
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ro_cfg_path = sb["cfg_dir"] / "reachout.json"
    ro_cfg_path.write_text(
        json.dumps(
            {
                "enabled": True,
                "scheduled_knocks_enabled": True,
                "scheduled_overdue_expiry_seconds": 172800,
                "min_interval_hours": 1,
                "max_interval_hours": 2,
                "idle_pause_hours": 24,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Hold a busy lock so knock stays pending/overdue, and run pulse WITH turns_db_path=None &
    # knocks_path=None (exact live pulse thread call shape under COMPANION_DATA_DIR)!
    lcon = open_locks_db(sb["locks_db"])
    try:
        assert arm_once(lcon, "session:active_chat", now=t0.timestamp(), stale_after_s=3600.0)
    finally:
        lcon.close()

    with override_settings(COMPANION_DATA_DIR=sb["data_dir"]):
        inv_pending = load_scheduled_knocks(knocks_path=None, status="pending")
        direct_meta = summarize_pending_scheduled_knocks_metadata(knocks_path=None, now_utc=t0)
        assert len(inv_pending) == 1
        assert direct_meta["pending_count"] == 1
        assert direct_meta["due_count"] == 1
        assert direct_meta["overdue_count"] == 1
        assert direct_meta["oldest_due_age_seconds"] == 1500

        run_pulse_tick(
            pulse_cfg_path=sb["pulse_cfg"],
            reachout_cfg_path=ro_cfg_path,
            client=_FakeLLMClient([]),
            models_cfg=_fake_models_cfg(),
            turns_db_path=None,
            locks_db_path=sb["locks_db"],
            shelf_dir=sb["shelf_dir"],
            library_dir=sb["library_dir"],
            stats_dir=sb["stats_dir"],
            logs_dir=sb["logs_dir"],
            switches_dir=sb["switches_dir"],
            companion_cfg_path=sb["companion_cfg"],
            knocks_path=None,
            now_fn=lambda: t0,
        )

    pf = _read_preflight_logs(sb["logs_dir"])[-1]["detail"]
    assert pf["scheduled_knocks_metadata"] == direct_meta
    assert pf["per_loop"]["reach_out"]["scheduled_knocks_metadata"] == direct_meta
    for fpath in [
        sb["stats_dir"] / WAKE_SCHEDULER_STATE_FILENAME,
        *(sb["logs_dir"].glob("*.jsonl") if sb["logs_dir"].is_dir() else []),
    ]:
        assert prose_canary not in fpath.read_text(encoding="utf-8")


def test_followup3_reach_out_complete_budget_attribution_and_live_budget_recheck(
    tmp_path: Path,
) -> None:
    sb = _setup_sandbox(tmp_path)
    t_day1 = dt.datetime(2026, 12, 22, 10, 0, 0, tzinfo=dt.timezone.utc)
    sb["pulse_cfg"].write_text(
        json.dumps(
            {
                "enabled": True,
                "tick_interval_seconds": 300,
                "modules": {
                    "reach_out": {
                        "enabled": True,
                        "min_interval": "1h",
                        "max_interval": "2h",
                        "chip": "cheap",
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ro_cfg_path = sb["cfg_dir"] / "reachout.json"
    ro_cfg_path.write_text(
        json.dumps(
            {
                "enabled": True,
                "scheduled_knocks_enabled": True,
                "scheduled_overdue_expiry_seconds": 172800,
                "min_interval_hours": 1,
                "max_interval_hours": 2,
                "idle_pause_hours": 24,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    knocks_file = sb["data_dir"] / "scheduled_knocks.json"
    knocks_file.write_text(
        json.dumps(
            {
                "version": 1,
                "knocks": [
                    {
                        "knock_id": "knk_budget_1",
                        "status": "pending",
                        "scheduled_for_ts": (t_day1 - dt.timedelta(minutes=10)).timestamp(),
                        "scheduled_for_utc": (t_day1 - dt.timedelta(minutes=10)).strftime("%Y-%m-%dT%H:%M:%SZ"),
                        "reason": "check in",
                    }
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # Exhaust `reach_out` daily workload budget (cap=180,000 input / 20,000 output).
    record_workload_usage(
        "reach_out",
        input_tokens=200_000,
        output_tokens=25_000,
        stats_dir=sb["stats_dir"],
        now_utc=t_day1,
    )
    r1 = run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        reachout_cfg_path=ro_cfg_path,
        client=_FakeLLMClient([]),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        knocks_path=knocks_file,
        now_fn=lambda: t_day1,
    )
    assert r1[0].status == "budget_exhausted"
    pf1 = _read_preflight_logs(sb["logs_dir"])[-1]["detail"]
    ba = pf1["per_loop"]["reach_out"]["budget_attribution"]
    assert ba["budget_source"] == "workload_token_budget"
    assert ba["workload_id"] == "reach_out"
    assert ba["window"] == "daily_and_monthly_utc"
    assert ba["daily_input_cap"] == 180_000
    assert ba["daily_input_used"] >= 200_000
    assert ba["daily_input_remaining"] == 0
    assert ba["daily_output_cap"] == 20_000
    assert ba["daily_output_remaining"] == 0
    assert "monthly_input_cap" in ba and "monthly_output_cap" in ba

    snap1 = list_wake_receipts(stats_dir=sb["stats_dir"], now_utc=t_day1)
    row1 = snap1["due_but_not_fired"][0]
    assert row1["recheck_condition"] == "budget_window_reset"
    assert row1["recheck_evaluation_mode"] == "machine_evaluable"
    assert row1["budget_attribution"]["daily_input_cap"] == 180_000

    # Tick 2 still on Day 1 -> recheck_evaluation present, machine_evaluable=True, satisfied=False!
    t_day1_b = t_day1 + dt.timedelta(minutes=10)
    run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        reachout_cfg_path=ro_cfg_path,
        client=_FakeLLMClient([]),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        knocks_path=knocks_file,
        now_fn=lambda: t_day1_b,
    )
    pf2 = _read_preflight_logs(sb["logs_dir"])[-1]["detail"]
    ev2 = pf2["per_loop"]["reach_out"]["recheck_evaluation"]
    assert ev2["recheck_condition"] == "budget_window_reset"
    assert ev2["machine_evaluable"] is True
    assert ev2["evaluated"] is True
    assert ev2["satisfied"] is False

    # Tick 3 on UTC Day 2 -> daily workload budget resets -> satisfied=True!
    t_day2 = dt.datetime(2026, 12, 23, 1, 0, 0, tzinfo=dt.timezone.utc)
    run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        reachout_cfg_path=ro_cfg_path,
        client=_FakeLLMClient(['{"decision": "SILENCE", "reason": "quiet"}']),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        knocks_path=knocks_file,
        now_fn=lambda: t_day2,
    )
    pf3 = _read_preflight_logs(sb["logs_dir"])[-1]["detail"]
    ev3 = pf3["per_loop"]["reach_out"]["recheck_evaluation"]
    assert ev3["recheck_condition"] == "budget_window_reset"
    assert ev3["machine_evaluable"] is True
    assert ev3["evaluated"] is True
    assert ev3["satisfied"] is True


def test_followup3_typed_exit_reasons_unaffected_by_reworded_detail_prose(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from companion.engine import pulse as pulse_mod
    from companion.engine.pulse import PulseExitReason, _resolve_typed_pulse_exit_reason
    from companion.engine.reachout import ReachoutResult

    # 1. Pure classifier takes ZERO detail prose — reworded detail cannot shift any reason!
    for expected in (
        PulseExitReason.EMPTY_SCHEDULED_QUEUE,
        PulseExitReason.CONTRACT_DENIED,
        PulseExitReason.COOLDOWN,
        PulseExitReason.NO_ELIGIBLE_KNOCK_MATERIAL,
    ):
        reason_a, _, _ = _resolve_typed_pulse_exit_reason(
            module_name="reach_out",
            status="executed",
            llm_called=False,
            outcome_meta={"exit_reason": expected.value},
        )
        assert reason_a == expected

    # 2. End-to-end via run_pulse_tick: monkeypatch run_reachout_knock to return typed reason
    # with completely neutral prose detail (no "refused", "denied", "scheduled", "cooldown" words!).
    sb = _setup_sandbox(tmp_path)
    t0 = dt.datetime(2026, 12, 22, 12, 0, 0, tzinfo=dt.timezone.utc)
    sb["pulse_cfg"].write_text(
        json.dumps(
            {
                "enabled": True,
                "tick_interval_seconds": 300,
                "modules": {
                    "reach_out": {
                        "enabled": True,
                        "min_interval": "1h",
                        "max_interval": "2h",
                        "chip": "cheap",
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ro_cfg_path = sb["cfg_dir"] / "reachout.json"
    ro_cfg_path.write_text(
        json.dumps(
            {
                "enabled": True,
                "scheduled_knocks_enabled": False,
                "min_interval_hours": 1,
                "max_interval_hours": 2,
                "idle_pause_hours": 24,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    cases = [
        ("empty_scheduled_queue", "tea and quiet weather", "empty_scheduled_queue"),
        ("refused_invalid_grounds", "tea and quiet weather", "contract_denied"),
        ("deferred_active_conversation", "tea and quiet weather", "cooldown"),
        ("no_material", "scheduled refused denied cooldown", "no_eligible_knock_material"),
    ]
    for idx, (ro_reason, neutral_prose, want_exit) in enumerate(cases):
        ti = t0 + dt.timedelta(hours=idx + 1)
        tcon = open_turns_db(sb["turns_db"])
        try:
            set_meta(tcon, "pulse:reach_out:next_run_ts", str((ti - dt.timedelta(seconds=30)).timestamp()))
        finally:
            tcon.close()

        from types import SimpleNamespace

        def _fake_ro(*_a: Any, _r: str = ro_reason, _p: str = neutral_prose, **_kw: Any) -> Any:
            return SimpleNamespace(
                ran=False,
                reason=_r,
                skip_reason=_p,
                error=_p,
                llm_calls=0,
                grounds_type="",
                session_id="",
            )

        monkeypatch.setattr(pulse_mod, "run_reachout_knock", _fake_ro)
        res_i = run_pulse_tick(
            pulse_cfg_path=sb["pulse_cfg"],
            reachout_cfg_path=ro_cfg_path,
            client=_FakeLLMClient([]),
            models_cfg=_fake_models_cfg(),
            turns_db_path=sb["turns_db"],
            locks_db_path=sb["locks_db"],
            shelf_dir=sb["shelf_dir"],
            library_dir=sb["library_dir"],
            stats_dir=sb["stats_dir"],
            logs_dir=sb["logs_dir"],
            switches_dir=sb["switches_dir"],
            companion_cfg_path=sb["companion_cfg"],
            now_fn=lambda _t=ti: _t,
        )
        assert res_i[0].exit_reason == want_exit
        pf_i = _read_preflight_logs(sb["logs_dir"])[-1]["detail"]
        assert pf_i["per_loop"]["reach_out"]["exit_reason"] == want_exit
        assert pf_i["denied_ticks_by_loop_delta"]["reach_out"][want_exit] == 1


def test_followup3_cleanup_unmapped_reach_out_canonical_cooldown_row_and_resolver(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from django.test import override_settings

    from companion.engine import pulse as pulse_mod
    from companion.engine.pulse import (
        _CANONICAL_HAS_DUE_ROW,
        _STATUS_TO_TYPED_EXIT,
        PulseExitReason,
        _resolve_typed_pulse_exit_reason,
    )
    from companion.memory.scheduled_knocks import resolve_scheduled_knocks_path

    # 1. COOLDOWN `has_due_row` agrees across EVERY table on one canonical boolean.
    canon_cd = _CANONICAL_HAS_DUE_ROW[PulseExitReason.COOLDOWN]
    assert canon_cd is True
    assert _STATUS_TO_TYPED_EXIT["suppressed_backoff"] == (PulseExitReason.COOLDOWN, canon_cd, True)
    assert _STATUS_TO_TYPED_EXIT["deferred_active_conversation"] == (
        PulseExitReason.COOLDOWN,
        canon_cd,
        True,
    )
    assert _resolve_typed_pulse_exit_reason(
        module_name="reach_out",
        status="deferred_active_conversation",
        llm_called=False,
        outcome_meta={"exit_reason": PulseExitReason.COOLDOWN.value},
    ) == (PulseExitReason.COOLDOWN, canon_cd, True)

    # 2. Unmapped reach_out res.reason surfaces typed UNMAPPED_REASON, NEVER NO_ELIGIBLE_KNOCK_MATERIAL!
    assert _resolve_typed_pulse_exit_reason(
        module_name="reach_out",
        status="executed",
        llm_called=False,
        outcome_meta={},
    ) == (PulseExitReason.UNMAPPED_REASON, False, True)

    sb = _setup_sandbox(tmp_path)
    t0 = dt.datetime(2026, 12, 22, 18, 0, 0, tzinfo=dt.timezone.utc)
    sb["pulse_cfg"].write_text(
        json.dumps(
            {
                "enabled": True,
                "tick_interval_seconds": 300,
                "modules": {
                    "reach_out": {
                        "enabled": True,
                        "min_interval": "1h",
                        "max_interval": "2h",
                        "chip": "cheap",
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    ro_cfg_path = sb["cfg_dir"] / "reachout.json"
    ro_cfg_path.write_text(
        json.dumps(
            {
                "enabled": True,
                "scheduled_knocks_enabled": False,
                "min_interval_hours": 1,
                "max_interval_hours": 2,
                "idle_pause_hours": 24,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    tcon = open_turns_db(sb["turns_db"])
    try:
        set_meta(tcon, "pulse:reach_out:next_run_ts", str((t0 - dt.timedelta(seconds=30)).timestamp()))
    finally:
        tcon.close()

    monkeypatch.setattr(
        pulse_mod,
        "run_reachout_knock",
        lambda *_a, **_kw: SimpleNamespace(
            ran=False,
            reason="brand_new_unmapped_reason_xyz",
            skip_reason="some prose",
            error="",
            llm_calls=0,
            grounds_type="",
            session_id="",
        ),
    )
    res = run_pulse_tick(
        pulse_cfg_path=sb["pulse_cfg"],
        reachout_cfg_path=ro_cfg_path,
        client=_FakeLLMClient([]),
        models_cfg=_fake_models_cfg(),
        turns_db_path=sb["turns_db"],
        locks_db_path=sb["locks_db"],
        shelf_dir=sb["shelf_dir"],
        library_dir=sb["library_dir"],
        stats_dir=sb["stats_dir"],
        logs_dir=sb["logs_dir"],
        switches_dir=sb["switches_dir"],
        companion_cfg_path=sb["companion_cfg"],
        now_fn=lambda: t0,
    )
    assert res[0].exit_reason == "unmapped_reason"
    pf = _read_preflight_logs(sb["logs_dir"])[-1]["detail"]
    assert pf["per_loop"]["reach_out"]["exit_reason"] == "unmapped_reason"
    assert pf["per_loop"]["reach_out"]["unmapped_reason"] == "brand_new_unmapped_reason_xyz"
    assert pf["denied_ticks_by_loop_delta"]["reach_out"]["unmapped_reason"] == 1
    assert "no_eligible_knock_material" not in pf["denied_ticks_by_loop_delta"].get("reach_out", {})

    # 3. Canonical resolve_scheduled_knocks_path agrees across explicit path, base_data_dir, and default.
    with override_settings(COMPANION_DATA_DIR=sb["data_dir"]):
        assert resolve_scheduled_knocks_path() == sb["data_dir"] / "scheduled_knocks.json"
        assert (
            resolve_scheduled_knocks_path(base_data_dir=sb["data_dir"])
            == sb["data_dir"] / "scheduled_knocks.json"
        )
        custom = tmp_path / "custom_knocks.json"
        assert resolve_scheduled_knocks_path(custom, base_data_dir=sb["data_dir"]) == custom


def test_stage3_v1_adds_zero_resident_facing_tools_active_tools_remains_54() -> None:
    saved_free = os.environ.pop("GEMINI_API_KEY_FREE", None)
    try:
        manifest = generate_home_chat_manifest(is_primary=True)
        names = [str(entry["tool_name"]) for entry in manifest["tools"]]
        assert manifest["tool_count"] == 54
        assert len(names) == 54
        for forbidden in (
            "read_wake_receipts",
            "list_wake_receipts",
            "wake_status",
            "pause_digest",
            "inspect_wake",
        ):
            assert forbidden not in names
    finally:
        if saved_free is not None:
            os.environ["GEMINI_API_KEY_FREE"] = saved_free
