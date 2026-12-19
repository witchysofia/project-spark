"""Isolated tests for Phase 02d: immutable workload budgets, retry accounting, & `.OFF` switches."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from companion.guards.workload_budgets import (
    WORKLOAD_BUDGETS,
    WorkloadBudget,
    check_workload_budget,
    is_workload_switched_off,
    record_workload_usage,
)


def test_workload_budgets_registry_is_immutable_and_covers_all_15_workloads() -> None:
    expected = {
        "self_reflection",
        "diary",
        "idle_thoughts",
        "tune",
        "reach_out",
        "dream_nrem",
        "dream_rem",
        "permanence",
        "l1_nli_judge",
        "session_titles",
        "injection_scanner",
        "nightmares",
        "mailbox",
        "watch_youtube",
        "video_frame",
        "audit_probe",
        "discord_doorway",
    }
    assert set(WORKLOAD_BUDGETS.keys()) == expected
    assert len(WORKLOAD_BUDGETS) == 17

    # Mapping is immutable at runtime.
    with pytest.raises(TypeError):
        WORKLOAD_BUDGETS["self_reflection"] = WorkloadBudget("self_reflection", 999, 999, 999, 999)  # type: ignore[index]

    # Individual WorkloadBudget records are frozen.
    with pytest.raises(FrozenInstanceError):
        WORKLOAD_BUDGETS["diary"].daily_input_cap = 999_999_999  # type: ignore[misc]


def test_workload_budgets_soft_halt_retry_accounting_and_off_isolation(tmp_path: Path) -> None:
    """Verify soft-halt caps, retry-debited usage, independent `.OFF` switches, and daily diagnostics."""
    stats_dir = tmp_path / "stats"
    switches_dir = tmp_path / "switches"
    logs_dir = tmp_path / "logs"
    t0 = dt.datetime(2026, 12, 2, 12, 0, 0, tzinfo=dt.timezone.utc)

    # 1. Fresh workload passes preflight.
    b0 = check_workload_budget(
        "session_titles",
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        now_utc=t0,
    )
    assert b0.allowed is True
    assert b0.switched_off is False
    assert b0.daily_input_used == 0

    # 2. Independent .OFF kill switch halts ONLY session_titles, never diary or idle_thoughts.
    switches_dir.mkdir(parents=True, exist_ok=True)
    (switches_dir / "session_titles.OFF").write_text("paused by the primary host\n", encoding="utf-8")
    assert is_workload_switched_off("session_titles", switches_dir=switches_dir) is True
    assert is_workload_switched_off("diary", switches_dir=switches_dir) is False
    assert is_workload_switched_off("idle_thoughts", switches_dir=switches_dir) is False

    off_check = check_workload_budget(
        "session_titles",
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        now_utc=t0,
    )
    assert off_check.allowed is False
    assert off_check.switched_off is True
    assert "session_titles.OFF" in off_check.reason

    diary_check = check_workload_budget(
        "diary",
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        now_utc=t0,
    )
    assert diary_check.allowed is True

    # Remove switch to test token ceiling + retry accounting on session_titles (cap: 60k in / 6k out).
    (switches_dir / "session_titles.OFF").unlink()

    # 3. Initial normal call (40,000 input, 2,000 output) -> allowed, emits daily diagnostic line.
    r1 = record_workload_usage(
        "session_titles",
        input_tokens=40_000,
        output_tokens=2_000,
        cached_tokens=7_680,
        is_retry=False,
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        switches_dir=switches_dir,
        now_utc=t0,
    )
    assert r1.allowed is True
    assert r1.daily_input_used == 40_000
    assert r1.retry_calls_today == 0

    # 4. Retry call (25,000 input, 500 output) MUST debit against daily cap -> crosses 60,000 -> soft-halt!
    r2 = record_workload_usage(
        "session_titles",
        input_tokens=25_000,
        output_tokens=500,
        is_retry=True,
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        switches_dir=switches_dir,
        now_utc=t0 + dt.timedelta(minutes=5),
    )
    assert r2.allowed is False
    assert r2.switched_off is False
    assert r2.daily_input_used == 65_000
    assert r2.retry_calls_today == 1
    assert "soft_halt_budget_exceeded" in r2.reason

    # Subsequent check stays soft-halted on the same UTC day...
    after_check = check_workload_budget(
        "session_titles",
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        now_utc=t0 + dt.timedelta(minutes=10),
    )
    assert after_check.allowed is False

    # ...and resets daily bucket cleanly on next UTC day while preserving monthly cumulative total!
    t_next_day = t0 + dt.timedelta(days=1)
    next_day_check = check_workload_budget(
        "session_titles",
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        now_utc=t_next_day,
    )
    assert next_day_check.allowed is True
    assert next_day_check.daily_input_used == 0
    assert next_day_check.monthly_input_used == 65_000

    # 5. Verify daily diagnostic cost/utilization lines were emitted to companion.jsonl.
    log_path = logs_dir / "companion.jsonl"
    assert log_path.is_file()
    rows = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    budget_rows = [row for row in rows if row.get("category") == "workload_budget"]
    assert len(budget_rows) >= 2
    assert budget_rows[0]["detail"]["event"] == "daily_diagnostic"
    assert budget_rows[-1]["detail"]["event"] == "soft_halt"
    assert budget_rows[-1]["detail"]["retry_calls_today"] == 1
    assert budget_rows[-1]["detail"]["est_daily_usd_tail19_2"] > 0


def test_dreamcycle_alias_maps_to_tune_and_invalid_workload_raises(tmp_path: Path) -> None:
    res = check_workload_budget(
        "dreamcycle",
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
    )
    assert res.workload_id == "tune"
    assert res.allowed is True

    with pytest.raises(KeyError):
        check_workload_budget("nonexistent_workload", stats_dir=tmp_path / "stats")
