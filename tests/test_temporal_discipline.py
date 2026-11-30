"""Unit tests for deterministic record-age computation (`compute_record_age`),
retrieval-time `age`/`age_hours` annotations, and prompt wiring checks for
`[RUNTIME CLOCK]` + `RETRIEVED_RECORDS_CLOCK_CLAUSE`."""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from companion.config import ModelsConfig, ModelTierConfig, get_data_dir
from companion.engine.clock import (
    RETRIEVED_RECORDS_CLOCK_CLAUSE,
    compute_record_age,
)
from companion.engine.dreamcycle import run_dreamcycle
from companion.engine.idle_thoughts import run_idle_thoughts
from companion.engine.reachout import run_reachout_knock
from companion.engine.reflection import run_self_reflection
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import CompletionResult, LLMClient
from companion.memory.diary import consider_diary_entry, make_read_diary_tool_handler
from companion.memory.router import (
    list_sessions_for_tool,
    read_session_turns_for_tool,
    search_archive,
)
from companion.memory.threads import open_thread


def _setup_workspace(tmp_path: Path) -> dict[str, Path]:
    src = get_data_dir()
    shelf_dir = tmp_path / "shelf"
    library_dir = tmp_path / "library"
    shutil.copytree(src / "shelf", shelf_dir)
    shutil.copytree(src / "library", library_dir, ignore=shutil.ignore_patterns("people"))
    (library_dir / "people").mkdir(parents=True, exist_ok=True)
    for sub in (
        "drafts",
        "archive",
        "backups",
        "changes",
        "diary",
        "objections",
        "suggestions",
        "stats",
        "logs",
    ):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    return {
        "turns_db": tmp_path / "turns.sqlite",
        "locks_db": tmp_path / "locks.sqlite",
        "shelf_dir": shelf_dir,
        "library_dir": library_dir,
        "drafts_dir": tmp_path / "drafts",
        "archive_dir": tmp_path / "archive",
        "backups_dir": tmp_path / "backups",
        "changes_dir": tmp_path / "changes",
        "diary_dir": tmp_path / "diary",
        "carryover_path": tmp_path / "carryover.json",
        "objections_dir": tmp_path / "objections",
        "suggestions_dir": tmp_path / "suggestions",
        "stats_dir": tmp_path / "stats",
        "logs_dir": tmp_path / "logs",
    }


def _test_models_cfg() -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="deepseek-flash",
        endpoint="https://api.deepseek.com/chat/completions",
        api_key_env="",
        max_tokens=4096,
        supports_vision=True,
    )
    return ModelsConfig(
        default_chat_tier="cheap",
        background_jobs={
            "emotion_classifier": "cheap",
            "diary_writer": "cheap",
            "self_reflection": "cheap",
        },
        tiers={"cheap": cheap},
    )


class RecordingCompleteLLM(LLMClient):
    def __init__(self, responses: list[str]) -> None:
        super().__init__()
        self._responses = list(responses)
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
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tools": tools,
            }
        )
        return CompletionResult(
            content=self._responses.pop(0),
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=60,
            completion_tokens=15,
            finish_reason="stop",
        )


class TestComputeRecordAgeUnit:
    def test_utc_midnight_and_month_and_leap_day_boundaries_have_zero_off_by_one(self) -> None:
        # Real midnight rollover like the 2026-11-24T23:52Z -> 2026-11-25T00:43Z incident:
        # Must be 51m ago (0.85h), NEVER "1d ago"!
        now_midnight = dt.datetime(2026, 11, 25, 0, 43, 0, tzinfo=dt.timezone.utc)
        assert compute_record_age("2026-11-24T23:52:00Z", now_utc=now_midnight) == ("51m ago", 0.85)

        # Equivalent timestamp with -03:00 timezone offset must yield the exact same age!
        assert compute_record_age("2026-11-24T20:52:00-03:00", now_utc=now_midnight) == (
            "51m ago",
            0.85,
        )

        # Month-end UTC rollover (Nov 30 23:30Z -> Dec 1 00:15Z = 45m ago)
        now_dec = dt.datetime(2026, 12, 1, 0, 15, 0, tzinfo=dt.timezone.utc)
        assert compute_record_age("2026-11-30T23:30:00Z", now_utc=now_dec) == ("45m ago", 0.75)

        # Leap-day rollover (2028-02-28 23:00Z -> 2028-02-29 01:30Z = 2h 30m ago)
        now_leap = dt.datetime(2028, 2, 29, 1, 30, 0, tzinfo=dt.timezone.utc)
        assert compute_record_age("2028-02-28T23:00:00Z", now_utc=now_leap) == ("2h 30m ago", 2.5)

        # 23h 59m 59s must stay 23h 59m ago (not prematurely jump to 1d ago)
        base = dt.datetime(2026, 11, 25, 12, 0, 0, tzinfo=dt.timezone.utc)
        almost_day = (base - dt.timedelta(seconds=86399)).strftime("%Y-%m-%dT%H:%M:%SZ")
        assert compute_record_age(almost_day, now_utc=base) == ("23h 59m ago", 24.0)

        # Exact 24h 0m 0s flips cleanly to 1d ago
        exact_day = (base - dt.timedelta(seconds=86400)).strftime("%Y-%m-%dT%H:%M:%SZ")
        assert compute_record_age(exact_day, now_utc=base) == ("1d ago", 24.0)

        # Multi-day + hours
        multi = (base - dt.timedelta(days=2, hours=4, minutes=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
        assert compute_record_age(multi, now_utc=base) == ("2d 4h ago", 52.5)

    def test_subminute_future_skew_and_date_only_handling(self) -> None:
        now = dt.datetime(2026, 11, 25, 0, 43, 0, tzinfo=dt.timezone.utc)
        assert compute_record_age("2026-11-25T00:42:30Z", now_utc=now) == ("<1m ago", 0.0)
        # Minor negative skew within 60s clamps to <1m ago
        assert compute_record_age("2026-11-25T00:43:20Z", now_utc=now) == ("<1m ago", 0.0)
        # Genuine future timestamp (>60s ahead) is reported honestly
        fut = compute_record_age("2026-11-25T01:43:00Z", now_utc=now)
        assert fut == ("in the future (1h)", -1.0)
        # Date-only strings MUST return None (never fabricate 00:00:00Z!)
        assert compute_record_age("2026-11-24", now_utc=now) is None
        assert compute_record_age("", now_utc=now) is None
        assert compute_record_age(None, now_utc=now) is None

    def test_retrieved_records_carry_measured_age_and_age_hours(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path)
        t_turn = dt.datetime(2026, 11, 24, 21, 28, 0, tzinfo=dt.timezone.utc)
        t_diary = dt.datetime(2026, 11, 24, 23, 52, 0, tzinfo=dt.timezone.utc)
        t_now = dt.datetime(2026, 11, 25, 0, 43, 0, tzinfo=dt.timezone.utc)

        con = open_turns_db(ws["turns_db"])
        sess = create_session(
            con,
            title="Transit Talk",
            owner_username="sofia",
            now=t_turn.timestamp(),
        )
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            content="Heading home on the bus now.",
            started_at=t_turn.timestamp(),
            finished_at=t_turn.timestamp(),
            created_at_utc=t_turn.strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
        con.close()

        # Write a real diary entry at 23:52Z referencing the 21:28Z turn
        consider_diary_entry(
            trigger="user_prompt",
            client=RecordingCompleteLLM(["DECISION: WRITE\nSofia rode home on the bus."]),
            models_cfg=_test_models_cfg(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            diary_dir=ws["diary_dir"],
            stats_dir=ws["stats_dir"],
            cooldown_seconds=0.0,
            hard_floor_seconds=0.0,
            now_fn=lambda: t_diary,
        )

        # 1. read_diary attaches exact age & age_hours on both diary entry and source_turns
        diary_handler = make_read_diary_tool_handler(
            diary_dir=ws["diary_dir"],
            turns_db_path=ws["turns_db"],
            now_fn=lambda: t_now,
        )
        d_out = diary_handler({"recent_limit": 1, "include_source_turns": True})
        assert d_out["count"] == 1
        entry = d_out["entries"][0]
        assert entry["age"] == "51m ago"
        assert entry["age_hours"] == 0.85
        assert len(entry["source_turns"]) == 1
        assert entry["source_turns"][0]["age"] == "3h 15m ago"
        assert entry["source_turns"][0]["age_hours"] == 3.25

        # 2. search_archive attaches exact age & age_hours on turn matches
        arch_out = search_archive(
            "bus",
            turns_db_path=ws["turns_db"],
            archive_dir=ws["archive_dir"],
            now_utc=t_now,
        )
        assert arch_out["total"] >= 1
        assert arch_out["matches"][0]["age"] == "3h 15m ago"
        assert arch_out["matches"][0]["age_hours"] == 3.25

        # 3. list_sessions & read_session_turns attach exact age & age_hours
        ls_out = list_sessions_for_tool(turns_db_path=ws["turns_db"], now_utc=t_now)
        assert ls_out["sessions"][0]["age"] == "3h 15m ago"
        assert ls_out["sessions"][0]["age_hours"] == 3.25

        rt_out = read_session_turns_for_tool(
            sess["session_id"],
            turns_db_path=ws["turns_db"],
            now_utc=t_now,
        )
        assert rt_out["turns"][0]["age"] == "3h 15m ago"
        assert rt_out["turns"][0]["age_hours"] == 3.25


class TestTemporalPromptWiringCheck:
    """Explicit wiring checks only (verifies prompt assembly, not model compliance)."""

    def test_shared_clause_omits_false_no_transcript_claim_wiring_check(self) -> None:
        assert "no conversation transcript" not in RETRIEVED_RECORDS_CLOCK_CLAUSE.lower()
        assert "age_hours" in RETRIEVED_RECORDS_CLOCK_CLAUSE
        assert "[RUNTIME CLOCK]" in RETRIEVED_RECORDS_CLOCK_CLAUSE

    def test_all_four_pulse_modules_include_clock_and_shared_clause_wiring_check(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        t0 = dt.datetime(2026, 11, 25, 0, 43, 0, tzinfo=dt.timezone.utc)

        open_thread(
            thread_id="w-1",
            text="First thread.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )
        open_thread(
            thread_id="w-2",
            text="Second thread.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )
        con = open_turns_db(ws["turns_db"])
        sess = create_session(con, title="Wiring", owner_username="sofia")
        create_turn(con, session_id=sess["session_id"], role="user", content="Ping.", started_at=t0.timestamp() - 600, finished_at=t0.timestamp() - 600)
        create_turn(con, session_id=sess["session_id"], role="assistant", content="Pong.", started_at=t0.timestamp() - 590, finished_at=t0.timestamp() - 590)
        con.close()

        # 1. idle_thoughts (also verify include_source_turns nudge was NOT removed)
        llm_idle = RecordingCompleteLLM([json.dumps({"decision": "silence", "skip_reason": "Nothing open."})])
        run_idle_thoughts(
            trigger="pulse",
            client=llm_idle,
            models_cfg=_test_models_cfg(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            diary_dir=ws["diary_dir"],
            carryover_path=ws["carryover_path"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            now_fn=lambda: t0,
        )
        idle_sys = llm_idle.calls[0]["system_prompt"]
        assert "=== RUNTIME CLOCK (MEASURED) ===" in idle_sys
        assert RETRIEVED_RECORDS_CLOCK_CLAUSE in idle_sys
        assert "include_source_turns=true" in idle_sys  # explicitly out of scope to cut

        # 2. dreamcycle (newly receives RUNTIME CLOCK + shared clause)
        llm_dc = RecordingCompleteLLM([json.dumps({"decision": "silence", "skip_reason": "Coherent."})])
        run_dreamcycle(
            trigger="pulse",
            client=llm_dc,
            models_cfg=_test_models_cfg(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            diary_dir=ws["diary_dir"],
            carryover_path=ws["carryover_path"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            now_fn=lambda: t0,
        )
        dc_sys = llm_dc.calls[0]["system_prompt"]
        assert "=== RUNTIME CLOCK (MEASURED) ===" in dc_sys
        assert RETRIEVED_RECORDS_CLOCK_CLAUSE in dc_sys

        # 3. self_reflection (newly receives RUNTIME CLOCK + shared clause)
        llm_refl = RecordingCompleteLLM([json.dumps({"actions": [], "skip_reason": "All calm."})])
        run_self_reflection(
            trigger="pulse",
            client=llm_refl,
            models_cfg=_test_models_cfg(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            diary_dir=ws["diary_dir"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            cooldown_seconds=0.0,
            hard_floor_seconds=0.0,
            now_fn=lambda: t0,
        )
        refl_sys = llm_refl.calls[0]["system_prompt"]
        assert "=== RUNTIME CLOCK (MEASURED) ===" in refl_sys
        assert RETRIEVED_RECORDS_CLOCK_CLAUSE in refl_sys

        # 4. reach_out
        ro_cfg = tmp_path / "reachout.json"
        ro_cfg.write_text(
            json.dumps({"enabled": True, "chip": "cheap", "active_chat_deferral_gap": "5m"}),
            encoding="utf-8",
        )
        llm_ro = RecordingCompleteLLM([json.dumps({"decision": "silence", "skip_reason": "Quiet night."})])
        run_reachout_knock(
            trigger="pulse",
            client=llm_ro,
            models_cfg=_test_models_cfg(),
            reachout_cfg_path=ro_cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            diary_dir=ws["diary_dir"],
            carryover_path=ws["carryover_path"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            now_fn=lambda: t0,
            idle_seconds_fn=lambda: 0.0,
        )
        ro_sys = llm_ro.calls[0]["system_prompt"]
        assert "=== RUNTIME CLOCK (MEASURED) ===" in ro_sys
        assert RETRIEVED_RECORDS_CLOCK_CLAUSE in ro_sys
