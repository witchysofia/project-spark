"""Isolated tests for pulse error accounting, provider finish_reason mapping,
non-clipping carryover validation with archive eviction, and Option B 5-day pulse
raw-log retention with active pruning and truncation warnings (sug_239b6cb03774)."""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from companion.config import ModelsConfig, ModelTierConfig, get_data_dir, load_models_config
from companion.engine.dreamcycle import run_dreamcycle
from companion.engine.idle_thoughts import run_idle_thoughts
from companion.engine.pulse import (
    PREMIUM_CAPABLE_PULSE_MODULES,
    PulseModuleConfig,
    _run_dreamcycle_pulse_module,
    _run_idle_thoughts_pulse_module,
    _run_reach_out_pulse_module,
    _run_self_reflection_pulse_module,
    get_pulse_status,
    load_pulse_config,
    run_pulse_tick,
)
from companion.engine.raw_model_logs import (
    RAW_MODEL_LOG_RETENTION_DAYS,
    check_stored_text_integrity,
    resolve_raw_model_logs_dir,
)
from companion.engine.reachout import run_reachout_knock
from companion.engine.reflection import REFLECTION_VERBATIM_WINDOW, run_self_reflection
from companion.guards.db import (
    create_session,
    create_turn,
    get_meta,
    open_turns_db,
)
from companion.llm.client import (
    CompletionResult,
    LLMClient,
    StreamChunk,
    is_abnormal_finish_reason,
    is_truncated_finish_reason,
)
from companion.logging_store import read_logs
from companion.memory.carryover import (
    MAX_CARRYOVER_TEXT_CHARS,
    CarryoverLengthError,
    add_carryover_thought,
    load_carryover_items,
    resolve_carryover_archive_path,
    touch_carryover_thought,
)
from companion.guards.chip_policy import ConfigError
from companion.memory.diary import DIARY_VERBATIM_WINDOW, consider_diary_entry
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


class ScriptedCompleteLLM(LLMClient):
    def __init__(self, completions: list[CompletionResult]) -> None:
        super().__init__()
        self._completions = list(completions)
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
                "tier": tier,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tools": tools,
            }
        )
        return self._completions.pop(0)


def _mk_res(content: str, *, finish_reason: str | None = "stop") -> CompletionResult:
    return CompletionResult(
        content=content,
        tool_calls=(),
        chip_id="cheap",
        model="deepseek-flash",
        endpoint="https://api.deepseek.com/chat/completions",
        prompt_tokens=80,
        completion_tokens=25,
        finish_reason=finish_reason,
    )


def _mk_mod(name: str) -> PulseModuleConfig:
    return PulseModuleConfig(
        name=name,
        enabled=True,
        min_interval="30m",
        max_interval="1h",
        min_seconds=1800,
        max_seconds=3600,
        chip="cheap",
    )


class TestConfigAndFinishReason:
    def test_live_cheap_and_premium_tiers_max_tokens_are_8192(self) -> None:
        cfg = load_models_config()
        assert cfg.tiers["cheap"].max_tokens == 8192
        assert cfg.tiers["premium"].max_tokens == 8192

    def test_finish_reason_classification_treats_empty_and_sentinels_as_abnormal(self) -> None:
        # Explicit absence (non-streaming / stub) -> False
        assert is_abnormal_finish_reason(None) is False
        assert is_truncated_finish_reason(None) is False

        # Clean stops across all 3 providers
        for clean in ("stop", "STOP", "end_turn", "tool_calls", "tool_use", "stop_sequence"):
            assert is_abnormal_finish_reason(clean) is False
            assert is_truncated_finish_reason(clean) is False

        # Explicit token truncation
        for trunc in ("length", "max_tokens", "MAX_TOKENS", "max_output_tokens"):
            assert is_truncated_finish_reason(trunc) is True
            assert is_abnormal_finish_reason(trunc) is True

        # Empty string and dropped-stream sentinels MUST be abnormal!
        for bad in ("", "   ", "incomplete_stream", "missing_done_chunk", "content_filter", "SAFETY"):
            assert is_abnormal_finish_reason(bad) is True

    def test_client_captures_finish_reason_and_flags_dropped_streams_across_providers(self) -> None:
        # 1. OpenAI clean "stop", truncated "length", and premature EOF without finish_reason
        oa_tier = ModelTierConfig(
            chip_id="cheap",
            provider="openai_compatible",
            model="deepseek-flash",
            endpoint="https://api.deepseek.com/chat/completions",
            api_key_env="",
        )
        oa_bodies = [
            'data: {"model":"deepseek-flash","choices":[{"delta":{"content":"Done."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n',
            'data: {"model":"deepseek-flash","choices":[{"delta":{"content":"Cut off"},"finish_reason":"length"}]}\n\ndata: [DONE]\n\n',
            'data: {"model":"deepseek-flash","choices":[{"delta":{"content":"Dropped mid"}}]}\n\n',
        ]

        def _oa_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=oa_bodies.pop(0), headers={"Content-Type": "text/event-stream"})

        with httpx.Client(transport=httpx.MockTransport(_oa_handler)) as hc:
            llm = LLMClient(http_client=hc)
            r_stop = llm.complete(oa_tier, system_prompt="s", messages=[{"role": "user", "content": "hi"}])
            r_len = llm.complete(oa_tier, system_prompt="s", messages=[{"role": "user", "content": "hi"}])
            r_drop = llm.complete(oa_tier, system_prompt="s", messages=[{"role": "user", "content": "hi"}])
        assert r_stop.finish_reason == "stop"
        assert r_len.finish_reason == "length"
        assert is_truncated_finish_reason(r_len.finish_reason) is True
        assert r_drop.finish_reason == "incomplete_stream"
        assert is_abnormal_finish_reason(r_drop.finish_reason) is True

        # 2. Anthropic "end_turn", "max_tokens", and dropped stream
        an_tier = ModelTierConfig(
            chip_id="cheap",
            provider="anthropic",
            model="claude-test",
            endpoint="https://api.anthropic.com/v1/messages",
            api_key_env="",
        )
        an_bodies = [
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":4}}\n\n',
            'data: {"type":"message_delta","delta":{"stop_reason":"max_tokens"},"usage":{"output_tokens":99}}\n\n',
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"partial"}}\n\n',
        ]

        def _an_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=an_bodies.pop(0), headers={"Content-Type": "text/event-stream"})

        with httpx.Client(transport=httpx.MockTransport(_an_handler)) as hc:
            llm = LLMClient(http_client=hc)
            a_ok = llm.complete(an_tier, system_prompt="s", messages=[{"role": "user", "content": "hi"}])
            a_max = llm.complete(an_tier, system_prompt="s", messages=[{"role": "user", "content": "hi"}])
            a_drop = llm.complete(an_tier, system_prompt="s", messages=[{"role": "user", "content": "hi"}])
        assert a_ok.finish_reason == "end_turn"
        assert a_max.finish_reason == "max_tokens"
        assert a_drop.finish_reason == "incomplete_stream"

        # 3. Gemini "STOP", "MAX_TOKENS", and dropped stream
        gm_tier = ModelTierConfig(
            chip_id="premium",
            provider="gemini",
            model="gemini-3.8-flash",
            endpoint="https://generativelanguage.googleapis.com/v1beta/models",
            api_key_env="",
        )
        gm_bodies = [
            'data: {"candidates":[{"content":{"parts":[{"text":"Clean."}]},"finishReason":"STOP"}]}\n\n',
            'data: {"candidates":[{"content":{"parts":[{"text":"Cut"}]},"finishReason":"MAX_TOKENS"}]}\n\n',
            'data: {"candidates":[{"content":{"parts":[{"text":"Dropped"}]}}]}\n\n',
        ]

        def _gm_handler(_req: httpx.Request) -> httpx.Response:
            return httpx.Response(200, text=gm_bodies.pop(0), headers={"Content-Type": "text/event-stream"})

        with httpx.Client(transport=httpx.MockTransport(_gm_handler)) as hc:
            llm = LLMClient(http_client=hc)
            g_ok = llm.complete(gm_tier, system_prompt="s", messages=[{"role": "user", "content": "hi"}])
            g_max = llm.complete(gm_tier, system_prompt="s", messages=[{"role": "user", "content": "hi"}])
            g_drop = llm.complete(gm_tier, system_prompt="s", messages=[{"role": "user", "content": "hi"}])
        assert g_ok.finish_reason == "STOP"
        assert g_max.finish_reason == "MAX_TOKENS"
        assert g_drop.finish_reason == "incomplete_stream"

        # 4. Stream yielding text with zero done chunks -> "missing_done_chunk"
        class NoDoneClient(LLMClient):
            def stream_chat(self, *args: Any, **kwargs: Any) -> Iterator[StreamChunk]:
                yield StreamChunk(kind="text", text="partial without done")

        nd_res = NoDoneClient().complete(oa_tier, system_prompt="s", messages=[{"role": "user", "content": "hi"}])
        assert nd_res.finish_reason == "missing_done_chunk"
        assert is_abnormal_finish_reason(nd_res.finish_reason) is True


class TestPulseErrorAccountingAudit:
    def test_idle_thoughts_error_marks_pulse_red_and_acted_zero(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path)
        t0 = dt.datetime(2026, 11, 24, 22, 0, tzinfo=dt.timezone.utc)
        open_thread(
            thread_id="seed-err",
            text="Seed thread for error test.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )
        llm_fail = ScriptedCompleteLLM([_mk_res("not json 1"), _mk_res("not json 2")])
        status, detail, llm_called = _run_idle_thoughts_pulse_module(
            mod_cfg=_mk_mod("idle_thoughts"),
            client=llm_fail,
            models_cfg=_test_models_cfg(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            diary_dir=ws["diary_dir"],
            companion_cfg_path=None,
            now_fn=lambda: t0,
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )
        assert status == "error"
        assert llm_called is True
        assert detail.startswith("error:")

        con = open_turns_db(ws["turns_db"])
        try:
            assert get_meta(con, "pulse:idle_thoughts:last_action_count") == "0"
            assert get_meta(con, "pulse:idle_thoughts:last_color") == "red"
            assert "none" not in (get_meta(con, "pulse:idle_thoughts:last_summary") or "").lower()
        finally:
            con.close()

    def test_self_reflection_triage_and_all_failed_actions_mark_red(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path)
        t0 = dt.datetime(2026, 11, 24, 22, 5, tzinfo=dt.timezone.utc)
        con = open_turns_db(ws["turns_db"])
        sess = create_session(con, title="Refl Err", owner_username="sofia")
        create_turn(con, session_id=sess["session_id"], role="user", content="Hi.", started_at=10.0, finished_at=10.0)
        create_turn(con, session_id=sess["session_id"], role="assistant", content="Hello.", started_at=11.0, finished_at=11.0)
        con.close()

        # 1. Triage parse error -> error + red + action_count=0
        status, detail, llm_called = _run_self_reflection_pulse_module(
            mod_cfg=_mk_mod("self_reflection"),
            client=ScriptedCompleteLLM([_mk_res("broken triage output")]),
            models_cfg=_test_models_cfg(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            diary_dir=ws["diary_dir"],
            companion_cfg_path=None,
            now_fn=lambda: t0,
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
        )
        assert status == "error"
        assert llm_called is True
        assert "triage parse error" in detail
        con = open_turns_db(ws["turns_db"])
        try:
            assert get_meta(con, "pulse:self_reflection:last_action_count") == "0"
            assert get_meta(con, "pulse:self_reflection:last_color") == "red"
        finally:
            con.close()

        # 2. Triage picks suggestion, but Phase-2 fails JSON + repair -> error + red + action_count=0!
        llm_p2_fail = ScriptedCompleteLLM(
            [
                _mk_res(json.dumps({"actions": ["suggestion"], "notes": {"suggestion": "test"}})),
                _mk_res("not valid json 1"),
                _mk_res("not valid json 2"),
            ]
        )
        status2, detail2, _ = _run_self_reflection_pulse_module(
            mod_cfg=_mk_mod("self_reflection"),
            client=llm_p2_fail,
            models_cfg=_test_models_cfg(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            diary_dir=ws["diary_dir"],
            companion_cfg_path=None,
            now_fn=lambda: t0 + dt.timedelta(hours=2),
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
        )
        assert status2 == "error"
        assert "all chosen action(s) failed" in detail2
        con = open_turns_db(ws["turns_db"])
        try:
            assert get_meta(con, "pulse:self_reflection:last_action_count") == "0"
            assert get_meta(con, "pulse:self_reflection:last_color") == "red"
        finally:
            con.close()

    def test_dreamcycle_and_reachout_exceptions_turn_into_red_pulse_errors_without_crashing_tick(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        t0 = dt.datetime(2026, 11, 24, 22, 10, tzinfo=dt.timezone.utc)
        open_thread(
            thread_id="t-1",
            text="First aged thread.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )
        open_thread(
            thread_id="t-2",
            text="Second aged thread.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )

        # Dreamcycle raises ValueError on empty operations[] -> pulse wrapper catches and marks red!
        dc_status, dc_detail, _ = _run_dreamcycle_pulse_module(
            mod_cfg=_mk_mod("dreamcycle"),
            client=ScriptedCompleteLLM([_mk_res(json.dumps({"decision": "consolidate", "operations": []}))]),
            models_cfg=_test_models_cfg(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            diary_dir=ws["diary_dir"],
            companion_cfg_path=None,
            now_fn=lambda: t0,
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
        )
        assert dc_status == "error"
        assert dc_detail.startswith("error:")

        # Reach-out raises ValueError on unparseable JSON -> pulse wrapper catches and marks red!
        con = open_turns_db(ws["turns_db"])
        sess = create_session(con, title="RO Err", owner_username="sofia")
        create_turn(con, session_id=sess["session_id"], role="user", content="Ping.", started_at=10.0, finished_at=10.0)
        con.close()
        ro_cfg_path = tmp_path / "reachout.json"
        ro_cfg_path.write_text(json.dumps({"enabled": True, "chip": "cheap"}), encoding="utf-8")

        ro_status, ro_detail, _ = _run_reach_out_pulse_module(
            mod_cfg=_mk_mod("reach_out"),
            client=ScriptedCompleteLLM([_mk_res("not valid reachout json")]),
            models_cfg=_test_models_cfg(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            diary_dir=ws["diary_dir"],
            companion_cfg_path=None,
            now_fn=lambda: t0,
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            reachout_cfg_path=ro_cfg_path,
            idle_seconds_fn=lambda: 0.0,
        )
        assert ro_status == "error"
        assert ro_detail.startswith("error:")

        con = open_turns_db(ws["turns_db"])
        try:
            assert get_meta(con, "pulse:dreamcycle:last_action_count") == "0"
            assert get_meta(con, "pulse:dreamcycle:last_color") == "red"
            assert get_meta(con, "pulse:reach_out:last_action_count") == "0"
            assert get_meta(con, "pulse:reach_out:last_color") == "red"
        finally:
            con.close()


class TestCarryoverValidationRetryAndArchiveEviction:
    def test_carryover_accepts_600_and_raises_overrun_error_on_601_without_clipping(
        self, tmp_path: Path
    ) -> None:
        c_path = tmp_path / "carryover.json"
        arch_dir = tmp_path / "archive"
        assert MAX_CARRYOVER_TEXT_CHARS == 600

        exact_600 = ("a" * 599) + "."
        out = add_carryover_thought(
            exact_600,
            thought_id="pad_exact",
            carryover_path=c_path,
            archive_dir=arch_dir,
        )
        assert out["text"] == exact_600
        assert len(out["text"]) == 600

        over_601 = ("b" * 600) + "."
        with pytest.raises(CarryoverLengthError) as exc_info:
            add_carryover_thought(
                over_601,
                thought_id="pad_over",
                carryover_path=c_path,
                archive_dir=arch_dir,
            )
        assert exc_info.value.actual_chars == 601
        assert exc_info.value.max_chars == 600
        assert exc_info.value.overrun_chars == 1

        with pytest.raises(CarryoverLengthError) as touch_exc:
            touch_carryover_thought(
                "pad_exact",
                over_601,
                carryover_path=c_path,
                archive_dir=arch_dir,
            )
        assert touch_exc.value.overrun_chars == 1
        # Original intact item stays untouched!
        assert load_carryover_items(c_path)[0]["text"] == exact_600

    def test_idle_thoughts_overrun_retry_succeeds_and_retry2_failure_evicts_to_archive(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        t0 = dt.datetime(2026, 11, 24, 22, 30, tzinfo=dt.timezone.utc)
        open_thread(
            thread_id="seed-co",
            text="Seed open thread.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )

        # 1. Attempt 1 is 645 chars (over by 45) -> retry prompt restates 600 + 45 -> Attempt 2 succeeds cleanly!
        over_text = ("This is a long carryover draft " * 21).strip() + "."
        assert len(over_text) > 600
        expected_overrun = len(over_text) - 600
        tight_text = "Compressed complete thought fitting comfortably under the 600-char Tier 1 limit."
        llm_retry_ok = ScriptedCompleteLLM(
            [
                _mk_res(
                    json.dumps(
                        {
                            "decision": "carryover",
                            "operation": "add",
                            "text": over_text,
                            "evidence": "checked threads.json; open question still holds",
                        }
                    )
                ),
                _mk_res(
                    json.dumps(
                        {
                            "decision": "carryover",
                            "operation": "add",
                            "text": tight_text,
                            "evidence": "checked threads.json; open question still holds",
                        }
                    )
                ),
            ]
        )
        res_ok = run_idle_thoughts(
            trigger="pulse",
            client=llm_retry_ok,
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
        assert res_ok.reason == "carryover"
        assert res_ok.llm_calls == 2
        assert load_carryover_items(ws["carryover_path"])[0]["text"] == tight_text
        # Verify exact prompt & retry-prompt wording!
        assert "600" in llm_retry_ok.calls[0]["system_prompt"]
        retry_user_msg = llm_retry_ok.calls[1]["messages"][-1]["content"]
        assert "600 characters" in retry_user_msg
        assert f"over by {expected_overrun} characters" in retry_user_msg
        assert "carryover_archive.json" in retry_user_msg

        # 2. Attempt 1 AND Attempt 2 both exceed 600 chars -> evicted directly to carryover_archive.json, ZERO fragment on Tier 1!
        over_text_2 = ("Second overly verbose carryover attempt " * 17).strip() + "."
        assert len(over_text_2) > 600
        llm_retry_fail = ScriptedCompleteLLM(
            [
                _mk_res(
                    json.dumps(
                        {
                            "decision": "carryover",
                            "operation": "add",
                            "text": over_text,
                            "evidence": "checked threads.json; open question still holds",
                        }
                    )
                ),
                _mk_res(
                    json.dumps(
                        {
                            "decision": "carryover",
                            "operation": "add",
                            "text": over_text_2,
                            "evidence": "checked threads.json; open question still holds",
                        }
                    )
                ),
            ]
        )
        res_fail = run_idle_thoughts(
            trigger="pulse",
            client=llm_retry_fail,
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
            now_fn=lambda: t0 + dt.timedelta(minutes=5),
        )
        assert res_fail.reason == "error"
        assert res_fail.destination == "none"
        assert len(load_carryover_items(ws["carryover_path"])) == 1  # only tight_text; zero new fragment!
        arch_path = resolve_carryover_archive_path(ws["archive_dir"])
        arch_data = json.loads(arch_path.read_text(encoding="utf-8"))
        assert len(arch_data["entries"]) == 1
        assert arch_data["entries"][0]["evicted_text"] == over_text_2
        assert arch_data["entries"][0]["evict_reason"] == "validation_failed_after_retry"
        assert Path(res_fail.detail["raw_log_path"]).is_file()

    def test_dreamcycle_partial_failure_archives_overlong_carryover_and_warns_instead_of_swallowing(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        t0 = dt.datetime(2026, 11, 24, 22, 45, tzinfo=dt.timezone.utc)
        open_thread(
            thread_id="dc-t1",
            text="First thread.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )
        open_thread(
            thread_id="dc-t2",
            text="Second thread.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )
        overlong = ("Overlong dreamcycle carryover draft " * 20).strip() + "."
        payload = {
            "decision": "consolidate",
            "operations": [
                {
                    "target": "data/library/threads.json",
                    "operation": "close_thread",
                    "origin": "hygiene",
                    "payload": {"thread_id": "dc-t1", "resolution": "resolved", "reason": "Done."},
                    "rationale": "Resolved.",
                },
                {
                    "target": "data/carryover.json",
                    "operation": "add_carryover",
                    "origin": "hygiene",
                    "payload": {"text": overlong},
                    "rationale": "Lingering thought.",
                },
            ],
        }
        res = run_dreamcycle(
            trigger="pulse",
            client=ScriptedCompleteLLM([_mk_res(json.dumps(payload))]),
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
        assert res.reason == "consolidated"
        assert load_carryover_items(ws["carryover_path"]) == []
        arch_data = json.loads(resolve_carryover_archive_path(ws["archive_dir"]).read_text(encoding="utf-8"))
        assert arch_data["entries"][-1]["evicted_text"] == overlong
        assert arch_data["entries"][-1]["evict_reason"] == "validation_failed_partial_apply"

        warns = read_logs(source="companion", level="warning", logs_dir=ws["logs_dir"])
        assert any("partial op_error" in str(ev.get("message", "")) for ev in warns["companion_events"])


class TestOptionBRetentionPruningWarningsAndDiaryPrivacy:
    def test_text_integrity_checker(self) -> None:
        assert check_stored_text_integrity({"ok": "Complete sentence."}) == []
        assert check_stored_text_integrity({"q": "Is this complete?"}) == []
        assert check_stored_text_integrity({"quote": 'He said "yes."'}) == []
        w_ell = check_stored_text_integrity({"pad": "Ended mid-clause, which is..."})
        assert len(w_ell) == 1 and "trailing ellipsis" in w_ell[0]
        w_np = check_stored_text_integrity({"pad": "Ended mid-clause without punctuation"})
        assert len(w_np) == 1 and "without terminal punctuation" in w_np[0]

    def test_pulse_option_b_retention_warnings_active_pruning_and_diary_privacy(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        t0 = dt.datetime(2026, 11, 24, 23, 0, tzinfo=dt.timezone.utc)
        open_thread(
            thread_id="seed-diag",
            text="Seed diagnostic thread.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )

        # 1. Idle thoughts with abnormal finish_reason="length" + non-terminal text -> retains raw + logs WARNING
        res_warn = run_idle_thoughts(
            trigger="pulse",
            client=ScriptedCompleteLLM(
                [
                    _mk_res(
                        json.dumps(
                            {
                                "decision": "carryover",
                                "operation": "add",
                                "text": "Thought cut off without period",
                                "evidence": "checked threads.json; open question holds",
                            }
                        ),
                        finish_reason="length",
                    )
                ]
            ),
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
        assert res_warn.reason == "carryover"
        raw_file = Path(res_warn.detail["raw_log_path"])
        assert raw_file.is_file()
        assert raw_file.name.startswith("pulse_idle_thoughts_")
        raw_doc = json.loads(raw_file.read_text(encoding="utf-8"))
        assert raw_doc["finish_reason"] == "length"
        assert raw_doc["status"] == "warning"
        assert len(raw_doc["warnings"]) == 2

        warn_logs = read_logs(source="companion", level="warning", logs_dir=ws["logs_dir"])
        assert any(
            ev["detail"].get("raw_log_path") == str(raw_file)
            and ev["detail"].get("finish_reason") == "length"
            for ev in warn_logs["companion_events"]
        )

        # 2. Reach-out refusal retains raw log + logs WARNING instead of discarding!
        con = open_turns_db(ws["turns_db"])
        sess = create_session(con, title="RO Refusal", owner_username="sofia")
        create_turn(con, session_id=sess["session_id"], role="user", content="Evening.", started_at=10.0, finished_at=10.0)
        con.close()
        ro_cfg_path = tmp_path / "reachout.json"
        ro_cfg_path.write_text(json.dumps({"enabled": True, "chip": "cheap"}), encoding="utf-8")
        ro_ref = run_reachout_knock(
            trigger="pulse",
            client=ScriptedCompleteLLM(
                [
                    _mk_res(
                        json.dumps(
                            {
                                "decision": "reach_out",
                                "grounds_type": "time_passed",
                                "grounds_summary": "Just checking in.",
                                "message": "Hi.",
                            }
                        )
                    )
                ]
            ),
            models_cfg=_test_models_cfg(),
            reachout_cfg_path=ro_cfg_path,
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
        assert ro_ref.reason == "refused_invalid_grounds"
        raw_root = resolve_raw_model_logs_dir(ws["logs_dir"])
        assert len(list(raw_root.glob("pulse_reach_out_*.json"))) == 1

        # 3. Active pruning inside run_pulse_tick() deletes >5-day-old raw logs even on a quiet tick!
        stale_file = raw_root / "pulse_idle_thoughts_20261110T000000Z_deadbe.json"
        stale_file.write_text('{"tick_id":"stale"}\n', encoding="utf-8")
        old_epoch = t0.timestamp() - (RAW_MODEL_LOG_RETENTION_DAYS + 2) * 86400.0
        os.utime(stale_file, (old_epoch, old_epoch))

        pulse_cfg_path = tmp_path / "pulse.json"
        pulse_cfg_path.write_text(
            json.dumps(
                {
                    "enabled": True,
                    "poll_interval_seconds": 60,
                    "modules": {
                        "idle_thoughts": {
                            "enabled": True,
                            "min_interval": "1h",
                            "max_interval": "2h",
                            "chip": "cheap",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        run_pulse_tick(
            pulse_cfg_path=pulse_cfg_path,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            now_fn=lambda: t0,
        )
        assert not stale_file.exists()
        assert raw_file.is_file()  # recent file preserved!

        # 4. Self-reflection pulse retains both Phase-1 triage and Phase-2 action raw logs!
        refl_res = run_self_reflection(
            trigger="pulse",
            client=ScriptedCompleteLLM(
                [
                    _mk_res(json.dumps({"actions": ["suggestion"], "notes": {"suggestion": "log raw"}})),
                    _mk_res(
                        json.dumps(
                            {
                                "title": "Pulse check",
                                "suggestion": "Retain raw output for pulse ticks without period",
                                "rationale": "Observability.",
                            }
                        )
                    ),
                ]
            ),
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
            now_fn=lambda: t0 + dt.timedelta(minutes=1),
        )
        assert refl_res.ran is True
        assert len(list(raw_root.glob("pulse_self_reflection_triage_*.json"))) >= 1
        assert len(list(raw_root.glob("pulse_self_reflection_suggestion_*.json"))) >= 1

        # 5. Diary strictly NEVER writes to raw_model_logs/ (Base64 privacy invariant).
        diary_iso = tmp_path / "diary_iso"
        diary_iso.mkdir(parents=True, exist_ok=True)
        d_turns_db = diary_iso / "turns.sqlite"
        d_con = open_turns_db(d_turns_db)
        d_sess = create_session(d_con, title="Diary Privacy", owner_username="sofia")
        create_turn(d_con, session_id=d_sess["session_id"], role="user", content="Quiet evening.", started_at=10.0, finished_at=10.0)
        d_con.close()
        consider_diary_entry(
            trigger="pulse",
            client=ScriptedCompleteLLM([_mk_res("DECISION: WRITE\nSUPER_SECRET_DIARY_LINE_8821.")]),
            models_cfg=_test_models_cfg(),
            turns_db_path=d_turns_db,
            locks_db_path=diary_iso / "locks.sqlite",
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            diary_dir=diary_iso / "diary",
            stats_dir=diary_iso / "stats",
            cooldown_seconds=0.0,
            hard_floor_seconds=0.0,
            now_fn=lambda: t0,
        )
        assert not resolve_raw_model_logs_dir(diary_iso / "logs").exists()


class TestPremiumPulseOptInAndDiaryWindow:
    def test_repo_pulse_config_loads_premium_on_opted_in_modules_and_rejects_reach_out(
        self, tmp_path: Path
    ) -> None:
        cfg = load_pulse_config()
        assert cfg.modules["self_reflection"].chip == "cheap"
        assert cfg.modules["idle_thoughts"].chip == "cheap"
        assert cfg.modules["dreamcycle"].chip == "cheap"
        assert cfg.modules["reach_out"].chip == "cheap"
        assert "reach_out" not in PREMIUM_CAPABLE_PULSE_MODULES

        # Opted-in deliberate modules still support explicit `"premium"` configuration.
        prem_cfg_path = tmp_path / "pulse_prem_optin.json"
        prem_cfg_path.write_text(
            json.dumps(
                {
                    "enabled": True,
                    "poll_interval_seconds": 60,
                    "modules": {
                        "self_reflection": {
                            "enabled": True,
                            "min_interval": "6h",
                            "max_interval": "12h",
                            "chip": "premium",
                        },
                        "idle_thoughts": {
                            "enabled": True,
                            "min_interval": "4h",
                            "max_interval": "9h",
                            "chip": "premium",
                        },
                        "dreamcycle": {
                            "enabled": True,
                            "min_interval": "18h",
                            "max_interval": "36h",
                            "chip": "premium",
                        },
                    },
                }
            ),
            encoding="utf-8",
        )
        prem_cfg = load_pulse_config(prem_cfg_path)
        assert prem_cfg.modules["self_reflection"].chip == "premium"
        assert prem_cfg.modules["idle_thoughts"].chip == "premium"
        assert prem_cfg.modules["dreamcycle"].chip == "premium"

        bad_ro = tmp_path / "pulse_bad_ro.json"
        bad_ro.write_text(
            json.dumps(
                {
                    "enabled": True,
                    "poll_interval_seconds": 60,
                    "modules": {
                        "reach_out": {
                            "enabled": True,
                            "min_interval": "30m",
                            "max_interval": "2h",
                            "chip": "premium",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ConfigError):
            load_pulse_config(bad_ro)

    def test_premium_pulse_executes_idle_thoughts_and_reflection_diary_with_pulse_trigger(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        t0 = dt.datetime(2026, 11, 25, 1, 0, tzinfo=dt.timezone.utc)

        cheap_tier = ModelTierConfig(
            chip_id="cheap",
            provider="openai_compatible",
            model="deepseek-flash",
            endpoint="https://api.deepseek.com/chat/completions",
            api_key_env="",
            max_tokens=4096,
            supports_vision=True,
        )
        premium_tier = ModelTierConfig(
            chip_id="premium",
            provider="gemini_native",
            model="gemini-3.8-flash",
            endpoint="https://generativelanguage.googleapis.com/v1beta/models",
            api_key_env="",
            max_tokens=4096,
            supports_vision=True,
        )
        models_cfg = ModelsConfig(
            default_chat_tier="cheap",
            background_jobs={
                "emotion_classifier": "cheap",
                "diary_writer": "cheap",
                "self_reflection": "cheap",
            },
            tiers={"cheap": cheap_tier, "premium": premium_tier},
        )

        # 1. Idle thoughts pulse on premium tier
        open_thread(
            thread_id="prem-idle",
            text="Check premium pulse execution path.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )
        idle_llm = ScriptedCompleteLLM(
            [
                CompletionResult(
                    content=json.dumps(
                        {
                            "decision": "carryover",
                            "operation": "add",
                            "text": "Premium idle thought completed cleanly.",
                            "evidence": "checked threads.json; open question holds",
                        }
                    ),
                    tool_calls=(),
                    chip_id="premium",
                    model="gemini-3.8-flash",
                    endpoint=premium_tier.endpoint,
                    prompt_tokens=60,
                    completion_tokens=20,
                    finish_reason="stop",
                )
            ]
        )
        idle_mod = PulseModuleConfig(
            name="idle_thoughts",
            enabled=True,
            min_interval="4h",
            max_interval="9h",
            min_seconds=14400,
            max_seconds=32400,
            chip="premium",
        )
        status, detail, llm_called = _run_idle_thoughts_pulse_module(
            mod_cfg=idle_mod,
            client=idle_llm,
            models_cfg=models_cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            diary_dir=ws["diary_dir"],
            companion_cfg_path=None,
            now_fn=lambda: t0,
        )
        assert status == "executed", detail
        assert llm_called is True
        assert idle_llm.calls[0]["tier"].chip_id == "premium"

        # 2. Self-reflection pulse on premium tier that chooses diary -> diary also runs on premium!
        con = open_turns_db(ws["turns_db"])
        sess = create_session(con, title="Premium Reflection", owner_username="sofia")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            content="Testing premium self_reflection with diary action.",
            started_at=10.0,
            finished_at=10.0,
        )
        con.close()

        refl_llm = ScriptedCompleteLLM(
            [
                CompletionResult(
                    content=json.dumps({"actions": ["diary"], "notes": {"diary": "record test"}}),
                    tool_calls=(),
                    chip_id="premium",
                    model="gemini-3.8-flash",
                    endpoint=premium_tier.endpoint,
                    prompt_tokens=90,
                    completion_tokens=20,
                    finish_reason="stop",
                ),
                CompletionResult(
                    content="DECISION: WRITE\nRecorded a clean premium diary reflection.",
                    tool_calls=(),
                    chip_id="premium",
                    model="gemini-3.8-flash",
                    endpoint=premium_tier.endpoint,
                    prompt_tokens=110,
                    completion_tokens=30,
                    finish_reason="stop",
                ),
            ]
        )
        refl_mod = PulseModuleConfig(
            name="self_reflection",
            enabled=True,
            min_interval="6h",
            max_interval="12h",
            min_seconds=21600,
            max_seconds=43200,
            chip="premium",
        )
        r_status, r_detail, r_called = _run_self_reflection_pulse_module(
            mod_cfg=refl_mod,
            client=refl_llm,
            models_cfg=models_cfg,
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
            companion_cfg_path=None,
            now_fn=lambda: t0 + dt.timedelta(minutes=5),
        )
        assert r_status == "executed", r_detail
        assert r_called is True
        assert "(chip=premium)" in r_detail
        assert len(refl_llm.calls) == 2
        assert refl_llm.calls[0]["tier"].chip_id == "premium"
        assert refl_llm.calls[1]["tier"].chip_id == "premium"

        # 3. Direct non-opted-in call to run_idle_thoughts(chip_override="premium") STILL fails closed!
        with pytest.raises(ConfigError):
            run_idle_thoughts(
                trigger="pulse",
                chip_override="premium",
                client=idle_llm,
                models_cfg=models_cfg,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                diary_dir=ws["diary_dir"],
                carryover_path=ws["carryover_path"],
                stats_dir=ws["stats_dir"],
                logs_dir=ws["logs_dir"],
                now_fn=lambda: t0,
            )

    def test_diary_and_reflection_verbatim_windows_are_100(self) -> None:
        assert DIARY_VERBATIM_WINDOW == 100
        assert REFLECTION_VERBATIM_WINDOW == 100
