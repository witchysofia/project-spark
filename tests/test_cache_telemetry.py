"""Tests for A0-0 measure-first provider cache telemetry (`sug_d43420f7f590`)."""

from __future__ import annotations

import datetime as dt
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from django.conf import settings

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import CompletionResult, LLMClient, StreamChunk, ToolCall
from companion.memory.cache_telemetry import (
    build_prompt_segments,
    classify_deepseek_peak_window,
    find_first_divergent_segment,
    load_cache_telemetry_events,
    resolve_cache_telemetry_path,
    summarize_cache_telemetry,
)


def _mock_sse_client(sse_lines: list[str]) -> httpx.Client:
    body = ("\n".join(sse_lines) + "\n").encode("utf-8")

    def _handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=body,
            request=request,
        )

    return httpx.Client(transport=httpx.MockTransport(_handler))


class TestProviderCacheUsageParsing:
    def test_openai_deepseek_native_hit_and_zero_hit_and_local_not_attempted(self) -> None:
        ds_tier = ModelTierConfig(
            chip_id="cheap",
            provider="openai_compatible",
            model="deepseek-flash",
            endpoint="https://api.deepseek.com/chat/completions",
            api_key_env="",
        )
        # 1. DeepSeek native hit fields
        sse_hit = [
            'data: {"model":"deepseek-flash","choices":[{"delta":{"content":"hi"},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":10000,"completion_tokens":50,'
            '"prompt_cache_hit_tokens":7500,"prompt_cache_miss_tokens":2500}}',
            "data: [DONE]",
        ]
        res_hit = LLMClient(http_client=_mock_sse_client(sse_hit)).complete(
            ds_tier, system_prompt="sys", messages=[{"role": "user", "content": "hi"}]
        )
        assert res_hit.prompt_tokens == 10000
        assert res_hit.cache_read_tokens == 7500
        assert res_hit.uncached_input_tokens == 2500
        assert res_hit.cache_reporting_status == "reported_hit"

        # 2. OpenAI nested prompt_tokens_details with zero hit
        sse_zero = [
            'data: {"model":"deepseek-flash","choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":4000,"completion_tokens":20,'
            '"prompt_tokens_details":{"cached_tokens":0}}}',
            "data: [DONE]",
        ]
        res_zero = LLMClient(http_client=_mock_sse_client(sse_zero)).complete(
            ds_tier, system_prompt="sys", messages=[{"role": "user", "content": "ok"}]
        )
        assert res_zero.cache_read_tokens == 0
        assert res_zero.uncached_input_tokens == 4000
        assert res_zero.cache_reporting_status == "reported_zero_hit"

        # 3. Remote endpoint omitting cache fields -> provider_not_reported
        sse_missing = [
            'data: {"model":"deepseek-flash","choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":1200,"completion_tokens":10}}',
            "data: [DONE]",
        ]
        res_missing = LLMClient(http_client=_mock_sse_client(sse_missing)).complete(
            ds_tier, system_prompt="sys", messages=[{"role": "user", "content": "ok"}]
        )
        assert res_missing.cache_read_tokens is None
        assert res_missing.cache_reporting_status == "provider_not_reported"

        # 4. Local Ollama endpoint -> caching_not_attempted
        local_tier = ModelTierConfig(
            chip_id="local",
            provider="openai_compatible",
            model="qwen2.5:3b",
            endpoint="http://127.0.0.1:11434/v1/chat/completions",
            api_key_env="",
        )
        res_local = LLMClient(http_client=_mock_sse_client(sse_missing)).complete(
            local_tier, system_prompt="sys", messages=[{"role": "user", "content": "ok"}]
        )
        assert res_local.cache_read_tokens is None
        assert res_local.cache_reporting_status == "caching_not_attempted"

    def test_anthropic_and_gemini_cache_usage_parsing(self) -> None:
        anth_tier = ModelTierConfig(
            chip_id="premium",
            provider="anthropic",
            model="claude-test",
            endpoint="https://api.anthropic.com/v1/messages",
            api_key_env="",
        )
        sse_anth = [
            'data: {"type":"message_start","message":{"model":"claude-test","usage":'
            '{"input_tokens":500,"cache_read_input_tokens":3000,"cache_creation_input_tokens":200}}}',
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hello"}}',
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":40}}',
        ]
        res_anth = LLMClient(http_client=_mock_sse_client(sse_anth)).complete(
            anth_tier, system_prompt="sys", messages=[{"role": "user", "content": "hello"}]
        )
        assert res_anth.cache_read_tokens == 3000
        assert res_anth.cache_creation_tokens == 200
        assert res_anth.uncached_input_tokens == 500
        assert res_anth.prompt_tokens == 3700
        assert res_anth.cache_reporting_status == "reported_hit"

        # Anthropic without cache_control and without cache fields -> caching_not_attempted
        sse_anth_plain = [
            'data: {"type":"message_start","message":{"model":"claude-test","usage":{"input_tokens":800}}}',
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hi"}}',
            'data: {"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":10}}',
        ]
        res_anth_plain = LLMClient(http_client=_mock_sse_client(sse_anth_plain)).complete(
            anth_tier, system_prompt="sys", messages=[{"role": "user", "content": "hi"}]
        )
        assert res_anth_plain.prompt_tokens == 800
        assert res_anth_plain.cache_read_tokens is None
        assert res_anth_plain.cache_reporting_status == "caching_not_attempted"

        # Gemini native cachedContentTokenCount
        gem_tier = ModelTierConfig(
            chip_id="premium",
            provider="gemini",
            model="gemini-3.8-flash",
            endpoint="https://generativelanguage.googleapis.com/v1beta/models",
            api_key_env="",
        )
        sse_gem = [
            'data: {"modelVersion":"gemini-3.8-flash","candidates":[{"content":{"parts":[{"text":"hey"}]},"finishReason":"STOP"}],'
            '"usageMetadata":{"promptTokenCount":12000,"candidatesTokenCount":60,"cachedContentTokenCount":9000}}',
        ]
        res_gem = LLMClient(http_client=_mock_sse_client(sse_gem)).complete(
            gem_tier, system_prompt="sys", messages=[{"role": "user", "content": "hey"}]
        )
        assert res_gem.prompt_tokens == 12000
        assert res_gem.cache_read_tokens == 9000
        assert res_gem.uncached_input_tokens == 3000
        assert res_gem.cache_reporting_status == "reported_hit"


class TestPeakWindowAndSegmentAttribution:
    def test_deepseek_peak_window_classification(self) -> None:
        # Wednesday 02:30 UTC -> peak (01:00-04:00 Mon-Fri)
        assert classify_deepseek_peak_window(dt.datetime(2026, 11, 25, 2, 30, tzinfo=dt.timezone.utc)) == "peak"
        # Wednesday 05:00 UTC -> off_peak (gap between 04:00 and 06:00)
        assert classify_deepseek_peak_window(dt.datetime(2026, 11, 25, 5, 0, tzinfo=dt.timezone.utc)) == "off_peak"
        # Wednesday 07:15 UTC -> peak (06:00-10:00 Mon-Fri)
        assert classify_deepseek_peak_window(dt.datetime(2026, 11, 25, 7, 15, tzinfo=dt.timezone.utc)) == "peak"
        # Wednesday 14:00 UTC -> off_peak
        assert classify_deepseek_peak_window(dt.datetime(2026, 11, 25, 14, 0, tzinfo=dt.timezone.utc)) == "off_peak"
        # Saturday 02:30 UTC -> off_peak (weekend)
        assert classify_deepseek_peak_window(dt.datetime(2026, 11, 28, 2, 30, tzinfo=dt.timezone.utc)) == "off_peak"

    def test_segment_offsets_and_first_divergence_attribution(self) -> None:
        s1 = build_prompt_segments([("shelf", "ABCD"), ("clock", "10:00"), ("history", "hello")])
        s2 = build_prompt_segments([("shelf", "ABCD"), ("clock", "10:01"), ("history", "hello")])
        assert s1[0]["byte_offset"] == 0 and s1[0]["byte_len"] == 4
        assert s1[1]["byte_offset"] == 4 and s1[1]["byte_len"] == 5
        assert s1[2]["byte_offset"] == 9 and s1[2]["byte_len"] == 5

        div = find_first_divergent_segment(s1, s2)
        assert div is not None
        assert div["index"] == 1
        assert div["curr_name"] == "clock"
        assert div["byte_offset"] == 4


class _CacheReportingStubClient(LLMClient):
    def __init__(self, rounds: list[list[StreamChunk]]) -> None:
        super().__init__()
        self._rounds = list(rounds)
        self.recorded_system_prompts: list[str] = []

    def stream_chat(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[StreamChunk]:
        self.recorded_system_prompts.append(system_prompt)
        yield from self._rounds.pop(0)

    def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
        return CompletionResult(
            content="neutral",
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=10,
            completion_tokens=2,
        )


def test_turn_loop_logs_cache_telemetry_without_prompt_reordering(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    shutil.copytree(Path(settings.COMPANION_DATA_DIR) / "shelf", data_dir / "shelf")
    shutil.copytree(
        Path(settings.COMPANION_DATA_DIR) / "library",
        data_dir / "library",
        ignore=shutil.ignore_patterns("people"),
    )
    (data_dir / "library" / "people").mkdir(parents=True, exist_ok=True)
    for sub in ("db", "drafts", "diary", "archive", "backups", "changes", "logs", "stats", "shelf_proposals", "objections", "suggestions"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)

    turns_db = data_dir / "db" / "turns.sqlite"
    locks_db = data_dir / "db" / "locks.sqlite"
    stats_dir = data_dir / "stats"

    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Telemetry Session", owner_username="sofia")
        create_turn(con, session_id=sess["session_id"], role="user", content="check secret_marker_xyz")
        t1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="deepseek-flash",
        endpoint="https://api.deepseek.com/chat/completions",
        api_key_env="",
        max_tokens=4096,
    )
    models_cfg = ModelsConfig(default_chat_tier="cheap", tiers={"cheap": tier}, background_jobs={})

    # Two rounds in one turn (1 tool round + 1 final round) with clock advancing 5s between rounds.
    ticks = iter(
        [
            dt.datetime(2026, 11, 25, 2, 10, 0, tzinfo=dt.timezone.utc),  # turn_now_utc (peak)
            dt.datetime(2026, 11, 25, 2, 10, 1, tzinfo=dt.timezone.utc),  # r0 round_now_utc
            dt.datetime(2026, 11, 25, 2, 10, 6, tzinfo=dt.timezone.utc),  # r1 round_now_utc (+5s!)
        ]
    )
    last_ts = dt.datetime(2026, 11, 25, 2, 10, 10, tzinfo=dt.timezone.utc)

    def _clock() -> dt.datetime:
        return next(ticks, last_ts)

    stub = _CacheReportingStubClient(
        [
            [
                StreamChunk(
                    kind="done",
                    tool_calls=(ToolCall(id="c1", name="load_block", arguments={"block_id": "interests"}),),
                    model="deepseek-flash",
                    endpoint=tier.endpoint,
                    prompt_tokens=8000,
                    completion_tokens=40,
                    cache_read_tokens=1600,
                    uncached_input_tokens=6400,
                    cache_reporting_status="reported_hit",
                )
            ],
            [
                StreamChunk(kind="text", text="<shadow>Checked interests.</shadow>Done.<emotion>neutral | calm</emotion>"),
                StreamChunk(
                    kind="done",
                    model="deepseek-flash",
                    endpoint=tier.endpoint,
                    prompt_tokens=8600,
                    completion_tokens=55,
                    cache_read_tokens=1600,
                    uncached_input_tokens=7000,
                    cache_reporting_status="reported_hit",
                ),
            ],
        ]
    )

    events = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=t1["turn_id"],
            tier_id="cheap",
            client=stub,
            models_cfg=models_cfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=data_dir / "shelf",
            library_dir=data_dir / "library",
            drafts_dir=data_dir / "drafts",
            archive_dir=data_dir / "archive",
            backups_dir=data_dir / "backups",
            changes_dir=data_dir / "changes",
            shelf_proposals_dir=data_dir / "shelf_proposals",
            diary_dir=data_dir / "diary",
            objections_dir=data_dir / "objections",
            suggestions_dir=data_dir / "suggestions",
            logs_dir=data_dir / "logs",
            stats_dir=stats_dir,
            changelog_path=data_dir / "changelog.json",
            now_fn=_clock,
        )
    )
    assert any(e.event == "done" for e in events)

    # Verify A0-2 ontological layout: Block 1 stays immutable across rounds; clock & inventory live in Block 3.
    assert stub.recorded_system_prompts[0] == stub.recorded_system_prompts[1]
    assert "=== RUNTIME CLOCK (MEASURED) ===" not in stub.recorded_system_prompts[0]
    assert "=== RUNTIME INVENTORY (MEASURED) ===" not in stub.recorded_system_prompts[0]

    tel_path = resolve_cache_telemetry_path(stats_dir)
    assert tel_path.is_file()
    raw_file = tel_path.read_text(encoding="utf-8")
    # Never leaks raw user prose into cache telemetry logs!
    assert "secret_marker_xyz" not in raw_file

    rows = load_cache_telemetry_events(stats_dir=stats_dir)
    assert len(rows) == 2
    r0, r1 = rows
    assert r0["round_index"] == 0 and r1["round_index"] == 1
    assert r0["layout_version"] == "v2_ontological_4block"
    assert r0["deepseek_peak_window"] == "peak"
    assert r0["cache_read_tokens"] == 1600
    assert r0["uncached_input_tokens"] == 6400
    assert r0["cache_hit_ratio"] == pytest.approx(0.2)
    assert r0["cache_reporting_status"] == "reported_hit"

    # Segment attribution proves Block 1+2+3 stayed intact across rounds; divergence is ONLY at Block 4!
    div = find_first_divergent_segment(r0["prompt_segments"], r1["prompt_segments"])
    assert div is not None
    assert div["curr_name"] == "block4_intra_turn_rounds"

    summary = summarize_cache_telemetry(stats_dir=stats_dir)
    assert summary["total_calls"] == 2
    assert summary["by_status"]["reported_hit"] == 2
    assert summary["by_layout"]["v2_ontological_4block"]["cache_read_tokens"] == 3200
