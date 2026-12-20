"""Tests for Commit 5: LLM client, <shadow> stream parser, turn loop, and emotion classifier."""

from __future__ import annotations

import datetime as dt
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from companion.config import ModelsConfig, ModelTierConfig, load_models_config
from companion.engine.clock import build_clock_block, format_elapsed
from companion.engine.sse import format_sse_event
from companion.engine.stream_parser import ShadowStreamParser
from companion.engine.turn_loop import (
    MAX_TOOL_ROUNDS,
    SessionLockedError,
    run_turn,
)
from companion.guards.chip_policy import ConfigError
from companion.guards.db import (
    arm_once,
    create_session,
    create_turn,
    get_turn,
    open_locks_db,
    open_turns_db,
)
from companion.llm.classifier import ALLOWED_EMOTIONS, classify_emotion
from companion.llm.client import CompletionResult, LLMClient, StreamChunk, ToolCall


class StrictScriptedLLMClient(LLMClient):
    """Strict test double matching LLMClient's exact method signatures (Pattern §12)."""

    def __init__(
        self,
        stream_rounds: list[list[StreamChunk]],
        classifier_responses: list[CompletionResult | Exception] | None = None,
    ) -> None:
        super().__init__()
        self._stream_rounds = list(stream_rounds)
        self._classifier_responses = list(classifier_responses or [])
        self.stream_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []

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
        self.stream_calls.append(
            {
                "tier": tier,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tools": tools,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        chunks = self._stream_rounds.pop(0)
        yield from chunks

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
        self.complete_calls.append(
            {
                "tier": tier,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tools": tools,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        nxt = self._classifier_responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return nxt


class TestShadowStreamParser:
    @pytest.mark.parametrize(
        "chunk_size",
        [1, 2, 3, 5, 7, 13, 64],
    )
    def test_strips_shadow_tag_cleanly_across_arbitrary_chunk_boundaries(
        self, chunk_size: int
    ) -> None:
        full = "<shadow>Loaded human block. Staying dry and concise.</shadow>\nGood evening, Sofia."
        parser = ShadowStreamParser()
        events = []
        for i in range(0, len(full), chunk_size):
            events.extend(parser.feed(full[i : i + chunk_size]))
        events.extend(parser.finish())

        assert events[0].kind == "shadow"
        assert events[0].text == "Loaded human block. Staying dry and concise."
        tokens = "".join(e.text for e in events if e.kind == "token")
        assert tokens == "Good evening, Sofia."
        assert "<shadow>" not in tokens
        assert "</shadow>" not in tokens

    def test_handles_reply_without_shadow_tag_without_dropping_prefix(self) -> None:
        parser = ShadowStreamParser()
        events = []
        for ch in "<notashadow> plain text":
            events.extend(parser.feed(ch))
        events.extend(parser.finish())

        assert events[0].kind == "shadow"
        assert events[0].text == ""
        tokens = "".join(e.text for e in events if e.kind == "token")
        assert tokens == "<notashadow> plain text"

    def test_format_sse_event_splits_multiline_payloads(self) -> None:
        wire = format_sse_event("shadow", "<details>\n<summary>Note</summary>\n</details>")
        assert wire == (
            "event: shadow\n"
            "data: <details>\n"
            "data: <summary>Note</summary>\n"
            "data: </details>\n\n"
        )


class TestLLMClientWireProtocols:
    def test_openai_compatible_stream_parses_text_tool_calls_and_usage(self) -> None:
        sse_body = (
            'data: {"model":"gpt-4o-mini-2025","choices":[{"delta":{"content":"Hi "}}]}\n\n'
            'data: {"model":"gpt-4o-mini-2025","choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"load_block","arguments":"{\\"block_id\\":"}}]}}]}\n\n'
            'data: {"model":"gpt-4o-mini-2025","choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"human\\"}"}}]}}]}\n\n'
            'data: {"model":"gpt-4o-mini-2025","choices":[],"usage":{"prompt_tokens":88,"completion_tokens":14}}\n\n'
            "data: [DONE]\n\n"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.url == httpx.URL("http://127.0.0.1:11434/v1/chat/completions")
            return httpx.Response(200, text=sse_body)

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        tier = ModelTierConfig(
            chip_id="local",
            provider="openai_compatible",
            model="qwen2.5:7b",
            endpoint="http://127.0.0.1:11434/v1/chat/completions",
            api_key_env="",
        )
        client = LLMClient(http_client=http_client)
        result = client.complete(
            tier,
            system_prompt="System.",
            messages=[{"role": "user", "content": "Hello"}],
        )
        assert result.content == "Hi "
        assert result.model == "gpt-4o-mini-2025"
        assert result.endpoint == "http://127.0.0.1:11434/v1/chat/completions"
        assert result.prompt_tokens == 88
        assert result.completion_tokens == 14
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "load_block"
        assert result.tool_calls[0].arguments == {"block_id": "human"}
        http_client.close()

    def test_anthropic_stream_parses_text_tool_use_and_usage(self) -> None:
        sse_body = (
            'event: message_start\n'
            'data: {"type":"message_start","message":{"model":"claude-sonnet-4-20250514","usage":{"input_tokens":150}}}\n\n'
            'event: content_block_delta\n'
            'data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Quiet night."}}\n\n'
            'event: content_block_start\n'
            'data: {"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_1","name":"search_archive","input":{}}}\n\n'
            'event: content_block_delta\n'
            'data: {"type":"content_block_delta","index":1,"delta":{"type":"input_json_delta","partial_json":"{\\"query\\": \\"watch\\"}"}}\n\n'
            'event: message_delta\n'
            'data: {"type":"message_delta","usage":{"output_tokens":23}}\n\n'
        )

        def handler(request: httpx.Request) -> httpx.Response:
            assert request.headers["anthropic-version"] == "2023-06-01"
            return httpx.Response(200, text=sse_body)

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        tier = ModelTierConfig(
            chip_id="premium",
            provider="anthropic",
            model="claude-sonnet-4-20250514",
            endpoint="https://api.anthropic.com/v1/messages",
            api_key_env="ANTHROPIC_API_KEY",
        )
        client = LLMClient(http_client=http_client)
        result = client.complete(
            tier,
            system_prompt="Charter.",
            messages=[{"role": "user", "content": "Check archive."}],
        )
        assert result.content == "Quiet night."
        assert result.model == "claude-sonnet-4-20250514"
        assert result.prompt_tokens == 150
        assert result.completion_tokens == 23
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "search_archive"
        assert result.tool_calls[0].arguments == {"query": "watch"}
        http_client.close()

    def test_gemini_native_stream_parses_text_filters_thoughts_and_handles_tools(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("GEMINI_API_KEY", "test-ai-studio-key")
        sse_body = (
            'data: {"modelVersion":"gemini-2.5-flash-001","candidates":[{"content":{"role":"model","parts":[{"text":"internal thought","thought":true},{"text":"Good evening."}]}}]}\n\n'
            'data: {"candidates":[{"content":{"role":"model","parts":[{"functionCall":{"name":"load_block","args":{"block_id":"human"}},"thoughtSignature":"sig_abc_123"}]}}],"usageMetadata":{"promptTokenCount":132,"candidatesTokenCount":17}}\n\n'
        )
        seen_payloads: list[dict[str, Any]] = []

        def handler(request: httpx.Request) -> httpx.Response:
            assert (
                str(request.url)
                == "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
            )
            assert request.headers["x-goog-api-key"] == "test-ai-studio-key"
            seen_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(200, text=sse_body)

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        tier = ModelTierConfig(
            chip_id="cheap",
            provider="gemini",
            model="gemini-2.5-flash",
            endpoint="https://generativelanguage.googleapis.com/v1beta/models",
            api_key_env="GEMINI_API_KEY",
        )
        client = LLMClient(http_client=http_client)
        result = client.complete(
            tier,
            system_prompt="Charter text.",
            messages=[
                {"role": "user", "content": "Hello"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "gemini_call_0",
                            "name": "load_block",
                            "arguments": {"block_id": "human"},
                            "thought_signature": "sig_prior_round_99",
                        }
                    ],
                },
                {
                    "role": "tool",
                    "tool_call_id": "gemini_call_0",
                    "name": "load_block",
                    "content": json.dumps({"found": True}),
                },
            ],
            tools=[
                {
                    "name": "load_block",
                    "description": "Load block",
                    "parameters": {"type": "object", "properties": {"block_id": {"type": "string"}}},
                }
            ],
        )
        assert result.content == "Good evening."
        assert "internal thought" not in result.content
        assert result.model == "gemini-2.5-flash-001"
        assert result.prompt_tokens == 132
        assert result.completion_tokens == 17
        assert len(result.tool_calls) == 1
        assert result.tool_calls[0].name == "load_block"
        assert result.tool_calls[0].arguments == {"block_id": "human"}
        assert result.tool_calls[0].thought_signature == "sig_abc_123"
        assert seen_payloads[0]["systemInstruction"] == {"parts": [{"text": "Charter text."}]}
        assert seen_payloads[0]["tools"][0]["functionDeclarations"][0]["name"] == "load_block"
        assert seen_payloads[0]["contents"][1]["parts"][0]["thoughtSignature"] == "sig_prior_round_99"
        assert seen_payloads[0]["contents"][-1]["parts"][0]["functionResponse"]["name"] == "load_block"
        http_client.close()

    def test_deepseek_openai_compatible_stream_ignores_reasoning_content(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "test-deepseek-key")
        sse_body = (
            'data: {"model":"deepseek-chat","choices":[{"delta":{"reasoning_content":"private chain","content":""}}]}\n\n'
            'data: {"model":"deepseek-chat","choices":[{"delta":{"content":"Plain answer."}}]}\n\n'
            'data: {"model":"deepseek-chat","choices":[],"usage":{"prompt_tokens":64,"completion_tokens":9}}\n\n'
            "data: [DONE]\n\n"
        )

        def handler(request: httpx.Request) -> httpx.Response:
            assert str(request.url) == "https://api.deepseek.com/chat/completions"
            assert request.headers["Authorization"] == "Bearer test-deepseek-key"
            return httpx.Response(200, text=sse_body)

        http_client = httpx.Client(transport=httpx.MockTransport(handler))
        tier = ModelTierConfig(
            chip_id="cheap",
            provider="openai_compatible",
            model="deepseek-chat",
            endpoint="https://api.deepseek.com/chat/completions",
            api_key_env="DEEPSEEK_API_KEY",
        )
        client = LLMClient(http_client=http_client)
        result = client.complete(
            tier,
            system_prompt="Charter.",
            messages=[{"role": "user", "content": "Say hi."}],
        )
        assert result.content == "Plain answer."
        assert "private chain" not in result.content
        assert result.model == "deepseek-chat"
        assert result.prompt_tokens == 64
        assert result.completion_tokens == 9
        http_client.close()


class TestEmotionClassifier:
    def test_classifier_accepts_allowlisted_labels_and_rejects_premium_chip(self) -> None:
        models_cfg = load_models_config()
        client = StrictScriptedLLMClient(
            stream_rounds=[],
            classifier_responses=[
                CompletionResult(
                    content="smug",
                    tool_calls=(),
                    chip_id="cheap",
                    model="gpt-4o-mini",
                    endpoint="https://api.openai.com/v1/chat/completions",
                    prompt_tokens=40,
                    completion_tokens=2,
                ),
                CompletionResult(
                    content="flustered",
                    tool_calls=(),
                    chip_id="cheap",
                    model="gpt-4o-mini",
                    endpoint="https://api.openai.com/v1/chat/completions",
                    prompt_tokens=40,
                    completion_tokens=2,
                ),
                CompletionResult(
                    content="flustered_happy",
                    tool_calls=(),
                    chip_id="cheap",
                    model="gpt-4o-mini",
                    endpoint="https://api.openai.com/v1/chat/completions",
                    prompt_tokens=40,
                    completion_tokens=2,
                ),
                CompletionResult(
                    content="happy",
                    tool_calls=(),
                    chip_id="cheap",
                    model="gpt-4o-mini",
                    endpoint="https://api.openai.com/v1/chat/completions",
                    prompt_tokens=40,
                    completion_tokens=2,
                ),
            ],
        )

        # Attempting to escalate classifier to premium or default raises ConfigError BEFORE model call.
        with pytest.raises(ConfigError):
            classify_emotion(
                "hi",
                "hello",
                stance_summary="Reserved.",
                client=client,
                models_cfg=models_cfg,
                chip_override="premium",
            )
        assert client.complete_calls == []

        for expected_label in ("smug", "flustered", "flustered_happy", "happy"):
            res = classify_emotion(
                "Test prompt",
                "Test reply",
                stance_summary="Reserved, dry wit.",
                client=client,
                models_cfg=models_cfg,
            )
            assert res.emotion == expected_label
            assert res.emotion in ALLOWED_EMOTIONS
            assert res.fallback_used is False

    @pytest.mark.parametrize(
        "bad_response",
        [
            CompletionResult(
                content="ecstatic_love",
                tool_calls=(),
                chip_id="cheap",
                model="gpt-4o-mini",
                endpoint="https://api.openai.com/v1/chat/completions",
                prompt_tokens=10,
                completion_tokens=2,
            ),
            CompletionResult(
                content="I think the emotion is smug because...",
                tool_calls=(),
                chip_id="cheap",
                model="gpt-4o-mini",
                endpoint="https://api.openai.com/v1/chat/completions",
                prompt_tokens=10,
                completion_tokens=8,
            ),
            RuntimeError("upstream timeout"),
        ],
    )
    def test_classifier_fails_closed_to_neutral(self, bad_response: Any) -> None:
        models_cfg = load_models_config()
        client = StrictScriptedLLMClient(
            stream_rounds=[],
            classifier_responses=[bad_response],
        )
        res = classify_emotion(
            "hello",
            "hello back",
            stance_summary="Reserved.",
            client=client,
            models_cfg=models_cfg,
        )
        assert res.emotion == "neutral"
        assert res.fallback_used is True


class TestTurnLoopOrchestrator:
    def _prepare_session_and_pending_turn(
        self, tmp_path: Path, user_text: str = "How does your memory work?"
    ) -> tuple[Path, Path, str, str]:
        turns_db = tmp_path / "turns.sqlite"
        locks_db = tmp_path / "locks.sqlite"
        con = open_turns_db(turns_db)
        try:
            sess = create_session(con, title="Test session")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                status="done",
                content=user_text,
                started_at=100.0,
                finished_at=100.0,
            )
            pending = create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                status="pending",
                started_at=101.0,
            )
            return turns_db, locks_db, sess["session_id"], pending["turn_id"]
        finally:
            con.close()

    def test_event_order_shadow_stripping_and_chip_endpoint_persistence(
        self, tmp_path: Path
    ) -> None:
        turns_db, locks_db, session_id, turn_id = self._prepare_session_and_pending_turn(tmp_path)
        models_cfg = load_models_config()

        # Split `<shadow>...</shadow>` mid-token across chunks!
        scripted_chunks = [
            StreamChunk("text", "<sh"),
            StreamChunk("text", "adow>No tools needed."),
            StreamChunk("text", "</sha"),
            StreamChunk("text", "dow>\nI read "),
            StreamChunk("text", "the shelf fresh."),
            StreamChunk(
                "done",
                model="gpt-4o-mini-2026",
                endpoint="https://api.openai.com/v1/chat/completions",
                prompt_tokens=420,
                completion_tokens=19,
            ),
        ]
        classifier_out = CompletionResult(
            content="intrigued",
            tool_calls=(),
            chip_id="cheap",
            model="gpt-4o-mini",
            endpoint="https://api.openai.com/v1/chat/completions",
            prompt_tokens=60,
            completion_tokens=1,
        )
        client = StrictScriptedLLMClient([scripted_chunks], [classifier_out])

        events = list(
            run_turn(
                session_id=session_id,
                turn_id=turn_id,
                tier_id="cheap",
                client=client,
                models_cfg=models_cfg,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
            )
        )

        # Verify exact required event order:
        # portrait:thinking -> shadow -> portrait:talking -> token... -> portrait:<settled> -> done
        summary = [
            f"{e.event}:{e.data['state']}" if e.event == "portrait" else e.event
            for e in events
        ]
        assert summary[0] == "portrait:thinking"
        assert summary[1] == "shadow"
        assert summary[2] == "portrait:talking"
        assert all(s == "token" for s in summary[3:-2])
        assert summary[-2] == "portrait:intrigued"
        assert summary[-1] == "done"

        shadow_event = events[1]
        assert shadow_event.data["shadow_note"] == "No tools needed."
        streamed_text = "".join(e.data["text"] for e in events if e.event == "token")
        assert streamed_text == "I read the shelf fresh."
        assert "<shadow>" not in streamed_text

        # Verify DB persistence of content, shadow note, emotion, chip_id, model, endpoint, tokens.
        con = open_turns_db(turns_db)
        try:
            saved = get_turn(con, turn_id)
            assert saved is not None
            assert saved["status"] == "done"
            assert saved["content"] == "I read the shelf fresh."
            assert saved["shadow_note"] == "No tools needed."
            assert saved["emotion"] == "intrigued"
            assert saved["chip_id"] == "cheap"
            assert saved["model"] == "gpt-4o-mini-2026"
            assert saved["endpoint"] == "https://api.openai.com/v1/chat/completions"
            assert saved["prompt_tokens"] == 420
            assert saved["completion_tokens"] == 19
            assert saved["finished_at"] is not None
        finally:
            con.close()

        # Verify lock was cleanly released in finally block.
        lcon = open_locks_db(locks_db)
        try:
            assert arm_once(lcon, f"session:{session_id}") is True
        finally:
            lcon.close()

    def test_tool_round_cap_and_deduplication_within_turn(self, tmp_path: Path) -> None:
        turns_db, locks_db, session_id, turn_id = self._prepare_session_and_pending_turn(tmp_path)
        models_cfg = load_models_config()

        # Model requests identical load_block('project') twice in round 1, then loops to cap (4 rounds).
        tool_rounds = [
            [
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall("c1", "load_block", {"block_id": "project"}),
                        ToolCall("c2", "load_block", {"block_id": "project"}),
                    ),
                    model="gpt-4o-mini",
                    endpoint="https://api.openai.com/v1/chat/completions",
                    prompt_tokens=100,
                    completion_tokens=10,
                )
            ],
            [
                StreamChunk(
                    "done",
                    tool_calls=(ToolCall("c3", "load_block", {"block_id": "human"}),),
                    model="gpt-4o-mini",
                    endpoint="https://api.openai.com/v1/chat/completions",
                    prompt_tokens=110,
                    completion_tokens=10,
                )
            ],
            [
                StreamChunk(
                    "done",
                    tool_calls=(ToolCall("c4", "load_block", {"block_id": "mistakes"}),),
                    model="gpt-4o-mini",
                    endpoint="https://api.openai.com/v1/chat/completions",
                    prompt_tokens=120,
                    completion_tokens=10,
                )
            ],
            [
                StreamChunk(
                    "done",
                    tool_calls=(ToolCall("c5", "load_block", {"block_id": "interests"}),),
                    model="gpt-4o-mini",
                    endpoint="https://api.openai.com/v1/chat/completions",
                    prompt_tokens=130,
                    completion_tokens=10,
                )
            ],
            # Round 5 (after 4 tool rounds): tools must be None so model gives final answer!
            [
                StreamChunk("text", "<shadow>Loaded four blocks.</shadow>Three tiers on disk."),
                StreamChunk(
                    "done",
                    model="gpt-4o-mini",
                    endpoint="https://api.openai.com/v1/chat/completions",
                    prompt_tokens=140,
                    completion_tokens=12,
                ),
            ],
        ]
        classifier_out = CompletionResult(
            content="neutral",
            tool_calls=(),
            chip_id="cheap",
            model="gpt-4o-mini",
            endpoint="https://api.openai.com/v1/chat/completions",
            prompt_tokens=30,
            completion_tokens=1,
        )
        client = StrictScriptedLLMClient(tool_rounds, [classifier_out])

        events = list(
            run_turn(
                session_id=session_id,
                turn_id=turn_id,
                tier_id="cheap",
                client=client,
                models_cfg=models_cfg,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
            )
        )

        # Verify round 5 disabled tools after MAX_TOOL_ROUNDS = 4
        assert len(client.stream_calls) == MAX_TOOL_ROUNDS + 1
        assert client.stream_calls[-1]["tools"] is None

        # Verify duplicate call c2 received `not_replayed` instead of re-executing!
        round2_messages = client.stream_calls[1]["messages"]
        tool_results = [m for m in round2_messages if m["role"] == "tool"]
        c1_payload = json.loads(tool_results[0]["content"])
        c2_payload = json.loads(tool_results[1]["content"])
        assert c1_payload["found"] is True
        assert c2_payload["status"] == "not_replayed"

        done_event = events[-1]
        assert done_event.event == "done"
        assert done_event.data["tool_rounds"] == MAX_TOOL_ROUNDS
        assert done_event.data["prompt_tokens"] == 600

    def test_session_lock_blocks_concurrent_turn_on_same_session(
        self, tmp_path: Path
    ) -> None:
        turns_db, locks_db, session_id, turn_id = self._prepare_session_and_pending_turn(tmp_path)
        lcon = open_locks_db(locks_db)
        try:
            assert arm_once(lcon, f"session:{session_id}") is True
        finally:
            lcon.close()

        client = StrictScriptedLLMClient([], [])
        with pytest.raises(SessionLockedError):
            list(
                run_turn(
                    session_id=session_id,
                    turn_id=turn_id,
                    tier_id="cheap",
                    client=client,
                    turns_db_path=turns_db,
                    locks_db_path=locks_db,
                )
            )
        assert client.stream_calls == []

    def test_clock_and_per_round_inventory_injected_deterministically(
        self, tmp_path: Path
    ) -> None:
        turns_db = tmp_path / "turns.sqlite"
        locks_db = tmp_path / "locks.sqlite"
        drafts_dir = tmp_path / "drafts"
        drafts_dir.mkdir()

        fixed_now = dt.datetime(2026, 11, 22, 7, 48, 43, tzinfo=dt.timezone.utc)
        earlier_overall = (fixed_now - dt.timedelta(hours=2, minutes=15)).timestamp()

        con = open_turns_db(turns_db)
        try:
            old_sess = create_session(con, title="Earlier")
            create_turn(
                con,
                session_id=old_sess["session_id"],
                role="assistant",
                status="done",
                content="Earlier reply.",
                started_at=earlier_overall - 5,
                finished_at=earlier_overall,
            )
            sess = create_session(con, title="New")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                status="done",
                content="Check time and inventory.",
                started_at=fixed_now.timestamp(),
                finished_at=fixed_now.timestamp(),
            )
            pending = create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                status="pending",
                started_at=fixed_now.timestamp() + 0.001,
            )
        finally:
            con.close()

        tick = {"n": 0}

        def deterministic_clock() -> dt.datetime:
            # Advance by 1 second on each call so round 1 vs round 2 inventory timestamps differ.
            val = fixed_now + dt.timedelta(seconds=tick["n"])
            tick["n"] += 1
            return val

        rounds = [
            [
                StreamChunk(
                    "done",
                    tool_calls=(ToolCall("c1", "load_block", {"block_id": "project"}),),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=100,
                    completion_tokens=10,
                )
            ],
            [
                StreamChunk("text", "<shadow>Checked clock.</shadow>Nine days left."),
                StreamChunk(
                    "done",
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=120,
                    completion_tokens=10,
                ),
            ],
        ]
        clf = CompletionResult(
            content="neutral",
            tool_calls=(),
            chip_id="local",
            model="qwen2.5:3b",
            endpoint="http://127.0.0.1:11434/v1/chat/completions",
            prompt_tokens=20,
            completion_tokens=1,
        )
        client = StrictScriptedLLMClient(rounds, [clf])

        list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pending["turn_id"],
                tier_id="cheap",
                client=client,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                drafts_dir=drafts_dir,
                now_fn=deterministic_clock,
            )
        )

        prompt_r1 = client.stream_calls[0]["system_prompt"]
        prompt_r2 = client.stream_calls[1]["system_prompt"]
        ctx_r1 = client.stream_calls[0]["messages"][0]["content"]
        ctx_r2 = client.stream_calls[1]["messages"][0]["content"]

        # Block 1 stays byte-identical across tool rounds!
        assert prompt_r1 == prompt_r2

        # Clock block checks live in Block 3 <turn_context> adjacent to user turn
        assert "utc: 2026-11-22T07:48:43Z" in ctx_r1
        assert "local (America/Sao_Paulo): Sunday, 2026-11-22 04:48 -0300" in ctx_r1
        assert "last_turn_in_session: new_session" in ctx_r1
        assert "last_turn_overall: 2h 15m" in ctx_r1

        # Inventory measured once at turn start in Block 3 (so round 2 preserves prefix cache!)
        assert "=== RUNTIME INVENTORY (MEASURED) ===" in ctx_r1
        assert "measured_at_utc: 2026-11-22T07:48:43Z" in ctx_r1
        assert ctx_r1 == ctx_r2
        assert (
            "active_tools (58): annotate_drift_report, associative_memory_status, attach_thinking, "
            "audit_people_proposal, capture_youtube_frame, consider_diary, fetch_webpage, file_design_objection, "
            "file_suggestion, list_drafts, list_env_var_names, list_people_proposals, list_scaffold_files, list_sessions, "
            "load_block, lookup_scaffold_symbol, mailbox_list, mailbox_open_letter, "
            "mailbox_queue_letter, mailbox_withdraw_letter, manage_mistakes, manage_nightmare_consent, "
            "manage_outward_topics, manage_reading_queue, manage_scratchpad, manage_threads, "
            "propose_people_memory, read_audit_shelf, read_changelog, read_design_objections, read_diary, read_logs, read_mistake_thinking, "
            "read_reading_source, read_recent_changes, read_scaffold_span, read_session_thinking, "
            "read_session_turns, read_shared, read_suggestions, read_telemetry_summary, "
            "read_watching_source, read_watching_thinking, record_watching, resolve_carryover_thought, "
            "review_dream_candidates, review_shelf_proposal, review_suggestion, schedule_knock, search_archive, "
            "search_scaffold_files, search_youtube, secondhand_youtube_summary, self_reflect, update_emotions, update_person_notes, "
            "verify_plan_citations, web_search"
            in ctx_r1
        )
        assert "pending_drafts: 0" in ctx_r1
        assert "outbound_enabled: false" in ctx_r1

    def test_anchor_hash_change_emits_notice_once_and_updates_meta(
        self, tmp_path: Path
    ) -> None:
        from companion.memory.shelf import materialize_starter_shelf

        shelf_copy = materialize_starter_shelf(tmp_path / "shelf")
        turns_db, locks_db, session_id, turn_id_1 = self._prepare_session_and_pending_turn(
            tmp_path, user_text="Turn 1"
        )
        clf = CompletionResult(
            content="neutral",
            tool_calls=(),
            chip_id="local",
            model="qwen2.5:3b",
            endpoint="http://127.0.0.1:11434/v1/chat/completions",
            prompt_tokens=20,
            completion_tokens=1,
        )

        # First turn records baseline anchor hashes silently (no notice).
        c1 = StrictScriptedLLMClient(
            [[StreamChunk("text", "<shadow>Ok.</shadow>Hi."), StreamChunk("done", model="m", endpoint="e")]],
            [clf],
        )
        list(
            run_turn(
                session_id=session_id,
                turn_id=turn_id_1,
                tier_id="cheap",
                client=c1,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                shelf_dir=shelf_copy,
            )
        )
        assert "=== ANCHOR NOTICE ===" not in c1.stream_calls[0]["messages"][-1]["content"]

        # Modify charter.md between turns -> next turn must emit ANCHOR NOTICE naming charter.md.
        (shelf_copy / "charter.md").write_text(
            (shelf_copy / "charter.md").read_text(encoding="utf-8") + "\nExtra line.\n",
            encoding="utf-8",
        )
        con = open_turns_db(turns_db)
        try:
            turn_id_2 = create_turn(con, session_id=session_id, role="assistant", status="pending", started_at=200.0)["turn_id"]
            turn_id_3 = create_turn(con, session_id=session_id, role="assistant", status="pending", started_at=300.0)["turn_id"]
        finally:
            con.close()

        c2 = StrictScriptedLLMClient(
            [[StreamChunk("text", "<shadow>Noted.</shadow>Seen."), StreamChunk("done", model="m", endpoint="e")]],
            [clf],
        )
        list(
            run_turn(
                session_id=session_id,
                turn_id=turn_id_2,
                tier_id="cheap",
                client=c2,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                shelf_dir=shelf_copy,
            )
        )
        assert "=== ANCHOR NOTICE ===" in c2.stream_calls[0]["messages"][-1]["content"]
        assert "charter.md" in c2.stream_calls[0]["messages"][-1]["content"]

        # Third turn with no further edits -> no notice again.
        c3 = StrictScriptedLLMClient(
            [[StreamChunk("text", "<shadow>Quiet.</shadow>Still here."), StreamChunk("done", model="m", endpoint="e")]],
            [clf],
        )
        list(
            run_turn(
                session_id=session_id,
                turn_id=turn_id_3,
                tier_id="cheap",
                client=c3,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                shelf_dir=shelf_copy,
            )
        )
        assert "=== ANCHOR NOTICE ===" not in c3.stream_calls[0]["messages"][-1]["content"]


def test_format_elapsed_and_build_clock_block() -> None:
    assert format_elapsed(45) == "45s"
    assert format_elapsed(125) == "2m 5s"
    assert format_elapsed(7200) == "2h"
    assert format_elapsed(90000) == "1d 1h"
    blk = build_clock_block(
        dt.datetime(2026, 11, 22, 12, 0, 0, tzinfo=dt.timezone.utc),
        "America/Sao_Paulo",
    )
    assert "utc: 2026-11-22T12:00:00Z" in blk
    assert "last_turn_in_session: new_session" in blk
    assert "last_turn_overall: first_ever" in blk


def test_turn_loop_injects_deterministic_cues_with_cap_and_guest_isolation(
    tmp_path: Path,
) -> None:
    from companion.auth import SpeakerIdentity

    def _run_for(user_text: str, speaker: SpeakerIdentity | None = None) -> str:
        sub = tmp_path / (speaker.username if speaker else "primary") / str(abs(hash(user_text)) % 100000)
        sub.mkdir(parents=True, exist_ok=True)
        turns_db = sub / "turns.sqlite"
        locks_db = sub / "locks.sqlite"
        con = open_turns_db(turns_db)
        try:
            sess = create_session(
                con,
                title="Cue test",
                owner_username=speaker.username if speaker else "sofia",
            )
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                status="done",
                content=user_text,
                started_at=100.0,
                finished_at=100.0,
            )
            pending = create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                status="pending",
                started_at=101.0,
            )
        finally:
            con.close()

        clf = CompletionResult(
            content="neutral",
            tool_calls=(),
            chip_id="local",
            model="qwen2.5:3b",
            endpoint="http://127.0.0.1:11434/v1/chat/completions",
            prompt_tokens=20,
            completion_tokens=1,
        )
        client = StrictScriptedLLMClient(
            [[StreamChunk("text", "<shadow>Noted.</shadow>Ok."), StreamChunk("done", model="m", endpoint="e")]],
            [clf],
        )
        from companion.memory.library import materialize_starter_library
        from companion.memory.shelf import materialize_starter_shelf

        shelf_dir = materialize_starter_shelf(tmp_path / "cue_shelf")
        lib_dir = materialize_starter_library(tmp_path / "cue_lib")
        list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pending["turn_id"],
                tier_id="cheap",
                speaker=speaker,
                client=client,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                shelf_dir=shelf_dir,
                library_dir=lib_dir,
            )
        )
        return client.stream_calls[0]["messages"][-1]["content"]

    # Primary turn with 4 cues -> 2 LOADED with contents, 2 NOT LOADED with tool pointer.
    primary_prompt = _run_for(
        "Tell me about me, your sqlite portraits, your interests, and your past stance."
    )
    assert "=== MATCHED CUES (DETERMINISTIC) ===" in primary_prompt
    assert primary_prompt.count("] LOADED") == 2
    assert primary_prompt.count("] NOT LOADED") == 2
    assert primary_prompt.count('— use `load_block("') == 2

    # Guest turn mentioning primary cues -> human block must NEVER load or leak!
    guest = SpeakerIdentity(username="alice", display_name="Alice", is_primary=False)
    guest_prompt = _run_for("Tell me about me and my schedule.", speaker=guest)
    assert "[CUE: human" not in guest_prompt
    assert "Primary human host" not in guest_prompt

    # Primary turn with zero cues -> section omitted cleanly.
    plain_prompt = _run_for("Quiet evening, nothing special happening.")
    assert "=== MATCHED CUES (DETERMINISTIC) ===" not in plain_prompt
