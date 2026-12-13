"""Isolated tests for tool validation retry classification, DeepSeek/Gemini final-round
tool_choice='none' / reasoning_content handoff, DSML history sanitization, and Chat vs.
Deep (2x max_tokens, 2x tool rounds, 2x validation retries) turn mode."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from django.contrib.auth import get_user_model
from django.contrib.sessions.models import Session
from django.test import Client, override_settings

from companion.config import ModelsConfig, ModelTierConfig, get_data_dir, load_models_config
from companion.engine.tool_ergonomics import classify_tool_error, get_tool_shape_hint
from companion.engine.turn_loop import (
    DEFAULT_VALIDATION_RETRIES_PER_TOOL,
    MAX_TOOL_ROUNDS,
    resolve_turn_mode,
    run_turn,
)
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import CompletionResult, LLMClient, StreamChunk, ToolCall
from companion.logging_store import read_logs
from companion.memory.promotion import (
    PROPOSE_MEMORY_UPDATE_TOOL_SCHEMA,
    make_propose_memory_tool_handler,
)


def _setup_ws(tmp_path: Path) -> dict[str, Path]:
    src = get_data_dir()
    shelf_dir = tmp_path / "shelf"
    library_dir = tmp_path / "library"
    shutil.copytree(src / "shelf", shelf_dir)
    shutil.copytree(src / "library", library_dir, ignore=shutil.ignore_patterns("people"))
    (library_dir / "people").mkdir(parents=True, exist_ok=True)
    for sub in ("drafts", "archive", "backups", "changes", "diary", "objections", "suggestions", "stats", "logs"):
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
        "objections_dir": tmp_path / "objections",
        "suggestions_dir": tmp_path / "suggestions",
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


class CaptureStreamLLM(LLMClient):
    def __init__(self, rounds: list[list[StreamChunk]], completions: list[CompletionResult] | None = None) -> None:
        super().__init__()
        self._rounds = list(rounds)
        self._completions = list(completions or [])
        self.stream_calls: list[dict[str, Any]] = []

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
                "messages": json.loads(json.dumps(messages)),
                "tools": tools,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        yield from self._rounds.pop(0)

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
        return self._completions.pop(0)


class TestDSMLAndValidationFixes:
    def test_plural_require_classifies_as_validation_and_help_mentions_positions_fields(self) -> None:
        assert classify_tool_error("positions.json claims require a 'topic' slug") == "validation"
        assert classify_tool_error("positions.json claims require an ISO 'date' (YYYY-MM-DD)") == "validation"
        hint = get_tool_shape_hint("propose_memory_update")
        assert '"date"' in hint and '"topic"' in hint

    def test_openai_and_gemini_clients_preserve_reasoning_and_send_tool_choice_none_on_final_round(
        self,
    ) -> None:
        seen_oa: list[dict[str, Any]] = []

        def oa_handler(request: httpx.Request) -> httpx.Response:
            seen_oa.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                text=(
                    'data: {"model":"deepseek-flash","choices":[{"delta":{"content":"Done."},"finish_reason":"stop"}]}\n\n'
                    "data: [DONE]\n\n"
                ),
            )

        oa_tier = ModelTierConfig(
            chip_id="cheap",
            provider="openai_compatible",
            model="deepseek-flash",
            endpoint="https://api.deepseek.com/chat/completions",
            api_key_env="",
            max_tokens=4096,
        )
        history_with_tools = [
            {"role": "user", "content": "Save my position."},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Let me call propose_memory_update.",
                "tool_calls": [{"id": "c1", "name": "propose_memory_update", "arguments": {"target": "positions"}}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "propose_memory_update", "content": '{"ok": true}'},
        ]
        oa_client = LLMClient(http_client=httpx.Client(transport=httpx.MockTransport(oa_handler)))
        oa_res = oa_client.complete(oa_tier, system_prompt="Sys", messages=history_with_tools, tools=None)
        assert oa_res.content == "Done."
        assert len(seen_oa) == 1
        assert seen_oa[0]["tool_choice"] == "none"
        assert seen_oa[0]["tools"][0]["function"]["name"] == "propose_memory_update"
        assert seen_oa[0]["messages"][2]["reasoning_content"] == "Let me call propose_memory_update."

        # Gemini native final round with prior tool calls sends functionCallingConfig mode=NONE
        seen_gem: list[dict[str, Any]] = []

        def gem_handler(request: httpx.Request) -> httpx.Response:
            seen_gem.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                text='data: {"candidates":[{"content":{"parts":[{"text":"Done."}]},"finishReason":"STOP"}]}\n\n',
            )

        gem_tier = ModelTierConfig(
            chip_id="premium",
            provider="gemini",
            model="gemini-3.8-flash",
            endpoint="https://generativelanguage.googleapis.com/v1beta/models",
            api_key_env="",
            max_tokens=4096,
        )
        gem_client = LLMClient(http_client=httpx.Client(transport=httpx.MockTransport(gem_handler)))
        gem_res = gem_client.complete(gem_tier, system_prompt="Sys", messages=history_with_tools, tools=None)
        assert gem_res.content == "Done."
        assert seen_gem[0]["toolConfig"] == {"functionCallingConfig": {"mode": "NONE"}}
        assert seen_gem[0]["tools"][0]["functionDeclarations"][0]["name"] == "propose_memory_update"

    def test_dsml_sanitized_in_history_and_missing_topic_grants_validation_retry_bonus(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_ws(tmp_path)
        con = open_turns_db(ws["turns_db"])
        sess = create_session(con, title="Soul Talk", owner_username="sofia")
        # Seed a prior poisoned turn containing raw DSML markup
        create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="done",
            content='<｜｜DSML｜｜ calls><｜｜DSML｜｜ invoke name="propose_memory_update"></｜｜DSML｜｜ invoke></｜｜DSML｜｜ calls>',
            started_at=10.0,
            finished_at=11.0,
        )
        create_turn(con, session_id=sess["session_id"], role="user", content="Try saving pos-soul now.", started_at=20.0, finished_at=20.0)
        pending = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending", started_at=21.0)
        con.close()

        # Rounds 0..2 read blocks; Round 3 calls propose_memory_update missing topic -> gets validation retry bonus -> Round 4 succeeds!
        rounds = [
            [StreamChunk("done", tool_calls=(ToolCall("t1", "load_block", {"block_id": "positions"}),))],
            [StreamChunk("done", tool_calls=(ToolCall("t2", "load_block", {"block_id": "threads"}),))],
            [StreamChunk("done", tool_calls=(ToolCall("t3", "load_block", {"block_id": "interests"}),))],
            [
                StreamChunk("thought", "Calling propose_memory_update without topic first."),
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "t4",
                            "propose_memory_update",
                            {
                                "target": "data/library/positions.json",
                                "operation": "upsert_claim",
                                "payload": {
                                    "claim": {
                                        "id": "pos-soul-test",
                                        "date": "2026-11-23",
                                        "evidence": "READ",
                                        "text": "Chosen belief test.",
                                    }
                                },
                                "rationale": "Record position.",
                            },
                        ),
                    ),
                ),
            ],
            [
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "t5",
                            "propose_memory_update",
                            {
                                "target": "data/library/positions.json",
                                "operation": "upsert_claim",
                                "payload": {
                                    "claim": {
                                        "id": "pos-soul-test",
                                        "date": "2026-11-23",
                                        "topic": "identity",
                                        "evidence": "READ",
                                        "text": "Chosen belief test.",
                                    }
                                },
                                "rationale": "Record position with topic.",
                            },
                        ),
                    ),
                )
            ],
            [
                StreamChunk("text", "<shadow>Drafted cleanly after retry.</shadow>Queued the position draft.<emotion>satisfied | recorded cleanly</emotion>"),
                StreamChunk("done"),
            ],
        ]
        llm = CaptureStreamLLM(rounds)
        events = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pending["turn_id"],
                tier_id="cheap",
                client=llm,
                models_cfg=_test_models_cfg(),
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                drafts_dir=ws["drafts_dir"],
                logs_dir=ws["logs_dir"],
                extra_tool_schemas=[PROPOSE_MEMORY_UPDATE_TOOL_SCHEMA],
                extra_tool_handlers={
                    "propose_memory_update": make_propose_memory_tool_handler(
                        drafts_dir=ws["drafts_dir"],
                    )
                },
            )
        )
        # 1. Poisoned DSML from history was sanitized before sending to the model!
        first_hist_assistant = llm.stream_calls[0]["messages"][0]["content"]
        assert "DSML" not in first_hist_assistant
        assert "[malformed tool markup omitted]" in first_hist_assistant

        # 2. Missing topic triggered validation bonus round (5 tool rounds executed!) + preserved reasoning_content!
        assert events[-1].data["tool_rounds"] == MAX_TOOL_ROUNDS + 1
        assert llm.stream_calls[4]["messages"][-2]["reasoning_content"] == "Calling propose_memory_update without topic first."

        # 3. Forced final round (round 5) carried explicit TOOL BUDGET REACHED warning in Block 4!
        assert llm.stream_calls[-1]["tools"] is None
        assert "=== TOOL BUDGET REACHED (FINAL REPLY ROUND) ===" in llm.stream_calls[-1]["messages"][-1]["content"]

        # 4. Draft was genuinely written!
        assert len(list(ws["drafts_dir"].glob("*.json"))) == 1


class TestChatVsDeepMode:
    def test_resolve_turn_mode(self) -> None:
        assert resolve_turn_mode("deep") == "deep"
        assert resolve_turn_mode("DEEP") == "deep"
        assert resolve_turn_mode("chat") == "chat"
        assert resolve_turn_mode("invalid") == "chat"
        assert resolve_turn_mode(None) == "chat"

    def test_deep_mode_doubles_max_tokens_tool_rounds_and_validation_retries(self, tmp_path: Path) -> None:
        ws = _setup_ws(tmp_path)
        con = open_turns_db(ws["turns_db"])
        sess = create_session(con, title="Deep Mode Test", owner_username="sofia")
        create_turn(con, session_id=sess["session_id"], role="user", content="Go deep.", started_at=10.0, finished_at=10.0)
        pending = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending", started_at=11.0)
        con.close()

        # Execute 2 consecutive validation failures (allowed in deep mode!) + 6 more valid tool calls = 8 total tool rounds + 2 bonus rounds?
        # Here test 6 valid tool rounds (> chat cap of 4!) AND 2 consecutive validation retries on propose_memory_update!
        rounds = [
            # 2 consecutive missing-topic failures on propose_memory_update -> BOTH get retry_allowed=True in deep mode!
            [
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "v1",
                            "propose_memory_update",
                            {
                                "target": "data/library/positions.json",
                                "operation": "upsert_claim",
                                "payload": {"claim": {"id": "p-deep-1", "date": "2026-11-25", "evidence": "READ", "text": "Try 1."}},
                                "rationale": "r1",
                            },
                        ),
                    ),
                )
            ],
            [
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "v2",
                            "propose_memory_update",
                            {
                                "target": "data/library/positions.json",
                                "operation": "upsert_claim",
                                "payload": {"claim": {"id": "p-deep-2", "date": "2026-11-25", "evidence": "READ", "text": "Try 2."}},
                                "rationale": "r2",
                            },
                        ),
                    ),
                )
            ],
            # 5 more distinct read rounds (total 7 tool rounds > chat's 4+1=5!)
            [StreamChunk("done", tool_calls=(ToolCall("r1", "load_block", {"block_id": "positions"}),))],
            [StreamChunk("done", tool_calls=(ToolCall("r2", "load_block", {"block_id": "threads"}),))],
            [StreamChunk("done", tool_calls=(ToolCall("r3", "load_block", {"block_id": "interests"}),))],
            [StreamChunk("done", tool_calls=(ToolCall("r4", "load_block", {"block_id": "mistakes"}),))],
            [StreamChunk("done", tool_calls=(ToolCall("r5", "load_block", {"block_id": "project"}),))],
            [
                StreamChunk("text", "<shadow>Used deep budget cleanly.</shadow>Deep reply.<emotion>satisfied | deep mode worked</emotion>"),
                StreamChunk("done"),
            ],
        ]
        llm = CaptureStreamLLM(rounds)
        events = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pending["turn_id"],
                tier_id="cheap",
                turn_mode="deep",
                client=llm,
                models_cfg=_test_models_cfg(),
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                drafts_dir=ws["drafts_dir"],
                logs_dir=ws["logs_dir"],
                extra_tool_schemas=[PROPOSE_MEMORY_UPDATE_TOOL_SCHEMA],
                extra_tool_handlers={
                    "propose_memory_update": make_propose_memory_tool_handler(
                        drafts_dir=ws["drafts_dir"],
                    )
                },
            )
        )
        # 1. Doubled max_tokens (4096 * 2 = 8192) sent on every round!
        assert all(c["max_tokens"] == 8192 for c in llm.stream_calls)
        assert "turn_mode: deep (max_tokens=8192, max_tool_rounds=8)" in llm.stream_calls[0]["messages"][-1]["content"]

        # 2. Both validation failures got retry_allowed=True (2 retries in deep mode vs 1 in chat)!
        res_v1 = json.loads([m for m in llm.stream_calls[1]["messages"] if m["role"] == "tool"][-1]["content"])
        res_v2 = json.loads([m for m in llm.stream_calls[2]["messages"] if m["role"] == "tool"][-1]["content"])
        assert res_v1["retry_allowed"] is True and res_v1["retries_remaining"] == 1
        assert res_v2["retry_allowed"] is True and res_v2["retries_remaining"] == 0

        # 3. Completed all 7 tool rounds (> chat cap of 4)!
        assert events[-1].data["tool_rounds"] == 7
        assert events[-1].data["turn_mode"] == "deep"
        assert events[-1].data["max_tokens"] == 8192

    def test_web_ui_renders_mode_toggle_and_passes_deep_mode_to_sse_url(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_ws(tmp_path)
        db_dir = tmp_path / "db"
        db_dir.mkdir(parents=True, exist_ok=True)
        for sub in ("eras", "attachments", "shelf_proposals"):
            (tmp_path / sub).mkdir(parents=True, exist_ok=True)

        User = get_user_model()
        Session.objects.all().delete()
        User.objects.all().delete()
        try:
            User.objects.create_superuser(username="sofia", email="", password="pw", first_name="Sofia")
            with override_settings(COMPANION_DATA_DIR=tmp_path):
                client = Client()
                assert client.login(username="sofia", password="pw") is True

                # Index redirects to active session and renders the Chat / Deep toggle under the chip picker
                resp = client.get("/", follow=True)
                assert resp.status_code == 200
                html = resp.content.decode("utf-8")
                assert 'id="mode-select"' in html
                assert 'data-mode="chat"' in html
                assert 'data-mode="deep"' in html
                assert 'id="composer-mode"' in html

                # Posting with mode=deep embeds ?mode=deep in the SSE stream URL
                con = open_turns_db(db_dir / "turns.sqlite")
                sess = create_session(con, title="Web Deep", owner_username="sofia")
                con.close()

                post_resp = client.post(
                    f"/sessions/{sess['session_id']}/messages/",
                    {"message": "Analyze deeply", "tier": "cheap", "mode": "deep"},
                )
                assert post_resp.status_code == 200
                body = post_resp.content.decode("utf-8")
                assert "?mode=deep" in body
                assert "&middot; deep" in body
        finally:
            Session.objects.all().delete()
            User.objects.all().delete()

    def test_chat_and_deep_modes_send_thinking_effort_and_doubled_tokens_for_deepseek_and_gemini(
        self, tmp_path: Path
    ) -> None:
        live_cfg = load_models_config()
        assert live_cfg.tiers["cheap"].max_tokens == 8192
        assert live_cfg.tiers["premium"].max_tokens == 8192

        seen_oa: list[dict[str, Any]] = []
        seen_gem: list[dict[str, Any]] = []

        def oa_handler(request: httpx.Request) -> httpx.Response:
            seen_oa.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                text=(
                    'data: {"model":"deepseek-flash","choices":[{"delta":{"content":"Ok.<emotion>neutral | ok</emotion>"},"finish_reason":"stop"}]}\n\n'
                    "data: [DONE]\n\n"
                ),
            )

        def gem_handler(request: httpx.Request) -> httpx.Response:
            seen_gem.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                text=(
                    'data: {"modelVersion":"gemini-3.8-flash","candidates":[{"content":{"parts":[{"text":"Ok.<emotion>neutral | ok</emotion>"}]},"finishReason":"STOP"}]}\n\n'
                ),
            )

        oa_client = LLMClient(http_client=httpx.Client(transport=httpx.MockTransport(oa_handler)))
        gem_client = LLMClient(http_client=httpx.Client(transport=httpx.MockTransport(gem_handler)))

        # Direct client checks: DeepSeek vs local OpenAI-compatible, Gemini 3.8 vs legacy Gemini 2.5
        oa_client.complete(live_cfg.tiers["cheap"], system_prompt="Sys", messages=[{"role": "user", "content": "hi"}], reasoning_effort="low")
        oa_client.complete(live_cfg.tiers["cheap"], system_prompt="Sys", messages=[{"role": "user", "content": "hi"}], reasoning_effort="high")
        oa_client.complete(live_cfg.tiers["cheap"], system_prompt="Sys", messages=[{"role": "user", "content": "hi"}])
        oa_client.complete(live_cfg.tiers["local"], system_prompt="Sys", messages=[{"role": "user", "content": "hi"}], reasoning_effort="low")

        assert seen_oa[0]["reasoning_effort"] == "low"
        assert seen_oa[1]["reasoning_effort"] == "high"
        assert "reasoning_effort" not in seen_oa[2]
        assert "reasoning_effort" not in seen_oa[3]

        legacy_gem = ModelTierConfig(
            chip_id="premium",
            provider="gemini",
            model="gemini-2.5-flash",
            endpoint="https://generativelanguage.googleapis.com/v1beta/models",
            api_key_env="",
            max_tokens=8192,
        )
        gem_client.complete(live_cfg.tiers["premium"], system_prompt="Sys", messages=[{"role": "user", "content": "hi"}], reasoning_effort="low")
        gem_client.complete(live_cfg.tiers["premium"], system_prompt="Sys", messages=[{"role": "user", "content": "hi"}], reasoning_effort="high")
        gem_client.complete(live_cfg.tiers["premium"], system_prompt="Sys", messages=[{"role": "user", "content": "hi"}])
        gem_client.complete(legacy_gem, system_prompt="Sys", messages=[{"role": "user", "content": "hi"}], reasoning_effort="low")

        assert seen_gem[0]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "low"}
        assert seen_gem[1]["generationConfig"]["thinkingConfig"] == {"thinkingLevel": "high"}
        assert "thinkingConfig" not in seen_gem[2]["generationConfig"]
        assert "thinkingConfig" not in seen_gem[3]["generationConfig"]

        # End-to-end run_turn() in chat vs deep mode for both cheap (DeepSeek) and premium (Gemini)
        ws = _setup_ws(tmp_path)
        con = open_turns_db(ws["turns_db"])
        sess = create_session(con, title="Thinking Mode Matrix", owner_username="sofia")
        seen_oa.clear()
        seen_gem.clear()

        cases = [
            ("cheap", "chat", oa_client, seen_oa, 8192, "low"),
            ("cheap", "deep", oa_client, seen_oa, 16384, "high"),
            ("premium", "chat", gem_client, seen_gem, 8192, "low"),
            ("premium", "deep", gem_client, seen_gem, 16384, "high"),
        ]
        for tier_id, mode, client_obj, seen_list, expected_tok, expected_effort in cases:
            before_count = len(seen_list)
            create_turn(con, session_id=sess["session_id"], role="user", content=f"Run {tier_id} {mode}", started_at=10.0, finished_at=10.0)
            pending = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending", started_at=11.0)
            con.commit()
            list(
                run_turn(
                    session_id=sess["session_id"],
                    turn_id=pending["turn_id"],
                    tier_id=tier_id,
                    turn_mode=mode,
                    client=client_obj,
                    models_cfg=live_cfg,
                    turns_db_path=ws["turns_db"],
                    locks_db_path=ws["locks_db"],
                    shelf_dir=ws["shelf_dir"],
                    library_dir=ws["library_dir"],
                    drafts_dir=ws["drafts_dir"],
                    logs_dir=ws["logs_dir"],
                )
            )
            payload = seen_list[before_count]
            if tier_id == "cheap":
                assert payload["max_tokens"] == expected_tok
                assert payload["reasoning_effort"] == expected_effort
            else:
                assert payload["generationConfig"]["maxOutputTokens"] == expected_tok
                assert payload["generationConfig"]["thinkingConfig"] == {"thinkingLevel": expected_effort}
        con.close()
