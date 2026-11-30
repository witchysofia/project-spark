"""Isolated tests for Phase 02c: typed LLM errors, config parity, and 3-provider client parity."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from companion.config import (
    ModelTierConfig,
    infer_data_dir_from_turns_db,
    load_models_config,
)
from companion.llm.client import (
    LLMClient,
    LLMError,
    _to_anthropic_messages,
)
from companion.llm.errors import (
    ERROR_BAD_REQUEST,
    ERROR_CONTEXT_EXCEEDED,
    ERROR_CREDENTIAL_REJECTED,
    ERROR_MODEL_NOT_FOUND,
    ERROR_PROVIDER_ERROR,
    ERROR_QUOTA_EXCEEDED,
    ERROR_RATE_LIMITED,
    ERROR_SERVER_ERROR,
    ERROR_TIMEOUT,
    ERROR_UNREACHABLE,
    classify_exception,
    classify_http_error,
)


def test_error_classification_covers_all_ten_categories_and_exceptions() -> None:
    assert (
        classify_http_error(
            "openai_compatible",
            400,
            '{"error":{"code":"context_length_exceeded","message":"maximum context length exceeded"}}',
        )
        == ERROR_CONTEXT_EXCEEDED
    )
    assert classify_http_error("anthropic", 429, '{"error":{"type":"rate_limit_error"}}') == ERROR_RATE_LIMITED
    assert (
        classify_http_error(
            "openai_compatible",
            429,
            '{"error":{"code":"insufficient_quota","message":"You exceeded your current quota"}}',
        )
        == ERROR_QUOTA_EXCEEDED
    )
    assert classify_http_error("gemini", 401, '{"error":{"message":"API key not valid"}}') == ERROR_CREDENTIAL_REJECTED
    assert classify_http_error("anthropic", 404, '{"error":{"type":"not_found_error"}}') == ERROR_MODEL_NOT_FOUND
    assert classify_http_error("openai_compatible", 408, "timeout") == ERROR_TIMEOUT
    assert classify_http_error("openai_compatible", 400, '{"error":{"message":"bad json"}}') == ERROR_BAD_REQUEST
    assert classify_http_error("anthropic", 529, "overloaded") == ERROR_SERVER_ERROR
    assert classify_http_error("openai_compatible", 399, "weird") == ERROR_PROVIDER_ERROR

    assert classify_exception(httpx.ReadTimeout("slow")) == ERROR_TIMEOUT
    assert classify_exception(httpx.ConnectError("refused")) == ERROR_UNREACHABLE
    err = LLMError("ctx overflow", category=ERROR_CONTEXT_EXCEEDED, status_code=400, provider="anthropic")
    assert classify_exception(err) == ERROR_CONTEXT_EXCEEDED
    assert err.status_code == 400


def test_infer_data_dir_and_model_tier_parity_config(tmp_path: Path) -> None:
    assert infer_data_dir_from_turns_db(None) is None
    assert infer_data_dir_from_turns_db(tmp_path / "data" / "db" / "turns.sqlite") == tmp_path / "data"
    assert infer_data_dir_from_turns_db(tmp_path / "turns.sqlite") == tmp_path

    cfg_path = tmp_path / "models.json"
    cfg_path.write_text(
        json.dumps(
            {
                "default_chat_tier": "cheap",
                "background_jobs": {"emotion_classifier": "cheap"},
                "tiers": {
                    "cheap": {
                        "chip_id": "cheap",
                        "provider": "openai_compatible",
                        "model": "gpt-test",
                        "endpoint": "https://api.example.test/v1/chat/completions",
                        "api_key_env": "",
                        "context_window_tokens": 200000,
                        "supports_developer_role": True,
                        "send_prompt_cache_key": True,
                        "strip_empty_required": True,
                        "instruction_style": "anthropic",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = load_models_config(cfg_path)
    tier = loaded.get_tier("cheap")
    assert tier.context_window_tokens == 200000
    assert tier.supports_developer_role is True
    assert tier.send_prompt_cache_key is True
    assert tier.strip_empty_required is True
    assert tier.instruction_style == "anthropic"

    # Live repo config/models.json loads cleanly with parity fields.
    live_cfg = load_models_config()
    assert live_cfg.get_tier("local").strip_empty_required is True
    assert live_cfg.get_tier("cheap").context_window_tokens >= 128000
    assert live_cfg.get_tier("premium").context_window_tokens >= 128000


def test_openai_developer_role_cache_key_strip_empty_required_and_temperature() -> None:
    captured: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append(json.loads(req.content.decode("utf-8")))
        sse = (
            'data: {"model":"gpt-parity","choices":[{"delta":{"content":"ok"},"finish_reason":"stop"}],'
            '"usage":{"prompt_tokens":100,"completion_tokens":5}}\n'
            "data: [DONE]\n"
        )
        return httpx.Response(200, text=sse, request=req)

    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="gpt-parity",
        endpoint="https://api.openai.com/v1/chat/completions",
        api_key_env="",
        temperature=0.65,
        supports_developer_role=True,
        send_prompt_cache_key=True,
        strip_empty_required=True,
    )
    tools = [
        {
            "name": "ping",
            "description": "No-arg tool.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        }
    ]
    client = LLMClient(http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    res = client.complete(
        tier,
        system_prompt="Enduring identity",
        messages=[{"role": "user", "content": "hello"}],
        tools=tools,
        temperature=0.35,
        prompt_cache_key="project-spark:sess_123",
    )
    assert captured[0]["messages"][0] == {"role": "developer", "content": "Enduring identity"}
    assert captured[0]["prompt_cache_key"] == "project-spark:sess_123"
    assert "required" not in captured[0]["tools"][0]["function"]["parameters"]
    assert res.effective_temperature == pytest.approx(0.35)


def test_anthropic_ephemeral_cache_control_and_signed_thinking_replay_and_temperature() -> None:
    captured: list[dict[str, Any]] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append(json.loads(req.content.decode("utf-8")))
        sse = "\n".join(
            [
                'data: {"type":"message_start","message":{"model":"claude-sonnet-4","usage":{"input_tokens":100,"cache_read_input_tokens":500,"cache_creation_input_tokens":50}}}',
                'data: {"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}',
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":"Weighing options."}}',
                'data: {"type":"content_block_delta","index":0,"delta":{"type":"signature_delta","signature":"sig_abc123"}}',
                'data: {"type":"content_block_start","index":1,"content_block":{"type":"redacted_thinking","data":"opaque_blob"}}',
                'data: {"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"load_block","input":{}}}',
                'data: {"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\\"block_id\\":\\"interests\\"}"}}',
                'data: {"type":"message_delta","delta":{"stop_reason":"tool_use"},"usage":{"output_tokens":30}}',
            ]
        ) + "\n"
        return httpx.Response(200, text=sse, request=req)

    tier = ModelTierConfig(
        chip_id="premium",
        provider="anthropic",
        model="claude-sonnet-4",
        endpoint="https://api.anthropic.com/v1/messages",
        api_key_env="",
        temperature=0.8,
        send_prompt_cache_key=True,
    )
    client = LLMClient(http_client=httpx.Client(transport=httpx.MockTransport(handler)))
    res = client.complete(
        tier,
        system_prompt="Block 1 shelf",
        messages=[
            {"role": "user", "content": "Older turn"},
            {"role": "assistant", "content": "Older reply"},
            {"role": "user", "content": "Current turn"},
        ],
        history_cache_index=1,
    )
    # 1. Ephemeral cache_control emitted on system AND history_cache_index=1.
    assert captured[0]["system"] == [
        {
            "type": "text",
            "text": "Block 1 shelf",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert captured[0]["messages"][1]["content"] == [
        {
            "type": "text",
            "text": "Older reply",
            "cache_control": {"type": "ephemeral"},
        }
    ]
    assert res.effective_temperature == pytest.approx(0.8)

    # 2. Signed thinking + redacted_thinking + tool_use reconstructed into raw_assistant_blocks.
    assert len(res.raw_assistant_blocks) == 3
    assert res.raw_assistant_blocks[0] == {
        "type": "thinking",
        "thinking": "Weighing options.",
        "signature": "sig_abc123",
    }
    assert res.raw_assistant_blocks[1] == {
        "type": "redacted_thinking",
        "data": "opaque_blob",
    }
    assert res.raw_assistant_blocks[2]["type"] == "tool_use"

    # 3. Replaying raw_assistant_blocks into _to_anthropic_messages preserves signature verbatim.
    replayed = _to_anthropic_messages(
        [
            {"role": "user", "content": "Current turn"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "toolu_1", "name": "load_block", "arguments": {"block_id": "interests"}}],
                "raw_assistant_blocks": list(res.raw_assistant_blocks),
            },
            {"role": "tool", "tool_call_id": "toolu_1", "name": "load_block", "content": '{"found": true}'},
        ]
    )
    assert replayed[1]["content"][0]["signature"] == "sig_abc123"
    assert replayed[1]["content"][1] == {"type": "redacted_thinking", "data": "opaque_blob"}


def test_gemini_effective_temperature_and_typed_llm_error_status_and_category() -> None:
    gem_tier = ModelTierConfig(
        chip_id="premium",
        provider="gemini",
        model="gemini-3.8-flash",
        endpoint="https://generativelanguage.googleapis.com/v1beta/models",
        api_key_env="",
        temperature=0.55,
    )
    ok_client = LLMClient(
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    200,
                    text='data: {"candidates":[{"content":{"parts":[{"text":"hi"}]},"finishReason":"STOP"}]}\n',
                    request=req,
                )
            )
        )
    )
    ok_res = ok_client.complete(gem_tier, system_prompt="sys", messages=[{"role": "user", "content": "hi"}])
    assert ok_res.effective_temperature == pytest.approx(0.55)

    # HTTP 400 context overflow attaches category=ERROR_CONTEXT_EXCEEDED and status_code=400.
    err_client = LLMClient(
        http_client=httpx.Client(
            transport=httpx.MockTransport(
                lambda req: httpx.Response(
                    400,
                    text='{"error":{"code":400,"message":"The input token count exceeds the maximum number of tokens allowed"}}',
                    request=req,
                )
            )
        )
    )
    with pytest.raises(LLMError) as exc_info:
        err_client.complete(gem_tier, system_prompt="sys", messages=[{"role": "user", "content": "huge"}])
    assert exc_info.value.category == ERROR_CONTEXT_EXCEEDED
    assert exc_info.value.status_code == 400
    assert exc_info.value.provider == "gemini"
