"""Provider-agnostic streaming LLM client.

Supports:
- `openai_compatible`: OpenAI Chat Completions streaming API (OpenAI, DeepSeek,
  Google AI Studio's OpenAI-compatible endpoint, OpenRouter, and local Ollama /
  llama.cpp endpoints).
- `anthropic`: Anthropic Messages streaming API.
- `gemini`: Native Google AI Studio Gemini API (`:streamGenerateContent?alt=sse`
  with `x-goog-api-key` header).

Streams text deltas, accumulates structured tool calls, and reports exact
`model`, `endpoint`, `prompt_tokens`, and `completion_tokens`.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import httpx

from companion.config import ModelTierConfig
from companion.llm.errors import (
    ERROR_BAD_REQUEST,
    ERROR_PROVIDER_ERROR,
    classify_exception,
    classify_http_error,
)


class LLMError(RuntimeError):
    """Raised when an LLM HTTP call or stream response fails."""

    def __init__(
        self,
        message: str,
        *,
        category: str = ERROR_PROVIDER_ERROR,
        status_code: int | None = None,
        provider: str = "",
        response_body: str = "",
    ) -> None:
        super().__init__(message)
        self.category: str = category
        self.status_code: int | None = status_code
        self.provider: str = provider
        self.response_body: str = response_body


CLEAN_FINISH_REASONS: frozenset[str] = frozenset(
    {"stop", "end_turn", "tool_calls", "tool_use", "function_call", "stop_sequence"}
)
TRUNCATED_FINISH_REASONS: frozenset[str] = frozenset(
    {"length", "max_tokens", "max_output_tokens"}
)


def is_truncated_finish_reason(finish_reason: str | None) -> bool:
    """Return True if the provider explicitly reported a max-token truncation stop."""
    if finish_reason is None:
        return False
    return finish_reason.strip().lower() in TRUNCATED_FINISH_REASONS


def is_abnormal_finish_reason(finish_reason: str | None) -> bool:
    """Return True for any non-clean stop, empty string, or dropped-stream sentinel.

    Only explicit `None` (non-streaming paths or synthetic stubs) is treated as absent.
    """
    if finish_reason is None:
        return False
    norm = finish_reason.strip().lower()
    if not norm:
        return True
    return norm not in CLEAN_FINISH_REASONS


@dataclass(frozen=True)
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]
    thought_signature: str = ""


@dataclass(frozen=True)
class StreamChunk:
    kind: str  # "text" | "thought" | "done"
    text: str = ""
    tool_calls: tuple[ToolCall, ...] = ()
    model: str = ""
    endpoint: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    finish_reason: str | None = None
    cache_read_tokens: int | None = None
    cache_creation_tokens: int | None = None
    uncached_input_tokens: int | None = None
    cache_reporting_status: str = "provider_not_reported"
    is_summary: bool = False
    raw_assistant_blocks: tuple[dict[str, Any], ...] = ()
    effective_temperature: float | None = None
    thinking_tokens: int = 0


@dataclass(frozen=True)
class CompletionResult:
    content: str
    tool_calls: tuple[ToolCall, ...]
    chip_id: str
    model: str
    endpoint: str
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str | None = None
    reasoning_content: str = ""
    tool_rounds: int = 0
    cache_read_tokens: int | None = None
    cache_creation_tokens: int | None = None
    uncached_input_tokens: int | None = None
    cache_reporting_status: str = "provider_not_reported"
    raw_assistant_blocks: tuple[dict[str, Any], ...] = ()
    effective_temperature: float | None = None
    thinking_tokens: int = 0


def _classify_cache_reporting_status(
    *,
    cache_read_tokens: int | None,
    cache_creation_tokens: int | None,
    caching_attempted: bool,
) -> str:
    """Return an explicit, countable cache-reporting status for `A0-0` telemetry."""
    if cache_read_tokens is not None:
        return "reported_hit" if cache_read_tokens > 0 else "reported_zero_hit"
    if cache_creation_tokens is not None:
        return "reported_zero_hit"
    return "provider_not_reported" if caching_attempted else "caching_not_attempted"


def _is_local_endpoint(endpoint: str) -> bool:
    low = (endpoint or "").strip().lower()
    return any(host in low for host in ("127.0.0.1", "localhost", "[::1]", "0.0.0.0"))


def _normalize_reasoning_effort(reasoning_effort: str | None) -> str | None:
    if not isinstance(reasoning_effort, str):
        return None
    cleaned = reasoning_effort.strip().lower()
    return cleaned or None


def _is_deepseek_tier(tier: ModelTierConfig) -> bool:
    model_low = (tier.model or "").strip().lower()
    endpoint_low = (tier.endpoint or "").strip().lower()
    return "deepseek" in model_low or "deepseek.com" in endpoint_low


def _supports_gemini_thinking_level(model: str) -> bool:
    model_low = (model or "").strip().lower()
    return not model_low.startswith(("gemini-1.", "gemini-2."))


def _safe_parse_json_obj(raw: str) -> dict[str, Any]:
    if not raw or not raw.strip():
        return {}
    try:
        parsed = json.loads(raw)
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _normalize_message_images(msg: dict[str, Any]) -> list[dict[str, str]]:
    """Extract validated `{mime_type, data_b64}` image dicts attached to a message."""
    raw = msg.get("images")
    if not isinstance(raw, list) or not raw:
        return []
    out: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        mime = str(item.get("mime_type") or "").strip()
        b64 = str(item.get("data_b64") or "").strip()
        if mime and b64:
            out.append({"mime_type": mime, "data_b64": b64})
    return out


def _normalize_message_videos(msg: dict[str, Any]) -> list[dict[str, str]]:
    """Extract validated `{file_uri, start_offset, end_offset}` video dicts attached to a message."""
    raw = msg.get("videos")
    if not isinstance(raw, list) or not raw:
        return []
    out: list[dict[str, str]] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        uri = str(item.get("file_uri") or item.get("uri") or "").strip()
        if not uri:
            continue
        entry: dict[str, str] = {"file_uri": uri}
        st = str(item.get("start_offset") or "").strip()
        en = str(item.get("end_offset") or "").strip()
        if st:
            entry["start_offset"] = st
        if en:
            entry["end_offset"] = en
        out.append(entry)
    return out


def _to_openai_messages(
    system_prompt: str,
    messages: list[dict[str, Any]],
    *,
    supports_developer_role: bool = False,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if system_prompt:
        sys_role = "developer" if supports_developer_role else "system"
        out.append({"role": sys_role, "content": system_prompt})
    for msg in messages:
        role = msg["role"]
        if role == "tool":
            tool_msg: dict[str, Any] = {
                "role": "tool",
                "tool_call_id": msg["tool_call_id"],
                "content": str(msg.get("content", "")),
            }
            if msg.get("name"):
                tool_msg["name"] = str(msg["name"])
            out.append(tool_msg)
        elif role == "assistant" and msg.get("tool_calls"):
            formatted_calls = [
                {
                    "id": tc["id"],
                    "type": "function",
                    "function": {
                        "name": tc["name"],
                        "arguments": json.dumps(tc.get("arguments", {})),
                    },
                }
                for tc in msg["tool_calls"]
            ]
            assistant_msg: dict[str, Any] = {
                "role": "assistant",
                "content": msg.get("content") or None,
                "tool_calls": formatted_calls,
            }
            reasoning = msg.get("reasoning_content")
            if isinstance(reasoning, str) and reasoning:
                assistant_msg["reasoning_content"] = reasoning
            out.append(assistant_msg)
        else:
            images = _normalize_message_images(msg)
            text = str(msg.get("content", ""))
            if role == "user" and images:
                parts: list[dict[str, Any]] = []
                if text:
                    parts.append({"type": "text", "text": text})
                for img in images:
                    parts.append(
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{img['mime_type']};base64,{img['data_b64']}",
                                "detail": "auto",
                            },
                        }
                    )
                out.append({"role": role, "content": parts})
            else:
                out.append({"role": role, "content": text})
    return out


def _sanitize_tool_parameters(
    params: dict[str, Any],
    *,
    strip_empty_required: bool = False,
) -> dict[str, Any]:
    if not strip_empty_required or not isinstance(params, dict):
        return params
    cleaned = dict(params)
    if "required" in cleaned and isinstance(cleaned["required"], list) and len(cleaned["required"]) == 0:
        cleaned.pop("required", None)
    return cleaned


def _to_openai_tools(
    tools: list[dict[str, Any]],
    *,
    strip_empty_required: bool = False,
) -> list[dict[str, Any]]:
    return [
        {
            "type": "function",
            "function": {
                "name": tool["name"],
                "description": tool["description"],
                "parameters": _sanitize_tool_parameters(
                    tool["parameters"],
                    strip_empty_required=strip_empty_required,
                ),
            },
        }
        for tool in tools
    ]


def _attach_anthropic_cache_control(msg: dict[str, Any]) -> None:
    """Attach `cache_control: {'type': 'ephemeral'}` onto the last block of an Anthropic message."""
    content = msg.get("content")
    if isinstance(content, str):
        msg["content"] = [
            {
                "type": "text",
                "text": content,
                "cache_control": {"type": "ephemeral"},
            }
        ]
    elif isinstance(content, list) and content:
        last_block = dict(content[-1])
        last_block["cache_control"] = {"type": "ephemeral"}
        msg["content"] = [*content[:-1], last_block]


def _to_anthropic_messages(
    messages: list[dict[str, Any]],
    *,
    history_cache_index: int | None = None,
) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    out_index_by_input: dict[int, int] = {}

    for in_idx, msg in enumerate(messages):
        role = msg["role"]
        if role == "tool":
            block = {
                "type": "tool_result",
                "tool_use_id": msg["tool_call_id"],
                "content": str(msg.get("content", "")),
            }
            if out and out[-1]["role"] == "user" and isinstance(out[-1]["content"], list):
                out[-1]["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
            out_index_by_input[in_idx] = len(out) - 1
        elif role == "assistant" and (msg.get("tool_calls") or msg.get("raw_assistant_blocks")):
            raw_blocks = msg.get("raw_assistant_blocks")
            if isinstance(raw_blocks, (list, tuple)) and raw_blocks:
                # Replay signed thinking / redacted_thinking / text / tool_use blocks verbatim.
                blocks: list[dict[str, Any]] = [
                    dict(b) for b in raw_blocks if isinstance(b, dict) and b.get("type")
                ]
                has_tool_use = any(b.get("type") == "tool_use" for b in blocks)
                if not has_tool_use and msg.get("tool_calls"):
                    for tc in msg["tool_calls"]:
                        blocks.append(
                            {
                                "type": "tool_use",
                                "id": tc["id"],
                                "name": tc["name"],
                                "input": tc.get("arguments", {}),
                            }
                        )
                out.append({"role": "assistant", "content": blocks})
            else:
                blocks = []
                if msg.get("content"):
                    blocks.append({"type": "text", "text": str(msg["content"])})
                for tc in msg["tool_calls"]:
                    blocks.append(
                        {
                            "type": "tool_use",
                            "id": tc["id"],
                            "name": tc["name"],
                            "input": tc.get("arguments", {}),
                        }
                    )
                out.append({"role": "assistant", "content": blocks})
            out_index_by_input[in_idx] = len(out) - 1
        else:
            images = _normalize_message_images(msg)
            text = str(msg.get("content", ""))
            if role == "user" and images:
                blocks = []
                for img in images:
                    blocks.append(
                        {
                            "type": "image",
                            "source": {
                                "type": "base64",
                                "media_type": img["mime_type"],
                                "data": img["data_b64"],
                            },
                        }
                    )
                if text:
                    blocks.append({"type": "text", "text": text})
                if (
                    out
                    and out[-1]["role"] == "user"
                    and isinstance(out[-1]["content"], list)
                    and any(b.get("type") == "tool_result" for b in out[-1]["content"])
                ):
                    out[-1]["content"] = list(out[-1]["content"]) + blocks
                else:
                    out.append({"role": role, "content": blocks})
            elif (
                role == "user"
                and out
                and out[-1]["role"] == "user"
                and isinstance(out[-1]["content"], list)
                and any(b.get("type") == "tool_result" for b in out[-1]["content"])
            ):
                # Merge Block 4 trailing user notices onto preceding tool_result turn.
                out[-1]["content"].append({"type": "text", "text": text})
            else:
                out.append({"role": role, "content": text})
            out_index_by_input[in_idx] = len(out) - 1

    if history_cache_index is not None and history_cache_index in out_index_by_input:
        target_out_idx = out_index_by_input[history_cache_index]
        if 0 <= target_out_idx < len(out):
            _attach_anthropic_cache_control(out[target_out_idx])
    return out


def _to_anthropic_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "name": tool["name"],
            "description": tool["description"],
            "input_schema": tool["parameters"],
        }
        for tool in tools
    ]


def _resolve_gemini_stream_url(endpoint: str, model: str) -> str:
    """Build a native Google AI Studio `:streamGenerateContent?alt=sse` URL.

    Accepts:
    - Base URL: `https://generativelanguage.googleapis.com/v1beta/models`
    - Template URL: `https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse`
    - Concrete URL: `https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent`
    """
    url = endpoint.strip()
    if "{model}" in url:
        url = url.replace("{model}", model)
    elif ":streamGenerateContent" not in url and ":generateContent" not in url:
        url = f"{url.rstrip('/')}/{model}:streamGenerateContent"
    if "alt=sse" not in url:
        sep = "&" if "?" in url else "?"
        url = f"{url}{sep}alt=sse"
    return url


GEMINI_SKIP_THOUGHT_SIGNATURE = "skip_thought_signature_validator"


def _to_gemini_contents(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg["role"]
        if role == "tool":
            raw_content = str(msg.get("content", ""))
            try:
                parsed = json.loads(raw_content)
                response_obj = parsed if isinstance(parsed, dict) else {"result": parsed}
            except ValueError:
                response_obj = {"result": raw_content}
            part = {
                "functionResponse": {
                    "name": str(msg.get("name") or "tool"),
                    "response": response_obj,
                }
            }
            if (
                out
                and out[-1]["role"] == "user"
                and all("functionResponse" in p for p in out[-1]["parts"])
            ):
                out[-1]["parts"].append(part)
            else:
                out.append({"role": "user", "parts": [part]})
        elif role == "assistant":
            parts: list[dict[str, Any]] = []
            if msg.get("content"):
                parts.append({"text": str(msg["content"])})
            msg_tool_calls = list(msg.get("tool_calls") or [])
            has_real_sig = any(
                isinstance(tc.get("thought_signature"), str) and bool(tc.get("thought_signature"))
                for tc in msg_tool_calls
            )
            for tc in msg_tool_calls:
                fc_part: dict[str, Any] = {
                    "functionCall": {
                        "name": tc["name"],
                        "args": tc.get("arguments", {}),
                    }
                }
                sig = tc.get("thought_signature")
                if isinstance(sig, str) and sig:
                    fc_part["thoughtSignature"] = sig
                elif not has_real_sig:
                    # Official Google Gemini escape hatch for cross-provider / unsigned function calls
                    # (e.g. DeepSeek/OpenRouter/local calling `watch_youtube` before handing off to Gemini).
                    fc_part["thoughtSignature"] = GEMINI_SKIP_THOUGHT_SIGNATURE
                parts.append(fc_part)
            if parts:
                out.append({"role": "model", "parts": parts})
        else:
            images = _normalize_message_images(msg)
            videos = _normalize_message_videos(msg)
            text = str(msg.get("content", ""))
            new_parts: list[dict[str, Any]] = []
            if images or videos:
                if text:
                    new_parts.append({"text": text})
                for img in images:
                    new_parts.append(
                        {
                            "inlineData": {
                                "mimeType": img["mime_type"],
                                "data": img["data_b64"],
                            }
                        }
                    )
                for vid in videos:
                    vpart: dict[str, Any] = {
                        "file_data": {
                            "file_uri": vid["file_uri"],
                        }
                    }
                    vm: dict[str, str] = {}
                    if vid.get("start_offset"):
                        vm["startOffset"] = vid["start_offset"]
                    if vid.get("end_offset"):
                        vm["endOffset"] = vid["end_offset"]
                    if vm:
                        vpart["video_metadata"] = vm
                    new_parts.append(vpart)
            else:
                new_parts.append({"text": text})

            if (
                out
                and out[-1]["role"] == "user"
                and any("functionResponse" in p for p in out[-1]["parts"])
            ):
                # Keep strict user/model alternation when Block 4 notices follow functionResponse.
                out[-1]["parts"].extend(new_parts)
            else:
                out.append({"role": "user", "parts": new_parts})
    return out


def _to_gemini_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "functionDeclarations": [
                {
                    "name": tool["name"],
                    "description": tool["description"],
                    "parameters": tool["parameters"],
                }
                for tool in tools
            ]
        }
    ]


def _collect_history_tool_stubs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build minimal stub declarations for tools already invoked in `messages`.

    Used on forced final-reply rounds (`tools=None`) when prior tool calls sit in
    history so providers like DeepSeek and Gemini keep their tool parser bound
    with `tool_choice='none'` / `mode='NONE'` instead of leaking raw DSML markup
    or returning an empty body.
    """
    seen: list[str] = []
    for msg in messages:
        if msg.get("role") == "assistant":
            for tc in msg.get("tool_calls") or []:
                name = str(tc.get("name") or "").strip()
                if name and name not in seen:
                    seen.append(name)
        elif msg.get("role") == "tool":
            name = str(msg.get("name") or "").strip()
            if name and name not in seen:
                seen.append(name)
    return [
        {
            "name": name,
            "description": "Tool disabled for this final reply round.",
            "parameters": {"type": "object", "properties": {}},
        }
        for name in seen
    ]


DEFAULT_VIDEO_READ_TIMEOUT_SECONDS: float = 300.0


class LLMClient:
    """Provider-agnostic streaming client backed by httpx."""

    def __init__(
        self,
        *,
        http_client: httpx.Client | None = None,
        timeout: float = 120.0,
        video_read_timeout: float = DEFAULT_VIDEO_READ_TIMEOUT_SECONDS,
    ) -> None:
        self._external_client = http_client
        self._timeout = timeout
        self._video_read_timeout = video_read_timeout

    def _get_client(self, *, read_timeout: float | None = None) -> tuple[httpx.Client, bool]:
        if self._external_client is not None:
            return self._external_client, False
        if read_timeout is not None:
            eff_read = max(float(self._timeout), float(read_timeout))
            return httpx.Client(timeout=httpx.Timeout(self._timeout, read=eff_read)), True
        return httpx.Client(timeout=self._timeout), True

    def stream_chat(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        include_thoughts: bool = False,
        prompt_cache_key: str | None = None,
        history_cache_index: int | None = None,
        cache_system: bool = False,
    ) -> Iterator[StreamChunk]:
        has_images = False
        for msg in messages:
            imgs = _normalize_message_images(msg)
            if not imgs:
                continue
            has_images = True
            if msg.get("role") != "user":
                raise LLMError(
                    f"Image attachments are only supported on 'user' messages "
                    f"(got role={msg.get('role')!r}).",
                    category=ERROR_BAD_REQUEST,
                    provider=tier.provider,
                )
        if has_images and not tier.supports_vision:
            raise LLMError(
                f"Model tier {tier.chip_id!r} ({tier.model}) does not have "
                "supports_vision enabled; refusing to send image attachments.",
                category=ERROR_BAD_REQUEST,
                provider=tier.provider,
            )

        if tier.provider == "openai_compatible":
            yield from self._stream_openai(
                tier,
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                include_thoughts=include_thoughts,
                prompt_cache_key=prompt_cache_key,
            )
        elif tier.provider == "anthropic":
            yield from self._stream_anthropic(
                tier,
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                include_thoughts=include_thoughts,
                prompt_cache_key=prompt_cache_key,
                history_cache_index=history_cache_index,
                cache_system=cache_system,
            )
        elif tier.provider == "gemini":
            yield from self._stream_gemini(
                tier,
                system_prompt=system_prompt,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_tokens=max_tokens,
                temperature=temperature,
                reasoning_effort=reasoning_effort,
                include_thoughts=include_thoughts,
            )
        else:
            raise LLMError(
                f"unsupported provider: {tier.provider!r}",
                category=ERROR_BAD_REQUEST,
                provider=tier.provider,
            )

    def complete(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        reasoning_effort: str | None = None,
        include_thoughts: bool = False,
        prompt_cache_key: str | None = None,
        history_cache_index: int | None = None,
        cache_system: bool = False,
    ) -> CompletionResult:
        parts: list[str] = []
        thought_parts: list[str] = []
        done_chunk: StreamChunk | None = None
        stream_kwargs: dict[str, Any] = {
            "system_prompt": system_prompt,
            "messages": messages,
            "tools": tools,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }
        if tool_choice is not None:
            stream_kwargs["tool_choice"] = tool_choice
        if reasoning_effort is not None:
            stream_kwargs["reasoning_effort"] = reasoning_effort
        if include_thoughts:
            stream_kwargs["include_thoughts"] = True
        if prompt_cache_key is not None:
            stream_kwargs["prompt_cache_key"] = prompt_cache_key
        if history_cache_index is not None:
            stream_kwargs["history_cache_index"] = history_cache_index
        if cache_system:
            stream_kwargs["cache_system"] = True
        for chunk in self.stream_chat(tier, **stream_kwargs):
            if chunk.kind == "text":
                parts.append(chunk.text)
            elif chunk.kind == "thought":
                thought_parts.append(chunk.text)
            elif chunk.kind == "done":
                done_chunk = chunk

        reasoning = "".join(thought_parts)
        eff_temp = float(temperature if temperature is not None else tier.temperature)
        if done_chunk is None:
            return CompletionResult(
                content="".join(parts),
                tool_calls=(),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=0,
                completion_tokens=0,
                finish_reason="missing_done_chunk",
                reasoning_content=reasoning,
                effective_temperature=eff_temp,
            )

        return CompletionResult(
            content="".join(parts),
            tool_calls=done_chunk.tool_calls,
            chip_id=tier.chip_id,
            model=done_chunk.model or tier.model,
            endpoint=done_chunk.endpoint or tier.endpoint,
            prompt_tokens=done_chunk.prompt_tokens,
            completion_tokens=done_chunk.completion_tokens,
            thinking_tokens=done_chunk.thinking_tokens,
            finish_reason=done_chunk.finish_reason,
            reasoning_content=reasoning,
            cache_read_tokens=done_chunk.cache_read_tokens,
            cache_creation_tokens=done_chunk.cache_creation_tokens,
            uncached_input_tokens=done_chunk.uncached_input_tokens,
            cache_reporting_status=done_chunk.cache_reporting_status,
            raw_assistant_blocks=done_chunk.raw_assistant_blocks,
            effective_temperature=(
                done_chunk.effective_temperature
                if done_chunk.effective_temperature is not None
                else eff_temp
            ),
        )

    def _stream_openai(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | None = None,
        max_tokens: int | None,
        temperature: float | None,
        reasoning_effort: str | None = None,
        include_thoughts: bool = False,
        prompt_cache_key: str | None = None,
    ) -> Iterator[StreamChunk]:
        headers = {"Content-Type": "application/json"}
        api_key = tier.resolve_api_key()
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        eff_temp = float(temperature if temperature is not None else tier.temperature)
        payload: dict[str, Any] = {
            "model": tier.model,
            "messages": _to_openai_messages(
                system_prompt,
                messages,
                supports_developer_role=tier.supports_developer_role,
            ),
            "max_tokens": max_tokens if max_tokens is not None else tier.max_tokens,
            "temperature": eff_temp,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tier.send_prompt_cache_key and prompt_cache_key:
            payload["prompt_cache_key"] = str(prompt_cache_key)
        effort = _normalize_reasoning_effort(reasoning_effort)
        if effort and _is_deepseek_tier(tier):
            payload["reasoning_effort"] = effort
        if tools:
            payload["tools"] = _to_openai_tools(
                tools,
                strip_empty_required=tier.strip_empty_required,
            )
            if tool_choice:
                payload["tool_choice"] = tool_choice
        else:
            history_stubs = _collect_history_tool_stubs(messages)
            if history_stubs:
                payload["tools"] = _to_openai_tools(
                    history_stubs,
                    strip_empty_required=tier.strip_empty_required,
                )
                payload["tool_choice"] = "none"

        actual_model = tier.model
        prompt_tokens = 0
        completion_tokens = 0
        thinking_tokens = 0
        cache_read_tokens: int | None = None
        cache_creation_tokens: int | None = None
        uncached_input_tokens: int | None = None
        actual_finish_reason = ""
        tool_acc: dict[int, dict[str, str]] = {}

        has_videos = any(_normalize_message_videos(m) for m in messages)
        client, should_close = self._get_client(
            read_timeout=self._video_read_timeout if has_videos else None
        )
        try:
            with client.stream("POST", tier.endpoint, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace")
                    raise LLMError(
                        f"OpenAI-compatible endpoint returned HTTP {resp.status_code}: {body[:300]}",
                        category=classify_http_error("openai_compatible", resp.status_code, body),
                        status_code=resp.status_code,
                        provider="openai_compatible",
                    )

                for raw_line in resp.iter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    try:
                        event = json.loads(data_str)
                    except ValueError:
                        continue

                    if isinstance(event.get("model"), str) and event["model"]:
                        actual_model = event["model"]

                    usage = event.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            prompt_tokens = int(usage["prompt_tokens"])
                        if usage.get("completion_tokens") is not None:
                            completion_tokens = int(usage["completion_tokens"])
                        if usage.get("prompt_cache_hit_tokens") is not None:
                            cache_read_tokens = int(usage["prompt_cache_hit_tokens"])
                        else:
                            pt_details = usage.get("prompt_tokens_details")
                            if isinstance(pt_details, dict) and pt_details.get("cached_tokens") is not None:
                                cache_read_tokens = int(pt_details["cached_tokens"])
                        if usage.get("prompt_cache_miss_tokens") is not None:
                            uncached_input_tokens = int(usage["prompt_cache_miss_tokens"])
                        if usage.get("cache_creation_input_tokens") is not None:
                            cache_creation_tokens = int(usage["cache_creation_input_tokens"])

                    choices = event.get("choices") or []
                    if not choices:
                        continue
                    choice0 = choices[0]
                    raw_fr = choice0.get("finish_reason")
                    if isinstance(raw_fr, str) and raw_fr.strip():
                        actual_finish_reason = raw_fr.strip()
                    delta = choice0.get("delta") or {}

                    reasoning = delta.get("reasoning_content") or delta.get("reasoning")
                    if isinstance(reasoning, str) and reasoning:
                        yield StreamChunk(kind="thought", text=reasoning)

                    text = delta.get("content")
                    if isinstance(text, str) and text:
                        yield StreamChunk(kind="text", text=text)

                    for tc_delta in delta.get("tool_calls") or []:
                        idx = int(tc_delta.get("index", 0))
                        entry = tool_acc.setdefault(
                            idx,
                            {"id": f"call_{idx}", "name": "", "arguments": ""},
                        )
                        if tc_delta.get("id"):
                            entry["id"] = str(tc_delta["id"])
                        fn = tc_delta.get("function") or {}
                        if fn.get("name"):
                            entry["name"] += str(fn["name"])
                        if fn.get("arguments"):
                            entry["arguments"] += str(fn["arguments"])
        except httpx.HTTPError as exc:
            raise LLMError(
                f"HTTP error talking to {tier.endpoint}: {exc}",
                category=classify_exception(exc),
                provider="openai_compatible",
            ) from exc
        finally:
            if should_close:
                client.close()

        tool_calls = tuple(
            ToolCall(
                id=entry["id"],
                name=entry["name"],
                arguments=_safe_parse_json_obj(entry["arguments"]),
            )
            for _, entry in sorted(tool_acc.items())
            if entry["name"]
        )
        if uncached_input_tokens is None and cache_read_tokens is not None:
            uncached_input_tokens = max(0, prompt_tokens - cache_read_tokens - (cache_creation_tokens or 0))
        cache_status = _classify_cache_reporting_status(
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=cache_creation_tokens,
            caching_attempted=not _is_local_endpoint(tier.endpoint),
        )
        yield StreamChunk(
            kind="done",
            tool_calls=tool_calls,
            model=actual_model,
            endpoint=tier.endpoint,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thinking_tokens=thinking_tokens,
            finish_reason=actual_finish_reason or "incomplete_stream",
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=cache_creation_tokens,
            uncached_input_tokens=uncached_input_tokens,
            cache_reporting_status=cache_status,
            effective_temperature=eff_temp,
        )

    def _stream_anthropic(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | None = None,
        max_tokens: int | None,
        temperature: float | None,
        reasoning_effort: str | None = None,
        include_thoughts: bool = False,
        prompt_cache_key: str | None = None,
        history_cache_index: int | None = None,
        cache_system: bool = False,
    ) -> Iterator[StreamChunk]:
        headers = {
            "Content-Type": "application/json",
            "anthropic-version": "2023-06-01",
        }
        api_key = tier.resolve_api_key()
        if api_key:
            headers["x-api-key"] = api_key

        eff_temp = float(temperature if temperature is not None else tier.temperature)
        enable_anth_cache = bool(
            tier.send_prompt_cache_key
            or history_cache_index is not None
            or prompt_cache_key
            or cache_system
        )
        system_field: Any
        if enable_anth_cache and system_prompt:
            system_field = [
                {
                    "type": "text",
                    "text": system_prompt,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        else:
            system_field = system_prompt

        payload: dict[str, Any] = {
            "model": tier.model,
            "max_tokens": max_tokens if max_tokens is not None else tier.max_tokens,
            "temperature": eff_temp,
            "system": system_field,
            "messages": _to_anthropic_messages(
                messages,
                history_cache_index=history_cache_index,
            ),
            "stream": True,
        }
        if tools:
            payload["tools"] = _to_anthropic_tools(tools)
            if tool_choice == "none":
                payload["tool_choice"] = {"type": "none"}
            elif tool_choice in ("required", "any"):
                payload["tool_choice"] = {"type": "any"}
        else:
            history_stubs = _collect_history_tool_stubs(messages)
            if history_stubs:
                payload["tools"] = _to_anthropic_tools(history_stubs)
                payload["tool_choice"] = {"type": "none"}

        actual_model = tier.model
        prompt_tokens = 0
        completion_tokens = 0
        thinking_tokens = 0
        cache_read_tokens: int | None = None
        cache_creation_tokens: int | None = None
        uncached_input_tokens: int | None = None
        actual_finish_reason = ""
        tool_acc: dict[int, dict[str, Any]] = {}
        block_acc: dict[int, dict[str, Any]] = {}

        has_videos = any(_normalize_message_videos(m) for m in messages)
        client, should_close = self._get_client(
            read_timeout=self._video_read_timeout if has_videos else None
        )
        try:
            with client.stream("POST", tier.endpoint, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace")
                    raise LLMError(
                        f"Anthropic endpoint returned HTTP {resp.status_code}: {body[:300]}",
                        category=classify_http_error("anthropic", resp.status_code, body),
                        status_code=resp.status_code,
                        provider="anthropic",
                    )

                for raw_line in resp.iter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    try:
                        event = json.loads(data_str)
                    except ValueError:
                        continue

                    etype = event.get("type")
                    if etype == "message_start":
                        msg_obj = event.get("message") or {}
                        if isinstance(msg_obj.get("model"), str) and msg_obj["model"]:
                            actual_model = msg_obj["model"]
                        usage = msg_obj.get("usage") or {}
                        if usage.get("input_tokens") is not None:
                            uncached_input_tokens = int(usage["input_tokens"])
                        if usage.get("cache_read_input_tokens") is not None:
                            cache_read_tokens = int(usage["cache_read_input_tokens"])
                        if usage.get("cache_creation_input_tokens") is not None:
                            cache_creation_tokens = int(usage["cache_creation_input_tokens"])
                        if uncached_input_tokens is not None:
                            prompt_tokens = (
                                uncached_input_tokens
                                + (cache_read_tokens or 0)
                                + (cache_creation_tokens or 0)
                            )
                    elif etype == "content_block_start":
                        idx = int(event.get("index", 0))
                        block = event.get("content_block") or {}
                        btype = str(block.get("type") or "")
                        if btype == "tool_use":
                            tool_acc[idx] = {
                                "id": str(block.get("id", f"toolu_{idx}")),
                                "name": str(block.get("name", "")),
                                "input_json": "",
                                "input_obj": block.get("input")
                                if isinstance(block.get("input"), dict)
                                else {},
                            }
                            block_acc[idx] = {
                                "type": "tool_use",
                                "id": tool_acc[idx]["id"],
                                "name": tool_acc[idx]["name"],
                                "input": dict(tool_acc[idx]["input_obj"]),
                            }
                        elif btype == "thinking":
                            init_thinking = str(block.get("thinking") or "")
                            init_sig = str(block.get("signature") or "")
                            block_acc[idx] = {
                                "type": "thinking",
                                "thinking": init_thinking,
                                "signature": init_sig,
                            }
                            if init_thinking:
                                yield StreamChunk(kind="thought", text=init_thinking)
                        elif btype == "redacted_thinking":
                            block_acc[idx] = {
                                "type": "redacted_thinking",
                                "data": str(block.get("data") or ""),
                            }
                        elif btype == "text":
                            init_text = str(block.get("text") or "")
                            block_acc[idx] = {"type": "text", "text": init_text}
                            if init_text:
                                yield StreamChunk(kind="text", text=init_text)
                    elif etype == "content_block_delta":
                        idx = int(event.get("index", 0))
                        delta = event.get("delta") or {}
                        dtype = delta.get("type")
                        if dtype == "text_delta":
                            text = delta.get("text")
                            if isinstance(text, str) and text:
                                blk = block_acc.setdefault(idx, {"type": "text", "text": ""})
                                if blk.get("type") == "text":
                                    blk["text"] += text
                                yield StreamChunk(kind="text", text=text)
                        elif dtype == "thinking_delta":
                            thinking = delta.get("thinking")
                            if isinstance(thinking, str) and thinking:
                                blk = block_acc.setdefault(
                                    idx,
                                    {"type": "thinking", "thinking": "", "signature": ""},
                                )
                                if blk.get("type") == "thinking":
                                    blk["thinking"] += thinking
                                yield StreamChunk(kind="thought", text=thinking)
                        elif dtype == "signature_delta":
                            sig = delta.get("signature")
                            if isinstance(sig, str) and sig:
                                blk = block_acc.setdefault(
                                    idx,
                                    {"type": "thinking", "thinking": "", "signature": ""},
                                )
                                if blk.get("type") == "thinking":
                                    blk["signature"] = str(blk.get("signature") or "") + sig
                        elif dtype == "input_json_delta" and idx in tool_acc:
                            tool_acc[idx]["input_json"] += str(delta.get("partial_json", ""))
                    elif etype == "message_delta":
                        delta = event.get("delta") or {}
                        raw_sr = delta.get("stop_reason")
                        if isinstance(raw_sr, str) and raw_sr.strip():
                            actual_finish_reason = raw_sr.strip()
                        usage = event.get("usage") or {}
                        if usage.get("output_tokens") is not None:
                            completion_tokens = int(usage["output_tokens"])
        except httpx.HTTPError as exc:
            raise LLMError(
                f"HTTP error talking to {tier.endpoint}: {exc}",
                category=classify_exception(exc),
                provider="anthropic",
            ) from exc
        finally:
            if should_close:
                client.close()

        tool_calls = tuple(
            ToolCall(
                id=entry["id"],
                name=entry["name"],
                arguments=(
                    _safe_parse_json_obj(entry["input_json"])
                    if entry["input_json"].strip()
                    else entry["input_obj"]
                ),
            )
            for _, entry in sorted(tool_acc.items())
            if entry["name"]
        )
        # Finalize reconstructed raw assistant blocks in stream index order for intra-turn replay.
        raw_blocks_list: list[dict[str, Any]] = []
        for idx, blk in sorted(block_acc.items()):
            btype = blk.get("type")
            if btype == "tool_use" and idx in tool_acc:
                entry = tool_acc[idx]
                parsed_args = (
                    _safe_parse_json_obj(entry["input_json"])
                    if entry["input_json"].strip()
                    else entry["input_obj"]
                )
                raw_blocks_list.append(
                    {
                        "type": "tool_use",
                        "id": entry["id"],
                        "name": entry["name"],
                        "input": parsed_args,
                    }
                )
            elif btype == "thinking":
                out_blk: dict[str, Any] = {
                    "type": "thinking",
                    "thinking": str(blk.get("thinking") or ""),
                }
                if blk.get("signature"):
                    out_blk["signature"] = str(blk["signature"])
                raw_blocks_list.append(out_blk)
            elif btype == "redacted_thinking":
                raw_blocks_list.append(
                    {
                        "type": "redacted_thinking",
                        "data": str(blk.get("data") or ""),
                    }
                )
            elif btype == "text" and blk.get("text"):
                raw_blocks_list.append({"type": "text", "text": str(blk["text"])})

        anthropic_caching_attempted = isinstance(payload.get("system"), list)
        cache_status = _classify_cache_reporting_status(
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=cache_creation_tokens,
            caching_attempted=anthropic_caching_attempted,
        )
        yield StreamChunk(
            kind="done",
            tool_calls=tool_calls,
            model=actual_model,
            endpoint=tier.endpoint,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thinking_tokens=thinking_tokens,
            finish_reason=actual_finish_reason or "incomplete_stream",
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=cache_creation_tokens,
            uncached_input_tokens=uncached_input_tokens,
            cache_reporting_status=cache_status,
            raw_assistant_blocks=tuple(raw_blocks_list),
            effective_temperature=eff_temp,
        )

    def _stream_gemini(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        tool_choice: str | None = None,
        max_tokens: int | None,
        temperature: float | None,
        reasoning_effort: str | None = None,
        include_thoughts: bool = False,
    ) -> Iterator[StreamChunk]:
        url = _resolve_gemini_stream_url(tier.endpoint, tier.model)
        headers = {"Content-Type": "application/json"}
        api_key = tier.resolve_api_key()
        if api_key:
            headers["x-goog-api-key"] = api_key

        eff_temp = float(temperature if temperature is not None else tier.temperature)
        generation_config: dict[str, Any] = {
            "maxOutputTokens": max_tokens if max_tokens is not None else tier.max_tokens,
            "temperature": eff_temp,
        }
        effort = _normalize_reasoning_effort(reasoning_effort)
        thinking_cfg: dict[str, Any] = {}
        if effort and _supports_gemini_thinking_level(tier.model):
            thinking_cfg["thinkingLevel"] = effort
        if include_thoughts and not (tier.model or "").strip().lower().startswith("gemini-1."):
            thinking_cfg["includeThoughts"] = True
        if thinking_cfg:
            generation_config["thinkingConfig"] = thinking_cfg

        payload: dict[str, Any] = {
            "contents": _to_gemini_contents(messages),
            "generationConfig": generation_config,
        }
        if system_prompt:
            payload["systemInstruction"] = {"parts": [{"text": system_prompt}]}
        if tools:
            payload["tools"] = _to_gemini_tools(tools)
            if tool_choice == "none":
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}
            elif tool_choice in ("required", "any"):
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "ANY"}}
        else:
            history_stubs = _collect_history_tool_stubs(messages)
            if history_stubs:
                payload["tools"] = _to_gemini_tools(history_stubs)
                payload["toolConfig"] = {"functionCallingConfig": {"mode": "NONE"}}

        actual_model = tier.model
        prompt_tokens = 0
        completion_tokens = 0
        thinking_tokens = 0
        cache_read_tokens: int | None = None
        uncached_input_tokens: int | None = None
        actual_finish_reason = ""
        tool_calls: list[ToolCall] = []

        has_videos = any(_normalize_message_videos(m) for m in messages)
        client, should_close = self._get_client(
            read_timeout=self._video_read_timeout if has_videos else None
        )
        try:
            with client.stream("POST", url, headers=headers, json=payload) as resp:
                if resp.status_code >= 400:
                    body = resp.read().decode("utf-8", errors="replace")
                    raise LLMError(
                        f"Google AI Studio endpoint returned HTTP {resp.status_code}: {body[:300]}",
                        category=classify_http_error("gemini", resp.status_code, body),
                        status_code=resp.status_code,
                        provider="gemini",
                        response_body=body,
                    )

                for raw_line in resp.iter_lines():
                    line = raw_line.strip()
                    if not line or not line.startswith("data:"):
                        continue
                    data_str = line[5:].strip()
                    if not data_str or data_str == "[DONE]":
                        continue
                    try:
                        event = json.loads(data_str)
                    except ValueError:
                        continue

                    if isinstance(event.get("modelVersion"), str) and event["modelVersion"]:
                        actual_model = event["modelVersion"]

                    usage = event.get("usageMetadata")
                    if isinstance(usage, dict):
                        if usage.get("promptTokenCount") is not None:
                            prompt_tokens = int(usage["promptTokenCount"])
                        if usage.get("candidatesTokenCount") is not None:
                            completion_tokens = int(usage["candidatesTokenCount"])
                        if usage.get("thoughtsTokenCount") is not None:
                            thinking_tokens = int(usage["thoughtsTokenCount"])
                        if usage.get("cachedContentTokenCount") is not None:
                            cache_read_tokens = int(usage["cachedContentTokenCount"])

                    candidates = event.get("candidates") or []
                    if not candidates:
                        continue
                    cand0 = candidates[0]
                    raw_gfr = cand0.get("finishReason")
                    if isinstance(raw_gfr, str) and raw_gfr.strip():
                        actual_finish_reason = raw_gfr.strip()
                    content = cand0.get("content") or {}
                    for part in content.get("parts") or []:
                        if not isinstance(part, dict):
                            continue
                        # Never leak Gemini thinking/thought parts into visible text.
                        if part.get("thought") is True:
                            thought_text = part.get("text")
                            if isinstance(thought_text, str) and thought_text:
                                yield StreamChunk(
                                    kind="thought",
                                    text=thought_text,
                                    is_summary=True,
                                )
                            continue
                        text = part.get("text")
                        if isinstance(text, str) and text:
                            yield StreamChunk(kind="text", text=text)
                        fc = part.get("functionCall")
                        if isinstance(fc, dict) and fc.get("name"):
                            args = fc.get("args")
                            thought_sig = (
                                part.get("thoughtSignature")
                                or part.get("thought_signature")
                                or ""
                            )
                            tool_calls.append(
                                ToolCall(
                                    id=f"gemini_call_{len(tool_calls)}",
                                    name=str(fc["name"]),
                                    arguments=args if isinstance(args, dict) else {},
                                    thought_signature=str(thought_sig) if thought_sig else "",
                                )
                            )
        except httpx.HTTPError as exc:
            raise LLMError(
                f"HTTP error talking to {url}: {exc}",
                category=classify_exception(exc),
                provider="gemini",
            ) from exc
        finally:
            if should_close:
                client.close()

        if cache_read_tokens is not None:
            uncached_input_tokens = max(0, prompt_tokens - cache_read_tokens)
        cache_status = _classify_cache_reporting_status(
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=None,
            caching_attempted=True,
        )
        yield StreamChunk(
            kind="done",
            tool_calls=tuple(tool_calls),
            model=actual_model,
            endpoint=url,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            thinking_tokens=thinking_tokens,
            finish_reason=actual_finish_reason or "incomplete_stream",
            cache_read_tokens=cache_read_tokens,
            cache_creation_tokens=None,
            uncached_input_tokens=uncached_input_tokens,
            cache_reporting_status=cache_status,
            effective_temperature=eff_temp,
        )
