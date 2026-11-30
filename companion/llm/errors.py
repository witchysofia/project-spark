"""Provider-agnostic structured LLM error classification."""

from __future__ import annotations

import json
import socket
from typing import Any

import httpx

ERROR_CONTEXT_EXCEEDED = "context_exceeded"
ERROR_RATE_LIMITED = "rate_limited"
ERROR_QUOTA_EXCEEDED = "quota_exceeded"
ERROR_TIMEOUT = "timeout"
ERROR_CREDENTIAL_REJECTED = "credential_rejected"
ERROR_MODEL_NOT_FOUND = "model_not_found"
ERROR_UNREACHABLE = "unreachable"
ERROR_BAD_REQUEST = "bad_request"
ERROR_SERVER_ERROR = "server_error"
ERROR_PROVIDER_ERROR = "provider_error"

ALL_ERROR_CATEGORIES: frozenset[str] = frozenset(
    {
        ERROR_CONTEXT_EXCEEDED,
        ERROR_RATE_LIMITED,
        ERROR_QUOTA_EXCEEDED,
        ERROR_TIMEOUT,
        ERROR_CREDENTIAL_REJECTED,
        ERROR_MODEL_NOT_FOUND,
        ERROR_UNREACHABLE,
        ERROR_BAD_REQUEST,
        ERROR_SERVER_ERROR,
        ERROR_PROVIDER_ERROR,
    }
)

_CONTEXT_MARKERS: tuple[str, ...] = (
    "context_length_exceeded",
    "maximum context length",
    "prompt is too long",
    "input is too long",
    "exceeds the maximum number of tokens",
    "exceeds the maximum token count",
    "token count exceeds",
    "too many input tokens",
    "request too large",
    "context window",
)

_QUOTA_MARKERS: tuple[str, ...] = (
    "insufficient_quota",
    "quota exceeded",
    "exceeded your current quota",
    "credit balance is too low",
    "billing hard limit",
    "insufficient balance",
    "out of credits",
    "payment required",
)

_RATE_LIMIT_MARKERS: tuple[str, ...] = (
    "rate_limit_error",
    "rate_limit_exceeded",
    "rate limit",
    "too many requests",
    "requests per minute",
    "tokens per minute",
)

_CREDENTIAL_MARKERS: tuple[str, ...] = (
    "invalid_api_key",
    "authentication_error",
    "invalid x-api-key",
    "api key not valid",
    "api_key_invalid",
    "permission_denied",
    "unauthorized",
)

_MODEL_NOT_FOUND_MARKERS: tuple[str, ...] = (
    "model_not_found",
    "not_found_error",
    "is not found for api version",
    "does not exist or you do not have access",
    "unknown model",
)


def _extract_error_text(body: str) -> str:
    raw = (body or "").strip()
    if not raw:
        return ""
    parts: list[str] = [raw]
    try:
        parsed = json.loads(raw)
    except ValueError:
        parsed = None
    if isinstance(parsed, dict):
        err: Any = parsed.get("error")
        if isinstance(err, dict):
            for k in ("type", "code", "status", "message"):
                v = err.get(k)
                if isinstance(v, str) and v:
                    parts.append(v)
        elif isinstance(err, str) and err:
            parts.append(err)
        if isinstance(parsed.get("message"), str):
            parts.append(parsed["message"])
    return " ".join(parts).lower()


def classify_http_error(provider: str, status_code: int, body: str) -> str:
    """Map an HTTP status code + provider response body to a canonical `ERROR_*` category."""
    _ = provider
    code = int(status_code)
    hay = _extract_error_text(body)

    if any(m in hay for m in _CONTEXT_MARKERS):
        return ERROR_CONTEXT_EXCEEDED

    if code in (401, 403) or any(m in hay for m in _CREDENTIAL_MARKERS):
        return ERROR_CREDENTIAL_REJECTED

    if code == 402 or any(m in hay for m in _QUOTA_MARKERS):
        return ERROR_QUOTA_EXCEEDED

    if code == 404 or any(m in hay for m in _MODEL_NOT_FOUND_MARKERS):
        return ERROR_MODEL_NOT_FOUND

    if code == 429 or any(m in hay for m in _RATE_LIMIT_MARKERS):
        return ERROR_RATE_LIMITED

    if code in (408, 504):
        return ERROR_TIMEOUT

    if code == 413:
        return ERROR_CONTEXT_EXCEEDED

    if 400 <= code < 500:
        return ERROR_BAD_REQUEST

    if code >= 500:
        return ERROR_SERVER_ERROR

    return ERROR_PROVIDER_ERROR


def classify_exception(exc: BaseException) -> str:
    """Classify any runtime/HTTP/LLM exception into a canonical `ERROR_*` category."""
    existing_cat = getattr(exc, "category", None)
    if isinstance(existing_cat, str) and existing_cat in ALL_ERROR_CATEGORIES:
        return existing_cat

    if isinstance(exc, (httpx.TimeoutException, TimeoutError, socket.timeout)):
        return ERROR_TIMEOUT

    if isinstance(
        exc,
        (
            httpx.ConnectError,
            httpx.NetworkError,
            httpx.RemoteProtocolError,
            ConnectionError,
            OSError,
        ),
    ):
        return ERROR_UNREACHABLE

    hay = str(exc or "").lower()
    if any(m in hay for m in _CONTEXT_MARKERS):
        return ERROR_CONTEXT_EXCEEDED
    if any(m in hay for m in _CREDENTIAL_MARKERS):
        return ERROR_CREDENTIAL_REJECTED
    if any(m in hay for m in _QUOTA_MARKERS):
        return ERROR_QUOTA_EXCEEDED
    if any(m in hay for m in _RATE_LIMIT_MARKERS):
        return ERROR_RATE_LIMITED
    if "timed out" in hay or "timeout" in hay:
        return ERROR_TIMEOUT
    if "connection refused" in hay or "name or service not known" in hay:
        return ERROR_UNREACHABLE
    return ERROR_PROVIDER_ERROR
