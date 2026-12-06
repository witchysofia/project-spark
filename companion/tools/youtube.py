"""Dedicated `watch_youtube` tool routed directly to Google's native Gemini `v1beta` REST API.

Architecture invariants:
- Decoupled from the active chat tier/chip: ALWAYS routes directly to Google Gemini
  (`gemini-3.8-flash` via `GEMINI_API_KEY` + `x-goog-api-key`) using `httpx` (zero
  `yt-dlp`, zero FFmpeg, zero local video downloads, zero OpenAI-compatible wrapper).
- Enforces single public YouTube URL per call, `UrlProvenanceAllowlist`, pre-flight
  `watch_youtube` workload budget + `data/switches/watch_youtube.OFF` kill switch,
  and full `thinking_tokens` debiting & spend telemetry (`operation='watch_youtube'`).
- Defaults to `processing_mode='static'` (`media_resolution='medium'`) for predictable
  coverage and lower cost on short/medium clips, with explicit `processing_mode='agentic'`
  (`POST /v1beta/interactions`) documented for long videos (`>= 20 min` / 1200s) or
  targeted visual lookups.
- Persists every successful Gemini analysis into `data/cache/watch_receipts/` (bounded
  size-capped LRU store, independent of `page_receipts`) with `receipt_kind='gemini_video_analysis'`,
  `question_asked`, `processing_mode`, `clip_window`, `stored_chars`, `total_chars`,
  and SHA-256 hash, and fences returned analysis with `fence_external_data(..., provenance='READ')`.
"""

from __future__ import annotations

import datetime as dt
import os
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import httpx

from companion.config import ModelsConfig
from companion.guards.workload_budgets import check_workload_budget, record_workload_usage
from companion.logging_store import log_companion_event, redact_secrets
from companion.memory.cache_telemetry import record_cache_telemetry_event
from companion.memory.source_receipts import STORE_WATCH, capture_receipt
from companion.security.untrusted import (
    UrlProvenanceAllowlist,
    fence_external_data,
    sanitize_untrusted_text,
)

DEFAULT_YOUTUBE_MODEL = "gemini-3.8-flash"
DEFAULT_GEMINI_API_ROOT = "https://generativelanguage.googleapis.com/v1beta"
DEFAULT_GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
DEFAULT_YOUTUBE_TIMEOUT_SECONDS = 120.0
DEFAULT_YOUTUBE_MAX_CALLS_PER_TURN = 2
MAX_YOUTUBE_QUESTION_CHARS = 1500
DURATION_AGENTIC_THRESHOLD_SECONDS = 1200  # 20 minutes: documented opt-in threshold for `agentic` mode

VALID_PROCESSING_MODES: frozenset[str] = frozenset({"static", "agentic"})
VALID_MEDIA_RESOLUTIONS: dict[str, str] = {
    "low": "MEDIA_RESOLUTION_LOW",
    "medium": "MEDIA_RESOLUTION_MEDIUM",
    "high": "MEDIA_RESOLUTION_HIGH",
}

_YOUTUBE_HOSTS: frozenset[str] = frozenset(
    {
        "youtube.com",
        "www.youtube.com",
        "m.youtube.com",
        "music.youtube.com",
        "youtu.be",
    }
)
_VIDEO_ID_RE = re.compile(r"^[A-Za-z0-9_-]{11}$")
_HTTP_COUNT_RE = re.compile(r"https?://", re.IGNORECASE)
_OFFSET_SECONDS_RE = re.compile(r"^(\d+(?:\.\d+)?)\s*s?$", re.IGNORECASE)
_OFFSET_HMS_RE = re.compile(r"^(?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s?)?$", re.IGNORECASE)
_OFFSET_COLON_RE = re.compile(r"^(\d+):([0-5]?\d)(?::([0-5]?\d(?:\.\d+)?))?$")


@dataclass(frozen=True)
class YouTubeGeminiTarget:
    model: str = DEFAULT_YOUTUBE_MODEL
    api_root: str = DEFAULT_GEMINI_API_ROOT
    api_key_env: str = DEFAULT_GEMINI_API_KEY_ENV

    def resolve_api_key(self) -> str:
        if not self.api_key_env:
            return ""
        return os.environ.get(self.api_key_env, "").strip()


def _extract_gemini_api_root(endpoint: str) -> str:
    clean = (endpoint or "").strip().rstrip("/")
    if not clean:
        return DEFAULT_GEMINI_API_ROOT
    for marker in ("/v1beta/", "/v1/"):
        idx = clean.find(marker)
        if idx != -1:
            return clean[: idx + len(marker) - 1]
    if clean.endswith("/models"):
        return clean[: -len("/models")]
    return clean


def resolve_youtube_gemini_target(models_cfg: ModelsConfig | None = None) -> YouTubeGeminiTarget:
    """Resolve the dedicated Gemini target (`gemini-3.8-flash`) regardless of active chat chip."""
    if models_cfg is not None:
        tiers = getattr(models_cfg, "tiers", {}) or {}
        preferred = tiers.get("premium")
        if preferred is not None and str(getattr(preferred, "provider", "")).strip().lower() == "gemini":
            return YouTubeGeminiTarget(
                model=str(preferred.model or DEFAULT_YOUTUBE_MODEL).strip() or DEFAULT_YOUTUBE_MODEL,
                api_root=_extract_gemini_api_root(str(preferred.endpoint or "")),
                api_key_env=str(preferred.api_key_env or DEFAULT_GEMINI_API_KEY_ENV).strip()
                or DEFAULT_GEMINI_API_KEY_ENV,
            )
        for tier in tiers.values():
            if str(getattr(tier, "provider", "")).strip().lower() == "gemini":
                return YouTubeGeminiTarget(
                    model=str(tier.model or DEFAULT_YOUTUBE_MODEL).strip() or DEFAULT_YOUTUBE_MODEL,
                    api_root=_extract_gemini_api_root(str(tier.endpoint or "")),
                    api_key_env=str(tier.api_key_env or DEFAULT_GEMINI_API_KEY_ENV).strip()
                    or DEFAULT_GEMINI_API_KEY_ENV,
                )
    return YouTubeGeminiTarget()


def parse_youtube_url(raw_url: str) -> tuple[str, str]:
    """Validate and canonicalize a single public YouTube URL into `(canonical_url, video_id)`."""
    text = str(raw_url or "").strip()
    if not text:
        raise ValueError("watch_youtube requires a non-empty public YouTube 'url'")
    if any(ch.isspace() for ch in text) or "," in text or len(_HTTP_COUNT_RE.findall(text)) > 1:
        raise ValueError("watch_youtube supports at most 1 public YouTube URL per request")

    parsed = urlparse(text)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        raise ValueError(f"watch_youtube URL must use https:// or http://, got {scheme!r}")
    host = (parsed.hostname or "").lower()
    if host not in _YOUTUBE_HOSTS:
        raise ValueError(
            f"watch_youtube accepts only public YouTube URLs (youtube.com / youtu.be), got host {host!r}"
        )

    path_parts = [p for p in (parsed.path or "").split("/") if p]
    video_id = ""
    if host == "youtu.be":
        if len(path_parts) >= 1:
            video_id = path_parts[0]
    else:
        if path_parts and path_parts[0] == "playlist":
            raise ValueError("watch_youtube accepts a single video URL, not a playlist-only URL")
        if path_parts and path_parts[0] == "watch":
            qs = parse_qs(parsed.query or "")
            v_vals = qs.get("v") or []
            if v_vals:
                video_id = v_vals[0]
        elif len(path_parts) >= 2 and path_parts[0] in ("shorts", "live", "embed"):
            video_id = path_parts[1]

    if not video_id or not _VIDEO_ID_RE.fullmatch(video_id):
        raise ValueError(
            f"could not extract a valid 11-character YouTube video ID from {text!r}"
        )
    return f"https://www.youtube.com/watch?v={video_id}", video_id


def parse_video_offset_seconds(raw: Any, *, field_name: str) -> tuple[float, str] | None:
    """Parse an optional timestamp offset (`'40s'`, `'1m30s'`, `'02:15'`, or seconds) into `(seconds, '<N>s')`."""
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return None
    if isinstance(raw, bool):
        raise ValueError(f"{field_name} must be a timestamp string or number of seconds")
    if isinstance(raw, (int, float)):
        secs = float(raw)
    else:
        s = str(raw).strip()
        m_sec = _OFFSET_SECONDS_RE.fullmatch(s)
        if m_sec is not None:
            secs = float(m_sec.group(1))
        else:
            m_col = _OFFSET_COLON_RE.fullmatch(s)
            if m_col is not None:
                g1, g2, g3 = m_col.group(1), m_col.group(2), m_col.group(3)
                if g3 is not None:
                    secs = int(g1) * 3600 + int(g2) * 60 + float(g3)
                else:
                    secs = int(g1) * 60 + float(g2)
            else:
                m_hms = _OFFSET_HMS_RE.fullmatch(s)
                if m_hms is not None and any(m_hms.groups()):
                    h = int(m_hms.group(1) or 0)
                    m = int(m_hms.group(2) or 0)
                    sec_part = float(m_hms.group(3) or 0)
                    secs = h * 3600 + m * 60 + sec_part
                else:
                    raise ValueError(
                        f"invalid {field_name} {raw!r}; use formats like '40s', '1m30s', or '02:15'"
                    )
    if secs < 0:
        raise ValueError(f"{field_name} must be >= 0 seconds")
    formatted = f"{int(secs)}s" if secs.is_integer() else f"{secs:.2f}".rstrip("0").rstrip(".") + "s"
    return secs, formatted


def _classify_gemini_youtube_http_error(status_code: int, body: str) -> tuple[str, str]:
    low = (body or "").lower()
    if status_code == 429 or "resource_exhausted" in low or "quota" in low:
        return (
            "quota_exceeded",
            "Gemini API quota or rate limit reached (note: free-tier API keys have an 8-hour/day "
            "YouTube processing limit). Try again later or check Gemini API quota.",
        )
    if status_code in (400, 403, 404) and any(
        tok in low
        for tok in (
            "private",
            "unlisted",
            "unavailable",
            "not found",
            "permission",
            "inaccessible",
            "restricted",
            "cannot access",
            "video",
        )
    ):
        return (
            "video_inaccessible_or_private",
            "YouTube video could not be accessed by Gemini (only public YouTube videos are "
            "supported; private, unlisted, deleted, or age/region-restricted videos will fail).",
        )
    return (
        "gemini_api_error",
        f"Gemini API returned HTTP {status_code}: {redact_secrets(body)[:260]}",
    )


def _extract_interactions_text_and_usage(data: dict[str, Any]) -> tuple[str, dict[str, int]]:
    text_parts: list[str] = []
    steps = data.get("steps")
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, dict):
                continue
            stype = str(step.get("type") or "").strip().lower()
            if stype == "thought":
                continue
            if stype in ("model_output", "output", "message", "text") or not stype:
                content = step.get("content")
                if isinstance(content, list):
                    for block in content:
                        if isinstance(block, dict) and isinstance(block.get("text"), str):
                            if str(block.get("type") or "").lower() != "thought":
                                text_parts.append(block["text"])
                elif isinstance(content, str):
                    text_parts.append(content)
    if not text_parts:
        outputs = data.get("outputs")
        if isinstance(outputs, list):
            for out_item in outputs:
                if isinstance(out_item, dict) and str(out_item.get("type") or "").lower() != "thought":
                    if isinstance(out_item.get("text"), str):
                        text_parts.append(out_item["text"])
    if not text_parts and isinstance(data.get("output_text"), str):
        text_parts.append(data["output_text"])

    usage_raw = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    in_tok = max(0, int(usage_raw.get("total_input_tokens") or usage_raw.get("prompt_tokens") or 0))
    out_tok = max(0, int(usage_raw.get("total_output_tokens") or usage_raw.get("completion_tokens") or 0))
    think_tok = max(0, int(usage_raw.get("total_thought_tokens") or usage_raw.get("thinking_tokens") or 0))
    cached_tok = max(0, int(usage_raw.get("total_cached_tokens") or 0))
    return "\n".join(p.strip() for p in text_parts if p and p.strip()).strip(), {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "cached_tokens": cached_tok,
    }


def _extract_generate_content_text_and_usage(data: dict[str, Any]) -> tuple[str, dict[str, int]]:
    text_parts: list[str] = []
    candidates = data.get("candidates")
    if isinstance(candidates, list) and candidates:
        cand0 = candidates[0] if isinstance(candidates[0], dict) else {}
        content = cand0.get("content") if isinstance(cand0.get("content"), dict) else {}
        for part in content.get("parts") or []:
            if not isinstance(part, dict):
                continue
            if part.get("thought") is True:
                continue
            txt = part.get("text")
            if isinstance(txt, str) and txt.strip():
                text_parts.append(txt.strip())

    usage_raw = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
    in_tok = max(0, int(usage_raw.get("promptTokenCount") or 0))
    out_tok = max(0, int(usage_raw.get("candidatesTokenCount") or 0))
    think_tok = max(0, int(usage_raw.get("thoughtsTokenCount") or 0))
    cached_tok = max(0, int(usage_raw.get("cachedContentTokenCount") or 0))
    return "\n".join(text_parts).strip(), {
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "cached_tokens": cached_tok,
    }


def watch_youtube(
    *,
    url: str,
    question: str,
    processing_mode: str = "static",
    media_resolution: str = "medium",
    start_offset: Any = None,
    end_offset: Any = None,
    models_cfg: ModelsConfig | None = None,
    http_client: httpx.Client | None = None,
    allowlist: UrlProvenanceAllowlist | None = None,
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    session_id: str = "",
    turn_id: str = "",
    timeout_seconds: float = DEFAULT_YOUTUBE_TIMEOUT_SECONDS,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Analyze a single public YouTube video via Gemini (`gemini-3.8-flash`) with zero local download."""
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)

    raw_url = str(url or "").strip()
    try:
        canonical_url, video_id = parse_youtube_url(raw_url)
    except ValueError as exc:
        return {"ok": False, "status": "refused", "error_code": "invalid_url", "error": str(exc)}

    clean_q = " ".join(str(question or "").split()).strip()
    if not clean_q:
        return {
            "ok": False,
            "status": "refused",
            "error_code": "missing_question",
            "error": "watch_youtube requires a non-empty 'question' or analysis prompt",
        }
    if len(clean_q) > MAX_YOUTUBE_QUESTION_CHARS:
        clean_q = clean_q[:MAX_YOUTUBE_QUESTION_CHARS].rstrip()

    # Check URL provenance allowlist against both raw_url (e.g. youtu.be/...) and canonical_url.
    if allowlist is not None:
        ok_raw, reason_raw = allowlist.check_url(raw_url)
        ok_canon, _ = allowlist.check_url(canonical_url)
        if not ok_raw and not ok_canon:
            return {
                "ok": False,
                "status": "refused",
                "error_code": "url_provenance_blocked",
                "url": canonical_url,
                "error": f"url provenance blocked: {reason_raw}",
            }

    try:
        start_parsed = parse_video_offset_seconds(start_offset, field_name="start_offset")
        end_parsed = parse_video_offset_seconds(end_offset, field_name="end_offset")
    except ValueError as exc:
        return {"ok": False, "status": "refused", "error_code": "invalid_offset", "error": str(exc)}

    if start_parsed is not None and end_parsed is not None and end_parsed[0] <= start_parsed[0]:
        return {
            "ok": False,
            "status": "refused",
            "error_code": "invalid_offset",
            "error": f"end_offset ({end_parsed[1]}) must be greater than start_offset ({start_parsed[1]})",
        }

    req_mode = str(processing_mode or "static").strip().lower()
    if req_mode not in VALID_PROCESSING_MODES:
        return {
            "ok": False,
            "status": "refused",
            "error_code": "invalid_processing_mode",
            "error": f"processing_mode must be 'static' or 'agentic', got {processing_mode!r}",
        }
    has_clip = start_parsed is not None or end_parsed is not None
    # Explicit clip windows route via static `:generateContent` video_metadata.
    eff_mode = "static" if has_clip else req_mode

    req_res = str(media_resolution or "medium").strip().lower()
    if req_res not in VALID_MEDIA_RESOLUTIONS:
        req_res = "medium"

    # Pre-flight dedicated `watch_youtube` workload budget & `.OFF` switch check (`0` HTTP calls on halt).
    budget_chk = check_workload_budget(
        "watch_youtube",
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        now_utc=ts_dt,
    )
    if not budget_chk.allowed:
        return {
            "ok": False,
            "status": "refused",
            "error_code": "budget_halted",
            "url": canonical_url,
            "video_id": video_id,
            "switched_off": budget_chk.switched_off,
            "error": f"watch_youtube halted by guardrail: {budget_chk.reason}",
        }

    target = resolve_youtube_gemini_target(models_cfg)
    api_key = target.resolve_api_key()
    if not api_key:
        return {
            "ok": False,
            "status": "error",
            "error_code": "missing_api_key",
            "url": canonical_url,
            "video_id": video_id,
            "error": (
                f"Gemini API key environment variable {target.api_key_env!r} is not set; "
                "cannot run watch_youtube."
            ),
        }

    analysis_prompt = (
        "Watch this public YouTube video carefully and answer the request factually, "
        "noting timestamps where helpful and distinguishing what is directly seen/heard "
        "from what is absent or uncertain.\n\n"
        f"Request: {clean_q}"
    )

    clip_window: dict[str, str] | None = None
    if has_clip:
        clip_window = {}
        if start_parsed is not None:
            clip_window["start_offset"] = start_parsed[1]
        if end_parsed is not None:
            clip_window["end_offset"] = end_parsed[1]

    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    if eff_mode == "agentic":
        endpoint_url = f"{target.api_root}/interactions"
        payload: dict[str, Any] = {
            "model": target.model,
            "input": [
                {
                    "type": "video",
                    "uri": canonical_url,
                    "processing": "agentic",
                },
                {
                    "type": "text",
                    "text": analysis_prompt,
                },
            ],
        }
    else:
        endpoint_url = f"{target.api_root}/models/{target.model}:generateContent"
        video_part: dict[str, Any] = {
            "file_data": {
                "file_uri": canonical_url,
            }
        }
        if clip_window:
            vm: dict[str, Any] = {}
            if "start_offset" in clip_window:
                vm["startOffset"] = clip_window["start_offset"]
            if "end_offset" in clip_window:
                vm["endOffset"] = clip_window["end_offset"]
            video_part["video_metadata"] = vm
        payload = {
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        video_part,
                        {"text": analysis_prompt},
                    ],
                }
            ],
            "generationConfig": {
                "temperature": 0.3,
                "maxOutputTokens": 4096,
                "mediaResolution": VALID_MEDIA_RESOLUTIONS[req_res],
            },
        }

    should_close = http_client is None
    client = http_client if http_client is not None else httpx.Client(timeout=float(timeout_seconds))
    try:
        resp = client.post(endpoint_url, headers=headers, json=payload)
    except httpx.HTTPError as exc:
        log_companion_event(
            category="youtube",
            level="warning",
            message=f"watch_youtube network error for {video_id}: {redact_secrets(str(exc))[:200]}",
            detail={"video_id": video_id, "mode": eff_mode, "endpoint": endpoint_url},
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
        return {
            "ok": False,
            "status": "error",
            "error_code": "network_error",
            "url": canonical_url,
            "video_id": video_id,
            "error": f"watch_youtube HTTP request failed: {redact_secrets(str(exc))[:240]}",
        }
    finally:
        if should_close:
            client.close()

    if resp.status_code >= 400:
        err_code, err_msg = _classify_gemini_youtube_http_error(resp.status_code, resp.text)
        log_companion_event(
            category="youtube",
            level="warning",
            message=f"watch_youtube failed ({err_code}, HTTP {resp.status_code}) for {video_id}",
            detail={
                "video_id": video_id,
                "mode": eff_mode,
                "status_code": resp.status_code,
                "error_code": err_code,
            },
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
        return {
            "ok": False,
            "status": "error",
            "error_code": err_code,
            "http_status": resp.status_code,
            "url": canonical_url,
            "video_id": video_id,
            "error": err_msg,
        }

    try:
        raw_json = resp.json()
    except ValueError as exc:
        return {
            "ok": False,
            "status": "error",
            "error_code": "invalid_json",
            "url": canonical_url,
            "video_id": video_id,
            "error": f"Gemini returned non-JSON response: {exc}",
        }

    if eff_mode == "agentic":
        analysis_raw, usage = _extract_interactions_text_and_usage(raw_json)
    else:
        analysis_raw, usage = _extract_generate_content_text_and_usage(raw_json)

    in_tok = usage["input_tokens"]
    out_tok = usage["output_tokens"]
    think_tok = usage["thinking_tokens"]
    cached_tok = usage["cached_tokens"]

    # Debit dedicated `watch_youtube` budget & log cache/spend telemetry (`operation='watch_youtube'`).
    try:
        record_workload_usage(
            "watch_youtube",
            input_tokens=in_tok,
            output_tokens=out_tok,
            thinking_tokens=think_tok,
            cached_tokens=cached_tok,
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            switches_dir=switches_dir,
            now_utc=ts_dt,
        )
    except Exception:
        pass

    try:
        record_cache_telemetry_event(
            turn_id=turn_id,
            session_id=session_id,
            session_turn_index=0,
            round_index=0,
            chip_id="youtube",
            model=target.model,
            provider="gemini",
            endpoint=endpoint_url,
            prompt_tokens=in_tok,
            completion_tokens=out_tok,
            thinking_tokens=think_tok,
            cache_read_tokens=cached_tok if cached_tok > 0 else None,
            uncached_input_tokens=max(0, in_tok - cached_tok) if cached_tok > 0 else in_tok,
            cache_reporting_status="reported_hit" if cached_tok > 0 else "reported_zero_hit",
            layout_version="tool_subcall",
            operation="watch_youtube",
            stats_dir=stats_dir,
            now_utc=ts_dt,
        )
    except Exception:
        pass

    if not analysis_raw:
        return {
            "ok": False,
            "status": "error",
            "error_code": "empty_analysis",
            "url": canonical_url,
            "video_id": video_id,
            "model": target.model,
            "processing_mode": eff_mode,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "thinking_tokens": think_tok,
            "error": "Gemini returned an empty response for this video.",
        }

    san = sanitize_untrusted_text(analysis_raw)
    san_text = san.text

    receipt_meta: dict[str, Any] | None = None
    if cache_dir is not None:
        try:
            def _on_watch_evict(evs: list[tuple[str, str]]) -> None:
                if library_dir is not None:
                    try:
                        from companion.memory.watching_log import mark_watching_receipts_evicted

                        mark_watching_receipts_evicted(evs, library_dir=library_dir)
                    except Exception:
                        pass

            receipt_meta = capture_receipt(
                store_kind=STORE_WATCH,
                url=canonical_url,
                full_text=san_text,
                title=f"YouTube video {video_id}",
                tool="watch_youtube",
                read_window=(0, len(san_text)) if san_text else None,
                sanitizer_counts={
                    "hidden_stripped_nodes": san.hidden_stripped_nodes,
                    "hidden_stripped_chars": san.hidden_stripped_chars,
                    "invisible_unicode_stripped": san.invisible_unicode_stripped,
                },
                session_id=session_id,
                turn_id=turn_id,
                receipt_kind="gemini_video_analysis",
                extra_meta={
                    "video_id": video_id,
                    "question_asked": clean_q,
                    "processing_mode": eff_mode,
                    "media_resolution": req_res if eff_mode == "static" else "agentic",
                    "clip_window": clip_window,
                    "model": target.model,
                    "input_tokens": in_tok,
                    "output_tokens": out_tok,
                    "thinking_tokens": think_tok,
                },
                cache_dir=cache_dir,
                on_evict=_on_watch_evict,
                now_utc=ts_dt,
            )
        except Exception:
            receipt_meta = None

    extra_attrs: dict[str, str] = {
        "video_id": video_id,
        "processing_mode": eff_mode,
        "model": target.model,
    }
    if receipt_meta is not None:
        extra_attrs["receipt_id"] = str(receipt_meta["receipt_id"])
    fenced_analysis = fence_external_data(
        san_text,
        source="watch_youtube",
        url=canonical_url,
        provenance="READ",
        report=san,
        extra_attrs=extra_attrs,
    )

    coverage_note = (
        "agentic processing inspects selectively — negative claims ('video did not mention X') are coverage-limited"
        if eff_mode == "agentic"
        else (
            f"static clip window {clip_window} — coverage limited to requested clip"
            if clip_window
            else "static 1 FPS pass — derived Gemini analysis of untrusted video, not raw video frames"
        )
    )

    log_companion_event(
        category="youtube",
        level="info",
        message=(
            f"watch_youtube({video_id}, mode={eff_mode}, model={target.model}) "
            f"in={in_tok} out={out_tok} think={think_tok}"
        ),
        detail={
            "turn_id": turn_id,
            "session_id": session_id,
            "video_id": video_id,
            "url": canonical_url,
            "processing_mode": eff_mode,
            "clip_window": clip_window,
            "model": target.model,
            "input_tokens": in_tok,
            "output_tokens": out_tok,
            "thinking_tokens": think_tok,
            "cached_tokens": cached_tok,
            "receipt_id": str(receipt_meta["receipt_id"]) if receipt_meta is not None else "",
        },
        logs_dir=logs_dir,
        now_utc=ts_dt,
    )

    out_payload: dict[str, Any] = {
        "ok": True,
        "status": "ok",
        "url": canonical_url,
        "video_id": video_id,
        "question_asked": clean_q,
        "model": target.model,
        "processing_mode": eff_mode,
        "clip_window": clip_window,
        "coverage_note": coverage_note,
        "input_tokens": in_tok,
        "output_tokens": out_tok,
        "thinking_tokens": think_tok,
        "cached_tokens": cached_tok,
        "total_chars": len(san_text),
        "evidence": "READ",
        "analysis": fenced_analysis,
    }
    if receipt_meta is not None:
        out_payload["receipt_id"] = str(receipt_meta["receipt_id"])
        out_payload["content_sha256"] = str(receipt_meta["sha256"])
        out_payload["stored_chars"] = int(receipt_meta["stored_chars"])
        out_payload["read_ranges"] = list(receipt_meta["read_ranges"])
    return out_payload


WATCH_YOUTUBE_TOOL_SCHEMA: dict[str, Any] = {
    "name": "watch_youtube",
    "description": (
        "Watch and analyze a single public YouTube video using Google Gemini (`gemini-3.8-flash`) "
        "directly via URL (no local download). Primary waking chat only; counts against the "
        "dedicated `watch_youtube` token ceiling and taints the turn like external web reads. "
        "Defaults to `processing_mode='static'` (1 FPS, complete linear pass; best for clips "
        "under ~20 minutes or when checking whether something is absent). Pass "
        "`processing_mode='agentic'` for long videos (>= 20 min) or targeted fast-cut visual lookups "
        "(note: agentic mode zooms selectively, so negative claims are coverage-limited). "
        "Max 1 public YouTube URL per call; private/unlisted videos are not supported."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": (
                    "Single public YouTube video URL (`youtube.com/watch?v=...`, `youtu.be/...`, "
                    "`/shorts/...`, or `/live/...`). Max 1 URL per request."
                ),
            },
            "question": {
                "type": "string",
                "description": "What you want analyzed, summarized, or verified from the video.",
            },
            "processing_mode": {
                "type": "string",
                "enum": ["static", "agentic"],
                "description": (
                    "Optional (default 'static'). Use 'static' for short/medium clips or complete "
                    "passes; use 'agentic' for long videos (>= 20 min) or zooming into fine visual details."
                ),
            },
            "media_resolution": {
                "type": "string",
                "enum": ["low", "medium", "high"],
                "description": "Optional static-mode resolution (default 'medium'; ignored in agentic mode).",
            },
            "start_offset": {
                "type": "string",
                "description": "Optional clip start timestamp (e.g. '40s', '1m30s', '02:15'). Uses static clipping.",
            },
            "end_offset": {
                "type": "string",
                "description": "Optional clip end timestamp (e.g. '120s', '3m00s', '03:00'). Uses static clipping.",
            },
        },
        "required": ["url", "question"],
    },
}


def make_watch_youtube_tool_handler(
    *,
    models_cfg: ModelsConfig | None = None,
    http_client: httpx.Client | None = None,
    allowlist: UrlProvenanceAllowlist | None = None,
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    session_id: str = "",
    turn_id: str = "",
    max_calls_per_turn: int = DEFAULT_YOUTUBE_MAX_CALLS_PER_TURN,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    calls_used = {"count": 0}
    cap = max(1, int(max_calls_per_turn))

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        if calls_used["count"] >= cap:
            return {
                "ok": False,
                "status": "refused",
                "error_code": "per_turn_limit",
                "error": (
                    f"per-turn watch_youtube limit ({cap}) reached; "
                    "use `read_watching_source` to re-read an already captured video analysis receipt"
                ),
            }
        calls_used["count"] += 1
        return watch_youtube(
            url=str(args.get("url") or ""),
            question=str(args.get("question") or ""),
            processing_mode=str(args.get("processing_mode") or "static"),
            media_resolution=str(args.get("media_resolution") or "medium"),
            start_offset=args.get("start_offset"),
            end_offset=args.get("end_offset"),
            models_cfg=models_cfg,
            http_client=http_client,
            allowlist=allowlist,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
            cache_dir=cache_dir,
            library_dir=library_dir,
            session_id=session_id,
            turn_id=turn_id,
            now_utc=now_fn() if now_fn is not None else None,
        )

    return _handler
