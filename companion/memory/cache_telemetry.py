"""Measure-first provider prompt-cache telemetry (`A0-0` / `sug_d43420f7f590`).

Purely observational instrumentation that records what each LLM provider
actually reports caching—alongside the ordered prompt segment offset map—to
`data/stats/cache_telemetry.jsonl`.

Design & Privacy Guarantees:
- Never reorders, mutates, or injects anything into the model prompt.
- Logs provider-reported cache fields (`cache_read_tokens`,
  `cache_creation_tokens`, `uncached_input_tokens`) and an explicit
  `cache_reporting_status` (`reported_hit` | `reported_zero_hit` |
  `provider_not_reported` | `caching_not_attempted`) so zero-hit turns are
  countably distinct from providers that do not report cache fields.
- Records ordered prompt segments (`name`, `byte_offset`, `byte_len`,
  `est_tokens`, `sha256_prefix`)—NEVER storing raw prompt prose, user messages,
  or diary text—so a cache bust can be attributed to the exact segment offset
  whose hash diverged between consecutive turns or intra-turn rounds.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from companion.memory.stats import resolve_stats_dir

CACHE_TELEMETRY_FILENAME = "cache_telemetry.jsonl"
VALID_CACHE_REPORTING_STATUSES: frozenset[str] = frozenset(
    {
        "reported_hit",
        "reported_zero_hit",
        "provider_not_reported",
        "caching_not_attempted",
    }
)

_TELEMETRY_WRITE_LOCK = threading.Lock()


def resolve_cache_telemetry_path(stats_dir: str | Path | None = None) -> Path:
    return resolve_stats_dir(stats_dir) / CACHE_TELEMETRY_FILENAME


def classify_deepseek_peak_window(now_utc: dt.datetime) -> str:
    """Classify UTC timestamp into DeepSeek `'peak'` vs `'off_peak'` billing window.

    DeepSeek Peak hours: 01:00–04:00 and 06:00–10:00 UTC, Monday–Friday
    (Chinese public holidays are not subtracted here, making this a conservative
    upper bound for peak classification).
    """
    ts_dt = (
        now_utc.replace(tzinfo=dt.timezone.utc)
        if now_utc.tzinfo is None
        else now_utc.astimezone(dt.timezone.utc)
    )
    if ts_dt.weekday() < 5 and (1 <= ts_dt.hour < 4 or 6 <= ts_dt.hour < 10):
        return "peak"
    return "off_peak"


def _estimate_tokens_from_bytes(byte_len: int) -> int:
    if byte_len <= 0:
        return 0
    return max(1, (byte_len + 3) // 4)


def build_prompt_segments(
    named_parts: Sequence[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Build an ordered segment offset & hash-prefix map without storing raw prose."""
    segments: list[dict[str, Any]] = []
    offset = 0
    for raw_name, raw_text in named_parts:
        name = str(raw_name or "").strip()
        text = str(raw_text or "")
        if not name or not text:
            continue
        encoded = text.encode("utf-8")
        blen = len(encoded)
        segments.append(
            {
                "name": name,
                "byte_offset": offset,
                "byte_len": blen,
                "est_tokens": _estimate_tokens_from_bytes(blen),
                "sha256_prefix": hashlib.sha256(encoded).hexdigest()[:8],
            }
        )
        offset += blen
    return segments


def find_first_divergent_segment(
    prev_segments: Sequence[dict[str, Any]],
    curr_segments: Sequence[dict[str, Any]],
) -> dict[str, Any] | None:
    """Return the first ordered segment where name or content hash diverged."""
    limit = min(len(prev_segments), len(curr_segments))
    for idx in range(limit):
        prev_seg = prev_segments[idx]
        curr_seg = curr_segments[idx]
        if (
            prev_seg.get("name") != curr_seg.get("name")
            or prev_seg.get("sha256_prefix") != curr_seg.get("sha256_prefix")
        ):
            return {
                "index": idx,
                "prev_name": prev_seg.get("name", ""),
                "curr_name": curr_seg.get("name", ""),
                "byte_offset": int(curr_seg.get("byte_offset", 0)),
                "prev_sha": prev_seg.get("sha256_prefix", ""),
                "curr_sha": curr_seg.get("sha256_prefix", ""),
            }
    if len(prev_segments) != len(curr_segments):
        extra = curr_segments[limit] if len(curr_segments) > limit else prev_segments[limit]
        return {
            "index": limit,
            "prev_name": prev_segments[limit].get("name", "") if len(prev_segments) > limit else "",
            "curr_name": curr_segments[limit].get("name", "") if len(curr_segments) > limit else "",
            "byte_offset": int(extra.get("byte_offset", 0)),
            "prev_sha": prev_segments[limit].get("sha256_prefix", "") if len(prev_segments) > limit else "",
            "curr_sha": curr_segments[limit].get("sha256_prefix", "") if len(curr_segments) > limit else "",
        }
    return None


def record_cache_telemetry_event(
    *,
    turn_id: str,
    session_id: str,
    session_turn_index: int,
    round_index: int,
    chip_id: str,
    model: str,
    provider: str,
    endpoint: str,
    prompt_tokens: int,
    completion_tokens: int,
    thinking_tokens: int = 0,
    cache_read_tokens: int | None = None,
    cache_creation_tokens: int | None = None,
    uncached_input_tokens: int | None = None,
    cache_reporting_status: str = "provider_not_reported",
    prompt_segments: Sequence[dict[str, Any]] = (),
    layout_version: str = "v1_legacy",
    operation: str = "chat",
    text_input_tokens: int | None = None,
    audio_input_tokens: int | None = None,
    text_output_tokens: int | None = None,
    audio_output_tokens: int | None = None,
    call_id: str = "",
    call_duration_s: float | None = None,
    billing_tier: str = "",
    surface: str = "",
    entity_slug: str = "",
    channel_id: str = "",
    reason: str = "",
    outcome: str = "",
    spoke: bool | None = None,
    reacted: bool | None = None,
    error_code: str = "",
    usage_known: bool | None = None,
    stats_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append one measured cache-telemetry record to `data/stats/cache_telemetry.jsonl`."""
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)

    status = str(cache_reporting_status or "provider_not_reported").strip()
    if status not in VALID_CACHE_REPORTING_STATUSES:
        status = "provider_not_reported"

    pt = max(0, int(prompt_tokens or 0))
    ct = max(0, int(completion_tokens or 0))
    th = max(0, int(thinking_tokens or 0))
    cr = None if cache_read_tokens is None else max(0, int(cache_read_tokens))
    cc = None if cache_creation_tokens is None else max(0, int(cache_creation_tokens))
    ui = None if uncached_input_tokens is None else max(0, int(uncached_input_tokens))

    if ui is None and cr is not None:
        ui = max(0, pt - cr - (cc or 0))

    hit_ratio: float | None = None
    if cr is not None and pt > 0:
        hit_ratio = round(min(1.0, cr / pt), 4)

    segs = [dict(s) for s in prompt_segments]
    total_bytes = sum(int(s.get("byte_len") or 0) for s in segs)

    clean_op = str(operation or "chat").strip().lower() or "chat"
    record: dict[str, Any] = {
        "timestamp_utc": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "operation": clean_op,
        "turn_id": str(turn_id),
        "session_id": str(session_id),
        "session_turn_index": max(0, int(session_turn_index)),
        "round_index": max(0, int(round_index)),
        "layout_version": str(layout_version or "v1_legacy"),
        "chip_id": str(chip_id),
        "model": str(model),
        "provider": str(provider),
        "endpoint": str(endpoint),
        "utc_hour": ts_dt.hour,
        "deepseek_peak_window": classify_deepseek_peak_window(ts_dt),
        "prompt_tokens": pt,
        "cache_read_tokens": cr,
        "cache_creation_tokens": cc,
        "uncached_input_tokens": ui,
        "completion_tokens": ct,
        "thinking_tokens": th,
        "cache_hit_ratio": hit_ratio,
        "cache_reporting_status": status,
        "total_segment_bytes": total_bytes,
        "prompt_segments": segs,
    }
    if text_input_tokens is not None:
        record["text_input_tokens"] = max(0, int(text_input_tokens))
    if audio_input_tokens is not None:
        record["audio_input_tokens"] = max(0, int(audio_input_tokens))
    if text_output_tokens is not None:
        record["text_output_tokens"] = max(0, int(text_output_tokens))
    if audio_output_tokens is not None:
        record["audio_output_tokens"] = max(0, int(audio_output_tokens))
    if call_id:
        record["call_id"] = str(call_id).strip()
    if call_duration_s is not None:
        record["call_duration_s"] = round(max(0.0, float(call_duration_s)), 2)
    clean_billing_tier = str(billing_tier or "").strip().lower()
    if clean_billing_tier in ("free", "paid"):
        record["billing_tier"] = clean_billing_tier
    if surface:
        record["surface"] = str(surface).strip().lower()[:32]
    if entity_slug:
        record["entity_slug"] = str(entity_slug).strip().lower()[:48]
    if channel_id:
        record["channel_id"] = str(channel_id).strip()[:64]
    if reason:
        record["reason"] = str(reason).strip()[:64]
    if outcome:
        record["outcome"] = str(outcome).strip()[:64]
    if spoke is not None:
        record["spoke"] = bool(spoke)
    if reacted is not None:
        record["reacted"] = bool(reacted)
    if error_code:
        record["error_code"] = str(error_code).strip()[:128]
    if usage_known is not None:
        record["usage_known"] = bool(usage_known)

    log_path = resolve_cache_telemetry_path(stats_dir)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _TELEMETRY_WRITE_LOCK:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
    return record


def record_completion_cache_telemetry(
    res: Any,
    *,
    operation: str,
    tier: Any,
    session_id: str = "",
    turn_id: str = "",
    session_turn_index: int = 0,
    round_index: int = 0,
    layout_version: str = "background",
    billing_tier: str = "",
    surface: str = "",
    entity_slug: str = "",
    channel_id: str = "",
    reason: str = "",
    outcome: str = "",
    spoke: bool | None = None,
    reacted: bool | None = None,
    error_code: str = "",
    usage_known: bool | None = None,
    stats_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any] | None:
    """Record cache/token telemetry from any `CompletionResult` without raising."""
    if res is None:
        return None
    try:
        return record_cache_telemetry_event(
            turn_id=str(turn_id or ""),
            session_id=str(session_id or ""),
            session_turn_index=max(0, int(session_turn_index or 0)),
            round_index=max(0, int(round_index or 0)),
            chip_id=str(getattr(res, "chip_id", "") or getattr(tier, "chip_id", "")),
            model=str(getattr(res, "model", "") or getattr(tier, "model", "")),
            provider=str(getattr(tier, "provider", "") or ""),
            endpoint=str(getattr(res, "endpoint", "") or getattr(tier, "endpoint", "")),
            prompt_tokens=int(getattr(res, "prompt_tokens", 0) or 0),
            completion_tokens=int(getattr(res, "completion_tokens", 0) or 0),
            thinking_tokens=int(getattr(res, "thinking_tokens", 0) or 0),
            cache_read_tokens=getattr(res, "cache_read_tokens", None),
            cache_creation_tokens=getattr(res, "cache_creation_tokens", None),
            uncached_input_tokens=getattr(res, "uncached_input_tokens", None),
            cache_reporting_status=str(
                getattr(res, "cache_reporting_status", None) or "provider_not_reported"
            ),
            layout_version=layout_version,
            operation=operation,
            billing_tier=billing_tier,
            surface=surface,
            entity_slug=entity_slug,
            channel_id=channel_id,
            reason=reason,
            outcome=outcome,
            spoke=spoke,
            reacted=reacted,
            error_code=error_code,
            usage_known=usage_known,
            stats_dir=stats_dir,
            now_utc=now_utc,
        )
    except Exception:
        return None


def load_cache_telemetry_events(
    *,
    stats_dir: str | Path | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    log_path = resolve_cache_telemetry_path(stats_dir)
    if not log_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for raw in log_path.read_text(encoding="utf-8").splitlines():
        cleaned = raw.strip()
        if not cleaned:
            continue
        try:
            obj = json.loads(cleaned)
        except ValueError:
            continue
        if isinstance(obj, dict) and "cache_reporting_status" in obj:
            events.append(obj)
    if limit is not None and limit > 0:
        return events[-int(limit) :]
    return events


def summarize_cache_telemetry(
    *,
    stats_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Summarize reported cache hits, reporting status counts, and peak split."""
    events = load_cache_telemetry_events(stats_dir=stats_dir)
    by_status: dict[str, int] = {}
    by_layout: dict[str, dict[str, Any]] = {}
    by_operation: dict[str, dict[str, Any]] = {}
    peak_counts = {"peak": 0, "off_peak": 0}

    for ev in events:
        status = str(ev.get("cache_reporting_status") or "provider_not_reported")
        by_status[status] = by_status.get(status, 0) + 1

        win = str(ev.get("deepseek_peak_window") or "off_peak")
        if win in peak_counts:
            peak_counts[win] += 1

        op_slug = str(ev.get("operation") or ("chat" if ev.get("turn_id") else "unknown")).strip().lower()
        op_bucket = by_operation.setdefault(
            op_slug,
            {
                "calls": 0,
                "prompt_tokens": 0,
                "cache_read_tokens": 0,
                "uncached_input_tokens": 0,
                "completion_tokens": 0,
                "thinking_tokens": 0,
            },
        )
        op_pt = int(ev.get("prompt_tokens") or 0)
        op_cr = int(ev.get("cache_read_tokens") or 0)
        op_ui = (
            int(ev["uncached_input_tokens"])
            if ev.get("uncached_input_tokens") is not None
            else max(0, op_pt - op_cr)
        )
        op_bucket["calls"] += 1
        op_bucket["prompt_tokens"] += op_pt
        op_bucket["cache_read_tokens"] += op_cr
        op_bucket["uncached_input_tokens"] += op_ui
        op_bucket["completion_tokens"] += int(ev.get("completion_tokens") or 0)
        op_bucket["thinking_tokens"] += int(ev.get("thinking_tokens") or 0)

        lv = str(ev.get("layout_version") or "v1_legacy")
        bucket = by_layout.setdefault(
            lv,
            {
                "calls": 0,
                "reported_calls": 0,
                "prompt_tokens": 0,
                "cache_read_tokens": 0,
                "uncached_input_tokens": 0,
                "completion_tokens": 0,
            },
        )
        bucket["calls"] += 1
        bucket["completion_tokens"] += int(ev.get("completion_tokens") or 0)
        if ev.get("cache_read_tokens") is not None:
            bucket["reported_calls"] += 1
            bucket["prompt_tokens"] += int(ev.get("prompt_tokens") or 0)
            bucket["cache_read_tokens"] += int(ev.get("cache_read_tokens") or 0)
            bucket["uncached_input_tokens"] += int(ev.get("uncached_input_tokens") or 0)

    for bucket in by_layout.values():
        pt = bucket["prompt_tokens"]
        bucket["effective_cache_hit_ratio"] = (
            round(bucket["cache_read_tokens"] / pt, 4) if pt > 0 else None
        )

    return {
        "total_calls": len(events),
        "by_status": by_status,
        "peak_window_counts": peak_counts,
        "by_layout": by_layout,
        "by_operation": by_operation,
    }
