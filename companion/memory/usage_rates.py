"""House-wide dated model rate history & usage/cost dashboard aggregation (`sug_c30a8cafd923`).

Design invariants:
- `cache_telemetry.jsonl` stores raw token counts + `operation` + `provider` + `model`
  + `chip_id` + stored `deepseek_peak_window` (`"peak"` | `"off_peak"`). Spend is NEVER
  baked into telemetry logs and is ALWAYS computed dynamically at read time.
- Rate history lives house-wide at `<base_dir>/config/model_rates.json` (`.gitignore`d;
  tracked `config/model_rates.example.json` starts with `"entries": []` — zero hardcoded
  provider prices in code or templates).
- Strictly append-only: adding a new rate with a later `effective_from` never rewrites
  prior entries or earlier historical spend.
- Every rate entry requires a non-empty `note` and `recorded_by`, and appends a
  `rate_table_update` event to `data/changelog.json` (for every enabled resident in
  multi-entity mode, or the active room in single-entity mode).
- Rate lookup keys strictly on `(provider, model)` (chip is display-only grouping).
  Events before the earliest `effective_from` for their `(provider, model)` are reported
  honestly as unpriced (`priced=False`), never silently `$0.00`.
- Peak/off-peak multipliers are applied strictly against the event's stored
  `deepseek_peak_window` flag (never recomputed from current wall-clock or config).
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import threading
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from companion.config import get_base_dir
from companion.guards.workload_budgets import WORKLOAD_BUDGETS, check_workload_budget
from companion.memory.cache_telemetry import load_cache_telemetry_events
from companion.memory.changelog import record_changelog_event, resolve_changelog_path

MODEL_RATES_FILENAME = "model_rates.json"
MODEL_RATES_SCHEMA_VERSION = 1

_RATES_FILE_LOCK = threading.Lock()

VALID_WINDOWS: frozenset[str] = frozenset({"24h", "7d", "30d", "all", "custom"})


def resolve_model_rates_path(rates_path: str | Path | None = None) -> Path:
    """Resolve the house-wide `config/model_rates.json` path (shared across rooms)."""
    if rates_path is not None:
        return Path(rates_path)
    try:
        from django.conf import settings

        if settings.configured and hasattr(settings, "COMPANION_CONFIG_DIR"):
            return Path(settings.COMPANION_CONFIG_DIR) / MODEL_RATES_FILENAME
    except ImportError:
        pass
    return get_base_dir() / "config" / MODEL_RATES_FILENAME


def _parse_utc_timestamp(raw: str | dt.datetime) -> dt.datetime:
    if isinstance(raw, dt.datetime):
        if raw.tzinfo is None:
            return raw.replace(tzinfo=dt.timezone.utc)
        return raw.astimezone(dt.timezone.utc)
    cleaned = str(raw or "").strip()
    if not cleaned:
        raise ValueError("timestamp must be a non-empty ISO 8601 string")
    if len(cleaned) == 10 and cleaned[4:5] == "-" and cleaned[7:8] == "-":
        cleaned = f"{cleaned}T00:00:00+00:00"
    elif cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    parsed = dt.datetime.fromisoformat(cleaned)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    else:
        parsed = parsed.astimezone(dt.timezone.utc)
    return parsed


def _format_utc(ts: dt.datetime) -> str:
    utc_dt = (
        ts.replace(tzinfo=dt.timezone.utc)
        if ts.tzinfo is None
        else ts.astimezone(dt.timezone.utc)
    )
    return utc_dt.strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_nonneg_float(value: Any, *, field_name: str, allow_zero: bool = True) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} must be a valid number") from exc
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite")
    if allow_zero:
        if num < 0.0:
            raise ValueError(f"{field_name} must be >= 0")
    else:
        if num <= 0.0:
            raise ValueError(f"{field_name} must be > 0")
    return num


def _normalize_rate_entry(raw: Mapping[str, Any]) -> dict[str, Any] | None:
    if not isinstance(raw, Mapping):
        return None
    provider = str(raw.get("provider") or "").strip()
    model = str(raw.get("model") or "").strip()
    eff_raw = str(raw.get("effective_from") or "").strip()
    if not provider or not model or not eff_raw:
        return None
    try:
        eff_dt = _parse_utc_timestamp(eff_raw)
        uncached = _validate_nonneg_float(
            raw.get("input_uncached_per_mtok"), field_name="input_uncached_per_mtok"
        )
        cached = _validate_nonneg_float(
            raw.get("input_cached_per_mtok"), field_name="input_cached_per_mtok"
        )
        output = _validate_nonneg_float(
            raw.get("output_per_mtok"), field_name="output_per_mtok"
        )
        cache_write_raw = raw.get("input_cache_write_per_mtok")
        cache_write = (
            None
            if cache_write_raw in (None, "")
            else _validate_nonneg_float(
                cache_write_raw, field_name="input_cache_write_per_mtok"
            )
        )
        audio_in_raw = raw.get("audio_input_per_mtok")
        audio_in = (
            None
            if audio_in_raw in (None, "")
            else _validate_nonneg_float(audio_in_raw, field_name="audio_input_per_mtok")
        )
        audio_out_raw = raw.get("audio_output_per_mtok")
        audio_out = (
            None
            if audio_out_raw in (None, "")
            else _validate_nonneg_float(audio_out_raw, field_name="audio_output_per_mtok")
        )
        brl_raw = raw.get("brl_per_usd")
        brl_per_usd = (
            None
            if brl_raw in (None, "")
            else _validate_nonneg_float(brl_raw, field_name="brl_per_usd", allow_zero=False)
        )
        peak_mult = _validate_nonneg_float(
            raw.get("peak_multiplier", 1.0),
            field_name="peak_multiplier",
            allow_zero=False,
        )
        off_peak_mult = _validate_nonneg_float(
            raw.get("off_peak_multiplier", 1.0),
            field_name="off_peak_multiplier",
            allow_zero=False,
        )
    except ValueError:
        return None

    currency = str(raw.get("currency") or "USD").strip().upper()[:8] or "USD"
    return {
        "rate_id": str(raw.get("rate_id") or "").strip() or f"rate_{uuid.uuid4().hex[:8]}",
        "provider": provider,
        "model": model,
        "effective_from": _format_utc(eff_dt),
        "currency": currency,
        "input_uncached_per_mtok": uncached,
        "input_cached_per_mtok": cached,
        "output_per_mtok": output,
        "input_cache_write_per_mtok": cache_write,
        "audio_input_per_mtok": audio_in,
        "audio_output_per_mtok": audio_out,
        "brl_per_usd": brl_per_usd,
        "peak_multiplier": peak_mult,
        "off_peak_multiplier": off_peak_mult,
        "note": str(raw.get("note") or "").strip(),
        "recorded_by": str(raw.get("recorded_by") or "").strip(),
        "recorded_at_utc": str(raw.get("recorded_at_utc") or "").strip(),
    }


def load_model_rates(rates_path: str | Path | None = None) -> list[dict[str, Any]]:
    """Load all dated rate entries in append order. Missing file returns `[]`."""
    path = resolve_model_rates_path(rates_path)
    if not path.is_file():
        return []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    raw_entries = payload.get("entries") if isinstance(payload, dict) else None
    if not isinstance(raw_entries, list):
        return []
    entries: list[dict[str, Any]] = []
    for item in raw_entries:
        norm = _normalize_rate_entry(item)
        if norm is not None:
            entries.append(norm)
    return entries


def load_brl_per_usd_rate(
    rates_path: str | Path | None = None,
    *,
    rate_entry: Mapping[str, Any] | None = None,
) -> float | None:
    """Return the configured BRL-per-USD billing conversion rate from `model_rates.json`, or None.

    Checks `rate_entry["brl_per_usd"]` first, then top-level `brl_per_usd` in `model_rates.json`.
    Never hardcodes an exchange rate in code.
    """
    if isinstance(rate_entry, Mapping) and rate_entry.get("brl_per_usd") not in (None, ""):
        try:
            return _validate_nonneg_float(
                rate_entry.get("brl_per_usd"),
                field_name="brl_per_usd",
                allow_zero=False,
            )
        except ValueError:
            pass
    path = resolve_model_rates_path(rates_path)
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("brl_per_usd") in (None, ""):
        return None
    try:
        return _validate_nonneg_float(
            payload.get("brl_per_usd"),
            field_name="brl_per_usd",
            allow_zero=False,
        )
    except ValueError:
        return None


def _resolve_target_changelog_paths(
    changelog_paths: Sequence[str | Path] | None = None,
) -> list[Path]:
    if changelog_paths is not None:
        return [Path(p) for p in changelog_paths]
    try:
        from companion.entities import is_multi_entity_mode, list_entities

        if is_multi_entity_mode():
            return [
                ent.data_dir / "changelog.json"
                for ent in list_entities(enabled_only=True)
            ]
    except Exception:
        pass
    return [resolve_changelog_path()]


def append_model_rate_entry(
    *,
    provider: str,
    model: str,
    effective_from: str | dt.datetime,
    input_uncached_per_mtok: float | str,
    input_cached_per_mtok: float | str,
    output_per_mtok: float | str,
    note: str,
    recorded_by: str,
    currency: str = "USD",
    input_cache_write_per_mtok: float | str | None = None,
    audio_input_per_mtok: float | str | None = None,
    audio_output_per_mtok: float | str | None = None,
    brl_per_usd: float | str | None = None,
    peak_multiplier: float | str = 1.0,
    off_peak_multiplier: float | str = 1.0,
    rates_path: str | Path | None = None,
    changelog_paths: Sequence[str | Path] | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append a dated rate entry to `config/model_rates.json` and log to changelog.

    Strictly append-only: existing entries are never edited or deleted.
    Requires non-empty `note` and `recorded_by`.
    """
    clean_provider = str(provider or "").strip()
    clean_model = str(model or "").strip()
    clean_currency = str(currency or "USD").strip().upper()
    clean_note = str(note or "").strip()
    clean_recorded_by = str(recorded_by or "").strip()

    if not clean_provider:
        raise ValueError("provider is required")
    if not clean_model:
        raise ValueError("model is required")
    if not clean_currency or len(clean_currency) > 8:
        raise ValueError("currency must be a 1-8 character code (e.g. USD)")
    if not clean_note:
        raise ValueError("note is required when recording a rate entry")
    if not clean_recorded_by:
        raise ValueError("recorded_by is required when recording a rate entry")

    eff_dt = _parse_utc_timestamp(effective_from)
    eff_iso = _format_utc(eff_dt)

    uncached = _validate_nonneg_float(
        input_uncached_per_mtok, field_name="input_uncached_per_mtok"
    )
    cached = _validate_nonneg_float(
        input_cached_per_mtok, field_name="input_cached_per_mtok"
    )
    output = _validate_nonneg_float(output_per_mtok, field_name="output_per_mtok")
    cache_write = (
        None
        if input_cache_write_per_mtok in (None, "")
        else _validate_nonneg_float(
            input_cache_write_per_mtok, field_name="input_cache_write_per_mtok"
        )
    )
    audio_in = (
        None
        if audio_input_per_mtok in (None, "")
        else _validate_nonneg_float(
            audio_input_per_mtok, field_name="audio_input_per_mtok"
        )
    )
    audio_out = (
        None
        if audio_output_per_mtok in (None, "")
        else _validate_nonneg_float(
            audio_output_per_mtok, field_name="audio_output_per_mtok"
        )
    )
    brl_val = (
        None
        if brl_per_usd in (None, "")
        else _validate_nonneg_float(
            brl_per_usd, field_name="brl_per_usd", allow_zero=False
        )
    )
    peak_mult = _validate_nonneg_float(
        peak_multiplier if peak_multiplier not in (None, "") else 1.0,
        field_name="peak_multiplier",
        allow_zero=False,
    )
    off_peak_mult = _validate_nonneg_float(
        off_peak_multiplier if off_peak_multiplier not in (None, "") else 1.0,
        field_name="off_peak_multiplier",
        allow_zero=False,
    )

    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=dt.timezone.utc)
    else:
        ts = ts.astimezone(dt.timezone.utc)

    entry: dict[str, Any] = {
        "rate_id": f"rate_{uuid.uuid4().hex[:8]}",
        "provider": clean_provider,
        "model": clean_model,
        "effective_from": eff_iso,
        "currency": clean_currency,
        "input_uncached_per_mtok": uncached,
        "input_cached_per_mtok": cached,
        "output_per_mtok": output,
        "input_cache_write_per_mtok": cache_write,
        "audio_input_per_mtok": audio_in,
        "audio_output_per_mtok": audio_out,
        "brl_per_usd": brl_val,
        "peak_multiplier": peak_mult,
        "off_peak_multiplier": off_peak_mult,
        "note": clean_note,
        "recorded_by": clean_recorded_by,
        "recorded_at_utc": _format_utc(ts),
    }

    target_path = resolve_model_rates_path(rates_path)
    with _RATES_FILE_LOCK:
        existing_brl = load_brl_per_usd_rate(target_path)
        existing = load_model_rates(target_path)
        existing.append(entry)
        doc: dict[str, Any] = {
            "schema_version": MODEL_RATES_SCHEMA_VERSION,
            "entries": existing,
        }
        if existing_brl is not None:
            doc["brl_per_usd"] = existing_brl
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_name(f".{target_path.name}.{uuid.uuid4().hex}.tmp")
        tmp_path.write_text(
            json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, target_path)

    # Record auditable changelog entry for every enabled resident (or active room).
    rate_details = [
        f"rate_id: {entry['rate_id']}",
        f"recorded_by: {clean_recorded_by}",
        (
            f"rates ({clean_currency}/1M): in={uncached}, hit={cached}, out={output}"
            + (f", write={cache_write}" if cache_write is not None else "")
            + (f", audio_in={audio_in}" if audio_in is not None else "")
            + (f", audio_out={audio_out}" if audio_out is not None else "")
        ),
        f"multipliers: peak={peak_mult}, off_peak={off_peak_mult}",
        f"note: {clean_note}",
    ]
    for cl_path in _resolve_target_changelog_paths(changelog_paths):
        try:
            record_changelog_event(
                event_id=f"rates:{entry['rate_id']}",
                source="rate_table_update",
                title=(
                    f"Rate table updated: {clean_provider}/{clean_model} "
                    f"(effective {eff_iso})"
                ),
                details=rate_details,
                changelog_path=cl_path,
                now_utc=ts,
            )
        except Exception:
            pass

    return entry


def resolve_effective_rate(
    entries: Sequence[Mapping[str, Any]],
    *,
    provider: str,
    model: str,
    at_utc: dt.datetime | str,
) -> dict[str, Any] | None:
    """Return the rate entry for `(provider, model)` with greatest `effective_from <= at_utc`.

    Ties on identical `effective_from` resolve in favor of the latest appended entry.
    Returns `None` if no entry exists on or before `at_utc` (never defaults to `$0.00`).
    """
    target_provider = str(provider or "").strip().lower()
    target_model = str(model or "").strip().lower()
    if not target_provider or not target_model:
        return None
    try:
        at_dt = _parse_utc_timestamp(at_utc)
    except ValueError:
        return None

    best_key: tuple[dt.datetime, int] | None = None
    best_entry: dict[str, Any] | None = None
    for idx, entry in enumerate(entries):
        if (
            str(entry.get("provider") or "").strip().lower() != target_provider
            or str(entry.get("model") or "").strip().lower() != target_model
        ):
            continue
        try:
            eff_dt = _parse_utc_timestamp(str(entry.get("effective_from") or ""))
        except ValueError:
            continue
        if eff_dt > at_dt:
            continue
        key = (eff_dt, idx)
        if best_key is None or key > best_key:
            best_key = key
            best_entry = dict(entry)
    return best_entry


def compute_event_cost(
    ev: Mapping[str, Any],
    rate: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Compute 3-bucket token cost using the event's stored `deepseek_peak_window`."""
    raw_win = str(ev.get("deepseek_peak_window") or "off_peak").strip().lower()
    peak_window = "peak" if raw_win == "peak" else "off_peak"
    billing_tier = str(ev.get("billing_tier") or "").strip().lower()

    if billing_tier == "free":
        curr = (
            str(rate.get("currency") or "USD").strip().upper() or "USD"
            if isinstance(rate, Mapping)
            else "USD"
        )
        return {
            "priced": True,
            "currency": curr,
            "multiplier": 1.0,
            "peak_window": peak_window,
            "billing_tier": "free",
            "uncached_input_cost": 0.0,
            "audio_input_cost": 0.0,
            "cached_input_cost": 0.0,
            "cache_write_cost": 0.0,
            "output_cost": 0.0,
            "audio_output_cost": 0.0,
            "thinking_cost": 0.0,
            "total_cost": 0.0,
            "rate_id": "free_tier",
        }

    if rate is None:
        return {
            "priced": False,
            "currency": "",
            "multiplier": 1.0,
            "peak_window": peak_window,
            "uncached_input_cost": None,
            "cached_input_cost": None,
            "cache_write_cost": None,
            "output_cost": None,
            "thinking_cost": None,
            "total_cost": None,
            "rate_id": None,
        }

    prompt_tokens = max(0, int(ev.get("prompt_tokens") or 0))
    cache_read = max(0, int(ev.get("cache_read_tokens") or 0))
    cache_write = max(0, int(ev.get("cache_creation_tokens") or 0))
    if ev.get("uncached_input_tokens") is not None:
        uncached_input = max(0, int(ev.get("uncached_input_tokens") or 0))
    else:
        uncached_input = max(0, prompt_tokens - cache_read - cache_write)
    completion = max(0, int(ev.get("completion_tokens") or 0))
    thinking = max(0, int(ev.get("thinking_tokens") or 0))

    mult = (
        float(rate.get("peak_multiplier", 1.0))
        if peak_window == "peak"
        else float(rate.get("off_peak_multiplier", 1.0))
    )

    uncached_rate = float(rate.get("input_uncached_per_mtok", 0.0))
    cached_rate = float(rate.get("input_cached_per_mtok", 0.0))
    output_rate = float(rate.get("output_per_mtok", 0.0))
    raw_write_rate = rate.get("input_cache_write_per_mtok")
    write_rate = (
        float(raw_write_rate) if raw_write_rate is not None else uncached_rate
    )
    raw_audio_in_rate = rate.get("audio_input_per_mtok")
    raw_audio_out_rate = rate.get("audio_output_per_mtok")

    audio_in_cost = 0.0
    if ev.get("audio_input_tokens") is not None and raw_audio_in_rate is not None:
        audio_in_toks = min(uncached_input, max(0, int(ev.get("audio_input_tokens") or 0)))
        text_in_toks = max(0, uncached_input - audio_in_toks)
        audio_in_cost = (audio_in_toks / 1_000_000.0) * float(raw_audio_in_rate) * mult
        uncached_cost = ((text_in_toks / 1_000_000.0) * uncached_rate * mult) + audio_in_cost
    else:
        uncached_cost = (uncached_input / 1_000_000.0) * uncached_rate * mult

    cached_cost = (cache_read / 1_000_000.0) * cached_rate * mult
    cache_write_cost = (cache_write / 1_000_000.0) * write_rate * mult

    audio_out_cost = 0.0
    if ev.get("audio_output_tokens") is not None and raw_audio_out_rate is not None:
        audio_out_toks = min(completion, max(0, int(ev.get("audio_output_tokens") or 0)))
        text_out_toks = max(0, completion - audio_out_toks)
        audio_out_cost = (audio_out_toks / 1_000_000.0) * float(raw_audio_out_rate) * mult
        output_cost = ((text_out_toks / 1_000_000.0) * output_rate * mult) + audio_out_cost
    else:
        output_cost = (completion / 1_000_000.0) * output_rate * mult

    thinking_cost = (thinking / 1_000_000.0) * output_rate * mult
    total_cost = uncached_cost + cached_cost + cache_write_cost + output_cost + thinking_cost

    return {
        "priced": True,
        "currency": str(rate.get("currency") or "USD").strip().upper() or "USD",
        "multiplier": mult,
        "peak_window": peak_window,
        "uncached_input_cost": uncached_cost,
        "audio_input_cost": audio_in_cost,
        "cached_input_cost": cached_cost,
        "cache_write_cost": cache_write_cost,
        "output_cost": output_cost,
        "audio_output_cost": audio_out_cost,
        "thinking_cost": thinking_cost,
        "total_cost": total_cost,
        "rate_id": str(rate.get("rate_id") or ""),
    }


def _resolve_event_operation(ev: Mapping[str, Any]) -> str:
    raw = str(ev.get("operation") or "").strip().lower()
    if raw:
        return raw
    return "chat" if str(ev.get("turn_id") or "").strip() else "unknown"


def _format_currency_totals(spend_map: Mapping[str, float]) -> str:
    if not spend_map:
        return "—"
    parts: list[str] = []
    for curr in sorted(spend_map.keys()):
        val = float(spend_map[curr])
        if curr == "USD":
            parts.append(f"${val:.4f}" if val < 1.0 else f"${val:.2f}")
        else:
            parts.append(f"{val:.4f} {curr}" if val < 1.0 else f"{val:.2f} {curr}")
    return " + ".join(parts)


def _new_bucket() -> dict[str, Any]:
    return {
        "calls": 0,
        "priced_calls": 0,
        "unpriced_calls": 0,
        "prompt_tokens": 0,
        "uncached_input_tokens": 0,
        "cache_read_tokens": 0,
        "cache_creation_tokens": 0,
        "completion_tokens": 0,
        "thinking_tokens": 0,
        "audio_input_tokens": 0,
        "audio_output_tokens": 0,
        "total_tokens": 0,
        "reported_cache_prompt_tokens": 0,
        "reported_cache_read_tokens": 0,
        "spend_by_currency": {},
    }


def _accumulate_bucket(
    bucket: dict[str, Any],
    ev: Mapping[str, Any],
    cost: Mapping[str, Any],
) -> None:
    pt = max(0, int(ev.get("prompt_tokens") or 0))
    cr = max(0, int(ev.get("cache_read_tokens") or 0))
    cc = max(0, int(ev.get("cache_creation_tokens") or 0))
    ui = (
        max(0, int(ev["uncached_input_tokens"]))
        if ev.get("uncached_input_tokens") is not None
        else max(0, pt - cr - cc)
    )
    ct = max(0, int(ev.get("completion_tokens") or 0))
    th = max(0, int(ev.get("thinking_tokens") or 0))

    bucket["calls"] += 1
    bucket["prompt_tokens"] += pt
    bucket["uncached_input_tokens"] += ui
    bucket["cache_read_tokens"] += cr
    bucket["cache_creation_tokens"] += cc
    bucket["completion_tokens"] += ct
    bucket["thinking_tokens"] += th
    bucket["audio_input_tokens"] += max(0, int(ev.get("audio_input_tokens") or 0))
    bucket["audio_output_tokens"] += max(0, int(ev.get("audio_output_tokens") or 0))
    bucket["total_tokens"] += pt + ct + th
    if ev.get("cache_read_tokens") is not None:
        bucket["reported_cache_prompt_tokens"] += pt
        bucket["reported_cache_read_tokens"] += cr

    if cost["priced"]:
        bucket["priced_calls"] += 1
        curr = str(cost["currency"] or "USD")
        spend_map = bucket["spend_by_currency"]
        spend_map[curr] = float(spend_map.get(curr, 0.0)) + float(cost["total_cost"] or 0.0)
    else:
        bucket["unpriced_calls"] += 1


def _finalize_bucket(bucket: dict[str, Any]) -> dict[str, Any]:
    rpt = bucket["reported_cache_prompt_tokens"]
    hit_ratio = (
        round((bucket["reported_cache_read_tokens"] / rpt) * 100.0, 1)
        if rpt > 0
        else None
    )
    spend_rounded = {
        k: round(float(v), 6) for k, v in bucket["spend_by_currency"].items()
    }
    out = dict(bucket)
    out["spend_by_currency"] = spend_rounded
    out["spend_display"] = _format_currency_totals(spend_rounded)
    out["spend_sort_value"] = sum(spend_rounded.values())
    out["cache_hit_pct"] = hit_ratio
    return out


def _lookup_session_titles(turns_db_path: str | Path | None) -> dict[str, str]:
    if not turns_db_path:
        return {}
    p = Path(turns_db_path)
    if not p.is_file():
        return {}
    try:
        import sqlite3

        con = sqlite3.connect(f"file:{p}?mode=ro", uri=True)
        try:
            rows = con.execute("SELECT session_id, title FROM sessions").fetchall()
            return {str(r[0]): str(r[1] or "") for r in rows}
        finally:
            con.close()
    except Exception:
        return {}


def build_usage_dashboard_report(
    *,
    sources: Sequence[Mapping[str, Any]],
    rates_path: str | Path | None = None,
    window: str = "7d",
    start_date: str = "",
    end_date: str = "",
    entity_filter: str = "",
    operation_filter: str = "",
    chip_filter: str = "",
    model_filter: str = "",
    peak_window_filter: str = "",
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Build full filtered usage, spend, active-rate, session, and ceilings report."""
    now = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=dt.timezone.utc)
    else:
        now = now.astimezone(dt.timezone.utc)

    clean_window = str(window or "7d").strip().lower()
    if clean_window not in VALID_WINDOWS:
        clean_window = "7d"

    window_start: dt.datetime | None = None
    window_end: dt.datetime | None = None
    if clean_window == "24h":
        window_start = now - dt.timedelta(hours=24)
    elif clean_window == "7d":
        window_start = now - dt.timedelta(days=7)
    elif clean_window == "30d":
        window_start = now - dt.timedelta(days=30)
    elif clean_window == "custom":
        if str(start_date or "").strip():
            try:
                window_start = _parse_utc_timestamp(start_date)
            except ValueError:
                window_start = None
        if str(end_date or "").strip():
            try:
                raw_end = str(end_date).strip()
                end_dt = _parse_utc_timestamp(raw_end)
                if len(raw_end) == 10:
                    end_dt = end_dt + dt.timedelta(days=1) - dt.timedelta(seconds=1)
                window_end = end_dt
            except ValueError:
                window_end = None

    clean_entity = str(entity_filter or "").strip().lower()
    clean_op = str(operation_filter or "").strip().lower()
    clean_chip = str(chip_filter or "").strip().lower()
    clean_model = str(model_filter or "").strip().lower()
    clean_peak = str(peak_window_filter or "").strip().lower()
    if clean_peak not in ("", "peak", "off_peak"):
        clean_peak = ""

    rate_entries = load_model_rates(rates_path)

    all_operations: set[str] = set()
    all_chips: set[str] = set()
    all_models: set[str] = set()
    observed_pairs: set[tuple[str, str]] = set()
    session_titles_by_entity: dict[str, dict[str, str]] = {}

    raw_annotated: list[dict[str, Any]] = []
    for src in sources:
        slug = str(src.get("slug") or "default").strip().lower() or "default"
        display_name = str(src.get("display_name") or slug).strip()
        stats_dir = src.get("stats_dir")
        turns_db = src.get("turns_db_path")
        session_titles_by_entity[slug] = _lookup_session_titles(turns_db)

        events = load_cache_telemetry_events(stats_dir=stats_dir)
        for ev in events:
            op = _resolve_event_operation(ev)
            chip = str(ev.get("chip_id") or "").strip()
            model = str(ev.get("model") or "").strip()
            provider = str(ev.get("provider") or "").strip()
            all_operations.add(op)
            if chip:
                all_chips.add(chip)
            if model:
                all_models.add(model)
            if provider and model:
                observed_pairs.add((provider, model))
            raw_annotated.append(
                {
                    **ev,
                    "_entity_slug": slug,
                    "_entity_name": display_name,
                    "_operation": op,
                }
            )

    for entry in rate_entries:
        p = str(entry.get("provider") or "").strip()
        m = str(entry.get("model") or "").strip()
        if p and m:
            observed_pairs.add((p, m))

    totals = _new_bucket()
    by_operation: dict[str, dict[str, Any]] = {}
    by_model: dict[tuple[str, str], dict[str, Any]] = {}
    by_chip: dict[str, dict[str, Any]] = {}
    by_peak: dict[str, dict[str, Any]] = {
        "peak": _new_bucket(),
        "off_peak": _new_bucket(),
    }
    by_entity: dict[str, dict[str, Any]] = {}
    by_session: dict[tuple[str, str], dict[str, Any]] = {}

    day_key_utc = now.strftime("%Y-%m-%d")
    month_key_utc = now.strftime("%Y-%m")
    wl_daily_buckets: dict[tuple[str, str], dict[str, Any]] = {}
    wl_monthly_buckets: dict[tuple[str, str], dict[str, Any]] = {}

    for ev in raw_annotated:
        ts_raw = str(ev.get("timestamp_utc") or "").strip()
        try:
            ev_dt = _parse_utc_timestamp(ts_raw)
        except ValueError:
            continue

        e_slug = ev["_entity_slug"]
        op = ev["_operation"]
        provider = str(ev.get("provider") or "").strip()
        model = str(ev.get("model") or "").strip()
        eff_rate = resolve_effective_rate(
            rate_entries,
            provider=provider,
            model=model,
            at_utc=ev_dt,
        )
        cost = compute_event_cost(ev, eff_rate)

        # Accumulate exact UTC day & UTC month spend per workload (unfiltered by dashboard window).
        ev_day = ev_dt.strftime("%Y-%m-%d")
        ev_month = ev_dt.strftime("%Y-%m")
        wl_key_op = "tune" if op == "dreamcycle" else op
        if wl_key_op in WORKLOAD_BUDGETS:
            if ev_month == month_key_utc:
                _accumulate_bucket(
                    wl_monthly_buckets.setdefault((e_slug, wl_key_op), _new_bucket()),
                    ev,
                    cost,
                )
            if ev_day == day_key_utc:
                _accumulate_bucket(
                    wl_daily_buckets.setdefault((e_slug, wl_key_op), _new_bucket()),
                    ev,
                    cost,
                )

        if window_start is not None and ev_dt < window_start:
            continue
        if window_end is not None and ev_dt > window_end:
            continue

        e_name = ev["_entity_name"]
        chip = str(ev.get("chip_id") or "").strip()
        peak_win = (
            "peak"
            if str(ev.get("deepseek_peak_window") or "").strip().lower() == "peak"
            else "off_peak"
        )

        if clean_entity and e_slug != clean_entity:
            continue
        if clean_op and op != clean_op:
            continue
        if clean_chip and chip.lower() != clean_chip:
            continue
        if clean_model and model.lower() != clean_model:
            continue
        if clean_peak and peak_win != clean_peak:
            continue

        _accumulate_bucket(totals, ev, cost)
        _accumulate_bucket(by_operation.setdefault(op, _new_bucket()), ev, cost)
        _accumulate_bucket(
            by_model.setdefault((provider or "(unknown)", model or "(unknown)"), _new_bucket()),
            ev,
            cost,
        )
        _accumulate_bucket(by_chip.setdefault(chip or "(unknown)", _new_bucket()), ev, cost)
        _accumulate_bucket(by_peak[peak_win], ev, cost)

        ent_bucket = by_entity.setdefault(e_slug, {**_new_bucket(), "entity_name": e_name})
        _accumulate_bucket(ent_bucket, ev, cost)

        sid = str(ev.get("session_id") or "").strip()
        if sid:
            s_key = (e_slug, sid)
            s_bucket = by_session.setdefault(
                s_key,
                {
                    **_new_bucket(),
                    "entity_slug": e_slug,
                    "entity_name": e_name,
                    "session_id": sid,
                    "session_title": session_titles_by_entity.get(e_slug, {}).get(sid, ""),
                    "last_ts_utc": ts_raw,
                },
            )
            _accumulate_bucket(s_bucket, ev, cost)
            if ts_raw > s_bucket["last_ts_utc"]:
                s_bucket["last_ts_utc"] = ts_raw

    op_rows = [
        {"operation": op, **_finalize_bucket(b)}
        for op, b in by_operation.items()
    ]
    op_rows.sort(key=lambda r: (-r["spend_sort_value"], -r["total_tokens"], r["operation"]))

    model_rows: list[dict[str, Any]] = []
    for (prov, mod), b in by_model.items():
        fin = _finalize_bucket(b)
        active_rate = resolve_effective_rate(
            rate_entries,
            provider=prov,
            model=mod,
            at_utc=now,
        )
        model_rows.append(
            {
                "provider": prov,
                "model": mod,
                "active_rate": active_rate,
                **fin,
            }
        )
    model_rows.sort(
        key=lambda r: (-r["spend_sort_value"], -r["total_tokens"], r["provider"], r["model"])
    )

    chip_rows = [
        {"chip_id": chip, **_finalize_bucket(b)}
        for chip, b in by_chip.items()
    ]
    chip_rows.sort(key=lambda r: (-r["spend_sort_value"], -r["total_tokens"], r["chip_id"]))

    peak_rows = [
        {"peak_window": pw, **_finalize_bucket(by_peak[pw])}
        for pw in ("peak", "off_peak")
    ]

    entity_rows = [
        {"entity_slug": slug, "entity_name": b["entity_name"], **_finalize_bucket(b)}
        for slug, b in by_entity.items()
    ]
    entity_rows.sort(key=lambda r: (-r["spend_sort_value"], -r["total_tokens"], r["entity_slug"]))

    session_rows = [_finalize_bucket(b) for b in by_session.values()]
    session_rows.sort(
        key=lambda r: (-r["spend_sort_value"], -r["total_tokens"], r["last_ts_utc"])
    )
    session_rows = session_rows[:25]

    # Workload token ceilings (defaults + per-entity overrides) + daily/monthly spend + .OFF switches.
    ceilings_by_entity: list[dict[str, Any]] = []
    for src in sources:
        slug = str(src.get("slug") or "default").strip().lower() or "default"
        if clean_entity and slug != clean_entity:
            continue
        display_name = str(src.get("display_name") or slug).strip()
        stats_dir = src.get("stats_dir")
        switches_dir = src.get("switches_dir")
        items: list[dict[str, Any]] = []
        for wid in sorted(WORKLOAD_BUDGETS.keys()):
            base_def = WORKLOAD_BUDGETS[wid]
            chk = check_workload_budget(
                wid,
                stats_dir=stats_dir,
                switches_dir=switches_dir,
                now_utc=now,
            )
            d_fin = _finalize_bucket(wl_daily_buckets.get((slug, wid), _new_bucket()))
            m_fin = _finalize_bucket(wl_monthly_buckets.get((slug, wid), _new_bucket()))
            is_custom = (
                chk.daily_input_cap != base_def.daily_input_cap
                or chk.daily_output_cap != base_def.daily_output_cap
                or chk.monthly_input_cap != base_def.monthly_input_cap
                or chk.monthly_output_cap != base_def.monthly_output_cap
                or chk.mode != base_def.mode
            )
            items.append(
                {
                    "workload_id": wid,
                    "mode": chk.mode,
                    "is_custom": is_custom,
                    "allowed": chk.allowed,
                    "switched_off": chk.switched_off,
                    "reason": chk.reason,
                    "daily_input_used": chk.daily_input_used,
                    "daily_input_cap": chk.daily_input_cap,
                    "daily_input_pct": chk.daily_input_pct,
                    "daily_output_used": chk.daily_output_used,
                    "daily_output_cap": chk.daily_output_cap,
                    "daily_output_pct": chk.daily_output_pct,
                    "monthly_input_used": chk.monthly_input_used,
                    "monthly_input_cap": chk.monthly_input_cap,
                    "monthly_input_pct": chk.monthly_input_pct,
                    "monthly_output_used": chk.monthly_output_used,
                    "monthly_output_cap": chk.monthly_output_cap,
                    "monthly_output_pct": chk.monthly_output_pct,
                    "daily_spend_display": d_fin["spend_display"],
                    "daily_unpriced_calls": d_fin["unpriced_calls"],
                    "daily_calls": d_fin["calls"],
                    "monthly_spend_display": m_fin["spend_display"],
                    "monthly_unpriced_calls": m_fin["unpriced_calls"],
                    "monthly_calls": m_fin["calls"],
                    "retry_calls_today": chk.retry_calls_today,
                }
            )
        ceilings_by_entity.append(
            {
                "entity_slug": slug,
                "entity_name": display_name,
                "workloads": items,
            }
        )

    return {
        "generated_at_utc": _format_utc(now),
        "rates_path": str(resolve_model_rates_path(rates_path)),
        "filters": {
            "window": clean_window,
            "start_date": str(start_date or "").strip(),
            "end_date": str(end_date or "").strip(),
            "entity": clean_entity,
            "operation": clean_op,
            "chip": clean_chip,
            "model": clean_model,
            "peak_window": clean_peak,
        },
        "filter_options": {
            "entities": [
                {
                    "slug": str(src.get("slug") or "default").strip().lower(),
                    "display_name": str(src.get("display_name") or src.get("slug") or "Room"),
                }
                for src in sources
            ],
            "operations": sorted(all_operations),
            "chips": sorted(all_chips),
            "models": sorted(all_models),
            "known_model_pairs": [
                {"provider": p, "model": m} for p, m in sorted(observed_pairs)
            ],
        },
        "totals": _finalize_bucket(totals),
        "by_operation": op_rows,
        "by_model": model_rows,
        "by_chip": chip_rows,
        "by_peak_window": peak_rows,
        "by_entity": entity_rows,
        "top_sessions": session_rows,
        "ceilings_by_entity": ceilings_by_entity,
        "rate_history": list(reversed(rate_entries)),
    }
