"""Discord doorway usage & spending summary over existing house ledgers.

Reads strictly from:
- `data/stats/workload_budgets.json` (hard daily/monthly token ceilings for `discord_doorway`)
- `data/stats/cache_telemetry.jsonl` (filtered to `operation == "discord_doorway"` or `surface == "discord"`)
- `config/model_rates.json` (dynamic spend lookup; unpriced calls reported honestly, never `$0.00`)

Zero duplicate ledgers, zero message bodies, zero prompts/completions, zero secrets.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from companion.guards.workload_budgets import check_workload_budget
from companion.memory.cache_telemetry import load_cache_telemetry_events
from companion.memory.usage_rates import (
    _format_currency_totals,
    compute_event_cost,
    load_model_rates,
    resolve_effective_rate,
)


def _empty_period_bucket() -> dict[str, Any]:
    return {
        "calls": 0,
        "priced_calls": 0,
        "unpriced_calls": 0,
        "prompt_tokens": 0,
        "uncached_input_tokens": 0,
        "completion_tokens": 0,
        "thinking_tokens": 0,
        "cache_read_tokens": 0,
        "total_tokens": 0,
        "spend_by_currency": {},
        "spend_display": "—",
    }


def _accumulate(bucket: dict[str, Any], ev: dict[str, Any], cost: dict[str, Any]) -> None:
    pt = max(0, int(ev.get("prompt_tokens") or 0))
    ct = max(0, int(ev.get("completion_tokens") or 0))
    th = max(0, int(ev.get("thinking_tokens") or 0))
    cr = max(0, int(ev.get("cache_read_tokens") or 0))
    ui = (
        max(0, int(ev.get("uncached_input_tokens") or 0))
        if ev.get("uncached_input_tokens") is not None
        else max(0, pt - cr)
    )
    bucket["calls"] += 1
    bucket["prompt_tokens"] += pt
    bucket["uncached_input_tokens"] += ui
    bucket["completion_tokens"] += ct
    bucket["thinking_tokens"] += th
    bucket["cache_read_tokens"] += cr
    bucket["total_tokens"] += pt + ct + th
    if cost.get("priced"):
        bucket["priced_calls"] += 1
        curr = str(cost.get("currency") or "USD")
        smap = bucket["spend_by_currency"]
        smap[curr] = round(float(smap.get(curr, 0.0)) + float(cost.get("total_cost") or 0.0), 6)
    else:
        bucket["unpriced_calls"] += 1


def _finalize(bucket: dict[str, Any]) -> dict[str, Any]:
    bucket["spend_display"] = _format_currency_totals(bucket["spend_by_currency"])
    if bucket["unpriced_calls"] > 0 and bucket["priced_calls"] == 0:
        bucket["spend_display"] = "unknown (unpriced)"
    elif bucket["unpriced_calls"] > 0:
        bucket["spend_display"] += f" (+{bucket['unpriced_calls']} unpriced)"
    return bucket


def build_discord_usage_summary(
    *,
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    rates_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Return metadata-only Discord usage, spend, budget remaining, and last wake usage."""
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    day_key = ts_dt.strftime("%Y-%m-%d")
    month_key = ts_dt.strftime("%Y-%m")

    budget = check_workload_budget(
        "discord_doorway",
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        now_utc=ts_dt,
    )
    rate_entries = load_model_rates(rates_path)
    all_events = load_cache_telemetry_events(stats_dir=stats_dir)
    discord_events = [
        ev
        for ev in all_events
        if str(ev.get("operation") or "").strip().lower() == "discord_doorway"
        or str(ev.get("surface") or "").strip().lower() == "discord"
    ]

    today = _empty_period_bucket()
    month = _empty_period_bucket()
    last_wake_usage: dict[str, Any] | None = None

    for ev in discord_events:
        ts_str = str(ev.get("timestamp_utc") or "")
        rate = resolve_effective_rate(
            rate_entries,
            provider=str(ev.get("provider") or ""),
            model=str(ev.get("model") or ""),
            at_utc=ts_str or ts_dt,
        )
        cost = compute_event_cost(ev, rate)
        if ts_str.startswith(month_key):
            _accumulate(month, ev, cost)
        if ts_str.startswith(day_key):
            _accumulate(today, ev, cost)
        last_wake_usage = {
            "timestamp_utc": ts_str,
            "wake_id": str(ev.get("turn_id") or ""),
            "channel_id": str(ev.get("channel_id") or ""),
            "model": str(ev.get("model") or ""),
            "chip_id": str(ev.get("chip_id") or ""),
            "prompt_tokens": max(0, int(ev.get("prompt_tokens") or 0)),
            "completion_tokens": max(0, int(ev.get("completion_tokens") or 0)),
            "thinking_tokens": max(0, int(ev.get("thinking_tokens") or 0)),
            "cache_read_tokens": ev.get("cache_read_tokens"),
            "total_tokens": (
                max(0, int(ev.get("prompt_tokens") or 0))
                + max(0, int(ev.get("completion_tokens") or 0))
                + max(0, int(ev.get("thinking_tokens") or 0))
            ),
            "priced": bool(cost.get("priced")),
            "cost": round(float(cost["total_cost"]), 6) if cost.get("priced") else None,
            "currency": str(cost.get("currency") or "") if cost.get("priced") else "unknown",
            "outcome": str(ev.get("outcome") or ""),
            "usage_known": ev.get("usage_known", True),
        }

    fin_month = _finalize(month)
    fin_today = _finalize(today)
    m_pt = fin_month["prompt_tokens"]
    m_cr = fin_month["cache_read_tokens"]
    cache_hit_pct = round((m_cr / m_pt) * 100.0, 2) if m_pt > 0 else None

    return {
        "ledger_sources": [
            "data/stats/workload_budgets.json",
            "data/stats/cache_telemetry.jsonl",
            "config/model_rates.json",
        ],
        "day_utc": day_key,
        "month_utc": month_key,
        "today_telemetry": fin_today,
        "month_telemetry": fin_month,
        "cache_efficiency": {
            "month_prompt_tokens": m_pt,
            "month_cache_read_tokens": m_cr,
            "month_uncached_input_tokens": fin_month["uncached_input_tokens"],
            "month_thinking_tokens": fin_month["thinking_tokens"],
            "month_completion_tokens": fin_month["completion_tokens"],
            "effective_cache_hit_pct": cache_hit_pct,
            "note": (
                "Measured from cache_telemetry.jsonl (no savings invented when cache_read_tokens=0)."
                if m_pt > 0
                else "No Discord telemetry calls recorded yet; measure after warm wakes."
            ),
        },
        "budget": {
            "workload_id": "discord_doorway",
            "mode": budget.mode,
            "allowed": budget.allowed,
            "switched_off": budget.switched_off,
            "reason": budget.reason,
            "daily_input_used": budget.daily_input_used,
            "daily_input_cap": budget.daily_input_cap,
            "daily_input_remaining": max(0, budget.daily_input_cap - budget.daily_input_used),
            "daily_output_used": budget.daily_output_used,
            "daily_output_cap": budget.daily_output_cap,
            "daily_output_remaining": max(0, budget.daily_output_cap - budget.daily_output_used),
            "monthly_input_used": budget.monthly_input_used,
            "monthly_input_cap": budget.monthly_input_cap,
            "monthly_input_remaining": max(0, budget.monthly_input_cap - budget.monthly_input_used),
            "monthly_output_used": budget.monthly_output_used,
            "monthly_output_cap": budget.monthly_output_cap,
            "monthly_output_remaining": max(0, budget.monthly_output_cap - budget.monthly_output_used),
        },
        "last_wake_usage": last_wake_usage,
    }
