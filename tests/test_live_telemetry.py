"""Unit tests for modality-split audio token telemetry and audio rate pricing."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from companion.memory.cache_telemetry import (
    load_cache_telemetry_events,
    record_cache_telemetry_event,
)
from companion.memory.usage_rates import (
    append_model_rate_entry,
    build_usage_dashboard_report,
    compute_event_cost,
    load_model_rates,
    resolve_effective_rate,
)


def test_modality_split_telemetry_and_audio_rate_pricing(tmp_path: Path):
    stats_dir = tmp_path / "stats"
    rates_path = tmp_path / "model_rates.json"
    changelog_path = tmp_path / "changelog.json"
    now = dt.datetime(2026, 12, 14, 1, 0, 0, tzinfo=dt.timezone.utc)

    append_model_rate_entry(
        provider="gemini_live",
        model="gemini-4-live",
        effective_from="2026-12-01T00:00:00Z",
        input_uncached_per_mtok=0.75,
        input_cached_per_mtok=0.10,
        output_per_mtok=4.50,
        audio_input_per_mtok=3.00,
        audio_output_per_mtok=12.00,
        note="Gemini 4 Live standard pricing",
        recorded_by="sofia",
        rates_path=rates_path,
        changelog_paths=[changelog_path],
        now_utc=now,
    )

    ev = record_cache_telemetry_event(
        turn_id="turn_live_1",
        session_id="sess_1",
        session_turn_index=0,
        round_index=0,
        chip_id="live",
        model="gemini-4-live",
        provider="gemini_live",
        endpoint="wss://generativelanguage.googleapis.com/ws/...",
        prompt_tokens=12_000,
        completion_tokens=1_200,
        cache_read_tokens=2_000,
        uncached_input_tokens=10_000,
        cache_reporting_status="reported_hit",
        layout_version="live_v1",
        operation="live_voice_turn",
        text_input_tokens=6_000,
        audio_input_tokens=4_000,
        text_output_tokens=200,
        audio_output_tokens=1_000,
        call_id="call_abc",
        call_duration_s=18.5,
        stats_dir=stats_dir,
        now_utc=now,
    )

    loaded = load_cache_telemetry_events(stats_dir=stats_dir)
    assert len(loaded) == 1
    assert loaded[0]["audio_input_tokens"] == 4_000
    assert loaded[0]["audio_output_tokens"] == 1_000
    assert loaded[0]["call_id"] == "call_abc"

    rates = load_model_rates(rates_path)
    rate = resolve_effective_rate(
        rates, provider="gemini_live", model="gemini-4-live", at_utc=now
    )
    assert rate is not None
    assert rate["audio_input_per_mtok"] == 3.0
    assert rate["audio_output_per_mtok"] == 12.0

    cost = compute_event_cost(ev, rate)
    assert cost["priced"] is True
    # Expected:
    # text_in = 6_000 @ $0.75/1M = $0.0045
    # audio_in = 4_000 @ $3.00/1M = $0.0120
    # cached_in = 2_000 @ $0.10/1M = $0.0002
    # text_out = 200 @ $4.50/1M = $0.0009
    # audio_out = 1_000 @ $12.00/1M = $0.0120
    # total = $0.0296
    assert cost["audio_input_cost"] == pytest.approx(0.0120)
    assert cost["audio_output_cost"] == pytest.approx(0.0120)
    assert cost["total_cost"] == pytest.approx(0.0296)

    report = build_usage_dashboard_report(
        sources=[{"slug": "morgana", "display_name": "Morgana", "stats_dir": stats_dir}],
        rates_path=rates_path,
        window="7d",
        now_utc=now,
    )
    assert report["totals"]["audio_input_tokens"] == 4_000
    assert report["totals"]["audio_output_tokens"] == 1_000
    assert report["totals"]["spend_by_currency"]["USD"] == pytest.approx(0.0296)


def test_legacy_rate_without_audio_fields_falls_back_cleanly():
    legacy_rate = {
        "rate_id": "rate_old",
        "currency": "USD",
        "input_uncached_per_mtok": 1.0,
        "input_cached_per_mtok": 0.1,
        "output_per_mtok": 2.0,
        "peak_multiplier": 1.0,
        "off_peak_multiplier": 1.0,
    }
    ev = {
        "prompt_tokens": 1000,
        "uncached_input_tokens": 1000,
        "completion_tokens": 500,
        "audio_input_tokens": 400,
        "audio_output_tokens": 300,
    }
    cost = compute_event_cost(ev, legacy_rate)
    assert cost["priced"] is True
    assert cost["total_cost"] == pytest.approx(0.001 + 0.001)


def test_load_brl_per_usd_rate_from_model_rates_json(tmp_path: Path):
    import json
    from companion.memory.usage_rates import load_brl_per_usd_rate

    rates_path = tmp_path / "model_rates.json"
    assert load_brl_per_usd_rate(rates_path) is None

    rates_path.write_text(
        json.dumps({"schema_version": 1, "brl_per_usd": 5.75, "entries": []}),
        encoding="utf-8",
    )
    assert load_brl_per_usd_rate(rates_path) == pytest.approx(5.75)
    assert load_brl_per_usd_rate(rates_path, rate_entry={"brl_per_usd": 5.90}) == pytest.approx(5.90)
