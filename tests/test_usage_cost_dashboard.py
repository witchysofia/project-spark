"""Tests for Usage & Cost Dashboard, operation telemetry, and append-only dated rate history (`sug_c30a8cafd923`).

Verifies:
- Explicit `operation`, `session_id`, and `turn_id` recorded in `cache_telemetry.jsonl`
  across waking chat and background helpers (`record_completion_cache_telemetry`), and
  projected cleanly in `read_telemetry_summary(stream="cache")`.
- Append-only `model_rates.json`:
  - Empty start flags all calls honestly as unpriced (`priced=False`, never `$0.00`).
  - Missing `note` or `recorded_by` is rejected with `ValueError`.
  - Appending a newer `effective_from` updates spend at/after that timestamp while
    leaving earlier historical spend 100% unchanged.
  - 3-bucket token pricing (`uncached_input`, `cache_read`, `completion` + optional
    `cache_creation`) multiplied by per-entry `peak_multiplier` / `off_peak_multiplier`
    using the event's STORED `deepseek_peak_window` flag (never recomputed from clock).
  - Every append records a `rate_table_update` event in `data/changelog.json`.
- Read-only `WORKLOAD_BUDGETS` token ceilings + `.OFF` switches appear in the report.
- Primary-only views `/house/usage/`, `/usage/`, and POST `/rates/add/` return `200` for
  primary host and `403` for guests.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model
from django.test import Client, override_settings

from companion.config import ModelTierConfig, load_models_config
from companion.guards.workload_budgets import record_workload_usage
from companion.llm.classifier import classify_emotion
from companion.llm.client import CompletionResult, LLMClient
from companion.memory.cache_telemetry import (
    load_cache_telemetry_events,
    record_cache_telemetry_event,
    record_completion_cache_telemetry,
    summarize_cache_telemetry,
)
from companion.memory.changelog import load_changelog_events
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.usage_rates import (
    append_model_rate_entry,
    build_usage_dashboard_report,
    compute_event_cost,
    load_model_rates,
    resolve_effective_rate,
)
from companion.tools.scaffold_read import read_telemetry_summary


class _FakeClassifierLLM(LLMClient):
    def complete(self, tier, **kwargs) -> CompletionResult:
        return CompletionResult(
            content="intrigued",
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=320,
            completion_tokens=4,
            cache_read_tokens=200,
            uncached_input_tokens=120,
            cache_reporting_status="reported_hit",
        )


class TestOperationTelemetry:
    def test_operation_session_turn_recorded_and_projected_in_scaffold_read(self, tmp_path: Path) -> None:
        stats_dir = tmp_path / "stats"
        t1 = dt.datetime(2026, 12, 4, 2, 0, tzinfo=dt.timezone.utc)  # weekday 02:00 UTC -> peak

        record_cache_telemetry_event(
            turn_id="turn_abc",
            session_id="sess_xyz",
            session_turn_index=1,
            round_index=0,
            chip_id="cheap",
            model="deepseek-flash",
            provider="openai_compatible",
            endpoint="https://api.deepseek.com",
            prompt_tokens=1000,
            completion_tokens=250,
            cache_read_tokens=600,
            uncached_input_tokens=400,
            cache_reporting_status="reported_hit",
            operation="chat",
            stats_dir=stats_dir,
            now_utc=t1,
        )

        # Exercise emotion_classifier helper end-to-end
        classify_emotion(
            "Hello",
            "Hi there.",
            stance_summary="calm",
            client=_FakeClassifierLLM(),
            models_cfg=load_models_config(),
            stats_dir=stats_dir,
            session_id="sess_xyz",
            turn_id="turn_abc",
            now_utc=t1,
        )

        # Exercise background completion telemetry helper
        tier = ModelTierConfig(
            chip_id="cheap",
            provider="openai_compatible",
            model="deepseek-flash",
            endpoint="https://api.deepseek.com",
            api_key_env="DEEPSEEK_API_KEY",
        )
        record_completion_cache_telemetry(
            CompletionResult(
                content="{}",
                tool_calls=(),
                chip_id="cheap",
                model="deepseek-flash",
                endpoint="https://api.deepseek.com",
                prompt_tokens=500,
                completion_tokens=100,
                cache_read_tokens=0,
                uncached_input_tokens=500,
                cache_reporting_status="reported_zero_hit",
            ),
            operation="self_reflection",
            tier=tier,
            stats_dir=stats_dir,
            now_utc=t1,
        )

        events = load_cache_telemetry_events(stats_dir=stats_dir)
        assert [e["operation"] for e in events] == ["chat", "emotion_classifier", "self_reflection"]

        summary = summarize_cache_telemetry(stats_dir=stats_dir)
        assert set(summary["by_operation"].keys()) == {"chat", "emotion_classifier", "self_reflection"}
        assert summary["by_operation"]["chat"]["calls"] == 1
        assert summary["by_operation"]["emotion_classifier"]["cache_read_tokens"] == 200

        read_out = read_telemetry_summary(stream="cache", recent_limit=10, stats_dir=stats_dir)
        assert read_out["ok"] is True
        recent = read_out["recent"]
        assert len(recent) == 3
        assert recent[0]["operation"] == "chat"
        assert recent[0]["session_id"] == "sess_xyz"
        assert recent[0]["turn_id"] == "turn_abc"
        assert recent[1]["operation"] == "emotion_classifier"
        assert recent[2]["operation"] == "self_reflection"
        assert "by_operation" in read_out["summary"]


class TestDatedRateHistoryAndPricing:
    def test_empty_rates_reports_unpriced_honestly_and_validates_note(self, tmp_path: Path) -> None:
        rates_path = tmp_path / "config" / "model_rates.json"
        changelog_path = tmp_path / "data" / "changelog.json"
        assert load_model_rates(rates_path) == []

        with pytest.raises(ValueError, match="note is required"):
            append_model_rate_entry(
                provider="openai_compatible",
                model="deepseek-flash",
                effective_from="2026-11-01T00:00:00Z",
                input_uncached_per_mtok=0.28,
                input_cached_per_mtok=0.028,
                output_per_mtok=0.42,
                note="   ",
                recorded_by="sofia",
                rates_path=rates_path,
                changelog_paths=[changelog_path],
            )

        with pytest.raises(ValueError, match="recorded_by is required"):
            append_model_rate_entry(
                provider="openai_compatible",
                model="deepseek-flash",
                effective_from="2026-11-01T00:00:00Z",
                input_uncached_per_mtok=0.28,
                input_cached_per_mtok=0.028,
                output_per_mtok=0.42,
                note="Pricing page",
                recorded_by="",
                rates_path=rates_path,
                changelog_paths=[changelog_path],
            )

        ev = {
            "timestamp_utc": "2026-12-01T12:00:00Z",
            "provider": "openai_compatible",
            "model": "deepseek-flash",
            "prompt_tokens": 1_000_000,
            "cache_read_tokens": 500_000,
            "uncached_input_tokens": 500_000,
            "completion_tokens": 100_000,
            "deepseek_peak_window": "off_peak",
        }
        cost_unpriced = compute_event_cost(ev, None)
        assert cost_unpriced["priced"] is False
        assert cost_unpriced["total_cost"] is None

    def test_append_only_effective_dates_stored_peak_multiplier_and_changelog(self, tmp_path: Path) -> None:
        rates_path = tmp_path / "config" / "model_rates.json"
        cl_azoth = tmp_path / "entities" / "azoth" / "data" / "changelog.json"
        cl_second = tmp_path / "entities" / "second" / "data" / "changelog.json"

        # Rate 1 effective Nov 1 (peak 2.0x, off-peak 1.0x)
        r1 = append_model_rate_entry(
            provider="openai_compatible",
            model="deepseek-flash",
            effective_from="2026-11-01T00:00:00Z",
            input_uncached_per_mtok=1.0,
            input_cached_per_mtok=0.1,
            output_per_mtok=2.0,
            peak_multiplier=2.0,
            off_peak_multiplier=1.0,
            note="Initial Nov 2026 schedule",
            recorded_by="sofia",
            rates_path=rates_path,
            changelog_paths=[cl_azoth, cl_second],
            now_utc=dt.datetime(2026, 11, 1, 0, 5, tzinfo=dt.timezone.utc),
        )
        # Rate 2 effective Dec 1 (cheaper rates, flat 1.0x)
        r2 = append_model_rate_entry(
            provider="openai_compatible",
            model="deepseek-flash",
            effective_from="2026-12-01T00:00:00Z",
            input_uncached_per_mtok=0.5,
            input_cached_per_mtok=0.05,
            output_per_mtok=1.0,
            peak_multiplier=1.0,
            off_peak_multiplier=1.0,
            note="Dec 2026 price cut",
            recorded_by="sofia",
            rates_path=rates_path,
            changelog_paths=[cl_azoth, cl_second],
            now_utc=dt.datetime(2026, 12, 1, 0, 5, tzinfo=dt.timezone.utc),
        )

        entries = load_model_rates(rates_path)
        assert len(entries) == 2

        # Before Nov 1 -> None (unpriced)
        assert (
            resolve_effective_rate(
                entries,
                provider="openai_compatible",
                model="deepseek-flash",
                at_utc="2026-10-31T23:59:59Z",
            )
            is None
        )
        # Nov 15 -> Rate 1 (unchanged by Dec 1 append!)
        nov_rate = resolve_effective_rate(
            entries,
            provider="openai_compatible",
            model="deepseek-flash",
            at_utc="2026-11-15T12:00:00Z",
        )
        assert nov_rate is not None and nov_rate["rate_id"] == r1["rate_id"]

        # Dec 2 -> Rate 2
        dec_rate = resolve_effective_rate(
            entries,
            provider="openai_compatible",
            model="deepseek-flash",
            at_utc="2026-12-02T12:00:00Z",
        )
        assert dec_rate is not None and dec_rate["rate_id"] == r2["rate_id"]

        # Stored deepseek_peak_window="peak" uses peak_multiplier=2.0 EVEN IF timestamp is Sunday!
        sunday_but_stored_peak = {
            "timestamp_utc": "2026-11-15T12:00:00Z",  # Sunday!
            "prompt_tokens": 1_500_000,
            "cache_read_tokens": 500_000,
            "uncached_input_tokens": 1_000_000,
            "completion_tokens": 500_000,
            "deepseek_peak_window": "peak",
        }
        cost_nov = compute_event_cost(sunday_but_stored_peak, nov_rate)
        # (1.0M * 1.0 + 0.5M * 0.1 + 0.5M * 2.0) * 2.0 = (1.0 + 0.05 + 1.0) * 2.0 = 4.10
        assert cost_nov["priced"] is True
        assert cost_nov["total_cost"] == pytest.approx(4.10)

        # Both resident changelogs recorded both rate_table_update events
        for cl_path in (cl_azoth, cl_second):
            cl_evs = load_changelog_events(changelog_path=cl_path)
            rate_evs = [e for e in cl_evs if e.source == "rate_table_update"]
            assert len(rate_evs) == 2
            assert any("recorded_by: sofia" in d for d in rate_evs[0].details)
            assert any("Dec 2026 price cut" in d for d in rate_evs[1].details)

    def test_report_aggregates_operations_models_ceilings_and_switches(self, tmp_path: Path) -> None:
        stats_dir = tmp_path / "stats"
        switches_dir = tmp_path / "switches"
        switches_dir.mkdir(parents=True, exist_ok=True)
        (switches_dir / "idle_thoughts.OFF").write_text("paused\n", encoding="utf-8")

        rates_path = tmp_path / "config" / "model_rates.json"
        now = dt.datetime(2026, 12, 4, 18, 0, tzinfo=dt.timezone.utc)
        append_model_rate_entry(
            provider="openai_compatible",
            model="deepseek-flash",
            effective_from="2026-12-01T00:00:00Z",
            input_uncached_per_mtok=0.28,
            input_cached_per_mtok=0.028,
            output_per_mtok=0.42,
            note="Dec 2026 DeepSeek rates",
            recorded_by="sofia",
            rates_path=rates_path,
            changelog_paths=[],
            now_utc=now,
        )

        # One priced call (Dec 4) + one unpriced call (Nov 20, before effective_from)
        record_cache_telemetry_event(
            turn_id="t1",
            session_id="s1",
            session_turn_index=0,
            round_index=0,
            chip_id="cheap",
            model="deepseek-flash",
            provider="openai_compatible",
            endpoint="https://api.deepseek.com",
            prompt_tokens=1_000_000,
            completion_tokens=100_000,
            cache_read_tokens=500_000,
            uncached_input_tokens=500_000,
            cache_reporting_status="reported_hit",
            operation="chat",
            stats_dir=stats_dir,
            now_utc=dt.datetime(2026, 12, 4, 15, 0, tzinfo=dt.timezone.utc),
        )
        record_cache_telemetry_event(
            turn_id="",
            session_id="",
            session_turn_index=0,
            round_index=0,
            chip_id="cheap",
            model="deepseek-flash",
            provider="openai_compatible",
            endpoint="https://api.deepseek.com",
            prompt_tokens=200_000,
            completion_tokens=20_000,
            cache_read_tokens=0,
            uncached_input_tokens=200_000,
            cache_reporting_status="reported_zero_hit",
            operation="self_reflection",
            stats_dir=stats_dir,
            now_utc=dt.datetime(2026, 11, 20, 15, 0, tzinfo=dt.timezone.utc),
        )
        record_workload_usage(
            "self_reflection",
            input_tokens=50_000,
            output_tokens=5_000,
            stats_dir=stats_dir,
            now_utc=now,
        )

        report = build_usage_dashboard_report(
            sources=[
                {
                    "slug": "azoth",
                    "display_name": "Azoth",
                    "stats_dir": stats_dir,
                    "switches_dir": switches_dir,
                    "turns_db_path": None,
                }
            ],
            rates_path=rates_path,
            window="all",
            now_utc=now,
        )

        assert report["totals"]["calls"] == 2
        assert report["totals"]["priced_calls"] == 1
        assert report["totals"]["unpriced_calls"] == 1
        # Priced spend: 0.5*0.28 + 0.5*0.028 + 0.1*0.42 = 0.14 + 0.014 + 0.042 = 0.196
        assert report["totals"]["spend_by_currency"]["USD"] == pytest.approx(0.196)

        assert len(report["by_model"]) == 1
        assert report["by_model"][0]["active_rate"] is not None
        assert report["by_model"][0]["active_rate"]["note"] == "Dec 2026 DeepSeek rates"

        # Ceilings reflect daily usage + .OFF switch
        wls = {w["workload_id"]: w for w in report["ceilings_by_entity"][0]["workloads"]}
        assert wls["self_reflection"]["daily_input_used"] == 50_000
        assert wls["idle_thoughts"]["switched_off"] is True


class TestUsageDashboardViewsAndAuth:
    def test_primary_access_allowed_and_guest_forbidden(self, tmp_path: Path) -> None:
        cfg_dir = tmp_path / "config"
        data_dir = tmp_path / "data"
        materialize_starter_shelf(data_dir / "shelf")
        cfg_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "companion.json").write_text(
            json.dumps(
                {
                    "name": "Azoth",
                    "primary_username": "sofia",
                    "primary_display_name": "Sofia",
                    "timezone": "UTC",
                    "portrait_scale": 1,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        # Copy models.json from repo starter config
        repo_models = Path(__file__).resolve().parent.parent / "config" / "models.json"
        (cfg_dir / "models.json").write_text(repo_models.read_text(encoding="utf-8"), encoding="utf-8")

        User = get_user_model()
        sofia, _ = User.objects.get_or_create(username="sofia")
        sofia.set_password("pw")
        sofia.save()

        guest, _ = User.objects.get_or_create(username="guest_visitor")
        guest.set_password("pw")
        guest.save()

        primary_client = Client()
        primary_client.force_login(sofia)

        guest_client = Client()
        guest_client.force_login(guest)

        with override_settings(
            BASE_DIR=tmp_path,
            COMPANION_CONFIG_DIR=cfg_dir,
            COMPANION_DATA_DIR=data_dir,
        ):
            # Guests get 403 on all usage GET and POST routes
            assert guest_client.get("/house/usage/").status_code == 403
            assert guest_client.get("/usage/").status_code == 403
            assert guest_client.post("/house/usage/rates/add/", {}).status_code == 403
            assert guest_client.post("/usage/rates/add/", {}).status_code == 403

            # Primary host gets 200 on both house and room views
            r_house = primary_client.get("/house/usage/")
            assert r_house.status_code == 200
            assert "Usage &amp; Spend" in r_house.content.decode("utf-8")

            r_room = primary_client.get("/usage/")
            assert r_room.status_code == 200

            # Primary host appends a dated rate entry via POST
            r_post = primary_client.post(
                "/house/usage/rates/add/",
                {
                    "provider": "openai_compatible",
                    "model": "deepseek-flash",
                    "effective_from": "2026-12-01T00:00:00Z",
                    "currency": "USD",
                    "input_uncached_per_mtok": "0.28",
                    "input_cached_per_mtok": "0.028",
                    "output_per_mtok": "0.42",
                    "peak_multiplier": "1.0",
                    "off_peak_multiplier": "1.0",
                    "note": "Entered via UI test",
                },
                HTTP_HX_REQUEST="true",
            )
            assert r_post.status_code == 200
            body = r_post.content.decode("utf-8")
            assert "Appended rate" in body
            assert "Entered via UI test" in body

            entries = load_model_rates(cfg_dir / "model_rates.json")
            assert len(entries) == 1
            assert entries[0]["recorded_by"] == "sofia"
            assert entries[0]["note"] == "Entered via UI test"

            # Reject missing note cleanly with error banner (still 200 HTMX partial)
            r_bad = primary_client.post(
                "/house/usage/rates/add/",
                {
                    "provider": "openai_compatible",
                    "model": "deepseek-flash",
                    "effective_from": "2026-12-02T00:00:00Z",
                    "currency": "USD",
                    "input_uncached_per_mtok": "0.28",
                    "input_cached_per_mtok": "0.028",
                    "output_per_mtok": "0.42",
                    "note": "",
                },
                HTTP_HX_REQUEST="true",
            )
            assert r_bad.status_code == 200
            assert "note is required" in r_bad.content.decode("utf-8")
            assert len(load_model_rates(cfg_dir / "model_rates.json")) == 1

    def test_multi_entity_house_usage_routes_and_changelog_broadcast(self, tmp_path: Path) -> None:
        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        repo_models = Path(__file__).resolve().parent.parent / "config" / "models.json"
        models_text = repo_models.read_text(encoding="utf-8")

        entities_dir = tmp_path / "entities"
        entities_dir.mkdir(parents=True, exist_ok=True)
        for slug, name in (("azoth", "Azoth"), ("second", "Second")):
            ent_root = entities_dir / slug
            materialize_starter_shelf(ent_root / "data" / "shelf")
            (ent_root / "config").mkdir(parents=True, exist_ok=True)
            (ent_root / "config" / "models.json").write_text(models_text, encoding="utf-8")
            (ent_root / "config" / "companion.json").write_text(
                json.dumps(
                    {
                        "name": name,
                        "primary_username": "sofia",
                        "primary_display_name": "Sofia",
                        "timezone": "UTC",
                        "portrait_scale": 1,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            record_cache_telemetry_event(
                turn_id=f"t_{slug}",
                session_id=f"s_{slug}",
                session_turn_index=0,
                round_index=0,
                chip_id="cheap",
                model="deepseek-flash",
                provider="openai_compatible",
                endpoint="https://api.deepseek.com",
                prompt_tokens=100_000,
                completion_tokens=10_000,
                cache_read_tokens=50_000,
                uncached_input_tokens=50_000,
                cache_reporting_status="reported_hit",
                operation="chat",
                stats_dir=ent_root / "data" / "stats",
                now_utc=dt.datetime.now(dt.timezone.utc),
            )

        (entities_dir / "registry.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "house_name": "Test House",
                    "entities": [
                        {"entity_id": "ent_azoth", "slug": "azoth", "display_name": "Azoth", "enabled": True},
                        {"entity_id": "ent_second", "slug": "second", "display_name": "Second", "enabled": True},
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        User = get_user_model()
        sofia, _ = User.objects.get_or_create(username="sofia")
        sofia.set_password("pw")
        sofia.save()
        guest, _ = User.objects.get_or_create(username="guest_visitor")
        guest.set_password("pw")
        guest.save()

        primary_client = Client()
        primary_client.force_login(sofia)
        guest_client = Client()
        guest_client.force_login(guest)

        with override_settings(
            BASE_DIR=tmp_path,
            COMPANION_CONFIG_DIR=cfg_dir,
            COMPANION_DATA_DIR=tmp_path / "data",
        ):
            assert guest_client.get("/house/usage/").status_code == 403
            assert guest_client.get("/e/azoth/usage/").status_code == 403

            r_house = primary_client.get("/house/usage/")
            assert r_house.status_code == 200
            house_html = r_house.content.decode("utf-8")
            assert "Test House" in house_html
            assert "Azoth" in house_html
            assert "Second" in house_html

            r_room = primary_client.get("/e/azoth/usage/")
            assert r_room.status_code == 200
            assert "Azoth" in r_room.content.decode("utf-8")

            r_add = primary_client.post(
                "/house/usage/rates/add/",
                {
                    "provider": "openai_compatible",
                    "model": "deepseek-flash",
                    "effective_from": "2026-01-01T00:00:00Z",
                    "currency": "USD",
                    "input_uncached_per_mtok": "0.28",
                    "input_cached_per_mtok": "0.028",
                    "output_per_mtok": "0.42",
                    "note": "House multi-entity verified rate",
                },
                HTTP_HX_REQUEST="true",
            )
            assert r_add.status_code == 200
            assert "Appended rate" in r_add.content.decode("utf-8")

            # Both enabled residents received the rate_table_update changelog event
            for slug in ("azoth", "second"):
                cl_evs = load_changelog_events(
                    changelog_path=entities_dir / slug / "data" / "changelog.json"
                )
                assert any(e.source == "rate_table_update" for e in cl_evs)

            # Guest blocked from budget update POST
            assert guest_client.post("/house/usage/budgets/save/", {}).status_code == 403
            assert guest_client.post("/e/azoth/usage/budgets/save/", {}).status_code == 403

            # Edit self_reflection cap for 'azoth' only via /house/usage/budgets/save/
            r_save_cap = primary_client.post(
                "/house/usage/budgets/save/",
                {
                    "target_entity": "azoth",
                    "cap__self_reflection__daily_input": "900000",
                    "cap__self_reflection__daily_output": "120000",
                    "cap__self_reflection__monthly_input": "15000000",
                    "cap__self_reflection__monthly_output": "2000000",
                    "cap__self_reflection__mode": "observe",
                },
                HTTP_HX_REQUEST="true",
            )
            assert r_save_cap.status_code == 200
            saved_html = r_save_cap.content.decode("utf-8")
            assert "Saved Azoth workload ceilings" in saved_html
            assert "Daily Spend" in saved_html
            assert "Monthly Spend" in saved_html

            from companion.guards.workload_budgets import check_workload_budget, WORKLOAD_BUDGETS

            az_chk = check_workload_budget(
                "self_reflection",
                stats_dir=entities_dir / "azoth" / "data" / "stats",
                switches_dir=entities_dir / "azoth" / "data" / "switches",
            )
            sec_chk = check_workload_budget(
                "self_reflection",
                stats_dir=entities_dir / "second" / "data" / "stats",
                switches_dir=entities_dir / "second" / "data" / "switches",
            )
            assert az_chk.daily_input_cap == 900_000
            assert az_chk.daily_output_cap == 120_000
            assert az_chk.monthly_input_cap == 15_000_000
            assert az_chk.monthly_output_cap == 2_000_000
            assert az_chk.mode == "observe"
            # Second resident & code defaults remain untouched
            assert sec_chk.daily_input_cap == WORKLOAD_BUDGETS["self_reflection"].daily_input_cap
            assert WORKLOAD_BUDGETS["self_reflection"].daily_input_cap == 500_000


def test_workload_daily_and_monthly_spend_columns_use_utc_day_and_month(tmp_path: Path) -> None:
    from companion.memory.cache_telemetry import record_cache_telemetry_event

    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    stats_dir = data_dir / "stats"
    switches_dir = data_dir / "switches"
    rates_path = cfg_dir / "model_rates.json"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    append_model_rate_entry(
        provider="openai_compatible",
        model="deepseek-flash",
        effective_from="2026-01-01T00:00:00Z",
        currency="USD",
        input_uncached_per_mtok="1.0",
        input_cached_per_mtok="0.1",
        output_per_mtok="2.0",
        note="Simple exact math rate",
        recorded_by="sofia",
        rates_path=rates_path,
    )

    now = dt.datetime(2026, 12, 6, 12, 0, 0, tzinfo=dt.timezone.utc)
    # Earlier this month (not today): 1M uncached input = $1.00
    record_cache_telemetry_event(
        turn_id="sr_1",
        session_id="",
        session_turn_index=0,
        round_index=0,
        chip_id="cheap",
        endpoint="https://example.invalid/v1",
        provider="openai_compatible",
        model="deepseek-flash",
        operation="self_reflection",
        prompt_tokens=1_000_000,
        completion_tokens=0,
        cache_read_tokens=0,
        uncached_input_tokens=1_000_000,
        stats_dir=stats_dir,
        now_utc=dt.datetime(2026, 12, 2, 10, 0, 0, tzinfo=dt.timezone.utc),
    )
    # Today (UTC): 500k output = $1.00
    record_cache_telemetry_event(
        turn_id="sr_2",
        session_id="",
        session_turn_index=0,
        round_index=0,
        chip_id="cheap",
        endpoint="https://example.invalid/v1",
        provider="openai_compatible",
        model="deepseek-flash",
        operation="self_reflection",
        prompt_tokens=0,
        completion_tokens=500_000,
        cache_read_tokens=0,
        uncached_input_tokens=0,
        stats_dir=stats_dir,
        now_utc=dt.datetime(2026, 12, 6, 9, 0, 0, tzinfo=dt.timezone.utc),
    )

    report = build_usage_dashboard_report(
        sources=[
            {
                "slug": "morgana",
                "display_name": "Morgana",
                "stats_dir": stats_dir,
                "switches_dir": switches_dir,
                "turns_db_path": None,
            }
        ],
        rates_path=rates_path,
        window="24h",
        now_utc=now,
    )
    wls = {w["workload_id"]: w for w in report["ceilings_by_entity"][0]["workloads"]}
    sr = wls["self_reflection"]
    assert sr["daily_spend_display"] == "$1.00"
    assert sr["monthly_spend_display"] == "$2.00"
