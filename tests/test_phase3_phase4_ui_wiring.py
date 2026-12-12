"""Isolated tests for Phase 07b (scheduled knocks tool/UI, presence override, chip profile notice, & tune UI)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest
from django.conf import settings
from django.contrib.auth import get_user_model
from django.test import Client
from django.urls import reverse

from companion.auth import SpeakerIdentity, default_primary_speaker
from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.tool_ergonomics import (
    COMPLEX_TOOL_HELP,
    annotate_tool_result,
)
from companion.engine.turn_loop import (
    _build_runtime_inventory,
    _make_default_tool_handlers,
)
from companion.guards.db import (
    get_meta,
    open_turns_db,
)
from companion.llm.client import LLMClient
from companion.memory.chip_profile import write_active_chip_profile
from companion.memory.library import materialize_starter_library
from companion.memory.scheduled_knocks import load_scheduled_knocks, schedule_knock
from companion.memory.shelf import load_shelf, materialize_starter_shelf
from companion.views import META_HOST_PRESENCE_OVERRIDE


def _setup_isolated_web(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    materialize_starter_shelf(data_dir / "shelf")
    materialize_starter_library(data_dir / "library")
    (data_dir / "library" / "people").mkdir(parents=True, exist_ok=True)
    (data_dir / "db").mkdir(parents=True, exist_ok=True)
    (data_dir / "stats").mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)

    (cfg_dir / "companion.json").write_text(
        json.dumps(
            {
                "name": "Companion",
                "last_name": "",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 5000,
                "max_cue_autoload": 2,
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "models.json").write_text(
        json.dumps(
            {
                "default_chat_tier": "cheap",
                "background_jobs": {"self_reflection": "cheap", "diary_writer": "cheap", "emotion_classifier": "cheap"},
                "tiers": {
                    "cheap": {
                        "chip_id": "cheap",
                        "provider": "openai_compatible",
                        "model": "fake-cheap",
                        "endpoint": "http://127.0.0.1:9/v1/chat/completions",
                        "api_key_env": "",
                        "max_tokens": 1024,
                        "temperature": 0.7,
                        "supports_vision": False,
                    },
                    "premium": {
                        "chip_id": "premium",
                        "provider": "openai_compatible",
                        "model": "fake-prem",
                        "endpoint": "http://127.0.0.1:9/v1/chat/completions",
                        "api_key_env": "",
                        "max_tokens": 1024,
                        "temperature": 0.7,
                        "supports_vision": False,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "outbound.json").write_text(json.dumps({"enabled": False}), encoding="utf-8")
    (cfg_dir / "pulse.json").write_text(
        json.dumps(
            {
                "enabled": True,
                "poll_interval_seconds": 60,
                "modules": {
                    "self_reflection": {"enabled": True, "min_interval": "6h", "max_interval": "12h", "chip": "cheap"},
                    "tune": {"enabled": True, "min_interval": "18h", "max_interval": "36h", "chip": "cheap"},
                },
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "reachout.json").write_text(json.dumps({"enabled": True, "chip": "cheap"}), encoding="utf-8")
    (cfg_dir / "web_search.json").write_text(json.dumps({"enabled": False}), encoding="utf-8")

    monkeypatch.setattr(settings, "COMPANION_DATA_DIR", data_dir, raising=False)
    monkeypatch.setattr(settings, "COMPANION_CONFIG_DIR", cfg_dir, raising=False)
    monkeypatch.setattr("companion.entities.is_multi_entity_mode", lambda *a, **kw: False)
    monkeypatch.setattr("companion.entity_middleware.is_multi_entity_mode", lambda *a, **kw: False)
    monkeypatch.setattr("companion.views.is_multi_entity_mode", lambda *a, **kw: False)
    return {"data_dir": data_dir, "cfg_dir": cfg_dir}


def test_turn_loop_mounts_schedule_knock_primary_only_and_renders_block3_inventory(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env = _setup_isolated_web(monkeypatch, tmp_path)
    now = dt.datetime(2026, 11, 28, 15, 0, tzinfo=dt.timezone.utc)
    knocks_path = env["data_dir"] / "scheduled_knocks.json"
    stats_dir = env["data_dir"] / "stats"
    turns_db = env["data_dir"] / "db" / "turns.sqlite"

    schedule_knock(
        in_duration="2h",
        rationale="Check in on the evening work.",
        knocks_path=knocks_path,
        companion_cfg_path=env["cfg_dir"] / "companion.json",
        now_utc=now,
    )
    write_active_chip_profile(
        chip_id="cheap",
        provider="openai_compatible",
        model="fake-cheap",
        pass_count=7,
        total_count=7,
        failed_canaries=[],
        stats_dir=stats_dir,
        now_utc=now,
    )

    cheap_tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="fake-cheap",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        api_key_env="",
    )
    mcfg = ModelsConfig(default_chat_tier="cheap", background_jobs={}, tiers={"cheap": cheap_tier})

    primary = default_primary_speaker(companion_cfg_path=env["cfg_dir"] / "companion.json")
    guest = SpeakerIdentity(
        username="guest_alice",
        display_name="Alice",
        is_primary=False,
    )

    p_schemas, p_handlers = _make_default_tool_handlers(
        speaker=primary,
        block_filter=lambda _b: True,
        library_dir=env["data_dir"] / "library",
        drafts_dir=env["data_dir"] / "drafts",
        turns_db_path=turns_db,
        locks_db_path=env["data_dir"] / "db" / "locks.sqlite",
        archive_dir=env["data_dir"] / "archive",
        backups_dir=env["data_dir"] / "backups",
        changes_dir=env["data_dir"] / "changes",
        shelf_proposals_dir=env["data_dir"] / "shelf_proposals",
        shelf_dir=env["data_dir"] / "shelf",
        diary_dir=env["data_dir"] / "diary",
        objections_dir=env["data_dir"] / "objections",
        suggestions_dir=env["data_dir"] / "suggestions",
        logs_dir=env["data_dir"] / "logs",
        changelog_path=env["data_dir"] / "changelog.json",
        companion_cfg_path=env["cfg_dir"] / "companion.json",
        web_search_cfg_path=env["cfg_dir"] / "web_search.json",
        web_search_http_client=None,
        scheduled_knocks_path=knocks_path,
        client=LLMClient(),
        models_cfg=mcfg,
        now_fn=lambda: now,
    )
    assert any(s["name"] == "schedule_knock" for s in p_schemas)
    assert "schedule_knock" in p_handlers

    g_schemas, g_handlers = _make_default_tool_handlers(
        speaker=guest,
        block_filter=lambda _b: True,
        library_dir=env["data_dir"] / "library",
        drafts_dir=env["data_dir"] / "drafts",
        turns_db_path=turns_db,
        locks_db_path=env["data_dir"] / "db" / "locks.sqlite",
        archive_dir=env["data_dir"] / "archive",
        backups_dir=env["data_dir"] / "backups",
        changes_dir=env["data_dir"] / "changes",
        shelf_proposals_dir=env["data_dir"] / "shelf_proposals",
        shelf_dir=env["data_dir"] / "shelf",
        diary_dir=env["data_dir"] / "diary",
        objections_dir=env["data_dir"] / "objections",
        suggestions_dir=env["data_dir"] / "suggestions",
        logs_dir=env["data_dir"] / "logs",
        changelog_path=env["data_dir"] / "changelog.json",
        companion_cfg_path=env["cfg_dir"] / "companion.json",
        web_search_cfg_path=env["cfg_dir"] / "web_search.json",
        web_search_http_client=None,
        scheduled_knocks_path=knocks_path,
        client=LLMClient(),
        models_cfg=mcfg,
        now_fn=lambda: now,
    )
    assert not any(s["name"] == "schedule_knock" for s in g_schemas)
    assert "schedule_knock" not in g_handlers

    shelf = load_shelf(
        shelf_dir=env["data_dir"] / "shelf",
        companion_cfg_path=env["cfg_dir"] / "companion.json",
    )
    con = open_turns_db(turns_db)
    try:
        inv1 = _build_runtime_inventory(
            now_utc=now,
            active_tools=p_schemas,
            shelf=shelf,
            chip_id="cheap",
            model="fake-cheap",
            speaker=primary,
            block_filter=lambda _b: True,
            turns_con=con,
            library_dir=env["data_dir"] / "library",
            drafts_dir=env["data_dir"] / "drafts",
            suggestions_dir=env["data_dir"] / "suggestions",
            carryover_path=env["data_dir"] / "carryover.json",
            scheduled_knocks_path=knocks_path,
            stats_dir=stats_dir,
            timezone_name="UTC",
            outbound_cfg_path=env["cfg_dir"] / "outbound.json",
        )
        assert "pending_scheduled_knocks: 1/10 (next:" in inv1
        assert "ACTIVE CHIP PROFILE (MEASURED)" in inv1

        # Second call MUST NOT repeat the one-shot chip profile notice!
        inv2 = _build_runtime_inventory(
            now_utc=now,
            active_tools=p_schemas,
            shelf=shelf,
            chip_id="cheap",
            model="fake-cheap",
            speaker=primary,
            block_filter=lambda _b: True,
            turns_con=con,
            library_dir=env["data_dir"] / "library",
            drafts_dir=env["data_dir"] / "drafts",
            suggestions_dir=env["data_dir"] / "suggestions",
            carryover_path=env["data_dir"] / "carryover.json",
            scheduled_knocks_path=knocks_path,
            stats_dir=stats_dir,
            timezone_name="UTC",
            outbound_cfg_path=env["cfg_dir"] / "outbound.json",
        )
        assert "ACTIVE CHIP PROFILE (MEASURED)" not in inv2
    finally:
        con.close()


def test_tool_ergonomics_annotates_schedule_knock() -> None:
    assert "schedule_knock" in COMPLEX_TOOL_HELP
    res_list_empty = annotate_tool_result("schedule_knock", {"action": "list"}, {"status": "ok", "pending_knocks": [], "count": 0})
    assert res_list_empty["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"
    res_list_one = annotate_tool_result("schedule_knock", {"action": "list"}, {"status": "ok", "pending_knocks": [{"knock_id": "sk_1"}], "count": 1})
    assert res_list_one["outcome_state"] == "SUCCEEDED (READ-ONLY)"
    res_write = annotate_tool_result("schedule_knock", {"action": "schedule"}, {"status": "scheduled", "knock_id": "sk_1"})
    assert res_write["outcome_state"] == "SUCCEEDED AND WROTE"


def test_reflection_drawer_tune_knocks_cancel_presence_override_and_guest_403(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    env = _setup_isolated_web(monkeypatch, tmp_path)
    User = get_user_model()
    host, _ = User.objects.get_or_create(username="sofia", defaults={"is_superuser": True, "is_staff": True})
    host.set_password("pass12345")
    host.save()
    guest, _ = User.objects.get_or_create(username="guest_mira", defaults={"is_superuser": False, "is_staff": False})
    guest.set_password("pass12345")
    guest.save()

    now = dt.datetime.now(dt.timezone.utc)
    knocks_path = env["data_dir"] / "scheduled_knocks.json"
    rec = schedule_knock(
        in_duration="2h",
        rationale="Check how the defense prep went.",
        knocks_path=knocks_path,
        companion_cfg_path=env["cfg_dir"] / "companion.json",
        now_utc=now,
    )
    # Seed 2 audit rows (one scheduled, one pulse) to verify badge rendering.
    audit_path = env["data_dir"] / "stats" / "reachout_log.jsonl"
    audit_path.write_text(
        json.dumps({"grounds_type": "open_thread", "trigger": "scheduled", "knock_origin": "scheduled", "grounds_summary": "Scheduled check", "timestamp_utc": "2026-11-28T12:00:00Z", "session_id": "sess12345678", "replied": False})
        + "\n"
        + json.dumps({"grounds_type": "recent_turn", "trigger": "pulse", "grounds_summary": "Pulse check", "timestamp_utc": "2026-11-28T11:00:00Z", "session_id": "sess87654321", "replied": True})
        + "\n",
        encoding="utf-8",
    )

    c_host = Client()
    c_host.force_login(host)

    # Drawer renders Tune button, Presence Override, & scheduled/pulse badges,
    # while keeping pending scheduled knocks hidden from the host UI.
    resp_drawer = c_host.get(reverse("companion:drawer_reflection"))
    assert resp_drawer.status_code == 200
    body = resp_drawer.content.decode("utf-8")
    assert ">Tune<" in body
    assert "Pending Scheduled Knocks" not in body
    assert rec["knock_id"] not in body
    assert "Check how the defense prep went." not in body
    assert "Presence Override (Current State Only" in body
    assert ">scheduled<" in body
    assert ">pulse<" in body

    # /api/menu-status/ exposes presence_override for primary ONLY, without pending knock fields.
    status_host = c_host.get(reverse("companion:menu_status")).json()
    assert "pending_scheduled_knocks_count" not in status_host
    assert "scheduled_knocks_sig" not in status_host
    assert status_host["presence_override"] == "available"

    # Presence override updates single current-state meta key with ZERO history log files created.
    resp_pres = c_host.post(
        reverse("companion:set_presence_override"),
        {"presence_state": "asleep"},
    )
    assert resp_pres.status_code == 200
    con = open_turns_db()
    try:
        assert get_meta(con, META_HOST_PRESENCE_OVERRIDE) == "asleep"
    finally:
        con.close()
    assert not (env["data_dir"] / "stats" / "presence_log.jsonl").exists()

    # Overwriting back to available replaces current state cleanly.
    resp_back = c_host.post(
        reverse("companion:set_presence_override"),
        {"presence_state": "available"},
    )
    assert resp_back.status_code == 200
    con = open_turns_db()
    try:
        assert get_meta(con, META_HOST_PRESENCE_OVERRIDE) == "available"
    finally:
        con.close()

    # Pending knock UI cancel endpoint is removed; pending knock remains on disk for companion use.
    assert len(load_scheduled_knocks(knocks_path=knocks_path, status="pending")) == 1
    assert c_host.post(f"/reflection/scheduled-knocks/{rec['knock_id']}/cancel/").status_code == 404

    # Guest isolation: 403 on tune, presence-override, and zero knock/presence keys in menu_status.
    c_guest = Client()
    c_guest.force_login(guest)
    assert c_guest.post(reverse("companion:run_tune")).status_code == 403
    assert c_guest.post(reverse("companion:run_dreamcycle")).status_code == 403
    assert c_guest.post(reverse("companion:set_presence_override"), {"presence_state": "asleep"}).status_code == 403
    status_guest = c_guest.get(reverse("companion:menu_status")).json()
    assert "scheduled_knocks_sig" not in status_guest
    assert "pending_scheduled_knocks_count" not in status_guest
    assert "presence_override" not in status_guest
