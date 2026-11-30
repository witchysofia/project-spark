"""Phase 09 Gate Integration Tests: Endorsement Wiring, Pulse 5B/5C Dispatch, & Primary-Only UI."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
from django.conf import settings as django_settings
from django.contrib.auth import get_user_model
from django.test import Client, override_settings
from django.urls import reverse

from companion.auth import TRUST_EPHEMERAL, TRUST_PRIMARY, SpeakerIdentity
from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.pulse import PULSE_MODULE_REGISTRY
from companion.engine.tool_ergonomics import annotate_tool_result
from companion.engine.turn_loop import _build_runtime_inventory, _make_default_tool_handlers
from companion.memory.dream_endorsement import save_quarantined_dream_candidate
from companion.memory.library import materialize_starter_library
from companion.memory.reading_log import record_reading_entry
from companion.memory.shelf import load_shelf, materialize_starter_shelf


def _models_cfg() -> ModelsConfig:
    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="test-cheap",
        endpoint="http://localhost:1",
        api_key_env="",
        max_tokens=1024,
        temperature=0.5,
    )
    return ModelsConfig(
        default_chat_tier="cheap",
        background_jobs={"self_reflection": "cheap"},
        tiers={"cheap": tier},
    )


def test_review_dream_candidates_wired_in_turn_loop_and_ergonomics(tmp_path: Path) -> None:
    shelf = tmp_path / "shelf"
    library = tmp_path / "library"
    materialize_starter_shelf(shelf, src_dir=Path(django_settings.COMPANION_DATA_DIR) / "shelf")
    materialize_starter_library(library, src_dir=Path(django_settings.COMPANION_DATA_DIR) / "library")
    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps(
            {
                "name": "Companion",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
            }
        ),
        encoding="utf-8",
    )
    dreams_dir = tmp_path / "dreams"
    now = dt.datetime(2026, 12, 18, 10, 0, tzinfo=dt.timezone.utc)
    save_quarantined_dream_candidate(
        title="Overnight spark",
        synthesis="Quiet cross-connection awaiting waking review.",
        dreams_dir=dreams_dir,
        now_utc=now,
    )

    primary = SpeakerIdentity(
        username="sofia",
        display_name="Sofia",
        is_primary=True,
        trust_tier=TRUST_PRIMARY,
    )
    guest = SpeakerIdentity(
        username="guest_a_1122",
        display_name="Guest",
        is_primary=False,
        trust_tier=TRUST_EPHEMERAL,
    )
    p_schemas, p_handlers = _make_default_tool_handlers(
        speaker=primary,
        block_filter=lambda _b: True,
        library_dir=library,
        drafts_dir=tmp_path / "drafts",
        turns_db_path=tmp_path / "db" / "turns.sqlite",
        locks_db_path=tmp_path / "db" / "locks.sqlite",
        archive_dir=tmp_path / "archive",
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
        shelf_proposals_dir=tmp_path / "shelf_proposals",
        shelf_dir=shelf,
        diary_dir=tmp_path / "diary",
        objections_dir=tmp_path / "objections",
        suggestions_dir=tmp_path / "suggestions",
        logs_dir=tmp_path / "logs",
        changelog_path=tmp_path / "changelog.json",
        companion_cfg_path=comp_cfg,
        web_search_cfg_path=tmp_path / "missing_ws.json",
        web_search_http_client=None,
        client=None,  # type: ignore[arg-type]
        models_cfg=_models_cfg(),
        now_fn=lambda: now,
        dreams_dir=dreams_dir,
        vectors_db_path=tmp_path / "db" / "memory_vectors.sqlite",
        carryover_path=tmp_path / "carryover.json",
    )
    assert any(s["name"] == "review_dream_candidates" for s in p_schemas)
    listed = p_handlers["review_dream_candidates"]({"action": "list"})
    assert listed["count"] == 1
    assert annotate_tool_result("review_dream_candidates", {"action": "list"}, listed)["outcome_state"] == "SUCCEEDED (READ-ONLY)"

    g_schemas, _ = _make_default_tool_handlers(
        speaker=guest,
        block_filter=lambda _b: False,
        library_dir=library,
        drafts_dir=tmp_path / "drafts",
        turns_db_path=tmp_path / "db" / "turns.sqlite",
        locks_db_path=tmp_path / "db" / "locks.sqlite",
        archive_dir=tmp_path / "archive",
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
        shelf_proposals_dir=tmp_path / "shelf_proposals",
        shelf_dir=shelf,
        diary_dir=tmp_path / "diary",
        objections_dir=tmp_path / "objections",
        suggestions_dir=tmp_path / "suggestions",
        logs_dir=tmp_path / "logs",
        changelog_path=tmp_path / "changelog.json",
        companion_cfg_path=comp_cfg,
        web_search_cfg_path=tmp_path / "missing_ws.json",
        web_search_http_client=None,
        client=None,  # type: ignore[arg-type]
        models_cfg=_models_cfg(),
        now_fn=lambda: now,
        dreams_dir=dreams_dir,
    )
    assert not any(s["name"] == "review_dream_candidates" for s in g_schemas)

    inv = _build_runtime_inventory(
        now_utc=now,
        active_tools=p_schemas,
        shelf=load_shelf(shelf_dir=shelf, companion_cfg_path=comp_cfg),
        chip_id="cheap",
        model="test-cheap",
        speaker=primary,
        block_filter=lambda _b: True,
        library_dir=library,
        drafts_dir=tmp_path / "drafts",
        suggestions_dir=tmp_path / "suggestions",
        carryover_path=tmp_path / "carryover.json",
        dreams_dir=dreams_dir,
        browser_state_dir=tmp_path / "browser_state",
    )
    assert "pending_dream_candidates: 1" in inv
    assert "browser_status: closed" in inv
    assert "dream" in PULSE_MODULE_REGISTRY
    assert "permanence" in PULSE_MODULE_REGISTRY


def test_primary_only_phase09_routes_readonly_dream_card_and_mark_reviewed(
    tmp_path: Path,
) -> None:
    materialize_starter_shelf(tmp_path / "shelf", src_dir=Path(django_settings.COMPANION_DATA_DIR) / "shelf")
    materialize_starter_library(tmp_path / "library", src_dir=Path(django_settings.COMPANION_DATA_DIR) / "library")
    for sub in ("db", "drafts", "archive", "backups", "changes", "diary", "dreams", "objections", "suggestions", "stats", "logs"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)

    with override_settings(COMPANION_DATA_DIR=tmp_path):
        save_quarantined_dream_candidate(
            title="Dream card item",
            synthesis="Read-only card test.",
            dreams_dir=tmp_path / "dreams",
        )
        rd = record_reading_entry(
            source_url="https://example.org/unattended",
            title="Unattended find",
            summary="Summary text.",
            share_worthy=True,
            origin="permanence_unattended",
            human_reviewed=False,
            resolve_dns=False,
            library_dir=tmp_path / "library",
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
        )
        cid = str(rd.get("entry_id") or rd.get("claim_id") or rd.get("id"))

        User = get_user_model()
        User.objects.all().delete()
        host = User.objects.create_user(username="sofia", password="pw")
        guest = User.objects.create_user(username="visitor", password="pw")

        # Guest is 403-blocked on all 4 new POST routes & never sees dream_candidates in menu-status!
        gc = Client()
        gc.force_login(guest)
        for url_name, kwargs in (
            ("companion:run_dream", {}),
            ("companion:run_permanence", {}),
            ("companion:close_browser_session", {}),
            ("companion:mark_reading_reviewed", {"claim_id": cid}),
        ):
            assert gc.post(reverse(url_name, kwargs=kwargs)).status_code == 403
        g_menu = gc.get(reverse("companion:menu_status")).json()
        assert "pending_dream_candidates_count" not in g_menu

        # Primary host sees read-only Dream Candidates card (ZERO human endorse button!) and can mark reading reviewed.
        sc = Client()
        sc.force_login(host)
        s_menu = sc.get(reverse("companion:menu_status")).json()
        assert s_menu["pending_dream_candidates_count"] == 1
        assert s_menu["dream_candidates_sig"]

        drawer_html = sc.get(reverse("companion:drawer_reflection")).content.decode("utf-8")
        assert "dream-candidates-card" in drawer_html
        assert "vector-health-card" in drawer_html
        assert "outward-inquiry-browser-card" in drawer_html
        assert "Endorse Dream" not in drawer_html
        assert "endorse_dream" not in drawer_html

        resp_rev = sc.post(reverse("companion:mark_reading_reviewed", kwargs={"claim_id": cid}))
        assert resp_rev.status_code == 200
        rlog = json.loads((tmp_path / "library" / "reading_log.json").read_text(encoding="utf-8"))
        matched = [c for c in rlog["claims"] if c["id"] == cid]
        assert matched and matched[0]["human_reviewed"] is True
        User.objects.all().delete()
