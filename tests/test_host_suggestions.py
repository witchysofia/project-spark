"""Tests for primary-host-authored suggestions (backend + web drawer UI + guest isolation)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from django.contrib.auth import get_user_model
from django.test import Client

from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.suggestions import (
    create_host_suggestion,
    file_suggestion,
    list_suggestions,
    submit_suggestion_review_note,
    summarize_suggestion_triage,
)


def test_create_host_suggestion_attribution_triage_isolation_and_resident_review(tmp_path: Path) -> None:
    sdir = tmp_path / "suggestions"
    cfg = SimpleNamespace(
        name="Morgana",
        primary_username="sofia",
        primary_display_name="Sofia",
    )

    # Resident suggestion first
    res_sug = file_suggestion(
        title="Resident bug report",
        suggestion="Fix minor glitch.",
        suggestion_class="defect",
        participation_preference="wants_review",
        triage_reason="blocks daily check",
        suggestions_dir=sdir,
        companion_cfg=cfg,
    )
    assert res_sug["author_kind"] == "entity"

    # Host-authored suggestion with immediate review request
    host_sug = create_host_suggestion(
        title="Host workflow idea",
        suggestion="Let residents review host-authored proposals directly.",
        rationale="Keeps shared design threads in one place.",
        suggestion_class="improvement",
        shared_visibility=True,
        request_review_from="morgana",
        request_note="Curious what you think about this shape.",
        suggestions_dir=sdir,
        companion_cfg=cfg,
    )
    assert host_sug["author_kind"] == "host"
    assert host_sug["author_entity_id"] == ""
    assert host_sug["author_display_name"] == "Sofia"
    assert host_sug["shared_visibility"] is True
    assert host_sug["review_request"] is not None
    assert host_sug["review_request"]["requested_by_kind"] == "host"
    assert host_sug["review_request"]["target_slug"] == "morgana"
    assert len(host_sug["review_notes"]) == 1

    # Host cannot request review from primary_host
    with pytest.raises(ValueError):
        create_host_suggestion(
            title="Self target",
            suggestion="Should fail.",
            request_review_from="primary_host",
            suggestions_dir=sdir,
            companion_cfg=cfg,
        )

    # Residents see host suggestion in `all` and `awaiting_my_review`, NOT in `mine`
    all_items = list_suggestions(suggestions_dir=sdir, include_house_shared=False)
    mine_items = list_suggestions(scope="mine", suggestions_dir=sdir, include_house_shared=False)
    awaiting = list_suggestions(scope="awaiting_my_review", suggestions_dir=sdir, include_house_shared=False)
    assert {s["suggestion_id"] for s in all_items} == {res_sug["suggestion_id"], host_sug["suggestion_id"]}
    assert [s["suggestion_id"] for s in mine_items] == [res_sug["suggestion_id"]]
    assert [s["suggestion_id"] for s in awaiting] == [host_sug["suggestion_id"]]
    host_row = next(s for s in all_items if s["suggestion_id"] == host_sug["suggestion_id"])
    assert host_row["is_authored_by_viewer"] is False

    # Triage summary must NOT distort resident wants_review rate or count host item as legacy
    triage = summarize_suggestion_triage(suggestions_dir=sdir)
    assert triage["total_suggestions"] == 2
    assert triage["classified_count"] == 1
    assert triage["legacy_unclassified_count"] == 0
    assert triage["host_authored_count"] == 1
    assert triage["overall_wants_review_rate"] == 1.0

    # Resident can review host suggestion and pass back to primary_host (pausing for Sofia)
    reviewed = submit_suggestion_review_note(
        host_sug["suggestion_id"],
        note="Looks solid; one tiny tweak on the badge.",
        request_review_from="primary_host",
        request_note="Ready for your call.",
        suggestions_dir=sdir,
        companion_cfg=cfg,
    )
    reviewed_sug = reviewed["suggestion"]
    assert reviewed_sug["review_paused_for_host"] is True
    assert len(reviewed_sug["review_notes"]) == 2


def test_primary_user_can_create_suggestion_via_drawer_and_guest_is_blocked(
    tmp_path: Path, monkeypatch: Any
) -> None:
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    materialize_starter_shelf(data_dir / "shelf")
    materialize_starter_library(data_dir / "library")
    (cfg_dir / "companion.json").write_text(
        json.dumps(
            {
                "name": "Morgana",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "sofia_host_sug_test",
                "primary_display_name": "Sofia",
            }
        ),
        encoding="utf-8",
    )

    from django.conf import settings

    monkeypatch.setattr(settings, "COMPANION_DATA_DIR", data_dir)
    monkeypatch.setattr(settings, "COMPANION_CONFIG_DIR", cfg_dir)
    monkeypatch.setattr("companion.config.get_base_dir", lambda: tmp_path)
    monkeypatch.setattr(
        "companion.entities._repo_base_dir",
        lambda bd=None: Path(bd) if bd is not None else tmp_path,
    )
    monkeypatch.setenv("COMPANION_DATA_DIR", str(data_dir))
    monkeypatch.setenv("COMPANION_CONFIG_DIR", str(cfg_dir))

    User = get_user_model()
    sofia, _ = User.objects.get_or_create(
        username="sofia_host_sug_test", defaults={"is_superuser": True, "is_staff": True}
    )
    sofia.is_superuser = True
    sofia.is_staff = True
    sofia.save()
    guest, _ = User.objects.get_or_create(
        username="guest_host_sug_test", defaults={"is_superuser": False, "is_staff": False}
    )
    guest.is_superuser = False
    guest.is_staff = False
    guest.save()

    try:
        # Guest is blocked (403)
        guest_client = Client()
        guest_client.force_login(guest)
        g_resp = guest_client.post(
            "/suggestions/create/",
            {"title": "Guest hijack", "suggestion": "Nope"},
        )
        assert g_resp.status_code == 403

        # Primary user sees form in drawer & creates suggestion cleanly
        c = Client()
        c.force_login(sofia)
        drawer_resp = c.get("/drawers/suggestions/")
        assert drawer_resp.status_code == 200
        assert "+ New Suggestion (by you)" in drawer_resp.content.decode("utf-8")

        post_resp = c.post(
            "/suggestions/create/",
            {
                "title": "Shared house ritual",
                "suggestion": "Add a weekly check-in template.",
                "rationale": "Keeps everyone aligned.",
                "suggestion_class": "improvement",
                "shared_visibility": "true",
                "request_review_from": "default",
                "request_note": "Please weigh in.",
            },
        )
        assert post_resp.status_code == 200
        html = post_resp.content.decode("utf-8")
        assert "Shared house ritual" in html
        assert "by Sofia" in html
        assert ">host<" in html
        assert "requested review from" in html

        # Empty title renders clean inline error (200, no 500)
        err_resp = c.post(
            "/suggestions/create/",
            {"title": "", "suggestion": "Missing title"},
        )
        assert err_resp.status_code == 200
        assert "suggestion &#x27;title&#x27; must be a non-empty string" in err_resp.content.decode("utf-8")
    finally:
        User.objects.filter(username__in=["sofia_host_sug_test", "guest_host_sug_test"]).delete()
