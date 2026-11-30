"""Tests for suggestion triage metadata, legacy loading, outcome tracking, and drawer UI (`sug_4d3dea9ea9dd`)."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.sessions.models import Session
from django.core.management import call_command
from django.test import Client, override_settings

from companion.config import ModelTierConfig
from companion.engine.reflection import _execute_suggestion_action
from companion.llm.client import CompletionResult, LLMClient
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.suggestions import (
    VALID_PARTICIPATION_PREFS,
    VALID_SUGGESTION_CLASSES,
    file_suggestion,
    list_suggestions,
    make_file_suggestion_tool_handler,
    make_read_suggestions_tool_handler,
    respond_to_suggestion,
    summarize_suggestion_triage,
)


class _ScriptedSuggestionLLM(LLMClient):
    def __init__(self, responses: list[CompletionResult]) -> None:
        super().__init__()
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> CompletionResult:
        self.calls.append({"system_prompt": system_prompt, "messages": list(messages)})
        return self._responses.pop(0)


@pytest.fixture
def isolated_suggestion_web(tmp_path: Path) -> Iterator[dict[str, Path]]:
    cfg_dir = tmp_path / "config"
    shutil.copytree(Path(settings.COMPANION_CONFIG_DIR), cfg_dir)
    (cfg_dir / "companion.json").write_text(
        json.dumps(
            {
                "name": "Companion",
                "last_name": "",
                "primary_username": "host",
                "primary_display_name": "Host",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 5000,
                "max_cue_autoload": 2,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    data_dir = tmp_path / "data"
    materialize_starter_shelf(
        data_dir / "shelf",
        src_dir=Path(settings.COMPANION_DATA_DIR) / "shelf",
    )
    materialize_starter_library(
        data_dir / "library",
        src_dir=Path(settings.COMPANION_DATA_DIR) / "library",
    )
    for sub in ("db", "drafts", "diary", "eras", "archive", "objections", "suggestions"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)

    User = get_user_model()
    Session.objects.all().delete()
    User.objects.all().delete()
    with override_settings(COMPANION_CONFIG_DIR=cfg_dir, COMPANION_DATA_DIR=data_dir):
        call_command("create_user", "host", password="host-password", display_name="Host", primary=True)
        call_command("create_user", "lucas", password="lucas-password", display_name="Lucas")
        yield {"data_dir": data_dir, "suggestions_dir": data_dir / "suggestions"}
    Session.objects.all().delete()
    User.objects.all().delete()


def test_file_suggestion_validation_and_no_numeric_priority(tmp_path: Path) -> None:
    sug_dir = tmp_path / "suggestions"
    assert VALID_SUGGESTION_CLASSES == frozenset({"defect", "improvement", "unsure"})
    assert VALID_PARTICIPATION_PREFS == frozenset({"wants_review", "trusts_judgment"})

    rec = file_suggestion(
        title="Fix empty tool retry edge case",
        suggestion="Stop retrying when tool payload has semantic refusal.",
        rationale="Saves a wasted round.",
        suggestion_class="defect",
        participation_preference="trusts_judgment",
        triage_reason="blocking something\nI hit daily",
        suggestions_dir=sug_dir,
    )
    assert rec["class"] == "defect"
    assert rec["participation_preference"] == "trusts_judgment"
    assert rec["triage_reason"] == "blocking something I hit daily"
    assert rec["preference_held"] is None
    assert rec["outcome_note"] == ""
    assert "priority" not in rec and "score" not in rec

    with pytest.raises(ValueError, match="invalid suggestion class"):
        file_suggestion(
            title="Bad",
            suggestion="Body",
            suggestion_class="urgent_p0",
            suggestions_dir=sug_dir,
        )
    with pytest.raises(ValueError, match="invalid participation_preference"):
        file_suggestion(
            title="Bad",
            suggestion="Body",
            participation_preference="maybe",
            suggestions_dir=sug_dir,
        )
    with pytest.raises(ValueError, match="single line"):
        file_suggestion(
            title="Too long",
            suggestion="Body",
            triage_reason="x" * 241,
            suggestions_dir=sug_dir,
        )

    handler = make_file_suggestion_tool_handler(suggestions_dir=sug_dir)
    refused = handler(
        {
            "title": "Inflated score",
            "suggestion": "Test",
            "priority": 10,
        }
    )
    assert refused["status"] == "refused"
    assert "numeric priority" in refused["error"].lower()


def test_legacy_suggestion_json_loads_honestly_and_outcome_stats_compute_rates(
    tmp_path: Path,
) -> None:
    sug_dir = tmp_path / "suggestions"
    sug_dir.mkdir(parents=True, exist_ok=True)

    legacy_payload = {
        "suggestion_id": "sug_legacy000001",
        "status": "open",
        "title": "Legacy suggestion without triage keys",
        "suggestion": "Filed before triage fields existed.",
        "rationale": "Legacy rationale.",
        "created_at": 1795536329.0,
        "created_at_utc": "2026-11-24T16:05:29Z",
        "sofia_response": "",
        "responded_at": None,
        "responded_at_utc": None,
    }
    (sug_dir / "sug_legacy000001.json").write_text(
        json.dumps(legacy_payload, indent=2) + "\n",
        encoding="utf-8",
    )

    s_def = file_suggestion(
        title="Defect A",
        suggestion="Fix A",
        suggestion_class="defect",
        participation_preference="wants_review",
        triage_reason="breaks daily workflow",
        suggestions_dir=sug_dir,
    )
    s_imp1 = file_suggestion(
        title="Improvement B",
        suggestion="Improve B",
        suggestion_class="improvement",
        participation_preference="wants_review",
        triage_reason="worth reviewing interface shape",
        suggestions_dir=sug_dir,
    )
    s_imp2 = file_suggestion(
        title="Improvement C",
        suggestion="Improve C",
        suggestion_class="improvement",
        participation_preference="trusts_judgment",
        triage_reason="cosmetic polish, can land directly",
        suggestions_dir=sug_dir,
    )
    file_suggestion(
        title="Unsure D",
        suggestion="Half-formed idea D",
        suggestion_class="unsure",
        participation_preference="trusts_judgment",
        triage_reason="not confident enough to defend",
        suggestions_dir=sug_dir,
    )

    all_items = {s["suggestion_id"]: s for s in list_suggestions(suggestions_dir=sug_dir)}
    assert all_items["sug_legacy000001"]["class"] == ""
    assert all_items["sug_legacy000001"]["participation_preference"] == ""
    assert all_items["sug_legacy000001"]["preference_held"] is None

    r1 = respond_to_suggestion(
        s_def["suggestion_id"],
        status="implemented",
        response_text="Fixed after joint review.",
        preference_held=True,
        outcome_note="Reviewed diff together before landing.",
        suggestions_dir=sug_dir,
    )
    assert r1["preference_held"] is True
    assert r1["outcome_note"] == "Reviewed diff together before landing."

    r2 = respond_to_suggestion(
        s_imp1["suggestion_id"],
        status="implemented",
        response_text="Shipped cleanly.",
        preference_held=False,
        outcome_note="Landed without comment; review round wasn't needed.",
        suggestions_dir=sug_dir,
    )
    assert r2["preference_held"] is False

    r_leg = respond_to_suggestion(
        "sug_legacy000001",
        status="acknowledged",
        response_text="Noted.",
        suggestions_dir=sug_dir,
    )
    assert r_leg["status"] == "acknowledged"
    assert r_leg["class"] == ""

    stats = summarize_suggestion_triage(suggestions_dir=sug_dir)
    assert stats["total_suggestions"] == 5
    assert stats["classified_count"] == 4
    assert stats["legacy_unclassified_count"] == 1
    assert stats["by_class"]["defect"]["wants_review_rate"] == 1.0
    assert stats["by_class"]["improvement"]["wants_review_rate"] == 0.5
    assert stats["by_class"]["unsure"]["wants_review_rate"] == 0.0
    assert stats["overall_wants_review_rate"] == 0.5
    assert stats["overall_preference_held_rate"] == 0.5

    reader = make_read_suggestions_tool_handler(suggestions_dir=sug_dir)
    imp_only = reader({"class": "improvement", "participation_preference": "trusts_judgment"})
    assert imp_only["count"] == 1
    assert imp_only["suggestions"][0]["suggestion_id"] == s_imp2["suggestion_id"]
    assert imp_only["triage_summary"]["overall_wants_review_rate"] == 0.5


def test_reflection_suggestion_action_persists_triage_fields(tmp_path: Path) -> None:
    sug_dir = tmp_path / "suggestions"
    logs_dir = tmp_path / "logs"
    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="fake-cheap",
        endpoint="http://fake",
        api_key_env="",
    )
    payload = {
        "title": "Clarify reflection overview counts",
        "suggestion": "Show class counts next to open_suggestions.",
        "rationale": "Helps gauge queue shape.",
        "class": "unsure",
        "participation_preference": "trusts_judgment",
        "triage_reason": "minor UX tweak, no strong view",
    }
    llm = _ScriptedSuggestionLLM(
        [CompletionResult(json.dumps(payload), (), "cheap", "fake-cheap", "http://fake", 50, 25)]
    )
    out, _pt, _ct = _execute_suggestion_action(
        llm=llm,
        tier=tier,
        shelf_text="SHELF",
        context_text="CTX",
        intent_note="File small reflection idea",
        suggestions_dir=sug_dir,
        logs_dir=logs_dir,
    )
    assert out["status"] == "filed"
    assert out["class"] == "unsure"
    assert out["participation_preference"] == "trusts_judgment"

    stored = list_suggestions(suggestions_dir=sug_dir)
    assert len(stored) == 1
    assert stored[0]["class"] == "unsure"
    assert stored[0]["participation_preference"] == "trusts_judgment"
    assert stored[0]["triage_reason"] == "minor UX tweak, no strong view"


def test_suggestions_drawer_badges_filters_and_outcome_post(
    isolated_suggestion_web: dict[str, Path],
) -> None:
    sug_dir = isolated_suggestion_web["suggestions_dir"]
    rec_def = file_suggestion(
        title="Drawer defect item",
        suggestion="Fix filter reset bug.",
        suggestion_class="defect",
        participation_preference="wants_review",
        triage_reason="blocks quick triage",
        suggestions_dir=sug_dir,
    )
    file_suggestion(
        title="Drawer unsure item",
        suggestion="Maybe add keyboard shortcut.",
        suggestion_class="unsure",
        participation_preference="trusts_judgment",
        triage_reason="low confidence polish",
        suggestions_dir=sug_dir,
    )

    guest = Client()
    assert guest.login(username="lucas", password="lucas-password") is True
    assert guest.get("/drawers/suggestions/?class=defect").status_code == 403

    host = Client(enforce_csrf_checks=True)
    assert host.login(username="host", password="host-password") is True
    host.get("/", follow=True)
    token = host.cookies["csrftoken"].value

    resp = host.get("/drawers/suggestions/?class=defect")
    assert resp.status_code == 200
    html = resp.content.decode("utf-8")
    assert "Drawer defect item" in html
    assert "Drawer unsure item" not in html
    assert "blocks quick triage" in html
    assert "wants_review" in html

    post_resp = host.post(
        f"/suggestions/{rec_def['suggestion_id']}/respond/",
        {
            "csrfmiddlewaretoken": token,
            "status": "implemented",
            "response_text": "Reviewed and fixed together.",
            "preference_held": "true",
            "outcome_note": "The companion verified the patch before merge.",
        },
    )
    assert post_resp.status_code == 200
    post_html = post_resp.content.decode("utf-8")
    assert "pref held" in post_html
    assert "The companion verified the patch before merge." in post_html
