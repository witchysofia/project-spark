"""Regression tests for cue_index.md draft preview/promotion (`description` alias, dry-run validation, HTMX modal errors)."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from django.contrib.auth.models import User
from django.test import Client

from companion.memory.promotion import (
    preview_draft_diff,
    promote_draft,
    propose_memory_update,
)
from companion.memory.router import match_cue_blocks
from companion.memory.shelf import materialize_starter_shelf


def test_cue_index_draft_with_description_alias_previews_and_promotes_cleanly(
    tmp_path: Path,
) -> None:
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    drafts_dir = tmp_path / "drafts"
    backups_dir = tmp_path / "backups"
    ops_db = tmp_path / "ops.sqlite"

    # Match the exact shape of Azoth's pending `people/sofia` draft (`description` instead of `summary`).
    draft = propose_memory_update(
        target="data/shelf/cue_index.md",
        operation="upsert_cue_entry",
        payload={
            "block_id": "people/sofia",
            "description": "Azoth's own observations about Sofia rather than reference facts",
            "cues": ["your notes on me", "my card", "banca"],
        },
        rationale="Route people/sofia observations independently from human.json.",
        drafts_dir=drafts_dir,
        shelf_dir=shelf_dir,
    )

    preview = preview_draft_diff(
        draft["draft_id"],
        drafts_dir=drafts_dir,
        shelf_dir=shelf_dir,
    )
    assert preview["has_changes"] is True
    added = [ln["text"] for ln in preview["diff_lines"] if ln["kind"] == "add"]
    assert any("`people/sofia`" in ln and "observations about Sofia" in ln for ln in added)

    res = promote_draft(
        draft["draft_id"],
        drafts_dir=drafts_dir,
        shelf_dir=shelf_dir,
        backups_dir=backups_dir,
        ops_db_path=ops_db,
    )
    assert res["status"] == "promoted"

    from companion.memory.library import materialize_starter_library

    lib_dir = materialize_starter_library(tmp_path / "library")
    (lib_dir / "people" / "sofia.json").write_text(
        json.dumps(
            {
                "id": "people/sofia",
                "summary": "Notes on Sofia.",
                "cross_links": [],
                "claims": [],
            }
        ),
        encoding="utf-8",
    )
    matches = match_cue_blocks("show me my card", shelf_dir=shelf_dir, library_dir=lib_dir)
    assert any(m.id == "people/sofia" for m in matches)


def test_propose_memory_update_rejects_new_cue_entry_missing_both_summary_and_description(
    tmp_path: Path,
) -> None:
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    drafts_dir = tmp_path / "drafts"

    with pytest.raises(ValueError, match="requires a non-empty 'summary'"):
        propose_memory_update(
            target="data/shelf/cue_index.md",
            operation="upsert_cue_entry",
            payload={
                "block_id": "people/nobody_yet",
                "cues": ["nobody cue"],
            },
            rationale="Missing summary and description.",
            drafts_dir=drafts_dir,
            shelf_dir=shelf_dir,
        )

    assert not drafts_dir.exists() or list(drafts_dir.glob("*.json")) == []


def test_draft_diff_modal_htmx_shows_error_and_deny_button_instead_of_silent_400(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    drafts_dir = tmp_path / "drafts"
    drafts_dir.mkdir(parents=True, exist_ok=True)
    # Write a legacy broken draft directly to disk (missing both summary & description for a new block).
    broken_id = "draft_broken123456"
    (drafts_dir / f"{broken_id}.json").write_text(
        json.dumps(
            {
                "draft_id": broken_id,
                "status": "pending",
                "revision": 1,
                "target_kind": "cue_index",
                "target_path": "data/shelf/cue_index.md",
                "block_id": "cue_index",
                "operation": "upsert_cue_entry",
                "rationale": "Legacy broken draft.",
                "payload": {"block_id": "people/broken_test", "cues": ["broken cue"]},
                "created_at": 1700000000.0,
                "reviewed_at": None,
                "review_note": "",
                "resubmission_kind": "",
                "companion_response": "",
                "history": [],
            }
        ),
        encoding="utf-8",
    )

    from django.conf import settings

    monkeypatch.setattr(settings, "COMPANION_DATA_DIR", tmp_path)
    monkeypatch.setattr("companion.views.preview_draft_diff", lambda did: preview_draft_diff(did, drafts_dir=drafts_dir, shelf_dir=shelf_dir))
    monkeypatch.setattr("companion.views.get_draft", lambda did: json.loads((drafts_dir / f"{did}.json").read_text(encoding="utf-8")) if (drafts_dir / f"{did}.json").is_file() else None)

    sofia_user, _ = User.objects.get_or_create(username="sofia")
    sofia_user.set_password("pw")
    sofia_user.save()
    client = Client()
    assert client.login(username="sofia", password="pw")

    # Non-HTMX request still gets clean 400.
    raw_resp = client.get(f"/drafts/{broken_id}/diff/")
    assert raw_resp.status_code == 400
    assert "requires a non-empty 'summary'" in raw_resp.content.decode("utf-8")

    # HTMX button click gets a visible error modal with Deny enabled and Approve hidden!
    htmx_resp = client.get(f"/drafts/{broken_id}/diff/", HTTP_HX_REQUEST="true")
    assert htmx_resp.status_code == 200
    body = htmx_resp.content.decode("utf-8")
    assert "Cannot preview or apply this draft" in body
    assert "requires a non-empty &#x27;summary&#x27;" in body or "requires a non-empty 'summary'" in body
    assert "Deny with Justification" in body
    assert "Approve &amp; Push Live" not in body
