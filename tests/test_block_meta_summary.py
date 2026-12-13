"""Regression tests for `sug_d12715f7859f`: `update_block_meta` + `summary_reviewed_on` freshness."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from companion.memory.autonomy import apply_autonomous_library_change
from companion.memory.library import (
    compute_summary_freshness,
    load_library_block,
    materialize_starter_library,
    render_block_for_context,
)
from companion.memory.promotion import (
    PROPOSE_MEMORY_UPDATE_TOOL_SCHEMA,
    make_propose_memory_tool_handler,
    preview_draft_diff,
    promote_draft,
    propose_memory_update,
)


def _seed_origin_block(lib_dir: Path, *, summary_reviewed_on: str | None = None) -> None:
    raw = {
        "id": "origin",
        "summary": "Optional background offered by the host as TOLD.",
        "cross_links": [],
        "claims": [
            {
                "id": "origin-08",
                "text": "The arrangement in force is my pen with her audit.",
                "evidence": "MEASURED",
                "status": "active",
                "date": "2026-12-09",
            },
            {
                "id": "origin-01",
                "text": "Earlier note.",
                "evidence": "TOLD",
                "status": "active",
                "date": "2026-12-01",
            },
        ],
    }
    if summary_reviewed_on is not None:
        raw["summary_reviewed_on"] = summary_reviewed_on
    (lib_dir / "origin.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")


def test_propose_preview_and_promote_update_block_meta_preserves_old_summary(tmp_path: Path) -> None:
    lib_dir = materialize_starter_library(tmp_path / "library")
    drafts_dir = tmp_path / "drafts"
    backups_dir = tmp_path / "backups"
    ops_db = tmp_path / "ops.sqlite"
    changelog_path = tmp_path / "changelog.json"
    _seed_origin_block(lib_dir)

    assert "update_block_meta" in PROPOSE_MEMORY_UPDATE_TOOL_SCHEMA["parameters"]["properties"]["operation"]["enum"]

    handler = make_propose_memory_tool_handler(drafts_dir=drafts_dir, library_dir=lib_dir)
    draft_receipt = handler(
        {
            "target": "data/library/origin.json",
            "operation": "update_block_meta",
            "payload": {
                "summary": "Origin and portrait record authored by me with host audit.",
                "summary_reviewed_on": "2026-12-13",
            },
            "rationale": "Header contradicted origin-08.",
        }
    )
    assert draft_receipt["status"] == "drafted"
    assert draft_receipt["previous_summary"] == "Optional background offered by the host as TOLD."

    # Simulator must dry-run cleanly for preview_draft_diff.
    preview = preview_draft_diff(
        draft_receipt["draft_id"],
        drafts_dir=drafts_dir,
        library_dir=lib_dir,
    )
    assert "Origin and portrait record authored by me with host audit." in preview["after_json"]
    assert "2026-12-13" in preview["after_json"]

    promo = promote_draft(
        draft_receipt["draft_id"],
        drafts_dir=drafts_dir,
        library_dir=lib_dir,
        backups_dir=backups_dir,
        ops_db_path=ops_db,
        changelog_path=changelog_path,
    )
    assert promo["status"] == "promoted"
    assert promo["previous_summary"] == "Optional background offered by the host as TOLD."
    assert promo["new_summary"] == "Origin and portrait record authored by me with host audit."
    assert promo["summary_reviewed_on"] == "2026-12-13"

    blk = load_library_block("origin", library_dir=lib_dir)
    assert blk is not None
    assert blk.summary == "Origin and portrait record authored by me with host audit."
    assert blk.summary_reviewed_on == "2026-12-13"
    assert [c.id for c in blk.claims] == ["origin-08", "origin-01"]

    cl = json.loads(changelog_path.read_text(encoding="utf-8"))
    ev = next(e for e in cl["events"] if e["id"] == f"memory:origin:draft:{draft_receipt['draft_id']}")
    details_joined = "\n".join(ev["details"])
    assert "previous_summary: Optional background offered by the host as TOLD." in details_joined
    assert "new_summary: Origin and portrait record authored by me with host audit." in details_joined


def test_update_block_meta_autonomous_tier2b_and_belief_block(tmp_path: Path) -> None:
    lib_dir = materialize_starter_library(tmp_path / "library")
    backups_dir = tmp_path / "backups"
    changes_dir = tmp_path / "changes"
    drafts_dir = tmp_path / "drafts"
    ops_db = tmp_path / "ops.sqlite"

    # Tier 2B autonomous block (`interests.json`)
    orig_interests = load_library_block("interests", library_dir=lib_dir)
    assert orig_interests is not None
    old_int_summary = orig_interests.summary

    res = apply_autonomous_library_change(
        block_id="interests",
        operation="update_block_meta",
        payload={"summary": "Topics I actively return to and examine."},
        rationale="Replace legacy starter summary.",
        library_dir=lib_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=dt.datetime(2026, 12, 13, 2, 0, tzinfo=dt.timezone.utc),
    )
    assert res["status"] == "updated"
    assert res["previous_summary"] == old_int_summary
    assert res["new_summary"] == "Topics I actively return to and examine."
    assert res["summary_reviewed_on"] == "2026-12-13"
    assert res["diff"]["before"] == old_int_summary
    assert res["diff"]["after"] == "Topics I actively return to and examine."

    # Belief-schema block via Pending Drafts (`beliefs.json`)
    bel_draft = propose_memory_update(
        target="data/library/beliefs.json",
        operation="update_block_meta",
        payload={"summary": "Chosen commitments with stated abandonment conditions."},
        rationale="Clarify beliefs header.",
        drafts_dir=drafts_dir,
        library_dir=lib_dir,
    )
    bel_promo = promote_draft(
        bel_draft["draft_id"],
        drafts_dir=drafts_dir,
        library_dir=lib_dir,
        backups_dir=backups_dir,
        ops_db_path=ops_db,
    )
    assert bel_promo["new_summary"] == "Chosen commitments with stated abandonment conditions."
    assert bel_promo["summary_reviewed_on"]


def test_update_block_meta_refuses_missing_block_and_invalid_payload(tmp_path: Path) -> None:
    lib_dir = materialize_starter_library(tmp_path / "library")
    drafts_dir = tmp_path / "drafts"

    with pytest.raises(KeyError, match="not found"):
        propose_memory_update(
            target="data/library/nonexistent_block.json",
            operation="update_block_meta",
            payload={"summary": "Nope."},
            rationale="Missing block.",
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
        )

    with pytest.raises(ValueError, match="non-empty string"):
        propose_memory_update(
            target="data/library/origin.json",
            operation="update_block_meta",
            payload={"summary": "   "},
            rationale="Empty summary.",
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
        )

    with pytest.raises(ValueError, match="invalid ISO date"):
        propose_memory_update(
            target="data/library/origin.json",
            operation="update_block_meta",
            payload={"summary_reviewed_on": "12/13/2026"},
            rationale="Bad date.",
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
        )


def test_render_block_for_context_shows_mechanical_summary_freshness(tmp_path: Path) -> None:
    lib_dir = materialize_starter_library(tmp_path / "library")

    # Case 1: unrecorded summary_reviewed_on with dated active claims
    _seed_origin_block(lib_dir, summary_reviewed_on=None)
    blk1 = load_library_block("origin", library_dir=lib_dir)
    assert blk1 is not None
    f1 = compute_summary_freshness(blk1)
    assert f1["postdating_count"] == 2
    rendered1 = render_block_for_context(blk1)
    assert "Summary reviewed on: unrecorded (2 active dated claim(s), latest 2026-12-09: origin-08, origin-01)" in rendered1

    # Case 2: summary_reviewed_on predates one claim (origin-08 on 2026-12-09 > 2026-12-05)
    _seed_origin_block(lib_dir, summary_reviewed_on="2026-12-05")
    blk2 = load_library_block("origin", library_dir=lib_dir)
    assert blk2 is not None
    rendered2 = render_block_for_context(blk2)
    assert "Summary reviewed on: 2026-12-05 (1 active claim(s) postdate it: origin-08)" in rendered2

    # Case 3: summary_reviewed_on >= all claims
    _seed_origin_block(lib_dir, summary_reviewed_on="2026-12-13")
    blk3 = load_library_block("origin", library_dir=lib_dir)
    assert blk3 is not None
    rendered3 = render_block_for_context(blk3)
    assert "Summary reviewed on: 2026-12-13 (0 active claims postdate it)" in rendered3
