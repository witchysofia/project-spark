"""Isolated tests for Per-(entity, file) Shelf Write Policy Table (`sug_f6dd1d51a0ca`)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from companion.memory.autonomy import revert_change_to_backup
from companion.memory.promotion import promote_draft, propose_memory_update
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.shelf_policy import (
    ShelfPolicyError,
    derive_scrutiny,
    load_shelf_policy_table,
    parse_shelf_policy_rows,
    summarize_shared_shelf_draft_clustering,
    validate_shelf_policy_for_entity,
)
from companion.memory.shelf_proposals import create_shelf_proposal


def _build_two_resident_policy() -> dict:
    return {
        "rows": [
            # Azoth (no format.md!)
            {"entity": "azoth", "file": "charter.md", "governing_description": "Core charter", "failure_mode": "erosion", "mode": "draft_approval"},
            {"entity": "azoth", "file": "stance.md", "governing_description": "Stance anchors", "failure_mode": "erosion", "mode": "draft_approval"},
            {"entity": "azoth", "file": "voice_anchors.md", "governing_description": "Voice anchors", "failure_mode": "erosion", "mode": "reverse_only"},
            {"entity": "azoth", "file": "tryouts.md", "governing_description": "Active tryouts", "failure_mode": "loud", "mode": "draft_approval"},
            {"entity": "azoth", "file": "emotions.md", "governing_description": "Emotion vocabulary", "failure_mode": "silent", "mode": "direct"},
            {"entity": "azoth", "file": "cue_index.md", "governing_description": "Fallback cues", "failure_mode": "silent", "mode": "soft_approval", "reject_window_h": 72},
            # Morgana (has format.md, voice_anchors is draft_approval)
            {"entity": "morgana", "file": "charter.md", "governing_description": "Core charter", "failure_mode": "erosion", "mode": "draft_approval"},
            {"entity": "morgana", "file": "stance.md", "governing_description": "Stance anchors", "failure_mode": "erosion", "mode": "draft_approval"},
            {"entity": "morgana", "file": "voice_anchors.md", "governing_description": "Voice anchors", "failure_mode": "erosion", "mode": "draft_approval"},
            {"entity": "morgana", "file": "tryouts.md", "governing_description": "Active tryouts", "failure_mode": "loud", "mode": "draft_approval"},
            {"entity": "morgana", "file": "emotions.md", "governing_description": "Emotion vocabulary", "failure_mode": "silent", "mode": "direct"},
            {"entity": "morgana", "file": "format.md", "governing_description": "Turn format contract", "failure_mode": "loud", "mode": "draft_approval"},
            {"entity": "morgana", "file": "cue_index.md", "governing_description": "Fallback cues", "failure_mode": "silent", "mode": "soft_approval", "reject_window_h": 72},
        ]
    }


def test_shelf_policy_schema_derived_scrutiny_and_non_redundancy() -> None:
    assert derive_scrutiny("loud") == "standard"
    assert derive_scrutiny("silent") == "high"
    assert derive_scrutiny("erosion") == "highest"
    with pytest.raises(ShelfPolicyError):
        derive_scrutiny("unknown_tier")

    table = parse_shelf_policy_rows(_build_two_resident_policy())
    # Non-redundancy proof: scrutiny does NOT track mode 1:1.
    assert table[("morgana", "emotions.md")].mode == "direct"
    assert table[("morgana", "emotions.md")].scrutiny == "high"
    assert table[("morgana", "cue_index.md")].mode == "soft_approval"
    assert table[("morgana", "cue_index.md")].scrutiny == "high"
    assert table[("morgana", "format.md")].mode == "draft_approval"
    assert table[("morgana", "format.md")].scrutiny == "standard"
    assert table[("morgana", "charter.md")].scrutiny == "highest"

    # Fail-closed rejections: hand-typed scrutiny, unknown mode, missing/zero reject_window_h.
    with pytest.raises(ShelfPolicyError, match="hand-type"):
        parse_shelf_policy_rows({"rows": [{"entity": "a", "file": "charter.md", "governing_description": "x", "failure_mode": "erosion", "scrutiny": "highest", "mode": "draft_approval"}]})
    with pytest.raises(ShelfPolicyError, match="unknown mode"):
        parse_shelf_policy_rows({"rows": [{"entity": "a", "file": "charter.md", "governing_description": "x", "failure_mode": "erosion", "mode": "auto"}]})
    with pytest.raises(ShelfPolicyError, match="reject_window_h"):
        parse_shelf_policy_rows({"rows": [{"entity": "a", "file": "cue_index.md", "governing_description": "x", "failure_mode": "silent", "mode": "soft_approval"}]})
    with pytest.raises(ShelfPolicyError, match="reject_window_h"):
        parse_shelf_policy_rows({"rows": [{"entity": "a", "file": "cue_index.md", "governing_description": "x", "failure_mode": "silent", "mode": "soft_approval", "reject_window_h": 0}]})


def test_shelf_policy_bidirectional_and_migration_validation(tmp_path: Path) -> None:
    az_shelf = tmp_path / "azoth" / "shelf"
    materialize_starter_shelf(az_shelf)
    (az_shelf / "format.md").unlink(missing_ok=True)
    table = parse_shelf_policy_rows(_build_two_resident_policy())

    # Exact match passes with zero errors.
    ok_errs = validate_shelf_policy_for_entity(
        entity_slug="azoth",
        shelf_dir=az_shelf,
        companion_cfg=SimpleNamespace(format_shelf_enabled=False, tryouts_draft_enabled=True),
        policy_table=table,
    )
    assert ok_errs == []

    # Migration mismatch (tryouts_draft_enabled=False vs policy mode='draft_approval') fails closed!
    mig_errs = validate_shelf_policy_for_entity(
        entity_slug="azoth",
        shelf_dir=az_shelf,
        companion_cfg=SimpleNamespace(format_shelf_enabled=False, tryouts_draft_enabled=False),
        policy_table=table,
    )
    assert any("migration mismatch" in e and "tryouts.md" in e for e in mig_errs)

    # Extra live file on disk with no policy row fails closed!
    (az_shelf / "extra.md").write_text("# Extra\n", encoding="utf-8")
    missing_row_errs = validate_shelf_policy_for_entity(
        entity_slug="azoth",
        shelf_dir=az_shelf,
        companion_cfg=SimpleNamespace(format_shelf_enabled=False, tryouts_draft_enabled=True),
        policy_table=table,
    )
    assert any("missing row" in e and "extra.md" in e for e in missing_row_errs)
    (az_shelf / "extra.md").unlink()

    # Policy row for file absent on disk (Morgana's table applied to Azoth's shelf without format.md) fails closed!
    m_errs = validate_shelf_policy_for_entity(
        entity_slug="morgana",
        shelf_dir=az_shelf,
        companion_cfg=SimpleNamespace(format_shelf_enabled=True, tryouts_draft_enabled=True),
        policy_table=table,
    )
    assert any("does not exist on disk" in e and "format.md" in e for e in m_errs)


def test_shelf_policy_per_entity_drafts_erosion_scrutiny_and_soft_approval(tmp_path: Path) -> None:
    policy_path = tmp_path / "config" / "shelf_policy.json"
    policy_path.parent.mkdir(parents=True, exist_ok=True)
    policy_path.write_text(json.dumps(_build_two_resident_policy(), indent=2), encoding="utf-8")
    assert load_shelf_policy_table(policy_path=policy_path, required=True) is not None

    shelf_dir = tmp_path / "data" / "shelf"
    drafts_dir = tmp_path / "data" / "drafts"
    changes_dir = tmp_path / "data" / "changes"
    backups_dir = tmp_path / "data" / "backups"
    proposals_dir = tmp_path / "data" / "shelf_proposals"
    changelog_path = tmp_path / "data" / "changelog.json"
    ops_db = tmp_path / "data" / "db" / "ops.sqlite"
    materialize_starter_shelf(shelf_dir)
    t0 = dt.datetime(2026, 12, 12, 18, 0, 0, tzinfo=dt.timezone.utc)

    # 1. Per-entity difference: voice_anchors.md is reverse_only for Azoth, draft_approval for Morgana.
    with pytest.raises(PermissionError):
        propose_memory_update(
            target="data/shelf/voice_anchors.md",
            operation="replace_file",
            payload={"content": "# Voice\nUpdated."},
            rationale="Azoth test",
            drafts_dir=drafts_dir,
            shelf_dir=shelf_dir,
            entity_slug="azoth",
            policy_path=policy_path,
        )
    m_voice = propose_memory_update(
        target="data/shelf/voice_anchors.md",
        operation="replace_file",
        payload={"content": "# Voice\nMorgana update."},
        rationale="Morgana voice edit",
        drafts_dir=drafts_dir,
        shelf_dir=shelf_dir,
        entity_slug="morgana",
        policy_path=policy_path,
    )
    assert m_voice["status"] == "pending"
    assert m_voice["scrutiny"] == "highest"

    # 2. Bidirectional erosion scrutiny: charter.md requires `protection_preserved` from BOTH sides!
    with pytest.raises(ValueError, match="protection_preserved"):
        propose_memory_update(
            target="data/shelf/charter.md",
            operation="replace_file",
            payload={"content": "# Charter\nRevised."},
            rationale="Clarify clause",
            drafts_dir=drafts_dir,
            shelf_dir=shelf_dir,
            entity_slug="morgana",
            policy_path=policy_path,
        )
    c_draft = propose_memory_update(
        target="data/shelf/charter.md",
        operation="replace_file",
        payload={
            "content": "# Charter\nRevised with boundary intact.",
            "protection_preserved": "Keeps non-coercion clause verbatim while clarifying wording.",
        },
        rationale="Clarify clause",
        drafts_dir=drafts_dir,
        shelf_dir=shelf_dir,
        entity_slug="morgana",
        policy_path=policy_path,
    )
    assert c_draft["scrutiny"] == "highest"
    promote_draft(
        c_draft["draft_id"],
        review_note="Verified protection intact.",
        drafts_dir=drafts_dir,
        shelf_dir=shelf_dir,
        backups_dir=backups_dir,
        ops_db_path=ops_db,
        changelog_path=changelog_path,
        entity_slug="morgana",
        policy_path=policy_path,
    )
    assert "boundary intact" in (shelf_dir / "charter.md").read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="protection_preserved"):
        create_shelf_proposal(
            filename="charter.md",
            proposed_content="# Charter\nHost edit.",
            rationale="Host tweak",
            shelf_dir=shelf_dir,
            proposals_dir=proposals_dir,
            entity_slug="azoth",
            policy_path=policy_path,
        )
    p_ok = create_shelf_proposal(
        filename="charter.md",
        proposed_content="# Charter\nHost edit keeping guard.",
        rationale="Host tweak",
        protection_preserved="Preserves diary privacy clause untouched.",
        shelf_dir=shelf_dir,
        proposals_dir=proposals_dir,
        entity_slug="azoth",
        policy_path=policy_path,
    )
    assert p_ok["scrutiny"] == "highest"

    # 3. soft_approval on cue_index.md: live immediately + backup + 72h revert window!
    orig_cues = (shelf_dir / "cue_index.md").read_text(encoding="utf-8")
    soft_res = propose_memory_update(
        target="data/shelf/cue_index.md",
        operation="upsert_cue_entry",
        payload={"block_id": "interests", "cues": ["soft_approval_cue_test"]},
        rationale="Add cue via soft approval.",
        drafts_dir=drafts_dir,
        shelf_dir=shelf_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        changelog_path=changelog_path,
        entity_slug="morgana",
        policy_path=policy_path,
        now_utc=t0,
    )
    assert soft_res["status"] == "applied_soft_approval"
    assert soft_res["scrutiny"] == "high"
    assert soft_res["reject_window_h"] == 72
    assert "soft_approval_cue_test" in (shelf_dir / "cue_index.md").read_text(encoding="utf-8")

    # Reverting past 72h fails closed; reverting within 72h restores verbatim!
    with pytest.raises(PermissionError, match="expired"):
        revert_change_to_backup(
            soft_res["change_id"],
            reason="Too late.",
            changes_dir=changes_dir,
            backups_dir=backups_dir,
            shelf_dir=shelf_dir,
            changelog_path=changelog_path,
            now_utc=t0 + dt.timedelta(hours=73),
        )
    revert_change_to_backup(
        soft_res["change_id"],
        reason="Revert cue within window.",
        changes_dir=changes_dir,
        backups_dir=backups_dir,
        shelf_dir=shelf_dir,
        changelog_path=changelog_path,
        now_utc=t0 + dt.timedelta(hours=12),
    )
    assert (shelf_dir / "cue_index.md").read_text(encoding="utf-8") == orig_cues

    # 4. Shared clustering instrument sees drafts & proposals across shelf files.
    cluster = summarize_shared_shelf_draft_clustering(base_dir=tmp_path, policy_path=policy_path)
    assert cluster["totals_by_file"]["charter.md"] == 2
    assert cluster["totals_by_file"]["voice_anchors.md"] == 1
