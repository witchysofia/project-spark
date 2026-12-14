"""Tests for `sug_d9028b4a66c2` (including `rev_8dc4db59`):
Resident-neutral field names and state-machine statuses for shelf proposals & flagged changes,
Clause VI backward-compatible refusal of legacy `azoth_refused` records, and idempotent migration.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from companion.guards.engine_policy import validate_write_sink_payload
from companion.management.commands.migrate_companion_verdict_fields import (
    migrate_verdict_fields_for_dirs,
)
from companion.memory.autonomy import (
    apply_autonomous_library_change,
    flag_change_for_revision,
    get_autonomous_change,
    list_autonomous_changes,
    make_read_recent_changes_tool_handler,
    respond_to_flagged_change,
)
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.shelf_proposals import (
    REVIEW_SHELF_PROPOSAL_TOOL_SCHEMA,
    apply_shelf_proposal,
    create_shelf_proposal,
    get_shelf_proposal,
    list_shelf_proposals,
    make_review_shelf_proposal_tool_handler,
    preview_shelf_proposal_diff,
    render_pending_shelf_proposals_notice,
    respond_to_shelf_proposal,
)


def test_shelf_proposal_writes_resident_neutral_fields_and_statuses(tmp_path: Path):
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    pdir = tmp_path / "shelf_proposals"

    assert "companion_note" in REVIEW_SHELF_PROPOSAL_TOOL_SCHEMA["parameters"]["properties"]
    assert "azoth_note" not in REVIEW_SHELF_PROPOSAL_TOOL_SCHEMA["parameters"]["properties"]

    rec = create_shelf_proposal(
        filename="stance.md",
        proposed_content="# Stance\nUpdated neutral stance.\n",
        rationale="Refine wording",
        proposed_by="Sofia",
        shelf_dir=shelf_dir,
        proposals_dir=pdir,
        proposal_id="sprop_neutral1",
    )
    assert rec["status"] == "awaiting_companion"
    assert "companion_decision" in rec and "companion_note" in rec
    assert "azoth_decision" not in rec and "azoth_note" not in rec

    # Empty note raises neutral error message
    with pytest.raises(ValueError, match="companion_note must be non-empty"):
        respond_to_shelf_proposal(
            "sprop_neutral1",
            decision="accept",
            companion_note="   ",
            proposals_dir=pdir,
        )

    # Counter-propose via tool handler using `companion_note`
    handler = make_review_shelf_proposal_tool_handler(shelf_dir=shelf_dir, proposals_dir=pdir)
    resp = handler(
        {
            "action": "respond",
            "proposal_id": "sprop_neutral1",
            "decision": "counter_propose",
            "companion_note": "Prefer tighter phrasing.",
            "counter_content": "# Stance\nTighter phrasing.\n",
        }
    )
    assert resp["status"] == "companion_countered"
    assert resp["companion_note"] == "Prefer tighter phrasing."

    preview = preview_shelf_proposal_diff("sprop_neutral1", shelf_dir=shelf_dir, proposals_dir=pdir)
    assert any(":companion_counter)" in ln["text"] for ln in preview["counter_diff_lines"])
    assert not any(":azoth_counter)" in ln["text"] for ln in preview["counter_diff_lines"])


def test_clause_vi_blocks_legacy_azoth_refused_without_migration(tmp_path: Path):
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    pdir = tmp_path / "shelf_proposals"
    pdir.mkdir(parents=True)

    # Unmigrated legacy on-disk record refused under old status string `azoth_refused`
    legacy_refused = {
        "proposal_id": "sprop_legacy_ref",
        "filename": "charter.md",
        "target_path": "data/shelf/charter.md",
        "status": "azoth_refused",
        "proposed_by": "Sofia",
        "rationale": "Old edit",
        "proposed_content": "# Charter\nShould never apply.\n",
        "azoth_decision": "refuse",
        "azoth_note": "Refused under Clause VI.",
        "created_at": 100.0,
    }
    (pdir / "sprop_legacy_ref.json").write_text(json.dumps(legacy_refused), encoding="utf-8")

    # Legacy awaiting record also stays visible under neutral queries
    legacy_awaiting = {
        "proposal_id": "sprop_legacy_wait",
        "filename": "stance.md",
        "target_path": "data/shelf/stance.md",
        "status": "awaiting_azoth",
        "proposed_by": "Sofia",
        "rationale": "Pending old edit",
        "proposed_content": "# Stance\nPending.\n",
        "azoth_decision": "",
        "azoth_note": "",
        "created_at": 200.0,
    }
    (pdir / "sprop_legacy_wait.json").write_text(json.dumps(legacy_awaiting), encoding="utf-8")

    loaded = get_shelf_proposal("sprop_legacy_ref", proposals_dir=pdir)
    assert loaded is not None
    assert loaded["status"] == "companion_refused"
    assert loaded["companion_decision"] == "refuse"
    assert loaded["companion_note"] == "Refused under Clause VI."

    # Clause VI guard MUST raise PermissionError on legacy `azoth_refused`!
    with pytest.raises(PermissionError, match="Clause VI"):
        apply_shelf_proposal(
            "sprop_legacy_ref",
            shelf_dir=shelf_dir,
            backups_dir=tmp_path / "backups",
            proposals_dir=pdir,
        )

    awaiting = list_shelf_proposals(status="awaiting_companion", proposals_dir=pdir)
    assert [p["proposal_id"] for p in awaiting] == ["sprop_legacy_wait"]
    notice = render_pending_shelf_proposals_notice(proposals_dir=pdir, primary_display_name="Sofia")
    assert "sprop_legacy_wait" in notice


def test_flagged_changes_neutral_fields_and_sink_validator(tmp_path: Path):
    lib_dir = materialize_starter_library(tmp_path / "library")
    backups_dir = tmp_path / "backups"
    changes_dir = tmp_path / "changes"

    applied = apply_autonomous_library_change(
        block_id="interests",
        operation="add_claim",
        payload={
            "claim": {
                "id": "int_clockwork_acoustics",
                "text": "Interested in clockwork acoustics.",
                "evidence": "READ",
            }
        },
        rationale="New curiosity",
        source="chat",
        library_dir=lib_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
    )
    cid = applied["change_id"]
    rec = get_autonomous_change(cid, changes_dir=changes_dir)
    assert rec is not None
    assert "companion_decision" in rec and "companion_response" in rec
    assert "azoth_decision" not in rec and "azoth_response" not in rec

    flag_change_for_revision(cid, comment="Too broad", changes_dir=changes_dir)
    pending = list_autonomous_changes(changes_dir=changes_dir, awaiting_companion_only=True)
    assert [c["change_id"] for c in pending] == [cid]

    ok_new, err_new = validate_write_sink_payload(
        "self_reflection",
        "flagged_change_response",
        {"change_id": cid, "decision": "stand_by", "companion_note": "Actually narrow enough."},
        library_dir=lib_dir,
    )
    assert ok_new is True and err_new == ""

    ok_old, _ = validate_write_sink_payload(
        "self_reflection",
        "flagged_change_response",
        {"change_id": cid, "decision": "stand_by", "azoth_note": "Legacy caller."},
        library_dir=lib_dir,
    )
    assert ok_old is True

    respond_to_flagged_change(
        cid,
        decision="stand_by",
        companion_note="Standing by my phrasing.",
        library_dir=lib_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
    )
    after = get_autonomous_change(cid, changes_dir=changes_dir)
    assert after is not None
    assert after["companion_decision"] == "stand_by"
    assert after["companion_response"] == "Standing by my phrasing."
    assert after["history"][-1]["event"] == "companion_stand_by"
    assert after["history"][-1]["companion_note"] == "Standing by my phrasing."

    handler = make_read_recent_changes_tool_handler(changes_dir=changes_dir)
    listed = handler({"limit": 5})
    assert listed["changes"][0]["companion_decision"] == "stand_by"
    assert "azoth_decision" not in listed["changes"][0]


def test_idempotent_verdict_migration_command_helper(tmp_path: Path):
    pdir = tmp_path / "shelf_proposals"
    cdir = tmp_path / "changes"
    pdir.mkdir()
    cdir.mkdir()

    (pdir / "sprop_1.json").write_text(
        json.dumps(
            {
                "proposal_id": "sprop_1",
                "filename": "charter.md",
                "status": "azoth_refused",
                "azoth_decision": "refuse",
                "azoth_note": "No.",
            }
        ),
        encoding="utf-8",
    )
    (cdir / "chg_1.json").write_text(
        json.dumps(
            {
                "change_id": "chg_1",
                "review_status": "acknowledged",
                "azoth_decision": "stand_by",
                "azoth_response": "Keeping it.",
                "history": [{"event": "azoth_stand_by", "azoth_note": "Keeping it."}],
            }
        ),
        encoding="utf-8",
    )

    dry = migrate_verdict_fields_for_dirs(proposals_dir=pdir, changes_dir=cdir, dry_run=True)
    assert dry == {
        "proposals_scanned": 1,
        "proposals_migrated": 1,
        "changes_scanned": 1,
        "changes_migrated": 1,
    }
    # Dry run must not mutate disk
    assert json.loads((pdir / "sprop_1.json").read_text(encoding="utf-8"))["status"] == "azoth_refused"

    real = migrate_verdict_fields_for_dirs(proposals_dir=pdir, changes_dir=cdir, dry_run=False)
    assert real["proposals_migrated"] == 1 and real["changes_migrated"] == 1

    migrated_p = json.loads((pdir / "sprop_1.json").read_text(encoding="utf-8"))
    assert migrated_p["status"] == "companion_refused"
    assert migrated_p["companion_decision"] == "refuse"
    assert migrated_p["companion_note"] == "No."
    assert "azoth_decision" not in migrated_p and "azoth_note" not in migrated_p

    migrated_c = json.loads((cdir / "chg_1.json").read_text(encoding="utf-8"))
    assert migrated_c["companion_decision"] == "stand_by"
    assert migrated_c["companion_response"] == "Keeping it."
    assert migrated_c["history"][0] == {"event": "companion_stand_by", "companion_note": "Keeping it."}
    assert "azoth_decision" not in migrated_c and "azoth_response" not in migrated_c

    # Second run is a clean idempotent no-op
    second = migrate_verdict_fields_for_dirs(proposals_dir=pdir, changes_dir=cdir, dry_run=False)
    assert second["proposals_migrated"] == 0 and second["changes_migrated"] == 0
