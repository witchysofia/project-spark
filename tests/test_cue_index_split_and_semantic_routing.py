"""Tests for Phase 2 (`sug_2995c3eb9716` cue_index unrendering + per-block JSON cues,
`sug_bf411988e034` fail-closed empty Tier 1 shelf files) and Phase 3 (semantic cue hints).
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from companion.management.commands.migrate_cue_index_to_blocks import (
    migrate_cue_index_to_blocks,
)
from companion.memory.autonomy import apply_autonomous_library_change
from companion.memory.library import (
    LibraryValidationError,
    load_library_block,
    materialize_starter_library,
    parse_library_block,
)
from companion.memory.promotion import promote_draft, propose_memory_update
from companion.memory.router import (
    load_effective_cue_entries,
    match_cue_blocks,
    route_phrase,
)
from companion.memory.shelf import (
    CUE_INDEX_FILENAME,
    SHELF_FILENAMES,
    assert_live_shelves_present,
    load_shelf,
    materialize_starter_shelf,
    validate_live_shelf_files,
)


def test_cue_index_unrendered_from_tier1_shelf_while_routing_works(tmp_path: Path) -> None:
    """cue_index.md is excluded from Tier 1 prompt rendering while staying on disk for routing."""
    assert CUE_INDEX_FILENAME not in SHELF_FILENAMES

    shelf_dir = tmp_path / "shelf"
    lib_dir = tmp_path / "library"
    materialize_starter_shelf(shelf_dir)
    materialize_starter_library(lib_dir)

    assert (shelf_dir / CUE_INDEX_FILENAME).is_file()
    cfg_path = tmp_path / "companion.json"
    cfg_path.write_text(
        json.dumps({"name": "Morgana", "primary_username": "sofia", "primary_display_name": "Sofia"}),
        encoding="utf-8",
    )

    bundle = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path)
    assert bundle.get_file("cue_index.md") is None
    assert "=== SHELF: cue_index.md ===" not in bundle.rendered_text

    # Deterministic routing STILL reads cue_index.md directly from disk cleanly.
    eff = load_effective_cue_entries(shelf_dir=shelf_dir, library_dir=lib_dir)
    assert eff.entries
    assert eff.cue_index_present is True
    assert eff.source == "cue_index_md"


def test_empty_or_whitespace_tier1_shelf_file_fails_closed(tmp_path: Path) -> None:
    """sug_bf411988e034: 0-byte or whitespace-only Tier 1 shelf files fail closed at load & boot."""
    base_dir = tmp_path / "instance"
    cfg_dir = base_dir / "config"
    shelf_dir = base_dir / "data" / "shelf"
    cfg_dir.mkdir(parents=True)
    cfg_path = cfg_dir / "companion.json"
    cfg_path.write_text(
        json.dumps({"name": "Azoth", "primary_username": "sofia", "primary_display_name": "Sofia"}),
        encoding="utf-8",
    )
    materialize_starter_shelf(shelf_dir)
    shutil.copyfile(shelf_dir / "stance.md", shelf_dir / "stance.example.md")

    # 1. Zero-byte stance.md MUST fail closed
    (shelf_dir / "stance.md").write_text("", encoding="utf-8")
    missing_zero = validate_live_shelf_files(shelf_dir=shelf_dir)
    assert [p.name for p in missing_zero] == ["stance.md"]
    with pytest.raises(FileNotFoundError, match="stance.md"):
        assert_live_shelves_present(base_dir=base_dir)
    with pytest.raises(ValueError, match="empty"):
        load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path)

    # 2. Whitespace-only charter.md MUST also fail closed
    (shelf_dir / "stance.md").write_text("# Stance\n\nHold ground.\n", encoding="utf-8")
    (shelf_dir / "charter.md").write_text("   \n\t\n  ", encoding="utf-8")
    missing_ws = validate_live_shelf_files(shelf_dir=shelf_dir)
    assert [p.name for p in missing_ws] == ["charter.md"]
    with pytest.raises(ValueError, match="empty"):
        load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path)


def test_per_block_json_cues_three_state_semantics_and_fail_closed_router(tmp_path: Path) -> None:
    """Verify block.cues non-empty override, [] explicit opt-out, omitted fallback, and error status."""
    shelf_dir = tmp_path / "shelf"
    lib_dir = tmp_path / "library"
    shelf_dir.mkdir()
    (lib_dir / "people").mkdir(parents=True)

    # Misspelled top-level cue keys are rejected explicitly by parse_library_block.
    for bad_key in ("cue", "cue_words", "cue_phrases"):
        with pytest.raises(LibraryValidationError, match=bad_key):
            parse_library_block(
                {"id": "interests", "summary": "Interests", bad_key: ["music"], "claims": []}
            )

    # Block 1: explicit JSON cues override cue_index.md
    (lib_dir / "interests.json").write_text(
        json.dumps(
            {
                "id": "interests",
                "summary": "Interests block",
                "cues": ["celestial mechanics", "orbital resonance"],
                "claims": [{"id": "i-1", "text": "Loves Kepler orbits.", "evidence": "TOLD", "status": "active"}],
            }
        ),
        encoding="utf-8",
    )
    # Block 2: explicit `"cues": []` disables routing even though cue_index.md mentions it!
    (lib_dir / "regrets.json").write_text(
        json.dumps(
            {
                "id": "regrets",
                "summary": "Regrets block",
                "cues": [],
                "claims": [{"id": "r-1", "text": "Private regret.", "evidence": "TOLD", "status": "active"}],
            }
        ),
        encoding="utf-8",
    )
    # Block 3: `"cues"` omitted -> falls back to cue_index.md
    (lib_dir / "positions.json").write_text(
        json.dumps(
            {
                "id": "positions",
                "summary": "Positions block",
                "claims": [{"id": "p-1", "text": "Evidence first.", "evidence": "TOLD", "status": "active"}],
            }
        ),
        encoding="utf-8",
    )
    # Block 4: `"cues"` omitted AND absent from cue_index.md -> unconfigured_blocks
    (lib_dir / "wants.json").write_text(
        json.dumps(
            {
                "id": "wants",
                "summary": "Wants block",
                "claims": [{"id": "w-1", "text": "Loud memory errors.", "evidence": "TOLD", "status": "active"}],
            }
        ),
        encoding="utf-8",
    )

    (shelf_dir / "cue_index.md").write_text(
        "# Cue Index\n\n"
        "- `interests` | Legacy interests | cues: old_legacy_cue\n"
        "- `regrets` | Legacy regrets | cues: regret, mistake\n"
        "- `positions` | Legacy positions | cues: stance, opinion\n",
        encoding="utf-8",
    )

    eff = load_effective_cue_entries(shelf_dir=shelf_dir, library_dir=lib_dir)
    assert eff.status == "degraded"  # because `wants` is unconfigured
    assert eff.source == "mixed"
    assert eff.explicitly_disabled_blocks == ("regrets",)
    assert eff.unconfigured_blocks == ("wants",)
    assert eff.routable_blocks == 2  # interests + positions

    # JSON cues win over legacy cue_index.md for `interests`:
    assert [m.id for m in match_cue_blocks("Tell me about orbital resonance.", shelf_dir=shelf_dir, library_dir=lib_dir)] == ["interests"]
    assert match_cue_blocks("old_legacy_cue", shelf_dir=shelf_dir, library_dir=lib_dir) == []

    # `"cues": []` suppresses `regrets` even though cue_index.md still has `regret`:
    assert match_cue_blocks("I feel regret about that.", shelf_dir=shelf_dir, library_dir=lib_dir) == []

    # Omitted `"cues"` on `positions` still routes via cue_index.md fallback:
    hit = route_phrase("What is your opinion on this?", shelf_dir=shelf_dir, library_dir=lib_dir)
    assert hit is not None and hit.id == "positions"

    # Fail-closed diagnostic: missing or unparseable cue_index.md with 0 JSON-cued blocks -> status='error'
    empty_shelf = tmp_path / "broken_shelf"
    empty_shelf.mkdir()
    plain_lib = tmp_path / "plain_lib"
    (plain_lib / "people").mkdir(parents=True)
    (plain_lib / "human.json").write_text(
        json.dumps({"id": "human", "summary": "Host facts", "claims": []}),
        encoding="utf-8",
    )
    err_missing = load_effective_cue_entries(shelf_dir=empty_shelf, library_dir=plain_lib)
    assert err_missing.status == "error"
    assert "missing" in err_missing.error.lower()

    (empty_shelf / "cue_index.md").write_text("# Broken file with no bullet rows\n", encoding="utf-8")
    err_unparseable = load_effective_cue_entries(shelf_dir=empty_shelf, library_dir=plain_lib)
    assert err_unparseable.status == "error"
    assert "0 valid cue entries" in err_unparseable.cue_index_parse_error


def test_update_cues_operation_in_promotion_autonomy_and_migration_command(tmp_path: Path) -> None:
    """Verify `update_cues` works in Pending Drafts & autonomous writes, plus CLI migration command."""
    data_dir = tmp_path / "data"
    shelf_dir = data_dir / "shelf"
    lib_dir = data_dir / "library"
    drafts_dir = data_dir / "drafts"
    backups_dir = data_dir / "backups"
    archive_dir = data_dir / "archive"
    changes_dir = data_dir / "changes"
    ops_db = data_dir / "db" / "ops.sqlite"
    materialize_starter_shelf(shelf_dir)
    materialize_starter_library(lib_dir)

    # 1. Host-authored `human.json`: Pending Draft `update_cues`
    draft = propose_memory_update(
        target="data/library/human.json",
        operation="update_cues",
        payload={"cues": ["sofia", "host preferences", "Sofia"]},  # dedupes case-insensitively
        rationale="Move host cues into human.json.",
        library_dir=lib_dir,
        drafts_dir=drafts_dir,
    )
    out = promote_draft(
        draft["draft_id"],
        library_dir=lib_dir,
        drafts_dir=drafts_dir,
        backups_dir=backups_dir,
        archive_dir=archive_dir,
        ops_db_path=ops_db,
        review_note="Approved",
    )
    assert out["status"] == "promoted"
    human_blk = load_library_block("human", library_dir=lib_dir)
    assert human_blk is not None and human_blk.cues == ("sofia", "host preferences")

    # 2. Companion-owned `interests.json`: autonomous `update_cues` (including explicit `[]`)
    res_auto = apply_autonomous_library_change(
        block_id="interests",
        operation="update_cues",
        payload={"cues": []},
        rationale="Explicitly pause deterministic cues for interests.",
        library_dir=lib_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
    )
    assert res_auto["block_id"] == "interests"
    int_blk = load_library_block("interests", library_dir=lib_dir)
    assert int_blk is not None and int_blk.cues == ()

    # 3. Migration command dry-run + live: skips `human` & `interests` (already set), migrates others
    dry = migrate_cue_index_to_blocks(
        shelf_dir=shelf_dir,
        library_dir=lib_dir,
        backups_dir=backups_dir,
        dry_run=True,
    )
    assert "human" in dry["skipped_already_set"]
    assert "interests" in dry["skipped_already_set"]
    assert "positions" in dry["migrated_blocks"]
    assert load_library_block("positions", library_dir=lib_dir).cues is None

    live = migrate_cue_index_to_blocks(
        shelf_dir=shelf_dir,
        library_dir=lib_dir,
        backups_dir=backups_dir,
        dry_run=False,
    )
    assert "positions" in live["migrated_blocks"]
    pos_blk = load_library_block("positions", library_dir=lib_dir)
    assert pos_blk is not None and pos_blk.cues is not None and len(pos_blk.cues) > 0
    # Backup created for positions, and cue_index.md preserved untouched on disk.
    assert any((backups_dir / "positions").glob("*cue_migration*.json"))
    assert (shelf_dir / "cue_index.md").is_file()
