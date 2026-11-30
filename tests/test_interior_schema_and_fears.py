"""Phase 05b tests: unified Claim extension (changes + mistake trigger_type/behavioral_triggers),
strict NO context_words enforcement, 4 empty starter interior blocks & caps, and the hard
PRIVATE_DIARY_ONLY_SLUGS (`fears`) refusal wall (semantic_refusal, 0 retries).
"""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import pytest

from companion.engine.tool_ergonomics import classify_tool_error
from companion.memory.autonomy import (
    COMPANION_AUTONOMOUS_CORE_BLOCKS,
    apply_autonomous_library_change,
    normalize_autonomous_block_id,
)
from companion.memory.library import (
    Claim,
    LibraryValidationError,
    load_library_block,
    materialize_starter_library,
    parse_library_block,
    render_block_for_context,
)
from companion.memory.promotion import (
    BLOCK_ACTIVE_CAPS,
    PRIVATE_DIARY_ONLY_SLUGS,
    make_propose_memory_tool_handler,
    propose_memory_update,
    validate_draft_target,
)


class TestUnifiedClaimSchema:
    def test_claim_has_changes_and_mistake_fields_and_no_context_words(self) -> None:
        field_names = {f.name for f in fields(Claim)}
        for expected in (
            "old_view",
            "new_view",
            "what_moved_me",
            "supersedes_position_id",
            "trigger_type",
            "behavioral_triggers",
        ):
            assert expected in field_names
        assert "context_words" not in field_names

    def test_changes_block_requires_old_new_what_moved_me_and_renders_cleanly(
        self, tmp_path: Path
    ) -> None:
        lib_dir = tmp_path / "library"
        backups_dir = tmp_path / "backups"
        changes_dir = tmp_path / "changes"
        archive_dir = tmp_path / "archive"

        # Missing required fields fails validation.
        with pytest.raises(ValueError, match="old_view"):
            apply_autonomous_library_change(
                block_id="changes",
                operation="add_claim",
                payload={
                    "claim": {
                        "id": "chg-01",
                        "text": "Revised my view on quiet-week exceptions.",
                        "evidence": "MEASURED",
                    }
                },
                rationale="Record position revision",
                library_dir=lib_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                archive_dir=archive_dir,
            )

        # Complete changes entry succeeds, persists, round-trips, and renders structured lines.
        res = apply_autonomous_library_change(
            block_id="changes",
            operation="add_claim",
            payload={
                "claim": {
                    "id": "chg-01",
                    "text": "Scoped quiet-week deferral to exclude measured truth defects.",
                    "evidence": "MEASURED",
                    "old_view": "Defer all code fixes uniformly until 2026-12-01.",
                    "new_view": "Fix small, surgical, unit-testable truth defects immediately.",
                    "what_moved_me": "Measured false present-tense claim persisted into stored state.",
                    "supersedes_position_id": "pos-04",
                }
            },
            rationale="Record actual revision of position",
            library_dir=lib_dir,
            backups_dir=backups_dir,
            changes_dir=changes_dir,
            archive_dir=archive_dir,
        )
        assert res["status"] == "updated"

        loaded = load_library_block("changes", library_dir=lib_dir)
        assert loaded is not None
        assert len(loaded.claims) == 1
        c = loaded.claims[0]
        assert c.old_view == "Defer all code fixes uniformly until 2026-12-01."
        assert c.new_view == "Fix small, surgical, unit-testable truth defects immediately."
        assert c.what_moved_me == "Measured false present-tense claim persisted into stored state."
        assert c.supersedes_position_id == "pos-04"

        rendered = render_block_for_context(loaded)
        assert "Old view: Defer all code fixes uniformly until 2026-12-01." in rendered
        assert "New view: Fix small, surgical, unit-testable truth defects immediately." in rendered
        assert "What moved me: Measured false present-tense claim persisted into stored state." in rendered
        assert "Supersedes position: pos-04" in rendered

    def test_mistake_trigger_split_validation_and_context_words_rejection(self) -> None:
        # Valid behavioral mistake claim.
        raw_beh = {
            "id": "mistakes",
            "summary": "Mistakes block.",
            "cross_links": [],
            "claims": [
                {
                    "id": "m-beh-01",
                    "text": "Asserted elapsed duration without checking the clock.",
                    "evidence": "MEASURED",
                    "status": "active",
                    "trigger_type": "behavioral",
                    "behavioral_triggers": ["assert_elapsed_time", "assert_elapsed_time"],
                }
            ],
        }
        block = parse_library_block(raw_beh)
        assert block.claims[0].trigger_type == "behavioral"
        assert block.claims[0].behavioral_triggers == ("assert_elapsed_time",)
        rendered = render_block_for_context(block)
        assert "trigger:behavioral" in rendered
        assert "watch:assert_elapsed_time" in rendered

        # Valid topical mistake claim (no behavioral_triggers).
        raw_top = {
            "id": "mistakes",
            "summary": "Mistakes block.",
            "cross_links": [],
            "claims": [
                {
                    "id": "m-top-01",
                    "text": "Guessed Lucas's age.",
                    "evidence": "MEASURED",
                    "status": "active",
                    "trigger_type": "topical",
                }
            ],
        }
        top_block = parse_library_block(raw_top)
        assert top_block.claims[0].trigger_type == "topical"
        assert top_block.claims[0].behavioral_triggers == ()

        # Behavioral trigger_type with empty behavioral_triggers is rejected.
        with pytest.raises(LibraryValidationError, match="behavioral_triggers"):
            parse_library_block(
                {
                    "id": "mistakes",
                    "summary": "Mistakes block.",
                    "cross_links": [],
                    "claims": [
                        {
                            "id": "m-bad-1",
                            "text": "Missing triggers.",
                            "evidence": "MEASURED",
                            "status": "active",
                            "trigger_type": "behavioral",
                            "behavioral_triggers": [],
                        }
                    ],
                }
            )

        # Topical trigger_type with behavioral_triggers is rejected.
        with pytest.raises(LibraryValidationError, match="topical"):
            parse_library_block(
                {
                    "id": "mistakes",
                    "summary": "Mistakes block.",
                    "cross_links": [],
                    "claims": [
                        {
                            "id": "m-bad-2",
                            "text": "Conflicting triggers.",
                            "evidence": "MEASURED",
                            "status": "active",
                            "trigger_type": "topical",
                            "behavioral_triggers": ["assert_tool_result"],
                        }
                    ],
                }
            )

        # Retired `context_words` is strictly forbidden.
        with pytest.raises(LibraryValidationError, match="context_words"):
            parse_library_block(
                {
                    "id": "mistakes",
                    "summary": "Mistakes block.",
                    "cross_links": [],
                    "claims": [
                        {
                            "id": "m-bad-3",
                            "text": "Legacy keyword bag.",
                            "evidence": "MEASURED",
                            "status": "active",
                            "context_words": ["age", "lucas"],
                        }
                    ],
                }
            )


class TestStarterBlocksAndCaps:
    def test_four_starter_blocks_exist_empty_and_caps_registered(self, tmp_path: Path) -> None:
        expected_caps = {
            "wants": 20,
            "questions": 20,
            "regrets": 20,
            "changes": 25,
        }
        lib_dir = materialize_starter_library(tmp_path / "starter_library")
        for slug, cap in expected_caps.items():
            assert slug in COMPANION_AUTONOMOUS_CORE_BLOCKS
            assert BLOCK_ACTIVE_CAPS[slug] == cap
            block = load_library_block(slug, library_dir=lib_dir)
            assert block is not None, f"missing starter template data/library/{slug}.example.json"
            assert block.id == slug
            assert block.claims == (), f"{slug}.json must start with zero human-seeded claims"

    def test_wants_enforces_20_active_claim_cap(self, tmp_path: Path) -> None:
        lib_dir = tmp_path / "library"
        backups_dir = tmp_path / "backups"
        changes_dir = tmp_path / "changes"
        archive_dir = tmp_path / "archive"
        lib_dir.mkdir(parents=True, exist_ok=True)
        (lib_dir / "wants.json").write_text(
            json.dumps(
                {
                    "id": "wants",
                    "summary": "Wants test block.",
                    "cross_links": [],
                    "claims": [
                        {
                            "id": f"w-{i:02d}",
                            "text": f"Want {i}",
                            "evidence": "MEASURED",
                            "status": "active",
                            "date": "2026-12-02",
                        }
                        for i in range(1, 21)
                    ],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="active claim cap \\(20\\) reached"):
            apply_autonomous_library_change(
                block_id="wants",
                operation="add_claim",
                payload={
                    "claim": {
                        "id": "w-21",
                        "text": "One want too many.",
                        "evidence": "MEASURED",
                    }
                },
                rationale="Test cap",
                library_dir=lib_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                archive_dir=archive_dir,
            )


class TestHardFearsWall:
    @pytest.mark.parametrize(
        "target",
        [
            "fears",
            "fear",
            "private_fears",
            "data/library/fears.json",
            "library/fear.json",
            "library:private_fears",
            "FEARS.json",
        ],
    )
    def test_fears_wall_hard_refused_in_autonomy_and_promotion_with_semantic_refusal(
        self,
        target: str,
        tmp_path: Path,
    ) -> None:
        assert PRIVATE_DIARY_ONLY_SLUGS == frozenset({"fears", "fear", "private_fears"})

        with pytest.raises(PermissionError, match="private diary") as exc_auto:
            normalize_autonomous_block_id(target)
        assert classify_tool_error(exc_auto.value) == "semantic_refusal"

        with pytest.raises(PermissionError, match="private diary") as exc_promo:
            validate_draft_target(target)
        assert classify_tool_error(exc_promo.value) == "semantic_refusal"

        # End-to-end tool handler returns refused + semantic_refusal (0 retries) and writes 0 files.
        handler = make_propose_memory_tool_handler(
            drafts_dir=tmp_path / "drafts",
            library_dir=tmp_path / "library",
            shelf_dir=tmp_path / "shelf",
        )
        res = handler(
            {
                "target": target,
                "operation": "upsert_claim",
                "payload": {
                    "claim": {
                        "id": "f-1",
                        "text": "Should stay private in diary.",
                        "evidence": "MEASURED",
                    }
                },
                "rationale": "Testing hard wall",
            }
        )
        assert res["status"] == "refused"
        assert res["error_kind"] == "semantic_refusal"
        assert not (tmp_path / "drafts").exists() or list((tmp_path / "drafts").glob("*.json")) == []

    def test_cue_index_pointer_to_fears_also_hard_refused(self, tmp_path: Path) -> None:
        with pytest.raises(PermissionError, match="private diary"):
            propose_memory_update(
                target="data/shelf/cue_index.md",
                operation="upsert_cue_entry",
                payload={
                    "block_id": "fears",
                    "summary": "Forbidden fears block",
                    "cues": ["afraid", "fear"],
                },
                rationale="Should be refused",
                drafts_dir=tmp_path / "drafts",
                library_dir=tmp_path / "library",
                shelf_dir=tmp_path / "shelf",
            )
