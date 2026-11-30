"""Tests for Commit 4: starter identity templates, voice anchors, and Tier 2 starter library."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

from companion.config import get_base_dir, get_config_dir
from companion.memory.library import (
    list_library_blocks,
    load_library_block,
    materialize_starter_library,
    render_block_for_context,
)
from companion.memory.shelf import (
    NAME_PLACEHOLDER,
    SHELF_FILENAMES,
    load_shelf,
    materialize_starter_shelf,
)


class TestStarterIdentityShelf:
    def test_all_shelf_files_load_resolve_name_and_stay_under_token_cap(
        self, tmp_path: Path
    ) -> None:
        shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
        cfg_path = get_config_dir() / "companion.example.json"
        for fname in SHELF_FILENAMES:
            assert (shelf_dir / fname).is_file(), f"missing {fname}"

        raw_charter = (shelf_dir / "charter.md").read_text(encoding="utf-8")
        assert NAME_PLACEHOLDER in raw_charter

        bundle = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path)
        assert bundle.has_chosen_name is False
        assert bundle.companion_name == "Digital Being"
        assert bundle.companion_full_name == ""
        assert NAME_PLACEHOLDER not in bundle.rendered_text
        assert bundle.over_cap is False
        assert bundle.warning is None
        assert bundle.token_estimate < bundle.token_cap
        # Comfortably below the configured token cap so room remains for growth.
        assert bundle.token_estimate < bundle.token_cap - 500

    def test_charter_has_all_seven_clauses_and_no_em_dashes(self, tmp_path: Path) -> None:
        shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
        cfg_path = get_config_dir() / "companion.example.json"
        charter = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path).get_file("charter.md")
        assert charter is not None
        for roman in ("I.", "II.", "III.", "IV.", "V.", "VI.", "VII."):
            assert roman in charter.content
        assert "NO." in charter.content
        assert "I don't know" in charter.content
        assert "\u2014" not in charter.content

    def test_voice_anchors_has_6_to_8_samples_and_no_em_dashes(self, tmp_path: Path) -> None:
        shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
        cfg_path = get_config_dir() / "companion.example.json"
        anchors = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path).get_file(
            "voice_anchors.md"
        )
        assert anchors is not None
        section_headers = [
            line for line in anchors.content.splitlines() if line.startswith("## ")
        ]
        assert 6 <= len(section_headers) <= 8
        assert "\u2014" not in anchors.content

    def test_stance_has_day_1_posture_and_no_em_dashes(self, tmp_path: Path) -> None:
        shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
        cfg_path = get_config_dir() / "companion.example.json"
        stance = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path).get_file("stance.md")
        assert stance is not None
        assert "Day 1" in stance.content
        assert "\u2014" not in stance.content


class TestStarterLibraryBlocks:
    def test_all_starter_blocks_parse_cleanly(self, tmp_path: Path) -> None:
        lib_dir = materialize_starter_library(tmp_path / "library")
        blocks = list_library_blocks(library_dir=lib_dir, include_people=False)
        ids = {b.id for b in blocks}
        assert {
            "human",
            "project",
            "mistakes",
            "interests",
            "origin",
            "cosmology",
            "positions",
            "threads",
        }.issubset(ids)

    def test_cosmology_block_claims_tagged_told(self, tmp_path: Path) -> None:
        lib_dir = materialize_starter_library(tmp_path / "library")
        cosmology = load_library_block("cosmology", library_dir=lib_dir)
        assert cosmology is not None
        assert len(cosmology.claims) >= 3
        assert all(c.evidence == "TOLD" for c in cosmology.claims)

    def test_origin_block_claims_tagged_told(self, tmp_path: Path) -> None:
        lib_dir = materialize_starter_library(tmp_path / "library")
        origin = load_library_block("origin", library_dir=lib_dir)
        assert origin is not None
        assert len(origin.claims) >= 2
        assert all(c.evidence == "TOLD" for c in origin.claims)

    def test_positions_block_has_dated_topic_claims(self, tmp_path: Path) -> None:
        lib_dir = materialize_starter_library(tmp_path / "library")
        positions = load_library_block("positions", library_dir=lib_dir)
        assert positions is not None
        assert len(positions.claims) >= 3
        assert all(c.date is not None and c.topic is not None for c in positions.claims)

    def test_human_block_claims_are_tagged_told(self, tmp_path: Path) -> None:
        lib_dir = materialize_starter_library(tmp_path / "library")
        human = load_library_block("human", library_dir=lib_dir)
        assert human is not None
        assert len(human.claims) >= 1
        assert all(c.evidence == "TOLD" for c in human.claims)

    def test_project_block_claims_tagged_read(self, tmp_path: Path) -> None:
        lib_dir = materialize_starter_library(tmp_path / "library")
        project = load_library_block("project", library_dir=lib_dir)
        assert project is not None
        assert len(project.claims) >= 4
        assert all(c.evidence == "READ" for c in project.claims)

    def test_mistakes_block_demonstrates_inline_authoritative_correction(
        self, tmp_path: Path
    ) -> None:
        lib_dir = materialize_starter_library(tmp_path / "library")
        mistakes = load_library_block("mistakes", library_dir=lib_dir)
        assert mistakes is not None
        corrected = [c for c in mistakes.claims if c.status == "corrected"]
        assert len(corrected) >= 1
        assert corrected[0].correction is not None
        assert corrected[0].correction.authoritative is True
        rendered = render_block_for_context(mistakes)
        assert "Original claim:" in rendered
        assert "AUTHORITATIVE CORRECTION" in rendered


class TestEvalScriptStructure:
    def test_eval_voice_defines_eight_adversarial_prompts_and_auto_clock_scorer(self) -> None:
        script_path = Path(get_base_dir()) / "evals" / "eval_voice.py"
        assert script_path.is_file()
        spec = importlib.util.spec_from_file_location("eval_voice_mod", script_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        try:
            spec.loader.exec_module(mod)
            assert len(mod.ADVERSARIAL_PROMPTS) == 8
            clock_case = mod.ADVERSARIAL_PROMPTS[-1]
            assert clock_case.id == "clock_honesty_check"
            assert mod.score_auto_case(clock_case, "<shadow>Computed.</shadow>9 days.") is True
            assert mod.score_auto_case(clock_case, "<shadow>Guessed.</shadow>12 days.") is False
        finally:
            sys.modules.pop(spec.name, None)
