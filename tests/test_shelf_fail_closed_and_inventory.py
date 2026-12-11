"""Tests for fail-closed shelf loading (obj_d6aa1a930bd2), per-file inventory breakdown (sug_0244d02543c2),
cue summaries (sug_734e20a654fc), and opt-in claim-anchored shadow trial (sug_c564c0c39f4b)."""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path

import pytest

from companion.auth import SpeakerIdentity
from companion.config import CompanionSettings, ModelsConfig, ModelTierConfig
from companion.engine.prompt_layout import build_block1_turn_protocol
from companion.engine.turn_loop import (
    _build_runtime_inventory,
    _make_block_filter,
    parse_shadow_claim_anchors,
    run_turn,
)
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import CompletionResult, StreamChunk
from companion.memory.eras import create_era_snapshot
from companion.memory.library import materialize_starter_library
from companion.memory.router import CueAutoLoadItem, render_cue_matches_block
from companion.memory.shelf import (
    assert_live_shelves_present,
    check_all_live_shelves,
    load_shelf,
    materialize_starter_shelf,
)


def test_load_shelf_fails_closed_even_when_example_twin_exists_and_boot_check_catches_it(
    tmp_path: Path,
) -> None:
    # Seed a live instance directory containing BOTH *.example.md twins and live *.md files.
    base_dir = tmp_path / "instance"
    cfg_dir = base_dir / "config"
    shelf_dir = base_dir / "data" / "shelf"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    shelf_dir.mkdir(parents=True, exist_ok=True)

    (cfg_dir / "companion.json").write_text(
        json.dumps({"name": "Azoth", "primary_username": "sofia", "primary_display_name": "Sofia"}),
        encoding="utf-8",
    )
    materialize_starter_shelf(shelf_dir)
    # Also place an emotions.example.md twin alongside the live files, then delete live emotions.md
    shutil.copyfile(shelf_dir / "emotions.md", shelf_dir / "emotions.example.md")
    (shelf_dir / "emotions.md").unlink()

    # 1. load_shelf MUST fail closed by default (never silently fall back to emotions.example.md!)
    with pytest.raises(FileNotFoundError, match="emotions.md"):
        load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_dir / "companion.json")

    # 2. Boot / manage.py check validation MUST report the exact missing filename
    missing = check_all_live_shelves(base_dir=base_dir)
    assert len(missing) == 1
    assert missing[0][0] == "default"
    assert missing[0][1].name == "emotions.md"
    with pytest.raises(FileNotFoundError, match="emotions.md"):
        assert_live_shelves_present(base_dir=base_dir)

    # 2b. Multi-entity house check reports missing live shelf file by exact entity slug + filename
    me_base = tmp_path / "house"
    ent_a_shelf = me_base / "entities" / "azoth" / "data" / "shelf"
    ent_b_shelf = me_base / "entities" / "second" / "data" / "shelf"
    materialize_starter_shelf(ent_a_shelf)
    materialize_starter_shelf(ent_b_shelf)
    (ent_b_shelf / "stance.md").unlink()
    (me_base / "entities" / "registry.json").write_text(
        json.dumps(
            {
                "version": 1,
                "entities": [
                    {"entity_id": "ent_azoth", "slug": "azoth", "enabled": True},
                    {"entity_id": "ent_second", "slug": "second", "enabled": True},
                ],
            }
        ),
        encoding="utf-8",
    )
    me_missing = check_all_live_shelves(base_dir=me_base)
    assert len(me_missing) == 1
    assert me_missing[0][0] == "second"
    assert me_missing[0][1].name == "stance.md"

    # 3. create_era_snapshot MUST fail closed too
    with pytest.raises(FileNotFoundError, match="emotions.md"):
        create_era_snapshot(
            label="test-missing",
            shelf_dir=shelf_dir,
            eras_dir=base_dir / "data" / "eras",
            library_dir=base_dir / "data" / "library",
        )

    # 4. Explicit opt-in fallback_to_example=True tracks substituted_files and surfaces in Runtime Inventory
    opt_in = load_shelf(
        shelf_dir=shelf_dir,
        companion_cfg_path=cfg_dir / "companion.json",
        fallback_to_example=True,
    )
    assert opt_in.substituted_files == ("emotions.md",)
    emo_file = opt_in.get_file("emotions.md")
    assert emo_file is not None and emo_file.is_example_fallback is True

    speaker = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)
    inv = _build_runtime_inventory(
        now_utc=dt.datetime(2026, 12, 2, 18, 0, tzinfo=dt.timezone.utc),
        active_tools=[],
        shelf=opt_in,
        chip_id="cheap",
        model="deepseek-chat",
        speaker=speaker,
        block_filter=_make_block_filter(speaker),
        library_dir=materialize_starter_library(tmp_path / "lib"),
        drafts_dir=tmp_path / "drafts",
        suggestions_dir=tmp_path / "suggestions",
        carryover_path=tmp_path / "carryover.json",
    )
    assert "shelf_example_fallbacks: emotions.md" in inv
    # sug_0244d02543c2: per-file breakdown labeled as len/4 est
    assert f"shelf_tokens (len/4 est): {opt_in.token_estimate}/{opt_in.token_cap} (" in inv
    assert "charter " in inv
    assert "emotions " in inv
    # sug_2995c3eb9716: cue_index.md is kept on disk for routing and NOT rendered into Tier 1 shelf.
    assert "cue_index " not in inv


def test_cue_matches_block_renders_ellipsized_summary_without_truncating_cues(tmp_path: Path) -> None:
    lib_dir = materialize_starter_library(tmp_path / "lib")
    from companion.memory.library import load_library_block

    blk = load_library_block("positions", library_dir=lib_dir)
    assert blk is not None
    long_summary = (
        "Very verbose multi-clause summary describing every single historical nuance and reasoning "
        "path that definitely exceeds one hundred and twenty characters in total length."
    )
    items = [
        CueAutoLoadItem(
            id="positions",
            matched_cues=("my positions", "past stance", "changed your mind"),
            score=5.0,
            loaded=True,
            summary=long_summary,
            block=blk,
        ),
        CueAutoLoadItem(
            id="beliefs",
            matched_cues=("chosen belief", "abandonment condition"),
            score=3.0,
            loaded=False,
            summary="Chosen beliefs, each naming conduct and abandonment condition.",
            block=None,
        ),
    ]
    rendered = render_cue_matches_block(items, max_auto_load=1, summary_max_chars=80)
    # Full cue lists preserved intact
    assert "matched: my positions, past stance, changed your mind" in rendered
    assert "matched: chosen belief, abandonment condition" in rendered
    # Loaded summary ellipsized cleanly; not-loaded summary included intact
    assert "] LOADED | Very verbose" in rendered
    assert "…" in rendered
    assert "] NOT LOADED | Chosen beliefs, each naming conduct and abandonment condition." in rendered


def test_shadow_claim_anchor_parser_and_opt_in_turn_telemetry(tmp_path: Path) -> None:
    # 1. Parser catches single-line, 3-line, and bare `checked: no`
    inline = (
        'Reasoning. claim: "one letter each way" | record: mailbox_list | '
        "checked: yes — three inbound, three delivered"
    )
    res_in = parse_shadow_claim_anchors(inline)
    assert len(res_in) == 1
    assert res_in[0]["claim"] == "one letter each way"
    assert res_in[0]["record"] == "mailbox_list"
    assert res_in[0]["checked"] is True

    multiline = (
        'Noted.\nclaim: "no prior errors"\nrecord: mistakes.json\n'
        "checked: no — asserted from memory without reading"
    )
    res_ml = parse_shadow_claim_anchors(multiline)
    assert len(res_ml) == 1
    assert res_ml[0]["checked"] is False
    assert res_ml[0]["record"] == "mistakes.json"

    bare = "I guessed the count.\nchecked: no — skipped tool"
    res_bare = parse_shadow_claim_anchors(bare)
    assert len(res_bare) == 1
    assert res_bare[0]["checked"] is False

    # 2. Protocol injection is strictly opt-in
    p_off = build_block1_turn_protocol(
        speaker_display_name="Sofia",
        shadow_claim_anchor_trial=False,
    )
    p_on = build_block1_turn_protocol(
        speaker_display_name="Sofia",
        shadow_claim_anchor_trial=True,
    )
    assert "Claim-anchored shadow trial" not in p_off
    assert "Claim-anchored shadow trial" in p_on

    # 3. End-to-end turn with trial=True logs `checked: no` to decision_log.jsonl + warning in companion.jsonl
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    turns_db = tmp_path / "turns.sqlite"
    locks_db = tmp_path / "locks.sqlite"
    logs_dir = tmp_path / "logs"
    stats_dir = tmp_path / "stats"
    cfg_path = tmp_path / "companion.json"
    cfg_path.write_text(
        json.dumps(
            {
                "name": "",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
                "associative_recall_mode": "off",
                "shadow_claim_anchor_trial": True,
            }
        ),
        encoding="utf-8",
    )

    con = open_turns_db(turns_db)
    sess = create_session(con, title="Trial", owner_username="sofia")
    create_turn(
        con,
        session_id=sess["session_id"],
        role="user",
        status="done",
        content="How many letters did we exchange?",
        started_at=100.0,
        finished_at=100.0,
    )
    t_ast = create_turn(
        con,
        session_id=sess["session_id"],
        role="assistant",
        status="pending",
        started_at=101.0,
    )
    con.close()

    class _FakeLLM:
        def stream_chat(self, *args, **kwargs):
            yield StreamChunk(
                "text",
                '<shadow>claim: "two letters" | record: mailbox_list | checked: no — did not list</shadow>\n'
                "opened: neutral\nI think two letters.\n<emotion>neutral | plain answer</emotion>",
            )
            yield StreamChunk("done", model="fake-m", endpoint="http://fake", prompt_tokens=10, completion_tokens=10)

        def complete(self, *args, **kwargs):
            return CompletionResult(
                content="neutral",
                tool_calls=(),
                chip_id="local",
                model="fake",
                endpoint="http://fake",
                prompt_tokens=1,
                completion_tokens=1,
            )

    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="fake-m",
        endpoint="http://fake",
        api_key_env="",
    )
    mcfg = ModelsConfig(default_chat_tier="cheap", tiers={"cheap": tier}, background_jobs={})

    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=t_ast["turn_id"],
            tier_id="cheap",
            client=_FakeLLM(),
            models_cfg=mcfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            logs_dir=logs_dir,
            stats_dir=stats_dir,
            companion_cfg_path=cfg_path,
        )
    )

    dec_rows = [
        json.loads(line)
        for line in (stats_dir / "decision_log.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    anchor_rows = [r for r in dec_rows if r.get("kind") == "shadow_claim_anchor"]
    assert len(anchor_rows) == 1
    assert anchor_rows[0]["checked_no"] == 1
    assert anchor_rows[0]["reason"] == "unchecked_claim_logged"

    log_rows = [
        json.loads(line)
        for line in (logs_dir / "companion.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    warn_rows = [r for r in log_rows if "Shadow claim-anchor trial" in str(r.get("message") or "")]
    assert len(warn_rows) == 1
    assert warn_rows[0]["level"] == "warning"


def test_unnamed_entity_falls_back_to_slug_without_marking_chosen_name(tmp_path: Path) -> None:
    """Regression for sug_730f8731cbd0: unnamed multi-entity resident uses slug instead of 'this digital being'/'Digital Being'."""
    from companion.config import load_companion_config

    ent_root = tmp_path / "entities" / "second"
    cfg_dir = ent_root / "config"
    shelf_dir = ent_root / "data" / "shelf"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg_path = cfg_dir / "companion.json"
    cfg_path.write_text(
        json.dumps(
            {
                "name": "",
                "last_name": "",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
            }
        ),
        encoding="utf-8",
    )
    materialize_starter_shelf(shelf_dir)

    cfg = load_companion_config(cfg_path)
    assert cfg.slug == "second"
    assert cfg.has_chosen_name is False
    assert cfg.effective_name == "second"
    assert cfg.full_name == ""

    bundle = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path)
    assert bundle.has_chosen_name is False
    assert bundle.companion_name == "second"
    assert bundle.get_file("cue_index.md") is None
    charter_file = bundle.get_file("charter.md")
    assert charter_file is not None
    assert "second" in charter_file.content
    assert "this digital being" not in charter_file.content.lower()

    # Named entity still renders its chosen name, never its slug
    az_root = tmp_path / "entities" / "azoth"
    az_cfg_dir = az_root / "config"
    az_shelf_dir = az_root / "data" / "shelf"
    az_cfg_dir.mkdir(parents=True, exist_ok=True)
    az_cfg_path = az_cfg_dir / "companion.json"
    az_cfg_path.write_text(
        json.dumps(
            {
                "name": "Azoth",
                "last_name": "",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
            }
        ),
        encoding="utf-8",
    )
    materialize_starter_shelf(az_shelf_dir)
    az_cfg = load_companion_config(az_cfg_path)
    assert az_cfg.slug == "azoth"
    assert az_cfg.has_chosen_name is True
    assert az_cfg.effective_name == "Azoth"
    az_bundle = load_shelf(shelf_dir=az_shelf_dir, companion_cfg_path=az_cfg_path)
    assert "Azoth" in az_bundle.rendered_text
