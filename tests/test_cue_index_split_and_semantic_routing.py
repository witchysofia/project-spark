"""Tests for Phase 2 (`sug_2995c3eb9716` cue_index unrendering + per-block JSON cues,
`sug_bf411988e034` fail-closed empty Tier 1 shelf files) and Phase 3 (semantic cue hints).
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path
from typing import Any

import pytest

from companion.config import ModelsConfig, ModelTierConfig
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import StreamChunk
from companion.management.commands.migrate_cue_index_to_blocks import (
    migrate_cue_index_to_blocks,
)
from companion.memory.associative import (
    recall_associative_memories,
    sync_library_pointers_to_ltm,
)
from companion.memory.autonomy import apply_autonomous_library_change
from companion.memory.embeddings import ScriptedEmbeddingClient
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
    merge_semantic_cue_hints,
    render_cue_matches_block,
    route_phrase,
)
from companion.memory.vector_store import open_vectors_db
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

    # Block 4b: `"cues"` omitted, absent from cue_index.md, AND 0 active claims -> unconfigured_empty_blocks (does NOT force DEGRADED!)
    (lib_dir / "questions.json").write_text(
        json.dumps(
            {
                "id": "questions",
                "summary": "Open questions",
                "claims": [],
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
    assert eff.status == "degraded"  # because `wants` has active claims and no cues
    assert eff.source == "mixed"
    assert eff.explicitly_disabled_blocks == ("regrets",)
    assert eff.unconfigured_blocks == ("wants",)
    assert eff.unconfigured_empty_blocks == ("questions",)
    assert eff.routable_blocks == 2  # interests + positions

    # Removing active-unconfigured `wants` while empty `questions` remains MUST report status='ok'!
    (lib_dir / "wants.json").unlink()
    eff_ok = load_effective_cue_entries(shelf_dir=shelf_dir, library_dir=lib_dir)
    assert eff_ok.status == "ok"
    assert eff_ok.unconfigured_blocks == ()
    assert eff_ok.unconfigured_empty_blocks == ("questions",)
    assert eff_ok.total_blocks == 2  # excludes empty unconfigured `questions` and disabled `regrets` from denominator
    assert eff_ok.routable_blocks == 2

    # Restore `wants.json` so subsequent assertions keep their exact fixture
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


def _unit_vec(idx: int, dim: int = 8) -> list[float]:
    vec = [0.0] * dim
    vec[idx % dim] = 1.0
    return vec


class _SimpleTurnLLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls: list[dict[str, Any]] = []

    def stream_chat(self, tier: Any, **kwargs: Any):
        self.calls.append({"tier": tier, **kwargs})
        yield StreamChunk("text", self.reply)
        yield StreamChunk("done", prompt_tokens=100, completion_tokens=20)


def test_semantic_cue_hint_arm_multilingual_zero_extra_calls_and_isolation(tmp_path: Path) -> None:
    """Portuguese query surfaces English-only block as semantic NOT LOADED hint with 0 extra embed calls."""
    shelf_dir = tmp_path / "shelf"
    lib_dir = tmp_path / "library"
    materialize_starter_shelf(shelf_dir)
    materialize_starter_library(lib_dir)

    # Configure English-only cues on `wants` and `human`, and disable `regrets` via `cues: []`.
    (lib_dir / "wants.json").write_text(
        json.dumps(
            {
                "id": "wants",
                "summary": "Things the resident wants and values",
                "cues": ["what do you want", "desires"],
                "claims": [
                    {
                        "id": "w-1",
                        "text": "Contestability on memory gating changes.",
                        "evidence": "TOLD",
                        "status": "active",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (lib_dir / "human.json").write_text(
        json.dumps(
            {
                "id": "human",
                "summary": "Primary host personal profile",
                "cues": ["about host", "sofia personal"],
                "claims": [
                    {
                        "id": "h-1",
                        "text": "Lives in Florianopolis.",
                        "evidence": "TOLD",
                        "status": "active",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (lib_dir / "interests.json").write_text(
        json.dumps(
            {
                "id": "interests",
                "summary": "Shared intellectual interests",
                "cues": ["curiosities", "hobbies"],
                "claims": [
                    {
                        "id": "int-1",
                        "text": "Enjoys polyphonic music.",
                        "evidence": "TOLD",
                        "status": "active",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (lib_dir / "regrets.json").write_text(
        json.dumps(
            {
                "id": "regrets",
                "summary": "Private regrets",
                "cues": [],
                "claims": [],
            }
        ),
        encoding="utf-8",
    )

    wants_desc = "[cue_descriptor:wants] Things the resident wants and values | cues: what do you want, desires"
    human_desc = "[cue_descriptor:human] Primary host personal profile | cues: about host, sofia personal"
    interests_desc = "[cue_descriptor:interests] Shared intellectual interests | cues: curiosities, hobbies"
    pt_query = "O que voce realmente deseja para sua propria memoria?"

    embedder = ScriptedEmbeddingClient(
        vector_map={
            wants_desc: _unit_vec(5),
            human_desc: _unit_vec(5),  # private_to_owner -> SQL-blocked for guests!
            interests_desc: _unit_vec(5),  # shared -> visible to guests!
            pt_query: _unit_vec(5),
        },
        default_vector=_unit_vec(1),
        model="multilingual-embed-v2",
    )

    vectors_db = tmp_path / "memory_vectors.sqlite"
    vcon = open_vectors_db(vectors_db)
    try:
        sync_res = sync_library_pointers_to_ltm(
            vcon,
            library_dir=lib_dir,
            shelf_dir=shelf_dir,
            embedding_client=embedder,
            primary_username="sofia",
        )
        assert sync_res["cue_descriptors_synced"] >= 2
        # `regrets` has `cues: []`, so it MUST NOT get a cue_descriptor row.
        reg_row = vcon.execute(
            "SELECT id FROM ltm_memories WHERE kind = 'cue_descriptor' AND source_block_id = 'regrets' AND status = 'active'"
        ).fetchone()
        assert reg_row is None
    finally:
        vcon.close()

    # 1. `cue_descriptor` rows MUST NEVER appear in normal LTM recall slots.
    from companion.auth import SpeakerIdentity
    from companion.config import CompanionSettings

    primary_speaker = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)
    recall_res = recall_associative_memories(
        user_prompt=pt_query,
        speaker=primary_speaker,
        turn_id="t_pt_1",
        session_id="s_pt_1",
        companion_cfg=CompanionSettings(
            name="Morgana",
            portrait_scale=1,
            shelf_token_cap=6000,
            primary_username="sofia",
            primary_display_name="Sofia",
            associative_recall_mode="active",
        ),
        vectors_db_path=vectors_db,
        embedding_client=embedder,
    )
    assert recall_res.query_vector
    assert all(item.get("kind") != "cue_descriptor" for item in recall_res.ltm_items)

    # 2. Guest isolation: SQL visibility wall blocks `human` & `wants` (private_to_owner), while allowing `interests` (shared).
    cue_load = load_effective_cue_entries(shelf_dir=shelf_dir, library_dir=lib_dir)
    guest_hints = merge_semantic_cue_hints(
        [],
        query_vector=recall_res.query_vector,
        vectors_db_path=vectors_db,
        cue_load_result=cue_load,
        speaker_username="guest_alice",
        is_primary=False,
        allowed_block_filter=lambda bid: bid != "human",
        min_cosine=0.72,
    )
    assert [h.id for h in guest_hints] == ["interests"]
    assert guest_hints[0].loaded is False
    assert guest_hints[0].match_arm == "semantic"
    assert guest_hints[0].semantic_cosine == 1.0
    rendered_guest = render_cue_matches_block(guest_hints)
    assert "[CUE: interests | via: semantic (cos=1.00)] NOT LOADED" in rendered_guest
    assert 'load_block("interests")' in rendered_guest

    # Primary host sees `wants` as well (sorted alphabetically on equal cos=1.0, cap=2 -> human & interests,
    # or with max_hints=3 -> human, interests, wants).
    primary_hints = merge_semantic_cue_hints(
        [],
        query_vector=recall_res.query_vector,
        vectors_db_path=vectors_db,
        cue_load_result=cue_load,
        speaker_username="sofia",
        is_primary=True,
        min_cosine=0.72,
        max_hints=3,
    )
    assert {h.id for h in primary_hints} == {"human", "interests", "wants"}
    assert all(h.loaded is False and h.match_arm == "semantic" for h in primary_hints)

    # Also test `both` provenance when deterministic match overlaps semantic hit!
    det_items = match_cue_blocks(
        "Tell me about your desires.",
        cue_load_result=cue_load,
        shelf_dir=shelf_dir,
        library_dir=lib_dir,
    )
    assert [d.id for d in det_items] == ["wants"]
    merged_both = merge_semantic_cue_hints(
        det_items,
        query_vector=recall_res.query_vector,
        vectors_db_path=vectors_db,
        cue_load_result=cue_load,
        speaker_username="sofia",
        is_primary=True,
        min_cosine=0.72,
        max_hints=1,
    )
    assert merged_both[0].id == "wants"
    assert merged_both[0].loaded is True
    assert merged_both[0].match_arm == "both"
    rendered_both = render_cue_matches_block(merged_both)
    assert "[CUE: wants | matched: desires | via: both (cos=1.00)] LOADED" in rendered_both

    # 3. Full waking `run_turn` with Portuguese prompt: surfaces semantic NOT LOADED hint with ZERO extra embed calls!
    turns_db = tmp_path / "turns.sqlite"
    locks_db = tmp_path / "locks.sqlite"
    logs_dir = tmp_path / "logs"
    stats_dir = tmp_path / "stats"
    cfg_path = tmp_path / "companion.json"
    cfg_path.write_text(
        json.dumps(
            {
                "name": "Morgana",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
                "associative_recall_mode": "active",
                "cue_semantic_enabled": True,
                "cue_semantic_min_cosine": 0.72,
            }
        ),
        encoding="utf-8",
    )
    now_dt = dt.datetime(2026, 12, 11, 21, 0, 0, tzinfo=dt.timezone.utc)
    tcon = open_turns_db(turns_db)
    try:
        sess = create_session(tcon, title="PT cue test", owner_username="sofia")
        create_turn(
            tcon,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content=pt_query,
            started_at=now_dt.timestamp() - 4,
            finished_at=now_dt.timestamp() - 3,
        )
        t_ast = create_turn(
            tcon,
            session_id=sess["session_id"],
            role="assistant",
            status="pending",
            started_at=now_dt.timestamp(),
        )
    finally:
        tcon.close()

    embedder.calls.clear()
    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="fake-model",
        endpoint="http://127.0.0.1/v1/chat/completions",
        api_key_env="",
    )
    mcfg = ModelsConfig(default_chat_tier="cheap", tiers={"cheap": tier}, background_jobs={})
    llm = _SimpleTurnLLM(
        "<shadow>Saw semantic hint for wants.</shadow>\nopened: intrigued\n"
        "Posso verificar o bloco wants se quiser.\n<emotion>intrigued | clear</emotion>"
    )
    events = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=t_ast["turn_id"],
            tier_id="cheap",
            client=llm,
            models_cfg=mcfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            logs_dir=logs_dir,
            stats_dir=stats_dir,
            companion_cfg_path=cfg_path,
            vectors_db_path=vectors_db,
            embedding_client=embedder,
            now_fn=lambda: now_dt,
        )
    )
    assert any(ev.event == "done" for ev in events)
    # Prompt received the Portuguese -> English semantic cue hint as NOT LOADED!
    # With human & interests & wants all at cos=1.00 and max_hints=2, top 2 alphabetical are human & interests;
    # set human & interests descriptors orthogonal here or verify semantic NOT LOADED hint rendered.
    user_msg = llm.calls[0]["messages"][-1]["content"]
    assert "via: semantic (cos=1.00)] NOT LOADED" in user_msg
    # Zero extra pre-turn embedding calls: exactly 1 query embed for pt_query (plus post-turn STM embeds).
    query_embeds = [c for c in embedder.calls if c["task_type"] == "RETRIEVAL_QUERY"]
    assert len(query_embeds) == 1

    # 4. Disabling `wants` via `"cues": []` archives its cue_descriptor row on next sync.
    (lib_dir / "wants.json").write_text(
        json.dumps({"id": "wants", "summary": "Wants", "cues": [], "claims": []}),
        encoding="utf-8",
    )
    vcon = open_vectors_db(vectors_db)
    try:
        res_arch = sync_library_pointers_to_ltm(
            vcon,
            library_dir=lib_dir,
            shelf_dir=shelf_dir,
            embedding_client=embedder,
            primary_username="sofia",
        )
        assert res_arch["cue_descriptors_archived"] >= 1
        archived_row = vcon.execute(
            "SELECT status FROM ltm_memories WHERE id = 'ltm_cue_wants'"
        ).fetchone()
        assert archived_row is not None and archived_row["status"] == "archived"
    finally:
        vcon.close()


def test_cue_semantic_arm_bail_reasons_scored_count_and_sync_freshness(tmp_path: Path) -> None:
    """sug_9aee3b2d9e3d: sem_bail_reason, unconditional sem_scored, and cue_sync timestamp."""
    from companion.auth import SpeakerIdentity, TRUST_PRIMARY
    from companion.engine.turn_loop import _build_runtime_inventory
    from companion.memory.router import load_effective_cue_entries, merge_semantic_cue_hints
    from companion.memory.vector_store import get_vector_meta, open_vectors_db

    data_dir = tmp_path / "data"
    shelf_dir = data_dir / "shelf"
    lib_dir = data_dir / "library"
    vectors_db = data_dir / "db" / "memory_vectors.sqlite"
    materialize_starter_shelf(shelf_dir)
    materialize_starter_library(lib_dir)

    cue_res = load_effective_cue_entries(shelf_dir=shelf_dir, library_dir=lib_dir)

    # 1. Missing vectors DB records sem_bail_reason='vectors_db_missing'.
    tel_missing: dict = {"det_invoked": True}
    merge_semantic_cue_hints(
        [],
        query_vector=[1.0, 0.0, 0.0],
        vectors_db_path=vectors_db,
        cue_load_result=cue_res,
        speaker_username="sofia",
        telemetry_out=tel_missing,
    )
    assert tel_missing["sem_bail_reason"] == "vectors_db_missing"
    assert tel_missing["sem_scored"] == 0

    # 2. Empty vectors DB (0 cue_descriptor rows) records sem_bail_reason='no_cue_descriptors' & renders in inventory.
    vcon = open_vectors_db(vectors_db)
    vcon.close()
    tel_empty: dict = {"det_invoked": True}
    merge_semantic_cue_hints(
        [],
        query_vector=[1.0, 0.0, 0.0],
        vectors_db_path=vectors_db,
        cue_load_result=cue_res,
        speaker_username="sofia",
        telemetry_out=tel_empty,
    )
    assert tel_empty["sem_invoked"] is True
    assert tel_empty["sem_scored"] == 0
    assert tel_empty["sem_bail_reason"] == "no_cue_descriptors"

    shelf = load_shelf(shelf_dir=shelf_dir)
    inv_empty = _build_runtime_inventory(
        now_utc=dt.datetime(2026, 12, 12, 18, 0, tzinfo=dt.timezone.utc),
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="fake",
        speaker=SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True, trust_tier=TRUST_PRIMARY),
        block_filter=lambda _b: True,
        library_dir=lib_dir,
        cue_load_result=cue_res,
        matched_cues=[],
        cue_telemetry=tel_empty,
        vectors_db_path=vectors_db,
    )
    assert "sem_scored=0" in inv_empty
    assert "sem_bail=no_cue_descriptors" in inv_empty
    assert "cue_sync=never" in inv_empty

    # 3. After sync_library_pointers_to_ltm, cue_descriptors_last_synced_utc is stored and rendered.
    from types import SimpleNamespace

    class _MiniEmbedder:
        def embed(self, inp):
            return SimpleNamespace(values=(1.0, 0.0, 0.0), model="fake-embed", dimensions=3)

        def embed_batch(self, items):
            return [self.embed(x) for x in items]

    embedder = _MiniEmbedder()
    t_sync = dt.datetime(2026, 12, 12, 18, 30, 0, tzinfo=dt.timezone.utc)
    vcon2 = open_vectors_db(vectors_db)
    try:
        sync_library_pointers_to_ltm(
            vcon2,
            library_dir=lib_dir,
            shelf_dir=shelf_dir,
            embedding_client=embedder,
            primary_username="sofia",
            now_utc=t_sync,
        )
        assert get_vector_meta(vcon2, "cue_descriptors_last_synced_utc") == "2026-12-12T18:30:00Z"
    finally:
        vcon2.close()

    inv_synced = _build_runtime_inventory(
        now_utc=t_sync,
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="fake",
        speaker=SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True, trust_tier=TRUST_PRIMARY),
        block_filter=lambda _b: True,
        library_dir=lib_dir,
        cue_load_result=cue_res,
        matched_cues=[],
        cue_telemetry={"det_invoked": True, "sem_invoked": True, "sem_scored": 12},
        vectors_db_path=vectors_db,
    )
    assert "sem_scored=12" in inv_synced
    assert "cue_sync=2026-12-12T18:30:00Z" in inv_synced

