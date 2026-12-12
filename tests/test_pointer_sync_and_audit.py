"""Tests for Phase 1 LTM pointer sync, real waking tool tracking, belief_pointer audit,
batch embeddings, archive-pass corruption guard, post-promotion sync, and dimension-mismatch logging.
"""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

from companion.auth import SpeakerIdentity
from companion.config import ModelsConfig, ModelTierConfig
from companion.engine.turn_loop import (
    _build_runtime_inventory,
    _make_block_filter,
    run_turn,
)
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import StreamChunk, ToolCall
from companion.logging_store import read_logs
from companion.memory.associative import (
    MEMORY_OR_WRITE_TOOLS,
    sync_library_pointers_to_ltm,
)
from companion.memory.embeddings import EmbedInput, EmbedVector, ScriptedEmbeddingClient
from companion.memory.library import materialize_starter_library
from companion.memory.pointer_audit import (
    build_canonical_claim_pointer_text,
    verify_ltm_pointer_consistency,
)
from companion.memory.promotion import promote_draft, propose_memory_update
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.vector_store import (
    insert_ltm_memory,
    insert_stm_memory,
    open_vectors_db,
    query_visible_ltm,
    query_visible_stm,
)


def _unit_vec(idx: int, dim: int = 8) -> list[float]:
    v = [0.0] * dim
    v[idx % dim] = 1.0
    return v


def _make_models_cfg() -> ModelsConfig:
    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="test-model",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        api_key_env="",
    )
    return ModelsConfig(default_chat_tier="cheap", tiers={"cheap": tier}, background_jobs={})


class _ScriptedTurnLLM:
    def __init__(self, turns: list[list[StreamChunk]]) -> None:
        self._turns = list(turns)
        self.calls: list[dict[str, Any]] = []

    def stream_chat(self, tier: Any, **kwargs: Any):
        self.calls.append({"tier": tier, **kwargs})
        chunks = self._turns.pop(0)
        for ch in chunks:
            yield ch


class _BatchCountingEmbedder:
    """Test double that tracks embed_batch vs embed calls and enforces real EmbedInput."""

    def __init__(self, dim: int = 8) -> None:
        self.dim = dim
        self.batch_calls: list[int] = []
        self.single_calls: int = 0
        self.strict_embed_input: bool = True

    def _vec(self, text: str) -> EmbedVector:
        # Deterministic unit vector from text hash
        h = sum(ord(c) * (i + 1) for i, c in enumerate(text))
        vals = [math.sin(h + j * 1.7) for j in range(self.dim)]
        norm = math.sqrt(sum(x * x for x in vals)) or 1.0
        unit = tuple(x / norm for x in vals)
        return EmbedVector(
            values=unit,
            dimensions=self.dim,
            model="batch-test-v1",
            provider="scripted",
            is_fallback=False,
        )

    def embed(self, inp: Any, *, task_type: str = "RETRIEVAL_DOCUMENT") -> EmbedVector:
        _ = task_type
        if self.strict_embed_input and not isinstance(inp, EmbedInput):
            raise TypeError(f"Expected EmbedInput, got {type(inp).__name__}")
        self.single_calls += 1
        txt = inp.parts[0].text if isinstance(inp, EmbedInput) and inp.parts else str(inp)
        return self._vec(txt)

    def embed_batch(self, inputs: list[Any], *, task_type: str = "RETRIEVAL_DOCUMENT") -> list[EmbedVector]:
        _ = task_type
        self.batch_calls.append(len(inputs))
        out: list[EmbedVector] = []
        for inp in inputs:
            if self.strict_embed_input and not isinstance(inp, EmbedInput):
                raise TypeError(f"Expected EmbedInput, got {type(inp).__name__}")
            txt = inp.parts[0].text if isinstance(inp, EmbedInput) and inp.parts else str(inp)
            out.append(self._vec(txt))
        return out


def test_waking_turn_write_tool_syncs_pointers_salience_and_expanded_rate(tmp_path: Path) -> None:
    """Waking turn calling manage_threads & load_block passes real tool names/args to post-turn sync."""
    assert "record_watching" in MEMORY_OR_WRITE_TOOLS
    assert "review_dream_candidates" in MEMORY_OR_WRITE_TOOLS

    shelf_dir = tmp_path / "shelf"
    lib_dir = tmp_path / "library"
    materialize_starter_shelf(shelf_dir)
    materialize_starter_library(lib_dir)

    turns_db = tmp_path / "turns.sqlite"
    locks_db = tmp_path / "locks.sqlite"
    vectors_db = tmp_path / "memory_vectors.sqlite"
    logs_dir = tmp_path / "logs"
    stats_dir = tmp_path / "stats"
    backups_dir = tmp_path / "backups"
    changes_dir = tmp_path / "changes"
    cfg_path = tmp_path / "companion.json"
    cfg_path.write_text(
        json.dumps(
            {
                "primary_username": "host",
                "associative_recall_mode": "active",
            }
        ),
        encoding="utf-8",
    )

    now_dt = dt.datetime(2026, 12, 11, 20, 0, 0, tzinfo=dt.timezone.utc)
    user_prompt = "Tell me more about orbital mechanics and tidal locking resonance."
    interests_claim = {
        "id": "int-1",
        "text": "Orbital resonance and tidal locking.",
        "evidence": "TOLD",
        "status": "active",
    }
    interests_ptr_text = build_canonical_claim_pointer_text("interests", interests_claim)
    embedder = ScriptedEmbeddingClient(
        vector_map={
            user_prompt: _unit_vec(3),
            interests_ptr_text: _unit_vec(3),
        },
        default_vector=_unit_vec(1),
        model="embed-v1",
    )

    # Seed one LTM pointer for `interests` so recall finds it and `load_block("interests")` expands it.
    (lib_dir / "interests.json").write_text(
        json.dumps(
            {
                "id": "interests",
                "summary": "Interests",
                "claims": [interests_claim],
            }
        ),
        encoding="utf-8",
    )
    vcon = open_vectors_db(vectors_db)
    try:
        sync_library_pointers_to_ltm(
            vcon,
            library_dir=lib_dir,
            embedding_client=embedder,
            primary_username="host",
            now_utc=now_dt - dt.timedelta(hours=2),
        )
    finally:
        vcon.close()

    tcon = open_turns_db(turns_db)
    try:
        sess = create_session(tcon, title="Sync test", owner_username="host")
        create_turn(
            tcon,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content=user_prompt,
            started_at=now_dt.timestamp() - 5,
            finished_at=now_dt.timestamp() - 4,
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

    llm = _ScriptedTurnLLM(
        [
            [
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="call_load_1",
                            name="load_block",
                            arguments={"block_id": "interests"},
                        ),
                        ToolCall(
                            id="call_thread_1",
                            name="manage_threads",
                            arguments={
                                "action": "open_thread",
                                "thread_id": "thread-orbital-1",
                                "text": "Follow up on orbital resonance calculations next week.",
                                "evidence": "TOLD",
                                "user": "any",
                                "rationale": "New open question from host.",
                            },
                        ),
                    ),
                    prompt_tokens=100,
                    completion_tokens=30,
                ),
            ],
            [
                StreamChunk(
                    "text",
                    "<shadow>Checked interests and logged the thread.</shadow>\nopened: neutral\n"
                    "Logged the new orbital resonance thread after checking interests.\n"
                    "<emotion>neutral | steady</emotion>",
                ),
                StreamChunk("done", prompt_tokens=140, completion_tokens=35),
            ],
        ]
    )

    events = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=t_ast["turn_id"],
            tier_id="cheap",
            client=llm,
            models_cfg=_make_models_cfg(),
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            backups_dir=backups_dir,
            changes_dir=changes_dir,
            logs_dir=logs_dir,
            stats_dir=stats_dir,
            companion_cfg_path=cfg_path,
            vectors_db_path=vectors_db,
            embedding_client=embedder,
            now_fn=lambda: now_dt,
        )
    )
    assert any(ev.event == "done" for ev in events)

    # 1. New `threads` claim MUST be synced into ltm_memories immediately by post-turn sync!
    vcon = open_vectors_db(vectors_db)
    try:
        thread_rows = vcon.execute(
            "SELECT id, text, status FROM ltm_memories "
            "WHERE source_block_id = 'threads' AND status = 'active'"
        ).fetchall()
        assert len(thread_rows) >= 1
        assert any("orbital resonance calculations" in str(r["text"]).lower() for r in thread_rows)

        # 2. Assistant STM row received the +0.15 write-tool salience bonus (0.45 base + 0.15 = 0.60)
        stm_row = vcon.execute(
            "SELECT salience FROM stm_memories WHERE turn_id = ?",
            (t_ast["turn_id"],),
        ).fetchone()
        assert stm_row is not None
        assert float(stm_row["salience"]) >= 0.59
    finally:
        vcon.close()

    # 3. `workspace_utilization.jsonl` recorded expanded_count >= 1 from load_block("interests")!
    util_path = stats_dir / "workspace_utilization.jsonl"
    assert util_path.is_file()
    util_lines = [json.loads(line) for line in util_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert util_lines
    assert int(util_lines[-1]["expanded_count"]) >= 1


def test_pointer_audit_includes_belief_pointers_coverage_gaps_and_embed_input(tmp_path: Path) -> None:
    """Pointer audit checks belief_pointer, reports missing disk claims, and re-embeds via EmbedInput."""
    lib_dir = tmp_path / "library"
    (lib_dir / "people").mkdir(parents=True)
    (lib_dir / "beliefs.json").write_text(
        json.dumps(
            {
                "id": "beliefs",
                "summary": "Core chosen beliefs",
                "entry_schema": "belief",
                "claims": [
                    {
                        "id": "b-1",
                        "text": "Memory absence should fail loudly.",
                        "status": "active",
                        "chosen_on": "2026-12-01",
                        "commits_to": "Measure before claiming.",
                        "abandonment_condition": "Proven counterproductive.",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (lib_dir / "wants.json").write_text(
        json.dumps(
            {
                "id": "wants",
                "summary": "Resident wants",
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

    embedder = _BatchCountingEmbedder(dim=8)
    vcon = open_vectors_db(tmp_path / "memory_vectors.sqlite")
    try:
        sync_res = sync_library_pointers_to_ltm(
            vcon,
            library_dir=lib_dir,
            embedding_client=embedder,
            primary_username="host",
        )
        assert sync_res["synced"] == 2

        # Delete the wants pointer so `wants` becomes an unindexed block, and mutate `beliefs` text to force drift.
        vcon.execute("DELETE FROM ltm_memories WHERE source_block_id = 'wants'")
        (lib_dir / "beliefs.json").write_text(
            json.dumps(
                {
                    "id": "beliefs",
                    "summary": "Core chosen beliefs",
                    "entry_schema": "belief",
                    "claims": [
                        {
                            "id": "b-1",
                            "text": "Memory absence should ALWAYS fail loudly and visibly.",
                            "status": "active",
                            "chosen_on": "2026-12-01",
                            "commits_to": "Measure before claiming.",
                            "abandonment_condition": "Proven counterproductive.",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        # Dry run detects belief_pointer drift AND wants coverage gap without mutating
        dry_rep = verify_ltm_pointer_consistency(vcon, library_dir=lib_dir, dry_run=True)
        assert dry_rep.checked_count == 1
        assert dry_rep.disk_active_claims == 2
        assert dry_rep.missing_claims_count == 1
        assert dry_rep.unindexed_blocks == ("wants",)
        assert dry_rep.missing_by_block == {"wants": 1}
        assert dry_rep.drifted_flagged == ("ltm_beliefs_b-1",)
        assert dry_rep.reembedded_ids == ()

        # Live audit with strict EmbedInput embedder re-embeds the drifted belief_pointer cleanly!
        live_rep = verify_ltm_pointer_consistency(
            vcon,
            library_dir=lib_dir,
            embedding_client=embedder,
            dry_run=False,
        )
        assert live_rep.drifted_flagged == ("ltm_beliefs_b-1",)
        assert live_rep.reembedded_ids == ("ltm_beliefs_b-1",)

        # Follow-up audit sees belief_pointer healthy now
        check_rep = verify_ltm_pointer_consistency(vcon, library_dir=lib_dir, dry_run=True)
        assert check_rep.healthy_count == 1
        assert check_rep.drifted_flagged == ()
    finally:
        vcon.close()


def test_sync_batches_embeddings_and_guards_archive_pass_on_corrupt_block(tmp_path: Path) -> None:
    """sync_library_pointers_to_ltm batches up to 50 claims/call and skips archive pass on corrupt JSON."""
    lib_dir = tmp_path / "library"
    logs_dir = tmp_path / "logs"
    (lib_dir / "people").mkdir(parents=True)
    claims = [
        {"id": f"c-{i}", "text": f"Active claim number {i} about memory indexing.", "evidence": "TOLD", "status": "active"}
        for i in range(65)
    ]
    (lib_dir / "positions.json").write_text(
        json.dumps({"id": "positions", "summary": "Positions", "claims": claims}),
        encoding="utf-8",
    )
    (lib_dir / "interests.json").write_text(
        json.dumps(
            {
                "id": "interests",
                "summary": "Interests",
                "claims": [{"id": "i-1", "text": "Jazz harmony.", "evidence": "TOLD", "status": "active"}],
            }
        ),
        encoding="utf-8",
    )

    embedder = _BatchCountingEmbedder(dim=8)
    vcon = open_vectors_db(tmp_path / "memory_vectors.sqlite")
    try:
        res = sync_library_pointers_to_ltm(
            vcon,
            library_dir=lib_dir,
            embedding_client=embedder,
            primary_username="host",
            batch_size=50,
            logs_dir=logs_dir,
        )
        assert res["synced"] == 66
        assert res["failed_blocks"] == []
        # 66 items batched at 50 -> exactly 2 batch calls: [50, 16]
        assert embedder.batch_calls == [50, 16]
        assert embedder.single_calls == 0

        # Now corrupt `interests.json` and run sync again: MUST NOT archive `interests` pointers!
        (lib_dir / "interests.json").write_text("{corrupt json!!!", encoding="utf-8")
        res_corrupt = sync_library_pointers_to_ltm(
            vcon,
            library_dir=lib_dir,
            embedding_client=embedder,
            primary_username="host",
            logs_dir=logs_dir,
        )
        assert res_corrupt["archived_stale"] == 0
        assert res_corrupt["archive_pass_skipped"] is True
        assert any(fb["block_id"] == "interests" for fb in res_corrupt["failed_blocks"])

        # Existing `interests` pointer MUST still be active!
        row = vcon.execute(
            "SELECT status FROM ltm_memories WHERE id = 'ltm_interests_i-1'"
        ).fetchone()
        assert row is not None and row["status"] == "active"

        # Warning logged loudly in category="memory"
        logs = read_logs(logs_dir=logs_dir, category="memory")
        assert any("archive pass skipped" in str(ev.get("message", "")).lower() for ev in logs["companion_events"])
    finally:
        vcon.close()


def test_promote_draft_triggers_best_effort_pointer_sync_when_vectors_db_exists(tmp_path: Path) -> None:
    """Approving a library Pending Draft syncs its new claim into memory_vectors.sqlite immediately."""
    data_dir = tmp_path / "data"
    lib_dir = data_dir / "library"
    drafts_dir = data_dir / "drafts"
    backups_dir = data_dir / "backups"
    archive_dir = data_dir / "archive"
    logs_dir = data_dir / "logs"
    ops_db = data_dir / "db" / "ops.sqlite"
    vectors_db = data_dir / "db" / "memory_vectors.sqlite"
    materialize_starter_library(lib_dir)

    # Pre-initialize vectors DB so promote_draft knows vector indexing is active for this workspace.
    vcon = open_vectors_db(vectors_db)
    vcon.close()

    draft = propose_memory_update(
        target="data/library/human.json",
        operation="upsert_claim",
        payload={
            "claim": {
                "id": "hum-measured-1",
                "text": "Prefers clear measured evidence over estimates.",
                "evidence": "TOLD",
            }
        },
        rationale="Observed directly in conversation.",
        library_dir=lib_dir,
        drafts_dir=drafts_dir,
    )
    embedder = ScriptedEmbeddingClient(default_vector=_unit_vec(2), model="embed-v1")
    out = promote_draft(
        draft["draft_id"],
        library_dir=lib_dir,
        drafts_dir=drafts_dir,
        backups_dir=backups_dir,
        archive_dir=archive_dir,
        ops_db_path=ops_db,
        vectors_db_path=vectors_db,
        logs_dir=logs_dir,
        embedding_client=embedder,
        review_note="Approved",
    )
    assert out["status"] == "promoted"

    vcon = open_vectors_db(vectors_db)
    try:
        rows = vcon.execute(
            "SELECT text FROM ltm_memories WHERE source_block_id = 'human' AND status = 'active'"
        ).fetchall()
        assert any("clear measured evidence" in str(r["text"]).lower() for r in rows)
    finally:
        vcon.close()


def test_vector_store_logs_warning_on_embedding_dimension_mismatch(tmp_path: Path) -> None:
    """Dimension mismatches in query_visible_stm / query_visible_ltm emit a memory warning."""
    logs_dir = tmp_path / "logs"
    vcon = open_vectors_db(tmp_path / "memory_vectors.sqlite")
    try:
        insert_stm_memory(
            vcon,
            memory_id="stm_old",
            turn_id="t_1",
            session_id="s_1",
            owner_scope="host",
            visibility="private",
            text="Old 4-dim STM vector",
            vector=_unit_vec(0, dim=4),
            embedding_model="old-model",
            salience=0.6,
        )
        insert_ltm_memory(
            vcon,
            memory_id="ltm_old",
            kind="library_pointer",
            owner_scope="host",
            visibility="shared",
            text="Old 4-dim LTM vector",
            vector=_unit_vec(0, dim=4),
            embedding_model="old-model",
            source_block_id="interests",
            source_claim_id="i-1",
        )
        stm_res = query_visible_stm(
            vcon,
            _unit_vec(0, dim=8),
            viewer_scope="host",
            logs_dir=logs_dir,
        )
        ltm_res = query_visible_ltm(
            vcon,
            _unit_vec(0, dim=8),
            viewer_scope="host",
            logs_dir=logs_dir,
        )
        assert stm_res == []
        assert ltm_res == []
    finally:
        vcon.close()

    logs = read_logs(logs_dir=logs_dir, category="memory")
    msgs = [str(ev.get("message", "")) for ev in logs["companion_events"]]
    assert any("query_visible_stm skipped 1 row(s)" in m for m in msgs)
    assert any("query_visible_ltm skipped 1 row(s)" in m for m in msgs)


def test_runtime_inventory_loud_cue_router_and_library_pointers_lines(tmp_path: Path) -> None:
    """Block 3 emits explicit cue_router & library_pointers lines for primary turns only."""
    from companion.memory.router import CueAutoLoadItem, CueIndexLoadResult, load_effective_cue_entries
    from companion.memory.shelf import load_shelf

    shelf_dir = tmp_path / "shelf"
    lib_dir = tmp_path / "library"
    vectors_db = tmp_path / "memory_vectors.sqlite"
    materialize_starter_shelf(shelf_dir)
    (lib_dir / "people").mkdir(parents=True)
    (lib_dir / "interests.json").write_text(
        json.dumps(
            {
                "id": "interests",
                "summary": "Interests",
                "cues": ["music"],
                "claims": [
                    {"id": "i-1", "text": "Polyphony.", "evidence": "TOLD", "status": "active"},
                    {"id": "i-2", "text": "Kepler orbits.", "evidence": "TOLD", "status": "active"},
                ],
            }
        ),
        encoding="utf-8",
    )
    cfg_path = tmp_path / "companion.json"
    cfg_path.write_text(
        json.dumps({"name": "Morgana", "primary_username": "sofia", "primary_display_name": "Sofia"}),
        encoding="utf-8",
    )
    shelf = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path)
    primary = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)
    guest = SpeakerIdentity(username="guest_x", display_name="Guest", is_primary=False)
    now_dt = dt.datetime(2026, 12, 11, 21, 0, tzinfo=dt.timezone.utc)

    # Seed ONLY 1 of 2 active claims into memory_vectors.sqlite -> MUST show UNINDEXED warning!
    vcon = open_vectors_db(vectors_db)
    try:
        insert_ltm_memory(
            vcon,
            memory_id="ltm_interests_i-1",
            kind="library_pointer",
            owner_scope="sofia",
            visibility="shared",
            text="[interests / i-1] Polyphony.",
            vector=_unit_vec(0),
            embedding_model="embed-v1",
            source_block_id="interests",
            source_claim_id="i-1",
        )
    finally:
        vcon.close()

    cue_ok = load_effective_cue_entries(shelf_dir=shelf_dir, library_dir=lib_dir)
    inv_zero = _build_runtime_inventory(
        now_utc=now_dt,
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="test-model",
        speaker=primary,
        block_filter=_make_block_filter(primary),
        library_dir=lib_dir,
        drafts_dir=tmp_path / "drafts",
        suggestions_dir=tmp_path / "suggestions",
        carryover_path=tmp_path / "carryover.json",
        cue_load_result=cue_ok,
        matched_cues=[],
        vectors_db_path=vectors_db,
    )
    assert "cue_router: ok (" in inv_zero
    assert "invoked=1 [det=0, sem=0, sem_scored=0" in inv_zero
    assert "; matched=0" in inv_zero
    assert "library_pointers: 1/2 active (50%) [WARNING: 1 UNINDEXED" in inv_zero

    # Broken cue index MUST surface ERROR loudly instead of looking like zero matches!
    cue_err = CueIndexLoadResult(
        entries=(),
        status="error",
        source="none",
        total_blocks=1,
        routable_blocks=0,
        error="cue routing unavailable: cue_index.md missing and 0 blocks declare JSON cues",
    )
    inv_err = _build_runtime_inventory(
        now_utc=now_dt,
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="test-model",
        speaker=primary,
        block_filter=_make_block_filter(primary),
        library_dir=lib_dir,
        drafts_dir=tmp_path / "drafts",
        suggestions_dir=tmp_path / "suggestions",
        carryover_path=tmp_path / "carryover.json",
        cue_load_result=cue_err,
        matched_cues=[
            CueAutoLoadItem(id="interests", matched_cues=("music",), score=5.0, loaded=True, summary="Interests", match_arm="deterministic"),
            CueAutoLoadItem(id="wants", matched_cues=(), score=0.8, loaded=False, summary="Wants", match_arm="semantic", semantic_cosine=0.8),
        ],
        vectors_db_path=vectors_db,
    )
    assert "cue_router: ERROR (cue routing unavailable" in inv_err

    # Sync second claim -> 100% healthy, and verify matched breakdown formatting!
    vcon = open_vectors_db(vectors_db)
    try:
        sync_library_pointers_to_ltm(
            vcon,
            library_dir=lib_dir,
            shelf_dir=shelf_dir,
            embedding_client=ScriptedEmbeddingClient(default_vector=_unit_vec(0), model="embed-v1"),
            primary_username="sofia",
        )
    finally:
        vcon.close()

    inv_healthy = _build_runtime_inventory(
        now_utc=now_dt,
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="test-model",
        speaker=primary,
        block_filter=_make_block_filter(primary),
        library_dir=lib_dir,
        drafts_dir=tmp_path / "drafts",
        suggestions_dir=tmp_path / "suggestions",
        carryover_path=tmp_path / "carryover.json",
        cue_load_result=cue_ok,
        matched_cues=[
            CueAutoLoadItem(id="interests", matched_cues=("music",), score=5.0, loaded=True, summary="Interests", match_arm="deterministic"),
            CueAutoLoadItem(id="wants", matched_cues=(), score=0.8, loaded=False, summary="Wants", match_arm="semantic", semantic_cosine=0.8),
        ],
        cue_telemetry={"det_invoked": True, "sem_invoked": True, "sem_top_block": "wants", "sem_top_cosine": 0.652},
        vectors_db_path=vectors_db,
    )
    assert "invoked=1 [det=1, sem=1; loaded=1, hinted=1, sem_scored=0, sem_top=wants:0.652]; matched=2" in inv_healthy
    assert "library_pointers: 2/2 active (100%)" in inv_healthy

    # Guest isolation: guests MUST NOT see cue_router or library_pointers lines!
    inv_guest = _build_runtime_inventory(
        now_utc=now_dt,
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="test-model",
        speaker=guest,
        block_filter=_make_block_filter(guest),
        library_dir=lib_dir,
        drafts_dir=tmp_path / "drafts",
        suggestions_dir=tmp_path / "suggestions",
        carryover_path=tmp_path / "carryover.json",
        cue_load_result=cue_ok,
        matched_cues=[],
        vectors_db_path=vectors_db,
    )
    assert "cue_router:" not in inv_guest
    assert "library_pointers:" not in inv_guest


def test_ui_vector_health_coverage_and_sync_library_pointers_primary_only(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    """Reflection drawer shows Library pointer coverage and primary-only Sync Library Pointers works."""
    from django.conf import settings
    from django.contrib.auth import get_user_model
    from django.test import Client

    data_dir = tmp_path / "data"
    materialize_starter_shelf(data_dir / "shelf")
    (data_dir / "library" / "people").mkdir(parents=True)
    (data_dir / "library" / "interests.json").write_text(
        json.dumps(
            {
                "id": "interests",
                "summary": "Interests",
                "cues": ["astronomy"],
                "claims": [
                    {"id": "i-1", "text": "Orbital resonance.", "evidence": "TOLD", "status": "active"},
                    {"id": "i-2", "text": "Polyphonic music.", "evidence": "TOLD", "status": "active"},
                ],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(settings, "COMPANION_DATA_DIR", data_dir)

    # Pre-create empty vector DB so Vector Health card shows 0/2 unindexed before sync.
    vcon = open_vectors_db(data_dir / "db" / "memory_vectors.sqlite")
    vcon.close()

    import companion.memory.embeddings as emb_mod

    monkeypatch.setattr(
        emb_mod,
        "EmbeddingClient",
        lambda *a, **kw: ScriptedEmbeddingClient(default_vector=_unit_vec(2), model="embed-v1"),
    )

    User = get_user_model()
    primary, _ = User.objects.get_or_create(username="sofia")
    primary.set_password("pw123456")
    primary.save()
    guest, _ = User.objects.get_or_create(username="guest_vec_sync")
    guest.set_password("pw123456")
    guest.save()

    guest_client = Client()
    assert guest_client.login(username="guest_vec_sync", password="pw123456")
    assert guest_client.post("/reflection/vectors/sync-pointers/").status_code == 403

    primary_client = Client()
    assert primary_client.login(username="sofia", password="pw123456")

    r_before = primary_client.get("/drawers/reflection/?section=memory")
    assert r_before.status_code == 200
    html_before = r_before.content.decode("utf-8")
    assert "0/2 (0%)" in html_before
    assert "2 unindexed" in html_before
    assert "Sync Library Pointers" in html_before

    r_sync = primary_client.post("/reflection/vectors/sync-pointers/", {"section": "memory"})
    assert r_sync.status_code == 200
    html_after = r_sync.content.decode("utf-8")
    assert "2 claim pointer(s) synced" in html_after
    assert "2/2 (100%)" in html_after

