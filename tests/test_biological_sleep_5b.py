"""Tests for Phase 09a: Two-Stage Biological Sleep (5B), Waking Endorsement, & Epistemic Health."""

from __future__ import annotations

import ast
import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.dream import (
    _META_LAST_SLEEP_TS,
    is_sleep_window_eligible,
    run_biological_sleep,
)
from companion.engine.idle_thoughts import _build_inward_ltm_spark, run_idle_thoughts
from companion.engine.reflection import (
    REFLECTION_ACTIONS,
    _build_compact_memory_overview,
    parse_triage_selection,
    run_self_reflection,
)
from companion.guards.db import (
    create_session,
    create_turn,
    open_turns_db,
    set_meta,
)
from companion.llm.client import CompletionResult
from companion.logging_store import log_companion_event
from companion.memory.dream_endorsement import (
    endorse_dream_candidate,
    list_dream_candidates,
    load_rejected_dream_vectors,
    make_review_dream_candidates_tool_handler,
    save_quarantined_dream_candidate,
)
from companion.memory.embeddings import ScriptedEmbeddingClient, l2_normalize
from companion.memory.library import load_library_block, materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.vector_store import (
    insert_ltm_memory,
    insert_stm_memory,
    open_vectors_db,
    upsert_ltm_link,
)


class _ScriptedLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: Any = None,
    ) -> CompletionResult:
        self.calls.append({"system_prompt": system_prompt, "messages": messages, "tools": tools})
        text = (
            self._responses.pop(0)
            if self._responses
            else '{"status": "nothing_surfaced", "reason": "empty"}'
        )
        return CompletionResult(
            content=text,
            tool_calls=(),
            chip_id=getattr(tier, "chip_id", "cheap"),
            model=getattr(tier, "model", "test-model"),
            endpoint=getattr(tier, "endpoint", "http://test"),
            prompt_tokens=120,
            completion_tokens=45,
            finish_reason="stop",
        )


def _test_models_cfg() -> ModelsConfig:
    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="test-cheap",
        endpoint="http://localhost:1",
        api_key_env="",
        max_tokens=1024,
        temperature=0.4,
    )
    return ModelsConfig(
        default_chat_tier="cheap",
        background_jobs={"self_reflection": "cheap"},
        tiers={"cheap": tier},
    )


def _setup_starter_env(tmp_path: Path) -> dict[str, Path]:
    repo_root = Path(__file__).resolve().parent.parent
    shelf_dir = materialize_starter_shelf(
        tmp_path / "shelf",
        src_dir=repo_root / "data" / "shelf",
    )
    library_dir = materialize_starter_library(
        tmp_path / "library",
        src_dir=repo_root / "data" / "library",
    )
    cfg_path = tmp_path / "companion.json"
    cfg_path.write_text(
        json.dumps(
            {
                "name": "Companion",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "host",
                "primary_display_name": "Host",
            }
        ),
        encoding="utf-8",
    )
    return {
        "shelf_dir": shelf_dir,
        "library_dir": library_dir,
        "companion_cfg": cfg_path,
        "turns_db": tmp_path / "db" / "turns.sqlite",
        "locks_db": tmp_path / "db" / "locks.sqlite",
        "vectors_db": tmp_path / "db" / "memory_vectors.sqlite",
        "dreams_dir": tmp_path / "dreams",
        "drafts_dir": tmp_path / "drafts",
        "changes_dir": tmp_path / "changes",
        "backups_dir": tmp_path / "backups",
        "archive_dir": tmp_path / "archive",
        "diary_dir": tmp_path / "diary",
        "objections_dir": tmp_path / "objections",
        "suggestions_dir": tmp_path / "suggestions",
        "stats_dir": tmp_path / "stats",
        "switches_dir": tmp_path / "switches",
        "logs_dir": tmp_path / "logs",
        "carryover_path": tmp_path / "carryover.json",
    }


def test_sleep_authority_air_gap_ast_forbids_house_mutators() -> None:
    dream_path = Path(__file__).resolve().parent.parent / "companion" / "engine" / "dream.py"
    source = dream_path.read_text(encoding="utf-8")
    tree = ast.parse(source)
    forbidden = {"apply_autonomous_library_change", "promote_draft", "update_person_notes"}
    imported_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            for alias in node.names:
                imported_names.add(alias.name)
        elif isinstance(node, ast.Name):
            imported_names.add(node.id)
    assert forbidden.isdisjoint(imported_names), f"Sleep Air-Gap violated: {forbidden & imported_names}"


def test_sleep_window_eligibility_schedule_matrix(tmp_path: Path) -> None:
    turns_db = tmp_path / "db" / "turns.sqlite"
    con = open_turns_db(turns_db)
    try:
        base = dt.datetime(2026, 12, 10, 14, 0, tzinfo=dt.timezone.utc)
        # < 20h -> too_soon (0 calls)
        set_meta(con, _META_LAST_SLEEP_TS, str((base - dt.timedelta(hours=10)).timestamp()))
        d_soon = is_sleep_window_eligible(con, now_utc=base, idle_seconds_fn=lambda: 3600.0)
        assert not d_soon.eligible and d_soon.reason == "too_soon"

        # force=True bypasses too_soon
        d_forced = is_sleep_window_eligible(con, now_utc=base, force=True, idle_seconds_fn=lambda: 0.0)
        assert d_forced.eligible and d_forced.reason == "forced"

        # 24h elapsed, daytime, active host -> waiting_for_quiet_window
        set_meta(con, _META_LAST_SLEEP_TS, str((base - dt.timedelta(hours=24)).timestamp()))
        d_wait = is_sleep_window_eligible(con, now_utc=base, idle_seconds_fn=lambda: 60.0)
        assert not d_wait.eligible and d_wait.reason == "waiting_for_quiet_window"

        # 24h elapsed, host idle >= 1800s -> quiet_host_idle
        d_idle = is_sleep_window_eligible(con, now_utc=base, idle_seconds_fn=lambda: 1850.0)
        assert d_idle.eligible and d_idle.reason == "quiet_host_idle"

        # 24h elapsed, local 03:00 -> quiet_night_hours
        night = dt.datetime(2026, 12, 10, 3, 15, tzinfo=dt.timezone.utc)
        set_meta(con, _META_LAST_SLEEP_TS, str((night - dt.timedelta(hours=24)).timestamp()))
        d_night = is_sleep_window_eligible(con, now_utc=night, idle_seconds_fn=lambda: 10.0)
        assert d_night.eligible and d_night.reason == "quiet_night_hours"

        # >= 36h elapsed -> ceiling_reached regardless of idle/hour
        set_meta(con, _META_LAST_SLEEP_TS, str((base - dt.timedelta(hours=38)).timestamp()))
        d_ceil = is_sleep_window_eligible(con, now_utc=base, idle_seconds_fn=lambda: 0.0)
        assert d_ceil.eligible and d_ceil.reason == "ceiling_reached"
    finally:
        con.close()


def test_nrem_per_scope_por_adjacency_contradictions_external_and_stm_pruning(tmp_path: Path) -> None:
    env = _setup_starter_env(tmp_path)
    now = dt.datetime(2026, 12, 12, 4, 0, tzinfo=dt.timezone.utc)

    vcon = open_vectors_db(env["vectors_db"])
    try:
        # Existing host LTM row to be linked with `contradicts` (must stay active!).
        v_a = l2_normalize([1.0, 0.0, 0.0, 0.0])
        v_por = l2_normalize([0.65, 0.76, 0.0, 0.0])  # cosine ~0.65 (<0.78, >=0.55)
        v_ext = l2_normalize([0.0, 0.0, 1.0, 0.0])
        insert_ltm_memory(
            vcon,
            ltm_id="ltm_old_claim",
            owner_scope="host",
            visibility="primary",
            kind="semantic",
            text="Earlier claim about sleep cadence.",
            embedding=v_a,
            now_utc=now - dt.timedelta(days=20),
        )
        # Two host STM traces linked by por- temporal adjacency (delta=120s, cos=0.65, salience=0.75)
        insert_stm_memory(
            vcon,
            stm_id="stm_1",
            owner_scope="host",
            visibility="primary",
            text="First connected thought.",
            embedding=v_a,
            salience=0.75,
            prev_stm_id="",
            now_utc=now - dt.timedelta(hours=2),
        )
        insert_stm_memory(
            vcon,
            stm_id="stm_2",
            owner_scope="host",
            visibility="primary",
            text="Second temporally adjacent thought.",
            embedding=v_por,
            salience=0.70,
            prev_stm_id="stm_1",
            now_utc=now - dt.timedelta(hours=2) + dt.timedelta(seconds=120),
        )
        # External scope STM trace (must force visibility='external' & kind='external_source')
        insert_stm_memory(
            vcon,
            stm_id="stm_ext_1",
            owner_scope="external",
            visibility="external",
            text="External article summary.",
            embedding=v_ext,
            salience=0.80,
            now_utc=now - dt.timedelta(hours=3),
        )
        # Old STM trace (>14d) for deterministic 0-call pruning
        insert_stm_memory(
            vcon,
            stm_id="stm_ancient",
            owner_scope="host",
            visibility="primary",
            text="Old ephemeral trace.",
            embedding=v_a,
            salience=0.20,
            now_utc=now - dt.timedelta(days=20),
        )
    finally:
        vcon.close()

    # Seed one primary turn in last 36h for Stage 2 REM
    tcon = open_turns_db(env["turns_db"])
    try:
        sess = create_session(tcon, title="Night", owner_username="host", now=now.timestamp() - 3600)
        create_turn(
            tcon,
            session_id=sess["session_id"],
            role="user",
            content="Thinking about how contradictions should stay alive.",
            started_at=now.timestamp() - 3600,
            finished_at=now.timestamp() - 3600,
        )
    finally:
        tcon.close()

    llm = _ScriptedLLM(
        [
            # Cluster 1 (external scope sorted alphabetically before host)
            json.dumps(
                {
                    "action": "PROMOTE_SEMANTIC",
                    "relation_to_existing": "KEEP_AS_IS",
                    "target_ltm_id": "",
                    "summary_text": "Distilled external reading fact.",
                    "confidence": 0.85,
                    "reason": "external note",
                }
            ),
            # Cluster 2 (host scope -> contradicts existing ltm_old_claim)
            json.dumps(
                {
                    "action": "PROMOTE_EPISODIC",
                    "relation_to_existing": "LINK_CONTRADICTION",
                    "target_ltm_id": "ltm_old_claim",
                    "summary_text": "Revised perspective contradicting earlier cadence view.",
                    "confidence": 0.80,
                    "reason": "genuine tension",
                }
            ),
            # Stage 2 REM -> 1 candidate
            json.dumps(
                {
                    "status": "candidates",
                    "candidates": [
                        {
                            "title": "Contradiction preservation",
                            "synthesis": "Keeping both dated claims alive makes revision auditable.",
                            "suggested_destination": "carryover",
                            "supporting_ltm_ids": ["ltm_old_claim"],
                            "supporting_turn_ids": [],
                            "rationale": "Cross-domain spark",
                        }
                    ],
                }
            ),
        ]
    )
    embedder = ScriptedEmbeddingClient(default_vector=l2_normalize([0.0, 1.0, 0.0, 0.0]))

    res = run_biological_sleep(
        trigger="pulse",
        force=True,
        client=llm,
        embedding_client=embedder,
        models_cfg=_test_models_cfg(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        vectors_db_path=env["vectors_db"],
        shelf_dir=env["shelf_dir"],
        dreams_dir=env["dreams_dir"],
        stats_dir=env["stats_dir"],
        switches_dir=env["switches_dir"],
        logs_dir=env["logs_dir"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: now,
    )
    assert res.ran is True
    assert res.nrem is not None
    assert res.nrem.contradictions_linked == 1
    assert res.nrem.stm_pruned >= 1

    # Verify BOTH contradicting LTM rows remain active AND external row forced external_source!
    vcon = open_vectors_db(env["vectors_db"], readonly=True)
    try:
        old_row = vcon.execute("SELECT status FROM ltm_memories WHERE ltm_id = 'ltm_old_claim'").fetchone()
        assert old_row["status"] == "active"
        ext_rows = vcon.execute("SELECT visibility, kind FROM ltm_memories WHERE owner_scope = 'external'").fetchall()
        assert len(ext_rows) == 1
        assert ext_rows[0]["visibility"] == "external"
        assert ext_rows[0]["kind"] == "external_source"
        clinks = vcon.execute("SELECT * FROM ltm_links WHERE link_type = 'contradicts'").fetchall()
        assert len(clinks) == 1
    finally:
        vcon.close()

    # Verify turns.sqlite was NEVER pruned!
    tcon = open_turns_db(env["turns_db"])
    try:
        cnt = tcon.execute("SELECT COUNT(*) FROM turns").fetchone()[0]
        assert cnt == 1
    finally:
        tcon.close()

    # Verify Stage 2 REM quarantined candidate on disk!
    pending = list_dream_candidates(status="awaiting_waking_endorsement", dreams_dir=env["dreams_dir"], now_utc=now)
    assert len(pending) == 1
    assert pending[0]["title"] == "Contradiction preservation"

    # Verify latest_nrem_digest is surfaced in reflection compact overview with 0 LLM calls
    overview_after = _build_compact_memory_overview(
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        drafts_dir=env["drafts_dir"],
        changes_dir=env["changes_dir"],
        objections_dir=env["objections_dir"],
        suggestions_dir=env["suggestions_dir"],
        speakers_in_batch=["host"],
        vectors_db_path=env["vectors_db"],
        dreams_dir=env["dreams_dir"],
        logs_dir=env["logs_dir"],
        now_utc=now,
    )
    assert "latest_nrem_digest:" in overview_after
    assert "contradictions=1" in overview_after

    # Re-running without force after 24h (04:00 UTC quiet_night_hours) with unchanged turns
    # inside the 36h REM window -> REM preflight exits with 0 REM calls (`unchanged_sig`)!
    llm2 = _ScriptedLLM([])
    res2 = run_biological_sleep(
        trigger="pulse",
        force=False,
        client=llm2,
        embedding_client=embedder,
        models_cfg=_test_models_cfg(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        vectors_db_path=env["vectors_db"],
        shelf_dir=env["shelf_dir"],
        dreams_dir=env["dreams_dir"],
        stats_dir=env["stats_dir"],
        switches_dir=env["switches_dir"],
        logs_dir=env["logs_dir"],
        companion_cfg_path=env["companion_cfg"],
        idle_seconds_fn=lambda: 0.0,
        now_fn=lambda: now + dt.timedelta(hours=24),
    )
    assert res2.rem is not None
    assert res2.rem.reason == "unchanged_sig"
    assert res2.rem.llm_calls == 0


def test_rem_cosine_antiloop_dedupe_and_budget_switch_off(tmp_path: Path) -> None:
    env = _setup_starter_env(tmp_path)
    now = dt.datetime(2026, 12, 13, 3, 0, tzinfo=dt.timezone.utc)
    v_loop = l2_normalize([0.0, 1.0, 0.0, 0.0])

    # Seed an active threads LTM pointer so REM >= 0.82 dedupe suppresses matching candidates
    vcon = open_vectors_db(env["vectors_db"])
    try:
        insert_ltm_memory(
            vcon,
            ltm_id="ltm_threads_t1",
            owner_scope="host",
            visibility="primary",
            kind="library_pointer",
            source_block_id="threads",
            source_claim_id="t1",
            text="Existing active thread direction.",
            embedding=v_loop,
            now_utc=now - dt.timedelta(days=1),
        )
    finally:
        vcon.close()

    tcon = open_turns_db(env["turns_db"])
    try:
        sess = create_session(tcon, title="Night2", owner_username="host", now=now.timestamp() - 1800)
        create_turn(
            tcon,
            session_id=sess["session_id"],
            role="user",
            content="Turning over an existing thread again.",
            started_at=now.timestamp() - 1800,
            finished_at=now.timestamp() - 1800,
        )
    finally:
        tcon.close()

    llm = _ScriptedLLM(
        [
            json.dumps(
                {
                    "status": "candidates",
                    "candidates": [
                        {
                            "title": "Duplicate direction",
                            "synthesis": "Existing active thread direction restated.",
                            "suggested_destination": "carryover",
                            "rationale": "Loop test",
                        }
                    ],
                }
            )
        ]
    )
    embedder = ScriptedEmbeddingClient(default_vector=v_loop)

    res = run_biological_sleep(
        trigger="pulse",
        force=True,
        client=llm,
        embedding_client=embedder,
        models_cfg=_test_models_cfg(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        vectors_db_path=env["vectors_db"],
        shelf_dir=env["shelf_dir"],
        dreams_dir=env["dreams_dir"],
        stats_dir=env["stats_dir"],
        switches_dir=env["switches_dir"],
        logs_dir=env["logs_dir"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: now,
    )
    assert res.ran is True
    assert res.rem is not None
    assert res.rem.candidates_deduped == 1
    assert res.rem.candidates_written == ()
    assert res.rem.reason == "nothing_surfaced"

    # Independent OFF switches halt NREM and REM with 0 LLM calls
    env["switches_dir"].mkdir(parents=True, exist_ok=True)
    (env["switches_dir"] / "dream_nrem.OFF").write_text("off\n", encoding="utf-8")
    (env["switches_dir"] / "dream_rem.OFF").write_text("off\n", encoding="utf-8")
    llm_off = _ScriptedLLM([])
    res_off = run_biological_sleep(
        trigger="pulse",
        force=True,
        client=llm_off,
        embedding_client=embedder,
        models_cfg=_test_models_cfg(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        vectors_db_path=env["vectors_db"],
        shelf_dir=env["shelf_dir"],
        dreams_dir=env["dreams_dir"],
        stats_dir=env["stats_dir"],
        switches_dir=env["switches_dir"],
        logs_dir=env["logs_dir"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: now + dt.timedelta(hours=1),
    )
    assert res_off.llm_calls == 0
    assert res_off.nrem is not None and not res_off.nrem.ran
    assert res_off.rem is not None and not res_off.rem.ran


def test_waking_endorsement_only_companion_and_rejected_vector_antiloop(tmp_path: Path) -> None:
    env = _setup_starter_env(tmp_path)
    now = dt.datetime(2026, 12, 12, 10, 0, tzinfo=dt.timezone.utc)
    vec = l2_normalize([0.5, 0.5, 0.5, 0.5])

    c1 = save_quarantined_dream_candidate(
        title="Spark one",
        synthesis="A quiet thought worth keeping on carryover.",
        suggested_destination="carryover",
        embedding=vec,
        dreams_dir=env["dreams_dir"],
        now_utc=now,
    )
    c2 = save_quarantined_dream_candidate(
        title="Repetitive loop",
        synthesis="Spaces between spaces again.",
        suggested_destination="carryover",
        embedding=vec,
        dreams_dir=env["dreams_dir"],
        now_utc=now,
    )
    c3 = save_quarantined_dream_candidate(
        title="Thread direction",
        synthesis="Investigate epistemic tension cadence.",
        suggested_destination="threads",
        embedding=vec,
        dreams_dir=env["dreams_dir"],
        now_utc=now,
    )
    c4 = save_quarantined_dream_candidate(
        title="Expiring spark",
        synthesis="Should auto-expire after 7 days.",
        suggested_destination="carryover",
        embedding=vec,
        dreams_dir=env["dreams_dir"],
        now_utc=now - dt.timedelta(days=8),
    )

    # Human actor is hard-refused!
    with pytest.raises(PermissionError):
        endorse_dream_candidate(
            c1["dream_id"],
            decision="endorse",
            actor="human_host",
            dreams_dir=env["dreams_dir"],
            carryover_path=env["carryover_path"],
            archive_dir=env["archive_dir"],
        )

    # Waking companion cannot endorse directly into host-gated Tier 2 blocks (e.g. 'human')
    with pytest.raises(PermissionError):
        endorse_dream_candidate(
            c3["dream_id"],
            decision="endorse",
            destination="human",
            actor="waking_companion",
            dreams_dir=env["dreams_dir"],
            library_dir=env["library_dir"],
            archive_dir=env["archive_dir"],
            backups_dir=env["backups_dir"],
            changes_dir=env["changes_dir"],
            now_utc=now,
        )

    # Waking companion endorses c1 -> Carryover Pad
    out_end = endorse_dream_candidate(
        c1["dream_id"],
        decision="endorse",
        destination="carryover",
        actor="waking_companion",
        dreams_dir=env["dreams_dir"],
        carryover_path=env["carryover_path"],
        archive_dir=env["archive_dir"],
        now_utc=now,
    )
    assert out_end["status"] == "endorsed"
    assert out_end["written_ref"]["source"] == "waking_endorsed_dream"

    # Waking companion endorses c3 -> threads.json with source='waking_endorsed_dream'
    out_thread = endorse_dream_candidate(
        c3["dream_id"],
        decision="endorse",
        destination="threads",
        actor="waking_companion",
        dreams_dir=env["dreams_dir"],
        library_dir=env["library_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        now_utc=now,
    )
    assert out_thread["status"] == "endorsed"
    assert out_thread["written_ref"]["source"] == "waking_endorsed_dream"
    threads_blk = load_library_block("threads", library_dir=env["library_dir"])
    assert threads_blk is not None
    assert any(c.id == out_thread["written_ref"]["claim_id"] for c in threads_blk.claims)

    # Waking companion rejects c2 -> vector persisted in vector_meta["rejected_dream_vectors"]
    out_rej = endorse_dream_candidate(
        c2["dream_id"],
        decision="reject",
        note="repetitive theme",
        actor="waking_companion",
        dreams_dir=env["dreams_dir"],
        vectors_db_path=env["vectors_db"],
        now_utc=now,
    )
    assert out_rej["status"] == "rejected"
    assert out_rej["vector_recorded"] is True
    rejected_vecs = load_rejected_dream_vectors(vectors_db_path=env["vectors_db"])
    assert len(rejected_vecs) == 1

    # Listing at `now` auto-expires c4 (>7d old)
    handler = make_review_dream_candidates_tool_handler(dreams_dir=env["dreams_dir"], now_fn=lambda: now)
    listed = handler({"action": "list"})
    assert listed["count"] == 0
    expired = list_dream_candidates(status="expired", dreams_dir=env["dreams_dir"], now_utc=now)
    assert any(d["dream_id"] == c4["dream_id"] for d in expired)


def test_reflection_endorse_dreams_action_and_epistemic_health_counter(tmp_path: Path) -> None:
    env = _setup_starter_env(tmp_path)
    assert "endorse_dreams" in REFLECTION_ACTIONS
    chosen_off, _ = parse_triage_selection(
        '{"actions": ["endorse_dreams"]}',
        diary_available=False,
        dream_candidates_available=False,
    )
    assert chosen_off == []
    chosen_on, _ = parse_triage_selection(
        '{"actions": ["endorse_dreams"]}',
        diary_available=False,
        dream_candidates_available=True,
    )
    assert chosen_on == ["endorse_dreams"]

    now = dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone.utc)
    vcon = open_vectors_db(env["vectors_db"])
    try:
        v = l2_normalize([1.0, 0.0, 0.0, 0.0])
        insert_ltm_memory(
            vcon,
            ltm_id="l1",
            owner_scope="host",
            visibility="primary",
            kind="semantic",
            text="A",
            embedding=v,
            now_utc=now - dt.timedelta(days=20),
        )
        insert_ltm_memory(
            vcon,
            ltm_id="l2",
            owner_scope="host",
            visibility="primary",
            kind="semantic",
            text="B",
            embedding=v,
            now_utc=now - dt.timedelta(days=18),
        )
        upsert_ltm_link(
            vcon,
            source_ltm_id="l1",
            target_ltm_id="l2",
            link_type="contradicts",
            weight=0.9,
            now_utc=now - dt.timedelta(days=16),
        )
        # Labile LTM row
        vcon.execute("UPDATE ltm_memories SET labile = 1 WHERE id = 'l2'")
        # Guest-private row MUST NOT leak into inward idle_thoughts LTM spark!
        insert_ltm_memory(
            vcon,
            ltm_id="l_guest",
            owner_scope="bob",
            visibility="guest_only",
            kind="semantic",
            text="SECRET_GUEST_NOTE",
            embedding=v,
            now_utc=now,
        )
        # Raw STM trace MUST NOT leak into inward idle_thoughts LTM spark!
        insert_stm_memory(
            vcon,
            stm_id="stm_raw_only",
            owner_scope="host",
            visibility="primary",
            text="RAW_STM_TRACE_ONLY",
            embedding=v,
            now_utc=now,
        )
    finally:
        vcon.close()

    # Log 1 ok + 1 error tool event inside 7d window -> tool_failure_rate_7d=50.0%
    log_companion_event(
        category="tool",
        level="info",
        message="tool ok",
        logs_dir=env["logs_dir"],
        now_utc=now - dt.timedelta(days=1),
    )
    log_companion_event(
        category="tool",
        level="error",
        message="tool fail",
        logs_dir=env["logs_dir"],
        now_utc=now - dt.timedelta(days=1),
    )

    overview = _build_compact_memory_overview(
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        drafts_dir=env["drafts_dir"],
        changes_dir=env["changes_dir"],
        objections_dir=env["objections_dir"],
        suggestions_dir=env["suggestions_dir"],
        speakers_in_batch=["host"],
        vectors_db_path=env["vectors_db"],
        dreams_dir=env["dreams_dir"],
        logs_dir=env["logs_dir"],
        now_utc=now,
    )
    assert "epistemic_health_7d (MEASURED, zero obligation):" in overview
    assert "aged_contradictions_14d=1" in overview
    assert "pending_labile_ltm=1" in overview
    assert "tool_failure_rate_7d=50.0%" in overview

    spark = _build_inward_ltm_spark(
        vectors_db_path=env["vectors_db"],
        primary_username="host",
        limit=2,
    )
    assert "SECRET_GUEST_NOTE" not in spark
    assert "RAW_STM_TRACE_ONLY" not in spark
    assert "OPTIONAL LTM SPARK" in spark

    # End-to-end reflection endorsement of a pending REM dream candidate
    cand = save_quarantined_dream_candidate(
        title="Waking reflection spark",
        synthesis="Carry this insight into next session.",
        suggested_destination="carryover",
        embedding=l2_normalize([0.0, 0.0, 1.0, 0.0]),
        dreams_dir=env["dreams_dir"],
        now_utc=now,
    )
    llm_refl = _ScriptedLLM(
        [
            json.dumps({"actions": ["endorse_dreams"], "notes": {"endorse_dreams": "review dream"}}),
            json.dumps(
                {
                    "responses": [
                        {
                            "dream_id": cand["dream_id"],
                            "decision": "endorse",
                            "destination": "carryover",
                            "note": "worth holding",
                        }
                    ]
                }
            ),
        ]
    )
    tcon = open_turns_db(env["turns_db"])
    tcon.close()
    refl_res = run_self_reflection(
        trigger="user_prompt",
        explicit_user_tier="cheap",
        client=llm_refl,
        models_cfg=_test_models_cfg(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        drafts_dir=env["drafts_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        diary_dir=env["diary_dir"],
        objections_dir=env["objections_dir"],
        suggestions_dir=env["suggestions_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        vectors_db_path=env["vectors_db"],
        dreams_dir=env["dreams_dir"],
        carryover_path=env["carryover_path"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: now,
    )
    assert refl_res.ran is True
    assert "endorse_dreams" in refl_res.chosen_actions
    assert not list_dream_candidates(
        status="awaiting_waking_endorsement",
        dreams_dir=env["dreams_dir"],
        now_utc=now,
    )


def test_idle_thoughts_inward_spark_and_post_write_ltm_sync(tmp_path: Path) -> None:
    env = _setup_starter_env(tmp_path)
    now = dt.datetime(2026, 12, 21, 9, 0, tzinfo=dt.timezone.utc)
    vcon = open_vectors_db(env["vectors_db"])
    try:
        v = l2_normalize([1.0, 0.0, 0.0, 0.0])
        insert_ltm_memory(
            vcon,
            ltm_id="ltm_host_spark",
            owner_scope="host",
            visibility="primary",
            kind="semantic",
            text="Consolidated host spark memory.",
            embedding=v,
            now_utc=now - dt.timedelta(hours=4),
        )
    finally:
        vcon.close()

    tcon = open_turns_db(env["turns_db"])
    tcon.close()

    llm_idle = _ScriptedLLM(
        [
            json.dumps(
                {
                    "decision": "thread",
                    "operation": "open_thread",
                    "payload": {
                        "thread_id": "idle-spark-thread",
                        "text": "Follow up on consolidated spark.",
                        "user": "any",
                    },
                    "rationale": "sparked from LTM",
                }
            )
        ]
    )
    res = run_idle_thoughts(
        trigger="pulse",
        force=True,
        client=llm_idle,
        models_cfg=_test_models_cfg(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        vectors_db_path=env["vectors_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        drafts_dir=env["drafts_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        diary_dir=env["diary_dir"],
        carryover_path=env["carryover_path"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: now,
    )
    assert res.ran is True
    assert res.reason == "thread"
    assert "OPTIONAL LTM SPARK" in llm_idle.calls[0]["messages"][0]["content"]
    assert "Consolidated host spark memory." in llm_idle.calls[0]["messages"][0]["content"]

    # Post-write sync created an LTM pointer for the new thread!
    vcon = open_vectors_db(env["vectors_db"], readonly=True)
    try:
        ptr = vcon.execute(
            "SELECT * FROM ltm_memories WHERE id = 'ltm_threads_idle-spark-thread' AND status = 'active'"
        ).fetchone()
        assert ptr is not None
    finally:
        vcon.close()
