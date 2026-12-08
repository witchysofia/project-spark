"""Isolated tests for Phase 08a Associative RAG, 4 Zero-LLM Seams, and Backfill/Re-embed."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from companion.auth import SpeakerIdentity
from companion.config import CompanionSettings, ModelsConfig, ModelTierConfig
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, open_locks_db, open_turns_db
from companion.management.commands.backfill_memory_vectors import run_backfill_memory_vectors
from companion.management.commands.reembed_memories import run_reembed_memories
from companion.logging_store import read_logs
from companion.memory.associative import (
    DISTRESS_EMOTIONS,
    INLINE_NON_NEUTRAL_EMOTION_BONUS,
    compute_bio_score,
    compute_provenance_multiplier,
    compute_retention,
    compute_turn_salience,
    index_external_memory,
    index_turn_to_stm,
    post_turn_associative_update,
    recall_associative_memories,
    record_recall_ltp,
    sanitize_turn_for_indexing,
)
from companion.memory.embeddings import ScriptedEmbeddingClient
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.vector_store import (
    insert_ltm_memory,
    insert_stm_memory,
    open_vectors_db,
    pack_f32_vector,
    upsert_ltm_link,
)
from companion.llm.client import LLMClient, StreamChunk


def _unit_vec(index: int, dim: int = 8) -> list[float]:
    vec = [0.0] * dim
    vec[index % dim] = 1.0
    return vec


def _make_cfg(
    mode: str = "active",
    *,
    max_stm: int = 4,
    max_ltm: int = 4,
) -> CompanionSettings:
    return CompanionSettings(
        name="Companion",
        portrait_scale=1,
        shelf_token_cap=4500,
        primary_username="host",
        primary_display_name="the primary host",
        associative_recall_mode=mode,
        associative_max_stm=max_stm,
        associative_max_ltm=max_ltm,
    )


class _ScriptedTurnLLM(LLMClient):
    def __init__(self, rounds: list[list[StreamChunk]]) -> None:
        super().__init__()
        self._rounds = list(rounds)
        self.calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[StreamChunk]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tools": tools,
            }
        )
        yield from self._rounds.pop(0)


class _FailingEmbeddingClient:
    def embed(self, *args: Any, **kwargs: Any) -> Any:
        raise RuntimeError("simulated embedding outage")


def test_sanitize_turn_for_indexing_strips_markup_and_skips_short() -> None:
    row = {
        "status": "done",
        "role": "assistant",
        "content": (
            "<shadow>internal note</shadow>\nopened: intrigued\n"
            '<｜DSML｜function_calls><｜DSML｜invoke name="x"/></｜DSML｜function_calls>'
            "<tool_call>{}</tool_call><function_calls>foo</function_calls>"
            "This is a real substantive answer about architectural trade-offs."
            "<emotion>intrigued | clear reasoning</emotion>"
        ),
        "attachments_json": "",
    }
    res = sanitize_turn_for_indexing(row)
    assert res is not None
    cleaned, atts = res
    assert cleaned == "This is a real substantive answer about architectural trade-offs."
    assert atts == []

    # Short turn with 0 images skipped
    assert (
        sanitize_turn_for_indexing(
            {"status": "done", "role": "user", "content": "okay cool", "attachments_json": ""}
        )
        is None
    )
    # Non-done turn skipped
    assert (
        sanitize_turn_for_indexing(
            {"status": "error", "role": "assistant", "content": "x" * 60, "attachments_json": ""}
        )
        is None
    )
    # Short turn WITH image attachment allowed
    img_res = sanitize_turn_for_indexing(
        {
            "status": "done",
            "role": "user",
            "content": "look",
            "attachments_json": json.dumps(
                [{"id": "att_0123456789abcdef", "filename": "x.png", "mime_type": "image/png"}]
            ),
        }
    )
    assert img_res is not None
    assert len(img_res[1]) == 1


def test_compute_turn_salience_inline_vs_fallback_and_clamps() -> None:
    # Inline non-neutral + tool + diary boolean + claim cited -> 0.50 + 0.10 + 0.10 + 0.20 + 0.15 -> clamped to 1.0
    assert (
        compute_turn_salience(
            emotion="awe",
            emotion_source="inline",
            used_memory_or_write_tool=True,
            diary_recorded=1,
            claim_cited=True,
        )
        == 1.0
    )

    # Neutral, fallback, start_only, and empty emotion_source MUST all get +0.0
    assert compute_turn_salience(emotion="neutral", emotion_source="inline") == 0.50
    assert compute_turn_salience(emotion="angry", emotion_source="fallback") == 0.50
    assert compute_turn_salience(emotion="guarded", emotion_source="start_only") == 0.50
    assert compute_turn_salience(emotion="sad", emotion_source="") == 0.50

    # Neutralized interim flattening (`sug_7a1f8b8dbe9a`): every non-neutral inline
    # label — including formerly high/low sets and unlisted labels — gets uniform +0.10.
    assert INLINE_NON_NEUTRAL_EMOTION_BONUS == 0.10
    for label in (
        "angry",
        "sad",
        "awe",
        "guarded",
        "flustered",
        "flustered_happy",
        "bored",
        "annoyed",
        "intrigued",
        "wry_curiosity",
    ):
        assert compute_turn_salience(emotion=label, emotion_source="inline") == 0.60

    assert compute_turn_salience(is_external=True) == 0.38
    assert compute_turn_salience(diary_recorded=True) == 0.70
    # Step 2 held intentionally for Build 2: DISTRESS_EMOTIONS remains intact.
    assert DISTRESS_EMOTIONS == frozenset({"sad", "guarded", "angry"})


def test_zero_llm_seam3_provenance_multiplier_and_beliefs_exemption() -> None:
    assert compute_provenance_multiplier(evidence="MEASURED", distinct_session_hits=1) == 1.04
    assert compute_provenance_multiplier(evidence="TOLD", distinct_session_hits=3) == 1.04
    assert compute_provenance_multiplier(evidence="TOLD", distinct_session_hits=1) == 0.97
    assert (
        compute_provenance_multiplier(
            source_kind="external", evidence="MEASURED", distinct_session_hits=5
        )
        == 0.85
    )
    # Charter Clause V Register 2: beliefs explicitly exempted at 1.02
    assert (
        compute_provenance_multiplier(block_id="beliefs", evidence="", distinct_session_hits=1)
        == 1.02
    )

    # External hard-capped below personal equivalent
    ext_score = compute_bio_score(
        cosine=0.90,
        weight_bucket="external",
        age_days=1.0,
        stability_days=14.0,
        salience=0.50,
        source_kind="external",
    )
    pers_score = compute_bio_score(
        cosine=0.90,
        weight_bucket="stm_personal",
        age_days=1.0,
        stability_days=14.0,
        salience=0.50,
        source_kind="turn",
    )
    assert ext_score < pers_score
    assert compute_retention(0.0, 7.0) == pytest.approx(1.0)
    assert compute_retention(9999.0, 1.0) == pytest.approx(0.20)


def test_attention_clip_stats_respects_sql_visibility_wall_for_guests(tmp_path: Path) -> None:
    vectors_db = tmp_path / "memory_vectors.sqlite"
    logs_dir = tmp_path / "logs"
    vcon = open_vectors_db(vectors_db)
    now_dt = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)

    # Insert 6 private primary host STM memories matching axis 0
    for i in range(6):
        insert_stm_memory(
            vcon,
            memory_id=f"stm_host_{i}",
            owner_scope="host",
            visibility="private_to_owner",
            source_kind="turn",
            source_turn_id=f"t_s_{i}",
            source_session_id="sess_s",
            text=f"Private primary host memory number {i} about obsidian optics.",
            vector=pack_f32_vector(_unit_vec(0)),
            embedding_model="scripted",
            embedding_dim=8,
            salience=0.70,
            stability_days=10.0,
            created_at=now_dt.timestamp() - 3600,
        )
    vcon.close()

    embedder = ScriptedEmbeddingClient(default_vector=_unit_vec(0))
    guest = SpeakerIdentity(username="guest_mara_12ab", display_name="Mara", is_primary=False)
    host = SpeakerIdentity(username="host", display_name="the primary host", is_primary=True)

    # Guest MUST see 0 candidates and 0 clipped (never leaking the primary host's private rows!)
    guest_res = recall_associative_memories(
        user_prompt="Tell me about obsidian optics and lenses.",
        speaker=guest,
        turn_id="turn_g1",
        session_id="sess_g1",
        companion_cfg=_make_cfg("active"),
        vectors_db_path=vectors_db,
        embedding_client=embedder,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    assert guest_res.stm_items == ()
    assert guest_res.clip_stats.stm_candidates == 0
    assert guest_res.clip_stats.total_clipped == 0
    assert guest_res.clip_stats.render_inventory_line() == ""

    # Primary host sees 6 candidates -> 4 injected, 2 clipped -> dry telemetry line rendered
    host_res = recall_associative_memories(
        user_prompt="Tell me about obsidian optics and lenses.",
        speaker=host,
        turn_id="turn_s1",
        session_id="sess_s1",
        companion_cfg=_make_cfg("active"),
        vectors_db_path=vectors_db,
        embedding_client=embedder,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    assert len(host_res.stm_items) == 4
    assert host_res.clip_stats.stm_candidates == 6
    assert host_res.clip_stats.stm_clipped == 2
    assert "attention_clip: stm=4/6(-2)" in host_res.clip_stats.render_inventory_line()


def test_shadow_mode_returns_empty_and_logs_shadow_jsonl_and_fencing(tmp_path: Path) -> None:
    vectors_db = tmp_path / "memory_vectors.sqlite"
    logs_dir = tmp_path / "logs"
    now_dt = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)
    embedder = ScriptedEmbeddingClient(default_vector=_unit_vec(1))

    index_external_memory(
        source_url="https://lwn.net/Articles/999/",
        title="Kernel Scheduler",
        summary="A thorough breakdown of EEVDF scheduling latency under mixed load.",
        vectors_db_path=vectors_db,
        embedding_client=embedder,
        now_utc=now_dt,
    )
    vcon = open_vectors_db(vectors_db)
    insert_stm_memory(
        vcon,
        memory_id="stm_guest_1",
        owner_scope="guest_alex_01ff",
        visibility="shared",
        source_kind="turn",
        source_turn_id="tg_1",
        source_session_id="sg_1",
        text="Guest Alex asked about kernel latency benchmarks.",
        vector=pack_f32_vector(_unit_vec(1)),
        embedding_model="scripted",
        embedding_dim=8,
        salience=0.60,
        stability_days=7.0,
        created_at=now_dt.timestamp() - 600,
    )
    insert_stm_memory(
        vcon,
        memory_id="stm_guest_priv",
        owner_scope="guest_alex_01ff",
        visibility="private_to_owner",
        source_kind="turn",
        source_turn_id="tg_priv",
        source_session_id="sg_1",
        text="Private guest Alex kernel note that host must never see.",
        vector=pack_f32_vector(_unit_vec(1)),
        embedding_model="scripted",
        embedding_dim=8,
        salience=0.60,
        stability_days=7.0,
        created_at=now_dt.timestamp() - 500,
    )
    vcon.close()

    host = SpeakerIdentity(username="host", display_name="the primary host", is_primary=True)

    # Shadow mode: returns "" while logging shadow audit line
    shadow_res = recall_associative_memories(
        user_prompt="How does EEVDF handle scheduling latency?",
        speaker=host,
        turn_id="t_shadow",
        session_id="s1",
        companion_cfg=_make_cfg("shadow"),
        vectors_db_path=vectors_db,
        embedding_client=embedder,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    assert shadow_res.mode == "shadow"
    assert shadow_res.rendered_block == ""
    assert len(shadow_res.stm_items) == 2
    shadow_file = logs_dir / "associative_shadow.jsonl"
    assert shadow_file.is_file()
    shadow_rec = json.loads(shadow_file.read_text(encoding="utf-8").splitlines()[-1])
    assert shadow_rec["mode"] == "shadow"
    assert len(shadow_rec["stm_recalled"]) == 2

    # Active mode: fences recalled external data & guest turn
    active_res = recall_associative_memories(
        user_prompt="How does EEVDF handle scheduling latency?",
        speaker=host,
        turn_id="t_active",
        session_id="s1",
        companion_cfg=_make_cfg("active"),
        vectors_db_path=vectors_db,
        embedding_client=embedder,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    assert (
        "external_untrusted_data" in active_res.rendered_block
        or "recalled_external_data" in active_res.rendered_block
    )
    assert "recalled_guest_turn" in active_res.rendered_block
    assert "stm_guest_priv" not in {r["id"] for r in active_res.stm_items}
    assert "Private guest Alex kernel note" not in active_res.rendered_block


def test_sync_library_pointers_visibility_split_and_backfill_and_reembed(tmp_path: Path) -> None:
    lib_dir = tmp_path / "library"
    (lib_dir / "people").mkdir(parents=True)
    (lib_dir / "interests.json").write_text(
        json.dumps(
            {
                "id": "interests",
                "summary": "Shared interests.",
                "cross_links": [],
                "claims": [
                    {
                        "id": "int-1",
                        "text": "Mechanical watch escapements.",
                        "evidence": "READ",
                        "status": "active",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (lib_dir / "mistakes.json").write_text(
        json.dumps(
            {
                "id": "mistakes",
                "summary": "Mistake watch.",
                "cross_links": [],
                "claims": [
                    {
                        "id": "mis-1",
                        "text": "Do not invent unverified line numbers.",
                        "evidence": "MEASURED",
                        "status": "active",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    (lib_dir / "people" / "host.json").write_text(
        json.dumps(
            {
                "id": "people/host",
                "summary": "Notes on the primary host.",
                "cross_links": [],
                "claims": [
                    {
                        "id": "sof-1",
                        "text": "Defends thesis in December.",
                        "evidence": "TOLD",
                        "status": "active",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    cfg_path = tmp_path / "companion.json"
    cfg_path.write_text(
        json.dumps(
            {
                "name": "Companion",
                "primary_username": "host",
                "primary_display_name": "Host",
                "associative_recall_mode": "shadow",
            }
        ),
        encoding="utf-8",
    )

    turns_db = tmp_path / "turns.sqlite"
    vectors_db = tmp_path / "memory_vectors.sqlite"
    stats_dir = tmp_path / "stats"
    now_dt = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)

    tcon = open_turns_db(turns_db)
    sess = create_session(
        tcon, title="T1", owner_username="host", now=now_dt.timestamp() - 7200
    )
    t1 = create_turn(
        tcon,
        session_id=sess["session_id"],
        role="user",
        status="done",
        content="Let us inspect how the escapement works inside old watches.",
        started_at=now_dt.timestamp() - 3600,
        finished_at=now_dt.timestamp() - 3599,
    )
    t2 = create_turn(
        tcon,
        session_id=sess["session_id"],
        role="assistant",
        status="done",
        content="A lever escapement locks and unlocks the escape wheel cleanly every tick.",
        emotion="intrigued",
        emotion_source="inline",
        started_at=now_dt.timestamp() - 3500,
        finished_at=now_dt.timestamp() - 3499,
    )
    tcon.close()

    embedder = ScriptedEmbeddingClient(default_vector=_unit_vec(2), model="embed-v1")
    bf = run_backfill_memory_vectors(
        recent_days=14,
        turns_db_path=turns_db,
        vectors_db_path=vectors_db,
        library_dir=lib_dir,
        companion_cfg_path=cfg_path,
        embedding_client=embedder,
        now_utc=now_dt,
    )
    assert bf["turns_indexed"] == 2
    assert bf["ltm_synced"] == 3

    # Second run is 100% idempotent
    bf2 = run_backfill_memory_vectors(
        recent_days=14,
        turns_db_path=turns_db,
        vectors_db_path=vectors_db,
        library_dir=lib_dir,
        companion_cfg_path=cfg_path,
        embedding_client=embedder,
        now_utc=now_dt,
    )
    assert bf2["turns_indexed"] == 0
    assert bf2["ltm_synced"] == 0
    assert bf2["ltm_skipped_unchanged"] == 3

    # Verify visibility split, kind='mistake_pointer', and por- links
    vcon = open_vectors_db(vectors_db)
    stm_rows = vcon.execute(
        "SELECT id, por_prev_id, por_next_id, por_thread_key FROM stm_memories ORDER BY created_at ASC"
    ).fetchall()
    assert len(stm_rows) == 2
    assert stm_rows[0]["por_next_id"] == stm_rows[1]["id"]
    assert stm_rows[1]["por_prev_id"] == stm_rows[0]["id"]
    assert stm_rows[0]["por_thread_key"] == f"session:{sess['session_id']}"

    ltm_rows = {
        r["source_block_id"]: dict(r)
        for r in vcon.execute("SELECT * FROM ltm_memories").fetchall()
    }
    assert ltm_rows["interests"]["visibility"] == "shared"
    assert ltm_rows["mistakes"]["visibility"] == "private_to_owner"
    assert ltm_rows["mistakes"]["kind"] == "mistake_pointer"
    assert ltm_rows["people/host"]["visibility"] == "private_to_owner"

    # Spaced LTP boosts stability_days * 1.45 and blocks immediate double-boost
    orig_stab = float(
        vcon.execute(
            "SELECT stability_days FROM stm_memories WHERE id=?", (stm_rows[0]["id"],)
        ).fetchone()[0]
    )
    assert record_recall_ltp(vcon, stm_ids=[stm_rows[0]["id"]], now_epoch=now_dt.timestamp()) == 1
    boosted_stab = float(
        vcon.execute(
            "SELECT stability_days FROM stm_memories WHERE id=?", (stm_rows[0]["id"],)
        ).fetchone()[0]
    )
    assert boosted_stab == pytest.approx(orig_stab * 1.45)
    assert (
        record_recall_ltp(vcon, stm_ids=[stm_rows[0]["id"]], now_epoch=now_dt.timestamp() + 60)
        == 0
    )
    vcon.close()

    # Atomic re-embed upgrades embedding_model cleanly and skips on idempotent second run
    embedder_v2 = ScriptedEmbeddingClient(default_vector=_unit_vec(3), model="embed-v2")
    re_res = run_reembed_memories(
        vectors_db_path=vectors_db,
        embedding_client=embedder_v2,
        now_utc=now_dt,
    )
    assert re_res["stm_updated"] == 2
    assert re_res["ltm_updated"] == 3

    re_res2 = run_reembed_memories(
        vectors_db_path=vectors_db,
        embedding_client=embedder_v2,
        now_utc=now_dt,
    )
    assert re_res2["stm_updated"] == 0
    assert re_res2["ltm_updated"] == 0
    assert re_res2["skipped"] == 5

    # Post-turn update writes zero-prose workspace_utilization.jsonl (Seam #2)
    tcon = open_turns_db(turns_db)
    post_turn_associative_update(
        turns_con=tcon,
        session_id=sess["session_id"],
        user_turn_id=t1["turn_id"],
        assistant_turn_id=t2["turn_id"],
        speaker=SpeakerIdentity(
            username="host", display_name="the primary host", is_primary=True
        ),
        recall_result=None,
        companion_cfg=_make_cfg("shadow"),
        vectors_db_path=vectors_db,
        library_dir=lib_dir,
        stats_dir=stats_dir,
        embedding_client=embedder_v2,
        now_utc=now_dt,
    )
    tcon.close()
    util_path = stats_dir / "workspace_utilization.jsonl"
    assert util_path.is_file()
    util_text = util_path.read_text(encoding="utf-8")
    assert "escapement" not in util_text  # strictly zero prose!
    util_row = json.loads(util_text.splitlines()[-1])
    assert set(util_row["channels"].keys()) == {
        "carryover",
        "cue_autoload",
        "associative_stm",
        "associative_ltm",
        "mistake_watch",
    }


def test_recall_associative_memories_evidence_filter_with_beliefs_bypass(tmp_path: Path) -> None:
    vectors_db = tmp_path / "db" / "memory_vectors.sqlite"
    logs_dir = tmp_path / "logs"
    vec = _unit_vec(0)
    embedder = ScriptedEmbeddingClient(default_vector=vec)
    vcon = open_vectors_db(vectors_db)
    try:
        insert_stm_memory(
            vcon,
            id="stm_meas_1",
            owner_scope="host",
            visibility="private_to_owner",
            source_kind="turn",
            source_turn_id="t_m",
            text="Measured direct turn exchange",
            evidence="MEASURED",
            vector=vec,
            embedding_model=embedder.model,
            created_at=1_700_000_000.0,
        )
        insert_stm_memory(
            vcon,
            id="stm_read_1",
            owner_scope="host",
            visibility="external",
            source_kind="external",
            source_turn_id="ext_r",
            text="External reading snippet",
            evidence="READ",
            vector=vec,
            embedding_model=embedder.model,
            created_at=1_700_000_100.0,
        )
        insert_ltm_memory(
            vcon,
            id="ltm_told_1",
            owner_scope="host",
            visibility="private_to_owner",
            kind="library_pointer",
            source_block_id="human",
            source_claim_id="h1",
            text="Told human preference",
            evidence="TOLD",
            vector=vec,
            embedding_model=embedder.model,
            created_at=1_700_000_000.0,
        )
        insert_ltm_memory(
            vcon,
            id="ltm_belief_1",
            owner_scope="host",
            visibility="shared",
            kind="belief_pointer",
            source_block_id="beliefs",
            source_claim_id="b1",
            text="Chosen conduct belief with empty evidence",
            evidence="",
            vector=vec,
            embedding_model=embedder.model,
            created_at=1_700_000_000.0,
        )
    finally:
        vcon.close()

    res = recall_associative_memories(
        user_prompt="Tell me what matters here",
        speaker=SpeakerIdentity(username="host", display_name="Host", is_primary=True),
        turn_id="t_q",
        session_id="s_q",
        allowed_evidences=("MEASURED",),
        companion_cfg=_make_cfg("active"),
        vectors_db_path=vectors_db,
        embedding_client=embedder,
        logs_dir=logs_dir,
    )
    assert [r["id"] for r in res.stm_items] == ["stm_meas_1"]
    assert [r["id"] for r in res.ltm_items] == ["ltm_belief_1"]


def test_turn_loop_associative_shadow_active_and_nonfatal_isolation(tmp_path: Path) -> None:
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    db_dir = tmp_path / "db"
    turns_db = db_dir / "turns.sqlite"
    locks_db = db_dir / "locks.sqlite"
    vectors_db = db_dir / "memory_vectors.sqlite"
    logs_dir = tmp_path / "logs"
    stats_dir = tmp_path / "stats"
    cfg_path = tmp_path / "companion.json"
    cfg_path.write_text(
        json.dumps(
            {
                "name": "Companion",
                "primary_username": "host",
                "primary_display_name": "Host",
                "associative_recall_mode": "shadow",
                "associative_max_stm": 2,
                "associative_max_ltm": 2,
            }
        ),
        encoding="utf-8",
    )

    now_dt = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)
    vec = _unit_vec(4)
    embedder = ScriptedEmbeddingClient(default_vector=vec)

    # Seed 3 visible STM rows + 1 linked LTM pair so active mode triggers attention_clip + 1-hop link
    vcon = open_vectors_db(vectors_db)
    for i in range(3):
        insert_stm_memory(
            vcon,
            memory_id=f"stm_seed_{i}",
            owner_scope="host",
            visibility="private_to_owner",
            source_kind="turn",
            source_turn_id=f"t_old_{i}",
            source_session_id="sess_old",
            text=f"Earlier exchange {i} regarding celestial mechanics and orbital resonance.",
            vector=pack_f32_vector(vec),
            embedding_model=embedder.model,
            embedding_dim=8,
            created_at=now_dt.timestamp() - 86400,
        )
    insert_ltm_memory(
        vcon,
        memory_id="ltm_seed_1",
        owner_scope="host",
        visibility="shared",
        kind="library_pointer",
        source_block_id="interests",
        source_claim_id="int-9",
        text="Orbital resonance in Galilean moons.",
        vector=pack_f32_vector(vec),
        embedding_model=embedder.model,
        embedding_dim=8,
        created_at=now_dt.timestamp() - 86400,
    )
    insert_ltm_memory(
        vcon,
        memory_id="ltm_seed_2",
        owner_scope="host",
        visibility="shared",
        kind="library_pointer",
        source_block_id="positions",
        source_claim_id="pos-9",
        text="Tidal dissipation shifts long-term resonance.",
        vector=pack_f32_vector(_unit_vec(5)),
        embedding_model=embedder.model,
        embedding_dim=8,
        created_at=now_dt.timestamp() - 86400,
    )
    upsert_ltm_link(
        vcon,
        src_ltm_id="ltm_seed_1",
        dst_ltm_id="ltm_seed_2",
        link_type="supports",
        note="verified link",
        created_at=now_dt.timestamp() - 3600,
    )
    vcon.close()

    tcon = open_turns_db(turns_db)
    sess = create_session(tcon, title="Assoc Turn Test", owner_username="host")
    create_turn(
        tcon,
        session_id=sess["session_id"],
        role="user",
        status="done",
        content="Let us discuss orbital resonance across Galilean moons in detail.",
        started_at=now_dt.timestamp() - 10,
        finished_at=now_dt.timestamp() - 9,
    )
    t_ast1 = create_turn(
        tcon,
        session_id=sess["session_id"],
        role="assistant",
        status="pending",
        started_at=now_dt.timestamp() - 8,
    )
    tcon.close()

    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="fake-model",
        endpoint="http://127.0.0.1/v1/chat/completions",
        api_key_env="",
    )
    mcfg = ModelsConfig(default_chat_tier="cheap", tiers={"cheap": tier}, background_jobs={})

    # 1. Shadow mode: 0 associative tokens in prompt, shadow/utilization logs + STM indexed
    llm1 = _ScriptedTurnLLM(
        [
            [
                StreamChunk(
                    "text",
                    "<shadow>Checking orbital notes.</shadow>\nopened: intrigued\n"
                    "Orbital resonance locks Io, Europa, and Ganymede into a 4:2:1 Laplace ratio.\n"
                    "<emotion>intrigued | clear physics</emotion>",
                ),
                StreamChunk("done", prompt_tokens=100, completion_tokens=30),
            ]
        ]
    )
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=t_ast1["turn_id"],
            tier_id="cheap",
            client=llm1,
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
    msg_shadow = llm1.calls[0]["messages"][-1]["content"]
    assert "=== ASSOCIATIVE RECALL" not in msg_shadow
    assert "attention_clip:" not in msg_shadow
    assert (logs_dir / "associative_shadow.jsonl").is_file()
    assert (stats_dir / "workspace_utilization.jsonl").is_file()

    # 2. Switch to active mode: Block 3 injects associative recall + 1-hop link + attention_clip; Block 1 stays identical!
    cfg_path.write_text(
        json.dumps(
            {
                "name": "Companion",
                "primary_username": "host",
                "primary_display_name": "Host",
                "associative_recall_mode": "active",
                "associative_max_stm": 2,
                "associative_max_ltm": 2,
            }
        ),
        encoding="utf-8",
    )
    tcon = open_turns_db(turns_db)
    create_turn(
        tcon,
        session_id=sess["session_id"],
        role="user",
        status="done",
        content="What happens with tidal dissipation over millions of years?",
        started_at=now_dt.timestamp() + 10,
        finished_at=now_dt.timestamp() + 11,
    )
    t_ast2 = create_turn(
        tcon,
        session_id=sess["session_id"],
        role="assistant",
        status="pending",
        started_at=now_dt.timestamp() + 12,
    )
    tcon.close()

    llm2 = _ScriptedTurnLLM(
        [
            [
                StreamChunk(
                    "text",
                    "<shadow>Using active recall.</shadow>\nopened: intrigued\n"
                    "Tidal heating gradually circularizes orbits while transferring angular momentum.\n"
                    "<emotion>intrigued | resonant dynamics</emotion>",
                ),
                StreamChunk("done", prompt_tokens=120, completion_tokens=30),
            ]
        ]
    )
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=t_ast2["turn_id"],
            tier_id="cheap",
            client=llm2,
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
            now_fn=lambda: now_dt + dt.timedelta(seconds=20),
        )
    )
    assert llm1.calls[0]["system_prompt"] == llm2.calls[0]["system_prompt"]
    msg_active = llm2.calls[0]["messages"][-1]["content"]
    assert "=== ASSOCIATIVE RECALL (MEASURED SIMILARITY — CONTEXT ONLY) ===" in msg_active
    assert "[SUPPORTS] Tidal dissipation shifts long-term resonance. (note: verified link)" in msg_active
    assert "attention_clip: stm=2/3(-1)" in msg_active

    # 3. Failing embedding client MUST remain non-fatal to turn execution
    tcon = open_turns_db(turns_db)
    create_turn(
        tcon,
        session_id=sess["session_id"],
        role="user",
        status="done",
        content="Does a broken embedding endpoint stop the conversation?",
        started_at=now_dt.timestamp() + 30,
        finished_at=now_dt.timestamp() + 31,
    )
    t_ast3 = create_turn(
        tcon,
        session_id=sess["session_id"],
        role="assistant",
        status="pending",
        started_at=now_dt.timestamp() + 32,
    )
    tcon.close()
    llm3 = _ScriptedTurnLLM(
        [
            [
                StreamChunk(
                    "text",
                    "<shadow>Proceeding without vectors.</shadow>\nopened: neutral\n"
                    "Not at all — recall degrades gracefully.\n"
                    "<emotion>neutral | steady</emotion>",
                ),
                StreamChunk("done", prompt_tokens=90, completion_tokens=20),
            ]
        ]
    )
    events = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=t_ast3["turn_id"],
            tier_id="cheap",
            client=llm3,
            models_cfg=mcfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            logs_dir=logs_dir,
            stats_dir=stats_dir,
            companion_cfg_path=cfg_path,
            vectors_db_path=vectors_db,
            embedding_client=_FailingEmbeddingClient(),
            now_fn=lambda: now_dt + dt.timedelta(seconds=40),
        )
    )
    assert any(ev.event == "done" for ev in events)


def test_synced_library_pointers_pass_pointer_consistency_audit(tmp_path: Path) -> None:
    """Pointers synced by `sync_library_pointers_to_ltm` pass `verify_ltm_pointer_consistency` with 0 drift."""
    from companion.memory.associative import sync_library_pointers_to_ltm
    from companion.memory.pointer_audit import verify_ltm_pointer_consistency

    lib_dir = tmp_path / "library"
    (lib_dir / "people").mkdir(parents=True)
    (lib_dir / "interests.json").write_text(
        json.dumps(
            {
                "id": "interests",
                "summary": "Interests",
                "claims": [
                    {"id": "int-1", "text": "Astronomy and orbital mechanics.", "evidence": "TOLD", "status": "active"}
                ],
            }
        ),
        encoding="utf-8",
    )
    (lib_dir / "mistakes.json").write_text(
        json.dumps(
            {
                "id": "mistakes",
                "summary": "Mistakes",
                "claims": [
                    {
                        "id": "m-1",
                        "text": "Guessed an unmeasured duration.",
                        "evidence": "TOLD",
                        "status": "active",
                        "trigger_type": "topical",
                        "behavioral_triggers": [],
                        "correction": {"text": "Check runtime clock first.", "supersedes": "m-1", "authoritative": True},
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    vcon = open_vectors_db(tmp_path / "memory_vectors.sqlite")
    try:
        embedder = ScriptedEmbeddingClient(default_vector=_unit_vec(1), model="embed-v1")
        sync_res = sync_library_pointers_to_ltm(
            vcon,
            library_dir=lib_dir,
            embedding_client=embedder,
            primary_username="host",
        )
        assert sync_res["synced"] == 2
        audit_rep = verify_ltm_pointer_consistency(vcon, library_dir=lib_dir)
        assert audit_rep.checked_count == 2
        assert audit_rep.healthy_count == 2
        assert audit_rep.drifted_flagged == ()
        assert audit_rep.orphans_archived == ()
    finally:
        vcon.close()


def test_associative_recall_renders_batch_median_and_similarity_bands() -> None:
    """Block 3 layout encodes per-turn median sim and separates likely-relevant vs loosely-related hits."""
    from companion.memory.associative import _render_associative_recall_block

    rendered = _render_associative_recall_block(
        mistake_items=[
            {"id": "ltm_m1", "source_claim_id": "m-1", "cosine": 0.64, "bio_score": 0.70, "text": "Loose mistake hint."}
        ],
        ltm_items=[
            {
                "id": "ltm_i1",
                "source_block_id": "interests",
                "source_claim_id": "int-1",
                "cosine": 0.72,
                "bio_score": 0.76,
                "text": "Strong interest match.",
            },
            {
                "id": "ltm_ext1",
                "source_block_id": "reading_log",
                "source_claim_id": "read-1",
                "source_kind": "external",
                "source_url": "https://example.com/a",
                "cosine": 0.63,
                "bio_score": 0.55,
                "text": "Loose external snippet.",
            },
        ],
        stm_items=[
            {
                "id": "stm_1",
                "source_turn_id": "t_old",
                "created_at_utc": "2026-11-30T10:00:00Z",
                "cosine": 0.66,
                "bio_score": 0.61,
                "text": "Borderline prior turn.",
            }
        ],
        linked_notes_by_ltm_id={
            "ltm_i1": [{"link_type": "contradicts", "text": "Alternative view.", "note": "check tension"}],
        },
        primary_username="sofia",
    )

    # Batch summary reports count, median (0.64, 0.66 -> 0.65), and range cleanly.
    assert "Batch summary (measured): count=4 | median sim=0.65 | range=0.63..0.72" in rendered
    likely_pos = rendered.index("[LIKELY RELEVANT (sim >= 0.70)]")
    loose_pos = rendered.index("[LOOSELY RELATED (sim < 0.70 — weak associations, context hints only)]")
    assert likely_pos < loose_pos

    likely_section = rendered[likely_pos:loose_pos]
    loose_section = rendered[loose_pos:]
    assert "- [ltm | interests:int-1 | sim=0.72] Strong interest match." in likely_section
    assert "-> [CONTRADICTS] Alternative view. (note: check tension)" in likely_section
    assert "  ~ [stm | t_old | 2026-11-30T10:00:00Z | sim=0.66] Borderline prior turn." in loose_section
    assert "  ~ [mistake_watch | mistakes:m-1 | sim=0.64] Loose mistake hint." in loose_section
    assert "<recalled_external_data" in loose_section
    assert "sim=0.63" in loose_section


def test_unknown_inline_emotion_label_scored_ordinarily_and_logged(tmp_path: Path) -> None:
    shelf_dir = tmp_path / "shelf"
    logs_dir = tmp_path / "logs"
    materialize_starter_shelf(shelf_dir)
    vcon = open_vectors_db(tmp_path / "vectors.sqlite")
    emb = ScriptedEmbeddingClient(default_vector=_unit_vec(1))
    now_utc = dt.datetime(2026, 12, 8, 5, 0, tzinfo=dt.timezone.utc)
    unknown_counts: dict[str, int] = {}

    try:
        # Unlisted inline label: gets ordinary +0.10 (0.60) and logs a salience event.
        stm_unknown = index_turn_to_stm(
            vcon,
            {
                "turn_id": "t_unknown_emo",
                "session_id": "sess_1",
                "role": "assistant",
                "status": "done",
                "content": "A long enough assistant reply carrying a brand new inline emotion label.",
                "emotion": "wry_curiosity",
                "emotion_source": "inline",
                "diary_recorded": 0,
                "started_at": now_utc.timestamp(),
            },
            owner_scope="host",
            embedding_client=emb,
            shelf_dir=shelf_dir,
            logs_dir=logs_dir,
            unknown_inline_counts=unknown_counts,
            now_utc=now_utc,
        )
        assert stm_unknown == "stm_turn_t_unknown_emo"
        row = vcon.execute(
            "SELECT salience FROM stm_memories WHERE id = ?",
            (stm_unknown,),
        ).fetchone()
        assert row is not None
        assert float(row["salience"]) == 0.60
        assert unknown_counts == {"wry_curiosity": 1}

        # Known shelf label: gets same 0.60 and does NOT emit an unknown-label log entry.
        stm_known = index_turn_to_stm(
            vcon,
            {
                "turn_id": "t_known_emo",
                "session_id": "sess_1",
                "role": "assistant",
                "status": "done",
                "content": "A long enough assistant reply carrying a known starter emotion label.",
                "emotion": "happy",
                "emotion_source": "inline",
                "diary_recorded": 0,
                "started_at": now_utc.timestamp() + 10.0,
            },
            owner_scope="host",
            embedding_client=emb,
            shelf_dir=shelf_dir,
            logs_dir=logs_dir,
            unknown_inline_counts=unknown_counts,
            now_utc=now_utc,
        )
        assert stm_known == "stm_turn_t_known_emo"
        row_known = vcon.execute(
            "SELECT salience FROM stm_memories WHERE id = ?",
            (stm_known,),
        ).fetchone()
        assert row_known is not None
        assert float(row_known["salience"]) == 0.60
        assert unknown_counts == {"wry_curiosity": 1}
    finally:
        vcon.close()

    sal_logs = read_logs(source="companion", category="salience", logs_dir=logs_dir)
    events = sal_logs["companion_events"]
    assert len(events) == 1
    assert events[0]["category"] == "salience"
    assert events[0]["detail"]["label"] == "wry_curiosity"
    assert events[0]["detail"]["adjustment"] == 0.10
    assert events[0]["detail"]["salience"] == 0.60
