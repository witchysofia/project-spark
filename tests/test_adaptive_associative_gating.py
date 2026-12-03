"""Tests for adaptive associative gating, per-class rendered-line token budgets, flat-arm telemetry, and expanded-rate tracking."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path
from typing import Any

from companion.auth import SpeakerIdentity
from companion.config import CompanionSettings
from companion.memory.associative import (
    compute_topic_warmth_context,
    detect_expanded_recall_items,
    recall_associative_memories,
    record_workspace_utilization,
)
from companion.memory.embeddings import ScriptedEmbeddingClient
from companion.memory.router import CueAutoLoadItem
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.vector_store import (
    insert_ltm_memory,
    insert_stm_memory,
    open_vectors_db,
    pack_f32_vector,
    upsert_ltm_link,
)


def _vec_with_cosine(cos: float, dim: int = 8) -> list[float]:
    """Return a unit vector whose cosine similarity with `[1, 0, 0, ...]` equals `cos`."""
    c = max(-1.0, min(1.0, float(cos)))
    s = math.sqrt(max(0.0, 1.0 - c * c))
    v = [0.0] * dim
    v[0] = c
    v[1] = s
    return v


def _FixedEmbedder(vec: list[float]) -> ScriptedEmbeddingClient:
    return ScriptedEmbeddingClient(default_vector=vec)


def _primary_speaker() -> SpeakerIdentity:
    return SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)


def test_adaptive_gating_warm_cooling_cold_escape_hatch_and_flat_arm_telemetry(tmp_path: Path) -> None:
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    vectors_db = tmp_path / "memory_vectors.sqlite"
    logs_dir = tmp_path / "logs"
    now_dt = dt.datetime(2026, 12, 2, 18, 0, 0, tzinfo=dt.timezone.utc)
    now_ts = now_dt.timestamp()

    qvec = _vec_with_cosine(1.0)
    embedder = _FixedEmbedder(qvec)

    vcon = open_vectors_db(vectors_db)
    # 1. Warm cued block (`project`) at cos=0.66 -> PASSES (`warm`, threshold=0.62)
    insert_ltm_memory(
        vcon,
        memory_id="ltm_warm_proj",
        owner_scope="sofia",
        visibility="shared",
        kind="library_pointer",
        source_block_id="project",
        source_claim_id="proj-1",
        text="Scaffold uses three-tier memory with SQLite stores.",
        salience=0.60,
        vector=pack_f32_vector(_vec_with_cosine(0.66)),
        embedding_model=embedder.model,
        embedding_dim=8,
        created_at=now_ts - 86400,
    )
    # 2. Durable uncued block (`interests`) at cos=0.68 -> PASSES (`durable_base`, threshold=0.62; not cold-gated!)
    insert_ltm_memory(
        vcon,
        memory_id="ltm_durable_int",
        owner_scope="sofia",
        visibility="shared",
        kind="library_pointer",
        source_block_id="interests",
        source_claim_id="int-1",
        text="Old mechanical clocks and horology notes.",
        salience=0.60,
        vector=pack_f32_vector(_vec_with_cosine(0.68)),
        embedding_model=embedder.model,
        embedding_dim=8,
        created_at=now_ts - 86400,
    )
    # 3. Unattributed sleep-consolidated LTM (`source_block_id=""`) at cos=0.67 -> PASSES (`unattributed_base`, threshold=0.62!)
    insert_ltm_memory(
        vcon,
        memory_id="ltm_unattributed_sleep",
        owner_scope="sofia",
        visibility="private_to_owner",
        kind="episodic_summary",
        source_block_id="",
        source_claim_id="",
        text="Sleep-consolidated summary of an earlier evening conversation.",
        salience=0.65,
        vector=pack_f32_vector(_vec_with_cosine(0.67)),
        embedding_model=embedder.model,
        embedding_dim=8,
        created_at=now_ts - 86400,
    )
    # 4. Bounded exclusion block (`cosmology`) uncued at cos=0.74 -> SUPPRESSED (`bounded_cold`, threshold=0.78!)
    insert_ltm_memory(
        vcon,
        memory_id="ltm_sealed_cosmo",
        owner_scope="sofia",
        visibility="private_to_owner",
        kind="library_pointer",
        source_block_id="cosmology",
        source_claim_id="cos-1",
        text="High salience cosmology note that must stay sealed when off-topic.",
        salience=0.95,
        vector=pack_f32_vector(_vec_with_cosine(0.74)),
        embedding_model=embedder.model,
        embedding_dim=8,
        created_at=now_ts - 86400,
    )
    # 5. External LTM uncued at cos=0.74 -> SUPPRESSED (`bounded_cold`, threshold=0.78!)
    insert_ltm_memory(
        vcon,
        memory_id="ltm_external_high",
        owner_scope="sofia",
        visibility="external",
        kind="external_reading",
        source_kind="external",
        source_block_id="reading_log",
        source_claim_id="read-1",
        text="External article note that must stay behind cold threshold.",
        salience=0.95,
        vector=pack_f32_vector(_vec_with_cosine(0.74)),
        embedding_model=embedder.model,
        embedding_dim=8,
        created_at=now_ts - 86400,
    )
    # 6. Older low-salience episodic STM (>30 days) at cos=0.72 -> SUPPRESSED (`cold_stm`, threshold=0.78!)
    insert_stm_memory(
        vcon,
        memory_id="stm_old_cold",
        owner_scope="sofia",
        visibility="private_to_owner",
        source_kind="turn",
        source_turn_id="t_ancient",
        source_session_id="sess_ancient",
        text="Old episodic chatter from two months ago.",
        salience=0.45,
        vector=pack_f32_vector(_vec_with_cosine(0.72)),
        embedding_model=embedder.model,
        embedding_dim=8,
        created_at=now_ts - (45 * 86400),
    )
    vcon.close()

    warmth = compute_topic_warmth_context(
        current_matched_cues=[
            CueAutoLoadItem(
                id="project",
                matched_cues=("sqlite", "scaffold"),
                score=4.0,
                loaded=False,
                summary="Scaffold details",
            )
        ],
        shelf_dir=shelf_dir,
        primary_username="sofia",
        is_primary=True,
    )
    cfg = CompanionSettings(
        name="Azoth",
        portrait_scale=1,
        shelf_token_cap=6000,
        primary_username="sofia",
        primary_display_name="Sofia",
        associative_recall_mode="shadow",
        associative_min_cosine=0.62,
        associative_cold_min_cosine=0.78,
        associative_max_stm=2,
        associative_max_ltm=4,
        associative_max_tokens=500,
        associative_adaptive_gating=True,
    )

    res = recall_associative_memories(
        user_prompt="Let us inspect the sqlite scaffold memory layout.",
        speaker=_primary_speaker(),
        turn_id="t_now",
        session_id="sess_1",
        warmth_context=warmth,
        companion_cfg=cfg,
        vectors_db_path=vectors_db,
        embedding_client=embedder,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )

    recalled_ltm_by_id = {x["id"]: x for x in res.ltm_items}
    assert "ltm_warm_proj" in recalled_ltm_by_id
    assert recalled_ltm_by_id["ltm_warm_proj"]["gate_tier"] == "warm"
    assert "ltm_durable_int" in recalled_ltm_by_id
    assert recalled_ltm_by_id["ltm_durable_int"]["gate_tier"] == "durable_base"
    assert "ltm_unattributed_sleep" in recalled_ltm_by_id
    assert recalled_ltm_by_id["ltm_unattributed_sleep"]["gate_tier"] == "unattributed_base"
    assert "ltm_sealed_cosmo" not in recalled_ltm_by_id
    assert "ltm_external_high" not in recalled_ltm_by_id
    # Old episodic STM (>30d, low salience) IS cold-gated!
    assert res.stm_items == ()

    # Verify exact matched cue words logged in gating_summary
    warm_blocks = res.gating_summary["warm_blocks"]
    assert warm_blocks["project"]["state"] == "warm"
    assert warm_blocks["project"]["matched_cues"] == ["sqlite", "scaffold"]

    # Verify counterfactual flat arm recorded what the gate suppressed (bounded LTM + cold STM)!
    suppressed_ids = {x["id"] for x in res.flat_arm_comparison["suppressed_by_gate"]}
    assert "ltm_sealed_cosmo" in suppressed_ids
    assert "stm_old_cold" in suppressed_ids
    assert res.flat_arm_comparison["flat_ltm_candidates"] == 5

    # Verify shadow JSONL file carries all new audit fields
    shadow_rows = [
        json.loads(line)
        for line in (logs_dir / "associative_shadow.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(shadow_rows) == 1
    assert shadow_rows[0]["gating_summary"]["warm_blocks"]["project"]["matched_cues"] == [
        "sqlite",
        "scaffold",
    ]
    assert "flat_arm_comparison" in shadow_rows[0]


def test_distress_emotion_boosts_relational_floor_blocks(tmp_path: Path) -> None:
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    vectors_db = tmp_path / "memory_vectors.sqlite"
    now_dt = dt.datetime(2026, 12, 2, 18, 0, 0, tzinfo=dt.timezone.utc)
    now_ts = now_dt.timestamp()
    embedder = _FixedEmbedder(_vec_with_cosine(1.0))

    vcon = open_vectors_db(vectors_db)
    # `human` and `people/sofia` at cos=0.65: MUST pass unconditionally for primary speaker at min_cosine (0.62),
    # and receive a bio-score boost (1.08x) when distress_boost_active is True!
    insert_ltm_memory(
        vcon,
        memory_id="ltm_human_rel",
        owner_scope="sofia",
        visibility="private_to_owner",
        kind="library_pointer",
        source_block_id="human",
        source_claim_id="hum-1",
        text="Sofia prefers steady presence without rushed advice when exhausted.",
        salience=0.65,
        vector=pack_f32_vector(_vec_with_cosine(0.65)),
        embedding_model=embedder.model,
        embedding_dim=8,
        created_at=now_ts - 86400,
    )
    insert_ltm_memory(
        vcon,
        memory_id="ltm_sofia_card",
        owner_scope="sofia",
        visibility="private_to_owner",
        kind="library_pointer",
        source_block_id="people/sofia",
        source_claim_id="sof-1",
        text="Sofia's own conduct note.",
        salience=0.65,
        vector=pack_f32_vector(_vec_with_cosine(0.65)),
        embedding_model=embedder.model,
        embedding_dim=8,
        created_at=now_ts - 86400,
    )
    vcon.close()

    cfg = CompanionSettings(
        name="Azoth",
        portrait_scale=1,
        shelf_token_cap=6000,
        primary_username="sofia",
        primary_display_name="Sofia",
        associative_recall_mode="active",
        associative_min_cosine=0.62,
        associative_cold_min_cosine=0.78,
        associative_max_ltm=3,
        associative_max_tokens=500,
        associative_adaptive_gating=True,
    )

    calm_warmth = compute_topic_warmth_context(
        recent_assistant_emotions=["neutral", "intrigued"],
        shelf_dir=shelf_dir,
        primary_username="sofia",
        is_primary=True,
    )
    res_calm = recall_associative_memories(
        user_prompt="Long night.",
        speaker=_primary_speaker(),
        turn_id="t_calm",
        session_id="sess_1",
        warmth_context=calm_warmth,
        companion_cfg=cfg,
        vectors_db_path=vectors_db,
        embedding_client=embedder,
        logs_dir=tmp_path / "logs",
        now_utc=now_dt,
    )
    assert len(res_calm.ltm_items) == 2
    assert all(x["gate_tier"] == "floor" for x in res_calm.ltm_items)
    calm_bio = res_calm.ltm_items[0]["bio_score"]

    distress_warmth = compute_topic_warmth_context(
        recent_assistant_emotions=["sad"],
        shelf_dir=shelf_dir,
        primary_username="sofia",
        is_primary=True,
    )
    res_distress = recall_associative_memories(
        user_prompt="Long night.",
        speaker=_primary_speaker(),
        turn_id="t_sad",
        session_id="sess_1",
        warmth_context=distress_warmth,
        companion_cfg=cfg,
        vectors_db_path=vectors_db,
        embedding_client=embedder,
        logs_dir=tmp_path / "logs",
        now_utc=now_dt,
    )
    assert len(res_distress.ltm_items) == 2
    assert all(x["gate_tier"] == "distress_floor" for x in res_distress.ltm_items)
    assert res_distress.ltm_items[0]["bio_score"] > calm_bio


def test_per_class_token_subbudgets_count_headers_and_links_and_trim_before_dropping(tmp_path: Path) -> None:
    vectors_db = tmp_path / "memory_vectors.sqlite"
    now_dt = dt.datetime(2026, 12, 2, 18, 0, 0, tzinfo=dt.timezone.utc)
    now_ts = now_dt.timestamp()
    embedder = _FixedEmbedder(_vec_with_cosine(1.0))

    long_claim = "Detailed architectural claim explaining provenance rules and continuity. " * 25
    long_link = "Linked contradiction note describing the earlier counter-argument in detail. " * 10

    vcon = open_vectors_db(vectors_db)
    # 1 concise mistake (<200 chars -> must remain whole!)
    insert_ltm_memory(
        vcon,
        memory_id="ltm_mistake_1",
        owner_scope="sofia",
        visibility="private_to_owner",
        kind="mistake_pointer",
        source_block_id="mistakes",
        source_claim_id="m-short",
        text="Check mailbox_list before claiming any letter is unopened.",
        salience=0.80,
        vector=pack_f32_vector(_vec_with_cosine(0.90)),
        embedding_model=embedder.model,
        embedding_dim=8,
        created_at=now_ts - 86400,
    )
    # 3 huge LTM claims (each >1700 chars + linked notes) that would blow past 500 tokens unclipped!
    for i in range(3):
        insert_ltm_memory(
            vcon,
            memory_id=f"ltm_big_{i}",
            owner_scope="sofia",
            visibility="shared",
            kind="library_pointer",
            source_block_id="positions",
            source_claim_id=f"pos-{i}",
            text=f"Position {i}: " + long_claim,
            salience=0.70,
            vector=pack_f32_vector(_vec_with_cosine(0.92 - i * 0.02)),
            embedding_model=embedder.model,
            embedding_dim=8,
            created_at=now_ts - 86400,
        )
    insert_ltm_memory(
        vcon,
        memory_id="ltm_linked_target",
        owner_scope="sofia",
        visibility="shared",
        kind="library_pointer",
        source_block_id="interests",
        source_claim_id="int-link",
        text=long_link,
        salience=0.50,
        vector=pack_f32_vector(_vec_with_cosine(0.10)),  # orthogonal to query, only reachable via 1-hop link
        embedding_model=embedder.model,
        embedding_dim=8,
        created_at=now_ts - 86400,
    )
    upsert_ltm_link(
        vcon,
        src_ltm_id="ltm_big_0",
        dst_ltm_id="ltm_linked_target",
        link_type="contradicts",
        note="earlier view",
        created_at=now_ts - 3600,
    )
    # 2 STM turns (must NOT be starved by LTM!)
    for i in range(2):
        insert_stm_memory(
            vcon,
            memory_id=f"stm_recent_{i}",
            owner_scope="sofia",
            visibility="private_to_owner",
            source_kind="turn",
            source_turn_id=f"turn_stm_{i}",
            source_session_id="abcdef1234567890abcdef1234567890",
            text=f"Recent STM turn {i}: discussing per-class sub-budgets and preview pointers.",
            vector=pack_f32_vector(_vec_with_cosine(0.88 - i * 0.02)),
            embedding_model=embedder.model,
            embedding_dim=8,
            created_at=now_ts - 3600,
        )
    vcon.close()

    cfg = CompanionSettings(
        name="Azoth",
        portrait_scale=1,
        shelf_token_cap=6000,
        primary_username="sofia",
        primary_display_name="Sofia",
        associative_recall_mode="active",
        associative_min_cosine=0.62,
        associative_cold_min_cosine=0.78,
        associative_max_stm=2,
        associative_max_ltm=3,
        associative_max_tokens=500,
        associative_adaptive_gating=True,
    )
    res = recall_associative_memories(
        user_prompt="Tell me about our positions and recent budgets.",
        speaker=_primary_speaker(),
        turn_id="t_budget",
        session_id="sess_curr",
        companion_cfg=cfg,
        vectors_db_path=vectors_db,
        embedding_client=embedder,
        logs_dir=tmp_path / "logs",
        now_utc=now_dt,
    )

    # Total rendered-line tokens across all classes MUST respect 500!
    assert res.class_tokens["total"] <= 500
    # Mistake stays intact, STM is NOT starved by huge LTM claims, and previews were trimmed!
    assert len(res.mistake_items) == 1
    assert "Check mailbox_list before claiming any letter is unopened." in res.rendered_block
    assert len(res.stm_items) == 2
    assert res.token_trimmed_count >= 1
    # Pointer addresses survive trimming
    assert "[ltm | positions:pos-0 | sim=0.92]" in res.rendered_block
    assert 'use load_block("positions")' in res.rendered_block


def test_expanded_items_tracks_both_load_block_and_read_session_turns_with_turn_ids(tmp_path: Path) -> None:
    vectors_db = tmp_path / "memory_vectors.sqlite"
    stats_dir = tmp_path / "stats"
    now_dt = dt.datetime(2026, 12, 2, 18, 0, 0, tzinfo=dt.timezone.utc)
    now_ts = now_dt.timestamp()
    embedder = _FixedEmbedder(_vec_with_cosine(1.0))

    full_sid = "d97272e21b814cc08d33318ad3e32bf4"
    vcon = open_vectors_db(vectors_db)
    insert_ltm_memory(
        vcon,
        memory_id="ltm_pos_1",
        owner_scope="sofia",
        visibility="shared",
        kind="library_pointer",
        source_block_id="positions",
        source_claim_id="pos-4",
        text="Cosmology belongs in the library as TOLD.",
        vector=pack_f32_vector(_vec_with_cosine(0.90)),
        embedding_model=embedder.model,
        embedding_dim=8,
        created_at=now_ts - 86400,
    )
    insert_stm_memory(
        vcon,
        memory_id="stm_t_1",
        owner_scope="sofia",
        visibility="private_to_owner",
        source_kind="turn",
        source_turn_id="turn_99aabbcc",
        source_session_id=full_sid,
        text="Earlier discussion about portrait scaling.",
        vector=pack_f32_vector(_vec_with_cosine(0.90)),
        embedding_model=embedder.model,
        embedding_dim=8,
        created_at=now_ts - 3600,
    )
    vcon.close()

    cfg = CompanionSettings(
        name="Azoth",
        portrait_scale=1,
        shelf_token_cap=6000,
        primary_username="sofia",
        primary_display_name="Sofia",
        associative_recall_mode="active",
        associative_min_cosine=0.62,
        associative_max_stm=2,
        associative_max_ltm=2,
        associative_max_tokens=500,
    )
    res = recall_associative_memories(
        user_prompt="Earlier portrait discussion and positions.",
        speaker=_primary_speaker(),
        turn_id="t_exp",
        session_id="sess_curr",
        companion_cfg=cfg,
        vectors_db_path=vectors_db,
        embedding_client=embedder,
        logs_dir=tmp_path / "logs",
        now_utc=now_dt,
    )

    expanded = detect_expanded_recall_items(
        res,
        [
            ("load_block", {"block_id": "positions"}),
            ("read_session_turns", {"session_id": full_sid[:8]}),
        ],
    )
    assert len(expanded) == 2
    by_tool = {e["tool"]: e for e in expanded}
    assert by_tool["load_block"]["block_id"] == "positions"
    assert by_tool["load_block"]["claim_id"] == "pos-4"
    assert by_tool["read_session_turns"]["session_id"] == full_sid
    assert by_tool["read_session_turns"]["turn_id"] == "turn_99aabbcc"

    wu = record_workspace_utilization(
        turn_id="t_exp",
        session_id="sess_curr",
        speaker=_primary_speaker(),
        recall_mode="active",
        recall_result=res,
        expanded_items=expanded,
        stats_dir=stats_dir,
        now_utc=now_dt,
    )
    assert wu["expanded_count"] == 2
    assert len(wu["expanded_items"]) == 2
