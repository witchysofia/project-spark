"""Regression tests for D4 (`sug_76187b28c298`): associative candidate-level trace."""

from __future__ import annotations

import datetime as dt
import json
import math
from pathlib import Path

from companion.auth import SpeakerIdentity
from companion.config import CompanionSettings
from types import SimpleNamespace

from companion.memory.associative import (
    SHADOW_LOG_FILENAME,
    recall_associative_memories,
)
from companion.memory.vector_store import (
    insert_ltm_memory,
    insert_stm_memory,
    open_vectors_db,
)
from companion.tools.scaffold_read import read_telemetry_summary


def _unit_vec(angle_deg: float) -> list[float]:
    rad = math.radians(angle_deg)
    return [math.cos(rad), math.sin(rad), 0.0, 0.0]


class _FixedEmbeddingClient:
    def __init__(self, vec: list[float]) -> None:
        self._vec = vec

    def embed(self, inp):
        return SimpleNamespace(
            values=tuple(self._vec),
            vector=tuple(self._vec),
            model="stub-embed",
            dim=len(self._vec),
            is_fallback=False,
            error="",
        )


def test_associative_candidate_trace_logs_selected_below_min_cosine_and_lost_bio_rank(tmp_path: Path) -> None:
    vdb_path = tmp_path / "memory_vectors.sqlite"
    logs_dir = tmp_path / "logs"
    stats_dir = tmp_path / "stats"
    now_dt = dt.datetime(2026, 12, 13, 3, 0, tzinfo=dt.timezone.utc)
    now_ep = now_dt.timestamp()

    vcon = open_vectors_db(vdb_path)
    try:
        # Query vector at 0 deg -> cos(0)=1.0, cos(20)=0.9397, cos(65)=0.4226 (< 0.55)
        insert_stm_memory(
            vcon,
            memory_id="stm_winner",
            text="Very close warm episodic turn.",
            embedding=_unit_vec(0.0),
            source_session_id="sess_1",
            source_turn_id="turn_win",
            owner_scope="sofia",
            salience=0.90,
            created_at=now_ep - 3600.0,
        )
        insert_stm_memory(
            vcon,
            memory_id="stm_rank_loser",
            text="Close warm episodic turn that loses max_stm=1 bio rank.",
            embedding=_unit_vec(20.0),
            source_session_id="sess_1",
            source_turn_id="turn_lose",
            owner_scope="sofia",
            salience=0.50,
            created_at=now_ep - 3600.0,
        )
        insert_stm_memory(
            vcon,
            memory_id="stm_below_min",
            text="Unrelated turn below min_cosine.",
            embedding=_unit_vec(65.0),
            source_session_id="sess_1",
            source_turn_id="turn_low",
            owner_scope="sofia",
            salience=0.50,
            created_at=now_ep - 3600.0,
        )
        insert_ltm_memory(
            vcon,
            memory_id="ltm_below_gate",
            kind="library_pointer",
            text="Cold cosmology claim passing min_cosine (0.64) but failing cold gate (0.78).",
            embedding=_unit_vec(50.0),  # cos(50 deg) ~= 0.6428
            source_block_id="cosmology",
            source_claim_id="cos-01",
            owner_scope="sofia",
            created_at=now_ep - 86400.0 * 40,
        )
    finally:
        vcon.close()

    primary = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)
    cfg = CompanionSettings(
        name="Test",
        portrait_scale=1.0,
        shelf_token_cap=5000,
        primary_username="sofia",
        associative_recall_mode="active",
        associative_adaptive_gating=True,
        associative_max_stm=1,
        associative_max_ltm=2,
        associative_min_cosine=0.55,
    )
    res = recall_associative_memories(
        user_prompt="test query",
        session_id="sess_1",
        turn_id="turn_cur",
        speaker=primary,
        companion_cfg=cfg,
        vectors_db_path=vdb_path,
        embedding_client=_FixedEmbeddingClient(_unit_vec(0.0)),  # type: ignore[arg-type]
        logs_dir=logs_dir,
        now_utc=now_dt,
    )

    stm_trace = {r["id"]: r for r in res.candidate_trace["stm"]}
    assert stm_trace["stm_winner"]["selected"] is True
    assert stm_trace["stm_winner"]["drop_reason"] == "selected"
    assert stm_trace["stm_winner"]["turn_id"] == "turn_win"

    assert stm_trace["stm_rank_loser"]["selected"] is False
    assert stm_trace["stm_rank_loser"]["drop_reason"] == "lost_bio_rank"

    assert stm_trace["stm_below_min"]["selected"] is False
    assert stm_trace["stm_below_min"]["drop_reason"] == "below_min_cosine"
    assert stm_trace["stm_below_min"]["cosine"] < 0.55

    ltm_trace = {r["id"]: r for r in res.candidate_trace["ltm"]}
    assert ltm_trace["ltm_below_gate"]["selected"] is False
    assert ltm_trace["ltm_below_gate"]["drop_reason"] == "below_gate_tier"
    assert ltm_trace["ltm_below_gate"]["block_id"] == "cosmology"

    # Persisted to associative_shadow.jsonl and surfaced via read_telemetry_summary(stream='associative').
    shadow_file = logs_dir / SHADOW_LOG_FILENAME
    assert shadow_file.is_file()
    logged = json.loads(shadow_file.read_text(encoding="utf-8").splitlines()[-1])
    assert "candidate_trace" in logged
    assert len(logged["candidate_trace"]["stm"]) == 3

    tel = read_telemetry_summary(
        stream="associative",
        recent_limit=5,
        logs_dir=logs_dir,
        stats_dir=stats_dir,
    )
    assert tel["ok"] is True
    rec = tel["recent"][-1]
    assert "candidate_trace" in rec
    assert {r["drop_reason"] for r in rec["candidate_trace"]["stm"]} == {
        "selected",
        "lost_bio_rank",
        "below_min_cosine",
    }
