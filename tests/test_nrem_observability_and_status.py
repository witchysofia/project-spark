"""Offline regression tests for NREM observability, pruned-STM status, & side-by-side supersede inspection.

Covers Mochi Follow-Up SPEC §2, §3, §4, §5, §6, §7, §11:
- Morgana-style deterministically pruned/consolidated STM is NOT reported as unexplained missing/pending/stale
- NREM status distinguishes disabled_in_pulse, enabled_not_yet_run, stale, failing, and active
- Promotion-only runs report supersede/link as `unexercised_not_proven` (never falsely exercised)
- Raw NREM model intent (`model_ops`), parser acceptance/rejection (`parser_stats`), and DB writes
  (`db_writes`) are tracked as three strictly separate facts with zero private prose in redacted samples/logs
- Synthetic `SUPERSEDE` & `LINK_CONTRADICTION` fixtures write DB rows + move `ltm_superseded` & `links_upserted`
- Dropped `SUPERSEDE` / `LINK_CONTRADICTION` (missing/unmatched target or non-promote action) records explicit `drop_reason`
- Side-by-side `inspect_nrem_supersedes` preserves BOTH old and new records with provenance, timestamps, and reason
- Stage 2 REM stays off via `dream_rem.OFF` switch (`stage2_rem_switched_off=True`)
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest

from companion.auth import SpeakerIdentity
from companion.config import CompanionSettings, EmbeddingConfig, ModelTierConfig, ModelsConfig
from companion.engine.dream import (
    NREM_RAW_AUDIT_MAX_RUNS,
    _run_nrem_consolidation,
    _write_nrem_raw_audit_record,
    prune_nrem_raw_audit_text,
    resolve_nrem_raw_audit_dir,
)
from companion.guards.workload_budgets import check_workload_budget
from companion.memory.associative_search import (
    clear_query_embedding_cache,
    get_associative_memory_status,
    inspect_nrem_supersedes,
)
from companion.memory.embeddings import EmbedInput, EmbedVector
from companion.memory.vector_store import (
    insert_ltm_memory,
    insert_stm_memory,
    open_vectors_db,
    record_consolidation_run,
)


def _unit(vals: list[float]) -> list[float]:
    n = math.sqrt(sum(v * v for v in vals))
    return [v / n for v in vals] if n > 0 else vals


def _primary() -> SpeakerIdentity:
    return SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)


def _make_comp_cfg(**kwargs: Any) -> CompanionSettings:
    defaults: dict[str, Any] = {
        "name": "Azoth",
        "portrait_scale": 100,
        "shelf_token_cap": 1500,
    }
    defaults.update(kwargs)
    return CompanionSettings(**defaults)


def _make_models_cfg(model: str = "test-embed-4d", dims: int = 4) -> ModelsConfig:
    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="deepseek-flash",
        endpoint="http://127.0.0.1:9",
        api_key_env="TEST_API_KEY",
        max_tokens=1024,
        temperature=0.2,
    )
    return ModelsConfig(
        default_chat_tier="cheap",
        background_jobs={},
        tiers={"cheap": tier},
        embeddings=EmbeddingConfig(
            enabled=True,
            provider="gemini",
            model=model,
            dimensions=dims,
            api_key_env="GEMINI_API_KEY",
        ),
    )


def _make_turns_db(path: Path, rows: list[tuple[str, str, str, str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.execute(
        "CREATE TABLE IF NOT EXISTS sessions (session_id TEXT PRIMARY KEY, owner_username TEXT, created_at REAL)"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS turns ("
        "turn_id TEXT PRIMARY KEY, session_id TEXT, speaker TEXT, role TEXT, "
        "content TEXT, shadow_note TEXT DEFAULT '', status TEXT, started_at REAL, ended_at REAL)"
    )
    for tid, sid, spk, content, started_at in rows:
        con.execute(
            "INSERT OR IGNORE INTO sessions(session_id, owner_username, created_at) VALUES (?, ?, ?)",
            (sid, spk, started_at),
        )
        con.execute(
            "INSERT INTO turns(turn_id, session_id, speaker, role, content, status, started_at, ended_at) "
            "VALUES (?, ?, ?, 'user', ?, 'done', ?, ?)",
            (tid, sid, spk, content, started_at, started_at + 1.0),
        )
    con.commit()
    con.close()


@dataclass
class _FakeNremResponse:
    content: str
    chip_id: str = "cheap"
    model: str = "deepseek-flash"
    endpoint: str = "http://127.0.0.1:9"
    prompt_tokens: int = 100
    completion_tokens: int = 40
    thinking_tokens: int = 0
    cache_read_tokens: int = 0


class _ScriptedNremLLM:
    def __init__(self, payloads: list[str]) -> None:
        self._payloads = list(payloads)

    def complete(self, tier: Any, **kwargs: Any) -> _FakeNremResponse:
        return _FakeNremResponse(content=self._payloads.pop(0))


class _FixedEmbedClient:
    def __init__(self, vec: list[float], model: str = "test-embed-4d") -> None:
        self._vec = _unit(vec)
        self.cfg = EmbeddingConfig(enabled=True, provider="gemini", model=model, dimensions=len(vec))

    def embed(self, inp: EmbedInput | str, *, task_type: str = "RETRIEVAL_DOCUMENT") -> EmbedVector:
        return EmbedVector(
            values=tuple(self._vec),
            dimensions=len(self._vec),
            model=self.cfg.model,
            provider="gemini",
            is_fallback=False,
        )


# ---------------------------------------------------------------------------
# 1. Morgana-style pruned/consolidated STM status semantics
# ---------------------------------------------------------------------------


def test_pruned_consolidated_stm_not_reported_as_missing_or_pending(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_query_embedding_cache()
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-key")
    now = dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone.utc)
    old_ts = (now - dt.timedelta(days=18)).timestamp()  # Nov 30-Dec 2 window (>14d ago)
    recent_ts = (now - dt.timedelta(hours=4)).timestamp()

    tdb = tmp_path / "turns.sqlite"
    _make_turns_db(
        tdb,
        [
            ("t_pruned_1", "s_old", "sofia", "PRIVATE_OLD_TURN_SENTINEL_ONE substantive early conversation.", old_ts),
            ("t_pruned_2", "s_old", "sofia", "PRIVATE_OLD_TURN_SENTINEL_TWO substantive early conversation.", old_ts + 60),
            ("t_recent_1", "s_new", "sofia", "Recent substantive conversation inside the 14-day STM window.", recent_ts),
        ],
    )

    vdb = tmp_path / "memory_vectors.sqlite"
    con = open_vectors_db(vdb)
    # Only recent turn remains in stm_memories; older 2 turns were deterministically pruned after NREM!
    insert_stm_memory(
        con,
        owner_scope="sofia",
        text="Recent substantive conversation inside the 14-day STM window.",
        vector=_unit([1.0, 0.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        turn_id="t_recent_1",
        session_id="s_new",
        visibility="private",
        created_at=recent_ts,
    )
    record_consolidation_run(
        con,
        stage="nrem",
        scopes=["sofia"],
        clusters_evaluated=10,
        promoted_count=74,
        superseded_count=0,
        links_upserted=0,
        stm_pruned=1356,
        meta={"stm_pruned": 1356},
        now_utc=now - dt.timedelta(hours=5),
    )
    con.close()

    pulse_on = tmp_path / "pulse.json"
    pulse_on.write_text(json.dumps({"modules": {"dream": {"enabled": True}}}), encoding="utf-8")

    st = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg=_make_comp_cfg(associative_recall_mode="active"),
        pulse_cfg_path=pulse_on,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb,
        turns_db_path=tdb,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
        now_utc=now,
    )

    # Pruned history MUST NOT appear as unexplained missing/pending/stale memory!
    assert st["state"] == "ok"
    assert st["reason"] == "ok"
    assert st["index"]["state"] == "ok"
    assert st["index"]["pending_turns_count"] == 0
    assert st["index"]["pruned_or_consolidated_turns_count"] == 2
    assert st["index"]["stm_pruned_total"] == 1356
    assert st["index"]["stm_coverage_note"] == "older_stm_pruned_after_consolidation"

    # Promotion-only evidence MUST NOT mark supersede/link as exercised!
    nrem = st["nrem_consolidation"]
    assert nrem["state"] == "active"
    assert nrem["exercised_paths"]["promotion"] is True
    assert nrem["exercised_paths"]["supersede"] is False
    assert nrem["exercised_paths"]["link"] is False
    assert nrem["exercised_paths"]["supersede_and_link_status"] == "unexercised_not_proven"

    # Zero private content leaked into status!
    serialized = json.dumps(st)
    assert "PRIVATE_OLD_TURN_SENTINEL" not in serialized


# ---------------------------------------------------------------------------
# 2. NREM status distinguishes disabled, not-yet-run, stale, failing, active + Stage 2 switch
# ---------------------------------------------------------------------------


def test_nrem_status_distinguishes_disabled_stale_failing_and_stage2_off(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_query_embedding_cache()
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-key")
    now = dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone.utc)
    cfg = _make_comp_cfg(associative_recall_mode="active")

    # Switches dir with dream_rem.OFF (Azoth's Stage 1 on / Stage 2 off posture!)
    switches = tmp_path / "switches"
    switches.mkdir(parents=True, exist_ok=True)
    (switches / "dream_rem.OFF").write_text("Azoth holds Stage 2 REM off\n", encoding="utf-8")
    assert check_workload_budget("dream_rem", stats_dir=tmp_path / "stats", switches_dir=switches, now_utc=now).switched_off is True

    # Disabled pulse -> expected 0 runs, NOT a stoppage.
    vdb_zero = tmp_path / "zero.sqlite"
    open_vectors_db(vdb_zero).close()
    pulse_off = tmp_path / "pulse_off.json"
    pulse_off.write_text(json.dumps({"modules": {"dream": {"enabled": False}}}), encoding="utf-8")
    st_dis = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg=cfg,
        pulse_cfg_path=pulse_off,
        switches_dir=switches,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb_zero,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
        now_utc=now,
    )
    assert st_dis["nrem_consolidation"]["state"] == "disabled_in_pulse"
    assert st_dis["nrem_consolidation"]["reason"] == "expected_disabled_in_pulse_config"
    assert st_dis["nrem_consolidation"]["stage2_rem_switched_off"] is True

    # Enabled + stale (last completed run 5 days ago > 72h).
    vdb_stale = tmp_path / "stale.sqlite"
    con = open_vectors_db(vdb_stale)
    record_consolidation_run(
        con, stage="nrem", status="completed", scopes=["sofia"], promoted_count=2, now_utc=now - dt.timedelta(days=5)
    )
    con.close()
    pulse_on = tmp_path / "pulse_on.json"
    pulse_on.write_text(json.dumps({"modules": {"dream": {"enabled": True}}}), encoding="utf-8")
    st_stale = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg=cfg,
        pulse_cfg_path=pulse_on,
        switches_dir=switches,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb_stale,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
        now_utc=now,
    )
    assert st_stale["nrem_consolidation"]["state"] == "stale"
    assert st_stale["nrem_consolidation"]["reason"] == "enabled_runs_stale"

    # Enabled + failing (latest run failed).
    vdb_fail = tmp_path / "fail.sqlite"
    con = open_vectors_db(vdb_fail)
    record_consolidation_run(
        con, stage="nrem", status="failed", scopes=["sofia"], promoted_count=0, now_utc=now - dt.timedelta(hours=1)
    )
    con.close()
    st_fail = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg=cfg,
        pulse_cfg_path=pulse_on,
        switches_dir=switches,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb_fail,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
        now_utc=now,
    )
    assert st_fail["nrem_consolidation"]["state"] == "failing"
    assert st_fail["nrem_consolidation"]["reason"] == "recent_run_failed"


# ---------------------------------------------------------------------------
# 3. NREM observability (model intent vs parser vs DB write) + synthetic SUPERSEDE & LINK + side-by-side inspection
# ---------------------------------------------------------------------------


def test_nrem_synthetic_supersede_and_link_observability_and_side_by_side_view(tmp_path: Path) -> None:
    now = dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone.utc)
    vdb = tmp_path / "vectors.sqlite"
    con = open_vectors_db(vdb)

    # Seed two existing LTM neighbors (distinct orthogonal vectors so each STM cluster matches its own target!).
    ltm_old = insert_ltm_memory(
        con,
        ltm_id="ltm_old_fact",
        owner_scope="sofia",
        visibility="primary",
        kind="semantic",
        text="OLD_FACT_TEXT: Workshop meets on Tuesdays.",
        vector=_unit([1.0, 0.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        created_at=(now - dt.timedelta(days=5)).timestamp(),
    )
    ltm_tension = insert_ltm_memory(
        con,
        ltm_id="ltm_tension_fact",
        owner_scope="sofia",
        visibility="primary",
        kind="semantic",
        text="TENSION_FACT_TEXT: Prefers silence over small talk.",
        vector=_unit([0.0, 1.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        created_at=(now - dt.timedelta(days=4)).timestamp(),
    )

    # Seed 3 temporally separated STM clusters (2h apart > 600s POR delta so they stay 3 distinct clusters!).
    insert_stm_memory(
        con,
        stm_id="stm_c1",
        owner_scope="sofia",
        visibility="primary",
        text="SUPER_PRIVATE_STM_EXCERPT_ONE workshop moved to Thursdays now.",
        vector=_unit([1.0, 0.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        salience=0.8,
        created_at=(now - dt.timedelta(hours=6)).timestamp(),
    )
    insert_stm_memory(
        con,
        stm_id="stm_c2",
        owner_scope="sofia",
        visibility="primary",
        text="SUPER_PRIVATE_STM_EXCERPT_TWO actually enjoyed quiet porch banter today.",
        vector=_unit([0.0, 1.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        salience=0.8,
        created_at=(now - dt.timedelta(hours=4)).timestamp(),
    )
    insert_stm_memory(
        con,
        stm_id="stm_c3",
        owner_scope="sofia",
        visibility="primary",
        text="SUPER_PRIVATE_STM_EXCERPT_THREE attempted supersede pointing at nonexistent id.",
        vector=_unit([0.0, 0.0, 1.0, 0.0]),
        embedding_model="test-embed-4d",
        salience=0.8,
        created_at=(now - dt.timedelta(hours=2)).timestamp(),
    )

    llm = _ScriptedNremLLM(
        [
            # Cluster 1: PROMOTE_SEMANTIC + SUPERSEDE targeting ltm_old_fact
            json.dumps(
                {
                    "action": "PROMOTE_SEMANTIC",
                    "relation_to_existing": "SUPERSEDE",
                    "target_ltm_id": ltm_old["id"],
                    "summary_text": "NEW_FACT_TEXT: Workshop now meets on Thursdays.",
                    "confidence": 0.9,
                    "reason": "Direct schedule update from Sofia.",
                }
            ),
            # Cluster 2: PROMOTE_EPISODIC + LINK_CONTRADICTION targeting ltm_tension_fact
            json.dumps(
                {
                    "action": "PROMOTE_EPISODIC",
                    "relation_to_existing": "LINK_CONTRADICTION",
                    "target_ltm_id": ltm_tension["id"],
                    "summary_text": "Enjoyed light porch banter despite usual preference for silence.",
                    "confidence": 0.85,
                    "reason": "Keep both dated observations active.",
                }
            ),
            # Cluster 3: Model emits SUPERSEDE with UNMATCHED target_ltm_id -> MUST record explicit drop_reason!
            json.dumps(
                {
                    "action": "PROMOTE_SEMANTIC",
                    "relation_to_existing": "SUPERSEDE",
                    "target_ltm_id": "ltm_does_not_exist_999",
                    "summary_text": "Promoted note whose supersede target was invalid.",
                    "confidence": 0.7,
                    "reason": "Bad target id test.",
                }
            ),
        ]
    )
    tier = _make_models_cfg().tiers["cheap"]
    res = _run_nrem_consolidation(
        vectors_con=con,
        llm=llm,  # type: ignore[arg-type]
        tier=tier,
        shelf_text="Test shelf.",
        clock_block="",
        primary_username="sofia",
        embedding_client=_FixedEmbedClient([1.0, 0.0, 0.0, 0.0]),  # type: ignore[arg-type]
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
        logs_dir=tmp_path / "logs",
        now_utc=now,
    )

    # 1. Verify separate model_ops vs parser_stats vs db_writes (Morgana's 3-way invariant!).
    obs = res.observability
    assert obs is not None
    assert obs["model_ops"]["actions"]["PROMOTE_SEMANTIC"] == 2
    assert obs["model_ops"]["actions"]["PROMOTE_EPISODIC"] == 1
    assert obs["model_ops"]["relations"]["SUPERSEDE"] == 2
    assert obs["model_ops"]["relations"]["LINK_CONTRADICTION"] == 1

    assert obs["parser_stats"]["json_parsed"] == 3
    assert obs["parser_stats"]["target_id_valid"] == 2
    assert obs["parser_stats"]["target_id_missing_or_unmatched"] == 1
    assert obs["parser_stats"]["relation_dropped_no_target"] == 1

    assert obs["db_writes"]["ltm_created"] == 3
    assert obs["db_writes"]["ltm_superseded"] == 1
    assert obs["db_writes"]["supersede_links_upserted"] == 1
    assert obs["db_writes"]["contradiction_links_upserted"] == 1
    assert obs["db_writes"]["links_upserted_total"] == 2

    # 2. Dropped SUPERSEDE has explicit drop_reason and NEVER leaks private prose!
    samples = obs["redacted_samples"]
    assert len(samples) == 3
    assert samples[0]["db_write_effect"] == "promoted_semantic+superseded+link_supersedes"
    assert samples[1]["db_write_effect"] == "promoted_episodic+link_contradicts"
    assert samples[2]["drop_reason"] == "target_ltm_id_unmatched"
    obs_json = json.dumps(obs)
    assert "SUPER_PRIVATE_STM_EXCERPT" not in obs_json
    assert "NEW_FACT_TEXT" not in obs_json
    assert "OLD_FACT_TEXT" not in obs_json

    # 3. consolidation_runs DB row records ltm_superseded=1 AND links_upserted=2 (supersedes + contradicts!).
    run_row = con.execute(
        "SELECT run_id, ltm_created, ltm_superseded, links_upserted, detail_json FROM consolidation_runs WHERE stage='nrem'"
    ).fetchone()
    run_id = str(run_row["run_id"])
    assert int(run_row["ltm_created"]) == 3
    assert int(run_row["ltm_superseded"]) == 1
    assert int(run_row["links_upserted"]) == 2
    assert "observability" in json.loads(run_row["detail_json"])

    # 3b. Verify bounded operator-local raw NREM audit file written & NEVER leaked into general logs!
    audit_dir = resolve_nrem_raw_audit_dir(tmp_path / "logs")
    audit_file = audit_dir / f"{run_id}.json"
    assert audit_file.is_file()
    audit_doc = json.loads(audit_file.read_text(encoding="utf-8"))
    assert audit_doc["run_id"] == run_id
    assert audit_doc["retention_policy"]["operator_only"] is True
    assert audit_doc["retention_policy"]["max_runs"] == NREM_RAW_AUDIT_MAX_RUNS
    assert audit_doc["retention_policy"]["raw_text_pruned"] is False
    assert len(audit_doc["clusters"]) == 3
    assert "NEW_FACT_TEXT" in audit_doc["clusters"][0]["raw_response"]
    assert audit_doc["clusters"][2]["drop_reason"] == "target_ltm_id_unmatched"

    # General companion.jsonl MUST NOT contain private memory prose from raw NREM outputs!
    clog_path = tmp_path / "logs" / "companion.jsonl"
    if clog_path.is_file():
        clog_text = clog_path.read_text(encoding="utf-8")
        assert "NEW_FACT_TEXT" not in clog_text
        assert "OLD_FACT_TEXT" not in clog_text
        assert "SUPER_PRIVATE_STM_EXCERPT" not in clog_text

    # Post-inspection scrubbing removes raw_response while preserving hash, verdict, drop_reason, & counts!
    scrub = prune_nrem_raw_audit_text(logs_dir=tmp_path / "logs", run_id=run_id, now_utc=now)
    assert scrub["files_pruned"] == 1
    assert scrub["clusters_scrubbed"] == 3
    scrubbed_doc = json.loads(audit_file.read_text(encoding="utf-8"))
    assert scrubbed_doc["retention_policy"]["raw_text_pruned"] is True
    assert all("raw_response" not in cl for cl in scrubbed_doc["clusters"])
    assert scrubbed_doc["clusters"][0]["response_sha256_prefix"] == samples[0]["response_sha256_prefix"]
    assert scrubbed_doc["clusters"][2]["drop_reason"] == "target_ltm_id_unmatched"
    assert scrubbed_doc["db_writes"]["ltm_superseded"] == 1

    # Retention cap automatically prunes files beyond max_runs=3!
    for i in range(5):
        _write_nrem_raw_audit_record(
            run_id=f"run_cap_{i:02d}",
            chip_id="cheap",
            model="deepseek-flash",
            model_ops={},
            parser_stats={},
            db_writes={},
            clusters=[{"cluster_index": 1, "raw_response": "{}"}],
            logs_dir=tmp_path / "logs",
            now_utc=now + dt.timedelta(minutes=i + 1),
        )
    remaining = sorted(p.name for p in audit_dir.glob("*.json"))
    assert len(remaining) == NREM_RAW_AUDIT_MAX_RUNS
    assert remaining == ["run_cap_02.json", "run_cap_03.json", "run_cap_04.json"]

    # 4. Both tension rows remain active with `contradicts` edge; old superseded row preserved intact!
    tension_row = con.execute("SELECT status FROM ltm_memories WHERE id = ?", (ltm_tension["id"],)).fetchone()
    assert tension_row["status"] == "active"
    con.close()

    # 5. Side-by-side supersede inspection preserves old + new with timestamps, provenance, reason, & link!
    view = inspect_nrem_supersedes(speaker=_primary(), vectors_db_path=vdb)
    assert view["ok"] is True
    assert view["read_only"] is True
    assert view["count"] == 1
    pair = view["supersedes"][0]
    assert pair["old_record"]["ltm_id"] == "ltm_old_fact"
    assert pair["old_record"]["status"] == "superseded"
    assert "OLD_FACT_TEXT" in pair["old_record"]["text"]
    assert "NEW_FACT_TEXT" in pair["new_record"]["text"]
    assert pair["reason"] == "Direct schedule update from Sofia."
    assert pair["link"]["link_type"] == "supersedes"
    assert pair["write_state"] == "superseded_linked_side_by_side"
