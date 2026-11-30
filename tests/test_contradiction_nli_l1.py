"""Isolated tests for Phase 08b Core L1 Write-Time Contradiction NLI Judge."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from companion.config import ModelsConfig, ModelTierConfig
from companion.engine.reflection import run_self_reflection
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.guards.workload_budgets import WORKLOAD_BUDGETS, record_workload_usage
from companion.llm.client import CompletionResult
from companion.memory.contradiction_nli import (
    L1_WORKLOAD_ID,
    evaluate_write_contradictions,
    run_post_write_l1_check,
)
from companion.memory.embeddings import ScriptedEmbeddingClient
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.vector_store import (
    insert_ltm_memory,
    open_vectors_db,
    pack_f32_vector,
)


def _unit_vec(axis: int, dim: int = 8) -> list[float]:
    v = [0.0] * dim
    v[axis % dim] = 1.0
    return v


def _test_models_cfg() -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="fake-cheap",
        endpoint="http://localhost:9/v1",
        api_key_env="",
    )
    return ModelsConfig(
        default_chat_tier="cheap",
        background_jobs={L1_WORKLOAD_ID: "cheap", "self_reflection": "cheap"},
        tiers={"cheap": cheap},
    )


class _ScriptedJudgeClient:
    def __init__(self, responses: list[str], *, raise_exc: Exception | None = None) -> None:
        self.responses = list(responses)
        self.raise_exc = raise_exc
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: Any = None,
    ) -> CompletionResult:
        self.calls.append({"tier": tier.chip_id, "system_prompt": system_prompt, "messages": messages})
        if self.raise_exc is not None:
            raise self.raise_exc
        content = self.responses.pop(0) if self.responses else '{"verdict":"UNRELATED","reason":"default"}'
        return CompletionResult(
            content=content,
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=120,
            completion_tokens=30,
            finish_reason="stop",
        )


def _seed_ltm(
    vcon: Any,
    *,
    ltm_id: str,
    owner_scope: str,
    block_id: str,
    text: str,
    vec: list[float],
    visibility: str = "shared",
    stability_days: float = 30.0,
) -> None:
    insert_ltm_memory(
        vcon,
        memory_id=ltm_id,
        owner_scope=owner_scope,
        visibility=visibility,
        kind="belief_pointer" if block_id == "beliefs" else "library_pointer",
        source_kind="library",
        source_block_id=block_id,
        source_claim_id=ltm_id,
        text=text,
        vector=pack_f32_vector(vec),
        embedding_model="scripted",
        embedding_dim=len(vec),
        salience=0.70,
        stability_days=stability_days,
        created_at=1795000000.0,
        evidence="" if block_id == "beliefs" else "TOLD",
    )


def test_l1_verdicts_agrees_refines_contradicts_and_unrelated(tmp_path: Path) -> None:
    vcon = open_vectors_db(tmp_path / "memory_vectors.sqlite")
    stats_dir = tmp_path / "stats"
    switches_dir = tmp_path / "switches"
    logs_dir = tmp_path / "logs"
    now_dt = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)
    cfg = _test_models_cfg()

    _seed_ltm(vcon, ltm_id="ltm_pos_old", owner_scope="host", block_id="positions", text="Plain SQLite beats ORM complexity.", vec=_unit_vec(0))
    _seed_ltm(vcon, ltm_id="ltm_pos_new", owner_scope="host", block_id="positions", text="Plain SQLite with WAL stays simplest.", vec=_unit_vec(0))

    # 1. AGREES -> stability_days *= 1.25, labile = 0
    judge = _ScriptedJudgeClient(['{"verdict": "AGREES", "reason": "Reinforces plain SQLite preference."}'])
    res = evaluate_write_contradictions(
        vcon,
        owner_scope="host",
        new_ltm_id="ltm_pos_new",
        new_text="Plain SQLite with WAL stays simplest.",
        new_vector=_unit_vec(0),
        block_id="positions",
        client=judge,
        models_cfg=cfg,
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    assert res["ran"] is True
    assert res["verdicts"][0]["verdict"] == "AGREES"
    row = vcon.execute("SELECT stability_days, labile, status FROM ltm_memories WHERE id='ltm_pos_old'").fetchone()
    assert float(row["stability_days"]) == pytest.approx(37.5)
    assert int(row["labile"]) == 0
    assert row["status"] == "active"

    # 2. REFINES -> labile = 1, labile_reason = 'refines'
    judge2 = _ScriptedJudgeClient(['{"verdict": "REFINES", "reason": "Adds WAL specificity."}'])
    res2 = evaluate_write_contradictions(
        vcon,
        owner_scope="host",
        new_ltm_id="ltm_pos_new",
        new_text="Plain SQLite works best specifically with WAL mode.",
        new_vector=_unit_vec(0),
        block_id="positions",
        client=judge2,
        models_cfg=cfg,
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    assert res2["verdicts"][0]["verdict"] == "REFINES"
    row2 = vcon.execute("SELECT labile, labile_reason, status FROM ltm_memories WHERE id='ltm_pos_old'").fetchone()
    assert int(row2["labile"]) == 1
    assert row2["labile_reason"] == "refines"
    assert row2["status"] == "active"

    # 3. CONTRADICTS -> inserts ltm_links(link_type='contradicts', created_by='write_nli_judge') keeping BOTH active!
    judge3 = _ScriptedJudgeClient(['{"verdict": "CONTRADICTS", "reason": "Now favors ORM over raw SQLite."}'])
    res3 = evaluate_write_contradictions(
        vcon,
        owner_scope="host",
        new_ltm_id="ltm_pos_new",
        new_text="ORMs are actually preferable to raw SQLite.",
        new_vector=_unit_vec(0),
        block_id="positions",
        client=judge3,
        models_cfg=cfg,
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    assert res3["verdicts"][0]["verdict"] == "CONTRADICTS"
    link = vcon.execute(
        "SELECT link_type, created_by, note FROM ltm_links WHERE src_id='ltm_pos_new' AND dst_id='ltm_pos_old'"
    ).fetchone()
    assert link is not None
    assert link["link_type"] == "contradicts"
    assert link["created_by"] == "write_nli_judge"
    assert "ORM" in link["note"]
    statuses = [
        r["status"]
        for r in vcon.execute("SELECT status FROM ltm_memories WHERE id IN ('ltm_pos_old', 'ltm_pos_new')").fetchall()
    ]
    assert statuses == ["active", "active"]

    # 4. UNRELATED -> non-destructive no-op (no new links, labile unchanged)
    judge_unrel = _ScriptedJudgeClient(['{"verdict": "UNRELATED", "reason": "Independent topic."}'])
    res_unrel = evaluate_write_contradictions(
        vcon,
        owner_scope="host",
        new_ltm_id="ltm_pos_new",
        new_text="Different assertion altogether.",
        new_vector=_unit_vec(0),
        block_id="positions",
        client=judge_unrel,
        models_cfg=cfg,
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    assert res_unrel["ran"] is True
    assert res_unrel["verdicts"][0]["verdict"] == "UNRELATED"
    assert vcon.execute("SELECT COUNT(*) FROM ltm_links").fetchone()[0] == 1

    # 5. Malformed JSON / exception -> non-fatal no-op
    bad_judge = _ScriptedJudgeClient(["not valid json at all"])
    res_bad = evaluate_write_contradictions(
        vcon,
        owner_scope="host",
        new_ltm_id="ltm_pos_new",
        new_text="Anything",
        new_vector=_unit_vec(0),
        block_id="positions",
        client=bad_judge,
        models_cfg=cfg,
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    assert res_bad["ran"] is True
    assert res_bad["evaluated"] == 0
    vcon.close()


def test_l1_cosine_gate_scope_fence_off_switch_budget_and_beliefs_rule(tmp_path: Path) -> None:
    vcon = open_vectors_db(tmp_path / "memory_vectors.sqlite")
    stats_dir = tmp_path / "stats"
    switches_dir = tmp_path / "switches"
    logs_dir = tmp_path / "logs"
    lib_dir = tmp_path / "library"
    lib_dir.mkdir()
    now_dt = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)
    beliefs_path = lib_dir / "beliefs.json"
    beliefs_raw = json.dumps(
        {
            "id": "beliefs",
            "summary": "Chosen beliefs.",
            "entry_schema": "belief",
            "cross_links": [],
            "claims": [
                {
                    "id": "bel-1",
                    "text": "Candor matters more than comfort.",
                    "chosen_on": "2026-11-01",
                    "commits_to": "Say uncomfortable truths plainly.",
                    "abandonment_condition": "If candor becomes cruelty.",
                    "status": "active",
                }
            ],
        },
        indent=2,
    )
    beliefs_path.write_text(beliefs_raw, encoding="utf-8")

    # Orthogonal vector (< 0.75) -> 0 LLM calls
    _seed_ltm(vcon, ltm_id="ltm_orth", owner_scope="host", block_id="positions", text="Orthogonal", vec=_unit_vec(1))
    judge = _ScriptedJudgeClient([])
    res_zero = evaluate_write_contradictions(
        vcon,
        owner_scope="host",
        new_ltm_id="ltm_new",
        new_text="New claim",
        new_vector=_unit_vec(0),
        block_id="positions",
        client=judge,
        models_cfg=_test_models_cfg(),
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    assert res_zero["ran"] is False
    assert res_zero["reason"] == "no_candidates"
    assert judge.calls == []

    # SQL scope fence: the primary host's row NEVER compared on guest scope
    _seed_ltm(vcon, ltm_id="ltm_host_priv", owner_scope="host", block_id="people/host", text="Private host note", vec=_unit_vec(2), visibility="private_to_owner")
    res_guest = evaluate_write_contradictions(
        vcon,
        owner_scope="guest_alex_1234",
        new_ltm_id="ltm_guest_new",
        new_text="Guest note",
        new_vector=_unit_vec(2),
        block_id="people/guest_alex_1234",
        client=judge,
        models_cfg=_test_models_cfg(),
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    assert res_guest["reason"] == "no_candidates"
    assert judge.calls == []

    # HARD RULE: beliefs.json is NEVER mutated and prompt explicitly forbids evidential evaluation
    _seed_ltm(vcon, ltm_id="ltm_beliefs_bel-1", owner_scope="host", block_id="beliefs", text="Candor matters more than comfort.", vec=_unit_vec(3))
    belief_judge = _ScriptedJudgeClient(['{"verdict": "AGREES", "reason": "Aligned commitment."}'])
    res_bel = evaluate_write_contradictions(
        vcon,
        owner_scope="host",
        new_ltm_id="ltm_beliefs_bel-2",
        new_text="Honesty outweighs smoothing friction.",
        new_vector=_unit_vec(3),
        block_id="beliefs",
        client=belief_judge,
        models_cfg=_test_models_cfg(),
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    assert res_bel["ran"] is True
    assert "NEVER evaluate, penalize, or ask for evidential proof" in belief_judge.calls[0]["system_prompt"]
    assert beliefs_path.read_text(encoding="utf-8") == beliefs_raw

    # Exhausted budget halts L1 cleanly with 0 LLM calls
    cap = WORKLOAD_BUDGETS[L1_WORKLOAD_ID].daily_input_cap
    record_workload_usage(
        L1_WORKLOAD_ID,
        input_tokens=cap,
        output_tokens=0,
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    budget_judge = _ScriptedJudgeClient([])
    res_budget = evaluate_write_contradictions(
        vcon,
        owner_scope="host",
        new_ltm_id="ltm_beliefs_bel-2b",
        new_text="Honesty outweighs smoothing friction.",
        new_vector=_unit_vec(3),
        block_id="beliefs",
        client=budget_judge,
        models_cfg=_test_models_cfg(),
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    assert res_budget["ran"] is False
    assert res_budget["reason"] == "budget_exhausted"
    assert budget_judge.calls == []

    # `.OFF` switch halts L1 cleanly with 0 LLM calls
    switches_dir.mkdir(parents=True, exist_ok=True)
    (switches_dir / f"{L1_WORKLOAD_ID}.OFF").write_text("paused\n", encoding="utf-8")
    off_judge = _ScriptedJudgeClient([])
    res_off = evaluate_write_contradictions(
        vcon,
        owner_scope="host",
        new_ltm_id="ltm_beliefs_bel-3",
        new_text="Honesty outweighs smoothing friction.",
        new_vector=_unit_vec(3),
        block_id="beliefs",
        client=off_judge,
        models_cfg=_test_models_cfg(),
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        logs_dir=logs_dir,
        now_utc=now_dt,
    )
    assert res_off["ran"] is False
    assert res_off["reason"] == "switched_off"
    assert off_judge.calls == []
    vcon.close()


def test_run_post_write_l1_check_wrapper(tmp_path: Path) -> None:
    vectors_db = tmp_path / "memory_vectors.sqlite"
    vcon = open_vectors_db(vectors_db)
    _seed_ltm(vcon, ltm_id="ltm_mistakes_m1", owner_scope="host", block_id="mistakes", text="Do not guess line numbers.", vec=_unit_vec(4), visibility="private_to_owner")
    vcon.close()

    judge = _ScriptedJudgeClient(['{"verdict": "AGREES", "reason": "Same anti-guessing discipline."}'])
    embedder = ScriptedEmbeddingClient(default_vector=_unit_vec(4))
    res = run_post_write_l1_check(
        block_id="mistakes",
        claim_id="m2",
        claim_text="Never cite file line numbers without reading the file first.",
        owner_scope="host",
        vectors_db_path=vectors_db,
        embedding_client=embedder,
        llm_client=judge,
        models_cfg=_test_models_cfg(),
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
        logs_dir=tmp_path / "logs",
    )
    assert res["ran"] is True
    assert res["verdicts"][0]["verdict"] == "AGREES"


def test_reflection_post_write_l1_hook_with_starter_data(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = tmp_path / "data"
    shelf_dir = data_dir / "shelf"
    lib_dir = data_dir / "library"
    materialize_starter_shelf(shelf_dir, src_dir=repo_root / "data" / "shelf")
    materialize_starter_library(lib_dir, src_dir=repo_root / "data" / "library")
    for sub in (
        "db",
        "drafts",
        "archive",
        "backups",
        "changes",
        "diary",
        "objections",
        "suggestions",
        "stats",
        "logs",
        "switches",
    ):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)

    turns_db = data_dir / "db" / "turns.sqlite"
    locks_db = data_dir / "db" / "locks.sqlite"
    vectors_db = data_dir / "db" / "memory_vectors.sqlite"
    companion_cfg_path = tmp_path / "companion.json"
    companion_cfg_path.write_text(
        json.dumps(
            {
                "name": "Companion",
                "last_name": "",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "host",
                "primary_display_name": "Host",
                "max_cue_autoload": 2,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    tcon = open_turns_db(turns_db)
    sess = create_session(tcon, title="L1 Reflection Hook Test", owner_username="host")
    create_turn(
        tcon,
        session_id=sess["session_id"],
        role="user",
        content="We should evaluate ORMs again for Postgres.",
    )
    create_turn(
        tcon,
        session_id=sess["session_id"],
        role="assistant",
        content="I now lean toward using a lightweight query builder over raw SQL.",
    )
    tcon.close()

    vcon = open_vectors_db(vectors_db)
    _seed_ltm(
        vcon,
        ltm_id="ltm_positions_pos-old",
        owner_scope="host",
        block_id="positions",
        text="Raw SQL without query builders is always best.",
        vec=_unit_vec(5),
    )
    vcon.close()

    # 1) Triage selects `positions`
    # 2) Phase 2 writes new position claim
    # 3) Post-write L1 judge compares against `ltm_positions_pos-old` -> CONTRADICTS
    llm = _ScriptedJudgeClient(
        [
            json.dumps(
                {
                    "actions": ["positions"],
                    "load_blocks": [],
                    "notes": {"positions": "Record updated stance on query builders."},
                    "skip_reason": "",
                }
            ),
            json.dumps(
                {
                    "operation": "upsert_claim",
                    "payload": {
                        "claim": {
                            "id": "pos-qb-2026",
                            "text": "Lightweight query builders beat hand-rolled SQL strings for Postgres.",
                            "evidence": "TOLD",
                            "topic": "sql-tooling",
                            "date": "2026-11-28",
                        }
                    },
                    "rationale": "Reflect shift in SQL tooling stance.",
                }
            ),
            '{"verdict": "CONTRADICTS", "reason": "Reverses earlier raw-SQL-only stance."}',
        ]
    )
    embedder = ScriptedEmbeddingClient(default_vector=_unit_vec(5))
    now_dt = dt.datetime(2026, 11, 28, 14, 0, tzinfo=dt.timezone.utc)

    res = run_self_reflection(
        trigger="user_prompt",
        client=llm,
        models_cfg=_test_models_cfg(),
        turns_db_path=turns_db,
        locks_db_path=locks_db,
        shelf_dir=shelf_dir,
        library_dir=lib_dir,
        drafts_dir=data_dir / "drafts",
        archive_dir=data_dir / "archive",
        backups_dir=data_dir / "backups",
        changes_dir=data_dir / "changes",
        diary_dir=data_dir / "diary",
        objections_dir=data_dir / "objections",
        suggestions_dir=data_dir / "suggestions",
        stats_dir=data_dir / "stats",
        logs_dir=data_dir / "logs",
        switches_dir=data_dir / "switches",
        vectors_db_path=vectors_db,
        embedding_client=embedder,
        companion_cfg_path=companion_cfg_path,
        now_fn=lambda: now_dt,
    )

    assert res.ran is True
    assert res.reason == "completed"
    pos_out = next(o for o in res.action_outcomes if o.get("action") == "positions")
    assert pos_out["status"] == "updated"
    assert pos_out["l1_nli"]["ran"] is True
    assert pos_out["l1_nli"]["verdicts"][0]["verdict"] == "CONTRADICTS"

    vcon2 = open_vectors_db(vectors_db, readonly=True)
    link = vcon2.execute(
        "SELECT link_type, created_by FROM ltm_links "
        "WHERE src_id='ltm_positions_pos-qb-2026' AND dst_id='ltm_positions_pos-old'"
    ).fetchone()
    vcon2.close()
    assert link is not None
    assert link["link_type"] == "contradicts"
    assert link["created_by"] == "write_nli_judge"
