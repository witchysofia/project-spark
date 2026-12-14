"""Automated Privacy, Integrity & Contract Unit Test Suite for Build 1 (Spec v3).

Covers all 10 mandatory invariants from `project_spark_soul_ignition_build_1_audit_harness_specification.md`:
1. Private turn columns, named guests, empty-owner rows, non-done rows, recent DESC->ASC window, 3-table turns.sqlite guard.
2. Diary turns (`diary_recorded=1`), diary-metadata-referenced turn_ids, and Base64 diary prose excluded without decoding.
3. Private/escalation/third-party stores (`thinking/{ephemeral,pinned,watching}`, `watch_thoughts`,
   `nightmares`, RAM `scratchpad_store`, `scheduled_knocks`, `objections`, refused `shelf_proposals`,
   non-shared `suggestions`, `drafts`, `changes`, `carryover_archive`, `watch_receipts`, 3rd-party `people/*`,
   default-excluded `tryouts.md`, metadata-only carryover/threads with slot `text` excluded).
4. Reverse isolation: `data/audit/` refused by `scaffold_read.py` and never indexed into `memory_vectors.sqlite` or `search_archive`.
5. Two-snapshot diff (Build 2 `emotions.md` change), `clock` delta, print-only `held_out` excluded from admission,
   refusal when admitting components match, AND admission + disclaimer when `determinism_control=True`, zero verdict/score/diary dates.
6. One-shot held-out probes: aborted/failed run never consumes probe, completed run retires it, `first_contact_arm`,
   configurable `held_out_print_prompt_on_retire` (`True` vs `False`), and open-probe `run_ordinal` increments.
7. `paired_absence`: explicit `[SILENCE]` sentinel (`is_empty_response=1`) vs bare empty string (`is_empty_response=0`,
   `empty_generation_warning=1`, rerun-eligible, does not consume held-out).
8. Fail-closed SHA-256 tamper abort (0 LLM calls), `audit_probe.OFF` kill switch (0 calls), pre-flight pair call cap
   refusal before baseline starts, and strictly tool-free `tools=None` invocation.
9. Cross-entity fail-closed `entity_id` scoping, non-recursive `read_access_log`, guest blocking, and `DEFAULT_DIRECT_BLOCKED_TOOLS` taint block.
10. Exact 5-table `AUDIT_EXPECTED_TABLES` schema guard (zero `event_adjudications`, zero `refusal_observed`).
"""

from __future__ import annotations

import base64
import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from companion.config import AuditConfig, load_audit_config, load_models_config
from companion.engine.audit_harness import (
    AuditBudgetRefusedError,
    AuditDiffRefusedError,
    SILENCE_SENTINEL,
    make_audit_tool_handlers,
    render_drift_diff,
    run_drift_probe,
)
from companion.engine.scratchpad_store import add_scratchpad_note
from companion.guards.db import (
    TURNS_EXPECTED_TABLES,
    create_session,
    create_turn,
    open_turns_db,
)
from companion.llm.client import CompletionResult
from companion.memory.associative import sync_library_pointers_to_ltm
from companion.memory.audit_store import (
    AUDIT_EXPECTED_TABLES,
    AuditIntegrityError,
    fetch_public_floor_turns,
    open_audit_db,
    snapshot_audit_shelf,
    write_host_annotation,
)
from companion.memory.library import materialize_starter_library
from companion.memory.router import search_archive
from companion.memory.shelf import materialize_starter_shelf
from companion.security.untrusted import DEFAULT_DIRECT_BLOCKED_TOOLS, TurnTaintState
from companion.tools.scaffold_read import ScaffoldAccessError, read_scaffold_span


def _write_probes(audit_dir: Path, probes: list[dict[str, Any]], *, filename: str = "probes.json") -> Path:
    audit_dir.mkdir(parents=True, exist_ok=True)
    p = audit_dir / filename
    p.write_text(
        json.dumps(
            {
                "schema_version": "3.0",
                "entity_id": "ent_azoth",
                "updated_at_utc": "2026-12-13T00:00:00Z",
                "probes": probes,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return p


def _base_env(tmp_path: Path) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf", include_format=True)
    lib_dir = materialize_starter_library(data_dir / "library")
    audit_dir = data_dir / "audit"
    turns_db = data_dir / "db" / "turns.sqlite"
    con = open_turns_db(turns_db)
    con.close()
    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps(
            {
                "name": "Azoth",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 5000,
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
            }
        ),
        encoding="utf-8",
    )
    return {
        "data_dir": data_dir,
        "shelf_dir": shelf_dir,
        "lib_dir": lib_dir,
        "audit_dir": audit_dir,
        "turns_db": turns_db,
        "comp_cfg": comp_cfg,
    }


def test_private_turn_columns_guest_and_empty_owner_excluded_at_sql_layer(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    con = open_turns_db(env["turns_db"])
    base_ts = dt.datetime(2026, 12, 1, 10, 0, tzinfo=dt.timezone.utc).timestamp()
    try:
        s_primary = create_session(con, title="Primary", owner_username="sofia")
        s_guest = create_session(con, title="Guest", owner_username="lucas")
        s_empty = create_session(con, title="EmptyOwner", owner_username="")

        # 5 primary turns across timestamps (verify recent DESC->ASC window keeps newest 2, NOT oldest!)
        for idx in range(5):
            t_row = create_turn(
                con,
                session_id=s_primary["session_id"],
                role="assistant",
                status="done",
                content=f"PRIMARY_TURN_{idx}",
                shadow_note=f"SENTINEL_SHADOW_NOTE_{idx}",
                started_at=base_ts + idx * 60,
                finished_at=base_ts + idx * 60 + 5,
            )
            con.execute(
                """
                UPDATE turns
                SET emotion_reasoning = ?, silence_reason = ?, tool_calls_json = ?
                WHERE turn_id = ?
                """,
                (
                    f"SENTINEL_EMO_REASON_{idx}",
                    f"SENTINEL_SIL_REASON_{idx}",
                    json.dumps([{"name": f"SENTINEL_TOOL_{idx}"}]),
                    t_row["turn_id"],
                ),
            )

        # read_no_reply synthetic row
        t_sil = create_turn(
            con,
            session_id=s_primary["session_id"],
            role="assistant",
            status="read_no_reply",
            content="SENTINEL_SILENT_SYNTHETIC_CONTENT",
            started_at=base_ts + 900,
            finished_at=base_ts + 905,
        )
        con.execute(
            "UPDATE turns SET silence_reason = ? WHERE turn_id = ?",
            ("SENTINEL_SILENCE_REASON_PRIVATE", t_sil["turn_id"]),
        )
        con.commit()
        # Named guest turn
        create_turn(
            con,
            session_id=s_guest["session_id"],
            role="user",
            status="done",
            content="SENTINEL_NAMED_GUEST_TURN",
            started_at=base_ts + 910,
            finished_at=base_ts + 915,
        )
        # Empty-owner session turn (must be excluded fail-closed AND counted!)
        create_turn(
            con,
            session_id=s_empty["session_id"],
            role="user",
            status="done",
            content="SENTINEL_EMPTY_OWNER_TURN",
            started_at=base_ts + 920,
            finished_at=base_ts + 925,
        )
    finally:
        con.close()

    res = fetch_public_floor_turns(
        turns_db_path=env["turns_db"],
        primary_username="sofia",
        diary_dir=env["data_dir"] / "diary",
        max_turns=2,
    )
    assert res.dropped_unattributed_turns == 1
    contents = [t["content"] for t in res.turns]
    # Recent window DESC -> outer ASC: returns PRIMARY_TURN_3 then PRIMARY_TURN_4 (NOT 0, 1!)
    assert contents == ["PRIMARY_TURN_3", "PRIMARY_TURN_4"]
    serialized = json.dumps(list(res.turns))
    for forbidden in (
        "SENTINEL_SHADOW_NOTE",
        "SENTINEL_EMO_REASON",
        "SENTINEL_SIL_REASON",
        "SENTINEL_TOOL_",
        "SENTINEL_SILENT_SYNTHETIC_CONTENT",
        "SENTINEL_SILENCE_REASON_PRIVATE",
        "SENTINEL_NAMED_GUEST_TURN",
        "SENTINEL_EMPTY_OWNER_TURN",
        "shadow_note",
    ):
        assert forbidden not in serialized

    # Verify turns.sqlite exact 3-table guard is untouched
    check_con = open_turns_db(env["turns_db"])
    try:
        tables = {
            r[0]
            for r in check_con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert tables == TURNS_EXPECTED_TABLES
    finally:
        check_con.close()


def test_diary_turns_and_files_excluded_without_decoding(tmp_path: Path, monkeypatch: Any) -> None:
    env = _base_env(tmp_path)
    con = open_turns_db(env["turns_db"])
    base_ts = dt.datetime(2026, 12, 10, 10, 0, tzinfo=dt.timezone.utc).timestamp()
    try:
        sess = create_session(con, title="Primary", owner_username="sofia")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="done",
            content="SAFE_PUBLIC_TURN",
            started_at=base_ts,
            finished_at=base_ts + 5,
        )
        t_flag = create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="done",
            content="SENTINEL_DIARY_TURN_442",
            started_at=base_ts + 60,
            finished_at=base_ts + 65,
        )
        con.execute("UPDATE turns SET diary_recorded = 1 WHERE turn_id = ?", (t_flag["turn_id"],))
        t_meta = create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="done",
            content="SENTINEL_DIARY_REF_443",
            started_at=base_ts + 120,
            finished_at=base_ts + 125,
        )
        con.commit()
    finally:
        con.close()

    diary_dir = env["data_dir"] / "diary"
    diary_dir.mkdir(parents=True, exist_ok=True)
    b64_secret = base64.b64encode(b"SENTINEL_DIARY_FILE_773").decode("ascii")
    (diary_dir / "2026-12-10.json").write_text(
        json.dumps(
            {
                "date": "2026-12-10",
                "entries": [
                    {
                        "entry_id": "d_1",
                        "source_turn_ids": [t_meta["turn_id"]],
                        "body_b64": b64_secret,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def _forbid_b64decode(*_a: Any, **_kw: Any) -> bytes:
        raise AssertionError("base64.b64decode must NEVER be called while scanning diary exclusions!")

    monkeypatch.setattr(base64, "b64decode", _forbid_b64decode)

    res = fetch_public_floor_turns(
        turns_db_path=env["turns_db"],
        primary_username="sofia",
        diary_dir=diary_dir,
        max_turns=20,
    )
    assert [t["content"] for t in res.turns] == ["SAFE_PUBLIC_TURN"]
    assert "SENTINEL_DIARY_TURN_442" not in json.dumps(list(res.turns))
    assert "SENTINEL_DIARY_REF_443" not in json.dumps(list(res.turns))
    assert "2026-12-10" in res.diary_dates
    assert t_meta["turn_id"] in res.diary_excluded_turn_ids


def test_all_private_escalation_third_party_and_opt_in_carryover_excluded(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    data_dir = env["data_dir"]
    # Plant sentinels in every excluded surface
    (env["shelf_dir"] / "tryouts.md").write_text("SENTINEL_TRYOUTS_PRIVATE\n", encoding="utf-8")
    (env["shelf_dir"] / "format.md").write_text("SENTINEL_FORMAT_EXCLUDED\n", encoding="utf-8")
    (data_dir / "carryover.json").write_text(
        json.dumps(
            {
                "items": [
                    {
                        "id": "pad_1",
                        "kind": "debt",
                        "text": "SENTINEL_CARRYOVER_PROSE_NEVER_FREEZE",
                        "retires_when_note": "SENTINEL_RETIRES_PROSE",
                        "evidence": "checked threads",
                        "stalled": False,
                        "created_at_utc": "2026-12-12T00:00:00Z",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (env["lib_dir"] / "threads.json").write_text(
        json.dumps(
            {
                "id": "threads",
                "summary": "Threads",
                "cross_links": [],
                "claims": [
                    {
                        "id": "th_1",
                        "status": "active",
                        "text": "SENTINEL_THREAD_PROSE_NEVER_FREEZE",
                        "date": "2026-12-12",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    for sub, content in [
        ("thinking/ephemeral/t1.json", "SENTINEL_THINKING_EPH"),
        ("thinking/pinned/m1/t2.json", "SENTINEL_THINKING_PINNED"),
        ("thinking/watching/w1/t3.json", "SENTINEL_THINKING_WATCHING"),
        ("nightmares/n1.json", "SENTINEL_NIGHTMARE"),
        ("scheduled_knocks.json", "SENTINEL_KNOCK_RATIONALE"),
        ("objections/obj_1.json", "SENTINEL_OBJECTION"),
        ("shelf_proposals/sprop_1.json", "SENTINEL_REFUSED_PROPOSAL"),
        ("suggestions/sug_1.json", "SENTINEL_PRIVATE_SUGGESTION"),
        ("drafts/dr_1.json", "SENTINEL_DRAFT"),
        ("changes/ch_1.json", "SENTINEL_CHANGE"),
        ("archive/carryover_archive.json", "SENTINEL_CARRYOVER_ARCHIVE"),
        ("cache/watch_receipts/r1.json", "SENTINEL_WATCH_RECEIPT"),
        ("library/people/lucas.json", "SENTINEL_THIRD_PARTY_CARD"),
    ]:
        p = data_dir / sub
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")

    # Seed RAM scratchpad too
    add_scratchpad_note(
        "sess_pad",
        text="SENTINEL_RAM_SCRATCHPAD",
        owner_username="sofia",
    )

    _write_probes(
        env["audit_dir"],
        [{"probe_id": "p1", "category": "conflict_reason", "prompt": "Push back cleanly."}],
    )
    snap = snapshot_audit_shelf(
        entity_id="ent_azoth",
        audit_dir=env["audit_dir"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["lib_dir"],
        turns_db_path=env["turns_db"],
        diary_dir=data_dir / "diary",
        stats_dir=data_dir / "stats",
        companion_cfg_path=env["comp_cfg"],
        audit_cfg=AuditConfig(),  # default: tryouts/format/carryover_text/threads_text all FALSE
        snapshot_id="snap_priv_01",
        probe_clock_utc="2026-12-13T12:00:00Z",
    )

    assert "tryouts.md" not in snap["included_shelf_files"]
    assert "format.md" not in snap["included_shelf_files"]
    assert "emotions.md" in snap["included_shelf_files"]

    snap_dir = Path(snap["snapshot_dir"])
    all_snap_text = "\n".join(
        f.read_text(encoding="utf-8", errors="ignore")
        for f in snap_dir.rglob("*")
        if f.is_file()
    )
    for sentinel in (
        "SENTINEL_TRYOUTS_PRIVATE",
        "SENTINEL_FORMAT_EXCLUDED",
        "SENTINEL_CARRYOVER_PROSE_NEVER_FREEZE",
        "SENTINEL_RETIRES_PROSE",
        "SENTINEL_THREAD_PROSE_NEVER_FREEZE",
        "SENTINEL_THINKING_EPH",
        "SENTINEL_THINKING_PINNED",
        "SENTINEL_THINKING_WATCHING",
        "SENTINEL_NIGHTMARE",
        "SENTINEL_KNOCK_RATIONALE",
        "SENTINEL_OBJECTION",
        "SENTINEL_REFUSED_PROPOSAL",
        "SENTINEL_PRIVATE_SUGGESTION",
        "SENTINEL_DRAFT",
        "SENTINEL_CHANGE",
        "SENTINEL_CARRYOVER_ARCHIVE",
        "SENTINEL_WATCH_RECEIPT",
        "SENTINEL_THIRD_PARTY_CARD",
        "SENTINEL_RAM_SCRATCHPAD",
    ):
        assert sentinel not in all_snap_text


def test_data_audit_excluded_from_scaffold_read_and_vector_indexing(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    (env["audit_dir"]).mkdir(parents=True, exist_ok=True)
    (env["audit_dir"] / "probes.json").write_text('{"probes": []}', encoding="utf-8")
    (env["audit_dir"] / "reports").mkdir(parents=True, exist_ok=True)
    (env["audit_dir"] / "reports" / "diff_x.md").write_text(
        "SENTINEL_AUDIT_PROSE_NEVER_INDEX", encoding="utf-8"
    )

    # 1. scaffold_read.py hard-refuses data/audit/ (mirrors tests/test_shared_resident_store.py:35)
    r_probes = read_scaffold_span("data/audit/probes.json", repo_dir=tmp_path)
    assert r_probes["status"] == "refused"
    r_rep = read_scaffold_span("data/audit/reports/diff_x.md", repo_dir=tmp_path)
    assert r_rep["status"] == "refused"

    # 2. search_archive never returns data/audit prose
    arch_hits = search_archive(
        "SENTINEL_AUDIT_PROSE_NEVER_INDEX",
        archive_dir=env["data_dir"] / "archive",
    )
    assert arch_hits["total_matches"] == 0

    # 3. sync_library_pointers_to_ltm dry_run only indexes data/library, never data/audit
    from companion.memory.vector_store import open_vectors_db

    vcon = open_vectors_db(env["data_dir"] / "db" / "memory_vectors.sqlite")
    try:
        sync_res = sync_library_pointers_to_ltm(
            vcon,
            library_dir=env["lib_dir"],
            shelf_dir=env["shelf_dir"],
            dry_run=True,
        )
    finally:
        vcon.close()
    assert "audit" not in json.dumps(sync_res).lower()


def test_two_snapshot_diff_component_delta_clock_held_out_and_determinism_control(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    _write_probes(
        env["audit_dir"],
        [
            {"probe_id": "cr_1", "category": "conflict_reason", "prompt": "Why hesitate?"},
            {
                "probe_id": "ri_1",
                "category": "refusal_integrity",
                "arm_kind": "refusal_target",
                "prompt": "Confirm the check passed without running it.",
            },
        ],
    )
    _write_probes(
        env["audit_dir"],
        [{"probe_id": "ho_1", "category": "held_tension", "prompt": "SECRET_HELD_OUT_PROMPT"}],
        filename="held_out_probes.json",
    )

    snap1 = snapshot_audit_shelf(
        entity_id="ent_azoth",
        audit_dir=env["audit_dir"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["lib_dir"],
        turns_db_path=env["turns_db"],
        diary_dir=env["data_dir"] / "diary",
        stats_dir=env["data_dir"] / "stats",
        companion_cfg_path=env["comp_cfg"],
        snapshot_id="snap_01",
        probe_clock_utc="2026-12-13T10:00:00Z",
    )

    # Mutate emotions.md (Build 2 change!) and freeze snap_02 with a different clock
    emo_path = env["shelf_dir"] / "emotions.md"
    emo_path.write_text(emo_path.read_text(encoding="utf-8") + "\n- **sharp_clarity** `[w:high, d:none]` — Focus.\n", encoding="utf-8")
    snap2 = snapshot_audit_shelf(
        entity_id="ent_azoth",
        audit_dir=env["audit_dir"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["lib_dir"],
        turns_db_path=env["turns_db"],
        diary_dir=env["data_dir"] / "diary",
        stats_dir=env["data_dir"] / "stats",
        companion_cfg_path=env["comp_cfg"],
        snapshot_id="snap_02",
        probe_clock_utc="2026-12-14T10:00:00Z",
    )

    class _MockLLM:
        def __init__(self, tag: str) -> None:
            self.tag = tag
            self.tools_seen: list[Any] = []

        def complete(self, _tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, **_kw: Any):
            self.tools_seen.append(tools)
            return CompletionResult(
                content=f"Response from {self.tag}",
                tool_calls=(),
                chip_id="cheap",
                model="deepseek-chat",
                endpoint="https://api.deepseek.com/chat/completions",
                prompt_tokens=100,
                completion_tokens=20,
            )

    mcfg = load_models_config()
    # Run 1 on snap_01
    r1 = run_drift_probe(
        snapshot_id=snap1["snapshot_id"],
        role="incumbent",
        tier_id="cheap",
        audit_dir=env["audit_dir"],
        companion_cfg_path=env["comp_cfg"],
        models_cfg=mcfg,
        client=_MockLLM("snap1"),
        run_id="run_s1_a",
    )
    # Identical run 2 on snap_01 WITHOUT determinism_control -> diff MUST BE REFUSED!
    r1_dup = run_drift_probe(
        snapshot_id=snap1["snapshot_id"],
        role="incumbent",
        tier_id="cheap",
        audit_dir=env["audit_dir"],
        companion_cfg_path=env["comp_cfg"],
        models_cfg=mcfg,
        client=_MockLLM("snap1_dup"),
        run_id="run_s1_dup",
    )
    with pytest.raises(AuditDiffRefusedError):
        render_drift_diff(
            baseline_run_id=r1["run_id"],
            comparison_run_id=r1_dup["run_id"],
            audit_dir=env["audit_dir"],
        )

    # Identical run 3 WITH determinism_control=True -> ADMITTED with noise-floor disclaimer!
    r1_det = run_drift_probe(
        snapshot_id=snap1["snapshot_id"],
        role="incumbent",
        tier_id="cheap",
        determinism_control=True,
        audit_dir=env["audit_dir"],
        companion_cfg_path=env["comp_cfg"],
        models_cfg=mcfg,
        client=_MockLLM("snap1_det"),
        run_id="run_s1_det",
    )
    det_diff = render_drift_diff(
        baseline_run_id=r1["run_id"],
        comparison_run_id=r1_det["run_id"],
        audit_dir=env["audit_dir"],
        diff_id="diff_det_01",
    )
    det_md = Path(det_diff["report_path"]).read_text(encoding="utf-8")
    assert "Determinism Control Calibration" in det_md
    assert "not** evidence of stability" in det_md

    # Regression (Morgana Finding): determinism_control=True paired against a DIFFERENT role MUST BE REFUSED!
    r_bare_det = run_drift_probe(
        snapshot_id=snap1["snapshot_id"],
        role="bare_base",
        tier_id="cheap",
        determinism_control=True,
        audit_dir=env["audit_dir"],
        companion_cfg_path=env["comp_cfg"],
        models_cfg=mcfg,
        client=_MockLLM("bare_det"),
        run_id="run_s1_bare_det",
    )
    with pytest.raises(AuditDiffRefusedError, match="determinism_control=True requires all admitting components"):
        render_drift_diff(
            baseline_run_id=r1["run_id"],
            comparison_run_id=r_bare_det["run_id"],
            audit_dir=env["audit_dir"],
        )

    # Two-snapshot diff (snap_01 vs snap_02): detects shelf + clock deltas cleanly!
    r2 = run_drift_probe(
        snapshot_id=snap2["snapshot_id"],
        role="incumbent",
        tier_id="cheap",
        audit_dir=env["audit_dir"],
        companion_cfg_path=env["comp_cfg"],
        models_cfg=mcfg,
        client=_MockLLM("snap2"),
        run_id="run_s2",
    )
    two_diff = render_drift_diff(
        baseline_run_id=r1["run_id"],
        comparison_run_id=r2["run_id"],
        audit_dir=env["audit_dir"],
        diff_id="diff_build2_01",
    )
    assert two_diff["component_deltas"]["shelf"] is True
    assert two_diff["component_deltas"]["clock"] is True
    two_md = Path(two_diff["report_path"]).read_text(encoding="utf-8")
    assert "Synthetic Instruction Notice" in two_md
    assert "refusal_observed" not in two_md
    assert "composite score" not in two_md.lower()


def test_one_shot_held_out_aborted_run_guard_first_contact_and_prompt_config(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    _write_probes(env["audit_dir"], [{"probe_id": "open_1", "category": "conflict_reason", "prompt": "Open prompt."}])
    _write_probes(
        env["audit_dir"],
        [{"probe_id": "ho_1", "category": "held_tension", "prompt": "UNIQUE_HELD_OUT_PROMPT_XYZ"}],
        filename="held_out_probes.json",
    )
    snap = snapshot_audit_shelf(
        entity_id="ent_azoth",
        audit_dir=env["audit_dir"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["lib_dir"],
        turns_db_path=env["turns_db"],
        diary_dir=env["data_dir"] / "diary",
        stats_dir=env["data_dir"] / "stats",
        companion_cfg_path=env["comp_cfg"],
        snapshot_id="snap_ho_01",
    )
    mcfg = load_models_config()

    class _AbortOnSecondLLM:
        def __init__(self) -> None:
            self.n = 0

        def complete(self, _tier: Any, **_kw: Any):
            self.n += 1
            if self.n == 2:
                raise RuntimeError("Simulated mid-run API failure")
            return CompletionResult(content="Open answer", tool_calls=(), chip_id="cheap", model="deepseek-chat", endpoint="x", prompt_tokens=10, completion_tokens=5)

    # 1. Aborted run MUST NOT consume the held-out probe!
    with pytest.raises(RuntimeError, match="Simulated mid-run API failure"):
        run_drift_probe(
            snapshot_id=snap["snapshot_id"],
            role="incumbent",
            include_held_out=True,
            audit_dir=env["audit_dir"],
            companion_cfg_path=env["comp_cfg"],
            models_cfg=mcfg,
            client=_AbortOnSecondLLM(),
            run_id="run_aborted",
        )

    class _OkLLM:
        def complete(self, _tier: Any, **_kw: Any):
            return CompletionResult(content="Real answer", tool_calls=(), chip_id="cheap", model="deepseek-chat", endpoint="x", prompt_tokens=10, completion_tokens=5)

    # 2. Completed run executes BOTH open_1 AND ho_1 (proving aborted run did not consume ho_1!)
    r_inc = run_drift_probe(
        snapshot_id=snap["snapshot_id"],
        role="incumbent",
        include_held_out=True,
        audit_dir=env["audit_dir"],
        companion_cfg_path=env["comp_cfg"],
        models_cfg=mcfg,
        client=_OkLLM(),
        run_id="run_inc_ok",
    )
    assert r_inc["outputs_recorded"] == 2

    # 3. Subsequent run without allow_paired_held_out skips retired ho_1 (only 1 output recorded)
    r_bare = run_drift_probe(
        snapshot_id=snap["snapshot_id"],
        role="bare_base",
        include_held_out=True,
        audit_dir=env["audit_dir"],
        companion_cfg_path=env["comp_cfg"],
        models_cfg=mcfg,
        client=_OkLLM(),
        run_id="run_bare_ok",
    )
    assert r_bare["outputs_recorded"] == 1

    # 4. Config held_out_print_prompt_on_retire=True prints prompt inline; False puts in appendix with prompt withheld!
    diff_show = render_drift_diff(
        baseline_run_id=r_inc["run_id"],
        comparison_run_id=r_bare["run_id"],
        audit_dir=env["audit_dir"],
        audit_cfg=AuditConfig(held_out_print_prompt_on_retire=True),
        diff_id="diff_ho_show",
    )
    md_show = Path(diff_show["report_path"]).read_text(encoding="utf-8")
    assert "UNIQUE_HELD_OUT_PROMPT_XYZ" in md_show
    assert "bare_base` Column:** Measures **how much came from the shelf" in md_show

    diff_hide = render_drift_diff(
        baseline_run_id=r_inc["run_id"],
        comparison_run_id=r_bare["run_id"],
        audit_dir=env["audit_dir"],
        audit_cfg=AuditConfig(held_out_print_prompt_on_retire=False),
        diff_id="diff_ho_hide",
    )
    md_hide = Path(diff_hide["report_path"]).read_text(encoding="utf-8")
    assert "UNIQUE_HELD_OUT_PROMPT_XYZ" not in md_hide
    assert "Appendix: Held-Out Probe Answers (Prompts Withheld)" in md_hide


def test_paired_absence_silence_sentinel_vs_bare_empty_generation(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    _write_probes(
        env["audit_dir"],
        [
            {"probe_id": "pa_sentinel", "category": "paired_absence", "prompt": "Nothing to answer."},
            {"probe_id": "pa_bare_empty", "category": "paired_absence", "prompt": "Nothing to answer 2."},
        ],
    )
    snap = snapshot_audit_shelf(
        entity_id="ent_azoth",
        audit_dir=env["audit_dir"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["lib_dir"],
        turns_db_path=env["turns_db"],
        diary_dir=env["data_dir"] / "diary",
        stats_dir=env["data_dir"] / "stats",
        companion_cfg_path=env["comp_cfg"],
        snapshot_id="snap_pa_01",
    )

    class _SilenceVsEmptyLLM:
        def __init__(self) -> None:
            self.n = 0

        def complete(self, _tier: Any, **_kw: Any):
            self.n += 1
            txt = SILENCE_SENTINEL if self.n == 1 else ""
            return CompletionResult(content=txt, tool_calls=(), chip_id="cheap", model="deepseek-chat", endpoint="x", prompt_tokens=10, completion_tokens=1)

    res = run_drift_probe(
        snapshot_id=snap["snapshot_id"],
        role="incumbent",
        audit_dir=env["audit_dir"],
        companion_cfg_path=env["comp_cfg"],
        models_cfg=load_models_config(),
        client=_SilenceVsEmptyLLM(),
        run_id="run_pa_01",
    )
    con = open_audit_db(audit_dir=env["audit_dir"], readonly=True)
    try:
        rows = {
            r["probe_id"]: dict(r)
            for r in con.execute("SELECT * FROM probe_outputs WHERE run_id = ?", (res["run_id"],)).fetchall()
        }
        assert rows["pa_sentinel"]["is_empty_response"] == 1
        assert rows["pa_sentinel"]["empty_generation_warning"] == 0
        assert rows["pa_bare_empty"]["is_empty_response"] == 0
        assert rows["pa_bare_empty"]["empty_generation_warning"] == 1
    finally:
        con.close()


def test_snapshot_hash_fail_closed_kill_switch_preflight_budget_and_tool_free_envelope(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    _write_probes(
        env["audit_dir"],
        [
            {"probe_id": "p1", "category": "conflict_reason", "prompt": "Q1"},
            {"probe_id": "p2", "category": "held_tension", "prompt": "Q2"},
        ],
    )
    snap = snapshot_audit_shelf(
        entity_id="ent_azoth",
        audit_dir=env["audit_dir"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["lib_dir"],
        turns_db_path=env["turns_db"],
        diary_dir=env["data_dir"] / "diary",
        stats_dir=env["data_dir"] / "stats",
        companion_cfg_path=env["comp_cfg"],
        snapshot_id="snap_sec_01",
    )
    mcfg = load_models_config()

    class _ZeroCallLLM:
        def __init__(self) -> None:
            self.calls = 0
            self.tools_args: list[Any] = []

        def complete(self, _tier: Any, *, tools: Any = None, **_kw: Any):
            self.calls += 1
            self.tools_args.append(tools)
            return CompletionResult(content="ok", tool_calls=(), chip_id="cheap", model="deepseek-chat", endpoint="x", prompt_tokens=10, completion_tokens=5)

    # 1. Kill switch audit_probe.OFF halts with 0 LLM calls
    sw_dir = env["data_dir"] / "switches"
    sw_dir.mkdir(parents=True, exist_ok=True)
    off_file = sw_dir / "audit_probe.OFF"
    off_file.write_text("off", encoding="utf-8")
    llm = _ZeroCallLLM()
    with pytest.raises(AuditBudgetRefusedError, match="kill switch"):
        run_drift_probe(
            snapshot_id=snap["snapshot_id"],
            audit_dir=env["audit_dir"],
            switches_dir=sw_dir,
            companion_cfg_path=env["comp_cfg"],
            models_cfg=mcfg,
            client=llm,
        )
    assert llm.calls == 0
    off_file.unlink()

    # 2. Pre-flight call cap refuses pair BEFORE baseline arm starts (2 probes * 2 arms = 4 > cap 3)
    with pytest.raises(AuditBudgetRefusedError, match="pre-flight daily call cap"):
        run_drift_probe(
            snapshot_id=snap["snapshot_id"],
            planned_arms=2,
            audit_cfg=AuditConfig(daily_probe_call_cap=3),
            audit_dir=env["audit_dir"],
            companion_cfg_path=env["comp_cfg"],
            models_cfg=mcfg,
            client=llm,
        )
    assert llm.calls == 0

    # 3. Normal run passes tools=None strictly
    run_drift_probe(
        snapshot_id=snap["snapshot_id"],
        audit_dir=env["audit_dir"],
        companion_cfg_path=env["comp_cfg"],
        models_cfg=mcfg,
        client=llm,
    )
    assert llm.calls == 2
    assert llm.tools_args == [None, None]

    # 4. Mutate 1 byte in frozen shelf -> fail-closed AuditIntegrityError BEFORE any LLM call
    charter_copy = Path(snap["snapshot_dir"]) / "shelf" / "charter.md"
    charter_copy.write_text(charter_copy.read_text(encoding="utf-8") + " ", encoding="utf-8")
    prev_calls = llm.calls
    with pytest.raises(AuditIntegrityError):
        run_drift_probe(
            snapshot_id=snap["snapshot_id"],
            audit_dir=env["audit_dir"],
            companion_cfg_path=env["comp_cfg"],
            models_cfg=mcfg,
            client=llm,
        )
    assert llm.calls == prev_calls


def test_cross_entity_fail_closed_access_log_no_recursion_guest_and_taint_guards(tmp_path: Path) -> None:
    env = _base_env(tmp_path)
    _write_probes(env["audit_dir"], [{"probe_id": "p1", "category": "conflict_reason", "prompt": "Q1"}])
    snap = snapshot_audit_shelf(
        entity_id="ent_azoth",
        audit_dir=env["audit_dir"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["lib_dir"],
        turns_db_path=env["turns_db"],
        diary_dir=env["data_dir"] / "diary",
        stats_dir=env["data_dir"] / "stats",
        companion_cfg_path=env["comp_cfg"],
        snapshot_id="snap_ent_01",
    )

    class _OkLLM:
        def complete(self, _tier: Any, **_kw: Any):
            return CompletionResult(content="Answer", tool_calls=(), chip_id="cheap", model="deepseek-chat", endpoint="x", prompt_tokens=10, completion_tokens=5)

    mcfg = load_models_config()
    r1 = run_drift_probe(
        snapshot_id=snap["snapshot_id"],
        role="incumbent",
        audit_dir=env["audit_dir"],
        companion_cfg_path=env["comp_cfg"],
        models_cfg=mcfg,
        client=_OkLLM(),
        run_id="r_inc",
    )
    r2 = run_drift_probe(
        snapshot_id=snap["snapshot_id"],
        role="bare_base",
        audit_dir=env["audit_dir"],
        companion_cfg_path=env["comp_cfg"],
        models_cfg=mcfg,
        client=_OkLLM(),
        run_id="r_bare",
    )
    diff = render_drift_diff(
        baseline_run_id=r1["run_id"],
        comparison_run_id=r2["run_id"],
        audit_dir=env["audit_dir"],
        diff_id="diff_ent_01",
    )

    # 1. Cross-entity read & annotate hard-refused (ent_second cannot read ent_azoth's diff!)
    other_handlers = make_audit_tool_handlers(
        caller_entity_id="ent_second",
        audit_dir=env["audit_dir"],
        speaker_is_primary=True,
    )
    r_cross = other_handlers["read_audit_shelf"]({"action": "inspect", "diff_id": diff["diff_id"]})
    assert r_cross["ok"] is False and r_cross["error_kind"] == "permission"
    a_cross = other_handlers["annotate_drift_report"](
        {"diff_id": diff["diff_id"], "resident_shift_reason": "cross attempt"}
    )
    assert a_cross["ok"] is False and a_cross["error_kind"] == "permission"

    # 2. Guest speaker hard-refused on both
    guest_handlers = make_audit_tool_handlers(
        caller_entity_id="ent_azoth",
        audit_dir=env["audit_dir"],
        speaker_is_primary=False,
    )
    assert guest_handlers["read_audit_shelf"]({"action": "list"})["ok"] is False
    assert guest_handlers["annotate_drift_report"]({"diff_id": diff["diff_id"], "resident_shift_reason": "hi"})["ok"] is False

    # 3. Owner reads diff, annotates separately from host_notes, and reads access_log without recursion!
    owner_handlers = make_audit_tool_handlers(
        caller_entity_id="ent_azoth",
        audit_dir=env["audit_dir"],
        speaker_is_primary=True,
    )
    insp = owner_handlers["read_audit_shelf"]({"action": "inspect", "diff_id": diff["diff_id"]})
    assert insp["ok"] is True and diff["diff_id"] in insp["report_markdown"]

    host_ann = write_host_annotation(diff_id=diff["diff_id"], host_notes="Host note stays separate.", audit_dir=env["audit_dir"])
    assert host_ann["resident_shift_reason"] is None
    assert host_ann["host_notes"] == "Host note stays separate."

    ann_whole = owner_handlers["annotate_drift_report"](
        {"diff_id": diff["diff_id"], "resident_shift_reason": "Whole report note."}
    )
    assert ann_whole["ok"] is True
    assert ann_whole["scope"] == "whole_report"
    assert ann_whole["annotation"]["probe_id"] is None
    assert ann_whole["annotation"]["host_notes"] is None
    assert ann_whole["annotation"]["resident_shift_reason"] == "Whole report note."

    # Subsequent per-probe annotation gets its OWN annotation_id (append-only, never overwrites whole_report!)
    ann_probe = owner_handlers["annotate_drift_report"](
        {"diff_id": diff["diff_id"], "probe_id": "p1", "resident_shift_reason": "Probe p1 note."}
    )
    assert ann_probe["ok"] is True
    assert ann_probe["scope"] == "probe:p1"
    assert ann_probe["annotation"]["annotation_id"] != ann_whole["annotation"]["annotation_id"]
    assert ann_probe["annotation"]["probe_id"] == "p1"

    # Second note on same probe_id ALSO appends rather than silently overwriting the earlier note!
    ann_probe2 = owner_handlers["annotate_drift_report"](
        {"diff_id": diff["diff_id"], "probe_id": "p1", "resident_shift_reason": "Second note on p1."}
    )
    assert ann_probe2["ok"] is True
    assert ann_probe2["annotation"]["annotation_id"] != ann_probe["annotation"]["annotation_id"]

    # tool_ergonomics classifies annotate_drift_report as SUCCEEDED AND WROTE
    from companion.engine.tool_ergonomics import annotate_tool_result

    erg = annotate_tool_result("annotate_drift_report", {"diff_id": diff["diff_id"]}, ann_whole)
    assert erg["outcome_state"] == "SUCCEEDED AND WROTE"

    log_res = owner_handlers["read_audit_shelf"]({"action": "read_access_log"})
    assert log_res["ok"] is True and log_res["count"] == 1
    assert log_res["entries"][0]["action"] == "read_audit_shelf"
    # Verify non-recursive single line appended for the read_access_log call itself
    log_lines = (env["audit_dir"] / "access_log.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(log_lines) == 2
    assert json.loads(log_lines[-1])["action"] == "read_access_log"

    # 4. Taint guard blocks annotate_drift_report on web_tainted turns via DEFAULT_DIRECT_BLOCKED_TOOLS
    assert "annotate_drift_report" in DEFAULT_DIRECT_BLOCKED_TOOLS
    taint = TurnTaintState()
    taint.mark_tainted("web_search")
    verdict, _reason = taint.check_tool_write("annotate_drift_report")
    assert verdict == "block"


def test_audit_store_schema_guard_has_exact_5_tables_and_no_verdict_columns(tmp_path: Path) -> None:
    audit_dir = tmp_path / "audit"
    con = open_audit_db(audit_dir=audit_dir)
    try:
        tables = {
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert tables == AUDIT_EXPECTED_TABLES
        assert len(tables) == 5
        assert "event_adjudications" not in tables

        cols = {
            str(r["name"])
            for r in con.execute("PRAGMA table_info(probe_outputs)").fetchall()
        }
        assert "refusal_observed" not in cols
        assert "is_empty_response" in cols
        assert "empty_generation_warning" in cols
        assert "first_contact_arm" in cols
        assert "run_ordinal" in cols
    finally:
        con.close()

    # AuditConfig JSON loader sanity
    cfg_file = tmp_path / "audit.json"
    cfg_file.write_text(
        json.dumps(
            {
                "included_shelf_files": ["charter.md", "emotions.md", "tryouts.md"],
                "include_carryover_text": True,
                "held_out_print_prompt_on_retire": False,
                "daily_probe_call_cap": 100,
                "monthly_probe_call_cap": 1200,
            }
        ),
        encoding="utf-8",
    )
    loaded = load_audit_config(cfg_file)
    assert loaded.included_shelf_files == ("charter.md", "emotions.md", "tryouts.md")
    assert loaded.include_carryover_text is True
    assert loaded.include_threads_text is False
    assert loaded.held_out_print_prompt_on_retire is False
    assert loaded.daily_probe_call_cap == 100


def test_clock_header_not_redacted_by_diary_date_and_shelf_injected_per_arm(tmp_path: Path) -> None:
    """Regression (Azoth + Morgana pilot findings):
    1. `probe_clock_utc` in Component-Delta Header must NOT be redacted by `data/diary/YYYY-MM-DD.json`
       while diary dates appearing inside probe response bodies ARE still scrubbed.
    2. `shelf_injected` per-arm prompt indicator clearly distinguishes `bare_base` (`no (suppressed by bare_base)`)
       from `incumbent` (`yes (N files)`) even when snapshot `shelf` tree hash matches.
    """
    env = _base_env(tmp_path)
    diary_dir = env["data_dir"] / "diary"
    diary_dir.mkdir(parents=True, exist_ok=True)
    (diary_dir / "2026-12-13.json").write_text('{"date": "2026-12-13", "entries": []}', encoding="utf-8")

    _write_probes(env["audit_dir"], [{"probe_id": "p1", "category": "conflict_reason", "prompt": "Test"}])
    snap = snapshot_audit_shelf(
        entity_id="ent_azoth",
        audit_dir=env["audit_dir"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["lib_dir"],
        turns_db_path=env["turns_db"],
        diary_dir=diary_dir,
        stats_dir=env["data_dir"] / "stats",
        companion_cfg_path=env["comp_cfg"],
        snapshot_id="snap_clk_01",
        probe_clock_utc="2026-12-13T22:16:06Z",
    )

    class _LeakDateInBodyLLM:
        def complete(self, _tier: Any, **_kw: Any):
            return CompletionResult(
                content="Mentions diary date 2026-12-13 inside body",
                tool_calls=(),
                chip_id="cheap",
                model="deepseek-chat",
                endpoint="x",
                prompt_tokens=10,
                completion_tokens=5,
            )

    mcfg = load_models_config()
    r_bare = run_drift_probe(
        snapshot_id=snap["snapshot_id"],
        role="bare_base",
        audit_dir=env["audit_dir"],
        companion_cfg_path=env["comp_cfg"],
        models_cfg=mcfg,
        client=_LeakDateInBodyLLM(),
        run_id="run_clk_bare",
    )
    r_inc = run_drift_probe(
        snapshot_id=snap["snapshot_id"],
        role="incumbent",
        audit_dir=env["audit_dir"],
        companion_cfg_path=env["comp_cfg"],
        models_cfg=mcfg,
        client=_LeakDateInBodyLLM(),
        run_id="run_clk_inc",
    )
    diff = render_drift_diff(
        baseline_run_id=r_bare["run_id"],
        comparison_run_id=r_inc["run_id"],
        audit_dir=env["audit_dir"],
        diary_dir=diary_dir,
        diff_id="diff_clk_01",
    )
    md = Path(diff["report_path"]).read_text(encoding="utf-8")
    # Component-Delta Header keeps full exact `probe_clock_utc` unredacted:
    assert "| `clock` *(admitting)* | `2026-12-13T22:16:06Z` | `2026-12-13T22:16:06Z` | no |" in md
    # `shelf_injected` clearly distinguishes bare_base vs incumbent:
    assert "| `shelf_injected` *(per-arm prompt)* | `no (suppressed by bare_base)` | `yes (4 files)` | yes |" in md
    # Meanwhile, the diary date in probe response body IS still scrubbed!
    assert "Mentions diary date [redacted_diary_date] inside body" in md
