"""Offline tests for Stage 4 v1: Compaction-as-Map & Continuity Repair.

Covers:
1. Pointer-only default rows, deterministic provenance, generated prose outside provenance.
2. Verbatim quotes ONLY for commitments/refusals/positions verified against stored turns.sqlite.
3. Durable Stage-1-verified eviction receipts, user/assistant split, any_user_turn_dropped,
   Stage 1 omission reason vocabulary, explicit topics_status="unknown", live registry recovery
   tools, live recomputation of ages/spans, and `source_gone` sentinel after TTL or deletion.
4. Block 3 delivery (zero tokens when uncompacted, delivery recording, unacknowledged persistence,
   `compaction:none` vs `compaction:delivered` vs `compaction:render_failed` telemetry).
5. Append-only corrections, side-by-side contested flag, verified-only overwrite of `unknown`,
   correction reader, and owner-enforced Stage-1-verified revert.
6. Hard privacy code-path exclusion (diary, letters/mailbox, confidences, credentials, cosmology,
   scratchpad, .env) across inputs, rows, and prompt egress + zero forbidden imports.
7. `_CANONICAL_HAS_DUE_ROW` full coverage assertion & `active_tools` default exact 54 proof.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

import pytest

from companion.engine.pulse import _CANONICAL_HAS_DUE_ROW, PulseExitReason
from companion.guards.db import create_session, create_turn, delete_session, open_turns_db
from companion.guards.tool_manifest import generate_home_chat_manifest
from companion.guards.write_verifier import snapshot_file_sha256_readonly
from companion.memory.continuity_map import (
    COMPACTION_TELEMETRY_FILENAME,
    CONTINUITY_MAPS_SUBDIR,
    DEFAULT_MAX_UNACKED_DELIVERIES,
    acknowledge_eviction_receipt,
    append_continuity_correction,
    assert_compaction_source_allowed,
    assert_egress_safe,
    build_continuity_map,
    build_pointer_row,
    build_verified_quote_row,
    clear_last_compaction_telemetry_error,
    get_last_compaction_telemetry_error,
    list_eviction_receipts,
    read_continuity_corrections,
    read_eviction_receipt,
    record_compaction_telemetry,
    record_eviction_delivery,
    record_eviction_receipt,
    render_continuity_map_generated_notes,
    render_eviction_map_line,
    resolve_eviction_receipt_with_corrections,
    revert_continuity_correction,
    sanitize_compaction_inputs,
    should_deliver_eviction_receipt,
    verify_continuity_map_quotes,
    verify_quote_row_against_store,
)


def _seed_session_turns(
    turns_db: Path,
    *,
    session_id: str = "sess_stage4",
    base_utc: dt.datetime,
    specs: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    con = open_turns_db(turns_db)
    rows: list[dict[str, Any]] = []
    try:
        create_session(con, session_id=session_id, title="Stage 4 Test", owner_username="sofia")
        for idx, (role, content) in enumerate(specs):
            t = base_utc + dt.timedelta(minutes=idx * 5)
            ep = t.timestamp()
            row = create_turn(
                con,
                session_id=session_id,
                role=role,
                status="done",
                content=content,
                started_at=ep,
                finished_at=ep,
                created_at_utc=t.strftime("%Y-%m-%dT%H:%M:%SZ"),
                speaker_username_at_turn="sofia" if role == "user" else "azoth",
            )
            rows.append(row)
    finally:
        con.close()
    return rows


# ---------------------------------------------------------------------------
# 1. Pointer-Only Default Rows & Generated Prose Strictly Outside Provenance
# ---------------------------------------------------------------------------


def test_pointer_only_default_rows_and_generated_prose_outside_provenance() -> None:
    t0 = dt.datetime(2026, 12, 21, 18, 0, 0, tzinfo=dt.timezone.utc)
    p1 = build_pointer_row(
        source_kind="turn",
        source_ref={"session_id": "sess_1", "turn_id": "turn_101"},
        timestamp_utc=t0,
        counts={"chars": 42},
    )
    p2 = build_pointer_row(
        source_kind="claim",
        source_ref={"file_path": "data/library/positions.json", "claim_id": "pos_7"},
        timestamp_utc=t0,
        counts={"revisions": 1},
    )
    assert p1["row_kind"] == "pointer"
    assert p1["is_quote"] is False
    assert p1["provenance"]["deterministic"] is True
    assert p2["source_kind"] == "claim"

    cmap = build_continuity_map(
        session_id="sess_1",
        rows=[p1, p2],
        generated_prose="Brief optional map orientation note.",
        now_utc=t0,
    )
    assert cmap["map_role"] == "pointer_layer_over_intact_record"
    assert cmap["counts"] == {
        "total_rows": 2,
        "pointer_rows": 2,
        "verified_quote_rows": 0,
        "rechecked_quote_rows": 0,
    }
    assert cmap["provenance"]["contains_generated_prose"] is False
    assert "Brief optional map orientation note." not in json.dumps(cmap["provenance"])
    assert cmap["generated_notes"] == {
        "generated": True,
        "outside_provenance": True,
        "egress_checked": True,
        "text": "Brief optional map orientation note.",
    }


# ---------------------------------------------------------------------------
# 2. Verbatim Quote Verification At Write Time (Commitments/Refusals/Positions)
# ---------------------------------------------------------------------------


def test_verbatim_quotes_verified_against_stored_turn_and_paraphrases_refused(tmp_path: Path) -> None:
    turns_db = tmp_path / "turns.sqlite"
    t0 = dt.datetime(2026, 12, 21, 19, 0, 0, tzinfo=dt.timezone.utc)
    rows = _seed_session_turns(
        turns_db,
        base_utc=t0,
        specs=[
            ("user", "I will not turn Stage 2 on sight unseen."),
            ("assistant", "Understood: Stage 2 stays off until you inspect the output."),
        ],
    )
    user_tid = rows[0]["turn_id"]

    # Exact verbatim substring succeeds for refusal/commitment/position.
    qrow = build_verified_quote_row(
        commitment_kind="refusal",
        turn_id=user_tid,
        quote_text="I will not turn Stage 2 on sight unseen.",
        turns_db_path=turns_db,
    )
    assert qrow["row_kind"] == "quote"
    assert qrow["is_quote"] is True
    assert qrow["quote_verified_at_write"] is True
    assert qrow["never_paraphrase"] is True
    assert qrow["provenance"]["verified_substring"] is True
    assert qrow["provenance"]["quote_sha256"]
    assert qrow["provenance"]["source_turn_sha256"]

    # Paraphrase MUST be refused loudly!
    with pytest.raises(ValueError, match="quote_not_verbatim_substring_of_stored_turn"):
        build_verified_quote_row(
            commitment_kind="refusal",
            turn_id=user_tid,
            quote_text="Sofia refuses to enable Stage 2 without looking first.",
            turns_db_path=turns_db,
        )

    # Non-commitment/refusal/position kinds MUST be refused!
    with pytest.raises(ValueError, match="verbatim quote allowed only for"):
        build_verified_quote_row(
            commitment_kind="casual_summary",
            turn_id=user_tid,
            quote_text="Stage 2",
            turns_db_path=turns_db,
        )


# ---------------------------------------------------------------------------
# 3. Durable Eviction Receipts, Live Recomputation, Live Registry & `source_gone`
# ---------------------------------------------------------------------------


def test_eviction_receipt_durable_verified_recomputed_and_source_gone_sentinel(
    tmp_path: Path,
) -> None:
    turns_db = tmp_path / "turns.sqlite"
    stats_dir = tmp_path / "stats"
    logs_dir = tmp_path / "logs"
    t0 = dt.datetime(2026, 12, 21, 10, 0, 0, tzinfo=dt.timezone.utc)
    prose_canary = "PRIVATE_DROPPED_MESSAGE_TEXT_SHOULD_NEVER_APPEAR_9988"

    rows = _seed_session_turns(
        turns_db,
        session_id="sess_evict_1",
        base_utc=t0,
        specs=[
            ("user", f"First message with {prose_canary}"),
            ("assistant", "First reply."),
            ("assistant", "Follow-up assistant note."),
        ],
    )

    rec = record_eviction_receipt(
        session_id="sess_evict_1",
        dropped_rows=rows,
        stepped_evicted_count=2,
        dropped_by_fit=1,
        live_tool_names=["read_session_turns", "search_library"],  # search_archive NOT mounted!
        ttl_seconds=3600,
        turns_db_path=turns_db,
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        now_utc=t0 + dt.timedelta(minutes=20),
    )
    rid = rec["receipt_id"]
    assert rec["durable_archived"] is True
    assert rec["dropped_turns"] == 3
    assert rec["dropped_user_turns"] == 1
    assert rec["dropped_assistant_turns"] == 2
    assert rec["any_user_turn_dropped"] is True
    assert rec["eviction_reason"] == "stepped_history_window+context_window_fit"
    assert rec["first_dropped_turn_id"] == rows[0]["turn_id"]
    assert rec["last_dropped_turn_id"] == rows[-1]["turn_id"]
    assert rec["topics_status"] == "unknown"
    assert rec["topics"] == []
    assert rec["source_status"] == "resolvable"
    # Live registry intersection: ONLY `read_session_turns` advertised (`search_archive` excluded!).
    assert rec["recovery_tools"] == ["read_session_turns"]
    assert rec["verification"]["verified"] is True
    assert rec["post_write_sha256"]

    # Assistant-only drop sets `any_user_turn_dropped=False` and accepts pre-existing metadata topics.
    rec_asst = record_eviction_receipt(
        session_id="sess_evict_1",
        dropped_rows=rows[1:],
        stepped_evicted_count=2,
        live_tool_names=["read_session_turns", "search_archive"],
        existing_metadata_topics=["stage4_planning"],
        turns_db_path=turns_db,
        stats_dir=stats_dir,
        now_utc=t0 + dt.timedelta(minutes=21),
    )
    assert rec_asst["any_user_turn_dropped"] is False
    assert rec_asst["dropped_user_turns"] == 0
    assert rec_asst["dropped_assistant_turns"] == 2
    assert rec_asst["topics_status"] == "metadata_present"
    assert rec_asst["topics"] == ["stage4_planning"]
    assert rec_asst["recovery_tools"] == ["read_session_turns", "search_archive"]

    # Live recomputation on read: age grows; past TTL triggers `source_gone` and clears recovery_tools!
    r_mid = read_eviction_receipt(
        rid,
        stats_dir=stats_dir,
        live_tool_names=["read_session_turns"],
        turns_db_path=turns_db,
        now_utc=t0 + dt.timedelta(minutes=50),
    )
    assert r_mid is not None
    assert r_mid["age_seconds"] == 1800
    assert r_mid["span_seconds"] == 600
    assert r_mid["source_status"] == "resolvable"

    r_ttl_expired = read_eviction_receipt(
        rid,
        stats_dir=stats_dir,
        live_tool_names=["read_session_turns", "search_archive"],
        turns_db_path=turns_db,
        now_utc=t0 + dt.timedelta(hours=3),
    )
    assert r_ttl_expired is not None
    assert r_ttl_expired["source_status"] == "source_gone"
    assert r_ttl_expired["recovery_tools"] == []

    # Deleting source session from turns.sqlite also triggers `source_gone` immediately!
    con = open_turns_db(turns_db)
    try:
        delete_session(con, "sess_evict_1")
    finally:
        con.close()
    r_deleted = read_eviction_receipt(
        rid,
        stats_dir=stats_dir,
        live_tool_names=["read_session_turns", "search_archive"],
        turns_db_path=turns_db,
        now_utc=t0 + dt.timedelta(minutes=25),
    )
    assert r_deleted is not None
    assert r_deleted["source_status"] == "source_gone"
    assert r_deleted["recovery_tools"] == []

    # Zero dropped prose canary on disk or in rendered Block 3 line!
    rfile = stats_dir / CONTINUITY_MAPS_SUBDIR / f"{rid}.json"
    assert prose_canary not in rfile.read_text(encoding="utf-8")
    rendered = render_eviction_map_line(r_deleted)
    assert prose_canary not in rendered
    assert 'source_status="source_gone"' in rendered
    assert 'recovery_tools="none"' in rendered
    assert 'topics_status="unknown"' in rendered


# ---------------------------------------------------------------------------
# 4. Block 3 Delivery, Unacknowledged Persistence & Machine Telemetry
# ---------------------------------------------------------------------------


def test_block3_delivery_zero_tokens_when_uncompacted_and_telemetry_distinction(
    tmp_path: Path,
) -> None:
    stats_dir = tmp_path / "stats"
    logs_dir = tmp_path / "logs"
    t0 = dt.datetime(2026, 12, 21, 12, 0, 0, tzinfo=dt.timezone.utc)

    # Zero tokens when no compaction occurred.
    assert render_eviction_map_line(None) == ""
    assert render_eviction_map_line({"dropped_turns": 0}) == ""

    # Machine telemetry distinguishes compaction:none vs compaction:delivered vs compaction:render_failed.
    record_compaction_telemetry(
        status="compaction:none",
        session_id="sess_clean",
        turn_id="turn_1",
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        now_utc=t0,
    )
    rec = record_eviction_receipt(
        session_id="sess_clean",
        dropped_rows=[{"turn_id": "t_old", "role": "user", "created_at_utc": "2026-12-21T11:00:00Z"}],
        stepped_evicted_count=1,
        live_tool_names=["read_session_turns"],
        stats_dir=stats_dir,
        now_utc=t0,
    )
    record_eviction_delivery(rec["receipt_id"], turn_id="turn_2", stats_dir=stats_dir, now_utc=t0)
    record_compaction_telemetry(
        status="compaction:delivered",
        session_id="sess_clean",
        turn_id="turn_2",
        receipt_ids=[rec["receipt_id"]],
        dropped_turns=1,
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        now_utc=t0,
    )
    record_compaction_telemetry(
        status="compaction:render_failed",
        session_id="sess_clean",
        turn_id="turn_3",
        error_code="SimulatedRenderError",
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        now_utc=t0,
    )

    tlines = [
        json.loads(ln)
        for ln in (stats_dir / COMPACTION_TELEMETRY_FILENAME).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert [x["status"] for x in tlines] == [
        "compaction:none",
        "compaction:delivered",
        "compaction:render_failed",
    ]
    assert tlines[2]["error_code"] == "SimulatedRenderError"

    # Receipt persists unacknowledged until acknowledged; delivery turn_id recorded durably.
    unack = list_eviction_receipts(session_id="sess_clean", unacknowledged_only=True, stats_dir=stats_dir)
    assert len(unack) == 1
    assert unack[0]["delivered_in_turn_ids"] == ["turn_2"]
    acknowledge_eviction_receipt(rec["receipt_id"], stats_dir=stats_dir, now_utc=t0)
    assert list_eviction_receipts(session_id="sess_clean", unacknowledged_only=True, stats_dir=stats_dir) == []


# ---------------------------------------------------------------------------
# 5. Append-Only Corrections, Contested Side-by-Side, Verified Unknown & Revert
# ---------------------------------------------------------------------------


def test_append_only_corrections_verified_unknown_and_owner_revert_authority(
    tmp_path: Path,
) -> None:
    turns_db = tmp_path / "turns.sqlite"
    stats_dir = tmp_path / "stats"
    t0 = dt.datetime(2026, 12, 21, 14, 0, 0, tzinfo=dt.timezone.utc)
    rows = _seed_session_turns(
        turns_db,
        session_id="sess_corr",
        base_utc=t0,
        specs=[("user", "We discussed Stage 4 eviction maps.")],
    )

    rec = record_eviction_receipt(
        session_id="sess_corr",
        dropped_rows=rows,
        stepped_evicted_count=1,
        live_tool_names=["read_session_turns"],
        turns_db_path=turns_db,
        stats_dir=stats_dir,
        now_utc=t0,
    )
    rid = rec["receipt_id"]
    orig_path = stats_dir / CONTINUITY_MAPS_SUBDIR / f"{rid}.json"
    orig_sha_before = snapshot_file_sha256_readonly(orig_path)

    # 1. Contest correction attaches side-by-side `contested=True` without mutating original!
    c_contest = append_continuity_correction(
        target_receipt_id=rid,
        correction_kind="contest",
        actor_role="resident",
        record_owner="resident",
        note_code="resident_disputes_scope",
        stats_dir=stats_dir,
        now_utc=t0 + dt.timedelta(minutes=2),
    )
    assert snapshot_file_sha256_readonly(orig_path) == orig_sha_before
    resolved1 = resolve_eviction_receipt_with_corrections(rid, stats_dir=stats_dir, now_utc=t0 + dt.timedelta(minutes=2))
    assert resolved1 is not None
    assert resolved1["contested"] is True
    assert resolved1["topics_status"] == "unknown"
    assert 'contested="true"' in render_eviction_map_line(resolved1)

    # 2. Overwriting `unknown` WITHOUT verified answer MUST fail!
    with pytest.raises(ValueError, match="unknown_overwrite_requires_verified_answer"):
        append_continuity_correction(
            target_receipt_id=rid,
            correction_kind="verify_unknown",
            actor_role="resident",
            record_owner="resident",
            verified_topics=["guessed_topic"],
            stats_dir=stats_dir,
        )

    # 3. Overwriting `unknown` WITH verified stored turn succeeds and resolves via correction reader!
    c_ver = append_continuity_correction(
        target_receipt_id=rid,
        correction_kind="verify_unknown",
        actor_role="primary_human",
        record_owner="primary_human",
        verified_topics=["stage4_eviction_maps"],
        verified_source_turn_id=rows[0]["turn_id"],
        turns_db_path=turns_db,
        stats_dir=stats_dir,
        now_utc=t0 + dt.timedelta(minutes=3),
    )
    resolved2 = resolve_eviction_receipt_with_corrections(rid, stats_dir=stats_dir, now_utc=t0 + dt.timedelta(minutes=3))
    assert resolved2 is not None
    assert resolved2["original_topics_status"] == "unknown"
    assert resolved2["topics_status"] == "verified_by_correction"
    assert resolved2["topics"] == ["stage4_eviction_maps"]
    assert snapshot_file_sha256_readonly(orig_path) == orig_sha_before

    # 4. Revert authority strictly enforced: cross-owner revert REFUSED!
    with pytest.raises(PermissionError, match="revert_authority_refused"):
        revert_continuity_correction(
            c_contest["correction_id"],
            actor_role="primary_human",  # Sofia cannot revert resident's own record!
            stats_dir=stats_dir,
        )
    with pytest.raises(PermissionError, match="revert_authority_refused"):
        revert_continuity_correction(
            c_ver["correction_id"],
            actor_role="resident",  # Resident cannot revert Sofia's own words!
            stats_dir=stats_dir,
        )

    # Rightful owners revert with Stage 1 verified restore!
    rev_res = revert_continuity_correction(
        c_contest["correction_id"],
        actor_role="resident",
        reason_code="dispute_resolved",
        stats_dir=stats_dir,
        now_utc=t0 + dt.timedelta(minutes=4),
    )
    assert rev_res["restore_verification"]["verified"] is True
    assert rev_res["verification"]["verified"] is True

    corrs_after = read_continuity_corrections(target_receipt_id=rid, stats_dir=stats_dir)
    assert corrs_after["contested"] is False
    assert len(corrs_after["reverted_corrections"]) == 1
    assert len(corrs_after["active_corrections"]) == 1


# ---------------------------------------------------------------------------
# 6. Hard Privacy Code-Path Exclusion (Stores, Inputs, Egress & Static Imports)
# ---------------------------------------------------------------------------


def test_privacy_code_path_exclusion_blocks_all_forbidden_stores_and_imports() -> None:
    forbidden_samples = [
        "data/diary/2026-12-21.b64",
        "data/mailbox/inbox/letter_1.json",
        "data/letters/private.md",
        "data/confidences/note.json",
        "config/credentials.json",
        "data/library/cosmology.json",
        "data/scratchpad.json",
        ".env",
    ]
    for sample in forbidden_samples:
        with pytest.raises(PermissionError, match="compaction_forbidden_store"):
            assert_compaction_source_allowed(sample)
        with pytest.raises(PermissionError, match="compaction_forbidden_store"):
            build_pointer_row(
                source_kind="file",
                source_ref={"file_path": sample},
                timestamp_utc="2026-12-21T12:00:00Z",
            )
        with pytest.raises(PermissionError, match="compaction_egress_forbidden_store_refused"):
            assert_egress_safe(f'<eviction_map ref="{sample}" />')

    # Summarizer input filter strips forbidden stores before compaction sees them.
    allowed, excluded = sanitize_compaction_inputs(
        [
            {"source_path": "data/library/threads.json", "id": "ok_1"},
            {"source_path": "data/diary/2026-12-21.b64", "body": "secret"},
            {"store": "cosmology", "body": "private"},
            {"store": "scratchpad", "body": "private"},
            {"store": "mailbox", "body": "private"},
        ]
    )
    assert [a["id"] for a in allowed] == ["ok_1"]
    assert len(excluded) == 4

    # Static AST audit: continuity_map.py NEVER imports diary, mailbox, scratchpad, or cosmology!
    cm_path = Path(__file__).resolve().parent.parent / "companion" / "memory" / "continuity_map.py"
    tree = ast.parse(cm_path.read_text(encoding="utf-8"))
    imported_modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.append(node.module)
    for mod in imported_modules:
        for bad in ("diary", "mailbox", "scratchpad", "cosmology"):
            assert bad not in mod.lower(), f"Forbidden import {mod!r} found in continuity_map.py"


# ---------------------------------------------------------------------------
# 7. `_CANONICAL_HAS_DUE_ROW` Coverage & Merge-Neutrality (`active_tools == 54`)
# ---------------------------------------------------------------------------


def test_stage4_followup_unattributed_quote_recheck_egress_telemetry_fail_sha_revert_and_delivery_cap(
    tmp_path: Path,
) -> None:
    turns_db = tmp_path / "turns.sqlite"
    stats_dir = tmp_path / "stats"
    logs_dir = tmp_path / "logs"
    t0 = dt.datetime(2026, 12, 21, 20, 0, 0, tzinfo=dt.timezone.utc)
    rows = _seed_session_turns(
        turns_db,
        session_id="sess_s4_fu",
        base_utc=t0,
        specs=[("user", "I commit to keeping Stage 4 merge-neutral.")],
    )

    # 1. Eviction reason explicit `unattributed` when stepped & fit counts are absent (never guesses!).
    rec_unattr = record_eviction_receipt(
        session_id="sess_s4_fu",
        dropped_rows=rows,
        stepped_evicted_count=0,
        dropped_by_fit=0,
        live_tool_names=["read_session_turns"],
        turns_db_path=turns_db,
        stats_dir=stats_dir,
        now_utc=t0,
    )
    assert rec_unattr["eviction_reason"] == "unattributed"

    # 2. Quote row rechecked against stored turns.sqlite at map build & read; tampering fails loudly!
    qrow = build_verified_quote_row(
        commitment_kind="commitment",
        turn_id=rows[0]["turn_id"],
        quote_text="keeping Stage 4 merge-neutral",
        turns_db_path=turns_db,
    )
    cmap_ok = build_continuity_map(
        session_id="sess_s4_fu",
        rows=[qrow],
        generated_prose="Clean orientation note.",
        turns_db_path=turns_db,
        now_utc=t0,
    )
    assert cmap_ok["quote_recheck_at_build"] == "verified_against_store"
    assert cmap_ok["counts"]["rechecked_quote_rows"] == 1
    assert verify_continuity_map_quotes(cmap_ok, turns_db_path=turns_db)["quotes_verified"] == 1
    assert 'outside_provenance="true"' in render_continuity_map_generated_notes(cmap_ok)

    # Tamper stored turn content -> build & read recheck MUST refuse!
    con = open_turns_db(turns_db)
    try:
        con.execute(
            "UPDATE turns SET content = ? WHERE turn_id = ?",
            ("Completely altered stored turn text.", rows[0]["turn_id"]),
        )
        con.commit()
    finally:
        con.close()
    with pytest.raises(ValueError, match="quote_recheck_failed"):
        verify_quote_row_against_store(qrow, turns_db_path=turns_db)
    with pytest.raises(ValueError, match="quote_recheck_failed"):
        build_continuity_map(session_id="sess_s4_fu", rows=[qrow], turns_db_path=turns_db)
    with pytest.raises(ValueError, match="quote_recheck_failed"):
        verify_continuity_map_quotes(cmap_ok, turns_db_path=turns_db)

    # 3. `generated_notes` egress-checked before build/render (blocks forbidden store & secret!).
    with pytest.raises(PermissionError, match="compaction_egress_forbidden_store_refused"):
        build_continuity_map(
            session_id="sess_s4_fu",
            rows=[],
            generated_prose="See data/diary/2026-12-21.b64 for private entry.",
        )
    with pytest.raises(PermissionError, match="compaction_egress_secret_refused"):
        render_continuity_map_generated_notes(
            {"generated_notes": {"generated": True, "text": "Key is sk-or-v1-leakedtoken123"}}
        )

    # 4. Compaction telemetry append failure is visible typed state + error log (NOT swallowed!).
    clear_last_compaction_telemetry_error()
    bad_stats_dir = tmp_path / "stats_file_blocker"
    bad_stats_dir.write_text("not a directory", encoding="utf-8")
    t_fail = record_compaction_telemetry(
        status="compaction:none",
        session_id="sess_s4_fu",
        turn_id="turn_tfail",
        stats_dir=bad_stats_dir,
        logs_dir=logs_dir,
        now_utc=t0,
    )
    assert t_fail["telemetry_written"] is False
    assert t_fail["telemetry_error_code"].startswith("telemetry_append_failed:")
    last_err = get_last_compaction_telemetry_error()
    assert last_err is not None
    assert last_err["turn_id"] == "turn_tfail"
    assert (logs_dir / "companion.jsonl").is_file()
    assert "telemetry_append_failed" in (logs_dir / "companion.jsonl").read_text(encoding="utf-8")

    # 5. Revert compares current target SHA-256 to stored `target_receipt_sha256` and refuses mismatch!
    corr = append_continuity_correction(
        target_receipt_id=rec_unattr["receipt_id"],
        correction_kind="contest",
        actor_role="resident",
        record_owner="resident",
        stats_dir=stats_dir,
        now_utc=t0 + dt.timedelta(minutes=1),
    )
    target_file = stats_dir / CONTINUITY_MAPS_SUBDIR / f"{rec_unattr['receipt_id']}.json"
    tampered_obj = json.loads(target_file.read_text(encoding="utf-8"))
    tampered_obj["dropped_turns"] = 999  # mutate target on disk after correction recorded!
    target_file.write_text(json.dumps(tampered_obj, indent=2) + "\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="revert_target_sha256_mismatch"):
        revert_continuity_correction(
            corr["correction_id"],
            actor_role="resident",
            stats_dir=stats_dir,
        )

    # 6. Acknowledgment & bounded delivery cap: unacknowledged eviction stops after cap (3)
    # and stops immediately upon explicit acknowledge; contested reaches render!
    rec_cap = record_eviction_receipt(
        session_id="sess_cap",
        dropped_rows=[{"turn_id": "t_cap_1", "role": "user", "created_at_utc": "2026-12-21T19:00:00Z"}],
        stepped_evicted_count=1,
        live_tool_names=["read_session_turns"],
        stats_dir=stats_dir,
        now_utc=t0,
    )
    append_continuity_correction(
        target_receipt_id=rec_cap["receipt_id"],
        correction_kind="contest",
        actor_role="resident",
        record_owner="resident",
        stats_dir=stats_dir,
        now_utc=t0,
    )
    resolved_cap = resolve_eviction_receipt_with_corrections(rec_cap["receipt_id"], stats_dir=stats_dir)
    assert resolved_cap is not None
    assert 'contested="true"' in render_eviction_map_line(resolved_cap)

    for i in range(DEFAULT_MAX_UNACKED_DELIVERIES):
        cur = read_eviction_receipt(rec_cap["receipt_id"], stats_dir=stats_dir)
        assert should_deliver_eviction_receipt(cur)[0] is True
        record_eviction_delivery(rec_cap["receipt_id"], turn_id=f"turn_d_{i}", stats_dir=stats_dir)
    cur_after_cap = read_eviction_receipt(rec_cap["receipt_id"], stats_dir=stats_dir)
    assert should_deliver_eviction_receipt(cur_after_cap) == (False, "delivery_cap_reached")

    rec_ack = record_eviction_receipt(
        session_id="sess_ack",
        dropped_rows=[{"turn_id": "t_ack_1", "role": "user", "created_at_utc": "2026-12-21T19:00:00Z"}],
        stepped_evicted_count=1,
        stats_dir=stats_dir,
        now_utc=t0,
    )
    acknowledge_eviction_receipt(rec_ack["receipt_id"], stats_dir=stats_dir, now_utc=t0)
    assert should_deliver_eviction_receipt(read_eviction_receipt(rec_ack["receipt_id"], stats_dir=stats_dir)) == (
        False,
        "acknowledged",
    )


def test_canonical_has_due_row_full_coverage_and_active_tools_remains_54() -> None:
    assert set(_CANONICAL_HAS_DUE_ROW.keys()) == set(PulseExitReason)
    for r in PulseExitReason:
        assert isinstance(_CANONICAL_HAS_DUE_ROW[r], bool)

    saved_free = os.environ.pop("GEMINI_API_KEY_FREE", None)
    try:
        manifest = generate_home_chat_manifest(is_primary=True)
        names = [str(entry["tool_name"]) for entry in manifest["tools"]]
        assert manifest["tool_count"] == 54
        assert len(names) == 54
        for forbidden in (
            "inspect_continuity_map",
            "read_eviction_map",
            "file_continuity_correction",
            "revert_continuity_correction",
        ):
            assert forbidden not in names
    finally:
        if saved_free is not None:
            os.environ["GEMINI_API_KEY_FREE"] = saved_free
