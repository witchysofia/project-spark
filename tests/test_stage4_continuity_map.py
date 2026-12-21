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
    acknowledge_eviction_receipt,
    append_continuity_correction,
    assert_compaction_source_allowed,
    assert_egress_safe,
    build_continuity_map,
    build_pointer_row,
    build_verified_quote_row,
    list_eviction_receipts,
    read_continuity_corrections,
    read_eviction_receipt,
    record_compaction_telemetry,
    record_eviction_delivery,
    record_eviction_receipt,
    render_eviction_map_line,
    resolve_eviction_receipt_with_corrections,
    revert_continuity_correction,
    sanitize_compaction_inputs,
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
    assert cmap["counts"] == {"total_rows": 2, "pointer_rows": 2, "verified_quote_rows": 0}
    assert cmap["provenance"]["contains_generated_prose"] is False
    assert "Brief optional map orientation note." not in json.dumps(cmap["provenance"])
    assert cmap["generated_notes"] == {
        "generated": True,
        "outside_provenance": True,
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
