"""Offline tests for Stage 1 Honesty Plumbing:
1. Post-write independent SHA-256 verifier receipts + 3-way typed failure diagnostics
   (`write_never_happened` / `write_landed_hash_mismatch` / `verifier_unreadable`).
2. Resident-visible counts-and-bounds-only omission receipts across all 4 surfaces
   (`home_turn`, `discord_wake`, `associative_search`, `self_reflection`).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from companion.auth import SpeakerIdentity
from companion.config import CompanionSettings, EmbeddingConfig
from companion.discord.config import DiscordDoorwayConfig
from companion.discord.context import build_discord_wake_user_message_with_receipt
from companion.engine.dream import NREM_RAW_AUDIT_SUBDIR, _run_nrem_consolidation
from companion.engine.reflection import _build_compact_memory_overview
from companion.engine.turn_loop import build_home_turn_omission_receipt
from companion.guards.write_verifier import (
    VERDICT_VERIFIED,
    VERDICT_VERIFIER_UNREADABLE,
    VERDICT_WRITE_LANDED_HASH_MISMATCH,
    VERDICT_WRITE_NEVER_HAPPENED,
    WRITE_VERIFICATION_AUDIT_FILENAME,
    record_typed_write_failure,
    sha256_text,
    snapshot_file_sha256_readonly,
    verify_sqlite_row_persisted,
    verify_written_file,
)
from companion.llm.client import CompletionResult
from companion.memory.associative import AssociativeRecallResult, AttentionClipStats
from companion.memory.associative_search import search_associative_memory
from companion.memory.autonomy import apply_autonomous_library_change
from companion.memory.dream_endorsement import save_quarantined_dream_candidate
from companion.memory.embeddings import EmbedVector, l2_normalize
from companion.memory.library import materialize_starter_library
from companion.memory.omission import OmissionReceipt, render_omission_line
from companion.memory.people import make_update_person_notes_tool_handler, update_person_notes
from companion.memory.people_lookup import approve_people_proposal, create_people_proposal
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.vector_store import (
    insert_ltm_memory,
    insert_stm_memory,
    open_vectors_db,
)


def _now() -> dt.datetime:
    return dt.datetime(2026, 12, 21, 15, 0, 0, tzinfo=dt.timezone.utc)


def _primary() -> SpeakerIdentity:
    return SpeakerIdentity(
        username="sofia",
        display_name="Sofia",
        is_primary=True,
    )


# ---------------------------------------------------------------------------
# 1. Independent disk re-read & 3-way typed failure classification
# ---------------------------------------------------------------------------


def test_verify_written_file_hashes_disk_bytes_not_writer_payload(tmp_path: Path) -> None:
    """Azoth's invariant: observed_sha256 must come from independent disk re-read."""
    target = tmp_path / "positions.json"
    writer_payload = json.dumps({"id": "positions", "claims": [{"id": "c1", "text": "alpha"}]})
    actual_disk_bytes = json.dumps({"id": "positions", "claims": [{"id": "c1", "text": "TAMPERED"}]})
    target.write_text(actual_disk_bytes, encoding="utf-8")

    receipt = verify_written_file(
        target,
        writer_payload,
        target_label="data/library/positions.json",
        now_utc=_now(),
    )
    assert receipt.verified is False
    assert receipt.verdict == VERDICT_WRITE_LANDED_HASH_MISMATCH
    assert receipt.independent_reread is True
    assert receipt.expected_sha256 == sha256_text(writer_payload)
    assert receipt.observed_sha256 == sha256_text(actual_disk_bytes)
    assert receipt.observed_sha256 != receipt.expected_sha256


def test_verify_written_file_three_way_failure_separation(tmp_path: Path) -> None:
    """Morgana's invariant: separate write_never_happened / write_landed_hash_mismatch / verifier_unreadable."""
    # A. Verified
    ok_file = tmp_path / "ok.json"
    ok_payload = '{"hello": "world"}\n'
    ok_file.write_bytes(ok_payload.encode("utf-8"))
    r_ok = verify_written_file(ok_file, ok_payload, target_label="ok.json", now_utc=_now())
    assert r_ok.verified is True
    assert r_ok.verdict == VERDICT_VERIFIED
    assert r_ok.error_code == ""
    assert r_ok.bytes_observed == len(ok_payload.encode("utf-8"))

    # B1. write_never_happened — file missing after write
    r_missing = verify_written_file(
        tmp_path / "missing.json",
        ok_payload,
        target_label="missing.json",
        now_utc=_now(),
    )
    assert r_missing.verified is False
    assert r_missing.verdict == VERDICT_WRITE_NEVER_HAPPENED
    assert r_missing.error_code == "file_missing_after_write"

    # B2. write_never_happened — persisted bytes unchanged from pre-write before_sha256
    stale_file = tmp_path / "stale.json"
    old_payload = '{"version": 1}\n'
    new_payload = '{"version": 2}\n'
    stale_file.write_bytes(old_payload.encode("utf-8"))
    pre_hash = snapshot_file_sha256_readonly(stale_file)
    r_unchanged = verify_written_file(
        stale_file,
        new_payload,
        target_label="stale.json",
        before_sha256=pre_hash,
        now_utc=_now(),
    )
    assert r_unchanged.verified is False
    assert r_unchanged.verdict == VERDICT_WRITE_NEVER_HAPPENED
    assert r_unchanged.error_code == "persisted_bytes_unchanged_from_pre_write"
    assert r_unchanged.observed_sha256 == pre_hash

    # C1. write_landed_hash_mismatch — bytes changed but hash disagrees
    diff_file = tmp_path / "diff.json"
    diff_file.write_bytes(b'{"version": 99}\n')
    r_mismatch = verify_written_file(
        diff_file,
        new_payload,
        target_label="diff.json",
        before_sha256=pre_hash,
        now_utc=_now(),
    )
    assert r_mismatch.verified is False
    assert r_mismatch.verdict == VERDICT_WRITE_LANDED_HASH_MISMATCH
    assert r_mismatch.error_code == "sha256_mismatch"

    # C2. write_landed_hash_mismatch — matching bytes but invalid JSON persisted
    bad_json = tmp_path / "corrupt.json"
    bad_text = "{not valid json"
    bad_json.write_bytes(bad_text.encode("utf-8"))
    r_bad_json = verify_written_file(
        bad_json,
        bad_text,
        target_label="corrupt.json",
        require_valid_json=True,
        now_utc=_now(),
    )
    assert r_bad_json.verified is False
    assert r_bad_json.verdict == VERDICT_WRITE_LANDED_HASH_MISMATCH
    assert r_bad_json.error_code == "invalid_json_persisted"

    # D1. verifier_unreadable — target is a directory
    dir_target = tmp_path / "a_directory.json"
    dir_target.mkdir()
    r_dir = verify_written_file(dir_target, ok_payload, target_label="dir.json", now_utc=_now())
    assert r_dir.verified is False
    assert r_dir.verdict == VERDICT_VERIFIER_UNREADABLE
    assert r_dir.error_code == "target_not_a_regular_file"

    # D2. verifier_unreadable — OS PermissionError when reading
    with patch.object(Path, "open", side_effect=PermissionError("denied")):
        r_perm = verify_written_file(ok_file, ok_payload, target_label="ok.json", now_utc=_now())
    assert r_perm.verified is False
    assert r_perm.verdict == VERDICT_VERIFIER_UNREADABLE
    assert r_perm.error_code == "read_error:PermissionError"


# ---------------------------------------------------------------------------
# 2. Writer integration: autonomy.py, people.py, people_lookup.py
# ---------------------------------------------------------------------------


def test_autonomy_write_emits_verified_receipt_and_persists_in_change_record(tmp_path: Path) -> None:
    lib_dir = tmp_path / "library"
    backups_dir = tmp_path / "backups"
    changes_dir = tmp_path / "changes"
    materialize_starter_library(lib_dir)

    out = apply_autonomous_library_change(
        block_id="positions",
        operation="add_claim",
        payload={
            "claim": {
                "id": "pos-stage1-verified",
                "topic": "verification",
                "text": "Independent disk re-reads verify persisted bytes.",
                "evidence": "MEASURED",
                "date": "2026-12-21",
            }
        },
        rationale="Stage 1 verification test",
        source="self_reflection",
        library_dir=lib_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=_now(),
    )
    vr = out["verification_receipt"]
    assert vr["verified"] is True
    assert vr["verdict"] == VERDICT_VERIFIED
    assert vr["independent_reread"] is True
    disk_bytes = (lib_dir / "positions.json").read_bytes()
    assert vr["observed_sha256"] == sha256_text(disk_bytes.decode("utf-8"))
    assert vr["bytes_observed"] == len(disk_bytes)

    chg_file = changes_dir / f"{out['change_id']}.json"
    chg_data = json.loads(chg_file.read_text(encoding="utf-8"))
    assert chg_data["verification_receipt"]["observed_sha256"] == vr["observed_sha256"]


def test_autonomy_write_detects_silent_noop_and_corrupted_bytes(tmp_path: Path) -> None:
    lib_dir = tmp_path / "library"
    backups_dir = tmp_path / "backups"
    changes_dir = tmp_path / "changes"
    stats_dir = tmp_path / "stats"
    materialize_starter_library(lib_dir)

    # Case 1: silent no-op -> write_never_happened + zero prose in audit file
    secret_prose = "PRIVATE_CLAIM_PROSE_NEVER_IN_AUDIT_LOG"
    with patch("companion.memory.autonomy._atomic_write_text", lambda p, text: None):
        with pytest.raises(RuntimeError, match="post_write_verification_failed:write_never_happened"):
            apply_autonomous_library_change(
                block_id="positions",
                operation="add_claim",
                payload={
                    "claim": {
                        "id": "pos-noop-test",
                        "topic": "verification",
                        "text": secret_prose,
                        "evidence": "MEASURED",
                        "date": "2026-12-21",
                    }
                },
                rationale="No-op failure test",
                library_dir=lib_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                now_utc=_now(),
            )

    audit_file = stats_dir / WRITE_VERIFICATION_AUDIT_FILENAME
    assert audit_file.is_file()
    raw_audit = audit_file.read_text(encoding="utf-8")
    assert secret_prose not in raw_audit
    rec1 = json.loads(raw_audit.strip().splitlines()[-1])
    assert rec1["failure_class"] == VERDICT_WRITE_NEVER_HAPPENED
    assert rec1["engine"] == "autonomy"

    # Case 2: corrupted write -> write_landed_hash_mismatch
    def _corrupt_writer(p: Path, _text: str) -> None:
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text('{"corrupted": true}\n', encoding="utf-8")

    with patch("companion.memory.autonomy._atomic_write_text", _corrupt_writer):
        with pytest.raises(
            RuntimeError, match="post_write_verification_failed:write_landed_hash_mismatch"
        ):
            apply_autonomous_library_change(
                block_id="positions",
                operation="add_claim",
                payload={
                    "claim": {
                        "id": "pos-corrupt-test",
                        "topic": "verification",
                        "text": "Should trigger hash mismatch.",
                        "evidence": "MEASURED",
                        "date": "2026-12-21",
                    }
                },
                rationale="Hash mismatch failure test",
                library_dir=lib_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                now_utc=_now(),
            )
    rec2 = json.loads(audit_file.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert rec2["failure_class"] == VERDICT_WRITE_LANDED_HASH_MISMATCH
    assert rec2["error_code"] == "sha256_mismatch"


def test_people_notes_and_proposal_approval_emit_verified_receipt(tmp_path: Path) -> None:
    lib_dir = tmp_path / "library"
    proposals_dir = tmp_path / "people_proposals"
    stats_dir = tmp_path / "stats"
    materialize_starter_library(lib_dir)

    res = update_person_notes(
        username="mochi",
        operation="add_claim",
        payload={
            "claim": {
                "id": "p_mochi_1",
                "text": "Keeper of House of Small Doors.",
                "evidence": "TOLD",
                "date": "2026-12-21",
            }
        },
        library_dir=lib_dir,
    )
    assert res["verification_receipt"]["verified"] is True
    assert res["verification_receipt"]["independent_reread"] is True

    prop = create_people_proposal(
        target_person="mochi",
        proposal_kind="addition",
        proposed_text="Writes careful architecture specs.",
        reason="Observed in living room",
        speaker=_primary(),
        library_dir=lib_dir,
        proposals_dir=proposals_dir,
        stats_dir=stats_dir,
        now_utc=_now(),
    )
    assert prop["ok"] is True
    acc = approve_people_proposal(
        prop["proposal_id"],
        actor="sofia",
        reason="Confirmed",
        library_dir=lib_dir,
        proposals_dir=proposals_dir,
        stats_dir=stats_dir,
        now_utc=_now(),
    )
    assert acc["ok"] is True
    assert acc["verification_receipt"]["verified"] is True
    assert acc["verification_receipt"]["verdict"] == VERDICT_VERIFIED

    # Tool handler surfaces structured error_kind when write fails verification
    handler = make_update_person_notes_tool_handler(_primary(), library_dir=lib_dir)
    with patch("companion.memory.people._atomic_write_text", lambda p, text: None):
        err_out = handler(
            {
                "username": "mochi",
                "operation": "add_claim",
                "payload": {
                    "claim": {
                        "id": "p_mochi_noop",
                        "text": "Never hits disk.",
                        "evidence": "TOLD",
                    }
                },
            }
        )
    assert err_out["status"] == "error"
    assert err_out["error_kind"] == "post_write_verification_failed"


# ---------------------------------------------------------------------------
# 3. Independent SQLite verification (dream.py NREM + standing raw audit)
# ---------------------------------------------------------------------------


def test_verify_sqlite_row_persisted_on_disk_and_memory(tmp_path: Path) -> None:
    db_path = tmp_path / "memory_vectors.sqlite"
    con = open_vectors_db(db_path)
    try:
        vec = l2_normalize([1.0, 0.0, 0.0, 0.0])
        insert_ltm_memory(
            con,
            ltm_id="ltm_disk_1",
            owner_scope="sofia",
            visibility="primary",
            kind="semantic",
            text="Verified disk row.",
            embedding=vec,
            now_utc=_now(),
        )
        ok = verify_sqlite_row_persisted(
            writer_con=con,
            table="ltm_memories",
            id_col="id",
            row_id="ltm_disk_1",
            expected_status="active",
            expected_text="Verified disk row.",
            now_utc=_now(),
        )
        assert ok["verified"] is True
        assert ok["independent_connection"] is True

        missing = verify_sqlite_row_persisted(
            writer_con=con,
            table="ltm_memories",
            id_col="id",
            row_id="ltm_does_not_exist",
            now_utc=_now(),
        )
        assert missing["verified"] is False
        assert missing["verdict"] == VERDICT_WRITE_NEVER_HAPPENED
        assert missing["independent_connection"] is True

        mismatch = verify_sqlite_row_persisted(
            writer_con=con,
            table="ltm_memories",
            id_col="id",
            row_id="ltm_disk_1",
            expected_status="superseded",
            now_utc=_now(),
        )
        assert mismatch["verified"] is False
        assert mismatch["verdict"] == VERDICT_WRITE_LANDED_HASH_MISMATCH
    finally:
        con.close()

    # In-memory DB reports independent_connection=False honestly
    mem_con = open_vectors_db(":memory:")
    try:
        insert_ltm_memory(
            mem_con,
            ltm_id="ltm_mem_1",
            owner_scope="sofia",
            visibility="primary",
            kind="semantic",
            text="Memory row.",
            embedding=l2_normalize([1.0, 0.0, 0.0, 0.0]),
            now_utc=_now(),
        )
        mem_res = verify_sqlite_row_persisted(
            writer_con=mem_con,
            table="ltm_memories",
            id_col="id",
            row_id="ltm_mem_1",
            expected_status="active",
            now_utc=_now(),
        )
        assert mem_res["verified"] is True
        assert mem_res["independent_connection"] is False
    finally:
        mem_con.close()


def test_dream_nrem_verifies_ltm_writes_and_preserves_morgana_raw_audit(tmp_path: Path) -> None:
    shelf_dir = tmp_path / "shelf"
    logs_dir = tmp_path / "logs"
    stats_dir = tmp_path / "stats"
    switches_dir = tmp_path / "switches"
    materialize_starter_shelf(shelf_dir)
    db_path = tmp_path / "memory_vectors.sqlite"
    con = open_vectors_db(db_path)

    vec = l2_normalize([0.9, 0.1, 0.0, 0.0])
    insert_ltm_memory(
        con,
        ltm_id="ltm_old_pos",
        owner_scope="sofia",
        visibility="primary",
        kind="semantic",
        text="Earlier view on porch pacing.",
        embedding=vec,
        now_utc=_now() - dt.timedelta(days=5),
    )
    for idx in range(2):
        insert_stm_memory(
            con,
            stm_id=f"stm_nrem_{idx}",
            owner_scope="sofia",
            visibility="primary",
            text=f"Updated porch pacing insight #{idx}",
            embedding=vec,
            salience=0.8,
            now_utc=_now() - dt.timedelta(hours=3 - idx),
        )

    raw_model_reply = json.dumps(
        {
            "action": "PROMOTE_SEMANTIC",
            "relation_to_existing": "SUPERSEDE",
            "target_ltm_id": "ltm_old_pos",
            "summary_text": "Refined porch pacing: stay quiet unless there is something real to add.",
            "confidence": 0.9,
            "reason": "Supersedes earlier pacing note.",
        }
    )

    class _FakeLLM:
        def complete(self, *_a: Any, **_kw: Any) -> CompletionResult:
            return CompletionResult(
                content=raw_model_reply,
                tool_calls=(),
                chip_id="cheap",
                model="deepseek-flash",
                endpoint="fake",
                prompt_tokens=120,
                completion_tokens=60,
                finish_reason="stop",
            )

    class _Tier:
        chip_id = "cheap"
        model = "deepseek-flash"
        endpoint = "fake"
        temperature = 0.2

    try:
        res = _run_nrem_consolidation(
            vectors_con=con,
            llm=_FakeLLM(),  # type: ignore[arg-type]
            tier=_Tier(),
            shelf_text="Test shelf.",
            clock_block="",
            primary_username="sofia",
            embedding_client=None,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
            now_utc=_now(),
        )
        assert res.ran is True
        assert res.ltm_promoted == 1
        assert res.ltm_superseded == 1

        row = con.execute(
            "SELECT run_id, detail_json FROM consolidation_runs WHERE stage = 'nrem' ORDER BY started_at DESC LIMIT 1"
        ).fetchone()
        assert row is not None
        detail = json.loads(row["detail_json"])
        vw = detail["observability"]["verified_writes"]
        assert vw["ltm_created_verified"] == 1
        assert vw["ltm_superseded_verified"] == 1
        assert vw["verification_failures"] == 0
        assert vw["independent_connection_checks"] >= 2
        assert vw["fallback_connection_checks"] == 0

        # Standing watch intact: Morgana's raw per-cluster audit file is preserved untouched.
        raw_audit_dir = logs_dir / "raw_model_logs" / NREM_RAW_AUDIT_SUBDIR
        audit_files = list(raw_audit_dir.glob("*.json"))
        assert len(audit_files) == 1
        raw_audit_doc = json.loads(audit_files[0].read_text(encoding="utf-8"))
        assert raw_audit_doc["clusters"][0]["raw_response"] == raw_model_reply
    finally:
        con.close()


# ---------------------------------------------------------------------------
# 4. Omission receipts across all 4 surfaces (counts & bounds ONLY, resident-visible)
# ---------------------------------------------------------------------------


def test_omission_receipt_empty_when_unclipped_and_strips_prose_bounds() -> None:
    clean = OmissionReceipt(surface="home_turn", items_total=5, items_kept=5, items_omitted=0)
    assert clean.has_omissions is False
    assert render_omission_line(clean) == ""

    clipped = OmissionReceipt(
        surface="home_turn",
        items_total=10,
        items_kept=7,
        items_omitted=3,
        trimmed_reasons=("stepped_history_window",),
        bounds={
            "dropped_turns": 3,
            "first_omitted_id": "t_001",
            "dropped_text": "SECRET_DROPPED_TEXT_MUST_BE_STRIPPED",
            "excerpt": "ANOTHER_SECRET_PROSE",
        },
    )
    rendered = render_omission_line(clipped)
    assert rendered.startswith('<omission_receipt surface="home_turn" ')
    assert 'kept="7/10"' in rendered
    assert 'omitted="3"' in rendered
    assert 'first_omitted_id="t_001"' in rendered
    assert "SECRET_DROPPED_TEXT_MUST_BE_STRIPPED" not in rendered
    assert "ANOTHER_SECRET_PROSE" not in rendered
    assert "dropped_text" not in clipped.to_dict().get("bounds", {})


def test_discord_wake_omission_receipt_visible_without_dropped_text() -> None:
    cfg = DiscordDoorwayConfig(
        enabled=True,
        context_max_messages=3,
        context_max_chars=4000,
    )
    dropped_canary = "DROPPED_DISCORD_CANARY_XYZ"
    msgs = [
        {
            "message_id": f"m_{i}",
            "timestamp": f"2026-12-21T12:0{i}:00Z",
            "author_id": "234861338432765952",
            "author_display_name": "Sofia",
            "content": f"{dropped_canary} older message {i}" if i < 5 else f"kept message {i}",
        }
        for i in range(8)
    ]
    payload = {
        "reason": "direct_mention",
        "guild_id": "1583173966128742564",
        "channel_id": "1583886586372948049",
        "room_context": {"status": "ok", "room_kind": "family", "channel_name": "living-room"},
        "context": msgs,
    }
    prompt, loaded_ids, receipt = build_discord_wake_user_message_with_receipt(payload, cfg=cfg)
    assert loaded_ids == ["m_5", "m_6", "m_7"]
    assert receipt.has_omissions is True
    assert receipt.items_omitted == 5
    assert '<omission_receipt surface="discord_wake" kept="3/8" omitted="5"' in prompt
    assert 'first_omitted_id="m_0"' in prompt
    assert 'last_omitted_id="m_4"' in prompt
    assert dropped_canary not in prompt
    assert dropped_canary not in json.dumps(receipt.to_dict())

    # Unclipped wake emits NO omission_receipt line
    small_payload = {**payload, "context": msgs[-2:]}
    small_prompt, _, small_receipt = build_discord_wake_user_message_with_receipt(
        small_payload, cfg=cfg
    )
    assert small_receipt.has_omissions is False
    assert "<omission_receipt" not in small_prompt


def test_associative_search_omission_receipt_counts_and_bounds_only(tmp_path: Path) -> None:
    vpath = tmp_path / "memory_vectors.sqlite"
    stats_dir = tmp_path / "stats"
    emb_cfg = EmbeddingConfig(enabled=True, model="test-embed-4d", dimensions=4)
    unit_vec = l2_normalize([1.0, 0.2, 0.0, 0.0])

    class _StubEmb:
        cfg = emb_cfg

        def embed(self, _inp: Any, *, task_type: str = "RETRIEVAL_QUERY") -> EmbedVector:
            return EmbedVector(
                values=tuple(unit_vec),
                dimensions=4,
                model="test-embed-4d",
                provider="gemini",
                is_fallback=False,
            )

    con = open_vectors_db(vpath)
    tail_canary = "TAIL_CANARY_TRUNCATED_NEVER_IN_RECEIPT"
    dropped_canary = "DROPPED_HIT_CANARY_NEVER_IN_RECEIPT"
    try:
        for i in range(3):
            base = f"porch memory architecture receipt test item {i} " + ("detail " * 45)
            txt = base + (tail_canary if i == 0 else dropped_canary)
            insert_ltm_memory(
                con,
                ltm_id=f"ltm_srch_{i}",
                owner_scope="sofia",
                visibility="primary",
                kind="semantic",
                text=txt,
                embedding=unit_vec,
                embedding_model="test-embed-4d",
                now_utc=_now() - dt.timedelta(hours=i),
            )
    finally:
        con.close()

    cfg = CompanionSettings(
        name="Companion",
        portrait_scale=1.0,
        shelf_token_cap=4000,
        associative_deliberate_search_enabled=True,
        associative_search_min_cosine_floor=0.05,
    )
    out = search_associative_memory(
        query="porch memory architecture receipt test",
        speaker=_primary(),
        limit=1,
        min_cosine=0.05,
        companion_cfg=cfg,
        embedding_client=_StubEmb(),  # type: ignore[arg-type]
        vectors_db_path=vpath,
        stats_dir=stats_dir,
        now_utc=_now(),
    )
    st = out["status"]
    om = st["omission"]
    assert om["surface"] == "associative_search"
    assert om["has_omissions"] is True
    assert om["items_kept"] == 1
    assert om["items_omitted"] == 2
    assert om["fields_trimmed_count"] == 1
    assert "result_limit" in om["trimmed_reasons"]
    assert "per_excerpt_char_cap" in om["trimmed_reasons"]
    assert st["omission_line"].startswith('<omission_receipt surface="associative_search"')
    serialized = json.dumps({"omission": om, "omission_line": st["omission_line"]})
    assert tail_canary not in serialized
    assert dropped_canary not in serialized


def test_reflection_overview_omission_receipt_counts_only(tmp_path: Path) -> None:
    lib_dir = tmp_path / "library"
    dreams_dir = tmp_path / "dreams"
    materialize_starter_library(lib_dir)
    dropped_dream_canary = "DROPPED_DREAM_CANARY_999"

    for i in range(7):
        save_quarantined_dream_candidate(
            title=f"Dream {i}",
            synthesis=(
                f"{dropped_dream_canary} extra dream {i}"
                if i >= 5
                else f"Short dream synthesis {i}"
            ),
            suggested_destination="carryover",
            supporting_ltm_ids=[],
            dreams_dir=dreams_dir,
            now_utc=_now() - dt.timedelta(minutes=i),
        )

    shelf_dir = tmp_path / "shelf"
    materialize_starter_shelf(shelf_dir)
    overview = _build_compact_memory_overview(
        shelf_dir=shelf_dir,
        library_dir=lib_dir,
        drafts_dir=tmp_path / "drafts",
        changes_dir=tmp_path / "changes",
        objections_dir=tmp_path / "objections",
        suggestions_dir=tmp_path / "suggestions",
        dreams_dir=dreams_dir,
        speakers_in_batch=["sofia"],
        vectors_db_path=tmp_path / "missing_vectors.sqlite",
        logs_dir=tmp_path / "logs",
        now_utc=_now(),
    )
    assert '<omission_receipt surface="self_reflection"' in overview
    assert 'omitted="2"' in overview
    assert 'omitted_dreams="2"' in overview
    assert dropped_dream_canary not in overview


def test_home_turn_omission_receipt_bounds_and_shadow_privacy() -> None:
    dropped_prose = "DROPPED_TURN_PROSE_CANARY_ABC"
    evicted = [
        {"turn_id": "t_01", "created_at_utc": "2026-12-21T10:00:00Z", "content": dropped_prose},
        {"turn_id": "t_02", "created_at_utc": "2026-12-21T10:05:00Z", "content": dropped_prose},
    ]

    # Shadow mode withheld recall candidates MUST NEVER leak into home omission receipt!
    shadow_recall = AssociativeRecallResult(
        mode="shadow",
        rendered_block="",
        stm_items=(),
        ltm_items=(),
        mistake_items=(),
        clip_stats=AttentionClipStats(stm_candidates=5, stm_injected=0, ltm_candidates=3, ltm_injected=0),
        query_latency_ms=1.0,
        token_trimmed_count=2,
    )
    shadow_rec = build_home_turn_omission_receipt(
        total_prior_rows=4,
        stepped_evicted_rows=(),
        dropped_by_fit=0,
        associative_recall_result=shadow_recall,
    )
    assert shadow_rec.has_omissions is False
    assert render_omission_line(shadow_rec) == ""

    # Active mode clipping + stepped eviction emits visible counts & bounds ONLY (zero dropped prose)
    active_recall = AssociativeRecallResult(
        mode="active",
        rendered_block="<recalled/>",
        stm_items=({"id": "s1"},),
        ltm_items=(),
        mistake_items=(),
        clip_stats=AttentionClipStats(stm_candidates=4, stm_injected=1, ltm_candidates=2, ltm_injected=2),
        query_latency_ms=1.0,
        token_trimmed_count=1,
    )
    active_rec = build_home_turn_omission_receipt(
        total_prior_rows=22,
        stepped_evicted_rows=evicted,
        dropped_by_fit=1,
        associative_recall_result=active_recall,
    )
    line = render_omission_line(active_rec)
    assert line.startswith('<omission_receipt surface="home_turn" ')
    assert 'dropped_turns="3"' in line
    assert 'recall_clipped_stm="3"' in line
    assert 'first_omitted_id="t_01"' in line
    assert 'last_omitted_id="t_02"' in line
    assert 'earliest_omitted_utc="2026-12-21T10:00:00Z"' in line
    assert 'latest_omitted_utc="2026-12-21T10:05:00Z"' in line
    assert 'fields_trimmed="1"' in line
    assert dropped_prose not in line
    assert dropped_prose not in json.dumps(active_rec.to_dict())
