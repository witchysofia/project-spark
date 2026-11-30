"""Tests for Commit 2: trust-boundary SQLite stores and fixed guard primitives."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from companion.guards.db import (
    OperationInterruptedError,
    SchemaError,
    arm_once,
    complete_turn,
    create_session,
    create_turn,
    finish,
    get_last_settled_emotion,
    get_outbound,
    list_lock_recoveries,
    make_approval_code,
    open_locks_db,
    open_ops_db,
    open_outbound_db,
    open_turns_db,
    queue_send,
    release_send,
    run_operation,
    verify_approval_code,
)
from companion.guards.dedupe import action_key, claim_once
from companion.guards.killswitch import OutboundOff
from companion.guards.receipts import assert_just_produced, record_receipt


def _write_outbound_cfg(path: Path, enabled: bool) -> Path:
    path.write_text(json.dumps({"enabled": enabled}), encoding="utf-8")
    return path


class TestSchemaGuards:
    @pytest.mark.parametrize(
        ("opener", "filename"),
        [
            (open_turns_db, "turns.sqlite"),
            (open_ops_db, "ops.sqlite"),
            (open_locks_db, "locks.sqlite"),
            (open_outbound_db, "outbound.sqlite"),
        ],
    )
    def test_schema_guard_rejects_injected_foreign_table(
        self, tmp_path: Path, opener, filename: str
    ) -> None:
        db_file = tmp_path / filename
        con = opener(db_file)
        # Confirm WAL mode is enabled on every trust-boundary store.
        mode = con.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"
        con.close()

        # Inject a foreign table (e.g., django_migrations or channel_messages).
        raw = sqlite3.connect(str(db_file))
        raw.execute("CREATE TABLE django_migrations (id INTEGER PRIMARY KEY)")
        raw.commit()
        raw.close()

        with pytest.raises(SchemaError, match="django_migrations"):
            opener(db_file)

    def test_turns_db_records_session_turns_and_last_emotion(
        self, tmp_path: Path
    ) -> None:
        con = open_turns_db(tmp_path / "turns.sqlite")
        try:
            sess = create_session(con, title="Midnight check-in")
            assert get_last_settled_emotion(con, sess["session_id"]) == "neutral"

            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                status="done",
                content="Are you awake?",
                started_at=100.0,
                finished_at=100.0,
            )
            pending = create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                status="pending",
                emotion="neutral",
                started_at=101.0,
            )
            complete_turn(
                con,
                pending["turn_id"],
                content="Always at this hour.",
                shadow_note="No memory needed.",
                emotion="smug",
                chip_id="cheap",
                model="gpt-4o-mini",
                endpoint="https://api.openai.com/v1/chat/completions",
                prompt_tokens=120,
                completion_tokens=12,
                finished_at=102.0,
            )
            assert get_last_settled_emotion(con, sess["session_id"]) == "smug"
        finally:
            con.close()


class TestAtomicOperations:
    def test_run_operation_returns_not_replayed_when_done(self, tmp_path: Path) -> None:
        con = open_ops_db(tmp_path / "ops.sqlite")
        try:
            calls = 0

            def work() -> dict[str, int]:
                nonlocal calls
                calls += 1
                return {"written": calls}

            first = run_operation(con, "promote:draft-01", work, detail="library/human.json")
            second = run_operation(con, "promote:draft-01", work, detail="library/human.json")

            assert first == {"written": 1}
            assert second["status"] == "not_replayed"
            assert second["prior"] == "done"
            assert calls == 1
        finally:
            con.close()

    def test_run_operation_raises_on_interrupted_running_state(
        self, tmp_path: Path
    ) -> None:
        con = open_ops_db(tmp_path / "ops.sqlite")
        try:
            def crash() -> None:
                raise ValueError("disk full mid-write")

            with pytest.raises(ValueError, match="disk full"):
                run_operation(con, "promote:draft-02", crash)

            # Subsequent attempt must NOT auto-retry; it must raise for human inspection.
            called_again = False

            def retry_fn() -> str:
                nonlocal called_again
                called_again = True
                return "should not run"

            with pytest.raises(OperationInterruptedError, match="interrupted"):
                run_operation(con, "promote:draft-02", retry_fn)
            assert called_again is False
        finally:
            con.close()


class TestPersistentLocks:
    def test_arm_once_refuses_duplicate_and_recovers_stale_lock(
        self, tmp_path: Path
    ) -> None:
        con = open_locks_db(tmp_path / "locks.sqlite")
        try:
            assert arm_once(con, "session:s1", now=1000.0, stale_after_s=60.0) is True
            # Still fresh -> refused
            assert arm_once(con, "session:s1", now=1030.0, stale_after_s=60.0) is False
            assert list_lock_recoveries(con) == []

            # Crashed run never called finish(); once >= stale_after_s, recover and log
            assert arm_once(con, "session:s1", now=1060.0, stale_after_s=60.0) is True
            recoveries = list_lock_recoveries(con, key="session:s1")
            assert len(recoveries) == 1
            assert recoveries[0]["key"] == "session:s1"
            assert recoveries[0]["stale_for"] == pytest.approx(60.0)
            assert recoveries[0]["recovered_at"] == pytest.approx(1060.0)

            # Immediately after recovery, another concurrent claim is refused
            assert arm_once(con, "session:s1", now=1065.0, stale_after_s=60.0) is False

            # Explicit finish clears active lock cleanly
            finish(con, "session:s1")
            assert arm_once(con, "session:s1", now=1066.0, stale_after_s=60.0) is True
        finally:
            con.close()


class TestOutboundQueue:
    def test_release_send_success_and_blocks_double_release(
        self, tmp_path: Path
    ) -> None:
        cfg = _write_outbound_cfg(tmp_path / "outbound.json", True)
        con = open_outbound_db(tmp_path / "outbound.sqlite")
        secret = "test-signing-secret"
        delivered: list[dict] = []

        def strict_verify(code: str, send_id: str) -> bool:
            return verify_approval_code(code, send_id, secret)

        def strict_transport(payload: dict) -> None:
            delivered.append(payload)

        try:
            send_id = queue_send(
                con, "message", "friend-1", "Hello there", cfg_path=cfg
            )
            code = make_approval_code(send_id, secret)

            res = release_send(
                con,
                send_id,
                code,
                verify_code=strict_verify,
                transport=strict_transport,
                cfg_path=cfg,
            )
            assert res["state"] == "sent"
            assert len(delivered) == 1
            assert get_outbound(con, send_id)["state"] == "sent"

            # Double-release refused without re-calling transport
            with pytest.raises(RuntimeError, match="already claimed or finalized"):
                release_send(
                    con,
                    send_id,
                    code,
                    verify_code=strict_verify,
                    transport=strict_transport,
                    cfg_path=cfg,
                )
            assert len(delivered) == 1
        finally:
            con.close()

    def test_release_send_rejects_wrong_send_id_code(self, tmp_path: Path) -> None:
        cfg = _write_outbound_cfg(tmp_path / "outbound.json", True)
        con = open_outbound_db(tmp_path / "outbound.sqlite")
        secret = "test-signing-secret"
        delivered: list[dict] = []

        def strict_verify(code: str, send_id: str) -> bool:
            return verify_approval_code(code, send_id, secret)

        def strict_transport(payload: dict) -> None:
            delivered.append(payload)

        try:
            send_a = queue_send(con, "message", "t1", "A", cfg_path=cfg)
            send_b = queue_send(con, "message", "t2", "B", cfg_path=cfg)
            code_for_a = make_approval_code(send_a, secret)

            with pytest.raises(PermissionError, match="approval code refused"):
                release_send(
                    con,
                    send_b,
                    code_for_a,
                    verify_code=strict_verify,
                    transport=strict_transport,
                    cfg_path=cfg,
                )
            assert delivered == []
            assert get_outbound(con, send_b)["state"] == "queued"
        finally:
            con.close()

    def test_release_send_records_failed_on_wire_exception(
        self, tmp_path: Path
    ) -> None:
        cfg = _write_outbound_cfg(tmp_path / "outbound.json", True)
        con = open_outbound_db(tmp_path / "outbound.sqlite")
        secret = "test-signing-secret"

        def strict_verify(code: str, send_id: str) -> bool:
            return verify_approval_code(code, send_id, secret)

        def broken_transport(payload: dict) -> None:
            raise ConnectionError("remote socket reset")

        try:
            send_id = queue_send(con, "message", "t1", "Payload", cfg_path=cfg)
            code = make_approval_code(send_id, secret)

            with pytest.raises(ConnectionError, match="remote socket reset"):
                release_send(
                    con,
                    send_id,
                    code,
                    verify_code=strict_verify,
                    transport=broken_transport,
                    cfg_path=cfg,
                )

            row = get_outbound(con, send_id)
            assert row["state"] == "failed"
            assert "remote socket reset" in row["error"]
            assert row["sent_at"] is None
        finally:
            con.close()

    def test_release_send_blocks_when_kill_switch_flips_off(
        self, tmp_path: Path
    ) -> None:
        cfg = _write_outbound_cfg(tmp_path / "outbound.json", True)
        con = open_outbound_db(tmp_path / "outbound.sqlite")
        secret = "test-signing-secret"
        delivered: list[dict] = []

        def strict_verify(code: str, send_id: str) -> bool:
            return verify_approval_code(code, send_id, secret)

        def strict_transport(payload: dict) -> None:
            delivered.append(payload)

        try:
            send_id = queue_send(con, "message", "t1", "Queued while open", cfg_path=cfg)
            code = make_approval_code(send_id, secret)

            # Flip kill switch OFF before release
            _write_outbound_cfg(cfg, False)

            with pytest.raises(OutboundOff):
                release_send(
                    con,
                    send_id,
                    code,
                    verify_code=strict_verify,
                    transport=strict_transport,
                    cfg_path=cfg,
                )
            assert delivered == []
            assert get_outbound(con, send_id)["state"] == "queued"
        finally:
            con.close()


class TestDedupeAndReceipts:
    def test_action_key_uses_null_separators_and_script_bytes(
        self, tmp_path: Path
    ) -> None:
        assert action_key("ab", "c", "") != action_key("a", "bc", "")

        script = tmp_path / "job.py"
        script.write_text("print('v1')\n", encoding="utf-8")
        key_v1 = action_key("run", str(script), "", script_path=script)

        script.write_text("print('v2')\n", encoding="utf-8")
        key_v2 = action_key("run", str(script), "", script_path=script)
        assert key_v1 != key_v2

        seen: dict[tuple[str, str], bool] = {}
        assert claim_once(seen, key_v1, scope="turn-1") is True
        assert claim_once(seen, key_v1, scope="turn-1") is False
        assert claim_once(seen, key_v2, scope="turn-1") is True
        assert claim_once(seen, key_v1, scope="turn-2") is True

    def test_receipts_reject_unrecorded_stale_and_modified_files(
        self, tmp_path: Path
    ) -> None:
        artefact = tmp_path / "output.png"
        artefact.write_bytes(b"original-bytes")
        receipts: dict[str, dict] = {}

        with pytest.raises(PermissionError, match="known renderer"):
            assert_just_produced(artefact, receipts, now=1000.0)

        record_receipt(artefact, receipts, producer="portrait_gen", finished_at=1000.0)
        assert assert_just_produced(artefact, receipts, now=1050.0) == artefact.resolve()

        # Stale receipt rejected
        with pytest.raises(PermissionError, match="stale"):
            assert_just_produced(artefact, receipts, max_age_s=60.0, now=1061.0)

        # Overwrite with same byte length within max_age_s must fail SHA-256 check!
        artefact.write_bytes(b"tampered-bytes")
        assert len(b"tampered-bytes") == len(b"original-bytes")
        with pytest.raises(PermissionError, match="content hash mismatch"):
            assert_just_produced(artefact, receipts, max_age_s=300.0, now=1010.0)
