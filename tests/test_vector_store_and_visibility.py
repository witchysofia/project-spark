"""Isolated tests for Phase 07c (memory_vectors.sqlite, symmetric SQL visibility wall, attribution, & UTC window)."""

from __future__ import annotations

import datetime as dt
import math
import sqlite3
from pathlib import Path

import pytest

from companion.guards.db import (
    TURNS_EXPECTED_TABLES,
    SchemaError,
    create_session,
    create_turn,
    list_turns_in_utc_window,
    open_turns_db,
)
from companion.memory.attribution import (
    ATTRIBUTION_SCHEMA_VERSION,
    build_artifact_header,
    render_artifact_header_lines,
)
from companion.memory.vector_store import (
    VECTORS_EXPECTED_TABLES,
    cosine_similarity_unit,
    get_vector_meta,
    get_visible_linked_ltm,
    insert_ltm_memory,
    insert_stm_memory,
    open_vectors_db,
    pack_f32_vector,
    query_visible_ltm,
    query_visible_stm,
    record_consolidation_run,
    set_vector_meta,
    supersede_ltm_memory,
    unpack_f32_vector,
    upsert_ltm_link,
)


def _unit_vec(axis: int, dim: int = 8) -> list[float]:
    v = [0.0] * dim
    v[axis % dim] = 1.0
    return v


def test_vectors_schema_guard_wal_and_readonly_mode(tmp_path: Path) -> None:
    db_path = tmp_path / "db" / "memory_vectors.sqlite"

    # Missing DB in readonly mode raises FileNotFoundError (never creates empty file).
    with pytest.raises(FileNotFoundError):
        open_vectors_db(db_path, readonly=True)
    assert not db_path.exists()

    con = open_vectors_db(db_path)
    try:
        tables = {
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert tables == VECTORS_EXPECTED_TABLES
        mode = con.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(mode).lower() == "wal"
        set_vector_meta(con, "schema_tag", "v1")
        assert get_vector_meta(con, "schema_tag") == "v1"
    finally:
        con.close()

    # Read-only open works and strictly refuses writes.
    ro = open_vectors_db(db_path, readonly=True)
    try:
        assert get_vector_meta(ro, "schema_tag") == "v1"
        with pytest.raises(sqlite3.OperationalError):
            set_vector_meta(ro, "illegal_write", "nope")
    finally:
        ro.close()

    # Foreign table triggers SchemaError on open.
    raw = sqlite3.connect(str(db_path))
    try:
        raw.execute("CREATE TABLE rogue_table (x TEXT)")
        raw.commit()
    finally:
        raw.close()

    with pytest.raises(SchemaError, match="rogue_table"):
        open_vectors_db(db_path)
    with pytest.raises(SchemaError, match="rogue_table"):
        open_vectors_db(db_path, readonly=True)


def test_f32_pack_unpack_and_cosine_similarity() -> None:
    vec = [0.6, 0.8, 0.0, 0.0]
    blob = pack_f32_vector(vec)
    assert len(blob) == 16
    unpacked = unpack_f32_vector(blob)
    assert all(math.isclose(a, b, rel_tol=1e-6, abs_tol=1e-6) for a, b in zip(vec, unpacked))
    assert math.isclose(cosine_similarity_unit(vec, unpacked), 1.0, abs_tol=1e-5)
    assert math.isclose(cosine_similarity_unit([1.0, 0.0], [0.0, 1.0]), 0.0, abs_tol=1e-6)
    with pytest.raises(ValueError):
        pack_f32_vector([float("nan"), 1.0])


def test_stm_por_auto_chain_prev_id_and_delta_seconds(tmp_path: Path) -> None:
    con = open_vectors_db(tmp_path / "memory_vectors.sqlite")
    try:
        v = _unit_vec(0)
        r1 = insert_stm_memory(
            con,
            stm_id="stm_1",
            session_id="sess_a",
            owner_scope="host",
            text="First exchange.",
            vector=v,
            embedding_model="test-emb",
            created_at=1000.0,
        )
        assert r1["prev_stm_id"] == ""
        assert r1["delta_seconds"] is None

        r2 = insert_stm_memory(
            con,
            stm_id="stm_2",
            session_id="sess_a",
            owner_scope="host",
            text="Second exchange two minutes later.",
            vector=v,
            embedding_model="test-emb",
            created_at=1120.0,
        )
        assert r2["prev_stm_id"] == "stm_1"
        assert r2["delta_seconds"] == pytest.approx(120.0)

        # Different owner_scope in same session starts its own independent chain.
        r_other = insert_stm_memory(
            con,
            stm_id="stm_guest_1",
            session_id="sess_a",
            owner_scope="guest_alice",
            text="Guest exchange.",
            vector=v,
            embedding_model="test-emb",
            created_at=1200.0,
        )
        assert r_other["prev_stm_id"] == ""
        assert r_other["delta_seconds"] is None

        # Verify por_next_id was back-linked on stm_1.
        row1 = con.execute("SELECT por_next_id FROM stm_memories WHERE id = 'stm_1'").fetchone()
        assert row1["por_next_id"] == "stm_2"
    finally:
        con.close()


def test_hard_symmetric_sql_visibility_wall_stm_ltm_and_1hop_links(tmp_path: Path) -> None:
    con = open_vectors_db(tmp_path / "memory_vectors.sqlite")
    try:
        identical_vec = _unit_vec(1)

        # Seed identical cosine=1.0 rows across scopes and visibilities.
        insert_stm_memory(
            con,
            stm_id="stm_host_priv",
            session_id="s1",
            owner_scope="host",
            visibility="private",
            text="HOST_PRIVATE_STM_SECRET",
            vector=identical_vec,
            embedding_model="test",
            created_at=100.0,
        )
        insert_stm_memory(
            con,
            stm_id="stm_alice_priv",
            session_id="s2",
            owner_scope="guest_alice",
            visibility="private",
            text="ALICE_PRIVATE_STM_SECRET",
            vector=identical_vec,
            embedding_model="test",
            created_at=101.0,
        )
        insert_stm_memory(
            con,
            stm_id="stm_shared",
            session_id="s3",
            owner_scope="host",
            visibility="shared",
            text="SHARED_PUBLIC_STM",
            vector=identical_vec,
            embedding_model="test",
            created_at=102.0,
        )
        insert_stm_memory(
            con,
            stm_id="stm_ext",
            session_id="s4",
            owner_scope="external",
            visibility="external",
            text="EXTERNAL_READING_STM",
            vector=identical_vec,
            embedding_model="test",
            created_at=103.0,
        )

        # Guest Alice sees ONLY her own private + shared + external — NEVER the primary host's private!
        alice_stm = query_visible_stm(con, identical_vec, viewer_scope="guest_alice", limit=10)
        alice_ids = {r["id"] for r in alice_stm}
        assert "stm_host_priv" not in alice_ids
        assert {"stm_alice_priv", "stm_shared", "stm_ext"} <= alice_ids

        # Symmetry: the primary host NEVER sees Alice's private STM either!
        host_stm = query_visible_stm(con, identical_vec, viewer_scope="host", limit=10)
        host_ids = {r["id"] for r in host_stm}
        assert "stm_alice_priv" not in host_ids
        assert {"stm_host_priv", "stm_shared", "stm_ext"} <= host_ids

        # include_external=False omits external rows cleanly.
        host_no_ext = query_visible_stm(
            con, identical_vec, viewer_scope="host", include_external=False, limit=10
        )
        assert "stm_ext" not in {r["id"] for r in host_no_ext}

        # LTM + 1-hop link wall: shared node linked to the primary host's private node MUST NOT leak to Alice!
        insert_ltm_memory(
            con,
            ltm_id="ltm_shared",
            owner_scope="host",
            visibility="shared",
            text="Shared architecture principle.",
            vector=identical_vec,
            embedding_model="test",
            created_at=200.0,
        )
        insert_ltm_memory(
            con,
            ltm_id="ltm_host_priv",
            owner_scope="host",
            visibility="private",
            text="HOST_PRIVATE_LTM_SECRET",
            vector=identical_vec,
            embedding_model="test",
            created_at=201.0,
        )
        insert_ltm_memory(
            con,
            ltm_id="ltm_alice_priv",
            owner_scope="guest_alice",
            visibility="private",
            text="ALICE_PRIVATE_LTM_SECRET",
            vector=identical_vec,
            embedding_model="test",
            created_at=202.0,
        )
        upsert_ltm_link(con, "ltm_shared", "ltm_host_priv", "contradicts", weight=0.9, rationale="Tension.")
        upsert_ltm_link(con, "ltm_shared", "ltm_alice_priv", "supports", weight=0.8, rationale="Note.")

        alice_ltm = query_visible_ltm(con, identical_vec, viewer_scope="guest_alice", limit=10)
        assert "ltm_host_priv" not in {r["id"] for r in alice_ltm}

        alice_links = get_visible_linked_ltm(con, viewer_scope="guest_alice", seed_ltm_ids=["ltm_shared"])
        alice_link_ids = {r["id"] for r in alice_links}
        assert "ltm_host_priv" not in alice_link_ids
        assert "ltm_alice_priv" in alice_link_ids

        host_links = get_visible_linked_ltm(con, viewer_scope="host", seed_ltm_ids=["ltm_shared"])
        host_link_ids = {r["id"] for r in host_links}
        assert "ltm_alice_priv" not in host_link_ids
        assert "ltm_host_priv" in host_link_ids

        # Supersede + consolidation run ledger.
        assert supersede_ltm_memory(con, "ltm_host_priv", "ltm_shared") is True
        active_host = query_visible_ltm(con, identical_vec, viewer_scope="host", status="active", limit=10)
        assert "ltm_host_priv" not in {r["id"] for r in active_host}

        run_row = record_consolidation_run(
            con,
            stage="nrem",
            status="completed",
            owner_scope="host",
            stm_processed=3,
            ltm_created=1,
            ltm_superseded=1,
            links_upserted=1,
        )
        assert run_row["stage"] == "nrem"
        assert run_row["ltm_created"] == 1
    finally:
        con.close()


def test_build_artifact_header_and_utc_turn_window(tmp_path: Path) -> None:
    now = dt.datetime(2026, 11, 28, 18, 0, tzinfo=dt.timezone.utc)
    header = build_artifact_header(
        producer_pass="dream_nrem",
        chip_id="cheap",
        model="deepseek-flash",
        endpoint="https://api.deepseek.com/chat/completions",
        temperature=0.4,
        audience="internal_memory",
        purpose="nrem_consolidation",
        utc_window=("2026-11-27T18:00:00Z", "2026-11-28T18:00:00Z"),
        now_utc=now,
    )
    assert header["schema_version"] == ATTRIBUTION_SCHEMA_VERSION
    assert header["generated_at_utc"] == "2026-11-28T18:00:00Z"
    assert header["utc_window"] == {
        "start_utc": "2026-11-27T18:00:00Z",
        "end_utc": "2026-11-28T18:00:00Z",
    }
    rendered = render_artifact_header_lines(header)
    assert "producer_pass: dream_nrem" in rendered

    turns_db = tmp_path / "db" / "turns.sqlite"
    con = open_turns_db(turns_db)
    try:
        tables = {
            r[0]
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
            ).fetchall()
        }
        assert tables == TURNS_EXPECTED_TABLES
        idx_names = {
            r[1] for r in con.execute("PRAGMA index_list(turns)").fetchall()
        }
        assert "idx_turns_status_started" in idx_names

        s_host = create_session(con, title="the primary host", owner_username="host", now=1000.0)
        s_guest = create_session(con, title="Guest", owner_username="guest_bob", now=1000.0)
        create_turn(con, session_id=s_host["session_id"], role="user", content="Before window", started_at=900.0, finished_at=900.0)
        t_in = create_turn(con, session_id=s_host["session_id"], role="user", content="Inside window", started_at=1500.0, finished_at=1500.0)
        create_turn(con, session_id=s_host["session_id"], role="assistant", status="pending", content="Pending excluded", started_at=1600.0)
        create_turn(con, session_id=s_guest["session_id"], role="user", content="Guest inside", started_at=1550.0, finished_at=1550.0)
        create_turn(con, session_id=s_host["session_id"], role="user", content="After window", started_at=2500.0, finished_at=2500.0)

        all_in = list_turns_in_utc_window(con, start_epoch=1000.0, end_epoch=2000.0)
        assert len(all_in) == 2

        host_in = list_turns_in_utc_window(
            con, start_epoch=1000.0, end_epoch=2000.0, owner_username="host"
        )
        assert [r["turn_id"] for r in host_in] == [t_in["turn_id"]]
    finally:
        con.close()


def test_query_visible_evidence_filtering_and_beliefs_bypass(tmp_path: Path) -> None:
    vdb = tmp_path / "db" / "memory_vectors.sqlite"
    con = open_vectors_db(vdb)
    vec = [1.0, 0.0, 0.0, 0.0]
    try:
        insert_stm_memory(
            con,
            id="stm_meas",
            owner_scope="host",
            visibility="private_to_owner",
            source_kind="turn",
            text="Measured STM exchange",
            evidence="MEASURED",
            vector=vec,
            embedding_model="test",
            created_at=100.0,
        )
        insert_stm_memory(
            con,
            id="stm_read",
            owner_scope="host",
            visibility="external",
            source_kind="external",
            text="External READ STM item",
            evidence="READ",
            vector=vec,
            embedding_model="test",
            created_at=101.0,
        )
        insert_ltm_memory(
            con,
            id="ltm_told",
            owner_scope="host",
            visibility="private_to_owner",
            kind="library_pointer",
            source_block_id="human",
            source_claim_id="h1",
            text="TOLD claim",
            evidence="TOLD",
            vector=vec,
            embedding_model="test",
            created_at=100.0,
        )
        insert_ltm_memory(
            con,
            id="ltm_read",
            owner_scope="host",
            visibility="shared",
            kind="library_pointer",
            source_block_id="interests",
            source_claim_id="i1",
            text="READ claim",
            evidence="READ",
            vector=vec,
            embedding_model="test",
            created_at=101.0,
        )
        insert_ltm_memory(
            con,
            id="ltm_meas",
            owner_scope="host",
            visibility="private_to_owner",
            kind="mistake_pointer",
            source_block_id="mistakes",
            source_claim_id="m1",
            text="MEASURED claim",
            evidence="MEASURED",
            vector=vec,
            embedding_model="test",
            created_at=102.0,
        )
        insert_ltm_memory(
            con,
            id="ltm_belief",
            owner_scope="host",
            visibility="shared",
            kind="belief_pointer",
            source_block_id="beliefs",
            source_claim_id="b1",
            text="Chosen belief without empirical evidence",
            evidence="",
            vector=vec,
            embedding_model="test",
            created_at=103.0,
        )

        stm_read_only = query_visible_stm(con, vec, viewer_scope="host", evidences=("READ",), limit=10)
        assert [r["id"] for r in stm_read_only] == ["stm_read"]

        ltm_meas_plus_belief = query_visible_ltm(
            con, vec, viewer_scope="host", evidences=("MEASURED",), limit=10
        )
        assert {r["id"] for r in ltm_meas_plus_belief} == {"ltm_meas", "ltm_belief"}

        ltm_told_read_no_belief = query_visible_ltm(
            con,
            vec,
            viewer_scope="host",
            evidences=("TOLD", "READ"),
            include_beliefs=False,
            limit=10,
        )
        assert {r["id"] for r in ltm_told_read_no_belief} == {"ltm_told", "ltm_read"}

        with pytest.raises(ValueError, match="invalid evidence"):
            query_visible_ltm(con, vec, viewer_scope="host", evidences=("GUESSED",))
    finally:
        con.close()
