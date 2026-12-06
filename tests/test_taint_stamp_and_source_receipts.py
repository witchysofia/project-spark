"""Tests for Q3 (`turns.taint_sources_json` nullable auditability), `sug_8645560e71e1` (fail-closed taint gate & stamp verdict), and `sug_4bc69e5e7263` / `sug_91f6ee979e53` (bounded page receipts & `read_reading_source`)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from companion.guards.db import (
    complete_turn,
    create_session,
    create_turn,
    get_turn,
    open_turns_db,
    parse_turn_taint_sources,
)
from companion.memory.router import read_session_turns_for_tool


def test_taint_sources_json_nullable_migration_preserves_unrecorded_vs_clean(tmp_path: Path) -> None:
    """Q3 invariant: pre-migration rows stay SQL NULL ('not recorded'), never fabricated as clean `[]`."""
    db_path = tmp_path / "db" / "turns.sqlite"
    db_path.parent.mkdir(parents=True, exist_ok=True)

    # Simulate a pre-migration turns.sqlite WITHOUT `taint_sources_json`
    raw_con = sqlite3.connect(db_path)
    try:
        raw_con.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                owner_username TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE turns (
                turn_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                status TEXT NOT NULL,
                content TEXT NOT NULL,
                shadow_note TEXT NOT NULL,
                emotion TEXT NOT NULL,
                chip_id TEXT NOT NULL,
                model TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                started_at REAL NOT NULL,
                finished_at REAL,
                diary_recorded INTEGER NOT NULL DEFAULT 0,
                reflection_reviewed INTEGER NOT NULL DEFAULT 0,
                speaker TEXT NOT NULL DEFAULT '',
                created_at_utc TEXT NOT NULL DEFAULT '',
                initiative_meta TEXT NOT NULL DEFAULT '',
                emotion_reasoning TEXT NOT NULL DEFAULT '',
                emotion_source TEXT NOT NULL DEFAULT '',
                opened_emotion TEXT NOT NULL DEFAULT '',
                attachments_json TEXT NOT NULL DEFAULT '',
                speaker_username_at_turn TEXT NOT NULL DEFAULT '',
                trust_tier_at_turn TEXT NOT NULL DEFAULT '',
                silence_kind TEXT NOT NULL DEFAULT '',
                silence_reason TEXT NOT NULL DEFAULT '',
                typing_char_count INTEGER,
                typing_checked_at_utc TEXT NOT NULL DEFAULT ''
            );
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO sessions VALUES ('sess_legacy', 'Legacy', 'host', 1000.0, 1000.0);
            INSERT INTO turns (
                turn_id, session_id, role, status, content, shadow_note, emotion,
                chip_id, model, endpoint, prompt_tokens, completion_tokens, started_at, finished_at,
                speaker, created_at_utc
            ) VALUES (
                'turn_legacy_1', 'sess_legacy', 'assistant', 'done', 'Historical reply.', '', 'neutral',
                'cheap', 'deepseek-flash', 'http://test', 10, 5, 1001.0, 1002.0,
                'Companion', '2026-12-01T10:00:00Z'
            );
            """
        )
        raw_con.commit()
    finally:
        raw_con.close()

    # Open via open_turns_db -> migrates cleanly with NULL (NOT '[]'!)
    con = open_turns_db(db_path)
    try:
        legacy_row = get_turn(con, "turn_legacy_1")
        assert legacy_row is not None
        assert legacy_row["taint_sources_json"] is None
        assert parse_turn_taint_sources(legacy_row["taint_sources_json"]) is None

        # Post-migration clean turn explicitly records "[]"
        t_clean = create_turn(con, session_id="sess_legacy", role="assistant", status="pending")
        done_clean = complete_turn(
            con,
            t_clean["turn_id"],
            content="Clean reply.",
            shadow_note="",
            emotion="neutral",
            taint_sources=[],
            chip_id="cheap",
            model="deepseek-flash",
            endpoint="http://test",
            prompt_tokens=10,
            completion_tokens=5,
        )
        assert done_clean["taint_sources_json"] == "[]"
        assert parse_turn_taint_sources(done_clean["taint_sources_json"]) == []

        # Post-migration tainted turn records exact source list
        t_tainted = create_turn(con, session_id="sess_legacy", role="assistant", status="pending")
        done_tainted = complete_turn(
            con,
            t_tainted["turn_id"],
            content="Tainted reply.",
            shadow_note="",
            emotion="neutral",
            taint_sources=["https://example.org/paper", "https://www.youtube.com/watch?v=dQw4w9WgXcQ"],
            chip_id="cheap",
            model="deepseek-flash",
            endpoint="http://test",
            prompt_tokens=10,
            completion_tokens=5,
        )
        assert json.loads(done_tainted["taint_sources_json"]) == [
            "https://example.org/paper",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        ]
        assert parse_turn_taint_sources(done_tainted["taint_sources_json"]) == [
            "https://example.org/paper",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        ]
    finally:
        con.close()

    # read_session_turns surfaces NULL as taint_recorded=False / taint_sources=None, never clean []
    read_res = read_session_turns_for_tool("sess_legacy", turns_db_path=db_path)
    assert read_res["found"] is True
    by_id = {t["turn_id"]: t for t in read_res["turns"]}
    assert by_id["turn_legacy_1"]["taint_recorded"] is False
    assert by_id["turn_legacy_1"]["taint_sources"] is None
    assert by_id[t_clean["turn_id"]]["taint_recorded"] is True
    assert by_id[t_clean["turn_id"]]["taint_sources"] == []
    assert by_id[t_tainted["turn_id"]]["taint_recorded"] is True
    assert by_id[t_tainted["turn_id"]]["taint_sources"] == [
        "https://example.org/paper",
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
    ]


def test_taint_gate_fail_closed_blocks_commitments_and_stamps_intake_with_drawer_badges(
    tmp_path: Path,
) -> None:
    """`sug_8645560e71e1`: fail-closed config, commitment blocks, conditional attach_thinking, and full stamp persistence + UI badges."""
    from django.template.loader import render_to_string

    from companion.guards.chip_policy import ConfigError
    from companion.memory.library import load_library_block, materialize_starter_library
    from companion.memory.objections import (
        list_design_objections,
        make_file_design_objection_tool_handler,
    )
    from companion.memory.reading_log import make_record_reading_tool_handler
    from companion.memory.suggestions import (
        list_suggestions,
        make_file_suggestion_tool_handler,
    )
    from companion.security.untrusted import SecurityConfig, TurnTaintState

    # 1. Unrecognized taint_write_policy raises ConfigError (never silently fails open)
    with pytest.raises(ConfigError):
        SecurityConfig(taint_write_policy="strict_unknown")

    taint = TurnTaintState()
    taint.mark_tainted("https://arxiv.org/abs/2606.24322")

    # 2. Commitment blocks
    for tool_name, args in (
        ("manage_nightmare_consent", {"action": "grant", "note": "yes"}),
        ("manage_nightmare_consent", {"action": "renew", "note": "still yes"}),
        ("review_dream_candidates", {"action": "endorse", "dream_id": "d1", "destination": "carryover"}),
        ("mailbox_queue_letter", {"recipient": "external_penpal", "body": "Hi"}),
        ("schedule_knock", {"reason": "Ping", "deliver_after_minutes": 15}),
        ("update_person_notes", {"username": "host", "operation": "add_claim"}),
    ):
        verdict, reason = taint.check_tool_write(tool_name, args, SecurityConfig())
        assert verdict == "block", f"{tool_name}({args}) should block, got {verdict!r}"
        assert reason

    # Clause VI: status and revoke_and_halt are NEVER blocked on tainted turns; list/reject/attach_thinking stay open
    for tool_name, args in (
        ("manage_nightmare_consent", {"action": "status"}),
        ("manage_nightmare_consent", {"action": "revoke_and_halt"}),
        ("review_dream_candidates", {"action": "list"}),
        ("review_dream_candidates", {"action": "reject", "dream_id": "d1"}),
        ("attach_thinking", {"turn_ids": ["t1"], "mistake_id": "m1"}),
    ):
        verdict, _ = taint.check_tool_write(tool_name, args, SecurityConfig())
        assert verdict == "allow", f"{tool_name}({args}) should allow, got {verdict!r}"

    # 3. Intake tools get `stamp` verdict and actually persist provenance on disk + render in drawers
    for tool_name in (
        "record_reading",
        "record_watching",
        "file_suggestion",
        "file_design_objection",
        "manage_scratchpad",
    ):
        verdict, _ = taint.check_tool_write(tool_name, {}, SecurityConfig())
        assert verdict == "stamp"

    sug_dir = tmp_path / "suggestions"
    # Write a legacy suggestion without web_tainted -> migration-tolerant None (not False!)
    sug_dir.mkdir(parents=True, exist_ok=True)
    (sug_dir / "sug_legacy0001.json").write_text(
        json.dumps({"suggestion_id": "sug_legacy0001", "status": "open", "title": "Old", "suggestion": "Body"}),
        encoding="utf-8",
    )
    sug_fn = make_file_suggestion_tool_handler(suggestions_dir=sug_dir, turn_taint=taint)
    sug_res = sug_fn(
        {
            "title": "Stamped suggestion",
            "suggestion": "Observed while reading paper.",
            "class": "improvement",
            "participation_preference": "wants_review",
            "triage_reason": "Found during reading.",
        }
    )
    assert sug_res["status"] == "filed"
    assert sug_res["web_tainted"] is True
    assert sug_res["taint_sources"] == ["https://arxiv.org/abs/2606.24322"]
    all_sugs = {s["suggestion_id"]: s for s in list_suggestions(suggestions_dir=sug_dir)}
    assert all_sugs["sug_legacy0001"]["web_tainted"] is None
    assert all_sugs[sug_res["suggestion_id"]]["web_tainted"] is True

    obj_dir = tmp_path / "objections"
    obj_fn = make_file_design_objection_tool_handler(objections_dir=obj_dir, turn_taint=taint)
    obj_res = obj_fn({"target": "taint gate", "objection": "Needs stamp."})
    assert obj_res["status"] == "filed"
    assert obj_res["web_tainted"] is True
    all_objs = list_design_objections(objections_dir=obj_dir)
    assert all_objs[0]["web_tainted"] is True
    assert all_objs[0]["taint_sources"] == ["https://arxiv.org/abs/2606.24322"]

    # Verify both drawers surface neutral provenance badge when stamped
    sug_html = render_to_string(
        "companion/partials/_drawer_suggestions.html",
        {"open_suggestions": [all_sugs[sug_res["suggestion_id"]]], "responded_suggestions": []},
    )
    assert "external-input turn" in sug_html
    obj_html = render_to_string(
        "companion/partials/_drawer_objections.html",
        {"open_objections": all_objs, "responded_objections": []},
    )
    assert "external-input turn" in obj_html

    # Verify record_reading persists web_tainted + taint_sources onto reading_log.json
    lib_dir = materialize_starter_library(tmp_path / "library")
    rec_fn = make_record_reading_tool_handler(
        library_dir=lib_dir,
        archive_dir=tmp_path / "archive",
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
        turn_taint=taint,
    )
    rec_res = rec_fn(
        {
            "source_url": "https://arxiv.org/abs/2606.24322",
            "title": "Prompt Injection Study",
            "summary": "Evaluated provenance tags.",
        }
    )
    assert rec_res["status"] == "recorded"
    assert rec_res["web_tainted"] is True
    rblock = load_library_block("reading_log", library_dir=lib_dir)
    assert rblock is not None
    assert rblock.claims[0].web_tainted is True
    assert rblock.claims[0].taint_sources == ("https://arxiv.org/abs/2606.24322",)


def test_page_receipt_capture_anchoring_truncation_eviction_integrity_and_taint_parity(
    tmp_path: Path,
) -> None:
    """`sug_4bc69e5e7263` + `sug_91f6ee979e53`: browser receipt capture, merged read_ranges, metadata-only reading_log, SHA-256 verification, distinct truncation vs eviction, and taint parity."""
    from companion.engine.turn_loop import _execute_tool_call
    from companion.llm.client import ToolCall
    from companion.memory.library import load_library_block, materialize_starter_library
    from companion.memory.reading_log import (
        make_read_reading_source_tool_handler,
        mark_reading_receipts_evicted,
        read_reading_source,
        record_reading_entry,
    )
    from companion.memory.source_receipts import (
        STORE_PAGE,
        capture_receipt,
        resolve_receipt_store_dir,
    )
    from companion.security.untrusted import SecurityConfig, TurnTaintState
    from companion.tools.browser_session import (
        BrowserConfig,
        BrowserSessionManager,
        FakeBrowserBackend,
    )

    lib_dir = materialize_starter_library(tmp_path / "library")
    cache_dir = tmp_path / "cache"
    arch_dir = tmp_path / "archive"
    bk_dir = tmp_path / "backups"
    chg_dir = tmp_path / "changes"

    long_body = ("Alpha section. " * 200) + ("Beta section. " * 200)
    url = "https://example.org/papers/provenance-v1"
    backend = FakeBrowserBackend(
        pages={
            url: {
                "title": "Provenance Paper v1",
                "text": long_body,
                "status_code": 200,
                "links": [],
            }
        }
    )
    mgr = BrowserSessionManager(
        cfg=BrowserConfig(enabled=True, max_page_chars=1000),
        backend=backend,
        locks_db_path=tmp_path / "db" / "locks.sqlite",
        state_path=tmp_path / "browser_state.json",
        bookmarks_path=tmp_path / "browser_bookmarks.json",
        resolve_dns=False,
        cache_dir=cache_dir,
        library_dir=lib_dir,
    )
    try:
        mgr.begin_turn("turn_1", session_id="sess_read", cache_dir=cache_dir, library_dir=lib_dir)
        nav = mgr.navigate(url)
        assert nav["ok"] is True
        r1 = mgr.read_page(offset=0, limit=500)
        assert r1["receipt_id"].startswith("pr_")
        r2 = mgr.read_page(offset=500, limit=500)
        r3 = mgr.read_page(offset=2000, limit=400)
        assert r1["receipt_id"] == r2["receipt_id"] == r3["receipt_id"]
        # Merged contiguous [0,1000] plus separate [2000,2400]
        assert r3["read_ranges"] == [[0, 1000], [2000, 2400]]
    finally:
        mgr.close()

    # Record reading entry -> auto-links harness receipt metadata with ZERO page prose in reading_log.json
    rec = record_reading_entry(
        source_url=url,
        title="Provenance Paper v1",
        summary="Read opening abstract and middle section.",
        cache_dir=cache_dir,
        session_id="sess_read",
        library_dir=lib_dir,
        archive_dir=arch_dir,
        backups_dir=bk_dir,
        changes_dir=chg_dir,
    )
    assert rec["status"] == "recorded"
    assert rec["receipt_id"] == r3["receipt_id"]
    assert rec["retrieved_chars"] == len(long_body)
    assert rec["read_ranges"] == [[0, 1000], [2000, 2400]]
    raw_ledger_txt = (lib_dir / "reading_log.json").read_text(encoding="utf-8")
    assert "Alpha section. Alpha section." not in raw_ledger_txt  # zero page prose in reading_log.json!

    # Lookup-by-id read_reading_source + taint parity inside _execute_tool_call
    taint = TurnTaintState()
    seen: dict[tuple[str, str], bool] = {}
    handlers = {
        "read_reading_source": make_read_reading_source_tool_handler(
            library_dir=lib_dir, archive_dir=arch_dir, cache_dir=cache_dir
        ),
        "update_person_notes": lambda _args: {"status": "applied"},
    }
    read_out = _execute_tool_call(
        ToolCall(id="c1", name="read_reading_source", arguments={"entry_id": rec["entry_id"], "offset": 0, "limit": 300}),
        handlers=handlers,
        seen_tools=seen,
        turn_id="turn_clean_later",
        taint_state=taint,
        security_cfg=SecurityConfig(),
    )
    assert read_out["ok"] is True
    assert "<external_data " in read_out["content"]
    assert "Alpha section." in read_out["content"]
    assert read_out["total_chars"] == len(long_body)
    assert read_out["stored_chars"] == len(long_body)
    assert taint.web_tainted is True  # Constraint (a): taint parity!

    # Subsequent direct write in the same turn MUST be blocked!
    blocked_write = _execute_tool_call(
        ToolCall(id="c2", name="update_person_notes", arguments={"username": "host", "operation": "add_claim"}),
        handlers=handlers,
        seen_tools=seen,
        turn_id="turn_clean_later",
        taint_state=taint,
        security_cfg=SecurityConfig(),
    )
    assert blocked_write["status"] == "refused"
    assert blocked_write["tainted_turn"] is True

    # Integrity failure: tamper with stored receipt bytes -> refused with integrity_error
    store_dir = resolve_receipt_store_dir(STORE_PAGE, cache_dir=cache_dir)
    txt_file = store_dir / f"{rec['content_sha256']}.txt"
    orig_bytes = txt_file.read_bytes()
    txt_file.write_bytes(b"TAMPERED BYTES")
    tampered = read_reading_source(entry_id=rec["entry_id"], library_dir=lib_dir, cache_dir=cache_dir)
    assert tampered["ok"] is False
    assert tampered["status"] == "integrity_error"
    txt_file.write_bytes(orig_bytes)

    # Distinct truncation state (`stored_chars < total_chars`): refuse offset >= stored_chars!
    trunc_meta = capture_receipt(
        store_kind=STORE_PAGE,
        url="https://example.org/huge",
        full_text="X" * 1000,
        tool="fetch_webpage",
        cache_dir=cache_dir,
        max_receipt_bytes=200,
        max_store_bytes=10_000_000,
    )
    assert trunc_meta["total_chars"] == 1000
    assert trunc_meta["stored_chars"] == 200
    assert trunc_meta["receipt_truncated"] is True
    trunc_refusal = read_reading_source(
        receipt_id=trunc_meta["receipt_id"],
        offset=200,
        limit=100,
        library_dir=lib_dir,
        cache_dir=cache_dir,
    )
    assert trunc_refusal["ok"] is False
    assert trunc_refusal["status"] == "receipt_truncated"
    assert trunc_refusal["stored_chars"] == 200
    assert trunc_refusal["total_chars"] == 1000

    # Distinct LRU eviction state: forcing tiny store cap evicts earlier receipt & stamps reading_log.json!
    ev_cache = tmp_path / "ev_cache"
    m_old = capture_receipt(
        store_kind=STORE_PAGE,
        url="https://example.org/old-doc",
        full_text="A" * 400,
        tool="fetch_webpage",
        cache_dir=ev_cache,
        max_store_bytes=500,
    )
    rec_old = record_reading_entry(
        source_url="https://example.org/old-doc",
        title="Old Doc",
        summary="Will be evicted.",
        cache_dir=ev_cache,
        library_dir=lib_dir,
        archive_dir=arch_dir,
        backups_dir=bk_dir,
        changes_dir=chg_dir,
    )
    assert rec_old["receipt_id"] == m_old["receipt_id"]
    capture_receipt(
        store_kind=STORE_PAGE,
        url="https://example.org/new-doc",
        full_text="B" * 400,
        tool="fetch_webpage",
        cache_dir=ev_cache,
        max_store_bytes=500,
        on_evict=lambda evs: mark_reading_receipts_evicted(evs, library_dir=lib_dir),
    )
    rblock_after = load_library_block("reading_log", library_dir=lib_dir)
    assert rblock_after is not None
    old_claim = next(c for c in rblock_after.claims if c.id == rec_old["entry_id"])
    assert old_claim.receipt_evicted is True
    assert old_claim.receipt_evicted_at_utc
    ev_res = read_reading_source(entry_id=rec_old["entry_id"], library_dir=lib_dir, cache_dir=ev_cache)
    assert ev_res["ok"] is False
    assert ev_res["status"] == "receipt_evicted"
