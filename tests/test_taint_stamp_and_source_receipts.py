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
