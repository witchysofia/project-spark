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
