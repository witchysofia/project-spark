"""Tests for sug_a769303e6ebc (Part 1): cue_router loaded block names, call_index, return IDs, and 3-class tool outcomes."""

from __future__ import annotations

import datetime as dt
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.engine.turn_loop import (
    SpeakerIdentity,
    _build_runtime_inventory,
    _summarize_tool_call_for_log,
    run_turn,
)
from companion.guards.db import create_session, create_turn, get_turn, open_turns_db
from companion.llm.client import CompletionResult, StreamChunk, ToolCall
from companion.memory.library import materialize_starter_library
from companion.memory.router import CueIndexLoadResult
from companion.memory.shelf import load_shelf, materialize_starter_shelf


def test_summarize_tool_call_captures_return_ids_three_outcome_classes_and_suppresses_turn_notes() -> None:
    # 1. Return IDs captured on write tools (`entry_id`, `letter_id`)
    rec_sum = _summarize_tool_call_for_log(
        "record_reading",
        {"title": "Essay"},
        {"status": "recorded", "entry_id": "read-20261213-abc", "receipt_id": "rcpt_123", "outcome_state": "SUCCEEDED AND WROTE"},
        call_index=2,
    )
    assert rec_sum["call_index"] == 2
    assert rec_sum["outcome_class"] == "ok"
    assert rec_sum["return_ids"]["entry_id"] == "read-20261213-abc"
    assert rec_sum["return_ids"]["receipt_id"] == "rcpt_123"

    mail_sum = _summarize_tool_call_for_log(
        "mailbox_queue_letter",
        {"recipient": "azoth"},
        {"status": "queued", "letter_id": "ltr_9988", "outcome_state": "SUCCEEDED AND WROTE"},
        call_index=3,
    )
    assert mail_sum["return_ids"]["letter_id"] == "ltr_9988"

    # 2. 3 outcome classes: empty vs ok vs failed
    empty_sum = _summarize_tool_call_for_log(
        "search_archive",
        {"query": "nonexistent"},
        {"ok": True, "matches": [], "count": 0, "outcome_state": "SUCCEEDED (READ-ONLY)"},
        call_index=1,
    )
    assert empty_sum["outcome_class"] == "empty"

    fail_sum = _summarize_tool_call_for_log(
        "load_block",
        {"block_id": "missing"},
        {"status": "error", "error": "not found", "outcome_state": "FAILED / UNEXPECTED"},
        call_index=4,
    )
    assert fail_sum["outcome_class"] == "failed"

    # 3. `turn_open` / `turn_close` suppress duplicated note prose inside args_summary!
    open_sum = _summarize_tool_call_for_log(
        "turn_open",
        {
            "opening_label": "intrigued",
            "opening_reason": "SECRET_LONG_REASON_SHOULD_NOT_DUPLICATE",
            "note_prospective": "SECRET_PROSPECTIVE_NOTE_SHOULD_NOT_DUPLICATE",
        },
        {"ok": True, "status": "ok"},
        call_index=5,
    )
    assert open_sum["args_summary"] == "label=intrigued"
    assert "SECRET_" not in open_sum["args_summary"]

    close_sum = _summarize_tool_call_for_log(
        "turn_close",
        {
            "closing_label": "satisfied",
            "closing_reason": "SECRET_CLOSING_REASON",
            "note_reflective": "SECRET_REFLECTIVE_NOTE",
        },
        {"ok": True, "status": "ok"},
        call_index=6,
    )
    assert close_sum["args_summary"] == "label=satisfied"
    assert "SECRET_" not in close_sum["args_summary"]

    # 4. Diary never captures return_ids or leaks prose
    diary_sum = _summarize_tool_call_for_log(
        "read_diary",
        {"limit": 2, "secret_extra": "PRIVATE_PROSE"},
        {"ok": True, "entries": [{"id": "d1", "text": "PRIVATE"}]},
        call_index=7,
    )
    assert "return_ids" not in diary_sum
    assert "PRIVATE" not in diary_sum["args_summary"]


def test_cue_router_inventory_lists_loaded_block_names(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    lib_dir = materialize_starter_library(data_dir / "library")
    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps(
            {
                "name": "Azoth",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
            }
        ),
        encoding="utf-8",
    )
    shelf = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=comp_cfg)

    @dataclass
    class _FakeMatch:
        block_id: str
        match_arm: str
        loaded: bool

    cue_res = CueIndexLoadResult(
        status="ok",
        entries=(),
        source="cue_index_md",
        routable_blocks=2,
        total_blocks=2,
    )
    inv = _build_runtime_inventory(
        now_utc=dt.datetime(2026, 12, 13, 12, 0, tzinfo=dt.timezone.utc),
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="test-cheap",
        speaker=SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True),
        block_filter=lambda _b: True,
        library_dir=lib_dir,
        cue_load_result=cue_res,
        matched_cues=[
            _FakeMatch("threads", "deterministic", True),
            _FakeMatch("mistakes", "semantic", True),
            _FakeMatch("interests", "semantic", False),
        ],
    )
    assert "loaded=2 [mistakes, threads], hinted=1" in inv


def test_run_turn_stamps_call_index_on_tool_output_and_audit(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    lib_dir = materialize_starter_library(data_dir / "library")
    turns_db = data_dir / "db" / "turns.sqlite"
    locks_db = data_dir / "db" / "locks.sqlite"
    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps(
            {
                "name": "Azoth",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
            }
        ),
        encoding="utf-8",
    )
    now = dt.datetime(2026, 12, 13, 12, 0, tzinfo=dt.timezone.utc)
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Call Index Test", owner_username="sofia")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Check interests and search.",
            started_at=now.timestamp(),
            finished_at=now.timestamp(),
        )
        pending = create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="pending",
            started_at=now.timestamp() + 0.01,
        )
    finally:
        con.close()

    seen_tool_msgs: list[dict[str, Any]] = []

    class _LLM:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(self, _tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], **_kw: Any):
            self.step += 1
            for m in messages:
                if m.get("role") == "tool":
                    seen_tool_msgs.append(json.loads(m["content"]))
            if self.step == 1:
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall("c1", "load_block", {"block_id": "interests"}),
                        ToolCall("c2", "search_archive", {"query": "zzz_no_match_zzz"}),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=50,
                    completion_tokens=20,
                )
            else:
                yield StreamChunk(
                    "text",
                    "<shadow>Checked.</shadow>\nopened: neutral\nDone.\n<emotion>neutral | clear</emotion>",
                )
                yield StreamChunk(
                    "done",
                    tool_calls=(),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=60,
                    completion_tokens=15,
                )

    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pending["turn_id"],
            tier_id="cheap",
            client=_LLM(),
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            companion_cfg_path=comp_cfg,
            stats_dir=data_dir / "stats",
            logs_dir=data_dir / "logs",
            now_fn=lambda: now,
        )
    )

    assert len(seen_tool_msgs) == 2
    assert seen_tool_msgs[0]["call_index"] == 1
    assert seen_tool_msgs[1]["call_index"] == 2

    con2 = open_turns_db(turns_db)
    try:
        saved = get_turn(con2, pending["turn_id"])
        assert saved is not None
        audit = json.loads(saved["tool_calls_json"])
        assert [a["call_index"] for a in audit] == [1, 2]
        assert audit[0]["outcome_class"] == "ok"
        assert audit[1]["outcome_class"] == "empty"
    finally:
        con2.close()
