"""Regression tests for D6 (`sug_f88c4111c42f`): per-turn tool call log inside shadow note."""

from __future__ import annotations

from pathlib import Path

from companion.engine.turn_loop import _summarize_tool_call_for_log
from companion.guards.db import (
    complete_turn,
    create_session,
    create_turn,
    get_turn,
    open_turns_db,
    parse_tool_calls_json,
)
from companion.views import _render_shadow_partial


def test_tool_call_log_summarizer_redacts_diary_and_scratchpad_prose() -> None:
    diary_entry = _summarize_tool_call_for_log(
        "read_diary",
        {"date": "2026-12-12", "entry": "SUPER_PRIVATE_DIARY_PROSE"},
        {"status": "ok", "outcome_state": "SUCCEEDED (READ-ONLY)"},
    )
    assert diary_entry["name"] == "read_diary"
    assert "date=2026-12-12" in diary_entry["args_summary"]
    assert "SUPER_PRIVATE_DIARY_PROSE" not in diary_entry["args_summary"]

    sp_entry = _summarize_tool_call_for_log(
        "manage_scratchpad",
        {"action": "add", "label": "SECRET_LABEL", "text": "SECRET_SCRATCHPAD_NOTE"},
        {"status": "added", "outcome_state": "SUCCEEDED AND WROTE"},
    )
    assert sp_entry["name"] == "manage_scratchpad"
    assert "action=add" in sp_entry["args_summary"]
    assert "SECRET_LABEL" not in sp_entry["args_summary"]
    assert "SECRET_SCRATCHPAD_NOTE" not in sp_entry["args_summary"]

    failed_entry = _summarize_tool_call_for_log(
        "load_block",
        {"block_id": "missing_block"},
        {
            "status": "refused",
            "outcome_state": "FAILED / UNEXPECTED",
            "error": "block 'missing_block' not found",
        },
    )
    assert failed_entry["outcome_state"] == "FAILED / UNEXPECTED"
    assert "missing_block" in failed_entry["args_summary"]
    assert "not found" in failed_entry["error"]


def test_complete_turn_persists_tool_calls_json_and_shadow_partial_renders_nested_details(
    tmp_path: Path,
) -> None:
    con = open_turns_db(tmp_path / "turns.sqlite")
    try:
        sess = create_session(con, title="Tool Log Test", owner_username="sofia")
        turn = create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            speaker="Companion",
            status="pending",
            content="",
            shadow_note="",
            emotion="neutral",
            chip_id="cheap",
        )
        calls = [
            {
                "name": "load_block",
                "args_summary": "block_id=threads",
                "outcome_state": "SUCCEEDED (READ-ONLY)",
                "status": "ok",
                "error": "",
            },
            {
                "name": "manage_threads",
                "args_summary": "action=append_thread, thread_id=thr-1",
                "outcome_state": "SUCCEEDED AND WROTE",
                "status": "updated",
                "error": "",
            },
        ]
        complete_turn(
            con,
            turn["turn_id"],
            content="Updated thread cleanly.",
            shadow_note="Checked threads and appended note.",
            emotion="satisfied",
            tool_calls=calls,
            chip_id="cheap",
            model="deepseek-chat",
            endpoint="https://example.invalid",
            prompt_tokens=100,
            completion_tokens=40,
        )
        loaded = get_turn(con, turn["turn_id"])
        assert loaded is not None
        parsed = parse_tool_calls_json(loaded["tool_calls_json"])
        assert len(parsed) == 2
        assert parsed[0]["name"] == "load_block"
        assert parsed[1]["name"] == "manage_threads"
    finally:
        con.close()

    # Non-empty tool_calls renders collapsed nested <details> inside shadow note.
    html_with = _render_shadow_partial(
        shadow_note="Checked threads.",
        chip_id="cheap",
        model="deepseek-chat",
        endpoint="https://example.invalid",
        tool_calls=parsed,
    )
    assert '<details class="tool-calls-details">' in html_with
    assert "Tool calls (2)" in html_with
    assert "<code>load_block</code>" in html_with
    assert "block_id=threads" in html_with
    assert "<code>manage_threads</code>" in html_with

    # Zero tool calls omits the nested <details> completely.
    html_empty = _render_shadow_partial(
        shadow_note="No tools needed.",
        chip_id="cheap",
        model="deepseek-chat",
        endpoint="https://example.invalid",
        tool_calls=[],
    )
    assert "tool-calls-details" not in html_empty
    assert "Tool calls" not in html_empty
