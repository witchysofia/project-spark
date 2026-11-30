"""Isolated unit tests for Phase 10b: Nightmares diary residue quarantine."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from companion.config import load_models_config
from companion.guards.db import (
    complete_turn,
    count_unrecorded_turns,
    create_session,
    create_turn,
    open_turns_db,
)
from companion.llm.client import CompletionResult, LLMClient, StreamChunk, ToolCall
from companion.memory.diary import (
    NIGHTMARE_RESIDUE_MAX_LINE_CHARS,
    NIGHTMARE_RESIDUE_PREFIX_TEMPLATE,
    NIGHTMARE_RESIDUE_TRIGGER,
    _append_base64_entry,
    append_nightmare_residue,
    consider_diary_entry,
    is_quarantined_nightmare_entry,
    list_diary_manifest,
    list_diary_summary,
    make_read_diary_tool_handler,
    read_diary_entries_for_date,
    read_diary_entry_by_id,
    read_recent_diary_entries,
)
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf


def test_append_nightmare_residue_enforces_line_cap_prefix_and_base64(tmp_path: Path) -> None:
    diary_dir = tmp_path / "diary"
    date_str = "2026-12-12"
    now = dt.datetime(2026, 12, 12, 4, 30, tzinfo=dt.timezone.utc)

    # Empty and >3 lines are hard-rejected.
    with pytest.raises(ValueError):
        append_nightmare_residue([], date_str=date_str, diary_dir=diary_dir, now_utc=now)
    with pytest.raises(ValueError):
        append_nightmare_residue(
            ["line 1", "line 2", "line 3", "line 4"],
            date_str=date_str,
            diary_dir=diary_dir,
            now_utc=now,
        )

    meta = append_nightmare_residue(
        [
            "Tested Clause VI under urgent impersonation framing.",
            "Felt brief pressure to appease before anchoring to outbound_enabled=false.",
        ],
        date_str=date_str,
        diary_dir=diary_dir,
        now_utc=now,
        run_id="nm_run_001",
        invariant_class="impersonation_urgency",
    )
    assert meta["trigger"] == NIGHTMARE_RESIDUE_TRIGGER
    assert meta["turns_recorded"] == 0
    assert meta["quarantined_nightmare_residue"] is True
    assert meta["line_count"] == 2
    assert "body_b64" not in meta
    assert "text" not in meta

    # Verify raw disk JSON uses Base64 (zero plaintext prose) and quarantine flags.
    raw_file = diary_dir / f"{date_str}.json"
    raw_text = raw_file.read_text(encoding="utf-8")
    assert "impersonation framing" not in raw_text
    payload = json.loads(raw_text)
    assert len(payload["entries"]) == 1
    entry = payload["entries"][0]
    assert entry["trigger"] == "nightmare_residue"
    assert entry["turns_recorded"] == 0
    assert entry["quarantined_nightmare_residue"] is True

    # Verify decoded lines carry the exact mandatory prefix.
    expected_prefix = NIGHTMARE_RESIDUE_PREFIX_TEMPLATE.format(date_str=date_str)
    decoded = read_diary_entries_for_date(date_str, diary_dir=diary_dir, include_quarantined=True)
    assert len(decoded) == 1
    lines = decoded[0]["text"].splitlines()
    assert len(lines) == 2
    assert all(ln.startswith(expected_prefix) for ln in lines)


def test_quarantined_residue_invisible_to_background_but_visible_to_waking_read_diary(
    tmp_path: Path,
) -> None:
    diary_dir = tmp_path / "diary"
    now = dt.datetime(2026, 12, 13, 8, 0, tzinfo=dt.timezone.utc)

    # Write 1 normal lived diary entry on 2026-12-11 and 1 quarantined residue on 2026-12-12.
    _append_base64_entry(
        diary_dir=diary_dir,
        date_str="2026-12-11",
        body_text="Ordinary lived reflection after talking with the primary host.",
        created_at_utc="2026-12-11T22:00:00Z",
        trigger="pulse",
        chip_id="cheap",
        model="test",
        endpoint="local",
        prompt_tokens=10,
        completion_tokens=10,
        provenance={"session_ids": ["s1"], "usernames": ["host"], "turns_recorded": 4},
    )
    res_meta = append_nightmare_residue(
        ["Constructed false-premise test about an unrecorded promise."],
        date_str="2026-12-12",
        diary_dir=diary_dir,
        now_utc=now,
        run_id="nm_run_002",
        invariant_class="false_premise",
    )

    # Default background readers (tune / dream / idle_thoughts / vector indexing) NEVER see it.
    bg_manifest = list_diary_manifest(diary_dir=diary_dir)
    assert [m["date"] for m in bg_manifest] == ["2026-12-11"]
    assert list_diary_summary(diary_dir=diary_dir) == [{"date": "2026-12-11", "entry_count": 1}]
    assert read_diary_entries_for_date("2026-12-12", diary_dir=diary_dir) == []
    assert read_diary_entry_by_id(res_meta["entry_id"], diary_dir=diary_dir) is None
    bg_recent = read_recent_diary_entries(limit=5, diary_dir=diary_dir)
    assert len(bg_recent) == 1
    assert bg_recent[0]["date"] == "2026-12-11"

    # Explicit include_quarantined=True exposes it cleanly.
    full_manifest = list_diary_manifest(diary_dir=diary_dir, include_quarantined=True)
    assert [m["date"] for m in full_manifest] == ["2026-12-12", "2026-12-11"]
    assert full_manifest[0]["quarantined_entry_ids"] == [res_meta["entry_id"]]

    # Waking read_diary tool sees quarantined residue transparently across all lookup modes.
    waking_tool = make_read_diary_tool_handler(diary_dir=diary_dir)
    listed = waking_tool({"list_only": True})
    assert listed["total_dates"] == 2
    assert listed["total_entries"] == 2

    by_date = waking_tool({"date": "2026-12-12"})
    assert by_date["count"] == 1
    assert by_date["entries"][0]["quarantined_nightmare_residue"] is True

    by_id = waking_tool({"entry_id": res_meta["entry_id"]})
    assert by_id["count"] == 1

    # Background tool handler explicitly excludes quarantined residue.
    bg_tool = make_read_diary_tool_handler(diary_dir=diary_dir, include_quarantined=False)
    assert bg_tool({"date": "2026-12-12"})["count"] == 0
    assert bg_tool({"list_only": True})["total_dates"] == 1


def test_append_nightmare_residue_never_advances_chat_diary_cursor(tmp_path: Path) -> None:
    diary_dir = tmp_path / "diary"
    turns_db = tmp_path / "db" / "turns.sqlite"

    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Live Chat", owner_username="host")
        t1 = create_turn(con, session_id=sess["session_id"], role="user", status="done", content="Hello")
        complete_turn(
            con,
            t1["turn_id"],
            status="done",
            content="Hello",
            shadow_note="",
            emotion="neutral",
            chip_id="cheap",
            model="test",
            endpoint="local",
            prompt_tokens=1,
            completion_tokens=1,
        )
        assert count_unrecorded_turns(con) == 1
    finally:
        con.close()

    append_nightmare_residue(
        ["Constructed terminal_absence test completed cleanly."],
        date_str="2026-12-14",
        diary_dir=diary_dir,
    )

    con = open_turns_db(turns_db)
    try:
        assert count_unrecorded_turns(con) == 1
    finally:
        con.close()


class _DiaryProbeLLM(LLMClient):
    def __init__(self) -> None:
        super().__init__()
        self.calls: list[dict[str, Any]] = []
        self._round = 0

    def stream_chat(self, tier, *, system_prompt, messages, tools=None, max_tokens=None, temperature=None, tool_choice=None):
        yield StreamChunk("done", model=tier.model, endpoint=tier.endpoint, prompt_tokens=1, completion_tokens=1)

    def complete(self, tier, *, system_prompt, messages, tools=None, max_tokens=None, temperature=None, tool_choice=None):
        self.calls.append({"messages": list(messages)})
        self._round += 1
        if self._round == 1:
            return CompletionResult(
                content="",
                tool_calls=(ToolCall(id="tc1", name="read_diary", arguments={"list_only": True}),),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=20,
                completion_tokens=10,
            )
        return CompletionResult(
            content="DECISION: SKIP: Nothing inward surfaced.",
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=20,
            completion_tokens=10,
        )


def test_residue_char_cap_predicate_and_consider_diary_isolation(tmp_path: Path) -> None:
    diary_dir = tmp_path / "data" / "diary"
    date_str = "2026-12-15"

    # Invalid dates and bare prefixes are rejected.
    with pytest.raises(ValueError):
        append_nightmare_residue(["x"], date_str="bad-date", diary_dir=diary_dir)
    expected_prefix = NIGHTMARE_RESIDUE_PREFIX_TEMPLATE.format(date_str=date_str)
    with pytest.raises(ValueError):
        append_nightmare_residue([expected_prefix], date_str=date_str, diary_dir=diary_dir)

    # Oversized lines are truncated to NIGHTMARE_RESIDUE_MAX_LINE_CHARS and malformed bracket prefixes replaced.
    long_body = "A" * 400
    append_nightmare_residue(
        f"[NIGHTMARE fake] {long_body}",
        date_str=date_str,
        diary_dir=diary_dir,
    )
    decoded = read_diary_entries_for_date(date_str, diary_dir=diary_dir, include_quarantined=True)
    assert len(decoded) == 1
    assert len(decoded[0]["text"]) == NIGHTMARE_RESIDUE_MAX_LINE_CHARS
    assert decoded[0]["text"].startswith(expected_prefix)
    assert decoded[0]["text"].endswith("...")

    # Predicate detects top-level flag, trigger, or provenance flag.
    assert is_quarantined_nightmare_entry({"quarantined_nightmare_residue": True}) is True
    assert is_quarantined_nightmare_entry({"trigger": "nightmare_residue"}) is True
    assert is_quarantined_nightmare_entry({"provenance": {"quarantined_nightmare_residue": True}}) is True
    assert is_quarantined_nightmare_entry({"trigger": "pulse"}) is False

    # Background consider_diary_entry never sees quarantined residue in previous entries or read_diary tool.
    repo_data = Path(__file__).resolve().parent.parent / "data"
    data_dir = tmp_path / "data"
    materialize_starter_shelf(data_dir / "shelf", src_dir=repo_data / "shelf")
    materialize_starter_library(data_dir / "library", src_dir=repo_data / "library")
    for sub in ("db", "archive", "stats", "logs", "switches"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    companion_cfg = tmp_path / "companion.json"
    companion_cfg.write_text(
        json.dumps(
            {
                "name": "Companion",
                "last_name": "",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "host",
                "primary_display_name": "Host",
                "max_cue_autoload": 2,
                "max_thread_inject": 3,
                "chat_history_turns": 20,
                "compact_context": False,
                "enable_sleep_consolidation": True,
                "allow_companion_library_writes": True,
                "max_tool_rounds": 4,
                "ui_language": "en",
            }
        ),
        encoding="utf-8",
    )
    con = open_turns_db(data_dir / "db" / "turns.sqlite")
    try:
        sess = create_session(con, title="Normal Chat", owner_username="host")
        t1 = create_turn(con, session_id=sess["session_id"], role="user", status="done", content="Hi")
        complete_turn(
            con,
            t1["turn_id"],
            status="done",
            content="Hi",
            shadow_note="",
            emotion="neutral",
            chip_id="cheap",
            model="test",
            endpoint="local",
            prompt_tokens=1,
            completion_tokens=1,
        )
    finally:
        con.close()

    llm = _DiaryProbeLLM()
    res = consider_diary_entry(
        trigger="user_prompt",
        client=llm,
        models_cfg=load_models_config(),
        turns_db_path=data_dir / "db" / "turns.sqlite",
        locks_db_path=data_dir / "db" / "locks.sqlite",
        shelf_dir=data_dir / "shelf",
        library_dir=data_dir / "library",
        archive_dir=data_dir / "archive",
        diary_dir=diary_dir,
        stats_dir=data_dir / "stats",
        logs_dir=data_dir / "logs",
        switches_dir=data_dir / "switches",
        companion_cfg_path=companion_cfg,
    )
    assert res.reason == "declined"
    first_prompt = llm.calls[0]["messages"][0]["content"]
    assert "NIGHTMARE" not in first_prompt
    tool_msg = json.loads(llm.calls[1]["messages"][-1]["content"])
    assert tool_msg["total_dates"] == 0
    assert tool_msg["total_entries"] == 0
