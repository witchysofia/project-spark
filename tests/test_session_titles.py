"""Tests for Phase 04c (A1-1): async non-blocking cheap-chip session titles,
sanitization, workload budget / .OFF gating, and race-safe SQLite rename guard."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

from companion.config import load_models_config
from companion.engine.session_titles import (
    MAX_REPLY_EXCERPT_CHARS,
    MAX_TITLE_CHARS,
    clean_generated_title,
    is_auto_session_title,
    maybe_spawn_session_title_thread,
)
from companion.guards.db import (
    create_session,
    create_turn,
    get_session,
    open_turns_db,
    update_session_title,
    update_session_title_if_matches,
)
from companion.llm.client import CompletionResult, LLMClient


class ScriptedTitleLLM(LLMClient):
    def __init__(
        self,
        response: str | Exception = "SQLite WAL Locking Tradeoffs",
        *,
        on_call: Any = None,
    ) -> None:
        super().__init__()
        self._response = response
        self._on_call = on_call
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> CompletionResult:
        self.calls.append(
            {
                "chip_id": tier.chip_id,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tools": tools,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        if callable(self._on_call):
            self._on_call()
        if isinstance(self._response, Exception):
            raise self._response
        return CompletionResult(
            content=self._response,
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=60,
            completion_tokens=8,
        )


def _seed_turn_one(turns_db: Path, *, title: str = "Session 1", second_turn: bool = False) -> str:
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title=title, owner_username="host")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            content="Let us inspect SQLite WAL locking tradeoffs tonight.",
            started_at=100.0,
            finished_at=100.0,
        )
        create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="done",
            content="WAL allows concurrent readers alongside a single BEGIN IMMEDIATE writer.",
            started_at=101.0,
            finished_at=102.0,
        )
        if second_turn:
            create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                status="done",
                content="Second reply.",
                started_at=105.0,
                finished_at=106.0,
            )
        return sess["session_id"]
    finally:
        con.close()


def test_clean_generated_title_strips_noise_and_caps_at_48_chars() -> None:
    raw = '<shadow>thinking</shadow>\n**Title:** "Nighttime `SQLite` Notes\x07."\nSecond line ignored'
    assert clean_generated_title(raw) == "Nighttime SQLite Notes"

    long_raw = "A Very Long Descriptive Title About Database Concurrency And Recovery Patterns"
    cleaned = clean_generated_title(long_raw)
    assert len(cleaned) <= MAX_TITLE_CHARS
    assert cleaned.startswith("A Very Long Descriptive Title")

    assert clean_generated_title("   ...---\"\"\"   ") == ""
    assert is_auto_session_title("Session 4") is True
    assert is_auto_session_title("Let us inspect SQLite WAL locking tradeoffs", "Let us inspect SQLite WAL locking tradeoffs tonight.") is True
    assert is_auto_session_title("the primary host's Custom Title", "Hello the companion") is False


def test_async_title_thread_runs_after_turn_one_on_cheap_with_bounded_excerpt(
    tmp_path: Path,
) -> None:
    turns_db = tmp_path / "turns.sqlite"
    stats_dir = tmp_path / "stats"
    switches_dir = tmp_path / "switches"
    logs_dir = tmp_path / "logs"

    opening_prompt = "Let us inspect SQLite WAL locking tradeoffs tonight."
    snippet_title = opening_prompt[:44].strip()
    session_id = _seed_turn_one(turns_db, title=snippet_title)

    long_reply = "<shadow>private shadow</shadow>" + ("R" * 1500)
    llm = ScriptedTitleLLM(response='"SQLite WAL Locking Notes"')

    thread = maybe_spawn_session_title_thread(
        session_id=session_id,
        initial_title=snippet_title,
        user_prompt=opening_prompt,
        assistant_reply=long_reply,
        turns_db_path=turns_db,
        models_cfg=load_models_config(),
        client=llm,
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        logs_dir=logs_dir,
    )
    assert thread is not None
    assert thread.daemon is True
    thread.join(timeout=5.0)
    assert not thread.is_alive()

    assert len(llm.calls) == 1
    call = llm.calls[0]
    assert call["chip_id"] == "cheap"
    assert call["tools"] is None
    assert call["max_tokens"] == 32
    assert call["temperature"] == 0.2
    user_payload = call["messages"][0]["content"]
    assert "private shadow" not in user_payload
    assert len(user_payload) < MAX_REPLY_EXCERPT_CHARS + 500

    con = open_turns_db(turns_db)
    try:
        sess = get_session(con, session_id)
        assert sess is not None
        assert sess["title"] == "SQLite WAL Locking Notes"
    finally:
        con.close()


def test_async_title_skips_turn_two_custom_title_and_off_switch(tmp_path: Path) -> None:
    turns_db = tmp_path / "turns.sqlite"
    stats_dir = tmp_path / "stats"
    switches_dir = tmp_path / "switches"
    logs_dir = tmp_path / "logs"

    # 1. Turn 2 -> skipped (0 LLM calls)
    sid_t2 = _seed_turn_one(turns_db, title="Session 1", second_turn=True)
    llm = ScriptedTitleLLM()
    assert (
        maybe_spawn_session_title_thread(
            session_id=sid_t2,
            initial_title="Session 1",
            user_prompt="Hi",
            assistant_reply="Hello",
            turns_db_path=turns_db,
            models_cfg=load_models_config(),
            client=llm,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
        )
        is None
    )
    assert llm.calls == []

    # 2. Custom human-chosen title -> skipped (0 LLM calls)
    sid_custom = _seed_turn_one(turns_db, title="Thesis Defense Prep")
    assert (
        maybe_spawn_session_title_thread(
            session_id=sid_custom,
            initial_title="Thesis Defense Prep",
            user_prompt="Quick check",
            assistant_reply="Ready.",
            turns_db_path=turns_db,
            models_cfg=load_models_config(),
            client=llm,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
        )
        is None
    )
    assert llm.calls == []

    # 3. session_titles.OFF switch -> skipped (0 LLM calls)
    switches_dir.mkdir(parents=True, exist_ok=True)
    (switches_dir / "session_titles.OFF").write_text("off\n", encoding="utf-8")
    sid_off = _seed_turn_one(turns_db, title="Session 3")
    assert (
        maybe_spawn_session_title_thread(
            session_id=sid_off,
            initial_title="Session 3",
            user_prompt="Hi",
            assistant_reply="Hello",
            turns_db_path=turns_db,
            models_cfg=load_models_config(),
            client=llm,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
        )
        is None
    )
    assert llm.calls == []


def test_race_safe_title_update_preserves_manual_rename(tmp_path: Path) -> None:
    turns_db = tmp_path / "turns.sqlite"
    session_id = _seed_turn_one(turns_db, title="Session 1")
    renamed_event = threading.Event()

    def _simulate_concurrent_manual_rename() -> None:
        con = open_turns_db(turns_db)
        try:
            update_session_title(con, session_id, "the primary host Manual Rename")
        finally:
            con.close()
        renamed_event.set()

    llm = ScriptedTitleLLM(
        response="Late Auto Title",
        on_call=_simulate_concurrent_manual_rename,
    )
    thread = maybe_spawn_session_title_thread(
        session_id=session_id,
        initial_title="Session 1",
        user_prompt="Hello",
        assistant_reply="Hi there.",
        turns_db_path=turns_db,
        models_cfg=load_models_config(),
        client=llm,
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
        logs_dir=tmp_path / "logs",
    )
    assert thread is not None
    thread.join(timeout=5.0)
    assert renamed_event.is_set()

    con = open_turns_db(turns_db)
    try:
        sess = get_session(con, session_id)
        assert sess is not None
        assert sess["title"] == "the primary host Manual Rename"
        # Direct helper test: mismatched expected title returns False
        assert update_session_title_if_matches(con, session_id, "Session 1", "Other") is False
        assert update_session_title_if_matches(con, session_id, "the primary host Manual Rename", "Confirmed") is True
    finally:
        con.close()
