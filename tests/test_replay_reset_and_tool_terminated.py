"""Tests for sug_9f5f52dd3886: dedicated SSE replay_reset event and tool-terminated prose turns."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, get_turn, open_turns_db
from companion.llm.client import CompletionResult, StreamChunk, ToolCall
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf


class _ScriptedLLM:
    def __init__(self, rounds: list[list[StreamChunk]]) -> None:
        self._rounds = list(rounds)
        self.calls = 0

    def stream_chat(self, *_args: Any, **_kwargs: Any):
        idx = self.calls
        self.calls += 1
        yield from self._rounds[idx]

    def complete(self, *_args: Any, **_kwargs: Any) -> CompletionResult:
        return CompletionResult(
            content="neutral",
            tool_calls=(),
            chip_id="local",
            model="test-local",
            endpoint="http://localhost:1",
            prompt_tokens=10,
            completion_tokens=2,
        )


def test_tool_terminated_turn_with_prior_prose_not_misclassified_as_empty_visible_reply(
    tmp_path: Path,
) -> None:
    """Prose streamed in Round 1 + trailing tool call + empty Round 2 MUST NOT fire empty_visible_reply."""
    data_dir = tmp_path / "data"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    lib_dir = materialize_starter_library(data_dir / "library")
    turns_db = data_dir / "db" / "turns.sqlite"
    locks_db = data_dir / "db" / "locks.sqlite"
    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps(
            {
                "name": "Morgana",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
            }
        ),
        encoding="utf-8",
    )

    now = dt.datetime(2026, 12, 13, 10, 0, tzinfo=dt.timezone.utc)
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Tool Tail Test", owner_username="sofia")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Check the block and answer.",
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

    rounds = [
        # Round 1: shadow + opened + visible prose + emotion + trailing tool call
        [
            StreamChunk(
                "text",
                "<shadow>Checked interests.</shadow>\nopened: intrigued\n"
                "Everything is ready on my end, closing the lookup now.\n"
                "<emotion>intrigued | checked cleanly</emotion>",
            ),
            StreamChunk(
                "done",
                tool_calls=(ToolCall("tc1", "load_block", {"block_id": "interests"}),),
                model="deepseek-chat",
                endpoint="https://api.deepseek.com/chat/completions",
                prompt_tokens=100,
                completion_tokens=40,
            ),
        ],
        # Round 2: empty text after the trailing tool call returns (normal tool-terminated turn!)
        [
            StreamChunk(
                "done",
                tool_calls=(),
                model="deepseek-chat",
                endpoint="https://api.deepseek.com/chat/completions",
                prompt_tokens=120,
                completion_tokens=0,
            ),
        ],
    ]
    client = _ScriptedLLM(rounds)

    events = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pending["turn_id"],
            tier_id="cheap",
            client=client,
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

    # Zero format re-emit occurred (only 2 LLM calls, not 3!)
    assert client.calls == 2
    assert not any(ev.event == "token" and ev.data.get("replay") for ev in events)
    done_evs = [ev for ev in events if ev.event == "done"]
    assert len(done_evs) == 1
    assert "Everything is ready on my end" in done_evs[0].data["content"]
    assert done_evs[0].data["emotion"] == "intrigued"

    con2 = open_turns_db(turns_db)
    try:
        saved = get_turn(con2, pending["turn_id"])
        assert saved is not None
        assert saved["status"] == "done"
        assert "Everything is ready on my end" in saved["content"]
    finally:
        con2.close()


def test_sse_replay_reset_event_never_injects_span_markup_into_token_channel() -> None:
    """Verify SSE emitter and templates use dedicated `event: replay_reset` instead of `<span data-replay>`."""
    root = Path(__file__).resolve().parent.parent
    views_text = (root / "companion" / "views.py").read_text(encoding="utf-8")
    pending_tpl = (
        root / "companion" / "templates" / "companion" / "partials" / "_turn_exchange_pending.html"
    ).read_text(encoding="utf-8")
    base_tpl = (root / "companion" / "templates" / "companion" / "base.html").read_text(encoding="utf-8")

    assert 'format_sse_event("replay_reset", "1")' in views_text
    assert '<span data-replay="1">' not in views_text
    assert 'sse-swap="replay_reset"' in pending_tpl
    assert 'swapType === "replay_reset"' in base_tpl
