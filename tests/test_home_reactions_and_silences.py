"""Tests for Part A: Home 5-silence vocabulary, emoji reactions, and zero-ceremony reaction-only turns."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from companion.auth import SpeakerIdentity
from companion.config import CompanionSettings, ModelTierConfig, ModelsConfig
from companion.engine.turn_loop import (
    CANONICAL_SILENCE_KINDS,
    _format_assistant_history_content,
    is_waiting_silence_kind,
    normalize_silence_kind,
    run_turn,
)
from companion.guards.db import (
    TURNS_EXPECTED_TABLES,
    add_turn_reaction,
    create_session,
    create_turn,
    format_silence_turn_summary,
    get_turn,
    open_turns_db,
    parse_reactions_json,
)
from companion.llm.client import StreamChunk, ToolCall
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.views import _enrich_turns_for_template


def _models_cfg() -> ModelsConfig:
    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="mock-model",
        endpoint="https://example.invalid/v1/chat/completions",
        api_key_env="DUMMY_KEY",
        max_tokens=1024,
        temperature=0.5,
    )
    return ModelsConfig(
        tiers={"cheap": tier},
        default_chat_tier="cheap",
        background_jobs={},
    )


def _setup_env(tmp_path: Path) -> dict[str, Any]:
    shelf = materialize_starter_shelf(tmp_path / "shelf")
    lib = materialize_starter_library(tmp_path / "library")
    turns_db = tmp_path / "turns.sqlite"
    locks_db = tmp_path / "locks.sqlite"
    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps(
            {
                "name": "Resident",
                "primary_username": "host",
                "primary_display_name": "Host",
                "timezone": "UTC",
                "read_no_reply_enabled": True,
                "tool_turn_format_enabled": True,
            }
        ),
        encoding="utf-8",
    )
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Home Reactions", owner_username="host")
        u_turn = create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            speaker="Host",
            status="done",
            content="Got it, thanks for checking!",
        )
        a_turn = create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            speaker="Resident",
            status="pending",
            content="",
        )
    finally:
        con.close()
    return {
        "shelf": shelf,
        "lib": lib,
        "turns_db": turns_db,
        "locks_db": locks_db,
        "comp_cfg": comp_cfg,
        "session_id": sess["session_id"],
        "user_turn_id": u_turn["turn_id"],
        "assistant_turn_id": a_turn["turn_id"],
    }


def _primary_speaker() -> SpeakerIdentity:
    return SpeakerIdentity(
        username="host",
        display_name="Host",
        trust_tier="primary",
        is_primary=True,
    )


class _ScriptedStreamLLM:
    def __init__(self, rounds: list[list[StreamChunk]]) -> None:
        self._rounds = list(rounds)
        self.calls: list[dict[str, Any]] = []

    def stream_chat(self, tier: ModelTierConfig, **kwargs: Any):
        self.calls.append(kwargs)
        chunks = self._rounds.pop(0) if self._rounds else [StreamChunk(kind="done", model=tier.model, endpoint=tier.endpoint)]
        yield from chunks


def test_silence_kind_vocabulary_and_db_reactions_invariant(tmp_path: Path) -> None:
    assert CANONICAL_SILENCE_KINDS == {"waiting", "completion", "declining", "ignored", "system"}
    assert normalize_silence_kind("completion") == "completion"
    assert normalize_silence_kind("waiting") == "waiting"
    assert normalize_silence_kind("buffering") == "buffering"
    assert normalize_silence_kind("done") == "completion"
    assert normalize_silence_kind("ignored") == "ignored"
    assert normalize_silence_kind("declining") == "declining"
    # Model cannot spoof reserved 'system' silence kind
    assert normalize_silence_kind("system", allow_system=False) == "other"
    assert normalize_silence_kind("system", allow_system=True) == "system"
    assert is_waiting_silence_kind("waiting") is True
    assert is_waiting_silence_kind("buffering") is True
    assert is_waiting_silence_kind("completion") is False

    db_path = tmp_path / "turns.sqlite"
    con = open_turns_db(db_path)
    try:
        tables = {r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()}
        assert tables == TURNS_EXPECTED_TABLES
        sess = create_session(con, title="Rx", owner_username="host")
        u = create_turn(con, session_id=sess["session_id"], role="user", status="done", content="Nice!")
        rx1 = add_turn_reaction(con, u["turn_id"], emoji="👍", speaker="Resident", by_turn_id="a1", created_at_utc="2026-12-19T12:00:00Z")
        assert len(rx1) == 1
        # Duplicate (emoji, speaker) is idempotent
        rx2 = add_turn_reaction(con, u["turn_id"], emoji="👍", speaker="Resident", by_turn_id="a2", created_at_utc="2026-12-19T12:00:05Z")
        assert len(rx2) == 1
        row = get_turn(con, u["turn_id"])
        assert row is not None
        assert parse_reactions_json(row["reactions_json"])[0]["emoji"] == "👍"
        summary = format_silence_turn_summary({"silence_kind": "completion", "reactions_json": row["reactions_json"]})
        assert "reacted 👍" in summary
        assert "kind=completion" in summary
    finally:
        con.close()


def test_home_completion_silence_and_reaction_only_require_no_shadow_or_emotion(tmp_path: Path) -> None:
    env = _setup_env(tmp_path)
    cfg = _models_cfg()
    t0 = dt.datetime(2026, 12, 19, 15, 0, 0, tzinfo=dt.timezone.utc)

    # 1. Reaction-only turn with completion silence (zero turn_open/turn_close/shadow/emotion!)
    llm = _ScriptedStreamLLM(
        [
            [
                StreamChunk(
                    kind="done",
                    model="mock-model",
                    endpoint="https://example.invalid",
                    prompt_tokens=50,
                    completion_tokens=10,
                    tool_calls=(
                        ToolCall(
                            id="rx_1",
                            name="react_to_message",
                            arguments={
                                "emoji": "✨",
                                "complete_with_silence_kind": "completion",
                            },
                        ),
                    ),
                )
            ]
        ]
    )
    events = list(
        run_turn(
            session_id=env["session_id"],
            turn_id=env["assistant_turn_id"],
            tier_id="cheap",
            speaker=_primary_speaker(),
            client=llm,
            models_cfg=cfg,
            companion_cfg_path=env["comp_cfg"],
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf"],
            library_dir=env["lib"],
            stats_dir=tmp_path / "stats",
            logs_dir=tmp_path / "logs",
            drafts_dir=tmp_path / "drafts",
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            diary_dir=tmp_path / "diary",
            shelf_proposals_dir=tmp_path / "shelf_proposals",
            switches_dir=tmp_path / "switches",
            now_fn=lambda: t0,
        )
    )
    ev_names = [e.event for e in events]
    assert "reaction" in ev_names
    assert "token" not in ev_names
    done_ev = next(e for e in events if e.event == "done")
    assert done_ev.data["status"] == "read_no_reply"
    assert done_ev.data["silence_kind"] == "completion"
    assert done_ev.data["shadow_note"] == ""
    assert done_ev.data["emotion_source"] == "silent"

    # Zero format failures recorded!
    fmt_log = tmp_path / "stats" / "format_failures.jsonl"
    assert not fmt_log.exists()

    con = open_turns_db(env["turns_db"])
    try:
        u_row = get_turn(con, env["user_turn_id"])
        a_row = get_turn(con, env["assistant_turn_id"])
        assert u_row is not None and a_row is not None
        assert parse_reactions_json(u_row["reactions_json"])[0]["emoji"] == "✨"
        assert a_row["status"] == "read_no_reply"
        assert a_row["silence_kind"] == "completion"
        assert json.loads(a_row["tool_calls_json"])[0]["name"] == "react_to_message"
        hist = _format_assistant_history_content(a_row, tool_turn_format_active=True)
        assert "reacted=✨" in hist
        assert "kind=completion" in hist

        enriched = _enrich_turns_for_template([u_row, a_row])
        assert enriched[0]["reactions"][0]["emoji"] == "✨"
        assert enriched[0]["read_receipt"]["label"] == "✓✓ Read · complete"
    finally:
        con.close()


def test_mark_read_no_reply_refuses_system_kind_and_accepts_ignored(tmp_path: Path) -> None:
    env = _setup_env(tmp_path)
    cfg = _models_cfg()
    t0 = dt.datetime(2026, 12, 19, 15, 5, 0, tzinfo=dt.timezone.utc)

    llm = _ScriptedStreamLLM(
        [
            [
                StreamChunk(
                    kind="done",
                    model="mock-model",
                    endpoint="https://example.invalid",
                    tool_calls=(ToolCall(id="s_bad", name="mark_read_no_reply", arguments={"silence_kind": "system"}),),
                )
            ],
            [
                StreamChunk(
                    kind="done",
                    model="mock-model",
                    endpoint="https://example.invalid",
                    tool_calls=(ToolCall(id="s_ok", name="mark_read_no_reply", arguments={"silence_kind": "ignored"}),),
                )
            ],
        ]
    )
    events = list(
        run_turn(
            session_id=env["session_id"],
            turn_id=env["assistant_turn_id"],
            tier_id="cheap",
            speaker=_primary_speaker(),
            client=llm,
            models_cfg=cfg,
            companion_cfg_path=env["comp_cfg"],
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf"],
            library_dir=env["lib"],
            stats_dir=tmp_path / "stats",
            logs_dir=tmp_path / "logs",
            drafts_dir=tmp_path / "drafts",
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            diary_dir=tmp_path / "diary",
            shelf_proposals_dir=tmp_path / "shelf_proposals",
            switches_dir=tmp_path / "switches",
            now_fn=lambda: t0,
        )
    )
    done_ev = next(e for e in events if e.event == "done")
    assert done_ev.data["status"] == "read_no_reply"
    assert done_ev.data["silence_kind"] == "ignored"
