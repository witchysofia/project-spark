"""Tests for sug_482760e2b379 + sug_a769303e6ebc: turn_open / terminal turn_close tool protocol."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from companion.engine.turn_format_tools import (
    TURN_FORMAT_MAX_ATTEMPTS_PER_TOOL,
    TURN_FORMAT_MAX_ATTEMPTS_PER_TURN,
    TurnFormatState,
    build_turn_close_schema,
    build_turn_open_schema,
    is_terminal_tool_schema,
)
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, get_turn, open_turns_db
from companion.llm.client import CompletionResult, StreamChunk, ToolCall
from companion.memory.emotion_telemetry import infer_emotion_salience_adjustment
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf


def _setup_turn(
    tmp_path: Path,
    *,
    user_text: str = "Check my interests and answer.",
    read_no_reply_enabled: bool = True,
) -> dict[str, Any]:
    data_dir = tmp_path / "data"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    lib_dir = materialize_starter_library(data_dir / "library")
    (lib_dir / "interests.json").write_text(
        json.dumps(
            {
                "id": "interests",
                "summary": "Interests",
                "cross_links": [],
                "claims": [
                    {
                        "id": "int_1",
                        "text": "Clockwork automata built in 1739 by Vaucanson",
                        "evidence": "READ",
                        "status": "active",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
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
                "tool_turn_format_enabled": True,
                "read_no_reply_enabled": read_no_reply_enabled,
            }
        ),
        encoding="utf-8",
    )
    now = dt.datetime(2026, 12, 13, 12, 0, tzinfo=dt.timezone.utc)
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Tool Format Session", owner_username="sofia")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content=user_text,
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
    return {
        "data_dir": data_dir,
        "shelf_dir": shelf_dir,
        "lib_dir": lib_dir,
        "turns_db": turns_db,
        "locks_db": locks_db,
        "comp_cfg": comp_cfg,
        "session_id": sess["session_id"],
        "turn_id": pending["turn_id"],
        "now": now,
    }


def test_turn_format_unit_schemas_validation_unverified_and_3_6_retry_caps() -> None:
    open_s = build_turn_open_schema({"neutral": "calm", "intrigued": "curious"})
    close_s = build_turn_close_schema({"neutral": "calm", "intrigued": "curious"})
    assert is_terminal_tool_schema(close_s) is True
    assert is_terminal_tool_schema(open_s) is False
    assert open_s["parameters"]["properties"]["opening_label"]["enum"] == ["neutral", "intrigued"]
    assert close_s["parameters"]["properties"]["closing_label"]["enum"] == ["neutral", "intrigued"]
    assert infer_emotion_salience_adjustment(emotion_source="tool_close", settled_emotion="intrigued") > 0.0
    assert infer_emotion_salience_adjustment(emotion_source="tool_unclosed", settled_emotion="intrigued") == 0.0

    st = TurnFormatState()
    assert st.max_attempts_per_tool == TURN_FORMAT_MAX_ATTEMPTS_PER_TOOL == 3
    assert st.max_attempts_per_turn == TURN_FORMAT_MAX_ATTEMPTS_PER_TURN == 6

    # 1. Empty array `claim: []` rejected by validation
    bad_empty = st.validate_and_apply_open(
        {
            "opening_label": "intrigued",
            "opening_reason": "Curious",
            "note_prospective": "none",
            "claim": [],
        },
        allowed_emotions=["neutral", "intrigued"],
        known_library_block_ids=frozenset({"interests", "threads"}),
        loaded_block_ids={"interests"},
        turn_tool_calls_audit=[],
        turn_tool_raw_outputs={},
    )
    assert bad_empty["ok"] is False and bad_empty["retry_allowed"] is True and bad_empty["retries_remaining"] == 2

    # 2. Naming an unloaded block (`threads`) in note_prospective rejected
    bad_unloaded = st.validate_and_apply_open(
        {
            "opening_label": "intrigued",
            "opening_reason": "Curious",
            "note_prospective": "Checked `threads` for open items.",
            "claim": "none",
        },
        allowed_emotions=["neutral", "intrigued"],
        known_library_block_ids=frozenset({"interests", "threads"}),
        loaded_block_ids={"interests"},
        turn_tool_calls_audit=[],
        turn_tool_raw_outputs={},
    )
    assert bad_unloaded["ok"] is False and "threads" in bad_unloaded["error"] and bad_unloaded["retries_remaining"] == 1

    # 3. Bad pointer call=99 FAILS OPEN on turn and stores `unverified` marker!
    unver = st.validate_and_apply_open(
        {
            "opening_label": "intrigued",
            "opening_reason": "Curious",
            "note_prospective": "nenhum",
            "claim": [{"kind": "tool_call", "call": 99}],
            "checked": "I stated that 42 items exist.",
        },
        allowed_emotions=["neutral", "intrigued"],
        known_library_block_ids=frozenset({"interests", "threads"}),
        loaded_block_ids={"interests"},
        turn_tool_calls_audit=[],
        turn_tool_raw_outputs={},
    )
    assert unver["ok"] is True
    assert unver["claim_verification"] == "unverified"
    assert st.open_accepted is True
    assert st.claim_status == "unverified"
    assert "claim [unverified]" in st.render_shadow_note()


def test_research_then_turn_open_then_streamed_prose_then_terminal_turn_close(tmp_path: Path) -> None:
    env = _setup_turn(tmp_path)
    seen_tools_by_round: list[list[dict[str, Any]]] = []

    class _HappyLLM:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(self, _tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, **_kw: Any):
            self.step += 1
            seen_tools_by_round.append(list(tools or []))
            if self.step == 1:
                # Round 1: Research tool FIRST (no visible prose)
                yield StreamChunk(
                    "done",
                    tool_calls=(ToolCall("t1", "load_block", {"block_id": "interests"}),),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=100,
                    completion_tokens=20,
                )
            elif self.step == 2:
                # Round 2: turn_open citing call_index=1 from load_block (ZERO visible prose!)
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "t2",
                            "turn_open",
                            {
                                "opening_label": "intrigued",
                                "opening_reason": "Found the 1739 automata entry.",
                                "note_prospective": "Answer with the Vaucanson 1739 entry from interests.",
                                "claim": [{"kind": "tool_call", "call": 1}],
                                "checked": "My reply cites Vaucanson's 1739 automata.",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=120,
                    completion_tokens=30,
                )
            elif self.step == 3:
                # Round 3: Live-streamed plain prose + terminal turn_close ALONE!
                yield StreamChunk("text", "Your interests note mentions Vaucanson's 1739 clockwork automata.")
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "t3",
                            "turn_close",
                            {
                                "closing_label": "happy",
                                "closing_reason": "Cleanly answered from verified record.",
                                "note_reflective": "Shifted from intrigued to happy once verified.",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=140,
                    completion_tokens=40,
                )
            else:
                raise AssertionError("terminal turn_close MUST exit with ZERO extra LLM invocation!")

    llm = _HappyLLM()
    events = list(
        run_turn(
            session_id=env["session_id"],
            turn_id=env["turn_id"],
            tier_id="cheap",
            client=llm,
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf_dir"],
            library_dir=env["lib_dir"],
            companion_cfg_path=env["comp_cfg"],
            backups_dir=env["data_dir"] / "backups",
            changes_dir=env["data_dir"] / "changes",
            stats_dir=env["data_dir"] / "stats",
            logs_dir=env["data_dir"] / "logs",
            now_fn=lambda: env["now"],
        )
    )

    # Exact 3 calls (ZERO call after terminal turn_close!)
    assert llm.step == 3
    token_text = "".join(ev.data["text"] for ev in events if ev.event == "token")
    assert "Vaucanson's 1739 clockwork automata" in token_text
    done_ev = [ev for ev in events if ev.event == "done"][-1]
    assert done_ev.data["emotion"] == "happy"
    assert done_ev.data["opened_emotion"] == "intrigued"
    assert done_ev.data["emotion_source"] == "tool_close"
    assert done_ev.data["emotion_revised"] is True

    con = open_turns_db(env["turns_db"])
    try:
        saved = get_turn(con, env["turn_id"])
        assert saved is not None
        assert saved["status"] == "done"
        assert "Vaucanson's 1739" in saved["content"]
        assert "<shadow>" not in saved["content"]
        assert "claim [verified] (call:1)" in saved["shadow_note"]
        assert "Shifted from intrigued to happy" in saved["shadow_note"]
        audit = json.loads(saved["tool_calls_json"])
        by_name = {a["name"]: a for a in audit}
        assert by_name["turn_open"]["args_summary"] == "label=intrigued"
        assert by_name["turn_close"]["args_summary"] == "label=happy"
    finally:
        con.close()


def test_pre_open_prose_suppressed_and_retried_before_streaming(tmp_path: Path) -> None:
    env = _setup_turn(tmp_path, user_text="Say hello.")

    class _PreOpenProseLLM:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(self, _tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], **_kw: Any):
            self.step += 1
            if self.step == 1:
                # Violates Option (c): emits prose before turn_open! MUST NOT stream to UI!
                yield StreamChunk("text", "PREMATURE_LEAK_SHOULD_NOT_STREAM")
                yield StreamChunk(
                    "done",
                    tool_calls=(),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=50,
                    completion_tokens=10,
                )
            elif self.step == 2:
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "o1",
                            "turn_open",
                            {
                                "opening_label": "neutral",
                                "opening_reason": "Calm start.",
                                "note_prospective": "none",
                                "claim": "none",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=60,
                    completion_tokens=15,
                )
            else:
                yield StreamChunk("text", "Hello cleanly!")
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "c1",
                            "turn_close",
                            {
                                "closing_label": "neutral",
                                "closing_reason": "Steady.",
                                "note_reflective": "Simple greeting.",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=70,
                    completion_tokens=20,
                )

    events = list(
        run_turn(
            session_id=env["session_id"],
            turn_id=env["turn_id"],
            tier_id="cheap",
            client=_PreOpenProseLLM(),
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf_dir"],
            library_dir=env["lib_dir"],
            companion_cfg_path=env["comp_cfg"],
            backups_dir=env["data_dir"] / "backups",
            changes_dir=env["data_dir"] / "changes",
            stats_dir=env["data_dir"] / "stats",
            logs_dir=env["data_dir"] / "logs",
            now_fn=lambda: env["now"],
        )
    )
    streamed = "".join(ev.data["text"] for ev in events if ev.event == "token")
    assert "PREMATURE_LEAK_SHOULD_NOT_STREAM" not in streamed
    assert streamed == "Hello cleanly!"


def test_turn_close_batch_rejected_and_3_failures_mark_unclosed_without_reemit(tmp_path: Path) -> None:
    env = _setup_turn(tmp_path, user_text="Quick test.")

    class _BadCloseLLM:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(self, _tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], **_kw: Any):
            self.step += 1
            if self.step == 1:
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "o1",
                            "turn_open",
                            {
                                "opening_label": "intrigued",
                                "opening_reason": "Testing.",
                                "note_prospective": "none",
                                "claim": "none",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=50,
                    completion_tokens=15,
                )
            elif self.step == 2:
                # Stream prose + attempt 1: batch turn_close with load_block -> rejected!
                yield StreamChunk("text", "My real streamed reply.")
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall("x1", "load_block", {"block_id": "interests"}),
                        ToolCall(
                            "c1",
                            "turn_close",
                            {"closing_label": "intrigued", "closing_reason": "x", "note_reflective": "y"},
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=60,
                    completion_tokens=20,
                )
            elif self.step == 3:
                # Attempt 2: invalid emotion label
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "c2",
                            "turn_close",
                            {"closing_label": "nonexistent_slug", "closing_reason": "x", "note_reflective": "y"},
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=70,
                    completion_tokens=15,
                )
            elif self.step == 4:
                # Attempt 3: empty reason -> exhausts 3/3 -> fails closed as `unclosed`, ZERO re-emit!
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "c3",
                            "turn_close",
                            {"closing_label": "intrigued", "closing_reason": "", "note_reflective": "y"},
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=80,
                    completion_tokens=15,
                )
            else:
                raise AssertionError("MUST NOT re-invoke model after 3 failed turn_close attempts!")

    llm = _BadCloseLLM()
    events = list(
        run_turn(
            session_id=env["session_id"],
            turn_id=env["turn_id"],
            tier_id="cheap",
            client=llm,
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf_dir"],
            library_dir=env["lib_dir"],
            companion_cfg_path=env["comp_cfg"],
            backups_dir=env["data_dir"] / "backups",
            changes_dir=env["data_dir"] / "changes",
            stats_dir=env["data_dir"] / "stats",
            logs_dir=env["data_dir"] / "logs",
            now_fn=lambda: env["now"],
        )
    )
    assert llm.step == 4
    assert not any(ev.event == "token" and ev.data.get("replay") for ev in events)
    done_ev = [ev for ev in events if ev.event == "done"][-1]
    assert done_ev.data["content"] == "My real streamed reply."
    assert done_ev.data["emotion_source"] == "tool_unclosed"
    assert done_ev.data["emotion"] == "intrigued"
    fmt_log = (env["data_dir"] / "stats" / "format_failures.jsonl").read_text(encoding="utf-8")
    assert "turn_unclosed" in fmt_log


def test_silent_turn_mark_read_no_reply_skips_turn_open_and_turn_close(tmp_path: Path) -> None:
    env = _setup_turn(tmp_path, user_text="Goodnight!")

    class _SilentLLM:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(self, _tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], **_kw: Any):
            self.step += 1
            yield StreamChunk(
                "done",
                tool_calls=(ToolCall("s1", "mark_read_no_reply", {"silence_kind": "done"}),),
                model="deepseek-chat",
                endpoint="https://api.deepseek.com/chat/completions",
                prompt_tokens=40,
                completion_tokens=10,
            )

    llm = _SilentLLM()
    events = list(
        run_turn(
            session_id=env["session_id"],
            turn_id=env["turn_id"],
            tier_id="cheap",
            client=llm,
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf_dir"],
            library_dir=env["lib_dir"],
            companion_cfg_path=env["comp_cfg"],
            backups_dir=env["data_dir"] / "backups",
            changes_dir=env["data_dir"] / "changes",
            stats_dir=env["data_dir"] / "stats",
            logs_dir=env["data_dir"] / "logs",
            now_fn=lambda: env["now"],
        )
    )
    assert llm.step == 1
    done_ev = [ev for ev in events if ev.event == "done"][-1]
    assert done_ev.data["status"] == "read_no_reply"


def test_prose_in_same_message_as_turn_open_rejected_and_retried(tmp_path: Path) -> None:
    env = _setup_turn(tmp_path, user_text="Option c check.")

    class _ProseWithOpenLLM:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(self, _tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], **_kw: Any):
            self.step += 1
            if self.step == 1:
                # Violates Option (c): emits prose AND calls turn_open in the same message!
                yield StreamChunk("text", "SHOULD_NOT_LEAK_WITH_OPEN")
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "o1",
                            "turn_open",
                            {
                                "opening_label": "neutral",
                                "opening_reason": "Calm.",
                                "note_prospective": "none",
                                "claim": "none",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=40,
                    completion_tokens=15,
                )
            elif self.step == 2:
                # Retry cleanly with ZERO prose
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "o2",
                            "turn_open",
                            {
                                "opening_label": "neutral",
                                "opening_reason": "Calm.",
                                "note_prospective": "none",
                                "claim": "none",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=50,
                    completion_tokens=15,
                )
            else:
                yield StreamChunk("text", "Clean reply after open.")
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "c1",
                            "turn_close",
                            {
                                "closing_label": "neutral",
                                "closing_reason": "Calm.",
                                "note_reflective": "Clean retry.",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=60,
                    completion_tokens=20,
                )

    events = list(
        run_turn(
            session_id=env["session_id"],
            turn_id=env["turn_id"],
            tier_id="cheap",
            client=_ProseWithOpenLLM(),
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf_dir"],
            library_dir=env["lib_dir"],
            companion_cfg_path=env["comp_cfg"],
            backups_dir=env["data_dir"] / "backups",
            changes_dir=env["data_dir"] / "changes",
            stats_dir=env["data_dir"] / "stats",
            logs_dir=env["data_dir"] / "logs",
            now_fn=lambda: env["now"],
        )
    )
    streamed = "".join(ev.data["text"] for ev in events if ev.event == "token")
    assert "SHOULD_NOT_LEAK_WITH_OPEN" not in streamed
    assert streamed == "Clean reply after open."


def test_mid_turn_update_emotions_refreshes_turn_close_enum(tmp_path: Path) -> None:
    env = _setup_turn(tmp_path, user_text="Add a new emotion and close with it.")
    seen_close_enums: list[list[str]] = []

    class _AddEmotionLLM:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(self, _tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, **_kw: Any):
            self.step += 1
            for s in tools or []:
                if isinstance(s, dict) and s.get("name") == "turn_close":
                    seen_close_enums.append(list(s["parameters"]["properties"]["closing_label"]["enum"]))
            if self.step == 1:
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "ue1",
                            "update_emotions",
                            {
                                "operation": "upsert_emotion",
                                "label": "wry_spark",
                                "description": "Dry amusement at a sudden insight.",
                                "rationale": "Need a label for dry amusement.",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=50,
                    completion_tokens=20,
                )
            elif self.step == 2:
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "o1",
                            "turn_open",
                            {
                                "opening_label": "wry_spark",
                                "opening_reason": "Just added wry_spark to emotions.md.",
                                "note_prospective": "none",
                                "claim": [{"kind": "tool_call", "call": 1}],
                                "checked": "I added wry_spark to emotions.md.",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=60,
                    completion_tokens=20,
                )
            else:
                yield StreamChunk("text", "Added wry_spark and closed with it cleanly.")
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "c1",
                            "turn_close",
                            {
                                "closing_label": "wry_spark",
                                "closing_reason": "New label accepted immediately.",
                                "note_reflective": "Dynamic enum refreshed mid-turn.",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=70,
                    completion_tokens=20,
                )

    events = list(
        run_turn(
            session_id=env["session_id"],
            turn_id=env["turn_id"],
            tier_id="cheap",
            client=_AddEmotionLLM(),
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf_dir"],
            library_dir=env["lib_dir"],
            companion_cfg_path=env["comp_cfg"],
            backups_dir=env["data_dir"] / "backups",
            changes_dir=env["data_dir"] / "changes",
            stats_dir=env["data_dir"] / "stats",
            logs_dir=env["data_dir"] / "logs",
            now_fn=lambda: env["now"],
        )
    )
    assert "wry_spark" not in seen_close_enums[0]
    assert "wry_spark" in seen_close_enums[-1]
    done_ev = [ev for ev in events if ev.event == "done"][-1]
    assert done_ev.data["emotion"] == "wry_spark"
    assert done_ev.data["emotion_source"] == "tool_close"


def test_repeated_omitted_turn_close_terminates_cleanly_at_3_attempts(tmp_path: Path) -> None:
    env = _setup_turn(tmp_path, user_text="Forget turn_close repeatedly.")

    class _ForgetCloseLLM:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(self, _tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], **_kw: Any):
            self.step += 1
            if self.step == 1:
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "o1",
                            "turn_open",
                            {
                                "opening_label": "neutral",
                                "opening_reason": "Start.",
                                "note_prospective": "none",
                                "claim": "none",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=40,
                    completion_tokens=10,
                )
            elif self.step == 2:
                yield StreamChunk("text", "Only streamed once.")
                yield StreamChunk("done", tool_calls=(), model="deepseek-chat", endpoint="x", prompt_tokens=40, completion_tokens=10)
            else:
                # Keeps forgetting to call turn_close; must stop after 3 retries!
                assert self.step <= 5, "Infinite loop detected on omitted turn_close!"
                yield StreamChunk("text", "Forgotten close noise.")
                yield StreamChunk("done", tool_calls=(), model="deepseek-chat", endpoint="x", prompt_tokens=40, completion_tokens=10)

    llm = _ForgetCloseLLM()
    events = list(
        run_turn(
            session_id=env["session_id"],
            turn_id=env["turn_id"],
            tier_id="cheap",
            client=llm,
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf_dir"],
            library_dir=env["lib_dir"],
            companion_cfg_path=env["comp_cfg"],
            backups_dir=env["data_dir"] / "backups",
            changes_dir=env["data_dir"] / "changes",
            stats_dir=env["data_dir"] / "stats",
            logs_dir=env["data_dir"] / "logs",
            now_fn=lambda: env["now"],
        )
    )
    assert llm.step == 5  # open + prose + 3 failed close nudges -> unclosed
    streamed = "".join(ev.data["text"] for ev in events if ev.event == "token")
    assert streamed == "Only streamed once."
    done_ev = [ev for ev in events if ev.event == "done"][-1]
    assert done_ev.data["emotion_source"] == "tool_unclosed"


def test_runtime_clock_pointer_block_text_verification_and_expected_shape_hint() -> None:
    open_s = build_turn_open_schema({"neutral": "calm", "intrigued": "curious"})
    kind_enum = open_s["parameters"]["properties"]["claim"]["oneOf"][1]["items"]["properties"]["kind"]["enum"]
    assert kind_enum == ["tool_call", "block", "runtime_clock"]

    # 1. `_fail` expected_shape hint must list all three pointer kinds (fixes adjacent defect #1)
    st_err = TurnFormatState()
    bad = st_err.validate_and_apply_open(
        {
            "opening_label": "neutral",
            "opening_reason": "Check",
            "note_prospective": "none",
            "claim": [],
        },
        allowed_emotions=["neutral"],
        known_library_block_ids=frozenset({"interests"}),
        loaded_block_ids=set(),
        turn_tool_calls_audit=[],
        turn_tool_raw_outputs={},
    )
    assert bad["ok"] is False
    assert "tool_call" in bad["expected_shape"]
    assert "block" in bad["expected_shape"]
    assert "runtime_clock" in bad["expected_shape"]

    # 2. runtime_clock pointer verifies against clock_text (and flags fabricated figures fail-open)
    clock_sample = "Current time: 2026-12-13 12:00 UTC (2026-12-13 09:00 America/Sao_Paulo)"
    st_clk_ok = TurnFormatState()
    res_clk_ok = st_clk_ok.validate_and_apply_open(
        {
            "opening_label": "neutral",
            "opening_reason": "Steady.",
            "note_prospective": "none",
            "claim": [{"kind": "runtime_clock"}],
            "checked": "Today is 2026-12-13 at 12:00 UTC.",
        },
        allowed_emotions=["neutral"],
        known_library_block_ids=frozenset(),
        loaded_block_ids=set(),
        turn_tool_calls_audit=[],
        turn_tool_raw_outputs={},
        clock_text=clock_sample,
    )
    assert res_clk_ok["ok"] is True
    assert res_clk_ok["claim_verification"] == "verified"
    assert "claim [verified] (runtime_clock)" in st_clk_ok.render_shadow_note()

    st_clk_bad = TurnFormatState()
    res_clk_bad = st_clk_bad.validate_and_apply_open(
        {
            "opening_label": "neutral",
            "opening_reason": "Steady.",
            "note_prospective": "none",
            "claim": [{"kind": "runtime_clock"}],
            "checked": "Today is 2099-07-04.",
        },
        allowed_emotions=["neutral"],
        known_library_block_ids=frozenset(),
        loaded_block_ids=set(),
        turn_tool_calls_audit=[],
        turn_tool_raw_outputs={},
        clock_text=clock_sample,
    )
    assert res_clk_bad["ok"] is True
    assert res_clk_bad["claim_verification"] == "unverified"

    # 3. block pointer verifies content against loaded_block_texts (fixes adjacent defect #2)
    st_blk_ok = TurnFormatState()
    res_blk_ok = st_blk_ok.validate_and_apply_open(
        {
            "opening_label": "intrigued",
            "opening_reason": "Checking interests.",
            "note_prospective": "none",
            "claim": [{"kind": "block", "block_id": "interests"}],
            "checked": "My interests note mentions Vaucanson's 1739 automata.",
        },
        allowed_emotions=["neutral", "intrigued"],
        known_library_block_ids=frozenset({"interests"}),
        loaded_block_ids={"interests"},
        loaded_block_texts={"interests": '{"id": "interests", "claims": [{"text": "Clockwork automata built in 1739 by Vaucanson"}]}'},
        turn_tool_calls_audit=[],
        turn_tool_raw_outputs={},
    )
    assert res_blk_ok["ok"] is True
    assert res_blk_ok["claim_verification"] == "verified"

    st_blk_bad = TurnFormatState()
    res_blk_bad = st_blk_bad.validate_and_apply_open(
        {
            "opening_label": "intrigued",
            "opening_reason": "Checking interests.",
            "note_prospective": "none",
            "claim": [{"kind": "block", "block_id": "interests"}],
            "checked": "My interests note mentions 1984 robotics.",
        },
        allowed_emotions=["neutral", "intrigued"],
        known_library_block_ids=frozenset({"interests"}),
        loaded_block_ids={"interests"},
        loaded_block_texts={"interests": '{"id": "interests", "claims": [{"text": "Clockwork automata built in 1739 by Vaucanson"}]}'},
        turn_tool_calls_audit=[],
        turn_tool_raw_outputs={},
    )
    assert res_blk_bad["ok"] is True
    assert res_blk_bad["claim_verification"] == "unverified"


def test_end_to_end_turn_open_runtime_clock_and_loaded_block_verification(tmp_path: Path) -> None:
    env = _setup_turn(tmp_path, user_text="What date is it and what is in interests?")

    class _ClockAndBlockLLM:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(self, _tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], **_kw: Any):
            self.step += 1
            if self.step == 1:
                yield StreamChunk(
                    "done",
                    tool_calls=(ToolCall("lb1", "load_block", {"block_id": "interests"}),),
                    model="deepseek-chat",
                    endpoint="x",
                    prompt_tokens=40,
                    completion_tokens=15,
                )
            elif self.step == 2:
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "o1",
                            "turn_open",
                            {
                                "opening_label": "intrigued",
                                "opening_reason": "Checked clock and interests.",
                                "note_prospective": "Answer with the 2026-12-13 date and 1739 automata.",
                                "claim": [
                                    {"kind": "runtime_clock"},
                                    {"kind": "block", "block_id": "interests"},
                                ],
                                "checked": "Today is 2026-12-13 and interests lists Vaucanson's 1739 automata.",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="x",
                    prompt_tokens=50,
                    completion_tokens=20,
                )
            else:
                yield StreamChunk("text", "Today is 2026-12-13, and interests lists Vaucanson's 1739 automata.")
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "c1",
                            "turn_close",
                            {
                                "closing_label": "happy",
                                "closing_reason": "Verified both.",
                                "note_reflective": "Clock and block both verified.",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="x",
                    prompt_tokens=60,
                    completion_tokens=20,
                )

    events = list(
        run_turn(
            session_id=env["session_id"],
            turn_id=env["turn_id"],
            tier_id="cheap",
            client=_ClockAndBlockLLM(),
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf_dir"],
            library_dir=env["lib_dir"],
            companion_cfg_path=env["comp_cfg"],
            backups_dir=env["data_dir"] / "backups",
            changes_dir=env["data_dir"] / "changes",
            stats_dir=env["data_dir"] / "stats",
            logs_dir=env["data_dir"] / "logs",
            now_fn=lambda: env["now"],
        )
    )
    done_ev = [ev for ev in events if ev.event == "done"][-1]
    assert "claim [verified] (runtime_clock, block:interests)" in done_ev.data["shadow_note"]


def test_turn_open_and_turn_close_stay_callable_after_all_research_rounds_exhausted(tmp_path: Path) -> None:
    """Regression test for Azoth's live bug: exhausting all 4 chat research rounds must NOT send
    tool_choice='none' before turn_open/turn_close (which caused DeepSeek to emit raw DSML text!)."""
    env = _setup_turn(tmp_path, user_text="Do 4 research lookups then answer cleanly.")
    seen_tool_choices: list[Any] = []
    seen_notices: list[str] = []

    class _FourResearchThenOpenCloseLLM:
        def __init__(self) -> None:
            self.step = 0

        def stream_chat(
            self,
            _tier: Any,
            *,
            system_prompt: str,
            messages: list[dict[str, Any]],
            tools: Any = None,
            tool_choice: Any = None,
            **_kw: Any,
        ):
            self.step += 1
            seen_tool_choices.append((self.step, bool(tools), tool_choice))
            for m in messages:
                if isinstance(m, dict) and "RESEARCH TOOL BUDGET REACHED" in str(m.get("content") or ""):
                    seen_notices.append(str(m["content"]))
            if self.step <= 4:
                # Exhaust all 4 research tool rounds in `chat` mode
                yield StreamChunk(
                    "done",
                    tool_calls=(ToolCall(f"r{self.step}", "load_block", {"block_id": "interests"}),),
                    model="deepseek-chat",
                    endpoint="x",
                    prompt_tokens=40,
                    completion_tokens=15,
                )
            elif self.step == 5:
                # Even AFTER 4 research rounds, turn_open MUST be callable (tool_choice != "none")!
                assert tool_choice != "none"
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "o1",
                            "turn_open",
                            {
                                "opening_label": "intrigued",
                                "opening_reason": "Finished all 4 research lookups.",
                                "note_prospective": "Summarize interests after 4 lookups.",
                                "claim": [{"kind": "tool_call", "call": 1}],
                                "checked": "Interests cites Vaucanson's 1739 automata.",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="x",
                    prompt_tokens=50,
                    completion_tokens=20,
                )
            elif self.step == 6:
                assert tool_choice != "none"
                yield StreamChunk("text", "After checking everything, Vaucanson built automata in 1739.")
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "c1",
                            "turn_close",
                            {
                                "closing_label": "happy",
                                "closing_reason": "Answered cleanly after full research budget.",
                                "note_reflective": "Closed properly without DSML leak.",
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="x",
                    prompt_tokens=60,
                    completion_tokens=20,
                )
            else:
                raise AssertionError("terminal turn_close must exit immediately!")

    llm = _FourResearchThenOpenCloseLLM()
    events = list(
        run_turn(
            session_id=env["session_id"],
            turn_id=env["turn_id"],
            tier_id="cheap",
            turn_mode="chat",
            client=llm,
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf_dir"],
            library_dir=env["lib_dir"],
            companion_cfg_path=env["comp_cfg"],
            backups_dir=env["data_dir"] / "backups",
            changes_dir=env["data_dir"] / "changes",
            stats_dir=env["data_dir"] / "stats",
            logs_dir=env["data_dir"] / "logs",
            now_fn=lambda: env["now"],
        )
    )
    assert llm.step == 6
    assert all(tc != "none" for _, _, tc in seen_tool_choices)
    assert len(seen_notices) >= 1
    done_ev = [ev for ev in events if ev.event == "done"][-1]
    assert done_ev.data["emotion"] == "happy"
    assert done_ev.data["emotion_source"] == "tool_close"
    assert "Vaucanson built automata in 1739" in done_ev.data["content"]
