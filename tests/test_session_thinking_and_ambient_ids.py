"""Tests for `sug_21dd1f7544f8` (`read_session_thinking`, prior-turn thinking flag,
`read_mistake_thinking` rename, ambient turn IDs, and 30-day native thinking retention).
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from companion.auth import SpeakerIdentity
from companion.config import load_models_config
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import LLMClient, StreamChunk, ToolCall
from companion.logging_store import read_logs
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.thinking_store import (
    MAX_SESSION_THINKING_COUNT,
    MISSING_TRACE_MESSAGE,
    THINKING_RETENTION_DAYS,
    has_ephemeral_thinking,
    prune_expired_thinking,
    read_session_thinking,
    save_ephemeral_thinking,
)


def _setup_workspace(tmp_path: Path, *, read_no_reply_enabled: bool = False) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    lib_dir = materialize_starter_library(data_dir / "library")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "companion.json").write_text(
        json.dumps(
            {
                "name": "Morgana",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
                "timezone": "UTC",
                "read_no_reply_enabled": read_no_reply_enabled,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (cfg_dir / "models.json").write_text(
        json.dumps(
            {
                "default_chat_tier": "cheap",
                "tiers": {
                    "cheap": {
                        "provider": "openai_compatible",
                        "model": "deepseek-reasoner",
                        "endpoint": "https://example.invalid/v1",
                        "api_key_env": "TEST_API_KEY",
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "data_dir": data_dir,
        "cfg_dir": cfg_dir,
        "shelf_dir": shelf_dir,
        "library_dir": lib_dir,
        "turns_db": data_dir / "db" / "turns.sqlite",
        "locks_db": data_dir / "db" / "locks.sqlite",
        "thinking_dir": data_dir / "thinking",
        "logs_dir": data_dir / "logs",
        "archive_dir": data_dir / "archive",
        "backups_dir": data_dir / "backups",
        "changes_dir": data_dir / "changes",
        "drafts_dir": data_dir / "drafts",
        "stats_dir": data_dir / "stats",
        "changelog_path": data_dir / "changelog.json",
    }


class _ScriptedThinkingLLM(LLMClient):
    def __init__(self, stream_rounds: list[list[StreamChunk]]) -> None:
        super().__init__()
        self._rounds = list(stream_rounds)
        self.calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **_extra: Any,
    ) -> Iterator[StreamChunk]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tool_names": [str(t.get("name") or "") for t in (tools or [])],
            }
        )
        for ch in self._rounds.pop(0):
            yield ch


def test_turn_a_to_turn_b_flag_ambient_ids_and_read_session_thinking_end_to_end(
    tmp_path: Path,
) -> None:
    ws = _setup_workspace(tmp_path)
    t0 = dt.datetime(2026, 12, 6, 3, 0, 0, tzinfo=dt.timezone.utc)
    cfg = load_models_config(ws["cfg_dir"] / "models.json")

    con = open_turns_db(ws["turns_db"])
    try:
        sid = create_session(con, owner_username="sofia", title="Pick Check")["session_id"]
        create_turn(con, session_id=sid, role="user", status="done", content="Pick a number quietly.", started_at=t0.timestamp())
        turn_a = create_turn(con, session_id=sid, role="assistant", status="pending", started_at=t0.timestamp() + 1)
    finally:
        con.close()

    # Turn A produces distinctive native thinking
    llm_a = _ScriptedThinkingLLM(
        [
            [
                StreamChunk("thought", "DISTINCTIVE_PICK_47_CERULEAN — holding quietly."),
                StreamChunk("text", "<shadow>Picked silently.</shadow>\nopened: neutral\nDone.\n<emotion>neutral | ready</emotion>"),
                StreamChunk("done", model="deepseek-reasoner", endpoint="https://example.invalid/v1"),
            ]
        ]
    )
    list(
        run_turn(
            session_id=sid,
            turn_id=turn_a["turn_id"],
            tier_id="cheap",
            client=llm_a,
            models_cfg=cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            thinking_dir=ws["thinking_dir"],
            changelog_path=ws["changelog_path"],
            companion_cfg_path=ws["cfg_dir"] / "companion.json",
            now_fn=lambda: t0,
        )
    )

    # First turn sees current=#1 and previous=none, and NO prior_turn_thinking flag
    b3_a = str(llm_a.calls[0]["messages"][-1]["content"])
    assert f"session_turn_ids: current=#1 {turn_a['turn_id']}, previous=none" in b3_a
    assert "addresses only" in b3_a
    assert "prior_turn_thinking:" not in b3_a
    assert "read_session_thinking" in llm_a.calls[0]["tool_names"]
    assert "read_mistake_thinking" in llm_a.calls[0]["tool_names"]
    assert "read_thinking" not in llm_a.calls[0]["tool_names"]

    # Turn B starts after Turn A
    con = open_turns_db(ws["turns_db"])
    try:
        create_turn(con, session_id=sid, role="user", status="done", content="Check your previous thought.", started_at=t0.timestamp() + 10)
        turn_b = create_turn(con, session_id=sid, role="assistant", status="pending", started_at=t0.timestamp() + 11)
    finally:
        con.close()

    llm_b = _ScriptedThinkingLLM(
        [
            [
                StreamChunk("text", "<shadow>Checking prior turn thinking explicitly.</shadow>"),
                StreamChunk(
                    "done",
                    tool_calls=(ToolCall(id="tc1", name="read_session_thinking", arguments={}),),
                    model="deepseek-reasoner",
                    endpoint="https://example.invalid/v1",
                ),
            ],
            [
                StreamChunk("text", "I looked it up: 47 cerulean.\n<emotion>intrigued | verified</emotion>"),
                StreamChunk("done", model="deepseek-reasoner", endpoint="https://example.invalid/v1"),
            ],
        ]
    )
    list(
        run_turn(
            session_id=sid,
            turn_id=turn_b["turn_id"],
            tier_id="cheap",
            client=llm_b,
            models_cfg=cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            thinking_dir=ws["thinking_dir"],
            changelog_path=ws["changelog_path"],
            companion_cfg_path=ws["cfg_dir"] / "companion.json",
            now_fn=lambda: t0 + dt.timedelta(seconds=15),
        )
    )

    # Turn B Block 3 sees the exact flag & ambient IDs, and NEVER has raw trace injected into context
    sys_b = llm_b.calls[0]["system_prompt"]
    b3_b = str(llm_b.calls[0]["messages"][-1]["content"])
    assert "DISTINCTIVE_PICK_47_CERULEAN" not in sys_b
    assert "DISTINCTIVE_PICK_47_CERULEAN" not in b3_b
    assert "prior_turn_thinking: stored (ephemeral, not in context)" in b3_b
    assert f"session_turn_ids: current=#2 {turn_b['turn_id']}, previous=#1 {turn_a['turn_id']}" in b3_b
    assert "an ID in view is not evidence that you read that turn" in b3_b

    # Tool result returned Turn A's exact trace with turn_id and ordinal
    tool_msg = next(m for m in llm_b.calls[1]["messages"] if m.get("role") == "tool")
    tool_payload = json.loads(tool_msg["content"])
    assert tool_payload["status"] == "ok"
    assert tool_payload["returned_count"] == 1
    assert tool_payload["traces"][0]["turn_id"] == turn_a["turn_id"]
    assert tool_payload["traces"][0]["session_ordinal"] == 1
    assert "DISTINCTIVE_PICK_47_CERULEAN" in tool_payload["traces"][0]["text"]

    # Reach was recorded in companion.jsonl under category="thinking_audit"
    audit = read_logs(source="companion", category="thinking_audit", logs_dir=ws["logs_dir"])
    assert audit["companion_count"] >= 1
    ev = audit["companion_events"][-1]
    assert turn_a["turn_id"] in ev["message"]
    assert ev["detail"]["active_turn_id"] == turn_b["turn_id"]
    assert ev["detail"]["turn_ids"] == [turn_a["turn_id"]]
    assert "DISTINCTIVE_PICK_47_CERULEAN" not in json.dumps(ev)


def test_read_session_thinking_window_shortfall_misses_clamping_and_mutual_exclusion(
    tmp_path: Path,
) -> None:
    ws = _setup_workspace(tmp_path)
    t0 = dt.datetime(2026, 12, 6, 3, 0, 0, tzinfo=dt.timezone.utc)

    con = open_turns_db(ws["turns_db"])
    try:
        sid_main = create_session(con, owner_username="sofia", title="Main Session")["session_id"]
        sid_other = create_session(con, owner_username="sofia", title="Other Session")["session_id"]

        # 3 completed assistant turns in main session: #1 kept, #2 NOT kept, #3 kept
        t1 = create_turn(con, session_id=sid_main, role="assistant", status="done", content="Reply 1", started_at=t0.timestamp() + 1)
        t2 = create_turn(con, session_id=sid_main, role="assistant", status="done", content="Reply 2", started_at=t0.timestamp() + 2)
        t3 = create_turn(con, session_id=sid_main, role="assistant", status="done", content="Reply 3", started_at=t0.timestamp() + 3)
        t_cur = create_turn(con, session_id=sid_main, role="assistant", status="pending", started_at=t0.timestamp() + 4)

        # 1 completed assistant turn in another session
        t_other = create_turn(con, session_id=sid_other, role="assistant", status="done", content="Other", started_at=t0.timestamp() + 1)
    finally:
        con.close()

    save_ephemeral_thinking(
        turn_id=t1["turn_id"],
        session_id=sid_main,
        chip_id="cheap",
        model="deepseek-reasoner",
        rounds=[{"round_index": 0, "round_number": 1, "text": "Thought one."}],
        created_at=t0.timestamp() + 1,
        thinking_dir=ws["thinking_dir"],
        now_utc=t0,
    )
    save_ephemeral_thinking(
        turn_id=t3["turn_id"],
        session_id=sid_main,
        chip_id="cheap",
        model="deepseek-reasoner",
        rounds=[{"round_index": 0, "round_number": 1, "text": "Thought three."}],
        created_at=t0.timestamp() + 3,
        thinking_dir=ws["thinking_dir"],
        now_utc=t0,
    )
    save_ephemeral_thinking(
        turn_id=t_other["turn_id"],
        session_id=sid_other,
        chip_id="cheap",
        model="deepseek-reasoner",
        rounds=[{"round_index": 0, "round_number": 1, "text": "Secret other session thought."}],
        created_at=t0.timestamp() + 1,
        thinking_dir=ws["thinking_dir"],
        now_utc=t0,
    )

    # 1. count=5 in 3-turn session -> 3 traces in position + explicit shortfall + in-position not_kept
    res_win = read_session_thinking(
        session_id=sid_main,
        count=5,
        active_turn_id=t_cur["turn_id"],
        turns_db_path=ws["turns_db"],
        thinking_dir=ws["thinking_dir"],
        logs_dir=ws["logs_dir"],
        now_utc=t0 + dt.timedelta(minutes=1),
    )
    assert res_win["status"] == "ok"
    assert res_win["availability_note"] == "requested 5, available 3"
    assert res_win["returned_count"] == 3
    assert res_win["found_count"] == 2
    assert res_win["missing_count"] == 1
    assert [tr["turn_id"] for tr in res_win["traces"]] == [t1["turn_id"], t2["turn_id"], t3["turn_id"]]
    assert [tr["session_ordinal"] for tr in res_win["traces"]] == [1, 2, 3]
    assert res_win["traces"][0]["text"] == "Thought one."
    assert res_win["traces"][1]["found"] is False
    assert res_win["traces"][1]["status"] == "not_kept"
    assert res_win["traces"][1]["message"] == MISSING_TRACE_MESSAGE
    assert res_win["traces"][2]["text"] == "Thought three."

    # 2. count > 20 clamps to 20 WITH explicit notice
    res_clamp = read_session_thinking(
        session_id=sid_main,
        count=25,
        active_turn_id=t_cur["turn_id"],
        turns_db_path=ws["turns_db"],
        thinking_dir=ws["thinking_dir"],
        logs_dir=ws["logs_dir"],
        now_utc=t0 + dt.timedelta(minutes=1),
    )
    assert res_clamp["status"] == "ok"
    assert res_clamp["capped_at"] == MAX_SESSION_THINKING_COUNT
    assert res_clamp["effective_count"] == 20
    assert "requested 25, capped at 20, available 3" == res_clamp["availability_note"]

    # 3. Miss #1 via turn_id (in active session, trace not kept)
    res_t2 = read_session_thinking(
        session_id=sid_main,
        turn_id=t2["turn_id"],
        active_turn_id=t_cur["turn_id"],
        turns_db_path=ws["turns_db"],
        thinking_dir=ws["thinking_dir"],
        logs_dir=ws["logs_dir"],
        now_utc=t0 + dt.timedelta(minutes=1),
    )
    assert res_t2["status"] == "ok"
    assert res_t2["found"] is False
    assert res_t2["traces"][0]["message"] == MISSING_TRACE_MESSAGE

    # 4. Miss #2: turn_id from another session -> explicit refusal, never fallback
    res_other = read_session_thinking(
        session_id=sid_main,
        turn_id=t_other["turn_id"],
        active_turn_id=t_cur["turn_id"],
        turns_db_path=ws["turns_db"],
        thinking_dir=ws["thinking_dir"],
        logs_dir=ws["logs_dir"],
        now_utc=t0 + dt.timedelta(minutes=1),
    )
    assert res_other["status"] == "refused"
    assert "that turn is not in this session" in res_other["error"]

    # 5. Miss #3: malformed and unknown turn_id fail loudly
    res_bad = read_session_thinking(
        session_id=sid_main,
        turn_id="../bad/id",
        active_turn_id=t_cur["turn_id"],
        turns_db_path=ws["turns_db"],
        thinking_dir=ws["thinking_dir"],
        logs_dir=ws["logs_dir"],
        now_utc=t0 + dt.timedelta(minutes=1),
    )
    assert res_bad["status"] == "refused"
    assert "malformed turn_id" in res_bad["error"]

    res_unk = read_session_thinking(
        session_id=sid_main,
        turn_id="nonexistent_turn_999",
        active_turn_id=t_cur["turn_id"],
        turns_db_path=ws["turns_db"],
        thinking_dir=ws["thinking_dir"],
        logs_dir=ws["logs_dir"],
        now_utc=t0 + dt.timedelta(minutes=1),
    )
    assert res_unk["status"] == "refused"
    assert "unknown turn_id" in res_unk["error"]

    # 6. Mutual exclusion: turn_id + count > 1 refused; turn_id + count == 1 allowed; negative/zero count refused
    res_both = read_session_thinking(
        session_id=sid_main,
        turn_id=t1["turn_id"],
        count=3,
        active_turn_id=t_cur["turn_id"],
        turns_db_path=ws["turns_db"],
        thinking_dir=ws["thinking_dir"],
        logs_dir=ws["logs_dir"],
        now_utc=t0 + dt.timedelta(minutes=1),
    )
    assert res_both["status"] == "refused"
    assert "mutually exclusive" in res_both["error"]

    res_both_one = read_session_thinking(
        session_id=sid_main,
        turn_id=t1["turn_id"],
        count=1,
        active_turn_id=t_cur["turn_id"],
        turns_db_path=ws["turns_db"],
        thinking_dir=ws["thinking_dir"],
        logs_dir=ws["logs_dir"],
        now_utc=t0 + dt.timedelta(minutes=1),
    )
    assert res_both_one["status"] == "ok"
    assert res_both_one["traces"][0]["turn_id"] == t1["turn_id"]

    res_neg = read_session_thinking(
        session_id=sid_main,
        count=-2,
        active_turn_id=t_cur["turn_id"],
        turns_db_path=ws["turns_db"],
        thinking_dir=ws["thinking_dir"],
        logs_dir=ws["logs_dir"],
        now_utc=t0 + dt.timedelta(minutes=1),
    )
    assert res_neg["status"] == "refused"

    # Audit log recorded every call (reads and refusals)
    audit = read_logs(source="companion", category="thinking_audit", logs_dir=ws["logs_dir"])
    assert audit["companion_count"] == 9


def test_read_session_thinking_loud_truncation_and_newest_first_budget(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    t0 = dt.datetime(2026, 12, 6, 3, 0, 0, tzinfo=dt.timezone.utc)
    con = open_turns_db(ws["turns_db"])
    try:
        sid = create_session(con, owner_username="sofia", title="Truncation")["session_id"]
        t1 = create_turn(con, session_id=sid, role="assistant", status="done", content="R1", started_at=t0.timestamp() + 1)
        t2 = create_turn(con, session_id=sid, role="assistant", status="done", content="R2", started_at=t0.timestamp() + 2)
        t_cur = create_turn(con, session_id=sid, role="assistant", status="pending", started_at=t0.timestamp() + 3)
    finally:
        con.close()

    save_ephemeral_thinking(
        turn_id=t1["turn_id"],
        session_id=sid,
        chip_id="cheap",
        model="deepseek-reasoner",
        rounds=[{"round_index": 0, "round_number": 1, "text": "A" * 500}],
        created_at=t0.timestamp() + 1,
        thinking_dir=ws["thinking_dir"],
        now_utc=t0,
    )
    save_ephemeral_thinking(
        turn_id=t2["turn_id"],
        session_id=sid,
        chip_id="cheap",
        model="deepseek-reasoner",
        rounds=[{"round_index": 0, "round_number": 1, "text": "B" * 300}],
        created_at=t0.timestamp() + 2,
        thinking_dir=ws["thinking_dir"],
        now_utc=t0,
    )

    res = read_session_thinking(
        session_id=sid,
        count=2,
        active_turn_id=t_cur["turn_id"],
        turns_db_path=ws["turns_db"],
        thinking_dir=ws["thinking_dir"],
        logs_dir=ws["logs_dir"],
        now_utc=t0 + dt.timedelta(seconds=5),
        max_trace_chars=250,
        max_total_chars=350,
    )
    assert res["status"] == "ok"
    assert res["any_truncated"] is True
    # Returned chronologically: t1 first, t2 second; t2 (newest) got priority (250/300), t1 got remainder (100/500)
    tr1, tr2 = res["traces"]
    assert tr2["turn_id"] == t2["turn_id"]
    assert tr2["truncated"] is True
    assert tr2["shown_chars"] == 250
    assert tr2["full_char_count"] == 300
    assert "250 of 300" in tr2["truncation_note"]

    assert tr1["turn_id"] == t1["turn_id"]
    assert tr1["truncated"] is True
    assert tr1["shown_chars"] == 100
    assert tr1["full_char_count"] == 500
    assert "100 of 500" in tr1["truncation_note"]
    assert res["total_chars_returned"] == 350


def test_30_day_retention_silent_turn_persistence_and_guest_isolation(tmp_path: Path) -> None:
    assert THINKING_RETENTION_DAYS == 30
    ws = _setup_workspace(tmp_path, read_no_reply_enabled=True)
    t0 = dt.datetime(2026, 12, 6, 3, 0, 0, tzinfo=dt.timezone.utc)
    cfg = load_models_config(ws["cfg_dir"] / "models.json")

    # 1. 30-day retention check (alive at 29d, expired at 31d)
    save_ephemeral_thinking(
        turn_id="turn_ret_30d",
        session_id="sess_ret",
        chip_id="cheap",
        model="deepseek-reasoner",
        rounds=[{"round_index": 0, "round_number": 1, "text": "30-day trace"}],
        created_at=t0.timestamp(),
        thinking_dir=ws["thinking_dir"],
        now_utc=t0,
    )
    assert has_ephemeral_thinking("turn_ret_30d", thinking_dir=ws["thinking_dir"], now_utc=t0 + dt.timedelta(days=29)) is True
    assert prune_expired_thinking(thinking_dir=ws["thinking_dir"], now_utc=t0 + dt.timedelta(days=29)) == 0
    assert has_ephemeral_thinking("turn_ret_30d", thinking_dir=ws["thinking_dir"], now_utc=t0 + dt.timedelta(days=31)) is False
    assert prune_expired_thinking(thinking_dir=ws["thinking_dir"], now_utc=t0 + dt.timedelta(days=31)) == 1

    # 2. Primary read_no_reply turn persists ephemeral thinking & next turn sees prior_turn_thinking flag
    con = open_turns_db(ws["turns_db"])
    try:
        sid = create_session(con, owner_username="sofia", title="Silent Think")["session_id"]
        create_turn(con, session_id=sid, role="user", status="done", content="First part...", started_at=t0.timestamp())
        silent_turn = create_turn(con, session_id=sid, role="assistant", status="pending", started_at=t0.timestamp() + 1)
    finally:
        con.close()

    llm_silent = _ScriptedThinkingLLM(
        [
            [
                StreamChunk("thought", "SILENT_BUFFER_THOUGHT: holding for follow-up."),
                StreamChunk("text", "<shadow>Holding quietly.</shadow>"),
                StreamChunk(
                    "done",
                    tool_calls=(ToolCall(id="tc_s", name="mark_read_no_reply", arguments={"silence_kind": "buffering", "reason": "waiting"}),),
                    model="deepseek-reasoner",
                    endpoint="https://example.invalid/v1",
                ),
            ]
        ]
    )
    list(
        run_turn(
            session_id=sid,
            turn_id=silent_turn["turn_id"],
            tier_id="cheap",
            client=llm_silent,
            models_cfg=cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            thinking_dir=ws["thinking_dir"],
            changelog_path=ws["changelog_path"],
            companion_cfg_path=ws["cfg_dir"] / "companion.json",
            now_fn=lambda: t0,
        )
    )
    assert has_ephemeral_thinking(silent_turn["turn_id"], thinking_dir=ws["thinking_dir"], now_utc=t0) is True

    # 3. Guest turns receive neither ambient turn IDs, prior_turn_thinking flag, nor thinking tools
    con = open_turns_db(ws["turns_db"])
    try:
        gsid = create_session(con, owner_username="guest_alice", title="Guest Chat")["session_id"]
        create_turn(con, session_id=gsid, role="user", status="done", content="Hi", started_at=t0.timestamp())
        gturn = create_turn(con, session_id=gsid, role="assistant", status="pending", started_at=t0.timestamp() + 1)
    finally:
        con.close()

    llm_guest = _ScriptedThinkingLLM(
        [
            [
                StreamChunk("text", "<shadow>Hi.</shadow>\nopened: neutral\nHello!\n<emotion>neutral | greeting</emotion>"),
                StreamChunk("done", model="deepseek-reasoner", endpoint="https://example.invalid/v1"),
            ]
        ]
    )
    list(
        run_turn(
            session_id=gsid,
            turn_id=gturn["turn_id"],
            tier_id="cheap",
            client=llm_guest,
            models_cfg=cfg,
            speaker=SpeakerIdentity(username="guest_alice", display_name="Alice", is_primary=False),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            thinking_dir=ws["thinking_dir"],
            changelog_path=ws["changelog_path"],
            companion_cfg_path=ws["cfg_dir"] / "companion.json",
            now_fn=lambda: t0,
        )
    )
    guest_b3 = str(llm_guest.calls[0]["messages"][-1]["content"])
    assert "session_turn_ids:" not in guest_b3
    assert "prior_turn_thinking:" not in guest_b3
    assert "read_session_thinking" not in llm_guest.calls[0]["tool_names"]
    assert "read_mistake_thinking" not in llm_guest.calls[0]["tool_names"]
