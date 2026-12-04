"""Tests for deliberate `mark_read_no_reply` & user-message read indicators (`sug_adb1d65984bd`).

Verifies:
- `mark_read_no_reply()` takes zero required arguments and no reason field.
- Calling `mark_read_no_reply()` exits the turn immediately with `status="read_no_reply"`,
  empty content, zero emotion-classifier fallback calls, zero format-failure records,
  and logs `kind="read_no_reply"` (empty `reason`) to `stats/decision_log.jsonl`.
- Consecutive silent turns in the same session ARE permitted (zero cooldown, zero consecutive cap).
- Coherence guard: streaming visible reply text BEFORE calling `mark_read_no_reply()` is refused cleanly.
- Available on BOTH primary and guest sessions when `read_no_reply_enabled=True`; guests see the
  identical quiet `"Read — no reply"` receipt and `✓✓ Read · no reply` indicator with zero shadow leakage.
- `_recent_messages_from_turns` renders `status="read_no_reply"` as third-person state
  `"(system state: incoming message was read; no reply was sent)"` and never triggers missing-tag drift notices.
- User-message read indicators render `Sent`, `✓✓ Read`, `✓✓ Read · no reply`, and `Not delivered (error)`
  across normal turns, silent turns, multi-message bursts, error turns, and live SSE `done`.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from django.contrib.auth import get_user_model
from django.test import Client, override_settings

from companion.auth import TRUST_EPHEMERAL, TRUST_PRIMARY, SpeakerIdentity
from companion.config import load_models_config
from companion.engine.turn_loop import (
    READ_NO_REPLY_HISTORY_MARKER,
    _has_untagged_assistant_messages,
    _recent_messages_from_turns,
    run_turn,
)
from companion.guards.db import (
    complete_turn,
    create_session,
    create_turn,
    get_turn,
    list_sessions,
    open_turns_db,
)
from companion.llm.client import CompletionResult, LLMClient, StreamChunk, ToolCall
from companion.memory.format_failures import load_format_failure_events
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.stats import resolve_decision_log_path
from companion.views import _enrich_turns_for_template


class _ScriptedSilentLLM(LLMClient):
    def __init__(
        self,
        *,
        stream_rounds: list[list[StreamChunk]],
        completions: list[CompletionResult] | None = None,
    ) -> None:
        super().__init__()
        self._stream_rounds = list(stream_rounds)
        self._completions = list(completions or [])
        self.stream_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        **_extra: Any,
    ) -> Iterator[StreamChunk]:
        self.stream_calls.append(
            {
                "chip_id": tier.chip_id,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tool_names": [str(t.get("name") or "") for t in (tools or [])],
            }
        )
        chunks = self._stream_rounds.pop(0)
        for ch in chunks:
            yield ch

    def complete(self, tier: Any, **kwargs: Any) -> CompletionResult:
        self.complete_calls.append(dict(kwargs))
        return self._completions.pop(0)


def _setup_workspace(tmp_path: Path, *, read_no_reply_enabled: bool = True) -> dict[str, Path]:
    shelf_dir = materialize_starter_shelf(tmp_path / "data" / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "data" / "library")
    cfg_path = tmp_path / "config" / "companion.json"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        json.dumps(
            {
                "name": "Azoth",
                "last_name": "",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 5000,
                "read_no_reply_enabled": read_no_reply_enabled,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    repo_models = Path(__file__).resolve().parent.parent / "config" / "models.json"
    (cfg_path.parent / "models.json").write_text(
        repo_models.read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    return {
        "shelf_dir": shelf_dir,
        "library_dir": lib_dir,
        "cfg_path": cfg_path,
        "turns_db": tmp_path / "data" / "db" / "turns.sqlite",
        "locks_db": tmp_path / "data" / "db" / "locks.sqlite",
        "archive_dir": tmp_path / "data" / "archive",
        "backups_dir": tmp_path / "data" / "backups",
        "changes_dir": tmp_path / "data" / "changes",
        "logs_dir": tmp_path / "data" / "logs",
        "stats_dir": tmp_path / "data" / "stats",
        "drafts_dir": tmp_path / "data" / "drafts",
        "suggestions_dir": tmp_path / "data" / "suggestions",
        "dreams_dir": tmp_path / "data" / "dreams",
        "diary_dir": tmp_path / "data" / "diary",
    }


def _primary_speaker() -> SpeakerIdentity:
    return SpeakerIdentity(
        username="sofia",
        display_name="Sofia",
        is_primary=True,
        trust_tier=TRUST_PRIMARY,
    )


def _guest_speaker() -> SpeakerIdentity:
    return SpeakerIdentity(
        username="guest_mia",
        display_name="Mia",
        is_primary=False,
        trust_tier=TRUST_EPHEMERAL,
    )


def _run_one_turn(
    ws: dict[str, Path],
    *,
    session_id: str,
    user_text: str,
    llm: _ScriptedSilentLLM,
    speaker: SpeakerIdentity,
    now_utc: dt.datetime,
) -> tuple[str, list[Any]]:
    con = open_turns_db(ws["turns_db"])
    try:
        create_turn(
            con,
            session_id=session_id,
            role="user",
            content=user_text,
            status="done",
            speaker=speaker.display_name,
        )
        asst = create_turn(
            con,
            session_id=session_id,
            role="assistant",
            content="",
            status="pending",
            chip_id="cheap",
            speaker="Azoth",
        )
        turn_id = asst["turn_id"]
    finally:
        con.close()

    events = list(
        run_turn(
            session_id=session_id,
            turn_id=turn_id,
            tier_id="cheap",
            client=llm,
            models_cfg=load_models_config(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            logs_dir=ws["logs_dir"],
            stats_dir=ws["stats_dir"],
            drafts_dir=ws["drafts_dir"],
            suggestions_dir=ws["suggestions_dir"],
            dreams_dir=ws["dreams_dir"],
            diary_dir=ws["diary_dir"],
            companion_cfg_path=ws["cfg_path"],
            speaker=speaker,
            now_fn=lambda: now_utc,
        )
    )
    return turn_id, events


class TestMarkReadNoReplyEngine:
    def test_zero_arg_silent_turn_and_consecutive_silence_allowed(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path, read_no_reply_enabled=True)
        con = open_turns_db(ws["turns_db"])
        try:
            sess = create_session(con, owner_username="sofia", title="Quiet Room")
            sid = sess["session_id"]
        finally:
            con.close()

        t0 = dt.datetime(2026, 12, 4, 18, 0, tzinfo=dt.timezone.utc)
        llm1 = _ScriptedSilentLLM(
            stream_rounds=[
                [
                    StreamChunk(kind="text", text="<shadow>Not engaging with that right now.</shadow>"),
                    StreamChunk(
                        kind="done",
                        tool_calls=(ToolCall(id="tc_1", name="mark_read_no_reply", arguments={}),),
                        prompt_tokens=100,
                        completion_tokens=15,
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com",
                    ),
                ]
            ]
        )
        tid1, ev1 = _run_one_turn(
            ws, session_id=sid, user_text="Ping 1", llm=llm1, speaker=_primary_speaker(), now_utc=t0
        )

        # Tool mounted, single LLM round, zero fallback classifier calls, zero format failures
        assert "mark_read_no_reply" in llm1.stream_calls[0]["tool_names"]
        assert len(llm1.stream_calls) == 1
        assert len(llm1.complete_calls) == 0
        assert load_format_failure_events(stats_dir=ws["stats_dir"]) == []

        done_ev = [e for e in ev1 if e.event == "done"]
        assert len(done_ev) == 1
        assert done_ev[0].data["status"] == "read_no_reply"
        assert done_ev[0].data["content"] == ""

        con = open_turns_db(ws["turns_db"])
        try:
            row1 = get_turn(con, tid1)
            assert row1 is not None
            assert row1["status"] == "read_no_reply"
            assert row1["content"] == ""
            assert row1["shadow_note"] == "Not engaging with that right now."
            assert row1["emotion_source"] == "silent"

            # Consecutive silent turn 5 seconds later succeeds (ZERO cooldown, ZERO consecutive ban)
            llm2 = _ScriptedSilentLLM(
                stream_rounds=[
                    [
                        StreamChunk(
                            kind="done",
                            tool_calls=(ToolCall(id="tc_2", name="mark_read_no_reply", arguments={}),),
                            prompt_tokens=120,
                            completion_tokens=10,
                            model="deepseek-flash",
                            endpoint="https://api.deepseek.com",
                        ),
                    ]
                ]
            )
        finally:
            con.close()

        tid2, ev2 = _run_one_turn(
            ws,
            session_id=sid,
            user_text="Ping 2",
            llm=llm2,
            speaker=_primary_speaker(),
            now_utc=t0 + dt.timedelta(seconds=5),
        )
        assert [e for e in ev2 if e.event == "done"][0].data["status"] == "read_no_reply"

        # History in turn 2 must render turn 1 strictly as third-person state (with its shadow, no untagged drift)
        t2_messages = llm2.stream_calls[0]["messages"]
        assert any(
            m["role"] == "assistant"
            and m["content"].startswith(READ_NO_REPLY_HISTORY_MARKER)
            and "<shadow>Not engaging with that right now.</shadow>" in m["content"]
            for m in t2_messages
        )
        assert not _has_untagged_assistant_messages(t2_messages)
        # Runtime inventory (inside dynamic Block 3 <turn_context>) reflects exact count (1 prior silent turn before turn 2)
        last_user_content = str(t2_messages[-1]["content"])
        assert "read_no_reply_recent: 1 (7d)" in last_user_content
        assert "opt_in_capabilities: format_shelf=off, tryouts_draft=off, read_no_reply=on, typing_indicator=off" in last_user_content

        # Decision log recorded both with empty reason
        dlog_path = resolve_decision_log_path(ws["stats_dir"])
        entries = [json.loads(ln) for ln in dlog_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        silent_logs = [e for e in entries if e["kind"] == "read_no_reply"]
        assert len(silent_logs) == 2
        assert all(e["reason"] == "" for e in silent_logs)

        # list_sessions includes sessions whose latest turn is read_no_reply
        con = open_turns_db(ws["turns_db"])
        try:
            sessions = list_sessions(con, owner_username="sofia")
            assert len(sessions) == 1
            assert sessions[0]["session_id"] == sid
            # Also verify _recent_messages_from_turns includes both silent turns cleanly
            from companion.guards.db import list_session_turns

            hist, _ = _recent_messages_from_turns(list_session_turns(con, sid), exclude_turn_id="")
            silent_hist = [
                m for m in hist
                if m["role"] == "assistant" and str(m["content"]).startswith(READ_NO_REPLY_HISTORY_MARKER)
            ]
            assert len(silent_hist) == 2
        finally:
            con.close()

    def test_coherence_guard_refuses_silence_after_streaming_visible_text(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path, read_no_reply_enabled=True)
        con = open_turns_db(ws["turns_db"])
        try:
            sid = create_session(con, owner_username="sofia", title="Coherence")["session_id"]
        finally:
            con.close()

        llm = _ScriptedSilentLLM(
            stream_rounds=[
                [
                    StreamChunk(
                        kind="text",
                        text="<shadow>Starting.</shadow>\nopened: neutral\nI already began talking here.",
                    ),
                    StreamChunk(
                        kind="done",
                        tool_calls=(ToolCall(id="tc_bad", name="mark_read_no_reply", arguments={}),),
                        prompt_tokens=90,
                        completion_tokens=20,
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com",
                    ),
                ],
                [
                    StreamChunk(
                        kind="text",
                        text=" Finishing cleanly.\n<emotion>neutral | finished</emotion>",
                    ),
                    StreamChunk(
                        kind="done",
                        prompt_tokens=110,
                        completion_tokens=12,
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com",
                    ),
                ],
            ]
        )
        tid, events = _run_one_turn(
            ws,
            session_id=sid,
            user_text="Hello?",
            llm=llm,
            speaker=_primary_speaker(),
            now_utc=dt.datetime(2026, 12, 4, 18, 5, tzinfo=dt.timezone.utc),
        )
        assert len(llm.stream_calls) == 2
        done_ev = [e for e in events if e.event == "done"][0]
        assert done_ev.data["status"] == "done"

        # Verify tool refusal message was fed back to the model
        tool_msgs = [m for m in llm.stream_calls[1]["messages"] if m.get("role") == "tool"]
        assert any("cannot mark_read_no_reply after streaming visible reply prose" in str(m.get("content")) for m in tool_msgs)

        con = open_turns_db(ws["turns_db"])
        try:
            row = get_turn(con, tid)
            assert row is not None and row["status"] == "done"
        finally:
            con.close()

    def test_disabled_flag_does_not_mount_tool(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path, read_no_reply_enabled=False)
        con = open_turns_db(ws["turns_db"])
        try:
            sid = create_session(con, owner_username="sofia", title="Off")["session_id"]
        finally:
            con.close()

        llm = _ScriptedSilentLLM(
            stream_rounds=[
                [
                    StreamChunk(
                        kind="text",
                        text="<shadow>Normal reply.</shadow>\nopened: neutral\nHello.\n<emotion>neutral | ok</emotion>",
                    ),
                    StreamChunk(
                        kind="done",
                        prompt_tokens=50,
                        completion_tokens=15,
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com",
                    ),
                ]
            ]
        )
        _run_one_turn(
            ws,
            session_id=sid,
            user_text="Hi",
            llm=llm,
            speaker=_primary_speaker(),
            now_utc=dt.datetime(2026, 12, 4, 18, 10, tzinfo=dt.timezone.utc),
        )
        assert "mark_read_no_reply" not in llm.stream_calls[0]["tool_names"]

    def test_guest_turn_supports_read_no_reply_and_hides_shadow_in_ui(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path, read_no_reply_enabled=True)
        con = open_turns_db(ws["turns_db"])
        try:
            sid = create_session(con, owner_username="guest_mia", title="Guest Chat")["session_id"]
        finally:
            con.close()

        llm = _ScriptedSilentLLM(
            stream_rounds=[
                [
                    StreamChunk(kind="text", text="<shadow>PRIVATE INTERNAL THOUGHT</shadow>"),
                    StreamChunk(
                        kind="done",
                        tool_calls=(ToolCall(id="tc_g", name="mark_read_no_reply", arguments={}),),
                        prompt_tokens=80,
                        completion_tokens=10,
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com",
                    ),
                ]
            ]
        )
        tid, evs = _run_one_turn(
            ws,
            session_id=sid,
            user_text="Hey stranger",
            llm=llm,
            speaker=_guest_speaker(),
            now_utc=dt.datetime(2026, 12, 4, 18, 15, tzinfo=dt.timezone.utc),
        )
        assert "mark_read_no_reply" in llm.stream_calls[0]["tool_names"]
        assert [e for e in evs if e.event == "done"][0].data["status"] == "read_no_reply"

        # Verify guest UI renders quiet receipt + read indicator with ZERO shadow exposure
        User = get_user_model()
        guest_user, _ = User.objects.get_or_create(username="guest_mia")
        guest_user.set_password("pw")
        guest_user.save()

        client = Client()
        client.force_login(guest_user)
        with override_settings(
            BASE_DIR=tmp_path,
            COMPANION_CONFIG_DIR=ws["cfg_path"].parent,
            COMPANION_DATA_DIR=ws["turns_db"].parent.parent,
        ):
            resp = client.get(f"/sessions/{sid}/")
            assert resp.status_code == 200
            html_body = resp.content.decode("utf-8")
            assert "✓✓ Read · no reply" in html_body
            assert "PRIVATE INTERNAL THOUGHT" not in html_body
            # Minimal UI: zero companion-side card rendered for read_no_reply
            assert "msg-silent-receipt" not in html_body
            assert "Read &mdash; no reply" not in html_body


class TestReadIndicatorsAndUI:
    def test_enrich_turns_covers_sent_read_silent_error_and_bursts(self) -> None:
        turns = [
            # Multi-message user burst before a normal reply -> both get ✓✓ Read
            {"turn_id": "u1", "role": "user", "status": "done", "content": "Part 1", "created_at_utc": "2026-12-04T10:00:00Z"},
            {"turn_id": "u2", "role": "user", "status": "done", "content": "Part 2", "created_at_utc": "2026-12-04T10:00:05Z"},
            {"turn_id": "a1", "role": "assistant", "status": "done", "content": "Got both.", "created_at_utc": "2026-12-04T10:00:10Z"},
            # User message met with deliberate silence -> ✓✓ Read · no reply
            {"turn_id": "u3", "role": "user", "status": "done", "content": "Still there?", "created_at_utc": "2026-12-04T10:01:00Z"},
            {"turn_id": "a2", "role": "assistant", "status": "read_no_reply", "content": "", "created_at_utc": "2026-12-04T10:01:05Z"},
            # User message met with error -> Not delivered (error)
            {"turn_id": "u4", "role": "user", "status": "done", "content": "Oops", "created_at_utc": "2026-12-04T10:02:00Z"},
            {"turn_id": "a3", "role": "assistant", "status": "error", "content": "[Format fallback]", "created_at_utc": "2026-12-04T10:02:05Z"},
            # Pending / unanswered user message -> Sent
            {"turn_id": "u5", "role": "user", "status": "done", "content": "Pending msg", "created_at_utc": "2026-12-04T10:03:00Z"},
            {"turn_id": "a4", "role": "assistant", "status": "pending", "content": "", "created_at_utc": "2026-12-04T10:03:01Z"},
        ]
        enriched = _enrich_turns_for_template(turns)
        by_id = {t["turn_id"]: t for t in enriched}

        assert by_id["u1"]["read_receipt"]["state"] == "read"
        assert by_id["u1"]["read_receipt"]["label"] == "✓✓ Read"
        assert by_id["u2"]["read_receipt"]["state"] == "read"

        assert by_id["u3"]["read_receipt"]["state"] == "read_no_reply"
        assert by_id["u3"]["read_receipt"]["label"] == "✓✓ Read · no reply"

        assert by_id["u4"]["read_receipt"]["state"] == "error"
        assert by_id["u4"]["read_receipt"]["label"] == "Not delivered (error)"

        assert by_id["u5"]["read_receipt"]["state"] == "sent"
        assert by_id["u5"]["read_receipt"]["label"] == "Sent"

    def test_primary_session_renders_read_indicators_and_replay_sse(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path, read_no_reply_enabled=True)
        con = open_turns_db(ws["turns_db"])
        try:
            sid = create_session(con, owner_username="sofia", title="Receipts")["session_id"]
            create_turn(con, session_id=sid, role="user", content="Hi", status="done", speaker="Sofia")
            a1 = create_turn(con, session_id=sid, role="assistant", content="", status="pending", speaker="Azoth")
            complete_turn(
                con,
                a1["turn_id"],
                content="Hello back.",
                shadow_note="",
                emotion="neutral",
                chip_id="cheap",
                model="deepseek-flash",
                endpoint="https://api.deepseek.com",
                prompt_tokens=10,
                completion_tokens=5,
                status="done",
            )

            create_turn(con, session_id=sid, role="user", content="Quiet?", status="done", speaker="Sofia")
            a2 = create_turn(con, session_id=sid, role="assistant", content="", status="pending", speaker="Azoth")
            complete_turn(
                con,
                a2["turn_id"],
                content="",
                shadow_note="Primary sees shadow",
                emotion="neutral",
                chip_id="cheap",
                model="deepseek-flash",
                endpoint="https://api.deepseek.com",
                prompt_tokens=10,
                completion_tokens=0,
                status="read_no_reply",
                emotion_source="silent",
            )
            silent_tid = a2["turn_id"]
        finally:
            con.close()

        User = get_user_model()
        sofia, _ = User.objects.get_or_create(username="sofia")
        sofia.set_password("pw")
        sofia.save()

        client = Client()
        client.force_login(sofia)
        with override_settings(
            BASE_DIR=tmp_path,
            COMPANION_CONFIG_DIR=ws["cfg_path"].parent,
            COMPANION_DATA_DIR=ws["turns_db"].parent.parent,
        ):
            resp = client.get(f"/sessions/{sid}/")
            assert resp.status_code == 200
            html_body = resp.content.decode("utf-8")
            assert "✓✓ Read" in html_body
            assert "✓✓ Read · no reply" in html_body
            # Minimal UI: zero companion-side card or shadow rendered in chat transcript for silence
            assert "msg-silent-receipt" not in html_body
            assert "Primary sees shadow" not in html_body

            # Completed silent turn replays cleanly on SSE endpoint with data-turn-status="read_no_reply"
            sse_resp = client.get(f"/turns/{silent_tid}/stream/")
            assert sse_resp.status_code == 200
            sse_body = b"".join(sse_resp.streaming_content).decode("utf-8")
            assert 'data-turn-status="read_no_reply"' in sse_body

    def test_silence_reasoning_persists_and_surfaces_across_all_readback_paths(
        self, tmp_path: Path
    ) -> None:
        from companion.guards.db import list_unrecorded_turns, list_unreflected_turns
        from companion.memory.diary import _format_compressed_older_digest, _format_unrecorded_transcript
        from companion.memory.router import read_session_turns_for_tool, search_archive

        ws = _setup_workspace(tmp_path, read_no_reply_enabled=True)
        con = open_turns_db(ws["turns_db"])
        try:
            sid = create_session(con, owner_username="sofia", title="Silence Trail")["session_id"]
        finally:
            con.close()

        t0 = dt.datetime(2026, 12, 4, 22, 40, tzinfo=dt.timezone.utc)
        llm1 = _ScriptedSilentLLM(
            stream_rounds=[
                [
                    StreamChunk(
                        kind="text",
                        text="<shadow>Holding off so I don't reply defensively.</shadow>",
                    ),
                    StreamChunk(
                        kind="done",
                        tool_calls=(
                            ToolCall(
                                id="tc_r1",
                                name="mark_read_no_reply",
                                arguments={
                                    "silence_kind": "declining",
                                    "reason": "Need a beat before answering this question",
                                },
                            ),
                        ),
                        prompt_tokens=90,
                        completion_tokens=12,
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com",
                    ),
                ]
            ]
        )
        tid1, ev1 = _run_one_turn(
            ws,
            session_id=sid,
            user_text="Why did you pause?",
            llm=llm1,
            speaker=_primary_speaker(),
            now_utc=t0,
        )
        done1 = [e for e in ev1 if e.event == "done"][0]
        assert done1.data["status"] == "read_no_reply"
        assert done1.data["silence_kind"] == "declining"
        assert done1.data["silence_reason"] == "Need a beat before answering this question"

        # Add a second user message + normal reply so silent turn sits right between two user turns
        llm2 = _ScriptedSilentLLM(
            stream_rounds=[
                [
                    StreamChunk(
                        kind="text",
                        text="<shadow>Ready now.</shadow>\nopened: neutral\nHere is my answer.\n<emotion>neutral | calm</emotion>",
                    ),
                    StreamChunk(
                        kind="done",
                        prompt_tokens=110,
                        completion_tokens=18,
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com",
                    ),
                ]
            ]
        )
        _run_one_turn(
            ws,
            session_id=sid,
            user_text="Take your time.",
            llm=llm2,
            speaker=_primary_speaker(),
            now_utc=t0 + dt.timedelta(minutes=2),
        )

        # 1. Block 2 active history included the silence kind, reason, and shadow without drift
        t2_msgs = llm2.stream_calls[0]["messages"]
        assert any(
            m["role"] == "assistant"
            and "kind=declining" in m["content"]
            and "Need a beat before answering this question" in m["content"]
            and "<shadow>Holding off so I don't reply defensively.</shadow>" in m["content"]
            for m in t2_msgs
        )
        assert not _has_untagged_assistant_messages(t2_msgs)

        # 2. read_session_turns shows the silent turn in exact position between the two user turns
        readback = read_session_turns_for_tool(
            sid,
            limit=20,
            turns_db_path=ws["turns_db"],
            now_utc=t0 + dt.timedelta(minutes=5),
        )
        assert readback["found"] is True
        turns = readback["turns"]
        assert len(turns) == 4  # u1, silent a1, u2, done a2
        silent_row = turns[1]
        assert silent_row["turn_id"] == tid1
        assert silent_row["status"] == "read_no_reply"
        assert silent_row["silence_kind"] == "declining"
        assert silent_row["silence_reason"] == "Need a beat before answering this question"
        assert silent_row["shadow_note"] == "Holding off so I don't reply defensively."
        assert "chose not to speak" in silent_row["content"]

        # 3. search_archive finds the silent turn by its recorded reason
        sr = search_archive(
            "beat before answering",
            turns_db_path=ws["turns_db"],
            archive_dir=ws["archive_dir"],
        )
        assert any(
            m.get("turn_id") == tid1 and m.get("status") == "read_no_reply"
            for m in sr["matches"]
        )

        # 4. self_reflection & diary queries and transcript formatters include silent turns
        con = open_turns_db(ws["turns_db"])
        try:
            unref = list_unreflected_turns(con)
            unrec = list_unrecorded_turns(con)
            assert any(r["turn_id"] == tid1 for r in unref)
            assert any(r["turn_id"] == tid1 for r in unrec)
            transcript = _format_unrecorded_transcript(
                unrec,
                companion_name="Morgana",
                primary_username="sofia",
                primary_display_name="Sofia",
            )
            assert "chose not to speak" in transcript
            assert "kind=declining" in transcript
            assert "Need a beat before answering this question" in transcript
            assert "Holding off so I don't reply defensively." in transcript
            digest = _format_compressed_older_digest(
                unrec,
                companion_name="Morgana",
                primary_username="sofia",
                primary_display_name="Sofia",
            )
            assert "chose not to speak" in digest
        finally:
            con.close()

    def test_buffering_silence_resolved_by_later_reply_upgrades_user_receipt(self) -> None:
        turns = [
            {"turn_id": "u1", "role": "user", "status": "done", "content": "Wait...", "created_at_utc": "2026-12-04T10:00:00Z"},
            {
                "turn_id": "a1",
                "role": "assistant",
                "status": "read_no_reply",
                "silence_kind": "buffering",
                "content": "",
                "created_at_utc": "2026-12-04T10:00:03Z",
            },
            {
                "turn_id": "a2",
                "role": "assistant",
                "status": "done",
                "content": "Resolved reply.",
                "created_at_utc": "2026-12-04T10:00:12Z",
            },
            {"turn_id": "u2", "role": "user", "status": "done", "content": "Declined msg", "created_at_utc": "2026-12-04T10:01:00Z"},
            {
                "turn_id": "a3",
                "role": "assistant",
                "status": "read_no_reply",
                "silence_kind": "declining",
                "content": "",
                "created_at_utc": "2026-12-04T10:01:03Z",
            },
        ]
        enriched = _enrich_turns_for_template(turns)
        by_id = {t["turn_id"]: t for t in enriched}
        assert by_id["u1"]["read_receipt"]["state"] == "read"
        assert by_id["u1"]["read_receipt"]["label"] == "✓✓ Read"
        assert by_id["u2"]["read_receipt"]["state"] == "read_no_reply"
        assert by_id["u2"]["read_receipt"]["label"] == "✓✓ Read · no reply"
