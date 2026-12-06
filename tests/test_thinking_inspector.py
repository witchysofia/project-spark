"""Tests for the ephemeral, read-only Model Thinking sidebar inspector."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.sessions.models import Session
from django.test import Client, override_settings

from companion import views as companion_views
from companion.config import ModelTierConfig
from companion.engine.thinking_buffer import (
    MAX_THINKING_ENTRIES,
    append_thinking_chunk,
    clear_thinking_buffer,
    finish_thinking_turn,
    list_thinking_entries,
    start_thinking_turn,
    thinking_status_summary,
)
from companion.guards.db import create_session, get_turn, open_turns_db
from companion.llm.client import CompletionResult, LLMClient, StreamChunk, ToolCall


class _ThinkingStubLLMClient(LLMClient):
    """Minimal strict LLM double emitting native thoughts and tool rounds."""

    def __init__(self, stream_rounds: list[list[StreamChunk]]) -> None:
        super().__init__()
        self._stream_rounds = list(stream_rounds)

    def stream_chat(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        tool_choice: str | None = None,
        reasoning_effort: str | None = None,
        **_extra: Any,
    ) -> Iterator[StreamChunk]:
        yield from self._stream_rounds.pop(0)

    def complete(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        tool_choice: str | None = None,
        reasoning_effort: str | None = None,
    ) -> CompletionResult:
        return CompletionResult(
            content="neutral",
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=10,
            completion_tokens=1,
        )


def _parse_sse_frames(raw_sse: str) -> list[tuple[str, str]]:
    frames: list[tuple[str, str]] = []
    for block in raw_sse.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = ""
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line[len("event:") :].strip()
            elif line.startswith("data:"):
                data_lines.append(line[len("data:") :].lstrip(" "))
        frames.append((event_name, "\n".join(data_lines)))
    return frames


@pytest.fixture
def isolated_thinking_env(tmp_path: Path) -> Iterator[dict[str, Any]]:
    clear_thinking_buffer()
    data_dir = tmp_path / "data"
    shutil.copytree(Path(settings.COMPANION_DATA_DIR) / "shelf", data_dir / "shelf")
    shutil.copytree(
        Path(settings.COMPANION_DATA_DIR) / "library",
        data_dir / "library",
        ignore=shutil.ignore_patterns("people"),
    )
    for sub in ("db", "drafts", "diary", "eras", "archive", "changes", "stats", "logs", "backups", "shelf_proposals"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    (data_dir / "library" / "people").mkdir(parents=True, exist_ok=True)

    User = get_user_model()
    Session.objects.all().delete()
    User.objects.all().delete()
    sofia = User.objects.create_superuser(
        username="sofia",
        email="",
        password="sofia-test-password",
        first_name="Sofia",
    )
    guest = User.objects.create_user(
        username="guest1",
        email="",
        password="guest-test-password",
        first_name="Guest",
    )
    with override_settings(
        COMPANION_DATA_DIR=data_dir,
        COMPANION_NATIVE_THINKING_DEBUG=True,
    ):
        yield {"data_dir": data_dir, "sofia": sofia, "guest": guest}
    clear_thinking_buffer()
    Session.objects.all().delete()
    User.objects.all().delete()


class TestThinkingBuffer:
    def test_buffer_is_bounded_per_round_and_drops_empty_turns(self) -> None:
        clear_thinking_buffer()
        try:
            start_thinking_turn(
                turn_id="empty-turn",
                session_id="s0",
                chip_id="cheap",
                model="deepseek-flash",
                turn_mode="chat",
                started_at_utc="2026-11-28T23:00:00Z",
            )
            finish_thinking_turn("empty-turn")
            assert list_thinking_entries() == []

            for idx in range(MAX_THINKING_ENTRIES + 4):
                tid = f"t-{idx}"
                start_thinking_turn(
                    turn_id=tid,
                    session_id="s1",
                    chip_id="cheap",
                    model="deepseek-flash",
                    turn_mode="chat",
                    started_at_utc="2026-11-28T23:00:00Z",
                )
                append_thinking_chunk(tid, round_index=0, text=f"r0-{idx} ")
                append_thinking_chunk(tid, round_index=1, text=f"r1-{idx}")
                finish_thinking_turn(tid)

            entries = list_thinking_entries()
            assert len(entries) == MAX_THINKING_ENTRIES
            assert entries[0]["turn_id"] == f"t-{MAX_THINKING_ENTRIES + 3}"
            assert entries[0]["rounds"][0]["text"] == f"r0-{MAX_THINKING_ENTRIES + 3} "
            assert entries[0]["rounds"][1]["text"] == f"r1-{MAX_THINKING_ENTRIES + 3}"
            assert thinking_status_summary()["count"] == MAX_THINKING_ENTRIES
        finally:
            clear_thinking_buffer()


class TestThinkingSidebarInspector:
    def test_primary_user_sees_ephemeral_thinking_in_drawer_without_disk_persistence(
        self, isolated_thinking_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_llm = _ThinkingStubLLMClient(
            stream_rounds=[
                [
                    StreamChunk("thought", "Round 0: checking threads block first."),
                    StreamChunk("done", tool_calls=(ToolCall("c1", "load_block", {"block_id": "threads"}),)),
                ],
                [
                    StreamChunk("thought", "Round 1: composing concise reply."),
                    StreamChunk(
                        "text",
                        "<shadow>Kept internal shadow concise.</shadow>All clear here.<emotion>neutral | steady</emotion>",
                    ),
                    StreamChunk(
                        "done",
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com/chat/completions",
                        prompt_tokens=120,
                        completion_tokens=20,
                    ),
                ],
            ]
        )
        monkeypatch.setattr(companion_views, "get_llm_client", lambda: fake_llm)

        con = open_turns_db()
        try:
            sess = create_session(con, title="Thinking Inspector Test", owner_username="sofia")
        finally:
            con.close()

        client = Client()
        assert client.login(username="sofia", password="sofia-test-password") is True

        # Sidebar renders the Room Settings hub which houses the read-only Model Thinking sub-tab
        page_resp = client.get(f"/sessions/{sess['session_id']}/")
        assert page_resp.status_code == 200
        page_html = page_resp.content.decode("utf-8")
        assert 'data-menu-tab="room"' in page_html
        hub_resp = client.get("/drawers/hub/room/")
        assert hub_resp.status_code == 200
        hub_html = hub_resp.content.decode("utf-8")
        assert 'data-hub-subtab="thinking"' in hub_html
        assert "/drawers/thinking/" in hub_html

        # Post message -> get pending SSE URL -> consume SSE stream
        post_resp = client.post(
            f"/sessions/{sess['session_id']}/messages/",
            {"message": "Check threads.", "tier": "cheap", "mode": "chat"},
        )
        assert post_resp.status_code == 200
        post_html = post_resp.content.decode("utf-8")
        assert 'sse-swap="thought"' in post_html

        con = open_turns_db()
        try:
            rows = con.execute(
                "SELECT turn_id FROM turns WHERE session_id = ? AND role = 'assistant' ORDER BY rowid DESC LIMIT 1",
                (sess["session_id"],),
            ).fetchall()
            assistant_turn_id = rows[0]["turn_id"]
        finally:
            con.close()

        sse_resp = client.get(f"/turns/{assistant_turn_id}/stream/")
        assert sse_resp.status_code == 200
        raw_sse = b"".join(sse_resp.streaming_content).decode("utf-8")
        frames = _parse_sse_frames(raw_sse)

        thought_frames = [json.loads(data) for ev, data in frames if ev == "thought"]
        assert len(thought_frames) == 2
        assert thought_frames[0]["round_index"] == 0
        assert "Round 0: checking threads block first." in thought_frames[0]["text"]
        assert thought_frames[1]["round_index"] == 1
        assert "Round 1: composing concise reply." in thought_frames[1]["text"]

        # Drawer displays both rounds read-only even though <shadow> was also emitted
        drawer_resp = client.get("/drawers/thinking/")
        assert drawer_resp.status_code == 200
        drawer_html = drawer_resp.content.decode("utf-8")
        assert "Round 0: checking threads block first." in drawer_html
        assert "Round 1: composing concise reply." in drawer_html
        assert "Round 1" in drawer_html and "Round 2" in drawer_html
        assert "never written to disk" in drawer_html
        assert 'data-thinking-summary-badge' not in drawer_html

        # Drawer is read-only (POST rejected)
        assert client.post("/drawers/thinking/").status_code == 405

        # Nothing was saved to SQLite or log files
        con = open_turns_db()
        try:
            turn_row = get_turn(con, assistant_turn_id)
            assert turn_row is not None
            assert turn_row["shadow_note"] == "Kept internal shadow concise."
            assert "Round 0:" not in turn_row["content"]
            assert "Round 0:" not in turn_row["shadow_note"]
        finally:
            con.close()

        for log_file in (isolated_thinking_env["data_dir"] / "logs").rglob("*"):
            if log_file.is_file():
                assert "Round 0: checking threads block first." not in log_file.read_text(encoding="utf-8", errors="ignore")

        # Menu status reports ephemeral thinking count/sig
        status_resp = client.get("/api/menu-status/")
        assert status_resp.status_code == 200
        status_data = status_resp.json()
        assert status_data["thinking_count"] == 1
        assert status_data["thinking_streaming"] is False

        # Clearing RAM buffer leaves drawer empty (confirming zero disk persistence)
        clear_thinking_buffer()
        empty_resp = client.get("/drawers/thinking/")
        assert empty_resp.status_code == 200
        assert "No in-memory model thinking captured yet" in empty_resp.content.decode("utf-8")

    def test_guest_is_blocked_from_thinking_drawer_and_guest_turns_do_not_populate_buffer(
        self, isolated_thinking_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_llm = _ThinkingStubLLMClient(
            stream_rounds=[
                [
                    StreamChunk("thought", "Guest turn internal thought."),
                    StreamChunk("text", "<shadow>Guest shadow.</shadow>Hello guest.<emotion>neutral | polite</emotion>"),
                    StreamChunk("done", model="deepseek-flash", prompt_tokens=50, completion_tokens=10),
                ]
            ]
        )
        monkeypatch.setattr(companion_views, "get_llm_client", lambda: fake_llm)

        con = open_turns_db()
        try:
            guest_sess = create_session(con, title="Guest Chat", owner_username="guest1")
        finally:
            con.close()

        guest_client = Client()
        assert guest_client.login(username="guest1", password="guest-test-password") is True

        page_html = guest_client.get(f"/sessions/{guest_sess['session_id']}/").content.decode("utf-8")
        assert 'data-menu-tab="thinking"' not in page_html
        assert "/drawers/thinking/" not in page_html
        assert guest_client.get("/drawers/thinking/").status_code == 403

        guest_client.post(
            f"/sessions/{guest_sess['session_id']}/messages/",
            {"message": "Hello", "tier": "cheap", "mode": "chat"},
        )
        con = open_turns_db()
        try:
            row = con.execute(
                "SELECT turn_id FROM turns WHERE session_id = ? AND role = 'assistant' ORDER BY rowid DESC LIMIT 1",
                (guest_sess["session_id"],),
            ).fetchone()
            guest_turn_id = row["turn_id"]
        finally:
            con.close()

        sse_resp = guest_client.get(f"/turns/{guest_turn_id}/stream/")
        assert sse_resp.status_code == 200
        raw_sse = b"".join(sse_resp.streaming_content).decode("utf-8")
        frames = _parse_sse_frames(raw_sse)
        assert not any(ev == "thought" for ev, _ in frames)
        assert list_thinking_entries() == []

    def test_disabled_by_default_and_enabled_by_manage_py_flag(
        self, isolated_thinking_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import os
        import sys
        import manage
        from django.core import management

        # 1. Disabled when COMPANION_NATIVE_THINKING_DEBUG is False
        fake_llm = _ThinkingStubLLMClient(
            stream_rounds=[
                [
                    StreamChunk("thought", "Hidden when flag is off."),
                    StreamChunk("text", "<shadow>Normal shadow.</shadow>Reply.<emotion>neutral | ok</emotion>"),
                    StreamChunk("done", model="deepseek-flash", prompt_tokens=40, completion_tokens=10),
                ]
            ]
        )
        monkeypatch.setattr(companion_views, "get_llm_client", lambda: fake_llm)

        con = open_turns_db()
        try:
            sess = create_session(con, title="Flag Off Test", owner_username="sofia")
        finally:
            con.close()

        client = Client()
        assert client.login(username="sofia", password="sofia-test-password") is True

        with override_settings(COMPANION_NATIVE_THINKING_DEBUG=False):
            page_html = client.get(f"/sessions/{sess['session_id']}/").content.decode("utf-8")
            assert 'data-menu-tab="thinking"' not in page_html
            assert "/drawers/thinking/" not in page_html
            assert client.get("/drawers/thinking/").status_code == 404

            post_html = client.post(
                f"/sessions/{sess['session_id']}/messages/",
                {"message": "Test off", "tier": "cheap", "mode": "chat"},
            ).content.decode("utf-8")
            assert 'sse-swap="thought"' not in post_html

            con = open_turns_db()
            try:
                row = con.execute(
                    "SELECT turn_id FROM turns WHERE session_id = ? AND role = 'assistant' ORDER BY rowid DESC LIMIT 1",
                    (sess["session_id"],),
                ).fetchone()
                tid = row["turn_id"]
            finally:
                con.close()

            sse_resp = client.get(f"/turns/{tid}/stream/")
            raw_sse = b"".join(sse_resp.streaming_content).decode("utf-8")
            frames = _parse_sse_frames(raw_sse)
            assert not any(ev == "thought" for ev, _ in frames)
            assert list_thinking_entries() == []
            assert client.get("/api/menu-status/").json()["thinking_sig"] == ""

        # 2. `manage.py runserver --native-thinking-debug` strips the flag and sets env var
        captured_argv: list[str] = []
        monkeypatch.delenv("COMPANION_NATIVE_THINKING_DEBUG", raising=False)
        monkeypatch.setattr(sys, "argv", ["manage.py", "runserver", "127.0.0.1:8000", "--native-thinking-debug"])
        monkeypatch.setattr(management, "execute_from_command_line", lambda argv: captured_argv.extend(argv))
        manage.main()
        assert captured_argv == ["manage.py", "runserver", "127.0.0.1:8000"]
        assert os.environ.get("COMPANION_NATIVE_THINKING_DEBUG") == "1"

    def test_gemini_premium_sends_include_thoughts_only_when_debug_enabled(
        self, isolated_thinking_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import httpx

        seen_payloads: list[dict[str, Any]] = []

        def gem_handler(request: httpx.Request) -> httpx.Response:
            seen_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                text=(
                    'data: {"modelVersion":"gemini-3.8-flash","candidates":[{"content":{"parts":[{"thought":true,"text":"Gemini summary step."},{"text":"<shadow>Kept brief.</shadow>Reply from Gemini.<emotion>neutral | steady</emotion>"}]},"finishReason":"STOP"}]}\n\n'
                ),
            )

        gem_client = LLMClient(http_client=httpx.Client(transport=httpx.MockTransport(gem_handler)))
        monkeypatch.setattr(companion_views, "get_llm_client", lambda: gem_client)

        con = open_turns_db()
        try:
            sess = create_session(con, title="Gemini Thinking Test", owner_username="sofia")
        finally:
            con.close()

        client = Client()
        assert client.login(username="sofia", password="sofia-test-password") is True

        # 1. Debug enabled: Gemini receives includeThoughts=True and drawer shows thought summary
        client.post(
            f"/sessions/{sess['session_id']}/messages/",
            {"message": "Hello Gemini", "tier": "premium", "mode": "chat"},
        )
        con = open_turns_db()
        try:
            tid_on = con.execute(
                "SELECT turn_id FROM turns WHERE session_id = ? AND role = 'assistant' ORDER BY rowid DESC LIMIT 1",
                (sess["session_id"],),
            ).fetchone()["turn_id"]
        finally:
            con.close()

        sse_on = b"".join(client.get(f"/turns/{tid_on}/stream/").streaming_content).decode("utf-8")
        frames_on = _parse_sse_frames(sse_on)
        assert seen_payloads[-1]["generationConfig"]["thinkingConfig"] == {
            "thinkingLevel": "low",
            "includeThoughts": True,
        }
        assert any(
            ev == "thought"
            and "Gemini summary step." in data
            and json.loads(data).get("is_summary") is True
            for ev, data in frames_on
        )
        drawer_html = client.get("/drawers/thinking/").content.decode("utf-8")
        assert "Gemini summary step." in drawer_html
        assert 'data-thinking-summary-badge' in drawer_html
        assert ">summary<" in drawer_html

        # 2. Debug disabled: primary turns still request includeThoughts for 30-day persistence
        # (`sug_d754e4361c95`), while SSE thought events and the thinking drawer remain hidden.
        with override_settings(COMPANION_NATIVE_THINKING_DEBUG=False):
            client.post(
                f"/sessions/{sess['session_id']}/messages/",
                {"message": "Hello Gemini quiet", "tier": "premium", "mode": "deep"},
            )
            con = open_turns_db()
            try:
                tid_off = con.execute(
                    "SELECT turn_id FROM turns WHERE session_id = ? AND role = 'assistant' ORDER BY rowid DESC LIMIT 1",
                    (sess["session_id"],),
                ).fetchone()["turn_id"]
            finally:
                con.close()

            sse_off = b"".join(client.get(f"/turns/{tid_off}/stream/?mode=deep").streaming_content).decode("utf-8")
            frames_off = _parse_sse_frames(sse_off)
            assert seen_payloads[-1]["generationConfig"]["thinkingConfig"] == {
                "thinkingLevel": "high",
                "includeThoughts": True,
            }
            assert not any(ev == "thought" for ev, _ in frames_off)

    def test_turn_context_exposes_measured_flag_and_logs_transitions_with_turn_id(
        self, tmp_path: Path
    ) -> None:
        from companion.auth import SpeakerIdentity
        from companion.config import ModelsConfig
        from companion.engine.turn_loop import NATIVE_THINKING_DEBUG_META_KEY, run_turn
        from companion.guards.db import create_turn, get_meta
        from companion.logging_store import read_logs

        src = Path(settings.COMPANION_DATA_DIR)
        shelf_dir = tmp_path / "shelf"
        library_dir = tmp_path / "library"
        shutil.copytree(src / "shelf", shelf_dir)
        shutil.copytree(src / "library", library_dir, ignore=shutil.ignore_patterns("people"))
        (library_dir / "people").mkdir(parents=True, exist_ok=True)
        for sub in ("drafts", "archive", "backups", "changes", "diary", "objections", "suggestions", "stats", "logs"):
            (tmp_path / sub).mkdir(parents=True, exist_ok=True)
        turns_db = tmp_path / "turns.sqlite"
        locks_db = tmp_path / "locks.sqlite"
        logs_dir = tmp_path / "logs"

        seen_user_msgs: list[str] = []

        class _CaptureTurnLLM(_ThinkingStubLLMClient):
            def stream_chat(self, tier, *, system_prompt, messages, **kwargs):
                seen_user_msgs.append(str(messages[-1]["content"]))
                yield from super().stream_chat(tier, system_prompt=system_prompt, messages=messages, **kwargs)

        cheap = ModelTierConfig(
            chip_id="cheap",
            provider="openai_compatible",
            model="deepseek-flash",
            endpoint="https://api.deepseek.com/chat/completions",
            api_key_env="",
            max_tokens=8192,
        )
        cfg = ModelsConfig(
            default_chat_tier="cheap",
            background_jobs={"emotion_classifier": "cheap", "diary_writer": "cheap", "self_reflection": "cheap"},
            tiers={"cheap": cheap},
        )

        con = open_turns_db(turns_db)
        sess = create_session(con, title="Flag State Transitions", owner_username="sofia")
        guest_sess = create_session(con, title="Guest Isolation", owner_username="guest1")
        turn_ids: list[str] = []
        for idx in range(4):
            create_turn(con, session_id=sess["session_id"], role="user", content=f"Msg {idx}", started_at=10.0 + idx, finished_at=10.0 + idx)
            pending = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending", started_at=11.0 + idx)
            turn_ids.append(pending["turn_id"])
        create_turn(con, session_id=guest_sess["session_id"], role="user", content="Guest msg", started_at=20.0, finished_at=20.0)
        guest_pending = create_turn(con, session_id=guest_sess["session_id"], role="assistant", status="pending", started_at=21.0)
        con.close()

        llm = _CaptureTurnLLM(
            [
                [StreamChunk("text", "<shadow>s0</shadow>r0<emotion>neutral | ok</emotion>"), StreamChunk("done")],
                [StreamChunk("text", "<shadow>s1</shadow>r1<emotion>neutral | ok</emotion>"), StreamChunk("done")],
                [StreamChunk("text", "<shadow>s2</shadow>r2<emotion>neutral | ok</emotion>"), StreamChunk("done")],
                [StreamChunk("text", "<shadow>s3</shadow>r3<emotion>neutral | ok</emotion>"), StreamChunk("done")],
                [StreamChunk("text", "<shadow>sg</shadow>rg<emotion>neutral | ok</emotion>"), StreamChunk("done")],
            ]
        )

        # Turn 0: off (initial baseline logged), Turn 1: off (steady, no new transition log),
        # Turn 2: on (off -> on logged), Turn 3: off (on -> off logged)
        for tid, flag in zip(turn_ids, (False, False, True, False)):
            evs = list(
                run_turn(
                    session_id=sess["session_id"],
                    turn_id=tid,
                    tier_id="cheap",
                    client=llm,
                    models_cfg=cfg,
                    turns_db_path=turns_db,
                    locks_db_path=locks_db,
                    shelf_dir=shelf_dir,
                    library_dir=library_dir,
                    drafts_dir=tmp_path / "drafts",
                    logs_dir=logs_dir,
                    native_thinking_debug=flag,
                )
            )
            expected = "on" if flag else "off"
            assert f"native_thinking_debug: {expected}" in seen_user_msgs[-1]
            done_ev = [e.data for e in evs if e.event == "done"][0]
            assert done_ev["native_thinking_debug"] == expected

        # Guest turn does NOT expose native_thinking_debug in <turn_context>
        guest_speaker = SpeakerIdentity(username="guest1", display_name="Guest", is_primary=False)
        list(
            run_turn(
                session_id=guest_sess["session_id"],
                turn_id=guest_pending["turn_id"],
                tier_id="cheap",
                speaker=guest_speaker,
                client=llm,
                models_cfg=cfg,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                shelf_dir=shelf_dir,
                library_dir=library_dir,
                drafts_dir=tmp_path / "drafts",
                logs_dir=logs_dir,
                native_thinking_debug=True,
            )
        )
        assert "native_thinking_debug:" not in seen_user_msgs[-1]

        # Exactly 3 transition events logged (initialized off, off -> on, on -> off) with turn_ids
        logs = read_logs(source="companion", category="native_thinking_debug", logs_dir=logs_dir)
        events = logs["companion_events"]
        assert len(events) == 3
        assert events[0]["detail"]["turn_id"] == turn_ids[0]
        assert events[0]["detail"]["state"] == "off"
        assert events[0]["detail"]["prev_state"] is None
        assert events[1]["detail"]["turn_id"] == turn_ids[2]
        assert events[1]["detail"]["state"] == "on"
        assert events[1]["detail"]["prev_state"] == "off"
        assert events[2]["detail"]["turn_id"] == turn_ids[3]
        assert events[2]["detail"]["state"] == "off"
        assert events[2]["detail"]["prev_state"] == "on"

        con = open_turns_db(turns_db)
        try:
            meta_val = json.loads(get_meta(con, NATIVE_THINKING_DEBUG_META_KEY) or "{}")
            assert meta_val["state"] == "off"
            assert meta_val["turn_id"] == turn_ids[3]
        finally:
            con.close()
