"""Tests for typing-cadence buffering, dispatch delay, and reassessment failsafe (`sug_268d3d954c48`).

Verifies:
- `POST /sessions/<sid>/typing/` accepts strictly integer `char_count` + boolean `enabled`,
  rejects any draft text payload with `400`, and returns `403` for guests.
- Client toggle Off produces `composer_typing: disabled_by_user` in `<turn_context>`
  (distinct from `0` chars).
- Measured `typing_char_count` and `typing_checked_at_utc` persist on the turn record
  in `turns.sqlite` and appear in `read_session_turns`.
- Dispatch-delay superseding cancels an unstarted pending turn when a second message arrives
  mid-delay (`0` LLM calls on superseded turn).
- Reassessment failsafe (`schedule_buffering_reassessment`):
  - Waits with 0 LLM calls while character count keeps increasing.
  - Cancels immediately with 0 LLM calls when a new message arrives.
  - Wakes on stall or clearing to 0 with measured delta and non-demanding guidance.
  - Wakes at `max_checks` while still typing with `wake_reason="max_checks_reached"` so the
    companion can freely decide whether to answer or hold passively.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from django.contrib.auth import get_user_model
from django.test import Client, override_settings

from companion.auth import TRUST_PRIMARY, SpeakerIdentity
from companion.config import load_models_config
from companion.engine.turn_loop import run_turn
from companion.engine.typing_state import (
    cancel_buffering_reassessment,
    clear_all_typing_state,
    read_typing_snapshot,
    register_dispatch_waiter,
    schedule_buffering_reassessment,
    supersede_dispatch_waiters,
    update_typing_signal,
)
from companion.guards.db import (
    cancel_pending_turn,
    create_session,
    create_turn,
    get_turn,
    open_turns_db,
)
from companion.llm.client import LLMClient, StreamChunk, ToolCall
from companion.memory.library import materialize_starter_library
from companion.memory.router import read_session_turns_for_tool
from companion.memory.shelf import materialize_starter_shelf


@pytest.fixture(autouse=True)
def _clean_typing_state() -> Iterator[None]:
    clear_all_typing_state()
    yield
    clear_all_typing_state()


class _ScriptedTypingLLM(LLMClient):
    def __init__(self, stream_rounds: list[list[StreamChunk]]) -> None:
        super().__init__()
        self._stream_rounds = list(stream_rounds)
        self.stream_calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **_extra: Any,
    ) -> Iterator[StreamChunk]:
        self.stream_calls.append(
            {
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tool_names": [str(t.get("name") or "") for t in (tools or [])],
            }
        )
        for ch in self._stream_rounds.pop(0):
            yield ch


def _setup_room(tmp_path: Path, **cfg_overrides: Any) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    lib_dir = materialize_starter_library(data_dir / "library")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "name": "Morgana",
        "primary_username": "sofia",
        "primary_display_name": "Sofia",
        "timezone": "UTC",
        "portrait_scale": 1,
        "read_no_reply_enabled": True,
        "typing_indicator_enabled": True,
        "typing_dispatch_delay_seconds": 2.5,
        "typing_reassess_delay_seconds": 8.0,
        "typing_reassess_max_checks": 6,
    }
    cfg.update(cfg_overrides)
    (cfg_dir / "companion.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    repo_models = Path(__file__).resolve().parent.parent / "config" / "models.json"
    (cfg_dir / "models.json").write_text(repo_models.read_text(encoding="utf-8"), encoding="utf-8")
    return {
        "cfg_dir": cfg_dir,
        "data_dir": data_dir,
        "shelf_dir": shelf_dir,
        "library_dir": lib_dir,
        "turns_db": data_dir / "db" / "turns.sqlite",
        "locks_db": data_dir / "db" / "locks.sqlite",
    }


class TestTypingSignalEndpointAndPrivacy:
    def test_primary_count_only_and_rejects_draft_text_and_guests(self, tmp_path: Path) -> None:
        ws = _setup_room(tmp_path)
        con = open_turns_db(ws["turns_db"])
        try:
            sid = create_session(con, owner_username="sofia", title="Typing")["session_id"]
        finally:
            con.close()

        User = get_user_model()
        sofia, _ = User.objects.get_or_create(username="sofia")
        sofia.set_password("pw")
        sofia.save()
        guest, _ = User.objects.get_or_create(username="guest_visitor")
        guest.set_password("pw")
        guest.save()

        p_client = Client()
        p_client.force_login(sofia)
        g_client = Client()
        g_client.force_login(guest)

        with override_settings(
            BASE_DIR=tmp_path,
            COMPANION_CONFIG_DIR=ws["cfg_dir"],
            COMPANION_DATA_DIR=ws["data_dir"],
        ):
            # Guests are strictly forbidden (primary-only feature)
            r_guest = g_client.post(
                f"/sessions/{sid}/typing/",
                data=json.dumps({"char_count": 12, "enabled": True}),
                content_type="application/json",
            )
            assert r_guest.status_code == 403

            # Rejects any draft prose field
            r_text = p_client.post(
                f"/sessions/{sid}/typing/",
                data=json.dumps({"char_count": 12, "enabled": True, "text": "secret draft"}),
                content_type="application/json",
            )
            assert r_text.status_code == 400

            # Accepts integer char_count only
            r_ok = p_client.post(
                f"/sessions/{sid}/typing/",
                data=json.dumps({"char_count": 47, "enabled": True}),
                content_type="application/json",
            )
            assert r_ok.status_code == 204
            snap = read_typing_snapshot("default", sid, "sofia")
            assert snap.enabled is True
            assert snap.char_count == 47
            assert "47 chars in send box" in snap.to_prompt_line()

            # Client toggle Off reports disabled_by_user (distinct from 0)
            r_off = p_client.post(
                f"/sessions/{sid}/typing/",
                data=json.dumps({"char_count": 0, "enabled": False}),
                content_type="application/json",
            )
            assert r_off.status_code == 204
            snap_off = read_typing_snapshot("default", sid, "sofia")
            assert snap_off.enabled is False
            assert snap_off.char_count is None
            assert "disabled_by_user" in snap_off.to_prompt_line()


class TestTurnContextMetadataAndSuperseding:
    def test_typing_metadata_injected_into_turn_context_and_persisted(self, tmp_path: Path) -> None:
        ws = _setup_room(tmp_path)
        con = open_turns_db(ws["turns_db"])
        try:
            sid = create_session(con, owner_username="sofia", title="Cadence")["session_id"]
            create_turn(con, session_id=sid, role="user", content="First part...", status="done", speaker="Sofia")
            asst = create_turn(con, session_id=sid, role="assistant", content="", status="pending", chip_id="cheap", speaker="Morgana")
            tid = asst["turn_id"]
        finally:
            con.close()

        t0 = dt.datetime(2026, 12, 4, 23, 5, 0, tzinfo=dt.timezone.utc)
        update_typing_signal("default", sid, "sofia", char_count=52, enabled=True, now_epoch=t0.timestamp())
        snap = read_typing_snapshot("default", sid, "sofia", now_utc=t0)

        llm = _ScriptedTypingLLM(
            [
                [
                    StreamChunk(kind="text", text="<shadow>Sofia is actively typing a second message (52 chars).</shadow>"),
                    StreamChunk(
                        kind="done",
                        tool_calls=(
                            ToolCall(
                                id="tc_buf",
                                name="mark_read_no_reply",
                                arguments={"silence_kind": "buffering", "reason": "Waiting on 52 chars in progress"},
                            ),
                        ),
                        prompt_tokens=80,
                        completion_tokens=15,
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com",
                    ),
                ]
            ]
        )
        events = list(
            run_turn(
                session_id=sid,
                turn_id=tid,
                tier_id="cheap",
                client=llm,
                models_cfg=load_models_config(ws["cfg_dir"] / "models.json"),
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                stats_dir=ws["data_dir"] / "stats",
                logs_dir=ws["data_dir"] / "logs",
                companion_cfg_path=ws["cfg_dir"] / "companion.json",
                speaker=SpeakerIdentity(
                    username="sofia", display_name="Sofia", is_primary=True, trust_tier=TRUST_PRIMARY
                ),
                typing_snapshot=snap,
                now_fn=lambda: t0,
            )
        )
        assert [e for e in events if e.event == "done"][0].data["silence_kind"] == "buffering"

        # Block 3 <turn_context> saw exact measured char count and opt_in_capabilities
        b3 = str(llm.stream_calls[0]["messages"][-1]["content"])
        assert "composer_typing: 52 chars in send box (checked 2026-12-04T23:05:00Z)" in b3
        assert "typing_indicator=on" in b3

        # Persisted on turn record & surfaced in read_session_turns
        con = open_turns_db(ws["turns_db"])
        try:
            row = get_turn(con, tid)
            assert row is not None
            assert row["typing_char_count"] == 52
            assert row["typing_checked_at_utc"] == "2026-12-04T23:05:00Z"
        finally:
            con.close()

        rb = read_session_turns_for_tool(sid, turns_db_path=ws["turns_db"], now_utc=t0)
        silent_item = [t for t in rb["turns"] if t["turn_id"] == tid][0]
        assert silent_item["typing_char_count"] == 52
        assert silent_item["typing_checked_at_utc"] == "2026-12-04T23:05:00Z"

    def test_dispatch_waiter_superseding_and_pending_turn_cancellation(self, tmp_path: Path) -> None:
        ws = _setup_room(tmp_path)
        con = open_turns_db(ws["turns_db"])
        try:
            sid = create_session(con, owner_username="sofia", title="Burst")["session_id"]
            a1 = create_turn(con, session_id=sid, role="assistant", content="", status="pending", speaker="Morgana")
            ev = register_dispatch_waiter("default", sid, a1["turn_id"])
            assert not ev.is_set()
            superseded = supersede_dispatch_waiters("default", sid, except_turn_id="newer_turn")
            assert a1["turn_id"] in superseded
            assert ev.is_set()
            assert cancel_pending_turn(con, a1["turn_id"]) is True
            assert get_turn(con, a1["turn_id"]) is None
        finally:
            con.close()

    def test_incoming_burst_cadence_line_reports_count_span_and_gaps(self) -> None:
        from companion.engine.turn_loop import _build_incoming_burst_line

        base = dt.datetime(2026, 12, 4, 23, 14, 2, tzinfo=dt.timezone.utc).timestamp()
        # Single user message -> empty (no clutter)
        assert _build_incoming_burst_line(
            [{"role": "user", "status": "done", "started_at": base, "created_at_utc": "2026-12-04T23:14:02Z"}]
        ) == ""

        # 4 messages spanning a buffering hold -> all 4 counted with exact span & gaps
        turns = [
            {"role": "assistant", "status": "done", "started_at": base - 100},
            {"role": "user", "status": "done", "started_at": base, "created_at_utc": "2026-12-04T23:14:02Z"},
            {"role": "assistant", "status": "read_no_reply", "silence_kind": "buffering", "started_at": base + 3},
            {"role": "user", "status": "done", "started_at": base + 18, "created_at_utc": "2026-12-04T23:14:20Z"},
            {"role": "user", "status": "done", "started_at": base + 80, "created_at_utc": "2026-12-04T23:15:22Z"},
            {"role": "user", "status": "done", "started_at": base + 158, "created_at_utc": "2026-12-04T23:16:40Z"},
        ]
        line = _build_incoming_burst_line(turns)
        assert line == (
            "incoming_burst: 4 user messages "
            "(2026-12-04T23:14:02Z to 2026-12-04T23:16:40Z; gaps: +18s, +62s, +78s)"
        )


class TestReassessmentFailsafe:
    def test_waits_while_increasing_then_wakes_at_max_checks_with_full_context(self) -> None:
        sid = "sess_max"
        update_typing_signal("morgana", sid, "sofia", char_count=20, enabled=True)
        resolved: list[tuple[Any, dict[str, Any]]] = []
        done_ev = threading.Event()

        def _resolve(snap: Any, meta: dict[str, Any]) -> None:
            resolved.append((snap, meta))
            done_ev.set()

        # Keep increasing count across 3 checks
        def _typer() -> None:
            for cnt in (45, 90, 140):
                time.sleep(0.05)
                update_typing_signal("morgana", sid, "sofia", char_count=cnt, enabled=True)

        threading.Thread(target=_typer, daemon=True).start()
        schedule_buffering_reassessment(
            entity_slug="morgana",
            session_id=sid,
            username="sofia",
            initial_char_count=20,
            initial_checked_at_utc="2026-12-04T23:05:00Z",
            reassess_delay_seconds=0.07,
            max_checks=2,
            resolve_fn=_resolve,
        )
        assert done_ev.wait(timeout=2.0)
        assert len(resolved) == 1
        snap, meta = resolved[0]
        assert meta["wake_reason"] == "max_checks_reached"
        assert meta["checks_done"] == 2
        assert meta["max_checks"] == 2
        prompt_line = snap.to_prompt_line(reassessment=meta)
        assert "max_checks_reached" in prompt_line
        assert "still_typing" in prompt_line

    def test_wakes_immediately_on_stall_or_zero_and_cancels_on_new_message(self) -> None:
        sid = "sess_stall"
        update_typing_signal("morgana", sid, "sofia", char_count=30, enabled=True)
        resolved: list[tuple[Any, dict[str, Any]]] = []
        done_ev = threading.Event()

        schedule_buffering_reassessment(
            entity_slug="morgana",
            session_id=sid,
            username="sofia",
            initial_char_count=30,
            initial_checked_at_utc="2026-12-04T23:05:00Z",
            reassess_delay_seconds=0.06,
            max_checks=6,
            resolve_fn=lambda snap, meta: (resolved.append((snap, meta)), done_ev.set()),
        )
        assert done_ev.wait(timeout=2.0)
        assert len(resolved) == 1
        snap, meta = resolved[0]
        assert meta["wake_reason"] == "stalled"
        assert meta["checks_done"] == 1
        assert "without asking 'you there?'" in snap.to_prompt_line(reassessment=meta)

        # Cancellation before timer fires -> 0 resolve calls
        sid_cancel = "sess_cancel"
        called: list[bool] = []
        t = schedule_buffering_reassessment(
            entity_slug="morgana",
            session_id=sid_cancel,
            username="sofia",
            initial_char_count=15,
            initial_checked_at_utc="2026-12-04T23:05:00Z",
            reassess_delay_seconds=0.5,
            max_checks=6,
            resolve_fn=lambda _s, _m: called.append(True),
        )
        assert cancel_buffering_reassessment("morgana", sid_cancel) is True
        t.join(timeout=1.0)
        assert called == []


class TestDispatchDelayUiAndBurstSuperseding:
    def test_post_message_hides_assistant_during_dispatch_delay_and_allows_rapid_followup(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_room(tmp_path, typing_indicator_enabled=True, typing_dispatch_delay_seconds=2.5)
        con = open_turns_db(ws["turns_db"])
        try:
            sid = create_session(con, owner_username="sofia", title="Burst UI")["session_id"]
        finally:
            con.close()

        User = get_user_model()
        sofia, _ = User.objects.get_or_create(username="sofia")
        sofia.set_password("pw")
        sofia.save()

        with override_settings(
            BASE_DIR=tmp_path,
            COMPANION_CONFIG_DIR=ws["cfg_dir"],
            COMPANION_DATA_DIR=ws["data_dir"],
        ):
            client = Client()
            client.force_login(sofia)

            # Message 1 enters dispatch delay: assistant article hidden + no eager thinking portrait swap
            r1 = client.post(f"/sessions/{sid}/messages/", {"message": "first part"})
            assert r1.status_code == 200
            html1 = r1.content.decode("utf-8")
            assert 'data-dispatch-waiting="1"' in html1
            assert 'data-awaiting-reply="1"' in html1
            assert "\n  hidden\n" in html1 or " hidden\n" in html1
            assert 'id="portrait-stage" hx-swap-oob="innerHTML"' not in html1

            # Extract first pending assistant turn ID
            import re

            m1 = re.search(r'data-turn-id="([a-f0-9]+)"', html1)
            assert m1 is not None
            asst1_id = m1.group(1)

            # Message 2 immediately follows during dispatch delay: allowed (200), cancels asst1
            r2 = client.post(f"/sessions/{sid}/messages/", {"message": "second part"})
            assert r2.status_code == 200
            html2 = r2.content.decode("utf-8")
            assert 'data-dispatch-waiting="1"' in html2
            assert 'data-awaiting-reply="1"' in html2
            m2 = re.search(r'data-turn-id="([a-f0-9]+)"', html2)
            assert m2 is not None
            asst2_id = m2.group(1)
            assert asst2_id != asst1_id

            # asst1 was cancelled in DB and its SSE endpoint returns clean superseded done event
            con_check = open_turns_db(ws["turns_db"])
            try:
                assert get_turn(con_check, asst1_id) is None
                assert get_turn(con_check, asst2_id) is not None
            finally:
                con_check.close()

            r_stream_old = client.get(f"/turns/{asst1_id}/stream/")
            assert r_stream_old.status_code == 200
            stream_body = b"".join(r_stream_old.streaming_content).decode("utf-8")
            assert 'data-turn-status="superseded"' in stream_body

    def test_post_message_without_typing_indicator_keeps_eager_thinking_card(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_room(tmp_path, typing_indicator_enabled=False, typing_dispatch_delay_seconds=2.5)
        con = open_turns_db(ws["turns_db"])
        try:
            sid = create_session(con, owner_username="sofia", title="No Delay")["session_id"]
        finally:
            con.close()

        User = get_user_model()
        sofia, _ = User.objects.get_or_create(username="sofia")
        sofia.set_password("pw")
        sofia.save()

        with override_settings(
            BASE_DIR=tmp_path,
            COMPANION_CONFIG_DIR=ws["cfg_dir"],
            COMPANION_DATA_DIR=ws["data_dir"],
        ):
            client = Client()
            client.force_login(sofia)
            r1 = client.post(f"/sessions/{sid}/messages/", {"message": "hello"})
            assert r1.status_code == 200
            html1 = r1.content.decode("utf-8")
            assert 'data-dispatch-waiting="1"' not in html1
            # read_no_reply_enabled=True still defers chat bubble until prose starts while portrait thinks eagerly
            assert 'data-awaiting-reply="1"' in html1
            assert 'id="portrait-stage" hx-swap-oob="innerHTML"' in html1

    def test_stream_turn_emits_thinking_portrait_after_dispatch_delay_elapses(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ws = _setup_room(tmp_path, typing_indicator_enabled=True, typing_dispatch_delay_seconds=0.15)
        con = open_turns_db(ws["turns_db"])
        try:
            sid = create_session(con, owner_username="sofia", title="Delay Stream")["session_id"]
        finally:
            con.close()

        User = get_user_model()
        sofia, _ = User.objects.get_or_create(username="sofia")
        sofia.set_password("pw")
        sofia.save()

        llm = _ScriptedTypingLLM(
            stream_rounds=[
                [
                    StreamChunk(
                        kind="text",
                        text="<shadow>waited cleanly</shadow>\nGot it.",
                    ),
                    StreamChunk(
                        kind="done",
                        prompt_tokens=10,
                        completion_tokens=5,
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com",
                    ),
                ]
            ]
        )
        monkeypatch.setattr("companion.views.get_llm_client", lambda: llm)

        with override_settings(
            BASE_DIR=tmp_path,
            COMPANION_CONFIG_DIR=ws["cfg_dir"],
            COMPANION_DATA_DIR=ws["data_dir"],
        ):
            client = Client()
            client.force_login(sofia)
            r1 = client.post(f"/sessions/{sid}/messages/", {"message": "ping"})
            assert r1.status_code == 200
            import re

            m1 = re.search(r'data-turn-id="([a-f0-9]+)"', r1.content.decode("utf-8"))
            assert m1 is not None
            asst_id = m1.group(1)

            t_start = time.monotonic()
            r_stream = client.get(f"/turns/{asst_id}/stream/")
            assert r_stream.status_code == 200
            sse_text = b"".join(r_stream.streaming_content).decode("utf-8")
            elapsed = time.monotonic() - t_start

            assert elapsed >= 0.12
            assert 'data-portrait-state="thinking"' in sse_text
            assert "Got it." in sse_text

    def test_stale_out_of_order_typing_ping_ignored_after_submit_seq_reset(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_room(tmp_path, typing_indicator_enabled=True, typing_dispatch_delay_seconds=2.5)
        con = open_turns_db(ws["turns_db"])
        try:
            sid = create_session(con, owner_username="sofia", title="Seq Reset")["session_id"]
        finally:
            con.close()

        User = get_user_model()
        sofia, _ = User.objects.get_or_create(username="sofia")
        sofia.set_password("pw")
        sofia.save()

        with override_settings(
            BASE_DIR=tmp_path,
            COMPANION_CONFIG_DIR=ws["cfg_dir"],
            COMPANION_DATA_DIR=ws["data_dir"],
        ):
            client = Client()
            client.force_login(sofia)

            # Submit advances seq floor to 10 and resets char_count to 0
            r_msg = client.post(
                f"/sessions/{sid}/messages/",
                {"message": "aaaa", "typing_seq": "10"},
            )
            assert r_msg.status_code == 200
            snap0 = read_typing_snapshot("default", sid, "sofia")
            assert snap0.char_count == 0

            # Late-arriving pre-submit ping (seq=9) MUST be ignored
            r_stale = client.post(
                f"/sessions/{sid}/typing/",
                data=json.dumps({"char_count": 77, "enabled": True, "seq": 9}),
                content_type="application/json",
            )
            assert r_stale.status_code == 204
            snap1 = read_typing_snapshot("default", sid, "sofia")
            assert snap1.char_count == 0

            # Fresh post-submit ping (seq=11) IS accepted
            r_fresh = client.post(
                f"/sessions/{sid}/typing/",
                data=json.dumps({"char_count": 12, "enabled": True, "seq": 11}),
                content_type="application/json",
            )
            assert r_fresh.status_code == 204
            snap2 = read_typing_snapshot("default", sid, "sofia")
            assert snap2.char_count == 12

    def test_active_typing_extends_dispatch_hold_silently_even_across_backspaces(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from companion.engine import typing_state as ts_mod

        monkeypatch.setattr(ts_mod, "ACTIVE_TYPING_IDLE_GRACE_SECONDS", 0.25)
        ws = _setup_room(
            tmp_path,
            typing_indicator_enabled=True,
            typing_dispatch_delay_seconds=0.25,
            typing_reassess_delay_seconds=2.0,
            typing_reassess_max_checks=2,
        )
        con = open_turns_db(ws["turns_db"])
        try:
            sid = create_session(con, owner_username="sofia", title="Active Hold")["session_id"]
        finally:
            con.close()

        User = get_user_model()
        sofia, _ = User.objects.get_or_create(username="sofia")
        sofia.set_password("pw")
        sofia.save()

        llm = _ScriptedTypingLLM(
            stream_rounds=[
                [
                    StreamChunk(
                        kind="text",
                        text="<shadow>held until pause</shadow>\nReady now.\n<emotion>neutral | paused after typing</emotion>",
                    ),
                    StreamChunk(
                        kind="done",
                        prompt_tokens=10,
                        completion_tokens=5,
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com",
                    ),
                ]
            ]
        )
        monkeypatch.setattr("companion.views.get_llm_client", lambda: llm)

        with override_settings(
            BASE_DIR=tmp_path,
            COMPANION_CONFIG_DIR=ws["cfg_dir"],
            COMPANION_DATA_DIR=ws["data_dir"],
        ):
            client = Client()
            client.force_login(sofia)
            r1 = client.post(f"/sessions/{sid}/messages/", {"message": "hold on"})
            assert r1.status_code == 200
            import re

            asst_id = re.search(r'data-turn-id="([a-f0-9]+)"', r1.content.decode("utf-8")).group(1)

            # Seed active typing right as SSE connects so Stage 2 never races POST turnaround,
            # then continue typing + a backspace (30 -> 18 -> 45) for ~0.32s before pausing.
            update_typing_signal("default", sid, "sofia", char_count=10, enabled=True)

            def _keep_typing() -> None:
                for cnt in (22, 30, 18, 45):
                    time.sleep(0.08)
                    update_typing_signal("default", sid, "sofia", char_count=cnt, enabled=True)

            t_typer = threading.Thread(target=_keep_typing, daemon=True)
            t_typer.start()

            t_start = time.monotonic()
            r_stream = client.get(f"/turns/{asst_id}/stream/")
            assert r_stream.status_code == 200
            sse_text = b"".join(r_stream.streaming_content).decode("utf-8")
            elapsed = time.monotonic() - t_start
            t_typer.join(timeout=1.0)

            # Must have held through all 4 pings (~0.32s) + idle grace (0.25s) > 0.50s
            assert elapsed >= 0.45
            assert len(llm.stream_calls) == 1
            b3 = str(llm.stream_calls[0]["messages"][-1]["content"])
            assert "45 chars in send box" in b3
            assert "now paused" in b3
            assert "Ready now." in sse_text

    def test_reassessment_treats_backspacing_with_fresh_updated_at_as_still_active(self) -> None:
        sid = "sess_backspace"
        update_typing_signal("morgana", sid, "sofia", char_count=20, enabled=True)
        resolved: list[tuple[Any, dict[str, Any]]] = []
        done_ev = threading.Event()

        def _editor() -> None:
            # Backspace from 20 -> 12 -> 8 while actively editing (fresh timestamps!)
            for cnt in (12, 8):
                time.sleep(0.05)
                update_typing_signal("morgana", sid, "sofia", char_count=cnt, enabled=True)

        threading.Thread(target=_editor, daemon=True).start()
        schedule_buffering_reassessment(
            entity_slug="morgana",
            session_id=sid,
            username="sofia",
            initial_char_count=20,
            initial_checked_at_utc="2026-12-04T23:05:00Z",
            reassess_delay_seconds=0.07,
            max_checks=2,
            resolve_fn=lambda snap, meta: (resolved.append((snap, meta)), done_ev.set()),
        )
        assert done_ev.wait(timeout=2.0)
        assert len(resolved) == 1
        snap, meta = resolved[0]
        assert meta["wake_reason"] == "max_checks_reached"
        assert meta["still_active"] is True
        assert "still_typing at max reassessment ceiling" in snap.to_prompt_line(reassessment=meta)

    def test_family_and_trusted_users_enabled_while_guests_remain_excluded(
        self, tmp_path: Path
    ) -> None:
        from django.contrib.auth.models import Group

        from companion.auth import (
            FAMILY_GROUP_NAME,
            TRUST_PERMANENT,
            TRUSTED_GROUP_NAME,
        )

        ws = _setup_room(tmp_path, typing_indicator_enabled=True, typing_dispatch_delay_seconds=2.5)
        User = get_user_model()
        fam_group, _ = Group.objects.get_or_create(name=FAMILY_GROUP_NAME)
        tr_group, _ = Group.objects.get_or_create(name=TRUSTED_GROUP_NAME)

        lucas, _ = User.objects.get_or_create(username="lucas")
        lucas.groups.add(fam_group)
        sasha, _ = User.objects.get_or_create(username="sasha")
        sasha.groups.add(tr_group)
        guest, _ = User.objects.get_or_create(username="plain_guest")

        con = open_turns_db(ws["turns_db"])
        try:
            sid_lucas = create_session(con, owner_username="lucas", title="Lucas")["session_id"]
            sid_sasha = create_session(con, owner_username="sasha", title="Sasha")["session_id"]
            sid_guest = create_session(con, owner_username="plain_guest", title="Guest")["session_id"]
        finally:
            con.close()

        sasha_turn_id = ""
        with override_settings(
            BASE_DIR=tmp_path,
            COMPANION_CONFIG_DIR=ws["cfg_dir"],
            COMPANION_DATA_DIR=ws["data_dir"],
        ):
            import re

            for user, sid in ((lucas, sid_lucas), (sasha, sid_sasha)):
                c = Client()
                c.force_login(user)
                r_page = c.get(f"/sessions/{sid}/")
                assert r_page.status_code == 200
                assert 'id="typing-signal-toggle"' in r_page.content.decode("utf-8")

                r_ping = c.post(
                    f"/sessions/{sid}/typing/",
                    data=json.dumps({"char_count": 33, "enabled": True, "seq": 1}),
                    content_type="application/json",
                )
                assert r_ping.status_code == 204
                snap = read_typing_snapshot("default", sid, user.username)
                assert snap.char_count == 33

                r_msg = c.post(f"/sessions/{sid}/messages/", {"message": "first", "typing_seq": "2"})
                assert r_msg.status_code == 200
                html_msg = r_msg.content.decode("utf-8")
                assert 'data-dispatch-waiting="1"' in html_msg
                assert 'data-awaiting-reply="1"' in html_msg
                if user.username == "sasha":
                    sasha_turn_id = re.search(r'data-turn-id="([a-f0-9]+)"', html_msg).group(1)

            # Guest stays completely excluded
            cg = Client()
            cg.force_login(guest)
            r_gpage = cg.get(f"/sessions/{sid_guest}/")
            assert r_gpage.status_code == 200
            assert 'id="typing-signal-toggle"' not in r_gpage.content.decode("utf-8")
            r_gping = cg.post(
                f"/sessions/{sid_guest}/typing/",
                data=json.dumps({"char_count": 15, "enabled": True}),
                content_type="application/json",
            )
            assert r_gping.status_code == 403
            r_gmsg = cg.post(f"/sessions/{sid_guest}/messages/", {"message": "hi"})
            assert r_gmsg.status_code == 200
            assert 'data-dispatch-waiting="1"' not in r_gmsg.content.decode("utf-8")

        # Confirm trusted speaker's turn_loop injects composer_typing into <turn_context>
        t0 = dt.datetime(2026, 12, 4, 23, 5, 0, tzinfo=dt.timezone.utc)
        update_typing_signal("default", sid_sasha, "sasha", char_count=19, enabled=True, now_epoch=t0.timestamp())
        snap_s = read_typing_snapshot("default", sid_sasha, "sasha", now_utc=t0)
        llm = _ScriptedTypingLLM(
            [
                [
                    StreamChunk(kind="text", text="<shadow>Sasha is typing</shadow>\nHey Sasha!\n<emotion>warm | greeting</emotion>"),
                    StreamChunk(
                        kind="done",
                        prompt_tokens=60,
                        completion_tokens=15,
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com",
                    ),
                ]
            ]
        )
        list(
            run_turn(
                session_id=sid_sasha,
                turn_id=sasha_turn_id,
                tier_id="cheap",
                client=llm,
                models_cfg=load_models_config(ws["cfg_dir"] / "models.json"),
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                stats_dir=ws["data_dir"] / "stats",
                logs_dir=ws["data_dir"] / "logs",
                companion_cfg_path=ws["cfg_dir"] / "companion.json",
                speaker=SpeakerIdentity(
                    username="sasha",
                    display_name="Sasha",
                    is_primary=False,
                    is_trusted=True,
                    trust_tier=TRUST_PERMANENT,
                ),
                typing_snapshot=snap_s,
            )
        )
        b3 = str(llm.stream_calls[0]["messages"][-1]["content"])
        assert "composer_typing: 19 chars in send box" in b3

    def test_burst_countdown_diminishing_additions_and_ceiling_then_fresh_reset(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from companion.engine.typing_state import (
            advance_burst_countdown,
            clear_burst_countdown,
            get_burst_countdown,
        )

        # Unit verification of diminishing returns (+5.0, +2.5, +1.25...) and hard ceiling (18.0s)
        sid = "sess_burst_math"
        r1 = advance_burst_countdown(
            "morgana",
            sid,
            base_delay_seconds=10.0,
            max_burst_seconds=18.0,
            is_continuation=False,
            now_monotonic=100.0,
        )
        assert r1["count"] == 1
        assert r1["deadline_m"] == 110.0
        assert r1["ceiling_m"] == 118.0

        # Message 2 arrives at t=109.0 (1s left) -> adds 5.0s -> deadline 115.0 (6s left)
        r2 = advance_burst_countdown(
            "morgana",
            sid,
            base_delay_seconds=10.0,
            max_burst_seconds=18.0,
            is_continuation=True,
            now_monotonic=109.0,
        )
        assert r2["count"] == 2
        assert r2["deadline_m"] == 115.0

        # Message 3 arrives at t=114.0 (1s left) -> adds 2.5s -> deadline 117.5 (3.5s left)
        r3 = advance_burst_countdown(
            "morgana",
            sid,
            base_delay_seconds=10.0,
            max_burst_seconds=18.0,
            is_continuation=True,
            now_monotonic=114.0,
        )
        assert r3["count"] == 3
        assert r3["deadline_m"] == 117.5

        # Message 4 arrives at t=117.0 (0.5s left) -> +1.25s would be 118.75, clamped at ceiling 118.0
        r4 = advance_burst_countdown(
            "morgana",
            sid,
            base_delay_seconds=10.0,
            max_burst_seconds=18.0,
            is_continuation=True,
            now_monotonic=117.0,
        )
        assert r4["count"] == 4
        assert r4["deadline_m"] == 118.0

        # Clearing once read starts makes next message start a fresh 10.0s countdown
        clear_burst_countdown("morgana", sid)
        assert get_burst_countdown("morgana", sid) is None
        r_fresh = advance_burst_countdown(
            "morgana",
            sid,
            base_delay_seconds=10.0,
            max_burst_seconds=18.0,
            is_continuation=False,
            now_monotonic=150.0,
        )
        assert r_fresh["count"] == 1
        assert r_fresh["deadline_m"] == 160.0

        # Integration check: stream_turn_view wakes cleanly within bounded burst countdown
        ws = _setup_room(
            tmp_path,
            typing_indicator_enabled=True,
            typing_dispatch_delay_seconds=0.20,
            typing_reassess_delay_seconds=2.0,
            typing_reassess_max_checks=1,
        )
        con = open_turns_db(ws["turns_db"])
        try:
            sid_int = create_session(con, owner_username="sofia", title="Burst Cap")["session_id"]
        finally:
            con.close()

        User = get_user_model()
        sofia, _ = User.objects.get_or_create(username="sofia")
        sofia.set_password("pw")
        sofia.save()

        llm = _ScriptedTypingLLM(
            stream_rounds=[
                [
                    StreamChunk(
                        kind="text",
                        text="<shadow>burst finished</shadow>\nGot all four.\n<emotion>neutral | ready</emotion>",
                    ),
                    StreamChunk(
                        kind="done",
                        prompt_tokens=15,
                        completion_tokens=6,
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com",
                    ),
                ]
            ]
        )
        monkeypatch.setattr("companion.views.get_llm_client", lambda: llm)

        with override_settings(
            BASE_DIR=tmp_path,
            COMPANION_CONFIG_DIR=ws["cfg_dir"],
            COMPANION_DATA_DIR=ws["data_dir"],
        ):
            client = Client()
            client.force_login(sofia)
            import re

            last_tid = ""
            for i in range(4):
                r_p = client.post(f"/sessions/{sid_int}/messages/", {"message": f"msg {i+1}"})
                assert r_p.status_code == 200
                last_tid = re.search(r'data-turn-id="([a-f0-9]+)"', r_p.content.decode("utf-8")).group(1)
                time.sleep(0.04)

            rec = get_burst_countdown("default", sid_int)
            assert rec is not None
            assert rec["count"] == 4

            t_stream_start = time.monotonic()
            r_stream = client.get(f"/turns/{last_tid}/stream/")
            assert r_stream.status_code == 200
            sse_text = b"".join(r_stream.streaming_content).decode("utf-8")
            stream_elapsed = time.monotonic() - t_stream_start
            assert stream_elapsed < 1.5
            assert "Got all four." in sse_text
            assert get_burst_countdown("default", sid_int) is None
