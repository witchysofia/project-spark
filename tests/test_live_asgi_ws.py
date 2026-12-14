"""Unit tests for pure ASGI WebSocket routing, Origin checks, primary-only auth, and pulse autostart."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from companion.engine.pulse import should_autostart_pulse
from companion.guards.db import create_session, open_turns_db
from companion.live.asgi_ws import (
    handle_live_websocket,
    is_origin_allowed,
    parse_live_ws_path,
)


def test_parse_live_ws_path():
    assert parse_live_ws_path("/ws/sessions/sess_123/live/") == (None, "sess_123")
    assert parse_live_ws_path("/e/morgana/ws/sessions/sess_abc/live/") == (
        "morgana",
        "sess_abc",
    )
    assert parse_live_ws_path("/sessions/sess_123/") is None
    assert parse_live_ws_path("/e/bad/path/live/") is None


def test_origin_check():
    ok_scope = {
        "headers": [
            (b"host", b"127.0.0.1:8000"),
            (b"origin", b"http://127.0.0.1:8000"),
        ]
    }
    assert is_origin_allowed(ok_scope) is True

    bad_scope = {
        "headers": [
            (b"host", b"127.0.0.1:8000"),
            (b"origin", b"https://evil.example.com"),
        ]
    }
    assert is_origin_allowed(bad_scope) is False


def test_pulse_autostart_recognizes_explicit_asgi_env_flag():
    assert should_autostart_pulse(argv=["uvicorn", "project_v.asgi:application"], env={}) is False
    assert (
        should_autostart_pulse(
            argv=["uvicorn", "project_v.asgi:application"],
            env={"COMPANION_AUTOSTART_PULSE": "1"},
        )
        is True
    )
    assert (
        should_autostart_pulse(
            argv=["uvicorn", "project_v.asgi:application"],
            env={"COMPANION_AUTOSTART_PULSE": "1", "COMPANION_DISABLE_PULSE_THREAD": "1"},
        )
        is False
    )


def test_handle_live_websocket_enforces_primary_only_and_session_ownership(
    tmp_path: Path, monkeypatch
):
    from django.test import override_settings

    primary = SimpleNamespace(
        username="host",
        first_name="Sofia",
        is_authenticated=True,
        is_superuser=True,
        is_staff=True,
        is_active=True,
    )
    guest = SimpleNamespace(
        username="guest_user",
        first_name="Guest",
        is_authenticated=True,
        is_superuser=False,
        is_staff=False,
        is_active=True,
    )

    cfg_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    cfg_dir.mkdir(parents=True)
    (data_dir / "db").mkdir(parents=True)
    (cfg_dir / "companion.json").write_text(
        json.dumps(
            {
                "name": "Morgana",
                "portrait_scale": 1,
                "shelf_token_cap": 6000,
                "primary_username": "host",
                "primary_display_name": "Sofia",
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "models.json").write_text(
        json.dumps(
            {
                "default_chat_tier": "cheap",
                "background_jobs": {"emotion_classifier": "cheap"},
                "tiers": {
                    "cheap": {
                        "chip_id": "cheap",
                        "provider": "openai_compatible",
                        "model": "deepseek-flash",
                        "endpoint": "https://api.deepseek.com/chat/completions",
                    },
                    "live": {
                        "chip_id": "live",
                        "provider": "gemini_live",
                        "model": "gemini-4-live",
                        "endpoint": "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
                        "supports_live_audio": True,
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr("companion.live.asgi_ws.is_multi_entity_mode", lambda: False)

    turns_db = data_dir / "db" / "turns.sqlite"
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Voice Test", owner_username="host")
        session_id = sess["session_id"]
    finally:
        con.close()

    async def _run_ws(user_obj, path: str, origin: bytes = b"http://127.0.0.1:8000"):
        sent: list[dict] = []
        called_runner: list[dict] = []

        async def receive():
            return {"type": "websocket.disconnect", "code": 1000}

        async def send(msg):
            sent.append(msg)

        async def fake_runner(**kwargs):
            called_runner.append(kwargs)

        scope = {
            "type": "websocket",
            "path": path,
            "headers": [(b"host", b"127.0.0.1:8000"), (b"origin", origin)],
            "user": user_obj,
        }
        await handle_live_websocket(scope, receive, send, session_runner=fake_runner)
        return sent, called_runner

    with override_settings(COMPANION_CONFIG_DIR=cfg_dir, COMPANION_DATA_DIR=data_dir):
        # 1. Guest rejected with 4403
        sent_guest, ran_guest = asyncio.run(_run_ws(guest, f"/ws/sessions/{session_id}/live/"))
        assert sent_guest[0]["type"] == "websocket.close"
        assert sent_guest[0]["code"] == 4403
        assert ran_guest == []

        # 2. Bad origin rejected with 4403
        sent_bad, ran_bad = asyncio.run(
            _run_ws(primary, f"/ws/sessions/{session_id}/live/", origin=b"https://evil.test")
        )
        assert sent_bad[0]["type"] == "websocket.close"
        assert sent_bad[0]["code"] == 4403
        assert ran_bad == []

        # 3. Unknown session rejected with 4404
        sent_missing, ran_missing = asyncio.run(_run_ws(primary, "/ws/sessions/no_such_sess/live/"))
        assert sent_missing[0]["type"] == "websocket.close"
        assert sent_missing[0]["code"] == 4404
        assert ran_missing == []

        # 4. Primary user + owned session accepted & runner invoked
        sent_ok, ran_ok = asyncio.run(_run_ws(primary, f"/ws/sessions/{session_id}/live/"))
        assert sent_ok[0]["type"] == "websocket.accept"
        assert len(ran_ok) == 1
        assert ran_ok[0]["session_id"] == session_id
        assert ran_ok[0]["live_tier"].model == "gemini-4-live"
