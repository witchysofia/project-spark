"""Mock-WebSocket end-to-end tests for Gemini Live voice call relay & Morgana's invariants."""

from __future__ import annotations

import asyncio
import base64
import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from companion.auth import SpeakerIdentity
from companion.config import load_companion_config, load_models_config
from companion.guards.db import create_session, list_session_turns, open_turns_db
from companion.live.session import LiveVoiceSession, parse_gemini_live_usage
from companion.memory.associative import compute_turn_salience
from companion.memory.cache_telemetry import load_cache_telemetry_events
from companion.memory.router import read_session_turns_for_tool
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.library import materialize_starter_library
from companion.memory.usage_rates import append_model_rate_entry


class FakeUpstreamWS:
    """In-memory async WebSocket context manager simulating Gemini Live server messages."""

    def __init__(self, script: list[dict[str, Any]]) -> None:
        self.script = list(script)
        self.sent_payloads: list[dict[str, Any]] = []
        self._queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def __aenter__(self) -> "FakeUpstreamWS":
        for item in self.script:
            await self._queue.put(json.dumps(item))
        return self

    async def __aexit__(self, exc_type, exc, tb) -> None:
        return None

    async def send(self, raw: str) -> None:
        parsed = json.loads(raw)
        self.sent_payloads.append(parsed)
        # When typed-in-call prompt arrives, emit toolCall (load_block + set_turn_emotion)
        if "clientContent" in parsed and parsed["clientContent"].get("turnComplete") is True:
            await self._queue.put(
                json.dumps(
                    {
                        "toolCall": {
                            "functionCalls": [
                                {"id": "tc_1", "name": "load_block", "args": {"block_id": "project"}},
                                {"id": "tc_2", "name": "set_turn_emotion", "args": {"emotion": "intrigued"}},
                            ]
                        }
                    }
                )
            )
        # If toolResponse arrives, emit the model's spoken reply + turnComplete
        elif "toolResponse" in parsed:
            await self._queue.put(
                json.dumps(
                    {
                        "usageMetadata": {
                            "promptTokenCount": 5000,
                            "responseTokenCount": 600,
                            "cachedContentTokenCount": 1000,
                            "promptTokensDetails": [
                                {"modality": "TEXT", "tokenCount": 3000},
                                {"modality": "AUDIO", "tokenCount": 1000},
                            ],
                            "responseTokensDetails": [
                                {"modality": "TEXT", "tokenCount": 100},
                                {"modality": "AUDIO", "tokenCount": 500},
                            ],
                        },
                        "serverContent": {
                            "outputTranscription": {"text": "Checked the block and found the entry."},
                            "modelTurn": {
                                "parts": [
                                    {
                                        "inlineData": {
                                            "mimeType": "audio/pcm;rate=24000",
                                            "data": base64.b64encode(b"\x01\x02" * 40).decode("ascii"),
                                        }
                                    }
                                ]
                            },
                            "turnComplete": True,
                        },
                    }
                )
            )

    def __aiter__(self):
        return self

    async def __anext__(self) -> str:
        item = await self._queue.get()
        if item is None:
            raise StopAsyncIteration
        return item

    def push(self, payload: dict[str, Any] | None) -> None:
        self._queue.put_nowait(None if payload is None else json.dumps(payload))


def _setup_live_env(tmp_path: Path):
    cfg_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    cfg_dir.mkdir(parents=True)
    (data_dir / "db").mkdir(parents=True)
    materialize_starter_shelf(data_dir / "shelf")
    materialize_starter_library(data_dir / "library")

    comp_path = cfg_dir / "companion.json"
    comp_path.write_text(
        json.dumps(
            {
                "name": "Morgana",
                "portrait_scale": 1,
                "shelf_token_cap": 6000,
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
                "associative_recall_mode": "off",
                "live_voice_name": "Kore",
                "live_voice_note": "",
                "live_voice_review_by_utc": "",
                "live_ambient_recall_enabled": False,
            }
        ),
        encoding="utf-8",
    )
    models_path = cfg_dir / "models.json"
    models_path.write_text(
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
                        "thinking_level": "MINIMAL",
                        "default_voice": "Puck",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    rates_path = cfg_dir / "model_rates.json"
    now = dt.datetime(2026, 12, 14, 2, 0, 0, tzinfo=dt.timezone.utc)
    append_model_rate_entry(
        provider="gemini_live",
        model="gemini-4-live",
        effective_from="2026-12-01T00:00:00Z",
        input_uncached_per_mtok=0.75,
        input_cached_per_mtok=0.10,
        output_per_mtok=4.50,
        audio_input_per_mtok=3.00,
        audio_output_per_mtok=12.00,
        note="test rate",
        recorded_by="sofia",
        rates_path=rates_path,
        changelog_paths=[data_dir / "changelog.json"],
        now_utc=now,
    )

    con = open_turns_db(data_dir / "db" / "turns.sqlite")
    try:
        sess = create_session(con, title="Live Call", owner_username="sofia")
        session_id = sess["session_id"]
    finally:
        con.close()

    speaker = SpeakerIdentity(
        username="sofia",
        display_name="Sofia",
        is_primary=True,
        is_authenticated=True,
        trust_tier="primary_human",
    )
    return (
        cfg_dir,
        data_dir,
        rates_path,
        session_id,
        speaker,
        load_models_config(models_path),
        load_companion_config(comp_path),
        now,
    )


def test_parse_gemini_live_usage_splits_modalities():
    parsed = parse_gemini_live_usage(
        {
            "promptTokenCount": 9000,
            "responseTokenCount": 1200,
            "thoughtsTokenCount": 50,
            "cachedContentTokenCount": 2000,
            "promptTokensDetails": [
                {"modality": "TEXT", "tokenCount": 5000},
                {"modality": "AUDIO", "tokenCount": 2000},
            ],
            "responseTokensDetails": [
                {"modality": "TEXT", "tokenCount": 200},
                {"modality": "AUDIO", "tokenCount": 1000},
            ],
        }
    )
    assert parsed["text_input_tokens"] == 5000
    assert parsed["audio_input_tokens"] == 2000
    assert parsed["text_output_tokens"] == 200
    assert parsed["audio_output_tokens"] == 1000
    assert parsed["thinking_tokens"] == 50


def test_salience_includes_live_self_report_and_excludes_live_inferred():
    s_self = compute_turn_salience(emotion="intrigued", emotion_source="live_self_report")
    s_inf = compute_turn_salience(emotion="intrigued", emotion_source="live_inferred")
    assert s_self == pytest.approx(0.60)
    assert s_inf == pytest.approx(0.50)


def test_live_session_tool_excerpt_barge_in_provenance_telemetry_and_lazy_voice_review(
    tmp_path: Path,
):
    cfg_dir, data_dir, rates_path, session_id, speaker, models_cfg, comp_cfg, now = (
        _setup_live_env(tmp_path)
    )

    upstream = FakeUpstreamWS([{"setupComplete": {}}])

    browser_in: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    browser_out: list[dict[str, Any]] = []

    async def receive():
        return await browser_in.get()

    async def send(msg: dict[str, Any]):
        browser_out.append(msg)
        if msg.get("text"):
            parsed = json.loads(msg["text"])
            # Once listening, send a typed-in-call prompt
            if parsed.get("type") == "status" and parsed.get("state") == "listening":
                if not any(
                    json.loads(m["text"]).get("type") == "turn_finalized"
                    for m in browser_out
                    if m.get("text")
                ):
                    await browser_in.put(
                        {
                            "type": "websocket.receive",
                            "text": json.dumps(
                                {"type": "text_input", "text": "Check project block ID 42"}
                            ),
                        }
                    )
            # After Turn 1 finalizes, simulate browser binary PCM audio + Turn 2 barge-in + toolCallCancellation -> hang_up
            elif parsed.get("type") == "turn_finalized" and not parsed.get("interrupted"):
                await browser_in.put(
                    {"type": "websocket.receive", "bytes": b"\x10\x00\x20\x00"}
                )
                upstream.push(
                    {
                        "serverContent": {
                            "inputTranscription": {"text": "What else is in threads?"},
                            "outputTranscription": {"text": "I was about to say—"},
                        }
                    }
                )
                upstream.push({"toolCallCancellation": {"ids": ["tc_cancelled_99"]}})
                upstream.push({"serverContent": {"interrupted": True}})
            elif parsed.get("type") == "turn_finalized" and parsed.get("interrupted"):
                await browser_in.put(
                    {"type": "websocket.receive", "text": json.dumps({"type": "hang_up"})}
                )
                upstream.push(None)

    session = LiveVoiceSession(
        receive=receive,
        send=send,
        session_id=session_id,
        speaker=speaker,
        models_cfg=models_cfg,
        companion_cfg=comp_cfg,
        live_tier=models_cfg.get_live_tier(),
        data_dir=data_dir,
        config_dir=cfg_dir,
        upstream_connect=lambda url, hdrs: upstream,
        emotion_classifier_fn=lambda txt, allowed: "guarded" if "guarded" in allowed else "neutral",
        now_fn=lambda: now,
        rates_path=rates_path,
    )

    asyncio.run(session.run())

    # 1. Setup payload pinned Tier 1 shelf in systemInstruction and set per-entity voice Kore
    setup_msg = upstream.sent_payloads[0]["setup"]
    assert setup_msg["model"] == "models/gemini-4-live"
    assert setup_msg["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Kore"
    assert "[LIVE VOICE CALL PROTOCOL]" in setup_msg["systemInstruction"]["parts"][0]["text"]
    assert "contextWindowCompression" in setup_msg
    assert "inputAudioTranscription" in setup_msg
    assert "outputAudioTranscription" in setup_msg

    # 1b. Binary mic PCM forwarded using active `realtimeInput.audio` (NOT deprecated mediaChunks)
    audio_msgs = [
        p["realtimeInput"]["audio"]
        for p in upstream.sent_payloads
        if isinstance(p.get("realtimeInput"), dict) and "audio" in p["realtimeInput"]
    ]
    assert len(audio_msgs) >= 1
    assert audio_msgs[0]["mimeType"] == "audio/pcm;rate=16000"
    assert base64.b64decode(audio_msgs[0]["data"]) == b"\x10\x00\x20\x00"

    # 2. Browser received binary PCM audio + audio_clear on barge-in + usage_update
    assert any(m.get("bytes") for m in browser_out)
    out_jsons = [json.loads(m["text"]) for m in browser_out if m.get("text")]
    assert any(j.get("type") == "audio_clear" for j in out_jsons)
    usage_msgs = [j for j in out_jsons if j.get("type") == "usage_update"]
    assert usage_msgs and usage_msgs[0]["estimated_usd"] > 0

    # 3. Turns persisted losslessly with provenance & tool result excerpts & cancelled tool calls
    read_back = read_session_turns_for_tool(
        session_id, turns_db_path=data_dir / "db" / "turns.sqlite"
    )
    assert read_back["found"] is True
    turns = read_back["turns"]
    assert len(turns) == 4  # 2 user + 2 assistant

    # Turn 1 user: typed_in_call provenance
    assert turns[0]["input_modality"] == "typed_in_call"
    # Turn 1 assistant: live_self_report + completed tool calls with result_excerpt
    assert turns[1]["emotion"] == "intrigued"
    assert turns[1]["emotion_source"] == "live_self_report"
    tc_list = turns[1]["tool_calls"]
    load_tc = [t for t in tc_list if t["name"] == "load_block"][0]
    assert load_tc["status"] == "completed"
    assert load_tc["result_excerpt"]

    # Turn 2 user: voice_transcription provenance
    assert turns[2]["input_modality"] == "voice_transcription"
    # Turn 2 assistant: interrupted + classifier live_inferred + cancelled tool call logged
    assert turns[3]["interrupted"] is True
    assert turns[3]["emotion_source"] == "live_inferred"
    assert any(t["status"] == "cancelled" and t["call_id"] == "tc_cancelled_99" for t in turns[3]["tool_calls"])

    # 4. Telemetry recorded modality split
    telem = load_cache_telemetry_events(stats_dir=data_dir / "stats")
    assert len(telem) == 2
    assert telem[0]["operation"] == "live_voice_turn"
    assert telem[0]["audio_input_tokens"] == 1000
    assert telem[0]["audio_output_tokens"] == 500

    # 5. Lazy 14-day voice review date stamped onto companion.json after first completed call
    reloaded = load_companion_config(cfg_dir / "companion.json")
    assert reloaded.live_voice_review_by_utc == "2026-12-28T02:00:00Z"
    assert "on loan" in reloaded.live_voice_note.lower()

    # 6. Abrupt hang-up without call_close recorded honestly as host_ended_without_close
    ended_msg = [j for j in out_jsons if j.get("type") == "call_ended"][0]
    assert ended_msg["call_close_status"] == "host_ended_without_close"


def test_live_session_releases_lock_even_when_cancelled_abruptly(tmp_path: Path):
    import sqlite3

    cfg_dir, data_dir, rates_path, session_id, speaker, models_cfg, comp_cfg, now = (
        _setup_live_env(tmp_path)
    )
    upstream = FakeUpstreamWS([{"setupComplete": {}}])
    started_listening = asyncio.Event()

    async def receive():
        await asyncio.sleep(60)
        return {"type": "websocket.disconnect", "code": 1000}

    async def send(msg: dict[str, Any]):
        if msg.get("text"):
            parsed = json.loads(msg["text"])
            if parsed.get("type") == "status" and parsed.get("state") == "listening":
                started_listening.set()

    session = LiveVoiceSession(
        receive=receive,
        send=send,
        session_id=session_id,
        speaker=speaker,
        models_cfg=models_cfg,
        companion_cfg=comp_cfg,
        live_tier=models_cfg.get_live_tier(),
        data_dir=data_dir,
        config_dir=cfg_dir,
        upstream_connect=lambda url, hdrs: upstream,
        now_fn=lambda: now,
        rates_path=rates_path,
    )

    async def _run_and_cancel():
        task = asyncio.create_task(session.run())
        await asyncio.wait_for(started_listening.wait(), timeout=5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(_run_and_cancel())

    con = sqlite3.connect(data_dir / "db" / "locks.sqlite")
    try:
        rows = con.execute("SELECT key FROM active_locks").fetchall()
    finally:
        con.close()
    assert rows == []
