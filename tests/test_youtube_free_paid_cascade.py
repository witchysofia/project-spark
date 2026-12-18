"""Tests for Free -> Paid Gemini API key cascade in `watch_youtube` and $0.00 Free Tier telemetry."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from companion.config import ModelTierConfig, ModelsConfig
from companion.memory.cache_telemetry import load_cache_telemetry_events
from companion.memory.usage_rates import (
    append_model_rate_entry,
    compute_event_cost,
    load_model_rates,
    resolve_effective_rate,
)
from companion.tools.youtube import (
    is_gemini_quota_exhausted_error,
    resolve_youtube_gemini_api_keys,
    watch_youtube,
)


def _models_cfg() -> ModelsConfig:
    return ModelsConfig(
        default_chat_tier="cheap",
        background_jobs={"emotion_classifier": "cheap"},
        tiers={
            "cheap": ModelTierConfig(
                chip_id="cheap",
                provider="openai_compatible",
                model="deepseek-flash",
                endpoint="https://api.deepseek.com/chat/completions",
                api_key_env="DEEPSEEK_API_KEY",
            ),
            "premium": ModelTierConfig(
                chip_id="premium",
                provider="gemini",
                model="gemini-3.8-flash",
                endpoint="https://generativelanguage.googleapis.com/v1beta/models",
                api_key_env="GEMINI_API_KEY",
                supports_vision=True,
                supports_video=True,
            ),
        },
    )


def _ok_gemini_json() -> dict[str, Any]:
    return {
        "candidates": [
            {"content": {"parts": [{"text": "The presenter demonstrates a clean demo at 00:12."}]}}
        ],
        "usageMetadata": {
            "promptTokenCount": 5000,
            "candidatesTokenCount": 200,
            "thoughtsTokenCount": 100,
        },
    }


def test_quota_error_classifier_strictly_matches_429_and_resource_exhausted():
    assert is_gemini_quota_exhausted_error(status_code=429, body="") is True
    assert is_gemini_quota_exhausted_error(
        status_code=400, body='{"error": {"status": "RESOURCE_EXHAUSTED"}}'
    ) is True
    assert is_gemini_quota_exhausted_error(status_code=400, body="INVALID_ARGUMENT") is False
    assert is_gemini_quota_exhausted_error(status_code=403, body="Video is private") is False
    assert is_gemini_quota_exhausted_error(status_code=404, body="Not found") is False
    assert is_gemini_quota_exhausted_error(status_code=500, body="Internal error") is False


def test_watch_youtube_uses_free_tier_first_and_prices_as_zero_usd(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY_FREE", "free_key_abc")
    monkeypatch.setenv("GEMINI_API_KEY_PAID", "paid_key_xyz")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    seen_keys: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_keys.append(request.headers.get("x-goog-api-key", ""))
        return httpx.Response(200, json=_ok_gemini_json())

    now = dt.datetime(2026, 12, 14, 17, 0, 0, tzinfo=dt.timezone.utc)
    stats_dir = tmp_path / "stats"
    rates_path = tmp_path / "model_rates.json"
    append_model_rate_entry(
        provider="gemini",
        model="gemini-3.8-flash",
        effective_from="2026-12-01T00:00:00Z",
        input_uncached_per_mtok=0.50,
        input_cached_per_mtok=0.05,
        output_per_mtok=3.00,
        note="paid gemini rate",
        recorded_by="sofia",
        rates_path=rates_path,
        changelog_paths=[tmp_path / "changelog.json"],
        now_utc=now,
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = watch_youtube(
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            question="What happens in this clip?",
            models_cfg=_models_cfg(),
            http_client=client,
            stats_dir=stats_dir,
            logs_dir=tmp_path / "logs",
            switches_dir=tmp_path / "switches",
            cache_dir=tmp_path / "cache",
            now_utc=now,
        )

    assert res["ok"] is True
    assert res["billing_tier"] == "free"
    assert res["free_tier_fallback"] is False
    assert seen_keys == ["free_key_abc"]

    telem = load_cache_telemetry_events(stats_dir=stats_dir)
    assert len(telem) == 1
    assert telem[0]["billing_tier"] == "free"
    rate = resolve_effective_rate(
        load_model_rates(rates_path), provider="gemini", model="gemini-3.8-flash", at_utc=now
    )
    cost = compute_event_cost(telem[0], rate)
    assert cost["priced"] is True
    assert cost["total_cost"] == 0.0
    assert cost["billing_tier"] == "free"


def test_watch_youtube_falls_back_to_paid_on_429_and_logs_paid_cost(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY_FREE", "free_key_abc")
    monkeypatch.setenv("GEMINI_API_KEY_PAID", "paid_key_xyz")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    seen_keys: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        k = request.headers.get("x-goog-api-key", "")
        seen_keys.append(k)
        if k == "free_key_abc":
            return httpx.Response(
                429,
                json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}},
            )
        return httpx.Response(200, json=_ok_gemini_json())

    now = dt.datetime(2026, 12, 14, 17, 0, 0, tzinfo=dt.timezone.utc)
    stats_dir = tmp_path / "stats"
    logs_dir = tmp_path / "logs"
    rates_path = tmp_path / "model_rates.json"
    append_model_rate_entry(
        provider="gemini",
        model="gemini-3.8-flash",
        effective_from="2026-12-01T00:00:00Z",
        input_uncached_per_mtok=0.50,
        input_cached_per_mtok=0.05,
        output_per_mtok=3.00,
        note="paid gemini rate",
        recorded_by="sofia",
        rates_path=rates_path,
        changelog_paths=[tmp_path / "changelog.json"],
        now_utc=now,
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = watch_youtube(
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            question="Summarize this clip",
            models_cfg=_models_cfg(),
            http_client=client,
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            switches_dir=tmp_path / "switches",
            cache_dir=tmp_path / "cache",
            now_utc=now,
        )

    assert res["ok"] is True
    assert res["billing_tier"] == "paid"
    assert res["free_tier_fallback"] is True
    assert seen_keys == ["free_key_abc", "paid_key_xyz"]

    telem = load_cache_telemetry_events(stats_dir=stats_dir)
    assert len(telem) == 1
    assert telem[0]["billing_tier"] == "paid"
    rate = resolve_effective_rate(
        load_model_rates(rates_path), provider="gemini", model="gemini-3.8-flash", at_utc=now
    )
    cost = compute_event_cost(telem[0], rate)
    assert cost["priced"] is True
    assert cost["total_cost"] > 0.0

    # Verify fallback log recorded without leaking secrets
    log_text = (logs_dir / "companion.jsonl").read_text(encoding="utf-8")
    assert "Free Tier quota reached" in log_text
    assert "free_key_abc" not in log_text
    assert "paid_key_xyz" not in log_text


def test_watch_youtube_does_not_retry_paid_on_non_quota_error(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY_FREE", "free_key_abc")
    monkeypatch.setenv("GEMINI_API_KEY_PAID", "paid_key_xyz")

    seen_keys: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_keys.append(request.headers.get("x-goog-api-key", ""))
        return httpx.Response(403, json={"error": {"code": 403, "message": "Video is private"}})

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = watch_youtube(
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            question="Summarize",
            models_cfg=_models_cfg(),
            http_client=client,
            stats_dir=tmp_path / "stats",
            logs_dir=tmp_path / "logs",
            switches_dir=tmp_path / "switches",
        )

    assert res["ok"] is False
    assert res["http_status"] == 403
    assert res["billing_tier"] == "free"
    assert res["free_tier_fallback"] is False
    # Paid key must NEVER be touched on non-quota error!
    assert seen_keys == ["free_key_abc"]


def test_watch_youtube_skips_directly_to_paid_when_free_key_unset(tmp_path: Path, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY_FREE", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY_PAID", "paid_key_xyz")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    cascade = resolve_youtube_gemini_api_keys()
    assert cascade == [("paid", "GEMINI_API_KEY_PAID", "paid_key_xyz")]

    seen_keys: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_keys.append(request.headers.get("x-goog-api-key", ""))
        return httpx.Response(200, json=_ok_gemini_json())

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        res = watch_youtube(
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            question="Summarize",
            models_cfg=_models_cfg(),
            http_client=client,
            stats_dir=tmp_path / "stats",
            logs_dir=tmp_path / "logs",
            switches_dir=tmp_path / "switches",
        )

    assert res["ok"] is True
    assert res["billing_tier"] == "paid"
    assert res["free_tier_fallback"] is False
    assert seen_keys == ["paid_key_xyz"]


def test_direct_turn_loop_watch_youtube_cascades_free_to_paid_on_429(tmp_path: Path, monkeypatch):
    from companion.auth import SpeakerIdentity
    from companion.engine.turn_loop import run_turn
    from companion.guards.db import create_session, create_turn, open_turns_db
    from companion.llm.client import LLMError, StreamChunk, ToolCall
    from companion.memory.library import materialize_starter_library
    from companion.memory.shelf import materialize_starter_shelf

    monkeypatch.setenv("GEMINI_API_KEY_FREE", "free_key_direct")
    monkeypatch.setenv("GEMINI_API_KEY_PAID", "paid_key_direct")

    shelf_dir = tmp_path / "shelf"
    lib_dir = tmp_path / "library"
    stats_dir = tmp_path / "stats"
    logs_dir = tmp_path / "logs"
    materialize_starter_shelf(shelf_dir)
    materialize_starter_library(lib_dir)

    turns_db = tmp_path / "turns.sqlite"
    locks_db = tmp_path / "locks.sqlite"
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="YT Direct", owner_username="host")
        sid = sess["session_id"]
        create_turn(
            con,
            session_id=sid,
            role="user",
            status="done",
            content="Watch https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        )
        asst = create_turn(con, session_id=sid, role="assistant", status="pending", content="")
        tid = asst["turn_id"]
    finally:
        con.close()

    called_envs: list[str] = []

    class FakeLLM:
        def __init__(self):
            self.step = 0

        def stream_chat(self, tier, **kwargs):
            called_envs.append(tier.api_key_env)
            self.step += 1
            if self.step == 1:
                # Round 0: model invokes watch_youtube
                yield StreamChunk(
                    kind="done",
                    tool_calls=(
                        ToolCall(
                            id="tc_yt",
                            name="watch_youtube",
                            arguments={
                                "url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
                                "question": "Describe what happens",
                            },
                        ),
                    ),
                    prompt_tokens=100,
                    completion_tokens=20,
                    model=tier.model,
                    endpoint=tier.endpoint,
                )
            elif self.step == 2:
                # Round 1 (Free Tier direct video): simulate 429 RESOURCE_EXHAUSTED
                assert tier.api_key_env == "GEMINI_API_KEY_FREE"
                raise LLMError(
                    "HTTP 429 RESOURCE_EXHAUSTED",
                    status_code=429,
                    response_body='{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}',
                )
            else:
                # Round 1 retry (Paid Tier direct video): succeeds!
                assert tier.api_key_env == "GEMINI_API_KEY_PAID"
                yield StreamChunk(kind="text", text="<shadow>watched</shadow>Watched the clip!<emotion>intrigued | neat</emotion>")
                yield StreamChunk(
                    kind="done",
                    prompt_tokens=4000,
                    completion_tokens=80,
                    model=tier.model,
                    endpoint=tier.endpoint,
                )

    speaker = SpeakerIdentity(
        username="host",
        display_name="Host",
        is_primary=True,
        is_authenticated=True,
        trust_tier="primary_human",
    )
    list(
        run_turn(
            session_id=sid,
            turn_id=tid,
            tier_id="premium",
            speaker=speaker,
            client=FakeLLM(),
            models_cfg=_models_cfg(),
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            drafts_dir=tmp_path / "drafts",
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            diary_dir=tmp_path / "diary",
            shelf_proposals_dir=tmp_path / "shelf_proposals",
            switches_dir=tmp_path / "switches",
        )
    )

    assert called_envs == ["GEMINI_API_KEY", "GEMINI_API_KEY_FREE", "GEMINI_API_KEY_PAID"]
    telem = load_cache_telemetry_events(stats_dir=stats_dir)
    yt_telem = [e for e in telem if e.get("operation") == "watch_youtube"]
    assert len(yt_telem) == 1
    assert yt_telem[0]["billing_tier"] == "paid"
    assert "Free Tier quota reached" in (logs_dir / "companion.jsonl").read_text(encoding="utf-8")


def test_non_premium_chip_watch_youtube_hands_off_to_gemini_free_only_through_reply(
    tmp_path: Path, monkeypatch
):
    """On a non-premium chip (`cheap`), `watch_youtube` hands off to Gemini Free Tier ($0.00)
    for direct perception AND keeps the post-watch reply round on Gemini Free (zero Paid calls).
    """
    from companion.auth import SpeakerIdentity
    from companion.engine.turn_loop import run_turn
    from companion.guards.db import create_session, create_turn, open_turns_db
    from companion.llm.client import StreamChunk, ToolCall
    from companion.memory.library import materialize_starter_library
    from companion.memory.shelf import materialize_starter_shelf

    monkeypatch.setenv("GEMINI_API_KEY_FREE", "free_key_handoff")
    monkeypatch.setenv("GEMINI_API_KEY_PAID", "paid_key_forbidden")

    shelf_dir = tmp_path / "shelf"
    lib_dir = tmp_path / "library"
    stats_dir = tmp_path / "stats"
    logs_dir = tmp_path / "logs"
    materialize_starter_shelf(shelf_dir)
    materialize_starter_library(lib_dir)

    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps(
            {
                "name": "Companion",
                "primary_username": "host",
                "primary_display_name": "Host",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "tool_turn_format_enabled": True,
            }
        ),
        encoding="utf-8",
    )

    turns_db = tmp_path / "turns.sqlite"
    locks_db = tmp_path / "locks.sqlite"
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Cheap Direct YT", owner_username="host")
        sid = sess["session_id"]
        create_turn(
            con,
            session_id=sid,
            role="user",
            status="done",
            content="Watch https://www.youtube.com/watch?v=dQw4w9WgXcQ directly!",
        )
        asst = create_turn(con, session_id=sid, role="assistant", status="pending", content="")
        tid = asst["turn_id"]
    finally:
        con.close()

    called_trace: list[tuple[str, str, bool]] = []

    class FakeHandoffLLM:
        def __init__(self):
            self.step = 0

        def stream_chat(self, tier, *, messages, tools=None, **kwargs):
            has_video = any(isinstance(m, dict) and bool(m.get("videos")) for m in messages)
            called_trace.append((tier.chip_id, tier.api_key_env, has_video))
            self.step += 1
            if self.step == 1:
                tool_names = {t["name"] for t in (tools or [])}
                assert "watch_youtube" in tool_names
                assert "rewatch_youtube" in tool_names
                yield StreamChunk(
                    kind="done",
                    tool_calls=(
                        ToolCall(
                            id="tc_yt_cheap",
                            name="watch_youtube",
                            arguments={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"},
                        ),
                    ),
                    prompt_tokens=100,
                    completion_tokens=20,
                    model=tier.model,
                    endpoint=tier.endpoint,
                )
            elif self.step == 2:
                # Round 1: Gemini Free directly perceives the video and opens turn (`turn_open`).
                assert tier.provider == "gemini"
                assert tier.api_key_env == "GEMINI_API_KEY_FREE"
                assert has_video is True
                yield StreamChunk(
                    kind="done",
                    tool_calls=(
                        ToolCall(
                            id="tc_open",
                            name="turn_open",
                            arguments={
                                "opening_label": "intrigued",
                                "opening_reason": "Saw the clip directly.",
                                "note_prospective": "none",
                                "claim": "none",
                            },
                        ),
                    ),
                    prompt_tokens=4500,
                    completion_tokens=40,
                    model=tier.model,
                    endpoint=tier.endpoint,
                )
            else:
                # Round 2: video attachment already dropped, STILL on Gemini Free so the viewer writes the reply!
                assert tier.provider == "gemini"
                assert tier.api_key_env == "GEMINI_API_KEY_FREE"
                assert has_video is False
                yield StreamChunk(kind="text", text="I directly watched the 1987 clip on the free key!")
                yield StreamChunk(
                    kind="done",
                    tool_calls=(
                        ToolCall(
                            id="tc_close",
                            name="turn_close",
                            arguments={
                                "closing_label": "intrigued",
                                "closing_reason": "Clear clip.",
                                "note_reflective": "Clean free-tier direct perception.",
                            },
                        ),
                    ),
                    prompt_tokens=500,
                    completion_tokens=50,
                    model=tier.model,
                    endpoint=tier.endpoint,
                )

    speaker = SpeakerIdentity(
        username="host",
        display_name="Host",
        is_primary=True,
        is_authenticated=True,
        trust_tier="primary_human",
    )
    evs = list(
        run_turn(
            session_id=sid,
            turn_id=tid,
            tier_id="cheap",
            speaker=speaker,
            client=FakeHandoffLLM(),
            models_cfg=_models_cfg(),
            companion_cfg_path=comp_cfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            drafts_dir=tmp_path / "drafts",
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            diary_dir=tmp_path / "diary",
            shelf_proposals_dir=tmp_path / "shelf_proposals",
            switches_dir=tmp_path / "switches",
        )
    )
    done = next(e.data for e in evs if e.event == "done")
    assert done["status"] == "done"
    assert "directly watched" in done["content"]
    assert called_trace == [
        ("cheap", "DEEPSEEK_API_KEY", False),
        ("premium", "GEMINI_API_KEY_FREE", True),
        ("premium", "GEMINI_API_KEY_FREE", False),
    ]
    telem = load_cache_telemetry_events(stats_dir=stats_dir)
    yt_telem = [e for e in telem if e.get("operation") == "watch_youtube"]
    assert len(yt_telem) == 2
    assert all(e["billing_tier"] == "free" for e in yt_telem)
    rate = resolve_effective_rate(
        load_model_rates(),
        provider="gemini",
        model="gemini-3.8-flash",
        at_utc=dt.datetime(2026, 12, 14, 20, 0, tzinfo=dt.timezone.utc),
    )
    assert all(compute_event_cost(e, rate)["total_cost"] == 0.0 for e in yt_telem)


def test_non_premium_chip_watch_youtube_429_never_falls_back_to_paid(tmp_path: Path, monkeypatch):
    """On a non-premium chip (`cheap`), HTTP 429 on `GEMINI_API_KEY_FREE` NEVER tries `GEMINI_API_KEY_PAID`,
    drops the video stream, and hands back cleanly to `cheap` with a `free_tier_quota_exhausted` notice.
    """
    from companion.auth import SpeakerIdentity
    from companion.engine.turn_loop import run_turn
    from companion.guards.db import create_session, create_turn, open_turns_db
    from companion.llm.client import LLMError, StreamChunk, ToolCall
    from companion.memory.library import materialize_starter_library
    from companion.memory.shelf import materialize_starter_shelf

    monkeypatch.setenv("GEMINI_API_KEY_FREE", "free_key_exhausted")
    monkeypatch.setenv("GEMINI_API_KEY_PAID", "paid_key_must_not_be_used")

    shelf_dir = tmp_path / "shelf"
    lib_dir = tmp_path / "library"
    stats_dir = tmp_path / "stats"
    logs_dir = tmp_path / "logs"
    materialize_starter_shelf(shelf_dir)
    materialize_starter_library(lib_dir)

    turns_db = tmp_path / "turns.sqlite"
    locks_db = tmp_path / "locks.sqlite"
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Cheap YT 429", owner_username="host")
        sid = sess["session_id"]
        create_turn(
            con,
            session_id=sid,
            role="user",
            status="done",
            content="Watch https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        )
        asst = create_turn(con, session_id=sid, role="assistant", status="pending", content="")
        tid = asst["turn_id"]
    finally:
        con.close()

    called_pairs: list[tuple[str, str]] = []
    seen_fallback_notice = {"found": False}

    class Fake429LLM:
        def __init__(self):
            self.step = 0

        def stream_chat(self, tier, *, messages, **kwargs):
            called_pairs.append((tier.chip_id, tier.api_key_env))
            self.step += 1
            if self.step == 1:
                yield StreamChunk(
                    kind="done",
                    tool_calls=(
                        ToolCall(
                            id="tc_yt_429",
                            name="watch_youtube",
                            arguments={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"},
                        ),
                    ),
                    prompt_tokens=100,
                    completion_tokens=20,
                    model=tier.model,
                    endpoint=tier.endpoint,
                )
            elif self.step == 2:
                assert tier.api_key_env == "GEMINI_API_KEY_FREE"
                raise LLMError(
                    "HTTP 429 RESOURCE_EXHAUSTED",
                    status_code=429,
                    response_body='{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}',
                )
            else:
                assert tier.chip_id == "cheap"
                assert tier.api_key_env == "DEEPSEEK_API_KEY"
                for m in messages:
                    if "free_tier_quota_exhausted" in str(m.get("content") or ""):
                        seen_fallback_notice["found"] = True
                    assert not m.get("videos")
                yield StreamChunk(
                    kind="text",
                    text="<shadow>free quota out</shadow>\nopened: neutral\nThe free Gemini quota is exhausted right now.<emotion>neutral | honest</emotion>",
                )
                yield StreamChunk(
                    kind="done",
                    prompt_tokens=200,
                    completion_tokens=30,
                    model=tier.model,
                    endpoint=tier.endpoint,
                )

    speaker = SpeakerIdentity(
        username="host",
        display_name="Host",
        is_primary=True,
        is_authenticated=True,
        trust_tier="primary_human",
    )
    list(
        run_turn(
            session_id=sid,
            turn_id=tid,
            tier_id="cheap",
            speaker=speaker,
            client=Fake429LLM(),
            models_cfg=_models_cfg(),
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            drafts_dir=tmp_path / "drafts",
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            diary_dir=tmp_path / "diary",
            shelf_proposals_dir=tmp_path / "shelf_proposals",
            switches_dir=tmp_path / "switches",
        )
    )
    assert called_pairs == [
        ("cheap", "DEEPSEEK_API_KEY"),
        ("premium", "GEMINI_API_KEY_FREE"),
        ("cheap", "DEEPSEEK_API_KEY"),
    ]
    assert seen_fallback_notice["found"] is True


def test_secondhand_youtube_summary_free_only_never_falls_back_to_paid(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY_FREE", "free_key_only")
    monkeypatch.setenv("GEMINI_API_KEY_PAID", "paid_key_forbidden")
    seen_keys: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen_keys.append(req.headers.get("x-goog-api-key", ""))
        return httpx.Response(
            429,
            json={"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "Quota exceeded"}},
        )

    with httpx.Client(transport=httpx.MockTransport(handler)) as http:
        res = watch_youtube(
            url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            question="Summarize",
            models_cfg=_models_cfg(),
            http_client=http,
            allow_paid_fallback=False,
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "switches",
            logs_dir=tmp_path / "logs",
            cache_dir=tmp_path / "cache",
        )
    assert res["ok"] is False
    assert res["error_code"] == "free_tier_quota_exhausted"
    assert seen_keys == ["free_key_only"]

    # Also verify unset free key refuses without touching paid key
    monkeypatch.delenv("GEMINI_API_KEY_FREE", raising=False)
    res_missing = watch_youtube(
        url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        question="Summarize",
        models_cfg=_models_cfg(),
        allow_paid_fallback=False,
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
        logs_dir=tmp_path / "logs",
        cache_dir=tmp_path / "cache",
    )
    assert res_missing["ok"] is False
    assert res_missing["error_code"] == "missing_free_api_key"


def test_gemini_contents_injects_skip_thought_signature_for_unsigned_cross_provider_tool_calls():
    from companion.llm.client import GEMINI_SKIP_THOUGHT_SIGNATURE, _to_gemini_contents

    # 1. Cross-provider assistant message (e.g. DeepSeek `cheap` calling `watch_youtube` with no thought_signature)
    unsigned_msgs = [
        {"role": "user", "content": "Watch this video"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "tc1", "name": "watch_youtube", "arguments": {"url": "https://youtu.be/dQw4w9WgXcQ"}}
            ],
        },
        {"role": "tool", "tool_call_id": "tc1", "name": "watch_youtube", "content": '{"ok": true}'},
    ]
    gem_unsigned = _to_gemini_contents(unsigned_msgs)
    model_parts = gem_unsigned[1]["parts"]
    assert model_parts[0]["functionCall"]["name"] == "watch_youtube"
    assert model_parts[0]["thoughtSignature"] == GEMINI_SKIP_THOUGHT_SIGNATURE

    # 2. Native Gemini parallel tool calls: real signature preserved, 2nd sibling NOT overwritten
    signed_msgs = [
        {"role": "user", "content": "Check two things"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "tc1", "name": "load_block", "arguments": {"block_id": "human"}, "thought_signature": "real_sig_123"},
                {"id": "tc2", "name": "load_block", "arguments": {"block_id": "threads"}},
            ],
        },
    ]
    gem_signed = _to_gemini_contents(signed_msgs)
    signed_parts = gem_signed[1]["parts"]
    assert signed_parts[0]["thoughtSignature"] == "real_sig_123"
    assert "thoughtSignature" not in signed_parts[1]


def test_classify_gemini_youtube_http_error_does_not_mislabel_request_errors_as_private_video():
    from companion.tools.youtube import _classify_gemini_youtube_http_error

    # HTTP 400 with INVALID_ARGUMENT about thought_signature MUST report gemini_request_error + real message
    sig_body = json.dumps(
        {
            "error": {
                "code": 400,
                "status": "INVALID_ARGUMENT",
                "message": "Function call is missing a thought_signature in functionCall parts.",
            }
        }
    )
    code, msg = _classify_gemini_youtube_http_error(400, sig_body)
    assert code == "gemini_request_error"
    assert "thought_signature" in msg
    assert "age/region-restricted" not in msg
    assert "unlisted" not in msg

    # Generic HTTP 400 INVALID_ARGUMENT unrelated to video also stays gemini_api_error with real message
    generic_400 = json.dumps(
        {
            "error": {
                "code": 400,
                "status": "INVALID_ARGUMENT",
                "message": "Request payload size exceeds limit.",
            }
        }
    )
    code2, msg2 = _classify_gemini_youtube_http_error(400, generic_400)
    assert code2 == "gemini_api_error"
    assert "Request payload size exceeds limit." in msg2

    # True video-inaccessible 403 still classifies cleanly AND includes the actual Gemini message
    priv_403 = json.dumps(
        {
            "error": {
                "code": 403,
                "status": "PERMISSION_DENIED",
                "message": "The requested YouTube video is private.",
            }
        }
    )
    code3, msg3 = _classify_gemini_youtube_http_error(403, priv_403)
    assert code3 == "video_inaccessible_or_private"
    assert "The requested YouTube video is private." in msg3


def test_free_gemini_chat_tier_logs_zero_cost_and_never_falls_back_to_paid(tmp_path: Path, monkeypatch):
    """A `free-gemini` tier (`group="free"`, `api_key_env="GEMINI_API_KEY_FREE"`, `supports_video=True`)
    runs chat + direct `watch_youtube` natively on the free key, prices both at $0.00, and NEVER falls
    back to `GEMINI_API_KEY_PAID` on HTTP 429.
    """
    from companion.auth import SpeakerIdentity
    from companion.engine.turn_loop import run_turn
    from companion.guards.db import create_session, create_turn, open_turns_db
    from companion.llm.client import LLMError, StreamChunk, ToolCall
    from companion.memory.library import materialize_starter_library
    from companion.memory.shelf import materialize_starter_shelf

    monkeypatch.setenv("GEMINI_API_KEY_FREE", "free_key_chat_tier")
    monkeypatch.setenv("GEMINI_API_KEY_PAID", "paid_key_must_not_be_used")

    base_cfg = _models_cfg()
    free_gem_tier = ModelTierConfig(
        chip_id="free-gemini",
        group="free",
        enabled=True,
        provider="gemini",
        model="gemini-3.8-flash",
        endpoint="https://generativelanguage.googleapis.com/v1beta/models",
        api_key_env="GEMINI_API_KEY_FREE",
        max_tokens=4096,
        temperature=0.7,
        supports_vision=True,
        supports_video=True,
    )
    cfg = ModelsConfig(
        default_chat_tier=base_cfg.default_chat_tier,
        background_jobs=base_cfg.background_jobs,
        tiers={**base_cfg.tiers, "free-gemini": free_gem_tier},
    )

    shelf_dir = tmp_path / "shelf"
    lib_dir = tmp_path / "library"
    stats_dir = tmp_path / "stats"
    logs_dir = tmp_path / "logs"
    materialize_starter_shelf(shelf_dir)
    materialize_starter_library(lib_dir)

    turns_db = tmp_path / "turns.sqlite"
    locks_db = tmp_path / "locks.sqlite"
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Free Gemini Tier", owner_username="host")
        sid = sess["session_id"]
        create_turn(
            con,
            session_id=sid,
            role="user",
            status="done",
            content="Watch https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        )
        asst = create_turn(con, session_id=sid, role="assistant", status="pending", content="")
        tid = asst["turn_id"]
    finally:
        con.close()

    called_envs: list[str] = []

    class FakeFreeGeminiLLM:
        def __init__(self):
            self.step = 0

        def stream_chat(self, tier, *, messages, **kwargs):
            called_envs.append(tier.api_key_env)
            self.step += 1
            if self.step == 1:
                assert tier.chip_id == "free-gemini"
                yield StreamChunk(
                    kind="done",
                    tool_calls=(
                        ToolCall(
                            id="tc_fg",
                            name="watch_youtube",
                            arguments={"url": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"},
                        ),
                    ),
                    prompt_tokens=200,
                    completion_tokens=20,
                    model=tier.model,
                    endpoint=tier.endpoint,
                )
            elif self.step == 2:
                assert tier.api_key_env == "GEMINI_API_KEY_FREE"
                raise LLMError(
                    "HTTP 429 RESOURCE_EXHAUSTED",
                    status_code=429,
                    response_body='{"error":{"code":429,"status":"RESOURCE_EXHAUSTED"}}',
                )
            else:
                # Recovered cleanly back on free-gemini with free_tier_quota_exhausted notice, NEVER Paid!
                assert tier.api_key_env == "GEMINI_API_KEY_FREE"
                assert any("free_tier_quota_exhausted" in str(m.get("content") or "") for m in messages)
                yield StreamChunk(
                    kind="text",
                    text="<shadow>quota hit</shadow>\nopened: neutral\nFree tier quota hit.<emotion>neutral | honest</emotion>",
                )
                yield StreamChunk(
                    kind="done",
                    prompt_tokens=250,
                    completion_tokens=30,
                    model=tier.model,
                    endpoint=tier.endpoint,
                )

    speaker = SpeakerIdentity(
        username="host",
        display_name="Host",
        is_primary=True,
        is_authenticated=True,
        trust_tier="primary_human",
    )
    list(
        run_turn(
            session_id=sid,
            turn_id=tid,
            tier_id="free-gemini",
            speaker=speaker,
            client=FakeFreeGeminiLLM(),
            models_cfg=cfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            drafts_dir=tmp_path / "drafts",
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            diary_dir=tmp_path / "diary",
            shelf_proposals_dir=tmp_path / "shelf_proposals",
            switches_dir=tmp_path / "switches",
        )
    )
    assert called_envs == ["GEMINI_API_KEY_FREE", "GEMINI_API_KEY_FREE", "GEMINI_API_KEY_FREE"]
    telem = load_cache_telemetry_events(stats_dir=stats_dir)
    assert len(telem) == 2
    assert all(e.get("billing_tier") == "free" for e in telem)
    rate = resolve_effective_rate(
        load_model_rates(),
        provider="gemini",
        model="gemini-3.8-flash",
        at_utc=dt.datetime(2026, 12, 15, 1, 0, tzinfo=dt.timezone.utc),
    )
    assert all(compute_event_cost(e, rate)["total_cost"] == 0.0 for e in telem)


def test_llm_client_uses_300s_read_timeout_only_for_video_turns(monkeypatch) -> None:
    from companion.llm.client import DEFAULT_VIDEO_READ_TIMEOUT_SECONDS, LLMClient
    from companion.tools.youtube import DEFAULT_YOUTUBE_TIMEOUT_SECONDS

    assert DEFAULT_VIDEO_READ_TIMEOUT_SECONDS == 300.0
    assert DEFAULT_YOUTUBE_TIMEOUT_SECONDS == 300.0

    llm = LLMClient()
    text_client, close_text = llm._get_client()
    try:
        assert close_text is True
        assert text_client.timeout.read == 120.0
    finally:
        text_client.close()

    video_client, close_video = llm._get_client(read_timeout=llm._video_read_timeout)
    try:
        assert close_video is True
        assert video_client.timeout.read == 300.0
        assert video_client.timeout.connect == 120.0
    finally:
        video_client.close()

    # Verify `_stream_gemini` selects 300s read_timeout when a video attachment is present and None otherwise.
    seen_read_timeouts: list[float | None] = []
    sse_ok = (
        'data: {"candidates":[{"content":{"parts":[{"text":"ok"}]},"finishReason":"STOP"}],'
        '"usageMetadata":{"promptTokenCount":10,"candidatesTokenCount":2}}\n\n'
    )

    def _fake_get_client(self, *, read_timeout: float | None = None):
        seen_read_timeouts.append(read_timeout)
        return (
            httpx.Client(
                transport=httpx.MockTransport(
                    lambda _req: httpx.Response(200, text=sse_ok)
                )
            ),
            True,
        )

    monkeypatch.setattr(LLMClient, "_get_client", _fake_get_client)
    monkeypatch.setenv("GEMINI_API_KEY", "test_key_123")
    tier = _models_cfg().tiers["premium"]

    list(llm.stream_chat(tier, system_prompt="hi", messages=[{"role": "user", "content": "plain text"}]))
    list(
        llm.stream_chat(
            tier,
            system_prompt="hi",
            messages=[
                {
                    "role": "user",
                    "content": "watch this",
                    "videos": [{"file_uri": "https://www.youtube.com/watch?v=dQw4w9WgXcQ"}],
                }
            ],
        )
    )
    assert seen_read_timeouts == [None, 300.0]




