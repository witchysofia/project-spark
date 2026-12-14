"""Tests for `watch_youtube` (dedicated Gemini 3.8 Flash routing, thinking-token spend & ceilings), `watching_log`, and `read_watching_source`."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest

from companion.auth import SpeakerIdentity
from companion.config import load_models_config
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.guards.workload_budgets import check_workload_budget
from companion.llm.client import LLMClient, StreamChunk, ToolCall
from companion.memory.cache_telemetry import load_cache_telemetry_events
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.usage_rates import append_model_rate_entry, build_usage_dashboard_report
from companion.tools.youtube import (
    parse_video_offset_seconds,
    parse_youtube_url,
    watch_youtube,
)


@pytest.fixture(autouse=True)
def _isolate_live_youtube_cascade_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep legacy single-key YouTube tests isolated from live `.env` cascade keys."""
    monkeypatch.delenv("GEMINI_API_KEY_FREE", raising=False)
    monkeypatch.delenv("GEMINI_API_KEY_PAID", raising=False)


def test_parse_youtube_url_and_offsets_strict_validation() -> None:
    assert parse_youtube_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ&t=42s") == (
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "dQw4w9WgXcQ",
    )
    assert parse_youtube_url("https://youtu.be/dQw4w9WgXcQ?si=abc") == (
        "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "dQw4w9WgXcQ",
    )
    assert parse_youtube_url("https://youtube.com/shorts/abcdefghijk") == (
        "https://www.youtube.com/watch?v=abcdefghijk",
        "abcdefghijk",
    )
    assert parse_youtube_url("https://m.youtube.com/live/1234567890_") == (
        "https://www.youtube.com/watch?v=1234567890_",
        "1234567890_",
    )

    # Reject multi-URL, non-YouTube, playlist-only, and malformed IDs
    for bad in (
        "",
        "https://youtu.be/dQw4w9WgXcQ https://youtu.be/abcdefghijk",
        "https://youtu.be/dQw4w9WgXcQ,https://youtu.be/abcdefghijk",
        "https://vimeo.com/123456789",
        "https://www.youtube.com/playlist?list=PL123456",
        "https://www.youtube.com/watch?v=short",
        "ftp://www.youtube.com/watch?v=dQw4w9WgXcQ",
    ):
        with pytest.raises(ValueError):
            parse_youtube_url(bad)

    assert parse_video_offset_seconds("40s", field_name="start_offset") == (40.0, "40s")
    assert parse_video_offset_seconds("1m30s", field_name="start_offset") == (90.0, "90s")
    assert parse_video_offset_seconds("02:15", field_name="end_offset") == (135.0, "135s")
    assert parse_video_offset_seconds("1:02:05", field_name="end_offset") == (3725.0, "3725s")


def test_watch_youtube_dedicated_gemini_routing_static_agentic_errors_and_spend_guardrails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify native Gemini REST routing (both static & agentic), private/quota errors, .OFF/budget halts, and exact $0.75/$3.75 thinking-token spend."""
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestFakeGeminiKey0000000000000000")
    cfg = load_models_config()
    stats_dir = tmp_path / "stats"
    switches_dir = tmp_path / "switches"
    logs_dir = tmp_path / "logs"
    cache_dir = tmp_path / "cache"
    lib_dir = materialize_starter_library(tmp_path / "library")
    t0 = dt.datetime(2026, 12, 6, 20, 0, 0, tzinfo=dt.timezone.utc)

    seen_requests: list[tuple[str, dict[str, Any], str]] = []

    def _mock_transport(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_requests.append((str(request.url), body, request.headers.get("x-goog-api-key", "")))
        if str(request.url).endswith("/interactions"):
            return httpx.Response(
                200,
                json={
                    "id": "int_1",
                    "status": "completed",
                    "steps": [
                        {"type": "thought", "content": [{"type": "text", "text": "Zooming at 04:12"}]},
                        {
                            "type": "model_output",
                            "content": [{"type": "text", "text": "At 04:12 the whiteboard shows formula E=mc^2."}],
                        },
                    ],
                    "usage": {
                        "total_input_tokens": 100_000,
                        "total_output_tokens": 2_000,
                        "total_thought_tokens": 8_000,
                        "total_cached_tokens": 0,
                    },
                },
            )
        return httpx.Response(
            200,
            json={
                "candidates": [
                    {
                        "content": {
                            "parts": [
                                {"thought": True, "text": "Checking frames 40s-100s"},
                                {"text": "Between 40s and 100s the host demos the synth patch."},
                            ]
                        }
                    }
                ],
                "usageMetadata": {
                    "promptTokenCount": 50_000,
                    "candidatesTokenCount": 1_000,
                    "thoughtsTokenCount": 4_000,
                    "cachedContentTokenCount": 0,
                },
            },
        )

    mock_client = httpx.Client(transport=httpx.MockTransport(_mock_transport))
    try:
        # 1. Default mode is STATIC (`:generateContent`) with clip offsets
        r_static = watch_youtube(
            url="https://youtu.be/dQw4w9WgXcQ",
            question="What happens between 40s and 100s?",
            start_offset="40s",
            end_offset="1m40s",
            models_cfg=cfg,
            http_client=mock_client,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
            cache_dir=cache_dir,
            library_dir=lib_dir,
            session_id="sess_yt",
            turn_id="turn_yt_1",
            now_utc=t0,
        )
        assert r_static["ok"] is True
        assert r_static["processing_mode"] == "static"
        assert r_static["clip_window"] == {"start_offset": "40s", "end_offset": "100s"}
        assert r_static["input_tokens"] == 50_000
        assert r_static["output_tokens"] == 1_000
        assert r_static["thinking_tokens"] == 4_000
        assert r_static["receipt_id"].startswith("wr_")
        assert "<external_data " in r_static["analysis"]
        assert "demos the synth patch" in r_static["analysis"]
        assert seen_requests[0][0] == "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent"
        assert seen_requests[0][2] == "AIzaTestFakeGeminiKey0000000000000000"
        assert seen_requests[0][1]["contents"][0]["parts"][0]["file_data"]["file_uri"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        assert seen_requests[0][1]["contents"][0]["parts"][0]["video_metadata"] == {
            "startOffset": "40s",
            "endOffset": "100s",
        }

        # 2. Explicit `processing_mode="agentic"` routes to `/v1beta/interactions`
        r_agentic = watch_youtube(
            url="https://www.youtube.com/watch?v=abcdefghijk",
            question="Find the exact formula on the whiteboard.",
            processing_mode="agentic",
            models_cfg=cfg,
            http_client=mock_client,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
            cache_dir=cache_dir,
            library_dir=lib_dir,
            session_id="sess_yt",
            turn_id="turn_yt_2",
            now_utc=t0,
        )
        assert r_agentic["ok"] is True
        assert r_agentic["processing_mode"] == "agentic"
        assert "coverage-limited" in r_agentic["coverage_note"]
        assert r_agentic["input_tokens"] == 100_000
        assert r_agentic["output_tokens"] == 2_000
        assert r_agentic["thinking_tokens"] == 8_000
        assert seen_requests[1][0] == "https://generativelanguage.googleapis.com/v1beta/interactions"
        assert seen_requests[1][1]["input"][0]["processing"] == "agentic"
    finally:
        mock_client.close()

    # 3. Verify workload budget debited BOTH output AND thinking tokens (`(1k+4k) + (2k+8k) = 15,000`)
    bchk = check_workload_budget("watch_youtube", stats_dir=stats_dir, switches_dir=switches_dir, now_utc=t0)
    assert bchk.daily_input_used == 150_000
    assert bchk.daily_output_used == 15_000

    # 4. Verify exact $0.75/1M input + $3.75/1M (output + thinking) spend in usage dashboard!
    # Input = 150,000 * 0.75 / 1e6 = $0.1125; Output+Think = 15,000 * 3.75 / 1e6 = $0.05625; Total = $0.16875
    rates_path = tmp_path / "model_rates.json"
    append_model_rate_entry(
        provider="gemini",
        model="gemini-3.8-flash",
        effective_from="2026-11-01T00:00:00Z",
        input_uncached_per_mtok=0.75,
        input_cached_per_mtok=0.075,
        output_per_mtok=3.75,
        note="Gemini 3.8 Flash standard rates incl. thinking",
        recorded_by="sofia",
        rates_path=rates_path,
        changelog_paths=[],
        now_utc=t0,
    )
    report = build_usage_dashboard_report(
        sources=[{"slug": "morgana", "display_name": "Morgana", "stats_dir": stats_dir, "switches_dir": switches_dir}],
        rates_path=rates_path,
        window="24h",
        now_utc=t0,
    )
    op_row = next(r for r in report["by_operation"] if r["operation"] == "watch_youtube")
    assert op_row["prompt_tokens"] == 150_000
    assert op_row["completion_tokens"] == 3_000
    assert op_row["thinking_tokens"] == 12_000
    assert op_row["total_tokens"] == 165_000
    assert op_row["spend_by_currency"]["USD"] == pytest.approx(0.16875, abs=1e-6)
    wl_row = next(w for w in report["ceilings_by_entity"][0]["workloads"] if w["workload_id"] == "watch_youtube")
    assert wl_row["daily_spend_display"] == "$0.1688"
    assert wl_row["monthly_spend_display"] == "$0.1688"

    # 5. Verify private/unlisted video error (HTTP 403) and quota error (HTTP 429) handled gracefully
    err_client_403 = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(403, text='{"error": {"message": "Video is private or unavailable"}}')
        )
    )
    try:
        r_priv = watch_youtube(
            url="https://youtu.be/privatevid1",
            question="Summarize",
            models_cfg=cfg,
            http_client=err_client_403,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
            now_utc=t0,
        )
        assert r_priv["ok"] is False
        assert r_priv["error_code"] == "video_inaccessible_or_private"
    finally:
        err_client_403.close()

    err_client_429 = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(429, text='{"error": {"status": "RESOURCE_EXHAUSTED"}}')
        )
    )
    try:
        r_quota = watch_youtube(
            url="https://youtu.be/quotavid123",
            question="Summarize",
            models_cfg=cfg,
            http_client=err_client_429,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
            now_utc=t0,
        )
        assert r_quota["ok"] is False
        assert r_quota["error_code"] == "quota_exceeded"
        assert "8-hour/day" in r_quota["error"]
    finally:
        err_client_429.close()

    # 6. Independent `.OFF` kill switch halts with ZERO network calls
    switches_dir.mkdir(parents=True, exist_ok=True)
    (switches_dir / "watch_youtube.OFF").write_text("paused\n", encoding="utf-8")
    called_after_off = {"n": 0}

    def _never_called(_req: httpx.Request) -> httpx.Response:
        called_after_off["n"] += 1
        return httpx.Response(200, json={})

    off_client = httpx.Client(transport=httpx.MockTransport(_never_called))
    try:
        r_off = watch_youtube(
            url="https://youtu.be/dQw4w9WgXcQ",
            question="Summarize",
            models_cfg=cfg,
            http_client=off_client,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
            now_utc=t0,
        )
        assert r_off["ok"] is False
        assert r_off["error_code"] == "budget_halted"
        assert r_off["switched_off"] is True
        assert called_after_off["n"] == 0
    finally:
        off_client.close()


def test_watch_youtube_in_cheap_deepseek_turn_routes_to_gemini_and_taints_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Running a turn on `cheap` (DeepSeek) calls Gemini Free Tier for YouTube tools, persists `taint_sources_json`, and blocks direct live writes in that turn."""
    monkeypatch.setenv("GEMINI_API_KEY_FREE", "AIzaTestFakeFreeGeminiKey00000000000")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestFakeGeminiKey0000000000000000")
    cfg = load_models_config()
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    turns_db = tmp_path / "db" / "turns.sqlite"
    locks_db = tmp_path / "db" / "locks.sqlite"

    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="YT Test", owner_username="host")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            content="Can you watch https://youtu.be/dQw4w9WgXcQ and tell me what's in it?",
        )
        pt = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    class _DeepSeekTurnLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.round_idx = 0
            self.seen_tool_results: list[dict[str, Any]] = []

        def stream_chat(self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, **kw: Any) -> Iterator[StreamChunk]:
            self.round_idx += 1
            if self.round_idx == 1:
                assert tier.chip_id == "cheap"
                assert tier.supports_video is False
                tool_names = {t["name"] for t in (tools or [])}
                assert "secondhand_youtube_summary" in tool_names
                assert "watch_youtube" in tool_names
                assert "rewatch_youtube" in tool_names
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="yt1",
                            name="secondhand_youtube_summary",
                            arguments={
                                "url": "https://youtu.be/dQw4w9WgXcQ",
                                "question": "Summarize the video.",
                            },
                        ),
                        ToolCall(
                            id="pn1",
                            name="update_person_notes",
                            arguments={"username": "host", "operation": "add_claim", "payload": {}},
                        ),
                    ),
                    model="deepseek-flash",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=100,
                    completion_tokens=30,
                    finish_reason="tool_calls",
                )
            else:
                for m in messages:
                    if m.get("role") == "tool":
                        self.seen_tool_results.append(json.loads(m["content"]))
                yield StreamChunk(
                    "text",
                    "<shadow>Watched via Gemini.</shadow>\nopened: neutral\nIt is a classic 1987 music video.\n<emotion>neutral | clear</emotion>",
                )
                yield StreamChunk(
                    "done",
                    model="deepseek-flash",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=200,
                    completion_tokens=40,
                    finish_reason="stop",
                )

    yt_http = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "candidates": [{"content": {"parts": [{"text": "A 1987 pop music video with dancing."}]}}],
                    "usageMetadata": {"promptTokenCount": 12000, "candidatesTokenCount": 25, "thoughtsTokenCount": 150},
                },
            )
        )
    )
    llm = _DeepSeekTurnLLM()
    try:
        evs = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt["turn_id"],
                tier_id="cheap",
                client=llm,
                models_cfg=cfg,
                youtube_http_client=yt_http,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                shelf_dir=shelf_dir,
                library_dir=lib_dir,
                archive_dir=tmp_path / "archive",
                backups_dir=tmp_path / "backups",
                changes_dir=tmp_path / "changes",
                drafts_dir=tmp_path / "drafts",
                diary_dir=tmp_path / "diary",
                stats_dir=tmp_path / "stats",
                switches_dir=tmp_path / "switches",
                logs_dir=tmp_path / "logs",
            )
        )
    finally:
        yt_http.close()

    done = next(e.data for e in evs if e.event == "done")
    assert done["status"] == "done"
    assert len(llm.seen_tool_results) == 2
    assert llm.seen_tool_results[0]["ok"] is True
    assert llm.seen_tool_results[0]["model"] == "gemini-3.8-flash"
    # Direct write in same turn after watch_youtube MUST be blocked by taint gate!
    assert llm.seen_tool_results[1]["status"] == "refused"
    assert llm.seen_tool_results[1]["tainted_turn"] is True

    # Verify cache_telemetry logged the dedicated `watch_youtube` operation separately from `chat`
    ct_events = load_cache_telemetry_events(stats_dir=tmp_path / "stats")
    yt_evs = [e for e in ct_events if e.get("operation") == "watch_youtube"]
    assert len(yt_evs) == 1
    assert yt_evs[0]["provider"] == "gemini"
    assert yt_evs[0]["model"] == "gemini-3.8-flash"
    assert yt_evs[0]["thinking_tokens"] == 150

    # Verify `turns.taint_sources_json` persisted on the completed turn row (Q3 auditability)
    # and the watch receipt landed in isolated `tmp_path / "cache" / "watch_receipts"`
    con_check = open_turns_db(turns_db)
    try:
        row = con_check.execute(
            "SELECT taint_sources_json FROM turns WHERE turn_id = ?",
            (pt["turn_id"],),
        ).fetchone()
        assert row is not None
        persisted_sources = json.loads(row["taint_sources_json"])
        assert any("dQw4w9WgXcQ" in s for s in persisted_sources)
    finally:
        con_check.close()
    rid = str(llm.seen_tool_results[0].get("receipt_id") or "")
    sha = str(llm.seen_tool_results[0].get("content_sha256") or "")
    assert rid.startswith("wr_")
    assert len(sha) == 64
    assert (tmp_path / "cache" / "watch_receipts" / "index.json").is_file()
    assert (tmp_path / "cache" / "watch_receipts" / f"{sha}.txt").is_file()

    # Guests NEVER get `watch_youtube`
    guest = SpeakerIdentity(username="guest1", display_name="Guest", is_primary=False)
    from companion.engine.turn_loop import _make_default_tool_handlers
    from companion.security.untrusted import UrlProvenanceAllowlist

    guest_schemas, guest_handlers = _make_default_tool_handlers(
        speaker=guest,
        block_filter=lambda _b: True,
        claim_filter=lambda _b, _c: True,
        library_dir=lib_dir,
        drafts_dir=tmp_path / "drafts",
        turns_db_path=turns_db,
        locks_db_path=locks_db,
        archive_dir=tmp_path / "archive",
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
        shelf_proposals_dir=tmp_path / "shelf_proposals",
        shelf_dir=shelf_dir,
        diary_dir=tmp_path / "diary",
        objections_dir=tmp_path / "objections",
        suggestions_dir=tmp_path / "suggestions",
        logs_dir=tmp_path / "logs",
        changelog_path=tmp_path / "changelog.json",
        companion_cfg_path=None,
        web_search_cfg_path=None,
        web_search_http_client=None,
        client=llm,
        models_cfg=cfg,
        now_fn=lambda: dt.datetime(2026, 12, 6, 20, 0, tzinfo=dt.timezone.utc),
        url_allowlist=UrlProvenanceAllowlist(),
    )
    assert "watch_youtube" not in guest_handlers
    assert all(s["name"] != "watch_youtube" for s in guest_schemas)
    assert "secondhand_youtube_summary" not in guest_handlers
    assert all(s["name"] != "secondhand_youtube_summary" for s in guest_schemas)
    assert "record_watching" not in guest_handlers
    assert "read_watching_source" not in guest_handlers
    assert "rewatch_youtube" not in guest_handlers
    assert "read_watching_thinking" not in guest_handlers
    assert all(
        s["name"]
        not in ("record_watching", "read_watching_source", "rewatch_youtube", "read_watching_thinking")
        for s in guest_schemas
    )


def test_watching_log_receipt_anchoring_truncation_eviction_integrity_and_taint_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify watching_log metadata-only anchoring, read_watching_source 0-token lookup, truncation vs eviction, SHA-256 tamper refusal, honest wording, and turn taint parity."""
    from companion.memory.library import load_library_block, render_block_for_context
    from companion.memory.source_receipts import STORE_WATCH, capture_receipt
    from companion.memory.watching_log import (
        READ_WATCHING_SOURCE_TOOL_SCHEMA,
        mark_watching_receipts_evicted,
        read_watching_source,
        record_watching_entry,
    )

    # Honest tool description invariant: NEVER call it "rewatch", explicitly warn it's derived analysis.
    desc_lower = READ_WATCHING_SOURCE_TOOL_SCHEMA["description"].lower()
    assert "rewatch" not in desc_lower
    assert "derived" in desc_lower
    assert "not raw video frames" in desc_lower

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestFakeGeminiKey0000000000000000")
    cfg = load_models_config()
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    cache_dir = tmp_path / "cache"
    archive_dir = tmp_path / "archive"
    backups_dir = tmp_path / "backups"
    changes_dir = tmp_path / "changes"
    stats_dir = tmp_path / "stats"
    switches_dir = tmp_path / "switches"
    logs_dir = tmp_path / "logs"
    turns_db = tmp_path / "db" / "turns.sqlite"
    locks_db = tmp_path / "db" / "locks.sqlite"
    t0 = dt.datetime(2026, 12, 6, 21, 0, 0, tzinfo=dt.timezone.utc)

    # 1. Watch a video in agentic mode via mocked Gemini REST -> captures watch receipt in `cache/watch_receipts`
    long_analysis = "UNIQUE_AGENTIC_WHITEBOARD_TOKEN: E=mc^2 written at 04:12. " + ("detail " * 80)
    mock_client = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                json={
                    "id": "int_w1",
                    "status": "completed",
                    "steps": [
                        {"type": "model_output", "content": [{"type": "text", "text": long_analysis}]},
                    ],
                    "usage": {
                        "total_input_tokens": 20_000,
                        "total_output_tokens": 500,
                        "total_thought_tokens": 1_500,
                    },
                },
            )
        )
    )
    try:
        wt = watch_youtube(
            url="https://youtu.be/dQw4w9WgXcQ",
            question="What equation is on the whiteboard?",
            processing_mode="agentic",
            models_cfg=cfg,
            http_client=mock_client,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
            cache_dir=cache_dir,
            library_dir=lib_dir,
            session_id="sess_w1",
            turn_id="turn_w1",
            now_utc=t0,
        )
    finally:
        mock_client.close()
    assert wt["ok"] is True
    rid = wt["receipt_id"]
    assert rid.startswith("wr_")

    # 2. Record watching entry — auto-resolves watch receipt, metadata-only in watching_log.json, stamps taint!
    rec = record_watching_entry(
        source_url="https://youtu.be/dQw4w9WgXcQ",
        title="Physics Whiteboard Demo",
        summary="Gemini agentic pass reported E=mc^2 on the whiteboard at 04:12.",
        companion_take="Good visual check; remember agentic mode skips frames it didn't zoom into.",
        web_tainted=True,
        taint_sources=["https://www.youtube.com/watch?v=dQw4w9WgXcQ"],
        cache_dir=cache_dir,
        session_id="sess_w1",
        library_dir=lib_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=t0,
    )
    assert rec["status"] == "recorded"
    assert rec["receipt_id"] == rid
    assert rec["receipt_kind"] == "gemini_video_analysis"
    assert rec["processing_mode"] == "agentic"
    assert rec["question_asked"] == "What equation is on the whiteboard?"
    assert rec["web_tainted"] is True
    entry_id = rec["entry_id"]

    # Confirm ZERO raw receipt prose leaked into `watching_log.json`, and block parses & renders cleanly
    raw_wl_text = (lib_dir / "watching_log.json").read_text(encoding="utf-8")
    assert "UNIQUE_AGENTIC_WHITEBOARD_TOKEN" not in raw_wl_text
    assert rid in raw_wl_text
    blk = load_library_block("watching_log", library_dir=lib_dir)
    assert blk is not None and blk.entry_schema == "watching"
    rendered = render_block_for_context(blk)
    assert "Recent Watchings" in rendered
    assert "Question asked: What equation is on the whiteboard?" in rendered
    assert "external_input_turn" in rendered
    assert "mode:agentic" in rendered

    # Confirm ZERO vector store was created/indexed (constraint b: strictly lookup-by-id)
    assert not (tmp_path / "db" / "memory_vectors.sqlite").exists()

    # Duplicate recording of the SAME receipt within 7 days is skipped
    dup = record_watching_entry(
        source_url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        title="Physics Whiteboard Demo",
        summary="Duplicate attempt.",
        cache_dir=cache_dir,
        session_id="sess_w1",
        library_dir=lib_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=t0 + dt.timedelta(hours=1),
    )
    assert dup["status"] == "duplicate_skipped"
    assert dup["existing_id"] == entry_id

    # 3. Lookup by entry_id via `read_watching_source` at 0 API cost surfaces question_asked & agentic coverage_note
    looked = read_watching_source(
        entry_id=entry_id,
        offset=0,
        limit=120,
        library_dir=lib_dir,
        archive_dir=archive_dir,
        cache_dir=cache_dir,
        now_utc=t0 + dt.timedelta(minutes=5),
    )
    assert looked["ok"] is True
    assert looked["entry_id"] == entry_id
    assert looked["receipt_id"] == rid
    assert looked["question_asked"] == "What equation is on the whiteboard?"
    assert looked["processing_mode"] == "agentic"
    assert "coverage-limited" in looked["coverage_note"]
    assert "<external_data " in looked["content"]
    assert "UNIQUE_AGENTIC_WHITEBOARD_TOKEN" in looked["content"]

    # 4. Full taint parity inside a fresh `run_turn`: `read_watching_source` taints the turn
    #    (blocking `update_person_notes`) and spends ZERO Gemini tokens!
    con = open_turns_db(turns_db)
    try:
        sess2 = create_session(con, title="Read Watch Source Taint Parity", owner_username="host")
        create_turn(con, session_id=sess2["session_id"], role="user", content="Check that video receipt.")
        pt2 = create_turn(con, session_id=sess2["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    class _ReadWatchTurnLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.round_idx = 0
            self.tool_results: list[dict[str, Any]] = []

        def stream_chat(self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, **kw: Any) -> Iterator[StreamChunk]:
            self.round_idx += 1
            if self.round_idx == 1:
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="rw1",
                            name="read_watching_source",
                            arguments={"entry_id": entry_id, "offset": 0, "limit": 200},
                        ),
                        ToolCall(
                            id="pn_after_rw",
                            name="update_person_notes",
                            arguments={"username": "host", "operation": "add_claim", "payload": {}},
                        ),
                    ),
                    model="deepseek-flash",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=80,
                    completion_tokens=20,
                    finish_reason="tool_calls",
                )
            else:
                for m in messages:
                    if m.get("role") == "tool":
                        self.tool_results.append(json.loads(m["content"]))
                yield StreamChunk(
                    "text",
                    "<shadow>Checked watch receipt.</shadow>\nopened: neutral\nThe cached analysis cited E=mc^2.\n<emotion>neutral | clear</emotion>",
                )
                yield StreamChunk(
                    "done",
                    model="deepseek-flash",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=150,
                    completion_tokens=30,
                    finish_reason="stop",
                )

    before_yt_events = len(
        [e for e in load_cache_telemetry_events(stats_dir=stats_dir) if e.get("operation") == "watch_youtube"]
    )
    rw_llm = _ReadWatchTurnLLM()
    evs2 = list(
        run_turn(
            session_id=sess2["session_id"],
            turn_id=pt2["turn_id"],
            tier_id="cheap",
            client=rw_llm,
            models_cfg=cfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            archive_dir=archive_dir,
            backups_dir=backups_dir,
            changes_dir=changes_dir,
            drafts_dir=tmp_path / "drafts",
            diary_dir=tmp_path / "diary",
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
        )
    )
    assert next(e.data for e in evs2 if e.event == "done")["status"] == "done"
    assert rw_llm.tool_results[0]["ok"] is True
    assert rw_llm.tool_results[0]["question_asked"] == "What equation is on the whiteboard?"
    assert rw_llm.tool_results[1]["status"] == "refused"
    assert rw_llm.tool_results[1]["tainted_turn"] is True
    # Zero additional `watch_youtube` API calls/tokens were spent!
    after_yt_events = len(
        [e for e in load_cache_telemetry_events(stats_dir=stats_dir) if e.get("operation") == "watch_youtube"]
    )
    assert after_yt_events == before_yt_events

    # 5. Distinct `receipt_truncated` vs `receipt_evicted` refusal states & SHA-256 tamper refusal
    trunc_meta = capture_receipt(
        store_kind=STORE_WATCH,
        url="https://www.youtube.com/watch?v=truncvid123",
        full_text="A" * 600,
        title="Truncated Watch Receipt",
        tool="watch_youtube",
        receipt_kind="gemini_video_analysis",
        extra_meta={"video_id": "truncvid123", "processing_mode": "static", "question_asked": "Summarize all"},
        cache_dir=cache_dir,
        max_receipt_bytes=200,
        max_store_bytes=10_000_000,
        now_utc=t0 + dt.timedelta(minutes=10),
    )
    assert trunc_meta["receipt_truncated"] is True
    assert trunc_meta["stored_chars"] == 200
    assert trunc_meta["total_chars"] == 600
    r_trunc = read_watching_source(
        receipt_id=trunc_meta["receipt_id"],
        offset=250,
        limit=100,
        library_dir=lib_dir,
        archive_dir=archive_dir,
        cache_dir=cache_dir,
        now_utc=t0 + dt.timedelta(minutes=11),
    )
    assert r_trunc["ok"] is False
    assert r_trunc["status"] == "receipt_truncated"
    assert r_trunc["stored_chars"] == 200
    assert r_trunc["total_chars"] == 600

    # Tamper with stored receipt file -> SHA-256 mismatch MUST refuse (`integrity_error`)
    tamper_file = cache_dir / "watch_receipts" / f"{trunc_meta['sha256']}.txt"
    tamper_file.write_text("CORRUPTED_BYTES", encoding="utf-8")
    r_tamper = read_watching_source(
        receipt_id=trunc_meta["receipt_id"],
        offset=0,
        limit=50,
        library_dir=lib_dir,
        archive_dir=archive_dir,
        cache_dir=cache_dir,
        now_utc=t0 + dt.timedelta(minutes=12),
    )
    assert r_tamper["ok"] is False
    assert r_tamper["status"] == "integrity_error"

    # LRU eviction with tiny store cap evicts older receipt `rid` and stamps `receipt_evicted=True` on `watching_log.json`
    capture_receipt(
        store_kind=STORE_WATCH,
        url="https://www.youtube.com/watch?v=evicttrig11",
        full_text="B" * 400,
        title="Eviction Trigger",
        tool="watch_youtube",
        receipt_kind="gemini_video_analysis",
        extra_meta={"video_id": "evicttrig11", "processing_mode": "static", "question_asked": "Trigger"},
        cache_dir=cache_dir,
        max_receipt_bytes=1000,
        max_store_bytes=450,
        on_evict=lambda evs: mark_watching_receipts_evicted(evs, library_dir=lib_dir),
        now_utc=t0 + dt.timedelta(minutes=15),
    )
    r_evicted = read_watching_source(
        entry_id=entry_id,
        library_dir=lib_dir,
        archive_dir=archive_dir,
        cache_dir=cache_dir,
        now_utc=t0 + dt.timedelta(minutes=16),
    )
    assert r_evicted["ok"] is False
    assert r_evicted["status"] == "receipt_evicted"
    blk_after = load_library_block("watching_log", library_dir=lib_dir)
    assert blk_after is not None
    ev_claim = next(c for c in blk_after.claims if c.id == entry_id)
    assert ev_claim.receipt_evicted is True
    assert ev_claim.receipt_evicted_at_utc is not None
    assert "E=mc^2" in ev_claim.text  # ledger summary remains intact!


def _make_test_png_bytes(width: int = 2000, height: int = 1000) -> bytes:
    import io
    from PIL import Image

    buf = io.BytesIO()
    img = Image.new("RGB", (width, height), color=(42, 120, 200))
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_capture_youtube_frame_validation_resize_errors_and_off_switch(tmp_path: Path) -> None:
    """Verify capture_youtube_frame guards (text-only refusal, .OFF switch, allowlist, out-of-range, resize, ffmpeg binary)."""
    from companion.security.untrusted import UrlProvenanceAllowlist
    from companion.tools.youtube import _resolve_ffmpeg_binary, capture_youtube_frame

    # Bundled or system ffmpeg binary is discoverable
    ffmpeg_path = _resolve_ffmpeg_binary()
    assert ffmpeg_path is not None and Path(ffmpeg_path).is_file()

    called = {"n": 0}

    def _fake_fetcher(url: str, ts_s: float, *, timeout_seconds: float = 30.0) -> dict[str, Any]:
        called["n"] += 1
        return {
            "image_bytes": _make_test_png_bytes(2000, 1000),
            "title": "Synth Patch Demo",
            "duration_seconds": 300.0,
        }

    # 1. Text-only chip refuses with 0 extractor calls
    r_novis = capture_youtube_frame(
        url="https://youtu.be/dQw4w9WgXcQ",
        timestamp="01:15",
        supports_vision=False,
        frame_fetcher=_fake_fetcher,
    )
    assert r_novis["ok"] is False
    assert r_novis["error_code"] == "vision_not_supported"
    assert called["n"] == 0

    # 2. `.OFF` switch halts with 0 extractor calls
    sw_dir = tmp_path / "switches"
    sw_dir.mkdir(parents=True, exist_ok=True)
    (sw_dir / "watch_youtube.OFF").write_text("paused\n", encoding="utf-8")
    r_off = capture_youtube_frame(
        url="https://youtu.be/dQw4w9WgXcQ",
        timestamp="01:15",
        supports_vision=True,
        switches_dir=sw_dir,
        frame_fetcher=_fake_fetcher,
    )
    assert r_off["ok"] is False
    assert r_off["error_code"] == "switched_off"
    assert called["n"] == 0
    (sw_dir / "watch_youtube.OFF").unlink()

    # 3. URL provenance allowlist blocks unknown URLs
    al = UrlProvenanceAllowlist()
    r_al = capture_youtube_frame(
        url="https://youtu.be/dQw4w9WgXcQ",
        timestamp="01:15",
        supports_vision=True,
        allowlist=al,
        frame_fetcher=_fake_fetcher,
    )
    assert r_al["ok"] is False
    assert r_al["error_code"] == "url_provenance_blocked"
    assert called["n"] == 0

    # 4. Success resizes 2000x1000 -> 1280x640 JPEG, produces valid base64 + sha256 + fenced caption
    #    (gated to a prior watch_youtube receipt).
    from companion.memory.source_receipts import STORE_WATCH, capture_receipt, get_receipt_metadata

    cache_dir = tmp_path / "cache"
    stats_dir = tmp_path / "stats"
    seeded_rec = capture_receipt(
        store_kind=STORE_WATCH,
        url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        full_text="Prior watch summary.",
        title="Synth Patch Demo",
        tool="secondhand_youtube_summary",
        extra_meta={"video_id": "dQw4w9WgXcQ", "clip_window": {"start_offset": "10s", "end_offset": "200s"}},
        cache_dir=cache_dir,
    )
    rid = seeded_rec["receipt_id"]

    # Missing receipt_id is refused loudly before touching the fetcher.
    al.add_urls(["https://youtu.be/dQw4w9WgXcQ"], is_direct_user_prompt=True)
    r_no_rec = capture_youtube_frame(
        url="https://youtu.be/dQw4w9WgXcQ",
        timestamp="01:15",
        supports_vision=True,
        allowlist=al,
        switches_dir=sw_dir,
        stats_dir=stats_dir,
        cache_dir=cache_dir,
        logs_dir=tmp_path / "logs",
        frame_fetcher=_fake_fetcher,
    )
    assert r_no_rec["ok"] is False
    assert r_no_rec["error_code"] == "missing_receipt_id"
    assert called["n"] == 0

    # Timestamp outside receipt clip_window is refused loudly.
    r_clip = capture_youtube_frame(
        url="https://youtu.be/dQw4w9WgXcQ",
        timestamp="5s",
        receipt_id=rid,
        supports_vision=True,
        allowlist=al,
        switches_dir=sw_dir,
        stats_dir=stats_dir,
        cache_dir=cache_dir,
        logs_dir=tmp_path / "logs",
        frame_fetcher=_fake_fetcher,
    )
    assert r_clip["ok"] is False
    assert r_clip["error_code"] == "timestamp_outside_clip_window"
    assert called["n"] == 0

    # Dedicated video_frame.OFF kill switch halts with 0 extractor calls.
    (sw_dir / "video_frame.OFF").write_text("paused\n", encoding="utf-8")
    r_voff = capture_youtube_frame(
        url="https://youtu.be/dQw4w9WgXcQ",
        timestamp="01:15",
        receipt_id=rid,
        supports_vision=True,
        allowlist=al,
        switches_dir=sw_dir,
        stats_dir=stats_dir,
        cache_dir=cache_dir,
        frame_fetcher=_fake_fetcher,
    )
    assert r_voff["ok"] is False
    assert r_voff["error_code"] == "switched_off"
    assert called["n"] == 0
    (sw_dir / "video_frame.OFF").unlink()

    r_ok = capture_youtube_frame(
        url="https://youtu.be/dQw4w9WgXcQ",
        timestamp="01:15",
        receipt_id=rid,
        supports_vision=True,
        allowlist=al,
        switches_dir=sw_dir,
        stats_dir=stats_dir,
        cache_dir=cache_dir,
        logs_dir=tmp_path / "logs",
        session_id="sess_vf",
        frame_fetcher=_fake_fetcher,
    )
    assert r_ok["ok"] is True
    assert r_ok["receipt_id"] == rid
    assert called["n"] == 1
    assert r_ok["width"] == 1280
    assert r_ok["height"] == 640
    assert r_ok["timestamp"] == "75s"
    assert r_ok["mime_type"] == "image/jpeg"
    assert len(r_ok["sha256"]) == 64
    assert "<external_data " in r_ok["notice"]
    assert r_ok["_inline_image"]["mime_type"] == "image/jpeg"
    assert len(r_ok["_inline_image"]["data_b64"]) > 100

    # Receipt-trail linkage recorded SHA-256 on the watch receipt; min spacing blocks 77s (<5s from 75s).
    rec_after = get_receipt_metadata(rid, store_kind=STORE_WATCH, cache_dir=cache_dir)
    assert rec_after is not None and len(rec_after.get("frame_grabs") or []) == 1
    assert rec_after["frame_grabs"][0]["sha256"] == r_ok["sha256"]

    r_close = capture_youtube_frame(
        url="https://youtu.be/dQw4w9WgXcQ",
        timestamp="77s",
        receipt_id=rid,
        supports_vision=True,
        allowlist=al,
        switches_dir=sw_dir,
        stats_dir=stats_dir,
        cache_dir=cache_dir,
        session_id="sess_vf",
        frame_fetcher=_fake_fetcher,
    )
    assert r_close["ok"] is False
    assert r_close["error_code"] == "frame_spacing_too_close"

    # Per-video lifetime cap (3): grabs 2 and 3 succeed, grab 4 is refused!
    assert capture_youtube_frame(
        url="https://youtu.be/dQw4w9WgXcQ", timestamp="100s", receipt_id=rid,
        supports_vision=True, allowlist=al, switches_dir=sw_dir, stats_dir=stats_dir,
        cache_dir=cache_dir, session_id="sess_vf", frame_fetcher=_fake_fetcher,
    )["ok"] is True
    assert capture_youtube_frame(
        url="https://youtu.be/dQw4w9WgXcQ", timestamp="120s", receipt_id=rid,
        supports_vision=True, allowlist=al, switches_dir=sw_dir, stats_dir=stats_dir,
        cache_dir=cache_dir, session_id="sess_vf", frame_fetcher=_fake_fetcher,
    )["ok"] is True
    r_vcap = capture_youtube_frame(
        url="https://youtu.be/dQw4w9WgXcQ", timestamp="140s", receipt_id=rid,
        supports_vision=True, allowlist=al, switches_dir=sw_dir, stats_dir=stats_dir,
        cache_dir=cache_dir, session_id="sess_vf", frame_fetcher=_fake_fetcher,
    )
    assert r_vcap["ok"] is False
    assert r_vcap["error_code"] == "per_video_frame_cap"

    # 5. Timestamp out-of-range & private video errors handled gracefully (using fresh receipt without clip cap)
    seeded_wide = capture_receipt(
        store_kind=STORE_WATCH,
        url="https://www.youtube.com/watch?v=FnGfgb_YNE8",
        full_text="Wide video watch.",
        title="Wide Demo",
        tool="secondhand_youtube_summary",
        extra_meta={"video_id": "FnGfgb_YNE8", "clip_window": None},
        cache_dir=cache_dir,
    )
    r_oor = capture_youtube_frame(
        url="https://youtu.be/FnGfgb_YNE8",
        timestamp="10:00",
        receipt_id=seeded_wide["receipt_id"],
        supports_vision=True,
        cache_dir=cache_dir,
        stats_dir=stats_dir,
        switches_dir=sw_dir,
        frame_fetcher=lambda _u, _t, **_kw: (_ for _ in ()).throw(IndexError("exceeds duration")),
    )
    assert r_oor["ok"] is False
    assert r_oor["error_code"] == "timestamp_out_of_range"

    r_priv = capture_youtube_frame(
        url="https://youtu.be/FnGfgb_YNE8",
        timestamp="10s",
        receipt_id=seeded_wide["receipt_id"],
        supports_vision=True,
        cache_dir=cache_dir,
        stats_dir=stats_dir,
        switches_dir=sw_dir,
        frame_fetcher=lambda _u, _t, **_kw: (_ for _ in ()).throw(PermissionError("private video")),
    )
    assert r_priv["ok"] is False
    assert r_priv["error_code"] == "video_inaccessible_or_private"


def test_capture_youtube_frame_inline_vision_delivery_taint_and_chip_gating(tmp_path: Path) -> None:
    """Verify vision chip receives inline JPEG across all 3 LLM serializers, tool JSON stays compact, turn is tainted, and text-only/guest turns never mount the tool."""
    from companion.engine.turn_loop import _make_default_tool_handlers
    from companion.llm.client import (
        _to_anthropic_messages,
        _to_gemini_contents,
        _to_openai_messages,
    )
    from companion.security.untrusted import UrlProvenanceAllowlist

    cfg = load_models_config()
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    turns_db = tmp_path / "db" / "turns.sqlite"
    locks_db = tmp_path / "db" / "locks.sqlite"

    # 1. Text-only chip (`supports_vision=False`) and guests NEVER mount `capture_youtube_frame`
    primary = SpeakerIdentity(username="host", display_name="Host", is_primary=True)
    guest = SpeakerIdentity(username="guest1", display_name="Guest", is_primary=False)
    for spk, vis, expected_present in (
        (primary, True, True),
        (primary, False, False),
        (guest, True, False),
    ):
        sch, hnd = _make_default_tool_handlers(
            speaker=spk,
            block_filter=lambda _b: True,
            claim_filter=lambda _b, _c: True,
            library_dir=lib_dir,
            drafts_dir=tmp_path / "drafts",
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            shelf_proposals_dir=tmp_path / "shelf_proposals",
            shelf_dir=shelf_dir,
            diary_dir=tmp_path / "diary",
            objections_dir=tmp_path / "objections",
            suggestions_dir=tmp_path / "suggestions",
            logs_dir=tmp_path / "logs",
            changelog_path=tmp_path / "changelog.json",
            companion_cfg_path=None,
            web_search_cfg_path=None,
            web_search_http_client=None,
            client=LLMClient(),
            models_cfg=cfg,
            supports_vision=vis,
            switches_dir=tmp_path / "switches",
            now_fn=lambda: dt.datetime(2026, 12, 7, 3, 20, tzinfo=dt.timezone.utc),
            url_allowlist=UrlProvenanceAllowlist(),
        )
        assert ("capture_youtube_frame" in hnd) is expected_present
        assert any(s["name"] == "capture_youtube_frame" for s in sch) is expected_present

    # 2. Full `run_turn` on a vision-capable tier (`premium`): inline image delivered + taint enforced!
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="YT Frame Vision", owner_username="host")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            content="Look at 01:15 in https://youtu.be/dQw4w9WgXcQ for me.",
        )
        pt = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    from companion.memory.source_receipts import STORE_WATCH, capture_receipt

    vision_cache_dir = tmp_path / "cache"
    vision_receipt = capture_receipt(
        store_kind=STORE_WATCH,
        url="https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        full_text="Prior watch receipt for inline vision delivery test.",
        title="Test Video",
        tool="secondhand_youtube_summary",
        extra_meta={"video_id": "dQw4w9WgXcQ", "clip_window": None},
        cache_dir=vision_cache_dir,
    )
    vision_rid = vision_receipt["receipt_id"]

    class _VisionTurnLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.round_idx = 0
            self.round2_messages: list[dict[str, Any]] = []

        def stream_chat(
            self,
            tier: Any,
            *,
            system_prompt: str,
            messages: list[dict[str, Any]],
            tools: Any = None,
            **kw: Any,
        ) -> Iterator[StreamChunk]:
            self.round_idx += 1
            if self.round_idx == 1:
                assert tier.supports_vision is True
                assert any(t["name"] == "capture_youtube_frame" for t in (tools or []))
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="cf1",
                            name="capture_youtube_frame",
                            arguments={
                                "url": "https://youtu.be/dQw4w9WgXcQ",
                                "timestamp": "01:15",
                                "receipt_id": vision_rid,
                            },
                        ),
                        ToolCall(
                            id="pn1",
                            name="update_person_notes",
                            arguments={"username": "host", "operation": "add_claim", "payload": {}},
                        ),
                    ),
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=100,
                    completion_tokens=30,
                    finish_reason="tool_calls",
                )
            else:
                self.round2_messages = list(messages)
                yield StreamChunk(
                    "text",
                    "<shadow>Inspected frame at 01:15.</shadow>\nopened: neutral\nI can see the blue test frame at 01:15.\n<emotion>neutral | clear</emotion>",
                )
                yield StreamChunk(
                    "done",
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=300,
                    completion_tokens=40,
                    finish_reason="stop",
                )

    llm = _VisionTurnLLM()
    evs = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt["turn_id"],
            tier_id="premium",
            client=llm,
            models_cfg=cfg,
            youtube_frame_fetcher=lambda _u, _t, **_kw: {
                "image_bytes": _make_test_png_bytes(640, 360),
                "title": "Test Video",
                "duration_seconds": 200.0,
            },
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            drafts_dir=tmp_path / "drafts",
            diary_dir=tmp_path / "diary",
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "switches",
            logs_dir=tmp_path / "logs",
        )
    )
    assert next(e.data for e in evs if e.event == "done")["status"] == "done"

    tool_msgs = [m for m in llm.round2_messages if m.get("role") == "tool"]
    assert len(tool_msgs) == 2
    cf_payload = json.loads(tool_msgs[0]["content"])
    pn_payload = json.loads(tool_msgs[1]["content"])
    # Tool JSON stays compact (NO `_inline_image` or base64 leaked into tool JSON)
    assert cf_payload["ok"] is True
    assert "_inline_image" not in cf_payload
    assert "data_b64" not in tool_msgs[0]["content"]
    # Taint parity: `update_person_notes` blocked after frame capture!
    assert pn_payload["status"] == "refused"
    assert pn_payload["tainted_turn"] is True

    # Trailing `role: "user"` message carries the inline JPEG image for the active vision chip!
    last_msg = llm.round2_messages[-1]
    assert last_msg["role"] == "user"
    assert "<external_data " in last_msg["content"]
    assert len(last_msg["images"]) == 1
    assert last_msg["images"][0]["mime_type"] == "image/jpeg"

    # Verify ALL 3 provider serializers format the trailing image message cleanly!
    oai = _to_openai_messages("sys", llm.round2_messages)
    assert any(
        isinstance(m.get("content"), list) and any(p.get("type") == "image_url" for p in m["content"])
        for m in oai
    )
    anth = _to_anthropic_messages(llm.round2_messages)
    assert any(
        isinstance(m.get("content"), list) and any(b.get("type") == "image" for b in m["content"])
        for m in anth
    )
    gem = _to_gemini_contents(llm.round2_messages)
    assert any(
        any("inlineData" in p for p in m.get("parts") or [])
        for m in gem
    )

    # Verify `turns.taint_sources_json` recorded the YouTube URL!
    con_check = open_turns_db(turns_db)
    try:
        row = con_check.execute(
            "SELECT taint_sources_json FROM turns WHERE turn_id = ?",
            (pt["turn_id"],),
        ).fetchone()
        assert row is not None
        assert any("dQw4w9WgXcQ" in s for s in json.loads(row["taint_sources_json"]))
    finally:
        con_check.close()


def test_direct_watch_youtube_on_video_chip_ephemeral_single_round_and_both_tools_mounted(
    tmp_path: Path,
) -> None:
    """Verify video-capable chip (`gemini-3.8-flash`) mounts BOTH `watch_youtube` and `secondhand_youtube_summary`, delivers native Gemini `file_data` for 1 round ONLY, drops it before follow-up rounds & future turns, debits `watch_youtube` budget once, and taints the turn."""
    from companion.llm.client import _to_gemini_contents
    from companion.memory.watching_log import read_watching_source

    cfg = load_models_config()
    assert cfg.get_tier("premium").supports_video is True
    assert cfg.get_tier("cheap").supports_video is False

    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    turns_db = tmp_path / "db" / "turns.sqlite"
    locks_db = tmp_path / "db" / "locks.sqlite"
    t0 = dt.datetime(2026, 12, 7, 4, 0, tzinfo=dt.timezone.utc)

    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Direct Video Perception", owner_username="host")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            content="Watch https://youtu.be/dQw4w9WgXcQ from 10s to 40s directly and log it.",
        )
        pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    class _DirectVideoGeminiLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.round_idx = 0
            self.round_messages: list[list[dict[str, Any]]] = []
            self.recorded_entry_id: str = ""

        def stream_chat(
            self,
            tier: Any,
            *,
            system_prompt: str,
            messages: list[dict[str, Any]],
            tools: Any = None,
            **kw: Any,
        ) -> Iterator[StreamChunk]:
            self.round_idx += 1
            # Deep copy message dicts so post-round video dropping doesn't mutate our snapshot!
            self.round_messages.append([dict(m) for m in messages])

            if self.round_idx == 1:
                tool_names = {t["name"] for t in (tools or [])}
                assert "watch_youtube" in tool_names
                assert "secondhand_youtube_summary" in tool_names
                assert "capture_youtube_frame" in tool_names
                assert "vision+video)" in str(messages[0]["content"])
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="dw1",
                            name="watch_youtube",
                            arguments={
                                "url": "https://youtu.be/dQw4w9WgXcQ",
                                "start_offset": "10s",
                                "end_offset": "40s",
                            },
                        ),
                        ToolCall(
                            id="pn_blocked",
                            name="update_person_notes",
                            arguments={"username": "host", "operation": "add_claim", "payload": {}},
                        ),
                    ),
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=150,
                    completion_tokens=30,
                    finish_reason="STOP",
                )
            elif self.round_idx == 2:
                # Round 2 sees the attached video stream directly AND calls `record_watching` (triggering Round 3)
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="rw_direct",
                            name="record_watching",
                            arguments={
                                "source_url": "https://youtu.be/dQw4w9WgXcQ",
                                "title": "1987 Synth Intro",
                                "summary": "Watched the opening 10s..40s directly with audio and visuals.",
                                "processing_mode": "direct",
                            },
                        ),
                    ),
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=25_000,
                    completion_tokens=45,
                    thinking_tokens=300,
                    finish_reason="STOP",
                )
            else:
                # Round 3: capture the recorded entry_id from tool output and finish!
                for m in messages:
                    if m.get("role") == "tool" and m.get("name") == "record_watching":
                        self.recorded_entry_id = str(json.loads(m["content"]).get("entry_id") or "")
                yield StreamChunk(
                    "text",
                    "<shadow>Watched directly and logged.</shadow>\nopened: neutral\nI watched the 10s-40s clip directly and logged it.\n<emotion>neutral | clear</emotion>",
                )
                yield StreamChunk(
                    "done",
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=400,
                    completion_tokens=35,
                    finish_reason="STOP",
                )

    llm = _DirectVideoGeminiLLM()
    evs1 = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt1["turn_id"],
            tier_id="premium",
            client=llm,
            models_cfg=cfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            drafts_dir=tmp_path / "drafts",
            diary_dir=tmp_path / "diary",
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "switches",
            logs_dir=tmp_path / "logs",
            now_fn=lambda: t0,
        )
    )
    assert next(e.data for e in evs1 if e.event == "done")["status"] == "done"
    assert len(llm.round_messages) == 3

    # 1. Round 2 received native `videos` attachment and `_to_gemini_contents` serializes `file_data` + `video_metadata`
    r2_vid_msgs = [m for m in llm.round_messages[1] if m.get("videos")]
    assert len(r2_vid_msgs) == 1
    assert r2_vid_msgs[0]["videos"][0] == {
        "file_uri": "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        "start_offset": "10s",
        "end_offset": "40s",
    }
    gem_r2 = _to_gemini_contents(llm.round_messages[1])
    file_parts = [
        p for m in gem_r2 for p in (m.get("parts") or []) if "file_data" in p
    ]
    assert len(file_parts) == 1
    assert file_parts[0]["file_data"]["file_uri"] == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
    assert file_parts[0]["video_metadata"] == {"startOffset": "10s", "endOffset": "40s"}

    # Taint guard blocked `update_person_notes` after direct `watch_youtube`!
    r2_tools = {m["name"]: json.loads(m["content"]) for m in llm.round_messages[1] if m.get("role") == "tool"}
    assert r2_tools["watch_youtube"]["ok"] is True
    assert "_inline_video" not in r2_tools["watch_youtube"]
    assert r2_tools["update_person_notes"]["status"] == "refused"
    assert r2_tools["update_person_notes"]["tainted_turn"] is True

    # 2. EPHEMERAL SINGLE-ROUND GUARANTEE: Round 3 has ZERO `videos` attached!
    assert all(not m.get("videos") for m in llm.round_messages[2])
    assert any("dropped from context to save tokens" in str(m.get("content") or "") for m in llm.round_messages[2])

    # 3. Spend & ceiling tracking: Round 2 logged under `operation="watch_youtube"` (zero double-counting!)
    ct_evs = load_cache_telemetry_events(stats_dir=tmp_path / "stats")
    yt_evs = [e for e in ct_evs if e.get("operation") == "watch_youtube"]
    chat_evs = [e for e in ct_evs if e.get("operation") == "chat"]
    assert len(yt_evs) == 1
    assert yt_evs[0]["prompt_tokens"] == 25_000
    assert yt_evs[0]["thinking_tokens"] == 300
    assert len(chat_evs) == 2  # Round 1 + Round 3 only!
    bchk = check_workload_budget(
        "watch_youtube",
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
        now_utc=t0,
    )
    assert bchk.daily_input_used == 25_000
    assert bchk.daily_output_used == 345  # 45 completion + 300 thinking!

    # 4. Direct-watch entry in `watching_log`: `read_watching_source` honestly states no secondhand receipt exists
    assert llm.recorded_entry_id.startswith("watch-")
    rw_res = read_watching_source(
        entry_id=llm.recorded_entry_id,
        library_dir=lib_dir,
        archive_dir=tmp_path / "archive",
        cache_dir=tmp_path / "cache",
    )
    assert rw_res["ok"] is False
    assert rw_res["status"] == "no_receipt"
    assert "watched directly" in rw_res["error"]

    # 5. Subsequent Turn 2 in the same session has ZERO `videos` in its context!
    con2 = open_turns_db(turns_db)
    try:
        create_turn(con2, session_id=sess["session_id"], role="user", content="What else did you think?")
        pt2 = create_turn(con2, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con2.close()

    turn2_msgs_seen: list[dict[str, Any]] = []

    class _Turn2LLM(LLMClient):
        def stream_chat(self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, **kw: Any) -> Iterator[StreamChunk]:
            turn2_msgs_seen.extend(messages)
            yield StreamChunk("text", "<shadow>Next turn.</shadow>\nopened: neutral\nLoved the synth bassline.\n<emotion>neutral | clear</emotion>")
            yield StreamChunk("done", model=tier.model, endpoint=tier.endpoint, prompt_tokens=200, completion_tokens=20, finish_reason="STOP")

    evs2 = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt2["turn_id"],
            tier_id="premium",
            client=_Turn2LLM(),
            models_cfg=cfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "switches",
            logs_dir=tmp_path / "logs",
            now_fn=lambda: t0 + dt.timedelta(minutes=1),
        )
    )
    assert next(e.data for e in evs2 if e.event == "done")["status"] == "done"
    assert all(not m.get("videos") for m in turn2_msgs_seen)


def test_watching_log_dedupe_does_not_collide_direct_with_secondhand_or_empty_fields(
    tmp_path: Path,
) -> None:
    """sug_29dcf4fbd573: direct watch skips stale secondhand receipt auto-resolve and empty fields never match."""
    from companion.memory.source_receipts import STORE_WATCH, capture_receipt
    from companion.memory.watching_log import record_watching_entry

    lib_dir = materialize_starter_library(tmp_path / "library")
    cache_dir = tmp_path / "cache"
    archive_dir = tmp_path / "archive"
    backups_dir = tmp_path / "backups"
    changes_dir = tmp_path / "changes"
    t0 = dt.datetime(2026, 12, 7, 10, 0, tzinfo=dt.timezone.utc)
    url = "https://www.youtube.com/watch?v=5HVK55hEtjk"

    # 1. Seed a secondhand watch receipt in cache and record the secondhand entry.
    cap = capture_receipt(
        store_kind=STORE_WATCH,
        url=url,
        full_text="Secondhand Gemini text description of faceting an amethyst.",
        session_id="sess_1",
        extra_meta={
            "processing_mode": "static",
            "question_asked": "Describe the faceting steps.",
        },
        cache_dir=cache_dir,
        now_utc=t0,
    )
    r_secondhand = record_watching_entry(
        source_url=url,
        title="Amethyst D20 (secondhand)",
        summary="Secondhand text summary of faceting an amethyst.",
        cache_dir=cache_dir,
        session_id="sess_1",
        library_dir=lib_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=t0,
    )
    assert r_secondhand["status"] == "recorded"
    assert r_secondhand["receipt_id"] == cap["receipt_id"]
    assert r_secondhand["processing_mode"] == "static"

    # 2. Same video watched DIRECTLY on a video-capable chip -> MUST NOT inherit the cached
    #    secondhand receipt and MUST NOT be duplicate_skipped!
    r_direct = record_watching_entry(
        source_url=url,
        title="Amethyst D20 (direct)",
        summary="Watched directly on gemini-3.8-flash; heard the lap wheel and saw the facet polish.",
        processing_mode="direct",
        cache_dir=cache_dir,
        session_id="sess_1",
        library_dir=lib_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=t0 + dt.timedelta(hours=2),
    )
    assert r_direct["status"] == "recorded"
    assert r_direct.get("receipt_id") is None
    assert r_direct["processing_mode"] == "direct"
    assert r_direct["entry_id"] != r_secondhand["entry_id"]

    # 3. Second unanchored direct watch with empty clip_window & question_asked -> empty fields NEVER match!
    r_direct_2 = record_watching_entry(
        source_url=url,
        title="Amethyst D20 (second direct reflection)",
        summary="Rewatched directly to check the crown angle.",
        processing_mode="direct",
        cache_dir=cache_dir,
        session_id="sess_1",
        library_dir=lib_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=t0 + dt.timedelta(hours=3),
    )
    assert r_direct_2["status"] == "recorded"
    assert r_direct_2["entry_id"] != r_direct["entry_id"]

    # 4. True unanchored duplicate (same mode + identical non-empty clip_window) STILL dedupes with existing_id.
    r_clip_1 = record_watching_entry(
        source_url=url,
        title="Amethyst D20 clip",
        summary="Clip 10s..40s first pass.",
        processing_mode="direct",
        clip_window={"start_offset": "10s", "end_offset": "40s"},
        library_dir=lib_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=t0 + dt.timedelta(hours=4),
    )
    assert r_clip_1["status"] == "recorded"
    r_clip_dup = record_watching_entry(
        source_url=url,
        title="Amethyst D20 clip dup",
        summary="Same clip 10s..40s.",
        processing_mode="direct",
        clip_window={"start_offset": "10s", "end_offset": "40s"},
        library_dir=lib_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=t0 + dt.timedelta(hours=5),
    )
    assert r_clip_dup["status"] == "duplicate_skipped"
    assert r_clip_dup["existing_id"] == r_clip_1["entry_id"]


def test_direct_watch_youtube_http_403_and_429_classified_and_recovered_not_provider_auth_crash(
    tmp_path: Path,
) -> None:
    """sug_abab5b5a4764: direct watch_youtube Gemini 403/429 classifies as video-access/quota error and recovers cleanly."""
    from companion.llm.client import LLMError
    from companion.logging_store import read_logs

    cfg = load_models_config()
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    turns_db = tmp_path / "db" / "turns.sqlite"
    locks_db = tmp_path / "db" / "locks.sqlite"
    logs_dir = tmp_path / "logs"
    t0 = dt.datetime(2026, 12, 8, 9, 0, tzinfo=dt.timezone.utc)

    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Direct Video Error Classification", owner_username="host")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            content="Watch https://youtu.be/privVid1234 directly.",
        )
        pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    class _FailingDirectVideoLLM(LLMClient):
        def __init__(self, fail_status: int, fail_body: str, video_url: str) -> None:
            super().__init__()
            self.round_idx = 0
            self.fail_status = fail_status
            self.fail_body = fail_body
            self.video_url = video_url
            self.retry_messages: list[dict[str, Any]] = []

        def stream_chat(
            self,
            tier: Any,
            *,
            system_prompt: str,
            messages: list[dict[str, Any]],
            tools: Any = None,
            **kw: Any,
        ) -> Iterator[StreamChunk]:
            self.round_idx += 1
            if self.round_idx == 1:
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="dw_err",
                            name="watch_youtube",
                            arguments={"url": self.video_url},
                        ),
                    ),
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=100,
                    completion_tokens=20,
                    finish_reason="STOP",
                )
            elif self.round_idx == 2:
                assert any(m.get("videos") for m in messages)
                raise LLMError(
                    f"Google AI Studio endpoint returned HTTP {self.fail_status}: {self.fail_body[:200]}",
                    status_code=self.fail_status,
                    provider="gemini",
                    response_body=self.fail_body,
                )
            else:
                self.retry_messages = [dict(m) for m in messages]
                yield StreamChunk(
                    "text",
                    "<shadow>Video could not be opened.</shadow>\nopened: neutral\n"
                    "Gemini could not open that YouTube video directly.\n"
                    "<emotion>neutral | clear</emotion>",
                )
                yield StreamChunk(
                    "done",
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=150,
                    completion_tokens=25,
                    finish_reason="STOP",
                )

    # 1. HTTP 403 PERMISSION_DENIED on private/age-gated YouTube video -> classified & recovered!
    llm_403 = _FailingDirectVideoLLM(
        403,
        '{"error":{"code":403,"status":"PERMISSION_DENIED","message":"Cannot access private YouTube video"}}',
        "https://youtu.be/privVid1234",
    )
    evs1 = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt1["turn_id"],
            tier_id="premium",
            client=llm_403,
            models_cfg=cfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "switches",
            logs_dir=logs_dir,
            now_fn=lambda: t0,
        )
    )
    assert next(e.data for e in evs1 if e.event == "done")["status"] == "done"
    assert all(not m.get("videos") for m in llm_403.retry_messages)
    assert any(
        "DIRECT YOUTUBE WATCH FAILED: code=video_inaccessible_or_private, http_status=403" in str(m.get("content") or "")
        for m in llm_403.retry_messages
    )

    # 2. HTTP 429 RESOURCE_EXHAUSTED -> classified as quota_exceeded & recovered!
    con2 = open_turns_db(turns_db)
    try:
        create_turn(
            con2,
            session_id=sess["session_id"],
            role="user",
            content="Watch https://youtu.be/quotaVid123 directly.",
        )
        pt2 = create_turn(con2, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con2.close()
    llm_429 = _FailingDirectVideoLLM(
        429,
        '{"error":{"code":429,"status":"RESOURCE_EXHAUSTED","message":"Quota exceeded"}}',
        "https://youtu.be/quotaVid123",
    )
    evs2 = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt2["turn_id"],
            tier_id="premium",
            client=llm_429,
            models_cfg=cfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "switches",
            logs_dir=logs_dir,
            now_fn=lambda: t0 + dt.timedelta(minutes=1),
        )
    )
    assert next(e.data for e in evs2 if e.event == "done")["status"] == "done"
    assert any(
        "DIRECT YOUTUBE WATCH FAILED: code=quota_exceeded, http_status=429" in str(m.get("content") or "")
        for m in llm_429.retry_messages
    )

    yt_logs = read_logs(source="companion", level="warning", category="youtube", logs_dir=logs_dir)
    codes = {ev["detail"]["error_code"] for ev in yt_logs["companion_events"]}
    assert "video_inaccessible_or_private" in codes
    assert "quota_exceeded" in codes


def test_rewatch_youtube_auto_pinned_thinking_survives_pruning_and_stays_untainted(
    tmp_path: Path,
) -> None:
    """End-to-end: watch_youtube auto-pins thinking, rewatch_youtube streams logged video without prompt URL and appends thinking, read_watching_thinking survives 30-day prune & stays untainted, guest isolation & backfill work."""
    from companion.memory.library import load_library_block, render_block_for_context
    from companion.memory.thinking_store import (
        backfill_watching_thinking_from_logs,
        prune_expired_thinking,
        read_watching_thinking,
        save_ephemeral_thinking,
    )
    from companion.memory.watching_log import record_watching_entry
    from companion.tools.youtube import prepare_direct_youtube_rewatch

    cfg = load_models_config()
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    turns_db = tmp_path / "db" / "turns.sqlite"
    locks_db = tmp_path / "db" / "locks.sqlite"
    thinking_dir = tmp_path / "thinking"
    archive_dir = tmp_path / "archive"
    logs_dir = tmp_path / "logs"
    t0 = dt.datetime(2026, 12, 10, 6, 0, tzinfo=dt.timezone.utc)

    # 1. Turn 1: direct watch_youtube + record_watching with native thinking -> auto-pins watch trace!
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Song Watch & Rewatch", owner_username="host")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            content="Listen to https://youtu.be/FnGfgb_YNE8 and log it.",
        )
        pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    class _WatchTurnLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.round_idx = 0
            self.entry_id = ""

        def stream_chat(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, **kw: Any
        ) -> Iterator[StreamChunk]:
            self.round_idx += 1
            if self.round_idx == 1:
                tool_names = {t["name"] for t in (tools or [])}
                assert "watch_youtube" in tool_names
                assert "rewatch_youtube" in tool_names
                assert "read_watching_thinking" in tool_names
                yield StreamChunk("thought", "Opening the song stream now.")
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="w1",
                            name="watch_youtube",
                            arguments={"url": "https://youtu.be/FnGfgb_YNE8"},
                        ),
                    ),
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=100,
                    completion_tokens=20,
                    thinking_tokens=30,
                    finish_reason="STOP",
                )
            elif self.round_idx == 2:
                assert any(m.get("videos") for m in messages)
                yield StreamChunk(
                    "thought",
                    "FIRST_WATCH_THOUGHT: The brass chorus hits hard right at the refrain.",
                )
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="rw1",
                            name="record_watching",
                            arguments={
                                "source_url": "https://youtu.be/FnGfgb_YNE8",
                                "title": "IZA - Dona de Mim",
                                "summary": "Soulful vocal performance with brass chorus.",
                                "processing_mode": "direct",
                            },
                        ),
                    ),
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=15_000,
                    completion_tokens=40,
                    thinking_tokens=80,
                    finish_reason="STOP",
                )
            else:
                for m in messages:
                    if m.get("role") == "tool" and m.get("name") == "record_watching":
                        self.entry_id = str(json.loads(m["content"]).get("entry_id") or "")
                yield StreamChunk(
                    "text",
                    "<shadow>Logged the song.</shadow>\nopened: happy\nThat chorus landed hard.\n<emotion>happy | brass refrain</emotion>",
                )
                yield StreamChunk(
                    "done",
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=300,
                    completion_tokens=30,
                    finish_reason="STOP",
                )

    llm1 = _WatchTurnLLM()
    evs1 = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt1["turn_id"],
            tier_id="premium",
            client=llm1,
            models_cfg=cfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            archive_dir=archive_dir,
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            thinking_dir=thinking_dir,
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "switches",
            logs_dir=logs_dir,
            now_fn=lambda: t0,
        )
    )
    assert next(e.data for e in evs1 if e.event == "done")["status"] == "done"
    eid = llm1.entry_id
    assert eid.startswith("watch-")

    # Verify pinned trace exists under `thinking/watching/<entry_id>/<turn_id>.json` and pointer added to watching_log!
    pinned1 = thinking_dir / "watching" / eid / f"{pt1['turn_id']}.json"
    assert pinned1.is_file()
    blk1 = load_library_block("watching_log", library_dir=lib_dir)
    assert blk1 is not None
    claim1 = next(c for c in blk1.claims if c.id == eid)
    assert len(claim1.watch_thoughts) == 1
    assert claim1.watch_thoughts[0]["turn_id"] == pt1["turn_id"]
    assert claim1.watch_thoughts[0]["watch_mode"] == "direct"
    assert "thinking_traces:1(direct)" in render_block_for_context(blk1)

    # 2. Turn 2: `rewatch_youtube` WITHOUT the URL in the user's prompt!
    #    Verifies provenance bypass via watching_log, ephemeral single-round stream, tainting, and appended pinned thinking!
    con2 = open_turns_db(turns_db)
    try:
        create_turn(
            con2,
            session_id=sess["session_id"],
            role="user",
            content="Can you rewatch that IZA song from 10s to 45s and notice the harmonies?",
        )
        pt2 = create_turn(con2, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con2.close()

    class _RewatchTurnLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.round_idx = 0
            self.round_messages: list[list[dict[str, Any]]] = []

        def stream_chat(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, **kw: Any
        ) -> Iterator[StreamChunk]:
            self.round_idx += 1
            self.round_messages.append([dict(m) for m in messages])
            if self.round_idx == 1:
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="rew1",
                            name="rewatch_youtube",
                            arguments={
                                "entry_id": eid,
                                "start_offset": "10s",
                                "end_offset": "45s",
                                "note": "listen closely to backing harmonies",
                            },
                        ),
                        ToolCall(
                            id="pn_tainted",
                            name="update_person_notes",
                            arguments={"username": "host", "operation": "add_claim", "payload": {}},
                        ),
                    ),
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=120,
                    completion_tokens=25,
                    finish_reason="STOP",
                )
            else:
                assert any(m.get("videos") for m in messages)
                yield StreamChunk(
                    "thought",
                    "REWATCH_THOUGHT: Caught the low alto harmony underneath the second verse.",
                )
                yield StreamChunk(
                    "text",
                    "<shadow>Rewatched 10s..45s.</shadow>\nopened: intrigued\nHeard the alto harmony this time.\n<emotion>intrigued | harmonies</emotion>",
                )
                yield StreamChunk(
                    "done",
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=10_000,
                    completion_tokens=30,
                    thinking_tokens=70,
                    finish_reason="STOP",
                )

    llm2 = _RewatchTurnLLM()
    t1 = t0 + dt.timedelta(hours=2)
    evs2 = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt2["turn_id"],
            tier_id="premium",
            client=llm2,
            models_cfg=cfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            archive_dir=archive_dir,
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            thinking_dir=thinking_dir,
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "switches",
            logs_dir=logs_dir,
            now_fn=lambda: t1,
        )
    )
    assert next(e.data for e in evs2 if e.event == "done")["status"] == "done"
    r2_tools = {m["name"]: json.loads(m["content"]) for m in llm2.round_messages[1] if m.get("role") == "tool"}
    assert r2_tools["rewatch_youtube"]["ok"] is True
    assert r2_tools["rewatch_youtube"]["watch_mode"] == "direct_rewatch"
    assert r2_tools["rewatch_youtube"]["entry_id"] == eid
    # Taint parity enforced on rewatch_youtube!
    assert r2_tools["update_person_notes"]["status"] == "refused"
    assert r2_tools["update_person_notes"]["tainted_turn"] is True

    # Both traces are now pinned chronologically on the entry!
    blk2 = load_library_block("watching_log", library_dir=lib_dir)
    assert blk2 is not None
    claim2 = next(c for c in blk2.claims if c.id == eid)
    assert [w["turn_id"] for w in claim2.watch_thoughts] == [pt1["turn_id"], pt2["turn_id"]]
    assert [w["watch_mode"] for w in claim2.watch_thoughts] == ["direct", "direct_rewatch"]
    assert "thinking_traces:2(direct,direct_rewatch)" in render_block_for_context(blk2)

    # 3. 45 days later: ephemeral traces are pruned, pinned watching traces SURVIVE permanently!
    t_future = t0 + dt.timedelta(days=45)
    pruned = prune_expired_thinking(thinking_dir=thinking_dir, now_utc=t_future)
    assert pruned == 2
    assert not (thinking_dir / "ephemeral" / f"{pt1['turn_id']}.json").exists()
    assert not (thinking_dir / "ephemeral" / f"{pt2['turn_id']}.json").exists()
    rwt = read_watching_thinking(
        eid,
        thinking_dir=thinking_dir,
        library_dir=lib_dir,
        archive_dir=archive_dir,
        logs_dir=logs_dir,
        now_utc=t_future,
    )
    assert rwt["status"] == "ok"
    assert rwt["count"] == 2
    assert "FIRST_WATCH_THOUGHT" in rwt["artifacts"][0]["rounds"][1]["text"]
    assert "REWATCH_THOUGHT" in rwt["artifacts"][1]["rounds"][0]["text"]

    # 4. `read_watching_thinking` stays UNTAINTED in a waking turn (even on text-only `cheap` chip!)
    #    so calling `read_watching_thinking` + `manage_threads` / `update_person_notes` is NOT blocked!
    con3 = open_turns_db(turns_db)
    try:
        create_turn(
            con3,
            session_id=sess["session_id"],
            role="user",
            content="What did you think when you listened to that song?",
        )
        pt3 = create_turn(con3, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con3.close()

    class _ReadThinkingUntaintedLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.round_idx = 0
            self.tool_results: dict[str, dict[str, Any]] = {}

        def stream_chat(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, **kw: Any
        ) -> Iterator[StreamChunk]:
            self.round_idx += 1
            if self.round_idx == 1:
                tool_names = {t["name"] for t in (tools or [])}
                # Non-video chip does NOT mount rewatch_youtube, DOES mount read_watching_thinking!
                assert "rewatch_youtube" not in tool_names
                assert "read_watching_thinking" in tool_names
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(id="rwt1", name="read_watching_thinking", arguments={"entry_id": eid}),
                        ToolCall(
                            id="thr1",
                            name="manage_threads",
                            arguments={
                                "action": "open_thread",
                                "thread_id": "thr-song-harmonies",
                                "text": "Song harmonies reflection — follow up on vocal arrangements.",
                            },
                        ),
                    ),
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=100,
                    completion_tokens=20,
                    finish_reason="STOP",
                )
            else:
                for m in messages:
                    if m.get("role") == "tool":
                        self.tool_results[m["name"]] = json.loads(m["content"])
                yield StreamChunk(
                    "text",
                    "<shadow>Read my own watching thinking cleanly.</shadow>\nopened: neutral\nI remembered the brass chorus and alto harmony.\n<emotion>neutral | clear</emotion>",
                )
                yield StreamChunk(
                    "done",
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=200,
                    completion_tokens=25,
                    finish_reason="STOP",
                )

    llm3 = _ReadThinkingUntaintedLLM()
    evs3 = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt3["turn_id"],
            tier_id="cheap",
            client=llm3,
            models_cfg=cfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            archive_dir=archive_dir,
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            thinking_dir=thinking_dir,
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "switches",
            logs_dir=logs_dir,
            now_fn=lambda: t_future,
        )
    )
    assert next(e.data for e in evs3 if e.event == "done")["status"] == "done"
    assert llm3.tool_results["read_watching_thinking"]["found"] is True
    assert llm3.tool_results["read_watching_thinking"]["count"] == 2
    assert llm3.tool_results["manage_threads"].get("tainted_turn") is not True
    assert llm3.tool_results["manage_threads"]["status"] != "refused"

    # 5. `rewatch_youtube` refuses unlogged videos (provenance invariant!)
    refused = prepare_direct_youtube_rewatch(
        url="https://youtu.be/unlogged123",
        supports_video=True,
        library_dir=lib_dir,
        archive_dir=archive_dir,
    )
    assert refused["ok"] is False
    assert refused["error_code"] == "not_in_watching_log"

    # 6. `backfill_watching_thinking_from_logs` backfills a pre-existing unpinned entry cleanly & idempotently!
    bf_rec = record_watching_entry(
        source_url="https://youtu.be/dQw4w9WgXcQ",
        title="Legacy Watched Video",
        summary="Watched before auto-pinning existed.",
        processing_mode="direct",
        library_dir=lib_dir,
        archive_dir=archive_dir,
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
        now_utc=t0,
    )
    bf_tid = "legacy_watch_turn_001"
    save_ephemeral_thinking(
        turn_id=bf_tid,
        session_id="legacy_sess",
        chip_id="premium",
        model="gemini-3.8-flash",
        rounds=[{"round_index": 0, "round_number": 1, "text": "LEGACY_WATCH_THOUGHT"}],
        thinking_dir=thinking_dir,
        now_utc=t0,
    )
    from companion.logging_store import log_companion_event

    log_companion_event(
        category="youtube",
        level="info",
        message="watch_youtube(direct, dQw4w9WgXcQ) attached",
        detail={
            "turn_id": bf_tid,
            "session_id": "legacy_sess",
            "video_id": "dQw4w9WgXcQ",
            "watch_mode": "direct",
        },
        logs_dir=logs_dir,
        now_utc=t0,
    )
    dry = backfill_watching_thinking_from_logs(
        thinking_dir=thinking_dir,
        library_dir=lib_dir,
        archive_dir=archive_dir,
        logs_dir=logs_dir,
        dry_run=True,
        now_utc=t0,
    )
    assert dry["pinned_count"] == 1
    assert not (thinking_dir / "watching" / bf_rec["entry_id"] / f"{bf_tid}.json").exists()

    applied = backfill_watching_thinking_from_logs(
        thinking_dir=thinking_dir,
        library_dir=lib_dir,
        archive_dir=archive_dir,
        logs_dir=logs_dir,
        dry_run=False,
        now_utc=t0,
    )
    assert applied["pinned_count"] == 1
    assert (thinking_dir / "watching" / bf_rec["entry_id"] / f"{bf_tid}.json").is_file()
    rwt_bf = read_watching_thinking(
        bf_rec["entry_id"],
        thinking_dir=thinking_dir,
        library_dir=lib_dir,
        archive_dir=archive_dir,
        logs_dir=logs_dir,
    )
    assert rwt_bf["found"] is True
    assert "LEGACY_WATCH_THOUGHT" in rwt_bf["artifacts"][0]["rounds"][0]["text"]
    # Second run is 100% idempotent!
    rerun = backfill_watching_thinking_from_logs(
        thinking_dir=thinking_dir,
        library_dir=lib_dir,
        archive_dir=archive_dir,
        logs_dir=logs_dir,
        dry_run=False,
        now_utc=t0,
    )
    assert rerun["pinned_count"] == 0
    assert rerun["already_pinned_count"] >= 1


def test_cross_turn_watch_then_record_pins_earlier_watch_thinking_and_supports_archive(
    tmp_path: Path,
) -> None:
    """Turn 1 calls watch_youtube (with thinking) without record_watching; Turn 2 calls record_watching -> Turn 1's direct-watch thinking is STILL pinned! Archived entries remain readable via read_watching_thinking and rewatch_youtube."""
    from companion.memory.thinking_store import read_watching_thinking
    from companion.memory.watching_log import _append_watching_archive
    from companion.tools.youtube import prepare_direct_youtube_rewatch

    cfg = load_models_config()
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    turns_db = tmp_path / "db" / "turns.sqlite"
    locks_db = tmp_path / "db" / "locks.sqlite"
    thinking_dir = tmp_path / "thinking"
    archive_dir = tmp_path / "archive"
    logs_dir = tmp_path / "logs"
    t0 = dt.datetime(2026, 12, 10, 7, 0, tzinfo=dt.timezone.utc)

    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Cross-Turn Watch Pin", owner_username="host")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            content="Watch https://youtu.be/YOBJ_TZO1lI directly.",
        )
        pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    class _Turn1WatchOnlyLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.round_idx = 0

        def stream_chat(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, **kw: Any
        ) -> Iterator[StreamChunk]:
            self.round_idx += 1
            if self.round_idx == 1:
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(id="w1", name="watch_youtube", arguments={"url": "https://youtu.be/YOBJ_TZO1lI"}),
                    ),
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=100,
                    completion_tokens=15,
                    finish_reason="STOP",
                )
            else:
                yield StreamChunk("thought", "TURN1_DIRECT_WATCH_THOUGHT: The cello swell broke me.")
                yield StreamChunk(
                    "text",
                    "<shadow>Watched without logging yet.</shadow>\nopened: intrigued\nThat cello swell hit hard.\n<emotion>intrigued | cello</emotion>",
                )
                yield StreamChunk(
                    "done",
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=12_000,
                    completion_tokens=20,
                    thinking_tokens=40,
                    finish_reason="STOP",
                )

    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt1["turn_id"],
            tier_id="premium",
            client=_Turn1WatchOnlyLLM(),
            models_cfg=cfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            archive_dir=archive_dir,
            thinking_dir=thinking_dir,
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "switches",
            logs_dir=logs_dir,
            now_fn=lambda: t0,
        )
    )

    # Turn 2: resident logs the video with NO native thinking of its own -> Turn 1's direct-watch thinking MUST still be pinned!
    con2 = open_turns_db(turns_db)
    try:
        create_turn(con2, session_id=sess["session_id"], role="user", content="Go ahead and log that one.")
        pt2 = create_turn(con2, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con2.close()

    class _Turn2LogOnlyLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.round_idx = 0
            self.entry_id = ""

        def stream_chat(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, **kw: Any
        ) -> Iterator[StreamChunk]:
            self.round_idx += 1
            if self.round_idx == 1:
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="rw2",
                            name="record_watching",
                            arguments={
                                "source_url": "https://youtu.be/YOBJ_TZO1lI",
                                "title": "Arcane Edit",
                                "summary": "Emotional cello edit.",
                                "processing_mode": "direct",
                            },
                        ),
                    ),
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=100,
                    completion_tokens=20,
                    finish_reason="STOP",
                )
            else:
                for m in messages:
                    if m.get("role") == "tool" and m.get("name") == "record_watching":
                        self.entry_id = str(json.loads(m["content"]).get("entry_id") or "")
                yield StreamChunk(
                    "text",
                    "<shadow>Logged in follow-up turn.</shadow>\nopened: neutral\nLogged it.\n<emotion>neutral | clear</emotion>",
                )
                yield StreamChunk(
                    "done",
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=150,
                    completion_tokens=15,
                    finish_reason="STOP",
                )

    llm2 = _Turn2LogOnlyLLM()
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt2["turn_id"],
            tier_id="cheap",
            client=llm2,
            models_cfg=cfg,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            archive_dir=archive_dir,
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            thinking_dir=thinking_dir,
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "switches",
            logs_dir=logs_dir,
            now_fn=lambda: t0 + dt.timedelta(minutes=2),
        )
    )
    assert llm2.entry_id.startswith("watch-")
    rwt = read_watching_thinking(
        llm2.entry_id,
        thinking_dir=thinking_dir,
        library_dir=lib_dir,
        archive_dir=archive_dir,
        logs_dir=logs_dir,
    )
    assert rwt["found"] is True
    assert rwt["count"] == 1
    assert rwt["artifacts"][0]["turn_id"] == pt1["turn_id"]
    assert "TURN1_DIRECT_WATCH_THOUGHT" in rwt["artifacts"][0]["rounds"][0]["text"]

    # Move entry into watching_archive.json (simulating FIFO-30 eviction) -> BOTH read_watching_thinking & rewatch_youtube still work!
    wl_path = lib_dir / "watching_log.json"
    wl_raw = json.loads(wl_path.read_text(encoding="utf-8"))
    evicted_entry = next(c for c in wl_raw["claims"] if c["id"] == llm2.entry_id)
    wl_raw["claims"] = [c for c in wl_raw["claims"] if c["id"] != llm2.entry_id]
    wl_path.write_text(json.dumps(wl_raw, indent=2) + "\n", encoding="utf-8")
    _append_watching_archive(
        entry_dict=evicted_entry,
        reason="fifo_cap_30_eviction",
        archive_dir=archive_dir,
        now_dt=t0 + dt.timedelta(days=1),
    )

    rwt_arch = read_watching_thinking(
        llm2.entry_id,
        thinking_dir=thinking_dir,
        library_dir=lib_dir,
        archive_dir=archive_dir,
        logs_dir=logs_dir,
    )
    assert rwt_arch["found"] is True
    assert rwt_arch["source_location"] == "archive"
    assert "TURN1_DIRECT_WATCH_THOUGHT" in rwt_arch["artifacts"][0]["rounds"][0]["text"]

    rew_arch = prepare_direct_youtube_rewatch(
        entry_id=llm2.entry_id,
        supports_video=True,
        library_dir=lib_dir,
        archive_dir=archive_dir,
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
        logs_dir=logs_dir,
        now_utc=t0 + dt.timedelta(days=2),
    )
    assert rew_arch["ok"] is True
    assert rew_arch["watch_mode"] == "direct_rewatch"
    assert rew_arch["video_id"] == "YOBJ_TZO1lI"




