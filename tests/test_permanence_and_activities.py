"""Tests for Phase 09b: Outward Activities (5C-1 & 5C-2), verify_feeds, permanence.py, & pulse."""

from __future__ import annotations

import ast
import datetime as dt
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.permanence import (
    MAX_LEDGER_ENTRIES_PER_CYCLE,
    is_within_active_hours,
    run_permanence_cycle,
)
from companion.engine.pulse import PREMIUM_CAPABLE_PULSE_MODULES, load_pulse_config
from companion.llm.client import CompletionResult, ToolCall
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.tools.browser_session import FakeBrowserBackend
from companion.tools.outward_activities import (
    OUTWARD_ACTIVITY_REGISTRY,
    collect_outward_safe_seeds,
    compute_solar_lunar_ephemeris,
    parse_feed_xml,
    run_feed_reading_activity,
    run_music_study_activity,
    run_serial_reading_activity,
    run_visual_archive_activity,
    update_feed_yield_backoff,
    verify_curated_feeds,
)


def _mock_client(handler_fn: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler_fn), follow_redirects=False)


def _models_cfg() -> ModelsConfig:
    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="test-cheap",
        endpoint="http://localhost:1",
        api_key_env="",
        max_tokens=1024,
        temperature=0.5,
        supports_vision=False,
    )
    return ModelsConfig(
        default_chat_tier="cheap",
        background_jobs={"self_reflection": "cheap"},
        tiers={"cheap": tier},
    )


def _write_shelf_and_cfg(tmp_path: Path) -> tuple[Path, Path, Path]:
    shelf = materialize_starter_shelf(tmp_path / "shelf")
    library = materialize_starter_library(tmp_path / "library")
    cfg = tmp_path / "companion.json"
    cfg.write_text(
        json.dumps(
            {
                "name": "Companion",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "host",
                "primary_display_name": "Host",
            }
        ),
        encoding="utf-8",
    )
    return shelf, library, cfg


def test_feed_reading_xml_parser_verify_zero_items_failure_and_60d_retirement(tmp_path: Path) -> None:
    """Verify RSS/Atom XML parsing, fail-closed verify_curated_feeds on 0 items/HTML,
    Friston 1d->2d->4d->7d yield backoff, and 60-day `silent_60d` dead-feed retirement."""
    rss_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        "<rss version='2.0'><channel><title>Test Feed</title>"
        "<item><title>Alpha Essay</title><link>https://example.org/a</link><description>First item.</description></item>"
        "<item><title>Beta Essay</title><link>https://example.org/b</link><description>Second item.</description></item>"
        "<item><title>Gamma Essay</title><link>https://example.org/c</link><description>Third item.</description></item>"
        "<item><title>Delta Essay</title><link>https://example.org/d</link><description>Fourth item.</description></item>"
        "</channel></rss>"
    )
    empty_rss = '<?xml version="1.0"?><rss version="2.0"><channel><title>Empty</title></channel></rss>'
    html_page = "<!DOCTYPE html><html><body>Not a feed</body></html>"

    def _transport(request: httpx.Request) -> httpx.Response:
        u = str(request.url)
        if u.endswith("/good.xml"):
            return httpx.Response(200, text=rss_xml, headers={"content-type": "application/rss+xml"})
        if u.endswith("/empty.xml"):
            return httpx.Response(200, text=empty_rss, headers={"content-type": "application/rss+xml"})
        return httpx.Response(200, text=html_page, headers={"content-type": "text/html"})

    feeds_cfg = tmp_path / "curated_feeds.json"
    feeds_cfg.write_text(
        json.dumps(
            {
                "dead_feed_retire_after_days": 60,
                "feeds": [
                    {"id": "good", "name": "Good", "url": "https://feeds.example.org/good.xml", "enabled": True},
                    {"id": "empty", "name": "Empty", "url": "https://feeds.example.org/empty.xml", "enabled": True},
                    {"id": "html_bad", "name": "Bad", "url": "https://feeds.example.org/bad.html", "enabled": True},
                ],
            }
        ),
        encoding="utf-8",
    )

    with _mock_client(_transport) as client:
        report = verify_curated_feeds(feeds_cfg_path=feeds_cfg, http_client=client)
        assert report["ok"] is False
        assert report["failed_feeds"] == 2
        by_id = {r["id"]: r for r in report["results"]}
        assert by_id["good"]["ok"] is True and by_id["good"]["item_count"] == 4
        assert by_id["empty"]["ok"] is False and "0 feed items" in by_id["empty"]["error"]
        assert by_id["html_bad"]["ok"] is False

        # Verify serendipity slots >= 3 on feed reading
        lib_dir = materialize_starter_library(tmp_path / "library")
        res = run_feed_reading_activity(
            feeds_cfg_path=feeds_cfg,
            library_dir=lib_dir,
            cache_dir=tmp_path / "cache",
            http_client=client,
            now_utc=dt.datetime(2026, 12, 10, 12, 0, tzinfo=dt.timezone.utc),
        )
        assert res["serendipity_count"] >= 3

    # Verify Friston backoff progression: 3 consecutive zero-yield -> 1d -> 2d -> 4d -> cap 7d
    base_dt = dt.datetime(2026, 12, 1, 12, 0, tzinfo=dt.timezone.utc)
    st: dict[str, Any] = {"last_new_item_utc": "2026-12-01T12:00:00Z"}
    st = update_feed_yield_backoff(st, had_genuine_yield=False, had_new_item=False, now_utc=base_dt + dt.timedelta(days=1))
    assert st["backoff_days"] == 0
    st = update_feed_yield_backoff(st, had_genuine_yield=False, had_new_item=False, now_utc=base_dt + dt.timedelta(days=2))
    assert st["backoff_days"] == 0
    st = update_feed_yield_backoff(st, had_genuine_yield=False, had_new_item=False, now_utc=base_dt + dt.timedelta(days=3))
    assert st["backoff_days"] == 1
    st = update_feed_yield_backoff(st, had_genuine_yield=False, had_new_item=False, now_utc=base_dt + dt.timedelta(days=5))
    assert st["backoff_days"] == 2
    st = update_feed_yield_backoff(st, had_genuine_yield=False, had_new_item=False, now_utc=base_dt + dt.timedelta(days=8))
    assert st["backoff_days"] == 4
    st = update_feed_yield_backoff(st, had_genuine_yield=False, had_new_item=False, now_utc=base_dt + dt.timedelta(days=13))
    assert st["backoff_days"] == 7
    # 60+ days without a new item -> `silent_60d`
    st = update_feed_yield_backoff(st, had_genuine_yield=False, had_new_item=False, now_utc=base_dt + dt.timedelta(days=62))
    assert st["status"] == "silent_60d"


def test_outward_safe_seeds_never_reads_threads_json(tmp_path: Path) -> None:
    lib = materialize_starter_library(tmp_path / "library")
    (lib / "interests.json").write_text(
        json.dumps(
            {
                "id": "interests",
                "summary": "Interests",
                "cross_links": [],
                "claims": [
                    {"id": "i1", "text": "Clockwork automata", "evidence": "READ", "status": "active", "outward_safe": True},
                    {"id": "i2", "text": "PRIVATE_INTEREST_NOT_FLAGGED", "evidence": "TOLD", "status": "active"},
                ],
            }
        ),
        encoding="utf-8",
    )
    (lib / "threads.json").write_text(
        json.dumps(
            {
                "id": "threads",
                "summary": "Threads",
                "cross_links": [],
                "claims": [
                    {"id": "t1", "text": "SECRET_HOST_THREAD", "evidence": "TOLD", "status": "active", "outward_safe": True}
                ],
            }
        ),
        encoding="utf-8",
    )
    seeds = collect_outward_safe_seeds(library_dir=lib, outward_topics_path=tmp_path / "missing.json")
    texts = [s["text"] for s in seeds]
    assert "Clockwork automata" in texts
    assert "PRIVATE_INTEREST_NOT_FLAGGED" not in texts
    assert "SECRET_HOST_THREAD" not in texts


def test_serial_reading_chunks_and_archive_receipt_and_clause_v_activities(tmp_path: Path) -> None:
    book_text = ("Paragraph about typography and alchemy.\n\n") * 120
    with _mock_client(lambda _req: httpx.Response(200, text=book_text)) as client:
        c1 = run_serial_reading_activity(
            book_slug="alchemy-primer",
            book_url="https://www.gutenberg.org/cache/epub/1/pg1.txt",
            cache_dir=tmp_path / "cache",
            archive_dir=tmp_path / "archive",
            http_client=client,
            chunk_chars=3000,
        )
        assert c1["ok"] is True and c1["completed"] is False
        assert "<external_data" in c1["fenced_content"]

        c2 = run_serial_reading_activity(
            book_slug="alchemy-primer",
            cache_dir=tmp_path / "cache",
            archive_dir=tmp_path / "archive",
            http_client=client,
            chunk_chars=5000,
        )
        assert c2["completed"] is True
        assert c2["receipt"] is not None
        assert (tmp_path / "archive" / "reading_shelf_archive.json").is_file()

    # Pure-Python ephemeris sanity check
    eph = compute_solar_lunar_ephemeris(
        dt.datetime(2026, 12, 21, 15, 0, tzinfo=dt.timezone.utc),
        timezone_name="UTC",
    )
    assert 0.0 <= eph["lunar_illumination_pct"] <= 100.0
    assert eph["lunar_phase_name"]

    # Clause V text-only honesty in music_study & vision-gating in visual_archive
    with _mock_client(lambda _req: httpx.Response(200, json={"recordings": [{"id": "mb1", "title": "Nocturne"}]})) as mc:
        mres = run_music_study_activity(query="Nocturne", http_client=mc)
        assert mres["audio_sensory_access"] is False
        assert "NEVER claim to have heard" in mres["clause_v_notice"]

    with _mock_client(lambda _req: httpx.Response(200, json={"data": [{"id": 1, "title": "Nighthawks", "image_id": "abc"}]})) as vc:
        vres = run_visual_archive_activity(query="Nighthawks", supports_vision=False, http_client=vc)
        assert vres["supports_vision"] is False
        assert all(r["image_url"] == "" for r in vres["records"])


def test_permanence_air_gap_active_hours_forced_provenance_and_browser_cleanup(tmp_path: Path) -> None:
    # AST Air-Gap check: permanence.py NEVER imports private readers, house writers, or send/reachout modules
    perm_path = Path(__file__).resolve().parent.parent / "companion" / "engine" / "permanence.py"
    tree = ast.parse(perm_path.read_text(encoding="utf-8"))
    forbidden_syms = {
        "apply_autonomous_library_change",
        "propose_memory_update",
        "promote_draft",
        "update_person_notes",
        "update_emotions_shelf",
        "add_carryover_thought",
        "run_reachout_knock",
        "host_decide_outbound_letter",
    }
    found_syms = {
        n.id if isinstance(n, ast.Name) else alias.name
        for n in ast.walk(tree)
        for alias in (n.names if isinstance(n, ast.ImportFrom) else [None])
        if isinstance(n, ast.Name) or alias is not None
    }
    assert forbidden_syms.isdisjoint(found_syms), f"Permanence air-gap violated: {forbidden_syms & found_syms}"

    shelf_dir, library_dir, comp_cfg = _write_shelf_and_cfg(tmp_path)
    # 03:00 UTC is outside 09:00..23:00 -> 0 calls!
    res_night = run_permanence_cycle(
        trigger="pulse",
        models_cfg=_models_cfg(),
        turns_db_path=tmp_path / "db" / "turns.sqlite",
        locks_db_path=tmp_path / "db" / "locks.sqlite",
        shelf_dir=shelf_dir,
        library_dir=library_dir,
        archive_dir=tmp_path / "archive",
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
        logs_dir=tmp_path / "logs",
        companion_cfg_path=comp_cfg,
        now_fn=lambda: dt.datetime(2026, 12, 12, 3, 0, tzinfo=dt.timezone.utc),
    )
    assert res_night.ran is False
    assert res_night.reason == "outside_active_hours"
    assert res_night.llm_calls == 0

    # Active hour (14:00 UTC): verify forced origin/human_reviewed, cap=2, and finally browser stop/cleanup
    class _ToolCallingLLM:
        def __init__(self) -> None:
            self.step = 0

        def complete(self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None) -> CompletionResult:
            self.step += 1
            if self.step == 1:
                return CompletionResult(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="c1",
                            name="record_reading",
                            arguments={
                                "source_url": "https://example.org/essay-1",
                                "title": "Essay 1",
                                "summary": "Good summary 1.",
                                "share_worthy": True,
                                "origin": "waking_chat",  # MUST be overridden!
                                "human_reviewed": True,  # MUST be overridden!
                            },
                        ),
                        ToolCall(
                            id="c2",
                            name="record_reading",
                            arguments={
                                "source_url": "https://example.org/essay-2",
                                "title": "Essay 2",
                                "summary": "Good summary 2.",
                                "share_worthy": False,
                            },
                        ),
                        ToolCall(
                            id="c3",
                            name="record_reading",
                            arguments={
                                "source_url": "https://example.org/essay-3",
                                "title": "Essay 3 (must hit cap=2)",
                                "summary": "Should be refused.",
                            },
                        ),
                    ),
                    chip_id="cheap",
                    model="test-cheap",
                    endpoint="http://localhost:1",
                    prompt_tokens=100,
                    completion_tokens=40,
                    finish_reason="tool_calls",
                )
            return CompletionResult(
                content='{"decision": "done", "activity": "feed_reading", "note": "Logged two finds."}',
                tool_calls=(),
                chip_id="cheap",
                model="test-cheap",
                endpoint="http://localhost:1",
                prompt_tokens=80,
                completion_tokens=20,
                finish_reason="stop",
            )

    fake_browser = FakeBrowserBackend()
    b_cfg = tmp_path / "browser.json"
    b_cfg.write_text(json.dumps({"enabled": True, "allow_guests": False}), encoding="utf-8")

    res_day = run_permanence_cycle(
        trigger="pulse",
        client=_ToolCallingLLM(),
        models_cfg=_models_cfg(),
        turns_db_path=tmp_path / "db" / "turns.sqlite",
        locks_db_path=tmp_path / "db" / "locks.sqlite",
        vectors_db_path=tmp_path / "db" / "memory_vectors.sqlite",
        shelf_dir=shelf_dir,
        library_dir=library_dir,
        archive_dir=tmp_path / "archive",
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
        browser_cfg_path=b_cfg,
        browser_backend=fake_browser,
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
        logs_dir=tmp_path / "logs",
        companion_cfg_path=comp_cfg,
        now_fn=lambda: dt.datetime(2026, 12, 12, 14, 0, tzinfo=dt.timezone.utc),
    )
    assert res_day.ran is True
    assert len(res_day.recorded_ids) == MAX_LEDGER_ENTRIES_PER_CYCLE
    assert fake_browser.is_running is False  # finally: session stopped/closed!

    rlog = json.loads((library_dir / "reading_log.json").read_text(encoding="utf-8"))
    for claim in rlog["claims"]:
        assert claim["origin"] == "permanence_unattended"
        assert claim["human_reviewed"] is False


def test_pulse_config_has_dream_premium_capable_and_permanence_cheap_only() -> None:
    assert "dream" in PREMIUM_CAPABLE_PULSE_MODULES
    assert "permanence" not in PREMIUM_CAPABLE_PULSE_MODULES
    cfg = load_pulse_config()
    assert "dream" in cfg.modules
    assert "permanence" in cfg.modules
    assert cfg.modules["dream"].quiet_idle_minutes == 30
    assert cfg.modules["permanence"].active_start_hour == 9
    assert cfg.modules["permanence"].active_end_hour == 23
    assert set(OUTWARD_ACTIVITY_REGISTRY.keys()) == {
        "web_browse",
        "feed_reading",
        "serial_reading",
        "mailbox",
        "visual_archive",
        "music_study",
        "tech_study",
        "world_window",
    }


def test_permanence_cycle_with_browser_enabled_and_default_backend_does_not_raise_name_error(
    tmp_path: Path, monkeypatch: Any
) -> None:
    """Regression: `browser_backend=None, browser_state_path=None` must not raise `NameError`."""
    from companion.tools.browser_session import BrowserSessionManager

    shelf_dir, library_dir, comp_cfg = _write_shelf_and_cfg(tmp_path)
    b_cfg = tmp_path / "browser.json"
    b_cfg.write_text(json.dumps({"enabled": True, "allow_guests": False}), encoding="utf-8")
    fake_browser = FakeBrowserBackend()
    calls: dict[str, int] = {"get": 0, "close": 0}
    holder: dict[str, BrowserSessionManager | None] = {"mgr": None}

    def _fake_peek() -> BrowserSessionManager | None:
        return holder["mgr"]

    def _fake_get(**kwargs: Any) -> BrowserSessionManager:
        calls["get"] += 1
        mgr = BrowserSessionManager(
            cfg=kwargs["cfg"],
            backend=fake_browser,
            locks_db_path=kwargs["locks_db_path"],
            state_path=kwargs["state_path"],
            bookmarks_path=kwargs["bookmarks_path"],
            resolve_dns=False,
            source=kwargs.get("source", "permanence"),
        )
        holder["mgr"] = mgr
        return mgr

    def _fake_close() -> dict[str, Any]:
        calls["close"] += 1
        mgr = holder["mgr"]
        holder["mgr"] = None
        if mgr is not None:
            mgr.session_control("stop")
            mgr.close()
        return {"ok": True}

    monkeypatch.setattr("companion.engine.permanence.peek_live_browser_manager", _fake_peek)
    monkeypatch.setattr("companion.engine.permanence.get_live_browser_manager", _fake_get)
    monkeypatch.setattr("companion.engine.permanence.close_live_browser_manager", _fake_close)

    class _SilentLLM:
        def complete(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None
        ) -> CompletionResult:
            return CompletionResult(
                content='{"decision": "silence", "activity": "world_window", "note": "Quiet."}',
                tool_calls=(),
                chip_id="cheap",
                model="test-cheap",
                endpoint="http://localhost:1",
                prompt_tokens=20,
                completion_tokens=10,
                finish_reason="stop",
            )

    res = run_permanence_cycle(
        trigger="pulse",
        client=_SilentLLM(),
        models_cfg=_models_cfg(),
        turns_db_path=tmp_path / "db" / "turns.sqlite",
        locks_db_path=tmp_path / "db" / "locks.sqlite",
        vectors_db_path=tmp_path / "db" / "memory_vectors.sqlite",
        shelf_dir=shelf_dir,
        library_dir=library_dir,
        archive_dir=tmp_path / "archive",
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
        browser_cfg_path=b_cfg,
        browser_backend=None,
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
        logs_dir=tmp_path / "logs",
        companion_cfg_path=comp_cfg,
        now_fn=lambda: dt.datetime(2026, 12, 12, 14, 0, tzinfo=dt.timezone.utc),
    )
    assert res.ran is True
    assert calls["get"] == 1
    assert calls["close"] == 1
    assert fake_browser.is_running is False
