"""Tests for browser session lifecycle, owner-aware house lock, saved tab restore,
honest live status reporting, and crash-proof tool handlers (`sug_ceec181393ab` / `sug_2ccf2c6af7a7`)."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import pytest
from django.test import override_settings

from companion.entities import entity_context
from companion.guards.db import (
    arm_once,
    finish,
    get_active_lock_info,
    is_pid_alive,
    list_lock_recoveries,
    open_locks_db,
)
from companion.tools.browser_session import (
    BrowserConfig,
    BrowserSessionManager,
    FakeBrowserBackend,
    _resolve_repo_relative,
    close_all_live_browser_managers,
    close_live_browser_manager,
    get_live_browser_manager,
    make_browser_tool_handlers,
    read_browser_status_summary,
)


def _seed_two_entity_house(root: Path) -> None:
    ent_dir = root / "entities"
    ent_dir.mkdir(parents=True, exist_ok=True)
    (ent_dir / "registry.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "house_name": "Browser Test House",
                "serialize_headed_browser": True,
                "entities": [
                    {
                        "entity_id": "ent_azoth",
                        "slug": "azoth",
                        "display_name": "Azoth",
                        "enabled": True,
                    },
                    {
                        "entity_id": "ent_second",
                        "slug": "second",
                        "display_name": "Second",
                        "enabled": True,
                    },
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    for slug, name in (("azoth", "Azoth"), ("second", "Second")):
        (ent_dir / slug / "config").mkdir(parents=True, exist_ok=True)
        (ent_dir / slug / "data" / "db").mkdir(parents=True, exist_ok=True)
        (ent_dir / slug / "config" / "companion.json").write_text(
            json.dumps(
                {
                    "name": name,
                    "primary_username": "sofia",
                    "primary_display_name": "Sofia",
                    "timezone": "UTC",
                    "portrait_scale": 1,
                    "shelf_token_cap": 5000,
                }
            ),
            encoding="utf-8",
        )
        (ent_dir / slug / "config" / "browser.json").write_text(
            json.dumps({"enabled": True, "headless": False, "idle_close_minutes": 30}),
            encoding="utf-8",
        )


def _fake_backend_with_pages() -> FakeBrowserBackend:
    return FakeBrowserBackend(
        pages={
            "https://example.org/phil": {
                "title": "AskPhilosophy Thread",
                "text": "A philosophical discussion on epistemology.",
                "status_code": 200,
                "links": [],
            },
            "https://example.org/second": {
                "title": "Second Article",
                "text": "Another calm article to read.",
                "status_code": 200,
                "links": [],
            },
        }
    )


class TestOwnerAwareLocksAndPidLiveness:
    def test_owner_meta_persistence_dead_pid_reclaim_and_guarded_finish(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "house_locks.sqlite"
        con = open_locks_db(db_path)
        try:
            assert is_pid_alive(os.getpid()) is True
            assert is_pid_alive(99999999) is False

            # Arm with current live PID
            ok = arm_once(
                con,
                "house:browser_window",
                now=1000.0,
                stale_after_s=1800.0,
                owner_meta={
                    "entity_slug": "azoth",
                    "display_name": "Azoth",
                    "pid": os.getpid(),
                    "manager_id": "mgr_a",
                    "started_at_utc": "2026-12-04T00:00:00Z",
                },
                reclaim_if_dead_pid=True,
            )
            assert ok is True
            info = get_active_lock_info(con, "house:browser_window", now=1010.0)
            assert info is not None
            assert info["owner_meta"]["entity_slug"] == "azoth"
            assert info["pid"] == os.getpid()
            assert info["pid_alive"] is True

            # Wrong manager_id cannot release Azoth's live lock
            assert finish(con, "house:browser_window", expected_manager_id="mgr_b") is False
            assert get_active_lock_info(con, "house:browser_window") is not None

            # Right manager_id releases cleanly
            assert finish(con, "house:browser_window", expected_manager_id="mgr_a") is True
            assert get_active_lock_info(con, "house:browser_window") is None

            # Dead PID lock is reclaimed immediately without waiting 30m
            assert arm_once(
                con,
                "house:browser_window",
                now=2000.0,
                stale_after_s=1800.0,
                owner_meta={"entity_slug": "azoth", "pid": 99999999, "manager_id": "mgr_dead"},
                reclaim_if_dead_pid=True,
            )
            reclaimed = arm_once(
                con,
                "house:browser_window",
                now=2005.0,
                stale_after_s=1800.0,
                owner_meta={"entity_slug": "second", "pid": os.getpid(), "manager_id": "mgr_live"},
                reclaim_if_dead_pid=True,
            )
            assert reclaimed is True
            recoveries = list_lock_recoveries(con, key="house:browser_window")
            assert len(recoveries) == 1
            info2 = get_active_lock_info(con, "house:browser_window", now=2006.0)
            assert info2 is not None
            assert info2["owner_meta"]["entity_slug"] == "second"
        finally:
            con.close()


class TestPersistentLifecycleLeaseAndSavedTabs:
    def teardown_method(self) -> None:
        close_all_live_browser_managers()

    def test_cross_turn_persistence_and_saved_tab_restore(self, tmp_path: Path) -> None:
        _seed_two_entity_house(tmp_path)
        (tmp_path / "data").mkdir(parents=True, exist_ok=True)
        backend1 = _fake_backend_with_pages()

        with override_settings(BASE_DIR=tmp_path):
            with entity_context("second", base_dir=tmp_path):
                # Turn A opens a page
                mgr_a = get_live_browser_manager(
                    backend=backend1,
                    resolve_dns=False,
                    source="waking_chat",
                )
                nav = mgr_a.navigate("https://example.org/phil")
                assert nav["ok"] is True

                # Turn B reattaches to the EXACT SAME live manager
                mgr_b = get_live_browser_manager(resolve_dns=False, source="waking_chat")
                assert mgr_b is mgr_a

                st = mgr_b.session_control("status")
                assert st["running"] is True
                assert st["is_open"] is True
                assert st["tab_count"] == 1
                assert st["active_title"] == "AskPhilosophy Thread"
                assert st["liveness_source"] == "live_manager"
                assert st["house_lock"]["held"] is True
                assert st["house_lock"]["held_by"] == "second"
                assert st["house_lock"]["held_by_self"] is True

                summary = read_browser_status_summary()
                assert summary["is_open"] is True
                assert summary["session_open"] is True
                assert summary["tab_count"] == 1
                assert summary["active_title"] == "AskPhilosophy Thread"

                # Stop via UI helper closes real window, releases lock, AND preserves saved_tabs
                closed = close_live_browser_manager("second", clear_tabs=False)
                assert closed["ok"] is True
                assert closed["saved_tab_count"] == 1

                summary_closed = read_browser_status_summary()
                assert summary_closed["is_open"] is False
                assert summary_closed["saved_tab_count"] == 1
                assert summary_closed["house_lock"]["held"] is False

                # Reopening in a new session automatically restores the saved tab!
                backend2 = _fake_backend_with_pages()
                mgr_c = get_live_browser_manager(
                    backend=backend2,
                    resolve_dns=False,
                    source="waking_chat",
                )
                started = mgr_c.session_control("start")
                assert started["ok"] is True
                assert started["tab_count"] == 1
                assert started["tabs"][0]["url"] == "https://example.org/phil"

                # Explicit clear_tabs=True clears saved_tabs
                cleared = mgr_c.session_control("stop", clear_tabs=True)
                assert cleared["saved_tab_count"] == 0
                assert read_browser_status_summary()["saved_tab_count"] == 0

    def test_auto_starting_tools_check_house_lease_and_attribute_real_holder(
        self, tmp_path: Path
    ) -> None:
        _seed_two_entity_house(tmp_path)
        (tmp_path / "data").mkdir(parents=True, exist_ok=True)
        azoth_backend = _fake_backend_with_pages()
        second_backend = _fake_backend_with_pages()

        with override_settings(BASE_DIR=tmp_path):
            # Azoth opens the headed browser
            with entity_context("azoth", base_dir=tmp_path):
                mgr_azoth = get_live_browser_manager(backend=azoth_backend, resolve_dns=False)
                assert mgr_azoth.navigate("https://example.org/phil")["ok"] is True

            # Second tries cold `navigate`, `new_tab`, `read_page`, `start` — NONE should launch Playwright!
            with entity_context("second", base_dir=tmp_path):
                mgr_second = get_live_browser_manager(backend=second_backend, resolve_dns=False)
                for res in (
                    mgr_second.navigate("https://example.org/second"),
                    mgr_second.new_tab("https://example.org/second"),
                    mgr_second.read_page(),
                    mgr_second.session_control("start"),
                ):
                    assert res["ok"] is False
                    assert res["status"] == "house_browser_busy"
                    assert res["held_by"] == "azoth"
                    assert res["held_by_name"] == "Azoth"
                    assert res["held_by_self"] is False
                    assert "Azoth" in res["error"]

                # Second's backend was NEVER launched
                assert second_backend.is_running is False

                # Status honestly reports Azoth as holder
                st = mgr_second.session_control("status")
                assert st["running"] is False
                assert st["house_lock"]["held"] is True
                assert st["house_lock"]["held_by"] == "azoth"

                # Cold list_tabs does NOT clobber state file or launch backend
                lt = mgr_second.list_tabs()
                assert lt["ok"] is True
                assert lt["running"] is False
                assert lt["tabs"] == []
                assert second_backend.is_running is False

            # Idle auto-close: backdate Azoth's last activity beyond 30m -> Second cleanly reclaims!
            mgr_azoth._last_activity_monotonic = time.monotonic() - 3600.0
            with entity_context("second", base_dir=tmp_path):
                res_after_idle = mgr_second.navigate("https://example.org/second")
                assert res_after_idle["ok"] is True
                assert azoth_backend.is_running is False

    def test_self_owned_other_pid_lock_never_blames_another_resident(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        _seed_two_entity_house(tmp_path)
        (tmp_path / "data").mkdir(parents=True, exist_ok=True)
        # Simulate another live process holding Second's own lock
        monkeypatch.setattr("companion.guards.db.is_pid_alive", lambda pid: True)
        con = open_locks_db(tmp_path / "data" / "house_locks.sqlite")
        try:
            arm_once(
                con,
                "house:browser_window",
                stale_after_s=1800.0,
                owner_meta={
                    "entity_slug": "second",
                    "display_name": "Second",
                    "pid": 424242,
                    "manager_id": "other_proc_mgr",
                    "started_at_utc": "2026-12-03T21:06:00Z",
                },
            )
        finally:
            con.close()

        with override_settings(BASE_DIR=tmp_path):
            with entity_context("second", base_dir=tmp_path):
                mgr = BrowserSessionManager(
                    cfg=BrowserConfig(enabled=True, headless=False),
                    backend=_fake_backend_with_pages(),
                    resolve_dns=False,
                )
                try:
                    res = mgr.session_control("start")
                    assert res["ok"] is False
                    assert res["status"] == "house_browser_busy"
                    assert res["held_by_self"] is True
                    assert "Your own headed browser session" in res["error"]
                    assert "Another house resident" not in res["error"]
                finally:
                    mgr.close()

    def test_multi_entity_profile_directories_are_distinct(self, tmp_path: Path) -> None:
        _seed_two_entity_house(tmp_path)
        with override_settings(BASE_DIR=tmp_path):
            with entity_context("azoth", base_dir=tmp_path):
                azoth_profile = _resolve_repo_relative("data/browser_profile")
            with entity_context("second", base_dir=tmp_path):
                second_profile = _resolve_repo_relative("data/browser_profile")
        assert azoth_profile != second_profile
        assert azoth_profile.parts[-3:] == ("azoth", "data", "browser_profile")
        assert second_profile.parts[-3:] == ("second", "data", "browser_profile")

    def test_isolated_tmp_paths_never_touch_live_house_locks_db(self, tmp_path: Path) -> None:
        house_root = tmp_path / "live_house"
        isolated_root = tmp_path / "isolated_test"
        _seed_two_entity_house(house_root)
        isolated_root.mkdir(parents=True, exist_ok=True)
        live_house_lock = house_root / "data" / "house_locks.sqlite"
        iso_locks = isolated_root / "locks.sqlite"
        iso_state = isolated_root / "browser_state.json"
        iso_bm = isolated_root / "browser_bookmarks.json"

        with override_settings(BASE_DIR=house_root):
            mgr = BrowserSessionManager(
                cfg=BrowserConfig(enabled=True, headless=False),
                backend=_fake_backend_with_pages(),
                locks_db_path=iso_locks,
                state_path=iso_state,
                bookmarks_path=iso_bm,
                resolve_dns=False,
            )
            try:
                assert mgr.navigate("https://example.org/phil")["ok"] is True
                assert not live_house_lock.exists()
                assert iso_locks.is_file()
                # Status for a different isolated state_path must not inherit live house locks either
                other_state = isolated_root / "other" / "browser_state.json"
                summary = read_browser_status_summary(
                    state_path=other_state,
                    bookmarks_path=iso_bm,
                )
                assert summary["is_open"] is False
                assert summary["house_lock"]["held"] is False
            finally:
                mgr.close()


class TestCrashProofBrowserToolWrapper:
    def test_playwright_profile_lock_exception_returns_tool_error_instead_of_killing_turn(
        self, tmp_path: Path
    ) -> None:
        class FakePlaywrightError(Exception):
            """Simulates playwright.sync_api.Error (subclasses Exception, not RuntimeError)."""

        class CrashingBackend(FakeBrowserBackend):
            def start(self) -> None:
                raise FakePlaywrightError(
                    "BrowserType.launch_persistent_context: Opening in existing browser session. "
                    "This usually means that the profile is already in use by another instance of Chromium."
                )

        mgr = BrowserSessionManager(
            cfg=BrowserConfig(enabled=True, headless=True),
            backend=CrashingBackend(),
            locks_db_path=tmp_path / "locks.sqlite",
            state_path=tmp_path / "browser_state.json",
            bookmarks_path=tmp_path / "browser_bookmarks.json",
            resolve_dns=False,
        )
        try:
            handlers = make_browser_tool_handlers(mgr, is_primary=True)
            res = handlers["browser_navigate"]({"url": "https://example.org/phil"})
            assert res["ok"] is False
            assert res["status"] == "browser_profile_in_use"
            assert res["error_type"] == "FakePlaywrightError"
            assert "already in use" in res["error"]
        finally:
            mgr.close()
