"""Tests for per-entity browsing controls: URL allowlist toggle, taint policy toggle, and temporary browsing caps bypass."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from django.conf import settings
from django.contrib.auth import get_user_model
from django.test import Client

from companion.auth import SpeakerIdentity
from companion.config import load_models_config
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import LLMClient, StreamChunk, ToolCall
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.security.untrusted import (
    load_security_config,
    set_browsing_caps_bypass,
    set_taint_write_policy,
    set_url_provenance_allowlist_enabled,
)
from companion.tools.browser_session import (
    BYPASS_MAX_OPEN_TABS,
    BYPASS_MAX_PAGE_CHARS,
    BrowserConfig,
    BrowserSessionManager,
    FakeBrowserBackend,
)
from companion.tools.web_search import (
    BYPASS_MAX_FETCH_CHARS,
    WebSearchConfig,
    make_fetch_webpage_tool_handler,
    make_web_search_tool_handler,
)
from companion.tools.youtube import (
    make_capture_youtube_frame_tool_handler,
    make_direct_watch_youtube_tool_handler,
)


def test_browsing_caps_bypass_expiry_and_setters(tmp_path: Path) -> None:
    cfg_path = tmp_path / "security.json"
    t0 = dt.datetime(2026, 12, 10, 12, 0, 0, tzinfo=dt.timezone.utc)

    # Defaults are fail-closed.
    default_cfg = load_security_config(cfg_path)
    assert default_cfg.allowlist_enabled is True
    assert default_cfg.taint_write_policy == "block"
    assert default_cfg.browsing_caps_bypass.is_active(t0) is False

    # Flip allowlist OFF & ON.
    c1 = set_url_provenance_allowlist_enabled(False, cfg_path=cfg_path)
    assert c1.allowlist_enabled is False
    c2 = set_url_provenance_allowlist_enabled(True, cfg_path=cfg_path)
    assert c2.allowlist_enabled is True

    # Flip taint policy ALLOW & BLOCK.
    c3 = set_taint_write_policy("allow", cfg_path=cfg_path)
    assert c3.taint_write_policy == "allow"
    c4 = set_taint_write_policy("block", cfg_path=cfg_path)
    assert c4.taint_write_policy == "block"

    # Timed bypass auto-expires cleanly.
    c5 = set_browsing_caps_bypass(
        enabled=True, duration_minutes=30, cfg_path=cfg_path, now_utc=t0
    )
    assert c5.browsing_caps_bypass.is_active(t0) is True
    assert c5.browsing_caps_bypass.remaining_minutes(t0) == 30
    assert c5.browsing_caps_bypass.is_active(t0 + dt.timedelta(minutes=29, seconds=30)) is True
    assert c5.browsing_caps_bypass.is_active(t0 + dt.timedelta(minutes=30, seconds=1)) is False
    assert c5.browsing_caps_bypass.remaining_minutes(t0 + dt.timedelta(minutes=31)) is None

    # Manual bypass stays active until explicitly restored.
    c6 = set_browsing_caps_bypass(
        enabled=True, duration_minutes=None, cfg_path=cfg_path, now_utc=t0
    )
    assert c6.browsing_caps_bypass.is_active(t0 + dt.timedelta(days=7)) is True
    assert c6.browsing_caps_bypass.remaining_minutes(t0) is None
    c7 = set_browsing_caps_bypass(enabled=False, cfg_path=cfg_path)
    assert c7.browsing_caps_bypass.is_active(t0) is False


def test_browsing_caps_bypass_lifts_web_browser_and_youtube_per_turn_caps(
    tmp_path: Path,
) -> None:
    # 1. Web search & fetch_webpage bypass per-turn call caps & raise fetch char cap.
    long_body = "<html><body><p>" + ("A" * 18_000) + "</p></body></html>"
    mock_http = httpx.Client(
        transport=httpx.MockTransport(
            lambda req: httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text=(
                    '<div class="result"><a class="result__a" href="https://example.org/a">Res A</a></div>'
                    if "duckduckgo" in str(req.url)
                    else long_body
                ),
            )
        )
    )
    try:
        ws_cfg = WebSearchConfig(
            enabled=True,
            provider="duckduckgo_html",
            max_calls_per_turn=1,
            fetch_enabled=True,
            max_fetch_calls_per_turn=1,
            max_fetch_chars=2000,
        )
        # Normal: 2nd search & 2nd fetch fail with per-turn limit, and fetch truncates at 2000.
        h_ws_norm = make_web_search_tool_handler(cfg=ws_cfg, http_client=mock_http, bypass_caps=False)
        assert h_ws_norm({"query": "first"})["ok"] is True
        assert h_ws_norm({"query": "second"})["ok"] is False

        h_fetch_norm = make_fetch_webpage_tool_handler(cfg=ws_cfg, http_client=mock_http, bypass_caps=False)
        r1_norm = h_fetch_norm({"url": "https://example.org/long"})
        assert r1_norm["ok"] is True
        assert r1_norm["truncated"] is True
        assert h_fetch_norm({"url": "https://example.org/long"})["ok"] is False

        # Bypassed: multiple searches & fetches succeed and 18k body fits inside 24k lifted cap!
        h_ws_byp = make_web_search_tool_handler(cfg=ws_cfg, http_client=mock_http, bypass_caps=True)
        for idx in range(4):
            assert h_ws_byp({"query": f"q{idx}"})["ok"] is True

        h_fetch_byp = make_fetch_webpage_tool_handler(cfg=ws_cfg, http_client=mock_http, bypass_caps=True)
        for idx in range(4):
            rf = h_fetch_byp({"url": f"https://example.org/long{idx}", "max_chars": BYPASS_MAX_FETCH_CHARS})
            assert rf["ok"] is True
            assert rf["truncated"] is False
    finally:
        mock_http.close()

    # 2. BrowserSessionManager lifts max_open_tabs (12 -> 32) & max_page_chars (12k -> 36k) while bypassed.
    fake_backend = FakeBrowserBackend(
        pages={
            "https://example.org/big": {
                "title": "Big Page",
                "text": "X" * 20_000,
                "status_code": 200,
                "links": [],
            }
        },
        max_open_tabs=3,
    )
    mgr = BrowserSessionManager(
        cfg=BrowserConfig(enabled=True, max_open_tabs=3, max_page_chars=4000),
        backend=fake_backend,
        locks_db_path=tmp_path / "locks.sqlite",
        state_path=tmp_path / "browser_state.json",
        bookmarks_path=tmp_path / "browser_bookmarks.json",
        resolve_dns=False,
    )
    try:
        mgr.begin_turn("t_norm", bypass_caps=False)
        assert mgr.effective_max_open_tabs == 3
        assert mgr.effective_max_page_chars == 4000
        # FakeBrowserBackend starts with 1 initial tab -> opening 2 more fills max_open_tabs=3.
        for _ in range(2):
            assert mgr.new_tab("https://example.org/big")["ok"] is True
        with pytest.raises(ValueError, match="max_open_tabs"):
            mgr.new_tab("https://example.org/big")

        # Turn on cap bypass -> opens more tabs cleanly and reads 20k chars without truncation!
        mgr.begin_turn("t_bypass", bypass_caps=True)
        assert mgr.effective_max_open_tabs == BYPASS_MAX_OPEN_TABS
        assert mgr.effective_max_page_chars == BYPASS_MAX_PAGE_CHARS
        assert mgr.new_tab("https://example.org/big")["ok"] is True
        read_res = mgr.read_page()
        assert read_res["ok"] is True
        assert read_res["truncated"] is False
    finally:
        mgr.close()

    # 3. YouTube direct watch & frame capture bypass per-turn caps when enabled.
    yt_cache = tmp_path / "cache"
    direct_h = make_direct_watch_youtube_tool_handler(
        supports_video=True,
        allowlist=None,
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
        logs_dir=tmp_path / "logs",
        cache_dir=yt_cache,
        max_calls_per_turn=1,
        bypass_caps=True,
    )
    dw1 = direct_h({"url": "https://youtu.be/dQw4w9WgXcQ"})
    assert dw1["ok"] is True
    assert dw1["receipt_id"]
    assert direct_h({"url": "https://youtu.be/FnGfgb_YNE8"})["ok"] is True

    frame_h = make_capture_youtube_frame_tool_handler(
        supports_vision=True,
        allowlist=None,
        switches_dir=tmp_path / "switches",
        stats_dir=tmp_path / "stats",
        cache_dir=yt_cache,
        logs_dir=tmp_path / "logs",
        max_calls_per_turn=1,
        bypass_caps=True,
        frame_fetcher=lambda _u, _t, **_kw: {
            "image_bytes": _tiny_png_bytes(),
            "title": "Demo",
            "duration_seconds": 60.0,
        },
    )
    assert frame_h({"url": "https://youtu.be/dQw4w9WgXcQ", "timestamp": "1s", "receipt_id": dw1["receipt_id"]})["ok"] is True
    assert frame_h({"url": "https://youtu.be/dQw4w9WgXcQ", "timestamp": "2s", "receipt_id": dw1["receipt_id"]})["ok"] is True


def _tiny_png_bytes() -> bytes:
    import io
    from PIL import Image

    buf = io.BytesIO()
    Image.new("RGB", (16, 16), (40, 80, 120)).save(buf, format="PNG")
    return buf.getvalue()


def test_turn_loop_respects_allowlist_toggle_taint_allow_and_keeps_ssrf_and_guest_guards(
    tmp_path: Path,
) -> None:
    cfg = load_models_config()
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    turns_db = tmp_path / "db" / "turns.sqlite"
    locks_db = tmp_path / "db" / "locks.sqlite"
    sec_cfg_path = tmp_path / "security.json"
    ws_cfg_path = tmp_path / "web_search.json"
    t0 = dt.datetime(2026, 12, 10, 14, 0, tzinfo=dt.timezone.utc)

    ws_cfg_path.write_text(
        json.dumps(
            {
                "enabled": True,
                "provider": "duckduckgo_html",
                "max_calls_per_turn": 1,
                "fetch_enabled": True,
                "max_fetch_calls_per_turn": 1,
                "max_fetch_chars": 4000,
                "allow_permanent_users": True,
            }
        ),
        encoding="utf-8",
    )
    # Turn OFF URL allowlist, set taint policy to ALLOW, and enable timed cap bypass!
    set_url_provenance_allowlist_enabled(False, cfg_path=sec_cfg_path)
    set_taint_write_policy("allow", cfg_path=sec_cfg_path)
    set_browsing_caps_bypass(enabled=True, duration_minutes=60, cfg_path=sec_cfg_path, now_utc=t0)

    mock_http = httpx.Client(
        transport=httpx.MockTransport(
            lambda _req: httpx.Response(
                200,
                headers={"content-type": "text/html"},
                text="<html><title>Public Article</title><body><p>Hello from public web.</p></body></html>",
            )
        )
    )

    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Free Browse Test", owner_username="host")
        # Prompt intentionally contains NO URL at all!
        create_turn(con, session_id=sess["session_id"], role="user", content="Read two pages and open a thread.")
        pt_primary = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")

        sess_perm = create_session(con, title="Permanent User Guard", owner_username="friend")
        create_turn(con, session_id=sess_perm["session_id"], role="user", content="Check a site.")
        pt_perm = create_turn(con, session_id=sess_perm["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    class _FreeBrowseLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.round_idx = 0
            self.tool_results: list[dict[str, Any]] = []

        def stream_chat(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, **kw: Any
        ) -> Iterator[StreamChunk]:
            self.round_idx += 1
            if self.round_idx == 1:
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(id="f1", name="fetch_webpage", arguments={"url": "https://example.org/page1"}),
                        ToolCall(id="f2", name="fetch_webpage", arguments={"url": "https://example.org/page2"}),
                        ToolCall(id="ssrf", name="fetch_webpage", arguments={"url": "http://127.0.0.1:8000/secret"}),
                        ToolCall(
                            id="th1",
                            name="manage_threads",
                            arguments={"action": "open_thread", "thread_id": "thr-free-browse", "text": "Allowed under taint=allow."},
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
                        self.tool_results.append(json.loads(m["content"]))
                yield StreamChunk(
                    "text",
                    "<shadow>Browsed freely.</shadow>\nopened: neutral\nDone.\n<emotion>neutral | clear</emotion>",
                )
                yield StreamChunk(
                    "done",
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=200,
                    completion_tokens=20,
                    finish_reason="STOP",
                )

    try:
        llm_p = _FreeBrowseLLM()
        evs = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt_primary["turn_id"],
                tier_id="cheap",
                client=llm_p,
                models_cfg=cfg,
                web_search_cfg_path=ws_cfg_path,
                web_search_http_client=mock_http,
                security_cfg_path=sec_cfg_path,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                shelf_dir=shelf_dir,
                library_dir=lib_dir,
                archive_dir=tmp_path / "archive",
                backups_dir=tmp_path / "backups",
                changes_dir=tmp_path / "changes",
                stats_dir=tmp_path / "stats",
                logs_dir=tmp_path / "logs",
                now_fn=lambda: t0,
            )
        )
        assert next(e.data for e in evs if e.event == "done")["status"] == "done"
        assert len(llm_p.tool_results) == 4
        # 1 & 2: BOTH arbitrary public URLs succeeded even with no URL in prompt & cap=1!
        assert llm_p.tool_results[0]["ok"] is True
        assert llm_p.tool_results[1]["ok"] is True
        # 3: SSRF / localhost STILL blocked unconditionally!
        assert llm_p.tool_results[2]["ok"] is False
        # 4: manage_threads SUCCEEDED during tainted turn because taint_write_policy='allow'!
        assert llm_p.tool_results[3].get("tainted_turn") is not True
        assert llm_p.tool_results[3]["status"] != "refused"

        # Non-primary speaker STILL gets strict URL provenance allowlist even when allowlist_enabled=False!
        class _PermLLM(LLMClient):
            def __init__(self) -> None:
                super().__init__()
                self.round_idx = 0
                self.tool_results: list[dict[str, Any]] = []

            def stream_chat(
                self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, **kw: Any
            ) -> Iterator[StreamChunk]:
                self.round_idx += 1
                if self.round_idx == 1:
                    yield StreamChunk(
                        "done",
                        tool_calls=(
                            ToolCall(id="f_perm", name="fetch_webpage", arguments={"url": "https://example.org/unlisted"}),
                        ),
                        model=tier.model,
                        endpoint=tier.endpoint,
                        prompt_tokens=100,
                        completion_tokens=15,
                        finish_reason="STOP",
                    )
                else:
                    for m in messages:
                        if m.get("role") == "tool":
                            self.tool_results.append(json.loads(m["content"]))
                    yield StreamChunk(
                        "text",
                        "<shadow>Blocked.</shadow>\nopened: neutral\nBlocked.\n<emotion>neutral | clear</emotion>",
                    )
                    yield StreamChunk(
                        "done",
                        model=tier.model,
                        endpoint=tier.endpoint,
                        prompt_tokens=150,
                        completion_tokens=15,
                        finish_reason="STOP",
                    )

        llm_perm = _PermLLM()
        perm_speaker = SpeakerIdentity(
            username="friend", display_name="Friend", is_primary=False, is_trusted=True
        )
        list(
            run_turn(
                session_id=sess_perm["session_id"],
                turn_id=pt_perm["turn_id"],
                tier_id="cheap",
                speaker=perm_speaker,
                client=llm_perm,
                models_cfg=cfg,
                web_search_cfg_path=ws_cfg_path,
                web_search_http_client=mock_http,
                security_cfg_path=sec_cfg_path,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                shelf_dir=shelf_dir,
                library_dir=lib_dir,
                stats_dir=tmp_path / "stats",
                logs_dir=tmp_path / "logs",
                now_fn=lambda: t0,
            )
        )
        assert llm_perm.tool_results[0]["ok"] is False
        assert "provenance" in str(llm_perm.tool_results[0].get("error") or "").lower()
    finally:
        mock_http.close()


def test_browsing_and_taint_ui_toggle_endpoints_primary_only_and_persist(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data_dir = tmp_path / "data"
    materialize_starter_shelf(data_dir / "shelf")
    materialize_starter_library(data_dir / "library")
    monkeypatch.setattr(settings, "COMPANION_DATA_DIR", data_dir)

    cfg_path = tmp_path / "security.json"
    set_url_provenance_allowlist_enabled(True, cfg_path=cfg_path)
    set_taint_write_policy("block", cfg_path=cfg_path)
    set_browsing_caps_bypass(enabled=False, cfg_path=cfg_path)

    import companion.views as views_mod

    monkeypatch.setattr(views_mod, "load_security_config", lambda: load_security_config(cfg_path))
    monkeypatch.setattr(
        views_mod,
        "set_url_provenance_allowlist_enabled",
        lambda enabled: set_url_provenance_allowlist_enabled(enabled, cfg_path=cfg_path),
    )
    monkeypatch.setattr(
        views_mod,
        "set_taint_write_policy",
        lambda policy: set_taint_write_policy(policy, cfg_path=cfg_path),
    )
    monkeypatch.setattr(
        views_mod,
        "set_browsing_caps_bypass",
        lambda *, enabled, duration_minutes=None: set_browsing_caps_bypass(
            enabled=enabled, duration_minutes=duration_minutes, cfg_path=cfg_path
        ),
    )
    monkeypatch.setattr(views_mod, "sync_changelog", lambda: {"added_count": 1})

    User = get_user_model()
    primary, _ = User.objects.get_or_create(username="sofia")
    primary.set_password("pw123456")
    primary.save()
    guest, _ = User.objects.get_or_create(username="guest_browse_toggle")
    guest.set_password("pw123456")
    guest.save()

    guest_client = Client()
    assert guest_client.login(username="guest_browse_toggle", password="pw123456")
    assert guest_client.post("/reflection/security/toggle-url-allowlist/", {"enabled": "false"}).status_code == 403
    assert guest_client.post("/reflection/security/toggle-taint-policy/", {"policy": "allow"}).status_code == 403
    assert guest_client.post("/reflection/security/browsing-caps/", {"action": "enable", "duration_minutes": "60"}).status_code == 403
    assert load_security_config(cfg_path).allowlist_enabled is True
    assert load_security_config(cfg_path).taint_write_policy == "block"
    assert load_security_config(cfg_path).browsing_caps_bypass.is_active() is False

    primary_client = Client()
    assert primary_client.login(username="sofia", password="pw123456")

    r_al_off = primary_client.post(
        "/reflection/security/toggle-url-allowlist/",
        {"enabled": "false", "section": "security"},
    )
    assert r_al_off.status_code == 200
    assert load_security_config(cfg_path).allowlist_enabled is False
    assert "DISABLED (free public URLs)" in r_al_off.content.decode("utf-8")

    r_tp_allow = primary_client.post(
        "/reflection/security/toggle-taint-policy/",
        {"policy": "allow", "section": "security"},
    )
    assert r_tp_allow.status_code == 200
    assert load_security_config(cfg_path).taint_write_policy == "allow"
    assert "ALLOW" in r_tp_allow.content.decode("utf-8")

    r_caps_on = primary_client.post(
        "/reflection/security/browsing-caps/",
        {"action": "enable", "duration_minutes": "60", "section": "security"},
    )
    assert r_caps_on.status_code == 200
    assert load_security_config(cfg_path).browsing_caps_bypass.is_active() is True
    assert "Restore Caps Now" in r_caps_on.content.decode("utf-8")

    r_caps_off = primary_client.post(
        "/reflection/security/browsing-caps/",
        {"action": "disable", "section": "security"},
    )
    assert r_caps_off.status_code == 200
    assert load_security_config(cfg_path).browsing_caps_bypass.is_active() is False
    assert "Bypass 30m" in r_caps_off.content.decode("utf-8")
