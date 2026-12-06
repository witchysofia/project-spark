"""Tests for UI polish (sticky portrait, collapsible sidebar, per-turn mini-portraits,
dynamic local-time markup) and session ordering by most recent last turn."""

from __future__ import annotations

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
from companion.guards.db import (
    create_session,
    create_turn,
    list_session_turns,
    list_sessions,
    list_sessions_with_counts,
    open_turns_db,
    update_session_title,
)
from companion.llm.client import CompletionResult, LLMClient, StreamChunk


class _StubStreamLLMClient(LLMClient):
    """Minimal strict LLM double for SSE turn streaming tests."""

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
def isolated_ui_env(tmp_path: Path) -> Iterator[dict[str, Any]]:
    """Fully isolated data directory (never touching live data/)."""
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
    with override_settings(COMPANION_DATA_DIR=data_dir):
        yield {"data_dir": data_dir, "sofia": sofia}
    Session.objects.all().delete()
    User.objects.all().delete()


def _login_sofia() -> Client:
    client = Client()
    assert client.login(username="sofia", password="sofia-test-password") is True
    return client


class TestSessionOrderingByLastTurn:
    def test_sessions_order_by_most_recent_completed_turn_ignoring_title_renames(
        self, tmp_path: Path
    ) -> None:
        con = open_turns_db(tmp_path / "turns.sqlite")
        try:
            s1 = create_session(con, title="First", owner_username="sofia", now=100.0)
            s2 = create_session(con, title="Second", owner_username="sofia", now=200.0)
            s3 = create_session(con, title="Empty", owner_username="sofia", now=300.0)

            create_turn(
                con,
                session_id=s1["session_id"],
                role="user",
                status="done",
                content="Later message in s1",
                started_at=500.0,
            )
            create_turn(
                con,
                session_id=s1["session_id"],
                role="assistant",
                status="done",
                content="Reply in s1",
                started_at=501.0,
                finished_at=505.0,
            )
            create_turn(
                con,
                session_id=s2["session_id"],
                role="user",
                status="done",
                content="Earlier message in s2",
                started_at=400.0,
            )

            # Renaming s2 later must NOT jump it above s1's more recent last turn.
            update_session_title(con, s2["session_id"], "Second Renamed", now=900.0)

            # An error turn in s3 at t=950 must NOT jump s3 above real turns either.
            create_turn(
                con,
                session_id=s3["session_id"],
                role="assistant",
                status="error",
                content="[Turn failed]",
                started_at=950.0,
                finished_at=951.0,
            )

            ordered = [s["session_id"] for s in list_sessions(con, owner_username="sofia")]
            assert ordered == [s1["session_id"], s2["session_id"], s3["session_id"]]

            with_counts = list_sessions_with_counts(con, owner_username="sofia")
            assert [s["session_id"] for s in with_counts] == [
                s1["session_id"],
                s2["session_id"],
                s3["session_id"],
            ]
            assert with_counts[0]["last_turn_at_utc"] != ""
            assert with_counts[2]["last_turn_at_utc"] == ""

            # A newly created empty session rises to the top until another session gets a newer turn.
            s4 = create_session(con, title="Brand New", owner_username="sofia", now=1000.0)
            ordered2 = [s["session_id"] for s in list_sessions(con, owner_username="sofia")]
            assert ordered2 == [s4["session_id"], s1["session_id"], s2["session_id"], s3["session_id"]]

            # Sending a new turn in s2 brings s2 to the very top.
            create_turn(
                con,
                session_id=s2["session_id"],
                role="user",
                status="done",
                content="Back to s2",
                started_at=1100.0,
            )
            ordered3 = [s["session_id"] for s in list_sessions(con, owner_username="sofia")]
            assert ordered3 == [s2["session_id"], s4["session_id"], s1["session_id"], s3["session_id"]]
        finally:
            con.close()


class TestChatUiPolishAndLocalTime:
    def test_chat_page_renders_collapsible_sidebar_mini_portraits_and_local_time_tags(
        self, isolated_ui_env: dict[str, Any]
    ) -> None:
        con = open_turns_db()
        try:
            sess = create_session(con, title="Night Watch", owner_username="sofia")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                status="done",
                content="How are you tonight?",
                created_at_utc="2026-11-25T17:13:51Z",
                started_at=1795626831.0,
            )
            create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                status="done",
                content="Still sharp.",
                emotion="smug",
                chip_id="cheap",
                model="deepseek-flash",
                created_at_utc="2026-11-25T17:14:05Z",
                started_at=1795626845.0,
                finished_at=1795626847.0,
            )
        finally:
            con.close()

        client = _login_sofia()
        resp = client.get(f"/sessions/{sess['session_id']}/")
        assert resp.status_code == 200
        body = resp.content.decode("utf-8")

        # Toggleable sidebar controls + mobile backdrop + topbar
        assert 'id="app-shell"' in body
        assert '<aside class="sidebar">' in body
        assert 'id="sidebar-toggle-btn"' in body
        assert 'id="sidebar-close-btn"' in body
        assert 'id="sidebar-backdrop"' in body
        assert 'class="chat-topbar"' in body

        # Per-turn mini-portrait sits in its own header row (leaving shadow/body full-width)
        assert 'class="msg-header msg-header-with-portrait"' in body
        assert 'class="msg-mini-portrait"' in body
        assert 'class="msg-mini-portrait-frame"' in body
        assert 'data-portrait-state="smug"' in body
        assert "/static/portraits/smug.png" in body
        assert "Persistent Digital Being" in body
        assert "Persistent Companion" not in body

        # Dynamic browser-local timestamps keep canonical UTC ISO in `datetime` attribute
        assert '<time class="local-time" datetime="2026-11-25T17:13:51Z"' in body
        assert '<time class="local-time" datetime="2026-11-25T17:14:05Z"' in body
        assert "formatLocalTimestamps" in body
        assert "syncMiniPortraitFromStageHtml" in body

        # Zero external CDN URLs
        assert "https://" not in body
        assert "http://" not in body

        # Shelf drawer uses "Active Being" wording
        shelf_resp = client.get("/drawers/shelf/")
        assert shelf_resp.status_code == 200
        shelf_html = shelf_resp.content.decode("utf-8")
        assert "Active Being:" in shelf_html
        assert "Active Companion:" not in shelf_html

    def test_pending_turn_mini_portrait_starts_neutral_and_sse_done_emits_local_time(
        self, isolated_ui_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_llm = _StubStreamLLMClient(
            stream_rounds=[
                [
                    StreamChunk("text", "<shadow>Check cadence.</shadow>\nGood evening.\n<emotion>happy | calm greeting</emotion>"),
                    StreamChunk(
                        "done",
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com/chat/completions",
                        prompt_tokens=100,
                        completion_tokens=15,
                    ),
                ]
            ]
        )
        monkeypatch.setattr(companion_views, "get_llm_client", lambda: fake_llm)

        con = open_turns_db()
        try:
            sess = create_session(con, title="Live Stream", owner_username="sofia")
        finally:
            con.close()

        client = _login_sofia()
        post_resp = client.post(
            f"/sessions/{sess['session_id']}/messages/",
            {"message": "Hello Azoth", "tier": "cheap"},
        )
        assert post_resp.status_code == 200
        post_html = post_resp.content.decode("utf-8")

        # Pending assistant bubble starts its mini-portrait at neutral (sidebar OOB starts thinking)
        assert 'class="msg-mini-portrait"' in post_html
        mini_chunk = post_html.split('class="msg-mini-portrait"', 1)[1].split("</div>", 2)[0]
        assert 'data-portrait-state="neutral"' in mini_chunk
        assert '<time class="local-time" datetime="' in post_html

        con = open_turns_db()
        try:
            turns = list_session_turns(con, sess["session_id"])
            assistant_turn = turns[1]
        finally:
            con.close()

        sse_resp = client.get(f"/turns/{assistant_turn['turn_id']}/stream/")
        assert sse_resp.status_code == 200
        raw_sse = b"".join(sse_resp.streaming_content).decode("utf-8")
        frames = _parse_sse_frames(raw_sse)

        portrait_frames = [data for name, data in frames if name == "portrait"]
        assert any('data-portrait-state="talking"' in p for p in portrait_frames)
        assert any('data-portrait-state="happy"' in p for p in portrait_frames)

        done_frames = [data for name, data in frames if name == "done"]
        assert len(done_frames) == 1
        assert '<time class="local-time" datetime="' in done_frames[0]
        assert "happy" in done_frames[0]

    def test_css_enforces_sticky_portrait_square_aspect_ratio_and_mobile_layout(self) -> None:
        css_path = Path(settings.COMPANION_STATIC_DIR) / "css" / "app.css"
        css = css_path.read_text(encoding="utf-8")
        assert ".portrait-dock" in css
        assert "position: sticky;" in css
        assert "aspect-ratio: 1 / 1;" in css
        assert ".msg-mini-portrait-frame" in css
        assert ".msg-header.msg-header-with-portrait" in css
        assert "align-items: flex-start;" in css
        assert "text-align: right;" in css
        assert "object-fit: none;" in css
        assert "top: var(--msg-portrait-y, -56px);" in css
        assert "left: var(--msg-portrait-x, -98px);" in css
        assert ".msg-mini-portrait-frame.is-placeholder" in css
        assert ".app-shell.is-sidebar-collapsed" in css
        assert "@media (max-width: 860px)" in css
        assert "height: 100dvh;" in css

    def test_base_js_drawer_open_and_initial_scroll_invariants(self) -> None:
        base_path = (
            Path(__file__).resolve().parent.parent
            / "companion"
            / "templates"
            / "companion"
            / "base.html"
        )
        html_src = base_path.read_text(encoding="utf-8")
        # Opening a session must force-scroll to the bottom on DOMContentLoaded.
        assert "scrollChatToBottom(true);" in html_src
        assert "formatLocalTimestamps(document);\n        scrollChatToBottom(true);" in html_src
        # Drawer stale-close guard must skip only when closed at the SAME open generation.
        assert "if (drawerClosedGen === drawerOpenGen)" in html_src
        assert "if (drawerClosedGen !== drawerOpenGen)" not in html_src
        # Do not reference block-scoped appShell from top-level drawer open/close handlers.
        assert 'if (appShell) appShell.classList.add("is-drawer-open")' not in html_src
        assert 'if (appShell) appShell.classList.remove("is-drawer-open")' not in html_src
        # Hub forms inside #hub-tab-body must be retargeted so submits keep hub tabs intact.
        assert "function retargetHubForms(" in html_src


class TestUiRefinementV2:
    def test_render_safe_markdown_escapes_xss_and_formats_markdown(self) -> None:
        from companion.templatetags.companion_tags import render_safe_markdown

        raw = (
            "Hello **world** and *italics* with `inline_code`.\n"
            "- first item\n"
            "- second item\n"
            "```python\n"
            "print('<script>alert(1)</script>')\n"
            "```\n"
            "<img src=x onerror=alert(1)>"
        )
        rendered = render_safe_markdown(raw)
        assert "<strong>world</strong>" in rendered
        assert "<em>italics</em>" in rendered
        assert '<code class="md-inline-code">inline_code</code>' in rendered
        assert '<ul class="md-list">' in rendered
        assert "<li>first item</li>" in rendered
        assert '<pre class="md-code-block"><code>' in rendered
        assert "<script>" not in rendered
        assert "<img " not in rendered
        assert "&lt;script&gt;" in rendered
        assert "&lt;img src=x onerror=alert(1)&gt;" in rendered

    def test_server_rendered_hubs_and_reflection_sections(
        self, isolated_ui_env: dict[str, Any]
    ) -> None:
        client = Client()
        assert client.login(username="sofia", password="sofia-test-password") is True

        # Each hub renders its initial sub-tab inline server-side (no "Loading..." placeholder)
        for hub_slug, expected_tab, expected_inline_content in (
            ("review", 'data-hub-subtab="drafts"', "Recent Autonomous Changes"),
            ("mind", 'data-hub-subtab="pulses"', "Unreflected messages"),
            ("shelf", 'data-hub-subtab="shelf"', "Send Proposal to Companion"),
            ("mailbox", "Mailbox", "Inbound Ledger"),
            ("room", 'data-hub-subtab="guests"', "Chat Message Portrait Alignment"),
        ):
            resp = client.get(f"/drawers/hub/{hub_slug}/")
            assert resp.status_code == 200
            html_body = resp.content.decode("utf-8")
            assert expected_tab in html_body
            assert expected_inline_content in html_body
            assert "Loading&hellip;" not in html_body

        for section in ("pulses", "memory", "audit", "security"):
            resp = client.get(f"/drawers/reflection/?section={section}")
            assert resp.status_code == 200

    def test_typewriter_and_mobile_sticky_portrait_config_persistence(
        self, isolated_ui_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        cfg_dir = isolated_ui_env["data_dir"].parent / "config"
        shutil.copytree(Path(settings.COMPANION_CONFIG_DIR), cfg_dir)
        monkeypatch.setattr(companion_views, "is_multi_entity_mode", lambda: False)
        with override_settings(COMPANION_CONFIG_DIR=cfg_dir):
            client = Client()
            assert client.login(username="sofia", password="sofia-test-password") is True

            resp = client.post(
                "/config/companion/save/",
                {
                    "crop_x": "-98",
                    "crop_y": "-56",
                    "crop_zoom": "1.0",
                    "portrait_scale": "1",
                    "timezone": "UTC",
                    "shelf_token_cap": "5000",
                    "max_cue_autoload": "2",
                    "associative_recall_mode": "shadow",
                    "associative_min_cosine": "0.62",
                    "associative_cold_min_cosine": "0.78",
                    "associative_max_stm": "2",
                    "associative_max_ltm": "3",
                    "associative_max_tokens": "500",
                    "associative_warm_turns": "6",
                    "associative_dim_turns": "20",
                    "mobile_sticky_portrait": "on",
                    # omit typewriter_enabled -> False
                },
            )
            assert resp.status_code == 200
            page_resp = client.get("/", follow=True)
            assert page_resp.status_code == 200
            page_html = page_resp.content.decode("utf-8")
            assert 'data-typewriter-enabled="0"' in page_html
            assert "is-sticky-mobile-portrait" in page_html
            # Portrait stays in sidebar; composer toolbar holds model picker & turn mode
            sidebar_html = page_html.split('<aside class="sidebar">', 1)[1].split("</aside>", 1)[0]
            assert 'id="portrait-stage"' in sidebar_html
            composer_html = page_html.split('<form', 1)[1]
            assert 'class="composer-toolbar"' in composer_html
            assert 'id="tier-select"' in composer_html
            assert 'id="mode-toggle"' in composer_html

    def test_turn_keeps_shadow_on_top_and_emotion_on_bottom(
        self, isolated_ui_env: dict[str, Any]
    ) -> None:
        con = open_turns_db()
        try:
            sess = create_session(con, title="Order Check", owner_username="sofia")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                speaker="Companion",
                content="Hello **world**",
                shadow_note="Internal shadow check",
                emotion="curious",
                emotion_reasoning="Noticed a pattern",
                status="done",
            )
        finally:
            con.close()

        client = Client()
        assert client.login(username="sofia", password="sofia-test-password") is True
        resp = client.get(f"/sessions/{sess['session_id']}/")
        assert resp.status_code == 200
        html_body = resp.content.decode("utf-8")
        shadow_idx = html_body.index("Internal shadow check")
        body_idx = html_body.index("<strong>world</strong>")
        emotion_idx = html_body.index("Noticed a pattern")
        assert shadow_idx < body_idx < emotion_idx

    def test_streaming_markdown_incremental_renderer_via_node(self) -> None:
        """`sug_cc1a5af1c1bc`: verify incremental streaming markdown, selection/scroll safety, and fail-soft in Node.js."""
        import json
        import subprocess

        node_bin = shutil.which("node")
        assert node_bin, "Node.js binary is required to verify client markdown streaming JS"

        base_path = (
            Path(__file__).resolve().parent.parent
            / "companion"
            / "templates"
            / "companion"
            / "base.html"
        )
        html_src = base_path.read_text(encoding="utf-8")
        start_tok = "      function escapeHtmlStr(s) {"
        end_tok = "      // Per-turn spoken-cadence typewriter controller"
        assert start_tok in html_src and end_tok in html_src
        js_excerpt = html_src.split(start_tok, 1)[1].split(end_tok, 1)[0]
        js_excerpt = start_tok + js_excerpt

        harness = (
            "var timers = [];\n"
            "var fakeNow = 1000;\n"
            "Date.now = function () { return fakeNow; };\n"
            "var streamEl = { scrollHeight: 1000, scrollTop: 950, clientHeight: 100 };\n"
            "var mockSel = { isCollapsed: true, rangeCount: 0, anchorNode: null, focusNode: null };\n"
            "var window = {\n"
            "  getSelection: function () { return mockSel; },\n"
            "  setTimeout: function (fn, ms) { var id = timers.length + 1; timers.push({ id: id, fn: fn, ms: ms, cleared: false }); return id; },\n"
            "  clearTimeout: function (id) { timers.forEach(function (t) { if (t.id === id) t.cleared = true; }); }\n"
            "};\n"
            "var document = {\n"
            "  getElementById: function (id) { return id === 'chat-stream' ? streamEl : null; }\n"
            "};\n"
            + js_excerpt
            + "\n"
            "var assert = require('assert');\n"
            "// 1. Incomplete constructs during streaming\n"
            "var openFence = renderSafeMarkdown('Here:\\n```python\\ndef f():\\n    return 1', { streaming: true });\n"
            "assert(openFence.includes('<pre class=\"md-code-block\"><code>def f():\\n    return 1</code></pre>'), openFence);\n"
            "var fenceHeaderOnly = renderSafeMarkdown('Start\\n```python', { streaming: true });\n"
            "assert(!fenceHeaderOnly.includes('<pre'), fenceHeaderOnly);\n"
            "assert(fenceHeaderOnly.includes('```python'), fenceHeaderOnly);\n"
            "var unclosedInline = renderSafeMarkdown('Use `a*b*', { streaming: true });\n"
            "assert(!unclosedInline.includes('<em>'), unclosedInline);\n"
            "assert(!unclosedInline.includes('<strong>'), unclosedInline);\n"
            "var closedInline = renderSafeMarkdown('Use `a*b*`', { streaming: true });\n"
            "assert(closedInline.includes('<code class=\"md-inline-code\">a*b*</code>'), closedInline);\n"
            "var unclosedBold = renderSafeMarkdown('Look **not closed*', { streaming: true });\n"
            "assert(!unclosedBold.includes('<em>'), unclosedBold);\n"
            "assert(!unclosedBold.includes('<strong>'), unclosedBold);\n"
            "var bareBullet = renderSafeMarkdown('- ', { streaming: true });\n"
            "assert(!bareBullet.includes('<ul'), bareBullet);\n"
            "var listWithTrailing = renderSafeMarkdown('- one\\n- ', { streaming: true });\n"
            "assert(listWithTrailing === '<ul class=\"md-list\"><li>one</li><li></li></ul>', listWithTrailing);\n"
            "// XSS escaping preserved while streaming and final\n"
            "var xss = renderSafeMarkdown('<script>x</script> **ok**', { streaming: true });\n"
            "assert(!xss.includes('<script>') && xss.includes('&lt;script&gt;x&lt;/script&gt; <strong>ok</strong>'), xss);\n"
            "// 2. Tick throttle (80ms) + trailing flush\n"
            "var bodyEl = { _innerHTML: '', _textContent: '', contains: function (n) { return n === bodyEl; } };\n"
            "Object.defineProperty(bodyEl, 'innerHTML', {\n"
            "  get: function () { return bodyEl._innerHTML; },\n"
            "  set: function (v) { bodyEl._innerHTML = v; }\n"
            "});\n"
            "Object.defineProperty(bodyEl, 'textContent', {\n"
            "  get: function () { return bodyEl._textContent; },\n"
            "  set: function (v) { bodyEl._textContent = v; }\n"
            "});\n"
            "var ctrl = { article: { isConnected: true }, bodyEl: bodyEl, renderedText: '**H', mdTimerId: null, lastMdRenderMs: 0, mdStreamFailed: false, mdRenderDeferred: false, sseClosed: false };\n"
            "applyMarkdownBody(ctrl, { force: false }); // first tick renders immediately\n"
            "assert(ctrl.lastMdRenderMs === 1000 && bodyEl.innerHTML === '**H');\n"
            "fakeNow = 1020;\n"
            "ctrl.renderedText = '**Hi**';\n"
            "applyMarkdownBody(ctrl, { force: false }); // throttled at +20ms (< 80ms)\n"
            "assert(bodyEl.innerHTML === '**H');\n"
            "assert(ctrl.mdTimerId !== null);\n"
            "fakeNow = 1090;\n"
            "applyMarkdownBody(ctrl, { force: false }); // >= 80ms -> renders bold\n"
            "assert(bodyEl.innerHTML === '<strong>Hi</strong>', bodyEl.innerHTML);\n"
            "// 3. Selection preservation defers non-final DOM overwrite\n"
            "mockSel = { isCollapsed: false, rangeCount: 1, anchorNode: bodyEl, focusNode: bodyEl };\n"
            "ctrl.renderedText = '**Hi** and *more*';\n"
            "fakeNow = 1200;\n"
            "applyMarkdownBody(ctrl, { force: false });\n"
            "assert(ctrl.mdRenderDeferred === true && bodyEl.innerHTML === '<strong>Hi</strong>');\n"
            "mockSel = { isCollapsed: true, rangeCount: 0, anchorNode: null, focusNode: null };\n"
            "// 4. Scrolled-up reader stays anchored; near-bottom reader auto-scrolls\n"
            "streamEl.scrollHeight = 1200; streamEl.scrollTop = 200; streamEl.clientHeight = 100;\n"
            "fakeNow = 1250;\n"
            "applyMarkdownBody(ctrl, { force: false });\n"
            "assert(bodyEl.innerHTML === '<strong>Hi</strong> and <em>more</em>');\n"
            "assert(streamEl.scrollTop === 200);\n"
            "streamEl.scrollTop = 1080;\n"
            "ctrl.renderedText = 'done';\n"
            "applyMarkdownBody(ctrl, { final: true, force: true });\n"
            "assert(streamEl.scrollTop === 1200);\n"
            "// 5. Fail-soft recovery on render throw\n"
            "var origEscape = escapeHtmlStr;\n"
            "escapeHtmlStr = function () { throw new Error('boom'); };\n"
            "ctrl.renderedText = 'safe fallback text';\n"
            "applyMarkdownBody(ctrl, { force: true });\n"
            "assert(ctrl.mdStreamFailed === true && bodyEl.textContent === 'safe fallback text');\n"
            "escapeHtmlStr = origEscape;\n"
            "applyMarkdownBody(ctrl, { final: true, force: true });\n"
            "assert(ctrl.mdStreamFailed === false && bodyEl.innerHTML === 'safe fallback text');\n"
            "console.log(JSON.stringify({ ok: true }));\n"
        )
        proc = subprocess.run(
            [node_bin, "-e", harness],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Node harness failed: stdout={proc.stdout!r} stderr={proc.stderr!r}"
        assert json.loads(proc.stdout.strip()) == {"ok": True}
