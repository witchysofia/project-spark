"""Tests for Commit 7: Django + HTMX 2 + SSE web interface and portrait state machine."""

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
from PIL import Image

from companion import views as companion_views
from companion.config import ModelTierConfig
from companion.guards.db import (
    create_session,
    create_turn,
    list_session_turns,
    open_turns_db,
)
from companion.llm.client import CompletionResult, LLMClient, StreamChunk
from companion.memory.library import load_library_block
from companion.memory.promotion import propose_memory_update
from companion.portraits import PORTRAIT_STATES, resolve_portrait_filename, resolve_portrait_url


class StrictWebLLMClient(LLMClient):
    """Strict LLM test double matching LLMClient's exact signatures (Pattern §12)."""

    def __init__(
        self,
        stream_rounds: list[list[StreamChunk]],
        complete_results: list[CompletionResult],
    ) -> None:
        super().__init__()
        self._stream_rounds = list(stream_rounds)
        self._complete_results = list(complete_results)
        self.stream_call_count = 0
        self.complete_call_count = 0

    def stream_chat(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[StreamChunk]:
        self.stream_call_count += 1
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
    ) -> CompletionResult:
        self.complete_call_count += 1
        return self._complete_results.pop(0)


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
def isolated_web_env(tmp_path: Path) -> Iterator[dict[str, Any]]:
    """Isolated data dir + clean auth_user state in pytest's temporary django.sqlite."""
    from companion.memory.library import materialize_starter_library
    from companion.memory.shelf import materialize_starter_shelf

    data_dir = tmp_path / "data"
    materialize_starter_shelf(data_dir / "shelf", src_dir=Path(settings.COMPANION_DATA_DIR) / "shelf")
    materialize_starter_library(data_dir / "library", src_dir=Path(settings.COMPANION_DATA_DIR) / "library")
    for sub in ("db", "drafts", "diary", "eras", "archive"):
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


def _logged_in_primary_client(*, enforce_csrf_checks: bool = False) -> Client:
    client = Client(enforce_csrf_checks=enforce_csrf_checks)
    assert client.login(username="sofia", password="sofia-test-password") is True
    return client


class TestPortraitsAndStaticAssets:
    def test_all_nine_placeholder_pngs_exist_and_share_native_dimensions(self) -> None:
        portraits_dir = Path(settings.COMPANION_STATIC_DIR) / "portraits"
        sizes = set()
        for state in PORTRAIT_STATES:
            path = portraits_dir / f"{state}.png"
            assert path.is_file(), f"missing portrait placeholder: {path}"
            with Image.open(path) as img:
                assert img.format == "PNG"
                sizes.add(img.size)
        assert sizes == {(256, 256)}, f"portraits must all be 256x256, got {sizes}"

    def test_missing_portrait_falls_back_cleanly_to_neutral_png(
        self, tmp_path: Path
    ) -> None:
        pdir = tmp_path / "portraits"
        pdir.mkdir()
        (pdir / "neutral.png").write_bytes(b"fake-png")

        assert resolve_portrait_filename("intrigued", portraits_dir=pdir) == "neutral.png"
        assert (
            resolve_portrait_url("flustered", portraits_dir=pdir)
            == "/static/portraits/neutral.png"
        )
        assert (
            resolve_portrait_filename("../../../etc/passwd", portraits_dir=pdir)
            == "neutral.png"
        )

    def test_preload_urls_dynamically_include_custom_portrait_pngs(
        self, tmp_path: Path
    ) -> None:
        from companion.portraits import all_portrait_preload_urls

        pdir = tmp_path / "portraits"
        pdir.mkdir()
        (pdir / "neutral.png").write_bytes(b"png")
        (pdir / "no_portrait.png").write_bytes(b"png")
        (pdir / "wistful.png").write_bytes(b"png")
        (pdir / "awe.png").write_bytes(b"png")
        # Non-PNGs, dotfiles, and invalid slugs must be ignored.
        (pdir / "notes.txt").write_text("ignore", encoding="utf-8")
        (pdir / ".hidden.png").write_bytes(b"png")
        (pdir / "Bad Name.png").write_bytes(b"png")

        urls = all_portrait_preload_urls(portraits_dir=pdir)
        assert "/static/portraits/neutral.png" in urls
        assert "/static/portraits/no_portrait.png" in urls
        assert "/static/portraits/wistful.png" in urls
        assert "/static/portraits/awe.png" in urls
        assert all("notes.txt" not in u and ".hidden.png" not in u and "Bad Name.png" not in u for u in urls)
        assert len(urls) == len(set(urls))

    def test_vendored_htmx_and_sse_exist_and_page_has_zero_cdn_links(
        self, isolated_web_env: dict[str, Any]
    ) -> None:
        js_dir = Path(settings.COMPANION_STATIC_DIR) / "js"
        assert (js_dir / "htmx.min.js").is_file()
        assert (js_dir / "sse.js").is_file()

        client = _logged_in_primary_client()
        resp = client.get("/", follow=True)
        assert resp.status_code == 200
        html_body = resp.content.decode("utf-8")
        assert "/static/js/htmx.min.js" in html_body
        assert "/static/js/sse.js" in html_body
        assert "https://" not in html_body
        assert "http://" not in html_body
        # Never place hx-ext="sse" on <body>.
        body_tag = html_body.split("<body", 1)[1].split(">", 1)[0]
        assert 'hx-ext="sse"' not in body_tag
        # All portrait PNGs are preloaded.
        for state in PORTRAIT_STATES:
            assert f'rel="preload" as="image" href="/static/portraits/{state}.png"' in html_body
        # Model selector groups models under local / cheap / premium optgroups.
        for tier_label in ("local", "cheap", "premium"):
            assert f'<optgroup label="{tier_label}">' in html_body
        # Local favicon declared so browsers do not 404 on /favicon.ico.
        assert 'rel="icon" type="image/png" href="/static/portraits/neutral.png"' in html_body
        # Portrait stage lives inside the toggleable <aside id="portrait-dock"> rather than above #chat-stream.
        dock_html = html_body.split('<aside id="portrait-dock"', 1)[1].split("</aside>", 1)[0]
        assert 'id="portrait-stage"' in dock_html
        assert 'id="portrait-dock-toggle"' in html_body


class TestTwoStepPostAndSseFlow:
    def test_post_message_creates_turns_returns_oob_thinking_and_sse_connect(
        self, isolated_web_env: dict[str, Any]
    ) -> None:
        con = open_turns_db()
        try:
            sess = create_session(con, title="Evening", owner_username="sofia")
        finally:
            con.close()

        client = _logged_in_primary_client()
        resp = client.post(
            f"/sessions/{sess['session_id']}/messages/",
            {"message": "Are you still awake?", "tier": "cheap"},
        )
        assert resp.status_code == 200
        html_body = resp.content.decode("utf-8")

        con = open_turns_db()
        try:
            turns = list_session_turns(con, sess["session_id"])
        finally:
            con.close()

        assert len(turns) == 2
        user_turn, assistant_turn = turns[0], turns[1]
        assert user_turn["role"] == "user"
        assert user_turn["status"] == "done"
        assert assistant_turn["role"] == "assistant"
        assert assistant_turn["status"] == "pending"
        assert assistant_turn["chip_id"] == "cheap"

        assert "Are you still awake?" in html_body
        assert 'hx-swap-oob="innerHTML"' in html_body
        assert 'data-portrait-state="thinking"' in html_body
        assert "/static/portraits/thinking.png" in html_body
        assert 'hx-ext="sse"' in html_body
        assert f'sse-connect="/turns/{assistant_turn["turn_id"]}/stream/"' in html_body
        assert 'sse-close="done"' in html_body

    def test_stream_turn_emits_exact_event_order_and_is_idempotent_on_replay(
        self, isolated_web_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake_llm = StrictWebLLMClient(
            stream_rounds=[
                [
                    StreamChunk("text", "<shadow>No block needed.</shadow>\nStill "),
                    StreamChunk("text", "awake."),
                    StreamChunk(
                        "done",
                        model="gpt-4o-mini",
                        endpoint="https://api.openai.com/v1/chat/completions",
                        prompt_tokens=210,
                        completion_tokens=11,
                    ),
                ]
            ],
            complete_results=[
                CompletionResult(
                    content="smug",
                    tool_calls=(),
                    chip_id="cheap",
                    model="gpt-4o-mini",
                    endpoint="https://api.openai.com/v1/chat/completions",
                    prompt_tokens=45,
                    completion_tokens=1,
                )
            ],
        )
        monkeypatch.setattr(companion_views, "get_llm_client", lambda: fake_llm)

        con = open_turns_db()
        try:
            sess = create_session(con, title="SSE Test", owner_username="sofia")
        finally:
            con.close()

        client = _logged_in_primary_client()
        post_resp = client.post(
            f"/sessions/{sess['session_id']}/messages/",
            {"message": "Still up?", "tier": "cheap"},
        )
        assert post_resp.status_code == 200

        con = open_turns_db()
        try:
            turns = list_session_turns(con, sess["session_id"])
        finally:
            con.close()
        assistant_turn_id = turns[1]["turn_id"]

        # First stream request executes the turn loop.
        resp = client.get(f"/turns/{assistant_turn_id}/stream/")
        assert resp.status_code == 200
        assert resp["Content-Type"].startswith("text/event-stream")
        assert resp["Cache-Control"] == "no-cache"
        assert resp["X-Accel-Buffering"] == "no"

        raw_wire = b"".join(resp.streaming_content).decode("utf-8")
        frames = _parse_sse_frames(raw_wire)

        names = [name for name, _ in frames]
        assert names[0] == "shadow"
        assert names[1] == "portrait"
        assert 'data-portrait-state="talking"' in frames[1][1]
        assert "is-talking" in frames[1][1]
        assert all(n == "token" for n in names[2:-3])
        assert "".join(d for n, d in frames if n == "token") == "Still awake."
        assert names[-3] == "portrait"
        assert 'data-portrait-state="smug"' in frames[-3][1]
        assert "/static/portraits/smug.png" in frames[-3][1]
        assert names[-2] == "emotion"
        assert "emotion: smug" in frames[-2][1]
        assert names[-1] == "done"
        assert fake_llm.stream_call_count == 1
        assert fake_llm.complete_call_count == 1

        # Second stream request (reconnect replay) MUST be idempotent and NOT call LLM again!
        replay_resp = client.get(f"/turns/{assistant_turn_id}/stream/")
        replay_wire = b"".join(replay_resp.streaming_content).decode("utf-8")
        replay_frames = _parse_sse_frames(replay_wire)
        assert [name for name, _ in replay_frames] == ["shadow", "token", "portrait", "emotion", "done"]
        assert "Still awake." in replay_frames[1][1]
        assert 'data-portrait-state="smug"' in replay_frames[2][1]
        assert fake_llm.stream_call_count == 1
        assert fake_llm.complete_call_count == 1

        # Reloading the session restores the last settled emotion ('smug').
        reload_resp = client.get(f"/sessions/{sess['session_id']}/")
        assert reload_resp.status_code == 200
        reload_html = reload_resp.content.decode("utf-8")
        assert 'data-portrait-state="smug"' in reload_html
        assert "/static/portraits/smug.png" in reload_html


class TestDrawersAndCsrfEnforcement:
    def test_draft_approve_and_reject_enforce_csrf_and_update_disk_state(
        self, isolated_web_env: dict[str, Any]
    ) -> None:
        data_dir = isolated_web_env["data_dir"]
        draft_approve = propose_memory_update(
            target="data/library/human.json",
            operation="upsert_claim",
            payload={
                "claim": {
                    "id": "human-99",
                    "text": "Sofia prefers tea after midnight.",
                    "evidence": "TOLD",
                    "status": "active",
                }
            },
            rationale="Mentioned directly.",
            drafts_dir=data_dir / "drafts",
        )
        draft_reject = propose_memory_update(
            target="data/library/interests.json",
            operation="upsert_claim",
            payload={
                "claim": {
                    "id": "int-99",
                    "text": "Unwanted note.",
                    "evidence": "TOLD",
                    "status": "active",
                }
            },
            rationale="Should be rejected.",
            drafts_dir=data_dir / "drafts",
        )

        csrf_client = _logged_in_primary_client(enforce_csrf_checks=True)

        # Missing CSRF token -> 403 Forbidden on both endpoints!
        assert (
            csrf_client.post(f"/drafts/{draft_approve['draft_id']}/approve/").status_code
            == 403
        )
        assert (
            csrf_client.post(f"/drafts/{draft_reject['draft_id']}/reject/").status_code
            == 403
        )

        get_resp = csrf_client.get("/", follow=True)
        assert get_resp.status_code == 200
        token = csrf_client.cookies["csrftoken"].value

        ok_approve = csrf_client.post(
            f"/drafts/{draft_approve['draft_id']}/approve/",
            {"csrfmiddlewaretoken": token},
        )
        assert ok_approve.status_code == 200
        human_block = load_library_block("human", library_dir=data_dir / "library")
        assert human_block is not None
        assert any(c.id == "human-99" for c in human_block.claims)

        # Reject with valid CSRF token + required written justification -> 200 and denied_justified without altering interests.json.
        interests_before = (data_dir / "library" / "interests.json").read_text(encoding="utf-8")
        ok_reject = csrf_client.post(
            f"/drafts/{draft_reject['draft_id']}/reject/",
            {
                "csrfmiddlewaretoken": token,
                "review_note": "Not accurate enough yet.",
            },
        )
        assert ok_reject.status_code == 200
        assert "denied_justified" in ok_reject.content.decode("utf-8")
        assert (
            data_dir / "library" / "interests.json"
        ).read_text(encoding="utf-8") == interests_before

    def test_shelf_and_diary_drawers_render_cleanly(
        self, isolated_web_env: dict[str, Any]
    ) -> None:
        client = _logged_in_primary_client()
        shelf_resp = client.get("/drawers/shelf/")
        assert shelf_resp.status_code == 200
        shelf_html = shelf_resp.content.decode("utf-8")
        assert "charter.md" in shelf_html
        assert "voice_anchors.md" in shelf_html
        assert "Estimated tokens:" in shelf_html

        diary_resp = client.get("/drawers/diary/")
        assert diary_resp.status_code == 200
        assert "Private Diary" in diary_resp.content.decode("utf-8")

    def test_write_diary_ui_button_uses_explicit_premium_tier_and_hides_prose(
        self, isolated_web_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        captured_tiers: list[str] = []
        secret_text = "ULTRA_PRIVATE_UI_DIARY_SECRET_7741"

        class CapturingDiaryClient(LLMClient):
            def complete(
                self,
                tier: ModelTierConfig,
                *,
                system_prompt: str,
                messages: list[dict[str, Any]],
                tools: list[dict[str, Any]] | None = None,
                max_tokens: int | None = None,
                temperature: float | None = None,
            ) -> CompletionResult:
                captured_tiers.append(tier.chip_id)
                return CompletionResult(
                    content=f"DECISION: WRITE\nQuiet evening entry. {secret_text}",
                    tool_calls=(),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=50,
                    completion_tokens=6,
                )

        monkeypatch.setattr(companion_views, "get_llm_client", lambda: CapturingDiaryClient())

        con = open_turns_db()
        try:
            sess = create_session(con, title="Evening", owner_username="sofia")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                status="done",
                content="Good evening.",
                started_at=10.0,
                finished_at=10.0,
            )
        finally:
            con.close()

        client = _logged_in_primary_client()
        resp = client.post("/diary/write/")
        assert resp.status_code == 200
        html_body = resp.content.decode("utf-8")
        assert captured_tiers == ["premium"]
        assert "chip=premium" in html_body
        assert "1 entry" in html_body
        # Endpoint-enforced privacy: prose never appears in HTTP response.
        assert secret_text not in html_body

    def test_session_reload_defaults_to_neutral_when_no_assistant_turns_exist(
        self, isolated_web_env: dict[str, Any]
    ) -> None:
        con = open_turns_db()
        try:
            sess = create_session(con, title="Fresh", owner_username="sofia")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                status="done",
                content="Hello",
                started_at=10.0,
                finished_at=10.0,
            )
        finally:
            con.close()

        client = _logged_in_primary_client()
        resp = client.get(f"/sessions/{sess['session_id']}/")
        assert resp.status_code == 200
        assert 'data-portrait-state="neutral"' in resp.content.decode("utf-8")

    def test_delete_session_enforces_csrf_and_removes_session_and_turns(
        self, isolated_web_env: dict[str, Any]
    ) -> None:
        con = open_turns_db()
        try:
            sess = create_session(con, title="Throwaway", owner_username="sofia")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                status="done",
                content="Test message",
                started_at=10.0,
                finished_at=10.0,
            )
        finally:
            con.close()

        csrf_client = _logged_in_primary_client(enforce_csrf_checks=True)
        assert (
            csrf_client.post(f"/sessions/{sess['session_id']}/delete/").status_code
            == 403
        )

        csrf_client.get("/", follow=True)
        token = csrf_client.cookies["csrftoken"].value
        resp = csrf_client.post(
            f"/sessions/{sess['session_id']}/delete/",
            {"csrfmiddlewaretoken": token},
        )
        assert resp.status_code == 302

        con = open_turns_db()
        try:
            assert list_session_turns(con, sess["session_id"]) == []
            assert (
                con.execute(
                    "SELECT COUNT(*) FROM sessions WHERE session_id = ?",
                    (sess["session_id"],),
                ).fetchone()[0]
                == 0
            )
        finally:
            con.close()

    def test_error_turns_render_as_system_error_and_are_excluded_from_diary_and_archive(
        self, isolated_web_env: dict[str, Any]
    ) -> None:
        from companion.guards.db import list_unrecorded_turns
        from companion.memory.router import search_archive

        con = open_turns_db()
        try:
            sess = create_session(con, title="Err Session", owner_username="sofia")
            err_turn = create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                status="error",
                content="[Turn failed: HTTP 400 UNIQUE_ERR_MARKER_77]",
                chip_id="premium",
                model="gemini-3.8-flash",
                started_at=10.0,
                finished_at=11.0,
            )
            assert list_unrecorded_turns(con) == []
        finally:
            con.close()

        # Excluded from Tier 3 search_archive
        arch = search_archive("UNIQUE_ERR_MARKER_77")
        assert arch["total"] == 0

        # Rendered as distinct System Error card (not an Azoth bubble)
        client = _logged_in_primary_client()
        resp = client.get(f"/sessions/{sess['session_id']}/")
        assert resp.status_code == 200
        html_body = resp.content.decode("utf-8")
        assert 'class="msg msg-error"' in html_body
        assert '<span class="msg-author">System Error</span>' in html_body
        assert "excluded from history &amp; diary" in html_body

        # Replaying errored turn stream is idempotent and does not re-call LLM
        replay = client.get(f"/turns/{err_turn['turn_id']}/stream/")
        wire = b"".join(replay.streaming_content).decode("utf-8")
        assert "system error | excluded from history &amp; diary" in wire

