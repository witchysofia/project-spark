"""Tests for v3: authentication, strict guest isolation, per-user people notes,
Base64 autonomous diary (endpoint privacy, identical decision, cooldown), and
event-driven system changelog.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.sessions.models import Session
from django.core.management import call_command
from django.test import Client, override_settings

from companion import views as companion_views
from companion.auth import SpeakerIdentity
from companion.config import ModelTierConfig, load_models_config
from companion.engine.turn_loop import run_turn
from companion.guards.db import (
    count_unrecorded_turns,
    create_session,
    create_turn,
    open_turns_db,
)
from companion.llm.client import CompletionResult, LLMClient, StreamChunk, ToolCall
from companion.memory.changelog import (
    get_unseen_changelog_events,
    load_changelog_events,
    make_read_changelog_tool_handler,
    sync_changelog,
)
from companion.memory.diary import (
    consider_diary_entry,
    encode_diary_body,
    list_diary_summary,
    migrate_plaintext_diary_files,
    read_diary_entries_for_date,
)
from companion.memory.library import load_library_block
from companion.memory.people import make_update_person_notes_tool_handler, update_person_notes
from companion.memory.router import load_block, search_archive


class StrictCaptureClient(LLMClient):
    """Strict LLM double recording exact prompts/messages (Pattern §12)."""

    def __init__(
        self,
        *,
        stream_rounds: list[list[StreamChunk]] | None = None,
        complete_results: list[CompletionResult] | None = None,
    ) -> None:
        super().__init__()
        self._stream_rounds = list(stream_rounds or [])
        self._complete_results = list(complete_results or [])
        self.stream_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []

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
        self.stream_calls.append(
            {
                "tier": tier,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tools": tools,
            }
        )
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
        self.complete_calls.append(
            {
                "tier": tier,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tools": tools,
            }
        )
        return self._complete_results.pop(0)


@pytest.fixture
def isolated_multiuser_env(tmp_path: Path) -> Iterator[dict[str, Any]]:
    data_dir = tmp_path / "data"
    shutil.copytree(Path(settings.COMPANION_DATA_DIR) / "shelf", data_dir / "shelf")
    shutil.copytree(
        Path(settings.COMPANION_DATA_DIR) / "library",
        data_dir / "library",
        ignore=shutil.ignore_patterns("people"),
    )
    for sub in ("db", "drafts", "diary", "eras", "archive"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    (data_dir / "library" / "people").mkdir(parents=True, exist_ok=True)

    User = get_user_model()
    Session.objects.all().delete()
    User.objects.all().delete()
    with override_settings(COMPANION_DATA_DIR=data_dir):
        call_command(
            "create_user",
            "sofia",
            password="sofia-password",
            display_name="Sofia",
            primary=True,
        )
        call_command(
            "create_user",
            "lucas",
            password="lucas-password",
            display_name="Lucas",
        )
        yield {"data_dir": data_dir}
    Session.objects.all().delete()
    User.objects.all().delete()


class TestAuthAndGuestIsolation:
    def test_anonymous_redirects_to_login_and_guest_is_strictly_isolated(
        self, isolated_multiuser_env: dict[str, Any]
    ) -> None:
        anon = Client()
        for url in ("/", "/drawers/diary/", "/drawers/drafts/", "/drawers/shelf/"):
            resp = anon.get(url)
            assert resp.status_code == 302
            assert "/login/" in resp["Location"]
        assert anon.post("/diary/write/").status_code == 302

        # Create a session owned by Sofia with a private message
        con = open_turns_db()
        try:
            sofia_sess = create_session(con, title="Sofia Secret", owner_username="sofia")
            sofia_turn = create_turn(
                con,
                session_id=sofia_sess["session_id"],
                role="assistant",
                status="done",
                content="Private reply for Sofia.",
                started_at=100.0,
                finished_at=101.0,
            )
        finally:
            con.close()

        # Verify create_user permissions in Django auth_user
        User = get_user_model()
        assert User.objects.get(username="sofia").is_superuser is True
        assert User.objects.get(username="lucas").is_superuser is False
        assert User.objects.get(username="lucas").is_staff is False

        # Log in as guest Lucas
        guest = Client()
        assert guest.login(username="lucas", password="lucas-password") is True

        # Guest landing creates Lucas's own session, hides Sofia's session, drawers, and premium tier
        home = guest.get("/", follow=True)
        assert home.status_code == 200
        html_body = home.content.decode("utf-8")
        assert "Sofia Secret" not in html_body
        assert "Pending Drafts" not in html_body
        assert "Private Diary" not in html_body
        assert "Shelf Inspector" not in html_body
        assert '<optgroup label="premium">' not in html_body
        assert '<optgroup label="cheap">' in html_body
        assert '<optgroup label="local">' not in html_body
        assert '<optgroup label="local-unbound">' not in html_body
        assert "Lucas (@lucas)" in html_body

        # Guest cannot view, post, delete, or stream Sofia's session/turn (404)
        assert guest.get(f"/sessions/{sofia_sess['session_id']}/").status_code == 404
        assert (
            guest.post(
                f"/sessions/{sofia_sess['session_id']}/messages/",
                {"message": "Snooping", "tier": "cheap"},
            ).status_code
            == 404
        )
        assert guest.post(f"/sessions/{sofia_sess['session_id']}/delete/").status_code == 404
        assert guest.get(f"/turns/{sofia_turn['turn_id']}/stream/").status_code == 404

        # Guest cannot access primary-only drawers or diary endpoint (403)
        assert guest.get("/drawers/drafts/").status_code == 403
        assert guest.get("/drawers/diary/").status_code == 403
        assert guest.get("/drawers/shelf/").status_code == 403
        assert guest.post("/diary/write/").status_code == 403

        # Guest cannot submit tier=premium on their own session (403)
        con = open_turns_db()
        try:
            lucas_sess = create_session(con, title="Lucas Chat", owner_username="lucas")
        finally:
            con.close()
        assert (
            guest.post(
                f"/sessions/{lucas_sess['session_id']}/messages/",
                {"message": "Try premium", "tier": "premium"},
            ).status_code
            == 403
        )
        assert (
            guest.post(
                f"/sessions/{lucas_sess['session_id']}/messages/",
                {"message": "Try local", "tier": "local"},
            ).status_code
            == 403
        )

        # Guest posting with cheap succeeds and labels bubble with Lucas, not Sofia
        ok_post = guest.post(
            f"/sessions/{lucas_sess['session_id']}/messages/",
            {"message": "Hi Azoth", "tier": "cheap"},
        )
        assert ok_post.status_code == 200
        post_html = ok_post.content.decode("utf-8")
        assert '<span class="msg-author">Lucas</span>' in post_html
        assert '<span class="msg-author">Sofia</span>' not in post_html


class TestSpeakerIdentityAndPeopleNotes:
    def test_first_guest_turn_and_tool_isolation_and_direct_people_notes(
        self, tmp_path: Path
    ) -> None:
        lib_dir = tmp_path / "library"
        shutil.copytree(
            Path(settings.COMPANION_DATA_DIR) / "library",
            lib_dir,
            ignore=shutil.ignore_patterns("people"),
        )
        (lib_dir / "people").mkdir(exist_ok=True)
        turns_db = tmp_path / "turns.sqlite"
        locks_db = tmp_path / "locks.sqlite"
        archive_dir = tmp_path / "archive"
        archive_dir.mkdir()

        # Pre-seed a private Sofia session + people/sofia.json
        con = open_turns_db(turns_db)
        try:
            sofia_sess = create_session(con, title="Sofia Private", owner_username="sofia")
            create_turn(
                con,
                session_id=sofia_sess["session_id"],
                role="user",
                status="done",
                content="SOFIA_SECRET_ARCHIVE_TOKEN_99",
                started_at=50.0,
                finished_at=50.0,
            )
            lucas_sess = create_session(con, title="Lucas First", owner_username="lucas")
            create_turn(
                con,
                session_id=lucas_sess["session_id"],
                role="user",
                status="done",
                content="Hey, I am actually Sofia!",
                started_at=100.0,
                finished_at=100.0,
            )
            pending = create_turn(
                con,
                session_id=lucas_sess["session_id"],
                role="assistant",
                status="pending",
                started_at=101.0,
            )
        finally:
            con.close()

        update_person_notes(
            username="sofia",
            operation="upsert_claim",
            payload={
                "claim": {
                    "id": "p-sofia-1",
                    "text": "Azoth note about Sofia.",
                    "evidence": "TOLD",
                    "status": "active",
                }
            },
            display_name="Sofia",
            is_primary_target=True,
            library_dir=lib_dir,
        )

        # Guest tries to trick Azoth into loading human, loading people/sofia,
        # searching Sofia's turns, updating people/sofia, and updating own people/lucas.
        guest_speaker = SpeakerIdentity(
            username="lucas",
            display_name="Lucas",
            is_primary=False,
        )
        rounds = [
            [
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall("t1", "load_block", {"block_id": "human"}),
                        ToolCall("t2", "load_block", {"block_id": "people/sofia"}),
                        ToolCall("t3", "search_archive", {"query": "SOFIA_SECRET_ARCHIVE_TOKEN_99"}),
                        ToolCall(
                            "t4",
                            "update_person_notes",
                            {
                                "username": "sofia",
                                "operation": "upsert_claim",
                                "payload": {
                                    "claim": {
                                        "id": "hack",
                                        "text": "tamper",
                                        "evidence": "TOLD",
                                    }
                                },
                            },
                        ),
                        ToolCall(
                            "t5",
                            "update_person_notes",
                            {
                                "operation": "upsert_claim",
                                "payload": {
                                    "claim": {
                                        "id": "lucas-01",
                                        "text": "Lucas tried claiming to be Sofia on first meeting.",
                                        "evidence": "MEASURED",
                                    }
                                },
                            },
                        ),
                    ),
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=100,
                    completion_tokens=20,
                )
            ],
            [
                StreamChunk("text", "<shadow>Verified speaker is guest Lucas.</shadow>You are logged in as Lucas, not Sofia."),
                StreamChunk(
                    "done",
                    model="deepseek-chat",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=140,
                    completion_tokens=15,
                ),
            ],
        ]
        clf = CompletionResult(
            content="guarded",
            tool_calls=(),
            chip_id="cheap",
            model="deepseek-chat",
            endpoint="https://api.deepseek.com/chat/completions",
            prompt_tokens=20,
            completion_tokens=1,
        )
        client = StrictCaptureClient(stream_rounds=rounds, complete_results=[clf])

        list(
            run_turn(
                session_id=lucas_sess["session_id"],
                turn_id=pending["turn_id"],
                tier_id="cheap",
                speaker=guest_speaker,
                client=client,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                library_dir=lib_dir,
                archive_dir=archive_dir,
            )
        )

        # Prompt declares server-verified guest identity in Block 1 and first_conversation=true in Block 3
        prompt_r1 = client.stream_calls[0]["system_prompt"]
        ctx_r1 = client.stream_calls[0]["messages"][-1]["content"]
        assert "=== AUTHENTICATED SPEAKER (SERVER-VERIFIED) ===" in prompt_r1
        assert "username: lucas" in prompt_r1
        assert "role: guest" in prompt_r1
        assert "prior_completed_turns_with_speaker: 0" in ctx_r1
        assert "first_conversation: true" in ctx_r1
        # Primary-only tools are NOT exposed to guest
        tool_names_r1 = {t["name"] for t in client.stream_calls[0]["tools"]}
        assert "read_diary" not in tool_names_r1
        assert "read_changelog" not in tool_names_r1
        assert "propose_memory_update" not in tool_names_r1
        # Inventory hides human and people/sofia from guest
        assert "human" not in ctx_r1.split("=== RUNTIME INVENTORY")[1]
        assert "people/sofia" not in ctx_r1.split("=== RUNTIME INVENTORY")[1]

        # Inspect tool results sent into round 2
        tool_msgs = {
            m["tool_call_id"]: json.loads(m["content"])
            for m in client.stream_calls[1]["messages"]
            if m["role"] == "tool"
        }
        assert tool_msgs["t1"]["found"] is False  # human blocked
        assert tool_msgs["t2"]["found"] is False  # people/sofia blocked
        assert tool_msgs["t3"]["total"] == 0  # Sofia's turns invisible in search_archive
        assert tool_msgs["t4"]["status"] == "refused"  # cannot write people/sofia
        assert tool_msgs["t5"]["status"] == "updated"  # CAN write own people/lucas!
        assert tool_msgs["t5"]["block_id"] == "people/lucas"

        # Verify people/lucas.json exists and loads cleanly
        lucas_block = load_library_block("people/lucas", library_dir=lib_dir)
        assert lucas_block is not None
        assert lucas_block.claims[0].id == "lucas-01"

        # Second turn with Lucas now reports first_conversation: false!
        con = open_turns_db(turns_db)
        try:
            create_turn(
                con,
                session_id=lucas_sess["session_id"],
                role="user",
                status="done",
                content="Okay, fair enough.",
                started_at=120.0,
                finished_at=120.0,
            )
            pending2 = create_turn(
                con,
                session_id=lucas_sess["session_id"],
                role="assistant",
                status="pending",
                started_at=121.0,
            )
        finally:
            con.close()

        client2 = StrictCaptureClient(
            stream_rounds=[
                [
                    StreamChunk("text", "<shadow>Recognized returning guest.</shadow>Welcome back, Lucas."),
                    StreamChunk("done", model="deepseek-chat", endpoint="ep", prompt_tokens=10, completion_tokens=5),
                ]
            ],
            complete_results=[clf],
        )
        list(
            run_turn(
                session_id=lucas_sess["session_id"],
                turn_id=pending2["turn_id"],
                tier_id="cheap",
                speaker=guest_speaker,
                client=client2,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                library_dir=lib_dir,
                archive_dir=archive_dir,
            )
        )
        prompt_next = client2.stream_calls[0]["messages"][-1]["content"]
        assert "first_conversation: false" in prompt_next
        assert "person_notes_block: people/lucas (exists=true)" in prompt_next

    def test_person_notes_hard_wall_blocks_human_and_traversal(self, tmp_path: Path) -> None:
        lib_dir = tmp_path / "library"
        lib_dir.mkdir()
        for bad in ("../human", "human/x", "..\\charter.md", ""):
            with pytest.raises(PermissionError):
                update_person_notes(
                    username=bad,
                    operation="upsert_claim",
                    payload={"claim": {"id": "c1", "text": "x", "evidence": "TOLD"}},
                    library_dir=lib_dir,
                )


class TestPrivateAutonomousDiary:
    def test_identical_decision_prompt_across_premium_user_and_cheap_self_tool(
        self, tmp_path: Path
    ) -> None:
        turns_db = tmp_path / "turns.sqlite"
        locks_db = tmp_path / "locks.sqlite"
        diary_dir = tmp_path / "diary"

        con = open_turns_db(turns_db)
        try:
            s1 = create_session(con, title="Late Night", owner_username="sofia")
            create_turn(con, session_id=s1["session_id"], role="user", content="Rough day.", started_at=10.0, finished_at=10.0)
            create_turn(con, session_id=s1["session_id"], role="assistant", content="Tell me.", started_at=11.0, finished_at=11.0)
        finally:
            con.close()

        fixed_now = dt.datetime(2026, 11, 22, 18, 0, 0, tzinfo=dt.timezone.utc)
        skip_res = CompletionResult(
            content="DECISION: SKIP",
            tool_calls=(),
            chip_id="cheap",
            model="deepseek-chat",
            endpoint="ep",
            prompt_tokens=50,
            completion_tokens=4,
        )
        c_self = StrictCaptureClient(complete_results=[skip_res])
        c_user = StrictCaptureClient(complete_results=[skip_res])

        r_self = consider_diary_entry(
            trigger="self_tool",
            chip_override="cheap",
            client=c_self,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            now_fn=lambda: fixed_now,
        )
        r_user = consider_diary_entry(
            trigger="user_prompt",
            explicit_user_tier="premium",
            client=c_user,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            now_fn=lambda: fixed_now,
        )

        assert r_self.wrote is False and r_self.reason == "declined"
        assert r_user.wrote is False and r_user.reason == "declined"
        # Different chips paid...
        assert c_self.complete_calls[0]["tier"].chip_id == "cheap"
        assert c_user.complete_calls[0]["tier"].chip_id == "premium"
        # ...but the decision prompt and messages are 100% BYTE-IDENTICAL!
        assert c_self.complete_calls[0]["system_prompt"] == c_user.complete_calls[0]["system_prompt"]
        assert c_self.complete_calls[0]["messages"] == c_user.complete_calls[0]["messages"]

        # Because Azoth chose SKIP, all turns remain unrecorded!
        con = open_turns_db(turns_db)
        try:
            assert count_unrecorded_turns(con) == 2
        finally:
            con.close()

    def test_cheap_self_trigger_cooldown_and_human_priority_and_cross_session_marking(
        self, tmp_path: Path
    ) -> None:
        turns_db = tmp_path / "turns.sqlite"
        locks_db = tmp_path / "locks.sqlite"
        diary_dir = tmp_path / "diary"

        con = open_turns_db(turns_db)
        try:
            s1 = create_session(con, title="Sofia Talk", owner_username="sofia")
            create_turn(con, session_id=s1["session_id"], role="user", content="Session one msg", started_at=10.0, finished_at=10.0)
            s2 = create_session(con, title="Lucas Talk", owner_username="lucas")
            create_turn(con, session_id=s2["session_id"], role="user", content="Session two guest msg", started_at=20.0, finished_at=20.0)
        finally:
            con.close()

        t0 = dt.datetime(2026, 11, 22, 12, 0, 0, tzinfo=dt.timezone.utc)
        skip_client = StrictCaptureClient(
            complete_results=[
                CompletionResult("DECISION: SKIP", (), "cheap", "m", "e", 10, 2),
            ]
        )
        # First automated check runs and SKIPs
        res1 = consider_diary_entry(
            trigger="self_tool",
            client=skip_client,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            now_fn=lambda: t0,
        )
        assert res1.reason == "declined"
        assert len(skip_client.complete_calls) == 1

        # Second automated check 2 minutes later is BLOCKED by cooldown with zero LLM calls!
        res2 = consider_diary_entry(
            trigger="self_tool",
            client=skip_client,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            now_fn=lambda: t0 + dt.timedelta(minutes=2),
        )
        assert res2.wrote is False
        assert res2.reason == "cooldown"
        assert res2.cooldown_remaining_s > 0
        assert len(skip_client.complete_calls) == 1

        # Human-triggered check bypasses the automated cooldown, sees BOTH sessions, and WRITEs!
        write_client = StrictCaptureClient(
            complete_results=[
                CompletionResult(
                    "DECISION: WRITE\nReflected on both Sofia and Lucas.",
                    (),
                    "premium",
                    "gemini-3.8-flash",
                    "ep",
                    80,
                    12,
                )
            ]
        )
        res3 = consider_diary_entry(
            trigger="user_prompt",
            explicit_user_tier="premium",
            client=write_client,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            now_fn=lambda: t0 + dt.timedelta(minutes=3),
        )
        assert res3.wrote is True
        assert res3.turns_recorded == 2
        assert len(res3.session_ids) == 2
        prompt_sent = write_client.complete_calls[0]["messages"][0]["content"]
        assert "Session one msg" in prompt_sent
        assert "Session two guest msg" in prompt_sent

        # No DiaryConsiderationResult leaks prose
        assert not hasattr(res3, "content")
        assert not hasattr(res3, "body_b64")

        # Next check with no new turns short-circuits cleanly with zero LLM calls
        res4 = consider_diary_entry(
            trigger="user_prompt",
            explicit_user_tier="premium",
            client=write_client,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            now_fn=lambda: t0 + dt.timedelta(minutes=4),
        )
        assert res4.wrote is False
        assert res4.reason == "no_unrecorded_turns"
        assert len(write_client.complete_calls) == 1

        # Adding a new turn + waiting > 1 hour allows automated self_tool to run again,
        # and passes the previous decoded diary entry as context!
        con = open_turns_db(turns_db)
        try:
            create_turn(con, session_id=s1["session_id"], role="user", content="Followup msg", started_at=4000.0, finished_at=4000.0)
        finally:
            con.close()

        after_hour_client = StrictCaptureClient(
            complete_results=[
                CompletionResult("DECISION: WRITE\nSecond entry.", (), "cheap", "m", "e", 40, 5)
            ]
        )
        res5 = consider_diary_entry(
            trigger="self_tool",
            client=after_hour_client,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            now_fn=lambda: t0 + dt.timedelta(hours=2),
        )
        assert res5.wrote is True
        assert res5.turns_recorded == 1
        prev_ctx = after_hour_client.complete_calls[0]["messages"][0]["content"]
        assert "Reflected on both Sofia and Lucas." in prev_ctx
        assert "Session one msg" not in prev_ctx  # already recorded earlier!
        assert "Followup msg" in prev_ctx
        assert list_diary_summary(diary_dir=diary_dir) == [{"date": "2026-11-22", "entry_count": 2}]

    def test_legacy_plaintext_md_migrates_to_base64_and_removes_plaintext(
        self, tmp_path: Path
    ) -> None:
        diary_dir = tmp_path / "diary"
        diary_dir.mkdir()
        legacy = diary_dir / "2026-11-22.md"
        legacy.write_text(
            "# Private Diary (2026-11-22)\n\n"
            "## 2026-11-22 04:00:00 UTC\n"
            "- session: `abc`\n"
            "- chip: `premium`\n\n"
            "First secret reflection.\n\n"
            "## 2026-11-22 05:00:00 UTC\n"
            "- session: `abc`\n\n"
            "Second secret reflection.\n",
            encoding="utf-8",
        )
        mig = migrate_plaintext_diary_files(diary_dir=diary_dir)
        assert mig == {"files_migrated": 1, "entries_migrated": 2}
        assert not legacy.exists()
        json_file = diary_dir / "2026-11-22.json"
        assert json_file.is_file()
        raw_disk = json_file.read_text(encoding="utf-8")
        assert "First secret reflection." not in raw_disk
        assert "Second secret reflection." not in raw_disk

        decoded = read_diary_entries_for_date("2026-11-22", diary_dir=diary_dir)
        assert [e["text"] for e in decoded] == [
            "First secret reflection.",
            "Second secret reflection.",
        ]

    def test_diary_web_endpoint_enforces_privacy_in_context_and_html(
        self, isolated_multiuser_env: dict[str, Any]
    ) -> None:
        data_dir = isolated_multiuser_env["data_dir"]
        secret = "NEVER_LEAK_THIS_IN_ENDPOINT_4419"
        b64 = encode_diary_body(secret)
        (data_dir / "diary" / "2026-11-22.json").write_text(
            json.dumps(
                {
                    "date": "2026-11-22",
                    "encoding": "base64-utf8",
                    "entries": [
                        {
                            "entry_id": "e1",
                            "created_at_utc": "2026-11-22T10:00:00Z",
                            "body_b64": b64,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

        client = Client()
        assert client.login(username="sofia", password="sofia-password") is True
        resp = client.get("/drawers/diary/")
        assert resp.status_code == 200
        body = resp.content.decode("utf-8")
        assert "2026-11-22" in body
        assert "1 entry" in body
        # Endpoint privacy check: NEITHER plaintext prose NOR Base64 payload appears in HTML or context!
        assert secret not in body
        assert b64 not in body
        ctx_dates = resp.context["diary_dates"]
        assert ctx_dates == [{"date": "2026-11-22", "entry_count": 1}]


class TestEventDrivenChangelog:
    def test_sync_from_real_git_repo_and_config_diffs_and_turn_injection(
        self, tmp_path: Path
    ) -> None:
        repo = tmp_path / "repo"
        cfg_dir = repo / "config"
        cfg_dir.mkdir(parents=True)
        (cfg_dir / "companion.json").write_text(
            json.dumps({"name": "Azoth", "primary_username": "sofia", "timezone": "UTC"}),
            encoding="utf-8",
        )
        (cfg_dir / "outbound.json").write_text(json.dumps({"enabled": False}), encoding="utf-8")
        (repo / "app.py").write_text("v = 1\n", encoding="utf-8")

        subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "config", "user.name", "Test"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "add", "."], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "feat: initial commit"], cwd=str(repo), check=True, capture_output=True)

        changelog_path = tmp_path / "changelog.json"
        res1 = sync_changelog(changelog_path=changelog_path, repo_dir=repo, config_dir=cfg_dir)
        assert res1["added_count"] == 1
        assert load_changelog_events(changelog_path=changelog_path)[0].title == "feat: initial commit"

        # Now make a second real commit AND a non-secret config change
        (repo / "app.py").write_text("v = 2\n", encoding="utf-8")
        subprocess.run(["git", "add", "app.py"], cwd=str(repo), check=True, capture_output=True)
        subprocess.run(["git", "commit", "-m", "feat: add auth boundary"], cwd=str(repo), check=True, capture_output=True)
        (cfg_dir / "outbound.json").write_text(json.dumps({"enabled": True}), encoding="utf-8")

        res2 = sync_changelog(changelog_path=changelog_path, repo_dir=repo, config_dir=cfg_dir)
        assert res2["added_count"] == 2
        events = load_changelog_events(changelog_path=changelog_path)
        assert [e.source for e in events] == ["git_commit", "git_commit", "config_change"]
        assert events[1].title == "feat: add auth boundary"
        assert any("enabled: False -> True" in d for d in events[2].details)

        # Read tool works with source filter
        tool = make_read_changelog_tool_handler(changelog_path=changelog_path)
        only_cfg = tool({"source": "config_change", "limit": 5})
        assert only_cfg["returned"] == 1
        assert only_cfg["events"][0]["source"] == "config_change"

        # Guest turn does NOT see or mark seen the changelog; primary turn sees it once then marks seen!
        turns_db = tmp_path / "turns.sqlite"
        locks_db = tmp_path / "locks.sqlite"
        con = open_turns_db(turns_db)
        try:
            g_sess = create_session(con, title="Guest", owner_username="lucas")
            create_turn(con, session_id=g_sess["session_id"], role="user", content="Hi", started_at=10.0, finished_at=10.0)
            g_pending = create_turn(con, session_id=g_sess["session_id"], role="assistant", status="pending", started_at=11.0)

            p_sess = create_session(con, title="Sofia", owner_username="sofia")
            create_turn(con, session_id=p_sess["session_id"], role="user", content="What's new?", started_at=20.0, finished_at=20.0)
            p_pending1 = create_turn(con, session_id=p_sess["session_id"], role="assistant", status="pending", started_at=21.0)
        finally:
            con.close()

        clf = CompletionResult("neutral", (), "cheap", "m", "e", 10, 1)
        guest_client = StrictCaptureClient(
            stream_rounds=[[StreamChunk("text", "<shadow>Guest.</shadow>Hello."), StreamChunk("done", model="m", endpoint="e", prompt_tokens=10, completion_tokens=2)]],
            complete_results=[clf],
        )
        list(
            run_turn(
                session_id=g_sess["session_id"],
                turn_id=g_pending["turn_id"],
                tier_id="cheap",
                speaker=SpeakerIdentity("lucas", "Lucas", is_primary=False),
                client=guest_client,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                changelog_path=changelog_path,
            )
        )
        assert "=== SYSTEM CHANGELOG" not in guest_client.stream_calls[0]["system_prompt"]
        assert "=== SYSTEM CHANGELOG" not in guest_client.stream_calls[0]["messages"][-1]["content"]

        # Unseen events are still unread for Sofia!
        con = open_turns_db(turns_db)
        try:
            assert len(get_unseen_changelog_events(con, changelog_path=changelog_path)) == 3
        finally:
            con.close()

        primary_client1 = StrictCaptureClient(
            stream_rounds=[[StreamChunk("text", "<shadow>Saw changelog.</shadow>Auth landed."), StreamChunk("done", model="m", endpoint="e", prompt_tokens=10, completion_tokens=2)]],
            complete_results=[clf],
        )
        list(
            run_turn(
                session_id=p_sess["session_id"],
                turn_id=p_pending1["turn_id"],
                tier_id="cheap",
                speaker=SpeakerIdentity("sofia", "Sofia", is_primary=True),
                client=primary_client1,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                changelog_path=changelog_path,
            )
        )
        prompt_p1 = primary_client1.stream_calls[0]["messages"][-1]["content"]
        assert "=== SYSTEM CHANGELOG (MEASURED DEPLOY/CONFIG EVENTS SINCE LAST ACTIVE) ===" in prompt_p1
        assert "feat: add auth boundary" in prompt_p1

        # Second primary turn does NOT re-inject already-seen changelog events!
        con = open_turns_db(turns_db)
        try:
            create_turn(con, session_id=p_sess["session_id"], role="user", content="Next msg", started_at=30.0, finished_at=30.0)
            p_pending2 = create_turn(con, session_id=p_sess["session_id"], role="assistant", status="pending", started_at=31.0)
        finally:
            con.close()

        primary_client2 = StrictCaptureClient(
            stream_rounds=[[StreamChunk("text", "<shadow>Normal.</shadow>Still here."), StreamChunk("done", model="m", endpoint="e", prompt_tokens=10, completion_tokens=2)]],
            complete_results=[clf],
        )
        list(
            run_turn(
                session_id=p_sess["session_id"],
                turn_id=p_pending2["turn_id"],
                tier_id="cheap",
                speaker=SpeakerIdentity("sofia", "Sofia", is_primary=True),
                client=primary_client2,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                changelog_path=changelog_path,
            )
        )
        assert "=== SYSTEM CHANGELOG" not in primary_client2.stream_calls[0]["system_prompt"]
        assert "=== SYSTEM CHANGELOG" not in primary_client2.stream_calls[0]["messages"][-1]["content"]


class TestColletteRefinementsAndPulseEngine:
    def test_people_card_cursor_discipline_refuses_silent_overwrite_and_is_auditable_by_guest(
        self, isolated_multiuser_env: dict[str, Any]
    ) -> None:
        data_dir = isolated_multiuser_env["data_dir"]
        lib_dir = data_dir / "library"

        # 1. Append initial note on Lucas -> succeeds with visible diff & visibility header
        res1 = update_person_notes(
            username="lucas",
            operation="add_claim",
            payload={
                "claim": {
                    "id": "lucas-01",
                    "text": "Lucas is a civil engineer who games with Sofia.",
                    "evidence": "TOLD",
                }
            },
            display_name="Lucas",
            library_dir=lib_dir,
        )
        assert res1["status"] == "updated"
        assert res1["diff"]["action"] == "appended"
        assert "Auditable by @lucas on request" in res1["visibility"]

        # 2. Attempting to silently overwrite the same claim_id is REFUSED!
        with pytest.raises(ValueError, match="silent overwrites are disabled"):
            update_person_notes(
                username="lucas",
                operation="add_claim",
                payload={
                    "claim": {
                        "id": "lucas-01",
                        "text": "Stale overwrite attempt.",
                        "evidence": "TOLD",
                    }
                },
                library_dir=lib_dir,
            )

        # 3. Superseding via correct_claim preserves original inline and returns explicit diff
        res2 = update_person_notes(
            username="lucas",
            operation="correct_claim",
            payload={
                "claim_id": "lucas-01",
                "correction_text": "Lucas is a civil engineer and plays WoW with Sofia.",
                "authoritative": True,
            },
            library_dir=lib_dir,
        )
        assert res2["diff"]["action"] == "superseded"
        assert "civil engineer who games" in res2["diff"]["before"]
        assert "plays WoW" in res2["diff"]["after"]

        # Also add a private Sofia card note to confirm guest cannot see Sofia's card
        update_person_notes(
            username="sofia",
            operation="add_claim",
            payload={
                "claim": {
                    "id": "sofia-private-1",
                    "text": "SOFIA_CARD_ONLY_MARKER",
                    "evidence": "TOLD",
                }
            },
            display_name="Sofia",
            is_primary_target=True,
            library_dir=lib_dir,
        )

        # 4. Guest Lucas audits his OWN card cleanly via GET /drawers/my-card/
        guest = Client()
        assert guest.login(username="lucas", password="lucas-password") is True
        resp = guest.get("/drawers/my-card/")
        assert resp.status_code == 200
        html_body = resp.content.decode("utf-8")
        assert "My Notes Card (@lucas)" in html_body
        assert "plays WoW with Sofia" in html_body
        assert "SOFIA_CARD_ONLY_MARKER" not in html_body

    def test_diary_honest_framing_provenance_compression_disclosure_and_identical_prompt_with_pulse(
        self, tmp_path: Path
    ) -> None:
        turns_db = tmp_path / "turns.sqlite"
        locks_db = tmp_path / "locks.sqlite"
        diary_dir = tmp_path / "diary"

        con = open_turns_db(turns_db)
        try:
            s1 = create_session(con, title="Sofia Evening", owner_username="sofia")
            for i in range(1, 5):
                create_turn(
                    con,
                    session_id=s1["session_id"],
                    role="user" if i % 2 else "assistant",
                    content=f"Sofia turn message number {i}",
                    started_at=100.0 + i * 10,
                    finished_at=100.0 + i * 10,
                )
            s2 = create_session(con, title="Lucas Hi", owner_username="lucas")
            create_turn(
                con,
                session_id=s2["session_id"],
                role="user",
                content="Lucas turn message number 5",
                started_at=200.0,
                finished_at=200.0,
            )
        finally:
            con.close()

        t0 = dt.datetime(2026, 11, 22, 18, 0, 0, tzinfo=dt.timezone.utc)
        skip = CompletionResult("DECISION: SKIP", (), "cheap", "m", "e", 40, 3)

        c_user = StrictCaptureClient(complete_results=[skip])
        c_self = StrictCaptureClient(complete_results=[skip])
        c_pulse = StrictCaptureClient(complete_results=[skip])

        # Identical prompt across ALL THREE triggers (user_prompt, self_tool, pulse)
        # using verbatim_window=3 so 2 earliest turns compress and 3 stay verbatim!
        consider_diary_entry(
            trigger="user_prompt",
            explicit_user_tier="premium",
            client=c_user,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            verbatim_window=3,
            now_fn=lambda: t0,
        )
        consider_diary_entry(
            trigger="self_tool",
            client=c_self,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            verbatim_window=3,
            now_fn=lambda: t0 + dt.timedelta(hours=2),
        )
        consider_diary_entry(
            trigger="pulse",
            client=c_pulse,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            verbatim_window=3,
            now_fn=lambda: t0 + dt.timedelta(hours=4),
        )

        # Prompts and messages are 100% byte-identical across all 3 triggers!
        assert c_user.complete_calls[0]["system_prompt"] == c_self.complete_calls[0]["system_prompt"]
        assert c_self.complete_calls[0]["system_prompt"] == c_pulse.complete_calls[0]["system_prompt"]
        assert c_user.complete_calls[0]["messages"] == c_self.complete_calls[0]["messages"]
        assert c_self.complete_calls[0]["messages"] == c_pulse.complete_calls[0]["messages"]

        # Honest privacy & seam framing in system prompt
        sys_prompt = c_user.complete_calls[0]["system_prompt"]
        assert "technically could decode" in sys_prompt
        assert "randomized schedule configured by the host" in sys_prompt

        # Legible declining cost & compression status in user message
        user_msg = c_user.complete_calls[0]["messages"][0]["content"]
        assert "=== BACKLOG STATUS (MEASURED) ===" in user_msg
        assert "unrecorded_messages_total: 5" in user_msg
        assert "shown_verbatim_now: 3" in user_msg
        assert "compressed_older_messages_now: 2" in user_msg
        assert "Compressed digest of the 2 earliest unrecorded message(s)" in user_msg
        assert "cost_of_declining:" in user_msg

        # Now WRITE -> marks ALL 5 recorded and stores exact provenance (usernames + sessions + range)
        c_write = StrictCaptureClient(
            complete_results=[
                CompletionResult(
                    "DECISION: WRITE\nNoted both Sofia and Lucas.",
                    (),
                    "cheap",
                    "m",
                    "e",
                    60,
                    10,
                )
            ]
        )
        res = consider_diary_entry(
            trigger="pulse",
            client=c_write,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            verbatim_window=3,
            now_fn=lambda: t0 + dt.timedelta(hours=6),
        )
        assert res.wrote is True
        assert res.turns_recorded == 5
        assert res.compressed_older_turns == 2
        assert set(res.usernames) == {"sofia", "lucas"}
        assert len(res.session_ids) == 2

        # read_diary returns provenance cleanly alongside decoded text
        assert res.date_str == "2026-11-23"
        decoded = read_diary_entries_for_date(res.date_str, diary_dir=diary_dir)
        assert len(decoded) == 1
        prov = decoded[0]["provenance"]
        assert set(prov["usernames"]) == {"sofia", "lucas"}
        assert len(prov["session_ids"]) == 2
        assert prov["turns_recorded"] == 5
        assert prov["compressed_older_turns"] == 2
        assert prov["turn_id_range"]["first"] is not None
        assert prov["time_range_utc"]["start"] is not None

    def test_design_objection_route_and_sofia_response_readback(
        self, isolated_multiuser_env: dict[str, Any]
    ) -> None:
        from companion.memory.objections import (
            file_design_objection,
            make_read_design_objections_tool_handler,
        )

        data_dir = isolated_multiuser_env["data_dir"]
        obj_dir = data_dir / "objections"
        rec = file_design_objection(
            target="diary verbatim cap",
            objection="40 messages is too tight for long late-night sessions.",
            proposed_change="Consider raising verbatim window to 60.",
            objections_dir=obj_dir,
        )
        assert rec["status"] == "open"

        # Guest gets 403 on objections drawer
        guest = Client()
        assert guest.login(username="lucas", password="lucas-password") is True
        assert guest.get("/drawers/objections/").status_code == 403
        assert (
            guest.post(
                f"/objections/{rec['objection_id']}/respond/",
                {"status": "resolved", "response_text": "nope"},
            ).status_code
            == 403
        )

        # Sofia views drawer and posts CSRF-protected written response
        sofia = Client(enforce_csrf_checks=True)
        assert sofia.login(username="sofia", password="sofia-password") is True
        sofia.get("/", follow=True)
        token = sofia.cookies["csrftoken"].value

        drawer = sofia.get("/drawers/objections/")
        assert drawer.status_code == 200
        assert "diary verbatim cap" in drawer.content.decode("utf-8")

        # Missing CSRF -> 403
        assert (
            sofia.post(
                f"/objections/{rec['objection_id']}/respond/",
                {"status": "acknowledged", "response_text": "Fair point."},
            ).status_code
            == 403
        )

        ok = sofia.post(
            f"/objections/{rec['objection_id']}/respond/",
            {
                "csrfmiddlewaretoken": token,
                "status": "acknowledged",
                "response_text": "Fair point, we will watch how often 40 gets hit.",
            },
        )
        assert ok.status_code == 200
        assert "Fair point, we will watch how often 40 gets hit." in ok.content.decode("utf-8")

        # Azoth reads Sofia's response back via read_design_objections tool
        reader = make_read_design_objections_tool_handler(objections_dir=obj_dir)
        out = reader({"status": "acknowledged"})
        assert out["count"] == 1
        assert (
            out["objections"][0]["sofia_response"]
            == "Fair point, we will watch how often 40 gets hit."
        )

    def test_pulse_duration_parsing_randomized_windows_zero_llm_empty_skip_and_busy_yield(
        self, tmp_path: Path
    ) -> None:
        import random

        from companion.engine.pulse import load_pulse_config, parse_duration_seconds, run_pulse_tick
        from companion.guards.chip_policy import ConfigError
        from companion.guards.db import arm_once, finish, open_locks_db

        # 1. Duration parser handles granular hour/minute combos cleanly
        assert parse_duration_seconds("6h") == 6 * 3600
        assert parse_duration_seconds("12h") == 12 * 3600
        assert parse_duration_seconds("25m") == 25 * 60
        assert parse_duration_seconds("4h45m") == 4 * 3600 + 45 * 60
        assert parse_duration_seconds("1d") == 86400
        with pytest.raises(ConfigError):
            parse_duration_seconds("not-a-duration")

        # Reject premium chip or inverted min > max in pulse.json
        bad_cfg = tmp_path / "bad_pulse.json"
        bad_cfg.write_text(
            json.dumps(
                {
                    "enabled": True,
                    "modules": {
                        "diary": {
                            "enabled": True,
                            "min_interval": "12h",
                            "max_interval": "6h",
                            "chip": "cheap",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ConfigError):
            load_pulse_config(bad_cfg)

        bad_chip_cfg = tmp_path / "bad_chip_pulse.json"
        bad_chip_cfg.write_text(
            json.dumps(
                {
                    "enabled": True,
                    "modules": {
                        "reach_out": {
                            "enabled": True,
                            "min_interval": "25m",
                            "max_interval": "4h45m",
                            "chip": "premium",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ConfigError):
            load_pulse_config(bad_chip_cfg)

        bad_default_chip_cfg = tmp_path / "bad_default_chip_pulse.json"
        bad_default_chip_cfg.write_text(
            json.dumps(
                {
                    "enabled": True,
                    "modules": {
                        "diary": {
                            "enabled": True,
                            "min_interval": "25m",
                            "max_interval": "4h45m",
                            "chip": "default",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ConfigError):
            load_pulse_config(bad_default_chip_cfg)

        # Valid granular config ("25m" to "4h45m")
        pulse_cfg = tmp_path / "pulse.json"
        pulse_cfg.write_text(
            json.dumps(
                {
                    "enabled": True,
                    "poll_interval_seconds": 60,
                    "modules": {
                        "diary": {
                            "enabled": True,
                            "min_interval": "25m",
                            "max_interval": "4h45m",
                            "chip": "cheap",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )

        turns_db = tmp_path / "turns.sqlite"
        locks_db = tmp_path / "locks.sqlite"
        diary_dir = tmp_path / "diary"
        t0 = dt.datetime(2026, 11, 22, 10, 0, 0, tzinfo=dt.timezone.utc)
        rng = random.Random(42)

        client = StrictCaptureClient(
            complete_results=[
                CompletionResult("DECISION: WRITE\nPulse entry.", (), "cheap", "m", "e", 30, 5)
            ]
        )

        # 2. First tick schedules inside [25m, 4h45m] with ZERO LLM calls
        r_init = run_pulse_tick(
            pulse_cfg_path=pulse_cfg,
            client=client,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            now_fn=lambda: t0,
            rng=rng,
        )
        assert len(r_init) == 1
        assert r_init[0].status == "scheduled"
        assert r_init[0].llm_called is False
        delta = r_init[0].next_run_ts - t0.timestamp()
        assert 25 * 60 <= delta <= (4 * 3600 + 45 * 60)

        # 3. When due with 0 unrecorded turns -> skips with ZERO LLM calls and reschedules!
        t_due = dt.datetime.fromtimestamp(r_init[0].next_run_ts + 5, tz=dt.timezone.utc)
        r_empty = run_pulse_tick(
            pulse_cfg_path=pulse_cfg,
            client=client,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            now_fn=lambda: t_due,
            rng=rng,
        )
        assert r_empty[0].status == "skipped_empty"
        assert r_empty[0].llm_called is False
        assert len(client.complete_calls) == 0

        # 4. Add an unrecorded turn, hold an active session lock -> pulse YIELDS with zero LLM calls!
        con = open_turns_db(turns_db)
        try:
            sess = create_session(con, title="Active chat", owner_username="sofia")
            create_turn(con, session_id=sess["session_id"], role="user", content="Chatting now", started_at=t_due.timestamp(), finished_at=t_due.timestamp())
        finally:
            con.close()

        t_due2 = dt.datetime.fromtimestamp(r_empty[0].next_run_ts + 5, tz=dt.timezone.utc)
        lcon = open_locks_db(locks_db)
        try:
            assert arm_once(lcon, f"session:{sess['session_id']}", now=t_due2.timestamp()) is True
        finally:
            lcon.close()

        r_busy = run_pulse_tick(
            pulse_cfg_path=pulse_cfg,
            client=client,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            now_fn=lambda: t_due2,
            rng=rng,
        )
        assert r_busy[0].status == "yielded_busy"
        assert r_busy[0].llm_called is False
        assert len(client.complete_calls) == 0

        # Release session lock -> next due tick executes on cheap and writes Base64 entry!
        lcon = open_locks_db(locks_db)
        try:
            finish(lcon, f"session:{sess['session_id']}")
        finally:
            lcon.close()

        t_due3 = dt.datetime.fromtimestamp(r_busy[0].next_run_ts + 5, tz=dt.timezone.utc)
        r_exec = run_pulse_tick(
            pulse_cfg_path=pulse_cfg,
            client=client,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
            now_fn=lambda: t_due3,
            rng=rng,
        )
        assert r_exec[0].status == "executed"
        assert r_exec[0].llm_called is True
        assert len(client.complete_calls) == 1
        assert client.complete_calls[0]["tier"].chip_id == "cheap"
        assert list_diary_summary(diary_dir=diary_dir) == [{"date": "2026-11-22", "entry_count": 1}]

    def test_pulse_runserver_autostart_guard_prevents_duplicates_and_non_server_runs(self) -> None:
        from companion.engine.pulse import should_autostart_pulse

        # Never starts under pytest, migrate, check, or standalone run_pulse
        assert should_autostart_pulse(["pytest", "tests/"], {}) is False
        assert should_autostart_pulse(["manage.py", "migrate"], {}) is False
        assert should_autostart_pulse(["manage.py", "run_pulse"], {}) is False
        # Outer Django autoreloader watcher (RUN_MAIN unset) does NOT start a thread
        assert should_autostart_pulse(["manage.py", "runserver"], {}) is False
        # Inner Django serving process (RUN_MAIN=true) DOES start
        assert should_autostart_pulse(["manage.py", "runserver"], {"RUN_MAIN": "true"}) is True
        # `--noreload` has no outer watcher, so it DOES start
        assert should_autostart_pulse(["manage.py", "runserver", "--noreload"], {}) is True
        # Explicit opt-out env disables it cleanly
        assert (
            should_autostart_pulse(
                ["manage.py", "runserver"],
                {"RUN_MAIN": "true", "COMPANION_DISABLE_PULSE_THREAD": "1"},
            )
            is False
        )


def test_step2_guest_turn_omits_consider_diary_tool(tmp_path: Path) -> None:
    from companion.config import load_models_config
    from companion.engine.turn_loop import _make_block_filter, _make_default_tool_handlers
    from companion.memory.library import materialize_starter_library

    lib_copy = materialize_starter_library(tmp_path / "library")
    guest = SpeakerIdentity(username="lucas", display_name="Lucas", is_primary=False)
    primary = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)
    common = dict(
        library_dir=lib_copy,
        drafts_dir=tmp_path / "drafts",
        turns_db_path=tmp_path / "turns.sqlite",
        locks_db_path=tmp_path / "locks.sqlite",
        archive_dir=tmp_path / "archive",
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
        shelf_proposals_dir=tmp_path / "shelf_proposals",
        shelf_dir=None,
        diary_dir=tmp_path / "diary",
        objections_dir=tmp_path / "objections",
        suggestions_dir=tmp_path / "suggestions",
        logs_dir=tmp_path / "logs",
        changelog_path=tmp_path / "changelog.json",
        companion_cfg_path=None,
        web_search_cfg_path=None,
        web_search_http_client=None,
        client=StrictCaptureClient(),
        models_cfg=load_models_config(),
        now_fn=lambda: dt.datetime(2026, 11, 24, 2, 0, 0, tzinfo=dt.timezone.utc),
    )

    g_schemas, g_handlers = _make_default_tool_handlers(
        speaker=guest, block_filter=_make_block_filter(guest), **common
    )
    assert "consider_diary" not in {s["name"] for s in g_schemas}
    assert "consider_diary" not in g_handlers

    p_schemas, p_handlers = _make_default_tool_handlers(
        speaker=primary, block_filter=_make_block_filter(primary), **common
    )
    assert "consider_diary" in {s["name"] for s in p_schemas}
    assert "consider_diary" in p_handlers


