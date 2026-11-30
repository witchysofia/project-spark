"""Tests for thread `user` scoping (`sofia` | existing user | `any`) and the `family` user qualifier."""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.sessions.models import Session
from django.core.management import CommandError, call_command

from companion.auth import SpeakerIdentity, allowed_tiers_for_speaker, resolve_speaker_from_user
from companion.config import ModelsConfig, ModelTierConfig, load_models_config
from companion.engine.turn_loop import _make_block_filter, _make_claim_filter, run_turn
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import CompletionResult, LLMClient, StreamChunk, ToolCall
from companion.memory.autonomy import apply_autonomous_library_change
from companion.memory.library import load_library_block
from companion.memory.promotion import propose_memory_update
from companion.memory.router import load_block, match_cue_blocks
from companion.memory.threads import (
    MANAGE_THREADS_TOOL_SCHEMA,
    list_active_threads,
    open_thread,
    touch_thread,
)


class _ScriptedTurnLLM(LLMClient):
    def __init__(self, rounds: list[list[StreamChunk]]) -> None:
        super().__init__()
        self._rounds = list(rounds)
        self.stream_calls: list[dict[str, Any]] = []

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
        reasoning_effort: str | None = None,
        include_thoughts: bool = False,
    ) -> Iterator[StreamChunk]:
        self.stream_calls.append(
            {
                "system_prompt": system_prompt,
                "messages": json.loads(json.dumps(messages)),
                "tools": tools,
            }
        )
        yield from self._rounds.pop(0)

    def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
        return CompletionResult("neutral", (), tier.chip_id, tier.model, tier.endpoint, 10, 2)


def _setup_ws(tmp_path: Path) -> dict[str, Path]:
    from companion.memory.library import materialize_starter_library
    from companion.memory.shelf import materialize_starter_shelf

    src = Path(settings.COMPANION_DATA_DIR)
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf", src_dir=src / "shelf")
    library_dir = materialize_starter_library(tmp_path / "library", src_dir=src / "library")
    for sub in ("drafts", "archive", "backups", "changes", "diary", "objections", "suggestions", "stats", "logs"):
        (tmp_path / sub).mkdir(parents=True, exist_ok=True)
    return {
        "turns_db": tmp_path / "turns.sqlite",
        "locks_db": tmp_path / "locks.sqlite",
        "shelf_dir": shelf_dir,
        "library_dir": library_dir,
        "drafts_dir": tmp_path / "drafts",
        "archive_dir": tmp_path / "archive",
        "backups_dir": tmp_path / "backups",
        "changes_dir": tmp_path / "changes",
        "logs_dir": tmp_path / "logs",
    }


@pytest.fixture
def clean_django_users() -> Iterator[Any]:
    User = get_user_model()
    Session.objects.all().delete()
    User.objects.all().delete()
    yield User
    Session.objects.all().delete()
    User.objects.all().delete()


class TestThreadsUserField:
    def test_live_threads_carry_valid_user_assignments(self) -> None:
        blk = load_library_block("threads")
        assert blk is not None
        assert all(bool(c.user) for c in blk.claims)

    def test_open_and_touch_thread_validate_existing_user_or_any(
        self, tmp_path: Path, clean_django_users: Any
    ) -> None:
        ws = _setup_ws(tmp_path)
        (ws["library_dir"] / "threads.json").write_text(
            json.dumps({"id": "threads", "summary": "Threads.", "cross_links": [], "claims": []}),
            encoding="utf-8",
        )

        # Create real account for lucas
        call_command("create_user", "lucas", password="lucas-password", display_name="Lucas")

        # 1. Omitted user defaults to sofia
        open_thread(
            thread_id="th-sofia",
            text="Sofia thread.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )
        # 2. Existing user 'lucas' and 'any' are accepted
        open_thread(
            thread_id="th-lucas",
            text="Lucas thread.",
            user="lucas",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )
        open_thread(
            thread_id="th-any",
            text="Shared open question.",
            user="any",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )

        # 3. Unknown user is rejected across threads.py, autonomy.py, and promotion.py
        with pytest.raises(ValueError, match="existing user"):
            open_thread(
                thread_id="th-bad",
                text="Should fail.",
                user="nonexistent_user",
                library_dir=ws["library_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
            )
        with pytest.raises(ValueError, match="existing user"):
            apply_autonomous_library_change(
                block_id="threads",
                operation="add_claim",
                payload={"claim": {"id": "th-bad2", "text": "Bad", "evidence": "MEASURED", "user": "ghost_user"}},
                rationale="test",
                library_dir=ws["library_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
            )
        with pytest.raises(ValueError, match="existing user"):
            propose_memory_update(
                target="data/library/threads.json",
                operation="upsert_claim",
                payload={"claim": {"id": "th-bad3", "text": "Bad", "evidence": "MEASURED", "user": "ghost_user"}},
                rationale="test",
                drafts_dir=ws["drafts_dir"],
                library_dir=ws["library_dir"],
            )

        # 4. touch_thread preserves existing user when omitted and allows updating to 'any'
        touch_thread(
            thread_id="th-lucas",
            text="Updated lucas thread.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )
        blk = load_library_block("threads", library_dir=ws["library_dir"])
        assert blk is not None
        by_id = {c.id: c for c in blk.claims}
        assert by_id["th-sofia"].user == "sofia"
        assert by_id["th-lucas"].user == "lucas"
        assert by_id["th-any"].user == "any"

        # 5. list_active_threads(user=...) filters appropriately
        assert {c["id"] for c in list_active_threads(library_dir=ws["library_dir"])} == {"th-sofia", "th-lucas", "th-any"}
        assert {c["id"] for c in list_active_threads(library_dir=ws["library_dir"], user="sofia")} == {"th-sofia", "th-any"}
        assert {c["id"] for c in list_active_threads(library_dir=ws["library_dir"], user="lucas")} == {"th-lucas", "th-any"}
        assert "user" in MANAGE_THREADS_TOOL_SCHEMA["parameters"]["properties"]

    def test_non_primary_load_block_and_cues_filter_threads_by_user_or_any(
        self, tmp_path: Path, clean_django_users: Any
    ) -> None:
        ws = _setup_ws(tmp_path)
        (ws["library_dir"] / "threads.json").write_text(
            json.dumps({"id": "threads", "summary": "Threads.", "cross_links": [], "claims": []}),
            encoding="utf-8",
        )
        call_command("create_user", "lucas", password="lucas-password", display_name="Lucas")
        open_thread(
            thread_id="th-sofia-private",
            text="Sofia only thread.",
            user="sofia",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )
        open_thread(
            thread_id="th-lucas-item",
            text="Lucas specific thread.",
            user="lucas",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )
        open_thread(
            thread_id="th-for-anyone",
            text="General open question for anyone.",
            user="any",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )

        lucas = SpeakerIdentity(username="lucas", display_name="Lucas", is_primary=False)
        lucas_family = SpeakerIdentity(username="lucas", display_name="Lucas", is_primary=False, is_family=True)
        sofia = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)

        lucas_filter = _make_claim_filter(lucas, primary_username="sofia")
        family_filter = _make_claim_filter(lucas_family, primary_username="sofia")
        sofia_filter = _make_claim_filter(sofia, primary_username="sofia")

        assert family_filter is None
        assert sofia_filter is None

        lucas_loaded = load_block(
            "threads",
            library_dir=ws["library_dir"],
            allowed_claim_filter=lucas_filter,
        )
        assert {c["id"] for c in lucas_loaded["claims"]} == {"th-lucas-item", "th-for-anyone"}
        assert "Sofia only thread." not in lucas_loaded["rendered"]

        # Family and primary speakers can both see all threads, with user:<owner> rendered
        family_loaded = load_block(
            "threads",
            library_dir=ws["library_dir"],
            allowed_claim_filter=family_filter,
        )
        assert {c["id"] for c in family_loaded["claims"]} == {"th-sofia-private", "th-lucas-item", "th-for-anyone"}
        assert "user:sofia" in family_loaded["rendered"]
        assert "user:lucas" in family_loaded["rendered"]
        assert "user:any" in family_loaded["rendered"]

        sofia_loaded = load_block(
            "threads",
            library_dir=ws["library_dir"],
            allowed_claim_filter=sofia_filter,
        )
        assert {c["id"] for c in sofia_loaded["claims"]} == {"th-sofia-private", "th-lucas-item", "th-for-anyone"}

        guest_cues = match_cue_blocks(
            "any loose threads to pick up?",
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            allowed_block_filter=_make_block_filter(lucas),
            allowed_claim_filter=lucas_filter,
        )
        assert all(item.id != "threads" for item in guest_cues)

        cues = match_cue_blocks(
            "any loose threads to pick up?",
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            allowed_block_filter=_make_block_filter(lucas_family),
            allowed_claim_filter=lucas_filter,
        )
        th_cue = next((item for item in cues if item.id == "threads"), None)
        assert th_cue is not None and th_cue.block is not None
        assert {c.id for c in th_cue.block.claims} == {"th-lucas-item", "th-for-anyone"}


class TestFamilyQualifier:
    def test_create_user_family_flag_and_speaker_resolution(self, clean_django_users: Any) -> None:
        User = clean_django_users
        with pytest.raises(CommandError, match="cannot combine"):
            call_command("create_user", "sofia", password="pw", primary=True, family=True)

        call_command("create_user", "lucas", password="lucas-password", display_name="Lucas", family=True)
        user_obj = User.objects.get(username="lucas")
        assert user_obj.is_superuser is False
        assert user_obj.is_staff is False

        speaker = resolve_speaker_from_user(user_obj)
        assert speaker.is_primary is False
        assert speaker.is_family is True
        assert speaker.role_label == "family"

        # Tier allowance disables premium AND local models for non-primary users (family & guest)
        cfg = load_models_config()
        assert allowed_tiers_for_speaker(speaker, cfg) == ["cheap"]

        # Re-running without --family demotes cleanly back to guest (still cheap-only)
        call_command("create_user", "lucas", password="lucas-password", display_name="Lucas")
        speaker2 = resolve_speaker_from_user(User.objects.get(username="lucas"))
        assert speaker2.is_family is False
        assert speaker2.role_label == "guest"
        assert allowed_tiers_for_speaker(speaker2, cfg) == ["cheap"]

    def test_family_block_filter_allows_human_and_all_people_blocking_only_cosmology(
        self, tmp_path: Path, clean_django_users: Any
    ) -> None:
        ws = _setup_ws(tmp_path)
        (ws["library_dir"] / "people" / "sofia.json").write_text(
            json.dumps({
                "id": "people/sofia",
                "summary": "Sofia notes.",
                "cross_links": ["human"],
                "claims": [{"id": "s-1", "text": "Sofia detail.", "evidence": "READ", "status": "active"}],
            }),
            encoding="utf-8",
        )
        (ws["library_dir"] / "people" / "collette.json").write_text(
            json.dumps({
                "id": "people/collette",
                "summary": "Collette notes.",
                "cross_links": [],
                "claims": [{"id": "c-1", "text": "Collette detail.", "evidence": "TOLD", "status": "active"}],
            }),
            encoding="utf-8",
        )

        family_speaker = SpeakerIdentity(username="lucas", display_name="Lucas", is_primary=False, is_family=True)
        guest_speaker = SpeakerIdentity(username="visitor", display_name="Visitor", is_primary=False, is_family=False)

        fam_filter = _make_block_filter(family_speaker)
        guest_filter = _make_block_filter(guest_speaker)

        assert fam_filter("human") is True
        assert fam_filter("people/sofia") is True
        assert fam_filter("people/collette") is True
        assert fam_filter("people/lucas") is True
        assert fam_filter("positions") is True
        assert fam_filter("cosmology") is False

        assert guest_filter("human") is False
        assert guest_filter("people/sofia") is False
        assert guest_filter("cosmology") is False
        assert guest_filter("people/visitor") is True

        # End-to-end turn execution as family speaker: can load human + people/sofia, blocked from cosmology
        con = open_turns_db(ws["turns_db"])
        sess = create_session(con, title="Family Chat", owner_username="lucas")
        create_turn(con, session_id=sess["session_id"], role="user", content="Tell me about Sofia.", started_at=10.0, finished_at=10.0)
        pending = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending", started_at=11.0)
        con.close()

        llm = _ScriptedTurnLLM(
            [
                [
                    StreamChunk(
                        "done",
                        tool_calls=(
                            ToolCall("t1", "load_block", {"block_id": "human"}),
                            ToolCall("t2", "load_block", {"block_id": "people/sofia"}),
                            ToolCall("t3", "load_block", {"block_id": "cosmology"}),
                        ),
                    )
                ],
                [
                    StreamChunk("text", "<shadow>Checked family-accessible blocks.</shadow>Here is what I know.<emotion>neutral | steady</emotion>"),
                    StreamChunk("done"),
                ],
            ]
        )
        cheap = ModelTierConfig(
            chip_id="cheap",
            provider="openai_compatible",
            model="deepseek-flash",
            endpoint="https://api.deepseek.com/chat/completions",
            api_key_env="",
            max_tokens=8192,
        )
        cfg = ModelsConfig(
            default_chat_tier="cheap",
            background_jobs={"emotion_classifier": "cheap", "diary_writer": "cheap", "self_reflection": "cheap"},
            tiers={"cheap": cheap},
        )
        list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pending["turn_id"],
                tier_id="cheap",
                speaker=family_speaker,
                client=llm,
                models_cfg=cfg,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                drafts_dir=ws["drafts_dir"],
                logs_dir=ws["logs_dir"],
            )
        )

        assert "role: family" in llm.stream_calls[0]["system_prompt"]
        family_tool_names = {t["name"] for t in llm.stream_calls[0]["tools"]}
        assert "manage_threads" in family_tool_names
        tool_msgs = [m for m in llm.stream_calls[1]["messages"] if m["role"] == "tool"]
        res_human = json.loads(tool_msgs[0]["content"])
        res_sofia = json.loads(tool_msgs[1]["content"])
        res_cosmo = json.loads(tool_msgs[2]["content"])
        assert res_human["found"] is True
        assert res_sofia["found"] is True
        assert res_cosmo["found"] is False
        assert "not accessible" in res_cosmo["error"]

    def test_manage_threads_tool_enabled_for_family_and_scoped_for_regular_guest(
        self, tmp_path: Path, clean_django_users: Any
    ) -> None:
        from companion.memory.threads import make_manage_threads_tool_handler

        ws = _setup_ws(tmp_path)
        (ws["library_dir"] / "threads.json").write_text(
            json.dumps({"id": "threads", "summary": "Threads.", "cross_links": [], "claims": []}),
            encoding="utf-8",
        )
        call_command("create_user", "lucas", password="lucas-password", display_name="Lucas", family=True)
        call_command("create_user", "visitor", password="visitor-password", display_name="Visitor")

        open_thread(
            thread_id="th-sofia",
            text="Sofia private thread.",
            user="sofia",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )

        lucas_family = SpeakerIdentity(username="lucas", display_name="Lucas", is_primary=False, is_family=True)
        visitor_guest = SpeakerIdentity(username="visitor", display_name="Visitor", is_primary=False, is_family=False)

        fam_handler = make_manage_threads_tool_handler(
            speaker=lucas_family,
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )
        guest_handler = make_manage_threads_tool_handler(
            speaker=visitor_guest,
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )

        # Family sees all threads and defaults newly opened threads to speaker's username ('lucas')
        listed_fam = fam_handler({"action": "list"})
        assert {c["id"] for c in listed_fam["active_threads"]} == {"th-sofia"}
        opened_fam = fam_handler({
            "action": "open_thread",
            "thread_id": "th-lucas-auto",
            "text": "Opened during Lucas chat.",
        })
        assert opened_fam["block_id"] == "threads"
        blk = load_library_block("threads", library_dir=ws["library_dir"])
        assert blk is not None
        assert next(c for c in blk.claims if c.id == "th-lucas-auto").user == "lucas"

        # Regular guest cannot list, touch, close Sofia's thread, or open for another user
        listed_guest = guest_handler({"action": "list"})
        assert listed_guest["active_threads"] == []
        refused_open = guest_handler({
            "action": "open_thread",
            "thread_id": "th-g-bad",
            "text": "Bad",
            "user": "sofia",
        })
        assert refused_open["status"] == "refused"
        refused_close = guest_handler({
            "action": "close_thread",
            "thread_id": "th-sofia",
            "resolution": "dead",
            "reason": "sneak",
        })
        assert refused_close["status"] == "refused"

        # Regular guest CAN open and close their own thread
        ok_guest = guest_handler({
            "action": "open_thread",
            "thread_id": "th-visitor-own",
            "text": "Visitor question.",
        })
        assert ok_guest["block_id"] == "threads"
        assert len(guest_handler({"action": "list"})["active_threads"]) == 1
        closed_guest = guest_handler({
            "action": "close_thread",
            "thread_id": "th-visitor-own",
            "resolution": "resolved",
            "reason": "done",
        })
        assert closed_guest["block_id"] == "threads"
