"""Tests for house-shared suggestions (`shared_visibility`), targeted review requests, append-only review notes, 5-round cap, host pause, waking chat + self-reflection surfacing, taint stamping, and drawer UI."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from django.contrib.auth.models import User
from django.test import Client

from companion.auth import SpeakerIdentity
from companion.config import load_models_config
from companion.engine.reflection import run_self_reflection
from companion.engine.turn_loop import _make_default_tool_handlers, run_turn
from companion.entities import (
    EntityContext,
    EntityRegistry,
    HouseMailboxConfig,
    entity_context,
    save_entity_registry,
)
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import CompletionResult, LLMClient, StreamChunk, ToolCall
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.suggestions import (
    MAX_SUGGESTION_REVIEW_ROUNDS,
    accept_paused_suggestion_review,
    file_suggestion,
    list_pending_suggestion_reviews_for_entity,
    list_suggestions,
    make_file_suggestion_tool_handler,
    make_review_suggestion_tool_handler,
    render_pending_suggestion_reviews_notice,
    request_suggestion_review,
    respond_to_suggestion,
    submit_suggestion_review_note,
)
from companion.security.untrusted import TurnTaintState


def _make_house(
    tmp_path: Path,
    slugs: tuple[str, ...] = ("azoth", "morgana", "rowan"),
    primary_username: str = "sofia",
) -> tuple[Path, dict[str, EntityContext]]:
    entities_root = tmp_path / "entities"
    entities: list[EntityContext] = []
    by_slug: dict[str, EntityContext] = {}
    for idx, slug in enumerate(slugs, start=1):
        root = entities_root / slug
        data_dir = root / "data"
        cfg_dir = root / "config"
        port_dir = root / "portraits"
        (data_dir / "suggestions").mkdir(parents=True, exist_ok=True)
        cfg_dir.mkdir(parents=True, exist_ok=True)
        port_dir.mkdir(parents=True, exist_ok=True)
        (cfg_dir / "companion.json").write_text(
            json.dumps(
                {
                    "name": slug.capitalize(),
                    "primary_username": primary_username,
                    "primary_display_name": "Sofia",
                    "timezone": "America/Sao_Paulo",
                }
            ),
            encoding="utf-8",
        )
        ctx = EntityContext(
            entity_id=f"ent_{slug}",
            slug=slug,
            root_dir=root,
            data_dir=data_dir,
            config_dir=cfg_dir,
            portraits_dir=port_dir,
            enabled=True,
            room_order=idx,
        )
        entities.append(ctx)
        by_slug[slug] = ctx

    reg = EntityRegistry(
        house_name="Test House",
        house_mailbox=HouseMailboxConfig(),
        serialize_headed_browser=True,
        entities=tuple(entities),
        registry_path=entities_root / "registry.json",
    )
    save_entity_registry(reg)
    return tmp_path, by_slug


def test_shared_visibility_non_shared_isolation_and_self_review_guard(tmp_path: Path) -> None:
    base_dir, ents = _make_house(tmp_path)
    azoth, morgana, rowan = ents["azoth"], ents["morgana"], ents["rowan"]
    t0 = dt.datetime(2026, 12, 6, 23, 30, tzinfo=dt.timezone.utc)

    # 1. Self-review on filing MUST be refused
    with pytest.raises(ValueError, match="cannot request review from yourself"):
        file_suggestion(
            title="Self ping",
            suggestion="Should fail.",
            shared_visibility=True,
            request_review_from="azoth",
            author_entity=azoth,
            base_dir=base_dir,
            now_utc=t0,
        )

    # 2. Azoth files a shared suggestion and immediately requests review from Morgana
    shared_rec = file_suggestion(
        title="Shared house store v1",
        suggestion="Add a shared artifact directory.",
        rationale="Useful for cross-resident experiments.",
        shared_visibility=True,
        request_review_from="morgana",
        request_note="Morgana, do you see any taint or isolation gaps?",
        author_entity=azoth,
        base_dir=base_dir,
        now_utc=t0,
    )
    assert shared_rec["shared_visibility"] is True
    assert shared_rec["author_slug"] == "azoth"
    assert shared_rec["review_rounds_used"] == 1
    assert shared_rec["review_paused_for_host"] is False
    assert shared_rec["review_request"]["target_slug"] == "morgana"
    assert len(shared_rec["review_notes"]) == 1  # initial request_note preserved in thread

    # All 3 residents see the shared suggestion, ONLY Morgana has it in awaiting_my_review!
    for ent in (azoth, morgana, rowan):
        vis_ids = [s["suggestion_id"] for s in list_suggestions(viewer_entity=ent, base_dir=base_dir)]
        assert shared_rec["suggestion_id"] in vis_ids
    assert [
        s["suggestion_id"]
        for s in list_pending_suggestion_reviews_for_entity(viewer_entity=morgana, base_dir=base_dir)
    ] == [shared_rec["suggestion_id"]]
    assert list_pending_suggestion_reviews_for_entity(viewer_entity=azoth, base_dir=base_dir) == []
    assert list_pending_suggestion_reviews_for_entity(viewer_entity=rowan, base_dir=base_dir) == []

    # 3. Non-shared suggestion is private to author until Sofia requests review from a specific resident
    priv_rec = file_suggestion(
        title="Azoth private draft idea",
        suggestion="Adjust my personal clock label.",
        shared_visibility=False,
        author_entity=azoth,
        base_dir=base_dir,
        now_utc=t0 + dt.timedelta(minutes=1),
    )
    assert priv_rec["suggestion_id"] not in [
        s["suggestion_id"] for s in list_suggestions(viewer_entity=morgana, base_dir=base_dir)
    ]
    assert priv_rec["suggestion_id"] not in [
        s["suggestion_id"] for s in list_suggestions(viewer_entity=rowan, base_dir=base_dir)
    ]

    # Sofia requests review from Morgana on Azoth's NON-shared suggestion -> visible to Morgana, still hidden from Rowan!
    request_suggestion_review(
        priv_rec["suggestion_id"],
        target="morgana",
        request_note="Could you sanity-check this formatting detail?",
        requester_kind="host",
        base_dir=base_dir,
        now_utc=t0 + dt.timedelta(minutes=2),
    )
    assert priv_rec["suggestion_id"] in [
        s["suggestion_id"] for s in list_suggestions(viewer_entity=morgana, base_dir=base_dir)
    ]
    assert priv_rec["suggestion_id"] not in [
        s["suggestion_id"] for s in list_suggestions(viewer_entity=rowan, base_dir=base_dir)
    ]

    # Sofia can ALSO request review from the single author (Azoth) on a non-shared entry
    request_suggestion_review(
        priv_rec["suggestion_id"],
        target="azoth",
        request_note="Can you double-check your own phrasing here?",
        requester_kind="host",
        base_dir=base_dir,
        now_utc=t0 + dt.timedelta(minutes=3),
    )
    assert priv_rec["suggestion_id"] in [
        s["suggestion_id"]
        for s in list_pending_suggestion_reviews_for_entity(viewer_entity=azoth, base_dir=base_dir)
    ]


def test_append_only_notes_five_round_cap_and_host_pause_resume(tmp_path: Path) -> None:
    base_dir, ents = _make_house(tmp_path, slugs=("azoth", "morgana"))
    azoth, morgana = ents["azoth"], ents["morgana"]
    t0 = dt.datetime(2026, 12, 6, 23, 35, tzinfo=dt.timezone.utc)

    # Round 1: Azoth files and tags Morgana
    orig_title = "Immutable Suggestion Title"
    orig_body = "Original proposal body that must NEVER change."
    orig_rat = "Original rationale that must NEVER change."
    rec = file_suggestion(
        title=orig_title,
        suggestion=orig_body,
        rationale=orig_rat,
        shared_visibility=True,
        request_review_from="morgana",
        author_entity=azoth,
        base_dir=base_dir,
        now_utc=t0,
    )
    sid = rec["suggestion_id"]
    assert rec["review_rounds_used"] == 1

    # Morgana cannot self-tag during review
    with pytest.raises(ValueError, match="cannot request review from yourself"):
        submit_suggestion_review_note(
            sid,
            note="Trying to tag myself",
            reviewer_entity=morgana,
            request_review_from="morgana",
            base_dir=base_dir,
            now_utc=t0 + dt.timedelta(minutes=1),
        )

    # Round 2: Morgana -> Azoth
    r2 = submit_suggestion_review_note(
        sid,
        note="Round 2 note from Morgana.",
        reviewer_entity=morgana,
        request_review_from="azoth",
        base_dir=base_dir,
        now_utc=t0 + dt.timedelta(minutes=2),
    )["suggestion"]
    assert r2["review_rounds_used"] == 2
    assert r2["review_request"]["target_slug"] == "azoth"

    # Round 3: Azoth -> Morgana
    r3 = submit_suggestion_review_note(
        sid,
        note="Round 3 note from Azoth.",
        reviewer_entity=azoth,
        request_review_from="morgana",
        base_dir=base_dir,
        now_utc=t0 + dt.timedelta(minutes=3),
    )["suggestion"]
    assert r3["review_rounds_used"] == 3

    # Round 4: Morgana -> Azoth
    r4 = submit_suggestion_review_note(
        sid,
        note="Round 4 note from Morgana.",
        reviewer_entity=morgana,
        request_review_from="azoth",
        base_dir=base_dir,
        now_utc=t0 + dt.timedelta(minutes=4),
    )["suggestion"]
    assert r4["review_rounds_used"] == 4

    # Round 5: Azoth -> Morgana (hits MAX_SUGGESTION_REVIEW_ROUNDS == 5)
    r5 = submit_suggestion_review_note(
        sid,
        note="Round 5 note from Azoth.",
        reviewer_entity=azoth,
        request_review_from="morgana",
        base_dir=base_dir,
        now_utc=t0 + dt.timedelta(minutes=5),
    )["suggestion"]
    assert r5["review_rounds_used"] == MAX_SUGGESTION_REVIEW_ROUNDS == 5

    # Round 6 resident-to-resident handoff MUST be refused!
    with pytest.raises(ValueError, match="maximum of 5 back-and-forth"):
        submit_suggestion_review_note(
            sid,
            note="Round 6 attempt.",
            reviewer_entity=morgana,
            request_review_from="azoth",
            base_dir=base_dir,
            now_utc=t0 + dt.timedelta(minutes=6),
        )

    # Morgana CAN still append her note and hand it to `primary_host` -> PAUSES suggestion!
    r_host = submit_suggestion_review_note(
        sid,
        note="Final consideration — handing to Sofia to decide.",
        reviewer_entity=morgana,
        request_review_from="primary_host",
        request_note="Sofia, we reached consensus on A vs B; need your call.",
        base_dir=base_dir,
        now_utc=t0 + dt.timedelta(minutes=7),
    )["suggestion"]
    assert r_host["review_paused_for_host"] is True
    assert r_host["review_request"]["target_kind"] == "host"
    # Verify original suggestion text remained 100% immutable!
    assert r_host["title"] == orig_title
    assert r_host["suggestion"] == orig_body
    assert r_host["rationale"] == orig_rat
    assert len(r_host["review_notes"]) == 5

    # While paused awaiting primary host, NEITHER resident may append notes or hand off!
    with pytest.raises(ValueError, match="paused awaiting primary host"):
        submit_suggestion_review_note(
            sid,
            note="Should be blocked while paused.",
            reviewer_entity=azoth,
            base_dir=base_dir,
            now_utc=t0 + dt.timedelta(minutes=8),
        )
    with pytest.raises(ValueError, match="paused awaiting primary host"):
        request_suggestion_review(
            sid,
            target="morgana",
            requester_kind="entity",
            requester_entity=azoth,
            base_dir=base_dir,
            now_utc=t0 + dt.timedelta(minutes=8),
        )

    # Sofia accepts & clears pause -> unpaused cleanly and acceptance note recorded!
    r_acc = accept_paused_suggestion_review(
        sid,
        host_note="Read both perspectives; looks solid.",
        host_display_name="Sofia",
        base_dir=base_dir,
        now_utc=t0 + dt.timedelta(minutes=9),
    )
    assert r_acc["review_paused_for_host"] is False
    assert r_acc["review_request"] is None
    assert r_acc["review_notes"][-1]["kind"] == "host_accepted"
    assert "Read both perspectives" in r_acc["review_notes"][-1]["note"]

    # After host acceptance, Morgana can leave a standalone note (no handoff) cleanly
    r_after = submit_suggestion_review_note(
        sid,
        note="Thanks Sofia, nothing else to add.",
        reviewer_entity=morgana,
        base_dir=base_dir,
        now_utc=t0 + dt.timedelta(minutes=10),
    )["suggestion"]
    assert len(r_after["review_notes"]) == 7

    # Or if paused again, Sofia requesting review from Azoth unpauses and assigns it to Azoth!
    submit_suggestion_review_note(
        sid,
        note="One last question for Sofia.",
        reviewer_entity=azoth,
        request_review_from="primary_host",
        base_dir=base_dir,
        now_utc=t0 + dt.timedelta(minutes=11),
    )
    r_re = request_suggestion_review(
        sid,
        target="azoth",
        request_note="Go ahead and clarify that detail.",
        requester_kind="host",
        base_dir=base_dir,
        now_utc=t0 + dt.timedelta(minutes=12),
    )
    assert r_re["review_paused_for_host"] is False
    assert r_re["review_request"]["target_slug"] == "azoth"


def test_waking_chat_block3_notice_review_tool_taint_stamp_and_guest_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_dir, ents = _make_house(tmp_path, slugs=("azoth", "morgana"))
    azoth, morgana = ents["azoth"], ents["morgana"]
    monkeypatch.setattr("companion.config.get_base_dir", lambda: base_dir)
    monkeypatch.setattr("companion.entities._repo_base_dir", lambda bd=None: Path(bd) if bd is not None else base_dir)

    cfg = load_models_config()
    shelf_dir = materialize_starter_shelf(morgana.data_dir / "shelf")
    lib_dir = materialize_starter_library(morgana.data_dir / "library")
    turns_db = morgana.data_dir / "db" / "turns.sqlite"
    locks_db = morgana.data_dir / "db" / "locks.sqlite"

    # Azoth files a shared suggestion requesting Morgana's review
    with entity_context(azoth):
        sug = file_suggestion(
            title="Shared Calendar Idea",
            suggestion="Keep a tiny shared schedule.",
            shared_visibility=True,
            request_review_from="morgana",
            request_note="Would you actually use this?",
            base_dir=base_dir,
        )

    # Verify Block 3 notice + `review_suggestion` tool execution inside Morgana's waking chat!
    with entity_context(morgana):
        con = open_turns_db(turns_db)
        try:
            sess = create_session(con, title="Review chat", owner_username="sofia")
            create_turn(con, session_id=sess["session_id"], role="user", content="Hey Morgana!")
            pt = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        finally:
            con.close()

        class _ReviewTurnLLM(LLMClient):
            def __init__(self) -> None:
                super().__init__()
                self.round_idx = 0
                self.seen_block3: str = ""
                self.tool_results: list[dict[str, Any]] = []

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
                    self.seen_block3 = str(messages[0]["content"])
                    yield StreamChunk(
                        "done",
                        tool_calls=(
                            ToolCall(
                                id="rev1",
                                name="review_suggestion",
                                arguments={"action": "inspect", "suggestion_id": sug["suggestion_id"]},
                            ),
                            ToolCall(
                                id="rev2",
                                name="review_suggestion",
                                arguments={
                                    "action": "respond",
                                    "suggestion_id": sug["suggestion_id"],
                                    "note": "Only if it stays strictly opt-in.",
                                    "request_review_from": "primary_host",
                                    "request_note": "Sofia, opt-in only works for me.",
                                },
                            ),
                        ),
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com/chat/completions",
                        prompt_tokens=100,
                        completion_tokens=40,
                        finish_reason="tool_calls",
                    )
                else:
                    for m in messages:
                        if m.get("role") == "tool":
                            self.tool_results.append(json.loads(m["content"]))
                    yield StreamChunk(
                        "text",
                        "<shadow>Reviewed Azoth's suggestion.</shadow>\nopened: neutral\nI left a note on Azoth's suggestion and paused it for you.\n<emotion>neutral | clear</emotion>",
                    )
                    yield StreamChunk(
                        "done",
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com/chat/completions",
                        prompt_tokens=180,
                        completion_tokens=30,
                        finish_reason="stop",
                    )

        llm = _ReviewTurnLLM()
        evs = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt["turn_id"],
                tier_id="cheap",
                client=llm,
                models_cfg=cfg,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                shelf_dir=shelf_dir,
                library_dir=lib_dir,
                suggestions_dir=morgana.data_dir / "suggestions",
                companion_cfg_path=morgana.config_dir / "companion.json",
            )
        )
        assert next(e.data for e in evs if e.event == "done")["status"] == "done"
        assert "=== PENDING SUGGESTION REVIEW REQUESTS ===" in llm.seen_block3
        assert sug["suggestion_id"] in llm.seen_block3
        assert llm.tool_results[0]["status"] == "ok"
        assert llm.tool_results[1]["status"] == "reviewed"
        assert llm.tool_results[1]["review_paused_for_host"] is True

        # Guests NEVER get `review_suggestion` or pending suggestion review notices
        guest = SpeakerIdentity(username="guest1", display_name="Guest", is_primary=False)
        g_schemas, g_handlers = _make_default_tool_handlers(
            speaker=guest,
            block_filter=lambda _b: True,
            claim_filter=lambda _b, _c: True,
            library_dir=lib_dir,
            drafts_dir=morgana.data_dir / "drafts",
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            archive_dir=morgana.data_dir / "archive",
            backups_dir=morgana.data_dir / "backups",
            changes_dir=morgana.data_dir / "changes",
            shelf_proposals_dir=morgana.data_dir / "shelf_proposals",
            shelf_dir=shelf_dir,
            diary_dir=morgana.data_dir / "diary",
            objections_dir=morgana.data_dir / "objections",
            suggestions_dir=morgana.data_dir / "suggestions",
            logs_dir=morgana.data_dir / "logs",
            changelog_path=morgana.data_dir / "changelog.json",
            companion_cfg_path=morgana.config_dir / "companion.json",
            web_search_cfg_path=None,
            web_search_http_client=None,
            client=llm,
            models_cfg=cfg,
            now_fn=lambda: dt.datetime(2026, 12, 6, 23, 45, tzinfo=dt.timezone.utc),
        )
        assert "review_suggestion" not in g_handlers
        assert all(s["name"] != "review_suggestion" for s in g_schemas)

        # Taint stamp verification: review_suggestion(respond) on a web-tainted turn stamps the note!
        accept_paused_suggestion_review(sug["suggestion_id"], base_dir=base_dir)
        taint = TurnTaintState()
        taint.mark_tainted("https://example.com/article")
        handler = make_review_suggestion_tool_handler(
            suggestions_dir=morgana.data_dir / "suggestions",
            viewer_entity=morgana,
            turn_taint=taint,
            base_dir=base_dir,
        )
        res_tainted = handler(
            {
                "action": "respond",
                "suggestion_id": sug["suggestion_id"],
                "note": "Checked external docs too.",
            }
        )
        assert res_tainted["status"] == "reviewed"
        assert res_tainted["web_tainted"] is True
        assert "https://example.com/article" in res_tainted["taint_sources"]


def test_self_reflection_surfaces_and_executes_review_suggestion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    cfg = load_models_config()
    base_dir, ents = _make_house(tmp_path, slugs=("azoth", "morgana"))
    azoth, morgana = ents["azoth"], ents["morgana"]
    monkeypatch.setattr("companion.config.get_base_dir", lambda: base_dir)
    monkeypatch.setattr("companion.entities._repo_base_dir", lambda bd=None: Path(bd) if bd is not None else base_dir)

    shelf_dir = materialize_starter_shelf(morgana.data_dir / "shelf")
    lib_dir = materialize_starter_library(morgana.data_dir / "library")
    turns_db = morgana.data_dir / "db" / "turns.sqlite"
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Evening", owner_username="sofia")
        create_turn(con, session_id=sess["session_id"], role="user", status="done", content="Hi")
        create_turn(con, session_id=sess["session_id"], role="assistant", status="done", content="Hello.")
    finally:
        con.close()

    with entity_context(azoth):
        sug = file_suggestion(
            title="Reflection Review Target",
            suggestion="Check reflection visibility.",
            shared_visibility=True,
            request_review_from="morgana",
            request_note="Can you review during reflection?",
            base_dir=base_dir,
        )

    class _ReflectionReviewLLM(LLMClient):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[dict[str, Any]] = []

        def complete(
            self,
            tier: Any,
            *,
            system_prompt: str,
            messages: list[dict[str, Any]],
            tools: Any = None,
            **kw: Any,
        ) -> CompletionResult:
            self.calls.append({"system_prompt": system_prompt, "messages": messages})
            if len(self.calls) == 1:
                # Phase 1 triage: verify pending review appears in inventory!
                assert "pending_suggestion_reviews_awaiting_you: 1" in messages[0]["content"]
                assert sug["suggestion_id"] in messages[0]["content"]
                return CompletionResult(
                    content=json.dumps(
                        {
                            "actions": ["review_suggestion"],
                            "notes": {
                                "review_suggestion": f"Review {sug['suggestion_id']}",
                            },
                        }
                    ),
                    tool_calls=(),
                    chip_id="cheap",
                    model="deepseek-flash",
                    endpoint="https://api.deepseek.com/chat/completions",
                    prompt_tokens=100,
                    completion_tokens=30,
                    finish_reason="stop",
                )
            return CompletionResult(
                content=json.dumps(
                    {
                        "suggestion_id": sug["suggestion_id"],
                        "note": "Reviewed during self-reflection: looks clean.",
                        "request_review_from": "azoth",
                        "request_note": "Passing back to you.",
                    }
                ),
                tool_calls=(),
                chip_id="cheap",
                model="deepseek-flash",
                endpoint="https://api.deepseek.com/chat/completions",
                prompt_tokens=120,
                completion_tokens=40,
                finish_reason="stop",
            )

    llm = _ReflectionReviewLLM()
    with entity_context(morgana):
        res = run_self_reflection(
            trigger="user_prompt",
            explicit_user_tier="cheap",
            client=llm,
            models_cfg=cfg,
            turns_db_path=turns_db,
            locks_db_path=morgana.data_dir / "db" / "locks.sqlite",
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            drafts_dir=morgana.data_dir / "drafts",
            archive_dir=morgana.data_dir / "archive",
            backups_dir=morgana.data_dir / "backups",
            changes_dir=morgana.data_dir / "changes",
            diary_dir=morgana.data_dir / "diary",
            objections_dir=morgana.data_dir / "objections",
            suggestions_dir=morgana.data_dir / "suggestions",
            stats_dir=morgana.data_dir / "stats",
            logs_dir=morgana.data_dir / "logs",
            companion_cfg_path=morgana.config_dir / "companion.json",
            now_fn=lambda: dt.datetime(2026, 12, 6, 23, 50, tzinfo=dt.timezone.utc),
        )
    assert res.ran is True
    assert any(
        o.get("action") == "review_suggestion" and o.get("status") == "reviewed"
        for o in res.action_outcomes
    )
    updated = next(
        s
        for s in list_suggestions(viewer_entity=azoth, base_dir=base_dir)
        if s["suggestion_id"] == sug["suggestion_id"]
    )
    assert updated["review_rounds_used"] == 2
    assert updated["review_request"]["target_slug"] == "azoth"
    assert any("Reviewed during self-reflection" in n["note"] for n in updated["review_notes"])


def test_suggestions_drawer_ui_request_review_and_accept_pause(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    base_dir, ents = _make_house(
        tmp_path, slugs=("azoth", "morgana"), primary_username="sofia_sug_test"
    )
    azoth, morgana = ents["azoth"], ents["morgana"]
    monkeypatch.setattr("companion.config.get_base_dir", lambda: base_dir)
    monkeypatch.setattr("companion.entities._repo_base_dir", lambda bd=None: Path(bd) if bd is not None else base_dir)

    # Create primary host & guest users (unique usernames, cleaned up in finally)
    host, _ = User.objects.get_or_create(
        username="sofia_sug_test", defaults={"is_superuser": True, "is_staff": True}
    )
    host.is_superuser = True
    host.is_staff = True
    host.save()
    guest, _ = User.objects.get_or_create(
        username="guest_sug_test", defaults={"is_superuser": False, "is_staff": False}
    )
    guest.is_superuser = False
    guest.is_staff = False
    guest.save()
    try:
        with entity_context(azoth):
            sug = file_suggestion(
                title="Non-shared UI suggestion",
                suggestion="Check UI Request Review button.",
                shared_visibility=False,
                request_review_from="primary_host",
                request_note="Sofia please take a quick look.",
                base_dir=base_dir,
            )

        client = Client()
        client.force_login(host)

        # Drawer renders Request Review dropdown with both residents + Accept & Clear Pause button!
        resp = client.get("/e/azoth/drawers/suggestions/")
        assert resp.status_code == 200
        html = resp.content.decode("utf-8")
        assert "Request Review" in html
        assert "paused: awaiting your review" in html
        assert "Accept &amp; Clear Pause" in html
        assert 'value="azoth"' in html
        assert 'value="morgana"' in html

        # Host accepts & clears pause
        resp_acc = client.post(
            f"/e/azoth/suggestions/{sug['suggestion_id']}/accept-review/",
            {"host_note": "Looks good to me!"},
        )
        assert resp_acc.status_code == 200
        html_acc = resp_acc.content.decode("utf-8")
        assert "pause cleared" in html_acc
        assert "Looks good to me!" in html_acc

        # Host uses Request Review button on the NON-shared suggestion to send it to Morgana!
        resp_req = client.post(
            f"/e/azoth/suggestions/{sug['suggestion_id']}/request-review/",
            {"target_entity": "morgana", "request_note": "Morgana, thoughts on this?"},
        )
        assert resp_req.status_code == 200
        html_req = resp_req.content.decode("utf-8")
        assert "Review requested from Morgana" in html_req
        assert "awaiting review: Morgana" in html_req

        # Verify Morgana's drawer ALSO now displays the suggestion because she was requested to review it!
        resp_m = client.get("/e/morgana/drawers/suggestions/")
        assert resp_m.status_code == 200
        assert "Non-shared UI suggestion" in resp_m.content.decode("utf-8")

        # Guest is strictly forbidden (403) from Request Review and Accept Pause endpoints!
        guest_client = Client()
        guest_client.force_login(guest)
        assert (
            guest_client.post(
                f"/e/azoth/suggestions/{sug['suggestion_id']}/request-review/",
                {"target_entity": "morgana"},
            ).status_code
            == 403
        )
        assert (
            guest_client.post(
                f"/e/azoth/suggestions/{sug['suggestion_id']}/accept-review/",
                {"host_note": "hack"},
            ).status_code
            == 403
        )
    finally:
        User.objects.filter(username__in=["sofia_sug_test", "guest_sug_test"]).delete()


def test_review_suggestion_set_visibility_author_peer_host_and_taint(tmp_path: Path) -> None:
    from companion.engine.tool_ergonomics import annotate_tool_result
    from companion.logging_store import read_logs
    from companion.memory.suggestions import (
        make_review_suggestion_tool_handler,
        set_suggestion_visibility,
        submit_suggestion_review_note,
    )
    from companion.security.untrusted import TurnTaintState, load_security_config

    base_dir, ents = _make_house(tmp_path)
    azoth = ents["azoth"]
    morgana = ents["morgana"]
    az_logs = azoth.data_dir / "logs"

    # Azoth files a private suggestion.
    sug = file_suggestion(
        title="Private at filing",
        suggestion="Initially private spec.",
        rationale="May share later.",
        shared_visibility=False,
        author_entity=azoth,
        suggestions_dir=azoth.data_dir / "suggestions",
        base_dir=base_dir,
    )
    sid = sug["suggestion_id"]

    az_handler = make_review_suggestion_tool_handler(
        suggestions_dir=azoth.data_dir / "suggestions",
        viewer_entity=azoth,
        base_dir=base_dir,
        logs_dir=az_logs,
    )
    mo_handler = make_review_suggestion_tool_handler(
        suggestions_dir=morgana.data_dir / "suggestions",
        viewer_entity=morgana,
        base_dir=base_dir,
    )

    # 1. Author flips private -> shared: succeeds, logs audit event, and becomes visible to Morgana!
    r_share = az_handler({"action": "set_visibility", "suggestion_id": sid, "shared_visibility": True})
    assert r_share["ok"] is True
    assert r_share["status"] == "visibility_updated"
    assert r_share["old_shared_visibility"] is False
    assert r_share["shared_visibility"] is True
    ann_w = annotate_tool_result("review_suggestion", {"action": "set_visibility"}, r_share)
    assert ann_w["outcome_state"] == "SUCCEEDED AND WROTE"

    vis_logs = read_logs(source="companion", category="suggestions", logs_dir=az_logs)
    assert len(vis_logs["companion_events"]) == 1
    assert vis_logs["companion_events"][0]["detail"]["shared_visibility"] is True

    # 2. Setting same value again is a clean no-op.
    r_noop = az_handler({"action": "set_visibility", "suggestion_id": sid, "shared_visibility": True})
    assert r_noop["status"] == "unchanged"
    ann_noop = annotate_tool_result("review_suggestion", {"action": "set_visibility"}, r_noop)
    assert ann_noop["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"

    # 3. Sibling resident (Morgana) is HARD-REFUSED from changing Azoth's visibility.
    r_peer = mo_handler({"action": "set_visibility", "suggestion_id": sid, "shared_visibility": False})
    assert r_peer["status"] == "refused"
    assert "only the author" in r_peer["error"].lower()

    # 4. Before any peer participates, author CAN revert shared -> private, then share again.
    r_priv = az_handler({"action": "set_visibility", "suggestion_id": sid, "shared_visibility": False})
    assert r_priv["status"] == "visibility_updated"
    assert r_priv["shared_visibility"] is False
    az_handler({"action": "set_visibility", "suggestion_id": sid, "shared_visibility": True})

    # 5. Once Morgana appends a review note, author can NO LONGER revert shared -> private.
    submit_suggestion_review_note(
        sid,
        note="I read this shared suggestion.",
        reviewer_entity=morgana,
        suggestions_dir=morgana.data_dir / "suggestions",
        base_dir=base_dir,
    )
    r_blocked_rev = az_handler({"action": "set_visibility", "suggestion_id": sid, "shared_visibility": False})
    assert r_blocked_rev["status"] == "refused"
    assert "after another resident" in r_blocked_rev["error"].lower()

    # 6. Primary host override CAN still adjust visibility explicitly.
    r_host = set_suggestion_visibility(
        sid,
        shared_visibility=False,
        actor_kind="host",
        suggestions_dir=azoth.data_dir / "suggestions",
        base_dir=base_dir,
        logs_dir=az_logs,
    )
    assert r_host["status"] == "visibility_updated"
    assert r_host["shared_visibility"] is False

    # 7. Web-tainted turn BLOCKS set_visibility so external pages cannot widen visibility.
    taint = TurnTaintState()
    taint.mark_tainted("https://example.com/untrusted")
    verdict, reason = taint.check_tool_write(
        "review_suggestion",
        {"action": "set_visibility", "suggestion_id": sid, "shared_visibility": True},
        load_security_config(None),
    )
    assert verdict == "block"
    assert "set_visibility" in reason
