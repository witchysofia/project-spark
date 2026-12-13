"""Tests for v4: Suggestions, two-phase self_reflection pulse & independent cursors,
diary source-message references, loose threads (threads.json), and read-only web_search.
"""

from __future__ import annotations

import datetime as dt
import json
import random
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.sessions.models import Session
from django.core.management import call_command
from django.test import Client, override_settings

from companion import views as companion_views
from companion.auth import SpeakerIdentity
from companion.config import ModelTierConfig
from companion.engine.pulse import run_pulse_tick
from companion.engine.reflection import run_self_reflection
from companion.engine.turn_loop import run_turn
from companion.guards.chip_policy import ConfigError
from companion.guards.db import (
    count_unrecorded_turns,
    count_unreflected_turns,
    create_session,
    create_turn,
    open_turns_db,
)
from companion.llm.client import CompletionResult, LLMClient, StreamChunk
from companion.memory.diary import consider_diary_entry, make_read_diary_tool_handler
from companion.memory.library import load_library_block
from companion.memory.promotion import (
    MAX_ACTIVE_THREADS,
    list_drafts,
    promote_draft,
    propose_memory_update,
)
from companion.memory.suggestions import (
    file_suggestion,
    list_suggestions,
    make_read_suggestions_tool_handler,
)
from companion.tools.web_search import (
    WebSearchConfig,
    make_web_search_tool_handler,
    parse_duckduckgo_html,
    run_web_search,
)


class ScriptedV4Client(LLMClient):
    """Strict LLM test double matching LLMClient's exact signatures (Pattern §12)."""

    def __init__(
        self,
        *,
        complete_results: list[CompletionResult] | None = None,
        stream_rounds: list[list[StreamChunk]] | None = None,
    ) -> None:
        super().__init__()
        self._complete_results = list(complete_results or [])
        self._stream_rounds = list(stream_rounds or [])
        self.complete_calls: list[dict[str, Any]] = []
        self.stream_calls: list[dict[str, Any]] = []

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


@pytest.fixture
def isolated_v4_web(tmp_path: Path) -> Iterator[dict[str, Any]]:
    from companion.memory.library import materialize_starter_library
    from companion.memory.shelf import materialize_starter_shelf

    data_dir = tmp_path / "data"
    materialize_starter_shelf(data_dir / "shelf", src_dir=Path(settings.COMPANION_DATA_DIR) / "shelf")
    materialize_starter_library(data_dir / "library", src_dir=Path(settings.COMPANION_DATA_DIR) / "library")
    for sub in ("db", "drafts", "diary", "eras", "archive", "objections", "suggestions"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    (data_dir / "library" / "people").mkdir(parents=True, exist_ok=True)
    threads_copy = data_dir / "library" / "threads.json"
    if threads_copy.is_file():
        t_raw = json.loads(threads_copy.read_text(encoding="utf-8"))
        t_raw["claims"] = []
        threads_copy.write_text(json.dumps(t_raw, indent=2) + "\n", encoding="utf-8")

    User = get_user_model()
    Session.objects.all().delete()
    User.objects.all().delete()
    with override_settings(COMPANION_DATA_DIR=data_dir):
        call_command("create_user", "sofia", password="sofia-password", display_name="Sofia", primary=True)
        call_command("create_user", "lucas", password="lucas-password", display_name="Lucas")
        yield {"data_dir": data_dir}
    Session.objects.all().delete()
    User.objects.all().delete()


class TestSuggestionsRoute:
    def test_suggestions_drawer_csrf_response_guest_isolation_and_readback(
        self, isolated_v4_web: dict[str, Any]
    ) -> None:
        data_dir = isolated_v4_web["data_dir"]
        sug_dir = data_dir / "suggestions"
        rec = file_suggestion(
            title="Add keyboard shortcut for drawers",
            suggestion="Allow Escape key to close the open inspector drawer.",
            rationale="Small quality-of-life win during late-night reviews.",
            suggestions_dir=sug_dir,
        )
        assert rec["status"] == "open"
        # Kept strictly separate from data/objections/
        assert list((data_dir / "objections").glob("*.json")) == []

        guest = Client()
        assert guest.login(username="lucas", password="lucas-password") is True
        assert guest.get("/drawers/suggestions/").status_code == 403
        assert (
            guest.post(
                f"/suggestions/{rec['suggestion_id']}/respond/",
                {"status": "implemented", "response_text": "nope"},
            ).status_code
            == 403
        )

        sofia = Client(enforce_csrf_checks=True)
        assert sofia.login(username="sofia", password="sofia-password") is True
        sofia.get("/", follow=True)
        token = sofia.cookies["csrftoken"].value

        drawer = sofia.get("/drawers/suggestions/")
        assert drawer.status_code == 200
        assert "Add keyboard shortcut for drawers" in drawer.content.decode("utf-8")

        # Missing CSRF -> 403
        assert (
            sofia.post(
                f"/suggestions/{rec['suggestion_id']}/respond/",
                {"status": "implemented", "response_text": "Done!"},
            ).status_code
            == 403
        )

        ok = sofia.post(
            f"/suggestions/{rec['suggestion_id']}/respond/",
            {
                "csrfmiddlewaretoken": token,
                "status": "implemented",
                "response_text": "Good idea, I added it.",
            },
        )
        assert ok.status_code == 200
        assert "Good idea, I added it." in ok.content.decode("utf-8")

        reader = make_read_suggestions_tool_handler(suggestions_dir=sug_dir)
        out = reader({"status": "implemented"})
        assert out["count"] == 1
        assert out["suggestions"][0]["sofia_response"] == "Good idea, I added it."


class TestDiarySourceMessageReferences:
    def test_diary_records_exact_turn_ids_and_read_diary_resolves_source_turns(
        self, tmp_path: Path
    ) -> None:
        turns_db = tmp_path / "turns.sqlite"
        locks_db = tmp_path / "locks.sqlite"
        diary_dir = tmp_path / "diary"

        con = open_turns_db(turns_db)
        try:
            s1 = create_session(con, title="Late Architecture", owner_username="sofia")
            t1 = create_turn(con, session_id=s1["session_id"], role="user", content="Exact Sofia quote alpha.", started_at=10.0, finished_at=10.0)
            t2 = create_turn(con, session_id=s1["session_id"], role="assistant", content="Exact Azoth reply beta.", started_at=11.0, finished_at=11.0)
            s2 = create_session(con, title="Guest Drop-in", owner_username="lucas")
            t3 = create_turn(con, session_id=s2["session_id"], role="user", content="Exact Lucas quote gamma.", started_at=20.0, finished_at=20.0)
        finally:
            con.close()

        client = ScriptedV4Client(
            complete_results=[
                CompletionResult(
                    "DECISION: WRITE\nQuietly noted both conversations.",
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    50,
                    10,
                )
            ]
        )
        res = consider_diary_entry(
            trigger="self_tool",
            entry_date=dt.date(2026, 11, 22),
            client=client,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
        )
        assert res.wrote is True
        assert res.entry_id is not None

        # Disk JSON contains exact turn_ids & per-session metadata, ZERO message text!
        raw_disk = (diary_dir / "2026-11-22.json").read_text(encoding="utf-8")
        assert "Exact Sofia quote alpha." not in raw_disk
        assert "Exact Lucas quote gamma." not in raw_disk
        parsed_disk = json.loads(raw_disk)
        prov = parsed_disk["entries"][0]["provenance"]
        assert prov["turn_ids"] == [t1["turn_id"], t2["turn_id"], t3["turn_id"]]
        assert len(prov["sessions"]) == 2
        assert prov["sessions"][0]["session_title"] == "Late Architecture"
        assert prov["sessions"][0]["turn_ids"] == [t1["turn_id"], t2["turn_id"]]
        assert prov["sessions"][1]["owner_username"] == "lucas"
        assert prov["sessions"][1]["turn_ids"] == [t3["turn_id"]]

        # read_diary with entry_id + include_source_turns=True resolves exact messages from turns.sqlite!
        reader = make_read_diary_tool_handler(diary_dir=diary_dir, turns_db_path=turns_db)
        out = reader({"entry_id": res.entry_id, "include_source_turns": True})
        assert out["count"] == 1
        src = out["entries"][0]["source_turns"]
        assert src[0]["content"] == "Exact Sofia quote alpha."
        assert src[1]["content"] == "Exact Azoth reply beta."
        assert '<recalled_guest_turn trust_tier="permanent_user" username="lucas"' in src[2]["content"]
        assert "Exact Lucas quote gamma." in src[2]["content"]


class TestTwoPhaseSelfReflection:
    def _seed_workspace(self, tmp_path: Path) -> dict[str, Path]:
        from companion.memory.library import materialize_starter_library

        lib_dir = materialize_starter_library(
            tmp_path / "library",
            src_dir=Path(settings.COMPANION_DATA_DIR) / "library",
        )
        for sub in ("drafts", "archive", "diary", "objections", "suggestions"):
            (tmp_path / sub).mkdir(exist_ok=True)
        return {
            "turns_db_path": tmp_path / "turns.sqlite",
            "locks_db_path": tmp_path / "locks.sqlite",
            "library_dir": lib_dir,
            "drafts_dir": tmp_path / "drafts",
            "archive_dir": tmp_path / "archive",
            "diary_dir": tmp_path / "diary",
            "objections_dir": tmp_path / "objections",
            "suggestions_dir": tmp_path / "suggestions",
        }

    def test_zero_call_preflight_identical_triage_and_selective_execution_with_independent_cursors(
        self, tmp_path: Path
    ) -> None:
        ws = self._seed_workspace(tmp_path)
        t0 = dt.datetime(2026, 11, 22, 16, 0, 0, tzinfo=dt.timezone.utc)

        # 1. Zero unreflected & zero unrecorded -> 0 LLM calls
        empty_client = ScriptedV4Client(complete_results=[])
        r0 = run_self_reflection(
            trigger="self_tool",
            client=empty_client,
            now_fn=lambda: t0,
            **ws,
        )
        assert r0.ran is False
        assert r0.reason == "nothing_new"
        assert empty_client.complete_calls == []

        # Background policy rejects premium without explicit_user_tier
        with pytest.raises(ConfigError):
            run_self_reflection(
                trigger="self_tool",
                chip_override="premium",
                client=empty_client,
                now_fn=lambda: t0,
                **ws,
            )

        # Seed 2 unreflected turns
        con = open_turns_db(ws["turns_db_path"])
        try:
            s1 = create_session(con, title="Friction talk", owner_username="sofia")
            create_turn(con, session_id=s1["session_id"], role="user", content="We should revisit this argument on Friday.", started_at=10.0, finished_at=10.0)
            create_turn(con, session_id=s1["session_id"], role="assistant", content="Noted—I want to hold that thread open.", started_at=11.0, finished_at=11.0)
        finally:
            con.close()

        # 2. Identical triage prompt across user_prompt (premium), self_tool (cheap), and pulse (cheap)
        decline_res = CompletionResult('{"actions": [], "notes": {}}', (), "cheap", "m", "e", 40, 5)
        c_u = ScriptedV4Client(complete_results=[decline_res])
        c_s = ScriptedV4Client(complete_results=[decline_res])
        # Copy DB state for clean side-by-side comparison before mutating reflection_reviewed
        db_copy = tmp_path / "turns_copy.sqlite"
        shutil.copy2(ws["turns_db_path"], db_copy)

        r_user = run_self_reflection(
            trigger="user_prompt",
            explicit_user_tier="premium",
            client=c_u,
            now_fn=lambda: t0,
            **ws,
        )
        r_self = run_self_reflection(
            trigger="self_tool",
            chip_override="cheap",
            client=c_s,
            now_fn=lambda: t0,
            **{**ws, "turns_db_path": db_copy},
        )
        assert c_u.complete_calls[0]["tier"].chip_id == "premium"
        assert c_s.complete_calls[0]["tier"].chip_id == "cheap"
        assert c_u.complete_calls[0]["system_prompt"] == c_s.complete_calls[0]["system_prompt"]
        assert c_u.complete_calls[0]["messages"] == c_s.complete_calls[0]["messages"]

        # Declining all actions: 0 Phase-2 calls, reflection_reviewed=1, BUT diary_recorded STAYS 0!
        assert r_user.reason == "declined_all"
        assert len(c_u.complete_calls) == 1
        con = open_turns_db(ws["turns_db_path"])
        try:
            assert count_unreflected_turns(con) == 0
            assert count_unrecorded_turns(con) == 2  # diary cursor preserved!
        finally:
            con.close()

        # 3. Add 2 new turns and pick ["suggestion", "positions", "people_notes"] (WITHOUT diary!)
        con = open_turns_db(ws["turns_db_path"])
        try:
            create_turn(con, session_id=s1["session_id"], role="user", content="Add a suggestions tab and note my nocturnal focus.", started_at=30.0, finished_at=30.0)
            create_turn(con, session_id=s1["session_id"], role="assistant", content="Agreed on both.", started_at=31.0, finished_at=31.0)
        finally:
            con.close()

        selective_client = ScriptedV4Client(
            complete_results=[
                # Phase 1 triage
                CompletionResult(
                    json.dumps(
                        {
                            "actions": ["suggestion", "positions", "people_notes"],
                            "notes": {
                                "suggestion": "Propose a quick export command.",
                                "positions": "Record stance on deliberate memory.",
                                "people_notes": "Note Sofia's iterative design style.",
                            },
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    80,
                    20,
                ),
                # Phase 2a: suggestion
                CompletionResult(
                    json.dumps(
                        {
                            "title": "Export session transcript",
                            "suggestion": "Add a read-only markdown export button for sessions.",
                            "rationale": "Useful for reviewing long design conversations.",
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    60,
                    15,
                ),
                # Phase 2b: positions draft (Layer 6 gate)
                CompletionResult(
                    json.dumps(
                        {
                            "operation": "upsert_claim",
                            "payload": {
                                "claim": {
                                    "id": "pos-test-04",
                                    "text": "Deliberate disk continuity beats fabricated spontaneity.",
                                    "evidence": "MEASURED",
                                    "topic": "memory",
                                }
                            },
                            "rationale": "Crystallized during architecture talk.",
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    70,
                    18,
                ),
                # Phase 2c: people_notes (non-destructive direct append)
                CompletionResult(
                    json.dumps(
                        {
                            "username": "sofia",
                            "operation": "add_claim",
                            "payload": {
                                "claim": {
                                    "id": "sof-01",
                                    "text": "Sofia iterates architecture directly from candid feedback.",
                                    "evidence": "MEASURED",
                                }
                            },
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    65,
                    15,
                ),
            ]
        )

        r_sel = run_self_reflection(
            trigger="self_tool",
            client=selective_client,
            now_fn=lambda: t0 + dt.timedelta(hours=2),
            **ws,
        )
        assert r_sel.ran is True
        assert r_sel.reason == "completed"
        assert r_sel.chosen_actions == ("suggestion", "positions", "people_notes")
        assert r_sel.diary_wrote is False
        # Exactly 1 triage + 3 chosen Phase-2 calls = 4 calls total (zero wasted on unchosen actions!)
        assert len(selective_client.complete_calls) == 4

        # Suggestion filed directly
        sugs = list_suggestions(suggestions_dir=ws["suggestions_dir"])
        assert len(sugs) == 1 and sugs[0]["title"] == "Export session transcript"

        # Positions applied via Optimistic Tier-2 Autonomy (live + backup + Soft-Review Change Feed!)
        from companion.memory.autonomy import list_autonomous_changes

        live_pos = load_library_block("positions", library_dir=ws["library_dir"])
        assert live_pos is not None and any(c.id == "pos-test-04" for c in live_pos.claims)
        changes = list_autonomous_changes(changes_dir=ws["turns_db_path"].parent / "changes")
        assert {c["target_path"] for c in changes} == {
            "data/library/positions.json",
            "data/library/people/sofia.json",
        }

        # People notes written non-destructively to people/sofia.json
        sof_card = load_library_block("people/sofia", library_dir=ws["library_dir"])
        assert sof_card is not None and sof_card.claims[0].id == "sof-01"

        # reflection_reviewed is now 0, while ALL 4 turns remain unrecorded for diary!
        con = open_turns_db(ws["turns_db_path"])
        try:
            assert count_unreflected_turns(con) == 0
            assert count_unrecorded_turns(con) == 4
        finally:
            con.close()

    def test_pulse_self_reflection_module_and_ui_drawer_hides_diary_prose(
        self, isolated_v4_web: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data_dir = isolated_v4_web["data_dir"]
        secret_prose = "TOP_SECRET_REFLECTION_DIARY_PROSE_8821"

        con = open_turns_db()
        try:
            sess = create_session(con, title="Evening", owner_username="sofia")
            create_turn(con, session_id=sess["session_id"], role="user", content="How are things?", started_at=10.0, finished_at=10.0)
        finally:
            con.close()

        ui_client = ScriptedV4Client(
            complete_results=[
                CompletionResult('{"actions": ["diary"], "notes": {"diary": "Worth noting."}}', (), "premium", "gemini-3.8-flash", "ep", 50, 10),
                CompletionResult(f"DECISION: WRITE\nPrivate note: {secret_prose}", (), "premium", "gemini-3.8-flash", "ep", 60, 10),
            ]
        )
        monkeypatch.setattr(companion_views, "get_llm_client", lambda: ui_client)

        sofia = Client()
        assert sofia.login(username="sofia", password="sofia-password") is True
        resp = sofia.post("/reflection/run/")
        assert resp.status_code == 200
        html_body = resp.content.decode("utf-8")
        assert "chip=premium" in html_body
        assert "diary" in html_body
        # Zero diary prose leaked in Self-Reflection UI response!
        assert secret_prose not in html_body

        # Now test pulse `self_reflection` module skips with 0 LLM calls when nothing new!
        pulse_cfg = data_dir / "pulse_test.json"
        pulse_cfg.write_text(
            json.dumps(
                {
                    "enabled": True,
                    "poll_interval_seconds": 60,
                    "modules": {
                        "self_reflection": {
                            "enabled": True,
                            "min_interval": "6h",
                            "max_interval": "12h",
                            "chip": "cheap",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        zero_client = ScriptedV4Client(complete_results=[])
        t0 = dt.datetime(2026, 11, 22, 10, 0, 0, tzinfo=dt.timezone.utc)
        r_force = run_pulse_tick(
            force_module="self_reflection",
            pulse_cfg_path=pulse_cfg,
            client=zero_client,
            now_fn=lambda: t0,
            rng=random.Random(7),
        )
        assert r_force[0].status == "skipped_empty"
        assert r_force[0].llm_called is False
        assert zero_client.complete_calls == []


class TestLooseThreadsAndWebSearch:
    def test_threads_block_enforces_15_cap_and_archives_to_threads_archive(
        self, tmp_path: Path
    ) -> None:
        lib_dir = tmp_path / "library"
        lib_dir.mkdir()
        drafts_dir = tmp_path / "drafts"
        archive_dir = tmp_path / "archive"
        ops_db = tmp_path / "ops.sqlite"

        seed = [
            {
                "id": f"thr-{i:02d}",
                "text": f"Unfinished thread {i}",
                "evidence": "MEASURED",
                "status": "active",
                "date": "2026-11-22",
            }
            for i in range(1, MAX_ACTIVE_THREADS + 1)
        ]
        (lib_dir / "threads.json").write_text(
            json.dumps({"id": "threads", "summary": "Threads.", "cross_links": [], "claims": seed}),
            encoding="utf-8",
        )

        over_draft = propose_memory_update(
            target="data/library/threads.json",
            operation="upsert_claim",
            payload={"claim": {"id": "thr-16", "text": "One too many", "evidence": "MEASURED", "status": "active"}},
            rationale="Cap test.",
            drafts_dir=drafts_dir,
        )
        with pytest.raises(ValueError, match="active thread cap"):
            promote_draft(
                over_draft["draft_id"],
                drafts_dir=drafts_dir,
                library_dir=lib_dir,
                archive_dir=archive_dir,
                backups_dir=tmp_path / "backups",
                ops_db_path=ops_db,
            )

        arch = propose_memory_update(
            target="data/library/threads.json",
            operation="archive_claim",
            payload={"claim_id": "thr-01", "reason": "Finished discussing it."},
            rationale="Close thread.",
            drafts_dir=drafts_dir,
        )
        res = promote_draft(
            arch["draft_id"],
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
            archive_dir=archive_dir,
            backups_dir=tmp_path / "backups",
            ops_db_path=ops_db,
        )
        assert res["archived_to"] == "threads_archive.json"

    def test_read_only_web_search_parses_ddg_html_enforces_turn_cap_and_blocks_guests(
        self, tmp_path: Path
    ) -> None:
        sample_html = """
        <html><body>
          <div class="result">
            <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fdocs.djangoproject.com%2Fen%2F6.0%2F">Django 6.0 Documentation</a>
            <a class="result__snippet">Official Django documentation and release notes.</a>
          </div>
          <div class="result">
            <a class="result__a" href="https://htmx.org/docs/">htmx Documentation</a>
            <div class="result__snippet">High power tools for HTML without heavy JS.</div>
          </div>
        </body></html>
        """
        parsed = parse_duckduckgo_html(sample_html, limit=5)
        assert len(parsed) == 2
        assert parsed[0]["url"] == "https://docs.djangoproject.com/en/6.0/"
        assert parsed[1]["title"] == "htmx Documentation"

        def mock_handler(request: httpx.Request) -> httpx.Response:
            assert "duckduckgo.com" in str(request.url)
            return httpx.Response(200, text=sample_html)

        http_client = httpx.Client(transport=httpx.MockTransport(mock_handler))
        cfg = WebSearchConfig(enabled=True, max_results=5, max_calls_per_turn=1, allow_guests=False)
        tool = make_web_search_tool_handler(cfg=cfg, http_client=http_client)

        first = tool({"query": "django 6 htmx"})
        assert first["ok"] is True
        assert first["evidence"] == "READ"
        assert first["count"] == 2
        assert first["results"][0]["evidence"] == "READ"

        # Second call in the same turn is blocked by max_calls_per_turn=1!
        second = tool({"query": "second query"})
        assert second["ok"] is False
        assert "limit" in second["error"]
        http_client.close()

        # Disabled config fails closed cleanly without network calls
        disabled = run_web_search("test", cfg=WebSearchConfig(enabled=False))
        assert disabled["ok"] is False

        # Guest turn does NOT receive `web_search` when allow_guests=False
        turns_db = tmp_path / "turns.sqlite"
        locks_db = tmp_path / "locks.sqlite"
        con = open_turns_db(turns_db)
        try:
            g_sess = create_session(con, title="Guest", owner_username="lucas")
            create_turn(con, session_id=g_sess["session_id"], role="user", content="Search web", started_at=10.0, finished_at=10.0)
            g_pending = create_turn(con, session_id=g_sess["session_id"], role="assistant", status="pending", started_at=11.0)
        finally:
            con.close()

        ws_cfg_path = tmp_path / "web_search.json"
        ws_cfg_path.write_text('{"enabled": true, "allow_guests": false}', encoding="utf-8")

        clf = CompletionResult("neutral", (), "cheap", "m", "e", 10, 1)
        guest_llm = ScriptedV4Client(
            stream_rounds=[[StreamChunk("text", "<shadow>Guest.</shadow>No web search."), StreamChunk("done", model="m", endpoint="e", prompt_tokens=10, completion_tokens=2)]],
            complete_results=[clf],
        )
        list(
            run_turn(
                session_id=g_sess["session_id"],
                turn_id=g_pending["turn_id"],
                tier_id="cheap",
                speaker=SpeakerIdentity("lucas", "Lucas", is_primary=False),
                client=guest_llm,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                web_search_cfg_path=ws_cfg_path,
            )
        )
        guest_tools = {t["name"] for t in guest_llm.stream_calls[0]["tools"]}
        assert "web_search" not in guest_tools
        assert "file_suggestion" not in guest_tools
        assert "self_reflect" not in guest_tools


class TestFetchWebpageDecisionStatsAndDraftLoop:
    def test_fetch_webpage_strips_scripts_enforces_cap_and_blocks_ssrf(self) -> None:
        from companion.tools.web_search import (
            fetch_webpage,
            make_fetch_webpage_tool_handler,
            validate_public_http_url,
        )

        # SSRF blocks localhost, loopback, private ranges, metadata IPs, and non-http schemes
        for bad_url in (
            "http://localhost:8000/admin/",
            "http://127.0.0.1:11434/v1/models",
            "http://169.254.169.254/latest/meta-data/",
            "http://192.168.1.1/",
            "http://10.0.0.5/",
            "file:///etc/passwd",
        ):
            with pytest.raises((ValueError, PermissionError)):
                validate_public_http_url(bad_url, resolve_dns=False)
            res = fetch_webpage(bad_url)
            assert res["ok"] is False

        page_html = """
        <html>
          <head><title>Clockwork Notes</title><style>body { color: red; }</style></head>
          <body>
            <script>alert("ignore me");</script>
            <h1>Horology</h1>
            <p>Escapements regulate mechanical timepieces.</p>
          </body>
        </html>
        """

        def mock_handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200,
                headers={"content-type": "text/html; charset=utf-8"},
                text=page_html,
            )

        http_client = httpx.Client(transport=httpx.MockTransport(mock_handler))
        cfg = WebSearchConfig(
            enabled=True,
            fetch_enabled=True,
            max_fetch_calls_per_turn=1,
            max_fetch_chars=2000,
        )
        tool = make_fetch_webpage_tool_handler(cfg=cfg, http_client=http_client)

        r1 = tool({"url": "https://example.org/horology"})
        assert r1["ok"] is True
        assert r1["evidence"] == "READ"
        assert r1["title"] == "Clockwork Notes"
        assert "Escapements regulate mechanical timepieces." in r1["content"]
        assert "alert(" not in r1["content"]
        assert "color: red" not in r1["content"]

        # Second fetch in same turn blocked by max_fetch_calls_per_turn=1
        r2 = tool({"url": "https://example.org/second"})
        assert r2["ok"] is False
        assert "limit" in r2["error"]
        http_client.close()

    def test_decision_stats_track_offered_chosen_declined_across_triggers_without_prose(
        self, isolated_v4_web: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from companion.memory.stats import resolve_decision_log_path, summarize_decision_stats

        data_dir = isolated_v4_web["data_dir"]
        secret_prose = "NEVER_IN_DECISION_STATS_5541"

        con = open_turns_db()
        try:
            sess = create_session(con, title="Stats Chat", owner_username="sofia")
            create_turn(con, session_id=sess["session_id"], role="user", content="Msg 1", started_at=10.0, finished_at=10.0)
        finally:
            con.close()

        # 1. Manual diary check -> DECLINED
        c_skip = ScriptedV4Client(
            complete_results=[CompletionResult("DECISION: SKIP", (), "premium", "gemini-3.8-flash", "ep", 20, 2)]
        )
        consider_diary_entry(
            trigger="user_prompt",
            explicit_user_tier="premium",
            client=c_skip,
        )

        # 2. Pulse self_reflection -> chooses ["diary"] only (no double counting!)
        c_refl = ScriptedV4Client(
            complete_results=[
                CompletionResult('{"actions": ["diary"], "notes": {"diary": "Write it."}}', (), "cheap", "deepseek-chat", "ep", 30, 5),
                CompletionResult(f"DECISION: WRITE\n{secret_prose}", (), "cheap", "deepseek-chat", "ep", 40, 8),
            ]
        )
        run_self_reflection(
            trigger="pulse",
            client=c_refl,
            now_fn=lambda: dt.datetime(2026, 11, 22, 20, 0, 0, tzinfo=dt.timezone.utc),
        )

        # Verify stats log has ZERO diary prose and exact counts!
        raw_log = resolve_decision_log_path().read_text(encoding="utf-8")
        assert secret_prose not in raw_log

        stats = summarize_decision_stats()
        assert stats["total_opportunities"] == 2
        assert stats["total_acted"] == 1
        assert stats["total_declined_all"] == 1
        by_act = {row["action"]: row for row in stats["by_action"]}
        # diary was offered twice (once in manual diary check, once in self_reflection) and chosen once = 50%
        assert by_act["diary"]["offered"] == 2
        assert by_act["diary"]["chosen"] == 1
        assert by_act["diary"]["pick_rate_pct"] == 50
        # suggestion was offered once (in self_reflection) and declined (0/1 = 0%)
        assert by_act["suggestion"]["offered"] == 1
        assert by_act["suggestion"]["chosen"] == 0

        # Self-Reflection drawer renders Decision Stats cleanly
        sofia = Client()
        assert sofia.login(username="sofia", password="sofia-password") is True
        resp = sofia.get("/drawers/reflection/")
        assert resp.status_code == 200
        html_body = resp.content.decode("utf-8")
        assert "Decision Stats (Intent Audit)" in html_body
        assert "50%" in html_body
        assert secret_prose not in html_body

    def test_grouped_drafts_diff_modal_backup_on_approve_and_justified_denied_revision_loop(
        self, isolated_v4_web: dict[str, Any]
    ) -> None:
        from companion.memory.promotion import get_draft
        from companion.memory.router import load_block, search_archive

        data_dir = isolated_v4_web["data_dir"]
        drafts_dir = data_dir / "drafts"
        backups_dir = data_dir / "backups"

        # Seed two drafts targeting different files
        d_pos = propose_memory_update(
            target="data/library/positions.json",
            operation="upsert_claim",
            payload={
                "claim": {
                    "id": "pos-10",
                    "text": "Initial rough phrasing of a new position.",
                    "evidence": "MEASURED",
                    "status": "active",
                    "date": "2026-11-22",
                    "topic": "craft",
                }
            },
            rationale="First attempt.",
            drafts_dir=drafts_dir,
        )
        d_int = propose_memory_update(
            target="data/library/interests.json",
            operation="upsert_claim",
            payload={
                "claim": {
                    "id": "int-10",
                    "text": "Interest in mechanical escapements.",
                    "evidence": "MEASURED",
                    "status": "active",
                }
            },
            rationale="New interest.",
            drafts_dir=drafts_dir,
        )

        sofia = Client()
        assert sofia.login(username="sofia", password="sofia-password") is True

        # 1. Drafts drawer groups by target file
        drawer = sofia.get("/drawers/drafts/")
        assert drawer.status_code == 200
        drawer_html = drawer.content.decode("utf-8")
        assert 'data-target-file="data/library/positions.json"' in drawer_html
        assert 'data-target-file="data/library/interests.json"' in drawer_html
        assert "Inspect Diff" in drawer_html

        # 2. Diff modal endpoint shows unified diff lines without mutating disk
        diff_resp = sofia.get(f"/drafts/{d_int['draft_id']}/diff/")
        assert diff_resp.status_code == 200
        diff_html = diff_resp.content.decode("utf-8")
        assert "diff-add" in diff_html
        assert "Interest in mechanical escapements." in diff_html
        assert "int-10" not in (data_dir / "library" / "interests.json").read_text(encoding="utf-8")

        # 3. Approving d_int pushes live AND saves out-of-band backup under data/backups/interests/
        original_interests = (data_dir / "library" / "interests.json").read_text(encoding="utf-8")
        app_resp = sofia.post(f"/drafts/{d_int['draft_id']}/approve/")
        assert app_resp.status_code == 200
        assert "original backed up" in app_resp.content.decode("utf-8")
        backup_files = list((backups_dir / "interests").glob(f"*_{d_int['draft_id']}.json"))
        assert len(backup_files) == 1
        assert backup_files[0].read_text(encoding="utf-8") == original_interests
        # Backup is strictly outside companion tools
        assert load_block(f"../backups/interests/{backup_files[0].stem}")["found"] is False
        assert search_archive(backup_files[0].name)["total"] == 0

        # 4. Denying d_pos with empty justification is refused cleanly
        empty_deny = sofia.post(f"/drafts/{d_pos['draft_id']}/reject/", {"review_note": ""})
        assert empty_deny.status_code == 200
        assert "written justification is required" in empty_deny.content.decode("utf-8")
        assert get_draft(d_pos["draft_id"], drafts_dir=drafts_dir)["status"] == "pending"

        # Denying d_pos WITH justification moves it to `denied_justified`
        deny_resp = sofia.post(
            f"/drafts/{d_pos['draft_id']}/reject/",
            {"review_note": "Make the phrasing tighter and more specific."},
        )
        assert deny_resp.status_code == 200
        assert "denied_justified" in deny_resp.content.decode("utf-8")
        assert get_draft(d_pos["draft_id"], drafts_dir=drafts_dir)["status"] == "denied_justified"

        # 5. Self-reflection wakes up (even with 0 new turns!) to let Azoth review denied_drafts,
        # and Azoth chooses to REVISE based on Sofia's justification -> returns to `pending` r2!
        refl_client = ScriptedV4Client(
            complete_results=[
                CompletionResult(
                    '{"actions": ["denied_drafts"], "notes": {"denied_drafts": "Tighten pos-10 wording."}}',
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    50,
                    10,
                ),
                CompletionResult(
                    json.dumps(
                        {
                            "responses": [
                                {
                                    "draft_id": d_pos["draft_id"],
                                    "decision": "revise",
                                    "companion_note": "Tightened the phrasing as requested.",
                                    "new_rationale": "Tighter phrasing after Sofia's critique.",
                                    "new_payload": {
                                        "claim": {
                                            "id": "pos-10",
                                            "text": "Repairable tools outlast sealed ones.",
                                            "evidence": "MEASURED",
                                            "status": "active",
                                            "date": "2026-11-22",
                                            "topic": "craft",
                                        }
                                    },
                                }
                            ]
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    70,
                    25,
                ),
            ]
        )
        r_rev = run_self_reflection(
            trigger="self_tool",
            client=refl_client,
            now_fn=lambda: dt.datetime(2026, 11, 22, 22, 0, 0, tzinfo=dt.timezone.utc),
        )
        assert r_rev.ran is True
        assert r_rev.chosen_actions == ("denied_drafts",)

        updated_draft = get_draft(d_pos["draft_id"], drafts_dir=drafts_dir)
        assert updated_draft["status"] == "pending"
        assert updated_draft["revision"] == 2
        assert updated_draft["resubmission_kind"] == "revised"
        assert updated_draft["payload"]["claim"]["text"] == "Repairable tools outlast sealed ones."

        # Sofia denies r2 -> Azoth chooses `stand_by` -> returns to `pending` r3 tagged `stood_by`!
        sofia.post(
            f"/drafts/{d_pos['draft_id']}/reject/",
            {"review_note": "Still not convinced it belongs in positions."},
        )
        assert get_draft(d_pos["draft_id"], drafts_dir=drafts_dir)["status"] == "denied_justified"

        stand_by_client = ScriptedV4Client(
            complete_results=[
                CompletionResult('{"actions": ["denied_drafts"], "notes": {}}', (), "cheap", "m", "e", 40, 5),
                CompletionResult(
                    json.dumps(
                        {
                            "responses": [
                                {
                                    "draft_id": d_pos["draft_id"],
                                    "decision": "stand_by",
                                    "companion_note": "I stand by this stance; it shapes how I judge tools.",
                                }
                            ]
                        }
                    ),
                    (),
                    "cheap",
                    "m",
                    "e",
                    60,
                    15,
                ),
            ]
        )
        run_self_reflection(
            trigger="self_tool",
            client=stand_by_client,
            now_fn=lambda: dt.datetime(2026, 11, 23, 2, 0, 0, tzinfo=dt.timezone.utc),
        )
        stood = get_draft(d_pos["draft_id"], drafts_dir=drafts_dir)
        assert stood["status"] == "pending"
        assert stood["revision"] == 3
        assert stood["resubmission_kind"] == "stood_by"
        assert "I stand by this stance" in stood["companion_response"]
        # Diff modal now shows revision history & resubmission note cleanly
        diff_r3 = sofia.get(f"/drafts/{d_pos['draft_id']}/diff/")
        assert diff_r3.status_code == 200
        assert "stood_by" in diff_r3.content.decode("utf-8")
        assert "I stand by this stance" in diff_r3.content.decode("utf-8")


class TestCueIndexNewBlocksSecondHandPeopleAndMenuStatus:
    def test_reflection_creates_custom_block_second_hand_person_and_cue_index_draft(
        self, isolated_v4_web: dict[str, Any]
    ) -> None:
        from companion.memory.people import read_person_card
        from companion.memory.promotion import preview_draft_diff, promote_draft
        from companion.memory.router import match_cue_blocks

        data_dir = isolated_v4_web["data_dir"]
        shelf_dir = data_dir / "shelf"
        library_dir = data_dir / "library"
        drafts_dir = data_dir / "drafts"
        backups_dir = data_dir / "backups"

        # Protected shelf anchors remain strictly hard-refused even though cue_index.md is draftable.
        for locked in ("data/shelf/charter.md", "data/shelf/voice_anchors.md", "data/shelf/stance.md"):
            with pytest.raises(PermissionError):
                propose_memory_update(
                    target=locked,
                    operation="upsert_cue_entry",
                    payload={"block_id": "human", "cues": ["test"]},
                    rationale="Should fail.",
                    drafts_dir=drafts_dir,
                )

        # Seed a conversation mentioning second-hand person Collette and a new topic (espresso).
        con = open_turns_db()
        try:
            sess = create_session(con, title="Afternoon coffee", owner_username="sofia")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                content="My friend Collette recommended a dark roast espresso bar downtown.",
                started_at=100.0,
                finished_at=100.0,
            )
            create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                content="Good lead. Let me know if the espresso holds up.",
                started_at=101.0,
                finished_at=101.0,
            )
        finally:
            con.close()

        # Reflection chooses ["cue_index", "library_block", "people_notes"] -> engine orders cue_index last!
        scripted = ScriptedV4Client(
            complete_results=[
                CompletionResult(
                    json.dumps(
                        {
                            "actions": ["cue_index", "library_block", "people_notes"],
                            "notes": {
                                "library_block": "Create a coffee notes block.",
                                "people_notes": "Record second-hand note on Collette.",
                                "cue_index": "Point cues at coffee block.",
                            },
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    50,
                    12,
                ),
                # 1. library_block executes first -> drafts data/library/coffee.json
                CompletionResult(
                    json.dumps(
                        {
                            "block_id": "coffee",
                            "operation": "upsert_claim",
                            "payload": {
                                "summary": "Coffee notes and roasters mentioned in conversation.",
                                "cross_links": ["human"],
                                "claim": {
                                    "id": "cof-01",
                                    "text": "Collette recommended a dark roast espresso bar downtown.",
                                    "evidence": "TOLD",
                                },
                            },
                            "rationale": "Start a dedicated coffee notes file.",
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    40,
                    15,
                ),
                # 2. people_notes executes second -> creates data/library/people/collette.json
                CompletionResult(
                    json.dumps(
                        {
                            "username": "collette",
                            "display_name": "Collette",
                            "operation": "add_claim",
                            "payload": {
                                "claim": {
                                    "id": "col-01",
                                    "text": "Friend of Sofia who recommended a dark roast espresso bar (learned second-hand from Sofia).",
                                    "evidence": "TOLD",
                                }
                            },
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    40,
                    15,
                ),
                # 3. cue_index executes last (sees both `coffee` and `people/collette`!)
                CompletionResult(
                    json.dumps(
                        {
                            "operation": "upsert_cue_entry",
                            "payload": {
                                "block_id": "coffee",
                                "summary": "Coffee notes and roasters",
                                "cues": ["espresso", "dark roast"],
                            },
                            "rationale": "Wire espresso cues to the new coffee block.",
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    40,
                    15,
                ),
            ]
        )
        res = run_self_reflection(
            trigger="user_prompt",
            explicit_user_tier="premium",
            client=scripted,
            now_fn=lambda: dt.datetime(2026, 11, 22, 18, 0, 0, tzinfo=dt.timezone.utc),
        )
        assert res.ran is True
        # Confirm cue_index prompt saw both newly created/drafted block IDs!
        assert "coffee" in scripted.complete_calls[-1]["messages"][0]["content"]
        assert "people/collette" in scripted.complete_calls[-1]["messages"][0]["content"]

        # Second-hand person card exists immediately and is auditable if Collette gets an account later.
        col_card = read_person_card("collette", library_dir=library_dir)
        assert col_card is not None
        assert any("espresso bar" in c["text"] for c in col_card["claims"])

        # Custom library block `coffee.json` is written directly via Optimistic Tier-2 Autonomy,
        # while `cue_index.md` stays strictly pre-approved in Sofia's Pending Drafts queue!
        coffee_blk = load_library_block("coffee", library_dir=library_dir)
        assert coffee_blk is not None
        pending = list_drafts(drafts_dir=drafts_dir, status="pending")
        by_target = {d["target_path"]: d for d in pending}
        assert "data/shelf/cue_index.md" in by_target

        # Preview diff and promote cue_index draft; cue_index.md gets an out-of-band .md backup!
        cue_draft_id = by_target["data/shelf/cue_index.md"]["draft_id"]
        diff_cue = preview_draft_diff(cue_draft_id, drafts_dir=drafts_dir, shelf_dir=shelf_dir)
        assert diff_cue["has_changes"] is True
        assert any("espresso" in ln["text"] for ln in diff_cue["diff_lines"] if ln["kind"] == "add")

        original_cue_md = (shelf_dir / "cue_index.md").read_text(encoding="utf-8")
        promote_draft(cue_draft_id, drafts_dir=drafts_dir, shelf_dir=shelf_dir, backups_dir=backups_dir)

        cue_backups = list((backups_dir / "shelf" / "cue_index").glob(f"*_{cue_draft_id}.md"))
        assert len(cue_backups) == 1
        assert cue_backups[0].read_text(encoding="utf-8") == original_cue_md

        # Deterministic cue pre-loader now automatically matches "espresso" -> coffee block!
        matched = match_cue_blocks("Want to grab an espresso?", shelf_dir=shelf_dir, library_dir=library_dir)
        assert [m.id for m in matched] == ["coffee"]
        assert matched[0].loaded is True

        # If Sofia later creates an authenticated account for Collette, Collette sees her own card immediately!
        from django.contrib.auth import get_user_model

        User = get_user_model()
        User.objects.create_user(username="collette", password="collette-password")
        col_client = Client()
        assert col_client.login(username="collette", password="collette-password") is True
        card_resp = col_client.get("/drawers/my-card/")
        assert card_resp.status_code == 200
        assert "espresso bar" in card_resp.content.decode("utf-8")

    def test_pulse_persists_fixed_schedule_tracks_3_colors_and_live_menu_status(
        self, isolated_v4_web: dict[str, Any]
    ) -> None:
        from companion.engine.pulse import get_pulse_status, pulse_attention_color, run_pulse_tick
        from companion.guards.db import set_meta

        assert pulse_attention_color(0) == "red"
        assert pulse_attention_color(1) == "green"
        assert pulse_attention_color(5) == "green"
        assert pulse_attention_color(6) == "blue"
        assert pulse_attention_color(9) == "blue"

        # Seed a turn and set an overdue persisted `next_run_ts` on disk (simulating server restart after deadline).
        t_start = dt.datetime(2026, 11, 22, 15, 0, 0, tzinfo=dt.timezone.utc)
        con = open_turns_db()
        try:
            sess = create_session(con, title="Pulse Test", owner_username="sofia")
            create_turn(con, session_id=sess["session_id"], role="user", content="Ping", started_at=10.0, finished_at=10.0)
            set_meta(con, "pulse:self_reflection:next_run_ts", str(t_start.timestamp() - 600.0))
        finally:
            con.close()

        # 1. Server starts up after scheduled time -> immediately runs overdue pulse; Azoth declines (0 actions -> RED).
        c_red = ScriptedV4Client(
            complete_results=[CompletionResult('{"actions": [], "notes": {}}', (), "cheap", "m", "e", 20, 4)]
        )
        res_red = run_pulse_tick(
            client=c_red,
            now_fn=lambda: t_start,
        )
        assert any(r.module == "self_reflection" and r.status == "executed" for r in res_red)
        status_red = [row for row in get_pulse_status() if row["module"] == "self_reflection"][0]
        assert status_red["last_action_count"] == 0
        assert status_red["last_color"] == "red"
        assert status_red["next_run_ts"] > t_start.timestamp()

        # Verify /api/menu-status/ reflects red pulse state AND live pending draft counts immediately!
        sofia = Client()
        assert sofia.login(username="sofia", password="sofia-password") is True
        api1 = sofia.get("/api/menu-status/")
        assert api1.status_code == 200
        d1 = api1.json()
        assert d1["pending_draft_count"] == 0
        assert d1["pulse"]["last_color"] == "red"
        assert d1["pulse"]["last_action_count"] == 0
        assert d1["pulse"]["next_run_ts"] == status_red["next_run_ts"]

        # Adding a draft (e.g. for human.json) updates /api/menu-status/ immediately without reload.
        propose_memory_update(
            target="data/library/human.json",
            operation="upsert_claim",
            payload={"claim": {"id": "human-99", "text": "Likes espresso.", "evidence": "TOLD"}},
            rationale="Update human profile.",
        )
        api2 = sofia.get("/api/menu-status/")
        d2 = api2.json()
        assert d2["pending_draft_count"] == 1
        assert d2["drafts_sig"] != d1["drafts_sig"]

        # 2. Simulate a 6-action pulse -> BLUE!
        t_later = dt.datetime.fromtimestamp(status_red["next_run_ts"] + 30.0, tz=dt.timezone.utc)
        con = open_turns_db()
        try:
            create_turn(con, session_id=sess["session_id"], role="user", content="Big session!", started_at=t_later.timestamp() - 10, finished_at=t_later.timestamp() - 10)
        finally:
            con.close()

        six_actions = ["objection", "suggestion", "mistakes", "interests", "positions", "threads"]
        c_blue = ScriptedV4Client(
            complete_results=[
                CompletionResult(json.dumps({"actions": six_actions, "notes": {}}), (), "cheap", "m", "e", 20, 10),
                CompletionResult('{"target": "x", "objection": "y", "proposed_change": "z"}', (), "cheap", "m", "e", 10, 5),
                CompletionResult('{"title": "t", "suggestion": "s", "rationale": "r"}', (), "cheap", "m", "e", 10, 5),
                CompletionResult('{"operation": "upsert_claim", "payload": {"claim": {"id": "m-9", "text": "x", "evidence": "MEASURED"}}, "rationale": "r"}', (), "cheap", "m", "e", 10, 5),
                CompletionResult('{"operation": "upsert_claim", "payload": {"claim": {"id": "i-9", "text": "x", "evidence": "MEASURED"}}, "rationale": "r"}', (), "cheap", "m", "e", 10, 5),
                CompletionResult('{"operation": "upsert_claim", "payload": {"claim": {"id": "p-9", "text": "x", "evidence": "MEASURED", "date": "2026-11-22", "topic": "craft"}}, "rationale": "r"}', (), "cheap", "m", "e", 10, 5),
                CompletionResult('{"operation": "upsert_claim", "payload": {"claim": {"id": "t-9", "text": "x", "evidence": "TOLD"}}, "rationale": "r"}', (), "cheap", "m", "e", 10, 5),
            ]
        )
        run_pulse_tick(
            force_module="self_reflection",
            client=c_blue,
            now_fn=lambda: t_later,
        )
        d3 = sofia.get("/api/menu-status/").json()
        assert d3["pulse"]["last_action_count"] == 6
        assert d3["pulse"]["last_color"] == "blue"
        assert d3["pending_draft_count"] == 1  # human.json stays pre-approved
        assert d3["unreviewed_change_count"] == 4  # 4 autonomous Tier-2 mind updates
        assert d3["open_objection_count"] == 1
        assert d3["open_suggestion_count"] == 1

        # Guest calling /api/menu-status/ receives zero primary counts or pulse info!
        guest = Client()
        assert guest.login(username="lucas", password="lucas-password") is True
        g_data = guest.get("/api/menu-status/").json()
        assert g_data["is_primary"] is False
        assert "pending_draft_count" not in g_data
        assert "pulse" not in g_data


class TestLoggingAndReflectionJsonRepair:
    def test_extract_json_handles_shadow_braces_fences_and_trailing_commas(self) -> None:
        from companion.engine.reflection import _extract_json_object

        with_shadow_braces = (
            '<shadow>Checking {mistakes} block before drafting.</shadow>\n'
            '{"operation": "upsert_claim", "payload": {"claim": {"id": "m-1", "text": "x", "evidence": "MEASURED",}}, "rationale": "r"}'
        )
        parsed = _extract_json_object(with_shadow_braces)
        assert parsed is not None
        assert parsed["operation"] == "upsert_claim"
        assert parsed["payload"]["claim"]["id"] == "m-1"

    def test_reflection_retries_invalid_json_and_logs_diagnostics_for_read_logs(
        self, isolated_v4_web: dict[str, Any]
    ) -> None:
        from companion.logging_store import log_companion_event, read_logs, redact_secrets

        data_dir = isolated_v4_web["data_dir"]
        logs_dir = data_dir / "logs"

        # 1. Secret redaction scrubs API keys & bearer tokens cleanly.
        scrubbed = redact_secrets(
            "Authorization: Bearer supersecret_token_123456 x-goog-api-key: AIzaSyD1234567890abcdefghijk sk-proj-abcdef1234567890"
        )
        assert "supersecret_token" not in scrubbed
        assert "AIzaSyD" not in scrubbed
        assert "sk-proj-" not in scrubbed

        # 2. Seed a turn and test both JSON repair success AND final skipped_invalid_json logging.
        con = open_turns_db()
        try:
            sess = create_session(con, title="Mistake Reflection", owner_username="sofia")
            create_turn(con, session_id=sess["session_id"], role="user", content="You guessed Lucas's age wrong.", started_at=10.0, finished_at=10.0)
        finally:
            con.close()

        # First attempt returns broken prose, repair attempt returns valid JSON -> succeeds!
        c_repair = ScriptedV4Client(
            complete_results=[
                CompletionResult('{"actions": ["mistakes"], "notes": {"mistakes": "Record Lucas guess."}}', (), "cheap", "m", "e", 20, 5),
                CompletionResult("Sure, here is what I wanted to record: not json at all", (), "cheap", "m", "e", 20, 5),
                CompletionResult(
                    '{"operation": "upsert_claim", "payload": {"claim": {"id": "m-lucas", "text": "Guessed Lucas was a kid instead of loading human.json.", "evidence": "MEASURED"}}, "rationale": "Record lesson."}',
                    (),
                    "cheap",
                    "m",
                    "e",
                    25,
                    12,
                ),
            ]
        )
        res_ok = run_self_reflection(
            trigger="user_prompt",
            explicit_user_tier="premium",
            client=c_repair,
            logs_dir=logs_dir,
            now_fn=lambda: dt.datetime(2026, 11, 22, 19, 0, 0, tzinfo=dt.timezone.utc),
        )
        assert res_ok.ran is True
        assert res_ok.action_outcomes[0]["status"] == "updated"

        # Now test when BOTH first attempt and repair fail -> logs error event with raw preview, readable by `read_logs`.
        con = open_turns_db()
        try:
            create_turn(con, session_id=sess["session_id"], role="user", content="Second mistake test", started_at=20.0, finished_at=20.0)
        finally:
            con.close()

        c_fail = ScriptedV4Client(
            complete_results=[
                CompletionResult('{"actions": ["mistakes"], "notes": {}}', (), "cheap", "m", "e", 20, 5),
                CompletionResult("broken { json 1", (), "cheap", "m", "e", 10, 4),
                CompletionResult("still broken { json 2", (), "cheap", "m", "e", 10, 4),
            ]
        )
        res_fail = run_self_reflection(
            trigger="user_prompt",
            explicit_user_tier="premium",
            client=c_fail,
            logs_dir=logs_dir,
            now_fn=lambda: dt.datetime(2026, 11, 22, 20, 0, 0, tzinfo=dt.timezone.utc),
        )
        assert res_fail.action_outcomes[0]["status"] == "skipped_invalid_json"
        assert "still broken" in res_fail.action_outcomes[0]["error"]

        # Seed a server.log line with a leaked secret and verify `read_logs(source="all")` redacts it & returns both streams.
        (logs_dir / "server.log").write_text(
            "2026-11-22T20:00:00Z [ERROR] django.request: HTTP 500 with key sk-secret1234567890abcdef\n",
            encoding="utf-8",
        )
        log_companion_event(
            category="diary",
            message="Checked diary",
            detail={"body_b64": "SHOULD_BE_STRIPPED", "turns": 2},
            logs_dir=logs_dir,
        )

        both = read_logs(source="all", logs_dir=logs_dir)
        assert both["ok"] is True
        assert both["companion_count"] >= 2
        assert any("skipped_invalid_json" in ev["message"] for ev in both["companion_events"])
        assert all("body_b64" not in json.dumps(ev) for ev in both["companion_events"])
        assert both["server_count"] == 1
        assert "sk-secret" not in both["server_lines"][0]
        assert "[REDACTED_API_KEY]" in both["server_lines"][0]

        # Guest turns NEVER receive `read_logs` tool!
        con = open_turns_db()
        try:
            g_sess = create_session(con, title="Guest Logs", owner_username="lucas")
            create_turn(con, session_id=g_sess["session_id"], role="user", content="Read logs", started_at=10.0, finished_at=10.0)
            g_pending = create_turn(con, session_id=g_sess["session_id"], role="assistant", status="pending", started_at=11.0)
        finally:
            con.close()

        clf = CompletionResult("neutral", (), "cheap", "m", "e", 10, 1)
        guest_llm = ScriptedV4Client(
            stream_rounds=[[StreamChunk("text", "<shadow>Guest.</shadow>No logs."), StreamChunk("done", model="m", endpoint="e", prompt_tokens=10, completion_tokens=2)]],
            complete_results=[clf],
        )
        list(
            run_turn(
                session_id=g_sess["session_id"],
                turn_id=g_pending["turn_id"],
                tier_id="cheap",
                speaker=SpeakerIdentity("lucas", "Lucas", is_primary=False),
                client=guest_llm,
                logs_dir=logs_dir,
            )
        )
        assert "read_logs" not in {t["name"] for t in guest_llm.stream_calls[0]["tools"]}

    def test_reflection_load_blocks_prefetch_and_readonly_tool_loop_with_diary_source_turns(
        self, isolated_v4_web: dict[str, Any]
    ) -> None:
        from companion.llm.client import ToolCall
        from companion.memory.diary import read_diary_entries_for_date

        data_dir = isolated_v4_web["data_dir"]
        diary_dir = data_dir / "diary"

        # 1. Seed a day-1 conversation and write a day-1 diary entry so it records source `turn_ids`.
        con = open_turns_db()
        try:
            sess = create_session(con, title="Day 1 Clockwork", owner_username="sofia")
            t1_u = create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                content="ORIGIN_TURN_TEXT_771: We argued about whether mechanical watches need complications.",
                started_at=100.0,
                finished_at=100.0,
            )
            t1_a = create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                content="A three-hand movement is cleaner to service.",
                started_at=101.0,
                finished_at=101.0,
            )
        finally:
            con.close()

        c_day1 = ScriptedV4Client(
            complete_results=[
                CompletionResult(
                    "DECISION: WRITE\nDay 1 reflection on mechanical watch movements.",
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    30,
                    10,
                )
            ]
        )
        d_day1 = consider_diary_entry(
            trigger="user_prompt",
            explicit_user_tier="premium",
            entry_date=dt.date(2026, 11, 21),
            client=c_day1,
            diary_dir=diary_dir,
            now_fn=lambda: dt.datetime(2026, 11, 21, 22, 0, 0, tzinfo=dt.timezone.utc),
        )
        assert d_day1.wrote is True

        # 2. Seed a day-2 turn, then run self_reflection:
        # - Phase 1 requests `"load_blocks": ["human"]` (free 0-call prefetch) AND chooses `["diary", "positions"]`.
        # - During Phase 2 `diary`, Azoth calls `read_diary(date="2026-11-21", include_source_turns=True)` to
        #   cross-reference yesterday's diary entry AND its exact original source messages (`ORIGIN_TURN_TEXT_771`)!
        # - During Phase 2 `positions`, Azoth sees the pre-loaded `human` block AND calls `load_block("interests")`
        #   via the read-only tool loop before returning his position draft JSON!
        con = open_turns_db()
        try:
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                content="Day 2 follow-up on yesterday's watch argument.",
                started_at=200.0,
                finished_at=200.0,
            )
        finally:
            con.close()

        c_day2 = ScriptedV4Client(
            complete_results=[
                # Phase 1 triage: requests free `load_blocks: ["human"]` + actions `["diary", "positions"]`
                CompletionResult(
                    json.dumps(
                        {
                            "actions": ["diary", "positions"],
                            "load_blocks": ["human"],
                            "notes": {
                                "diary": "Cross-reference 2026-11-21 diary and source messages.",
                                "positions": "Record settled stance on movement simplicity.",
                            },
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    40,
                    12,
                ),
                # Phase 2 `diary` round 1: calls `read_diary(date="2026-11-21", include_source_turns=True)`
                CompletionResult(
                    "",
                    (
                        ToolCall(
                            "call_rd_1",
                            "read_diary",
                            {"date": "2026-11-21", "include_source_turns": True},
                        ),
                    ),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    40,
                    8,
                ),
                # Phase 2 `diary` round 2: after inspecting the diary + source turns, writes Day 2 entry
                CompletionResult(
                    "DECISION: WRITE\nDay 2 diary cross-referencing Day 1 entry and original messages.",
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    60,
                    15,
                ),
                # Phase 2 `positions` round 1: calls `load_block("interests")`
                CompletionResult(
                    "",
                    (ToolCall("call_lb_1", "load_block", {"block_id": "interests"}),),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    45,
                    6,
                ),
                # Phase 2 `positions` round 2: returns draft JSON
                CompletionResult(
                    json.dumps(
                        {
                            "operation": "upsert_claim",
                            "payload": {
                                "claim": {
                                    "id": "pos-watch-1",
                                    "text": "Simple three-hand movements outlast over-complicated ones.",
                                    "evidence": "MEASURED",
                                    "date": "2026-11-22",
                                    "topic": "horology",
                                }
                            },
                            "rationale": "Settled after two days of argument.",
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    70,
                    18,
                ),
            ]
        )

        res = run_self_reflection(
            trigger="user_prompt",
            explicit_user_tier="premium",
            entry_date=dt.date(2026, 11, 22),
            client=c_day2,
            diary_dir=diary_dir,
            now_fn=lambda: dt.datetime(2026, 11, 22, 22, 0, 0, tzinfo=dt.timezone.utc),
        )
        assert res.ran is True
        assert res.diary_wrote is True
        assert {o["action"]: o["status"] for o in res.action_outcomes} == {
            "diary": "wrote",
            "positions": "updated",
        }

        # Confirm diary round 2 received the tool output containing BOTH the Day 1 diary prose
        # AND the exact original source turn text (`ORIGIN_TURN_TEXT_771`)!
        diary_round2_msgs = c_day2.complete_calls[2]["messages"]
        tool_msgs = [m for m in diary_round2_msgs if m.get("role") == "tool"]
        assert len(tool_msgs) == 1
        assert "Day 1 reflection on mechanical watch movements." in tool_msgs[0]["content"]
        assert "ORIGIN_TURN_TEXT_771" in tool_msgs[0]["content"]
        assert t1_u["turn_id"] in tool_msgs[0]["content"]
        assert t1_a["turn_id"] in tool_msgs[0]["content"]

        # Confirm `human` block was pre-loaded for free into BOTH diary and positions prompts!
        assert "PRE-LOADED LIBRARY BLOCKS (REQUESTED IN TRIAGE)" in c_day2.complete_calls[1]["messages"][0]["content"]
        assert "LIBRARY BLOCK: human" in c_day2.complete_calls[1]["messages"][0]["content"]
        assert "LIBRARY BLOCK: human" in c_day2.complete_calls[3]["messages"][0]["content"]

        # Confirm positions round 2 also received the `load_block("interests")` tool output!
        pos_round2_msgs = c_day2.complete_calls[4]["messages"]
        pos_tool_msgs = [m for m in pos_round2_msgs if m.get("role") == "tool"]
        assert len(pos_tool_msgs) == 1
        assert '"block_id": "interests"' in pos_tool_msgs[0]["content"]

        entries_22 = read_diary_entries_for_date("2026-11-22", diary_dir=diary_dir)
        assert len(entries_22) == 1
        assert "cross-referencing Day 1" in entries_22[0]["text"]


class TestV5DreamcycleIdleThoughtsCarryoverAndSkipReason:
    def test_carryover_pad_3_item_cap_mandatory_eviction_receipt_with_echoed_text_and_primary_turn_injection(
        self, isolated_v4_web: dict[str, Any]
    ) -> None:
        from companion.memory.carryover import (
            add_carryover_thought,
            drop_carryover_thought,
            load_carryover_items,
            touch_carryover_thought,
        )
        from companion.memory.router import search_archive

        data_dir = isolated_v4_web["data_dir"]
        c_path = data_dir / "carryover.json"
        arch_dir = data_dir / "archive"

        r1 = add_carryover_thought(
            "Half-formed thought 1: escapement oil viscosity in cold weather.",
            thought_id="pad_1",
            carryover_path=c_path,
            archive_dir=arch_dir,
        )
        r2 = add_carryover_thought(
            "Half-formed thought 2: why UFSC thesis benchmarks favor server-rendered HTML.",
            thought_id="pad_2",
            carryover_path=c_path,
            archive_dir=arch_dir,
        )
        r3 = add_carryover_thought(
            "Half-formed thought 3: whether old WoW RP logs count as oral history.",
            thought_id="pad_3",
            carryover_path=c_path,
            archive_dir=arch_dir,
        )
        assert r1["active_count"] == 1
        assert r2["active_count"] == 2
        assert r3["active_count"] == 3

        # Adding a 4th item without evict_id + evict_reason is hard-refused!
        with pytest.raises(ValueError, match="at capacity"):
            add_carryover_thought(
                "Fourth thought without eviction.",
                carryover_path=c_path,
                archive_dir=arch_dir,
            )
        with pytest.raises(ValueError, match="evict_reason"):
            add_carryover_thought(
                "Fourth thought with empty reason.",
                evict_id="pad_1",
                evict_reason="   ",
                carryover_path=c_path,
                archive_dir=arch_dir,
            )

        # Adding a 4th item WITH evict_id + evict_reason succeeds and echoes exact `evicted_text`!
        r4 = add_carryover_thought(
            "Half-formed thought 4: brass patina vs lacquer sealing.",
            thought_id="pad_4",
            evict_id="pad_1",
            evict_reason="Finished thinking about cold-weather oil viscosity.",
            carryover_path=c_path,
            archive_dir=arch_dir,
        )
        assert r4["active_count"] == 3
        assert r4["evicted"]["evicted_id"] == "pad_1"
        assert (
            r4["evicted"]["evicted_text"]
            == "Half-formed thought 1: escapement oil viscosity in cold weather."
        )
        assert (
            r4["evicted"]["evict_reason"]
            == "Finished thinking about cold-weather oil viscosity."
        )

        # Evicted carryover thought is searchable mid-conversation via `search_archive`!
        arch_hits = search_archive("oil viscosity", archive_dir=arch_dir)
        assert arch_hits["total"] >= 1
        assert any("oil viscosity" in m["excerpt"].lower() for m in arch_hits["matches"])

        # Touching an item in-place also archives its prior text with echoed `evicted_text`.
        rt = touch_carryover_thought(
            "pad_2",
            "Refined thought 2: HTMX latency vs React hydration overhead.",
            reason="Sharpened the benchmark question.",
            carryover_path=c_path,
            archive_dir=arch_dir,
        )
        assert (
            rt["evicted"]["evicted_text"]
            == "Half-formed thought 2: why UFSC thesis benchmarks favor server-rendered HTML."
        )

        # Primary turn unconditionally receives the Live Carryover Pad; guest turn NEVER receives it!
        con = open_turns_db()
        try:
            p_sess = create_session(con, title="Primary Pad", owner_username="sofia")
            create_turn(con, session_id=p_sess["session_id"], role="user", content="Good evening.", started_at=10.0, finished_at=10.0)
            p_pending = create_turn(con, session_id=p_sess["session_id"], role="assistant", status="pending", started_at=11.0)

            g_sess = create_session(con, title="Guest Pad", owner_username="lucas")
            create_turn(con, session_id=g_sess["session_id"], role="user", content="Good evening.", started_at=10.0, finished_at=10.0)
            g_pending = create_turn(con, session_id=g_sess["session_id"], role="assistant", status="pending", started_at=11.0)
        finally:
            con.close()

        clf = CompletionResult("neutral", (), "cheap", "m", "e", 10, 1)
        p_llm = ScriptedV4Client(
            stream_rounds=[[StreamChunk("text", "<shadow>Ok.</shadow>Evening."), StreamChunk("done", model="m", endpoint="e", prompt_tokens=10, completion_tokens=2)]],
            complete_results=[clf],
        )
        list(
            run_turn(
                session_id=p_sess["session_id"],
                turn_id=p_pending["turn_id"],
                tier_id="cheap",
                speaker=SpeakerIdentity("sofia", "Sofia", is_primary=True),
                client=p_llm,
            )
        )
        p_ctx = p_llm.stream_calls[0]["messages"][-1]["content"]
        assert "=== LIVE CARRYOVER PAD (TIER 1, CAP: 3/3) ===" in p_ctx
        assert "brass patina vs lacquer sealing" in p_ctx
        assert "carryover_pad: 3/3" in p_ctx

        g_llm = ScriptedV4Client(
            stream_rounds=[[StreamChunk("text", "<shadow>Ok.</shadow>Hello."), StreamChunk("done", model="m", endpoint="e", prompt_tokens=10, completion_tokens=2)]],
            complete_results=[clf],
        )
        list(
            run_turn(
                session_id=g_sess["session_id"],
                turn_id=g_pending["turn_id"],
                tier_id="cheap",
                speaker=SpeakerIdentity("lucas", "Lucas", is_primary=False),
                client=g_llm,
            )
        )
        g_sys = g_llm.stream_calls[0]["system_prompt"]
        g_ctx = g_llm.stream_calls[0]["messages"][-1]["content"]
        assert "LIVE CARRYOVER PAD" not in g_sys and "LIVE CARRYOVER PAD" not in g_ctx
        assert "brass patina vs lacquer sealing" not in g_sys and "brass patina vs lacquer sealing" not in g_ctx

        # Dropping a thought also echoes exact `evicted_text`.
        rd = drop_carryover_thought(
            "pad_3",
            evict_reason="No longer relevant.",
            carryover_path=c_path,
            archive_dir=arch_dir,
        )
        assert (
            rd["evicted"]["evicted_text"]
            == "Half-formed thought 3: whether old WoW RP logs count as oral history."
        )
        assert len(load_carryover_items(c_path)) == 2

    def test_dreamcycle_zero_transcript_empty_ops_hard_error_and_silence_call_count(
        self, isolated_v4_web: dict[str, Any]
    ) -> None:
        from companion.engine.dreamcycle import run_dreamcycle
        from companion.memory.stats import load_decision_events

        # Seed a chat turn with a unique secret marker to prove dreamcycle NEVER includes chat transcript!
        con = open_turns_db()
        try:
            sess = create_session(con, title="Transcript Secret", owner_username="sofia")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                content="TRANSCRIPT_MARKER_NEVER_IN_DREAMCYCLE_9912",
                started_at=100.0,
                finished_at=100.0,
            )
        finally:
            con.close()

        # 1. Hard Invariant #1: decision="consolidate" with empty operations=[] is a HARD ERROR!
        c_empty_ops = ScriptedV4Client(
            complete_results=[
                CompletionResult(
                    '{"decision": "consolidate", "operations": []}',
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    30,
                    6,
                )
            ]
        )
        with pytest.raises(ValueError, match="empty operations\\[\\] list is a hard error"):
            run_dreamcycle(trigger="pulse", client=c_empty_ops)

        # Confirm prompt contained ZERO chat transcript!
        sent_user_msg = c_empty_ops.complete_calls[0]["messages"][0]["content"]
        sent_sys_msg = c_empty_ops.complete_calls[0]["system_prompt"]
        assert "TRANSCRIPT_MARKER_NEVER_IN_DREAMCYCLE_9912" not in sent_user_msg
        assert "TRANSCRIPT_MARKER_NEVER_IN_DREAMCYCLE_9912" not in sent_sys_msg

        # 2. Valid consolidation drafts an operation and advances dreamcycle_last_sig.
        c_consolidate = ScriptedV4Client(
            complete_results=[
                CompletionResult(
                    json.dumps(
                        {
                            "decision": "consolidate",
                            "operations": [
                                {
                                    "target": "data/shelf/cue_index.md",
                                    "operation": "upsert_cue_entry",
                                    "payload": {
                                        "block_id": "interests",
                                        "cues": ["horology", "escapements"],
                                    },
                                    "rationale": "Cross-link horology cues to interests.",
                                }
                            ],
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    40,
                    15,
                )
            ]
        )
        res_ok = run_dreamcycle(trigger="pulse", client=c_consolidate)
        assert res_ok.ran is True
        assert res_ok.reason == "consolidated"
        assert res_ok.llm_calls == 1
        assert len(res_ok.operations_drafted) == 1

        # 3. Immediate second dreamcycle when shelf hasn't changed exits in Python at 0 LLM calls!
        c_zero = ScriptedV4Client(complete_results=[])
        res_zero = run_dreamcycle(trigger="pulse", client=c_zero)
        assert res_zero.ran is False
        assert res_zero.reason == "nothing_aged"
        assert res_zero.llm_calls == 0
        assert c_zero.complete_calls == []

        # Verify decision_log.jsonl recorded the 0-call silence with llm_calls=0!
        events = load_decision_events()
        zero_ev = [e for e in events if e["kind"] in ("tune", "dreamcycle") and e["reason"] == "skipped_empty"]
        assert len(zero_ev) == 1
        assert zero_ev[0]["llm_calls"] == 0
        assert "preflight:" in zero_ev[0]["skip_reason"]

    def test_idle_thoughts_zero_transcript_three_destinations_and_skip_reason_ui(
        self, isolated_v4_web: dict[str, Any]
    ) -> None:
        from companion.engine.idle_thoughts import run_idle_thoughts
        from companion.memory.carryover import load_carryover_items
        from companion.memory.promotion import promote_draft
        from companion.memory.stats import summarize_decision_stats

        data_dir = isolated_v4_web["data_dir"]

        # Seed a chat turn with a unique marker to prove idle_thoughts NEVER reads chat transcripts.
        con = open_turns_db()
        try:
            sess = create_session(con, title="Idle Isolation", owner_username="sofia")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                content="TRANSCRIPT_MARKER_NEVER_IN_IDLE_THOUGHTS_4481",
                started_at=100.0,
                finished_at=100.0,
            )
        finally:
            con.close()

        # 1. With 0 active threads and 0 carryover items: v6 cold-start allows ONE quiet seed pass
        # (still strictly zero chat transcript!), and once silent, exits at 0 LLM calls!
        c_cold = ScriptedV4Client(
            complete_results=[
                CompletionResult(
                    json.dumps({"decision": "silence", "skip_reason": "Nothing open yet."}),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    20,
                    6,
                )
            ]
        )
        r_cold = run_idle_thoughts(trigger="pulse", client=c_cold)
        assert r_cold.ran is True
        assert r_cold.destination == "silence"
        assert "TRANSCRIPT_MARKER_NEVER_IN_IDLE_THOUGHTS_4481" not in c_cold.complete_calls[0]["messages"][0]["content"]

        c_empty = ScriptedV4Client(complete_results=[])
        r_empty = run_idle_thoughts(trigger="pulse", client=c_empty)
        assert r_empty.ran is False
        assert r_empty.reason == "nothing_open"
        assert r_empty.llm_calls == 0
        assert c_empty.complete_calls == []

        # Seed 1 open thread in threads.json so idle_thoughts has open direction material.
        d_thr = propose_memory_update(
            target="data/library/threads.json",
            operation="upsert_claim",
            payload={
                "claim": {
                    "id": "thr-01",
                    "text": "Unfinished question on whether digital preservation needs physical media backups.",
                    "evidence": "TOLD",
                    "status": "active",
                    "date": "2026-11-22",
                }
            },
            rationale="Seed open thread.",
        )
        promote_draft(d_thr["draft_id"])

        # 2. Destination 1: Half-formed -> writes directly to Carryover Pad (with zero chat transcript!).
        c_pad = ScriptedV4Client(
            complete_results=[
                CompletionResult(
                    json.dumps(
                        {
                            "decision": "carryover",
                            "operation": "add",
                            "thought_id": "idle_pad_1",
                            "text": "M-DISC longevity vs LTO tape accessibility for home archives.",
                            "evidence": "checked threads.json (thr-01); still open, waking turns unchecked",
                            "source_thread_id": "thr-01",
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    35,
                    12,
                )
            ]
        )
        r_pad = run_idle_thoughts(trigger="pulse", client=c_pad)
        assert r_pad.ran is True
        assert r_pad.destination == "carryover"
        assert r_pad.llm_calls == 1
        assert "TRANSCRIPT_MARKER_NEVER_IN_IDLE_THOUGHTS_4481" not in c_pad.complete_calls[0]["messages"][0]["content"]
        assert "TRANSCRIPT_MARKER_NEVER_IN_IDLE_THOUGHTS_4481" not in c_pad.complete_calls[0]["system_prompt"]
        assert len(load_carryover_items()) == 1

        # 3. Destination 2: Direction-shaped -> drafts thread update AND evicts graduated carryover item with echoed text!
        c_thr = ScriptedV4Client(
            complete_results=[
                CompletionResult(
                    json.dumps(
                        {
                            "decision": "thread",
                            "operation": "upsert_claim",
                            "payload": {
                                "claim": {
                                    "id": "thr-02",
                                    "text": "Compare optical M-DISC backups against cold SSD parity sets.",
                                    "evidence": "MEASURED",
                                }
                            },
                            "rationale": "Graduated from carryover pad into a concrete thread.",
                            "evict_carryover_id": "idle_pad_1",
                            "evict_reason": "Graduated into threads.json thr-02.",
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    40,
                    14,
                )
            ]
        )
        r_thr = run_idle_thoughts(trigger="pulse", client=c_thr)
        assert r_thr.ran is True
        assert r_thr.destination == "thread"
        assert (
            r_thr.detail["evicted"]["evicted_text"]
            == "M-DISC longevity vs LTO tape accessibility for home archives."
        )
        assert len(load_carryover_items()) == 0

        # 4. Destination 3: SILENCE: <skip_reason> -> logs skip_reason and llm_calls=1!
        c_sil = ScriptedV4Client(
            complete_results=[
                CompletionResult(
                    json.dumps(
                        {
                            "decision": "silence",
                            "skip_reason": "thr-01 is waiting on Sofia's experience with optical media; no further idle note needed.",
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    30,
                    10,
                )
            ]
        )
        r_sil = run_idle_thoughts(trigger="pulse", client=c_sil)
        assert r_sil.ran is True
        assert r_sil.destination == "silence"
        assert r_sil.llm_calls == 1
        assert "waiting on Sofia's experience" in r_sil.skip_reason

        # 5. Also verify `self_reflection` decline records `skip_reason` and `/drawers/reflection/` renders it with call counts!
        c_refl_skip = ScriptedV4Client(
            complete_results=[
                CompletionResult(
                    json.dumps(
                        {
                            "actions": [],
                            "skip_reason": "Only one brief greeting turn; not enough substance to warrant a diary or library update yet.",
                        }
                    ),
                    (),
                    "cheap",
                    "deepseek-chat",
                    "ep",
                    25,
                    8,
                )
            ]
        )
        r_refl_skip = run_self_reflection(trigger="pulse", client=c_refl_skip)
        assert r_refl_skip.ran is True
        assert r_refl_skip.reason == "declined_all"
        assert "not enough substance" in r_refl_skip.skip_reason

        stats = summarize_decision_stats()
        assert stats["zero_call_silences"] >= 1
        assert any("waiting on Sofia's experience" in d["skip_reason"] and d["llm_calls"] == 1 for d in stats["recent_declines"])
        assert any("not enough substance" in d["skip_reason"] and d["llm_calls"] == 1 for d in stats["recent_declines"])
        assert any(d["llm_calls"] == 0 for d in stats["recent_declines"])

        sofia = Client()
        assert sofia.login(username="sofia", password="sofia-password") is True
        drawer_html = sofia.get("/drawers/reflection/").content.decode("utf-8")
        assert "By Pass Kind" in drawer_html
        assert "Recent &quot;Not Yet&quot; &amp; Silence Log" in drawer_html or 'Recent "Not Yet"' in drawer_html
        assert "waiting on Sofia&#x27;s experience" in drawer_html or "waiting on Sofia's experience" in drawer_html
        assert "0 calls" in drawer_html
        assert "1 call" in drawer_html

    def test_tier2_active_caps_and_echoed_evicted_text_on_archive_claim(
        self, isolated_v4_web: dict[str, Any]
    ) -> None:
        from companion.memory.people import MAX_ACTIVE_PERSON_CLAIMS, update_person_notes
        from companion.memory.promotion import MAX_ACTIVE_INTERESTS, promote_draft

        # 1. Promote an archive_claim on interests.json and verify `evicted_text` is echoed in receipt & archive file!
        d_add = propose_memory_update(
            target="data/library/interests.json",
            operation="upsert_claim",
            payload={
                "claim": {
                    "id": "int-evict-me",
                    "text": "Temporary curiosity about astrolabe rete engravings.",
                    "evidence": "READ",
                }
            },
            rationale="Add temporary interest.",
        )
        promote_draft(d_add["draft_id"])

        d_arch = propose_memory_update(
            target="data/library/interests.json",
            operation="archive_claim",
            payload={"claim_id": "int-evict-me", "reason": "Merged into broader horology interest."},
            rationale="Evict temporary claim.",
        )
        arch_receipt = promote_draft(d_arch["draft_id"])
        assert arch_receipt["evicted_id"] == "int-evict-me"
        assert arch_receipt["evicted_text"] == "Temporary curiosity about astrolabe rete engravings."

        # 2. Verify person card archive_claim also echoes `evicted_text` and enforces MAX_ACTIVE_PERSON_CLAIMS (30).
        for idx in range(MAX_ACTIVE_PERSON_CLAIMS):
            update_person_notes(
                username="collette",
                operation="add_claim",
                payload={
                    "claim": {
                        "id": f"col-{idx:02d}",
                        "text": f"Observation #{idx} about Collette's architecture advice.",
                        "evidence": "TOLD",
                    }
                },
            )
        with pytest.raises(ValueError, match="active claim cap"):
            update_person_notes(
                username="collette",
                operation="add_claim",
                payload={
                    "claim": {
                        "id": "col-overflow",
                        "text": "31st active claim without eviction.",
                        "evidence": "TOLD",
                    }
                },
            )
        p_arch = update_person_notes(
            username="collette",
            operation="archive_claim",
            payload={"claim_id": "col-00", "reason": "Superseded by newer architecture notes."},
        )
        assert p_arch["diff"]["evicted_id"] == "col-00"
        assert (
            p_arch["diff"]["evicted_text"]
            == "Observation #0 about Collette's architecture advice."
        )
        assert MAX_ACTIVE_INTERESTS == 25


def test_step3_reflection_triage_parse_error_preserves_turns_and_does_not_log_declined_all(
    tmp_path: Path,
) -> None:
    from companion.engine.pulse import PulseModuleConfig, _run_self_reflection_pulse_module
    from companion.guards.db import get_meta

    from companion.memory.library import materialize_starter_library

    lib_dir = materialize_starter_library(
        tmp_path / "library",
        src_dir=Path(settings.COMPANION_DATA_DIR) / "library",
    )
    for sub in ("drafts", "archive", "diary", "objections", "suggestions", "stats", "logs", "changes", "backups"):
        (tmp_path / sub).mkdir(exist_ok=True)

    turns_db = tmp_path / "turns.sqlite"
    locks_db = tmp_path / "locks.sqlite"
    t0 = dt.datetime(2026, 11, 24, 3, 0, 0, tzinfo=dt.timezone.utc)

    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Parse glitch session", owner_username="sofia")
        create_turn(con, session_id=sess["session_id"], role="user", content="Hello", started_at=10.0, finished_at=10.0)
        create_turn(con, session_id=sess["session_id"], role="assistant", content="Hi.", started_at=11.0, finished_at=11.0)
    finally:
        con.close()

    broken_client = ScriptedV4Client(
        complete_results=[
            CompletionResult("Not valid JSON at all --- truncated", (), "cheap", "m", "e", 50, 10)
        ]
    )
    res = run_self_reflection(
        trigger="self_tool",
        client=broken_client,
        turns_db_path=turns_db,
        locks_db_path=locks_db,
        library_dir=lib_dir,
        drafts_dir=tmp_path / "drafts",
        archive_dir=tmp_path / "archive",
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
        diary_dir=tmp_path / "diary",
        objections_dir=tmp_path / "objections",
        suggestions_dir=tmp_path / "suggestions",
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
        now_fn=lambda: t0,
    )
    assert res.ran is False
    assert res.reason == "triage_parse_error"
    assert res.turns_reviewed == 0
    assert len(broken_client.complete_calls) == 1  # no hidden retry

    con = open_turns_db(turns_db)
    try:
        assert count_unreflected_turns(con) == 2
        assert get_meta(con, "self_reflection_last_check_ts") is None
    finally:
        con.close()

    decision_lines = [
        json.loads(ln)
        for ln in (tmp_path / "stats" / "decision_log.jsonl").read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    assert decision_lines[-1]["reason"] == "triage_parse_error"

    # Pulse wrapper must not record "chose no actions" on triage_parse_error.
    broken_pulse_client = ScriptedV4Client(
        complete_results=[
            CompletionResult("still not json", (), "cheap", "m", "e", 40, 8)
        ]
    )
    mod_cfg = PulseModuleConfig(
        name="self_reflection",
        enabled=True,
        min_interval="30m",
        max_interval="1h",
        min_seconds=1800,
        max_seconds=3600,
        chip="cheap",
    )
    status, detail, llm_called = _run_self_reflection_pulse_module(
        mod_cfg=mod_cfg,
        client=broken_pulse_client,
        models_cfg=None,
        turns_db_path=turns_db,
        locks_db_path=locks_db,
        shelf_dir=None,
        diary_dir=tmp_path / "diary",
        companion_cfg_path=None,
        now_fn=lambda: t0 + dt.timedelta(hours=2),
        library_dir=lib_dir,
        drafts_dir=tmp_path / "drafts",
        archive_dir=tmp_path / "archive",
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
        objections_dir=tmp_path / "objections",
        suggestions_dir=tmp_path / "suggestions",
    )
    assert status == "error"
    assert llm_called is True
    assert "parse error" in detail.lower()
    con = open_turns_db(turns_db)
    try:
        summary = (get_meta(con, "pulse:self_reflection:last_summary") or "").lower()
        assert "parse error" in summary
        assert "chose no actions" not in summary
        assert get_meta(con, "pulse:self_reflection:last_action_count") == "0"
        assert get_meta(con, "pulse:self_reflection:last_color") == "red"
        assert count_unreflected_turns(con) == 2
    finally:
        con.close()

