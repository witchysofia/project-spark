"""Tests for Phase 06b: behavioral mistake watch (Block 3 / Block 4, zero cache bust),
load_block('mistakes') nudge suppression, retired context_words rejection,
primary-only manage_mistakes tool (guest block + A0-5a taint), and migrate_v8_mistakes.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from companion.auth import SpeakerIdentity
from companion.engine.prompt_layout import escape_prompt_tags
from companion.engine.tool_ergonomics import annotate_tool_result, build_conditional_tool_help_block
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import StreamChunk, ToolCall
from companion.management.commands.migrate_v8_mistakes import (
    KNOWN_LIVE_MISTAKE_CLASSIFICATIONS,
    migrate_mistakes_file,
)
from companion.memory.library import load_library_block, materialize_starter_library
from companion.memory.mistakes import (
    MAX_MISTAKE_INDICATIVES_PER_TURN,
    VALID_BEHAVIORAL_TRIGGERS,
    VALID_MISTAKE_TRIGGER_TYPES,
    detect_post_tool_behavioral_triggers,
    detect_pre_turn_behavioral_triggers,
    make_manage_mistakes_tool_handler,
    match_behavioral_mistakes,
    render_mistake_indicatives_block,
    validate_mistake_trigger_fields,
)
from companion.memory.shelf import materialize_starter_shelf


class ScriptedTurnLLM:
    def __init__(self, streams: list[list[StreamChunk]]) -> None:
        self._streams = list(streams)
        self.calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        tool_choice: str | None = None,
    ):
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "messages": [dict(m) for m in messages],
                "tools": list(tools or []),
                "tool_choice": tool_choice,
            }
        )
        if not self._streams:
            raise AssertionError("ScriptedTurnLLM ran out of scripted streams")
        yield from self._streams.pop(0)


def _setup_workspace(tmp_path: Path, *, seed_behavioral_samples: bool = False) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    lib_dir = materialize_starter_library(data_dir / "library")
    if seed_behavioral_samples:
        mistakes_path = lib_dir / "mistakes.json"
        raw = json.loads(mistakes_path.read_text(encoding="utf-8"))
        raw["claims"].extend(
            [
                {
                    "id": "mistake-companion-age-assertion",
                    "text": "Asserted my own age or days elapsed from memory instead of computing from clock.",
                    "evidence": "MEASURED",
                    "status": "corrected",
                    "date": "2026-11-24",
                    "correction": {
                        "text": "Always compute elapsed days/hours from the measured runtime clock block.",
                        "supersedes": "mistake-companion-age-assertion",
                        "authoritative": True,
                    },
                },
                {
                    "id": "mistake-shadow-note-false-claim",
                    "text": "Claimed a tool call succeeded or returned results when it was a no-op.",
                    "evidence": "MEASURED",
                    "status": "corrected",
                    "date": "2026-11-25",
                    "correction": {
                        "text": "Check explicit outcome_state lines before claiming a tool succeeded or found matches.",
                        "supersedes": "mistake-shadow-note-false-claim",
                        "authoritative": True,
                    },
                },
            ]
        )
        mistakes_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")

    return {
        "data_dir": data_dir,
        "turns_db": data_dir / "turns.sqlite",
        "locks_db": data_dir / "locks.sqlite",
        "shelf_dir": shelf_dir,
        "library_dir": lib_dir,
        "archive_dir": data_dir / "archive",
        "backups_dir": data_dir / "backups",
        "changes_dir": data_dir / "changes",
        "drafts_dir": data_dir / "drafts",
        "diary_dir": data_dir / "diary",
        "objections_dir": data_dir / "objections",
        "suggestions_dir": data_dir / "suggestions",
        "logs_dir": data_dir / "logs",
        "stats_dir": data_dir / "stats",
        "changelog_path": data_dir / "changelog.json",
    }


def test_trigger_constants_and_context_words_retirement() -> None:
    assert VALID_MISTAKE_TRIGGER_TYPES == frozenset({"topical", "behavioral"})
    assert VALID_BEHAVIORAL_TRIGGERS == frozenset(
        {
            "tool_outcome_assertion",
            "post_tool_noop_or_failure",
            "temporal_calculation",
            "past_session_or_quote_recall",
            "unverified_fact_or_memory_claim",
        }
    )
    assert MAX_MISTAKE_INDICATIVES_PER_TURN == 3

    with pytest.raises(ValueError, match="context_words"):
        validate_mistake_trigger_fields(
            trigger_type="topical",
            raw_claim={"id": "m1", "context_words": ["sqlite"]},
        )
    with pytest.raises(ValueError, match="non-empty"):
        validate_mistake_trigger_fields(trigger_type="behavioral", behavioral_triggers=[])
    assert validate_mistake_trigger_fields(trigger_type="topical", behavioral_triggers=[]) == (
        "topical",
        [],
    )


def test_migrate_v8_mistakes_handles_all_12_live_entries_idempotently(tmp_path: Path) -> None:
    env = _setup_workspace(tmp_path)

    # Seed all 12 curated IDs (plus a legacy `context_words` field and an unknown untagged heuristic entry)
    # into the isolated tmp_path mistakes.json so all 12 classifications + idempotency are verified.
    mistakes_path = env["library_dir"] / "mistakes.json"
    raw = json.loads(mistakes_path.read_text(encoding="utf-8"))
    existing_ids = {c["id"] for c in raw["claims"]}
    for live_id in KNOWN_LIVE_MISTAKE_CLASSIFICATIONS:
        if live_id not in existing_ids:
            raw["claims"].append(
                {
                    "id": live_id,
                    "text": f"Synthetic legacy entry for {live_id}.",
                    "evidence": "MEASURED",
                    "status": "active",
                    "context_words": ["legacy_kw"],
                }
            )
    raw["claims"].append(
        {
            "id": "mistake-custom-heuristic-01",
            "text": "Guessed an elapsed duration without checking the runtime clock.",
            "evidence": "MEASURED",
            "status": "active",
        }
    )
    mistakes_path.write_text(json.dumps(raw, indent=2) + "\n", encoding="utf-8")

    dry = migrate_mistakes_file(
        library_dir=env["library_dir"],
        backups_dir=env["backups_dir"],
        changelog_path=env["changelog_path"],
        dry_run=True,
    )
    assert dry["status"] == "dry_run"
    assert dry["updated"] == len(raw["claims"])
    assert dry["backup_path"] == ""

    res1 = migrate_mistakes_file(
        library_dir=env["library_dir"],
        backups_dir=env["backups_dir"],
        changelog_path=env["changelog_path"],
        now_utc=dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc),
    )
    assert res1["status"] == "updated"
    assert Path(res1["backup_path"]).is_file()

    migrated_json = json.loads(mistakes_path.read_text(encoding="utf-8"))
    by_id = {c["id"]: c for c in migrated_json["claims"]}
    for live_id, (exp_type, exp_trigs) in KNOWN_LIVE_MISTAKE_CLASSIFICATIONS.items():
        assert by_id[live_id]["trigger_type"] == exp_type
        assert by_id[live_id]["behavioral_triggers"] == list(exp_trigs)
        assert "context_words" not in by_id[live_id]
    assert by_id["mistake-custom-heuristic-01"]["trigger_type"] == "behavioral"
    assert "temporal_calculation" in by_id["mistake-custom-heuristic-01"]["behavioral_triggers"]

    # Topical mistakes must NEVER match behavioral mistake watch.
    assert (
        match_behavioral_mistakes(
            active_triggers=VALID_BEHAVIORAL_TRIGGERS,
            library_dir=env["library_dir"],
        )
        and all(
            ind.mistake_id not in ("mistake-example-01", "mistake-disowned-own-authored-text")
            for ind in match_behavioral_mistakes(
                active_triggers=VALID_BEHAVIORAL_TRIGGERS,
                library_dir=env["library_dir"],
                max_indicatives=20,
            )
        )
    )

    # Running a second time is strictly a no-op with zero extra backup.
    res2 = migrate_mistakes_file(
        library_dir=env["library_dir"],
        backups_dir=env["backups_dir"],
        changelog_path=env["changelog_path"],
    )
    assert res2["status"] == "noop"
    assert res2["updated"] == 0
    assert res2["backup_path"] == ""


def test_block3_pre_turn_and_block4_post_tool_watch_preserve_block1_cache(tmp_path: Path) -> None:
    env = _setup_workspace(tmp_path, seed_behavioral_samples=True)
    migrate_mistakes_file(
        library_dir=env["library_dir"],
        backups_dir=env["backups_dir"],
        changelog_path=env["changelog_path"],
    )

    con = open_turns_db(env["turns_db"])
    try:
        sess = create_session(con, title="Clock & Tool Check", owner_username="host")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="How many days old is our record? Please check the archive for missing notes.",
            speaker="the primary host",
        )
        pending = create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="pending",
            speaker="the companion",
        )
    finally:
        con.close()

    # Round 0 calls search_archive (returns NO-OP 0 matches); Round 1 produces final reply.
    llm = ScriptedTurnLLM(
        streams=[
            [
                StreamChunk(
                    kind="done",
                    tool_calls=(
                        ToolCall(
                            id="tc_1",
                            name="search_archive",
                            arguments={"query": "nonexistent_xyz_999"},
                        ),
                    ),
                    model="fake-model",
                    endpoint="http://127.0.0.1/fake",
                    prompt_tokens=100,
                    completion_tokens=15,
                )
            ],
            [
                StreamChunk(
                    kind="text",
                    text=(
                        "<shadow>Checked clock and archive; archive returned 0 results.</shadow>\n"
                        "opened: neutral\n"
                        "Computed from the runtime clock, and search_archive found 0 results.\n"
                        "<emotion>neutral | plain factual check</emotion>"
                    ),
                ),
                StreamChunk(
                    kind="done",
                    model="fake-model",
                    endpoint="http://127.0.0.1/fake",
                    prompt_tokens=150,
                    completion_tokens=40,
                ),
            ],
        ]
    )

    events = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pending["turn_id"],
            tier_id="cheap",
            client=llm,
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf_dir"],
            library_dir=env["library_dir"],
            archive_dir=env["archive_dir"],
            backups_dir=env["backups_dir"],
            changes_dir=env["changes_dir"],
            drafts_dir=env["drafts_dir"],
            diary_dir=env["diary_dir"],
            objections_dir=env["objections_dir"],
            suggestions_dir=env["suggestions_dir"],
            logs_dir=env["logs_dir"],
            stats_dir=env["stats_dir"],
            changelog_path=env["changelog_path"],
            now_fn=lambda: dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc),
        )
    )
    assert any(ev.event == "done" for ev in events)
    assert len(llm.calls) == 2

    # Invariant: Block 1 system_prompt is 100% byte-identical across rounds!
    assert llm.calls[0]["system_prompt"] == llm.calls[1]["system_prompt"]
    assert "BEHAVIORAL MISTAKE WATCH" not in llm.calls[0]["system_prompt"]

    # Round 0 Block 3 carries pre-turn behavioral mistake watch.
    r0_last_user = llm.calls[0]["messages"][-1]["content"]
    assert "BEHAVIORAL MISTAKE WATCH" in r0_last_user
    assert "temporal_calculation" in r0_last_user
    assert "load_block('mistakes')" in r0_last_user

    # Round 1 Block 4 tail carries post-tool watch triggered by NO-OP search_archive!
    r1_tail = llm.calls[1]["messages"][-1]["content"]
    assert "POST-TOOL MISTAKE WATCH" in r1_tail
    assert "post_tool_noop_or_failure" in r1_tail

    # Primary turn mounts manage_mistakes; tool help includes it.
    mounted_names = {t["name"] for t in llm.calls[0]["tools"]}
    assert "manage_mistakes" in mounted_names
    assert "manage_mistakes" in build_conditional_tool_help_block(sorted(mounted_names))


def test_nudge_suppression_when_mistakes_block_already_loaded(tmp_path: Path) -> None:
    env = _setup_workspace(tmp_path, seed_behavioral_samples=True)
    migrate_mistakes_file(
        library_dir=env["library_dir"],
        backups_dir=env["backups_dir"],
        changelog_path=env["changelog_path"],
    )
    ind = match_behavioral_mistakes(
        active_triggers={"temporal_calculation"},
        library_dir=env["library_dir"],
    )
    assert 1 <= len(ind) <= MAX_MISTAKE_INDICATIVES_PER_TURN

    not_loaded_txt = render_mistake_indicatives_block(ind, loaded_block_ids=set())
    assert "load_block('mistakes')" in not_loaded_txt

    loaded_txt = render_mistake_indicatives_block(ind, loaded_block_ids={"mistakes"})
    assert "load_block('mistakes')" not in loaded_txt
    assert "already loaded" in loaded_txt

    # Also verify live intra-turn load_block('mistakes') suppresses nudge in Round 1 post-tool watch.
    con = open_turns_db(env["turns_db"])
    try:
        sess = create_session(con, title="Loaded Nudge Suppression", owner_username="host")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Check things cleanly.",
            speaker="the primary host",
        )
        pending = create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="pending",
            speaker="the companion",
        )
    finally:
        con.close()

    llm = ScriptedTurnLLM(
        streams=[
            [
                StreamChunk(
                    kind="done",
                    tool_calls=(
                        ToolCall(id="tc_load", name="load_block", arguments={"block_id": "mistakes"}),
                        ToolCall(
                            id="tc_search",
                            name="search_archive",
                            arguments={"query": "nonexistent_xyz_999"},
                        ),
                    ),
                    model="fake-model",
                    endpoint="http://127.0.0.1/fake",
                    prompt_tokens=100,
                    completion_tokens=15,
                )
            ],
            [
                StreamChunk(
                    kind="text",
                    text=(
                        "<shadow>Loaded mistakes and searched archive.</shadow>\n"
                        "opened: neutral\n"
                        "No matches found.\n"
                        "<emotion>neutral | calm</emotion>"
                    ),
                ),
                StreamChunk(
                    kind="done",
                    model="fake-model",
                    endpoint="http://127.0.0.1/fake",
                    prompt_tokens=140,
                    completion_tokens=20,
                ),
            ],
        ]
    )
    events = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pending["turn_id"],
            tier_id="cheap",
            client=llm,
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf_dir"],
            library_dir=env["library_dir"],
            archive_dir=env["archive_dir"],
            backups_dir=env["backups_dir"],
            changes_dir=env["changes_dir"],
            drafts_dir=env["drafts_dir"],
            diary_dir=env["diary_dir"],
            objections_dir=env["objections_dir"],
            suggestions_dir=env["suggestions_dir"],
            logs_dir=env["logs_dir"],
            stats_dir=env["stats_dir"],
            changelog_path=env["changelog_path"],
            now_fn=lambda: dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc),
        )
    )
    assert any(ev.event == "done" for ev in events)
    r1_tail = llm.calls[1]["messages"][-1]["content"]
    assert "POST-TOOL MISTAKE WATCH" in r1_tail
    assert "already loaded" in r1_tail
    assert "call `load_block('mistakes')`" not in r1_tail


def test_manage_mistakes_crud_guest_block_and_ergonomics(tmp_path: Path) -> None:
    env = _setup_workspace(tmp_path, seed_behavioral_samples=True)
    migrate_mistakes_file(
        library_dir=env["library_dir"],
        backups_dir=env["backups_dir"],
        changelog_path=env["changelog_path"],
    )

    # Guest handler hard-refuses.
    guest_handler = make_manage_mistakes_tool_handler(
        is_primary=False,
        library_dir=env["library_dir"],
    )
    g_res = guest_handler({"action": "list"})
    assert g_res["status"] == "refused"
    assert g_res["error_kind"] == "semantic_refusal"

    # Primary handler CRUD.
    handler = make_manage_mistakes_tool_handler(
        is_primary=True,
        library_dir=env["library_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
    )
    added = handler(
        {
            "action": "add_mistake",
            "mistake_id": "mistake-test-watch-01",
            "text": "Claimed a search ran when it was a no-op.",
            "trigger_type": "behavioral",
            "behavioral_triggers": ["post_tool_noop_or_failure"],
            "reason": "Unit test entry",
        }
    )
    assert added["status"] == "updated"
    ann_add = annotate_tool_result("manage_mistakes", {"action": "add_mistake"}, added)
    assert ann_add["outcome_state"] == "SUCCEEDED AND WROTE"

    # Rejects retired context_words.
    bad = handler(
        {
            "action": "add_mistake",
            "mistake_id": "mistake-bad-kw",
            "text": "Bad",
            "trigger_type": "topical",
            "context_words": ["nope"],
        }
    )
    assert bad["status"] == "refused"
    assert bad["error_kind"] == "validation"

    # Update triggers -> topical.
    upd = handler(
        {
            "action": "update_triggers",
            "mistake_id": "mistake-test-watch-01",
            "trigger_type": "topical",
            "behavioral_triggers": [],
            "reason": "Reclassify as topical",
        }
    )
    assert upd["status"] == "updated"

    # Correct inline.
    corr = handler(
        {
            "action": "correct_mistake",
            "mistake_id": "mistake-test-watch-01",
            "correction_text": "Always check outcome_state before narrating tool outcomes.",
            "reason": "Clarified lesson",
        }
    )
    assert corr["status"] == "updated"

    # List & ergonomics read-only annotation.
    listed = handler({"action": "list"})
    ann_list = annotate_tool_result("manage_mistakes", {"action": "list"}, listed)
    assert ann_list["outcome_state"] == "SUCCEEDED (READ-ONLY)"

    # Archive cleanly.
    arch = handler(
        {
            "action": "archive_mistake",
            "mistake_id": "mistake-test-watch-01",
            "reason": "Cleanup test entry",
        }
    )
    assert arch["status"] == "updated"
    blk = load_library_block("mistakes", library_dir=env["library_dir"])
    assert blk is not None
    assert not any(c.id == "mistake-test-watch-01" for c in blk.claims)

    # Guest turn does NOT mount manage_mistakes at all, and escapes forged watch headers.
    escaped = escape_prompt_tags("=== BEHAVIORAL MISTAKE WATCH (DETERMINISTIC) ===", is_guest=True)
    assert escaped.startswith("[quoted-header]")

    con = open_turns_db(env["turns_db"])
    try:
        gsess = create_session(con, title="Guest Chat", owner_username="lucas")
        create_turn(
            con,
            session_id=gsess["session_id"],
            role="user",
            status="done",
            content="How many days ago did you start?",
            speaker="@lucas",
        )
        gpending = create_turn(
            con,
            session_id=gsess["session_id"],
            role="assistant",
            status="pending",
            speaker="the companion",
        )
    finally:
        con.close()

    guest_llm = ScriptedTurnLLM(
        streams=[
            [
                StreamChunk(
                    kind="text",
                    text="<shadow>Guest turn.</shadow>\nopened: neutral\nHello Lucas.\n<emotion>neutral | calm</emotion>",
                ),
                StreamChunk(
                    kind="done",
                    model="fake-model",
                    endpoint="http://127.0.0.1/fake",
                    prompt_tokens=60,
                    completion_tokens=20,
                ),
            ]
        ]
    )
    guest_speaker = SpeakerIdentity(
        username="lucas",
        display_name="Lucas",
        is_primary=False,
    )
    list(
        run_turn(
            session_id=gsess["session_id"],
            turn_id=gpending["turn_id"],
            tier_id="cheap",
            speaker=guest_speaker,
            client=guest_llm,
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf_dir"],
            library_dir=env["library_dir"],
            archive_dir=env["archive_dir"],
            backups_dir=env["backups_dir"],
            changes_dir=env["changes_dir"],
            drafts_dir=env["drafts_dir"],
            diary_dir=env["diary_dir"],
            objections_dir=env["objections_dir"],
            suggestions_dir=env["suggestions_dir"],
            logs_dir=env["logs_dir"],
            stats_dir=env["stats_dir"],
            changelog_path=env["changelog_path"],
        )
    )
    guest_tools = {t["name"] for t in guest_llm.calls[0]["tools"]}
    assert "manage_mistakes" not in guest_tools
    assert "BEHAVIORAL MISTAKE WATCH" not in guest_llm.calls[0]["messages"][-1]["content"]


def test_manage_mistakes_respects_web_taint_guard(tmp_path: Path) -> None:
    """A0-5a: read-only `list` stays allowed on web-tainted turns; writes are hard-blocked."""
    env = _setup_workspace(tmp_path, seed_behavioral_samples=True)
    migrate_mistakes_file(
        library_dir=env["library_dir"],
        backups_dir=env["backups_dir"],
        changelog_path=env["changelog_path"],
    )

    con = open_turns_db(env["turns_db"])
    try:
        sess = create_session(con, title="Tainted Mistake Check", owner_username="host")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Search the web for example news, then manage mistakes.",
            speaker="the primary host",
        )
        pending = create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="pending",
            speaker="the companion",
        )
    finally:
        con.close()

    def _fake_web_search(args: dict[str, Any]) -> dict[str, Any]:
        return {
            "ok": True,
            "query": args.get("query", ""),
            "results": [{"title": "Example", "url": "https://example.com/a", "snippet": "Text"}],
        }

    llm = ScriptedTurnLLM(
        streams=[
            [
                StreamChunk(
                    kind="done",
                    tool_calls=(
                        ToolCall(id="tc_ws", name="web_search", arguments={"query": "example"}),
                    ),
                    model="fake-model",
                    endpoint="http://127.0.0.1/fake",
                    prompt_tokens=80,
                    completion_tokens=10,
                )
            ],
            [
                StreamChunk(
                    kind="done",
                    tool_calls=(
                        ToolCall(
                            id="tc_list",
                            name="manage_mistakes",
                            arguments={"action": "list"},
                        ),
                        ToolCall(
                            id="tc_add",
                            name="manage_mistakes",
                            arguments={
                                "action": "add_mistake",
                                "mistake_id": "mistake-from-web",
                                "text": "Should be blocked on tainted turn.",
                                "trigger_type": "topical",
                            },
                        ),
                    ),
                    model="fake-model",
                    endpoint="http://127.0.0.1/fake",
                    prompt_tokens=120,
                    completion_tokens=20,
                )
            ],
            [
                StreamChunk(
                    kind="text",
                    text=(
                        "<shadow>Listed mistakes; write blocked by taint guard.</shadow>\n"
                        "opened: neutral\n"
                        "Listed mistakes, and blocked the write on this web-tainted turn.\n"
                        "<emotion>neutral | plain factual check</emotion>"
                    ),
                ),
                StreamChunk(
                    kind="done",
                    model="fake-model",
                    endpoint="http://127.0.0.1/fake",
                    prompt_tokens=160,
                    completion_tokens=25,
                ),
            ],
        ]
    )

    events = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pending["turn_id"],
            tier_id="cheap",
            client=llm,
            extra_tool_handlers={"web_search": _fake_web_search},
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf_dir"],
            library_dir=env["library_dir"],
            archive_dir=env["archive_dir"],
            backups_dir=env["backups_dir"],
            changes_dir=env["changes_dir"],
            drafts_dir=env["drafts_dir"],
            diary_dir=env["diary_dir"],
            objections_dir=env["objections_dir"],
            suggestions_dir=env["suggestions_dir"],
            logs_dir=env["logs_dir"],
            stats_dir=env["stats_dir"],
            changelog_path=env["changelog_path"],
            now_fn=lambda: dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc),
        )
    )
    assert any(ev.event == "done" for ev in events)

    tool_msgs = [m for m in llm.calls[2]["messages"] if m.get("role") == "tool"]
    list_res = json.loads(next(m["content"] for m in tool_msgs if m.get("tool_call_id") == "tc_list"))
    add_res = json.loads(next(m["content"] for m in tool_msgs if m.get("tool_call_id") == "tc_add"))

    assert list_res["status"] == "ok"
    assert list_res["outcome_state"] == "SUCCEEDED (READ-ONLY)"
    assert add_res["status"] == "refused"
    assert add_res["error_kind"] == "semantic_refusal"
    assert add_res["tainted_turn"] is True

    blk = load_library_block("mistakes", library_dir=env["library_dir"])
    assert blk is not None
    assert not any(c.id == "mistake-from-web" for c in blk.claims)


def test_detectors_cover_all_five_behavioral_triggers() -> None:
    assert "temporal_calculation" in detect_pre_turn_behavioral_triggers("How many days until Dec 1?")
    assert "past_session_or_quote_recall" in detect_pre_turn_behavioral_triggers(
        "Do you remember what we discussed in yesterday's meeting?"
    )
    assert "unverified_fact_or_memory_claim" in detect_pre_turn_behavioral_triggers(
        "How old is Lucas right now?"
    )
    assert "tool_outcome_assertion" in detect_pre_turn_behavioral_triggers(
        "Did you save that note to disk?"
    )
    post = detect_post_tool_behavioral_triggers(
        [{"tool_name": "search_archive", "outcome_state": "RAN BUT FOUND NOTHING / NO-OP"}]
    )
    assert {"post_tool_noop_or_failure", "tool_outcome_assertion"} <= post
