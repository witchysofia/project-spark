"""Isolated regression tests for the closed 5-item v8 defect slice."""

from __future__ import annotations

import datetime as dt
import json
import shutil
from pathlib import Path
from typing import Any

import pytest


def _copy_starter_library(dst: Path) -> None:
    from companion.memory.library import materialize_starter_library

    materialize_starter_library(dst)


def test_step1_dreamcycle_prompt_forbids_contradiction_smoothing() -> None:
    from companion.engine.dreamcycle import _DREAMCYCLE_SYSTEM_SUFFIX

    assert "Resolving contradictions" not in _DREAMCYCLE_SYSTEM_SUFFIX
    assert "NEVER resolve a substantive contradiction or tension" in _DREAMCYCLE_SYSTEM_SUFFIX
    assert "leave both intact" in _DREAMCYCLE_SYSTEM_SUFFIX


class _SingleCompleteLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], **_kw: Any) -> Any:
        from companion.llm.client import CompletionResult

        self.calls.append({"tier": tier, "system_prompt": system_prompt, "messages": messages})
        text = self._responses.pop(0)
        return CompletionResult(text, (), tier.chip_id, tier.model, tier.endpoint, 40, 15)


def test_step4_diary_strips_shadow_and_separates_parse_error_without_leaking_prose(
    tmp_path: Path,
) -> None:
    from companion.engine.pulse import PulseModuleConfig, _run_diary_pulse_module
    from companion.guards.db import count_unrecorded_turns, create_session, create_turn, open_turns_db
    from companion.memory.diary import consider_diary_entry, read_recent_diary_entries

    turns_db = tmp_path / "turns.sqlite"
    locks_db = tmp_path / "locks.sqlite"
    diary_dir = tmp_path / "diary"
    stats_dir = tmp_path / "stats"
    lib_dir = tmp_path / "library"
    _copy_starter_library(lib_dir)
    t0 = dt.datetime(2026, 11, 24, 3, 15, 0, tzinfo=dt.timezone.utc)

    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Late talk", owner_username="sofia")
        create_turn(con, session_id=sess["session_id"], role="user", content="Quiet night.", started_at=10.0, finished_at=10.0)
        create_turn(con, session_id=sess["session_id"], role="assistant", content="Indeed.", started_at=11.0, finished_at=11.0)
    finally:
        con.close()

    # 1. Unprefixed prose -> parse_error (not declined), turns stay unrecorded, ZERO prose in logs/stats!
    secret_prose = "SUPER_PRIVATE_UNPREFIXED_DIARY_THOUGHT_99142"
    bad_llm = _SingleCompleteLLM([secret_prose])
    r_err = consider_diary_entry(
        trigger="self_tool",
        client=bad_llm,
        turns_db_path=turns_db,
        locks_db_path=locks_db,
        library_dir=lib_dir,
        diary_dir=diary_dir,
        stats_dir=stats_dir,
        cooldown_seconds=0.0,
        hard_floor_seconds=0.0,
        now_fn=lambda: t0,
    )
    assert r_err.wrote is False
    assert r_err.reason == "parse_error"
    assert r_err.turns_recorded == 0
    assert len(bad_llm.calls) == 1  # no hidden retry

    con = open_turns_db(turns_db)
    try:
        assert count_unrecorded_turns(con) == 2
    finally:
        con.close()

    log_text = (tmp_path / "logs" / "companion.jsonl").read_text(encoding="utf-8")
    stats_text = (stats_dir / "decision_log.jsonl").read_text(encoding="utf-8")
    assert secret_prose not in log_text
    assert secret_prose not in stats_text
    assert not (tmp_path / "logs" / "raw_model_logs").exists()
    assert json.loads(stats_text.splitlines()[-1])["reason"] == "parse_error"

    # Pulse wrapper reports parse error (not "companion declined").
    mod_cfg = PulseModuleConfig(
        name="diary",
        enabled=True,
        min_interval="1h",
        max_interval="2h",
        min_seconds=3600,
        max_seconds=7200,
        chip="cheap",
    )
    status, detail, llm_called = _run_diary_pulse_module(
        mod_cfg=mod_cfg,
        client=_SingleCompleteLLM([secret_prose]),
        models_cfg=None,
        turns_db_path=turns_db,
        locks_db_path=locks_db,
        shelf_dir=None,
        diary_dir=diary_dir,
        companion_cfg_path=None,
        now_fn=lambda: t0 + dt.timedelta(hours=2),
    )
    assert status == "executed"
    assert llm_called is True
    assert "parse error" in detail.lower()
    assert "declined" not in detail.lower()

    # 2. Explicit DECISION: SKIP still returns declined.
    r_skip = consider_diary_entry(
        trigger="self_tool",
        client=_SingleCompleteLLM(["DECISION: SKIP: routine exchange"]),
        turns_db_path=turns_db,
        locks_db_path=locks_db,
        library_dir=lib_dir,
        diary_dir=diary_dir,
        stats_dir=stats_dir,
        cooldown_seconds=0.0,
        hard_floor_seconds=0.0,
        now_fn=lambda: t0 + dt.timedelta(hours=3),
    )
    assert r_skip.wrote is False
    assert r_skip.reason == "declined"

    # 3. Leading <shadow> wrapper before DECISION: WRITE is stripped and entry is preserved.
    r_write = consider_diary_entry(
        trigger="self_tool",
        client=_SingleCompleteLLM(["<shadow>Checking quiet night.</shadow>\nDECISION: WRITE\nHeld the line tonight."]),
        turns_db_path=turns_db,
        locks_db_path=locks_db,
        library_dir=lib_dir,
        diary_dir=diary_dir,
        stats_dir=stats_dir,
        cooldown_seconds=0.0,
        hard_floor_seconds=0.0,
        now_fn=lambda: t0 + dt.timedelta(hours=4),
    )
    assert r_write.wrote is True
    assert r_write.reason == "wrote"
    assert r_write.turns_recorded == 2
    entries = read_recent_diary_entries(limit=1, diary_dir=diary_dir)
    assert len(entries) == 1
    assert entries[0]["text"] == "Held the line tonight."


def test_step5_people_notes_writes_backup_and_shared_change_record(tmp_path: Path) -> None:
    from companion.memory.autonomy import (
        apply_autonomous_library_change,
        list_autonomous_changes,
        revert_change_to_backup,
    )
    from companion.memory.library import load_library_block
    from companion.memory.people import update_person_notes

    lib_dir = tmp_path / "library"
    backups_dir = tmp_path / "backups"
    changes_dir = tmp_path / "changes"
    archive_dir = tmp_path / "archive"
    _copy_starter_library(lib_dir)

    # 1. Brand-new people/sofia.json -> backup_path is None (JSON null), Soft-Review record created.
    r1 = update_person_notes(
        username="sofia",
        operation="add_claim",
        payload={
            "claim": {
                "id": "sof-01",
                "text": "Sofia reviews every diff carefully.",
                "evidence": "MEASURED",
            }
        },
        display_name="Sofia",
        is_primary_target=True,
        source="chat_tool",
        library_dir=lib_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
    )
    assert r1["status"] == "updated"
    assert r1["backup_path"] is None
    assert r1["change_id"].startswith("chg_")

    rec1 = json.loads((changes_dir / f"{r1['change_id']}.json").read_text(encoding="utf-8"))
    assert rec1["backup_path"] is None
    assert rec1["target_path"] == "data/library/people/sofia.json"

    # Compare schema keys against apply_autonomous_library_change (shared builder parity).
    pos_res = apply_autonomous_library_change(
        block_id="positions",
        operation="add_claim",
        payload={
            "claim": {
                "id": "pos-parity-01",
                "text": "Shared builders prevent drift.",
                "evidence": "MEASURED",
                "topic": "architecture",
            }
        },
        rationale="Parity test",
        library_dir=lib_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
    )
    pos_rec = json.loads((changes_dir / f"{pos_res['change_id']}.json").read_text(encoding="utf-8"))
    assert set(rec1.keys()) == set(pos_rec.keys())

    # 2. Second write to existing people/sofia.json saves pre-mutation backup and is revertible.
    before_second = (lib_dir / "people" / "sofia.json").read_text(encoding="utf-8")
    r2 = update_person_notes(
        username="sofia",
        operation="add_claim",
        payload={
            "claim": {
                "id": "sof-02",
                "text": "Second observation.",
                "evidence": "TOLD",
            }
        },
        display_name="Sofia",
        is_primary_target=True,
        source="chat_tool",
        library_dir=lib_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
    )
    assert r2["backup_path"] is not None
    assert Path(r2["backup_path"]).read_text(encoding="utf-8") == before_second
    assert len(list_autonomous_changes(changes_dir=changes_dir, block_id="people/sofia")) == 2

    revert_change_to_backup(
        r2["change_id"],
        reason="Test revert",
        library_dir=lib_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
    )
    reverted = load_library_block("people/sofia", library_dir=lib_dir)
    assert reverted is not None
    assert [c.id for c in reverted.claims] == ["sof-01"]


def test_runtime_inventory_emits_full_session_id_and_router_supports_safe_prefix_lookup(
    tmp_path: Path,
) -> None:
    from companion.auth import SpeakerIdentity
    from companion.engine.turn_loop import _build_runtime_inventory, _make_block_filter
    from companion.guards.db import create_session, create_turn, open_turns_db
    from companion.memory.router import read_session_turns_for_tool
    from companion.memory.shelf import load_shelf, materialize_starter_shelf

    turns_db = tmp_path / "turns.sqlite"
    lib_dir = tmp_path / "library"
    _copy_starter_library(lib_dir)
    t0 = dt.datetime(2026, 11, 24, 18, 0, 0, tzinfo=dt.timezone.utc)

    con = open_turns_db(turns_db)
    try:
        s_sofia = create_session(
            con,
            title="Portrait work",
            owner_username="sofia",
            session_id="d97272e21b814cc08d33318ad3e32bf4",
        )
        create_turn(
            con,
            session_id=s_sofia["session_id"],
            role="user",
            content="Finished wistful.",
            started_at=100.0,
            finished_at=100.0,
        )
        # Ambiguous prefix pair for Sofia
        create_session(con, title="Dup A", owner_username="sofia", session_id="abcdef12000000000000000000000001")
        create_session(con, title="Dup B", owner_username="sofia", session_id="abcdef12000000000000000000000002")

        shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
        speaker = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)
        inv = _build_runtime_inventory(
            now_utc=t0,
            active_tools=[],
            shelf=load_shelf(shelf_dir=shelf_dir),
            chip_id="cheap",
            model="deepseek-chat",
            speaker=speaker,
            block_filter=_make_block_filter(speaker),
            turns_con=con,
            library_dir=lib_dir,
            drafts_dir=tmp_path / "drafts",
            suggestions_dir=tmp_path / "suggestions",
            carryover_path=tmp_path / "carryover.json",
        )
    finally:
        con.close()

    # Inventory emits full 32-char session_id, not truncated 8-char prefix.
    assert "d97272e21b814cc08d33318ad3e32bf4:Portrait work" in inv

    # Unambiguous >= 8-char prefix resolves cleanly and returns canonical full session_id.
    ok = read_session_turns_for_tool("d97272e2", turns_db_path=turns_db)
    assert ok["found"] is True
    assert ok["session_id"] == "d97272e21b814cc08d33318ad3e32bf4"
    assert ok["turns"][0]["content"] == "Finished wistful."

    # Ambiguous prefix fails closed.
    amb = read_session_turns_for_tool("abcdef12", turns_db_path=turns_db)
    assert amb["found"] is False
    assert "ambiguous" in amb["error"].lower()

    # Guest cannot probe Sofia's session via prefix.
    guest_ref = read_session_turns_for_tool("d97272e2", turns_db_path=turns_db, owner_username="lucas")
    assert guest_ref["found"] is False


def test_same_turn_update_emotions_validates_inline_and_fallback_receives_live_emotions(
    tmp_path: Path,
) -> None:
    from companion.engine.turn_loop import run_turn
    from companion.guards.db import create_session, create_turn, open_turns_db
    from companion.llm.client import CompletionResult, StreamChunk, ToolCall
    from companion.memory.shelf import materialize_starter_shelf

    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = tmp_path / "library"
    _copy_starter_library(lib_dir)
    turns_db = tmp_path / "turns.sqlite"
    locks_db = tmp_path / "locks.sqlite"

    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Emotions edit", owner_username="sofia")
        create_turn(con, session_id=sess["session_id"], role="user", content="Add your new emotion.")
        pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        create_turn(con, session_id=sess["session_id"], role="user", content="And fallback test?")
        pt2 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    class _StreamAndCompleteLLM:
        def __init__(self, rounds: list[list[StreamChunk]], completions: list[CompletionResult]) -> None:
            self._rounds = list(rounds)
            self._completions = list(completions)
            self.stream_calls: list[dict[str, Any]] = []
            self.complete_calls: list[dict[str, Any]] = []

        def stream_chat(self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], **_kw: Any) -> Any:
            self.stream_calls.append({"tier": tier, "system_prompt": system_prompt, "messages": list(messages)})
            yield from self._rounds.pop(0)

        def complete(self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], **_kw: Any) -> CompletionResult:
            self.complete_calls.append({"tier": tier, "system_prompt": system_prompt, "messages": list(messages)})
            return self._completions.pop(0)

    # 1. Add brand-new label `serene_test` via update_emotions and use it inline on the EXACT same turn!
    llm1 = _StreamAndCompleteLLM(
        rounds=[
            [
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="tc_emo",
                            name="update_emotions",
                            arguments={
                                "operation": "upsert_emotion",
                                "label": "serene_test",
                                "description": "Quiet clarity after finishing a fix.",
                                "rationale": "Test same-turn reload.",
                            },
                        ),
                    ),
                )
            ],
            [
                StreamChunk(
                    "text",
                    "<shadow>Added serene_test.</shadow>Added cleanly.<emotion>serene_test | landed cleanly</emotion>",
                ),
                StreamChunk("done"),
            ],
        ],
        completions=[],
    )
    evs1 = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt1["turn_id"],
            tier_id="cheap",
            client=llm1,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            logs_dir=tmp_path / "logs",
        )
    )
    assert len(llm1.complete_calls) == 0  # settled inline; zero fallback calls!
    # Updated emotion label arrives as a Block 4 delta without busting Block 1 system prefix!
    assert llm1.stream_calls[0]["system_prompt"] == llm1.stream_calls[1]["system_prompt"]
    assert "serene_test" in llm1.stream_calls[1]["messages"][-1]["content"]
    done1 = next(e.data for e in evs1 if e.event == "done")
    assert done1["emotion"] == "serene_test"
    assert done1["emotion_source"] == "inline"

    # 2. If next turn omits <emotion>, fallback classifier receives live emotions.md including `serene_test`.
    llm2 = _StreamAndCompleteLLM(
        rounds=[[StreamChunk("text", "<shadow>Testing fallback.</shadow>No tag here."), StreamChunk("done")]],
        completions=[CompletionResult("serene_test", (), "cheap", "m", "e", 20, 4)],
    )
    evs2 = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt2["turn_id"],
            tier_id="cheap",
            client=llm2,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            logs_dir=tmp_path / "logs",
        )
    )
    assert len(llm2.complete_calls) == 1
    assert "serene_test" in llm2.complete_calls[0]["system_prompt"]
    done2 = next(e.data for e in evs2 if e.event == "done")
    assert done2["emotion"] == "serene_test"
    assert done2["emotion_source"] == "fallback"




