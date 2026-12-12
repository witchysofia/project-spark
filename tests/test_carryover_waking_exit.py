"""Isolated tests for Tier 1 Carryover Pad waking exit, stall tracking, and untouched-eviction telemetry (`sug_2b5c633c6ce2`)."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from companion.auth import SpeakerIdentity
from companion.config import CompanionSettings, ModelsConfig, ModelTierConfig
from companion.engine.idle_thoughts import run_idle_thoughts
from companion.engine.tool_ergonomics import annotate_tool_result
from companion.engine.turn_loop import run_turn
from companion.guards.db import (
    create_session,
    create_turn,
    open_locks_db,
    open_turns_db,
)
from companion.guards.engine_policy import INTERACTIVE_HOUSE_WRITE_TOOLS, validate_write_sink_payload
from companion.llm.client import CompletionResult, LLMClient, StreamChunk, ToolCall
from companion.memory.associative import MEMORY_OR_WRITE_TOOLS
from companion.memory.carryover import (
    MAX_CARRYOVER_ITEMS,
    add_carryover_thought,
    drop_carryover_thought,
    load_carryover_archive_entries,
    load_carryover_items,
    render_carryover_pad_for_prompt,
    resolve_carryover_thought,
    summarize_carryover_metrics,
    touch_carryover_thought,
)
from companion.memory.library import materialize_starter_library
from companion.memory.mailbox import queue_outbound_letter, withdraw_outbound_letter
from companion.memory.scheduled_knocks import cancel_scheduled_knock, schedule_knock
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.suggestions import file_suggestion, respond_to_suggestion
from companion.memory.threads import close_thread, open_thread
from companion.security.untrusted import DEFAULT_DIRECT_BLOCKED_TOOLS
from companion.memory.router import search_archive
from companion.tools.scaffold_read import read_telemetry_summary


def _models_cfg() -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="deepseek",
        model="deepseek-chat",
        endpoint="https://api.deepseek.com/chat/completions",
        api_key_env="DEEPSEEK_API_KEY",
        max_tokens=1024,
        temperature=0.5,
    )
    return ModelsConfig(
        default_chat_tier="cheap",
        tiers={"cheap": cheap},
        background_jobs={"self_reflection": "cheap", "idle_thoughts": "cheap"},
    )


def _companion_cfg() -> CompanionSettings:
    return CompanionSettings(
        name="Companion",
        portrait_scale=1,
        shelf_token_cap=4500,
        primary_username="sofia",
        primary_display_name="Sofia",
        associative_recall_mode="off",
    )


def _setup_ws(tmp_path: Path) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    shelf_dir = data_dir / "shelf"
    library_dir = data_dir / "library"
    materialize_starter_shelf(shelf_dir)
    materialize_starter_library(library_dir)
    cfg_path = tmp_path / "companion.json"
    cfg_path.write_text(
        json.dumps(
            {
                "name": "Companion",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
                "associative_recall_mode": "off",
            }
        ),
        encoding="utf-8",
    )
    return {
        "data_dir": data_dir,
        "companion_cfg_path": cfg_path,
        "turns_db": data_dir / "db" / "turns.sqlite",
        "locks_db": data_dir / "db" / "locks.sqlite",
        "shelf_dir": shelf_dir,
        "library_dir": library_dir,
        "archive_dir": data_dir / "archive",
        "backups_dir": data_dir / "backups",
        "changes_dir": data_dir / "changes",
        "drafts_dir": data_dir / "drafts",
        "diary_dir": data_dir / "diary",
        "suggestions_dir": data_dir / "suggestions",
        "knocks_path": data_dir / "scheduled_knocks.json",
        "mailbox_dir": data_dir / "mailbox",
        "carryover_path": data_dir / "carryover.json",
        "stats_dir": data_dir / "stats",
        "logs_dir": data_dir / "logs",
        "switches_dir": data_dir / "switches",
    }


class _ScriptedTurnLLM(LLMClient):
    def __init__(self, stream_rounds: list[list[StreamChunk]]) -> None:
        self._rounds = list(stream_rounds)
        self.stream_calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        tier: ModelTierConfig,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str = "",
        tools: Any = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[StreamChunk]:
        self.stream_calls.append(
            {
                "messages": list(messages),
                "system_prompt": system_prompt,
                "tool_names": [t.get("name") for t in (tools or [])],
            }
        )
        chunks = self._rounds.pop(0) if self._rounds else [StreamChunk("done")]
        yield from chunks


class _ScriptedCompleteLLM(LLMClient):
    def __init__(self, responses: list[CompletionResult]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        tier: ModelTierConfig,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str = "",
        tools: Any = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> CompletionResult:
        self.calls.append({"messages": list(messages), "system_prompt": system_prompt})
        return self._responses.pop(0)


def test_security_and_policy_rosters_include_resolve_carryover_thought() -> None:
    assert "resolve_carryover_thought" in DEFAULT_DIRECT_BLOCKED_TOOLS
    assert "resolve_carryover_thought" in INTERACTIVE_HOUSE_WRITE_TOOLS
    assert "resolve_carryover_thought" in MEMORY_OR_WRITE_TOOLS
    assert MAX_CARRYOVER_ITEMS == 3


def test_resolve_done_and_promoted_asymmetric_reference_verification(tmp_path: Path) -> None:
    ws = _setup_ws(tmp_path)
    t0 = dt.datetime(2026, 12, 8, 17, 0, tzinfo=dt.timezone.utc)
    primary = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)
    family = SpeakerIdentity(username="sister", display_name="Sister", is_primary=False, is_family=True)

    # Seed real verifiable targets across all 6 reference types.
    open_thread(
        thread_id="thread-live-open",
        text="Open question on carryover hygiene.",
        user="sofia",
        library_dir=ws["library_dir"],
        archive_dir=ws["archive_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        now_utc=t0,
    )
    open_thread(
        thread_id="thread-closed-one",
        text="Temporary thread to close.",
        user="sofia",
        library_dir=ws["library_dir"],
        archive_dir=ws["archive_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        now_utc=t0,
    )
    close_thread(
        thread_id="thread-closed-one",
        resolution="resolved",
        reason="Finished already.",
        library_dir=ws["library_dir"],
        archive_dir=ws["archive_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        now_utc=t0,
    )
    # Seed a claim inside people/sofia.json and a duplicate bare id in interests.json to test ambiguity.
    (ws["library_dir"] / "people").mkdir(parents=True, exist_ok=True)
    (ws["library_dir"] / "people" / "sofia.json").write_text(
        json.dumps(
            {
                "id": "people/sofia",
                "title": "Sofia",
                "summary": "Notes on Sofia.",
                "claims": [
                    {
                        "id": "sof-01",
                        "text": "Sofia thesis due 2026-12-10.",
                        "evidence": "TOLD",
                        "status": "active",
                        "date": "2026-12-08",
                    },
                    {
                        "id": "dup-01",
                        "text": "Ambiguous bare id in people/sofia.",
                        "evidence": "TOLD",
                        "status": "active",
                        "date": "2026-12-08",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    (ws["library_dir"] / "interests.json").write_text(
        json.dumps(
            {
                "id": "interests",
                "title": "Interests",
                "summary": "Companion interests.",
                "claims": [
                    {
                        "id": "dup-01",
                        "text": "Ambiguous bare id in interests.",
                        "evidence": "MEASURED",
                        "status": "active",
                        "date": "2026-12-08",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    sug_open = file_suggestion(
        title="Open suggestion",
        suggestion="Track carryover metrics.",
        rationale="Useful.",
        suggestions_dir=ws["suggestions_dir"],
        now_utc=t0,
    )
    sug_declined = file_suggestion(
        title="Declined suggestion",
        suggestion="Something declined.",
        rationale="Test.",
        suggestions_dir=ws["suggestions_dir"],
        now_utc=t0,
    )
    respond_to_suggestion(
        sug_declined["suggestion_id"],
        status="declined",
        response_text="Not doing this.",
        suggestions_dir=ws["suggestions_dir"],
    )

    knock_pending = schedule_knock(
        in_duration="2h",
        rationale="Check in on thesis.",
        knocks_path=ws["knocks_path"],
        turns_db_path=ws["turns_db"],
        library_dir=ws["library_dir"],
        now_utc=t0,
    )
    knock_cancelled = schedule_knock(
        in_duration="3h",
        rationale="To cancel.",
        knocks_path=ws["knocks_path"],
        turns_db_path=ws["turns_db"],
        library_dir=ws["library_dir"],
        now_utc=t0,
    )
    cancel_scheduled_knock(
        knock_cancelled["knock_id"],
        cancel_reason="No longer needed.",
        knocks_path=ws["knocks_path"],
        now_utc=t0,
    )

    letter_sent = queue_outbound_letter(
        recipient="Azoth",
        subject="Reply",
        body="Sent the letter cleanly.",
        mailbox_dir=ws["mailbox_dir"],
        now_utc=t0,
    )
    letter_withdrawn = queue_outbound_letter(
        recipient="Azoth",
        subject="Draft",
        body="Changed my mind.",
        mailbox_dir=ws["mailbox_dir"],
        now_utc=t0,
    )
    withdraw_outbound_letter(
        letter_withdrawn["letter_id"],
        "Withdrawn before delivery.",
        mailbox_dir=ws["mailbox_dir"],
        now_utc=t0,
    )

    tcon = open_turns_db(ws["turns_db"])
    try:
        sess = create_session(tcon, title="Primary", owner_username="sofia")
        done_turn = create_turn(
            tcon,
            session_id=sess["session_id"],
            role="assistant",
            status="done",
            content="Delivered in turn.",
        )
        active_turn = create_turn(
            tcon,
            session_id=sess["session_id"],
            role="assistant",
            status="running",
        )
    finally:
        tcon.close()

    # Seed pad entries and test refusal cases first.
    add_carryover_thought("Letter owed to Azoth.", thought_id="pad_letter", carryover_path=ws["carryover_path"], archive_dir=ws["archive_dir"], now_utc=t0)
    add_carryover_thought("Track open thesis reminder.", thought_id="pad_open", carryover_path=ws["carryover_path"], archive_dir=ws["archive_dir"], now_utc=t0)
    add_carryover_thought("No longer relevant thought.", thought_id="pad_drop", carryover_path=ws["carryover_path"], archive_dir=ws["archive_dir"], now_utc=t0)

    common_kwargs: dict[str, Any] = {
        "carryover_path": ws["carryover_path"],
        "archive_dir": ws["archive_dir"],
        "library_dir": ws["library_dir"],
        "suggestions_dir": ws["suggestions_dir"],
        "scheduled_knocks_path": ws["knocks_path"],
        "mailbox_dir": ws["mailbox_dir"],
        "turns_db_path": ws["turns_db"],
        "active_turn_id": active_turn["turn_id"],
        "speaker": primary,
        "now_utc": t0 + dt.timedelta(minutes=5),
    }

    # Family/non-primary speaker is hard-refused (preserves AGENTS.md §4 primary-only carryover boundary).
    with pytest.raises(PermissionError):
        resolve_carryover_thought(
            "pad_letter",
            outcome="dropped",
            note="Trying from family session.",
            **{**common_kwargs, "speaker": family},
        )

    # `done` rejects missing ref, rejects `thread`, rejects withdrawn outbox, rejects cancelled knock.
    with pytest.raises(ValueError, match="requires a verified reference"):
        resolve_carryover_thought("pad_letter", outcome="done", note="Sent it.", **common_kwargs)
    with pytest.raises(ValueError, match="outcome='done' only accepts"):
        resolve_carryover_thought(
            "pad_letter", outcome="done", note="Moved to thread.", ref_type="thread", ref_id="thread-live-open", **common_kwargs
        )
    with pytest.raises(ValueError, match="withdrawn"):
        resolve_carryover_thought(
            "pad_letter", outcome="done", note="Withdrawn.", ref_type="mailbox", ref_id=letter_withdrawn["letter_id"], **common_kwargs
        )
    with pytest.raises(ValueError, match="cancelled"):
        resolve_carryover_thought(
            "pad_letter", outcome="done", note="Cancelled.", ref_type="knock", ref_id=knock_cancelled["knock_id"], **common_kwargs
        )

    # `promoted` rejects mailbox/turn, rejects closed thread, rejects declined suggestion, rejects ambiguous bare claim.
    with pytest.raises(ValueError, match="open containers"):
        resolve_carryover_thought(
            "pad_open", outcome="promoted", note="Letter.", ref_type="mailbox", ref_id=letter_sent["letter_id"], **common_kwargs
        )
    with pytest.raises(ValueError, match="does not exist"):
        resolve_carryover_thought(
            "pad_open", outcome="promoted", note="Closed thread.", ref_type="thread", ref_id="thread-closed-one", **common_kwargs
        )
    with pytest.raises(ValueError, match="open or acknowledged"):
        resolve_carryover_thought(
            "pad_open", outcome="promoted", note="Declined sug.", ref_type="suggestion", ref_id=sug_declined["suggestion_id"], **common_kwargs
        )
    with pytest.raises(ValueError, match="multiple blocks"):
        resolve_carryover_thought(
            "pad_open", outcome="promoted", note="Dup claim.", ref_type="claim", ref_id="dup-01", **common_kwargs
        )

    # `dropped` requires non-empty note and rejects bogus optional ref.
    with pytest.raises(ValueError, match="non-empty 'note'"):
        resolve_carryover_thought("pad_drop", outcome="dropped", note="   ", **common_kwargs)
    with pytest.raises(ValueError, match="not found"):
        resolve_carryover_thought(
            "pad_drop", outcome="dropped", note="Bogus ref.", ref_type="mailbox", ref_id="out_deadbeef1234", **common_kwargs
        )

    # All 3 items MUST still be untouched on disk after every rejected call.
    assert len(load_carryover_items(ws["carryover_path"])) == 3

    # 1. `done` with real mailbox letter succeeds + writes backward-compatible receipt.
    r_done = resolve_carryover_thought(
        "pad_letter",
        outcome="done",
        note="Queued reply in outbox.",
        ref_type="mailbox",
        ref_id=letter_sent["letter_id"],
        **common_kwargs,
    )
    assert r_done["status"] == "resolved"
    assert r_done["ref_type"] == "mailbox"
    assert r_done["ref_id"] == letter_sent["letter_id"]
    ann = annotate_tool_result("resolve_carryover_thought", {}, r_done)
    assert ann["outcome_state"] == "SUCCEEDED AND WROTE"
    assert f"mailbox:{letter_sent['letter_id']}" in ann["result_line"]

    # 2. `promoted` with unambiguous bare claim id canonicalizes to `people/sofia:sof-01`.
    r_prom = resolve_carryover_thought(
        "pad_open",
        outcome="promoted",
        note="Moved to Sofia's person card.",
        ref_type="claim",
        ref_id="sof-01",
        **common_kwargs,
    )
    assert r_prom["ref_type"] == "claim"
    assert r_prom["ref_id"] == "people/sofia:sof-01"

    # 3. `dropped` with no ref succeeds honestly.
    r_drop = resolve_carryover_thought(
        "pad_drop",
        outcome="dropped",
        note="Stopped carrying this; no longer worth a slot.",
        **common_kwargs,
    )
    assert r_drop["ref_type"] == ""
    assert r_drop["ref_id"] == ""
    assert r_drop["active_count"] == 0

    # 4. Also verify `done` with `turn` ("current"), `promoted` with active `thread`, `suggestion`, and pending `knock`.
    add_carryover_thought("In-turn completion.", thought_id="pad_turn", carryover_path=ws["carryover_path"], archive_dir=ws["archive_dir"], now_utc=t0)
    r_turn = resolve_carryover_thought(
        "pad_turn",
        outcome="done",
        note="Answered directly in this turn.",
        ref_type="turn",
        ref_id="current",
        **common_kwargs,
    )
    assert r_turn["ref_id"] == active_turn["turn_id"]

    add_carryover_thought("Promote to thread.", thought_id="pad_thr", carryover_path=ws["carryover_path"], archive_dir=ws["archive_dir"], now_utc=t0)
    r_thr = resolve_carryover_thought(
        "pad_thr",
        outcome="promoted",
        note="Active thread holds it.",
        ref_type="thread",
        ref_id="thread-live-open",
        **common_kwargs,
    )
    assert r_thr["ref_id"] == "thread-live-open"

    add_carryover_thought("Promote to suggestion.", thought_id="pad_sug", carryover_path=ws["carryover_path"], archive_dir=ws["archive_dir"], now_utc=t0)
    r_sug = resolve_carryover_thought(
        "pad_sug",
        outcome="promoted",
        note="Filed suggestion.",
        ref_type="suggestion",
        ref_id=sug_open["suggestion_id"],
        **common_kwargs,
    )
    assert r_sug["ref_id"] == sug_open["suggestion_id"]

    add_carryover_thought("Promote to knock.", thought_id="pad_knk", carryover_path=ws["carryover_path"], archive_dir=ws["archive_dir"], now_utc=t0)
    r_knk = resolve_carryover_thought(
        "pad_knk",
        outcome="promoted",
        note="Scheduled knock owns the timing.",
        ref_type="knock",
        ref_id=knock_pending["knock_id"],
        **common_kwargs,
    )
    assert r_knk["ref_id"] == knock_pending["knock_id"]

    # Verify backward-compatible archive receipts + search_archive recoverability.
    entries = load_carryover_archive_entries(archive_dir=ws["archive_dir"])
    assert len(entries) == 7
    first = entries[0]
    assert first["source_block"] == "carryover"
    assert first["evicted_id"] == "pad_letter"
    assert first["evicted_text"] == "Letter owed to Azoth."
    assert first["evict_reason"] == "Queued reply in outbox."
    assert first["resolution_outcome"] == "done"
    assert first["resolution_ref_type"] == "mailbox"
    assert first["resolution_ref_id"] == letter_sent["letter_id"]
    assert first["resolved_by"] == "waking"
    arch_res = search_archive(
        "Letter owed to Azoth",
        turns_db_path=ws["turns_db"],
        archive_dir=ws["archive_dir"],
        include_archive_files=True,
    )
    assert arch_res["matches"]


def test_waking_turn_folded_resolved_line_and_taint_block(tmp_path: Path) -> None:
    ws = _setup_ws(tmp_path)
    t0 = dt.datetime(2026, 12, 8, 17, 20, tzinfo=dt.timezone.utc)
    t1 = t0 + dt.timedelta(minutes=5)
    t2 = t0 + dt.timedelta(minutes=10)
    clock = [t0]

    add_carryover_thought(
        "Deliver the reply in waking chat.",
        thought_id="pad_active_1",
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 - dt.timedelta(hours=1),
    )

    tcon = open_turns_db(ws["turns_db"])
    try:
        sess = create_session(tcon, title="Primary", owner_username="sofia")
        create_turn(
            tcon,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Let's close that carryover item.",
        )
        a1 = create_turn(
            tcon,
            session_id=sess["session_id"],
            role="assistant",
            status="running",
        )
    finally:
        tcon.close()

    # Turn 1: primary resolves `pad_active_1` as `done` via `turn:current` -> pad becomes 0/3.
    llm1 = _ScriptedTurnLLM(
        [
            [
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="tc_res_1",
                            name="resolve_carryover_thought",
                            arguments={
                                "thought_id": "pad_active_1",
                                "outcome": "done",
                                "note": "Delivered plainly in this waking turn.",
                                "ref_type": "turn",
                                "ref_id": "current",
                            },
                        ),
                    ),
                ),
            ],
            [
                StreamChunk(
                    "text",
                    "<shadow>Resolved the stale pad entry with this turn id.</shadow>\n"
                    "opened: neutral\nDone and retired.\n"
                    "<emotion>neutral | clear</emotion>",
                ),
                StreamChunk("done"),
            ],
        ]
    )
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=a1["turn_id"],
            tier_id="cheap",
            client=llm1,
            models_cfg=_models_cfg(),
            companion_cfg_path=ws["companion_cfg_path"],
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            suggestions_dir=ws["suggestions_dir"],
            scheduled_knocks_path=ws["knocks_path"],
            mailbox_dir=ws["mailbox_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            switches_dir=ws["switches_dir"],
            now_fn=lambda: clock[0],
        )
    )
    assert "resolve_carryover_thought" in llm1.stream_calls[0]["tool_names"]
    assert load_carryover_items(ws["carryover_path"]) == []

    # Turn 2: pad is 0/3, YET the folded line appears once showing the resolution by type!
    clock[0] = t1
    tcon = open_turns_db(ws["turns_db"])
    try:
        create_turn(
            tcon,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Next beat.",
        )
        a2 = create_turn(
            tcon,
            session_id=sess["session_id"],
            role="assistant",
            status="running",
        )
    finally:
        tcon.close()

    llm2 = _ScriptedTurnLLM(
        [
            [
                StreamChunk(
                    "text",
                    "<shadow>Saw the folded resolution line.</shadow>\n"
                    "opened: neutral\nNoted.\n"
                    "<emotion>neutral | steady</emotion>",
                ),
                StreamChunk("done"),
            ]
        ]
    )
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=a2["turn_id"],
            tier_id="cheap",
            client=llm2,
            models_cfg=_models_cfg(),
            companion_cfg_path=ws["companion_cfg_path"],
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            suggestions_dir=ws["suggestions_dir"],
            scheduled_knocks_path=ws["knocks_path"],
            mailbox_dir=ws["mailbox_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            switches_dir=ws["switches_dir"],
            now_fn=lambda: clock[0],
        )
    )
    turn2_user_block = str(llm2.stream_calls[0]["messages"][-1]["content"])
    assert "=== LIVE CARRYOVER PAD (TIER 1, CAP: 0/3) ===" in turn2_user_block
    assert f"Resolved since previous turn: pad_active_1 (done via turn:{a1['turn_id']} [turn ref])" in turn2_user_block

    # Turn 3: folded line MUST disappear (already visible on Turn 2).
    clock[0] = t2
    tcon = open_turns_db(ws["turns_db"])
    try:
        create_turn(
            tcon,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Third beat.",
        )
        a3 = create_turn(
            tcon,
            session_id=sess["session_id"],
            role="assistant",
            status="running",
        )
    finally:
        tcon.close()

    llm3 = _ScriptedTurnLLM(
        [
            [
                StreamChunk(
                    "text",
                    "<shadow>Clean turn.</shadow>\nopened: neutral\nQuiet.\n<emotion>neutral | steady</emotion>",
                ),
                StreamChunk("done"),
            ]
        ]
    )
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=a3["turn_id"],
            tier_id="cheap",
            client=llm3,
            models_cfg=_models_cfg(),
            companion_cfg_path=ws["companion_cfg_path"],
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            suggestions_dir=ws["suggestions_dir"],
            scheduled_knocks_path=ws["knocks_path"],
            mailbox_dir=ws["mailbox_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            switches_dir=ws["switches_dir"],
            now_fn=lambda: clock[0],
        )
    )
    turn3_user_block = str(llm3.stream_calls[0]["messages"][-1]["content"])
    assert "Resolved since previous turn:" not in turn3_user_block

    # Non-primary guest/family session MUST NOT mount resolve_carryover_thought.
    guest_speaker = SpeakerIdentity(username="visitor", display_name="Visitor", is_primary=False, is_family=True)
    tcon = open_turns_db(ws["turns_db"])
    try:
        gsess = create_session(tcon, title="Family", owner_username="visitor")
        create_turn(
            tcon,
            session_id=gsess["session_id"],
            role="user",
            status="done",
            content="Hi there.",
        )
        ga = create_turn(
            tcon,
            session_id=gsess["session_id"],
            role="assistant",
            status="running",
        )
    finally:
        tcon.close()
    llm_guest = _ScriptedTurnLLM(
        [
            [
                StreamChunk(
                    "text",
                    "<shadow>Family chat.</shadow>\nopened: neutral\nHello.\n<emotion>neutral | polite</emotion>",
                ),
                StreamChunk("done"),
            ]
        ]
    )
    list(
        run_turn(
            session_id=gsess["session_id"],
            turn_id=ga["turn_id"],
            tier_id="cheap",
            speaker=guest_speaker,
            client=llm_guest,
            models_cfg=_models_cfg(),
            companion_cfg_path=ws["companion_cfg_path"],
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            suggestions_dir=ws["suggestions_dir"],
            scheduled_knocks_path=ws["knocks_path"],
            mailbox_dir=ws["mailbox_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            switches_dir=ws["switches_dir"],
            now_fn=lambda: clock[0],
        )
    )
    assert "resolve_carryover_thought" not in llm_guest.stream_calls[0]["tool_names"]


def test_idle_evidence_requirement_and_stall_flag_rendering(tmp_path: Path) -> None:
    ws = _setup_ws(tmp_path)
    t0 = dt.datetime(2026, 12, 8, 12, 0, tzinfo=dt.timezone.utc)
    add_carryover_thought(
        "Initial draft about Azoth letter.",
        thought_id="pad_stall_1",
        evidence="checked threads.json; open (waking turns unchecked)",
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0,
    )

    # Sink validator rejects idle carryover add/touch without `evidence`.
    ok_missing, err_missing = validate_write_sink_payload(
        "idle_thoughts_inward",
        "carryover",
        {"operation": "add", "text": "Something without evidence."},
    )
    assert ok_missing is False
    assert "evidence" in err_missing.lower()

    # In run_idle_thoughts: missing evidence triggers validation retry and succeeds on attempt 2.
    idle_llm = _ScriptedCompleteLLM(
        [
            CompletionResult(
                content=json.dumps(
                    {
                        "decision": "carryover",
                        "operation": "touch",
                        "thought_id": "pad_stall_1",
                        "text": "Still describing the letter without sending it.",
                        "material_change": False,
                    }
                ),
                tool_calls=(),
                chip_id="cheap",
                model="deepseek-chat",
                endpoint="https://api.deepseek.com/chat/completions",
                prompt_tokens=80,
                completion_tokens=20,
            ),
            CompletionResult(
                content=json.dumps(
                    {
                        "decision": "carryover",
                        "operation": "touch",
                        "thought_id": "pad_stall_1",
                        "text": "Still describing the letter without sending it.",
                        "evidence": "checked threads.json + archive; waking turns unchecked",
                        "material_change": False,
                    }
                ),
                tool_calls=(),
                chip_id="cheap",
                model="deepseek-chat",
                endpoint="https://api.deepseek.com/chat/completions",
                prompt_tokens=110,
                completion_tokens=25,
            ),
        ]
    )
    res1 = run_idle_thoughts(
        trigger="pulse",
        client=idle_llm,
        models_cfg=_models_cfg(),
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        shelf_dir=ws["shelf_dir"],
        library_dir=ws["library_dir"],
        archive_dir=ws["archive_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        diary_dir=ws["diary_dir"],
        carryover_path=ws["carryover_path"],
        stats_dir=ws["stats_dir"],
        logs_dir=ws["logs_dir"],
        now_fn=lambda: t0 + dt.timedelta(hours=1),
    )
    assert res1.ran is True
    assert res1.llm_calls == 2
    items_after_1 = load_carryover_items(ws["carryover_path"])
    assert items_after_1[0]["touch_count"] == 1
    assert items_after_1[0]["stall_touch_count"] == 1
    assert items_after_1[0]["stalled"] is False

    # Second touch without material change -> flips `stalled = True` and renders `stalled` in pad block!
    t2_out = touch_carryover_thought(
        "pad_stall_1",
        "Second re-description of the exact same unsent letter.",
        evidence="checked threads.json + archive; waking turns unchecked",
        material_change=False,
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=2),
    )
    assert t2_out["touch_count"] == 2
    assert t2_out["stall_touch_count"] == 2
    assert t2_out["stalled"] is True

    rendered = render_carryover_pad_for_prompt(ws["carryover_path"])
    assert "| stalled" in rendered
    assert "(checked: checked threads.json + archive; waking turns unchecked)" in rendered

    # Genuine material change resets `stalled` back to False.
    t3_out = touch_carryover_thought(
        "pad_stall_1",
        "New scope: after Azoth's reply, examine whether belief registration needs a monthly diff.",
        evidence="checked mailbox/inbox/in_999.json; new angle opened",
        material_change=True,
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=3),
    )
    assert t3_out["touch_count"] == 3
    assert t3_out["stall_touch_count"] == 0
    assert t3_out["stalled"] is False


def test_carryover_untouched_evictions_metric_and_telemetry_stream(tmp_path: Path) -> None:
    ws = _setup_ws(tmp_path)
    t0 = dt.datetime(2026, 12, 8, 10, 0, tzinfo=dt.timezone.utc)

    # Seed 3 items; touch pad_b once; leave pad_a untouched; displace both to verify untouched vs touched eviction.
    add_carryover_thought("Untouched pad A prose secret.", thought_id="pad_a", carryover_path=ws["carryover_path"], archive_dir=ws["archive_dir"], now_utc=t0)
    add_carryover_thought("Touched pad B prose.", thought_id="pad_b", carryover_path=ws["carryover_path"], archive_dir=ws["archive_dir"], now_utc=t0)
    add_carryover_thought("Active pad C prose.", thought_id="pad_c", carryover_path=ws["carryover_path"], archive_dir=ws["archive_dir"], now_utc=t0)

    touch_carryover_thought(
        "pad_b",
        "Refined pad B prose.",
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=1),
    )
    # Displace untouched pad_a -> untouched_evictions = 1
    add_carryover_thought(
        "Pad D replaces A.",
        thought_id="pad_d",
        evict_id="pad_a",
        evict_reason="making room for D",
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=2),
    )
    # Displace touched pad_b -> displaced_evictions = 2, untouched_evictions stays 1!
    add_carryover_thought(
        "Pad E replaces B.",
        thought_id="pad_e",
        evict_id="pad_b",
        evict_reason="making room for E",
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=3),
    )
    # Waking resolve pad_c as dropped -> waking_resolutions = 1
    resolve_carryover_thought(
        "pad_c",
        outcome="dropped",
        note="Stopped carrying C.",
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=4),
    )
    # Idle drop pad_d -> idle_drops = 1
    drop_carryover_thought(
        "pad_d",
        evict_reason="Idle cleanup.",
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=5),
    )

    metrics = summarize_carryover_metrics(
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=6),
    )
    assert metrics["active_count"] == 1
    assert metrics["cap"] == 3
    assert metrics["all_time"]["touches"] == 1
    assert metrics["all_time"]["displaced_evictions"] == 2
    assert metrics["all_time"]["untouched_evictions"] == 1
    assert metrics["all_time"]["waking_resolutions"] == 1
    assert metrics["all_time"]["by_resolution_outcome"]["dropped"] == 1
    assert metrics["all_time"]["idle_drops"] == 1

    tool_out = read_telemetry_summary(
        stream="carryover",
        stats_dir=ws["stats_dir"],
        logs_dir=ws["logs_dir"],
        now_utc=t0 + dt.timedelta(hours=6),
    )
    assert tool_out["ok"] is True
    assert tool_out["stream"] == "carryover"
    assert tool_out["summary"]["all_time"]["untouched_evictions"] == 1
    # Zero raw carryover text prose leaked through read_telemetry_summary!
    serialized = json.dumps(tool_out)
    assert "Untouched pad A prose secret." not in serialized
    assert "Refined pad B prose." not in serialized


def test_resolve_carryover_thought_blocked_on_tainted_turn() -> None:
    from companion.security.untrusted import TurnTaintState, load_security_config

    taint = TurnTaintState()
    taint.mark_tainted("https://example.com/untrusted")
    cfg = load_security_config(None)
    action, reason = taint.check_tool_write(
        "resolve_carryover_thought",
        {"thought_id": "pad_1", "outcome": "dropped", "note": "Injected."},
        cfg,
    )
    assert action == "block"
    assert "tainted" in reason.lower() or "blocked" in reason.lower()


def test_carryover_kind_retires_when_note_and_stalled_pathology_metrics(tmp_path: Path) -> None:
    """sug_75ee2df19833: closed kind enum, retires_when_note rendering, and kind/retires/stalled metrics."""
    ws = _setup_ws(tmp_path)
    t0 = dt.datetime(2026, 12, 12, 12, 0, 0, tzinfo=dt.timezone.utc)

    with pytest.raises(ValueError, match="invalid carryover 'kind'"):
        add_carryover_thought(
            "Invalid kind test.",
            kind="obligation",
            carryover_path=ws["carryover_path"],
            archive_dir=ws["archive_dir"],
            now_utc=t0,
        )

    add_carryover_thought(
        "Owe Morgana a reply on store v1.",
        thought_id="pad_debt",
        kind="debt",
        retires_when_note="Retires once letter is queued in outbox.",
        evidence="checked outbox; no reply yet",
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0,
    )
    add_carryover_thought(
        "Probe whether Portuguese cue hits clear threshold.",
        thought_id="pad_test",
        kind="test",
        retires_when_note="Retires after 3-sentence Portuguese sample runs.",
        evidence="checked cue_index",
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(minutes=5),
    )
    add_carryover_thought(
        "Unclassified legacy-style thought.",
        thought_id="pad_plain",
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(minutes=10),
    )

    rendered = render_carryover_pad_for_prompt(ws["carryover_path"])
    assert "[pad_debt | debt | 2026-12-12T12:00:00Z]" in rendered
    assert "(retires when: Retires once letter is queued in outbox.)" in rendered
    assert "[pad_test | test | 2026-12-12T12:05:00Z]" in rendered
    assert "[pad_plain | 2026-12-12T12:10:00Z]" in rendered

    # Stall pad_debt via 2 non-material touches, then resolve it -> counts as stalled_resolutions!
    touch_carryover_thought(
        "pad_debt",
        "Owe Morgana a reply on store v1.",
        evidence="checked outbox again",
        material_change=False,
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=1),
    )
    t_stalled = touch_carryover_thought(
        "pad_debt",
        "Owe Morgana a reply on store v1.",
        evidence="still unchecked",
        material_change=False,
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=2),
    )
    assert t_stalled["stalled"] is True
    assert t_stalled["kind"] == "debt"
    assert t_stalled["retires_when_note"] == "Retires once letter is queued in outbox."

    resolve_carryover_thought(
        "pad_debt",
        outcome="dropped",
        note="Handled directly in conversation.",
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=3),
    )

    # Stall pad_test too, then displace/evict it -> counts as stalled_evictions!
    touch_carryover_thought(
        "pad_test",
        "Probe whether Portuguese cue hits clear threshold.",
        material_change=False,
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=3, minutes=10),
    )
    touch_carryover_thought(
        "pad_test",
        "Probe whether Portuguese cue hits clear threshold.",
        material_change=False,
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=3, minutes=20),
    )
    add_carryover_thought(
        "New decision item filling slot 3.",
        thought_id="pad_dec",
        kind="decision",
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=4),
    )
    add_carryover_thought(
        "Claim displacing stalled pad_test.",
        thought_id="pad_claim",
        kind="claim",
        evict_id="pad_test",
        evict_reason="Displaced after stalling.",
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=5),
    )

    metrics = summarize_carryover_metrics(
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0 + dt.timedelta(hours=6),
    )
    at = metrics["all_time"]
    assert at["terminal_events"] == 2
    assert at["kind_filled_count"] == 2
    assert at["kind_filled_rate"] == 1.0
    assert at["by_kind"]["debt"] == 1
    assert at["by_kind"]["test"] == 1
    assert at["retires_when_note_outcomes"]["with_note"]["waking_resolutions"] == 1
    assert at["retires_when_note_outcomes"]["with_note"]["displaced_evictions"] == 1
    assert at["stalled_pathology"]["stalled_resolutions"] == 1
    assert at["stalled_pathology"]["stalled_evictions"] == 1
    assert metrics["active_kind_filled_count"] == 2
