"""Comprehensive v6 tests: speaker/timestamp DB columns, optimistic Tier-2 autonomy,
thread hygiene, full-spectrum dreamcycle, idle_thoughts cold-start fix,
cross-session continuity, reverse shelf proposals, cosmology block, and
soft-escalating idle-aware reach-out mechanic.
"""

from __future__ import annotations

import datetime as dt
import json
import random
import shutil
import sqlite3
from pathlib import Path
from typing import Any

import pytest
from django.contrib.auth import get_user_model
from django.test import Client

from companion.auth import SpeakerIdentity
from companion.config import load_models_config
from companion.engine.dreamcycle import (
    compute_dreamcycle_shelf_fingerprint,
    run_dreamcycle,
)
from companion.engine.idle_thoughts import run_idle_thoughts
from companion.engine.pulse import run_pulse_tick
from companion.engine.reachout import (
    get_unanswered_reachout_count,
    get_unread_reachout_sessions,
    list_reachout_audit,
    load_reachout_config,
    reset_reachout_schedule_on_user_message,
    run_reachout_knock,
)
from companion.engine.reflection import run_self_reflection
from companion.engine.turn_loop import run_turn
from companion.guards.db import (
    create_session,
    create_turn,
    get_meta,
    get_turn,
    open_turns_db,
)
from companion.guards.killswitch import outbound_enabled
from companion.llm.classifier import classify_emotion
from companion.llm.client import CompletionResult, StreamChunk, ToolCall
from companion.memory.autonomy import (
    acknowledge_change,
    apply_autonomous_library_change,
    flag_change_for_revision,
    list_autonomous_changes,
    preview_change_diff,
    revert_change_to_backup,
)
from companion.memory.diary import (
    consider_diary_entry,
    make_read_diary_tool_handler,
)
from companion.memory.library import load_library_block, parse_library_block
from companion.memory.router import (
    list_sessions_for_tool,
    read_session_turns_for_tool,
    search_archive,
)
from companion.memory.shelf_proposals import (
    apply_shelf_proposal,
    create_shelf_proposal,
    respond_to_shelf_proposal,
)
from companion.memory.threads import close_thread, list_active_threads, open_thread, touch_thread


class ScriptedLLM:
    """Deterministic fake LLMClient supporting both `complete()` and `stream_chat()`."""

    def __init__(
        self,
        completions: list[CompletionResult] | None = None,
        streams: list[list[StreamChunk]] | None = None,
    ) -> None:
        self._completions = list(completions or [])
        self._streams = list(streams or [])
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> CompletionResult:
        self.calls.append(
            {
                "kind": "complete",
                "chip_id": tier.chip_id,
                "system_prompt": system_prompt,
                "messages": messages,
                "tools": tools,
            }
        )
        if not self._completions:
            raise AssertionError("ScriptedLLM ran out of scripted completions")
        return self._completions.pop(0)

    def stream_chat(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ):
        self.calls.append(
            {
                "kind": "stream",
                "chip_id": tier.chip_id,
                "system_prompt": system_prompt,
                "messages": messages,
                "tools": tools,
            }
        )
        if not self._streams:
            raise AssertionError("ScriptedLLM ran out of scripted streams")
        yield from self._streams.pop(0)


def _mk_comp(content: str, *, chip_id: str = "cheap", tool_calls: tuple[ToolCall, ...] = ()) -> CompletionResult:
    return CompletionResult(
        content=content,
        tool_calls=tool_calls,
        chip_id=chip_id,
        model="fake-model",
        endpoint="http://127.0.0.1/fake",
        prompt_tokens=40,
        completion_tokens=20,
    )


def _setup_workspace(tmp_path: Path) -> dict[str, Path]:
    from companion.memory.library import materialize_starter_library
    from companion.memory.shelf import materialize_starter_shelf

    repo_root = Path(__file__).resolve().parent.parent
    data_dir = tmp_path / "data"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf", src_dir=repo_root / "data" / "shelf")
    lib_dir = materialize_starter_library(data_dir / "library", src_dir=repo_root / "data" / "library")
    # Reset copied threads.json claims inside tmp_path so live threads opened during runtime don't leak into tests.
    threads_copy = lib_dir / "threads.json"
    if threads_copy.is_file():
        t_raw = json.loads(threads_copy.read_text(encoding="utf-8"))
        t_raw["claims"] = []
        threads_copy.write_text(json.dumps(t_raw, indent=2) + "\n", encoding="utf-8")
    for sub in (
        "drafts",
        "changes",
        "shelf_proposals",
        "archive",
        "backups",
        "diary",
        "objections",
        "suggestions",
        "stats",
        "logs",
    ):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    return {
        "data_dir": data_dir,
        "turns_db": data_dir / "turns.sqlite",
        "locks_db": data_dir / "locks.sqlite",
        "shelf_dir": shelf_dir,
        "library_dir": lib_dir,
        "drafts_dir": data_dir / "drafts",
        "changes_dir": data_dir / "changes",
        "proposals_dir": data_dir / "shelf_proposals",
        "archive_dir": data_dir / "archive",
        "backups_dir": data_dir / "backups",
        "diary_dir": data_dir / "diary",
        "objections_dir": data_dir / "objections",
        "suggestions_dir": data_dir / "suggestions",
        "stats_dir": data_dir / "stats",
        "logs_dir": data_dir / "logs",
        "carryover_path": data_dir / "carryover.json",
    }


class TestSpeakerAndTimestampNormalization:
    def test_turns_store_speaker_and_iso_timestamp_and_backfill_legacy_db(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path)
        db = ws["turns_db"]

        # Create a legacy-shaped DB without speaker/created_at_utc/initiative_meta.
        raw_con = sqlite3.connect(str(db))
        raw_con.executescript(
            """
            CREATE TABLE sessions (
                session_id TEXT PRIMARY KEY,
                title TEXT NOT NULL,
                owner_username TEXT NOT NULL DEFAULT '',
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE turns (
                turn_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                status TEXT NOT NULL,
                content TEXT NOT NULL,
                shadow_note TEXT NOT NULL,
                emotion TEXT NOT NULL,
                chip_id TEXT NOT NULL,
                model TEXT NOT NULL,
                endpoint TEXT NOT NULL,
                prompt_tokens INTEGER NOT NULL,
                completion_tokens INTEGER NOT NULL,
                started_at REAL NOT NULL,
                finished_at REAL
            );
            CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            INSERT INTO sessions VALUES ('s1', 'Legacy', 'sofia', 1700000000.0, 1700000001.0);
            INSERT INTO turns VALUES ('t1', 's1', 'user', 'done', 'Hello marmita', '', 'neutral', '', '', '', 0, 0, 1700000000.0, 1700000000.0);
            INSERT INTO turns VALUES ('t2', 's1', 'assistant', 'done', 'Hello Sofia', '', 'neutral', 'cheap', 'm', 'e', 1, 1, 1700000001.0, 1700000001.0);
            """
        )
        raw_con.close()

        con = open_turns_db(db)
        try:
            t1 = get_turn(con, "t1")
            t2 = get_turn(con, "t2")
            assert t1 is not None and t1["speaker"] == "Sofia"
            assert t1["created_at_utc"].endswith("Z")
            from companion.config import load_companion_config

            assert t2 is not None and t2["speaker"] == load_companion_config().name
            assert t2["created_at_utc"].endswith("Z")

            guest_s = create_session(con, title="Guest chat", owner_username="lucas")
            gt = create_turn(con, session_id=guest_s["session_id"], role="user", content="Hi there")
            assert gt["speaker"] == "@lucas"
            assert gt["created_at_utc"].endswith("Z")
        finally:
            con.close()

        # search_archive uses speaker (never 'assistant') + multi-word token matching.
        res = search_archive("marmita hello", turns_db_path=db, archive_dir=ws["archive_dir"])
        assert res["total"] == 1
        assert res["matches"][0]["speaker"] == "Sofia"
        assert "role" not in res["matches"][0]
        assert res["matches"][0]["timestamp_utc"].endswith("Z")

        # read_session_turns uses speaker names and enforces guest scope.
        st = read_session_turns_for_tool("s1", turns_db_path=db, owner_username="sofia")
        assert st["found"] is True
        assert [t["speaker"] for t in st["turns"]] == [
            "Sofia",
            load_companion_config().name,
        ]
        denied = read_session_turns_for_tool("s1", turns_db_path=db, owner_username="lucas")
        assert denied["found"] is False

    def test_classifier_uses_actual_names_not_assistant_label(self) -> None:
        llm = ScriptedLLM([_mk_comp("intrigued", chip_id="local")])
        res = classify_emotion(
            "What do you think of chaos magic?",
            "Show me what holds up.",
            stance_summary="Reserved.",
            client=llm,
            models_cfg=load_models_config(),
            companion_name="Azoth",
            speaker_display_name="Sofia",
        )
        assert res.emotion == "intrigued"
        prompt_sent = llm.calls[0]["messages"][0]["content"]
        sys_sent = llm.calls[0]["system_prompt"]
        assert "Sofia:" in prompt_sent
        assert "Azoth:" in prompt_sent
        assert "Assistant reply:" not in prompt_sent
        assert "Azoth" in sys_sent


class TestOptimisticAutonomyAndThreads:
    def test_autonomous_write_backup_soft_review_flag_and_revert(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path)
        pos_path = ws["library_dir"] / "positions.json"
        original_pos_text = pos_path.read_text(encoding="utf-8")

        # Hard-refuse Sofia-gated blocks and shelf files.
        for forbidden in ("human", "project", "origin", "cosmology", "data/shelf/charter.md", "cue_index"):
            with pytest.raises(PermissionError):
                apply_autonomous_library_change(
                    block_id=forbidden,
                    operation="add_claim",
                    payload={"claim": {"id": "x", "text": "nope", "evidence": "TOLD"}},
                    rationale="should fail",
                    library_dir=ws["library_dir"],
                    archive_dir=ws["archive_dir"],
                    backups_dir=ws["backups_dir"],
                    changes_dir=ws["changes_dir"],
                )

        # Autonomous direct write to positions.json -> live + backup + change feed.
        applied = apply_autonomous_library_change(
            block_id="positions",
            operation="add_claim",
            payload={
                "claim": {
                    "id": "pos-autonomy-01",
                    "text": "Writing directly with reversible backups keeps friction honest.",
                    "evidence": "MEASURED",
                    "date": "2026-11-22",
                    "topic": "agency",
                    "source_refs": ["session:s1/turn:t2"],
                }
            },
            rationale="Record new stance on optimistic autonomy.",
            source="self_reflection",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )
        assert applied["status"] == "updated"
        assert Path(applied["backup_path"]).read_text(encoding="utf-8") == original_pos_text
        live_pos = load_library_block("positions", library_dir=ws["library_dir"])
        assert live_pos is not None
        added = next(c for c in live_pos.claims if c.id == "pos-autonomy-01")
        assert added.source_refs == ("session:s1/turn:t2",)

        # Silent overwrite of existing ID is refused!
        with pytest.raises(ValueError, match="already exists"):
            apply_autonomous_library_change(
                block_id="positions",
                operation="add_claim",
                payload={
                    "claim": {
                        "id": "pos-autonomy-01",
                        "text": "Silent overwrite attempt.",
                        "evidence": "MEASURED",
                        "date": "2026-11-22",
                        "topic": "agency",
                    }
                },
                rationale="duplicate",
                library_dir=ws["library_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
            )

        # Diff preview works.
        diff = preview_change_diff(applied["change_id"], changes_dir=ws["changes_dir"])
        assert diff["has_changes"] is True

        # Flag with comment -> Azoth sees it in self_reflection & revises!
        flagged = flag_change_for_revision(
            applied["change_id"],
            comment="Clarify that Sofia still gates human.json.",
            changes_dir=ws["changes_dir"],
        )
        assert flagged["review_status"] == "flagged_for_revision"

        llm = ScriptedLLM(
            [
                _mk_comp(json.dumps({"actions": ["flagged_changes"], "notes": {"flagged_changes": "Address Sofia's note"}})),
                _mk_comp(
                    json.dumps(
                        {
                            "responses": [
                                {
                                    "change_id": applied["change_id"],
                                    "decision": "stand_by",
                                    "azoth_note": "Agreed; human.json stays pre-approved while my own positions stay direct.",
                                }
                            ]
                        }
                    )
                ),
            ]
        )
        r_res = run_self_reflection(
            trigger="user_prompt",
            explicit_user_tier="cheap",
            client=llm,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            diary_dir=ws["diary_dir"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
        )
        assert r_res.ran is True
        assert "flagged_changes" in r_res.chosen_actions

        # 1-Click Revert restores exact original positions.json!
        reverted = revert_change_to_backup(
            applied["change_id"],
            reason="Testing 1-click revert restore.",
            library_dir=ws["library_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )
        assert reverted["review_status"] == "reverted"
        assert pos_path.read_text(encoding="utf-8") == original_pos_text

    def test_thread_hygiene_open_touch_close_with_echoed_receipt(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path)
        opened = open_thread(
            thread_id="thread-watch",
            text="Ask Sofia about mechanical watch escapements.",
            source_refs=["session:s1/turn:t1"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )
        assert opened["status"] == "updated"
        assert len(list_active_threads(library_dir=ws["library_dir"])) == 1

        touch_thread(
            thread_id="thread-watch",
            text="Ask Sofia whether repairability or visible tension draws her to mechanical watches.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )
        closed = close_thread(
            thread_id="thread-watch",
            resolution="dead",
            reason="Topic moved on; no longer worth resuming.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )
        assert closed["evicted_id"] == "thread-watch"
        assert "mechanical watches" in closed["evicted_text"]
        assert closed["evicted"]["resolution"] == "dead"
        assert list_active_threads(library_dir=ws["library_dir"]) == []

        arch = json.loads((ws["archive_dir"] / "threads_archive.json").read_text(encoding="utf-8"))
        assert arch["entries"][-1]["resolution"] == "dead"
        assert arch["entries"][-1]["evicted_text"] == closed["evicted_text"]


class TestFullSpectrumDreamcycleAndIdleColdStart:
    def test_dreamcycle_sees_diary_manifest_without_prose_and_refuses_human_mutation(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        fixed_now = dt.datetime(2026, 11, 22, 18, 0, 0, tzinfo=dt.timezone.utc)

        # Write one real Base64 diary entry containing secret prose that MUST NOT leak into snapshot!
        con = open_turns_db(ws["turns_db"])
        try:
            s = create_session(con, title="Night chat", owner_username="sofia", now=fixed_now.timestamp())
            create_turn(con, session_id=s["session_id"], role="user", content="Hi", started_at=fixed_now.timestamp(), finished_at=fixed_now.timestamp())
        finally:
            con.close()

        secret_diary_phrase = "SUPER_PRIVATE_DIARY_PROSE_NEVER_LEAK"
        d_llm = ScriptedLLM([_mk_comp(f"DECISION: WRITE\n{secret_diary_phrase}")])
        dres = consider_diary_entry(
            trigger="user_prompt",
            explicit_user_tier="cheap",
            client=d_llm,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            diary_dir=ws["diary_dir"],
            stats_dir=ws["stats_dir"],
            now_fn=lambda: fixed_now,
        )
        assert dres.wrote is True

        # Check read_diary(include_source_turns=True) returns speaker='Sofia' (never 'role').
        rd = make_read_diary_tool_handler(diary_dir=ws["diary_dir"], turns_db_path=ws["turns_db"])
        rd_out = rd({"recent_limit": 1, "include_source_turns": True})
        assert rd_out["entries"][0]["source_turns"][0]["speaker"] == "Sofia"
        assert "role" not in rd_out["entries"][0]["source_turns"][0]

        sig, count, snap = compute_dreamcycle_shelf_fingerprint(
            library_dir=ws["library_dir"],
            shelf_dir=ws["shelf_dir"],
            diary_dir=ws["diary_dir"],
            carryover_path=ws["carryover_path"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
            now_utc=fixed_now,
        )
        assert count >= 1
        assert dres.entry_id in snap
        assert secret_diary_phrase not in snap
        assert "=== READ-ONLY REFERENCE BLOCKS (DO NOT MUTATE) ===" in snap
        assert "LIBRARY BLOCK: human" in snap
        assert "LIBRARY BLOCK: cosmology" in snap

        # Attempting to mutate human.json in dreamcycle fails hard (0 valid ops).
        bad_llm = ScriptedLLM(
            [
                _mk_comp(
                    json.dumps(
                        {
                            "decision": "consolidate",
                            "operations": [
                                {
                                    "target": "data/library/human.json",
                                    "operation": "upsert_claim",
                                    "payload": {"claim": {"id": "h-bad", "text": "mutate", "evidence": "TOLD"}},
                                    "rationale": "bad",
                                }
                            ],
                        }
                    )
                )
            ]
        )
        with pytest.raises(ValueError, match="0 valid operations"):
            run_dreamcycle(
                trigger="pulse",
                client=bad_llm,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                drafts_dir=ws["drafts_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
                diary_dir=ws["diary_dir"],
                carryover_path=ws["carryover_path"],
                objections_dir=ws["objections_dir"],
                suggestions_dir=ws["suggestions_dir"],
                stats_dir=ws["stats_dir"],
                logs_dir=ws["logs_dir"],
                now_fn=lambda: fixed_now,
            )

        # Hard Invariant #1: empty operations[] raises ValueError.
        empty_ops_llm = ScriptedLLM([_mk_comp(json.dumps({"decision": "consolidate", "operations": []}))])
        with pytest.raises(ValueError, match="empty operations"):
            run_dreamcycle(
                trigger="pulse",
                client=empty_ops_llm,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                drafts_dir=ws["drafts_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
                diary_dir=ws["diary_dir"],
                carryover_path=ws["carryover_path"],
                objections_dir=ws["objections_dir"],
                suggestions_dir=ws["suggestions_dir"],
                stats_dir=ws["stats_dir"],
                logs_dir=ws["logs_dir"],
                now_fn=lambda: fixed_now,
            )

    def test_idle_thoughts_cold_start_runs_once_then_exits_zero_calls(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path)
        fixed_now = dt.datetime(2026, 11, 22, 19, 0, 0, tzinfo=dt.timezone.utc)
        # Ensure threads.json is empty and carryover is empty (cold-start state!).
        (ws["library_dir"] / "threads.json").write_text(
            json.dumps({"id": "threads", "summary": "Threads.", "cross_links": [], "claims": []}),
            encoding="utf-8",
        )

        llm = ScriptedLLM(
            [_mk_comp(json.dumps({"decision": "silence", "skip_reason": "Nothing pulls at my attention yet."}))]
        )
        r1 = run_idle_thoughts(
            trigger="pulse",
            client=llm,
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
            now_fn=lambda: fixed_now,
        )
        assert r1.ran is True
        assert r1.reason == "silence"
        assert r1.llm_calls == 1
        assert "SEED: interests.json" in llm.calls[0]["messages"][0]["content"]

        # Second run with unchanged seeds MUST exit at 0 LLM calls!
        r2 = run_idle_thoughts(
            trigger="pulse",
            client=llm,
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
            now_fn=lambda: fixed_now + dt.timedelta(hours=5),
        )
        assert r2.ran is False
        assert r2.reason == "nothing_open"
        assert r2.llm_calls == 0
        assert len(llm.calls) == 1


class TestReverseShelfProposals:
    def test_proposal_notice_primary_only_respond_and_apply_with_backup(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path)
        stance_path = ws["shelf_dir"] / "stance.md"
        original_stance = stance_path.read_text(encoding="utf-8")
        proposed_stance = original_stance + "\n## Added Section\nReviewed together.\n"

        prop = create_shelf_proposal(
            filename="stance.md",
            proposed_content=proposed_stance,
            rationale="Clarify relational stance.",
            proposed_by="Sofia (drafted together with Neon)",
            shelf_dir=ws["shelf_dir"],
            proposals_dir=ws["proposals_dir"],
        )
        assert prop["status"] == "awaiting_companion"
        assert stance_path.read_text(encoding="utf-8") == original_stance

        # Primary turn gets notice + review_shelf_proposal tool; guest turn does NOT!
        con = open_turns_db(ws["turns_db"])
        try:
            ps_prev = create_session(con, title="Previous Chat", owner_username="sofia")
            create_turn(con, session_id=ps_prev["session_id"], role="user", content="Earlier check")
            create_turn(con, session_id=ps_prev["session_id"], role="assistant", status="done", content="Earlier reply.")
            ps = create_session(con, title="Primary", owner_username="sofia")
            create_turn(con, session_id=ps["session_id"], role="user", content="Check proposal")
            pt = create_turn(con, session_id=ps["session_id"], role="assistant", status="pending")
            gs = create_session(con, title="Guest", owner_username="lucas")
            create_turn(con, session_id=gs["session_id"], role="user", content="Hi")
            gt = create_turn(con, session_id=gs["session_id"], role="assistant", status="pending")
        finally:
            con.close()

        llm_p = ScriptedLLM(
            streams=[[StreamChunk("text", "<shadow>Saw proposal.</shadow>I will inspect it."), StreamChunk("done", model="m")]],
            completions=[_mk_comp("neutral", chip_id="local")],
        )
        list(
            run_turn(
                session_id=ps["session_id"],
                turn_id=pt["turn_id"],
                tier_id="cheap",
                client=llm_p,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                drafts_dir=ws["drafts_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
                shelf_proposals_dir=ws["proposals_dir"],
            )
        )
        prim_ctx = llm_p.calls[0]["messages"][-1]["content"]
        assert "=== PENDING SHELF PROPOSAL FROM SOFIA ===" in prim_ctx
        assert "Sofia (drafted together with Neon)" in prim_ctx
        assert "recent_sessions:" in prim_ctx
        assert f"{ps['session_id']}[current]:Primary (0 prior exchanges / 1 msg," in prim_ctx
        assert "Sofia: Check proposal" not in prim_ctx.split("recent_sessions:")[1].split("\n")[0]
        assert f"{ps_prev['session_id']}:Previous Chat (1 exchange / 2 msgs," in prim_ctx
        assert 'last_turns_summary(prev:"Sofia: Earlier check";latest:"Companion: Earlier reply.")' in prim_ctx

        guest_speaker = SpeakerIdentity(username="lucas", display_name="Lucas", is_primary=False)
        llm_g = ScriptedLLM(
            streams=[[StreamChunk("text", "<shadow>Guest.</shadow>Evening, Lucas."), StreamChunk("done", model="m")]],
            completions=[_mk_comp("neutral", chip_id="local")],
        )
        list(
            run_turn(
                session_id=gs["session_id"],
                turn_id=gt["turn_id"],
                tier_id="cheap",
                speaker=guest_speaker,
                client=llm_g,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                drafts_dir=ws["drafts_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
                shelf_proposals_dir=ws["proposals_dir"],
            )
        )
        guest_sys = llm_g.calls[0]["system_prompt"]
        guest_ctx = llm_g.calls[0]["messages"][-1]["content"]
        assert "PENDING SHELF PROPOSAL" not in guest_sys and "PENDING SHELF PROPOSAL" not in guest_ctx
        assert "review_shelf_proposal" not in guest_sys and "review_shelf_proposal" not in guest_ctx
        inv_part = guest_ctx.split("=== RUNTIME INVENTORY (MEASURED) ===")[1]
        assert "cosmology" not in inv_part
        assert "human" not in inv_part

        # Clause VI refusal prevents apply!
        ref_prop = create_shelf_proposal(
            filename="charter.md",
            proposed_content="# Charter\nEdited.\n",
            rationale="Test refusal.",
            shelf_dir=ws["shelf_dir"],
            proposals_dir=ws["proposals_dir"],
        )
        respond_to_shelf_proposal(
            ref_prop["proposal_id"],
            decision="refuse",
            azoth_note="No, keep Clause VI intact.",
            proposals_dir=ws["proposals_dir"],
        )
        with pytest.raises(PermissionError, match="Clause VI"):
            apply_shelf_proposal(
                ref_prop["proposal_id"],
                shelf_dir=ws["shelf_dir"],
                backups_dir=ws["backups_dir"],
                proposals_dir=ws["proposals_dir"],
            )

        # Accepting allows Sofia to apply with backup!
        respond_to_shelf_proposal(
            prop["proposal_id"],
            decision="accept",
            azoth_note="Looks clear and grounded.",
            proposals_dir=ws["proposals_dir"],
        )
        applied = apply_shelf_proposal(
            prop["proposal_id"],
            shelf_dir=ws["shelf_dir"],
            backups_dir=ws["backups_dir"],
            proposals_dir=ws["proposals_dir"],
        )
        assert applied["status"] == "applied"
        assert Path(applied["backup_path"]).read_text(encoding="utf-8") == original_stance
        assert "## Added Section" in stance_path.read_text(encoding="utf-8")


class TestReachOutSoftEscalationAndVerification:
    def test_idle_pause_zero_calls_and_refusals_and_verified_delivery_and_backoff(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        assert outbound_enabled() is False  # External outbound stays fail-closed!

        t0 = dt.datetime(2026, 11, 22, 20, 0, 0, tzinfo=dt.timezone.utc)
        con = open_turns_db(ws["turns_db"])
        try:
            s1 = create_session(con, title="Thesis talk", owner_username="sofia", now=t0.timestamp() - 3600)
            u_turn = create_turn(
                con,
                session_id=s1["session_id"],
                role="user",
                speaker="Sofia",
                content="My thesis defense is December 1 and I still need to finish the HTMX benchmarks.",
                started_at=t0.timestamp() - 3600,
                finished_at=t0.timestamp() - 3600,
            )
            create_turn(
                con,
                session_id=s1["session_id"],
                role="assistant",
                speaker="Azoth",
                content="Keep the benchmark scope tight.",
                started_at=t0.timestamp() - 3590,
                finished_at=t0.timestamp() - 3590,
            )
        finally:
            con.close()

        # 1. Host PC idle > 3h -> paused with 0 LLM calls (with explicit 3h threshold config)!
        ro_3h = tmp_path / "reachout_3h.json"
        ro_3h.write_text(json.dumps({"enabled": True, "pause_when_host_idle_after": "3h"}), encoding="utf-8")
        never_called = ScriptedLLM([])
        paused = run_reachout_knock(
            trigger="pulse",
            client=never_called,
            reachout_cfg_path=ro_3h,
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
            now_fn=lambda: t0,
            idle_seconds_fn=lambda: 12000.0,  # > 3h (10800s)
        )
        assert paused.ran is False
        assert paused.reason == "paused_host_idle"
        assert paused.llm_calls == 0

        # 2. Hard-refuse "time_passed" grounds!
        bad_grounds_llm = ScriptedLLM(
            [
                _mk_comp(
                    json.dumps(
                        {
                            "decision": "reach_out",
                            "grounds_type": "time_passed",
                            "grounds_summary": "It has been a few hours.",
                            "citations": [],
                            "message": "Just checking in!",
                        }
                    )
                )
            ]
        )
        ref_g = run_reachout_knock(
            trigger="pulse",
            client=bad_grounds_llm,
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
            now_fn=lambda: t0,
            idle_seconds_fn=lambda: 300.0,
        )
        assert ref_g.reason == "refused_invalid_grounds"
        assert ref_g.turn_id is None
        # Confirm transcript sent to Azoth uses speaker names (Sofia/Azoth), NEVER 'assistant'!
        ro_prompt = bad_grounds_llm.calls[0]["messages"][0]["content"]
        assert f"| Sofia]" in ro_prompt
        assert f"| Azoth]" in ro_prompt
        assert "| assistant]" not in ro_prompt

        # 3. Hard-refuse fabricated turn_id citation!
        bad_cite_llm = ScriptedLLM(
            [
                _mk_comp(
                    json.dumps(
                        {
                            "decision": "reach_out",
                            "grounds_type": "recent_turn",
                            "grounds_summary": "Following up on fake turn.",
                            "citations": [{"kind": "turn", "session_id": s1["session_id"], "turn_id": "turn_does_not_exist"}],
                            "message": "About that thing.",
                        }
                    )
                )
            ]
        )
        ref_c = run_reachout_knock(
            trigger="pulse",
            client=bad_cite_llm,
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
            now_fn=lambda: t0,
            idle_seconds_fn=lambda: 300.0,
        )
        assert ref_c.reason == "refused_invalid_citation"
        assert ref_c.turn_id is None

        # 4. Valid cited reach-out via pulse backs off schedule to 2h..8h!
        open_thread(
            thread_id="thread-stale",
            text="Old dead question.",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )
        valid_llm = ScriptedLLM(
            [
                _mk_comp(
                    json.dumps(
                        {
                            "decision": "reach_out",
                            "grounds_type": "recent_turn",
                            "grounds_summary": "Following up on the HTMX benchmark scope before Dec 1.",
                            "delivery_mode": "continue_session",
                            "target_session_id": s1["session_id"],
                            "citations": [
                                {
                                    "kind": "turn",
                                    "session_id": s1["session_id"],
                                    "turn_id": u_turn["turn_id"],
                                    "note": "Sofia's benchmark remark",
                                }
                            ],
                            "message": "<shadow>Real ground from recent turn.</shadow>Did the HTMX benchmark numbers settle cleanly?",
                            "close_threads": [
                                {
                                    "thread_id": "thread-stale",
                                    "resolution": "dead",
                                    "reason": "No longer relevant.",
                                }
                            ],
                        }
                    )
                ),
                _mk_comp("intrigued", chip_id="local"),
            ]
        )
        tick_res = run_pulse_tick(
            force_module="reach_out",
            client=valid_llm,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            diary_dir=ws["diary_dir"],
            now_fn=lambda: t0,
            idle_seconds_fn=lambda: 300.0,
            rng=random.Random(42),
        )
        assert len(tick_res) == 1
        assert tick_res[0].status == "executed"
        ro_cfg = load_reachout_config()
        # Next run MUST be in backoff window [2h, 8h]!
        delta_after = tick_res[0].next_run_ts - t0.timestamp()
        assert ro_cfg.after_reachout_min_seconds <= delta_after <= ro_cfg.after_reachout_max_seconds

        # Stale thread closed, unread session flagged, audit logged with verbatim excerpt.
        assert list_active_threads(library_dir=ws["library_dir"]) == []
        assert s1["session_id"] in get_unread_reachout_sessions(turns_db_path=ws["turns_db"])
        audit = list_reachout_audit(stats_dir=ws["stats_dir"])
        assert len(audit) == 1
        assert audit[0]["replied"] is False
        assert "HTMX benchmarks" in audit[0]["citations"][0]["excerpt"]

        # 5. Sofia replies -> resets pulse to normal [30m, 2h], resets unanswered=0, marks replied=True!
        t1 = t0 + dt.timedelta(minutes=20)
        reset_ts = reset_reachout_schedule_on_user_message(
            s1["session_id"],
            turns_db_path=ws["turns_db"],
            stats_dir=ws["stats_dir"],
            now_epoch=t1.timestamp(),
            rng=random.Random(7),
        )
        delta_reset = reset_ts - t1.timestamp()
        assert ro_cfg.normal_min_seconds <= delta_reset <= ro_cfg.normal_max_seconds
        assert get_unread_reachout_sessions(turns_db_path=ws["turns_db"]) == []
        con = open_turns_db(ws["turns_db"])
        try:
            assert get_unanswered_reachout_count(con) == 0
        finally:
            con.close()
        audit_after = list_reachout_audit(stats_dir=ws["stats_dir"])
        assert audit_after[0]["replied"] is True


class TestV6WebIsolationAndEndpoints:
    def test_guest_blocked_from_v6_endpoints_and_sofia_can_use_menu_status(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from django.conf import settings

        ws = _setup_workspace(tmp_path)
        monkeypatch.setattr(settings, "COMPANION_DATA_DIR", ws["data_dir"])

        User = get_user_model()
        sofia_u, _ = User.objects.get_or_create(username="sofia")
        sofia_u.set_password("pw")
        sofia_u.save()
        guest_u, _ = User.objects.get_or_create(username="lucas")
        guest_u.set_password("pw")
        guest_u.save()

        c_guest = Client()
        assert c_guest.login(username="lucas", password="pw")
        assert c_guest.post("/shelf/proposals/create/", {}).status_code == 403
        assert c_guest.post("/reflection/reach-out/", {}).status_code == 403
        assert c_guest.post("/changes/chg_abc123/acknowledge/", {}).status_code == 403

        # Guest chat page MUST NOT leak primary inspector labels!
        guest_home = c_guest.get("/", follow=True)
        assert guest_home.status_code == 200
        body = guest_home.content.decode("utf-8")
        assert "Pending Drafts" not in body
        assert "Shelf Inspector" not in body
        assert "Alerts: Off" not in body

        c_sofia = Client()
        assert c_sofia.login(username="sofia", password="pw")
        ms = c_sofia.get("/api/menu-status/")
        assert ms.status_code == 200
        payload = ms.json()
        assert "unreviewed_change_count" in payload
        assert "unread_reachout_sessions" in payload
        assert "pending_shelf_proposals_count" in payload
        assert "reach_out" in payload["pulse_modules"]

        sse = c_sofia.get("/api/menu-status/stream/?once=1")
        assert sse.status_code == 200
        assert sse["Content-Type"].startswith("text/event-stream")
        sse_body = b"".join(sse.streaming_content).decode("utf-8")
        assert "event: menu_status" in sse_body
        assert '"is_primary": true' in sse_body


class TestAutonomousWritesSurfacedInReflection:
    def test_reflection_surfaces_dreamcycle_and_idle_thoughts_since_last_reflection_only(
        self, tmp_path: Path
    ) -> None:
        from companion.engine.reflection import run_self_reflection
        from companion.memory.autonomy import apply_autonomous_library_change
        from companion.memory.threads import close_thread, open_thread

        ws = _setup_workspace(tmp_path)
        t0 = dt.datetime(2026, 11, 22, 10, 0, tzinfo=dt.timezone.utc)

        # Open a thread from chat (should NOT appear in autonomous digest), then close it from dreamcycle
        # and add a thread from idle_thoughts (both SHOULD appear).
        open_thread(
            thread_id="thread-chat-only",
            text="Opened during chat",
            rationale="chat open",
            source="chat",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0 + dt.timedelta(minutes=1),
        )
        open_thread(
            thread_id="thread-chat-stay",
            text="Chat-only thread",
            rationale="chat open stay",
            source="chat",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0 + dt.timedelta(minutes=1, seconds=30),
        )
        close_thread(
            thread_id="thread-chat-only",
            resolution="resolved",
            reason="Settled offline",
            source="dreamcycle",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0 + dt.timedelta(minutes=2),
        )
        apply_autonomous_library_change(
            block_id="positions",
            operation="add_claim",
            payload={
                "claim": {
                    "id": "pos-idle-1",
                    "text": "Idle thought position",
                    "evidence": "MEASURED",
                    "date": "2026-11-22",
                    "topic": "idle-test",
                    "status": "active",
                }
            },
            rationale="Idle thoughts added a position",
            source="idle_thoughts",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0 + dt.timedelta(minutes=3),
        )

        # Nothing unreflected -> reflection still exits with 0 LLM calls ("nothing_new").
        llm_skip = ScriptedLLM(completions=[])
        r_skip = run_self_reflection(
            trigger="pulse",
            client=llm_skip,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            diary_dir=ws["diary_dir"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            now_fn=lambda: t0 + dt.timedelta(minutes=5),
        )
        assert r_skip.ran is False
        assert r_skip.reason == "nothing_new"
        assert len(llm_skip.calls) == 0

        # Now add 1 unreflected turn so reflection runs and surfaces the digest.
        con = open_turns_db(ws["turns_db"])
        try:
            sess = create_session(con, title="Reflect", owner_username="sofia")
            create_turn(con, session_id=sess["session_id"], role="user", content="Morning")
            create_turn(con, session_id=sess["session_id"], role="assistant", content="Morning!", status="complete")
        finally:
            con.close()

        llm_ref = ScriptedLLM(completions=[_mk_comp('{"actions": [], "notes": {}}', chip_id="local")])
        r_ref = run_self_reflection(
            trigger="user_prompt",
            client=llm_ref,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            diary_dir=ws["diary_dir"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            now_fn=lambda: t0 + dt.timedelta(minutes=10),
        )
        assert r_ref.ran is True
        overview = llm_ref.calls[0]["messages"][0]["content"]
        assert "=== AUTONOMOUS CHANGES SINCE LAST REFLECTION (READ-ONLY DIGEST) ===" in overview
        assert "(dreamcycle) threads | close_thread(resolved) claim=thread-chat-only" in overview
        assert "(idle_thoughts) positions | add_claim claim=pos-idle-1" in overview
        assert "thread-chat-stay" not in overview
        assert "Chat-only thread" not in overview

        # Subsequent reflection (no new autonomous changes) omits the digest section completely.
        con = open_turns_db(ws["turns_db"])
        try:
            create_turn(con, session_id=sess["session_id"], role="user", content="Again")
            create_turn(con, session_id=sess["session_id"], role="assistant", content="Yep!", status="complete")
        finally:
            con.close()

        llm_ref2 = ScriptedLLM(completions=[_mk_comp('{"actions": [], "notes": {}}', chip_id="local")])
        r_ref2 = run_self_reflection(
            trigger="user_prompt",
            client=llm_ref2,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            diary_dir=ws["diary_dir"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            now_fn=lambda: t0 + dt.timedelta(minutes=20),
        )
        assert r_ref2.ran is True
        overview2 = llm_ref2.calls[0]["messages"][0]["content"]
        assert "AUTONOMOUS CHANGES SINCE LAST REFLECTION" not in overview2


class TestDreamcycleBoundedRandomness:
    def test_spotlight_sampling_quota_statable_bar_and_audit_log(self, tmp_path: Path) -> None:
        from companion.memory.autonomy import apply_autonomous_library_change
        from companion.memory.carryover import load_carryover_items
        from companion.memory.stats import load_decision_events

        ws = _setup_workspace(tmp_path)
        t0 = dt.datetime(2026, 11, 22, 12, 0, tzinfo=dt.timezone.utc)

        # Seed two different mutable blocks (positions + interests) + an archived claim + >14 diary dates.
        apply_autonomous_library_change(
            block_id="positions",
            operation="add_claim",
            payload={
                "claim": {
                    "id": "pos-a",
                    "text": "Silence is a first-class outcome.",
                    "evidence": "MEASURED",
                    "date": "2026-11-01",
                    "topic": "silence-first-class",
                    "status": "active",
                }
            },
            rationale="seed pos",
            source="chat",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )
        apply_autonomous_library_change(
            block_id="interests",
            operation="add_claim",
            payload={
                "claim": {
                    "id": "int-a",
                    "text": "Associative memory consolidation.",
                    "evidence": "MEASURED",
                    "date": "2026-11-01",
                    "status": "active",
                }
            },
            rationale="seed int",
            source="chat",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )
        # Archive one claim so data/archive/ has material.
        apply_autonomous_library_change(
            block_id="interests",
            operation="add_claim",
            payload={
                "claim": {
                    "id": "int-old",
                    "text": "Old archived curiosity.",
                    "evidence": "MEASURED",
                    "date": "2026-10-01",
                    "status": "active",
                }
            },
            rationale="seed old",
            source="chat",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )
        apply_autonomous_library_change(
            block_id="interests",
            operation="archive_claim",
            payload={"claim_id": "int-old", "reason": "stale"},
            rationale="archive old",
            source="chat",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )
        # Seed 16 diary dates so 2 dates fall outside the recent 14-day window.
        ws["diary_dir"].mkdir(parents=True, exist_ok=True)
        for day_offset in range(16):
            d_dt = t0 - dt.timedelta(days=day_offset)
            d_iso = d_dt.date().isoformat()
            (ws["diary_dir"] / f"{d_iso}.json").write_text(
                json.dumps({"date": d_iso, "entries": [{"entry_id": f"de_{day_offset}", "body_b64": ""}]}),
                encoding="utf-8",
            )

        # 1. Run 1: spotlight direct Tier 2 write is disabled under `tune` -> raises ValueError (0 valid operations).
        llm1 = ScriptedLLM(
            completions=[
                _mk_comp(
                    json.dumps(
                        {
                            "decision": "consolidate",
                            "operations": [
                                {
                                    "target": "data/library/threads.json",
                                    "operation": "add_claim",
                                    "origin": "spotlight",
                                    "spotlight_tension": "Silence-as-outcome in positions reinforces associative consolidation in interests.",
                                    "payload": {
                                        "claim": {
                                            "id": "thr-spot-1",
                                            "text": "Explore silence vs consolidation tension.",
                                            "evidence": "MEASURED",
                                            "date": "2026-11-22",
                                            "status": "active",
                                        }
                                    },
                                    "rationale": "Spotlight tension survived plain statement.",
                                }
                            ],
                        }
                    ),
                    chip_id="local",
                )
            ]
        )
        with pytest.raises(ValueError, match="0 valid operations"):
            run_dreamcycle(
                trigger="pulse",
                client=llm1,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                drafts_dir=ws["drafts_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
                diary_dir=ws["diary_dir"],
                carryover_path=ws["carryover_path"],
                objections_dir=ws["objections_dir"],
                suggestions_dir=ws["suggestions_dir"],
                stats_dir=ws["stats_dir"],
                logs_dir=ws["logs_dir"],
                now_fn=lambda: t0 + dt.timedelta(hours=1),
                rng=random.Random(42),
                spotlight_quota_every_n=3,
            )

        # Silence-by-default phrasing in prompt.
        sys_p = llm1.calls[0]["system_prompt"]
        assert "Most random pairs are unrelated" in sys_p
        assert "NEVER force a connection" in sys_p

        # 2. Run 2 (forced): blocked spotlight Tier 2 write is refused, spotlight carryover write succeeds!
        llm2 = ScriptedLLM(
            completions=[
                _mk_comp(
                    json.dumps(
                        {
                            "decision": "consolidate",
                            "operations": [
                                {
                                    "target": "data/library/positions.json",
                                    "operation": "add_claim",
                                    "origin": "spotlight",
                                    "spotlight_tension": "Should be blocked by spent Tier 2 quota.",
                                    "payload": {
                                        "claim": {
                                            "id": "pos-blocked",
                                            "text": "Blocked",
                                            "evidence": "MEASURED",
                                            "date": "2026-11-22",
                                            "topic": "blocked-spot",
                                            "status": "active",
                                        }
                                    },
                                },
                                {
                                    "target": "data/carryover.json",
                                    "operation": "add_carryover",
                                    "origin": "spotlight",
                                    "spotlight_tension": "Hold this half-formed spotlight pairing on carryover.",
                                    "payload": {
                                        "text": "Hold this half-formed spotlight pairing on carryover."
                                    },
                                },
                            ],
                        }
                    ),
                    chip_id="local",
                )
            ]
        )
        r2 = run_dreamcycle(
            trigger="pulse",
            force=True,
            client=llm2,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            diary_dir=ws["diary_dir"],
            carryover_path=ws["carryover_path"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            now_fn=lambda: t0 + dt.timedelta(hours=3),
            rng=random.Random(44),
            spotlight_quota_every_n=3,
        )
        assert r2.ran is True
        assert len(r2.operations_drafted) == 1
        assert r2.operations_drafted[0]["mode"] == "carryover"
        assert len(load_carryover_items(ws["carryover_path"])) == 1

        # 3. Immediate subsequent run without force -> 0 LLM calls (preflight stays deterministic!).
        llm_zero = ScriptedLLM(completions=[])
        r_zero = run_dreamcycle(
            trigger="pulse",
            client=llm_zero,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            diary_dir=ws["diary_dir"],
            carryover_path=ws["carryover_path"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            now_fn=lambda: t0 + dt.timedelta(hours=4),
            rng=random.Random(43),
            spotlight_quota_every_n=3,
        )
        assert r_zero.ran is False
        assert r_zero.llm_calls == 0

        events = [e for e in load_decision_events(stats_dir=ws["stats_dir"]) if e["kind"] in ("tune", "dreamcycle") and e["offered_actions"]]
        assert len(events) == 1
        assert events[-1]["spotlight_tier2_write"] is False
        assert events[-1]["spotlight_decision"] == "carryover"
        assert "spotlight_sample" in events[-1]


def test_recent_sessions_inventory_includes_both_local_offset_and_utc_unit(tmp_path: Path) -> None:
    """`recent_sessions:` in Block 3 explicitly displays both local offset and UTC `Z`."""
    from companion.engine.turn_loop import _build_runtime_inventory

    tdb = tmp_path / "db" / "turns.sqlite"
    con = open_turns_db(tdb)
    try:
        sess = create_session(con, title="Previous Exchange", owner_username="host")
        create_turn(con, session_id=sess["session_id"], role="user", status="done", content="Hello")
        ts = dt.datetime(2026, 11, 30, 21, 15, 30, tzinfo=dt.timezone.utc).timestamp()
        con.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (ts, sess["session_id"]))
        con.commit()

        from companion.memory.library import materialize_starter_library
        from companion.memory.shelf import load_shelf, materialize_starter_shelf

        shelf_dir = tmp_path / "shelf"
        lib_dir = tmp_path / "library"
        materialize_starter_shelf(shelf_dir)
        materialize_starter_library(lib_dir)

        inv = _build_runtime_inventory(
            now_utc=dt.datetime(2026, 12, 1, 0, 0, tzinfo=dt.timezone.utc),
            active_tools=None,
            shelf=load_shelf(shelf_dir=shelf_dir),
            chip_id="cheap",
            model="fake",
            speaker=SpeakerIdentity(username="host", display_name="Host", is_primary=True),
            block_filter=lambda _: True,
            timezone_name="America/Sao_Paulo",
            library_dir=lib_dir,
            turns_con=con,
        )
        assert "recent_sessions:" in inv
        assert "2026-11-30 18:15 -0300 / 2026-11-30T21:15Z" in inv
    finally:
        con.close()


def test_recent_sessions_exchange_counts_and_current_session_suppression(tmp_path: Path) -> None:
    """`sug_ffe617d996ba`: label exchange vs message counts and suppress `[current]` self-summary."""
    from companion.engine.turn_loop import _build_runtime_inventory
    from companion.memory.library import materialize_starter_library
    from companion.memory.shelf import load_shelf, materialize_starter_shelf

    tdb = tmp_path / "db" / "turns.sqlite"
    con = open_turns_db(tdb)
    t_base = dt.datetime(2026, 12, 6, 15, 0, 0, tzinfo=dt.timezone.utc).timestamp()
    try:
        s_one = create_session(con, title="One-Shot", owner_username="sofia", now=t_base - 7200)
        create_turn(con, session_id=s_one["session_id"], role="user", status="done", content="Quick ping", started_at=t_base - 7200)
        con.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (t_base - 7200, s_one["session_id"]))

        s_prev = create_session(con, title="Multi Exchange", owner_username="sofia", now=t_base - 3600)
        create_turn(con, session_id=s_prev["session_id"], role="user", status="done", content="First question", started_at=t_base - 3600)
        create_turn(con, session_id=s_prev["session_id"], role="assistant", status="done", content="First answer.", started_at=t_base - 3590)
        create_turn(con, session_id=s_prev["session_id"], role="user", status="done", content="Follow-up note", started_at=t_base - 3500)
        con.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (t_base - 3500, s_prev["session_id"]))

        s_cur = create_session(con, title="Live Chat", owner_username="sofia", now=t_base - 100)
        create_turn(con, session_id=s_cur["session_id"], role="user", status="done", content="Earlier msg", started_at=t_base - 100)
        create_turn(con, session_id=s_cur["session_id"], role="assistant", status="done", content="Earlier reply.", started_at=t_base - 90)
        create_turn(con, session_id=s_cur["session_id"], role="user", status="done", content="Brand new prompt", started_at=t_base - 10)
        create_turn(con, session_id=s_cur["session_id"], role="assistant", status="pending", content="", started_at=t_base - 5)
        con.execute("UPDATE sessions SET updated_at = ? WHERE session_id = ?", (t_base - 10, s_cur["session_id"]))
        con.commit()

        shelf_dir = tmp_path / "shelf"
        lib_dir = tmp_path / "library"
        materialize_starter_shelf(shelf_dir)
        materialize_starter_library(lib_dir)

        inv = _build_runtime_inventory(
            now_utc=dt.datetime(2026, 12, 6, 15, 0, 0, tzinfo=dt.timezone.utc),
            active_tools=None,
            shelf=load_shelf(shelf_dir=shelf_dir),
            chip_id="cheap",
            model="fake",
            speaker=SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True),
            block_filter=lambda _: True,
            timezone_name="America/Sao_Paulo",
            library_dir=lib_dir,
            turns_con=con,
            session_id=s_cur["session_id"],
            current_turn_id="pending_cur",
            current_turn_ordinal=2,
            prev_assistant_turn_id="prev_a1",
        )
    finally:
        con.close()

    recent_line = [ln for ln in inv.splitlines() if ln.startswith("recent_sessions:")][0]
    assert f"{s_cur['session_id']}[current]:Live Chat (1 prior exchange / 3 msgs," in recent_line
    assert "Brand new prompt" not in recent_line
    assert "Earlier msg" not in recent_line
    assert f"{s_prev['session_id']}:Multi Exchange (1 exchange / 3 msgs," in recent_line
    assert 'last_turns_summary(prev:"Companion: First answer.";latest:"Sofia: Follow-up note")' in recent_line
    assert f"{s_one['session_id']}:One-Shot (0 exchanges / 1 msg," in recent_line
    assert 'last_turns_summary(latest:"Sofia: Quick ping")' in recent_line

    tool_sessions = list_sessions_for_tool(turns_db_path=tdb, owner_username="sofia")
    by_sid = {row["session_id"]: row for row in tool_sessions["sessions"]}
    assert by_sid[s_cur["session_id"]]["exchange_count"] == 1
    assert by_sid[s_cur["session_id"]]["message_count"] == 3
    assert by_sid[s_cur["session_id"]]["turn_count"] == 3
