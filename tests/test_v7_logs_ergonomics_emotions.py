"""Tests for raw_model_logs capture, tool ergonomics, inline emotion tagging, and shadow/thinking revisions."""

from __future__ import annotations

import datetime as dt
import json
import os
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from companion.auth import SpeakerIdentity
from companion.config import load_models_config
from companion.engine.dreamcycle import run_dreamcycle
from companion.engine.idle_thoughts import run_idle_thoughts
from companion.engine.raw_model_logs import (
    RAW_MODEL_LOG_RETENTION_DAYS,
    discard_staged_raw_output,
    log_apply_failure_with_raw,
    resolve_raw_model_logs_dir,
    stage_raw_model_output,
)
from companion.engine.reflection import run_self_reflection
from companion.engine.stream_parser import ShadowStreamParser
from companion.engine.tool_ergonomics import (
    annotate_tool_result,
    build_conditional_tool_help_block,
    classify_tool_error,
)
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, get_turn, open_turns_db
from companion.llm.client import CompletionResult, LLMClient, StreamChunk, ToolCall
from companion.logging_store import read_logs
from companion.memory.library import load_library_block, resolve_library_dir
from companion.memory.shelf import parse_emotions_shelf, resolve_shelf_dir, update_emotions_shelf
from companion.memory.threads import derive_thread_id, open_thread
from companion.portraits import NO_PORTRAIT_FILENAME, resolve_portrait_filename, resolve_portrait_url


class ScriptedLLM(LLMClient):
    def __init__(
        self,
        *,
        stream_rounds: list[list[StreamChunk]] | None = None,
        completions: list[CompletionResult] | None = None,
    ) -> None:
        super().__init__()
        self._stream_rounds = list(stream_rounds or [])
        self._completions = list(completions or [])
        self.stream_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[StreamChunk]:
        self.stream_calls.append(
            {
                "chip_id": tier.chip_id,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tools": tools,
            }
        )
        chunks = self._stream_rounds.pop(0)
        for ch in chunks:
            yield ch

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
        self.complete_calls.append(
            {
                "chip_id": tier.chip_id,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tools": tools,
            }
        )
        return self._completions.pop(0)


def _mk_comp(content: str, *, chip_id: str = "cheap") -> CompletionResult:
    return CompletionResult(
        content=content,
        tool_calls=(),
        chip_id=chip_id,
        model="fake-model",
        endpoint="http://fake",
        prompt_tokens=20,
        completion_tokens=10,
    )


def _setup_workspace(tmp_path: Path) -> dict[str, Path]:
    from companion.memory.library import materialize_starter_library
    from companion.memory.shelf import materialize_starter_shelf

    data_dir = tmp_path / "data"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    lib_dir = materialize_starter_library(data_dir / "library")
    return {
        "data_dir": data_dir,
        "turns_db": data_dir / "db" / "turns.sqlite",
        "locks_db": data_dir / "db" / "locks.sqlite",
        "shelf_dir": shelf_dir,
        "library_dir": lib_dir,
        "drafts_dir": data_dir / "drafts",
        "archive_dir": data_dir / "archive",
        "backups_dir": data_dir / "backups",
        "changes_dir": data_dir / "changes",
        "proposals_dir": data_dir / "shelf_proposals",
        "diary_dir": data_dir / "diary",
        "carryover_path": data_dir / "carryover.json",
        "objections_dir": data_dir / "objections",
        "suggestions_dir": data_dir / "suggestions",
        "stats_dir": data_dir / "stats",
        "logs_dir": data_dir / "logs",
    }


class TestRawModelLogsAndCrashSafeApply:
    def test_stage_discard_promote_and_five_day_retention(self, tmp_path: Path) -> None:
        logs_dir = tmp_path / "logs"
        now = dt.datetime(2026, 11, 23, 12, 0, tzinfo=dt.timezone.utc)

        # 1. Stage then discard on success leaves zero files behind.
        staged_ok = stage_raw_model_output(
            "tick_ok_1",
            raw_output='{"decision":"silence"}',
            source="idle_thoughts",
            logs_dir=logs_dir,
            now_utc=now,
        )
        assert staged_ok.is_file()
        assert staged_ok.parent.name == "tmp"
        discard_staged_raw_output(staged_ok)
        assert not staged_ok.exists()

        # 2. Seed an old retained file (6 days old) and ensure promotion prunes it (> 5 days).
        raw_root = resolve_raw_model_logs_dir(logs_dir)
        raw_root.mkdir(parents=True, exist_ok=True)
        stale_file = raw_root / "old_tick.json"
        stale_file.write_text('{"tick_id":"old_tick"}\n', encoding="utf-8")
        stale_epoch = now.timestamp() - (RAW_MODEL_LOG_RETENTION_DAYS + 1) * 86400.0
        os.utime(stale_file, (stale_epoch, stale_epoch))

        staged_bad = stage_raw_model_output(
            "tick_fail_1",
            raw_output='{"bad": true}',
            source="idle_thoughts",
            logs_dir=logs_dir,
            now_utc=now,
        )
        retained = log_apply_failure_with_raw(
            staged_path=staged_bad,
            tick_id="tick_fail_1",
            category="idle_thoughts",
            message="apply crashed",
            error="missing field",
            raw_output='{"bad": true}',
            source="idle_thoughts",
            logs_dir=logs_dir,
            now_utc=now,
        )
        assert not staged_bad.exists()
        assert retained.is_file()
        assert retained.parent == raw_root
        assert not stale_file.exists()

        ev_out = read_logs(source="companion", level="error", logs_dir=logs_dir)
        assert ev_out["companion_count"] >= 1
        last_ev = ev_out["companion_events"][-1]
        assert "tick_fail_1" in last_ev["message"]
        assert str(retained) in last_ev["message"]
        assert last_ev["detail"]["tick_id"] == "tick_fail_1"
        assert last_ev["detail"]["raw_log_path"] == str(retained)

    def test_idle_thoughts_auto_derives_thread_id_and_promotes_raw_on_failure(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        t0 = dt.datetime(2026, 11, 23, 3, 15, 54, tzinfo=dt.timezone.utc)

        open_thread(
            thread_id="seed-thread",
            text="Seed open thread",
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            now_utc=t0,
        )

        # 1. Missing `thread_id`/`id` on open_thread auto-derives a valid slug from text instead of crashing!
        missing_id_payload = {
            "decision": "thread",
            "operation": "open_thread",
            "payload": {"text": "Why does the dreamcycle silence feel different from a refusal?"},
            "rationale": "Open curiosity.",
        }
        llm_ok = ScriptedLLM(completions=[_mk_comp(json.dumps(missing_id_payload))])
        res_ok = run_idle_thoughts(
            trigger="pulse",
            client=llm_ok,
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
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            now_fn=lambda: t0 + dt.timedelta(minutes=1),
        )
        assert res_ok.ran is True
        assert res_ok.destination == "thread"
        expected_id = derive_thread_id(missing_id_payload["payload"]["text"])
        threads_blk = load_library_block("threads", library_dir=ws["library_dir"])
        assert threads_blk is not None
        assert any(c.id == expected_id for c in threads_blk.claims)
        # Option B: healthy pulse run retains raw output under pulse_idle_thoughts_*.json for 5 days.
        raw_root = resolve_raw_model_logs_dir(ws["logs_dir"])
        ok_retained = list(raw_root.glob("pulse_idle_thoughts_*.json"))
        assert len(ok_retained) == 1
        ok_data = json.loads(ok_retained[0].read_text(encoding="utf-8"))
        assert ok_data["status"] == "ok"
        assert "raw_output" in ok_data
        assert res_ok.detail["raw_log_path"] == str(ok_retained[0])

        # 2. Invalid JSON -> 1 validation retry, if still bad -> promoted to raw_model_logs without crashing tick!
        llm_bad = ScriptedLLM(
            completions=[
                _mk_comp("not json first attempt"),
                _mk_comp("still broken second attempt"),
            ]
        )
        res_err = run_idle_thoughts(
            trigger="pulse",
            client=llm_bad,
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
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            now_fn=lambda: t0 + dt.timedelta(minutes=2),
        )
        assert res_err.ran is True
        assert res_err.reason == "error"
        assert len(llm_bad.complete_calls) == 2  # 1 initial + 1 validation retry
        retained_files = sorted(raw_root.glob("pulse_idle_thoughts_*.json"))
        assert len(retained_files) == 2
        err_file = Path(res_err.detail["raw_log_path"])
        assert err_file.is_file()
        retained_data = json.loads(err_file.read_text(encoding="utf-8"))
        assert retained_data["raw_output"] == "still broken second attempt"
        assert retained_data["meta"]["first_raw_output"] == "not json first attempt"

    def test_reflection_people_notes_flat_payload_gets_one_validation_retry(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        t0 = dt.datetime(2026, 11, 23, 4, 0, tzinfo=dt.timezone.utc)
        con = open_turns_db(ws["turns_db"])
        try:
            sess = create_session(con, title="Notes test", owner_username="sofia")
            create_turn(con, session_id=sess["session_id"], role="user", content="Remember my preference.")
            create_turn(con, session_id=sess["session_id"], role="assistant", content="Noted.", status="complete")
        finally:
            con.close()

        llm = ScriptedLLM(
            completions=[
                # Phase 1 triage
                _mk_comp('{"actions": ["people_notes"], "notes": {"people_notes": "note sofia"}}'),
                # Phase 2 attempt 1: flat payload missing nested `claim`
                _mk_comp(
                    json.dumps(
                        {
                            "username": "sofia",
                            "operation": "add_claim",
                            "payload": {"id": "sof-99", "text": "Flat bad payload", "evidence": "TOLD"},
                        }
                    )
                ),
                # Phase 2 retry: fixed nested `claim`
                _mk_comp(
                    json.dumps(
                        {
                            "username": "sofia",
                            "operation": "add_claim",
                            "payload": {
                                "claim": {
                                    "id": "sof-99",
                                    "text": "Nested valid payload",
                                    "evidence": "TOLD",
                                }
                            },
                        }
                    )
                ),
            ]
        )
        res = run_self_reflection(
            trigger="user_prompt",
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
            now_fn=lambda: t0,
        )
        assert res.ran is True
        assert res.action_outcomes[0]["status"] == "updated"
        assert len(llm.complete_calls) == 3
        retry_msg = llm.complete_calls[2]["messages"][-1]["content"]
        assert "add_claim requires a 'claim' object" in retry_msg


class TestToolCallErgonomics:
    def test_conditional_help_and_three_state_annotations(self) -> None:
        assert build_conditional_tool_help_block(["load_block", "search_archive"]) == ""
        help_txt = build_conditional_tool_help_block(["load_block", "update_person_notes", "manage_threads"])
        assert "update_person_notes" in help_txt
        assert "manage_threads" in help_txt
        assert "load_block" not in help_txt

        wrote = annotate_tool_result(
            "update_person_notes",
            {"operation": "add_claim"},
            {"status": "updated", "target_path": "data/library/people/sofia.json", "diff": {"action": "appended", "claim_id": "sof-1"}},
        )
        assert wrote["outcome_state"] == "SUCCEEDED AND WROTE"
        assert wrote["result_line"].startswith("SUCCEEDED AND WROTE:")

        noop = annotate_tool_result(
            "search_archive",
            {"query": "missing"},
            {"query": "missing", "matches": [], "total": 0},
        )
        assert noop["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"
        assert noop["result_line"].startswith("RAN BUT FOUND NOTHING / NO-OP:")

        read_hit = annotate_tool_result(
            "search_archive",
            {"query": "tea"},
            {"query": "tea", "matches": [{"ref": "x"}], "total": 1},
        )
        assert read_hit["outcome_state"] == "SUCCEEDED (READ-ONLY)"
        assert read_hit["result_line"].startswith("SUCCEEDED (READ-ONLY):")

        failed = annotate_tool_result(
            "update_person_notes",
            {},
            {"status": "refused", "error": "add_claim requires a 'claim' object", "error_kind": "validation"},
        )
        assert failed["outcome_state"] == "FAILED / UNEXPECTED"
        assert failed["result_line"].startswith("FAILED / UNEXPECTED [validation]:")

        assert classify_tool_error(PermissionError("protected shelf file")) == "semantic_refusal"
        assert classify_tool_error(ValueError("open_thread requires a non-empty 'thread_id'")) == "validation"

    def test_chat_tool_validation_retry_vs_semantic_no_retry(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path)
        con = open_turns_db(ws["turns_db"])
        try:
            sess = create_session(con, title="Tool retry", owner_username="sofia")
            create_turn(con, session_id=sess["session_id"], role="user", content="Save note about Sofia")
            pt = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        finally:
            con.close()

        llm = ScriptedLLM(
            stream_rounds=[
                # Round 0: malformed flat payload -> validation error -> retry_allowed=True
                [
                    StreamChunk(
                        "done",
                        tool_calls=(
                            ToolCall(
                                id="c1",
                                name="update_person_notes",
                                arguments={
                                    "username": "sofia",
                                    "operation": "add_claim",
                                    "payload": {"id": "sof-1", "text": "Flat"},
                                },
                            ),
                        ),
                    )
                ],
                # Round 1: fixed nested payload -> SUCCEEDED AND WROTE
                [
                    StreamChunk(
                        "done",
                        tool_calls=(
                            ToolCall(
                                id="c2",
                                name="update_person_notes",
                                arguments={
                                    "username": "sofia",
                                    "operation": "add_claim",
                                    "payload": {
                                        "claim": {
                                            "id": "sof-1",
                                            "text": "Likes espresso",
                                            "evidence": "TOLD",
                                        }
                                    },
                                },
                            ),
                        ),
                    )
                ],
                # Round 2: duplicate id semantic refusal -> retry_allowed=False, then finish reply
                [
                    StreamChunk(
                        "done",
                        tool_calls=(
                            ToolCall(
                                id="c3",
                                name="update_person_notes",
                                arguments={
                                    "username": "sofia",
                                    "operation": "add_claim",
                                    "payload": {
                                        "claim": {
                                            "id": "sof-1",
                                            "text": "Duplicate overwrite",
                                            "evidence": "TOLD",
                                        }
                                    },
                                },
                            ),
                        ),
                    )
                ],
                # Final round
                [
                    StreamChunk("text", "<shadow>Saved note on retry.</shadow>Noted.<emotion>happy | saved cleanly</emotion>"),
                    StreamChunk("done"),
                ],
            ]
        )

        list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt["turn_id"],
                tier_id="cheap",
                client=llm,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
                logs_dir=ws["logs_dir"],
            )
        )
        # Inspect tool messages passed back to LLM
        msgs_final = llm.stream_calls[-1]["messages"]
        tool_msgs = [json.loads(m["content"]) for m in msgs_final if m["role"] == "tool"]
        assert tool_msgs[0]["outcome_state"] == "FAILED / UNEXPECTED"
        assert tool_msgs[0]["retry_allowed"] is True
        assert "add_claim requires a 'claim' object" in tool_msgs[0]["validator_error"]
        assert tool_msgs[1]["outcome_state"] == "SUCCEEDED AND WROTE"
        assert tool_msgs[2]["outcome_state"] == "FAILED / UNEXPECTED"
        assert tool_msgs[2]["error_kind"] == "semantic_refusal"
        assert tool_msgs[2]["retry_allowed"] is False

    def test_read_diary_list_only_and_readonly_list_outcome_states(self, tmp_path: Path) -> None:
        from companion.memory.diary import encode_diary_body, make_read_diary_tool_handler

        diary_dir = tmp_path / "diary"
        diary_dir.mkdir()
        handler = make_read_diary_tool_handler(diary_dir=diary_dir)

        # Empty diary list_only -> genuine NO-OP
        empty_raw = handler({"list_only": True})
        assert empty_raw == {"dates": [], "manifest": [], "total_dates": 0, "total_entries": 0}
        empty_ann = annotate_tool_result("read_diary", {"list_only": True}, empty_raw)
        assert empty_ann["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"
        assert "0 diary dates" in empty_ann["result_line"]

        # Populated diary across two dates -> SUCCEEDED (READ-ONLY) with accurate counts!
        (diary_dir / "2026-11-24.json").write_text(
            json.dumps(
                {
                    "date": "2026-11-24",
                    "encoding": "base64-utf8",
                    "entries": [
                        {"entry_id": "e1", "created_at_utc": "2026-11-24T10:00:00Z", "body_b64": encode_diary_body("Entry one")},
                        {"entry_id": "e2", "created_at_utc": "2026-11-24T18:00:00Z", "body_b64": encode_diary_body("Entry two")},
                    ],
                }
            ),
            encoding="utf-8",
        )
        (diary_dir / "2026-11-25.json").write_text(
            json.dumps(
                {
                    "date": "2026-11-25",
                    "encoding": "base64-utf8",
                    "entries": [
                        {"entry_id": "e3", "created_at_utc": "2026-11-25T12:00:00Z", "body_b64": encode_diary_body("Entry three")},
                    ],
                }
            ),
            encoding="utf-8",
        )

        listed_raw = handler({"list_only": True})
        assert listed_raw["total_dates"] == 2
        assert listed_raw["total_entries"] == 3
        listed_ann = annotate_tool_result("read_diary", {"list_only": True}, listed_raw)
        assert listed_ann["outcome_state"] == "SUCCEEDED (READ-ONLY)"
        assert "listed 2 diary date(s) (3 total entry(s))" in listed_ann["result_line"]

        # Filtered date miss still reports NO-OP; hit reports SUCCEEDED (READ-ONLY)
        miss_ann = annotate_tool_result("read_diary", {"date": "2026-11-01"}, handler({"date": "2026-11-01"}))
        assert miss_ann["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"
        hit_ann = annotate_tool_result("read_diary", {"date": "2026-11-24"}, handler({"date": "2026-11-24"}))
        assert hit_ann["outcome_state"] == "SUCCEEDED (READ-ONLY)"
        assert "read 2 diary entry(s)" in hit_ann["result_line"]

        # Audit of sibling read-only listing & status tools:
        # 1. review_shelf_proposal(action="list")
        sp_empty = annotate_tool_result("review_shelf_proposal", {"action": "list"}, {"status": "ok", "proposals": [], "count": 0})
        assert sp_empty["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"
        assert "0 shelf proposals" in sp_empty["result_line"]
        sp_hit = annotate_tool_result("review_shelf_proposal", {"action": "list"}, {"status": "ok", "proposals": [{"proposal_id": "sprop_1"}], "count": 1})
        assert sp_hit["outcome_state"] == "SUCCEEDED (READ-ONLY)"
        assert "listed 1 shelf proposal(s)" in sp_hit["result_line"]

        # 2. manage_threads(action="list") with real `active_threads` key (even without `count`)
        th_hit = annotate_tool_result("manage_threads", {"action": "list"}, {"status": "ok", "active_threads": [{"id": "th-1"}]})
        assert th_hit["outcome_state"] == "SUCCEEDED (READ-ONLY)"
        assert "listed 1 active thread(s)" in th_hit["result_line"]
        th_empty = annotate_tool_result("manage_threads", {"action": "list"}, {"status": "ok", "active_threads": [], "count": 0})
        assert th_empty["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"

        # 3. consider_diary & self_reflect real `status`/`date` keys + parse errors
        cd_wrote = annotate_tool_result("consider_diary", {}, {"status": "wrote", "wrote": True, "date": "2026-11-25", "turns_recorded": 4})
        assert cd_wrote["outcome_state"] == "SUCCEEDED AND WROTE"
        assert "2026-11-25 (4 turns)" in cd_wrote["result_line"]
        cd_skip = annotate_tool_result("consider_diary", {}, {"status": "cooldown", "wrote": False})
        assert cd_skip["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"
        assert "reason=cooldown" in cd_skip["result_line"]
        cd_err = annotate_tool_result("consider_diary", {}, {"status": "parse_error", "wrote": False})
        assert cd_err["outcome_state"] == "FAILED / UNEXPECTED"

        sr_skip = annotate_tool_result("self_reflect", {}, {"status": "declined_all", "ran": True, "action_outcomes": []})
        assert sr_skip["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"
        assert "reason=declined_all" in sr_skip["result_line"]
        sr_err = annotate_tool_result("self_reflect", {}, {"status": "triage_parse_error", "ran": False, "action_outcomes": []})
        assert sr_err["outcome_state"] == "FAILED / UNEXPECTED"

        # 4. Unfiltered listing tools (`list_sessions`, `read_suggestions`, `read_design_objections`, `read_changelog`)
        for tool_name, key in (
            ("list_sessions", "sessions"),
            ("read_suggestions", "suggestions"),
            ("read_design_objections", "objections"),
            ("read_changelog", "events"),
        ):
            r_empty = annotate_tool_result(tool_name, {}, {key: [], "count": 0})
            assert r_empty["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"
            r_hit = annotate_tool_result(tool_name, {}, {key: [{"id": "1"}], "count": 1})
            assert r_hit["outcome_state"] == "SUCCEEDED (READ-ONLY)"

        # 5. load_block scope refusal vs missing block
        lb_refused = annotate_tool_result(
            "load_block",
            {"block_id": "human"},
            {"found": False, "block_id": "human", "error": "library block 'human' is not accessible in this session"},
        )
        assert lb_refused["outcome_state"] == "FAILED / UNEXPECTED"
        assert lb_refused["error_kind"] == "semantic_refusal"
        lb_missing = annotate_tool_result(
            "load_block",
            {"block_id": "nonexistent"},
            {"found": False, "block_id": "nonexistent", "error": "library block 'nonexistent' not found"},
        )
        assert lb_missing["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"


class TestInlineEmotionAndShadowThinking:
    @pytest.mark.parametrize("chunk_size", [1, 3, 7, 32])
    def test_stream_parser_strips_inline_emotion_and_validates(self, chunk_size: int) -> None:
        raw = "<shadow>Thought through options.</shadow>Here is my answer.\n<emotion>intrigued | good tension</emotion>"
        p = ShadowStreamParser()
        events = []
        for i in range(0, len(raw), chunk_size):
            events.extend(p.feed(raw[i : i + chunk_size]))
        events.extend(p.finish())

        assert p.shadow_note == "Thought through options."
        assert p.visible_text == "Here is my answer."
        tokens = "".join(e.text for e in events if e.kind == "token")
        assert "<emotion>" not in tokens
        assert "</emotion>" not in tokens
        lbl, reason, err = p.extract_validated_emotion({"neutral", "intrigued"})
        assert lbl == "intrigued"
        assert reason == "good tension"
        assert err == ""

    def test_custom_emotion_in_emotions_md_uses_no_portrait_placeholder(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path)
        upd = update_emotions_shelf(
            operation="upsert_emotion",
            label="wistful",
            description="quiet, reflective longing.",
            rationale="Add nuanced emotion.",
            shelf_dir=ws["shelf_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
        )
        assert upd["status"] == "updated"
        assert "wistful" in parse_emotions_shelf(shelf_dir=ws["shelf_dir"])

        pdir = tmp_path / "portraits"
        pdir.mkdir()
        (pdir / "neutral.png").write_bytes(b"n")
        (pdir / NO_PORTRAIT_FILENAME).write_bytes(b"p")
        assert resolve_portrait_filename("wistful", portraits_dir=pdir) == NO_PORTRAIT_FILENAME
        assert resolve_portrait_url("wistful", portraits_dir=pdir) == f"/static/portraits/{NO_PORTRAIT_FILENAME}"

    def test_inline_emotion_skips_classifier_and_fallback_logs_error_and_raw(self, tmp_path: Path) -> None:
        ws = _setup_workspace(tmp_path)
        con = open_turns_db(ws["turns_db"])
        try:
            sess = create_session(con, title="Emotion test", owner_username="sofia")
            create_turn(con, session_id=sess["session_id"], role="user", content="How did that feel?")
            pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
            create_turn(con, session_id=sess["session_id"], role="user", content="And now?")
            pt2 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        finally:
            con.close()

        # 1. Valid inline emotion + multi-round shadow/native thought preservation -> 0 classifier calls!
        llm1 = ScriptedLLM(
            stream_rounds=[
                [
                    StreamChunk("thought", "Checking memory first."),
                    StreamChunk("text", "<shadow>Looking up human block.</shadow>"),
                    StreamChunk("done", tool_calls=(ToolCall(id="t1", name="load_block", arguments={"block_id": "human"}),)),
                ],
                [
                    StreamChunk("text", "Honest and steady.<emotion>smug | caught the subtle point</emotion>"),
                    StreamChunk("done"),
                ],
            ],
            completions=[],  # classifier MUST NOT be called!
        )
        evs1 = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt1["turn_id"],
                tier_id="cheap",
                client=llm1,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
                logs_dir=ws["logs_dir"],
            )
        )
        assert len(llm1.complete_calls) == 0
        sys_p1 = llm1.stream_calls[-1]["system_prompt"]
        assert "=== REPLY FORMAT ===" in sys_p1
        expected_labels = ", ".join(parse_emotions_shelf(shelf_dir=ws["shelf_dir"]).keys())
        assert sys_p1.rstrip().endswith(
            f"<emotion>label | brief reason</emotion> (labels: {expected_labels})"
        )
        assert "Ignore missing tags" not in sys_p1
        done1 = next(e.data for e in evs1 if e.event == "done")
        assert done1["emotion"] == "smug"
        assert done1["emotion_reasoning"] == "caught the subtle point"
        assert done1["emotion_source"] == "inline"
        # Round 0 shadow was preserved even though Round 1 had no <shadow> tag!
        assert done1["shadow_note"] == "Looking up human block."

        # 2. Missing/invalid emotion tag -> captures raw to raw_model_logs + ERROR log + runs fallback classifier!
        # Also verify pt1's real <shadow> and inline <emotion> tags are rehydrated into llm2's chat history!
        llm2 = ScriptedLLM(
            stream_rounds=[
                [
                    StreamChunk("thought", "Considering tone quietly."),
                    StreamChunk("text", "Quiet reply without emotion tag.<emotion>not_a_real_label</emotion>"),
                    StreamChunk("done"),
                ]
            ],
            completions=[_mk_comp("guarded", chip_id="local")],
        )
        evs2 = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt2["turn_id"],
                tier_id="cheap",
                client=llm2,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
                logs_dir=ws["logs_dir"],
            )
        )
        assert len(llm2.complete_calls) == 1
        hist_assistant = [m for m in llm2.stream_calls[0]["messages"] if m["role"] == "assistant"]
        assert len(hist_assistant) == 1
        assert "<shadow>Looking up human block.</shadow>" in hist_assistant[0]["content"]
        assert "<emotion>smug | caught the subtle point</emotion>" in hist_assistant[0]["content"]
        assert "Ignore missing tags" not in llm2.stream_calls[0]["system_prompt"]

        done2 = next(e.data for e in evs2 if e.event == "done")
        assert done2["emotion"] == "guarded"
        assert done2["emotion_source"] == "fallback"
        assert "unknown_emotion_label" in done2["emotion_reasoning"]
        # Native thinking populated shadow_note when explicit <shadow> was omitted!
        assert "[model thinking] Considering tone quietly." in done2["shadow_note"]

        raw_file = resolve_raw_model_logs_dir(ws["logs_dir"]) / f"{pt2['turn_id']}.json"
        assert raw_file.is_file()
        raw_rec = json.loads(raw_file.read_text(encoding="utf-8"))
        assert "<emotion>not_a_real_label</emotion>" in raw_rec["raw_output"]

        err_logs = read_logs(source="companion", level="error", category="emotion", logs_dir=ws["logs_dir"])
        assert err_logs["companion_count"] >= 1
        assert pt2["turn_id"] in err_logs["companion_events"][-1]["message"]
        assert str(raw_file) in err_logs["companion_events"][-1]["message"]

        # 3. A subsequent turn after a fallback/tagless turn (`pt2` used native thought + fallback)
        # triggers the drift note in `=== REPLY FORMAT ===` and avoids faking inline tags for `pt2`.
        con = open_turns_db(ws["turns_db"])
        try:
            create_turn(con, session_id=sess["session_id"], role="user", content="One more?")
            pt3 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        finally:
            con.close()
        llm3 = ScriptedLLM(
            stream_rounds=[
                [
                    StreamChunk("text", "<shadow>Recovered tags.</shadow>Back on track.<emotion>neutral | steady</emotion>"),
                    StreamChunk("done"),
                ]
            ]
        )
        list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt3["turn_id"],
                tier_id="cheap",
                client=llm3,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
                logs_dir=ws["logs_dir"],
            )
        )
        assert "Ignore missing tags in earlier turns above" in llm3.stream_calls[0]["messages"][-1]["content"]
        hist_assistant3 = [m for m in llm3.stream_calls[0]["messages"] if m["role"] == "assistant"]
        assert "[model thinking]" not in hist_assistant3[-1]["content"]
        assert "<emotion>" not in hist_assistant3[-1]["content"]


def test_fallback_classifier_and_reachout_prompt_honor_custom_emotions_md() -> None:
    from companion.config import load_models_config
    from companion.engine.reachout import _REACHOUT_SYSTEM_SUFFIX
    from companion.llm.classifier import classify_emotion

    custom_map = {
        "neutral": "calm baseline.",
        "wistful": "Something good that is past or out of reach.",
        "satisfied": "Quiet completion; work landed well.",
    }
    llm = ScriptedLLM(completions=[_mk_comp("wistful", chip_id="cheap")])
    res = classify_emotion(
        "How did that portrait turn out?",
        "It caught the after, not the during.",
        stance_summary="Steady.",
        client=llm,
        models_cfg=load_models_config(),
        emotion_descriptions=custom_map,
    )
    assert res.emotion == "wistful"
    assert res.fallback_used is False
    sys_prompt = llm.complete_calls[0]["system_prompt"]
    assert "wistful" in sys_prompt and "satisfied" in sys_prompt
    assert "Something good that is past or out of reach." in sys_prompt

    # Out-of-allowlist custom label still fails closed to neutral.
    bad_llm = ScriptedLLM(completions=[_mk_comp("ecstatic", chip_id="cheap")])
    res_bad = classify_emotion(
        "Hi",
        "Hi.",
        stance_summary="Steady.",
        client=bad_llm,
        models_cfg=load_models_config(),
        emotion_descriptions=custom_map,
    )
    assert res_bad.emotion == "neutral"
    assert res_bad.fallback_used is True

    # Reach-out prompt Option B instructs inline emotion + emotion_reasoning.
    assert '"emotion":' in _REACHOUT_SYSTEM_SUFFIX
    assert '"emotion_reasoning":' in _REACHOUT_SYSTEM_SUFFIX


def test_update_emotions_with_parallel_tool_call_keeps_tool_messages_contiguous(
    tmp_path: Path,
) -> None:
    ws = _setup_workspace(tmp_path)
    con = open_turns_db(ws["turns_db"])
    try:
        sess = create_session(con, title="Parallel emotions update", owner_username="sofia")
        create_turn(con, session_id=sess["session_id"], role="user", content="Need more emotions")
        pt = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    llm = ScriptedLLM(
        stream_rounds=[
            [
                StreamChunk("text", "<shadow>Adding bittersweet alongside checking stances.</shadow>"),
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="call_upd",
                            name="update_emotions",
                            arguments={
                                "operation": "upsert_emotion",
                                "label": "bittersweet",
                                "description": "Warmth and ache arriving together.",
                                "rationale": "Adding missing nuance.",
                            },
                        ),
                        ToolCall(
                            id="call_tel",
                            name="read_telemetry_summary",
                            arguments={"stream": "emotion"},
                        ),
                    ),
                ),
            ],
            [
                StreamChunk("text", "Added bittersweet.<emotion>bittersweet | settled after update</emotion>"),
                StreamChunk("done"),
            ],
        ],
        completions=[],
    )
    evs = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt["turn_id"],
            tier_id="cheap",
            client=llm,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            logs_dir=ws["logs_dir"],
        )
    )
    done_ev = next(e.data for e in evs if e.event == "done")
    assert done_ev["emotion"] == "bittersweet"

    # Verify Round 1 messages have BOTH tool responses contiguous right after assistant tool_calls
    round1_msgs = llm.stream_calls[1]["messages"]
    asst_idx = next(i for i, m in enumerate(round1_msgs) if m.get("role") == "assistant" and m.get("tool_calls"))
    assert round1_msgs[asst_idx + 1]["role"] == "tool"
    assert round1_msgs[asst_idx + 1]["tool_call_id"] == "call_upd"
    assert round1_msgs[asst_idx + 2]["role"] == "tool"
    assert round1_msgs[asst_idx + 2]["tool_call_id"] == "call_tel"
    assert round1_msgs[asst_idx + 3]["role"] == "user"
    assert "EMOTIONS UPDATED MID-TURN" in round1_msgs[asst_idx + 3]["content"]
