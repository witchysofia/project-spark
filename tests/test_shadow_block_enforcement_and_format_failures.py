"""Tests for shadow-block parser enforcement, pre-send self-check, re-emit, fenced empty-reply error fallback, and structured format-failure telemetry (`sug_3adfb8c5b2fb`)."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from companion.config import load_models_config
from companion.engine.raw_model_logs import resolve_raw_model_logs_dir
from companion.logging_store import read_logs
from companion.engine.stream_parser import ShadowStreamParser
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, get_turn, open_turns_db
from companion.llm.client import CompletionResult, LLMClient, StreamChunk
from companion.memory.format_failures import load_format_failure_events
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf


class _ScriptedFormatLLM(LLMClient):
    def __init__(
        self,
        *,
        stream_rounds: list[list[StreamChunk]],
        completions: list[CompletionResult] | None = None,
    ) -> None:
        super().__init__()
        self._stream_rounds = list(stream_rounds)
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
        **_extra: Any,
    ) -> Iterator[StreamChunk]:
        self.stream_calls.append(
            {
                "chip_id": tier.chip_id,
                "system_prompt": system_prompt,
                "messages": list(messages),
            }
        )
        chunks = self._stream_rounds.pop(0)
        for ch in chunks:
            yield ch

    def complete(self, tier: Any, **kwargs: Any) -> CompletionResult:
        self.complete_calls.append(dict(kwargs))
        return self._completions.pop(0)


def _setup_workspace(tmp_path: Path) -> dict[str, Path]:
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    return {
        "shelf_dir": shelf_dir,
        "library_dir": lib_dir,
        "turns_db": tmp_path / "db" / "turns.sqlite",
        "locks_db": tmp_path / "db" / "locks.sqlite",
        "archive_dir": tmp_path / "archive",
        "backups_dir": tmp_path / "backups",
        "changes_dir": tmp_path / "changes",
        "logs_dir": tmp_path / "logs",
        "stats_dir": tmp_path / "stats",
        "drafts_dir": tmp_path / "drafts",
        "suggestions_dir": tmp_path / "suggestions",
        "dreams_dir": tmp_path / "dreams",
    }


def _feed_chunks(raw: str, chunk_size: int) -> ShadowStreamParser:
    parser = ShadowStreamParser()
    for i in range(0, len(raw), chunk_size):
        parser.feed(raw[i : i + chunk_size])
    parser.finish()
    return parser


class TestParserShadowBoundaryEnforcement:
    @pytest.mark.parametrize("chunk_size", [1, 2, 5, 17, 256])
    def test_closes_at_opened_line_and_strips_bottom_stray_close_tag(
        self, chunk_size: int
    ) -> None:
        raw = (
            "<shadow>Checked prior notes cleanly.\n"
            "opened: neutral\n"
            "Goodnight Sofia, see you tomorrow.\n"
            "And literal `</shadow>` in backticks stays intact.\n"
            "<emotion>happy | calm close</emotion>\n"
            "</shadow>"
        )
        p = _feed_chunks(raw, chunk_size)
        assert p.shadow_note == "Checked prior notes cleanly."
        assert p.opened_emotion_raw == "neutral"
        assert "Goodnight Sofia, see you tomorrow." in p.visible_text
        assert "literal `</shadow>` in backticks stays intact." in p.visible_text
        assert not p.visible_text.rstrip().endswith("</shadow>")
        assert p.shadow_auto_closed_reason == "opened_line"
        assert p.orphaned_shadow_close_stripped is True
        lbl, reason, err = p.extract_validated_emotion({"neutral", "happy"})
        assert (lbl, reason, err) == ("happy", "calm close", "")

    @pytest.mark.parametrize("chunk_size", [1, 3, 19])
    def test_closes_at_blank_line_before_reply_but_preserves_explicit_blank_then_close(
        self, chunk_size: int
    ) -> None:
        raw_early = (
            "<shadow>First shadow sentence.\n\n"
            "Visible reply survived without explicit closing tag.\n"
            "<emotion>intrigued | clean prose</emotion>"
        )
        p1 = _feed_chunks(raw_early, chunk_size)
        assert p1.shadow_note == "First shadow sentence."
        assert p1.shadow_auto_closed_reason == "blank_line"
        assert "Visible reply survived without explicit closing tag." in p1.visible_text
        lbl, _, _ = p1.extract_validated_emotion({"intrigued", "neutral"})
        assert lbl == "intrigued"

        raw_normal = "<shadow>Note line.\n\n</shadow>\nopened: neutral\nHello.<emotion>neutral | ok</emotion>"
        p2 = _feed_chunks(raw_normal, chunk_size)
        assert p2.shadow_note == "Note line."
        assert p2.shadow_closed_explicitly is True
        assert p2.shadow_auto_closed_reason == ""
        assert p2.visible_text == "Hello."

    def test_fb991a5e_missing_shadow_close_before_opened_rescues_full_reply(self) -> None:
        raw = (
            "<shadow>No tools; reasoning from file. No record claim.\n"
            "opened: neutral\n"
            "Yes. Otherwise the fallback is the same defect wearing a different shirt."
        )
        p = _feed_chunks(raw, 7)
        assert p.shadow_note == "No tools; reasoning from file. No record claim."
        assert p.opened_emotion_raw == "neutral"
        assert p.visible_text == "Yes. Otherwise the fallback is the same defect wearing a different shirt."
        assert p.shadow_auto_closed_reason == "opened_line"


class TestPreSendSelfCheckReemitAndErrorFallback:
    def test_unclosed_shadow_empty_visible_triggers_reemit_and_surfaces_in_inventory(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        cfg = load_models_config()
        con = open_turns_db(ws["turns_db"])
        try:
            sess = create_session(con, title="Format Retry Test", owner_username="host")
            create_turn(con, session_id=sess["session_id"], role="user", content="Say hi cleanly.")
            pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
            create_turn(con, session_id=sess["session_id"], role="user", content="And next?")
            pt2 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        finally:
            con.close()

        bad_draft = "<shadow>I forgot to close this block and never wrote opened or blank line"
        good_retry = (
            "<shadow>Fixed placement on retry.</shadow>\n"
            "opened: happy\n"
            "Hello cleanly on retry!\n"
            "<emotion>happy | packaged properly</emotion>"
        )
        llm1 = _ScriptedFormatLLM(
            stream_rounds=[
                [StreamChunk("text", bad_draft), StreamChunk("done")],
                [StreamChunk("text", good_retry), StreamChunk("done")],
            ]
        )
        evs1 = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt1["turn_id"],
                tier_id="cheap",
                client=llm1,
                models_cfg=cfg,
                **{k: v for k, v in ws.items() if k != "turns_db" and k != "locks_db"},
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
            )
        )
        assert len(llm1.stream_calls) == 2
        retry_notice = llm1.stream_calls[1]["messages"][-1]["content"]
        assert "missing_shadow_close" in retry_notice
        assert "empty_visible_reply" in retry_notice

        tok_events = [e.data for e in evs1 if e.event == "token"]
        assert any(t.get("replay") is True for t in tok_events)
        done1 = next(e.data for e in evs1 if e.event == "done")
        assert done1["content"] == "Hello cleanly on retry!"
        assert done1["shadow_note"] == "Fixed placement on retry."
        assert done1["emotion"] == "happy"

        # Structured record exists (`reemit_attempted=True`, `reemit_succeeded=True`, `discarded_draft_chars`)
        recs = load_format_failure_events(stats_dir=ws["stats_dir"])
        assert len(recs) == 1
        assert recs[0]["turn_id"] == pt1["turn_id"]
        assert recs[0]["reemit_attempted"] is True
        assert recs[0]["reemit_succeeded"] is True
        assert recs[0]["fallback_used"] is False
        assert recs[0]["discarded_draft_chars"] == len(bad_draft)
        assert "missing_shadow_close" in recs[0]["failed_assertions"]

        # Next turn's Runtime Inventory surfaces `format_failures_recent` visibly!
        llm2 = _ScriptedFormatLLM(
            stream_rounds=[
                [
                    StreamChunk(
                        "text",
                        "<shadow>Saw counter.</shadow>\nopened: neutral\nAll clear.\n<emotion>neutral | steady</emotion>",
                    ),
                    StreamChunk("done"),
                ]
            ]
        )
        list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt2["turn_id"],
                tier_id="cheap",
                client=llm2,
                models_cfg=cfg,
                **{k: v for k, v in ws.items() if k != "turns_db" and k != "locks_db"},
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
            )
        )
        inv_msg = llm2.stream_calls[0]["messages"][-1]["content"]
        assert (
            f"format_failures_recent: 1 (last {pt1['turn_id'][:8]}, missing_shadow_close (+3); logged=1; fallbacks=0; rescued=0)"
            in inv_msg
        )
        assert "nonzero=defect" not in inv_msg
        assert "=== FORMAT REMINDER ===" in inv_msg
        assert f"Previous turn ({pt1['turn_id'][:8]}" in inv_msg

    def test_persistent_empty_visible_after_reemit_stores_error_fences_raw_and_logs_structured_fallback(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        cfg = load_models_config()
        con = open_turns_db(ws["turns_db"])
        try:
            sess = create_session(con, title="Fenced Error Test", owner_username="host")
            create_turn(con, session_id=sess["session_id"], role="user", content="Speak.")
            pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        finally:
            con.close()

        bad1 = "<shadow>Still unclosed draft one"
        bad2 = "<shadow>Still unclosed draft two"
        llm = _ScriptedFormatLLM(
            stream_rounds=[
                [StreamChunk("text", bad1), StreamChunk("done")],
                [StreamChunk("text", bad2), StreamChunk("done")],
            ]
        )
        evs = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt1["turn_id"],
                tier_id="cheap",
                client=llm,
                models_cfg=cfg,
                **{k: v for k, v in ws.items() if k != "turns_db" and k != "locks_db"},
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
            )
        )
        done = next(e.data for e in evs if e.event == "done")
        assert done["status"] == "error"
        assert done["fallback_used"] is True
        assert done["reemit_attempted"] is True
        assert "[Format fallback:" in done["content"]
        assert bad2 in done["content"]

        # Must NEVER be stored in turns.sqlite as `status='done'` with `content=''`!
        con = open_turns_db(ws["turns_db"])
        try:
            row = get_turn(con, pt1["turn_id"])
            assert row is not None
            assert row["status"] == "error"
            assert "[Format fallback:" in row["content"]
            assert bad2 in row["content"]
        finally:
            con.close()

        # Logged at ERROR level + raw_model_logs + structured `format_failures.jsonl`
        err_logs = read_logs(source="companion", level="error", category="format", logs_dir=ws["logs_dir"])
        assert err_logs["companion_count"] >= 1
        assert (resolve_raw_model_logs_dir(ws["logs_dir"]) / f"{pt1['turn_id']}.json").is_file()

        recs = load_format_failure_events(stats_dir=ws["stats_dir"])
        assert len(recs) == 1
        assert recs[0]["turn_id"] == pt1["turn_id"]
        assert recs[0]["reemit_attempted"] is True
        assert recs[0]["reemit_succeeded"] is False
        assert recs[0]["fallback_used"] is True
        assert recs[0]["discarded_draft_chars"] == len(bad1)
        assert recs[0]["status_after"] == "error"

    def test_parser_rescued_misplaced_close_still_writes_diagnostic_record(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        cfg = load_models_config()
        con = open_turns_db(ws["turns_db"])
        try:
            sess = create_session(con, title="Rescue Telemetry", owner_username="host")
            create_turn(con, session_id=sess["session_id"], role="user", content="Goodnight.")
            pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        finally:
            con.close()

        misplaced = (
            "<shadow>Short note.\n"
            "opened: neutral\n"
            "Goodnight Sofia.\n"
            "<emotion>neutral | calm</emotion>\n"
            "</shadow>"
        )
        llm = _ScriptedFormatLLM(stream_rounds=[[StreamChunk("text", misplaced), StreamChunk("done")]])
        evs = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt1["turn_id"],
                tier_id="cheap",
                client=llm,
                models_cfg=cfg,
                **{k: v for k, v in ws.items() if k != "turns_db" and k != "locks_db"},
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
            )
        )
        assert len(llm.stream_calls) == 1
        done = next(e.data for e in evs if e.event == "done")
        assert done["content"] == "Goodnight Sofia."
        assert done["emotion"] == "neutral"
        assert done["emotion_source"] == "inline"

        recs = load_format_failure_events(stats_dir=ws["stats_dir"])
        assert len(recs) == 1
        assert recs[0]["rescued_by_parser"] is True
        assert "shadow_auto_closed:opened_line" in recs[0]["failed_assertions"]
        assert "misplaced_shadow_close" in recs[0]["failed_assertions"]


class TestStartTagReclassifiedAndEmDashMeasurement:
    def test_stream_parser_reclassified_and_displaced_opened_with_narrowed_exclusions(self) -> None:
        # 1. Non-slug `opened:` in start-tag slot is reclassified to body
        p1 = ShadowStreamParser()
        p1.feed("<shadow>Note.</shadow>\nopened: yes, I opened the drawer\nRest of reply.<emotion>neutral | ok</emotion>")
        p1.finish()
        assert p1.opened_line_reclassified is True
        assert p1.opened_line_reclassified_chars > 0
        assert p1.opened_line_reclassified_branch == "nl_invalid_slug"

        p1_stream = ShadowStreamParser()
        p1_stream.feed("<shadow>Note.</shadow>\nopened: yes, ")
        p1_stream.feed("not a slug.\n<emotion>neutral | ok</emotion>")
        p1_stream.finish()
        assert p1_stream.opened_line_reclassified is True
        assert p1_stream.opened_line_reclassified_branch == "partial_tail_mismatch"

        # 2. Displaced `opened: neutral` in plain body prose when start-tag capture failed
        p2 = ShadowStreamParser()
        p2.feed("<shadow>Note.</shadow>\nFirst sentence.\nopened: neutral\nSecond sentence.<emotion>neutral | ok</emotion>")
        p2.finish()
        assert p2.opened_emotion_raw == ""
        assert p2.displaced_opened_in_body is True

        # 3. Quoted `opened: neutral` in body prose AFTER a valid start tag does NOT fire
        p3 = ShadowStreamParser()
        p3.feed(
            "<shadow>Explaining format.</shadow>\n"
            "opened: happy\n"
            "A valid start tag looks like:\n"
            "opened: neutral\n"
            "That is the syntax.\n"
            "<emotion>happy | explaining</emotion>"
        )
        p3.finish()
        assert p3.opened_emotion_raw == "happy"
        assert p3.opened_line_reclassified is False
        assert p3.displaced_opened_in_body is False

        # 4. `opened: neutral` inside fenced code block or inline backticks NEVER fires
        p4 = ShadowStreamParser()
        p4.feed(
            "<shadow>Forgot opener.</shadow>\n"
            "No opener above.\n"
            "```text\n"
            "opened: neutral\n"
            "```\n"
            "`opened: calm`\n"
            "<emotion>neutral | ok</emotion>"
        )
        p4.finish()
        assert p4.opened_emotion_raw == ""
        assert p4.displaced_opened_in_body is False

    def test_start_tag_reclassified_ranks_above_auto_closed_and_surfaces_in_telemetry(
        self, tmp_path: Path
    ) -> None:
        from companion.tools.scaffold_read import read_telemetry_summary

        ws = _setup_workspace(tmp_path)
        cfg = load_models_config()
        con = open_turns_db(ws["turns_db"])
        try:
            sess = create_session(con, title="Reclassified Rank Test", owner_username="host")
            create_turn(con, session_id=sess["session_id"], role="user", content="Hi.")
            pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
            create_turn(con, session_id=sess["session_id"], role="user", content="Quote format?")
            pt2 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        finally:
            con.close()

        # Blank line auto-closes <shadow>; then `opened: happy (quiet)` fails slug validation -> reclassified
        text1 = (
            "<shadow>Brief note.\n\n"
            "opened: happy (quiet)\n"
            "Visible prose here.</shadow>"
            "<emotion>happy | steady</emotion>"
        )
        llm1 = _ScriptedFormatLLM(stream_rounds=[[StreamChunk("text", text1), StreamChunk("done")]])
        evs1 = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt1["turn_id"],
                tier_id="cheap",
                client=llm1,
                models_cfg=cfg,
                **{k: v for k, v in ws.items() if k != "turns_db" and k != "locks_db"},
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
            )
        )
        done1 = next(e.data for e in evs1 if e.event == "done")
        assert done1["status"] == "done"

        recs = load_format_failure_events(stats_dir=ws["stats_dir"])
        assert len(recs) == 1
        assert "start_tag_reclassified_as_body" in recs[0]["failed_assertions"]
        assert "shadow_auto_closed:blank_line" in recs[0]["failed_assertions"]
        assert recs[0]["primary_reason"] == "start_tag_reclassified_as_body"
        assert recs[0]["opened_line_reclassified_chars"] > 0

        telem = read_telemetry_summary(stream="format", stats_dir=ws["stats_dir"])
        assert telem["summary"]["by_assertion"]["start_tag_reclassified_as_body"] == 1
        assert telem["summary"]["by_primary_reason"]["start_tag_reclassified_as_body"] == 1
        assert telem["recent"][0]["opened_line_reclassified_chars"] > 0
        assert "shadow_auto_closed:blank_line" in telem["recent"][0]["failed_assertions"]

        # Turn 2: valid opened + quoted `opened: neutral` in body must NOT fail or add telemetry,
        # and Block 3 keeps `format_failures_recent` concise with `(+N)` for Turn 1!
        text2 = (
            "<shadow>Note.</shadow>\n"
            "opened: happy\n"
            "We discussed this tag:\n"
            "opened: neutral\n"
            "And everything stayed valid.\n"
            "<emotion>happy | clean</emotion>"
        )
        llm2 = _ScriptedFormatLLM(stream_rounds=[[StreamChunk("text", text2), StreamChunk("done")]])
        list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt2["turn_id"],
                tier_id="cheap",
                client=llm2,
                models_cfg=cfg,
                **{k: v for k, v in ws.items() if k != "turns_db" and k != "locks_db"},
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
            )
        )
        inv_msg = llm2.stream_calls[0]["messages"][-1]["content"]
        extra_cnt = len(recs[0]["failed_assertions"]) - 1
        assert (
            f"format_failures_recent: 1 (last {pt1['turn_id'][:8]}, "
            f"start_tag_reclassified_as_body (+{extra_cnt}); logged=1; fallbacks=0; rescued=1)"
        ) in inv_msg
        assert "nonzero=defect" not in inv_msg
        assert len(load_format_failure_events(stats_dir=ws["stats_dir"])) == 1

    def test_em_dash_measurement_unit_and_turn_loop_logging_without_rewriting(self, tmp_path: Path) -> None:
        from companion.engine.em_dash import measure_em_dashes

        sample = (
            "Plain prose — unprotected dash — right here.\n"
            "Don't panic — contractions don't swallow — and dogs' — possessives stay outside.\n"
            '"Double quoted — protected" and \'Single quoted — also protected\'.\n'
            "> Blockquote — protected line\n"
            "Inline `code — protected` span.\n"
            "```\n"
            "fence — protected\n"
            "```\n"
            '"Unclosed ambiguous quote — leaves tail protected\n'
        )
        m = measure_em_dashes(sample)
        assert m["rewriting_enabled"] is False
        assert m["raw_count"] == 11
        assert m["unprotected_count"] == 5
        assert m["protected_count"] == 6
        assert len(m["excerpts"]) == 10
        assert m["excerpts_truncated"] is True

        many = ("word — " * 15).strip()
        m_cap = measure_em_dashes(many)
        assert m_cap["raw_count"] == 15
        assert len(m_cap["excerpts"]) == 10
        assert m_cap["excerpts_truncated"] is True
        assert all(len(e["excerpt"]) <= 121 for e in m_cap["excerpts"])

        # Integration in turn_loop: verbatim storage + style log + Block 3 `prev_turn_em_dashes_stripped`
        ws = _setup_workspace(tmp_path)
        cfg = load_models_config()
        con = open_turns_db(ws["turns_db"])
        try:
            sess = create_session(con, title="Em Dash Gate", owner_username="host")
            create_turn(con, session_id=sess["session_id"], role="user", content="Speak normally.")
            pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
            create_turn(con, session_id=sess["session_id"], role="user", content="Next?")
            pt2 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        finally:
            con.close()

        reply1 = (
            "<shadow>Noted.</shadow>\n"
            "opened: neutral\n"
            'First thought — second thought, and "quoted — thought".\n'
            "<emotion>neutral | clear</emotion>"
        )
        llm1 = _ScriptedFormatLLM(stream_rounds=[[StreamChunk("text", reply1), StreamChunk("done")]])
        evs1 = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt1["turn_id"],
                tier_id="cheap",
                client=llm1,
                models_cfg=cfg,
                **{k: v for k, v in ws.items() if k != "turns_db" and k != "locks_db"},
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
            )
        )
        done1 = next(e.data for e in evs1 if e.event == "done")
        # Reply text stays completely unstripped while stripper is unbuilt
        assert done1["content"] == 'First thought — second thought, and "quoted — thought".'

        con = open_turns_db(ws["turns_db"])
        try:
            row1 = get_turn(con, pt1["turn_id"])
            assert row1 is not None
            assert row1["content"] == 'First thought — second thought, and "quoted — thought".'
        finally:
            con.close()

        style_logs = read_logs(source="companion", category="style", logs_dir=ws["logs_dir"])
        assert style_logs["companion_count"] == 1
        style_ev = style_logs["companion_events"][0]
        assert "raw=2, unprotected=1, stripped=0 (rewriting=off)" in style_ev["message"]
        assert style_ev["detail"]["raw_count"] == 2
        assert style_ev["detail"]["unprotected_count"] == 1
        assert style_ev["detail"]["protected_count"] == 1
        assert style_ev["detail"]["em_dashes_stripped"] == 0
        assert style_ev["detail"]["rewriting_enabled"] is False
        assert len(style_ev["detail"]["excerpts"]) == 2

        llm2 = _ScriptedFormatLLM(
            stream_rounds=[
                [
                    StreamChunk("text", "<shadow>Ok.</shadow>\nopened: neutral\nClean.\n<emotion>neutral | ok</emotion>"),
                    StreamChunk("done"),
                ]
            ]
        )
        list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt2["turn_id"],
                tier_id="cheap",
                client=llm2,
                models_cfg=cfg,
                **{k: v for k, v in ws.items() if k != "turns_db" and k != "locks_db"},
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
            )
        )
        inv2 = llm2.stream_calls[0]["messages"][-1]["content"]
        assert "prev_turn_em_dashes_stripped: 0 (measured_unprotected=1, raw=2, rewriting=off)" in inv2

    def test_solo_missing_closing_emotion_reemits_and_reminder_bypasses_retired_gate(
        self, tmp_path: Path
    ) -> None:
        """sug_81b078e2bf41: solo missing end <emotion> triggers re-emit; prev-turn directive survives retired gate."""
        from companion.auth import default_primary_speaker
        from companion.engine.prompt_layout import assemble_turn_prompt

        ws = _setup_workspace(tmp_path)
        cfg = load_models_config()
        con = open_turns_db(ws["turns_db"])
        try:
            sess = create_session(con, title="Solo Missing End Emotion", owner_username="host")
            create_turn(con, session_id=sess["session_id"], role="user", content="Reply.")
            pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        finally:
            con.close()

        llm1 = _ScriptedFormatLLM(
            stream_rounds=[
                [
                    StreamChunk(
                        "text",
                        "<shadow>Thinking.</shadow>\nopened: happy\nVisible prose with no closing tag.",
                    ),
                    StreamChunk("done"),
                ],
                [
                    StreamChunk(
                        "text",
                        "<shadow>Thinking.</shadow>\nopened: happy\nVisible prose fixed.\n<emotion>happy | fixed</emotion>",
                    ),
                    StreamChunk("done"),
                ],
            ]
        )
        evs1 = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt1["turn_id"],
                tier_id="cheap",
                client=llm1,
                models_cfg=cfg,
                **{k: v for k, v in ws.items() if k != "turns_db" and k != "locks_db"},
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
            )
        )
        assert len(llm1.stream_calls) == 2
        done1 = next(e.data for e in evs1 if e.event == "done")
        assert done1["emotion"] == "happy"
        assert done1["emotion_source"] == "inline"

        recs = load_format_failure_events(stats_dir=ws["stats_dir"])
        assert len(recs) == 1
        assert recs[0]["reemit_attempted"] is True
        assert recs[0]["reemit_succeeded"] is True
        assert recs[0]["fallback_used"] is False

        # Even when has_untagged_history=False (retired 50-turn gate), prev_turn_format_directive renders FORMAT REMINDER.
        assembled = assemble_turn_prompt(
            shelf_text="SHELF",
            speaker=default_primary_speaker(),
            allowed_emotion_labels=["neutral", "happy"],
            tool_names=[],
            messages=[{"role": "user", "content": "Next"}],
            prior_completed_turns=1,
            person_notes_exists=False,
            clock_block="CLOCK",
            carryover_block="",
            shelf_proposals_notice="",
            anchor_notice="",
            changelog_block="",
            matched_cues_block="",
            inventory_block="INV",
            has_untagged_history=False,
            prev_turn_format_directive="Previous turn (abc12345) missed format (missing_emotion_tag): close with <emotion>.",
        )
        b3 = str(assembled.messages[-1]["content"])
        assert "=== FORMAT REMINDER ===" in b3
        assert "Previous turn (abc12345) missed format (missing_emotion_tag)" in b3
