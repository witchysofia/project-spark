"""Tests for two-sample start/end emotion tagging (`sug_d9e2d63f0ed2` + `sug_df92ee21d973`).

Covers:
1. Start/end naming in prompts & docs (dropping 'provisional'/'terminal' vocabulary).
2. Sofia's bracket display rules (identical -> 1 emotion; single -> 1 emotion with zero
   missing-tag marker; both & different -> `<end> (started <start>)`) across both live
   SSE rendering and `session_view` page reload.
3. Mixed-series logging (`emotion_source`, `by_outcome`, `source_mix`, `revised` boolean,
   and backwards-compatible reading of legacy `terminal_present`/`provisional_only` rows).
4. Evidence-gated `=== FORMAT REMINDER ===` retirement (`< 10%` over trailing 50 turns),
   hysteresis hold (`10%–25%`), and automatic reinstatement (`> 25%`) wired into `run_turn()`.
5. Start-tag streaming display stripping (`opened: <slug>`) across arbitrary chunk splits.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from django.template.loader import render_to_string

from companion.config import ModelTierConfig, load_models_config
from companion.engine.raw_model_logs import resolve_raw_model_logs_dir
from companion.engine.stream_parser import ShadowStreamParser, validate_opened_emotion
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, get_meta, get_turn, open_turns_db
from companion.llm.client import CompletionResult, LLMClient, StreamChunk, ToolCall
from companion.logging_store import read_logs
from companion.memory.emotion_telemetry import (
    FORMAT_REMINDER_META_KEY,
    evaluate_format_reminder_gate,
    format_emotion_display,
    load_emotion_telemetry_events,
    record_emotion_telemetry_event,
    resolve_emotion_telemetry_path,
    summarize_emotion_telemetry,
)
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.views import _render_emotion_partial, _render_turn_meta


def _setup_workspace(tmp_path: Path) -> dict[str, Path]:
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    library_dir = materialize_starter_library(tmp_path / "library")
    return {
        "turns_db": tmp_path / "turns.sqlite",
        "locks_db": tmp_path / "locks.sqlite",
        "shelf_dir": shelf_dir,
        "library_dir": library_dir,
        "archive_dir": tmp_path / "archive",
        "backups_dir": tmp_path / "backups",
        "changes_dir": tmp_path / "changes",
        "logs_dir": tmp_path / "logs",
        "stats_dir": tmp_path / "stats",
    }


class _ScriptedHybridLLM(LLMClient):
    def __init__(
        self,
        stream_rounds: list[list[StreamChunk]],
        completions: list[CompletionResult] | None = None,
    ) -> None:
        self._rounds = list(stream_rounds)
        self._completions = list(completions or [])
        self.stream_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[StreamChunk]:
        self.stream_calls.append(
            {
                "tier": tier.chip_id,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tools": tools,
                "tool_choice": tool_choice,
            }
        )
        chunks = self._rounds.pop(0)
        for ch in chunks:
            yield ch

    def complete(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> CompletionResult:
        self.complete_calls.append({"tier": tier.chip_id, "messages": list(messages)})
        return self._completions.pop(0)


def _mk_comp(content: str, *, chip_id: str = "local") -> CompletionResult:
    return CompletionResult(
        content=content,
        tool_calls=(),
        chip_id=chip_id,
        model="qwen2.5:3b",
        endpoint="http://127.0.0.1:11434/v1/chat/completions",
        prompt_tokens=20,
        completion_tokens=4,
    )


class TestStreamParserStartTag:
    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 32])
    def test_strips_opened_line_after_shadow_across_arbitrary_chunks(self, chunk_size: int) -> None:
        raw = (
            "<shadow>Checking context carefully.</shadow>\n"
            "opened: intrigued\n\n"
            "Here is the visible reply.\n"
            "<emotion>satisfied | landed cleanly</emotion>"
        )
        p = ShadowStreamParser()
        events = []
        for i in range(0, len(raw), chunk_size):
            events.extend(p.feed(raw[i : i + chunk_size]))
        events.extend(p.finish())

        assert p.shadow_note == "Checking context carefully."
        assert p.opened_emotion_raw == "intrigued"
        assert p.visible_text == "Here is the visible reply."
        streamed_tokens = "".join(e.text for e in events if e.kind == "token")
        assert streamed_tokens == "Here is the visible reply.\n"
        assert "opened:" not in streamed_tokens
        assert "intrigued" not in streamed_tokens
        assert "<emotion>" not in streamed_tokens

    @pytest.mark.parametrize("chunk_size", [1, 3, 11])
    def test_strips_opened_line_without_shadow_and_strips_unknown_slug_from_display(
        self, chunk_size: int
    ) -> None:
        raw = "Opened: mystery_mood  \r\nDirect reply without shadow."
        p = ShadowStreamParser()
        events = []
        for i in range(0, len(raw), chunk_size):
            events.extend(p.feed(raw[i : i + chunk_size]))
        events.extend(p.finish())

        assert p.shadow_note == ""
        assert p.opened_emotion_raw == "mystery_mood"
        assert p.visible_text == "Direct reply without shadow."
        streamed_tokens = "".join(e.text for e in events if e.kind == "token")
        assert streamed_tokens == "Direct reply without shadow."
        lbl, err = p.extract_validated_opened_emotion({"neutral", "intrigued"})
        assert lbl is None
        assert "unknown_start_emotion_label" in err

    @pytest.mark.parametrize("chunk_size", [1, 2, 5, 32])
    @pytest.mark.parametrize(
        "prose",
        [
            "On the other hand, we should measure first.",
            "Opened the file and verified every offset.",
            "Opened: the log shows three consecutive misses.",
            "  Opened the door slowly.",
            "opened:",
        ],
    )
    def test_never_eats_normal_prose_starting_with_o_or_opened(
        self, chunk_size: int, prose: str
    ) -> None:
        raw = f"<shadow>Quick check.</shadow>\n{prose}"
        p = ShadowStreamParser()
        events = []
        for i in range(0, len(raw), chunk_size):
            events.extend(p.feed(raw[i : i + chunk_size]))
        events.extend(p.finish())

        assert p.opened_emotion_raw == ""
        expected = prose.lstrip(" \t\r\n")
        assert p.visible_text == expected
        streamed = "".join(e.text for e in events if e.kind == "token")
        assert streamed == expected

    def test_standalone_opened_line_at_eof_on_tool_round_is_stripped(self) -> None:
        raw = "<shadow>Checking block.</shadow>\nopened: intrigued"
        p = ShadowStreamParser()
        events = p.feed(raw)
        events.extend(p.finish())
        assert p.opened_emotion_raw == "intrigued"
        assert p.visible_text == ""
        assert [e for e in events if e.kind == "token"] == []

    def test_validate_opened_emotion_helper(self) -> None:
        assert validate_opened_emotion("intrigued", {"neutral", "intrigued"}) == ("intrigued", "")
        lbl, err = validate_opened_emotion("", {"neutral"})
        assert lbl is None and err == "missing_start_emotion"
        lbl2, err2 = validate_opened_emotion("made_up", {"neutral"})
        assert lbl2 is None and "unknown_start_emotion_label" in err2


class TestBracketDisplayAndTwoSampleOutcomes:
    def test_display_rules_all_four_cases_and_ui_partials(self) -> None:
        # 1. Both present & identical -> one emotion.
        assert (
            format_emotion_display("intrigued", opened_emotion="intrigued", emotion_source="inline")
            == "intrigued"
        )
        # 2. Both present & different -> `<end> (started <start>)`.
        assert (
            format_emotion_display("wistful", opened_emotion="intrigued", emotion_source="inline")
            == "wistful (started intrigued)"
        )
        # 3. Start-only -> single emotion, zero visual marker implying anything is missing!
        assert (
            format_emotion_display("intrigued", opened_emotion="intrigued", emotion_source="start_only")
            == "intrigued"
        )
        start_only_html = _render_emotion_partial(
            emotion="intrigued",
            emotion_reasoning="Start tag sample used.",
            emotion_source="start_only",
            opened_emotion="intrigued",
        )
        assert "emotion: intrigued" in start_only_html
        assert "opened" not in start_only_html
        assert "fallback" not in start_only_html
        assert "missing" not in start_only_html

        # 4. Revised turn renders bracket format in BOTH emotion details and turn header meta!
        revised_html = _render_emotion_partial(
            emotion="wistful",
            emotion_reasoning="shifted while writing",
            emotion_source="inline",
            opened_emotion="intrigued",
        )
        assert "emotion: wistful (started intrigued)" in revised_html
        assert "fallback" not in revised_html
        revised_meta = _render_turn_meta(
            chip_id="cheap",
            model="deepseek-flash",
            emotion="wistful",
            opened_emotion="intrigued",
            emotion_source="inline",
        )
        assert "wistful (started intrigued)" in revised_meta

        # 5. External fallback still marks fallback honestly.
        fb_html = _render_emotion_partial(
            emotion="guarded",
            emotion_reasoning="Fallback classifier used.",
            emotion_source="fallback",
            opened_emotion="",
        )
        assert "fallback" in fb_html

    def test_all_outcomes_start_end_naming_revisions_rehydration_and_legacy_compat(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        cfg = load_models_config()
        con = open_turns_db(ws["turns_db"])
        try:
            sess = create_session(con, title="Two-sample emotion test", owner_username="sofia")
            create_turn(con, session_id=sess["session_id"], role="user", content="Turn 1?")
            pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
            create_turn(con, session_id=sess["session_id"], role="user", content="Turn 2?")
            pt2 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
            create_turn(con, session_id=sess["session_id"], role="user", content="Turn 3?")
            pt3 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        finally:
            con.close()

        # 1. `both_present` WITH honest mid-reply revision (start: intrigued -> end: smug).
        llm1 = _ScriptedHybridLLM(
            stream_rounds=[
                [
                    StreamChunk(
                        "text",
                        "<shadow>Noticed a seam.</shadow>\nopened: intrigued\nThat seam held up cleanly.\n"
                        "<emotion>smug | turned out cleaner than expected</emotion>",
                    ),
                    StreamChunk("done", prompt_tokens=100, completion_tokens=30),
                ]
            ],
            completions=[],
        )
        evs1 = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt1["turn_id"],
                tier_id="cheap",
                client=llm1,
                models_cfg=cfg,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
                logs_dir=ws["logs_dir"],
                stats_dir=ws["stats_dir"],
            )
        )
        assert len(llm1.complete_calls) == 0
        sys1 = llm1.stream_calls[0]["system_prompt"]
        # Part 1 naming check: start tag / end tag present; 'provisional' / 'terminal' dropped!
        assert "start tag" in sys1.lower()
        assert "end tag" in sys1.lower()
        assert "provisional" not in sys1.lower()
        assert "terminal" not in sys1.lower()

        tokens1 = "".join(e.data["text"] for e in evs1 if e.event == "token")
        assert "opened:" not in tokens1
        assert "That seam held up cleanly." in tokens1
        done1 = next(e.data for e in evs1 if e.event == "done")
        assert done1["emotion"] == "smug"
        assert done1["emotion_display"] == "smug (started intrigued)"
        assert done1["emotion_source"] == "inline"
        assert done1["opened_emotion"] == "intrigued"
        assert done1["emotion_outcome"] == "both_present"
        assert done1["emotion_revised"] is True
        assert done1["content"] == "That seam held up cleanly."

        err_after_1 = read_logs(source="companion", level="error", category="emotion", logs_dir=ws["logs_dir"])
        assert err_after_1["companion_count"] == 0
        info_after_1 = read_logs(source="companion", level="info", category="emotion", logs_dir=ws["logs_dir"])
        assert info_after_1["companion_count"] == 1
        assert info_after_1["companion_events"][0]["detail"]["outcome"] == "both_present"
        assert info_after_1["companion_events"][0]["detail"]["revised"] is True

        # 2. `start_only` across a tool round (Round 0 emits `opened: neutral`, Round 1 omits end tag,
        # and the single pre-send re-emit also omits the end tag so it settles as `start_only`).
        llm2 = _ScriptedHybridLLM(
            stream_rounds=[
                [
                    StreamChunk("text", "<shadow>Checking human block.</shadow>\nopened: neutral"),
                    StreamChunk(
                        "done",
                        tool_calls=(ToolCall(id="tc1", name="load_block", arguments={"block_id": "human"}),),
                        prompt_tokens=110,
                        completion_tokens=12,
                    ),
                ],
                [
                    StreamChunk("text", "Checked it and everything lines up."),
                    StreamChunk("done", prompt_tokens=140, completion_tokens=18),
                ],
                [
                    StreamChunk("text", "<shadow>Checking human block.</shadow>\nopened: neutral\nChecked it and everything lines up."),
                    StreamChunk("done", prompt_tokens=140, completion_tokens=18),
                ],
            ],
            completions=[],
        )
        evs2 = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt2["turn_id"],
                tier_id="cheap",
                client=llm2,
                models_cfg=cfg,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
                logs_dir=ws["logs_dir"],
                stats_dir=ws["stats_dir"],
            )
        )
        assert len(llm2.complete_calls) == 0
        hist_assistant = [m for m in llm2.stream_calls[0]["messages"] if m["role"] == "assistant"]
        assert len(hist_assistant) == 1
        assert "opened: intrigued" in hist_assistant[0]["content"]
        assert "<emotion>smug | turned out cleaner than expected</emotion>" in hist_assistant[0]["content"]

        done2 = next(e.data for e in evs2 if e.event == "done")
        assert done2["emotion"] == "neutral"
        assert done2["emotion_display"] == "neutral"
        assert done2["emotion_source"] == "start_only"
        assert done2["opened_emotion"] == "neutral"
        assert done2["emotion_outcome"] == "start_only"
        assert done2["emotion_revised"] is False
        assert "Start tag sample used" in done2["emotion_reasoning"]
        assert (resolve_raw_model_logs_dir(ws["logs_dir"]) / f"{pt2['turn_id']}.json").is_file()
        warn_after_2 = read_logs(source="companion", level="warning", category="emotion_format", logs_dir=ws["logs_dir"])
        assert warn_after_2["companion_count"] == 1
        assert warn_after_2["companion_events"][0]["detail"]["outcome"] == "start_only"

        # 3. `neither`: missing BOTH start and end -> classifier fallback + ERROR log!
        llm3 = _ScriptedHybridLLM(
            stream_rounds=[
                [
                    StreamChunk("text", "<shadow>Short reply.</shadow>\nPlain reply with no emotion tags at all."),
                    StreamChunk("done", prompt_tokens=150, completion_tokens=15),
                ]
            ],
            completions=[_mk_comp("guarded")],
        )
        evs3 = list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt3["turn_id"],
                tier_id="cheap",
                client=llm3,
                models_cfg=cfg,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
                logs_dir=ws["logs_dir"],
                stats_dir=ws["stats_dir"],
            )
        )
        assert len(llm3.complete_calls) == 1
        done3 = next(e.data for e in evs3 if e.event == "done")
        assert done3["emotion"] == "guarded"
        assert done3["emotion_source"] == "fallback"
        assert done3["emotion_outcome"] == "neither"
        assert done3["emotion_revised"] is False

        # Verify SQLite persistence of `opened_emotion`.
        con = open_turns_db(ws["turns_db"])
        try:
            assert get_turn(con, pt1["turn_id"])["opened_emotion"] == "intrigued"
            assert get_turn(con, pt2["turn_id"])["opened_emotion"] == "neutral"
            assert get_turn(con, pt3["turn_id"])["opened_emotion"] == ""
        finally:
            con.close()

        # Append two legacy-format rows (matching the first 43 live turns) and verify seamless rollup!
        telem_path = resolve_emotion_telemetry_path(ws["stats_dir"])
        with telem_path.open("a", encoding="utf-8") as fh:
            fh.write(
                json.dumps(
                    {
                        "timestamp_utc": "2026-11-27T00:16:22Z",
                        "turn_id": "legacy_1",
                        "outcome": "terminal_present",
                        "settled_emotion": "wistful",
                        "emotion_source": "inline",
                        "terminal_emotion": "wistful",
                        "opened_emotion": "intrigued",
                        "revised": True,
                    }
                )
                + "\n"
            )
            fh.write(
                json.dumps(
                    {
                        "timestamp_utc": "2026-11-27T00:16:59Z",
                        "turn_id": "legacy_2",
                        "outcome": "provisional_only",
                        "settled_emotion": "intrigued",
                        "emotion_source": "provisional",
                        "terminal_error": "missing_emotion_tag",
                        "opened_emotion": "intrigued",
                        "revised": False,
                    }
                )
                + "\n"
            )

        records = load_emotion_telemetry_events(stats_dir=ws["stats_dir"])
        assert len(records) == 5
        summary = summarize_emotion_telemetry(stats_dir=ws["stats_dir"])
        assert summary["total_turns"] == 5
        assert summary["by_outcome"] == {
            "both_present": 2,
            "end_only": 0,
            "start_only": 2,
            "neither": 1,
        }
        assert summary["source_mix"] == {
            "inline": 2,
            "start_only": 2,
            "fallback": 1,
        }
        assert summary["revised_count"] == 2
        assert summary["revision_rate_among_both_present"] == 1.0
        assert summary["end_tag_miss_rate"] == 0.6  # (2 start_only + 1 neither) / 5
        raw_jsonl = telem_path.read_text(encoding="utf-8")
        assert "That seam held up cleanly." not in raw_jsonl


class TestEvidenceGatedFormatReminderRetirement:
    def _seed_telemetry(self, stats_dir: Path, outcomes: list[str]) -> None:
        for idx, outcome in enumerate(outcomes):
            record_emotion_telemetry_event(
                turn_id=f"t_{idx}",
                session_id="s1",
                chip_id="cheap",
                model="deepseek-flash",
                turn_mode="chat",
                tool_rounds=0,
                completion_tokens=100,
                outcome=outcome,
                settled_emotion="neutral",
                emotion_source=(
                    "inline"
                    if outcome in ("both_present", "end_only")
                    else "start_only"
                    if outcome == "start_only"
                    else "fallback"
                ),
                end_emotion="neutral" if outcome in ("both_present", "end_only") else "",
                end_error="" if outcome in ("both_present", "end_only") else "missing_emotion_tag",
                start_emotion="neutral" if outcome != "neither" else "",
                revised=False,
                stats_dir=stats_dir,
            )

    def test_hysteresis_thresholds_50_turn_window(self, tmp_path: Path) -> None:
        stats_dir = tmp_path / "stats"
        # Fewer than 50 turns with 0% misses -> must NOT retire yet!
        self._seed_telemetry(stats_dir, ["both_present"] * 49)
        g0 = evaluate_format_reminder_gate(prev_retired=False, stats_dir=stats_dir)
        assert g0["retired"] is False
        assert g0["transition"] == "none"

        # 50th turn lands with 0% misses (< 10%) -> retires!
        self._seed_telemetry(stats_dir, ["both_present"])
        g1 = evaluate_format_reminder_gate(prev_retired=False, stats_dir=stats_dir)
        assert g1["retired"] is True
        assert g1["transition"] == "retired"
        assert g1["trailing_end_miss_rate"] == 0.0

        # Add 12 misses (24% <= 25% hysteresis band) -> stays retired!
        self._seed_telemetry(stats_dir, ["start_only"] * 12)
        g2 = evaluate_format_reminder_gate(prev_retired=True, stats_dir=stats_dir)
        assert g2["retired"] is True
        assert g2["transition"] == "none"
        assert g2["trailing_end_miss_rate"] == 0.24

        # One more miss (13/50 = 26% > 25%) -> reinstates automatically!
        self._seed_telemetry(stats_dir, ["start_only"])
        g3 = evaluate_format_reminder_gate(prev_retired=True, stats_dir=stats_dir)
        assert g3["retired"] is False
        assert g3["transition"] == "reinstated"
        assert g3["trailing_end_miss_rate"] == 0.26

        # Drop to exactly 10% (5/50 = 0.10, NOT strictly < 0.10) -> stays active!
        stats_dir_2 = tmp_path / "stats2"
        self._seed_telemetry(stats_dir_2, ["both_present"] * 45 + ["start_only"] * 5)
        g4 = evaluate_format_reminder_gate(prev_retired=False, stats_dir=stats_dir_2)
        assert g4["retired"] is False
        assert g4["transition"] == "none"

        # Drop to 8% (4/50 = 0.08 < 0.10) -> retires!
        stats_dir_3 = tmp_path / "stats3"
        self._seed_telemetry(stats_dir_3, ["both_present"] * 46 + ["start_only"] * 4)
        g5 = evaluate_format_reminder_gate(prev_retired=False, stats_dir=stats_dir_3)
        assert g5["retired"] is True
        assert g5["transition"] == "retired"

    def test_turn_loop_retires_and_reinstates_format_reminder_in_block3(
        self, tmp_path: Path
    ) -> None:
        ws = _setup_workspace(tmp_path)
        cfg = load_models_config()
        con = open_turns_db(ws["turns_db"])
        try:
            sess = create_session(con, title="Gate test", owner_username="sofia")
            # Seed one earlier untagged assistant turn so `_has_untagged_assistant_messages` is True!
            create_turn(con, session_id=sess["session_id"], role="user", content="Earlier?")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                status="done",
                content="Earlier reply missing end tag.",
                shadow_note="Old turn.",
                emotion="neutral",
                emotion_source="start_only",
                opened_emotion="neutral",
            )
            create_turn(con, session_id=sess["session_id"], role="user", content="Turn after retire?")
            pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
            create_turn(con, session_id=sess["session_id"], role="user", content="Turn after reinstate?")
            pt2 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        finally:
            con.close()

        # 48/50 both_present, 2/50 start_only = 4% (< 10%) -> retires FORMAT REMINDER!
        self._seed_telemetry(ws["stats_dir"], ["both_present"] * 48 + ["start_only"] * 2)
        llm1 = _ScriptedHybridLLM(
            stream_rounds=[
                [
                    StreamChunk(
                        "text",
                        "<shadow>Clean.</shadow>\nopened: neutral\nShort answer.\n<emotion>neutral | steady</emotion>",
                    ),
                    StreamChunk("done"),
                ]
            ]
        )
        list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt1["turn_id"],
                tier_id="cheap",
                client=llm1,
                models_cfg=cfg,
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
                logs_dir=ws["logs_dir"],
                stats_dir=ws["stats_dir"],
            )
        )
        assert "=== FORMAT REMINDER ===" not in llm1.stream_calls[0]["messages"][-1]["content"]
        con = open_turns_db(ws["turns_db"])
        try:
            saved_gate = json.loads(get_meta(con, FORMAT_REMINDER_META_KEY) or "{}")
            assert saved_gate["retired"] is True
        finally:
            con.close()

        # Now push trailing 50-turn end-tag miss rate to 30% (> 25%) -> auto-reinstates!
        self._seed_telemetry(ws["stats_dir"], ["start_only"] * 15)
        llm2 = _ScriptedHybridLLM(
            stream_rounds=[
                [
                    StreamChunk(
                        "text",
                        "<shadow>Back on track.</shadow>\nopened: neutral\nReinstated.\n<emotion>neutral | steady</emotion>",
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
                turns_db_path=ws["turns_db"],
                locks_db_path=ws["locks_db"],
                shelf_dir=ws["shelf_dir"],
                library_dir=ws["library_dir"],
                archive_dir=ws["archive_dir"],
                backups_dir=ws["backups_dir"],
                changes_dir=ws["changes_dir"],
                logs_dir=ws["logs_dir"],
                stats_dir=ws["stats_dir"],
            )
        )
        assert "=== FORMAT REMINDER ===" in llm2.stream_calls[0]["messages"][-1]["content"]
        con = open_turns_db(ws["turns_db"])
        try:
            saved_gate_2 = json.loads(get_meta(con, FORMAT_REMINDER_META_KEY) or "{}")
            assert saved_gate_2["retired"] is False
        finally:
            con.close()


def test_emotion_telemetry_per_label_distribution_and_unknown_inline_counts(tmp_path: Path) -> None:
    from companion.tools.scaffold_read import read_telemetry_summary

    stats_dir = tmp_path / "stats"
    shelf_dir = tmp_path / "shelf"
    logs_dir = tmp_path / "logs"
    materialize_starter_shelf(shelf_dir)

    rows = [
        ("t1", "both_present", "happy", "inline"),
        ("t2", "both_present", "happy", "inline"),
        ("t3", "end_only", "wry_curiosity", "inline"),
        ("t4", "both_present", "neutral", "inline"),
        ("t5", "start_only", "unlisted_start_only", "start_only"),
        ("t6", "neither", "neutral", "fallback"),
    ]
    for tid, outcome, settled, source in rows:
        record_emotion_telemetry_event(
            turn_id=tid,
            session_id="s_dist",
            chip_id="cheap",
            model="deepseek-flash",
            turn_mode="chat",
            tool_rounds=0,
            completion_tokens=80,
            outcome=outcome,
            settled_emotion=settled,
            emotion_source=source,
            end_emotion=settled if source == "inline" else "",
            end_error="" if source == "inline" else "missing_emotion_tag",
            start_emotion=settled if outcome != "neither" else "",
            revised=False,
            stats_dir=stats_dir,
        )

    summary = summarize_emotion_telemetry(stats_dir=stats_dir, shelf_dir=shelf_dir)
    assert summary["by_settled_label"] == {
        "happy": 2,
        "neutral": 2,
        "unlisted_start_only": 1,
        "wry_curiosity": 1,
    }
    assert summary["by_inline_label"] == {
        "happy": 2,
        "neutral": 1,
        "wry_curiosity": 1,
    }
    # Only non-neutral inline labels not present on emotions.md count as unknown_inline_labels.
    assert summary["unknown_inline_labels"] == {"wry_curiosity": 1}
    assert summary["unknown_inline_label_count"] == 1

    tool_out = read_telemetry_summary(
        stream="emotion",
        stats_dir=stats_dir,
        shelf_dir=shelf_dir,
        logs_dir=logs_dir,
    )
    assert tool_out["ok"] is True
    assert tool_out["summary"]["by_inline_label"] == summary["by_inline_label"]
    assert tool_out["summary"]["unknown_inline_labels"] == {"wry_curiosity": 1}
    assert tool_out["summary"]["unknown_inline_label_count"] == 1


def test_emotion_format_warnings_and_applied_adjustment_observability(tmp_path: Path) -> None:
    """sug_7edb74d2c104: surface turn-level emotion_format warnings and applied_adjustment."""
    from companion.tools.scaffold_read import read_telemetry_summary

    ws = _setup_workspace(tmp_path)
    cfg = load_models_config()
    con = open_turns_db(ws["turns_db"])
    try:
        sess = create_session(con, title="Format observability", owner_username="sofia")
        create_turn(con, session_id=sess["session_id"], role="user", content="First message.")
        pt1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        create_turn(con, session_id=sess["session_id"], role="user", content="Second message.")
        pt2 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        create_turn(con, session_id=sess["session_id"], role="user", content="Third message.")
        pt3 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    # Turn 1: inline non-neutral -> applied_adjustment == +0.10, no emotion_format warning.
    llm1 = _ScriptedHybridLLM(
        stream_rounds=[
            [
                StreamChunk(
                    "text",
                    "<shadow>Clear reply.</shadow>\nopened: intrigued\n"
                    "Here is the answer.\n"
                    "<emotion>intrigued | stayed curious</emotion>",
                ),
                StreamChunk("done", prompt_tokens=100, completion_tokens=20),
            ]
        ],
        completions=[],
    )
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt1["turn_id"],
            tier_id="cheap",
            client=llm1,
            models_cfg=cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            logs_dir=ws["logs_dir"],
            stats_dir=ws["stats_dir"],
        )
    )

    # Turn 2: start_only non-neutral (persists past single re-emit) -> forfeits +0.10 -> applied_adjustment == 0.0 + warning.
    llm2 = _ScriptedHybridLLM(
        stream_rounds=[
            [
                StreamChunk(
                    "text",
                    "<shadow>Missed the closing tag.</shadow>\nopened: intrigued\n"
                    "Answer without a closing tag.",
                ),
                StreamChunk("done", prompt_tokens=110, completion_tokens=18),
            ],
            [
                StreamChunk(
                    "text",
                    "<shadow>Still missed the closing tag.</shadow>\nopened: intrigued\n"
                    "Answer without a closing tag.",
                ),
                StreamChunk("done", prompt_tokens=110, completion_tokens=18),
            ],
        ],
        completions=[],
    )
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt2["turn_id"],
            tier_id="cheap",
            client=llm2,
            models_cfg=cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            logs_dir=ws["logs_dir"],
            stats_dir=ws["stats_dir"],
        )
    )

    # Turn 3: neither (fallback) -> applied_adjustment == 0.0 + emotion_format warning.
    llm3 = _ScriptedHybridLLM(
        stream_rounds=[
            [
                StreamChunk("text", "<shadow>No tags.</shadow>\nBare reply."),
                StreamChunk("done", prompt_tokens=120, completion_tokens=14),
            ]
        ],
        completions=[_mk_comp("guarded")],
    )
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pt3["turn_id"],
            tier_id="cheap",
            client=llm3,
            models_cfg=cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            logs_dir=ws["logs_dir"],
            stats_dir=ws["stats_dir"],
        )
    )

    fmt_warns = read_logs(
        source="companion",
        level="warning",
        category="emotion_format",
        logs_dir=ws["logs_dir"],
    )
    assert fmt_warns["companion_count"] == 2
    by_tid = {ev["detail"]["turn_id"]: ev["detail"] for ev in fmt_warns["companion_events"]}
    assert pt1["turn_id"] not in by_tid
    assert by_tid[pt2["turn_id"]]["emotion_source"] == "start_only"
    assert by_tid[pt2["turn_id"]]["opened_emotion"] == "intrigued"
    assert by_tid[pt2["turn_id"]]["applied_adjustment"] == 0.0
    assert by_tid[pt3["turn_id"]]["emotion_source"] == "fallback"
    assert by_tid[pt3["turn_id"]]["opened_emotion"] == ""
    assert by_tid[pt3["turn_id"]]["applied_adjustment"] == 0.0

    # Persisted emotion_telemetry.jsonl + read_telemetry_summary(stream="emotion")
    events = load_emotion_telemetry_events(stats_dir=ws["stats_dir"])
    ev_by_tid = {ev["turn_id"]: ev for ev in events}
    assert ev_by_tid[pt1["turn_id"]]["applied_adjustment"] == 0.10
    assert ev_by_tid[pt2["turn_id"]]["applied_adjustment"] == 0.0
    assert ev_by_tid[pt3["turn_id"]]["applied_adjustment"] == 0.0

    tool_out = read_telemetry_summary(
        stream="emotion",
        stats_dir=ws["stats_dir"],
        shelf_dir=ws["shelf_dir"],
        logs_dir=ws["logs_dir"],
    )
    assert tool_out["ok"] is True
    assert tool_out["summary"]["zero_adjustment_end_miss_count"] == 2
    assert tool_out["summary"]["forfeited_non_neutral_start_only_count"] == 1
    recent_by_tid = {r["turn_id"]: r for r in tool_out["recent"]}
    assert recent_by_tid[pt1["turn_id"]]["applied_adjustment"] == 0.10
    assert recent_by_tid[pt2["turn_id"]]["applied_adjustment"] == 0.0
    assert recent_by_tid[pt3["turn_id"]]["applied_adjustment"] == 0.0

