"""Tests for `sug_16b7ac7c4ead` and `sug_87744c21af49`:
- Literal control markup & typed closing block detection and display/history stripping
- Protocol-gated `find_format_failure_for_turn` `action_hints`
- Era-split `summarize_format_failures_for_tool` (`tool_v1` vs `legacy_tags`, cutoff `2026-12-13`)
- History rehydration under `tool_v1` (pure visible prose, no `<shadow>`/`opened:`/`<emotion>`)
- `show_format_reminder` suppression under `tool_v1`
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from companion.engine.turn_loop import (
    _format_assistant_history_content,
    _recent_messages_from_turns,
    run_turn,
)
from companion.guards.db import create_session, create_turn, list_session_turns, open_turns_db
from companion.llm.client import StreamChunk, ToolCall
from companion.memory.format_failures import (
    FORMAT_PROTOCOL_CUTOFF_DATE,
    FORMAT_PROTOCOL_LEGACY,
    FORMAT_PROTOCOL_TOOL,
    detect_literal_control_markup,
    find_format_failure_for_turn,
    load_format_failure_events,
    record_format_failure_event,
    strip_literal_control_markup_for_display,
    summarize_format_failures_for_tool,
)
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.templatetags.companion_tags import render_assistant_markdown


def test_detect_literal_control_markup_real_shapes_and_zero_false_positives():
    # Azoth shape 1: bare malformed `<turn_close">`
    det1 = detect_literal_control_markup("Resposta normal.\n\n<turn_close\">")
    assert det1["detected"] is True
    assert det1["has_typed_closing_block"] is True
    assert "<turn_close>" in det1["matched_tokens"]
    assert det1["line_indices"] == [3]
    cleaned1, _ = strip_literal_control_markup_for_display("Resposta normal.\n\n<turn_close\">")
    assert cleaned1 == "Resposta normal."

    # Morgana shape 1: full typed closing block
    morgana_reply = (
        "O achado está registrado.\n\n"
        "<turn_close>\n"
        "closing_label: neutral\n"
        "closing_reason: Tudo conferido e fechado.\n"
        "note_reflective: Segredo interno que não deveria vazar.\n"
        "</turn_close>"
    )
    det2 = detect_literal_control_markup(morgana_reply)
    assert det2["detected"] is True
    assert det2["has_typed_closing_block"] is True
    assert "<turn_close>" in det2["matched_tokens"]
    assert "closing_label:" in det2["matched_tokens"]
    assert "</turn_close>" in det2["matched_tokens"]
    assert det2["line_indices"] == [3, 4, 5, 6, 7]
    # Zero reply prose leaked in matched_tokens
    assert all("Segredo" not in tok and "conferido" not in tok for tok in det2["matched_tokens"])
    cleaned2, _ = strip_literal_control_markup_for_display(morgana_reply)
    assert cleaned2 == "O achado está registrado."

    # Morgana shape 2: bare trailing closing_label / closing_reason / note_reflective run without tags
    bare_run = (
        "Concordo com os dois pontos.\n\n"
        "closing_label: intrigued\n"
        "closing_reason: Boa leitura.\n"
        "note_reflective: Fica anotado."
    )
    det3 = detect_literal_control_markup(bare_run)
    assert det3["detected"] is True
    assert det3["has_typed_closing_block"] is True
    cleaned3, _ = strip_literal_control_markup_for_display(bare_run)
    assert cleaned3 == "Concordo com os dois pontos."

    # Morgana shape 3: XML-attribute style ending with `</turn_close>`
    attr_reply = (
        "Resposta clara.\n"
        "<turn_close>\n"
        'note_reflective="Nota interna."</turn_close>'
    )
    det4 = detect_literal_control_markup(attr_reply)
    assert det4["detected"] is True
    assert det4["has_typed_closing_block"] is True
    cleaned4, _ = strip_literal_control_markup_for_display(attr_reply)
    assert cleaned4 == "Resposta clara."

    # Zero false positives: inline backticks & fenced code blocks
    safe_prose = (
        "Vou prestar atenção agora: nada de `<turn_close>` escrito na prosa.\n"
        "O bloco `<turn_context>` também não conta.\n"
        "```xml\n"
        "<turn_close>\n"
        "closing_label: neutral\n"
        "</turn_close>\n"
        "```\n"
        "E seguimos em frente."
    )
    det_safe = detect_literal_control_markup(safe_prose)
    assert det_safe["detected"] is False
    assert det_safe["matched_tokens"] == []
    assert det_safe["line_indices"] == []


def test_find_format_failure_for_turn_gates_action_hints_by_protocol(tmp_path: Path):
    stats_dir = tmp_path / "stats"
    record_format_failure_event(
        turn_id="turn_tool_001",
        session_id="sess_1",
        chip_id="cheap",
        model="deepseek-flash",
        failed_assertions=["literal_control_markup", "typed_closing_block"],
        primary_reason="literal_control_markup",
        reemit_attempted=False,
        reemit_succeeded=False,
        fallback_used=False,
        format_protocol=FORMAT_PROTOCOL_TOOL,
        matched_tokens=["<turn_close>", "</turn_close>"],
        line_indices=[5, 6],
        stats_dir=stats_dir,
        now_utc=dt.datetime(2026, 12, 14, 1, 0, tzinfo=dt.timezone.utc),
    )
    record_format_failure_event(
        turn_id="turn_legacy_001",
        session_id="sess_1",
        chip_id="cheap",
        model="deepseek-flash",
        failed_assertions=["missing_emotion_tag", "missing_shadow_close"],
        primary_reason="missing_emotion_tag",
        reemit_attempted=True,
        reemit_succeeded=False,
        fallback_used=True,
        format_protocol=FORMAT_PROTOCOL_LEGACY,
        stats_dir=stats_dir,
        now_utc=dt.datetime(2026, 12, 11, 10, 0, tzinfo=dt.timezone.utc),
    )

    tool_hint = find_format_failure_for_turn(
        "turn_tool_001",
        format_protocol=FORMAT_PROTOCOL_TOOL,
        stats_dir=stats_dir,
    )
    assert tool_hint is not None
    assert tool_hint["format_protocol"] == FORMAT_PROTOCOL_TOOL
    assert "turn_close" in tool_hint["instruction_line"]
    assert "<emotion>" not in tool_hint["instruction_line"]
    assert "</shadow>" not in tool_hint["instruction_line"]
    assert "opened:" not in tool_hint["instruction_line"]

    # Even if a legacy event is looked up while active protocol is `tool_v1`, never emit legacy hints!
    cross_hint = find_format_failure_for_turn(
        "turn_legacy_001",
        format_protocol=FORMAT_PROTOCOL_TOOL,
        stats_dir=stats_dir,
    )
    assert cross_hint is not None
    assert "<emotion>" not in cross_hint["instruction_line"]
    assert "</shadow>" not in cross_hint["instruction_line"]
    assert "turn_close" in cross_hint["instruction_line"]

    # Under explicit legacy mode, legacy hints still work
    legacy_hint = find_format_failure_for_turn(
        "turn_legacy_001",
        format_protocol=FORMAT_PROTOCOL_LEGACY,
        stats_dir=stats_dir,
    )
    assert legacy_hint is not None
    assert "<emotion>label | brief reason</emotion>" in legacy_hint["instruction_line"]
    assert "</shadow>" in legacy_hint["instruction_line"]


def test_summarize_format_failures_for_tool_splits_by_era(tmp_path: Path):
    stats_dir = tmp_path / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    # Seed an older pre-cutoff record WITHOUT an explicit `format_protocol` key (exact live file shape)
    old_line = json.dumps(
        {
            "timestamp_utc": "2026-12-12T10:00:00Z",
            "turn_id": "t_old",
            "session_id": "s1",
            "chip_id": "cheap",
            "model": "deepseek-flash",
            "failed_assertions": ["missing_emotion_tag"],
            "primary_reason": "missing_emotion_tag",
            "reemit_attempted": False,
            "reemit_succeeded": False,
            "fallback_used": True,
            "rescued_by_parser": False,
        }
    )
    (stats_dir / "format_failures.jsonl").write_text(old_line + "\n", encoding="utf-8")

    # Add a tool_v1 record
    record_format_failure_event(
        turn_id="t_new",
        session_id="s2",
        chip_id="cheap",
        model="deepseek-flash",
        failed_assertions=["literal_control_markup", "typed_closing_block"],
        primary_reason="literal_control_markup",
        reemit_attempted=False,
        reemit_succeeded=False,
        fallback_used=False,
        format_protocol=FORMAT_PROTOCOL_TOOL,
        matched_tokens=["<turn_close>", "</turn_close>"],
        line_indices=[15, 16],
        stats_dir=stats_dir,
        now_utc=dt.datetime(2026, 12, 14, 1, 29, tzinfo=dt.timezone.utc),
    )

    out = summarize_format_failures_for_tool(
        stats_dir=stats_dir,
        now_utc=dt.datetime(2026, 12, 14, 12, 0, tzinfo=dt.timezone.utc),
    )
    assert out["cutoff_date"] == FORMAT_PROTOCOL_CUTOFF_DATE
    by_era = out["summary"]["by_era"]
    assert by_era[FORMAT_PROTOCOL_LEGACY]["total_events"] == 1
    assert by_era[FORMAT_PROTOCOL_LEGACY]["by_primary_reason"] == {"missing_emotion_tag": 1}
    assert by_era[FORMAT_PROTOCOL_TOOL]["total_events"] == 1
    assert by_era[FORMAT_PROTOCOL_TOOL]["by_primary_reason"] == {"literal_control_markup": 1}
    assert out["recent"][0]["format_protocol"] == FORMAT_PROTOCOL_LEGACY
    assert out["recent"][0]["is_legacy_era"] is True
    assert out["recent"][1]["format_protocol"] == FORMAT_PROTOCOL_TOOL
    assert out["recent"][1]["is_legacy_era"] is False
    assert out["recent"][1]["matched_tokens"] == ["<turn_close>", "</turn_close>"]
    assert out["recent"][1]["line_indices"] == [15, 16]


def test_history_rehydration_omits_retired_tags_under_tool_v1():
    row = {
        "turn_id": "t1",
        "role": "assistant",
        "status": "done",
        "content": "Aqui vai a resposta.\n\n<turn_close>\nclosing_label: neutral\n</turn_close>",
        "shadow_note": "Nota privada de abertura.",
        "opened_emotion": "neutral",
        "emotion": "neutral",
        "emotion_source": "inline",
        "emotion_reasoning": "estável",
    }
    silent_row = {
        "turn_id": "t2",
        "role": "assistant",
        "status": "read_no_reply",
        "content": "",
        "shadow_note": "Silêncio deliberado.",
        "silence_kind": "deliberate",
        "silence_reason": "nada a acrescentar",
    }

    # Under tool_v1: pure visible prose only (stripped of leaked control tags), no <shadow>/opened:/<emotion>
    tool_rendered = _format_assistant_history_content(row, tool_turn_format_active=True)
    assert tool_rendered == "Aqui vai a resposta."
    assert "<shadow>" not in tool_rendered
    assert "opened:" not in tool_rendered
    assert "<emotion>" not in tool_rendered
    assert "<turn_close>" not in tool_rendered

    tool_silent = _format_assistant_history_content(silent_row, tool_turn_format_active=True)
    assert "<shadow>" not in tool_silent
    assert "kind=deliberate" in tool_silent

    # Under legacy mode: preserves inline rehydration for backward compatibility
    legacy_rendered = _format_assistant_history_content(row, tool_turn_format_active=False)
    assert "<shadow>Nota privada de abertura.</shadow>" in legacy_rendered
    assert "opened: neutral" in legacy_rendered
    assert "<emotion>neutral | estável</emotion>" in legacy_rendered

    legacy_silent = _format_assistant_history_content(silent_row, tool_turn_format_active=False)
    assert "<shadow>Silêncio deliberado.</shadow>" in legacy_silent

    # `_recent_messages_from_turns` threads `tool_turn_format_active` cleanly
    msgs, _ = _recent_messages_from_turns([row, silent_row], exclude_turn_id="", tool_turn_format_active=True)
    assert msgs[0]["content"] == "Aqui vai a resposta."
    assert "<shadow>" not in msgs[1]["content"]


def test_render_assistant_markdown_strips_typed_closing_block_when_tool_format_enabled(monkeypatch):
    import companion.config as cfg_mod

    raw = "Resposta limpa.\n\n<turn_close>\nclosing_label: neutral\n</turn_close>"
    monkeypatch.setattr(
        cfg_mod,
        "load_companion_config",
        lambda *_a, **_kw: SimpleNamespace(tool_turn_format_enabled=True, em_dash_strip_enabled=False),
    )
    rendered_on = str(render_assistant_markdown(raw))
    assert "Resposta limpa." in rendered_on
    assert "turn_close" not in rendered_on
    assert "closing_label" not in rendered_on

    monkeypatch.setattr(
        cfg_mod,
        "load_companion_config",
        lambda *_a, **_kw: SimpleNamespace(tool_turn_format_enabled=False, em_dash_strip_enabled=False),
    )
    rendered_off = str(render_assistant_markdown(raw))
    assert "closing_label" in rendered_off


class _TwoTurnLeakFakeLLM:
    """Turn 1 emits a hand-typed `<turn_close>` block in visible prose; Turn 2 captures prompt messages."""

    def __init__(self) -> None:
        self.calls: list[dict] = []
        self.turn_no = 0
        self.round_in_turn = 0

    def stream_chat(self, _tier, *, system_prompt: str, messages: list[dict], **_kw):
        self.calls.append({"system_prompt": system_prompt, "messages": [dict(m) for m in messages]})
        self.round_in_turn += 1
        if self.turn_no == 1:
            if self.round_in_turn == 1:
                yield StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "call_open_1",
                            "turn_open",
                            {
                                "opening_label": "neutral",
                                "opening_reason": "steady",
                                "note_prospective": "none",
                                "claim": "none",
                            },
                        ),
                    ),
                    model="fake-model",
                    endpoint="http://localhost:1/v1",
                    prompt_tokens=50,
                    completion_tokens=10,
                )
                return
            yield StreamChunk(
                "text",
                (
                    "Aqui está a resposta real.\n\n"
                    "<turn_close>\n"
                    "closing_label: neutral\n"
                    "closing_reason: fechado\n"
                    "note_reflective: nota secreta\n"
                    "</turn_close>"
                ),
            )
            yield StreamChunk(
                "done",
                tool_calls=(
                    ToolCall(
                        "call_close_1",
                        "turn_close",
                        {
                            "closing_label": "neutral",
                            "closing_reason": "steady",
                            "note_reflective": "clean",
                        },
                    ),
                ),
                model="fake-model",
                endpoint="http://localhost:1/v1",
                prompt_tokens=60,
                completion_tokens=20,
            )
            return
        # Turn 2
        if self.round_in_turn == 1:
            yield StreamChunk(
                "done",
                tool_calls=(
                    ToolCall(
                        "call_open_2",
                        "turn_open",
                        {
                            "opening_label": "neutral",
                            "opening_reason": "steady",
                            "note_prospective": "none",
                            "claim": "none",
                        },
                    ),
                ),
                model="fake-model",
                endpoint="http://localhost:1/v1",
                prompt_tokens=50,
                completion_tokens=10,
            )
            return
        yield StreamChunk("text", "Segunda resposta sem tags.")
        yield StreamChunk(
            "done",
            tool_calls=(
                ToolCall(
                    "call_close_2",
                    "turn_close",
                    {
                        "closing_label": "neutral",
                        "closing_reason": "steady",
                        "note_reflective": "clean",
                    },
                ),
            ),
            model="fake-model",
            endpoint="http://localhost:1/v1",
            prompt_tokens=60,
            completion_tokens=15,
        )


def test_run_turn_tool_v1_logs_literal_control_markup_and_keeps_next_history_clean(tmp_path: Path):
    data_dir = tmp_path / "data"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    lib_dir = materialize_starter_library(data_dir / "library")
    stats_dir = data_dir / "stats"
    logs_dir = data_dir / "logs"
    turns_db = data_dir / "db" / "turns.sqlite"
    locks_db = data_dir / "db" / "locks.sqlite"

    comp_cfg_path = tmp_path / "config" / "companion.json"
    comp_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    comp_cfg_path.write_text(
        json.dumps(
            {
                "name": "Companion",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "format_shelf_enabled": False,
                "tool_turn_format_enabled": True,
                "format_failure_warnings_enabled": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    fixed_now = dt.datetime(2026, 12, 14, 12, 0, tzinfo=dt.timezone.utc)
    con = open_turns_db(turns_db)
    sess = create_session(con, owner_username="sofia", title="Test")
    create_turn(
        con,
        session_id=sess["session_id"],
        role="user",
        status="done",
        content="Primeiro turno",
        started_at=fixed_now.timestamp(),
        finished_at=fixed_now.timestamp(),
    )
    pending_1 = create_turn(
        con,
        session_id=sess["session_id"],
        role="assistant",
        status="pending",
        started_at=fixed_now.timestamp() + 0.01,
    )
    con.close()

    llm = _TwoTurnLeakFakeLLM()
    llm.turn_no = 1
    llm.round_in_turn = 0
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pending_1["turn_id"],
            tier_id="cheap",
            client=llm,
            companion_cfg_path=comp_cfg_path,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            backups_dir=data_dir / "backups",
            changes_dir=data_dir / "changes",
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            now_fn=lambda: fixed_now,
        )
    )

    # 1. turns.sqlite stores content 100% verbatim
    con = open_turns_db(turns_db)
    t1_asst = [r for r in list_session_turns(con, sess["session_id"]) if r["role"] == "assistant"][-1]
    assert "<turn_close>" in t1_asst["content"]

    # 2. format_failures.jsonl recorded `literal_control_markup` + `typed_closing_block` with zero prose
    events = load_format_failure_events(stats_dir=stats_dir)
    assert len(events) == 1
    ev = events[0]
    assert ev["primary_reason"] == "literal_control_markup"
    assert ev["format_protocol"] == FORMAT_PROTOCOL_TOOL
    assert "typed_closing_block" in ev["failed_assertions"]
    assert "<turn_close>" in ev["matched_tokens"]
    assert ev["line_indices"] == [3, 4, 5, 6, 7]
    assert "nota secreta" not in json.dumps(ev)

    # 3. Turn 2 sees clean Block 2 history (no <shadow>, no opened:, no <turn_close>) and tool_v1 hint (no <emotion>)
    t2_now = fixed_now + dt.timedelta(minutes=1)
    create_turn(
        con,
        session_id=sess["session_id"],
        role="user",
        status="done",
        content="Segundo turno",
        started_at=t2_now.timestamp(),
        finished_at=t2_now.timestamp(),
    )
    pending_2 = create_turn(
        con,
        session_id=sess["session_id"],
        role="assistant",
        status="pending",
        started_at=t2_now.timestamp() + 0.01,
    )
    con.close()

    llm.turn_no = 2
    llm.round_in_turn = 0
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pending_2["turn_id"],
            tier_id="cheap",
            client=llm,
            companion_cfg_path=comp_cfg_path,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            backups_dir=data_dir / "backups",
            changes_dir=data_dir / "changes",
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            now_fn=lambda: t2_now,
        )
    )

    t2_first_call_msgs = llm.calls[2]["messages"]
    asst_hist = [m["content"] for m in t2_first_call_msgs if m.get("role") == "assistant"]
    assert asst_hist == ["Aqui está a resposta real."]
    user_ctx = str(t2_first_call_msgs[-1]["content"])
    assert "Previous turn" in user_ctx
    assert "turn_close" in user_ctx
    assert "<emotion>label | brief reason</emotion>" not in user_ctx
    assert "Ignore missing tags" not in user_ctx
