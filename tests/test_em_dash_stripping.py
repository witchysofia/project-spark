"""Tests for opt-in display and outbound em-dash stripping (`sug_597fd03c5b08`)."""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from companion.config import load_models_config
from companion.engine import em_dash as em_dash_mod
from companion.engine.em_dash import EM_DASH, maybe_strip_em_dashes, strip_em_dashes
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, get_turn, open_turns_db
from companion.llm.client import LLMClient, StreamChunk
from companion.logging_store import read_logs
from companion.memory.library import materialize_starter_library
from companion.memory.mailbox import decode_shrug_body, queue_outbound_letter
from companion.memory.shelf import materialize_starter_shelf
from companion.templatetags.companion_tags import (
    render_assistant_markdown,
    render_safe_markdown,
)


class _ScriptedClient(LLMClient):
    def __init__(self, replies: list[str]) -> None:
        super().__init__()
        self.replies = list(replies)
        self.calls: list[list[dict[str, Any]]] = []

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
        self.calls.append(list(messages))
        reply = self.replies.pop(0)
        yield StreamChunk("text", reply)
        yield StreamChunk("done")


def test_strip_em_dashes_preserves_carve_outs_and_replaces_unprotected_with_comma() -> None:
    sample = (
        f"Here is prose {EM_DASH} with a pause and don't stop{EM_DASH}now.\n"
        f'Quoted "{EM_DASH} stays" and single \'{EM_DASH} stays\'.\n'
        f"Inline `a {EM_DASH} b` stays.\n"
        f"> Blockquote {EM_DASH} stays.\n"
        f"```python\nx = 'code {EM_DASH} stays'\n```\n"
        f'Unclosed "quote {EM_DASH} stays'
    )
    cleaned, stats = strip_em_dashes(sample)

    assert stats["raw_count"] == 8
    assert stats["unprotected_count"] == 2
    assert stats["protected_count"] == 6
    assert stats["stripped_count"] == 2
    assert stats["rewriting_enabled"] is True

    # Unprotected prose em-dashes replaced cleanly with `, ` (never ellipsis).
    assert "Here is prose, with a pause and don't stop, now." in cleaned
    assert "..." not in cleaned
    assert "\u2026" not in cleaned
    # Every protected carve-out survives verbatim.
    assert f'Quoted "{EM_DASH} stays" and single \'{EM_DASH} stays\'.' in cleaned
    assert f"Inline `a {EM_DASH} b` stays." in cleaned
    assert f"> Blockquote {EM_DASH} stays." in cleaned
    assert f"x = 'code {EM_DASH} stays'" in cleaned
    assert f'Unclosed "quote {EM_DASH} stays' in cleaned


def test_strip_em_dashes_is_fail_safe_on_internal_error(monkeypatch: pytest.MonkeyPatch) -> None:
    original = f"Keep text {EM_DASH} intact on error."

    def _boom(_text: str):
        raise RuntimeError("parser crash")

    monkeypatch.setattr(em_dash_mod, "_compute_protected_reasons", _boom)
    cleaned, stats = strip_em_dashes(original)
    assert cleaned == original
    assert stats["stripped_count"] == 0
    assert "parser crash" in str(stats.get("error") or "")
    assert maybe_strip_em_dashes(original, enabled=False) == original


def test_display_filter_respects_opt_in_and_leaves_user_markdown_verbatim(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = f'Wait {EM_DASH} look at "{EM_DASH} quote".'

    monkeypatch.setattr(
        "companion.config.load_companion_config",
        lambda *_a, **_kw: SimpleNamespace(em_dash_strip_enabled=False),
    )
    off_html = str(render_assistant_markdown(text))
    assert f"Wait {EM_DASH} look" in off_html

    monkeypatch.setattr(
        "companion.config.load_companion_config",
        lambda *_a, **_kw: SimpleNamespace(em_dash_strip_enabled=True),
    )
    on_html = str(render_assistant_markdown(text))
    assert "Wait, look" in on_html
    assert f"&quot;{EM_DASH} quote&quot;" in on_html

    # User messages use `render_safe_markdown` and are never stripped.
    user_html = str(render_safe_markdown(text))
    assert f"Wait {EM_DASH} look" in user_html


def test_outbound_mailbox_strips_only_when_opted_in(tmp_path: Path) -> None:
    mb_dir = tmp_path / "mailbox"
    raw_body = f'Dear friend {EM_DASH} keep "{EM_DASH} verbatim".'

    res_off = queue_outbound_letter(
        body=raw_body,
        subject="Off",
        recipient="friend",
        mailbox_dir=mb_dir,
        strip_em_dashes_enabled=False,
    )
    assert res_off["em_dashes_stripped"] == 0
    rec_off = json.loads((mb_dir / "outbox" / f"{res_off['letter_id']}.json").read_text(encoding="utf-8"))
    assert decode_shrug_body(rec_off["body_b64"]) == raw_body

    res_on = queue_outbound_letter(
        body=raw_body,
        subject="On",
        recipient="friend",
        mailbox_dir=mb_dir,
        strip_em_dashes_enabled=True,
    )
    assert res_on["em_dashes_stripped"] == 1
    rec_on = json.loads((mb_dir / "outbox" / f"{res_on['letter_id']}.json").read_text(encoding="utf-8"))
    decoded_on = decode_shrug_body(rec_on["body_b64"])
    assert decoded_on == f'Dear friend, keep "{EM_DASH} verbatim".'
    assert rec_on["em_dashes_stripped"] == 1


def test_turn_loop_keeps_db_verbatim_and_reports_rewriting_on_when_opted_in(tmp_path: Path) -> None:
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    logs_dir = tmp_path / "logs"
    stats_dir = tmp_path / "stats"
    turns_db = tmp_path / "turns.sqlite"
    locks_db = tmp_path / "locks.sqlite"

    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="EmDash Strip Test", owner_username="host")
        create_turn(con, session_id=sess["session_id"], role="user", content="Hello")
        t1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        create_turn(con, session_id=sess["session_id"], role="user", content="Second")
        t2 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    companion_cfg_path = tmp_path / "companion.json"
    companion_cfg_path.write_text(
        json.dumps(
            {
                "name": "TestCompanion",
                "portrait_scale": 1,
                "shelf_token_cap": 5000,
                "primary_username": "host",
                "primary_display_name": "Host",
                "em_dash_strip_enabled": True,
            }
        ),
        encoding="utf-8",
    )
    models_cfg = load_models_config()

    raw_reply = f'Prose {EM_DASH} here and "{EM_DASH} quoted".'
    client = _ScriptedClient(
        [
            f"<shadow>Noted.</shadow>\nopened: neutral\n{raw_reply}\n<emotion>neutral | clear</emotion>",
            "<shadow>Noted.</shadow>\nopened: neutral\nClean reply.\n<emotion>neutral | clear</emotion>",
        ]
    )

    ws_kwargs = dict(
        shelf_dir=shelf_dir,
        library_dir=lib_dir,
        diary_dir=tmp_path / "diary",
        drafts_dir=tmp_path / "drafts",
        changes_dir=tmp_path / "changes",
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        backups_dir=tmp_path / "backups",
        shelf_proposals_dir=tmp_path / "shelf_proposals",
        turns_db_path=turns_db,
        locks_db_path=locks_db,
    )

    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=t1["turn_id"],
            tier_id="cheap",
            client=client,
            models_cfg=models_cfg,
            companion_cfg_path=companion_cfg_path,
            **ws_kwargs,
        )
    )

    # turns.sqlite MUST stay 100% raw verbatim!
    con = open_turns_db(turns_db)
    try:
        stored = get_turn(con, t1["turn_id"])
        assert stored is not None
        assert stored["content"] == raw_reply
    finally:
        con.close()

    # companion.jsonl style event records rewriting_enabled=True, stripped=1, pre_strip_text.
    style_logs = read_logs(source="companion", category="style", logs_dir=logs_dir)
    assert style_logs["companion_count"] == 1
    detail = style_logs["companion_events"][0]["detail"]
    assert detail["rewriting_enabled"] is True
    assert detail["em_dashes_stripped"] == 1
    assert detail["unprotected_count"] == 1
    assert detail["raw_count"] == 2
    assert detail["pre_strip_text"] == raw_reply

    # Next turn's Block 3 inventory reflects `rewriting=on` and `em_dash_strip=on`.
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=t2["turn_id"],
            tier_id="cheap",
            client=client,
            models_cfg=models_cfg,
            companion_cfg_path=companion_cfg_path,
            **ws_kwargs,
        )
    )

    turn2_user_msgs = [m["content"] for m in client.calls[-1] if m["role"] == "user"]
    inv2 = "\n".join(str(x) for x in turn2_user_msgs)
    assert "prev_turn_em_dashes_stripped: 1 (measured_unprotected=1, raw=2, rewriting=on)" in inv2
    assert "em_dash_strip=on" in inv2
