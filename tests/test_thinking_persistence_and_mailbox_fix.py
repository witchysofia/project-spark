"""Tests for `sug_b6987830f343` (mailbox_queue_letter result_line) and
`sug_d754e4361c95` / `sug_21dd1f7544f8` (30-day native thinking persistence & mistake-gated retrieval).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from companion.auth import SpeakerIdentity
from companion.config import load_models_config
from companion.engine.reflection import _execute_library_draft_action
from companion.engine.tool_ergonomics import annotate_tool_result
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import CompletionResult, StreamChunk
from companion.memory.changelog import _is_redacted_path
from companion.memory.library import materialize_starter_library
from companion.memory.mistakes import add_mistake
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.thinking_store import (
    THINKING_RETENTION_DAYS,
    attach_thinking,
    make_thinking_tool_handlers,
    prune_expired_thinking,
    read_mistake_thinking,
    save_ephemeral_thinking,
)
from companion.tools.scaffold_read import read_scaffold_span
from tests.test_commit5_engine import StrictScriptedLLMClient


def _init_data_dir(base: Path) -> None:
    materialize_starter_shelf(base / "shelf")
    materialize_starter_library(base / "library")
    for sub in ("db", "stats", "drafts", "changes", "diary", "shelf_proposals", "mailbox", "thinking", "backups", "archive"):
        (base / sub).mkdir(parents=True, exist_ok=True)
    (base / "library" / "people").mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# sug_b6987830f343: mailbox_queue_letter result_line
# ---------------------------------------------------------------------------


def test_mailbox_queue_letter_result_line_branches_on_delivery_mode() -> None:
    in_house = annotate_tool_result(
        "mailbox_queue_letter",
        {"recipient": "second", "subject": "Hi", "body": "Hello"},
        {
            "ok": True,
            "letter_id": "ltr_inhouse_01",
            "recipient": "second",
            "status": "delivered",
            "delivery_mode": "in_house_direct",
            "delivered_inbox_id": "inb_abc123",
        },
    )
    assert "delivered in-house letter ltr_inhouse_01 to second" in in_house["result_line"]
    assert "inbox_id=inb_abc123" in in_house["result_line"]
    assert "awaiting" not in in_house["result_line"].lower()
    assert "not sent" not in in_house["result_line"].lower()

    host_carry = annotate_tool_result(
        "mailbox_queue_letter",
        {"recipient": "peer", "subject": "Hi", "body": "Hello"},
        {
            "ok": True,
            "letter_id": "ltr_ext_01",
            "recipient": "peer",
            "status": "awaiting_host_approval",
            "delivery_mode": "host_carry",
        },
    )
    assert "queued outbound letter ltr_ext_01 awaiting the primary host's approval (not sent)" in host_carry["result_line"]


# ---------------------------------------------------------------------------
# sug_d754e4361c95: 7-day thinking persistence + mistake-gated retrieval
# ---------------------------------------------------------------------------


def test_thinking_store_retention_pinning_and_mistake_gate(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _init_data_dir(data_dir)
    thinking_dir = data_dir / "thinking"
    library_dir = data_dir / "library"

    t0 = dt.datetime(2026, 12, 1, 12, 0, 0, tzinfo=dt.timezone.utc)
    t_old = t0 - dt.timedelta(days=THINKING_RETENTION_DAYS + 1)
    t_fresh = t0 - dt.timedelta(days=2)

    p_old = save_ephemeral_thinking(
        turn_id="turn_old",
        session_id="sess_1",
        chip_id="premium",
        model="gemini-3.8-flash",
        rounds=[{"round_index": 0, "text": "Old unpinned reasoning.", "is_summary": False}],
        created_at=t_old.timestamp(),
        created_at_utc="2026-11-23T12:00:00Z",
        thinking_dir=thinking_dir,
        now_utc=t0,
    )
    p_pin = save_ephemeral_thinking(
        turn_id="turn_pin",
        session_id="sess_1",
        chip_id="premium",
        model="gemini-3.8-flash",
        rounds=[{"round_index": 0, "text": "Pinned reasoning for mistake.", "is_summary": True}],
        created_at=t_fresh.timestamp(),
        created_at_utc="2026-11-29T12:00:00Z",
        thinking_dir=thinking_dir,
        now_utc=t0,
    )
    p_fresh = save_ephemeral_thinking(
        turn_id="turn_fresh",
        session_id="sess_1",
        chip_id="premium",
        model="gemini-3.8-flash",
        rounds=[{"round_index": 0, "text": "Fresh unpinned reasoning.", "is_summary": False}],
        created_at=t_fresh.timestamp(),
        created_at_utc="2026-11-29T12:00:00Z",
        thinking_dir=thinking_dir,
        now_utc=t0,
    )
    assert p_old is not None and p_pin is not None and p_fresh is not None

    # Create a valid mistake record in library/mistakes.json
    entry_id = "mistake-test-thinking-gate"
    add_mistake(
        mistake_id=entry_id,
        text="Claimed something without checking. Check first.",
        trigger_type="behavioral",
        behavioral_triggers=["unverified_fact_or_memory_claim"],
        library_dir=library_dir,
        archive_dir=data_dir / "archive",
        backups_dir=data_dir / "backups",
        changes_dir=data_dir / "changes",
        now_utc=t0,
    )

    # Refusal when mistake_id does not exist
    with pytest.raises(KeyError):
        attach_thinking(
            "mistake-does-not-exist",
            ["turn_pin"],
            thinking_dir=thinking_dir,
            library_dir=library_dir,
            now_utc=t0,
        )

    # Valid attach pins turn_pin permanently
    good_attach = attach_thinking(
        entry_id,
        ["turn_pin"],
        thinking_dir=thinking_dir,
        library_dir=library_dir,
        now_utc=t0,
    )
    assert good_attach["status"] == "ok"
    assert good_attach["attached"] == ["turn_pin"]

    # p_old (>7 days old) was already auto-pruned during subsequent save_ephemeral_thinking(..., now_utc=t0)!
    assert not p_old.exists()
    assert p_fresh.exists()

    # Still alive at 10 days (30-day retention window); expires after THINKING_RETENTION_DAYS + 1
    assert (
        prune_expired_thinking(
            thinking_dir=thinking_dir,
            now_utc=t0 + dt.timedelta(days=10),
        )
        == 0
    )
    assert p_fresh.exists()

    removed_later = prune_expired_thinking(
        thinking_dir=thinking_dir,
        now_utc=t0 + dt.timedelta(days=THINKING_RETENTION_DAYS + 1),
    )
    assert removed_later >= 1
    assert not p_fresh.exists()

    # read_mistake_thinking requires existing mistake_id and reads ONLY pinned traces (never unpinned turn_fresh)
    with pytest.raises(KeyError):
        read_mistake_thinking(
            "mistake-does-not-exist",
            thinking_dir=thinking_dir,
            library_dir=library_dir,
        )

    unpinned_lookup = read_mistake_thinking(
        entry_id,
        "turn_fresh",
        thinking_dir=thinking_dir,
        library_dir=library_dir,
    )
    assert unpinned_lookup["status"] == "not_found"
    assert unpinned_lookup["found"] is False

    pinned_res = read_mistake_thinking(
        entry_id,
        thinking_dir=thinking_dir,
        library_dir=library_dir,
    )
    assert pinned_res["status"] == "ok"
    assert pinned_res["found"] is True
    assert len(pinned_res["artifacts"]) == 1
    assert pinned_res["artifacts"][0]["turn_id"] == "turn_pin"
    assert "Pinned reasoning for mistake." in pinned_res["artifacts"][0]["rounds"][0]["text"]


def test_thinking_security_walls_scaffold_changelog_and_guest(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _init_data_dir(data_dir)
    thinking_dir = data_dir / "thinking"
    (thinking_dir / "ephemeral").mkdir(parents=True, exist_ok=True)
    (thinking_dir / "ephemeral" / "t1.json").write_text("{}", encoding="utf-8")

    span = read_scaffold_span(
        "data/thinking/ephemeral/t1.json",
        1,
        10,
        repo_dir=tmp_path,
    )
    assert span["ok"] is False
    assert _is_redacted_path("data/thinking/ephemeral/t1.json") is True

    guest_handlers = make_thinking_tool_handlers(
        is_primary=False,
        thinking_dir=thinking_dir,
        library_dir=data_dir / "library",
    )
    assert guest_handlers["attach_thinking"]({"mistake_id": "x", "turn_ids": ["t1"]})["status"] == "refused"
    assert guest_handlers["read_mistake_thinking"]({"mistake_id": "x"})["status"] == "refused"
    assert guest_handlers["read_session_thinking"]({})["status"] == "refused"


def test_run_turn_persists_ephemeral_thinking_for_primary_only(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _init_data_dir(data_dir)
    turns_db = data_dir / "db" / "turns.sqlite"
    locks_db = data_dir / "db" / "locks.sqlite"
    thinking_dir = data_dir / "thinking"

    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Thinking Persist")
        create_turn(con, session_id=sess["session_id"], role="user", status="done", content="Think carefully.")
        pending = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    rounds = [
        [
            StreamChunk("thought", "Internal chain step 1.", is_summary=True),
            StreamChunk("text", "<shadow>Checked.</shadow>Done.<emotion>neutral | steady</emotion>"),
            StreamChunk("done", model="gemini-3.8-flash", endpoint="https://example.invalid"),
        ]
    ]
    clf = CompletionResult(
        content="neutral",
        tool_calls=(),
        chip_id="local",
        model="qwen2.5:3b",
        endpoint="http://127.0.0.1:11434",
        prompt_tokens=10,
        completion_tokens=1,
    )
    client = StrictScriptedLLMClient(rounds, [clf])

    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pending["turn_id"],
            tier_id="premium",
            client=client,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=data_dir / "shelf",
            library_dir=data_dir / "library",
            drafts_dir=data_dir / "drafts",
            backups_dir=data_dir / "backups",
            changes_dir=data_dir / "changes",
            stats_dir=data_dir / "stats",
            logs_dir=data_dir / "logs",
            thinking_dir=thinking_dir,
            include_thoughts=True,
            speaker=SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True),
        )
    )

    ephem = thinking_dir / "ephemeral" / f"{pending['turn_id']}.json"
    assert ephem.exists()
    saved = json.loads(ephem.read_text(encoding="utf-8"))
    assert saved["turn_id"] == pending["turn_id"]
    assert saved["rounds"][0]["text"] == "Internal chain step 1."


def test_reflection_mistakes_action_supports_attach_thinking_turn_ids(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    _init_data_dir(data_dir)
    thinking_dir = data_dir / "thinking"
    library_dir = data_dir / "library"
    t0 = dt.datetime(2026, 12, 1, 12, 0, 0, tzinfo=dt.timezone.utc)

    save_ephemeral_thinking(
        turn_id="turn_refl_1",
        session_id="sess_1",
        chip_id="premium",
        model="gemini-3.8-flash",
        rounds=[{"round_index": 0, "text": "Reflected reasoning.", "is_summary": False}],
        created_at=t0.timestamp(),
        thinking_dir=thinking_dir,
        now_utc=t0,
    )

    reflection_json = json.dumps(
        {
            "operation": "upsert_claim",
            "payload": {
                "claim": {
                    "id": "mistake-reflected-1",
                    "text": "Did X without checking. Verify first.",
                    "evidence": "MEASURED",
                    "date": "2026-12-01",
                    "trigger_type": "behavioral",
                    "behavioral_triggers": ["unverified_fact_or_memory_claim"],
                }
            },
            "rationale": "Self-caught during reflection.",
            "attach_thinking_turn_ids": ["turn_refl_1"],
        }
    )
    tier = load_models_config().tiers["cheap"]
    client = StrictScriptedLLMClient(
        [],
        [
            CompletionResult(
                content=reflection_json,
                tool_calls=(),
                chip_id="cheap",
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=10,
                completion_tokens=10,
            )
        ],
    )

    out_item, _, _ = _execute_library_draft_action(
        block_id="mistakes",
        llm=client,
        tier=tier,
        shelf_text="Charter",
        context_text="Recent turn turn_refl_1",
        intent_note="Record mistake",
        today_iso="2026-12-01",
        library_dir=library_dir,
        drafts_dir=data_dir / "drafts",
        archive_dir=data_dir / "archive",
        backups_dir=data_dir / "backups",
        changes_dir=data_dir / "changes",
        logs_dir=data_dir / "logs",
        now_utc=t0,
    )
    assert out_item["status"] == "updated"
    assert out_item["thinking_attachment"]["status"] == "ok"
    assert out_item["thinking_attachment"]["attached"] == ["turn_refl_1"]
    read_back = read_mistake_thinking("mistake-reflected-1", thinking_dir=thinking_dir, library_dir=library_dir)
    assert read_back["status"] == "ok"
    assert read_back["artifacts"][0]["turn_id"] == "turn_refl_1"


def test_mailbox_open_letter_allows_rereading_own_outbox_and_opened_inbox(tmp_path: Path) -> None:
    from companion.memory.mailbox import open_mailbox_letter, queue_outbound_letter, receive_inbound_letter
    from companion.tools.mailbox_tools import make_mailbox_tool_handlers

    mdir = tmp_path / "mailbox"
    t0 = dt.datetime(2026, 12, 1, 14, 0, 0, tzinfo=dt.timezone.utc)

    # 1. Own outbox letter (e.g., queued / sent) can be reread read-only via mailbox_open_letter
    q = queue_outbound_letter(
        subject="Self check",
        body="Dear peer, remembering what I wrote.",
        recipient="peer",
        mailbox_dir=mdir,
        now_utc=t0,
    )
    out_id = q["letter_id"]
    out_file = mdir / "outbox" / f"{out_id}.json"
    before_bytes = out_file.read_bytes()

    handlers = make_mailbox_tool_handlers(is_primary=True, mailbox_dir=mdir, now_fn=lambda: t0)
    reread_out = handlers["mailbox_open_letter"]({"letter_id": out_id})
    assert reread_out["ok"] is True
    assert reread_out["folder"] == "outbox"
    assert reread_out["letter_id"] == out_id
    assert reread_out["body"] == "Dear peer, remembering what I wrote."
    assert out_file.read_bytes() == before_bytes  # strictly read-only on outbox

    ann_out = annotate_tool_result("mailbox_open_letter", {"letter_id": out_id}, reread_out)
    assert "read own outbox letter" in ann_out["result_line"]

    # 2. Inbound letter can be opened and reread repeatedly without clearing opened=True
    inb = receive_inbound_letter(
        sender="peer",
        subject="Reply",
        body="Hello back!",
        mailbox_dir=mdir,
        now_utc=t0,
    )
    first = open_mailbox_letter(inb["letter_id"], mailbox_dir=mdir, now_utc=t0)
    second = open_mailbox_letter(inb["letter_id"], mailbox_dir=mdir, now_utc=t0)
    assert first["folder"] == "inbox"
    assert first["opened"] is True
    assert second["opened"] is True
    assert "Hello back!" in second["body"]


def test_attach_thinking_ergonomics_noop_and_missing_reasons_privacy(tmp_path: Path) -> None:
    """`sug_74920b65c41a`: zero attached reports NO-OP and `missing_reasons` explains misses without guest leaks."""
    data_dir = tmp_path / "data"
    _init_data_dir(data_dir)
    library_dir = data_dir / "library"
    thinking_dir = data_dir / "thinking"
    turns_db = data_dir / "db" / "turns.sqlite"
    t0 = dt.datetime(2026, 12, 5, 22, 0, 0, tzinfo=dt.timezone.utc)

    mid = "mistake-attach-noop"
    add_mistake(
        mistake_id=mid,
        text="Verify sources before attributing.",
        trigger_type="behavioral",
        behavioral_triggers=["unverified_fact_or_memory_claim"],
        library_dir=library_dir,
        archive_dir=data_dir / "archive",
        backups_dir=data_dir / "backups",
        changes_dir=data_dir / "changes",
        now_utc=t0,
    )

    con = open_turns_db(turns_db)
    try:
        prim_s = create_session(con, title="Sofia Session", owner_username="sofia", now=t0.timestamp() - 3600)
        t_user = create_turn(con, session_id=prim_s["session_id"], role="user", status="done", content="Hi")
        t_nocap = create_turn(con, session_id=prim_s["session_id"], role="assistant", status="done", content="Ok")
        con.execute("UPDATE turns SET finished_at = ? WHERE turn_id = ?", (t0.timestamp() - 600, t_nocap["turn_id"]))
        t_exp = create_turn(con, session_id=prim_s["session_id"], role="assistant", status="done", content="Old")
        old_ts = (t0 - dt.timedelta(days=THINKING_RETENTION_DAYS + 5)).timestamp()
        con.execute("UPDATE turns SET finished_at = ? WHERE turn_id = ?", (old_ts, t_exp["turn_id"]))

        guest_s = create_session(con, title="Sasha Clock", owner_username="sasha", now=t0.timestamp() - 50000)
        t_guest = create_turn(
            con,
            session_id=guest_s["session_id"],
            role="assistant",
            status="done",
            content="Secret guest reply prose never to leak",
        )
        t_live = create_turn(con, session_id=prim_s["session_id"], role="assistant", status="done", content="Saved")
        con.commit()
    finally:
        con.close()

    save_ephemeral_thinking(
        turn_id=t_live["turn_id"],
        session_id=prim_s["session_id"],
        chip_id="deep",
        model="gemini-pro",
        rounds=[{"round_index": 0, "text": "Careful trace to pin."}],
        thinking_dir=thinking_dir,
        now_utc=t0,
    )

    handlers = make_thinking_tool_handlers(
        is_primary=True,
        session_id=prim_s["session_id"],
        active_turn_id="cur_turn",
        turns_db_path=turns_db,
        thinking_dir=thinking_dir,
        library_dir=library_dir,
        primary_username="sofia",
        now_fn=lambda: t0,
    )

    # 1. All missing -> NO-OP + classified `missing_reasons` with ZERO guest username/prose leakage.
    miss_res = handlers["attach_thinking"](
        {
            "mistake_id": mid,
            "turn_ids": [
                t_guest["turn_id"],
                t_exp["turn_id"],
                t_nocap["turn_id"],
                t_user["turn_id"],
                "turn_missing_999",
            ],
        }
    )
    assert miss_res["status"] == "not_found"
    assert miss_res["attached"] == []
    assert miss_res["missing_reasons"] == {
        t_guest["turn_id"]: "non_primary_session",
        t_exp["turn_id"]: "expired_past_retention",
        t_nocap["turn_id"]: "not_captured_on_turn",
        t_user["turn_id"]: "not_companion_turn",
        "turn_missing_999": "unknown_turn_id",
    }
    raw_miss_json = json.dumps(miss_res)
    assert "assistant" not in raw_miss_json.lower()
    assert "sasha" not in raw_miss_json.lower()
    assert "Secret guest reply prose" not in raw_miss_json

    ann_miss = annotate_tool_result("attach_thinking", {"mistake_id": mid}, miss_res)
    assert ann_miss["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"
    assert "attached 0 thinking trace(s)" in ann_miss["result_line"]
    assert "5 missing/expired" in ann_miss["result_line"]

    # 2. Partial attach (1 attached + 1 missing) -> SUCCEEDED AND WROTE with missing count mentioned.
    good_res = handlers["attach_thinking"](
        {"mistake_id": mid, "turn_ids": [t_live["turn_id"], "turn_missing_999"]}
    )
    assert good_res["status"] == "ok"
    assert good_res["attached"] == [t_live["turn_id"]]
    ann_good = annotate_tool_result("attach_thinking", {"mistake_id": mid}, good_res)
    assert ann_good["outcome_state"] == "SUCCEEDED AND WROTE"
    assert "attached 1 thinking trace(s)" in ann_good["result_line"]
    assert "1 missing/expired" in ann_good["result_line"]

    # 3. Re-attaching already pinned turn with 0 new attaches -> NO-OP.
    dup_res = handlers["attach_thinking"]({"mistake_id": mid, "turn_ids": [t_live["turn_id"]]})
    assert dup_res["attached"] == []
    assert dup_res["already_attached"] == [t_live["turn_id"]]
    ann_dup = annotate_tool_result("attach_thinking", {"mistake_id": mid}, dup_res)
    assert ann_dup["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"
    assert "attached 0 thinking trace(s)" in ann_dup["result_line"]
    assert "1 already attached" in ann_dup["result_line"]
