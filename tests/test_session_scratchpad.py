"""Tests for ephemeral, in-memory, session-scoped Scratchpad (`manage_scratchpad`),
explicit visibility wording for `scratchpad_debug` / `native_thinking_debug`,
configurable limits, trust-tier scoping, web-taint provenance, and `--scratchpad-debug` drawer.
"""

from __future__ import annotations

import datetime as dt
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.test import Client, override_settings

from companion.auth import (
    FAMILY_GROUP_NAME,
    TRUSTED_GROUP_NAME,
    TRUST_EPHEMERAL,
    TRUST_PERMANENT,
    SpeakerIdentity,
)
from companion.config import load_companion_config, load_models_config
from companion.engine.scratchpad_store import (
    add_scratchpad_note,
    clear_all_scratchpads,
    get_scratchpad_stats,
    list_entity_scratchpads,
    list_scratchpad_notes,
    remove_scratchpad_note,
    render_scratchpad_for_prompt,
    scratchpad_status_summary,
    update_scratchpad_note,
)
from companion.engine.turn_loop import SCRATCHPAD_DEBUG_META_KEY, run_turn
from companion.guards.db import create_session, create_turn, get_meta, open_turns_db
from companion.guards.engine_policy import INTERACTIVE_HOUSE_WRITE_TOOLS
from companion.llm.client import LLMClient, StreamChunk, ToolCall
from companion.logging_store import read_logs
from companion.memory.carryover import add_carryover_thought, load_carryover_items
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf


@pytest.fixture(autouse=True)
def _clean_scratchpads() -> Iterator[None]:
    clear_all_scratchpads()
    yield
    clear_all_scratchpads()


def _setup_workspace(
    tmp_path: Path,
    *,
    scratchpad_max_notes: int = 10,
    scratchpad_max_chars_per_note: int = 600,
) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    lib_dir = materialize_starter_library(data_dir / "library")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "companion.json").write_text(
        json.dumps(
            {
                "name": "Morgana",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
                "timezone": "UTC",
                "scratchpad_max_notes": scratchpad_max_notes,
                "scratchpad_max_chars_per_note": scratchpad_max_chars_per_note,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (cfg_dir / "models.json").write_text(
        json.dumps(
            {
                "default_chat_tier": "cheap",
                "tiers": {
                    "cheap": {
                        "provider": "openai_compatible",
                        "model": "deepseek-flash",
                        "endpoint": "https://example.invalid/v1",
                        "api_key_env": "TEST_API_KEY",
                    }
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {
        "data_dir": data_dir,
        "cfg_dir": cfg_dir,
        "shelf_dir": shelf_dir,
        "library_dir": lib_dir,
        "turns_db": data_dir / "db" / "turns.sqlite",
        "locks_db": data_dir / "db" / "locks.sqlite",
        "logs_dir": data_dir / "logs",
        "archive_dir": data_dir / "archive",
        "backups_dir": data_dir / "backups",
        "changes_dir": data_dir / "changes",
        "drafts_dir": data_dir / "drafts",
        "stats_dir": data_dir / "stats",
        "thinking_dir": data_dir / "thinking",
        "carryover_path": data_dir / "carryover.json",
        "changelog_path": data_dir / "changelog.json",
    }


class _ScriptedLLM(LLMClient):
    def __init__(self, stream_rounds: list[list[StreamChunk]]) -> None:
        super().__init__()
        self._rounds = list(stream_rounds)
        self.calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **_extra: Any,
    ) -> Iterator[StreamChunk]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tool_names": [str(t.get("name") or "") for t in (tools or [])],
            }
        )
        for ch in self._rounds.pop(0):
            yield ch


def test_scratchpad_end_to_end_turn_delivery_markers_timestamps_and_visibility_wording(
    tmp_path: Path,
) -> None:
    ws = _setup_workspace(tmp_path)
    t0 = dt.datetime(2026, 12, 6, 4, 0, 0, tzinfo=dt.timezone.utc)
    cfg = load_models_config(ws["cfg_dir"] / "models.json")

    con = open_turns_db(ws["turns_db"])
    try:
        sid = create_session(con, owner_username="sofia", title="Scratchpad Turn Flow")["session_id"]
        create_turn(con, session_id=sid, role="user", status="done", content="Hold a pick quietly.", started_at=t0.timestamp())
        t1 = create_turn(con, session_id=sid, role="assistant", status="pending", started_at=t0.timestamp() + 1)
    finally:
        con.close()

    # Keep carryover separate to prove independence
    add_carryover_thought(
        "Idle thought item",
        carryover_path=ws["carryover_path"],
        archive_dir=ws["archive_dir"],
        now_utc=t0,
    )

    llm1 = _ScriptedLLM(
        [
            [
                StreamChunk("text", "<shadow>Storing private note and commitment.</shadow>"),
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="tc1",
                            name="manage_scratchpad",
                            arguments={
                                "action": "add",
                                "kind": "commitment",
                                "label": "pick",
                                "text": "PRIVATE_SECRET_PICK_89_INDIGO",
                            },
                        ),
                        ToolCall(
                            id="tc2",
                            name="manage_scratchpad",
                            arguments={
                                "action": "add",
                                "kind": "note",
                                "text": "Half a thought about pacing.",
                            },
                        ),
                    ),
                    model="deepseek-flash",
                    endpoint="https://example.invalid/v1",
                ),
            ],
            [
                StreamChunk("text", "Ready for next question.\n<emotion>neutral | steady</emotion>"),
                StreamChunk("done", model="deepseek-flash", endpoint="https://example.invalid/v1"),
            ],
        ]
    )
    evs1 = list(
        run_turn(
            session_id=sid,
            turn_id=t1["turn_id"],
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
            drafts_dir=ws["drafts_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            thinking_dir=ws["thinking_dir"],
            changelog_path=ws["changelog_path"],
            companion_cfg_path=ws["cfg_dir"] / "companion.json",
            native_thinking_debug=False,
            scratchpad_debug=False,
            now_fn=lambda: t0,
        )
    )
    assert [e.data for e in evs1 if e.event == "done"][0]["scratchpad_debug"] == "off"

    # Turn 1 Block 3 shows upgraded explicit visibility wording when BOTH debug flags are off
    b3_t1 = str(llm1.calls[0]["messages"][-1]["content"])
    assert "native_thinking_debug: off (Sofia cannot see your internal thoughts (private))" in b3_t1
    assert "scratchpad_debug: off (Sofia cannot see your scratchpad (private))" in b3_t1
    assert "scratchpad_notes: 0/10" in b3_t1

    # Turn 2 in the same session receives BOTH notes in Block 3 before composing, with timestamps & distinct markers
    con = open_turns_db(ws["turns_db"])
    try:
        create_turn(con, session_id=sid, role="user", status="done", content="Next turn.", started_at=t0.timestamp() + 10)
        t2 = create_turn(con, session_id=sid, role="assistant", status="pending", started_at=t0.timestamp() + 11)
        stored_turns = con.execute("SELECT content, shadow_note FROM turns WHERE session_id = ?", (sid,)).fetchall()
    finally:
        con.close()
    assert all("PRIVATE_SECRET_PICK_89_INDIGO" not in str(r[0] or "") and "PRIVATE_SECRET_PICK_89_INDIGO" not in str(r[1] or "") for r in stored_turns)

    llm2 = _ScriptedLLM(
        [
            [
                StreamChunk("text", "<shadow>Saw both scratchpad items.</shadow>\nopened: neutral\nHere.\n<emotion>intrigued | recalled</emotion>"),
                StreamChunk("done", model="deepseek-flash", endpoint="https://example.invalid/v1"),
            ]
        ]
    )
    evs2 = list(
        run_turn(
            session_id=sid,
            turn_id=t2["turn_id"],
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
            drafts_dir=ws["drafts_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            thinking_dir=ws["thinking_dir"],
            changelog_path=ws["changelog_path"],
            companion_cfg_path=ws["cfg_dir"] / "companion.json",
            native_thinking_debug=True,
            scratchpad_debug=True,
            now_fn=lambda: t0 + dt.timedelta(seconds=20),
        )
    )
    assert [e.data for e in evs2 if e.event == "done"][0]["scratchpad_debug"] == "on"

    # Never in Block 1; sits cleanly in Block 3 with timestamps, expiry & distinct markers
    sys_t2 = llm2.calls[0]["system_prompt"]
    b3_t2 = str(llm2.calls[0]["messages"][-1]["content"])
    assert "PRIVATE_SECRET_PICK_89_INDIGO" not in sys_t2
    assert "=== SCRATCHPAD (PRIVATE, IN-MEMORY RAM ONLY — 2/10 notes, max 600 chars/note) ===" in b3_t2
    assert "[sp_1 | COMMITMENT | pick] (2026-12-06T04:00:00Z; expires 2026-12-06T05:00:00Z) PRIVATE_SECRET_PICK_89_INDIGO" in b3_t2
    assert "[sp_2 | NOTE] (2026-12-06T04:00:00Z; expires 2026-12-06T05:00:00Z) Half a thought about pacing." in b3_t2
    assert "native_thinking_debug: on (Sofia can see your internal thoughts)" in b3_t2
    assert "scratchpad_debug: on (Sofia can see your scratchpad)" in b3_t2
    assert "scratchpad_notes: 2/10" in b3_t2
    assert b3_t2.index("=== SCRATCHPAD") < b3_t2.index("Next turn.")

    # Transition logged (never containing secret note text)
    logs = read_logs(source="companion", category="turn", logs_dir=ws["logs_dir"])
    sp_msgs = [ev for ev in logs["companion_events"] if "scratchpad_debug" in ev["message"]]
    assert len(sp_msgs) == 2
    assert "initialized (off)" in sp_msgs[0]["message"]
    assert "off -> on" in sp_msgs[1]["message"]
    assert "PRIVATE_SECRET_PICK_89_INDIGO" not in json.dumps(logs)

    # Carryover remained completely untouched
    assert len(load_carryover_items(ws["carryover_path"])) == 1
    con = open_turns_db(ws["turns_db"])
    try:
        meta = json.loads(get_meta(con, SCRATCHPAD_DEBUG_META_KEY) or "{}")
        assert meta["state"] == "on"
    finally:
        con.close()


def test_scratchpad_configurable_caps_errors_near_full_and_explicit_update_timestamps(
    tmp_path: Path,
) -> None:
    ws = _setup_workspace(tmp_path, scratchpad_max_notes=3, scratchpad_max_chars_per_note=80)
    ccfg = load_companion_config(ws["cfg_dir"] / "companion.json")
    assert ccfg.scratchpad_max_notes == 3
    assert ccfg.scratchpad_max_chars_per_note == 80

    sid = "sess_caps"
    t0 = dt.datetime(2026, 12, 6, 4, 0, 0, tzinfo=dt.timezone.utc)

    # Oversized note is refused loudly with exact char count & cap
    with pytest.raises(ValueError, match="exceeding the configured max of 80 chars"):
        add_scratchpad_note(
            sid,
            "x" * 95,
            max_notes=ccfg.scratchpad_max_notes,
            max_chars_per_note=ccfg.scratchpad_max_chars_per_note,
            now_utc=t0,
        )

    r1 = add_scratchpad_note(sid, "Note one", max_notes=3, max_chars_per_note=80, now_utc=t0)
    assert r1["near_full"] is False
    r2 = add_scratchpad_note(sid, "Note two", max_notes=3, max_chars_per_note=80, now_utc=t0)
    # ceil(3 * 0.8) = 3, so at 2/3 wait until 3/3? Let's verify default 10-note near-full and 3/3 FULL
    r3 = add_scratchpad_note(sid, "Note three", max_notes=3, max_chars_per_note=80, now_utc=t0)
    assert r3["full"] is True
    assert r3["slots_remaining"] == 0

    # Adding note 4/3 gives clear instruction to remove or update an existing note
    with pytest.raises(PermissionError, match="either remove an existing note.*or update an existing note"):
        add_scratchpad_note(sid, "Note four", max_notes=3, max_chars_per_note=80, now_utc=t0)

    # Explicit update preserves created_at_utc and adds updated_at_utc
    t1 = t0 + dt.timedelta(minutes=5)
    upd = update_scratchpad_note(
        sid,
        r2["note_id"],
        "Note two revised",
        kind="commitment",
        max_notes=3,
        max_chars_per_note=80,
        now_utc=t1,
    )
    assert upd["created_at_utc"] == "2026-12-06T04:00:00Z"
    assert upd["updated_at_utc"] == "2026-12-06T04:05:00Z"
    assert upd["expires_at_utc"] == "2026-12-06T05:00:00Z"
    rendered = render_scratchpad_for_prompt(sid, max_notes=3, max_chars_per_note=80, now_utc=t1)
    assert "[FULL" in rendered
    assert "[sp_2 | COMMITMENT] (2026-12-06T04:00:00Z; updated 2026-12-06T04:05:00Z; expires 2026-12-06T05:00:00Z) Note two revised" in rendered

    # Removing frees a slot so a new note can be added
    remove_scratchpad_note(sid, r1["note_id"], max_notes=3)
    r4 = add_scratchpad_note(sid, "Replacement note", max_notes=3, max_chars_per_note=80, now_utc=t1)
    assert r4["note_count"] == 3

    # Default 10-note near-full triggers at 8/10
    for idx in range(1, 9):
        res_d = add_scratchpad_note("sess_default10", f"n{idx}", now_utc=t0)
    assert res_d["near_full"] is True
    assert res_d["slots_remaining"] == 2
    assert "[near full — 2 slot(s) left]" in render_scratchpad_for_prompt("sess_default10")


def test_scratchpad_eligibility_isolation_web_taint_and_validation_redaction(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    t0 = dt.datetime(2026, 12, 6, 4, 0, 0, tzinfo=dt.timezone.utc)
    cfg = load_models_config(ws["cfg_dir"] / "models.json")
    assert "manage_scratchpad" in INTERACTIVE_HOUSE_WRITE_TOOLS

    con = open_turns_db(ws["turns_db"])
    try:
        sid_fam = create_session(con, owner_username="fam_user", title="Family")["session_id"]
        create_turn(con, session_id=sid_fam, role="user", status="done", content="Hi from family", started_at=t0.timestamp())
        t_fam = create_turn(con, session_id=sid_fam, role="assistant", status="pending", started_at=t0.timestamp() + 1)

        sid_tr = create_session(con, owner_username="tr_user", title="Trusted")["session_id"]
        create_turn(con, session_id=sid_tr, role="user", status="done", content="Hi from trusted", started_at=t0.timestamp())
        t_tr = create_turn(con, session_id=sid_tr, role="assistant", status="pending", started_at=t0.timestamp() + 1)

        sid_guest = create_session(con, owner_username="guest_user", title="Guest")["session_id"]
        create_turn(con, session_id=sid_guest, role="user", status="done", content="Hi guest", started_at=t0.timestamp())
        t_guest = create_turn(con, session_id=sid_guest, role="assistant", status="pending", started_at=t0.timestamp() + 1)
    finally:
        con.close()

    # Family turn: has manage_scratchpad, isolated to sid_fam; also test validation redaction on invalid label
    llm_fam = _ScriptedLLM(
        [
            [
                StreamChunk("text", "<shadow>Testing family pad.</shadow>"),
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="tc_bad",
                            name="manage_scratchpad",
                            arguments={"action": "add", "label": "X" * 80, "text": "DO_NOT_LEAK_THIS_NOTE"},
                        ),
                        ToolCall(
                            id="tc_ok",
                            name="manage_scratchpad",
                            arguments={"action": "add", "text": "Family session note"},
                        ),
                    ),
                    model="deepseek-flash",
                    endpoint="https://example.invalid/v1",
                ),
            ],
            [
                StreamChunk("text", "Family reply.\n<emotion>neutral | ok</emotion>"),
                StreamChunk("done", model="deepseek-flash", endpoint="https://example.invalid/v1"),
            ],
        ]
    )
    list(
        run_turn(
            session_id=sid_fam,
            turn_id=t_fam["turn_id"],
            tier_id="cheap",
            speaker=SpeakerIdentity(username="fam_user", display_name="Fam", is_primary=False, is_family=True),
            client=llm_fam,
            models_cfg=cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            thinking_dir=ws["thinking_dir"],
            changelog_path=ws["changelog_path"],
            companion_cfg_path=ws["cfg_dir"] / "companion.json",
            now_fn=lambda: t0,
        )
    )
    assert "manage_scratchpad" in llm_fam.calls[0]["tool_names"]
    # Exhausted validation retry / raw_model_logs MUST scrub note text
    raw_dir = ws["logs_dir"] / "raw_model_logs"
    if raw_dir.is_dir():
        all_raw = "\n".join(p.read_text(encoding="utf-8", errors="ignore") for p in raw_dir.glob("*"))
        assert "DO_NOT_LEAK_THIS_NOTE" not in all_raw
    assert len(list_scratchpad_notes(sid_fam, owner_username="fam_user", now_utc=t0)) == 1
    assert list_scratchpad_notes(sid_tr, owner_username="tr_user", now_utc=t0) == []

    # Trusted account sees manage_scratchpad too
    llm_tr = _ScriptedLLM(
        [
            [
                StreamChunk("text", "<shadow>Trusted ok.</shadow>\nopened: neutral\nTrusted.\n<emotion>neutral | ok</emotion>"),
                StreamChunk("done", model="deepseek-flash", endpoint="https://example.invalid/v1"),
            ]
        ]
    )
    list(
        run_turn(
            session_id=sid_tr,
            turn_id=t_tr["turn_id"],
            tier_id="cheap",
            speaker=SpeakerIdentity(username="tr_user", display_name="Trusted", is_primary=False, is_trusted=True),
            client=llm_tr,
            models_cfg=cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            thinking_dir=ws["thinking_dir"],
            changelog_path=ws["changelog_path"],
            companion_cfg_path=ws["cfg_dir"] / "companion.json",
            now_fn=lambda: t0,
        )
    )
    assert "manage_scratchpad" in llm_tr.calls[0]["tool_names"]
    assert "Family session note" not in str(llm_tr.calls[0]["messages"][-1]["content"])

    # Guest account gets NO manage_scratchpad tool and NO scratchpad_debug line
    llm_guest = _ScriptedLLM(
        [
            [
                StreamChunk("text", "<shadow>Guest.</shadow>\nopened: neutral\nHi!\n<emotion>neutral | hi</emotion>"),
                StreamChunk("done", model="deepseek-flash", endpoint="https://example.invalid/v1"),
            ]
        ]
    )
    list(
        run_turn(
            session_id=sid_guest,
            turn_id=t_guest["turn_id"],
            tier_id="cheap",
            speaker=SpeakerIdentity(username="guest_user", display_name="Guest", is_primary=False, trust_tier=TRUST_EPHEMERAL),
            client=llm_guest,
            models_cfg=cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            thinking_dir=ws["thinking_dir"],
            changelog_path=ws["changelog_path"],
            companion_cfg_path=ws["cfg_dir"] / "companion.json",
            now_fn=lambda: t0,
        )
    )
    guest_b3 = str(llm_guest.calls[0]["messages"][-1]["content"])
    assert "manage_scratchpad" not in llm_guest.calls[0]["tool_names"]
    assert "scratchpad_debug:" not in guest_b3
    assert "scratchpad_notes:" not in guest_b3

    # Web-tainted provenance: add_scratchpad_note with web_tainted=True stamps the note
    add_scratchpad_note("sess_taint", "Web finding", web_tainted=True, now_utc=t0)
    assert "[written during web-tainted turn] Web finding" in render_scratchpad_for_prompt("sess_taint")

    # Entity isolation: entity_key='morgana' vs 'azoth'
    add_scratchpad_note("shared_sid", "Morgana thought", entity_key="ent_second", now_utc=t0)
    assert list_scratchpad_notes("shared_sid", entity_key="ent_azoth") == []
    assert len(list_entity_scratchpads(entity_key="ent_second")) == 1
    assert list_entity_scratchpads(entity_key="ent_azoth") == []


def test_scratchpad_debug_cli_flag_drawer_privacy_and_config_save(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import manage

    ws = _setup_workspace(tmp_path)
    monkeypatch.delenv("COMPANION_SCRATCHPAD_DEBUG", raising=False)
    monkeypatch.setattr(sys, "argv", ["manage.py", "runserver", "127.0.0.1:8000", "--scratchpad-debug"])
    captured: list[str] = []
    monkeypatch.setattr("django.core.management.execute_from_command_line", lambda argv: captured.extend(argv))
    manage.main()
    assert "--scratchpad-debug" not in captured
    assert "COMPANION_SCRATCHPAD_DEBUG" in __import__("os").environ
    monkeypatch.delenv("COMPANION_SCRATCHPAD_DEBUG", raising=False)

    User = get_user_model()
    sofia, _ = User.objects.get_or_create(username="sofia")
    sofia.set_password("pw")
    sofia.is_superuser = True
    sofia.save()
    fam, _ = User.objects.get_or_create(username="fam_member")
    fam.set_password("pw")
    fam.save()
    fam_grp, _ = Group.objects.get_or_create(name=FAMILY_GROUP_NAME)
    fam.groups.add(fam_grp)

    con = open_turns_db(ws["turns_db"])
    try:
        sid = create_session(con, owner_username="sofia", title="Hidden Pad Session")["session_id"]
    finally:
        con.close()
    add_scratchpad_note(sid, "TOP_SECRET_DEBUG_NOTE", kind="commitment", label="goal", web_tainted=True)

    with override_settings(
        BASE_DIR=tmp_path,
        COMPANION_CONFIG_DIR=ws["cfg_dir"],
        COMPANION_DATA_DIR=ws["data_dir"],
    ):
        client = Client()
        client.force_login(sofia)

        # 1. Debug OFF: completely hidden from drawer, hub, and /api/menu-status/
        with override_settings(COMPANION_SCRATCHPAD_DEBUG=False):
            assert client.get("/drawers/scratchpad/").status_code == 404
            hub_off = client.get("/drawers/hub/room/").content.decode("utf-8")
            assert "/drawers/scratchpad/" not in hub_off
            assert "TOP_SECRET_DEBUG_NOTE" not in hub_off
            menu_off = json.loads(client.get("/api/menu-status/").content.decode("utf-8"))
            assert menu_off["scratchpad_debug"] is False
            assert menu_off["scratchpad_note_count"] == 0

        # 2. Debug ON: visible read-only to primary user; 405 on POST; 403 for non-primary
        with override_settings(COMPANION_SCRATCHPAD_DEBUG=True):
            assert scratchpad_status_summary()["note_count"] == 1
            hub_on = client.get("/drawers/hub/room/").content.decode("utf-8")
            assert "/drawers/scratchpad/" in hub_on
            dr = client.get("/drawers/scratchpad/")
            assert dr.status_code == 200
            dr_html = dr.content.decode("utf-8")
            assert "TOP_SECRET_DEBUG_NOTE" in dr_html
            assert "COMMITMENT" in dr_html
            assert "web-tainted" in dr_html
            assert client.post("/drawers/scratchpad/").status_code == 405

            fam_client = Client()
            fam_client.force_login(fam)
            assert fam_client.get("/drawers/scratchpad/").status_code == 403

            # Saving scratchpad config fields in Config drawer updates companion.json
            save_resp = client.post(
                "/config/companion/save/",
                {
                    "portrait_scale": "1",
                    "timezone": "UTC",
                    "shelf_token_cap": "5000",
                    "max_cue_autoload": "2",
                    "associative_recall_mode": "shadow",
                    "associative_min_cosine": "0.62",
                    "associative_cold_min_cosine": "0.78",
                    "associative_max_stm": "2",
                    "associative_max_ltm": "3",
                    "associative_max_tokens": "500",
                    "associative_warm_turns": "6",
                    "associative_dim_turns": "20",
                    "typing_dispatch_delay_seconds": "2.5",
                    "typing_reassess_delay_seconds": "8.0",
                    "typing_reassess_max_checks": "6",
                    "scratchpad_max_notes": "15",
                    "scratchpad_max_chars_per_note": "900",
                },
            )
            assert save_resp.status_code == 200
            updated_cfg = load_companion_config(ws["cfg_dir"] / "companion.json")
            assert updated_cfg.scratchpad_max_notes == 15
            assert updated_cfg.scratchpad_max_chars_per_note == 900


def test_scratchpad_cross_session_persistence_expiry_and_snapshot_rule(tmp_path: Path) -> None:
    """sug_18d53c5a6bf1: cross-session RAM persistence, non-renewable expiry (1h/24h clamp), & start-of-turn snapshot rule."""
    ws = _setup_workspace(tmp_path)
    t0 = dt.datetime(2026, 12, 9, 17, 0, 0, tzinfo=dt.timezone.utc)
    cfg = load_models_config(ws["cfg_dir"] / "models.json")

    # Add two notes directly in Session A for primary user "sofia":
    # sp_1: default 1h (expires 18:00Z); sp_2: lifetime_hours=48 -> clamped to 24h (expires next day 17:00Z).
    n1 = add_scratchpad_note("sess_A", "Short working note", owner_username="sofia", now_utc=t0)
    n2 = add_scratchpad_note(
        "sess_A",
        "Long working note",
        lifetime_hours=48,
        owner_username="sofia",
        now_utc=t0,
    )
    assert n1["expires_at_utc"] == "2026-12-09T18:00:00Z"
    assert n2["lifetime_hours"] == 24.0
    assert n2["expires_at_utc"] == "2026-12-10T17:00:00Z"

    # Update NEVER extends expiry.
    upd = update_scratchpad_note(
        "sess_A",
        n1["note_id"],
        "Short working note edited",
        owner_username="sofia",
        now_utc=t0 + dt.timedelta(minutes=30),
    )
    assert upd["expires_at_utc"] == "2026-12-09T18:00:00Z"

    # Session B for same owner ("sofia") sees both notes; mid-turn expiration MUST NOT delete sp_1 at turn end!
    con = open_turns_db(ws["turns_db"])
    try:
        sid_b = create_session(con, owner_username="sofia", title="Session B")["session_id"]
        create_turn(con, session_id=sid_b, role="user", status="done", content="Turn at 17:59Z", started_at=t0.timestamp() + 3540)
        tb1 = create_turn(con, session_id=sid_b, role="assistant", status="pending", started_at=t0.timestamp() + 3541)
        create_turn(con, session_id=sid_b, role="user", status="done", content="Turn at 18:05Z", started_at=t0.timestamp() + 3900)
        tb2 = create_turn(con, session_id=sid_b, role="assistant", status="pending", started_at=t0.timestamp() + 3901)
    finally:
        con.close()

    # Clock starts at 17:59:50Z (sp_1 NOT yet expired at turn start), then advances past 18:00:00Z mid-turn.
    clock_state = {"now": dt.datetime(2026, 12, 9, 17, 59, 50, tzinfo=dt.timezone.utc)}

    class _AdvancingLLM(_ScriptedLLM):
        def stream_chat(self, *args, **kwargs):
            clock_state["now"] = dt.datetime(2026, 12, 9, 18, 0, 10, tzinfo=dt.timezone.utc)
            return super().stream_chat(*args, **kwargs)

    llm_b1 = _AdvancingLLM(
        [[StreamChunk("text", "<shadow>Ok.</shadow>\nopened: neutral\nMid-turn.\n<emotion>neutral | ok</emotion>"), StreamChunk("done")]]
    )
    list(
        run_turn(
            session_id=sid_b,
            turn_id=tb1["turn_id"],
            tier_id="cheap",
            client=llm_b1,
            models_cfg=cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            thinking_dir=ws["thinking_dir"],
            changelog_path=ws["changelog_path"],
            companion_cfg_path=ws["cfg_dir"] / "companion.json",
            now_fn=lambda: clock_state["now"],
        )
    )
    b3_b1 = str(llm_b1.calls[0]["messages"][-1]["content"])
    assert "Short working note edited" in b3_b1
    assert "EXPIRED 2026-12-09T18:00:00Z" not in b3_b1
    # Snapshot rule: sp_1 expired mid-turn so it MUST still exist for the next waking turn!
    remaining_after_b1 = list_scratchpad_notes(sid_b, owner_username="sofia", now_utc=clock_state["now"])
    assert [n["note_id"] for n in remaining_after_b1] == ["sp_1", "sp_2"]
    assert remaining_after_b1[0]["expired"] is True
    assert remaining_after_b1[1]["expired"] is False

    # Next waking turn at 18:05Z sees sp_1 marked EXPIRED 2026-12-09T18:00:00Z, and sweeps sp_1 at turn end while keeping sp_2!
    t_after = dt.datetime(2026, 12, 9, 18, 5, 0, tzinfo=dt.timezone.utc)
    llm_b2 = _ScriptedLLM(
        [[StreamChunk("text", "<shadow>Saw expired note.</shadow>\nopened: neutral\nLetting it go.\n<emotion>neutral | clear</emotion>"), StreamChunk("done")]]
    )
    list(
        run_turn(
            session_id=sid_b,
            turn_id=tb2["turn_id"],
            tier_id="cheap",
            client=llm_b2,
            models_cfg=cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            thinking_dir=ws["thinking_dir"],
            changelog_path=ws["changelog_path"],
            companion_cfg_path=ws["cfg_dir"] / "companion.json",
            now_fn=lambda: t_after,
        )
    )
    b3_b2 = str(llm_b2.calls[0]["messages"][-1]["content"])
    assert "EXPIRED 2026-12-09T18:00:00Z" in b3_b2
    assert "Short working note edited" in b3_b2
    remaining_after_b2 = list_scratchpad_notes(sid_b, owner_username="sofia", now_utc=t_after)
    assert [n["note_id"] for n in remaining_after_b2] == ["sp_2"]
