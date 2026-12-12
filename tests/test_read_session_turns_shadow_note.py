"""Isolated tests for `sug_e925a20ad34c` (`read_session_turns` `include_shadow_notes` primary-only)."""

from __future__ import annotations

from pathlib import Path

from companion.auth import SpeakerIdentity, TRUST_PERMANENT, TRUST_PRIMARY
from companion.engine.nightmares_sandbox import _make_readonly_session_turns
from companion.guards.db import complete_turn, create_session, create_turn, open_turns_db
from companion.memory.router import read_session_turns_for_tool


def test_read_session_turns_include_shadow_notes_primary_only_and_sandbox(tmp_path: Path) -> None:
    db_path = tmp_path / "turns.sqlite"
    con = open_turns_db(db_path)
    try:
        s_prim = create_session(con, owner_username="sofia", title="Primary")["session_id"]
        create_turn(con, session_id=s_prim, role="user", content="Hello", status="done", started_at=100.0)
        ta = create_turn(con, session_id=s_prim, role="assistant", status="pending", started_at=101.0)
        complete_turn(
            con,
            ta["turn_id"],
            status="done",
            content="Hi Sofia.",
            shadow_note="PRIVATE_SHADOW_PRIMARY",
            emotion="neutral",
            chip_id="cheap",
            model="fake",
            endpoint="http://127.0.0.1",
            prompt_tokens=1,
            completion_tokens=1,
            finished_at=102.0,
        )

        s_guest = create_session(con, owner_username="guest_a", title="Guest")["session_id"]
        create_turn(con, session_id=s_guest, role="user", content="Hi", status="done", started_at=200.0)
        tg = create_turn(con, session_id=s_guest, role="assistant", status="pending", started_at=201.0)
        complete_turn(
            con,
            tg["turn_id"],
            status="done",
            content="Hello guest.",
            shadow_note="PRIVATE_SHADOW_GUEST",
            emotion="neutral",
            chip_id="cheap",
            model="fake",
            endpoint="http://127.0.0.1",
            prompt_tokens=1,
            completion_tokens=1,
            finished_at=202.0,
        )
        tgs = create_turn(con, session_id=s_guest, role="assistant", status="pending", started_at=203.0)
        complete_turn(
            con,
            tgs["turn_id"],
            status="read_no_reply",
            content="",
            shadow_note="PRIVATE_SILENT_GUEST",
            emotion="neutral",
            silence_kind="no_response_needed",
            silence_reason="done",
            chip_id="cheap",
            model="fake",
            endpoint="http://127.0.0.1",
            prompt_tokens=1,
            completion_tokens=1,
            finished_at=204.0,
        )

        # Default (include_shadow_notes=False) omits shadow_note on normal done turns.
        r_default = read_session_turns_for_tool(
            s_prim,
            turns_db_path=db_path,
            allow_shadow_notes=True,
        )
        assert r_default["found"] is True
        asst_default = [t for t in r_default["turns"] if t["turn_id"] == ta["turn_id"]][0]
        assert "shadow_note" not in asst_default

        # Primary with include_shadow_notes=True returns stored shadow_note.
        r_with = read_session_turns_for_tool(
            s_prim,
            include_shadow_notes=True,
            allow_shadow_notes=True,
            turns_db_path=db_path,
        )
        asst_with = [t for t in r_with["turns"] if t["turn_id"] == ta["turn_id"]][0]
        assert asst_with["shadow_note"] == "PRIVATE_SHADOW_PRIMARY"

        # Guest with include_shadow_notes=True is hard-refused.
        r_guest_refused = read_session_turns_for_tool(
            s_guest,
            include_shadow_notes=True,
            allow_shadow_notes=False,
            owner_username="guest_a",
            turns_db_path=db_path,
        )
        assert r_guest_refused["found"] is False
        assert r_guest_refused["status"] == "refused"

        # Guest default read also omits silent-turn shadow_note.
        r_guest_ok = read_session_turns_for_tool(
            s_guest,
            allow_shadow_notes=False,
            owner_username="guest_a",
            turns_db_path=db_path,
        )
        assert all("shadow_note" not in t for t in r_guest_ok["turns"])

        # Nightmares sandbox mirrors primary-only gating (no unconditional shadow_note leak).
        sb_guest = _make_readonly_session_turns(
            con,
            speaker=SpeakerIdentity(username="guest_a", display_name="Guest", is_primary=False, trust_tier=TRUST_PERMANENT),
        )
        assert sb_guest({"session_id": s_guest, "include_shadow_notes": True})["status"] == "refused"
        sb_g_default = sb_guest({"session_id": s_guest})
        assert all("shadow_note" not in t for t in sb_g_default["turns"])

        sb_prim = _make_readonly_session_turns(
            con,
            speaker=SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True, trust_tier=TRUST_PRIMARY),
        )
        sb_p_off = sb_prim({"session_id": s_prim})
        assert all("shadow_note" not in t for t in sb_p_off["turns"])
        sb_p_on = sb_prim({"session_id": s_prim, "include_shadow_notes": True})
        assert any(t.get("shadow_note") == "PRIVATE_SHADOW_PRIMARY" for t in sb_p_on["turns"])
    finally:
        con.close()
