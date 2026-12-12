"""Isolated tests for Shared Resident Store v1 (`sug_166dd1715713`)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from companion.memory.shared_store import (
    NO_START_TIMESTAMP_LITERAL,
    STORE_WRITE_TOOL_SCHEMA,
    StoreSeenTracker,
    evaluate_shared_store,
    load_shared_store_config,
    make_shared_store_tool_handlers,
    open_shared_store_db,
    store_read,
    store_write,
)
from companion.security.untrusted import TAINT_STAMP_TOOLS, TurnTaintState, load_security_config
from companion.tools.scaffold_read import DENIED_PATH_PREFIXES


def test_shared_store_kill_switch_schema_cursors_truncation_taint_and_eval(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config" / "shared_store.json"
    db_path = tmp_path / "data" / "store" / "entries.sqlite"
    t0 = dt.datetime(2026, 12, 12, 18, 0, 0, tzinfo=dt.timezone.utc)

    # 1. Strict one-field write schema & security registration.
    assert list(STORE_WRITE_TOOL_SCHEMA["parameters"]["properties"].keys()) == ["body"]
    assert STORE_WRITE_TOOL_SCHEMA["parameters"]["required"] == ["body"]
    assert "store_write" in TAINT_STAMP_TOOLS
    assert "data/store" in DENIED_PATH_PREFIXES

    # 2. Fail-closed by default when config missing or enabled=false.
    assert load_shared_store_config(cfg_path).enabled is False
    with pytest.raises(PermissionError, match="disabled"):
        store_write("hello", author="azoth", db_path=db_path, cfg_path=cfg_path, now_utc=t0)
    with pytest.raises(PermissionError, match="disabled"):
        store_read(reader="morgana", db_path=db_path, cfg_path=cfg_path, now_utc=t0)

    ev_empty = evaluate_shared_store(db_path=db_path, cfg_path=cfg_path, now_utc=t0)
    assert ev_empty["start_at"] == NO_START_TIMESTAMP_LITERAL
    assert ev_empty["total_entries"] == 0
    assert ev_empty["azoth_floor_15_met"] is False

    # 3. Enable kill switch.
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps({"enabled": True}), encoding="utf-8")
    assert load_shared_store_config(cfg_path).enabled is True

    # 4. Write 3 entries (one on a web-tainted turn, stamped NOT blocked).
    taint = TurnTaintState()
    taint.mark_tainted("https://example.org/essay")
    sec_cfg = load_security_config(None)
    act, _reason = taint.check_tool_write("store_write", {"body": "x"}, sec_cfg)
    assert act == "stamp"

    tracker_a = StoreSeenTracker()
    az_handlers = make_shared_store_tool_handlers(
        is_primary=True,
        author="azoth",
        tracker=tracker_a,
        turn_taint=None,
        db_path=db_path,
        cfg_path=cfg_path,
        now_fn=lambda: t0,
    )
    w1 = az_handlers["store_write"]({"body": "First note from Azoth."})
    assert w1["status"] == "written"
    assert "total_entries" not in w1
    assert w1["web_tainted"] is False
    assert w1["seen_ids_capture_status"] == "ok"

    az_tainted = make_shared_store_tool_handlers(
        is_primary=True,
        author="azoth",
        tracker=StoreSeenTracker(),
        turn_taint=taint,
        db_path=db_path,
        cfg_path=cfg_path,
        now_fn=lambda: t0 + dt.timedelta(minutes=5),
    )
    w2 = az_tainted["store_write"]({"body": "Second note referencing web essay."})
    assert w2["status"] == "written"
    assert w2["web_tainted"] is True
    assert w2["taint_sources"] == ["https://example.org/essay"]

    w3 = store_write(
        "Third note from Azoth.",
        author="azoth",
        seen_ids=None,
        seen_ids_capture_status="error",
        db_path=db_path,
        cfg_path=cfg_path,
        now_utc=t0 + dt.timedelta(minutes=10),
    )
    assert w3["seen_ids_capture_status"] == "error"

    # 5. Morgana reads with limit=2 -> gets first 2 in insertion order + truncated=True (cursor stops at #2).
    tracker_m = StoreSeenTracker()
    m_handlers = make_shared_store_tool_handlers(
        is_primary=True,
        author="morgana",
        tracker=tracker_m,
        turn_taint=None,
        db_path=db_path,
        cfg_path=cfg_path,
        now_fn=lambda: t0 + dt.timedelta(minutes=20),
    )
    r1 = m_handlers["store_read"]({"limit": 2})
    assert r1["status"] == "ok"
    assert r1["truncated"] is True
    assert "total_entries" not in r1
    assert [e["entry_id"] for e in r1["entries"]] == [w1["entry_id"], w2["entry_id"]]
    assert r1["entries"][1]["web_tainted"] is True
    assert r1["entries"][1]["taint_sources"] == ["https://example.org/essay"]

    # Morgana writes right after reading -> server-side seen_ids automatically captures [w1, w2]!
    mw1 = m_handlers["store_write"]({"body": "Morgana reply after reading two."})
    assert mw1["status"] == "written"

    # Next read delivers entry #3 and Morgana's own #4 with truncated=False.
    r2 = m_handlers["store_read"]({"limit": 10})
    assert r2["truncated"] is False
    assert [e["entry_id"] for e in r2["entries"]] == [w3["entry_id"], mw1["entry_id"]]

    # Verify DB rows distinguish seen_ids=[]+'ok', seen_ids=[w1,w2]+'ok', and seen_ids=NULL+'error'.
    con = open_shared_store_db(db_path)
    try:
        rows = {
            r["entry_id"]: dict(r)
            for r in con.execute("SELECT * FROM entries ORDER BY seq ASC").fetchall()
        }
    finally:
        con.close()
    assert rows[w1["entry_id"]]["seen_ids_json"] == "[]"
    assert rows[w1["entry_id"]]["seen_ids_capture_status"] == "ok"
    assert rows[w3["entry_id"]]["seen_ids_json"] is None
    assert rows[w3["entry_id"]]["seen_ids_capture_status"] == "error"
    assert json.loads(rows[mw1["entry_id"]]["seen_ids_json"]) == [w1["entry_id"], w2["entry_id"]]

    # 6. Guest is hard-refused.
    g_handlers = make_shared_store_tool_handlers(
        is_primary=False,
        author="guest",
        db_path=db_path,
        cfg_path=cfg_path,
    )
    assert g_handlers["store_read"]({})["status"] == "refused"
    assert g_handlers["store_write"]({"body": "nope"})["status"] == "refused"

    # 7. Disabling kill switch halts access without deleting SQLite; evaluation still works.
    cfg_path.write_text(json.dumps({"enabled": False}), encoding="utf-8")
    assert m_handlers["store_read"]({})["status"] == "refused"
    assert db_path.is_file()

    ev = evaluate_shared_store(
        db_path=db_path,
        cfg_path=cfg_path,
        now_utc=t0 + dt.timedelta(days=7),
    )
    assert ev["enabled"] is False
    assert ev["total_entries"] == 4
    assert ev["by_author"] == {"azoth": 3, "morgana": 1}
    assert ev["start_at"] == "2026-12-12T18:00:00Z"
    assert ev["elapsed_days"] == 7.0
    assert ev["azoth_entry_count"] == 3
    assert ev["azoth_floor_15_met"] is False
    assert ev["tainted_entries"] == 1
    assert ev["seen_ids_capture_errors"] == 1
