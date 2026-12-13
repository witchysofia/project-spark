"""Regression tests for `sug_a8daa2e5ab82`: reach_out Shared Store lane, two-tier guard, and window timestamps."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from companion.engine.reachout import _run_reachout_completion
from companion.guards.engine_policy import (
    ALLOWED_TOOLS,
    APPEND_ONLY_SHARED_SURFACE_TOOLS,
    ENGINE_SHARED_SURFACE_OPT_IN,
    INTERACTIVE_HOUSE_WRITE_TOOLS,
    assert_engine_tool_allowlist,
)
from companion.llm.client import CompletionResult
from companion.memory.shared_store import (
    StoreSeenTracker,
    evaluate_shared_store,
    make_shared_store_tool_handlers,
    open_shared_store_db,
)
from companion.security.untrusted import assert_no_taint_trigger_tools


def test_two_tier_engine_policy_guard_allows_only_reach_out_and_names_blocking_set() -> None:
    assert "store_write" not in INTERACTIVE_HOUSE_WRITE_TOOLS
    assert "store_write" in APPEND_ONLY_SHARED_SURFACE_TOOLS
    assert ENGINE_SHARED_SURFACE_OPT_IN == {"reach_out": frozenset({"store_write"})}
    assert "store_write" in ALLOWED_TOOLS["reach_out"]
    assert "store_read" in ALLOWED_TOOLS["reach_out"]

    # reach_out passes both without (disabled) and with (enabled) store_read/store_write.
    base_reach = ["read_diary", "load_block", "search_archive", "list_sessions", "read_session_turns"]
    assert_engine_tool_allowlist("reach_out", base_reach)
    assert_engine_tool_allowlist("reach_out", base_reach + ["store_read", "store_write"])

    # Every other non-interactive engine fails loudly naming BOTH engine and APPEND_ONLY_SHARED_SURFACE_TOOLS.
    for eng in ("idle_thoughts_inward", "self_reflection", "diary", "tune", "dreamcycle", "dream"):
        with pytest.raises(PermissionError, match=f"{eng}.*APPEND_ONLY_SHARED_SURFACE_TOOLS"):
            assert_engine_tool_allowlist(eng, ["read_diary", "load_block", "search_archive", "store_write"])

    # Interactive house write tools still fail loudly naming INTERACTIVE_HOUSE_WRITE_TOOLS on reach_out.
    with pytest.raises(PermissionError, match="reach_out.*INTERACTIVE_HOUSE_WRITE_TOOLS"):
        assert_engine_tool_allowlist("reach_out", base_reach + ["manage_threads"])


def test_build_time_taint_trigger_assertion_fails_closed() -> None:
    assert_no_taint_trigger_tools(
        "reach_out",
        ["read_diary", "load_block", "search_archive", "list_sessions", "read_session_turns"],
    )
    with pytest.raises(PermissionError, match="TAINT_TRIGGER_TOOLS"):
        assert_no_taint_trigger_tools(
            "reach_out",
            ["read_diary", "web_search", "store_write"],
        )


def test_access_mode_stamps_write_lane_and_seen_ids_scope_and_eval_reports_window(tmp_path: Path) -> None:
    cfg_path = tmp_path / "shared_store.json"
    cfg_path.write_text(
        json.dumps({"enabled": True, "enabled_since_utc": "2026-12-13T02:00:00Z"}),
        encoding="utf-8",
    )
    db_path = tmp_path / "entries.sqlite"

    # Non-primary / unknown mode refused truthfully naming access_mode.
    refused_handlers = make_shared_store_tool_handlers(
        access_mode="engine_lane:idle_thoughts",
        author="azoth",
        db_path=db_path,
        cfg_path=cfg_path,
    )
    ref = refused_handlers["store_write"]({"body": "Should fail."})
    assert ref["status"] == "refused"
    assert "engine_lane:idle_thoughts" in ref["error"]

    # Primary session write stamps write_lane='primary_session' and seen_ids_scope='primary_turn'.
    t1 = dt.datetime(2026, 12, 13, 3, 0, tzinfo=dt.timezone.utc)
    p_handlers = make_shared_store_tool_handlers(
        access_mode="primary_session",
        author="azoth",
        tracker=StoreSeenTracker(),
        db_path=db_path,
        cfg_path=cfg_path,
        now_fn=lambda: t1,
    )
    w1 = p_handlers["store_write"]({"body": "Primary turn observation."})
    assert w1["status"] == "written"
    assert w1["write_lane"] == "primary_session"
    assert w1["seen_ids_scope"] == "primary_turn"

    # reach_out lane read + write stamps write_lane='reach_out' and seen_ids_scope='reach_out_run'.
    t2 = dt.datetime(2026, 12, 14, 3, 0, tzinfo=dt.timezone.utc)
    r_tracker = StoreSeenTracker()
    r_handlers = make_shared_store_tool_handlers(
        access_mode="engine_lane:reach_out",
        author="azoth",
        tracker=r_tracker,
        db_path=db_path,
        cfg_path=cfg_path,
        now_fn=lambda: t2,
    )
    rd = r_handlers["store_read"]({"limit": 10})
    assert len(rd["entries"]) == 1
    w2 = r_handlers["store_write"]({"body": "Reach-out knock observation."})
    assert w2["status"] == "written"
    assert w2["write_lane"] == "reach_out"
    assert w2["seen_ids_scope"] == "reach_out_run"

    con = open_shared_store_db(db_path)
    try:
        rows = con.execute(
            "SELECT entry_id, write_lane, seen_ids_scope, seen_ids_json FROM entries ORDER BY seq ASC"
        ).fetchall()
        assert rows[0]["write_lane"] == "primary_session"
        assert rows[0]["seen_ids_scope"] == "primary_turn"
        assert rows[1]["write_lane"] == "reach_out"
        assert rows[1]["seen_ids_scope"] == "reach_out_run"
        assert json.loads(rows[1]["seen_ids_json"]) == [w1["entry_id"]]
    finally:
        con.close()

    report = evaluate_shared_store(
        db_path=db_path,
        cfg_path=cfg_path,
        now_utc=dt.datetime(2026, 12, 15, 3, 0, tzinfo=dt.timezone.utc),
    )
    assert report["enabled"] is True
    assert report["enabled_since_utc"] == "2026-12-13T02:00:00Z"
    assert report["first_entry_utc"] == "2026-12-13T03:00:00Z"
    assert report["window_start_utc"] == "2026-12-13T03:00:00Z"
    assert report["window_end_utc"] == "2027-01-10T03:00:00Z"
    assert report["by_lane"] == {"primary_session": 1, "reach_out": 1}
    assert report["azoth_by_lane"] == {"primary_session": 1, "reach_out": 1}
    assert report["by_seen_ids_scope"] == {"primary_turn": 1, "reach_out_run": 1}


def test_run_reachout_completion_mounts_store_tools_only_when_enabled(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    captured_tools: list[list[str]] = []

    class _CaptureLLM:
        def complete(self, tier, *, system_prompt, messages, tools=None, **kwargs) -> CompletionResult:
            captured_tools.append([str(t["name"]) for t in (tools or [])])
            return CompletionResult(
                content='{"should_reach_out": false, "skip_reason": "quiet"}',
                tool_calls=(),
                chip_id="deepseek-flash",
                model="deepseek-chat",
                endpoint="https://example.invalid",
                prompt_tokens=10,
                completion_tokens=10,
                finish_reason="stop",
            )

    class _Tier:
        chip_id = "deepseek-flash"
        model = "deepseek-chat"
        endpoint = "https://example.invalid"

    import companion.memory.shared_store as ss_mod

    # 1. Disabled -> 5 read tools only
    monkeypatch.setattr(ss_mod, "load_shared_store_config", lambda *a, **k: ss_mod.SharedStoreConfig(enabled=False))
    _run_reachout_completion(
        llm=_CaptureLLM(),  # type: ignore[arg-type]
        tier=_Tier(),
        system_prompt="sys",
        user_content="usr",
        turns_db_path=tmp_path / "turns.sqlite",
        library_dir=tmp_path / "library",
        archive_dir=tmp_path / "archive",
        diary_dir=tmp_path / "diary",
        primary_username="sofia",
    )
    assert "store_write" not in captured_tools[-1]
    assert "store_read" not in captured_tools[-1]

    # 2. Enabled -> mounts store_read + store_write and passes exact-match allowlist assertions
    monkeypatch.setattr(ss_mod, "load_shared_store_config", lambda *a, **k: ss_mod.SharedStoreConfig(enabled=True))
    _run_reachout_completion(
        llm=_CaptureLLM(),  # type: ignore[arg-type]
        tier=_Tier(),
        system_prompt="sys",
        user_content="usr",
        turns_db_path=tmp_path / "turns.sqlite",
        library_dir=tmp_path / "library",
        archive_dir=tmp_path / "archive",
        diary_dir=tmp_path / "diary",
        primary_username="sofia",
    )
    assert "store_read" in captured_tools[-1]
    assert "store_write" in captured_tools[-1]
