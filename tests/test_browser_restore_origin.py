"""Regression tests for D3 (`sug_87c294a8660c`): restored browser tabs stamp origin='restore'."""

from __future__ import annotations

import json
from pathlib import Path

from companion.engine.tool_ergonomics import annotate_tool_result
from companion.tools.browser_session import (
    BrowserConfig,
    BrowserSessionManager,
    FakeBrowserBackend,
)


def test_restored_tabs_record_origin_restore_and_null_visited_at_utc(tmp_path: Path) -> None:
    state_path = tmp_path / "browser_state.json"
    state_path.write_text(
        json.dumps(
            {
                "saved_tabs": [
                    {"url": "https://example.org/restored-1", "title": "Saved One"},
                    {"url": "https://example.org/restored-2", "title": "Saved Two"},
                ]
            }
        ),
        encoding="utf-8",
    )
    cfg = BrowserConfig(
        enabled=True,
        restore_tabs_on_start=True,
        max_open_tabs=5,
    )
    backend = FakeBrowserBackend(
        pages={
            "https://example.org/restored-1": {"title": "Saved One", "text": "Body 1"},
            "https://example.org/restored-2": {"title": "Saved Two", "text": "Body 2"},
            "https://example.org/live-visit": {"title": "Live Visit", "text": "Body 3"},
        },
        max_open_tabs=5,
    )
    mgr = BrowserSessionManager(
        cfg=cfg,
        backend=backend,
        state_path=state_path,
        bookmarks_path=tmp_path / "bookmarks.json",
        resolve_dns=False,
    )
    try:
        # Starting + navigating live restores the two saved tabs first, then performs 1 real visit.
        nav = mgr.navigate("https://example.org/live-visit")
        assert nav["ok"] is True

        hist = mgr.history(limit=20)
        assert hist["ok"] is True
        assert hist["count"] == 3
        assert hist["restored_count"] == 2
        assert hist["visited_count"] == 1

        restored_entries = [h for h in hist["history"] if h["origin"] == "restore"]
        visited_entries = [h for h in hist["history"] if h["origin"] == "navigate"]
        assert len(restored_entries) == 2
        assert len(visited_entries) == 1

        for r in restored_entries:
            assert r["visited_at_utc"] is None
            assert isinstance(r["restored_at_utc"], str) and r["restored_at_utc"].endswith("Z")

        v = visited_entries[0]
        assert v["url"] == "https://example.org/live-visit"
        assert isinstance(v["visited_at_utc"], str) and v["visited_at_utc"].endswith("Z")
        assert v["restored_at_utc"] is None

        annotated = annotate_tool_result("browser_history", {}, hist)
        assert annotated["outcome_state"] == "SUCCEEDED (READ-ONLY)"
        assert "1 visited, 2 restored" in annotated["result_line"]
    finally:
        mgr.close()
