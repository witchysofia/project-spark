"""Regression tests for hub sub-tab preservation on Acknowledge and live Thinking streaming."""

from __future__ import annotations

from pathlib import Path


def test_base_template_preserves_hub_tabs_and_streams_thinking_inside_room_hub():
    base_html = Path(
        "companion/templates/companion/base.html"
    ).read_text(encoding="utf-8")

    # 1. Native thinking live chunk handler checks DOM `#thinking-live-list` instead of obsolete
    #    `activeDrawerTab !== "thinking"` (since Thinking lives inside the `room` hub).
    assert 'activeDrawerTab !== "thinking"' not in base_html
    assert 'var listEl = document.getElementById("thinking-live-list");' in base_html
    assert 'cardEl.setAttribute("data-thinking-turn", turnId);' in base_html
    assert 'var thTarget = document.getElementById("hub-tab-body") ? "#hub-tab-body" : "#drawer-content";' in base_html

    # 2. Modal forms (`#modal-root`) and sub-tab responses targeting `#drawer-content`
    #    are routed into `#hub-tab-body` so hub navigation tabs are never wiped out.
    assert 'ev.detail.target.id === "modal-root"' in base_html
    assert 'htmx:beforeSwap' in base_html
    assert 'respText.indexOf(\'id="hub-tab-body"\') === -1' in base_html
