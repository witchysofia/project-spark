"""Isolated tests for `sug_abe566293735` (drafts read path & host decision notes on approvals/denials)."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

from companion.auth import SpeakerIdentity, TRUST_PRIMARY
from companion.engine.turn_loop import _build_runtime_inventory
from companion.memory.changelog import load_changelog_events
from companion.memory.library import materialize_starter_library
from companion.memory.promotion import (
    LIST_DRAFTS_TOOL_SCHEMA,
    make_list_drafts_tool_handler,
    promote_draft,
    propose_memory_update,
    reject_draft,
    respond_to_denied_draft,
)
from companion.memory.shelf import load_shelf, materialize_starter_shelf


def test_list_drafts_inventory_ids_and_host_decision_notes(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    shelf_dir = data_dir / "shelf"
    lib_dir = data_dir / "library"
    drafts_dir = data_dir / "drafts"
    backups_dir = data_dir / "backups"
    archive_dir = data_dir / "archive"
    changelog_path = data_dir / "changelog.json"
    materialize_starter_shelf(shelf_dir)
    materialize_starter_library(lib_dir)

    d_ok = propose_memory_update(
        target="data/library/human.json",
        operation="upsert_claim",
        payload={
            "claim": {
                "id": "human-note-test",
                "text": "Sofia prefers concise summaries.",
                "evidence": "TOLD",
                "date": "2026-12-12",
            }
        },
        rationale="Record host preference.",
        drafts_dir=drafts_dir,
        library_dir=lib_dir,
        shelf_dir=shelf_dir,
    )
    d_deny = propose_memory_update(
        target="data/library/project.json",
        operation="upsert_claim",
        payload={
            "claim": {
                "id": "proj-note-test",
                "text": "Temporary speculative claim.",
                "evidence": "MEASURED",
                "date": "2026-12-12",
            }
        },
        rationale="Test denial note.",
        drafts_dir=drafts_dir,
        library_dir=lib_dir,
        shelf_dir=shelf_dir,
    )

    # 1. Runtime inventory lists pending draft IDs + targets (not just a bare count).
    shelf = load_shelf(shelf_dir=shelf_dir)
    inv = _build_runtime_inventory(
        now_utc=dt.datetime(2026, 12, 12, 12, 0, tzinfo=dt.timezone.utc),
        active_tools=[LIST_DRAFTS_TOOL_SCHEMA],
        shelf=shelf,
        chip_id="cheap",
        model="fake-cheap",
        speaker=SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True, trust_tier=TRUST_PRIMARY),
        block_filter=lambda _b: True,
        library_dir=lib_dir,
        drafts_dir=drafts_dir,
    )
    assert f"{d_ok['draft_id']} -> data/library/human.json" in inv
    assert f"{d_deny['draft_id']} -> data/library/project.json" in inv

    # 2. Primary-only list_drafts tool returns metadata; guest is refused.
    guest_handler = make_list_drafts_tool_handler(drafts_dir=drafts_dir, is_primary=False)
    g_res = guest_handler({"status": "pending"})
    assert g_res["status"] == "refused"

    primary_handler = make_list_drafts_tool_handler(drafts_dir=drafts_dir, is_primary=True)
    p_res = primary_handler({"status": "pending"})
    assert p_res["status"] == "ok"
    assert p_res["total_matching"] == 2

    # 3. Approving with a review_note surfaces `host_note:` in changelog AND in list_drafts(status='promoted').
    promote_draft(
        d_ok["draft_id"],
        review_note="Approved cleanly — matches our agreement.",
        drafts_dir=drafts_dir,
        library_dir=lib_dir,
        shelf_dir=shelf_dir,
        backups_dir=backups_dir,
        archive_dir=archive_dir,
        changelog_path=changelog_path,
    )
    cl_events = load_changelog_events(changelog_path=changelog_path)
    promo_ev = next(e for e in cl_events if d_ok["draft_id"] in str(e.id or ""))
    assert any("host_note: Approved cleanly" in d for d in (promo_ev.details or ()))

    promoted_res = primary_handler({"status": "promoted"})
    assert promoted_res["total_matching"] == 1
    assert promoted_res["drafts"][0]["review_note"] == "Approved cleanly — matches our agreement."

    # 4. Denying with a justification surfaces `review_note` in list_drafts AND in respond_to_denied_draft().
    reject_draft(
        d_deny["draft_id"],
        review_note="Too speculative; wait for real test results.",
        justified=True,
        drafts_dir=drafts_dir,
    )
    denied_res = primary_handler({"draft_id": d_deny["draft_id"]})
    assert denied_res["drafts"][0]["review_note"] == "Too speculative; wait for real test results."

    resp_out = respond_to_denied_draft(
        d_deny["draft_id"],
        decision="withdraw",
        companion_note="Agreed, withdrawing until measured.",
        drafts_dir=drafts_dir,
    )
    assert resp_out["review_note"] == "Too speculative; wait for real test results."
