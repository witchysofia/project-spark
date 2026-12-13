"""Regression tests for D5 (`sug_2756f49fe163` + `sug_5f52b4fb9ed1` + `rev_91decf49`)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

from companion.auth import SpeakerIdentity
from companion.engine.turn_loop import _build_runtime_inventory, _check_anchor_hashes
from companion.guards.db import open_turns_db
from companion.memory.changelog import sync_changelog
from companion.memory.shelf import load_shelf, materialize_starter_shelf, update_emotions_shelf
from companion.tools.scaffold_read import read_scaffold_span


def test_shelf_snapshots_emit_unified_diff_and_unique_transition_ids_across_reverts(tmp_path: Path) -> None:
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    cl_path = tmp_path / "changelog.json"
    cue_path = shelf_dir / "cue_index.md"
    state_a = cue_path.read_text(encoding="utf-8")
    state_b = state_a + "\n- `questions` | Open questions | cues: question, wonder\n"

    # 1. Baseline sync adopts BOTH hash and snapshot silently.
    sync_changelog(changelog_path=cl_path, shelf_dir=shelf_dir, repo_dir=tmp_path)
    store = json.loads(cl_path.read_text(encoding="utf-8"))
    assert store["shelf_snapshots"]["cue_index.md"] == state_a

    # 2. A -> B emits shelf_external with unified diff and keeps cause-unattributed wording.
    cue_path.write_text(state_b, encoding="utf-8")
    sync_changelog(changelog_path=cl_path, shelf_dir=shelf_dir, repo_dir=tmp_path)
    evs_1 = [e for e in json.loads(cl_path.read_text(encoding="utf-8"))["events"] if e["source"] == "shelf_external"]
    assert len(evs_1) == 1
    details_ab = "\n".join(evs_1[0]["details"])
    assert "cause unattributed" in details_ab
    assert "+- `questions` | Open questions | cues: question, wonder" in details_ab

    # 3. B -> A (revert) emits a second distinct event.
    cue_path.write_text(state_a, encoding="utf-8")
    sync_changelog(changelog_path=cl_path, shelf_dir=shelf_dir, repo_dir=tmp_path)
    evs_2 = [e for e in json.loads(cl_path.read_text(encoding="utf-8"))["events"] if e["source"] == "shelf_external"]
    assert len(evs_2) == 2
    assert evs_2[1]["id"] != evs_1[0]["id"]
    assert "-- `questions` | Open questions | cues: question, wonder" in "\n".join(evs_2[1]["details"])

    # 4. A -> B again (second arrival at B) MUST NOT collide with first B event (`rev_91decf49`)!
    cue_path.write_text(state_b, encoding="utf-8")
    sync_changelog(changelog_path=cl_path, shelf_dir=shelf_dir, repo_dir=tmp_path)
    evs_3 = [e for e in json.loads(cl_path.read_text(encoding="utf-8"))["events"] if e["source"] == "shelf_external"]
    assert len(evs_3) == 3
    assert len({e["id"] for e in evs_3}) == 3
    assert "+- `questions` | Open questions | cues: question, wonder" in "\n".join(evs_3[2]["details"])


def test_scaffold_read_allows_data_backups_shelf_only_and_refuses_sibling_backups(tmp_path: Path) -> None:
    shelf_bak = tmp_path / "data" / "backups" / "shelf" / "cue_index" / "20261212_draft_1.md"
    shelf_bak.parent.mkdir(parents=True, exist_ok=True)
    shelf_bak.write_text("# old cue index\n", encoding="utf-8")

    tier2_bak = tmp_path / "data" / "backups" / "positions" / "20261212_chg_1.json"
    tier2_bak.parent.mkdir(parents=True, exist_ok=True)
    tier2_bak.write_text('{"id": "positions"}\n', encoding="utf-8")

    person_bak = tmp_path / "data" / "backups" / "people" / "sofia.json"
    person_bak.parent.mkdir(parents=True, exist_ok=True)
    person_bak.write_text('{"id": "people/sofia"}\n', encoding="utf-8")

    ok_res = read_scaffold_span(
        "data/backups/shelf/cue_index/20261212_draft_1.md",
        repo_dir=tmp_path,
    )
    assert ok_res["ok"] is True
    assert "# old cue index" in ok_res["content"]

    for denied_path in (
        "data/backups/positions/20261212_chg_1.json",
        "data/backups/people/sofia.json",
    ):
        den = read_scaffold_span(denied_path, repo_dir=tmp_path)
        assert den["ok"] is False
        assert den["status"] == "refused"


def test_emotions_backup_unified_under_data_backups_shelf_emotions(tmp_path: Path) -> None:
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    backups_dir = tmp_path / "data" / "backups"
    changes_dir = tmp_path / "data" / "changes"
    res = update_emotions_shelf(
        operation="upsert_emotion",
        label="wry",
        description="Dry amusement at an ironic turn.",
        rationale="Add wry.",
        shelf_dir=shelf_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
    )
    bpath = Path(res["backup_path"])
    assert bpath.is_file()
    assert bpath.parent == backups_dir / "shelf" / "emotions"


def test_anchor_baseline_notice_and_loud_changelog_sync_error_in_inventory(tmp_path: Path) -> None:
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    shelf = load_shelf(shelf_dir=shelf_dir)
    turns_con = open_turns_db(tmp_path / "turns.sqlite")
    try:
        baselined: list[str] = []
        notice = _check_anchor_hashes(turns_con, shelf_dir=shelf_dir, baselined_out=baselined)
        assert notice == ""
        assert len(baselined) >= 1
        assert any(item.startswith("charter.md (") for item in baselined)

        primary = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)
        inv = _build_runtime_inventory(
            now_utc=dt.datetime(2026, 12, 13, 3, 0, tzinfo=dt.timezone.utc),
            active_tools=[],
            shelf=shelf,
            chip_id="deepseek-flash",
            model="deepseek-chat",
            speaker=primary,
            block_filter=lambda _: True,
            turns_con=turns_con,
            library_dir=tmp_path / "library",
            drafts_dir=tmp_path / "drafts",
            suggestions_dir=tmp_path / "suggestions",
            carryover_path=tmp_path / "carryover.json",
            scheduled_knocks_path=tmp_path / "knocks.json",
            anchor_baseline_adopted=baselined,
            changelog_sync_error="OSError",
        )
        assert "anchor_baseline_adopted (first observation):" in inv
        assert "changelog_sync: failed [error=OSError]" in inv
    finally:
        turns_con.close()
