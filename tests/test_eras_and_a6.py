"""Tests for Phase 04d (A6): full Tier 2 library era snapshots (excluding diary),
primary-only vs --all-speakers turn sampling, CLI flags, and feedback response seen-state."""

from __future__ import annotations

import datetime as dt
import json
from io import StringIO
from pathlib import Path

import pytest
from django.core.management import call_command

from companion.config import load_companion_config
from companion.guards.db import create_session, create_turn, get_meta, open_turns_db
from companion.memory.eras import create_era_snapshot, verify_era_snapshot
from companion.memory.library import materialize_starter_library
from companion.memory.objections import (
    FEEDBACK_RESPONSES_SEEN_META_KEY,
    file_design_objection,
    get_unseen_feedback_responses,
    mark_feedback_responses_seen,
    respond_to_objection,
)
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.suggestions import file_suggestion, respond_to_suggestion


def _seed_era_dirs(tmp_path: Path) -> dict[str, Path]:
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    diary_dir = tmp_path / "diary"
    eras_dir = tmp_path / "eras"
    turns_db = tmp_path / "turns.sqlite"

    (lib_dir / "people").mkdir(parents=True, exist_ok=True)
    (lib_dir / "people" / "host.json").write_text(
        json.dumps(
            {
                "id": "people/host",
                "summary": "the primary host card",
                "cross_links": [],
                "claims": [
                    {"id": "sof-1", "text": "Primary human.", "evidence": "TOLD", "status": "active"}
                ],
            }
        ),
        encoding="utf-8",
    )
    # Plant a fake nested diary subfolder inside library AND a sibling data/diary to verify exclusion.
    (lib_dir / "diary").mkdir(parents=True, exist_ok=True)
    (lib_dir / "diary" / "2026-11-28.json").write_text('{"body_b64": "c2VjcmV0"}', encoding="utf-8")
    diary_dir.mkdir(parents=True, exist_ok=True)
    (diary_dir / "2026-11-28.json").write_text('{"body_b64": "c2VjcmV0"}', encoding="utf-8")

    cfg = load_companion_config()
    primary_user = cfg.primary_username

    con = open_turns_db(turns_db)
    try:
        s_host = create_session(con, title="the primary host Session", owner_username=primary_user)
        create_turn(
            con,
            session_id=s_host["session_id"],
            role="user",
            speaker="the primary host",
            content="the primary host primary message.",
            started_at=100.0,
            finished_at=100.0,
        )
        s_guest = create_session(con, title="Guest Session", owner_username="guest_mara_12ab")
        create_turn(
            con,
            session_id=s_guest["session_id"],
            role="user",
            speaker="@guest_mara_12ab",
            content="Guest private message.",
            started_at=200.0,
            finished_at=200.0,
        )
    finally:
        con.close()

    return {
        "shelf_dir": shelf_dir,
        "library_dir": lib_dir,
        "diary_dir": diary_dir,
        "eras_dir": eras_dir,
        "turns_db": turns_db,
        "primary_username": primary_user,
    }


def test_create_era_snapshot_copies_library_including_people_excludes_diary_and_defaults_primary_only(
    tmp_path: Path,
) -> None:
    ws = _seed_era_dirs(tmp_path)
    ts1 = dt.datetime(2026, 11, 28, 4, 0, 0, tzinfo=dt.timezone.utc)

    snap = create_era_snapshot(
        "pre-phase-05-interior",
        shelf_dir=ws["shelf_dir"],
        library_dir=ws["library_dir"],
        eras_dir=ws["eras_dir"],
        turns_db_path=ws["turns_db"],
        include_library=True,
        primary_only_turns=True,
        timestamp=ts1,
    )
    assert verify_era_snapshot(snap.snapshot_dir) is True
    assert "people/host.json" in snap.library_files
    assert "project.json" in snap.library_files
    assert (snap.snapshot_dir / "library" / "people" / "host.json").is_file()
    # Strictly excludes diary!
    assert not (snap.snapshot_dir / "library" / "diary").exists()
    assert not any("diary" in p.lower() for p in snap.library_files)

    # Primary-only default excludes guest turns and records speaker + owner_username
    sampled = json.loads((snap.snapshot_dir / "recent_turns.json").read_text(encoding="utf-8"))
    assert len(sampled) == 1
    assert sampled[0]["content"] == "the primary host primary message."
    assert sampled[0]["speaker"] == "the primary host"
    assert sampled[0]["owner_username"] == ws["primary_username"]

    # Tampering with copied library file breaks manifest SHA-256 verification
    (snap.snapshot_dir / "library" / "people" / "host.json").write_text("{}", encoding="utf-8")
    assert verify_era_snapshot(snap.snapshot_dir) is False

    # --all-speakers (`primary_only_turns=False`) & `--no-library` (`include_library=False`)
    ts2 = dt.datetime(2026, 11, 28, 4, 5, 0, tzinfo=dt.timezone.utc)
    snap_all = create_era_snapshot(
        "all-speakers-no-lib",
        shelf_dir=ws["shelf_dir"],
        library_dir=ws["library_dir"],
        eras_dir=ws["eras_dir"],
        turns_db_path=ws["turns_db"],
        include_library=False,
        primary_only_turns=False,
        timestamp=ts2,
    )
    assert snap_all.library_files == ()
    assert not (snap_all.snapshot_dir / "library").exists()
    sampled_all = json.loads((snap_all.snapshot_dir / "recent_turns.json").read_text(encoding="utf-8"))
    assert len(sampled_all) == 2
    assert {row["owner_username"] for row in sampled_all} == {
        ws["primary_username"],
        "guest_mara_12ab",
    }


def test_snapshot_era_cli_supports_label_flag_and_library_switches(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    ws = _seed_era_dirs(tmp_path)
    captured: list[dict[str, object]] = []

    import companion.management.commands.snapshot_era as cmd_mod

    def _fake_create(label: str, **kwargs: object):
        captured.append({"label": label, **kwargs})
        return create_era_snapshot(
            label,
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            eras_dir=ws["eras_dir"],
            turns_db_path=ws["turns_db"],
            turns_sample_limit=int(kwargs.get("turns_sample_limit", 10)),
            include_library=bool(kwargs.get("include_library", True)),
            primary_only_turns=bool(kwargs.get("primary_only_turns", True)),
            timestamp=dt.datetime(2026, 11, 28, 5, len(captured), 0, tzinfo=dt.timezone.utc),
        )

    monkeypatch.setattr(cmd_mod, "create_era_snapshot", _fake_create)

    out1 = StringIO()
    call_command("snapshot_era", "--label", "pre-phase-05-interior", "--include-library", stdout=out1)
    assert captured[-1]["label"] == "pre-phase-05-interior"
    assert captured[-1]["include_library"] is True
    assert captured[-1]["primary_only_turns"] is True

    out2 = StringIO()
    call_command("snapshot_era", "legacy-positional", "--no-library", "--all-speakers", stdout=out2)
    assert captured[-1]["label"] == "legacy-positional"
    assert captured[-1]["include_library"] is False
    assert captured[-1]["primary_only_turns"] is False


def test_feedback_responses_seen_helpers_track_objections_and_suggestions_in_meta(
    tmp_path: Path,
) -> None:
    turns_db = tmp_path / "turns.sqlite"
    obj_dir = tmp_path / "objections"
    sug_dir = tmp_path / "suggestions"

    obj = file_design_objection(
        target="cooldown",
        objection="Too rigid.",
        objections_dir=obj_dir,
    )
    sug = file_suggestion(
        title="Better diff",
        suggestion="Show summary lines.",
        suggestions_dir=sug_dir,
    )

    con = open_turns_db(turns_db)
    try:
        # Still open -> zero unseen responses
        initial = get_unseen_feedback_responses(con, objections_dir=obj_dir, suggestions_dir=sug_dir)
        assert initial == {"objections": [], "suggestions": [], "keys": []}

        # the primary host responds to both -> both appear unseen
        respond_to_objection(
            obj["objection_id"],
            status="acknowledged",
            response_text="Good point, we will adjust it.",
            objections_dir=obj_dir,
        )
        respond_to_suggestion(
            sug["suggestion_id"],
            status="implemented",
            response_text="Shipped in Phase 04.",
            suggestions_dir=sug_dir,
        )

        unseen = get_unseen_feedback_responses(con, objections_dir=obj_dir, suggestions_dir=sug_dir)
        assert len(unseen["objections"]) == 1
        assert len(unseen["suggestions"]) == 1
        assert len(unseen["keys"]) == 2

        # Mark seen -> persisted in turns.sqlite -> meta["feedback_responses_seen_ids"]
        mark_feedback_responses_seen(con, unseen["keys"])
        raw_meta = get_meta(con, FEEDBACK_RESPONSES_SEEN_META_KEY)
        assert raw_meta is not None
        assert len(json.loads(raw_meta)) == 2

        after = get_unseen_feedback_responses(con, objections_dir=obj_dir, suggestions_dir=sug_dir)
        assert after == {"objections": [], "suggestions": [], "keys": []}

        # If the primary host later updates the objection status to `resolved`, the new response surfaces!
        respond_to_objection(
            obj["objection_id"],
            status="resolved",
            response_text="Adjusted and deployed.",
            objections_dir=obj_dir,
        )
        updated = get_unseen_feedback_responses(con, objections_dir=obj_dir, suggestions_dir=sug_dir)
        assert len(updated["objections"]) == 1
        assert updated["objections"][0]["status"] == "resolved"
        assert updated["suggestions"] == []
    finally:
        con.close()
