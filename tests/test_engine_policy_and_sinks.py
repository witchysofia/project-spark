"""Isolated tests for Phase 02b: engine allowlists, unified sink dry-run, A4 promotion, & trust opt-ins."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from companion.guards.engine_policy import (
    ALLOWED_TOOLS,
    ALLOWED_WRITE_SINKS,
    INTERACTIVE_HOUSE_WRITE_TOOLS,
    assert_engine_tool_allowlist,
    is_account_trusted_for_reflection,
    set_account_trusted_for_reflection,
    validate_write_sink_payload,
)
from companion.memory.autonomy import (
    apply_autonomous_library_change,
    dry_run_autonomous_library_change,
    revert_change_to_backup,
)
from companion.memory.changelog import load_changelog_events
from companion.memory.library import materialize_starter_library
from companion.memory.promotion import (
    TIER2A_DRAFT_TARGETS,
    dry_run_memory_draft,
    is_tier2a_draft_target,
    make_propose_memory_tool_handler,
    promote_draft,
    propose_memory_update,
)
from companion.memory.shelf import materialize_starter_shelf, update_emotions_shelf


def _copy_isolated_dirs(tmp_path: Path) -> tuple[Path, Path]:
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    return shelf_dir, lib_dir


def test_engine_tool_allowlists_cover_all_engines_and_exclude_house_write_tools() -> None:
    expected_engines = {
        "idle_thoughts_inward",
        "idle_thoughts_outward",
        "self_reflection",
        "diary",
        "reach_out",
        "dreamcycle",
        "tune",
        "dream",
        "permanence",
        "mailbox",
        "nightmares",
        "audit_probe",
        "discord_doorway",
    }
    assert set(ALLOWED_TOOLS.keys()) == expected_engines
    assert set(ALLOWED_WRITE_SINKS.keys()) == expected_engines

    # Every non-interactive engine MUST exclude all interactive house write tools.
    for engine_name, tools in ALLOWED_TOOLS.items():
        assert tools.isdisjoint(INTERACTIVE_HOUSE_WRITE_TOOLS), f"leak in {engine_name}"
        assert_engine_tool_allowlist(engine_name, list(tools))

    # LIVE-H1 split invariants: inward has zero web tools; outward has zero private memory tools.
    assert "web_search" not in ALLOWED_TOOLS["idle_thoughts_inward"]
    assert "fetch_webpage" not in ALLOWED_TOOLS["idle_thoughts_inward"]
    assert ALLOWED_TOOLS["idle_thoughts_outward"].isdisjoint({"read_diary", "load_block", "search_archive"})
    assert ALLOWED_TOOLS["nightmares"] == frozenset(
        {"load_block", "search_archive", "list_sessions", "read_session_turns"}
    )

    # Exact-match enforcement rejects both extra tools and missing tools.
    with pytest.raises(PermissionError, match="house write tool"):
        assert_engine_tool_allowlist(
            "idle_thoughts_inward",
            ["read_diary", "load_block", "search_archive", "update_person_notes"],
        )
    with pytest.raises(PermissionError, match="unexpected="):
        assert_engine_tool_allowlist(
            "idle_thoughts_inward",
            ["read_diary", "load_block", "search_archive", "web_search"],
        )
    with pytest.raises(PermissionError, match="missing="):
        assert_engine_tool_allowlist("diary", ["read_diary", "load_block"])
    with pytest.raises(KeyError):
        assert_engine_tool_allowlist("unknown_engine", [])


def test_validate_write_sink_payload_closes_correct_claim_and_shelf_dir_seams(
    tmp_path: Path,
) -> None:
    shelf_dir, lib_dir = _copy_isolated_dirs(tmp_path)

    # Seed one claim in positions.json so we can test correct_claim dry-run cleanly.
    apply_autonomous_library_change(
        block_id="positions",
        operation="add_claim",
        payload={
            "claim": {
                "id": "pos-dry-01",
                "text": "Initial test position.",
                "evidence": "MEASURED",
                "topic": "architecture",
                "date": "2026-11-27",
            }
        },
        rationale="Seed for dry-run check.",
        library_dir=lib_dir,
        archive_dir=tmp_path / "archive",
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
    )

    # 1. Missing correction_text fails pre-commit dry-run cleanly without touching disk!
    ok_bad, err_bad = validate_write_sink_payload(
        "self_reflection",
        "autonomous_library",
        {
            "block_id": "positions",
            "operation": "correct_claim",
            "payload": {"claim_id": "pos-dry-01"},
            "rationale": "Missing correction_text seam check.",
        },
        library_dir=lib_dir,
        shelf_dir=shelf_dir,
    )
    assert ok_bad is False
    assert "correction_text" in err_bad

    # 2. Valid correct_claim passes dry-run without writing live file.
    before_bytes = (lib_dir / "positions.json").read_text(encoding="utf-8")
    ok_good, err_good = validate_write_sink_payload(
        "self_reflection",
        "autonomous_library",
        {
            "block_id": "positions",
            "operation": "correct_claim",
            "payload": {"claim_id": "pos-dry-01", "correction_text": "Refined test position."},
            "rationale": "Valid correction dry-run.",
        },
        library_dir=lib_dir,
        shelf_dir=shelf_dir,
    )
    assert ok_good is True and err_good == ""
    assert (lib_dir / "positions.json").read_text(encoding="utf-8") == before_bytes

    # 3. cue_index_draft forwards isolated shelf_dir cleanly (missing summary fails pre-commit).
    ok_cue_bad, err_cue_bad = validate_write_sink_payload(
        "self_reflection",
        "cue_index_draft",
        {
            "target": "data/shelf/cue_index.md",
            "operation": "upsert_cue_entry",
            "payload": {"block_id": "new_isolated_block", "cues": ["isolated cue"]},
            "rationale": "Missing summary.",
        },
        library_dir=lib_dir,
        shelf_dir=shelf_dir,
    )
    assert ok_cue_bad is False
    assert "summary" in err_cue_bad

    # 4. Undeclared write sink for an engine is refused.
    ok_wrong_sink, err_wrong = validate_write_sink_payload(
        "diary",
        "autonomous_library",
        {"block_id": "positions", "operation": "add_claim", "payload": {}},
        library_dir=lib_dir,
        shelf_dir=shelf_dir,
    )
    assert ok_wrong_sink is False
    assert "not permitted" in err_wrong

    # 5. Direct dry_run_autonomous_library_change refuses host-gated Tier 2A blocks.
    with pytest.raises(PermissionError):
        dry_run_autonomous_library_change(
            block_id="human",
            operation="add_claim",
            payload={"claim": {"id": "h-x", "text": "x", "evidence": "TOLD"}},
            rationale="Forbidden.",
            library_dir=lib_dir,
        )

    # 6. Additional sink validations: emotions, carryover, reach_out time_passed refusal, close_thread.
    ok_emo_bad, _ = validate_write_sink_payload(
        "self_reflection",
        "emotions",
        {"operation": "remove_emotion", "label": "neutral", "rationale": "Cannot remove neutral."},
        shelf_dir=shelf_dir,
    )
    assert ok_emo_bad is False
    ok_emo_ok, _ = validate_write_sink_payload(
        "self_reflection",
        "emotions",
        {
            "operation": "upsert_emotion",
            "label": "wistful",
            "description": "quietly remembering something distant.",
            "rationale": "Valid emotion dry-run.",
        },
        shelf_dir=shelf_dir,
    )
    assert ok_emo_ok is True

    ok_co_bad, _ = validate_write_sink_payload(
        "idle_thoughts_inward",
        "carryover",
        {"operation": "drop", "thought_id": "t1"},
    )
    assert ok_co_bad is False
    ok_ro_bad, err_ro = validate_write_sink_payload(
        "reach_out",
        "reach_out_delivery",
        {"grounds_type": "time_passed", "grounds_summary": "x", "message": "hi"},
    )
    assert ok_ro_bad is False and "time_passed" in err_ro


def test_revert_change_to_backup_honors_isolated_shelf_dir_for_emotions(tmp_path: Path) -> None:
    shelf_dir, _ = _copy_isolated_dirs(tmp_path)
    backups_dir = tmp_path / "backups"
    changes_dir = tmp_path / "changes"
    emo_path = shelf_dir / "emotions.md"
    original_emo = emo_path.read_text(encoding="utf-8")

    res = update_emotions_shelf(
        operation="upsert_emotion",
        label="wistful",
        description="quietly remembering something distant.",
        rationale="Add isolated emotion label.",
        shelf_dir=shelf_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
    )
    assert "wistful" in emo_path.read_text(encoding="utf-8")

    reverted = revert_change_to_backup(
        res["change_id"],
        reason="Test isolated shelf_dir revert.",
        shelf_dir=shelf_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
    )
    assert reverted["review_status"] == "reverted"
    assert emo_path.read_text(encoding="utf-8") == original_emo


def test_tier2a_draft_restriction_tainted_metadata_and_cue_index_archive_receipt(
    tmp_path: Path,
) -> None:
    shelf_dir, lib_dir = _copy_isolated_dirs(tmp_path)
    drafts_dir = tmp_path / "drafts"
    archive_dir = tmp_path / "archive"
    backups_dir = tmp_path / "backups"
    ops_db = tmp_path / "ops.sqlite"

    assert TIER2A_DRAFT_TARGETS == frozenset({"human", "project", "origin", "cosmology", "cue_index"})
    assert is_tier2a_draft_target("data/library/human.json") is True
    assert is_tier2a_draft_target("data/shelf/cue_index.md") is True
    assert is_tier2a_draft_target("data/library/positions.json") is False
    assert is_tier2a_draft_target("data/library/people/host.json") is False

    # 1. With enforce_tier2a_only=True, Tier 2B blocks are refused unless tainted_turn=True.
    with pytest.raises(PermissionError, match="Tier 2A"):
        propose_memory_update(
            target="data/library/positions.json",
            operation="upsert_claim",
            payload={
                "claim": {
                    "id": "pos-blocked",
                    "text": "Should use autonomous write.",
                    "evidence": "MEASURED",
                    "date": "2026-11-27",
                    "topic": "craft",
                }
            },
            rationale="Tier 2A gate test.",
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
            enforce_tier2a_only=True,
        )

    # dry_run_memory_draft also enforces Tier 2A and catches missing claim on correct_claim.
    with pytest.raises(KeyError):
        dry_run_memory_draft(
            target="data/library/human.json",
            operation="correct_claim",
            payload={"claim_id": "nonexistent-claim", "correction_text": "Nope"},
            rationale="Missing claim check.",
            library_dir=lib_dir,
            enforce_tier2a_only=True,
        )

    # 2. Tainted-turn carve-out via tool handler stages Pending Draft with tainted_turn=True and source_urls.
    handler = make_propose_memory_tool_handler(
        drafts_dir=drafts_dir,
        library_dir=lib_dir,
        shelf_dir=shelf_dir,
        enforce_tier2a_only=True,
        tainted_turn_fn=lambda: True,
        source_urls_fn=lambda: ["https://example.org/source-a", "https://example.org/source-a"],
    )
    handler_res = handler(
        {
            "target": "data/library/positions.json",
            "operation": "upsert_claim",
            "payload": {
                "claim": {
                    "id": "pos-tainted",
                    "text": "Drafted during web-tainted turn for primary host review.",
                    "evidence": "READ",
                    "date": "2026-11-27",
                    "topic": "craft",
                }
            },
            "rationale": "Web-tainted carve-out.",
        }
    )
    assert handler_res["status"] == "drafted"
    assert handler_res["tainted_turn"] is True
    saved_tainted = json.loads((drafts_dir / f"{handler_res['draft_id']}.json").read_text(encoding="utf-8"))
    assert saved_tainted["tainted_turn"] is True
    assert saved_tainted["source_urls"] == ["https://example.org/source-a"]

    # 3. Promoting cue_index remove_cues appends a JSON receipt to data/archive/cue_index_archive.json.
    add_cue = propose_memory_update(
        target="data/shelf/cue_index.md",
        operation="upsert_cue_entry",
        payload={
            "block_id": "people/host",
            "summary": "companion notes on the primary host",
            "cues": ["keep cue", "retire cue"],
        },
        rationale="Add two cues.",
        drafts_dir=drafts_dir,
        shelf_dir=shelf_dir,
        enforce_tier2a_only=True,
    )
    promote_draft(
        add_cue["draft_id"],
        drafts_dir=drafts_dir,
        shelf_dir=shelf_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        ops_db_path=ops_db,
    )

    rem_cue = propose_memory_update(
        target="data/shelf/cue_index.md",
        operation="remove_cues",
        payload={"block_id": "people/host", "cues": ["retire cue"]},
        rationale="Retire noisy cue.",
        drafts_dir=drafts_dir,
        shelf_dir=shelf_dir,
        enforce_tier2a_only=True,
    )
    prom = promote_draft(
        rem_cue["draft_id"],
        drafts_dir=drafts_dir,
        shelf_dir=shelf_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        ops_db_path=ops_db,
    )
    assert prom["status"] == "promoted"
    assert prom["archived_to"] == "cue_index_archive.json"
    arch_file = archive_dir / "cue_index_archive.json"
    assert arch_file.is_file()
    arch_data = json.loads(arch_file.read_text(encoding="utf-8"))
    assert arch_data["source_block"] == "cue_index"
    assert arch_data["entries"][-1]["target_block_id"] == "people/host"
    assert arch_data["entries"][-1]["removed_cues"] == ["retire cue"]


def test_trusted_for_reflection_optin_is_durable_dated_and_changelog_visible(
    tmp_path: Path,
) -> None:
    optins_path = tmp_path / "trusted_reflection_optins.json"
    changelog_path = tmp_path / "changelog.json"
    t0 = dt.datetime(2026, 12, 2, 10, 0, 0, tzinfo=dt.timezone.utc)
    t1 = dt.datetime(2026, 12, 3, 15, 30, 0, tzinfo=dt.timezone.utc)

    assert is_account_trusted_for_reflection("peer", optins_path=optins_path) is False

    granted = set_account_trusted_for_reflection(
        "peer",
        trusted=True,
        note="primary host and companion explicitly opted peer into full reflection scope.",
        optins_path=optins_path,
        changelog_path=changelog_path,
        now_utc=t0,
    )
    assert granted["trusted"] is True
    assert granted["updated_at_utc"] == "2026-12-02T10:00:00Z"
    assert is_account_trusted_for_reflection("peer", optins_path=optins_path) is True

    revoked = set_account_trusted_for_reflection(
        "peer",
        trusted=False,
        note="Revoked cleanly.",
        optins_path=optins_path,
        changelog_path=changelog_path,
        now_utc=t1,
    )
    assert revoked["trusted"] is False
    assert len(revoked["history"]) == 2
    assert is_account_trusted_for_reflection("peer", optins_path=optins_path) is False

    events = load_changelog_events(changelog_path=changelog_path)
    assert len(events) == 2
    assert "granted for @peer" in events[0].title
    assert "revoked for @peer" in events[1].title
