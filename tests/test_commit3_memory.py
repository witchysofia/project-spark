"""Tests for Commit 3: three-tier memory loader, inline corrections, and archive router."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from companion.guards.db import create_session, create_turn, open_turns_db
from companion.memory.library import (
    LibraryValidationError,
    load_library_block,
    render_block_for_context,
)
from companion.memory.router import load_block, search_archive
from companion.memory.shelf import SHELF_FILENAMES, load_shelf


def _make_shelf_fixture(tmp_path: Path, *, name: str = "TBD", cap: int = 3000) -> tuple[Path, Path]:
    cfg_path = tmp_path / "companion.json"
    cfg_path.write_text(
        json.dumps({"name": name, "portrait_scale": 2, "shelf_token_cap": cap}),
        encoding="utf-8",
    )
    shelf_dir = tmp_path / "shelf"
    shelf_dir.mkdir()
    for fname in SHELF_FILENAMES:
        (shelf_dir / fname).write_text(
            f"# {fname}\nIdentity for {{{{COMPANION_NAME}}}}.\n",
            encoding="utf-8",
        )
    return shelf_dir, cfg_path


class TestShelfLoader:
    def test_disk_edits_appear_immediately_on_next_load(self, tmp_path: Path) -> None:
        shelf_dir, cfg_path = _make_shelf_fixture(tmp_path, name="Aurelian")

        first = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path)
        assert first.companion_name == "Aurelian"
        assert "Identity for Aurelian." in first.rendered_text
        assert "{{COMPANION_NAME}}" not in first.rendered_text
        assert first.over_cap is False
        assert first.warning is None

        # Edit stance.md on disk and confirm zero stale caching
        (shelf_dir / "stance.md").write_text(
            "Updated stance for {{COMPANION_NAME}}: dry and observant.\n",
            encoding="utf-8",
        )
        second = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path)
        assert "Updated stance for Aurelian: dry and observant." in second.rendered_text

    def test_resolves_optional_last_name_and_full_name_placeholders(
        self, tmp_path: Path
    ) -> None:
        shelf_dir, cfg_path = _make_shelf_fixture(tmp_path, name="Julian")
        cfg_path.write_text(
            json.dumps(
                {
                    "name": "Julian",
                    "last_name": "Vane",
                    "portrait_scale": 1,
                    "shelf_token_cap": 3000,
                }
            ),
            encoding="utf-8",
        )
        (shelf_dir / "charter.md").write_text(
            "Anchor for {{COMPANION_FULL_NAME}} (called {{COMPANION_NAME}}, surname {{COMPANION_LAST_NAME}}).\n",
            encoding="utf-8",
        )

        bundle = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path)
        assert bundle.companion_name == "Julian"
        assert bundle.companion_full_name == "Julian Vane"
        assert "Anchor for Julian Vane (called Julian, surname Vane)." in bundle.rendered_text
        assert "{{COMPANION_FULL_NAME}}" not in bundle.rendered_text
        assert "{{COMPANION_LAST_NAME}}" not in bundle.rendered_text

    def test_flags_warning_when_over_token_cap(self, tmp_path: Path) -> None:
        shelf_dir, cfg_path = _make_shelf_fixture(tmp_path, cap=100)
        (shelf_dir / "charter.md").write_text("word " * 400, encoding="utf-8")

        bundle = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path)
        assert bundle.over_cap is True
        assert bundle.warning is not None
        assert "exceeds configured cap" in bundle.warning


class TestLibraryAndInlineCorrections:
    def test_corrected_claim_renders_both_original_and_authoritative_correction(
        self, tmp_path: Path
    ) -> None:
        lib_dir = tmp_path / "library"
        lib_dir.mkdir()
        block_data = {
            "id": "mistakes",
            "summary": "Past errors and authoritative corrections.",
            "cross_links": ["project"],
            "claims": [
                {
                    "id": "err-01",
                    "text": "The first prototype stored session logs inside django.sqlite.",
                    "evidence": "TOLD",
                    "status": "corrected",
                    "correction": {
                        "text": "Session logs live strictly in data/db/turns.sqlite, isolated from django.sqlite.",
                        "supersedes": "err-01",
                        "authoritative": True,
                    },
                }
            ],
        }
        (lib_dir / "mistakes.json").write_text(json.dumps(block_data), encoding="utf-8")

        block = load_library_block("mistakes", library_dir=lib_dir)
        assert block is not None
        rendered = render_block_for_context(block)
        assert "Original claim: The first prototype stored session logs inside django.sqlite." in rendered
        assert "AUTHORITATIVE CORRECTION (supersedes err-01): Session logs live strictly in data/db/turns.sqlite" in rendered

        tool_result = load_block("mistakes", library_dir=lib_dir)
        assert tool_result["found"] is True
        assert "AUTHORITATIVE CORRECTION" in tool_result["rendered"]

    def test_corrected_status_without_inline_correction_raises(self, tmp_path: Path) -> None:
        lib_dir = tmp_path / "library"
        lib_dir.mkdir()
        bad = {
            "id": "mistakes",
            "summary": "Broken correction",
            "cross_links": [],
            "claims": [
                {
                    "id": "err-02",
                    "text": "Something wrong",
                    "evidence": "READ",
                    "status": "corrected",
                }
            ],
        }
        (lib_dir / "mistakes.json").write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(LibraryValidationError, match="missing its inline 'correction'"):
            load_library_block("mistakes", library_dir=lib_dir)

    def test_unknown_and_traversal_block_ids_return_clean_not_found(
        self, tmp_path: Path
    ) -> None:
        lib_dir = tmp_path / "library"
        lib_dir.mkdir()
        res_missing = load_block("does_not_exist", library_dir=lib_dir)
        assert res_missing["found"] is False
        assert "not found" in res_missing["error"]

        res_traversal = load_block("../shelf/charter", library_dir=lib_dir)
        assert res_traversal["found"] is False


class TestSearchArchive:
    def test_search_archive_returns_matches_from_turns_and_files_without_mutation(
        self, tmp_path: Path
    ) -> None:
        db_path = tmp_path / "turns.sqlite"
        con = open_turns_db(db_path)
        try:
            sess = create_session(con, title="Old talk")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                content="Remember that brass astrolabe we talked about last winter?",
                started_at=500.0,
                finished_at=500.0,
            )
        finally:
            con.close()

        archive_dir = tmp_path / "archive"
        archive_dir.mkdir()
        export_file = archive_dir / "2026-01-export.md"
        export_file.write_text(
            "Notes on the brass astrolabe mechanism and old clockwork.\n",
            encoding="utf-8",
        )

        before_db_mtime = db_path.stat().st_mtime_ns
        before_file_mtime = export_file.stat().st_mtime_ns

        res = search_archive(
            "brass astrolabe",
            turns_db_path=db_path,
            archive_dir=archive_dir,
        )
        assert res["total"] == 2
        sources = {m["source"] for m in res["matches"]}
        assert sources == {"turns", "archive"}
        assert all("brass astrolabe" in m["excerpt"].lower() for m in res["matches"])

        # Confirm strictly read-only (no state mutation)
        assert db_path.stat().st_mtime_ns == before_db_mtime
        assert export_file.stat().st_mtime_ns == before_file_mtime

    def test_search_archive_missing_db_does_not_create_file(self, tmp_path: Path) -> None:
        missing_db = tmp_path / "turns.sqlite"
        empty_archive = tmp_path / "archive"
        empty_archive.mkdir()

        res = search_archive(
            "anything",
            turns_db_path=missing_db,
            archive_dir=empty_archive,
        )
        assert res["total"] == 0
        assert res["truncated"] is False
        assert res["hidden_matches"] == 0
        assert not missing_db.exists()

    def test_search_archive_reports_truncation_metadata_when_capped(self, tmp_path: Path) -> None:
        from companion.engine.tool_ergonomics import annotate_tool_result

        db_path = tmp_path / "turns.sqlite"
        archive_dir = tmp_path / "archive"
        archive_dir.mkdir()
        con = open_turns_db(db_path)
        try:
            sess = create_session(con, title="Archive Cap")
            for idx in range(5):
                create_turn(
                    con,
                    session_id=sess["session_id"],
                    role="assistant",
                    status="done",
                    content=f"Turn {idx} mentions silver compass needle.",
                )
        finally:
            con.close()

        capped = search_archive(
            "silver compass",
            turns_db_path=db_path,
            archive_dir=archive_dir,
            limit=3,
        )
        assert capped["total"] == 3
        assert capped["returned_matches"] == 3
        assert capped["total_matches"] == 5
        assert capped["hidden_matches"] == 2
        assert capped["truncated"] is True
        assert capped["cap_reason"] == "limit_cap"

        ann = annotate_tool_result("search_archive", {"query": "silver compass"}, capped)
        assert ann["outcome_state"] == "SUCCEEDED (READ-ONLY)"
        assert "found 5 match(es) (truncated; showing 3, 2 hidden)" in ann["result_line"]

        uncapped = search_archive(
            "silver compass",
            turns_db_path=db_path,
            archive_dir=archive_dir,
            limit=10,
        )
        assert uncapped["total_matches"] == 5
        assert uncapped["returned_matches"] == 5
        assert uncapped["hidden_matches"] == 0
        assert uncapped["truncated"] is False
        assert uncapped["cap_reason"] == ""
        assert uncapped["search_status"] == "ok"
        assert uncapped["turns_db_searched"] is True
        assert uncapped["exact_phrase_matches"] == 5
        assert uncapped["token_fallback_matches"] == 0
        assert uncapped["fallback_used"] is False
        assert all(m["match_type"] == "exact_phrase" for m in uncapped["matches"])


def test_search_archive_reports_token_fallback_and_db_absent_status(tmp_path: Path) -> None:
    """sug_1c678df50462 + sug_1ebd56ab6e43: distinguish exact vs token fallback & zero_matches vs db_absent."""
    from companion.engine.tool_ergonomics import annotate_tool_result
    from companion.guards.db import create_session, create_turn, open_turns_db

    # 1. Empty query -> explicit empty_query status
    empty_res = search_archive("   ", turns_db_path=tmp_path / "missing.sqlite", archive_dir=tmp_path / "missing_arch")
    assert empty_res["search_status"] == "empty_query"
    assert empty_res["turns_db_searched"] is False
    assert empty_res["fallback_used"] is False

    # 2. Absent turns.sqlite & no archive files -> db_absent (distinct from honest zero_matches!)
    absent_res = search_archive(
        "orbital resonance",
        turns_db_path=tmp_path / "nonexistent_turns.sqlite",
        archive_dir=tmp_path / "nonexistent_archive",
    )
    assert absent_res["total_matches"] == 0
    assert absent_res["search_status"] == "db_absent"
    assert absent_res["turns_db_searched"] is False
    assert absent_res["archive_files_searched"] == 0
    ann_absent = annotate_tool_result("search_archive", {"query": "orbital resonance"}, absent_res)
    assert "turns.sqlite absent" in ann_absent["result_line"]

    # 3. Present turns.sqlite: test zero_matches vs exact_phrase vs token_fallback!
    db_path = tmp_path / "turns.sqlite"
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()
    con = open_turns_db(db_path)
    try:
        sess = create_session(con, title="Fallback test")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Exact phrase copper lantern right here.",
        )
        create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="done",
            content="The copper wire was beside a brass lantern on the bench.",
        )
    finally:
        con.close()

    zero_res = search_archive("unmatched_zzz_token", turns_db_path=db_path, archive_dir=archive_dir)
    assert zero_res["search_status"] == "zero_matches"
    assert zero_res["turns_db_searched"] is True
    assert zero_res["turns_scored"] == 2
    assert zero_res["query_tokens"] == ["unmatched", "zzz", "token"]
    ann_zero = annotate_tool_result("search_archive", {"query": "unmatched_zzz_token"}, zero_res)
    assert "searched 2 turn(s)" in ann_zero["result_line"]

    mixed_res = search_archive("copper lantern", turns_db_path=db_path, archive_dir=archive_dir)
    assert mixed_res["search_status"] == "ok"
    assert mixed_res["turns_scored"] == 2
    assert mixed_res["query_tokens"] == ["copper", "lantern"]
    assert mixed_res["exact_phrase_matches"] == 1
    assert mixed_res["token_fallback_matches"] == 1
    assert mixed_res["fallback_used"] is True
    assert mixed_res["matches"][0]["match_type"] == "exact_phrase"
    assert mixed_res["matches"][0]["haystack"] == "turn"
    assert mixed_res["matches"][1]["match_type"] == "token_fallback"
    assert mixed_res["matches"][1]["haystack"] == "turn"
    ann_mixed = annotate_tool_result("search_archive", {"query": "copper lantern"}, mixed_res)
    assert "[exact_phrase=1, token_fallback=1]" in ann_mixed["result_line"]

