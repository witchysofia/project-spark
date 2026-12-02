"""Tests for the house-wide `read_shared` tool (`shared/`)."""

from __future__ import annotations

import os
from pathlib import Path

from companion.engine.tool_ergonomics import annotate_tool_result
from companion.tools.shared_read import make_shared_read_tool_handler, read_shared


def test_read_shared_traverse_and_read_files(tmp_path: Path) -> None:
    repo = tmp_path / "house"
    shared = repo / "shared"
    (shared / "books" / "nested").mkdir(parents=True)
    (shared / ".gitkeep").write_text("", encoding="utf-8")
    (shared / "welcome.txt").write_text("line1\nline2\nline3\n", encoding="utf-8")
    (shared / "books" / "nested" / "notes.md").write_text("# Notes\nalpha\nbeta\n", encoding="utf-8")
    (shared / "image.bin").write_bytes(b"\xff\xfe\x00\x01\x80\x81")

    # 1. List root directory (hides .gitkeep)
    root_res = read_shared("", repo_dir=repo, logs_dir=tmp_path / "logs")
    assert root_res["ok"] is True
    assert root_res["kind"] == "directory"
    assert root_res["dirs"] == ["books"]
    assert [f["path"] for f in root_res["files"]] == ["image.bin", "welcome.txt"]

    ann_dir = annotate_tool_result("read_shared", {"path": ""}, root_res)
    assert "listed shared/." in ann_dir["result_line"]

    # 2. Traverse nested folders recursively
    rec_res = read_shared("books", recursive=True, repo_dir=repo, logs_dir=tmp_path / "logs")
    assert rec_res["ok"] is True
    assert rec_res["dirs"] == ["books/nested"]
    assert [f["path"] for f in rec_res["files"]] == ["books/nested/notes.md"]

    # 3. Read file with line span
    file_res = read_shared(
        "books/nested/notes.md",
        start_line=2,
        end_line=3,
        repo_dir=repo,
        logs_dir=tmp_path / "logs",
    )
    assert file_res["ok"] is True
    assert file_res["kind"] == "file"
    assert file_res["total_lines"] == 3
    assert file_res["returned_lines"] == 2
    assert "2: alpha" in file_res["content"]
    assert "3: beta" in file_res["content"]

    ann_file = annotate_tool_result("read_shared", {"path": "books/nested/notes.md"}, file_res)
    assert "read shared/books/nested/notes.md L2-L3/3" in ann_file["result_line"]

    # 4. Binary file handled gracefully
    bin_res = read_shared("image.bin", repo_dir=repo, logs_dir=tmp_path / "logs")
    assert bin_res["ok"] is False
    assert bin_res["is_binary"] is True

    # 5. Handler wrapper works
    handler = make_shared_read_tool_handler(repo_dir=repo, logs_dir=tmp_path / "logs")
    h_out = handler({"path": "welcome.txt", "start_line": 1, "end_line": 2})
    assert h_out["ok"] is True
    assert "1: line1" in h_out["content"]


def test_read_shared_refuses_traversal_and_escape(tmp_path: Path) -> None:
    repo = tmp_path / "house"
    shared = repo / "shared"
    shared.mkdir(parents=True)
    secret = repo / ".env"
    secret.write_text("SECRET=123", encoding="utf-8")

    for bad_path in ("../.env", "a/../../.env", "/etc/passwd", "C:\\Windows\\win.ini", "bad\x00path"):
        res = read_shared(bad_path, repo_dir=repo, logs_dir=tmp_path / "logs")
        assert res["ok"] is False
        assert res["status"] == "refused"

    # Symlink escape check (best-effort if OS allows symlink creation without admin)
    escape_link = shared / "escape_env"
    try:
        os.symlink(secret, escape_link)
    except OSError:
        return
    res_sym = read_shared("escape_env", repo_dir=repo, logs_dir=tmp_path / "logs")
    assert res_sym["ok"] is False
    assert res_sym["status"] == "refused"


def test_read_shared_mounted_for_primary_and_trusted_only(tmp_path: Path) -> None:
    from companion.auth import TRUST_EPHEMERAL, TRUST_PERMANENT, TRUST_PRIMARY, SpeakerIdentity
    from companion.config import load_models_config
    from companion.engine.turn_loop import _make_default_tool_handlers
    from companion.llm.client import LLMClient
    import datetime as dt

    models_cfg = load_models_config()
    now_fn = lambda: dt.datetime(2026, 12, 2, 4, 50, 0, tzinfo=dt.timezone.utc)

    def _mounted_names(sp: SpeakerIdentity) -> set[str]:
        schemas, handlers = _make_default_tool_handlers(
            speaker=sp,
            block_filter=lambda _b: True,
            library_dir=tmp_path / "library",
            drafts_dir=tmp_path / "drafts",
            turns_db_path=tmp_path / "turns.sqlite",
            locks_db_path=tmp_path / "locks.sqlite",
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            shelf_proposals_dir=tmp_path / "shelf_proposals",
            shelf_dir=tmp_path / "shelf",
            diary_dir=tmp_path / "diary",
            objections_dir=tmp_path / "objections",
            suggestions_dir=tmp_path / "suggestions",
            logs_dir=tmp_path / "logs",
            changelog_path=tmp_path / "changelog.json",
            companion_cfg_path=None,
            web_search_cfg_path=None,
            web_search_http_client=None,
            client=LLMClient(),
            models_cfg=models_cfg,
            now_fn=now_fn,
            repo_dir=tmp_path,
        )
        return {s["name"] for s in schemas} & set(handlers.keys())

    assert "read_shared" in _mounted_names(
        SpeakerIdentity("sofia", "Sofia", is_primary=True, trust_tier=TRUST_PRIMARY)
    )
    assert "read_shared" in _mounted_names(
        SpeakerIdentity("sasha", "Sasha", is_primary=False, is_trusted=True, trust_tier=TRUST_PERMANENT)
    )
    assert "read_shared" not in _mounted_names(
        SpeakerIdentity("mom", "Mom", is_primary=False, is_family=True, trust_tier=TRUST_PERMANENT)
    )
    assert "read_shared" not in _mounted_names(
        SpeakerIdentity("guest1", "Guest", is_primary=False, trust_tier=TRUST_PERMANENT)
    )
    assert "read_shared" not in _mounted_names(
        SpeakerIdentity("guest_a_1234", "Anon", is_primary=False, trust_tier=TRUST_EPHEMERAL)
    )


def test_read_shared_search_returns_matching_chunks(tmp_path: Path) -> None:
    repo = tmp_path / "house"
    shared = repo / "shared"
    (shared / "books").mkdir(parents=True)

    # Create an 850-line file (3 chunks: 1-400, 401-800, 801-850)
    lines = [f"filler line {i}" for i in range(1, 851)]
    lines[10] = "First Needle appears here"       # line 11 -> chunk 1 (1..400)
    lines[500] = "Second needle appears deeper"   # line 501 -> chunk 2 (401..800)
    lines[820] = "Third NEEDLE near end"          # line 821 -> chunk 3 (801..850)
    (shared / "books" / "long.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (shared / "other.txt").write_text("unrelated\nneedle in other file\n", encoding="utf-8")

    # 1. File-level search (case-insensitive)
    res_file = read_shared("books/long.txt", query="needle", repo_dir=repo, logs_dir=tmp_path / "logs")
    assert res_file["ok"] is True
    assert res_file["kind"] == "search"
    assert res_file["total_matches"] == 3
    assert [c["chunk_index"] for c in res_file["matching_chunks"]] == [1, 2, 3]
    assert res_file["matching_chunks"][1]["start_line"] == 401
    assert res_file["matching_chunks"][1]["end_line"] == 800
    assert [m["line"] for m in res_file["matches"]] == [11, 501, 821]

    ann = annotate_tool_result("read_shared", {"path": "books/long.txt", "query": "needle"}, res_file)
    assert "found 3 match(es)" in ann["result_line"]
    assert "3 chunk(s)" in ann["result_line"]

    # 2. Case-sensitive search across entire shared/ root
    res_dir = read_shared("", query="Needle", case_sensitive=True, repo_dir=repo, logs_dir=tmp_path / "logs")
    assert res_dir["ok"] is True
    assert res_dir["total_matches"] == 1
    assert res_dir["matches"][0]["path"] == "books/long.txt"
    assert res_dir["matches"][0]["chunk_index"] == 1
