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
