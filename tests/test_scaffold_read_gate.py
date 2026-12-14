"""Tests for `sug_6ee34f40360a`: single-source scaffold_read gate, DENY_EXCEPTIONS,
separator normalization, fail-closed guarantee, and `gate_exception` audit logging.
"""

from __future__ import annotations

import json
from pathlib import Path

from companion.tools.scaffold_read import (
    ALLOWED_READ_ROOTS,
    DENIED_PATH_PREFIXES,
    DENY_EXCEPTIONS,
    SCAFFOLD_TOOL_SCHEMAS,
    _evaluate_path_gate,
    list_scaffold_files,
    read_scaffold_span,
    search_scaffold_files,
    verify_plan_citations,
)


def _build_fake_repo(tmp_path: Path) -> tuple[Path, Path]:
    repo = tmp_path / "repo"
    logs_dir = tmp_path / "logs"
    (repo / "companion").mkdir(parents=True)
    (repo / "companion" / "sample.py").write_text("X = 1\n", encoding="utf-8")
    (repo / "data" / "backups" / "shelf" / "format").mkdir(parents=True)
    (repo / "data" / "backups" / "shelf" / "format" / "20261214_backup.md").write_text(
        "SECRET_SHELF_BACKUP_PROSE_NEVER_LOGGED\nline2\n",
        encoding="utf-8",
    )
    (repo / "data" / "backups" / "library").mkdir(parents=True)
    (repo / "data" / "backups" / "library" / "threads.json").write_text("{}", encoding="utf-8")
    (repo / "data" / "backups" / "people").mkdir(parents=True)
    (repo / "data" / "backups" / "people" / "guest.json").write_text("{}", encoding="utf-8")
    (repo / "data" / "diary").mkdir(parents=True)
    (repo / "data" / "diary" / "2026-12-14.json").write_text("{}", encoding="utf-8")
    (repo / "data" / "audit").mkdir(parents=True)
    (repo / "data" / "audit" / "audit.sqlite").write_text("bin", encoding="utf-8")
    (repo / "data" / "unlisted").mkdir(parents=True)
    (repo / "data" / "unlisted" / "note.txt").write_text("unlisted\n", encoding="utf-8")
    (repo / "README.md").write_text("# Root readme\n", encoding="utf-8")
    (repo / ".env").write_text("API_KEY=secret\n", encoding="utf-8")
    return repo, logs_dir


def test_tool_descriptions_derived_from_live_gate_constants():
    by_name = {s["name"]: s["description"] for s in SCAFFOLD_TOOL_SCHEMAS}
    for tool_name in ("list_scaffold_files", "read_scaffold_span"):
        desc = by_name[tool_name]
        for root in ALLOWED_READ_ROOTS:
            assert f"`{root}/`" in desc, f"{tool_name} description missing allowed root {root}"
        for pref in DENIED_PATH_PREFIXES:
            expected = f"`{pref}`" if pref.startswith(".") else f"`{pref}/`"
            assert expected in desc, f"{tool_name} description missing denied prefix {pref}"
        for exc in DENY_EXCEPTIONS:
            assert f"`{exc}/`" in desc, f"{tool_name} description missing deny exception {exc}"


def test_gate_is_fail_closed_and_normalizes_separators(tmp_path: Path):
    repo, logs_dir = _build_fake_repo(tmp_path)

    # Backslash, forward-slash, and repeated separators resolve identically via DENY_EXCEPTIONS
    for raw_path in (
        r"data\backups\shelf\format\20261214_backup.md",
        "data/backups/shelf/format/20261214_backup.md",
        "data//backups///shelf/format/20261214_backup.md",
    ):
        res = read_scaffold_span(raw_path, repo_dir=repo, logs_dir=logs_dir)
        assert res["ok"] is True
        assert res["path"] == "data/backups/shelf/format/20261214_backup.md"
        assert res["matched_rule"] == "deny_exception:data/backups/shelf"

    # Sibling data/backups/* and all denied prefixes are strictly refused (both slash styles)
    for refused_path in (
        "data/backups/library/threads.json",
        r"data\backups\library\threads.json",
        "data/backups/people/guest.json",
        r"data\backups\people\guest.json",
        "data/diary/2026-12-14.json",
        "data/audit/audit.sqlite",
        ".env",
        r"data\backups\shelf\..\library\threads.json",
        "data/backups/shelf/../../diary/2026-12-14.json",
    ):
        res = read_scaffold_span(refused_path, repo_dir=repo, logs_dir=logs_dir)
        assert res["ok"] is False, f"Expected refusal for {refused_path}"
        assert res["status"] == "refused"

    # Paths matching NEITHER denied nor allowed roots are refused fail-closed
    for unlisted_path in ("README.md", "data/unlisted/note.txt"):
        allowed, rule, via_exc = _evaluate_path_gate(unlisted_path)
        assert allowed is False
        assert rule == "outside_allowlist"
        assert via_exc is False
        res = read_scaffold_span(unlisted_path, repo_dir=repo, logs_dir=logs_dir)
        assert res["ok"] is False
        assert res["status"] == "refused"


def test_gate_exception_audit_log_emits_normalized_path_and_zero_prose(tmp_path: Path):
    repo, logs_dir = _build_fake_repo(tmp_path)

    # 1. Normal allowed read emits NO `gate_exception` event
    ok_norm = read_scaffold_span("companion/sample.py", repo_dir=repo, logs_dir=logs_dir, turn_id="t_norm")
    assert ok_norm["ok"] is True
    assert ok_norm["matched_rule"] == "allow:companion"

    # 2. Deny-exception read emits a `gate_exception` event with zero prose
    ok_exc = read_scaffold_span(
        r"data\backups\shelf\format\20261214_backup.md",
        repo_dir=repo,
        logs_dir=logs_dir,
        turn_id="t_exc",
    )
    assert ok_exc["ok"] is True
    assert ok_exc["matched_rule"] == "deny_exception:data/backups/shelf"

    # 3. list_scaffold_files and verify_plan_citations also surface deny_exceptions / matched_rule
    listed = list_scaffold_files(prefix=r"data\backups\shelf", repo_dir=repo, logs_dir=logs_dir, turn_id="t_list")
    assert listed["ok"] is True
    assert "data/backups/shelf" in listed["deny_exceptions"]
    assert listed["prefix"] == "data/backups/shelf"

    cited = verify_plan_citations(
        [{"path": r"data\backups\shelf\format\20261214_backup.md", "start_line": 1}],
        repo_dir=repo,
        logs_dir=logs_dir,
        turn_id="t_cite",
    )
    assert cited["ok"] is True
    assert cited["results"][0]["matched_rule"] == "deny_exception:data/backups/shelf"

    searched = search_scaffold_files(
        "SECRET_SHELF_BACKUP_PROSE_NEVER_LOGGED",
        prefix=r"data\backups\shelf",
        repo_dir=repo,
        logs_dir=logs_dir,
        turn_id="t_search",
    )
    assert searched["ok"] is True
    assert searched["total_matches"] == 1

    log_file = logs_dir / "companion.jsonl"
    assert log_file.is_file()
    raw_log = log_file.read_text(encoding="utf-8")
    events = [json.loads(line) for line in raw_log.splitlines() if line.strip()]
    exc_events = [
        ev
        for ev in events
        if isinstance(ev.get("detail"), dict) and ev["detail"].get("event") == "gate_exception"
    ]
    assert {ev["detail"]["tool"] for ev in exc_events} == {
        "read_scaffold_span",
        "list_scaffold_files",
        "verify_plan_citations",
        "search_scaffold_files",
    }
    for ev in exc_events:
        d = ev["detail"]
        assert d["matched_rule"] == "deny_exception:data/backups/shelf"
        assert "\\" not in d["normalized_path"]
        assert d["normalized_path"].startswith("data/backups/shelf")
        assert "SECRET_SHELF_BACKUP_PROSE_NEVER_LOGGED" not in json.dumps(ev)
    # Normal allowlist read never triggers `gate_exception`
    assert all(ev["detail"].get("turn_id") != "t_norm" for ev in exc_events)
