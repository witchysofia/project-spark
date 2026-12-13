"""Regression tests for `sug_c21c56d7fb36`: SHA-pinned test artifact dump & freshness check."""

from __future__ import annotations

from pathlib import Path

import pytest

from companion.testing.artifact import (
    evaluate_artifact_freshness,
    parse_junit_xml_to_artifact,
    write_test_run_artifact,
)
from companion.tools.scaffold_read import read_scaffold_span


_SAMPLE_JUNIT_CLEAN = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" tests="3" errors="0" failures="0" skipped="1">
    <testcase classname="tests.test_alpha" file="tests/test_alpha.py" name="test_one" time="0.01"/>
    <testcase classname="tests.test_alpha" file="tests/test_alpha.py" name="test_two" time="0.02"/>
    <testcase classname="tests.test_beta" file="tests/test_beta.py" name="test_skip" time="0.00">
      <skipped message="optional"/>
    </testcase>
  </testsuite>
</testsuites>
"""

_SAMPLE_JUNIT_FAIL = """<?xml version="1.0" encoding="utf-8"?>
<testsuites>
  <testsuite name="pytest" tests="2" errors="0" failures="1" skipped="0">
    <testcase classname="tests.test_alpha" file="tests/test_alpha.py" name="test_ok" time="0.01"/>
    <testcase classname="tests.test_alpha" file="tests/test_alpha.py" name="test_broken" time="0.02">
      <failure message="AssertionError: expected 5 got 10">traceback line 1</failure>
    </testcase>
  </testsuite>
</testsuites>
"""


def test_parse_junit_xml_clean_and_failure_shapes(tmp_path: Path) -> None:
    xml_clean = tmp_path / "clean.xml"
    xml_clean.write_text(_SAMPLE_JUNIT_CLEAN, encoding="utf-8")

    art = parse_junit_xml_to_artifact(
        xml_clean,
        tree_sha="abcdef1234567890abcdef1234567890abcdef12",
        finished_at_utc="2026-12-13T02:40:00Z",
    )
    assert art["tree_sha"] == "abcdef1234567890abcdef1234567890abcdef12"
    assert art["tree_sha_short"] == "abcdef1"
    assert art["is_dirty"] is False
    assert art["totals"] == {"passed": 2, "failed": 0, "error": 0, "skipped": 1}
    assert art["per_file"] == {
        "tests/test_alpha.py": {"passed": 2, "failed": 0, "error": 0, "skipped": 0},
        "tests/test_beta.py": {"passed": 0, "failed": 0, "error": 0, "skipped": 1},
    }
    assert art["failures"] == []

    xml_fail = tmp_path / "fail.xml"
    xml_fail.write_text(_SAMPLE_JUNIT_FAIL, encoding="utf-8")
    art_fail = parse_junit_xml_to_artifact(
        xml_fail,
        tree_sha="dirty:abcdef1",
        is_dirty=True,
        finished_at_utc="2026-12-13T02:41:00Z",
    )
    assert art_fail["is_dirty"] is True
    assert art_fail["totals"] == {"passed": 1, "failed": 1, "error": 0, "skipped": 0}
    assert len(art_fail["failures"]) == 1
    assert art_fail["failures"][0]["nodeid"] == "tests/test_alpha.py::test_broken"
    assert "expected 5 got 10" in art_fail["failures"][0]["one_line_reason"]


def test_evaluate_artifact_freshness_current_stale_and_dirty() -> None:
    full_sha = "1234567890abcdef1234567890abcdef12345678"
    other_sha = "ffffffffffffffffffffffffffffffffffffffff"

    ok = evaluate_artifact_freshness({"tree_sha": full_sha, "is_dirty": False}, current_head_sha=full_sha)
    assert ok["fresh"] is True
    assert ok["status"] == "current"

    stale = evaluate_artifact_freshness({"tree_sha": full_sha, "is_dirty": False}, current_head_sha=other_sha)
    assert stale["fresh"] is False
    assert stale["status"] == "stale_sha_mismatch"
    assert "STALE" in stale["notice"]

    dirty = evaluate_artifact_freshness({"tree_sha": "dirty:1234567", "is_dirty": True}, current_head_sha=full_sha)
    assert dirty["fresh"] is False
    assert dirty["status"] == "stale_dirty_tree"
    assert "STALE" in dirty["notice"]


def test_scaffold_read_reads_test_artifact_with_freshness_annotation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    xml_clean = tmp_path / "clean.xml"
    xml_clean.write_text(_SAMPLE_JUNIT_CLEAN, encoding="utf-8")
    art = parse_junit_xml_to_artifact(
        xml_clean,
        tree_sha="aaaaaaa111111111111111111111111111111111",
        finished_at_utc="2026-12-13T02:40:00Z",
    )
    written = write_test_run_artifact(art, repo_dir=tmp_path)
    assert written == tmp_path / "data" / "test_runs" / "latest.json"

    import companion.testing.artifact as art_mod

    monkeypatch.setattr(
        art_mod,
        "get_git_tree_sha",
        lambda repo_dir=None: ("bbbbbbb222222222222222222222222222222222", "bbbbbbb", False),
    )

    res = read_scaffold_span("data/test_runs/latest.json", repo_dir=tmp_path)
    assert res["ok"] is True
    assert res["test_artifact_freshness"]["fresh"] is False
    assert res["test_artifact_freshness"]["status"] == "stale_sha_mismatch"
    assert "STALE" in res["test_artifact_freshness"]["notice"]
