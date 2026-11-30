"""Tests for read-only scaffold tools, telemetry summaries, citation verifier, and location changelog (`sug_0522f367dc2c`)."""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
from pathlib import Path
from typing import Any

import pytest

from companion.auth import SpeakerIdentity
from companion.config import load_models_config
from companion.engine.tool_ergonomics import annotate_tool_result
from companion.engine.turn_loop import _make_block_filter, _make_default_tool_handlers
from companion.llm.client import LLMClient
from companion.logging_store import read_logs
from companion.memory.cache_telemetry import record_cache_telemetry_event
from companion.memory.changelog import load_changelog_events, sync_changelog
from companion.memory.emotion_telemetry import record_emotion_telemetry_event
from companion.memory.library import materialize_starter_library
from companion.tools.scaffold_read import (
    SCAFFOLD_TOOL_SCHEMAS,
    list_env_var_names,
    list_scaffold_files,
    lookup_scaffold_symbol,
    read_scaffold_span,
    read_telemetry_summary,
    verify_plan_citations,
)


def _seed_mini_repo(tmp_path: Path) -> Path:
    repo = tmp_path / "repo"
    (repo / "companion" / "engine").mkdir(parents=True, exist_ok=True)
    (repo / "config").mkdir(parents=True, exist_ok=True)
    (repo / "tests").mkdir(parents=True, exist_ok=True)
    (repo / "docs" / "future_implementations" / "organized").mkdir(parents=True, exist_ok=True)
    (repo / "data" / "library").mkdir(parents=True, exist_ok=True)
    (repo / "data" / "shelf").mkdir(parents=True, exist_ok=True)
    (repo / "data" / "diary").mkdir(parents=True, exist_ok=True)
    (repo / "data" / "nightmares" / "bank").mkdir(parents=True, exist_ok=True)
    (repo / "data" / "db").mkdir(parents=True, exist_ok=True)
    (repo / "data" / "backups").mkdir(parents=True, exist_ok=True)
    (repo / "data" / "browser_profile").mkdir(parents=True, exist_ok=True)
    (repo / "data" / "attachments").mkdir(parents=True, exist_ok=True)
    (repo / "data" / "mailbox").mkdir(parents=True, exist_ok=True)

    (repo / ".env").write_text(
        "DEEPSEEK_API_KEY=sk-top-secret-never-return-me\n"
        "GEMINI_API_KEY=AIzaSySecretValueNeverReturn123456\n"
        "EMPTY_OPTIONAL_VAR=\n",
        encoding="utf-8",
    )
    (repo / "config" / "models.json").write_text(
        json.dumps(
            {
                "default_chat_tier": "cheap",
                "tiers": {
                    "cheap": {"api_key_env": "DEEPSEEK_API_KEY"},
                    "premium": {"api_key_env": "GEMINI_API_KEY"},
                },
            }
        ),
        encoding="utf-8",
    )
    (repo / "data" / "diary" / "2026-11-27.json").write_text(
        '{"entries":[{"body_b64":"c2VjcmV0X2RpYXJ5"}]}',
        encoding="utf-8",
    )
    (repo / "data" / "nightmares" / "bank" / "nm.json").write_text("{}", encoding="utf-8")
    (repo / "data" / "db" / "turns.sqlite").write_bytes(b"SQLite format 3\x00")
    (repo / "data" / "backups" / "snap.pvbk").write_bytes(b"PVBK0001")
    (repo / "data" / "browser_profile" / "Cookies").write_bytes(b"cookie")
    (repo / "data" / "attachments" / "img.png").write_bytes(b"png")
    (repo / "data" / "mailbox" / "letter.json").write_text("{}", encoding="utf-8")
    (repo / "data" / "shelf" / "charter.md").write_text("# Charter\nClause I.\n", encoding="utf-8")
    (repo / "data" / "library" / "project.json").write_text('{"id":"project"}\n', encoding="utf-8")

    (repo / "companion" / "engine" / "sample.py").write_text(
        "TOP_CONST = 42\n"
        "\n"
        "class EngineBox:\n"
        "    def helper(self, x: int) -> int:\n"
        "        # inner line\n"
        "        return x + 1\n"
        "\n"
        "def run_sample(flag: bool = True) -> str:\n"
        "    if flag:\n"
        "        return 'ok'\n"
        "    return 'no'\n",
        encoding="utf-8",
    )
    return repo


def test_scaffold_read_resolves_symlinks_before_allowlist_and_blocks_diary_env(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    repo = _seed_mini_repo(tmp_path)
    logs_dir = tmp_path / "logs"

    # 1. All denied roots/files are hard-refused.
    for blocked in (
        ".env",
        ".env.local",
        "data/diary/2026-11-27.json",
        "data/nightmares/bank/nm.json",
        "data/db/turns.sqlite",
        "data/backups/snap.pvbk",
        "data/browser_profile/Cookies",
        "data/attachments/img.png",
        "data/mailbox/letter.json",
        "../outside.txt",
    ):
        res = read_scaffold_span(blocked, repo_dir=repo, logs_dir=logs_dir, turn_id="t-sec")
        assert res["ok"] is False
        assert res["status"] == "refused"
        annotated = annotate_tool_result("read_scaffold_span", {"path": blocked}, res)
        assert annotated["outcome_state"] == "FAILED / UNEXPECTED"
        assert annotated["error_kind"] == "semantic_refusal"

    # 2. Directory symlink / Windows junction inside companion/ pointing at data/diary/ MUST be blocked!
    link_dir = repo / "companion" / "sneaky_diary_link"
    diary_target = repo / "data" / "diary"
    created_os_link = False
    try:
        os.symlink(str(diary_target), str(link_dir), target_is_directory=True)
        created_os_link = True
    except OSError:
        if os.name == "nt":
            proc = subprocess.run(
                ["cmd", "/c", "mklink", "/J", str(link_dir), str(diary_target)],
                capture_output=True,
                text=True,
                check=False,
            )
            created_os_link = proc.returncode == 0

    if created_os_link:
        res_link = read_scaffold_span(
            "companion/sneaky_diary_link/2026-11-27.json",
            repo_dir=repo,
            logs_dir=logs_dir,
            turn_id="t-sec",
        )
        assert res_link["ok"] is False
        assert "denied" in res_link["error"].lower()

    # 3. Also test symlink resolving outside repo root (via real symlink or mocked resolve).
    outside_secret = tmp_path / "outside_host_secret.txt"
    outside_secret.write_text("HOST_SECRET_OUTSIDE_REPO", encoding="utf-8")
    escape_file = repo / "companion" / "escape_link.py"
    try:
        os.symlink(str(outside_secret), str(escape_file))
        res_escape = read_scaffold_span(
            "companion/escape_link.py",
            repo_dir=repo,
            logs_dir=logs_dir,
            turn_id="t-sec",
        )
        assert res_escape["ok"] is False
        assert "escapes" in res_escape["error"].lower()
    except OSError:
        escape_file.write_text("placeholder", encoding="utf-8")
        real_resolve = Path.resolve

        def _fake_resolve(self: Path, strict: bool = False) -> Path:
            if self.name == "escape_link.py":
                return outside_secret.resolve(strict=True)
            return real_resolve(self, strict=strict)

        monkeypatch.setattr(Path, "resolve", _fake_resolve)
        res_escape = read_scaffold_span(
            "companion/escape_link.py",
            repo_dir=repo,
            logs_dir=logs_dir,
            turn_id="t-sec",
        )
        assert res_escape["ok"] is False
        assert "escapes" in res_escape["error"].lower()
        monkeypatch.undo()

    # 4. list_env_var_names exposes ONLY names + booleans, NEVER values.
    env_res = list_env_var_names(repo_dir=repo, logs_dir=logs_dir, turn_id="t-sec")
    assert env_res["ok"] is True
    assert env_res["values_exposed"] is False
    names = {v["name"]: v for v in env_res["variables"]}
    assert "DEEPSEEK_API_KEY" in names and names["DEEPSEEK_API_KEY"]["is_set_non_empty"] is True
    assert "EMPTY_OPTIONAL_VAR" in names and names["EMPTY_OPTIONAL_VAR"]["is_set_non_empty"] is False
    env_dump = json.dumps(env_res)
    assert "sk-top-secret-never-return-me" not in env_dump
    assert "AIzaSySecretValueNeverReturn123456" not in env_dump

    # 5. Audit log recorded both refusals and allowed calls in companion.jsonl.
    audit = read_logs(source="companion", category="scaffold_read", logs_dir=logs_dir)
    assert audit["companion_count"] >= 5
    assert any(ev["detail"]["status"] == "refused" for ev in audit["companion_events"])


def test_scaffold_span_returns_ast_symbol_total_lines_and_loud_truncation(
    tmp_path: Path,
) -> None:
    repo = _seed_mini_repo(tmp_path)
    logs_dir = tmp_path / "logs"

    # 1. AST enclosing symbol + total_lines
    span = read_scaffold_span(
        "companion/engine/sample.py",
        start_line=4,
        end_line=6,
        repo_dir=repo,
        logs_dir=logs_dir,
    )
    assert span["ok"] is True
    assert span["total_lines"] == 11
    assert span["truncated"] is False
    assert span["cap_reason"] == ""
    assert span["enclosing_symbol"]["qualname"] == "EngineBox.helper"
    assert span["enclosing_symbol"]["kind"] == "function"
    assert "4:     def helper" in span["content"]

    # 2. Loud truncation on max_lines_cap
    big_file = repo / "companion" / "engine" / "big.py"
    big_file.write_text(
        "\n".join(f"LINE_{i} = {i}" for i in range(1, 301)) + "\n",
        encoding="utf-8",
    )
    capped_lines = read_scaffold_span(
        "companion/engine/big.py",
        start_line=1,
        end_line=260,
        repo_dir=repo,
        logs_dir=logs_dir,
    )
    assert capped_lines["ok"] is True
    assert capped_lines["truncated"] is True
    assert capped_lines["requested_lines"] == 260
    assert capped_lines["returned_lines"] == 200
    assert capped_lines["total_lines"] == 300
    assert capped_lines["cap_reason"] == "max_lines_cap"
    ann_lines = annotate_tool_result("read_scaffold_span", {"path": "companion/engine/big.py"}, capped_lines)
    assert "TRUNCATED [max_lines_cap]" in ann_lines["result_line"]

    # 3. Loud truncation on max_chars_cap
    wide_file = repo / "companion" / "engine" / "wide.py"
    wide_file.write_text(
        "\n".join(f"S_{i} = '{'x' * 500}'" for i in range(1, 80)) + "\n",
        encoding="utf-8",
    )
    capped_chars = read_scaffold_span(
        "companion/engine/wide.py",
        start_line=1,
        end_line=79,
        max_chars=2_000,
        repo_dir=repo,
        logs_dir=logs_dir,
    )
    assert capped_chars["ok"] is True
    assert capped_chars["truncated"] is True
    assert capped_chars["cap_reason"] == "max_chars_cap"
    assert capped_chars["returned_lines"] < capped_chars["requested_lines"]

    # 4. AST-only symbol lookup
    sym = lookup_scaffold_symbol("EngineBox.helper", repo_dir=repo, logs_dir=logs_dir)
    assert sym["ok"] is True
    assert sym["returned"] == 1
    assert sym["matches"][0]["path"] == "companion/engine/sample.py"
    assert sym["matches"][0]["start_line"] == 4


def test_read_telemetry_summary_returns_aggregates_without_raw_prose(
    tmp_path: Path,
) -> None:
    stats_dir = tmp_path / "stats"
    logs_dir = tmp_path / "logs"
    t0 = dt.datetime(2026, 11, 27, 2, 0, 0, tzinfo=dt.timezone.utc)

    record_cache_telemetry_event(
        turn_id="t1",
        session_id="s1",
        session_turn_index=5,
        round_index=0,
        chip_id="cheap",
        model="deepseek-chat",
        provider="openai_compatible",
        endpoint="https://api.deepseek.com",
        prompt_tokens=10_000,
        completion_tokens=200,
        cache_read_tokens=8_500,
        cache_reporting_status="reported_hit",
        layout_version="v2_ontological",
        stats_dir=stats_dir,
        now_utc=t0,
    )
    record_cache_telemetry_event(
        turn_id="t2",
        session_id="s1",
        session_turn_index=20,
        round_index=0,
        chip_id="cheap",
        model="deepseek-chat",
        provider="openai_compatible",
        endpoint="https://api.deepseek.com",
        prompt_tokens=40_000,
        completion_tokens=300,
        cache_read_tokens=8_000,
        cache_reporting_status="reported_hit",
        layout_version="v2_ontological",
        stats_dir=stats_dir,
        now_utc=t0 + dt.timedelta(hours=12),
    )

    cache_out = read_telemetry_summary("cache", recent_limit=5, stats_dir=stats_dir, logs_dir=logs_dir)
    assert cache_out["ok"] is True
    assert cache_out["summary"]["total_calls"] == 2
    assert cache_out["v2_slices"]["growing_r0_ti_lt_14"]["effective_cache_hit_ratio"] == 0.85
    assert cache_out["v2_slices"]["steady_state_sliding_r0_ti_ge_14"]["effective_cache_hit_ratio"] == 0.2
    assert cache_out["v2_slices"]["long_session_tail_r0_pt_ge_30k"]["effective_cache_hit_ratio"] == 0.2
    assert cache_out["peak_share_ratio"] == 0.5
    assert cache_out["recent_returned"] == 2

    record_emotion_telemetry_event(
        turn_id="t3",
        session_id="s1",
        chip_id="cheap",
        model="deepseek-chat",
        turn_mode="chat",
        tool_rounds=1,
        completion_tokens=150,
        outcome="both_present",
        settled_emotion="wistful",
        emotion_source="inline",
        end_emotion="wistful",
        start_emotion="intrigued",
        start_raw="SENTINEL_RAW_PROSE_MUST_NOT_LEAK",
        revised=True,
        stats_dir=stats_dir,
        now_utc=t0,
    )
    emo_out = read_telemetry_summary("emotion", recent_limit=5, stats_dir=stats_dir, logs_dir=logs_dir)
    assert emo_out["ok"] is True
    assert emo_out["summary"]["total_turns"] == 1
    assert emo_out["summary"]["by_outcome"]["both_present"] == 1
    assert emo_out["summary"]["revision_rate_among_both_present"] == 1.0
    assert "SENTINEL_RAW_PROSE_MUST_NOT_LEAK" not in json.dumps(emo_out)

    bad = read_telemetry_summary("diary", stats_dir=stats_dir, logs_dir=logs_dir)
    assert bad["ok"] is False
    assert bad["status"] == "refused"


def test_verify_plan_citations_detects_drifted_and_missing_spans(tmp_path: Path) -> None:
    repo = _seed_mini_repo(tmp_path)
    logs_dir = tmp_path / "logs"

    ver = verify_plan_citations(
        [
            {
                "path": "companion/engine/sample.py",
                "start_line": 8,
                "end_line": 11,
                "expected_symbol": "run_sample",
                "expected_snippet": "return 'ok'",
            },
            {
                "path": "companion/engine/sample.py",
                "start_line": 1,
                "end_line": 3,
                "expected_symbol": "run_sample",
            },
            {
                "path": "companion/engine/sample.py",
                "start_line": 8,
                "end_line": 11,
                "expected_snippet": "NONEXISTENT_SNIPPET",
            },
            {
                "path": "companion/engine/sample.py",
                "start_line": 50,
                "end_line": 60,
            },
            {
                "path": "companion/engine/does_not_exist.py",
                "start_line": 1,
            },
            {
                "path": "data/diary/2026-11-27.json",
                "start_line": 1,
            },
        ],
        repo_dir=repo,
        logs_dir=logs_dir,
    )
    assert ver["ok"] is True
    assert ver["all_valid"] is False
    assert ver["ok_count"] == 1
    assert ver["drifted_count"] == 2
    assert ver["missing_count"] == 2
    assert ver["denied_count"] == 1
    statuses = [r["status"] for r in ver["results"]]
    assert statuses == [
        "ok",
        "drifted_symbol",
        "drifted_snippet",
        "out_of_range",
        "missing_file",
        "denied",
    ]
    assert ver["results"][1]["relocated_matches"][0]["start_line"] == 8


def test_changelog_emits_location_hunk_diffs_and_redacts_nightmares_mailbox(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "git_repo"
    (repo / "companion").mkdir(parents=True)
    (repo / "data" / "nightmares" / "bank").mkdir(parents=True)
    (repo / "data" / "mailbox").mkdir(parents=True)
    (repo / "companion" / "mod.py").write_text("a = 1\nb = 2\nc = 3\n", encoding="utf-8")

    subprocess.run(["git", "init"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.email", "t@example.com"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "config", "user.name", "T"], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "feat: base"], cwd=str(repo), check=True, capture_output=True)

    cl_path = tmp_path / "changelog.json"
    sync_changelog(changelog_path=cl_path, repo_dir=repo, config_dir=tmp_path / "no_cfg")

    (repo / "companion" / "mod.py").write_text("a = 1\nb = 20\nc = 3\nd = 4\n", encoding="utf-8")
    (repo / "data" / "nightmares" / "bank" / "s.json").write_text("{}", encoding="utf-8")
    (repo / "data" / "mailbox" / "m.json").write_text("{}", encoding="utf-8")
    subprocess.run(["git", "add", "."], cwd=str(repo), check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "fix(mod): update b and add d"], cwd=str(repo), check=True, capture_output=True)

    res = sync_changelog(changelog_path=cl_path, repo_dir=repo, config_dir=tmp_path / "no_cfg")
    assert res["added_count"] == 1
    ev = load_changelog_events(changelog_path=cl_path)[-1]
    assert any(d.startswith("companion/mod.py:L") and "(+" in d for d in ev.details)
    assert all("nightmares" not in d and "mailbox" not in d for d in ev.details)


def test_turn_loop_mounts_scaffold_tools_for_primary_only(tmp_path: Path) -> None:
    lib_copy = materialize_starter_library(tmp_path / "library")
    guest = SpeakerIdentity(username="lucas", display_name="Lucas", is_primary=False)
    primary = SpeakerIdentity(username="host", display_name="Host", is_primary=True)

    common: dict[str, Any] = dict(
        library_dir=lib_copy,
        drafts_dir=tmp_path / "drafts",
        turns_db_path=tmp_path / "turns.sqlite",
        locks_db_path=tmp_path / "locks.sqlite",
        archive_dir=tmp_path / "archive",
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
        shelf_proposals_dir=tmp_path / "shelf_proposals",
        shelf_dir=None,
        diary_dir=tmp_path / "diary",
        objections_dir=tmp_path / "objections",
        suggestions_dir=tmp_path / "suggestions",
        logs_dir=tmp_path / "logs",
        changelog_path=tmp_path / "changelog.json",
        companion_cfg_path=None,
        web_search_cfg_path=None,
        web_search_http_client=None,
        client=LLMClient(),
        models_cfg=load_models_config(),
        now_fn=lambda: dt.datetime(2026, 11, 28, 3, 0, 0, tzinfo=dt.timezone.utc),
    )

    scaffold_names = {s["name"] for s in SCAFFOLD_TOOL_SCHEMAS}
    assert len(scaffold_names) == 6

    g_schemas, g_handlers = _make_default_tool_handlers(
        speaker=guest, block_filter=_make_block_filter(guest), **common
    )
    assert scaffold_names.isdisjoint({s["name"] for s in g_schemas})
    assert scaffold_names.isdisjoint(set(g_handlers.keys()))

    p_schemas, p_handlers = _make_default_tool_handlers(
        speaker=primary, block_filter=_make_block_filter(primary), **common
    )
    assert scaffold_names.issubset({s["name"] for s in p_schemas})
    assert scaffold_names.issubset(set(p_handlers.keys()))
