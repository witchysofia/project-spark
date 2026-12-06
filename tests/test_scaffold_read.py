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


def test_read_telemetry_summary_associative_and_utilization_streams_zero_prose(tmp_path: Path) -> None:
    """Regression for sug_a778e740009d: counter-only associative & utilization streams with zero leaked previews."""
    stats_dir = tmp_path / "stats"
    logs_dir = tmp_path / "logs"
    stats_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    secret_preview = "PRIVATE_RECALLED_SNIPPET_PROSE_778899"
    shadow_rec = {
        "timestamp_utc": "2026-12-03T01:00:00Z",
        "turn_id": "t_assoc_1",
        "session_id": "s_assoc_1",
        "speaker_username": "sofia",
        "speaker_is_primary": True,
        "mode": "shadow",
        "query_latency_ms": 420.5,
        "clip_stats": {
            "stm_candidates": 40,
            "stm_injected": 2,
            "stm_clipped": 38,
            "ltm_candidates": 8,
            "ltm_injected": 2,
            "ltm_clipped": 6,
            "mistake_candidates": 1,
            "mistake_injected": 1,
            "mistake_clipped": 0,
            "total_clipped": 44,
        },
        "class_tokens": {"mistake": 40, "ltm": 180, "stm": 110, "total": 330},
        "token_trimmed_count": 1,
        "dropped_count": 0,
        "gating_summary": {
            "adaptive_enabled": True,
            "warm_blocks": {"project": {"state": "warm", "turns_ago": 0, "matched_cues": ["sqlite"]}},
            "distress_boost_active": False,
        },
        "flat_arm_comparison": {
            "flat_stm_candidates": 510,
            "flat_ltm_candidates": 14,
            "flat_stm_ids": ["stm_1", "stm_2"],
            "flat_ltm_ids": ["ltm_1", "ltm_cold"],
            "suppressed_count": 1,
            "suppressed_by_gate": [
                {
                    "id": "ltm_cold",
                    "kind": "ltm",
                    "block_id": "interests",
                    "turn_id": "",
                    "cosine": 0.71,
                    "gate_tier": "cold",
                    "required_cosine": 0.78,
                    "preview": secret_preview,
                }
            ],
        },
        "stm_recalled": [
            {"id": "stm_1", "kind": "turn_pair", "block_id": "", "cosine": 0.81, "bio_score": 0.75, "gate_tier": "warm_stm", "preview": secret_preview},
            {"id": "stm_2", "kind": "turn_pair", "block_id": "", "cosine": 0.79, "bio_score": 0.72, "gate_tier": "warm_stm", "preview": secret_preview},
        ],
        "ltm_recalled": [
            {"id": "ltm_1", "kind": "library_pointer", "block_id": "project", "cosine": 0.74, "bio_score": 0.71, "gate_tier": "warm", "preview": secret_preview},
            {"id": "ltm_2", "kind": "library_pointer", "block_id": "threads", "cosine": 0.72, "bio_score": 0.69, "gate_tier": "escape_hatch", "preview": secret_preview},
        ],
        "mistakes_recalled": [
            {"id": "ltm_m1", "kind": "mistake_pointer", "block_id": "mistakes", "cosine": 0.68, "bio_score": 0.70, "gate_tier": "mistake_always", "preview": secret_preview},
        ],
        "error": "",
    }
    (logs_dir / "associative_shadow.jsonl").write_text(json.dumps(shadow_rec) + "\n", encoding="utf-8")

    util_rec = {
        "timestamp_utc": "2026-12-03T01:00:05Z",
        "turn_id": "t_assoc_1",
        "session_id": "s_assoc_1",
        "speaker_trust_tier": "primary_human",
        "recall_mode": "shadow",
        "token_trimmed_count": 1,
        "dropped_count": 0,
        "expanded_count": 2,
        "expanded_items": [
            {"kind": "ltm", "tool": "load_block", "id": "ltm_1", "block_id": "project", "claim_id": "proj-1"},
            {"kind": "stm", "tool": "read_session_turns", "id": "stm_1", "session_id": "s_old", "turn_id": "t_old"},
        ],
        "channels": {
            "carryover": {"count": 1, "est_tokens": 200},
            "cue_autoload": {"count": 1, "est_tokens": 150},
            "associative_stm": {"count": 2, "est_tokens": 0, "shadow_est_tokens": 110, "clipped": 38},
            "associative_ltm": {"count": 2, "est_tokens": 0, "shadow_est_tokens": 180, "clipped": 6},
            "mistake_watch": {"count": 1, "est_tokens": 0, "shadow_est_tokens": 40, "clipped": 0},
        },
    }
    (stats_dir / "workspace_utilization.jsonl").write_text(json.dumps(util_rec) + "\n", encoding="utf-8")

    assoc_out = read_telemetry_summary("associative", recent_limit=5, stats_dir=stats_dir, logs_dir=logs_dir)
    assert assoc_out["ok"] is True
    assert assoc_out["stream"] == "associative"
    assert assoc_out["summary"]["total_turns"] == 1
    assert assoc_out["summary"]["adaptive_gating_turns"] == 1
    assert assoc_out["summary"]["flat_arm_selected"]["suppressed_total"] == 1
    assert assoc_out["summary"]["clipped"]["stm_clipped_total"] == 38
    assert assoc_out["summary"]["gate_tier_distribution"]["warm_stm"] == 2
    assert assoc_out["summary"]["gate_tier_distribution"]["escape_hatch"] == 1
    assert assoc_out["summary"]["budget_counters"]["token_trimmed_total"] == 1
    assert assoc_out["summary"]["expansion_counters"]["expanded_total"] == 2
    assert assoc_out["summary"]["expansion_counters"]["expanded_rate"] == 1.0
    assert assoc_out["summary"]["expansion_counters"]["expanded_by_tool"] == {
        "load_block": 1,
        "read_session_turns": 1,
    }
    assert assoc_out["recent"][0]["warm_blocks"]["project"]["matched_cues"] == ["sqlite"]
    assert secret_preview not in json.dumps(assoc_out)

    util_out = read_telemetry_summary("utilization", recent_limit=5, stats_dir=stats_dir, logs_dir=logs_dir)
    assert util_out["ok"] is True
    assert util_out["stream"] == "utilization"
    assert util_out["summary"]["total_turns"] == 1
    assert util_out["summary"]["avg_shadow_est_tokens"]["total_associative"] == 330.0
    assert util_out["summary"]["expanded_total"] == 2
    assert util_out["summary"]["expanded_rate"] == 1.0
    assert util_out["summary"]["expanded_by_tool"] == {"load_block": 1, "read_session_turns": 1}
    assert util_out["recent"][0]["expanded_items"][1]["turn_id"] == "t_old"
    assert secret_preview not in json.dumps(util_out)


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
    assert len(scaffold_names) == 7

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


def test_search_scaffold_files_literal_chunks_caps_and_security(tmp_path: Path) -> None:
    """`sug_8a285ce9e8e2`: literal search returns 200-line chunks, skips binaries/>1MB, enforces caps & denylist."""
    from companion.security import TurnTaintState
    from companion.tools.scaffold_read import MAX_SPAN_LINES, search_scaffold_files

    repo = _seed_mini_repo(tmp_path)
    logs_dir = tmp_path / "logs"

    # Multi-chunk file (>200 lines) + long line + binary & >1MB skipped files
    long_lines = [f"line_{i} = 'ok'" for i in range(1, 265)]
    long_lines[4] = "TARGET_MARKER_ALPHA = 1"  # L5 (chunk 1: L1-L200)
    long_lines[189] = "x = '" + ("p" * 240) + "TARGET_MARKER_ALPHA_TAIL'"  # L190 (>200 chars, match near end)
    long_lines[224] = "second_chunk = TARGET_MARKER_ALPHA"  # L225 (chunk 2: L201-L264)
    (repo / "companion" / "engine" / "chunked.py").write_text(
        "\n".join(long_lines) + "\n", encoding="utf-8"
    )
    (repo / "companion" / "engine" / "binary.dat").write_bytes(
        b"\x89PNG\x00TARGET_MARKER_ALPHA\x00\xff\xfe"
    )
    (repo / "companion" / "engine" / "huge.txt").write_text(
        ("TARGET_MARKER_ALPHA\n" * 60_000), encoding="utf-8"  # > 1 MB
    )
    # Denied .env also contains marker, MUST NEVER be searched or returned
    (repo / ".env").write_text("SECRET_TARGET_MARKER_ALPHA=shh\n", encoding="utf-8")

    res = search_scaffold_files(
        "target_marker_alpha",
        prefix="companion",
        repo_dir=repo,
        logs_dir=logs_dir,
        turn_id="t-search-1",
    )
    assert res["ok"] is True
    assert res["chunk_size_lines"] == MAX_SPAN_LINES == 200
    assert res["files_matched"] == 1
    assert res["files_skipped"] == 2
    assert res["total_matches"] == 3
    assert res["returned_matches"] == 3
    assert res["hidden_matches"] == 0
    assert res["truncated"] is False
    assert res["per_file_counts"] == {"companion/engine/chunked.py": 3}

    # Long line preview preserves the matched tail within <=200 chars
    hit_long = [m for m in res["matches"] if m["line_number"] == 190][0]
    assert len(hit_long["line"]) <= 200
    assert "TARGET_MARKER_ALPHA_TAIL" in hit_long["line"]

    # Matching chunks plug straight into read_scaffold_span cleanly
    assert len(res["matching_chunks"]) == 2
    c1, c2 = res["matching_chunks"]
    assert (c1["start_line"], c1["end_line"], c1["match_count"]) == (1, 200, 2)
    assert (c2["start_line"], c2["end_line"], c2["match_count"]) == (201, 264, 1)
    span2 = read_scaffold_span(
        c2["path"],
        start_line=c2["start_line"],
        end_line=c2["end_line"],
        repo_dir=repo,
        logs_dir=logs_dir,
    )
    assert span2["ok"] is True
    assert span2["truncated"] is False
    assert "TARGET_MARKER_ALPHA" in span2["content"]

    # Loud truncation on max_matches=1
    capped = search_scaffold_files(
        "TARGET_MARKER_ALPHA",
        case_sensitive=True,
        max_matches=1,
        repo_dir=repo,
        logs_dir=logs_dir,
    )
    assert capped["total_matches"] == 3
    assert capped["returned_matches"] == 1
    assert capped["hidden_matches"] == 2
    assert capped["truncated"] is True
    assert capped["per_file_counts"] == {"companion/engine/chunked.py": 3}

    ann_hit = annotate_tool_result("search_scaffold_files", {"query": "TARGET_MARKER_ALPHA"}, capped)
    assert ann_hit["outcome_state"] == "SUCCEEDED (READ-ONLY)"
    assert "2 hidden" in ann_hit["result_line"]

    miss = search_scaffold_files("DOES_NOT_EXIST_XYZ", repo_dir=repo, logs_dir=logs_dir)
    ann_miss = annotate_tool_result("search_scaffold_files", {"query": "DOES_NOT_EXIST_XYZ"}, miss)
    assert ann_miss["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"
    assert "0 matches" in ann_miss["result_line"]

    # Denied roots refused cleanly + tainted turn still permits read-only scaffold search
    for denied in (".env", "data/diary", "data/mailbox", "../outside"):
        d_res = search_scaffold_files("anything", prefix=denied, repo_dir=repo, logs_dir=logs_dir)
        assert d_res["ok"] is False
        assert d_res["status"] == "refused"

    taint = TurnTaintState()
    taint.mark_tainted("https://untrusted.example")
    action, _ = taint.check_tool_write("search_scaffold_files")
    assert action == "allow"

    # Audit log recorded calls under scaffold_read without leaking matched line bodies
    sec_logs = read_logs(source="companion", category="scaffold_read", logs_dir=logs_dir)
    events = sec_logs.get("companion_events") or []
    assert any(e.get("detail", {}).get("tool") == "search_scaffold_files" for e in events)
    assert "pppppppppp" not in json.dumps(events)
