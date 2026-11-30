"""Isolated tests for Phase 03d: dreamcycle dry-run & budget, pulse structured backoff & locks, changelog security.json."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.dreamcycle import run_dreamcycle
from companion.engine.pulse import (
    PULSE_BUSY_LOCK_PREFIXES,
    PULSE_MODULE_REGISTRY,
    _classify_pulse_error_backoff,
    register_pulse_module,
    run_pulse_tick,
)
from companion.guards.db import (
    arm_once,
    finish,
    get_active_suppression,
    open_locks_db,
)
from companion.guards.workload_budgets import check_workload_budget
from companion.llm.client import CompletionResult, LLMClient, LLMError
from companion.llm.errors import (
    ERROR_QUOTA_EXCEEDED,
    ERROR_RATE_LIMITED,
    ERROR_SERVER_ERROR,
    ERROR_TIMEOUT,
)
from companion.memory.autonomy import apply_autonomous_library_change
from companion.memory.changelog import _NON_SECRET_CONFIG_FILES, _sanitize_config_snapshot
from companion.memory.library import materialize_starter_library
from companion.memory.promotion import list_drafts
from companion.memory.shelf import materialize_starter_shelf


class _ScriptedCompletionClient(LLMClient):
    """Deterministic completion stub for dreamcycle & pulse tests."""

    def __init__(self, responses: list[str | Exception]) -> None:
        super().__init__()
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        **kwargs: Any,
    ) -> CompletionResult:
        self.calls.append(
            {
                "tier": tier.chip_id,
                "tools": [t["name"] for t in (tools or [])],
                "messages": list(messages),
            }
        )
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        return CompletionResult(
            content=nxt,
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=180,
            completion_tokens=70,
            finish_reason="stop",
        )


def _test_models_cfg() -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="test-cheap",
        endpoint="https://example.invalid/v1",
        api_key_env="TEST_API_KEY",
        max_tokens=1024,
        temperature=0.2,
    )
    return ModelsConfig(
        default_chat_tier="cheap",
        background_jobs={
            "self_reflection": "cheap",
            "diary_writer": "cheap",
            "idle_thoughts": "cheap",
        },
        tiers={"cheap": cheap},
    )


def _init_workspace(tmp_path: Path) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    materialize_starter_shelf(data_dir / "shelf")
    materialize_starter_library(data_dir / "library")
    for sub in (
        "db",
        "drafts",
        "archive",
        "backups",
        "changes",
        "diary",
        "objections",
        "suggestions",
        "stats",
        "logs",
        "switches",
    ):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    return {
        "data_dir": data_dir,
        "turns_db": data_dir / "db" / "turns.sqlite",
        "locks_db": data_dir / "db" / "locks.sqlite",
        "shelf_dir": data_dir / "shelf",
        "library_dir": data_dir / "library",
        "drafts_dir": data_dir / "drafts",
        "archive_dir": data_dir / "archive",
        "backups_dir": data_dir / "backups",
        "changes_dir": data_dir / "changes",
        "diary_dir": data_dir / "diary",
        "objections_dir": data_dir / "objections",
        "suggestions_dir": data_dir / "suggestions",
        "stats_dir": data_dir / "stats",
        "logs_dir": data_dir / "logs",
        "switches_dir": data_dir / "switches",
        "carryover_path": data_dir / "carryover.json",
    }


def test_dreamcycle_precommit_dryrun_closes_correct_claim_and_shelf_dir_seams_and_tune_off(
    tmp_path: Path,
) -> None:
    """Dreamcycle validates sinks pre-commit (closing correction_text & shelf_dir seams) and obeys tune.OFF."""
    ws = _init_workspace(tmp_path)
    models_cfg = _test_models_cfg()
    now = dt.datetime(2026, 11, 28, 18, 0, 0, tzinfo=dt.timezone.utc)

    # Seed one claim in `interests.json` so dreamcycle has material.
    apply_autonomous_library_change(
        block_id="interests",
        operation="upsert_claim",
        payload={
            "claim": {
                "id": "interest_optics",
                "text": "Curious about thin-film interference.",
                "evidence": "MEASURED",
                "date": "2026-11-20",
            }
        },
        rationale="seed interest for dreamcycle test",
        library_dir=ws["library_dir"],
        archive_dir=ws["archive_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        now_utc=now - dt.timedelta(days=1),
    )

    # 1. `tune.OFF` kill-switch blocks dreamcycle BEFORE any LLM call.
    (ws["switches_dir"] / "tune.OFF").write_text("paused\n", encoding="utf-8")
    empty_client = _ScriptedCompletionClient([])
    res_off = run_dreamcycle(
        trigger="pulse",
        force=True,
        client=empty_client,
        models_cfg=models_cfg,
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        shelf_dir=ws["shelf_dir"],
        library_dir=ws["library_dir"],
        drafts_dir=ws["drafts_dir"],
        archive_dir=ws["archive_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        diary_dir=ws["diary_dir"],
        carryover_path=ws["carryover_path"],
        objections_dir=ws["objections_dir"],
        suggestions_dir=ws["suggestions_dir"],
        stats_dir=ws["stats_dir"],
        logs_dir=ws["logs_dir"],
        switches_dir=ws["switches_dir"],
        now_fn=lambda: now,
    )
    assert res_off.ran is False
    assert res_off.reason == "switched_off"
    assert len(empty_client.calls) == 0
    (ws["switches_dir"] / "tune.OFF").unlink()

    # 2. First response sends `correct_claim` missing `correction_text` -> caught by unified dry-run
    #    BEFORE writing backups; retry sends valid `cue_index.md` draft against isolated `shelf_dir`!
    backups_before = list(ws["backups_dir"].glob("*"))
    client = _ScriptedCompletionClient(
        [
            json.dumps(
                {
                    "decision": "consolidate",
                    "operations": [
                        {
                            "target": "interests",
                            "operation": "correct_claim",
                            "origin": "hygiene",
                            "payload": {"claim_id": "interest_optics"},
                            "rationale": "missing correction_text should be caught pre-commit",
                        }
                    ],
                }
            ),
            json.dumps(
                {
                    "decision": "consolidate",
                    "operations": [
                        {
                            "target": "data/shelf/cue_index.md",
                            "operation": "upsert_cue_entry",
                            "origin": "hygiene",
                            "payload": {
                                "block_id": "interests",
                                "cues": ["thin-film interference"],
                            },
                            "rationale": "link optics cue cleanly via isolated shelf_dir",
                        }
                    ],
                }
            ),
        ]
    )
    res = run_dreamcycle(
        trigger="pulse",
        force=True,
        client=client,
        models_cfg=models_cfg,
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        shelf_dir=ws["shelf_dir"],
        library_dir=ws["library_dir"],
        drafts_dir=ws["drafts_dir"],
        archive_dir=ws["archive_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        diary_dir=ws["diary_dir"],
        carryover_path=ws["carryover_path"],
        objections_dir=ws["objections_dir"],
        suggestions_dir=ws["suggestions_dir"],
        stats_dir=ws["stats_dir"],
        logs_dir=ws["logs_dir"],
        switches_dir=ws["switches_dir"],
        now_fn=lambda: now,
    )
    assert res.ran is True
    assert res.reason == "consolidated"
    # Zero extra backups created by the rejected `correct_claim` attempt!
    assert len(list(ws["backups_dir"].glob("*"))) == len(backups_before)
    # Retry succeeded and staged `cue_index.md` draft cleanly inside isolated drafts_dir.
    drafts = list_drafts(drafts_dir=ws["drafts_dir"], status="pending")
    assert len(drafts) == 1
    assert drafts[0]["target_path"] == "data/shelf/cue_index.md"
    # Exact allowlist mounted on dreamcycle tool call.
    assert set(client.calls[0]["tools"]) == {"read_diary", "load_block", "search_archive"}
    # Both initial completion and retry debited against WorkloadBudget("tune").
    budget_after = check_workload_budget(
        "tune",
        stats_dir=ws["stats_dir"],
        switches_dir=ws["switches_dir"],
        now_utc=now,
    )
    assert budget_after.daily_input_used == 360
    assert budget_after.daily_output_used == 140
    assert budget_after.retry_calls_today == 1


def test_pulse_structured_llm_error_backoff_preflight_switches_and_complete_busy_locks(
    tmp_path: Path,
) -> None:
    """Pulse consumes LLMError.category, enforces pre-flight .OFF switches, and honors complete busy lock prefixes."""
    ws = _init_workspace(tmp_path)
    models_cfg = _test_models_cfg()
    now = dt.datetime(2026, 11, 28, 19, 0, 0, tzinfo=dt.timezone.utc)

    # 1. Verify complete busy lock prefixes include all background engines.
    for pfx in ("dreamcycle:", "tune:", "idle_thoughts:", "reach_out:", "nightmares:"):
        assert pfx in PULSE_BUSY_LOCK_PREFIXES

    # 2. Direct classifier checks for all 4 structured LLMError categories.
    assert _classify_pulse_error_backoff(
        "upstream failure",
        exc=LLMError("slow down", category=ERROR_RATE_LIMITED, status_code=429),
    ) == (300.0, "http_429_rate_limit")
    assert _classify_pulse_error_backoff(
        "credit cap hit",
        exc=LLMError("quota reached", category=ERROR_QUOTA_EXCEEDED, status_code=429),
    ) == (300.0, "quota_exceeded")
    assert _classify_pulse_error_backoff(
        "backend 503",
        exc=LLMError("bad gateway", category=ERROR_SERVER_ERROR, status_code=503),
    ) == (120.0, "upstream_transient_error")
    assert _classify_pulse_error_backoff(
        "socket closed",
        exc=LLMError("request deadline", category=ERROR_TIMEOUT),
    ) == (120.0, "upstream_transient_error")

    # 3. Pulse pre-flight `.OFF` gate stops module BEFORE handler execution.
    pulse_cfg_path = tmp_path / "pulse.json"
    pulse_cfg_path.write_text(
        json.dumps(
            {
                "enabled": True,
                "poll_interval_seconds": 60,
                "modules": {
                    "diary": {
                        "enabled": True,
                        "min_interval": "10m",
                        "max_interval": "20m",
                        "chip": "cheap",
                    },
                    "_test_structured_err": {
                        "enabled": True,
                        "min_interval": "10m",
                        "max_interval": "20m",
                        "chip": "cheap",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    (ws["switches_dir"] / "diary.OFF").write_text("paused\n", encoding="utf-8")
    res_diary_off = run_pulse_tick(
        force_module="diary",
        pulse_cfg_path=pulse_cfg_path,
        models_cfg=models_cfg,
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        shelf_dir=ws["shelf_dir"],
        library_dir=ws["library_dir"],
        diary_dir=ws["diary_dir"],
        stats_dir=ws["stats_dir"],
        logs_dir=ws["logs_dir"],
        switches_dir=ws["switches_dir"],
        now_fn=lambda: now,
    )
    assert len(res_diary_off) == 1
    assert res_diary_off[0].status == "switched_off"
    assert res_diary_off[0].llm_called is False
    (ws["switches_dir"] / "diary.OFF").unlink()

    # 4. Active `tune:` lock yields pulse tick without running handler.
    lcon = open_locks_db(ws["locks_db"])
    try:
        arm_once(lcon, "tune:run", now=now.timestamp(), stale_after_s=300.0)
    finally:
        lcon.close()
    res_yielded = run_pulse_tick(
        force_module="diary",
        pulse_cfg_path=pulse_cfg_path,
        models_cfg=models_cfg,
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        shelf_dir=ws["shelf_dir"],
        library_dir=ws["library_dir"],
        diary_dir=ws["diary_dir"],
        stats_dir=ws["stats_dir"],
        logs_dir=ws["logs_dir"],
        switches_dir=ws["switches_dir"],
        now_fn=lambda: now,
    )
    assert res_yielded[0].status == "yielded_busy"

    # 5. Structured LLMError(ERROR_QUOTA_EXCEEDED) creates a suppression lease with `quota_exceeded`.
    lcon = open_locks_db(ws["locks_db"])
    try:
        finish(lcon, "tune:run")
    finally:
        lcon.close()

    def _raise_quota(**_kw: Any) -> tuple[str, str, bool]:
        raise LLMError("upstream billing limit", category=ERROR_QUOTA_EXCEEDED, status_code=429)

    register_pulse_module("_test_structured_err", _raise_quota)
    try:
        res_err = run_pulse_tick(
            force_module="_test_structured_err",
            pulse_cfg_path=pulse_cfg_path,
            models_cfg=models_cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            diary_dir=ws["diary_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            switches_dir=ws["switches_dir"],
            now_fn=lambda: now,
        )
        assert res_err[0].status == "error"
        lcon = open_locks_db(ws["locks_db"])
        try:
            lease = get_active_suppression(lcon, "provider:cheap", now=now.timestamp() + 5.0)
        finally:
            lcon.close()
        assert lease is not None
        assert lease["reason"] == "quota_exceeded"
    finally:
        PULSE_MODULE_REGISTRY.pop("_test_structured_err", None)


def test_changelog_tracks_security_json_and_models_parity_fields() -> None:
    """Changelog config diffing tracks non-secret security.json and models.json context/style fields."""
    assert "security.json" in _NON_SECRET_CONFIG_FILES

    models_snap = _sanitize_config_snapshot(
        "models.json",
        {
            "default_chat_tier": "cheap",
            "tiers": {
                "cheap": {
                    "provider": "openai_compatible",
                    "model": "deepseek-chat",
                    "endpoint": "https://api.deepseek.com/v1",
                    "api_key_env": "DEEPSEEK_API_KEY",
                    "context_window_tokens": 131072,
                    "instruction_style": "concise",
                }
            },
        },
    )
    assert models_snap["tiers"]["cheap"]["context_window_tokens"] == 131072
    assert models_snap["tiers"]["cheap"]["instruction_style"] == "concise"
    assert "api_key_env" not in models_snap["tiers"]["cheap"]

    sec_snap = _sanitize_config_snapshot(
        "security.json",
        {
            "taint_write_policy": "block_live_allow_drafts",
            "url_provenance_allowlist": {"enabled": True, "secondary_max_query_chars": 256},
            "fetch_ssrf": {"max_redirects": 3, "pin_connect_ip": True},
            "unicode_sanitizer": {"anomalous_zero_width_threshold": 3},
            "injection_scanner": {
                "enabled": False,
                "chip": "local",
                "timeout_seconds": 4.0,
                "chunk_chars": 3000,
                "max_chunks": 6,
                "audit_log_enabled": True,
                "secret_token": "MUST_NEVER_LEAK",
            },
        },
    )
    assert sec_snap["taint_write_policy"] == "block_live_allow_drafts"
    assert sec_snap["url_provenance_allowlist"]["enabled"] is True
    assert sec_snap["fetch_ssrf"]["pin_connect_ip"] is True
    assert sec_snap["injection_scanner"]["chip"] == "local"
    assert "secret_token" not in sec_snap["injection_scanner"]
