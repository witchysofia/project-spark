"""Tests for Permanence P6: Waking Block 3 guaranteed-presence visibility & loud failure diagnostics."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.permanence import load_permanence_last_cycle, run_permanence_cycle
from companion.engine.turn_loop import SpeakerIdentity, _build_runtime_inventory
from companion.llm.client import CompletionResult
from companion.memory.library import materialize_starter_library
from companion.memory.reading_log import record_reading_entry
from companion.memory.reading_queue import enqueue_reading_item
from companion.memory.shelf import load_shelf, materialize_starter_shelf
from companion.memory.watching_log import record_watching_entry


def _models_cfg() -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="test-cheap",
        endpoint="http://localhost:1",
        api_key_env="",
        max_tokens=1024,
        temperature=0.5,
    )
    return ModelsConfig(
        default_chat_tier="cheap",
        background_jobs={"self_reflection": "cheap"},
        tiers={"cheap": cheap},
    )


def _setup_entity(tmp_path: Path) -> tuple[Path, Path, Path, Path]:
    data_dir = tmp_path / "data"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    library_dir = materialize_starter_library(data_dir / "library")
    stats_dir = data_dir / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps(
            {
                "name": "Companion",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "host",
                "primary_display_name": "Host",
            }
        ),
        encoding="utf-8",
    )
    return data_dir, shelf_dir, library_dir, comp_cfg


def test_waking_inventory_permanence_lines_clean_populated_failure_and_guest_isolation(
    tmp_path: Path,
) -> None:
    data_dir, shelf_dir, library_dir, comp_cfg = _setup_entity(tmp_path)
    stats_dir = data_dir / "stats"
    now = dt.datetime(2026, 12, 13, 16, 0, tzinfo=dt.timezone.utc)
    shelf = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=comp_cfg)

    primary = SpeakerIdentity(username="host", display_name="Host", is_primary=True)
    guest = SpeakerIdentity(username="visitor", display_name="Visitor", is_primary=False)

    # 1. Clean state -> guaranteed-presence `: none` lines on primary
    inv_clean = _build_runtime_inventory(
        now_utc=now,
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="test-cheap",
        speaker=primary,
        block_filter=lambda _b: True,
        library_dir=library_dir,
        stats_dir=stats_dir,
    )
    assert "permanence_unreviewed: none" in inv_clean
    assert "permanence_last_failure: none" in inv_clean

    # 2. Populate unreviewed permanence reading + watching + reading queue item
    record_reading_entry(
        source_url="https://arxiv.org/html/2501.00042v1",
        title="Sparse Autoencoder Circuits",
        summary="Detailed body read.",
        origin="permanence_unattended",
        human_reviewed=False,
        resolve_dns=False,
        library_dir=library_dir,
        archive_dir=data_dir / "archive",
        backups_dir=data_dir / "backups",
        changes_dir=data_dir / "changes",
        now_utc=now,
    )
    record_watching_entry(
        source_url="https://www.youtube.com/watch?v=abcDEF12345",
        title="Automata Workshop",
        summary="Watched opening 10m.",
        origin="permanence_unattended",
        human_reviewed=False,
        processing_mode="direct",
        library_dir=library_dir,
        archive_dir=data_dir / "archive",
        backups_dir=data_dir / "backups",
        changes_dir=data_dir / "changes",
        now_utc=now + dt.timedelta(minutes=5),
    )
    enqueue_reading_item(
        url="https://example.org/queued-essay",
        title="Queued Essay",
        data_dir=data_dir,
        now_utc=now,
    )

    # 3. Trigger a truncated Permanence cycle -> persists loud failure
    class _TruncatedLLM:
        def complete(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None
        ) -> CompletionResult:
            return CompletionResult(
                content='{"decision": "done", "activity": "tech_st',
                tool_calls=(),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=20,
                completion_tokens=10,
                finish_reason="length",
            )

    run_permanence_cycle(
        trigger="pulse",
        client=_TruncatedLLM(),
        models_cfg=_models_cfg(),
        turns_db_path=data_dir / "db" / "turns.sqlite",
        locks_db_path=data_dir / "db" / "locks.sqlite",
        shelf_dir=shelf_dir,
        library_dir=library_dir,
        stats_dir=stats_dir,
        switches_dir=data_dir / "switches",
        logs_dir=data_dir / "logs",
        companion_cfg_path=comp_cfg,
        now_fn=lambda: now,
    )
    last_c = load_permanence_last_cycle(stats_dir=stats_dir)
    assert last_c is not None and last_c["status"] == "truncated"

    inv_pop = _build_runtime_inventory(
        now_utc=now,
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="test-cheap",
        speaker=primary,
        block_filter=lambda _b: True,
        library_dir=library_dir,
        stats_dir=stats_dir,
    )
    assert "permanence_unreviewed: reading=1, watching=1, queued=1" in inv_pop
    assert "Automata Workshop" in inv_pop
    assert "Sparse Autoencoder Circuits" in inv_pop
    assert "permanence_last_failure: truncated finish_reason=length" in inv_pop

    # 4. Guest turns MUST NOT see either line!
    inv_guest = _build_runtime_inventory(
        now_utc=now,
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="test-cheap",
        speaker=guest,
        block_filter=lambda _b: False,
        library_dir=library_dir,
        stats_dir=stats_dir,
    )
    assert "permanence_unreviewed" not in inv_guest
    assert "permanence_last_failure" not in inv_guest

    # 5. Corrupt JSON -> degraded class-name-only diagnostic (`unknown [error=JSONDecodeError]`)
    (stats_dir / "permanence_last_cycle.json").write_text("{broken json!!!", encoding="utf-8")
    inv_corrupt = _build_runtime_inventory(
        now_utc=now,
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="test-cheap",
        speaker=primary,
        block_filter=lambda _b: True,
        library_dir=library_dir,
        stats_dir=stats_dir,
    )
    assert "permanence_last_failure: unknown [error=JSONDecodeError]" in inv_corrupt
    assert "broken json" not in inv_corrupt

    # 6. Next clean Permanence cycle clears failure state back to `: none`!
    class _CleanLLM:
        def complete(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None
        ) -> CompletionResult:
            return CompletionResult(
                content='{"decision": "silence", "activity": "world_window", "skip_reason": "Quiet."}',
                tool_calls=(),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=20,
                completion_tokens=10,
                finish_reason="stop",
            )

    run_permanence_cycle(
        trigger="pulse",
        client=_CleanLLM(),
        models_cfg=_models_cfg(),
        turns_db_path=data_dir / "db" / "turns.sqlite",
        locks_db_path=data_dir / "db" / "locks.sqlite",
        shelf_dir=shelf_dir,
        library_dir=library_dir,
        stats_dir=stats_dir,
        switches_dir=data_dir / "switches",
        logs_dir=data_dir / "logs",
        companion_cfg_path=comp_cfg,
        now_fn=lambda: now + dt.timedelta(hours=1),
    )
    inv_recovered = _build_runtime_inventory(
        now_utc=now + dt.timedelta(hours=1),
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="test-cheap",
        speaker=primary,
        block_filter=lambda _b: True,
        library_dir=library_dir,
        stats_dir=stats_dir,
    )
    assert "permanence_last_failure: none" in inv_recovered

    # 7. Unexpected runtime exception during Permanence persists error_class loudly and re-raises
    class _BoomLLM:
        def complete(self, *_args: Any, **_kwargs: Any) -> CompletionResult:
            raise RuntimeError("synthetic transport failure")

    with pytest.raises(RuntimeError, match="synthetic transport failure"):
        run_permanence_cycle(
            trigger="pulse",
            client=_BoomLLM(),
            models_cfg=_models_cfg(),
            turns_db_path=data_dir / "db" / "turns.sqlite",
            locks_db_path=data_dir / "db" / "locks.sqlite",
            shelf_dir=shelf_dir,
            library_dir=library_dir,
            stats_dir=stats_dir,
            switches_dir=data_dir / "switches",
            logs_dir=data_dir / "logs",
            companion_cfg_path=comp_cfg,
            now_fn=lambda: now + dt.timedelta(hours=2),
        )
    inv_err = _build_runtime_inventory(
        now_utc=now + dt.timedelta(hours=2),
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="test-cheap",
        speaker=primary,
        block_filter=lambda _b: True,
        library_dir=library_dir,
        stats_dir=stats_dir,
    )
    assert "permanence_last_failure: error error_class=RuntimeError" in inv_err
    assert "synthetic transport failure" not in inv_err
