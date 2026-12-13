"""Regression tests for `sug_db0b38bd8490`: combined (b)+(c) cap policy + maintenance write visibility."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from companion.auth import SpeakerIdentity
from companion.engine.reflection import (
    _complete_and_apply_json_action,
    load_block_maintenance_outcomes,
    record_block_maintenance_outcome,
)
from companion.engine.turn_loop import _build_runtime_inventory
from companion.guards.db import open_turns_db
from companion.llm.client import CompletionResult
from companion.memory.autonomy import apply_autonomous_library_change
from companion.memory.library import materialize_starter_library
from companion.memory.promotion import (
    BLOCK_ACTIVE_CAPS,
    BLOCK_ACTIVE_HARD_CAPS,
    MAX_ACTIVE_MISTAKES,
    MAX_ACTIVE_MISTAKES_HARD,
    get_block_active_cap,
    get_block_active_hard_cap,
)
from companion.memory.shelf import load_shelf, materialize_starter_shelf


def _seed_mistakes(lib_dir: Path, count: int) -> None:
    claims = [
        {
            "id": f"mistake-{i:02d}",
            "text": f"Recorded mistake #{i}",
            "evidence": "MEASURED",
            "status": "active",
            "date": "2026-12-01",
            "trigger_type": "topical",
            "behavioral_triggers": [],
        }
        for i in range(1, count + 1)
    ]
    raw = {
        "id": "mistakes",
        "summary": "Mistakes ledger.",
        "cross_links": [],
        "claims": claims,
    }
    (lib_dir / "mistakes.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")


def _seed_threads(lib_dir: Path, count: int) -> None:
    claims = [
        {
            "id": f"thr-{i:02d}",
            "text": f"Open thread #{i}",
            "evidence": "MEASURED",
            "status": "active",
            "date": "2026-12-01",
            "user": "sofia",
        }
        for i in range(1, count + 1)
    ]
    raw = {
        "id": "threads",
        "summary": "Threads ledger.",
        "cross_links": [],
        "claims": claims,
    }
    (lib_dir / "threads.json").write_text(json.dumps(raw, indent=2), encoding="utf-8")


def test_mistakes_soft_cap_25_allows_overflow_up_to_hard_ceiling_35(tmp_path: Path) -> None:
    assert MAX_ACTIVE_MISTAKES == 25
    assert MAX_ACTIVE_MISTAKES_HARD == 35
    assert BLOCK_ACTIVE_CAPS["mistakes"] == 25
    assert BLOCK_ACTIVE_HARD_CAPS["mistakes"] == 35
    assert get_block_active_cap("mistakes") == 25
    assert get_block_active_hard_cap("mistakes") == 35
    assert get_block_active_hard_cap("threads") == 15

    lib_dir = materialize_starter_library(tmp_path / "library")
    backups_dir = tmp_path / "backups"
    changes_dir = tmp_path / "changes"
    _seed_mistakes(lib_dir, 25)

    # 26th mistake succeeds in soft overflow band (Option c) and flags over_soft_cap.
    res26 = apply_autonomous_library_change(
        block_id="mistakes",
        operation="add_claim",
        payload={
            "claim": {
                "id": "mistake-26",
                "text": "New mistake past soft cap 25.",
                "evidence": "MEASURED",
                "date": "2026-12-13",
                "trigger_type": "topical",
                "behavioral_triggers": [],
            }
        },
        rationale="Record 26th mistake inside soft band.",
        library_dir=lib_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
    )
    assert res26["status"] == "updated"
    assert res26["over_soft_cap"] is True
    assert res26["active_count"] == 26
    assert res26["soft_cap"] == 25
    assert res26["hard_cap"] == 35

    # At hard ceiling 35, 36th mistake is hard-refused (Option b).
    _seed_mistakes(lib_dir, 35)
    with pytest.raises(ValueError, match="hard ceiling 35; soft cap 25"):
        apply_autonomous_library_change(
            block_id="mistakes",
            operation="add_claim",
            payload={
                "claim": {
                    "id": "mistake-36",
                    "text": "Past hard ceiling 35.",
                    "evidence": "MEASURED",
                    "date": "2026-12-13",
                    "trigger_type": "topical",
                    "behavioral_triggers": [],
                }
            },
            rationale="Should fail at hard ceiling.",
            library_dir=lib_dir,
            backups_dir=backups_dir,
            changes_dir=changes_dir,
        )


class _StubTier:
    chip_id = "deepseek-flash"
    model = "deepseek-chat"
    endpoint = "https://example.invalid"


class _StubLLM:
    def __init__(self, responses: list[CompletionResult]) -> None:
        self._responses = list(responses)

    def complete(self, tier, *, system_prompt, messages, **kwargs) -> CompletionResult:
        if self._responses:
            return self._responses.pop(0)
        return CompletionResult(
            content="",
            tool_calls=(),
            chip_id="deepseek-flash",
            model="deepseek-chat",
            endpoint="https://example.invalid",
            prompt_tokens=10,
            completion_tokens=0,
            finish_reason="stop",
        )


def test_complete_and_apply_json_action_captures_truncated_json_and_cap_refusal_candidate(tmp_path: Path) -> None:
    logs_dir = tmp_path / "logs"

    # 1. Truncated JSON (`finish_reason="length"`)
    trunc_llm = _StubLLM(
        [
            CompletionResult(
                content='{"operation": "upsert_claim", "payload": {"claim": {"id": "m-trunc"',
                tool_calls=(),
                chip_id="deepseek-flash",
                model="deepseek-chat",
                endpoint="https://example.invalid",
                prompt_tokens=50,
                completion_tokens=500,
                finish_reason="length",
            ),
            CompletionResult(
                content="",
                tool_calls=(),
                chip_id="deepseek-flash",
                model="deepseek-chat",
                endpoint="https://example.invalid",
                prompt_tokens=50,
                completion_tokens=10,
                finish_reason="length",
            ),
        ]
    )
    out_trunc, _, _ = _complete_and_apply_json_action(
        action_name="mistakes",
        llm=trunc_llm,  # type: ignore[arg-type]
        tier=_StubTier(),
        system_prompt="sys",
        user_content="usr",
        apply_fn=lambda obj: {"status": "updated"},
        logs_dir=logs_dir,
    )
    assert out_trunc["status"] == "skipped_invalid_json"
    assert out_trunc["failure_kind"] == "truncated_json"
    assert out_trunc["finish_reason"] == "length"

    # 2. Cap refusal extracts candidate_id and candidate_text_len
    cand_text = "I treated a missing entity config as missing on disk without checking scope."
    cap_llm = _StubLLM(
        [
            CompletionResult(
                content=json.dumps(
                    {
                        "operation": "upsert_claim",
                        "payload": {
                            "claim": {
                                "id": "mistake-scope-inference",
                                "text": cand_text,
                                "evidence": "MEASURED",
                            }
                        },
                        "rationale": "Record mistake.",
                    }
                ),
                tool_calls=(),
                chip_id="deepseek-flash",
                model="deepseek-chat",
                endpoint="https://example.invalid",
                prompt_tokens=50,
                completion_tokens=80,
                finish_reason="stop",
            )
        ]
    )

    def _raise_cap(obj):
        raise ValueError("mistakes.json active claim cap (hard ceiling 35; soft cap 25) reached")

    out_cap, _, _ = _complete_and_apply_json_action(
        action_name="mistakes",
        llm=cap_llm,  # type: ignore[arg-type]
        tier=_StubTier(),
        system_prompt="sys",
        user_content="usr",
        apply_fn=_raise_cap,
        logs_dir=logs_dir,
    )
    assert out_cap["status"] == "refused"
    assert out_cap["failure_kind"] == "cap_refusal"
    assert out_cap["candidate_id"] == "mistake-scope-inference"
    assert out_cap["candidate_text_len"] == len(cand_text)


def test_runtime_inventory_renders_cap_state_and_maintenance_failures_primary_only(tmp_path: Path) -> None:
    lib_dir = materialize_starter_library(tmp_path / "library")
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    shelf = load_shelf(shelf_dir=shelf_dir)
    turns_con = open_turns_db(tmp_path / "turns.sqlite")
    try:
        _seed_mistakes(lib_dir, 27)
        _seed_threads(lib_dir, 15)

        record_block_maintenance_outcome(
            turns_con,
            block_id="mistakes",
            source="self_reflection",
            status="refused",
            failure_kind="cap_refusal",
            timestamp_utc="2026-12-13T00:00:46Z",
            tick_id="pulse_self_reflection_mistakes_20261213_000046Z",
            candidate_id="mistake-overflow-1",
            candidate_text_len=142,
            active_count=35,
            soft_cap=25,
            hard_cap=35,
        )
        record_block_maintenance_outcome(
            turns_con,
            block_id="threads",
            source="self_reflection",
            status="skipped_invalid_json",
            failure_kind="truncated_json",
            finish_reason="length",
            timestamp_utc="2026-12-12T18:15:36Z",
            tick_id="pulse_self_reflection_threads_20261212_181536Z",
        )

        primary = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)
        inv = _build_runtime_inventory(
            now_utc=dt.datetime(2026, 12, 13, 2, 0, tzinfo=dt.timezone.utc),
            active_tools=[],
            shelf=shelf,
            chip_id="deepseek-flash",
            model="deepseek-chat",
            speaker=primary,
            block_filter=lambda _: True,
            turns_con=turns_con,
            library_dir=lib_dir,
            drafts_dir=tmp_path / "drafts",
            suggestions_dir=tmp_path / "suggestions",
            carryover_path=tmp_path / "carryover.json",
            scheduled_knocks_path=tmp_path / "knocks.json",
        )

        assert "blocks_at_cap (state, not defect):" in inv
        assert "mistakes 27/25 [over_soft_cap; hard_ceiling=35]" in inv
        assert "threads 15/15" in inv
        assert "maintenance_write_failures:" in inv
        assert "mistakes (cap_refusal 35/35 [soft_cap=25] at 2026-12-13T00:00:46Z; candidate=mistake-overflow-1 len=142; tick=pulse_self_reflection_mistakes_20261213_000046Z)" in inv
        assert "threads (truncated_json finish_reason=length at 2026-12-12T18:15:36Z; tick=pulse_self_reflection_threads_20261212_181536Z)" in inv

        # Clearing mistakes via successful maintenance outcome removes it from failure line.
        record_block_maintenance_outcome(
            turns_con,
            block_id="mistakes",
            source="self_reflection",
            status="ok",
            timestamp_utc="2026-12-13T02:05:00Z",
            tick_id="pulse_self_reflection_mistakes_20261213_020500Z",
        )
        assert load_block_maintenance_outcomes(turns_con)["mistakes"]["status"] == "ok"

        inv2 = _build_runtime_inventory(
            now_utc=dt.datetime(2026, 12, 13, 2, 10, tzinfo=dt.timezone.utc),
            active_tools=[],
            shelf=shelf,
            chip_id="deepseek-flash",
            model="deepseek-chat",
            speaker=primary,
            block_filter=lambda _: True,
            turns_con=turns_con,
            library_dir=lib_dir,
            drafts_dir=tmp_path / "drafts",
            suggestions_dir=tmp_path / "suggestions",
            carryover_path=tmp_path / "carryover.json",
            scheduled_knocks_path=tmp_path / "knocks.json",
        )
        assert "candidate=mistake-overflow-1" not in inv2
        assert "threads (truncated_json finish_reason=length" in inv2

        # Guest sessions must NEVER see cap state or maintenance failure lines.
        guest = SpeakerIdentity(username="guest1", display_name="Guest", is_primary=False)
        guest_inv = _build_runtime_inventory(
            now_utc=dt.datetime(2026, 12, 13, 2, 10, tzinfo=dt.timezone.utc),
            active_tools=[],
            shelf=shelf,
            chip_id="deepseek-flash",
            model="deepseek-chat",
            speaker=guest,
            block_filter=lambda _: True,
            turns_con=turns_con,
            library_dir=lib_dir,
            drafts_dir=tmp_path / "drafts",
            suggestions_dir=tmp_path / "suggestions",
            carryover_path=tmp_path / "carryover.json",
            scheduled_knocks_path=tmp_path / "knocks.json",
        )
        assert "blocks_at_cap" not in guest_inv
        assert "maintenance_write_failures" not in guest_inv
    finally:
        turns_con.close()


def test_runtime_inventory_guarantees_presence_and_fails_loudly_with_class_name_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Regression test for `obj_284182556c5b` (Morgana's design objection)."""
    lib_dir = materialize_starter_library(tmp_path / "library")
    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    shelf = load_shelf(shelf_dir=shelf_dir)
    turns_con = open_turns_db(tmp_path / "turns.sqlite")
    primary = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)

    try:
        # 1. Clean state guarantees explicit `: none` presence on primary turns.
        inv_clean = _build_runtime_inventory(
            now_utc=dt.datetime(2026, 12, 13, 2, 30, tzinfo=dt.timezone.utc),
            active_tools=[],
            shelf=shelf,
            chip_id="deepseek-flash",
            model="deepseek-chat",
            speaker=primary,
            block_filter=lambda _: True,
            turns_con=turns_con,
            library_dir=lib_dir,
            drafts_dir=tmp_path / "drafts",
            suggestions_dir=tmp_path / "suggestions",
            carryover_path=tmp_path / "carryover.json",
            scheduled_knocks_path=tmp_path / "knocks.json",
        )
        assert "blocks_at_cap (state, not defect): none" in inv_clean
        assert "maintenance_write_failures: none" in inv_clean

        # 2. Injected exceptions emit class name ONLY — never message text or tracebacks.
        import companion.engine.reflection as refl_mod
        import companion.memory.library as lib_mod

        def _boom_blocks(*args, **kwargs):
            raise RuntimeError("SECRET_SMUGGLED_PAYLOAD_123")

        def _boom_maint(*args, **kwargs):
            raise ValueError("SMUGGLED_MALFORMED_RECORD_456")

        monkeypatch.setattr(lib_mod, "list_library_blocks_safe", _boom_blocks)
        monkeypatch.setattr(refl_mod, "load_block_maintenance_outcomes", _boom_maint)

        inv_err = _build_runtime_inventory(
            now_utc=dt.datetime(2026, 12, 13, 2, 31, tzinfo=dt.timezone.utc),
            active_tools=[],
            shelf=shelf,
            chip_id="deepseek-flash",
            model="deepseek-chat",
            speaker=primary,
            block_filter=lambda _: True,
            turns_con=turns_con,
            library_dir=lib_dir,
            drafts_dir=tmp_path / "drafts",
            suggestions_dir=tmp_path / "suggestions",
            carryover_path=tmp_path / "carryover.json",
            scheduled_knocks_path=tmp_path / "knocks.json",
        )
        assert "blocks_at_cap: unknown [error=RuntimeError]" in inv_err
        assert "maintenance_write_failures: unknown [error=ValueError]" in inv_err
        assert "SECRET_SMUGGLED_PAYLOAD_123" not in inv_err
        assert "SMUGGLED_MALFORMED_RECORD_456" not in inv_err
    finally:
        turns_con.close()
