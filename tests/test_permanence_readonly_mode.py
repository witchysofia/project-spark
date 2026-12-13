"""Tests for Permanence Read-Only Mode, automatic default when outbound is off,
one-way mode-switch latch when outbound is on, recent_sessions orientation,
and separate context-enrichment vs outward-activity budgets."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.permanence import (
    MAX_PERMANENCE_CONTEXT_CALLS,
    MAX_PERMANENCE_CONTEXT_ROUNDS,
    MAX_PERMANENCE_OUTWARD_ROUNDS,
    run_permanence_cycle,
)
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.guards.engine_policy import PERMANENCE_CONTEXT_TOOLS
from companion.llm.client import CompletionResult, ToolCall
from companion.memory.diary import _append_base64_entry
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf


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


def _setup_workspace(tmp_path: Path, *, outbound_on: bool = False) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    shelf = materialize_starter_shelf(data_dir / "shelf")
    lib = materialize_starter_library(data_dir / "library")
    turns_db = data_dir / "db" / "turns.sqlite"
    locks_db = data_dir / "db" / "locks.sqlite"
    diary_dir = data_dir / "diary"
    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps(
            {
                "name": "Morgana",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
            }
        ),
        encoding="utf-8",
    )
    out_cfg = tmp_path / "outbound.json"
    out_cfg.write_text(json.dumps({"enabled": outbound_on}), encoding="utf-8")

    # Seed a recent session in turns.sqlite
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Late Night Acoustics", owner_username="sofia")
        ts = dt.datetime(2026, 12, 13, 12, 30, tzinfo=dt.timezone.utc).timestamp()
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Did you ever read up on Helmholtz resonators?",
            started_at=ts,
            finished_at=ts + 1,
        )
        create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="done",
            content="Not deeply yet, I want to look into brass cavity tuning next.",
            started_at=ts + 2,
            finished_at=ts + 5,
        )
    finally:
        con.close()

    # Seed a private diary entry to verify read_diary works AND prose never leaks to logs
    _append_base64_entry(
        diary_dir=diary_dir,
        date_str="2026-12-13",
        body_text="PRIVATE_DIARY_SECRET_PHRASE_9911 about brass acoustics.",
        created_at_utc="2026-12-13T11:00:00Z",
        trigger="manual",
        chip_id="cheap",
        model="test-cheap",
        endpoint="http://localhost:1",
        prompt_tokens=10,
        completion_tokens=10,
        provenance={},
    )

    return {
        "data_dir": data_dir,
        "shelf": shelf,
        "lib": lib,
        "turns_db": turns_db,
        "locks_db": locks_db,
        "diary_dir": diary_dir,
        "comp_cfg": comp_cfg,
        "out_cfg": out_cfg,
    }


def test_permanence_defaults_to_readonly_when_outbound_off_with_separate_budgets(
    tmp_path: Path,
) -> None:
    ws = _setup_workspace(tmp_path, outbound_on=False)
    now = dt.datetime(2026, 12, 13, 15, 0, tzinfo=dt.timezone.utc)
    seen_prompts: list[str] = []
    mounted_per_round: list[set[str]] = []
    tool_results_seen: dict[str, list[dict[str, Any]]] = {}

    class _SeparateBudgetLLM:
        def __init__(self) -> None:
            self.step = 0

        def complete(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None
        ) -> CompletionResult:
            self.step += 1
            if self.step == 1:
                seen_prompts.append(messages[0]["content"])
            mounted_per_round.append({t["name"] for t in tools} if tools else set())
            for m in messages:
                if m.get("role") == "tool":
                    tool_results_seen.setdefault(m["name"], []).append(json.loads(m["content"]))

            # Rounds 1 & 2: pure context-enrichment rounds (MUST NOT consume any of the 7 outward rounds!)
            if self.step == 1:
                return CompletionResult(
                    content="",
                    tool_calls=(
                        ToolCall(id="ctx1", name="load_block", arguments={"block_id": "interests"}),
                        ToolCall(id="ctx2", name="read_diary", arguments={"limit": 3}),
                    ),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=20,
                    completion_tokens=10,
                    finish_reason="tool_calls",
                )
            if self.step == 2:
                return CompletionResult(
                    content="",
                    tool_calls=(
                        ToolCall(id="ctx3", name="list_sessions", arguments={"limit": 5}),
                    ),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=20,
                    completion_tokens=10,
                    finish_reason="tool_calls",
                )
            # Rounds 3..9 (7 outward rounds!): every single outward round must STILL have tools mounted!
            if 3 <= self.step <= 2 + MAX_PERMANENCE_OUTWARD_ROUNDS:
                idx = self.step - 2
                return CompletionResult(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id=f"out{idx}",
                            name="manage_outward_topics",
                            arguments={"action": "add", "text": f"Acoustics subtopic {idx}"},
                        ),
                    ),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=20,
                    completion_tokens=10,
                    finish_reason="tool_calls",
                )
            # Round 10: tools should now be None (all 7 outward rounds spent), return final JSON
            return CompletionResult(
                content='{"decision": "silence", "activity": "world_window", "skip_reason": "Explored topics."}',
                tool_calls=(),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=20,
                completion_tokens=10,
                finish_reason="stop",
            )

    res = run_permanence_cycle(
        trigger="pulse",
        client=_SeparateBudgetLLM(),
        models_cfg=_models_cfg(),
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        shelf_dir=ws["shelf"],
        library_dir=ws["lib"],
        diary_dir=ws["diary_dir"],
        stats_dir=ws["data_dir"] / "stats",
        switches_dir=ws["data_dir"] / "switches",
        logs_dir=ws["data_dir"] / "logs",
        companion_cfg_path=ws["comp_cfg"],
        outbound_cfg_path=ws["out_cfg"],
        now_fn=lambda: now,
    )

    assert res.ran is True
    assert res.permanence_mode == "read_only"
    assert res.context_calls_used == 3
    # 2 pure-context rounds + 7 outward rounds + 1 final no-tool round = 10 calls!
    assert res.llm_calls == 2 + MAX_PERMANENCE_OUTWARD_ROUNDS + 1

    # Round 0 automatically had context tools, NO permanence_enter_read_only, plus recent_sessions & block list
    assert PERMANENCE_CONTEXT_TOOLS.issubset(mounted_per_round[0])
    assert "permanence_enter_read_only" not in mounted_per_round[0]
    assert "permanence_mode: read_only" in seen_prompts[0]
    assert "available_library_blocks:" in seen_prompts[0]
    assert "recent_sessions (1):" in seen_prompts[0]
    assert "Late Night Acoustics" in seen_prompts[0]
    assert "Helmholtz resonators" in seen_prompts[0]

    # All 7 outward rounds still had tools mounted; final round had tools=None
    for r_i in range(2, 2 + MAX_PERMANENCE_OUTWARD_ROUNDS):
        assert "manage_outward_topics" in mounted_per_round[r_i]
    assert mounted_per_round[-1] == set()

    # Diary read succeeded for the resident, yet diary prose NEVER leaked into logs or last_cycle.json!
    assert any("PRIVATE_DIARY_SECRET_PHRASE_9911" in json.dumps(d) for d in tool_results_seen.get("read_diary", []))
    last_cycle_text = (ws["data_dir"] / "stats" / "permanence_last_cycle.json").read_text(encoding="utf-8")
    assert "PRIVATE_DIARY_SECRET_PHRASE_9911" not in last_cycle_text
    for log_f in (ws["data_dir"] / "logs").rglob("*"):
        if log_f.is_file():
            assert "PRIVATE_DIARY_SECRET_PHRASE_9911" not in log_f.read_text(encoding="utf-8", errors="ignore")


def test_permanence_outbound_on_starts_airgapped_and_switches_via_zero_cost_latch(
    tmp_path: Path, monkeypatch: Any
) -> None:
    ws = _setup_workspace(tmp_path, outbound_on=True)
    now = dt.datetime(2026, 12, 13, 15, 0, tzinfo=dt.timezone.utc)

    # Simulate a future outbound tool registered in PERMANENCE_OUTBOUND_TOOLS to verify hard lock!
    monkeypatch.setattr(
        "companion.engine.permanence.PERMANENCE_OUTBOUND_TOOLS",
        frozenset({"simulated_bluesky_post"}),
    )

    seen_prompts: list[str] = []
    mounted_per_round: list[set[str]] = []
    tool_outputs: list[tuple[str, dict[str, Any]]] = []

    class _ModeSwitchLLM:
        def __init__(self) -> None:
            self.step = 0

        def complete(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None
        ) -> CompletionResult:
            self.step += 1
            if self.step == 1:
                seen_prompts.append(messages[0]["content"])
            mounted_per_round.append({t["name"] for t in tools} if tools else set())
            if messages and messages[-1].get("role") == "tool":
                tool_outputs.append((messages[-1]["name"], json.loads(messages[-1]["content"])))

            if self.step == 1:
                # Try calling load_block BEFORE switching -> must be refused!
                return CompletionResult(
                    content="",
                    tool_calls=(ToolCall(id="b1", name="load_block", arguments={"block_id": "interests"}),),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=15,
                    completion_tokens=10,
                    finish_reason="tool_calls",
                )
            if self.step == 2:
                # Switch into read_only mode (0-round cost!)
                return CompletionResult(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="sw1",
                            name="permanence_enter_read_only",
                            arguments={"reason": "Want to check my threads before exploring"},
                        ),
                    ),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=15,
                    completion_tokens=10,
                    finish_reason="tool_calls",
                )
            if self.step == 3:
                # Now load_block succeeds AND simulated_bluesky_post is hard-refused!
                return CompletionResult(
                    content="",
                    tool_calls=(
                        ToolCall(id="b2", name="load_block", arguments={"block_id": "interests"}),
                        ToolCall(id="ob1", name="simulated_bluesky_post", arguments={"text": "hello"}),
                    ),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=15,
                    completion_tokens=10,
                    finish_reason="tool_calls",
                )
            return CompletionResult(
                content='{"decision": "silence", "activity": "none", "skip_reason": "Checked context."}',
                tool_calls=(),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=15,
                completion_tokens=10,
                finish_reason="stop",
            )

    res = run_permanence_cycle(
        trigger="pulse",
        client=_ModeSwitchLLM(),
        models_cfg=_models_cfg(),
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        shelf_dir=ws["shelf"],
        library_dir=ws["lib"],
        diary_dir=ws["diary_dir"],
        stats_dir=ws["data_dir"] / "stats",
        switches_dir=ws["data_dir"] / "switches",
        logs_dir=ws["data_dir"] / "logs",
        companion_cfg_path=ws["comp_cfg"],
        outbound_cfg_path=ws["out_cfg"],
        now_fn=lambda: now,
    )

    assert res.ran is True
    assert res.permanence_mode == "read_only"
    assert res.context_calls_used == 1

    # Initial prompt in outbound mode is strictly air-gapped (ZERO recent_sessions / block list / context tools)
    assert "permanence_mode: outbound" in seen_prompts[0]
    assert "recent_sessions" not in seen_prompts[0]
    assert "Late Night Acoustics" not in seen_prompts[0]
    assert "available_library_blocks" not in seen_prompts[0]
    assert "permanence_enter_read_only" in mounted_per_round[0]
    assert PERMANENCE_CONTEXT_TOOLS.isdisjoint(mounted_per_round[0])

    # After switching (round 3): context tools mounted, permanence_enter_read_only unmounted!
    assert PERMANENCE_CONTEXT_TOOLS.issubset(mounted_per_round[2])
    assert "permanence_enter_read_only" not in mounted_per_round[2]

    # Verify tool outputs: pre-switch load_block refused; switch returned recent_sessions; post-switch outbound refused!
    by_name = {}
    for name, out in tool_outputs:
        by_name.setdefault(name, []).append(out)
    assert by_name["load_block"][0]["status"] == "refused"
    assert by_name["permanence_enter_read_only"][0]["outbound_locked"] is True
    assert "Late Night Acoustics" in by_name["permanence_enter_read_only"][0]["recent_sessions"]
    assert by_name["simulated_bluesky_post"][0]["status"] == "refused"
    assert "locked in read_only mode" in by_name["simulated_bluesky_post"][0]["error"]


def test_permanence_context_enrichment_cap_stops_context_without_blocking_outward(
    tmp_path: Path,
) -> None:
    ws = _setup_workspace(tmp_path, outbound_on=False)
    now = dt.datetime(2026, 12, 13, 15, 0, tzinfo=dt.timezone.utc)
    mounted_per_round: list[set[str]] = []

    class _CapLLM:
        def __init__(self) -> None:
            self.step = 0

        def complete(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None
        ) -> CompletionResult:
            self.step += 1
            mounted_per_round.append({t["name"] for t in tools} if tools else set())
            if self.step == 1:
                # Spend entire 2-call context budget in Round 1
                return CompletionResult(
                    content="",
                    tool_calls=(
                        ToolCall(id="c1", name="load_block", arguments={"block_id": "interests"}),
                        ToolCall(id="c2", name="list_sessions", arguments={"limit": 3}),
                    ),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=15,
                    completion_tokens=10,
                    finish_reason="tool_calls",
                )
            return CompletionResult(
                content='{"decision": "silence", "activity": "none", "skip_reason": "Done."}',
                tool_calls=(),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=15,
                completion_tokens=10,
                finish_reason="stop",
            )

    res = run_permanence_cycle(
        trigger="pulse",
        client=_CapLLM(),
        models_cfg=_models_cfg(),
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        shelf_dir=ws["shelf"],
        library_dir=ws["lib"],
        diary_dir=ws["diary_dir"],
        stats_dir=ws["data_dir"] / "stats",
        switches_dir=ws["data_dir"] / "switches",
        logs_dir=ws["data_dir"] / "logs",
        companion_cfg_path=ws["comp_cfg"],
        outbound_cfg_path=ws["out_cfg"],
        max_context_calls=2,
        max_context_rounds=MAX_PERMANENCE_CONTEXT_ROUNDS,
        now_fn=lambda: now,
    )

    assert res.ran is True
    assert res.context_calls_used == 2
    assert PERMANENCE_CONTEXT_TOOLS.issubset(mounted_per_round[0])
    # After 2/2 context calls used, context tools are unmounted while outward tools remain available!
    assert PERMANENCE_CONTEXT_TOOLS.isdisjoint(mounted_per_round[1])
    assert "outward_tech_study" in mounted_per_round[1]
    assert "record_reading" in mounted_per_round[1]


def test_permanence_skip_reason_is_optional_and_never_fabricated(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path, outbound_on=False)
    now = dt.datetime(2026, 12, 13, 15, 0, tzinfo=dt.timezone.utc)

    class _SilentNoReasonLLM:
        def complete(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None
        ) -> CompletionResult:
            return CompletionResult(
                content='{"decision": "silence", "activity": "none"}',
                tool_calls=(),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=10,
                completion_tokens=10,
                finish_reason="stop",
            )

    res_empty = run_permanence_cycle(
        trigger="pulse",
        client=_SilentNoReasonLLM(),
        models_cfg=_models_cfg(),
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        shelf_dir=ws["shelf"],
        library_dir=ws["lib"],
        diary_dir=ws["diary_dir"],
        stats_dir=ws["data_dir"] / "stats",
        switches_dir=ws["data_dir"] / "switches",
        logs_dir=ws["data_dir"] / "logs",
        companion_cfg_path=ws["comp_cfg"],
        outbound_cfg_path=ws["out_cfg"],
        now_fn=lambda: now,
    )
    assert res_empty.ran is True
    assert res_empty.reason == "silence"
    assert res_empty.skip_reason == ""

    class _SilentWithReasonLLM:
        def complete(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None
        ) -> CompletionResult:
            return CompletionResult(
                content='{"decision": "silence", "activity": "world_window", "skip_reason": "Nothing sparked curiosity."}',
                tool_calls=(),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=10,
                completion_tokens=10,
                finish_reason="stop",
            )

    res_with = run_permanence_cycle(
        trigger="pulse",
        client=_SilentWithReasonLLM(),
        models_cfg=_models_cfg(),
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        shelf_dir=ws["shelf"],
        library_dir=ws["lib"],
        diary_dir=ws["diary_dir"],
        stats_dir=ws["data_dir"] / "stats",
        switches_dir=ws["data_dir"] / "switches",
        logs_dir=ws["data_dir"] / "logs",
        companion_cfg_path=ws["comp_cfg"],
        outbound_cfg_path=ws["out_cfg"],
        now_fn=lambda: now + dt.timedelta(hours=1),
    )
    assert res_with.ran is True
    assert res_with.skip_reason == "Nothing sparked curiosity."

