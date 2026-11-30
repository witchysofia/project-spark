"""Tests for background read-only tool final-round notices, reasoning preservation,
and Phase-1 self-reflection triage retry on empty / thought-only responses."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from companion.config import ModelTierConfig, load_models_config
from companion.engine.dreamcycle import _run_dreamcycle_completion
from companion.engine.reflection import _complete_with_readonly_tools, run_self_reflection
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import CompletionResult, LLMClient, StreamChunk, ToolCall
from companion.memory.diary import _complete_diary_with_readonly_tools


class _RecordingCompleteLLM(LLMClient):
    """Captures exact system_prompt, messages, and tools per complete() call."""

    def __init__(self, responses: list[CompletionResult]) -> None:
        super().__init__()
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def stream_chat(self, tier, *, system_prompt, messages, tools=None, max_tokens=None, temperature=None):
        yield StreamChunk("done", model=tier.model, endpoint=tier.endpoint, prompt_tokens=1, completion_tokens=1)

    def complete(self, tier, *, system_prompt, messages, tools=None, max_tokens=None, temperature=None):
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "messages": json.loads(json.dumps(messages)),
                "tools": tools,
            }
        )
        return self._responses.pop(0)


class _StreamThoughtLLM(LLMClient):
    """Emits Gemini-style thought chunks + visible text to test LLMClient.complete()."""

    def stream_chat(self, tier, *, system_prompt, messages, tools=None, max_tokens=None, temperature=None):
        yield StreamChunk(kind="thought", text="internal reasoning about 51 turns")
        yield StreamChunk(kind="text", text='{"actions": [], "skip_reason": "quiet"}')
        yield StreamChunk(
            kind="done",
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=120,
            completion_tokens=45,
            finish_reason="STOP",
        )


def _dummy_tier() -> ModelTierConfig:
    return ModelTierConfig(
        chip_id="premium",
        provider="gemini",
        model="gemini-3.8-flash",
        endpoint="https://generativelanguage.googleapis.com/v1beta/models",
        api_key_env="GEMINI_API_KEY",
        max_tokens=4096,
        temperature=0.7,
    )


def _write_minimal_shelf(shelf_dir: Path) -> None:
    shelf_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("charter.md", "tryouts.md", "voice_anchors.md", "stance.md", "emotions.md"):
        (shelf_dir / fn).write_text(f"# {fn}\n- `neutral`: baseline.\n", encoding="utf-8")
    (shelf_dir / "cue_index.md").write_text(
        "# Cue Index\n\n- `positions` | Positions | cues: positions\n",
        encoding="utf-8",
    )


class TestBackgroundToolFinalRoundAndTriageRetry:
    def test_complete_captures_thought_chunks_in_reasoning_content_without_leaking_to_content(
        self,
    ) -> None:
        llm = _StreamThoughtLLM()
        res = llm.complete(
            _dummy_tier(),
            system_prompt="sys",
            messages=[{"role": "user", "content": "hi"}],
        )
        assert res.content == '{"actions": [], "skip_reason": "quiet"}'
        assert res.reasoning_content == "internal reasoning about 51 turns"
        assert res.finish_reason == "STOP"

    def test_readonly_tool_loops_inject_final_round_notice_and_preserve_reasoning_content(
        self, tmp_path: Path
    ) -> None:
        tier = _dummy_tier()
        tc1 = ToolCall(id="call_1", name="load_block", arguments={"block_id": "positions"})
        tc2 = ToolCall(id="call_2", name="load_block", arguments={"block_id": "threads"})

        # 1. Reflection _complete_with_readonly_tools
        refl_llm = _RecordingCompleteLLM(
            [
                CompletionResult("", (tc1,), "premium", tier.model, tier.endpoint, 50, 10, "STOP", "r0 thought"),
                CompletionResult("", (tc2,), "premium", tier.model, tier.endpoint, 60, 10, "STOP", "r1 thought"),
                CompletionResult('{"actions": [], "skip_reason": "done"}', (), "premium", tier.model, tier.endpoint, 70, 15, "STOP", "r2 thought"),
            ]
        )
        schemas = [{"name": "load_block", "description": "load", "parameters": {"type": "object", "properties": {}}}]
        handlers = {"load_block": lambda _args: {"found": False}}
        res = _complete_with_readonly_tools(
            llm=refl_llm,
            tier=tier,
            system_prompt="BASE SYS",
            messages=[{"role": "user", "content": "triage"}],
            tool_schemas=schemas,
            tool_handlers=handlers,
            max_tool_rounds=2,
        )
        assert res.tool_rounds == 2
        assert len(refl_llm.calls) == 3
        assert refl_llm.calls[0]["tools"] is not None
        assert refl_llm.calls[1]["tools"] is not None
        assert refl_llm.calls[2]["tools"] is None
        assert "[TOOL BUDGET EXHAUSTED:" in refl_llm.calls[2]["system_prompt"]
        assistant_msgs = [m for m in refl_llm.calls[2]["messages"] if m["role"] == "assistant"]
        assert assistant_msgs[0]["reasoning_content"] == "r0 thought"
        assert assistant_msgs[1]["reasoning_content"] == "r1 thought"

        # 2. Diary _complete_diary_with_readonly_tools
        diary_llm = _RecordingCompleteLLM(
            [
                CompletionResult("", (tc1,), "premium", tier.model, tier.endpoint, 40, 8, "STOP", "diary r0"),
                CompletionResult("DECISION: SKIP: nothing to write", (), "premium", tier.model, tier.endpoint, 50, 12, "STOP", "diary r1"),
            ]
        )
        dres = _complete_diary_with_readonly_tools(
            llm=diary_llm,
            tier=tier,
            system_prompt="DIARY SYS",
            messages=[{"role": "user", "content": "diary"}],
            tool_schemas=schemas,
            tool_handlers=handlers,
            max_tool_rounds=1,
        )
        assert dres.tool_rounds == 1
        assert dres.finish_reason == "STOP"
        assert "[TOOL BUDGET EXHAUSTED:" in diary_llm.calls[1]["system_prompt"]
        assert diary_llm.calls[1]["messages"][1]["reasoning_content"] == "diary r0"

        # 3. Dreamcycle _run_dreamcycle_completion
        dream_llm = _RecordingCompleteLLM(
            [
                CompletionResult("", (tc1,), "premium", tier.model, tier.endpoint, 30, 5, "STOP", "dc r0"),
                CompletionResult("", (tc2,), "premium", tier.model, tier.endpoint, 35, 5, "STOP", "dc r1"),
                CompletionResult('{"decision": "silence", "skip_reason": "clean"}', (), "premium", tier.model, tier.endpoint, 40, 10, "STOP", "dc r2"),
            ]
        )
        dc_res, dc_calls = _run_dreamcycle_completion(
            llm=dream_llm,
            tier=tier,
            system_prompt="DREAM SYS",
            user_content="consolidate",
            turns_db_path=tmp_path / "turns.sqlite",
            library_dir=tmp_path / "library",
            archive_dir=tmp_path / "archive",
            diary_dir=tmp_path / "diary",
        )
        assert dc_calls == 3
        assert dc_res.tool_rounds == 2
        assert "[TOOL BUDGET EXHAUSTED:" in dream_llm.calls[2]["system_prompt"]

    def test_reflection_phase1_triage_recovers_on_retry_after_empty_stop(
        self, tmp_path: Path
    ) -> None:
        shelf_dir = tmp_path / "shelf"
        _write_minimal_shelf(shelf_dir)
        turns_db = tmp_path / "turns.sqlite"
        con = open_turns_db(turns_db)
        try:
            sess = create_session(con, title="Evening", owner_username="sofia")
            create_turn(con, session_id=sess["session_id"], role="user", status="done", content="Hello")
            create_turn(con, session_id=sess["session_id"], role="assistant", status="done", content="Evening.")
        finally:
            con.close()

        tier = _dummy_tier()
        llm = _RecordingCompleteLLM(
            [
                # First attempt: Gemini thinking-only empty STOP
                CompletionResult("", (), "premium", tier.model, tier.endpoint, 500, 120, "STOP", "thought only..."),
                # Retry: clean JSON triage
                CompletionResult(
                    '{"actions": [], "skip_reason": "Routine greeting; nothing to file."}',
                    (),
                    "premium",
                    tier.model,
                    tier.endpoint,
                    520,
                    25,
                    "STOP",
                    "concise retry thought",
                ),
            ]
        )
        res = run_self_reflection(
            trigger="user_prompt",
            explicit_user_tier="premium",
            client=llm,
            models_cfg=load_models_config(),
            turns_db_path=turns_db,
            locks_db_path=tmp_path / "locks.sqlite",
            shelf_dir=shelf_dir,
            library_dir=tmp_path / "library",
            drafts_dir=tmp_path / "drafts",
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            diary_dir=tmp_path / "diary",
            objections_dir=tmp_path / "objections",
            suggestions_dir=tmp_path / "suggestions",
            stats_dir=tmp_path / "stats",
            logs_dir=tmp_path / "logs",
            now_fn=lambda: dt.datetime(2026, 11, 25, 19, 25, tzinfo=dt.timezone.utc),
        )
        assert res.ran is True
        assert res.reason == "declined_all"
        assert len(llm.calls) == 2
        assert llm.calls[1]["tools"] is None
        assert "[RETRY NOTICE:" in llm.calls[1]["system_prompt"]

        raw_logs = list((tmp_path / "logs" / "raw_model_logs").glob("*.json"))
        assert len(raw_logs) == 1
        raw_meta = json.loads(raw_logs[0].read_text(encoding="utf-8"))["meta"]
        assert raw_meta["retried"] is True
        assert raw_meta["thought_chars"] == len("concise retry thought")
        assert raw_meta["tool_rounds"] == 0

    def test_reflection_phase1_triage_logs_rich_meta_if_retry_also_returns_empty(
        self, tmp_path: Path
    ) -> None:
        shelf_dir = tmp_path / "shelf"
        _write_minimal_shelf(shelf_dir)
        turns_db = tmp_path / "turns.sqlite"
        con = open_turns_db(turns_db)
        try:
            sess = create_session(con, title="Evening", owner_username="sofia")
            create_turn(con, session_id=sess["session_id"], role="user", status="done", content="Hello")
        finally:
            con.close()

        tier = _dummy_tier()
        llm = _RecordingCompleteLLM(
            [
                CompletionResult("", (), "premium", tier.model, tier.endpoint, 300, 90, "STOP", "thought 1"),
                CompletionResult("", (), "premium", tier.model, tier.endpoint, 310, 80, "STOP", "thought 2"),
            ]
        )
        res = run_self_reflection(
            trigger="user_prompt",
            explicit_user_tier="premium",
            client=llm,
            models_cfg=load_models_config(),
            turns_db_path=turns_db,
            locks_db_path=tmp_path / "locks.sqlite",
            shelf_dir=shelf_dir,
            library_dir=tmp_path / "library",
            drafts_dir=tmp_path / "drafts",
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            diary_dir=tmp_path / "diary",
            objections_dir=tmp_path / "objections",
            suggestions_dir=tmp_path / "suggestions",
            stats_dir=tmp_path / "stats",
            logs_dir=tmp_path / "logs",
            now_fn=lambda: dt.datetime(2026, 11, 25, 19, 30, tzinfo=dt.timezone.utc),
        )
        assert res.ran is False
        assert res.reason == "triage_parse_error"
        raw_logs = list((tmp_path / "logs" / "raw_model_logs").glob("*.json"))
        assert len(raw_logs) == 1
        meta = json.loads(raw_logs[0].read_text(encoding="utf-8"))["meta"]
        assert meta["retried"] is True
        assert meta["thought_chars"] == len("thought 2")
        assert meta["completion_tokens"] == 170
