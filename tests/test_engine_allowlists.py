"""Phase 03 coordinator gate suite: exact engine tool allowlists & pre-commit write-sink dry-run."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.dreamcycle import run_dreamcycle
from companion.engine.idle_thoughts import (
    run_idle_thoughts,
    set_idle_mode_intent,
)
from companion.engine.reachout import run_reachout_knock
from companion.engine.reflection import run_self_reflection
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.guards.engine_policy import (
    ALLOWED_TOOLS,
    ALLOWED_WRITE_SINKS,
    INTERACTIVE_HOUSE_WRITE_TOOLS,
    assert_engine_tool_allowlist,
    validate_write_sink_payload,
)
from companion.llm.client import CompletionResult, LLMClient
from companion.memory.autonomy import apply_autonomous_library_change
from companion.memory.diary import consider_diary_entry
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf


class _ToolCaptureClient(LLMClient):
    """Records exact tool names mounted by each non-interactive engine and returns a clean stop output."""

    def __init__(self, reply_text: str) -> None:
        super().__init__()
        self._reply_text = reply_text
        self.mounted_tool_sets: list[set[str]] = []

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
        self.mounted_tool_sets.append({t["name"] for t in (tools or [])})
        return CompletionResult(
            content=self._reply_text,
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=150,
            completion_tokens=40,
            finish_reason="stop",
        )


def _models_cfg() -> ModelsConfig:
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
            "reach_out": "cheap",
        },
        tiers={"cheap": cheap},
    )


def _make_workspace(tmp_path: Path, now: dt.datetime) -> dict[str, Path]:
    repo_data = Path(__file__).resolve().parent.parent / "data"
    data_dir = tmp_path / "data"
    materialize_starter_shelf(data_dir / "shelf", src_dir=repo_data / "shelf")
    materialize_starter_library(data_dir / "library", src_dir=repo_data / "library")
    (data_dir / "library" / "people").mkdir(parents=True, exist_ok=True)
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

    turns_db = data_dir / "db" / "turns.sqlite"
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Primary Chat", owner_username="sofia")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            content="Let us verify engine allowlists.",
            started_at=now.timestamp() - 60.0,
            finished_at=now.timestamp() - 60.0,
        )
        create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            content="Confirmed.",
            started_at=now.timestamp() - 55.0,
            finished_at=now.timestamp() - 55.0,
        )
    finally:
        con.close()

    # Seed one active thread so idle_thoughts, reach_out, and dreamcycle all have live material.
    apply_autonomous_library_change(
        block_id="threads",
        operation="upsert_claim",
        payload={
            "claim": {
                "id": "thread_allowlist_check",
                "text": "Open question on allowlist parity across triggers.",
                "evidence": "MEASURED",
                "date": now.date().isoformat(),
            }
        },
        rationale="seed active thread for cross-engine gate test",
        library_dir=data_dir / "library",
        archive_dir=data_dir / "archive",
        backups_dir=data_dir / "backups",
        changes_dir=data_dir / "changes",
        now_utc=now - dt.timedelta(hours=1),
    )

    reachout_cfg_path = tmp_path / "reachout.json"
    reachout_cfg_path.write_text(
        json.dumps(
            {
                "enabled": True,
                "scope_sessions": 3,
                "scope_messages_per_session": 20,
                "normal_min_interval": "30m",
                "normal_max_interval": "2h",
                "after_reachout_min_interval": "2h",
                "after_reachout_max_interval": "8h",
                "pause_when_host_idle_after": "3h",
                "allow_new_session": True,
                "allow_external_notify": False,
                "chip": "cheap",
            }
        ),
        encoding="utf-8",
    )
    web_search_cfg_path = tmp_path / "web_search.json"
    web_search_cfg_path.write_text(
        json.dumps(
            {
                "enabled": True,
                "provider": "duckduckgo_html",
                "max_results": 5,
                "max_calls_per_turn": 2,
                "fetch_enabled": True,
                "max_fetch_calls_per_turn": 2,
                "allow_guests": False,
            }
        ),
        encoding="utf-8",
    )

    return {
        "data_dir": data_dir,
        "turns_db": turns_db,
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
        "reachout_cfg_path": reachout_cfg_path,
        "web_search_cfg_path": web_search_cfg_path,
    }


@pytest.mark.parametrize(
    ("engine_key", "trigger"),
    [
        ("idle_thoughts_inward", "pulse"),
        ("idle_thoughts_inward", "user_prompt"),
        ("idle_thoughts_outward", "pulse"),
        ("idle_thoughts_outward", "user_prompt"),
        ("reach_out", "pulse"),
        ("reach_out", "user_prompt"),
        ("self_reflection", "pulse"),
        ("self_reflection", "user_prompt"),
        ("diary", "pulse"),
        ("diary", "user_prompt"),
        ("dreamcycle", "pulse"),
        ("dreamcycle", "user_prompt"),
    ],
)
def test_exact_engine_tool_and_write_sink_allowlists_with_precommit_dryrun(
    tmp_path: Path,
    engine_key: str,
    trigger: str,
) -> None:
    """Every non-interactive engine mounts exact ALLOWED_TOOLS under both pulse and user_prompt and rejects bad sinks pre-commit."""
    now = dt.datetime(2026, 11, 28, 20, 0, 0, tzinfo=dt.timezone.utc)
    ws = _make_workspace(tmp_path, now)
    cfg = _models_cfg()

    if engine_key in ("idle_thoughts_inward", "idle_thoughts_outward"):
        if engine_key == "idle_thoughts_outward":
            tcon = open_turns_db(ws["turns_db"])
            try:
                set_idle_mode_intent(
                    tcon,
                    mode="outward",
                    set_by="companion",
                    reason="verify outward allowlist",
                    now_utc=now,
                )
            finally:
                tcon.close()
        client = _ToolCaptureClient(
            json.dumps({"destination": "silence", "skip_reason": "allowlist verification"})
        )
        run_idle_thoughts(
            trigger=trigger,
            client=client,
            models_cfg=cfg,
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
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            switches_dir=ws["switches_dir"],
            web_search_cfg_path=ws["web_search_cfg_path"],
            now_fn=lambda: now,
        )
    elif engine_key == "reach_out":
        client = _ToolCaptureClient(
            json.dumps({"decision": "silence", "skip_reason": "allowlist verification"})
        )
        run_reachout_knock(
            trigger=trigger,
            force=True,
            client=client,
            models_cfg=cfg,
            reachout_cfg_path=ws["reachout_cfg_path"],
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            diary_dir=ws["diary_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            switches_dir=ws["switches_dir"],
            now_fn=lambda: now,
        )
    elif engine_key == "self_reflection":
        client = _ToolCaptureClient(
            json.dumps({"actions": [], "skip_reason": "allowlist verification"})
        )
        run_self_reflection(
            trigger=trigger,
            client=client,
            models_cfg=cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            diary_dir=ws["diary_dir"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            switches_dir=ws["switches_dir"],
            now_fn=lambda: now,
        )
    elif engine_key == "diary":
        client = _ToolCaptureClient("DECISION: SKIP allowlist verification")
        consider_diary_entry(
            trigger=trigger,
            client=client,
            models_cfg=cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            diary_dir=ws["diary_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            switches_dir=ws["switches_dir"],
            now_fn=lambda: now,
        )
    elif engine_key == "dreamcycle":
        client = _ToolCaptureClient(
            json.dumps({"decision": "silence", "skip_reason": "allowlist verification"})
        )
        run_dreamcycle(
            trigger=trigger,
            force=True,
            client=client,
            models_cfg=cfg,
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
    else:
        raise AssertionError(f"unexpected engine_key: {engine_key}")

    # 1. Exact tool allowlist mounted on the engine's LLM call (independent of trigger!).
    assert len(client.mounted_tool_sets) >= 1
    mounted = client.mounted_tool_sets[0]
    expected_tools = set(ALLOWED_TOOLS[engine_key])
    if engine_key == "reach_out":
        # Shared store is disabled by default in isolated tests, so store_read/store_write stay unmounted.
        expected_tools -= {"store_read", "store_write"}
    assert mounted == expected_tools
    assert mounted.isdisjoint(INTERACTIVE_HOUSE_WRITE_TOOLS)

    # 2. Policy guard strictly rejects mounting any interactive house write tool on this engine.
    with pytest.raises(PermissionError):
        assert_engine_tool_allowlist(engine_key, mounted | {"update_person_notes"})

    # 3. Unified pre-commit write-sink dry-run rejects undeclared sinks AND malformed payloads with zero disk mutation.
    ok_bad_sink, err_bad_sink = validate_write_sink_payload(
        engine_key,
        "undeclared_arbitrary_sink",
        {"payload": "nope"},
        library_dir=ws["library_dir"],
        shelf_dir=ws["shelf_dir"],
    )
    assert ok_bad_sink is False
    assert "not permitted" in err_bad_sink.lower()

    # Check an authorized sink rejects a known-invalid payload pre-commit (e.g. missing required fields).
    sample_sink = sorted(ALLOWED_WRITE_SINKS[engine_key])[0]
    ok_empty, err_empty = validate_write_sink_payload(
        engine_key,
        sample_sink,
        {},
        library_dir=ws["library_dir"],
        shelf_dir=ws["shelf_dir"],
    )
    assert ok_empty is False
    assert err_empty
