"""Isolated tests for Phase 07a (`tune` rename, mechanical hygiene, migration, & knock hooks)."""

from __future__ import annotations

import datetime as dt
import json
import random
from pathlib import Path
from typing import Any

import pytest

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.dreamcycle import (
    DREAMCYCLE_LOCK_KEY,
    DreamcycleResult,
    _DREAMCYCLE_SYSTEM_SUFFIX,
    run_dreamcycle,
)
from companion.engine.idle_thoughts import run_idle_thoughts
from companion.engine.pulse import (
    PULSE_MODULE_REGISTRY,
    load_pulse_config,
    run_pulse_tick,
)
from companion.engine.reflection import run_self_reflection
from companion.engine.tune import (
    STALE_EXEMPT_BLOCKS,
    TUNE_LOCK_KEY,
    TuneResult,
    _META_TUNE_LAST_SIG,
    _META_TUNE_LAST_TS,
    _TUNE_SYSTEM_SUFFIX,
    _render_block_with_ages,
    compute_tune_shelf_fingerprint,
    run_tune,
)
from companion.guards.db import (
    create_session,
    create_turn,
    get_meta,
    open_turns_db,
    set_meta,
)
from companion.llm.client import CompletionResult
from companion.management.commands.migrate_v8_tune import migrate_v8_tune_state
from companion.memory.autonomy import apply_autonomous_library_change
from companion.memory.carryover import load_carryover_items
from companion.memory.library import load_library_block
from companion.memory.scheduled_knocks import load_scheduled_knocks, schedule_knock
from companion.memory.threads import open_thread


class _ScriptedCompleteLLM:
    def __init__(self, contents: list[str]) -> None:
        self._contents = list(contents)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: Any = None,
        **_kw: Any,
    ) -> CompletionResult:
        self.calls.append(
            {
                "chip_id": tier.chip_id,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tools": tools,
            }
        )
        content = self._contents.pop(0) if self._contents else '{"decision": "silence", "skip_reason": "clean"}'
        return CompletionResult(
            content=content,
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=120,
            completion_tokens=40,
            finish_reason="stop",
        )


def _test_models_cfg() -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="fake-cheap",
        endpoint="http://127.0.0.1:9/v1/chat/completions",
        api_key_env="",
    )
    return ModelsConfig(
        default_chat_tier="cheap",
        background_jobs={"self_reflection": "cheap", "diary_writer": "cheap", "emotion_classifier": "cheap"},
        tiers={"cheap": cheap},
    )


def _setup_workspace(tmp_path: Path) -> dict[str, Path]:
    ws: dict[str, Path] = {
        "turns_db": tmp_path / "db" / "turns.sqlite",
        "locks_db": tmp_path / "db" / "locks.sqlite",
        "vectors_db": tmp_path / "db" / "memory_vectors.sqlite",
        "shelf_dir": tmp_path / "shelf",
        "library_dir": tmp_path / "library",
        "drafts_dir": tmp_path / "drafts",
        "archive_dir": tmp_path / "archive",
        "backups_dir": tmp_path / "backups",
        "changes_dir": tmp_path / "changes",
        "diary_dir": tmp_path / "diary",
        "carryover_path": tmp_path / "carryover.json",
        "knocks_path": tmp_path / "scheduled_knocks.json",
        "objections_dir": tmp_path / "objections",
        "suggestions_dir": tmp_path / "suggestions",
        "stats_dir": tmp_path / "stats",
        "logs_dir": tmp_path / "logs",
        "switches_dir": tmp_path / "switches",
        "changelog_path": tmp_path / "changelog.json",
        "companion_cfg": tmp_path / "companion.json",
    }
    ws["shelf_dir"].mkdir(parents=True, exist_ok=True)
    ws["library_dir"].mkdir(parents=True, exist_ok=True)
    for fn in ("charter.md", "tryouts.md", "voice_anchors.md", "stance.md"):
        (ws["shelf_dir"] / fn).write_text(f"# {fn}\nIdentity anchor.\n", encoding="utf-8")
    (ws["shelf_dir"] / "emotions.md").write_text("# Emotions\n- `neutral`: baseline.\n", encoding="utf-8")
    (ws["shelf_dir"] / "cue_index.md").write_text(
        "# Cue Index\n\n- `threads` | Open threads | cues: thread\n",
        encoding="utf-8",
    )
    ws["companion_cfg"].write_text(
        json.dumps(
            {
                "name": "Companion",
                "last_name": "",
                "primary_username": "host",
                "primary_display_name": "Host",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 5000,
                "max_cue_autoload": 2,
            }
        ),
        encoding="utf-8",
    )
    for bid in ("threads", "positions", "interests", "mistakes", "questions", "wants", "regrets", "changes"):
        (ws["library_dir"] / f"{bid}.json").write_text(
            json.dumps({"id": bid, "summary": f"Block {bid}.", "cross_links": [], "claims": []}),
            encoding="utf-8",
        )
    (ws["library_dir"] / "beliefs.json").write_text(
        json.dumps(
            {
                "id": "beliefs",
                "summary": "Chosen beliefs.",
                "entry_schema": "belief",
                "cross_links": [],
                "claims": [
                    {
                        "id": "bel-01",
                        "text": "Candor over comfort.",
                        "chosen_on": "2026-10-01",
                        "commits_to": "Speak plainly.",
                        "abandonment_condition": "Withdrawing the commitment on the record.",
                        "status": "active",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    return ws


def test_dreamcycle_shim_exports_and_anti_smoothing_prompt() -> None:
    assert run_dreamcycle is run_tune
    assert DreamcycleResult is TuneResult
    assert DREAMCYCLE_LOCK_KEY == TUNE_LOCK_KEY == "tune:run"
    assert _DREAMCYCLE_SYSTEM_SUFFIX == _TUNE_SYSTEM_SUFFIX
    assert "NEVER resolve a substantive contradiction or tension" in _TUNE_SYSTEM_SUFFIX
    assert "leave both intact" in _TUNE_SYSTEM_SUFFIX
    assert "Resolving contradictions" not in _TUNE_SYSTEM_SUFFIX


def test_staleness_markers_exempt_interior_and_belief_blocks(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    today = dt.date(2026, 11, 28)
    old_date = "2026-10-01"

    for bid in ("threads", "positions", "questions", "wants", "regrets", "changes"):
        if bid == "positions":
            extra = {"topic": "sample-topic"}
        elif bid == "changes":
            extra = {"old_view": "Old view.", "new_view": "New view.", "what_moved_me": "Measured evidence."}
        else:
            extra = {}
        (ws["library_dir"] / f"{bid}.json").write_text(
            json.dumps(
                {
                    "id": bid,
                    "summary": f"Block {bid}.",
                    "cross_links": [],
                    "claims": [
                        {
                            "id": f"{bid}-1",
                            "text": f"Aged entry in {bid}.",
                            "evidence": "MEASURED",
                            "date": old_date,
                            "status": "active",
                            **extra,
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )

    th_text, th_markers = _render_block_with_ages(
        load_library_block("threads", library_dir=ws["library_dir"]), today=today
    )
    assert "[STALE>=7d]" in th_text and th_markers

    pos_text, pos_markers = _render_block_with_ages(
        load_library_block("positions", library_dir=ws["library_dir"]), today=today
    )
    assert "[AGED>=30d]" in pos_text and pos_markers

    for exempt in STALE_EXEMPT_BLOCKS:
        blk = load_library_block(exempt, library_dir=ws["library_dir"])
        rendered, markers = _render_block_with_ages(blk, today=today)
        assert "[STALE>=7d]" not in rendered
        assert "[AGED>=30d]" not in rendered
        assert markers == []


def test_tune_refuses_spotlight_tier2_writes_routes_to_carryover_and_honors_off_switch(
    tmp_path: Path,
) -> None:
    ws = _setup_workspace(tmp_path)
    now = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)
    open_thread(
        thread_id="thr-1",
        text="Open design question.",
        library_dir=ws["library_dir"],
        archive_dir=ws["archive_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        now_utc=now,
    )

    # 1. tune.OFF switch exits at 0 LLM calls.
    ws["switches_dir"].mkdir(parents=True, exist_ok=True)
    (ws["switches_dir"] / "tune.OFF").write_text("paused\n", encoding="utf-8")
    llm_off = _ScriptedCompleteLLM([])
    r_off = run_tune(
        trigger="pulse",
        client=llm_off,
        models_cfg=_test_models_cfg(),
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        vectors_db_path=ws["vectors_db"],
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
        companion_cfg_path=ws["companion_cfg"],
        now_fn=lambda: now,
    )
    assert r_off.ran is False
    assert r_off.reason == "switched_off"
    assert r_off.llm_calls == 0
    (ws["switches_dir"] / "tune.OFF").unlink()

    # 2. Spotlight direct Tier 2 mutation is refused while spotlight carryover succeeds.
    payload = {
        "decision": "consolidate",
        "operations": [
            {
                "target": "data/library/positions.json",
                "operation": "correct_claim",
                "origin": "spotlight",
                "spotlight_tension": "Should not smooth Tier 2 directly.",
                "payload": {"claim_id": "pos-1", "correction_text": "Smoothed."},
                "rationale": "Bad spotlight write.",
            },
            {
                "target": "data/carryover.json",
                "operation": "add_carryover",
                "origin": "spotlight",
                "spotlight_tension": "Hold this unresolved tension on carryover without smoothing.",
                "payload": {"text": "Hold this unresolved tension on carryover without smoothing."},
                "rationale": "Carry tension cleanly.",
            },
        ],
    }
    llm = _ScriptedCompleteLLM([json.dumps(payload)])
    res = run_tune(
        trigger="pulse",
        client=llm,
        models_cfg=_test_models_cfg(),
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        vectors_db_path=ws["vectors_db"],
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
        companion_cfg_path=ws["companion_cfg"],
        now_fn=lambda: now,
        rng=random.Random(7),
    )
    assert res.ran is True
    assert res.reason == "consolidated"
    assert len(res.operations_drafted) == 1
    assert res.operations_drafted[0]["mode"] == "carryover"
    assert res.pointer_audit_report["vectors_db_present"] is False
    assert len(load_carryover_items(ws["carryover_path"])) == 1

    # 3. Legacy dreamcycle_last_sig fallback prevents redundant call before migration.
    con = open_turns_db(ws["turns_db"])
    try:
        saved_sig = get_meta(con, _META_TUNE_LAST_SIG)
        assert saved_sig is not None
        assert get_meta(con, _META_TUNE_LAST_TS) is not None
        con.execute("DELETE FROM meta WHERE key = ?", (_META_TUNE_LAST_SIG,))
        set_meta(con, "dreamcycle_last_sig", saved_sig)
    finally:
        con.close()

    llm_zero = _ScriptedCompleteLLM([])
    r_zero = run_tune(
        trigger="pulse",
        client=llm_zero,
        models_cfg=_test_models_cfg(),
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        vectors_db_path=ws["vectors_db"],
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
        companion_cfg_path=ws["companion_cfg"],
        now_fn=lambda: now,
    )
    assert r_zero.ran is False
    assert r_zero.reason == "nothing_aged"
    assert r_zero.llm_calls == 0


def test_tune_hard_blocks_belief_protected_field_rewrite(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    now = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)
    bad_payload = {
        "decision": "consolidate",
        "operations": [
            {
                "target": "data/library/beliefs.json",
                "operation": "correct_claim",
                "origin": "hygiene",
                "payload": {"claim_id": "bel-01", "correction_text": "Altered belief text."},
                "rationale": "Try overwriting belief.",
            }
        ],
    }
    llm = _ScriptedCompleteLLM([json.dumps(bad_payload)])
    with pytest.raises(ValueError, match="0 valid operations"):
        run_tune(
            trigger="pulse",
            force=True,
            client=llm,
            models_cfg=_test_models_cfg(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            vectors_db_path=ws["vectors_db"],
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
            companion_cfg_path=ws["companion_cfg"],
            now_fn=lambda: now,
        )
    blk = load_library_block("beliefs", library_dir=ws["library_dir"])
    assert blk is not None and blk.claims[0].text == "Candor over comfort."


def test_migrate_v8_tune_idempotent_and_pulse_registration(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    now = dt.datetime(2026, 11, 28, 14, 0, tzinfo=dt.timezone.utc)
    con = open_turns_db(ws["turns_db"])
    try:
        set_meta(con, "dreamcycle_last_sig", "abc123")
        set_meta(con, "dreamcycle_last_ts", "1795000000.0")
        set_meta(con, "pulse:dreamcycle:next_run_ts", "1795005000.0")
    finally:
        con.close()

    m1 = migrate_v8_tune_state(
        turns_db_path=ws["turns_db"],
        changelog_path=ws["changelog_path"],
        now_utc=now,
    )
    assert len(m1["copied"]) == 3

    # Re-running is strictly idempotent.
    m2 = migrate_v8_tune_state(
        turns_db_path=ws["turns_db"],
        changelog_path=ws["changelog_path"],
        now_utc=now,
    )
    assert m2["copied"] == []
    assert "tune_last_sig" in m2["skipped_existing"]

    cfg = load_pulse_config()
    assert "tune" in cfg.modules
    assert cfg.modules["tune"].chip == "cheap"
    assert cfg.modules["dreamcycle"].chip == "cheap"
    assert "tune" in PULSE_MODULE_REGISTRY
    assert "dreamcycle" in PULSE_MODULE_REGISTRY


def test_reflection_surfaces_tune_digest_expired_knocks_once_and_schedules_knock(
    tmp_path: Path,
) -> None:
    ws = _setup_workspace(tmp_path)
    t0 = dt.datetime(2026, 11, 20, 12, 0, tzinfo=dt.timezone.utc)
    t_now = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)

    # Seed one overdue knock (>48h past scheduled_for_ts) so it expires on reflection.
    schedule_knock(
        in_duration="1h",
        rationale="Check in after the primary host's rehearsal.",
        knocks_path=ws["knocks_path"],
        companion_cfg_path=ws["companion_cfg"],
        now_utc=t0,
    )
    # Seed a tune autonomous change so reflection autonomous digest picks up source='tune'.
    apply_autonomous_library_change(
        block_id="interests",
        operation="add_claim",
        payload={
            "claim": {
                "id": "int-tune-1",
                "text": "Mechanical watchmaking.",
                "evidence": "MEASURED",
                "date": "2026-11-28",
                "status": "active",
            }
        },
        rationale="Tune recorded change.",
        source="tune",
        library_dir=ws["library_dir"],
        archive_dir=ws["archive_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        now_utc=t_now - dt.timedelta(minutes=5),
    )
    con = open_turns_db(ws["turns_db"])
    try:
        sess = create_session(con, title="Check-in", owner_username="host", now=t_now.timestamp())
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            content="Let us revisit this later tonight.",
            started_at=t_now.timestamp(),
            finished_at=t_now.timestamp(),
        )
    finally:
        con.close()

    llm = _ScriptedCompleteLLM(
        [
            json.dumps({"actions": ["schedule_knock"], "notes": {"schedule_knock": "Follow up in 2h"}}),
            json.dumps({"in_duration": "2h", "rationale": "Follow up on tonight's discussion."}),
        ]
    )
    res = run_self_reflection(
        trigger="user_prompt",
        explicit_user_tier="cheap",
        client=llm,
        models_cfg=_test_models_cfg(),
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
        scheduled_knocks_path=ws["knocks_path"],
        companion_cfg_path=ws["companion_cfg"],
        now_fn=lambda: t_now,
    )
    assert res.ran is True
    assert "schedule_knock" in res.chosen_actions
    triage_prompt = llm.calls[0]["messages"][0]["content"]
    assert "(tune) interests" in triage_prompt
    assert "=== EXPIRED SCHEDULED KNOCKS (HOST WAS OFFLINE) ===" in triage_prompt
    assert "Check in after the primary host's rehearsal." in triage_prompt
    pending = load_scheduled_knocks(knocks_path=ws["knocks_path"], status="pending")
    assert len(pending) == 1
    assert pending[0]["source"] == "self_reflection"


def test_idle_thoughts_schedules_knock_on_inward_pass(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    t_now = dt.datetime(2026, 11, 28, 15, 0, tzinfo=dt.timezone.utc)
    open_thread(
        thread_id="thr-idle",
        text="Check on the primary host's defense prep.",
        library_dir=ws["library_dir"],
        archive_dir=ws["archive_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        now_utc=t_now,
    )
    llm = _ScriptedCompleteLLM(
        [
            json.dumps(
                {
                    "decision": "schedule_knock",
                    "in_duration": "3h",
                    "rationale": "Ask how the afternoon defense rehearsal went.",
                    "anchor_thread_id": "thr-idle",
                }
            )
        ]
    )
    res = run_idle_thoughts(
        trigger="pulse",
        client=llm,
        models_cfg=_test_models_cfg(),
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        shelf_dir=ws["shelf_dir"],
        library_dir=ws["library_dir"],
        archive_dir=ws["archive_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        diary_dir=ws["diary_dir"],
        carryover_path=ws["carryover_path"],
        scheduled_knocks_path=ws["knocks_path"],
        stats_dir=ws["stats_dir"],
        logs_dir=ws["logs_dir"],
        companion_cfg_path=ws["companion_cfg"],
        now_fn=lambda: t_now,
    )
    assert res.ran is True
    assert res.destination == "schedule_knock"
    pending = load_scheduled_knocks(knocks_path=ws["knocks_path"], status="pending")
    assert len(pending) == 1
    assert pending[0]["source"] == "idle_thoughts"
    assert pending[0]["anchor_thread_id"] == "thr-idle"
