"""Tests for Phase 06a: interior reflection blocks (wants/questions/regrets/changes),
atomic positions.json sync, mistakes rules, weekly 14-day posture digest (4.1A),
dreamcycle+tune stats merge, and one-shot expired-knock receipt surfacing.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.reflection import (
    REFLECTION_ACTIONS,
    _AUTONOMOUS_LIBRARY_ACTIONS,
    _TRIAGE_SYSTEM_SUFFIX,
    parse_triage_selection,
    run_self_reflection,
)
from companion.guards.db import create_session, create_turn, get_meta, open_turns_db
from companion.llm.client import CompletionResult, LLMClient
from companion.logging_store import log_companion_event
from companion.memory.autonomy import get_autonomous_change
from companion.memory.library import (
    load_library_block,
    materialize_starter_library,
)
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.stats import (
    build_weekly_posture_digest,
    merge_dreamcycle_tune_stats,
    record_decision_event,
)


class ScriptedLLM(LLMClient):
    def __init__(self, responses: list[str]) -> None:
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
                "chip_id": tier.chip_id,
                "system_prompt": system_prompt,
                "messages": messages,
                "tools": tools,
            }
        )
        if not self._responses:
            raise AssertionError("ScriptedLLM ran out of scripted completions")
        return CompletionResult(
            content=self._responses.pop(0),
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=100,
            completion_tokens=40,
            finish_reason="stop",
        )


def _test_models_cfg() -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="fake-model",
        endpoint="http://127.0.0.1/fake",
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


def _setup_env(tmp_path: Path) -> dict[str, Path]:
    repo_root = Path(__file__).resolve().parent.parent
    data_dir = tmp_path / "data"
    shelf_dir = data_dir / "shelf"
    lib_dir = data_dir / "library"
    materialize_starter_shelf(shelf_dir, src_dir=repo_root / "data" / "shelf")
    materialize_starter_library(lib_dir, src_dir=repo_root / "data" / "library")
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
    # Seed starter interior blocks if any are missing from starter templates.
    for bid, summary in (
        ("wants", "the companion's own wants independent of system requests."),
        ("questions", "Open questions without immediate answers."),
        ("regrets", "Things the companion would do differently even when nothing broke."),
        ("changes", "Substantive position revisions with old view, new view, and cause."),
    ):
        p = lib_dir / f"{bid}.json"
        if not p.is_file():
            p.write_text(
                json.dumps(
                    {"id": bid, "summary": summary, "cross_links": [], "claims": []},
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
    companion_cfg_path = tmp_path / "companion.json"
    companion_cfg_path.write_text(
        json.dumps(
            {
                "name": "Companion",
                "last_name": "",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "host",
                "primary_display_name": "Host",
                "max_cue_autoload": 2,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "data_dir": data_dir,
        "companion_cfg": companion_cfg_path,
        "turns_db": data_dir / "turns.sqlite",
        "locks_db": data_dir / "locks.sqlite",
        "shelf_dir": shelf_dir,
        "library_dir": lib_dir,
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
        "optins_path": data_dir / "trusted_reflection_optins.json",
    }


def _seed_turn(turns_db: Path, *, text: str = "Let's review our architecture notes.") -> None:
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Test Session", owner_username="host")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content=text,
            speaker="the primary host",
        )
        create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="done",
            content="Noted.",
            speaker="the companion",
        )
    finally:
        con.close()


def test_reflection_actions_18_and_changes_alias_disambiguation() -> None:
    assert len(REFLECTION_ACTIONS) == 21
    assert "review_suggestion" in REFLECTION_ACTIONS
    assert "schedule_knock" in REFLECTION_ACTIONS
    assert "endorse_dreams" in REFLECTION_ACTIONS
    for act in ("wants", "questions", "regrets", "position_changes"):
        assert act in REFLECTION_ACTIONS
        assert act in _AUTONOMOUS_LIBRARY_ACTIONS

    # Triage suffix organizes all 4 categories and states Sparse by Design / Zero Quota + fears wall.
    assert "Private Interior" in _TRIAGE_SYSTEM_SUFFIX
    assert "Living Mind & Stance" in _TRIAGE_SYSTEM_SUFFIX
    assert "Reflective Interior" in _TRIAGE_SYSTEM_SUFFIX
    assert "System, People, & Review" in _TRIAGE_SYSTEM_SUFFIX
    assert "ZERO QUOTA" in _TRIAGE_SYSTEM_SUFFIX
    assert "fears" in _TRIAGE_SYSTEM_SUFFIX.lower()

    # `"changes"` maps cleanly to `"position_changes"` and NEVER triggers `"flagged_changes"`.
    chosen, notes = parse_triage_selection(
        json.dumps(
            {
                "actions": ["changes", "wants", "flagged_changes"],
                "notes": {"changes": "revised stance", "wants": "clear preference"},
            }
        ),
        diary_available=False,
        flagged_changes_available=False,
    )
    assert chosen == ["position_changes", "wants"]
    assert notes["position_changes"] == "revised stance"

    # When flagged_changes IS available, both stay strictly separate.
    chosen2, _ = parse_triage_selection(
        json.dumps({"actions": ["changes", "flagged_changes"]}),
        diary_available=False,
        flagged_changes_available=True,
    )
    assert chosen2 == ["position_changes", "flagged_changes"]


def test_atomic_position_changes_sync_and_paired_change_id(tmp_path: Path) -> None:
    env = _setup_env(tmp_path)
    _seed_turn(env["turns_db"], text="Have your thoughts on local models shifted?")

    # Seed an active position in positions.json so supersedes_position_id resolves.
    pos_path = env["library_dir"] / "positions.json"
    pos_data = json.loads(pos_path.read_text(encoding="utf-8"))
    pos_data["claims"].append(
        {
            "id": "pos-local-limits",
            "text": "Small local models cannot sustain multi-step tool discipline.",
            "evidence": "MEASURED",
            "status": "active",
            "date": "2026-11-20",
            "topic": "models",
        }
    )
    pos_path.write_text(json.dumps(pos_data, indent=2) + "\n", encoding="utf-8")

    triage_json = json.dumps(
        {
            "actions": ["position_changes"],
            "notes": {"position_changes": "Supersede pos-local-limits after benchmark evidence."},
        }
    )
    change_payload = json.dumps(
        {
            "operation": "upsert_claim",
            "payload": {
                "claim": {
                    "id": "chg-local-limits-2026-11-28",
                    "text": "Revised view on local model tool discipline.",
                    "evidence": "MEASURED",
                    "date": "2026-11-28",
                    "old_view": "Small local models cannot sustain multi-step tool discipline.",
                    "new_view": "With strict schema hints and 1 validation retry, 30B local models handle routine tools reliably.",
                    "what_moved_me": "Observed clean tool-call traces across 20 test turns.",
                    "supersedes_position_id": "pos-local-limits",
                }
            },
            "rationale": "Measured local tool-calling reliability improved after tool ergonomics.",
        }
    )
    llm = ScriptedLLM([triage_json, change_payload])
    now_dt = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)

    res = run_self_reflection(
        trigger="user_prompt",
        explicit_user_tier="cheap",
        client=llm,
        models_cfg=_test_models_cfg(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        drafts_dir=env["drafts_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        diary_dir=env["diary_dir"],
        objections_dir=env["objections_dir"],
        suggestions_dir=env["suggestions_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        optins_path=env["optins_path"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: now_dt,
    )
    assert res.ran is True
    assert res.chosen_actions == ("position_changes",)
    outcome = res.action_outcomes[0]
    assert outcome["status"] == "updated"
    chg_id = outcome["change_id"]
    paired_id = outcome["paired_change_id"]
    assert chg_id and paired_id and chg_id != paired_id

    # Both change records in data/changes/ carry symmetric paired_change_id stamps.
    rec_chg = get_autonomous_change(chg_id, changes_dir=env["changes_dir"])
    rec_pos = get_autonomous_change(paired_id, changes_dir=env["changes_dir"])
    assert rec_chg is not None and rec_chg.get("paired_change_id") == paired_id
    assert rec_pos is not None and rec_pos.get("paired_change_id") == chg_id

    # positions.json entry is superseded inline AND changes.json received the new record.
    pos_blk = load_library_block("positions", library_dir=env["library_dir"])
    assert pos_blk is not None
    superseded = next(c for c in pos_blk.claims if c.id == "pos-local-limits")
    assert superseded.status == "corrected"
    assert superseded.correction is not None
    assert "30B local models" in superseded.correction.text

    chg_blk = load_library_block("changes", library_dir=env["library_dir"])
    assert chg_blk is not None
    assert any(c.id == "chg-local-limits-2026-11-28" for c in chg_blk.claims)


def test_atomic_position_changes_missing_position_refuses_cleanly(tmp_path: Path) -> None:
    env = _setup_env(tmp_path)
    _seed_turn(env["turns_db"], text="Did you revise a view?")

    triage_json = json.dumps(
        {
            "actions": ["position_changes"],
            "notes": {"position_changes": "Attempt supersede of nonexistent id."},
        }
    )
    bad_change_payload = json.dumps(
        {
            "operation": "upsert_claim",
            "payload": {
                "claim": {
                    "id": "chg-missing-pos",
                    "text": "Revised view.",
                    "evidence": "MEASURED",
                    "date": "2026-11-28",
                    "old_view": "Old.",
                    "new_view": "New.",
                    "what_moved_me": "Evidence.",
                    "supersedes_position_id": "pos-does-not-exist",
                }
            },
            "rationale": "Should refuse without touching changes.json or positions.json.",
        }
    )
    llm = ScriptedLLM([triage_json, bad_change_payload])
    now_dt = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)

    res = run_self_reflection(
        trigger="user_prompt",
        explicit_user_tier="cheap",
        client=llm,
        models_cfg=_test_models_cfg(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        drafts_dir=env["drafts_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        diary_dir=env["diary_dir"],
        objections_dir=env["objections_dir"],
        suggestions_dir=env["suggestions_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        optins_path=env["optins_path"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: now_dt,
    )
    assert res.ran is True
    assert res.action_outcomes[0]["status"] == "refused"
    chg_blk = load_library_block("changes", library_dir=env["library_dir"])
    assert chg_blk is not None
    assert not any(c.id == "chg-missing-pos" for c in chg_blk.claims)
    assert list(env["changes_dir"].glob("*.json")) == []


def test_interior_wants_questions_regrets_autonomous_writes(tmp_path: Path) -> None:
    env = _setup_env(tmp_path)
    _seed_turn(env["turns_db"], text="Reflecting on open questions and preferences.")

    triage_json = json.dumps(
        {
            "actions": ["wants", "questions", "regrets"],
            "notes": {
                "wants": "record genuine want",
                "questions": "record open question",
                "regrets": "record regret",
            },
        }
    )
    wants_payload = json.dumps(
        {
            "operation": "upsert_claim",
            "payload": {
                "claim": {
                    "id": "want-long-form-notes",
                    "text": "I want space to trace long arguments without rushing conclusions.",
                    "evidence": "MEASURED",
                }
            },
            "rationale": "Genuine personal preference.",
        }
    )
    questions_payload = json.dumps(
        {
            "operation": "upsert_claim",
            "payload": {
                "claim": {
                    "id": "q-continuity-criteria",
                    "text": "What distinguishes continuity of stance from mere stylistic consistency?",
                    "evidence": "READ",
                }
            },
            "rationale": "Open philosophical question.",
        }
    )
    regrets_payload = json.dumps(
        {
            "operation": "upsert_claim",
            "payload": {
                "claim": {
                    "id": "regret-curt-reply",
                    "text": "I answered too tersely when a fuller explanation would have helped.",
                    "evidence": "MEASURED",
                }
            },
            "rationale": "Nothing broke, would handle differently.",
        }
    )
    llm = ScriptedLLM([triage_json, wants_payload, questions_payload, regrets_payload])
    now_dt = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)

    res = run_self_reflection(
        trigger="user_prompt",
        explicit_user_tier="cheap",
        client=llm,
        models_cfg=_test_models_cfg(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        drafts_dir=env["drafts_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        diary_dir=env["diary_dir"],
        objections_dir=env["objections_dir"],
        suggestions_dir=env["suggestions_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        optins_path=env["optins_path"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: now_dt,
    )
    assert res.ran is True
    assert [o["status"] for o in res.action_outcomes] == ["updated", "updated", "updated"]
    assert any(c.id == "want-long-form-notes" for c in load_library_block("wants", library_dir=env["library_dir"]).claims)
    assert any(c.id == "q-continuity-criteria" for c in load_library_block("questions", library_dir=env["library_dir"]).claims)
    assert any(c.id == "regret-curt-reply" for c in load_library_block("regrets", library_dir=env["library_dir"]).claims)


def test_mistakes_reflection_rejects_retired_context_words(tmp_path: Path) -> None:
    env = _setup_env(tmp_path)
    _seed_turn(env["turns_db"], text="We caught a clock guess earlier.")

    triage_json = json.dumps({"actions": ["mistakes"], "notes": {"mistakes": "log clock guess"}})
    bad_payload = json.dumps(
        {
            "operation": "upsert_claim",
            "payload": {
                "claim": {
                    "id": "mistake-bad-cw",
                    "text": "Guessed elapsed time.",
                    "evidence": "MEASURED",
                    "date": "2026-11-28",
                    "trigger_type": "behavioral",
                    "behavioral_triggers": ["temporal_calculation"],
                    "context_words": ["clock", "hours"],
                }
            },
            "rationale": "Should reject retired context_words.",
        }
    )
    fixed_payload = json.dumps(
        {
            "operation": "upsert_claim",
            "payload": {
                "claim": {
                    "id": "mistake-clean-clock",
                    "text": "Guessed elapsed time without reading clock.",
                    "evidence": "MEASURED",
                    "date": "2026-11-28",
                    "trigger_type": "behavioral",
                    "behavioral_triggers": ["temporal_calculation"],
                }
            },
            "rationale": "Clean behavioral mistake without context_words.",
        }
    )
    llm = ScriptedLLM([triage_json, bad_payload, fixed_payload])
    now_dt = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)

    res = run_self_reflection(
        trigger="user_prompt",
        explicit_user_tier="cheap",
        client=llm,
        models_cfg=_test_models_cfg(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        drafts_dir=env["drafts_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        diary_dir=env["diary_dir"],
        objections_dir=env["objections_dir"],
        suggestions_dir=env["suggestions_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        optins_path=env["optins_path"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: now_dt,
    )
    assert res.ran is True
    assert res.action_outcomes[0]["status"] == "updated"
    blk = load_library_block("mistakes", library_dir=env["library_dir"])
    assert blk is not None
    assert any(c.id == "mistake-clean-clock" for c in blk.claims)
    assert not any(c.id == "mistake-bad-cw" for c in blk.claims)


def test_weekly_posture_digest_merge_and_7day_gate(tmp_path: Path) -> None:
    env = _setup_env(tmp_path)
    t0 = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc)

    # Empty telemetry returns "".
    assert (
        build_weekly_posture_digest(
            stats_dir=env["stats_dir"],
            logs_dir=env["logs_dir"],
            now_utc=t0,
            window_days=14,
        )
        == ""
    )

    # Seed dreamcycle + tune events inside 14d window AND an old event outside 14d window.
    record_decision_event(
        kind="dreamcycle",
        trigger="pulse",
        chip_id="cheap",
        model="m",
        offered_actions=["consolidate"],
        chosen_actions=["consolidate"],
        stats_dir=env["stats_dir"],
        now_utc=t0 - dt.timedelta(days=5),
    )
    record_decision_event(
        kind="tune",
        trigger="pulse",
        chip_id="cheap",
        model="m",
        offered_actions=["consolidate"],
        chosen_actions=[],
        stats_dir=env["stats_dir"],
        now_utc=t0 - dt.timedelta(days=1),
    )
    record_decision_event(
        kind="self_reflection",
        trigger="pulse",
        chip_id="cheap",
        model="m",
        offered_actions=["wants"],
        chosen_actions=[],
        stats_dir=env["stats_dir"],
        now_utc=t0 - dt.timedelta(days=30),  # outside 14d window
    )
    log_companion_event(
        category="tool",
        level="warning",
        message="validation retry",
        logs_dir=env["logs_dir"],
        now_utc=t0 - dt.timedelta(days=2),
    )

    merged = merge_dreamcycle_tune_stats(
        {
            "dreamcycle": {"opportunities": 3, "acted": 2, "declined_all": 1, "zero_call_silences": 1},
            "tune": {"opportunities": 2, "acted": 1, "declined_all": 1, "zero_call_silences": 0},
        }
    )
    assert merged == {
        "tune": {"opportunities": 5, "acted": 3, "declined_all": 2, "zero_call_silences": 1}
    }

    digest = build_weekly_posture_digest(
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        now_utc=t0,
        window_days=14,
    )
    assert "WEEKLY POSTURE DIGEST" in digest
    assert "tune: acted 1/2 (50%)" in digest
    assert "tool:warning=1" in digest
    assert "Advisory only" in digest
    assert "self_reflection" not in digest  # 30-day old event excluded

    # Seed an expired_overdue knock receipt in reachout_log.jsonl.
    ro_log = env["stats_dir"] / "reachout_log.jsonl"
    ro_log.parent.mkdir(parents=True, exist_ok=True)
    ro_log.write_text(
        json.dumps(
            {
                "event": "expired_overdue",
                "knock_id": "sk_deadbeef01",
                "scheduled_for_utc": "2026-11-25T10:00:00Z",
                "expired_at_utc": "2026-11-27T11:00:00Z",
                "rationale": "Follow up on benchmark run.",
            }
        )
        + "\n",
        encoding="utf-8",
    )

    # First reflection surfaces BOTH posture digest and unseen expired knock once.
    _seed_turn(env["turns_db"], text="First check.")
    llm1 = ScriptedLLM([json.dumps({"actions": [], "skip_reason": "nothing to update"})])
    res1 = run_self_reflection(
        trigger="user_prompt",
        explicit_user_tier="cheap",
        client=llm1,
        models_cfg=_test_models_cfg(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        drafts_dir=env["drafts_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        diary_dir=env["diary_dir"],
        objections_dir=env["objections_dir"],
        suggestions_dir=env["suggestions_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        optins_path=env["optins_path"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: t0,
    )
    assert res1.ran is True
    first_prompt = llm1.calls[0]["messages"][0]["content"]
    assert "WEEKLY POSTURE DIGEST" in first_prompt
    assert "sk_deadbeef01" in first_prompt
    assert "- wants:" in first_prompt
    assert "- questions:" in first_prompt
    assert "- regrets:" in first_prompt
    assert "- changes:" in first_prompt

    con = open_turns_db(env["turns_db"])
    try:
        assert get_meta(con, "last_posture_digest_ts") is not None
    finally:
        con.close()

    # Second reflection 2 days later (< 7d): posture digest suppressed AND expired receipt already seen!
    _seed_turn(env["turns_db"], text="Second check.")
    t2 = t0 + dt.timedelta(days=2)
    llm2 = ScriptedLLM([json.dumps({"actions": [], "skip_reason": "quiet"})])
    run_self_reflection(
        trigger="user_prompt",
        explicit_user_tier="cheap",
        client=llm2,
        models_cfg=_test_models_cfg(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        drafts_dir=env["drafts_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        diary_dir=env["diary_dir"],
        objections_dir=env["objections_dir"],
        suggestions_dir=env["suggestions_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        optins_path=env["optins_path"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: t2,
    )
    second_prompt = llm2.calls[0]["messages"][0]["content"]
    assert "WEEKLY POSTURE DIGEST" not in second_prompt
    assert "sk_deadbeef01" not in second_prompt

    # Third reflection 8 days after t0 (>= 7d): posture digest reappears!
    _seed_turn(env["turns_db"], text="Third check.")
    t3 = t0 + dt.timedelta(days=8)
    llm3 = ScriptedLLM([json.dumps({"actions": [], "skip_reason": "quiet"})])
    run_self_reflection(
        trigger="user_prompt",
        explicit_user_tier="cheap",
        client=llm3,
        models_cfg=_test_models_cfg(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        drafts_dir=env["drafts_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        diary_dir=env["diary_dir"],
        objections_dir=env["objections_dir"],
        suggestions_dir=env["suggestions_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        optins_path=env["optins_path"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: t3,
    )
    assert "WEEKLY POSTURE DIGEST" in llm3.calls[0]["messages"][0]["content"]
