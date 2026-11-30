"""Tests for Phase 09c: Provenance-Backed External Reading Reach-Out (5C-2) & Unattended UI Badge."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from django.template.loader import render_to_string

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.reachout import (
    REACHOUT_EXTERNAL_LEASE_KEY,
    VALID_GROUNDS_TYPES,
    load_reachout_config,
    run_reachout_knock,
)
from companion.guards.db import get_active_suppression, get_turn, open_locks_db, open_turns_db
from companion.llm.client import CompletionResult
from companion.memory.changelog import _sanitize_config_snapshot
from companion.memory.library import materialize_starter_library
from companion.memory.reading_log import list_share_worthy_readings, record_reading_entry
from companion.memory.shelf import materialize_starter_shelf

_REPO_ROOT = Path(__file__).resolve().parent.parent


class _CaptureLLM:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: Any = None,
    ) -> CompletionResult:
        self.calls.append({"system_prompt": system_prompt, "messages": messages})
        body = (
            self._responses.pop(0)
            if self._responses
            else '{"decision": "silence", "skip_reason": "empty"}'
        )
        return CompletionResult(
            content=body,
            tool_calls=(),
            chip_id="cheap",
            model="test-cheap",
            endpoint="http://localhost:1",
            prompt_tokens=110,
            completion_tokens=60,
            finish_reason="stop",
        )


def _models_cfg() -> ModelsConfig:
    tier = ModelTierConfig(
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
        tiers={"cheap": tier},
    )


def _setup_env(tmp_path: Path, *, external_enabled: bool = True) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    shelf_dir = materialize_starter_shelf(
        data_dir / "shelf",
        src_dir=_REPO_ROOT / "data" / "shelf",
    )
    lib_dir = materialize_starter_library(
        data_dir / "library",
        src_dir=_REPO_ROOT / "data" / "library",
    )
    for sub in ("db", "archive", "backups", "changes", "diary", "stats", "logs", "switches"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)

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
    ro_cfg = tmp_path / "reachout.json"
    ro_cfg.write_text(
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
                "external_reading_enabled": external_enabled,
                "external_min_cooldown": "24h",
                "chip": "cheap",
            }
        ),
        encoding="utf-8",
    )
    return {
        "data_dir": data_dir,
        "shelf_dir": shelf_dir,
        "lib_dir": lib_dir,
        "archive_dir": data_dir / "archive",
        "backups_dir": data_dir / "backups",
        "changes_dir": data_dir / "changes",
        "stats_dir": data_dir / "stats",
        "logs_dir": data_dir / "logs",
        "turns_db": data_dir / "db" / "turns.sqlite",
        "locks_db": data_dir / "db" / "locks.sqlite",
        "comp_cfg": comp_cfg,
        "ro_cfg": ro_cfg,
    }


def test_reachout_config_default_fail_closed_and_changelog_snapshot() -> None:
    assert "external_reading" in VALID_GROUNDS_TYPES
    cfg = load_reachout_config()
    assert cfg.external_reading_enabled is False
    assert cfg.external_min_cooldown == "24h"
    assert cfg.external_min_cooldown_seconds == 86400

    snap = _sanitize_config_snapshot(
        "reachout.json",
        {"enabled": True, "external_reading_enabled": True, "external_min_cooldown": "48h"},
    )
    assert snap["external_reading_enabled"] is True
    assert snap["external_min_cooldown"] == "48h"
    assert snap["scheduled_knocks_enabled"] is True


def test_reachout_external_reading_fail_closed_when_disabled(tmp_path: Path) -> None:
    env = _setup_env(tmp_path, external_enabled=False)
    now = dt.datetime(2026, 12, 15, 16, 0, tzinfo=dt.timezone.utc)

    rec = record_reading_entry(
        source_url="https://publicdomainreview.org/essay/disabled-check",
        title="Disabled Check",
        summary="Should not be injected while external_reading_enabled=false.",
        share_worthy=True,
        origin="permanence_unattended",
        human_reviewed=False,
        library_dir=env["lib_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        now_utc=now - dt.timedelta(hours=2),
    )
    claim_id = str(rec["entry_id"])

    # No sessions/threads/carryover and external_reading_enabled=False -> no_material (0 LLM calls)
    llm_idle = _CaptureLLM([])
    res_empty = run_reachout_knock(
        trigger="pulse",
        client=llm_idle,
        models_cfg=_models_cfg(),
        reachout_cfg_path=env["ro_cfg"],
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["lib_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        companion_cfg_path=env["comp_cfg"],
        now_fn=lambda: now,
        idle_seconds_fn=lambda: 60.0,
    )
    assert res_empty.reason == "no_material"
    assert len(llm_idle.calls) == 0

    # Even with an active session, attempting grounds_type=external_reading when disabled is refused
    tcon = open_turns_db(env["turns_db"])
    try:
        from companion.guards.db import create_session, create_turn

        sess = create_session(tcon, title="Check", owner_username="host", now=now.timestamp() - 7200)
        create_turn(
            tcon,
            session_id=sess["session_id"],
            role="user",
            speaker="Host",
            status="done",
            content="Earlier chat.",
            started_at=now.timestamp() - 7200,
            finished_at=now.timestamp() - 7200,
            created_at_utc=(now - dt.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ"),
        )
    finally:
        tcon.close()

    llm_try = _CaptureLLM(
        [
            json.dumps(
                {
                    "decision": "reach_out",
                    "grounds_type": "external_reading",
                    "grounds_summary": "Trying while disabled.",
                    "delivery_mode": "continue_session",
                    "citations": [
                        {
                            "kind": "reading",
                            "claim_id": claim_id,
                            "source_url": "https://publicdomainreview.org/essay/disabled-check",
                        }
                    ],
                    "message": "Look at https://publicdomainreview.org/essay/disabled-check",
                    "emotion": "neutral",
                    "emotion_reasoning": "calm",
                    "close_threads": [],
                }
            )
        ]
    )
    res_refused = run_reachout_knock(
        trigger="pulse",
        client=llm_try,
        models_cfg=_models_cfg(),
        reachout_cfg_path=env["ro_cfg"],
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["lib_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        companion_cfg_path=env["comp_cfg"],
        now_fn=lambda: now,
        idle_seconds_fn=lambda: 60.0,
    )
    assert res_refused.reason == "refused_external_cooldown"
    assert "external_reading_enabled=false" in res_refused.skip_reason
    assert "<recalled_external_data" not in llm_try.calls[0]["messages"][0]["content"]


def test_reachout_external_reading_fences_and_unattended_badge(tmp_path: Path) -> None:
    """Verify `<recalled_external_data>` fencing, canonical URL enforcement, `initiative_meta`
    provenance stamping, 24h `reachout:external` cooldown, and `chat.html` unattended badge."""
    env = _setup_env(tmp_path, external_enabled=True)
    now = dt.datetime(2026, 12, 15, 16, 0, tzinfo=dt.timezone.utc)

    # Stale reading (>7d) should NOT be injected into EXTERNAL READING LEDGER
    record_reading_entry(
        source_url="https://example.org/old-essay",
        title="Old Essay",
        summary="Recorded 10 days ago.",
        share_worthy=True,
        origin="permanence_unattended",
        human_reviewed=False,
        library_dir=env["lib_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        now_utc=now - dt.timedelta(days=10),
    )

    rec = record_reading_entry(
        source_url="https://publicdomainreview.org/essay/clockwork-atlas",
        title="The Clockwork Atlas",
        summary="A 17th-century mechanical star chart preserved in Prague.",
        companion_take="The gears model precession without floating-point drift.",
        share_worthy=True,
        origin="permanence_unattended",
        human_reviewed=False,
        library_dir=env["lib_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        now_utc=now - dt.timedelta(hours=4),
    )
    claim_id = str(rec["entry_id"])
    canonical_url = "https://publicdomainreview.org/essay/clockwork-atlas"

    # 1. Missing canonical URL in message -> hard-refused!
    llm_missing_url = _CaptureLLM(
        [
            json.dumps(
                {
                    "decision": "reach_out",
                    "grounds_type": "external_reading",
                    "grounds_summary": "Found an essay about mechanical star charts.",
                    "delivery_mode": "new_session",
                    "new_session_title": "Clockwork Atlas",
                    "citations": [
                        {
                            "kind": "reading",
                            "claim_id": claim_id,
                            "source_url": canonical_url,
                            "note": "essay",
                        }
                    ],
                    "message": "I found an interesting mechanical star chart essay earlier.",
                    "emotion": "intrigued",
                    "emotion_reasoning": "curious",
                    "close_threads": [],
                }
            )
        ]
    )
    res_bad = run_reachout_knock(
        trigger="pulse",
        client=llm_missing_url,
        models_cfg=_models_cfg(),
        reachout_cfg_path=env["ro_cfg"],
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["lib_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        companion_cfg_path=env["comp_cfg"],
        now_fn=lambda: now,
        idle_seconds_fn=lambda: 60.0,
    )
    assert res_bad.reason == "refused_invalid_citation"
    # Verify prompt wrapped external reading inside `<recalled_external_data` fence & excluded >7d entry!
    prompt_text = llm_missing_url.calls[0]["messages"][0]["content"]
    assert "<recalled_external_data" in prompt_text
    assert canonical_url in prompt_text
    assert "https://example.org/old-essay" not in prompt_text

    # 1b. Fabricated claim_id or mismatched source_url -> hard-refused!
    llm_fake_cite = _CaptureLLM(
        [
            json.dumps(
                {
                    "decision": "reach_out",
                    "grounds_type": "external_reading",
                    "grounds_summary": "Trying a fabricated reading citation.",
                    "delivery_mode": "new_session",
                    "new_session_title": "Fake",
                    "citations": [
                        {
                            "kind": "reading",
                            "claim_id": "read-nonexistent",
                            "source_url": canonical_url,
                        }
                    ],
                    "message": f"Check {canonical_url}",
                    "emotion": "intrigued",
                    "emotion_reasoning": "curious",
                    "close_threads": [],
                }
            )
        ]
    )
    res_fake = run_reachout_knock(
        trigger="pulse",
        client=llm_fake_cite,
        models_cfg=_models_cfg(),
        reachout_cfg_path=env["ro_cfg"],
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["lib_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        companion_cfg_path=env["comp_cfg"],
        now_fn=lambda: now,
        idle_seconds_fn=lambda: 60.0,
    )
    assert res_fake.reason == "refused_invalid_citation"

    # 2. Valid message including canonical URL verbatim -> delivered, marked shared, 24h lease set!
    llm_ok = _CaptureLLM(
        [
            json.dumps(
                {
                    "decision": "reach_out",
                    "grounds_type": "external_reading",
                    "grounds_summary": "Mechanical precession essay matches our earlier talk.",
                    "delivery_mode": "new_session",
                    "new_session_title": "Clockwork Atlas",
                    "citations": [
                        {
                            "kind": "reading",
                            "claim_id": claim_id,
                            "source_url": canonical_url,
                            "note": "essay",
                        }
                    ],
                    "message": f"I was reading {canonical_url} during my quiet cycle and wanted to show you this.",
                    "emotion": "intrigued",
                    "emotion_reasoning": "genuinely interesting",
                    "close_threads": [],
                }
            )
        ]
    )
    res_ok = run_reachout_knock(
        trigger="pulse",
        client=llm_ok,
        models_cfg=_models_cfg(),
        reachout_cfg_path=env["ro_cfg"],
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["lib_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        companion_cfg_path=env["comp_cfg"],
        now_fn=lambda: now,
        idle_seconds_fn=lambda: 60.0,
    )
    assert res_ok.reason == "reached_out"
    assert res_ok.turn_id is not None

    tcon = open_turns_db(env["turns_db"])
    try:
        turn_row = get_turn(tcon, res_ok.turn_id)
        assert turn_row is not None
        init_meta = json.loads(turn_row["initiative_meta"])
        assert init_meta["external_origin"] == "permanence_unattended"
        assert init_meta["external_domain"] == "publicdomainreview.org"
        assert init_meta["external_human_reviewed"] is False
        assert init_meta["external_source_url"] == canonical_url
    finally:
        tcon.close()

    # Marked shared on disk & 24h suppression lease set!
    remaining_unshared = list_share_worthy_readings(
        library_dir=env["lib_dir"], unshared_only=True
    )
    assert all(str(r.get("claim_id") or r.get("id")) != claim_id for r in remaining_unshared)

    lcon = open_locks_db(env["locks_db"])
    try:
        lease = get_active_suppression(
            lcon, REACHOUT_EXTERNAL_LEASE_KEY, now=now.timestamp() + 60.0
        )
        assert lease is not None
        assert lease["remaining_s"] > 80000
    finally:
        lcon.close()

    # 3. Second external reach-out within 24h -> refused_external_cooldown!
    rec2 = record_reading_entry(
        source_url="https://aeon.co/essays/second-find",
        title="Second Find",
        summary="Another interesting essay.",
        share_worthy=True,
        origin="permanence_unattended",
        human_reviewed=False,
        library_dir=env["lib_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        now_utc=now + dt.timedelta(hours=1),
    )
    cid2 = str(rec2["entry_id"])
    llm_cd = _CaptureLLM(
        [
            json.dumps(
                {
                    "decision": "reach_out",
                    "grounds_type": "external_reading",
                    "grounds_summary": "Trying again too soon.",
                    "delivery_mode": "continue_session",
                    "citations": [
                        {
                            "kind": "reading",
                            "claim_id": cid2,
                            "source_url": "https://aeon.co/essays/second-find",
                        }
                    ],
                    "message": "Read https://aeon.co/essays/second-find right after.",
                    "emotion": "neutral",
                    "emotion_reasoning": "calm",
                    "close_threads": [],
                }
            )
        ]
    )
    res_cd = run_reachout_knock(
        trigger="pulse",
        client=llm_cd,
        models_cfg=_models_cfg(),
        reachout_cfg_path=env["ro_cfg"],
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["lib_dir"],
        archive_dir=env["archive_dir"],
        backups_dir=env["backups_dir"],
        changes_dir=env["changes_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        companion_cfg_path=env["comp_cfg"],
        now_fn=lambda: now + dt.timedelta(hours=2),
        idle_seconds_fn=lambda: 60.0,
    )
    assert res_cd.reason == "refused_external_cooldown"
    assert "<recalled_external_data" not in llm_cd.calls[0]["messages"][0]["content"]

    # 4. Render `chat.html` and assert domain chip, unattended badge, & separated source quote block!
    ctx_base = {
        "companion_name": "Companion",
        "portrait_scale": 1,
        "portrait_state": "intrigued",
        "speaker_username": "host",
        "speaker_display_name": "the primary host",
        "is_primary_user": True,
        "active_session": {"session_id": res_ok.session_id, "title": "Clockwork Atlas"},
        "sessions": [{"session_id": res_ok.session_id, "title": "Clockwork Atlas"}],
        "selected_tier": "cheap",
        "selected_mode": "chat",
        "tier_groups": [],
        "outbound_is_enabled": False,
        "pending_draft_count": 0,
        "unreviewed_change_count": 0,
        "open_objection_count": 0,
        "open_suggestion_count": 0,
        "unread_reachout_sessions": set(),
        "shelf_token_estimate": 100,
        "shelf_token_cap": 4500,
        "shelf_over_cap": False,
        "server_now_ts": now.timestamp(),
    }
    rendered = render_to_string(
        "companion/chat.html",
        {
            **ctx_base,
            "turns": [
                {
                    "turn_id": res_ok.turn_id,
                    "role": "assistant",
                    "status": "done",
                    "speaker": "the companion",
                    "content": f"I was reading {canonical_url}",
                    "shadow_note": "sharing find",
                    "emotion": "intrigued",
                    "emotion_display": "intrigued",
                    "chip_id": "cheap",
                    "model": "test-cheap",
                    "created_at_utc": "2026-12-15T16:00:00Z",
                    "initiative": init_meta,
                }
            ],
        },
    )
    assert "publicdomainreview.org" in rendered
    assert "found unattended &middot; unreviewed" in rendered
    assert "external-source-quote" in rendered

    # When human_reviewed=True, unattended/unreviewed badge must NOT appear
    reviewed_meta = dict(init_meta)
    reviewed_meta["external_human_reviewed"] = True
    reviewed_meta["citations"] = [
        {**c, "human_reviewed": True} for c in init_meta["citations"]
    ]
    rendered_reviewed = render_to_string(
        "companion/chat.html",
        {
            **ctx_base,
            "turns": [
                {
                    "turn_id": res_ok.turn_id,
                    "role": "assistant",
                    "status": "done",
                    "speaker": "the companion",
                    "content": f"I was reading {canonical_url}",
                    "shadow_note": "sharing find",
                    "emotion": "intrigued",
                    "emotion_display": "intrigued",
                    "chip_id": "cheap",
                    "model": "test-cheap",
                    "created_at_utc": "2026-12-15T16:00:00Z",
                    "initiative": reviewed_meta,
                }
            ],
        },
    )
    assert "publicdomainreview.org" in rendered_reviewed
    assert "found unattended &middot; unreviewed" not in rendered_reviewed
