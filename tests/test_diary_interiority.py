"""Phase 05c tests: diary prompt interiority rebalance (`sug_f492ac6d062e`),
verbatim storage/seams preservation, anti-manufacture guard, concise backlog status
with all measured integers, byte-identical prompt across triggers, leading `<shadow>`
stripping, and privacy-safe `parse_error` vs deliberate `DECISION: SKIP` handling.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from companion.config import load_models_config
from companion.guards.db import (
    count_unrecorded_turns,
    create_session,
    create_turn,
    open_turns_db,
)
from companion.llm.client import CompletionResult, LLMClient, StreamChunk
from companion.memory.diary import (
    _DIARY_CONSIDERATION_SUFFIX,
    _build_backlog_status_section,
    _parse_diary_decision_strict,
    consider_diary_entry,
    read_recent_diary_entries,
)
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf


class _CaptureDiaryLLM(LLMClient):
    def __init__(self, responses: list[str]) -> None:
        super().__init__()
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def stream_chat(self, tier, *, system_prompt, messages, tools=None, max_tokens=None, temperature=None, tool_choice=None):
        yield StreamChunk("done", model=tier.model, endpoint=tier.endpoint, prompt_tokens=1, completion_tokens=1)

    def complete(self, tier, *, system_prompt, messages, tools=None, max_tokens=None, temperature=None, tool_choice=None):
        self.calls.append(
            {
                "tier": tier,
                "system_prompt": system_prompt,
                "messages": list(messages),
            }
        )
        content = self._responses.pop(0)
        return CompletionResult(
            content=content,
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=40,
            completion_tokens=20,
        )


def _setup_isolated_diary_env(tmp_path: Path) -> dict[str, Path]:
    repo_data = Path(__file__).resolve().parent.parent / "data"
    data_dir = tmp_path / "data"
    materialize_starter_shelf(data_dir / "shelf", src_dir=repo_data / "shelf")
    materialize_starter_library(data_dir / "library", src_dir=repo_data / "library")
    for sub in ("db", "diary", "archive", "stats", "logs", "switches"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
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
    turns_db = data_dir / "db" / "turns.sqlite"
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Evening Talk", owner_username="host")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            speaker="the primary host",
            content="Did anything stick with you tonight?",
            started_at=1796000000.0,
            finished_at=1796000000.0,
        )
        create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            speaker="the companion",
            content="A few things, yes.",
            started_at=1796000010.0,
            finished_at=1796000010.0,
        )
    finally:
        con.close()
    return {
        "data_dir": data_dir,
        "companion_cfg": companion_cfg_path,
        "turns_db": turns_db,
        "locks_db": data_dir / "db" / "locks.sqlite",
        "shelf_dir": data_dir / "shelf",
        "library_dir": data_dir / "library",
        "archive_dir": data_dir / "archive",
        "diary_dir": data_dir / "diary",
        "stats_dir": data_dir / "stats",
        "logs_dir": data_dir / "logs",
        "switches_dir": data_dir / "switches",
    }


def test_diary_prompt_rebalance_preserves_honest_storage_and_elevates_interiority() -> None:
    # 1. Exact verbatim honest storage & seams section preserved (`sug_f492ac6d062e` #4).
    verbatim_storage = (
        "Honest terms of storage and seams:\n"
        "- Entries are stored in Base64 on disk so reading them is a deliberate act rather than "
        "an accident, and the web UI shows only dates and entry counts. The primary host holds "
        "the machine and technically could decode the file; their boundary is choosing "
        "not to read it unless there is a serious operational or safety reason (for example, "
        "recovering corrupted data or debugging a broken scaffold).\n"
        "- Diary entries are never injected into normal chat automatically.\n"
        "- Any periodic pulse timer that brings this check to you runs on a randomized schedule "
        "configured by the host; what you decide when it arrives is entirely yours."
    )
    assert verbatim_storage in _DIARY_CONSIDERATION_SUFFIX

    # 2. Dedicated "What this space is for:" section appears ABOVE "Decision rules:".
    space_idx = _DIARY_CONSIDERATION_SUFFIX.index("What this space is for:")
    rules_idx = _DIARY_CONSIDERATION_SUFFIX.index("Decision rules:")
    assert space_idx < rules_idx

    # 3. Names inward material + fears/hesitations + explicit anti-manufacture guard.
    assert "what you notice in yourself" in _DIARY_CONSIDERATION_SUFFIX
    assert "what you would rather not have said" in _DIARY_CONSIDERATION_SUFFIX
    assert "fears or hesitations" in _DIARY_CONSIDERATION_SUFFIX
    assert "what you keep circling" in _DIARY_CONSIDERATION_SUFFIX
    assert (
        "anti-manufacture" in _DIARY_CONSIDERATION_SUFFIX.lower()
        or "against manufacture" in _DIARY_CONSIDERATION_SUFFIX.lower()
    )
    assert "DECISION: SKIP" in _DIARY_CONSIDERATION_SUFFIX


def test_backlog_status_section_is_concise_and_preserves_measured_integers() -> None:
    under_cap = _build_backlog_status_section(
        total_unrecorded=14,
        verbatim_count=14,
        compressed_count=0,
        verbatim_window=100,
        usernames=["host"],
        session_count=2,
    )
    assert "unrecorded_messages_total: 14" in under_cap
    assert "sessions_covered: 2 | speakers: @host" in under_cap
    assert "verbatim_window_cap: 100" in under_cap
    assert "shown_verbatim_now: 14" in under_cap
    assert "compressed_older_messages_now: 0" in under_cap
    cost_lines_under = [ln for ln in under_cap.splitlines() if ln.startswith("cost_of_declining:")]
    assert len(cost_lines_under) == 1
    assert len(cost_lines_under[0]) <= 160
    assert "86" in cost_lines_under[0]

    near_cap = _build_backlog_status_section(
        total_unrecorded=95,
        verbatim_count=95,
        compressed_count=0,
        verbatim_window=100,
        usernames=["host"],
        session_count=3,
    )
    cost_lines_near = [ln for ln in near_cap.splitlines() if ln.startswith("cost_of_declining:")]
    assert len(cost_lines_near) == 1
    assert len(cost_lines_near[0]) <= 160
    assert "5" in cost_lines_near[0]

    over_cap = _build_backlog_status_section(
        total_unrecorded=125,
        verbatim_count=100,
        compressed_count=25,
        verbatim_window=100,
        usernames=["host", "lucas"],
        session_count=4,
    )
    assert "unrecorded_messages_total: 125" in over_cap
    assert "compressed_older_messages_now: 25" in over_cap
    cost_lines_over = [ln for ln in over_cap.splitlines() if ln.startswith("cost_of_declining:")]
    assert len(cost_lines_over) == 1
    assert len(cost_lines_over[0]) <= 220


def test_diary_decision_prompt_byte_identical_across_all_three_triggers(tmp_path: Path) -> None:
    env = _setup_isolated_diary_env(tmp_path)
    llm = _CaptureDiaryLLM(
        [
            "DECISION: SKIP: Nothing settled yet.",
            "DECISION: SKIP: Still waiting.",
            "DECISION: SKIP: Quiet stretch.",
        ]
    )
    now_fixed = dt.datetime(2026, 12, 2, 20, 0, tzinfo=dt.timezone.utc)
    models_cfg = load_models_config()

    for idx, (trig, tier) in enumerate(
        [
            ("user_prompt", "premium"),
            ("self_tool", None),
            ("pulse", None),
        ]
    ):
        res = consider_diary_entry(
            trigger=trig,
            explicit_user_tier=tier,
            client=llm,
            models_cfg=models_cfg,
            turns_db_path=env["turns_db"],
            locks_db_path=env["locks_db"],
            shelf_dir=env["shelf_dir"],
            library_dir=env["library_dir"],
            archive_dir=env["archive_dir"],
            diary_dir=env["diary_dir"],
            stats_dir=env["stats_dir"],
            logs_dir=env["logs_dir"],
            switches_dir=env["switches_dir"],
            companion_cfg_path=env["companion_cfg"],
            cooldown_seconds=0.0,
            hard_floor_seconds=0.0,
            now_fn=lambda i=idx: now_fixed + dt.timedelta(hours=i + 1),
        )
        assert res.wrote is False
        assert res.reason == "declined"

    assert len(llm.calls) == 3
    assert llm.calls[0]["system_prompt"] == llm.calls[1]["system_prompt"] == llm.calls[2]["system_prompt"]
    assert llm.calls[0]["messages"] == llm.calls[1]["messages"] == llm.calls[2]["messages"]


def test_leading_shadow_strip_and_privacy_safe_parse_error_vs_skip(tmp_path: Path) -> None:
    # 1. Single and repeated leading <shadow> blocks (including attributes) strip cleanly before DECISION line.
    kind_w, body_w, _ = _parse_diary_decision_strict(
        "<shadow>Thinking quietly.</shadow>\n<shadow mode=\"inner\">Second thought.</shadow>\nDECISION: WRITE\nHeld back from answering too fast tonight."
    )
    assert kind_w == "write"
    assert body_w == "Held back from answering too fast tonight."

    kind_s, _, skip_why = _parse_diary_decision_strict(
        "<shadow>Nothing inward moved.</shadow>\nDECISION: SKIP: Ordinary stretch, nothing to force."
    )
    assert kind_s == "skip"
    assert "Ordinary stretch" in skip_why

    # 2. Missing DECISION prefix returns parse_error, leaves diary_recorded=0, and NEVER logs plaintext!
    env = _setup_isolated_diary_env(tmp_path)
    secret_prose = "SUPER_PRIVATE_FEAR_TOKEN_NEVER_LOG_ME_99123"
    llm = _CaptureDiaryLLM(
        [
            f"<shadow>Forgot syntax.</shadow>\n{secret_prose}",
            "DECISION: WRITE\nActual recorded private note.",
        ]
    )
    now_fixed = dt.datetime(2026, 12, 2, 22, 0, tzinfo=dt.timezone.utc)

    err_res = consider_diary_entry(
        trigger="user_prompt",
        explicit_user_tier="cheap",
        client=llm,
        models_cfg=load_models_config(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        archive_dir=env["archive_dir"],
        diary_dir=env["diary_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: now_fixed,
    )
    assert err_res.wrote is False
    assert err_res.reason == "parse_error"
    assert err_res.turns_recorded == 0

    # Unrecorded turns remain untouched (diary_recorded == 0).
    con = open_turns_db(env["turns_db"])
    try:
        assert count_unrecorded_turns(con) == 2
    finally:
        con.close()

    # Zero diary plaintext leaked into ANY log or stats file under tmp_path!
    for file_path in tmp_path.rglob("*"):
        if file_path.is_file():
            raw = file_path.read_text(encoding="utf-8", errors="ignore")
            assert secret_prose not in raw, f"diary prose leaked into {file_path}"

    # Subsequent valid DECISION: WRITE succeeds and marks turns recorded.
    ok_res = consider_diary_entry(
        trigger="user_prompt",
        explicit_user_tier="cheap",
        client=llm,
        models_cfg=load_models_config(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        archive_dir=env["archive_dir"],
        diary_dir=env["diary_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["companion_cfg"],
        now_fn=lambda: now_fixed + dt.timedelta(minutes=5),
    )
    assert ok_res.wrote is True
    assert ok_res.reason == "wrote"
    assert ok_res.turns_recorded == 2
    entries = read_recent_diary_entries(limit=1, diary_dir=env["diary_dir"])
    assert len(entries) == 1
    assert entries[0]["text"] == "Actual recorded private note."
