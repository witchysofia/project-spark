"""Tests for Shelf Provenance (at rest + in-band), Tier 2 promotions, `read_recent_changes`,
and Self-Output Format Feedback (`sug_bd35d265fb13`)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from companion.auth import TRUST_PRIMARY, SpeakerIdentity
from companion.config import load_models_config
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import LLMClient, StreamChunk, ToolCall
from companion.memory.autonomy import (
    acknowledge_change,
    make_read_recent_changes_tool_handler,
    revert_change_to_backup,
)
from companion.memory.changelog import (
    backfill_direct_shelf_changes_into_changelog,
    load_changelog_events,
    make_read_changelog_tool_handler,
    sync_changelog,
)
from companion.memory.library import materialize_starter_library
from companion.memory.promotion import promote_draft, propose_memory_update
from companion.memory.shelf import materialize_starter_shelf, update_emotions_shelf
from companion.memory.shelf_proposals import apply_shelf_proposal, create_shelf_proposal
from companion.tools.scaffold_read import read_telemetry_summary


class _ScriptedLLM(LLMClient):
    def __init__(self, stream_rounds: list[list[StreamChunk]]) -> None:
        super().__init__()
        self._rounds = list(stream_rounds)
        self.stream_calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        **_extra: Any,
    ) -> Any:
        self.stream_calls.append(
            {
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tool_names": [str(t.get("name") or "") for t in (tools or [])],
            }
        )
        for ch in self._rounds.pop(0):
            yield ch


def _setup_workspace(tmp_path: Path) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    shelf_dir = materialize_starter_shelf(data_dir / "shelf", include_format=True)
    lib_dir = materialize_starter_library(data_dir / "library")
    (cfg_dir / "companion.json").write_text(
        json.dumps(
            {
                "name": "Morgana",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
                "timezone": "UTC",
                "portrait_scale": 1,
                "format_shelf_enabled": True,
                "tryouts_draft_enabled": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    repo_models = Path(__file__).resolve().parent.parent / "config" / "models.json"
    (cfg_dir / "models.json").write_text(repo_models.read_text(encoding="utf-8"), encoding="utf-8")
    return {
        "cfg_dir": cfg_dir,
        "data_dir": data_dir,
        "shelf_dir": shelf_dir,
        "library_dir": lib_dir,
        "turns_db": data_dir / "db" / "turns.sqlite",
        "locks_db": data_dir / "db" / "locks.sqlite",
        "ops_db": data_dir / "db" / "ops.sqlite",
        "drafts_dir": data_dir / "drafts",
        "backups_dir": data_dir / "backups",
        "changes_dir": data_dir / "changes",
        "archive_dir": data_dir / "archive",
        "proposals_dir": data_dir / "shelf_proposals",
        "changelog_path": data_dir / "changelog.json",
        "stats_dir": data_dir / "stats",
        "logs_dir": data_dir / "logs",
    }


def test_direct_emotions_write_and_revert_log_to_changelog_and_search(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    t0 = dt.datetime(2026, 12, 5, 17, 51, 40, tzinfo=dt.timezone.utc)

    res = update_emotions_shelf(
        operation="upsert_emotion",
        label="chastened",
        description="Caught wrong by a fair correction.",
        rationale="Replacing over-broad intrigued tags.",
        source="chat",
        shelf_dir=ws["shelf_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        changelog_path=ws["changelog_path"],
        now_utc=t0,
    )
    cid = res["change_id"]

    # Immediately queryable via read_changelog(source="shelf_direct", query="chastened")
    reader = make_read_changelog_tool_handler(changelog_path=ws["changelog_path"])
    q_res = reader({"source": "shelf_direct", "query": "chastened", "limit": 10})
    assert q_res["total_matching"] == 1
    ev = q_res["events"][0]
    assert ev["id"] == f"shelf:emotions:direct:{cid}"
    assert ev["source"] == "shelf_direct"
    assert ev["timestamp_utc"] == "2026-12-05T17:51:40Z"
    assert "emotions.md" in ev["title"]
    assert any("Replacing over-broad" in d for d in ev["details"])
    assert "backfilled" not in ev

    # Reverting shelf:emotions logs a revert event in changelog.json too
    t1 = t0 + dt.timedelta(minutes=5)
    revert_change_to_backup(
        cid,
        reason="Reverting test label cleanly",
        shelf_dir=ws["shelf_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        changelog_path=ws["changelog_path"],
        now_utc=t1,
    )
    all_direct = reader({"source": "shelf_direct", "limit": 10})
    assert all_direct["total_matching"] == 2
    assert "reverted to backup" in all_direct["events"][-1]["title"]


def test_draft_promotion_cue_index_tier2_and_all_shelf_proposals_log_changelog(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    # Remove any starter human.json if present so draft promotion adds cleanly
    cue_draft = propose_memory_update(
        target="data/shelf/cue_index.md",
        operation="upsert_cue_entry",
        payload={"block_id": "human", "cues": ["provenance cue"]},
        rationale="Add cue for provenance.",
        drafts_dir=ws["drafts_dir"],
        library_dir=ws["library_dir"],
        shelf_dir=ws["shelf_dir"],
    )
    promote_draft(
        cue_draft["draft_id"],
        drafts_dir=ws["drafts_dir"],
        library_dir=ws["library_dir"],
        shelf_dir=ws["shelf_dir"],
        archive_dir=ws["archive_dir"],
        backups_dir=ws["backups_dir"],
        ops_db_path=ws["ops_db"],
        changelog_path=ws["changelog_path"],
    )

    t2_draft = propose_memory_update(
        target="data/library/human.json",
        operation="upsert_claim",
        payload={
            "claim": {
                "id": "hum_prov_1",
                "text": "Host prefers explicit provenance logs.",
                "evidence": "TOLD",
                "date": "2026-12-05",
                "topic": "preferences",
            }
        },
        rationale="Confirmed explicitly in chat.",
        drafts_dir=ws["drafts_dir"],
        library_dir=ws["library_dir"],
        shelf_dir=ws["shelf_dir"],
    )
    promote_draft(
        t2_draft["draft_id"],
        drafts_dir=ws["drafts_dir"],
        library_dir=ws["library_dir"],
        shelf_dir=ws["shelf_dir"],
        archive_dir=ws["archive_dir"],
        backups_dir=ws["backups_dir"],
        ops_db_path=ws["ops_db"],
        changelog_path=ws["changelog_path"],
    )

    # Reverse Shelf Proposal on stance.md (Tier 1A anchor previously skipped by filename filter)
    stance_old = (ws["shelf_dir"] / "stance.md").read_text(encoding="utf-8")
    prop = create_shelf_proposal(
        filename="stance.md",
        proposed_content=stance_old.rstrip() + "\n- Verify baseline timestamps before asserting.\n",
        rationale="Anchor epistemic baseline rule.",
        proposed_by="Sofia",
        proposals_dir=ws["proposals_dir"],
        shelf_dir=ws["shelf_dir"],
    )
    apply_shelf_proposal(
        prop["proposal_id"],
        proposals_dir=ws["proposals_dir"],
        shelf_dir=ws["shelf_dir"],
        backups_dir=ws["backups_dir"],
        changelog_path=ws["changelog_path"],
    )

    events = load_changelog_events(changelog_path=ws["changelog_path"])
    ids = {e.id: e for e in events}
    assert f"shelf:cue_index:draft:{cue_draft['draft_id']}" in ids
    assert ids[f"shelf:cue_index:draft:{cue_draft['draft_id']}"].source == "shelf_update"
    assert f"memory:human:draft:{t2_draft['draft_id']}" in ids
    assert ids[f"memory:human:draft:{t2_draft['draft_id']}"].source == "memory_promotion"
    assert f"shelf:stance:proposal:{prop['proposal_id']}" in ids
    assert ids[f"shelf:stance:proposal:{prop['proposal_id']}"].source == "shelf_update"

    # Subsequent sync_changelog does NOT falsely emit shelf_external for any of those logged writes
    sync_res = sync_changelog(
        changelog_path=ws["changelog_path"],
        repo_dir=tmp_path / "no_git",
        config_dir=ws["cfg_dir"],
        shelf_dir=ws["shelf_dir"],
        changes_dir=ws["changes_dir"],
    )
    assert all(
        e.source != "shelf_external"
        for e in load_changelog_events(changelog_path=ws["changelog_path"])
    )
    assert sync_res["added_count"] == 0

    # Now mutate emotions.md out-of-band directly on disk -> next sync_changelog detects observational shelf_external
    emo_path = ws["shelf_dir"] / "emotions.md"
    emo_path.write_text(emo_path.read_text(encoding="utf-8") + "\n- `curious`: direct disk edit.\n", encoding="utf-8")
    sync_changelog(
        changelog_path=ws["changelog_path"],
        repo_dir=tmp_path / "no_git",
        config_dir=ws["cfg_dir"],
        shelf_dir=ws["shelf_dir"],
        changes_dir=ws["changes_dir"],
    )
    ext_evs = [
        e for e in load_changelog_events(changelog_path=ws["changelog_path"])
        if e.source == "shelf_external"
    ]
    assert len(ext_evs) == 1
    assert "without a matching logged write" in ext_evs[0].title
    assert "unattributed" in " ".join(ext_evs[0].details).lower()


def test_backfill_preserves_original_timestamp_marks_backfilled_and_is_idempotent(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    legacy_chg = {
        "change_id": "chg_legacy0001",
        "block_id": "shelf:emotions",
        "target_path": "data/shelf/emotions.md",
        "operation": "upsert_emotion",
        "payload": {"label": "sad", "description": "Quiet low."},
        "rationale": "Historical write before changelog hook existed.",
        "source": "chat",
        "timestamp_utc": "2026-12-05T17:53:40Z",
        "created_at": 1796493220.0,
        "review_status": "acknowledged",
    }
    (ws["changes_dir"]).mkdir(parents=True, exist_ok=True)
    (ws["changes_dir"] / "chg_legacy0001.json").write_text(json.dumps(legacy_chg), encoding="utf-8")

    backfill_ts = dt.datetime(2026, 12, 5, 19, 0, 0, tzinfo=dt.timezone.utc)
    added1 = backfill_direct_shelf_changes_into_changelog(
        changelog_path=ws["changelog_path"],
        changes_dir=ws["changes_dir"],
        now_utc=backfill_ts,
    )
    assert added1 == ["shelf:emotions:direct:chg_legacy0001"]

    # Second run is strictly idempotent
    added2 = backfill_direct_shelf_changes_into_changelog(
        changelog_path=ws["changelog_path"],
        changes_dir=ws["changes_dir"],
        now_utc=backfill_ts,
    )
    assert added2 == []

    evs = load_changelog_events(changelog_path=ws["changelog_path"])
    assert len(evs) == 1
    assert evs[0].timestamp_utc == "2026-12-05T17:53:40Z"
    assert evs[0].backfilled is True
    assert evs[0].backfilled_at_utc == "2026-12-05T19:00:00Z"
    assert "backfilled_at: 2026-12-05T19:00:00Z" in evs[0].details


def test_inband_shelf_provenance_format_notice_and_read_recent_changes_e2e(tmp_path: Path) -> None:
    ws = _setup_workspace(tmp_path)
    con = open_turns_db(ws["turns_db"])
    try:
        sid = create_session(con, owner_username="sofia", title="Morgana Bug Repro")["session_id"]
        create_turn(con, session_id=sid, role="user", content="Add missing emotions?", started_at=100.0)
        pt1 = create_turn(
            con,
            session_id=sid,
            role="assistant",
            content="",
            status="pending",
            chip_id="cheap",
            started_at=101.0,
        )
    finally:
        con.close()

    # Turn 1: Morgana calls update_emotions AND omits her closing <emotion> tag (`start_only`)
    llm = _ScriptedLLM(
        stream_rounds=[
            [
                StreamChunk("text", "<shadow>opened: intrigued\nAdding sad.</shadow>"),
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            id="tc_emo",
                            name="update_emotions",
                            arguments={
                                "operation": "upsert_emotion",
                                "label": "sad",
                                "description": "Quiet low after reasons settle.",
                                "rationale": "Filling real emotional gap.",
                            },
                        ),
                    ),
                ),
            ],
            [
                # Deliberately omit closing <emotion> tag so Turn 1 triggers re-emit...
                StreamChunk("text", "Added `sad` to emotions.md."),
                StreamChunk("done"),
            ],
            [
                # ...and still omits closing <emotion> on retry -> logs missing_emotion_tag (start_only)
                StreamChunk("text", "Added `sad` to emotions.md cleanly."),
                StreamChunk("done"),
            ],
            [
                # Turn 2 reply with valid emotion tag
                StreamChunk("text", "<shadow>opened: intrigued\nChecking inventory.</shadow>I see both notices now.<emotion>intrigued | verified in-band</emotion>"),
                StreamChunk("done"),
            ],
        ]
    )

    models_cfg = load_models_config(ws["cfg_dir"] / "models.json")
    speaker = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True, trust_tier=TRUST_PRIMARY)

    evs1 = list(
        run_turn(
            session_id=sid,
            turn_id=pt1["turn_id"],
            tier_id="cheap",
            speaker=speaker,
            client=llm,
            models_cfg=models_cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            companion_cfg_path=ws["cfg_dir"] / "companion.json",
        )
    )
    done1 = next(e.data for e in evs1 if e.event == "done")
    # Boundary check: no silent auto-repair to neutral — uses start_only & records failure!
    assert done1["emotion"] == "intrigued"
    assert done1["emotion_source"] == "start_only"

    # Host acknowledges the emotions change with a comment -> visible in read_recent_changes!
    changes_reader = make_read_recent_changes_tool_handler(changes_dir=ws["changes_dir"])
    chg_list = changes_reader({"block_id": "shelf:emotions"})
    assert chg_list["total_matching"] == 1
    cid = chg_list["changes"][0]["change_id"]
    acknowledge_change(cid, note="Nice catch on sad.", changes_dir=ws["changes_dir"])

    chg_ack = changes_reader({"review_status": "acknowledged"})
    assert chg_ack["returned"] == 1
    assert chg_ack["changes"][0]["sofia_comment"] == "Nice catch on sad."

    # Verify read_telemetry_summary(stream="format") + updated 5-stream error message
    fmt_tool = read_telemetry_summary(stream="format", stats_dir=ws["stats_dir"], logs_dir=ws["logs_dir"])
    assert fmt_tool["ok"] is True
    assert fmt_tool["stream"] == "format"
    assert fmt_tool["entity_scoped"] is True
    assert fmt_tool["summary"]["by_primary_reason"].get("missing_emotion_tag") == 1
    assert fmt_tool["recent"][0]["turn_id"] == pt1["turn_id"]

    bad_tool = read_telemetry_summary(stream="bogus", stats_dir=ws["stats_dir"], logs_dir=ws["logs_dir"])
    assert bad_tool["ok"] is False
    assert "'format'" in bad_tool["error"]

    # Turn 2: Verify Block 1 system_prompt stays free of per-turn shelf notices while Block 3 surfaces BOTH
    con2 = open_turns_db(ws["turns_db"])
    try:
        create_turn(con2, session_id=sid, role="user", content="Do you see the updates?", started_at=200.0)
        pt2 = create_turn(
            con2,
            session_id=sid,
            role="assistant",
            content="",
            status="pending",
            chip_id="cheap",
            started_at=201.0,
        )
    finally:
        con2.close()

    list(
        run_turn(
            session_id=sid,
            turn_id=pt2["turn_id"],
            tier_id="cheap",
            speaker=speaker,
            client=llm,
            models_cfg=models_cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            companion_cfg_path=ws["cfg_dir"] / "companion.json",
        )
    )

    turn2_call = llm.stream_calls[-1]
    assert "shelf_recent_changes:" not in turn2_call["system_prompt"]
    b3 = str(turn2_call["messages"][-1]["content"])
    assert "shelf_recent_changes: emotions.md (mine via update_emotions" in b3
    assert "changed in this session)" in b3
    assert "prev_turn_format_notice:" not in b3
    assert "=== FORMAT REMINDER ===" in b3
    assert f"Previous turn ({pt1['turn_id'][:8]}" in b3
    assert "missing_emotion_tag" in b3
    assert "read_recent_changes" in turn2_call["tool_names"]

    # Verify strict guest isolation: guests get neither read_recent_changes nor Block 3 provenance lines
    from companion.auth import TRUST_PERMANENT

    guest_speaker = SpeakerIdentity(
        username="guest_user",
        display_name="Guest",
        is_primary=False,
        trust_tier=TRUST_PERMANENT,
    )
    con3 = open_turns_db(ws["turns_db"])
    try:
        sid_g = create_session(con3, owner_username="guest_user", title="Guest")["session_id"]
        create_turn(con3, session_id=sid_g, role="user", content="Hi", started_at=300.0)
        pt_g = create_turn(con3, session_id=sid_g, role="assistant", content="", status="pending", chip_id="cheap", started_at=301.0)
    finally:
        con3.close()
    llm_guest = _ScriptedLLM([[StreamChunk("text", "Hello.<emotion>neutral | greeting</emotion>"), StreamChunk("done")]])
    list(
        run_turn(
            session_id=sid_g,
            turn_id=pt_g["turn_id"],
            tier_id="cheap",
            speaker=guest_speaker,
            client=llm_guest,
            models_cfg=models_cfg,
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            drafts_dir=ws["drafts_dir"],
            stats_dir=ws["stats_dir"],
            logs_dir=ws["logs_dir"],
            companion_cfg_path=ws["cfg_dir"] / "companion.json",
        )
    )
    guest_call = llm_guest.stream_calls[-1]
    assert "read_recent_changes" not in guest_call["tool_names"]
    assert "read_changelog" not in guest_call["tool_names"]
    assert "shelf_recent_changes:" not in str(guest_call["messages"][-1]["content"])
    assert "prev_turn_format_notice:" not in str(guest_call["messages"][-1]["content"])
    assert f"Previous turn ({pt1['turn_id'][:8]}" not in str(guest_call["messages"][-1]["content"])


def test_manual_user_prompt_reflection_bypasses_and_skips_workload_budget_while_recording_spend(
    tmp_path: Path,
) -> None:
    from companion.engine.reflection import run_self_reflection
    from companion.guards.workload_budgets import check_workload_budget, record_workload_usage
    from companion.llm.client import CompletionResult
    from companion.memory.cache_telemetry import load_cache_telemetry_events

    ws = _setup_workspace(tmp_path)
    t0 = dt.datetime(2026, 12, 5, 18, 30, 0, tzinfo=dt.timezone.utc)
    con = open_turns_db(ws["turns_db"])
    try:
        sid = create_session(con, owner_username="sofia", title="Manual Budget")["session_id"]
        create_turn(con, session_id=sid, role="user", content="Reflect please", started_at=t0.timestamp())
        create_turn(con, session_id=sid, role="assistant", content="Okay.", status="done", started_at=t0.timestamp() + 1)
    finally:
        con.close()

    # Saturate self_reflection daily budget completely (above 500k daily limit)
    record_workload_usage(
        "self_reflection",
        input_tokens=600_000,
        output_tokens=100_000,
        stats_dir=ws["stats_dir"],
        logs_dir=ws["logs_dir"],
        now_utc=t0,
    )
    pre_chk = check_workload_budget("self_reflection", stats_dir=ws["stats_dir"], now_utc=t0)
    assert pre_chk.allowed is False
    day_key = t0.strftime("%Y-%m-%d")
    pre_in = pre_chk.daily_input_used
    pre_out = pre_chk.daily_output_used

    class _ReflectLLM(LLMClient):
        def complete(self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None, **_extra: Any) -> CompletionResult:
            return CompletionResult(
                content=json.dumps({"actions": [], "load_blocks": [], "notes": {}, "skip_reason": "manual check"}),
                tool_calls=(),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=1234,
                completion_tokens=56,
            )

    res = run_self_reflection(
        trigger="user_prompt",
        explicit_user_tier="cheap",
        client=_ReflectLLM(),
        models_cfg=load_models_config(ws["cfg_dir"] / "models.json"),
        turns_db_path=ws["turns_db"],
        locks_db_path=ws["locks_db"],
        shelf_dir=ws["shelf_dir"],
        library_dir=ws["library_dir"],
        archive_dir=ws["archive_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        stats_dir=ws["stats_dir"],
        logs_dir=ws["logs_dir"],
        companion_cfg_path=ws["cfg_dir"] / "companion.json",
        now_fn=lambda: t0,
    )
    assert res.ran is True
    assert res.reason == "declined_all"

    # Budget ledger MUST NOT have increased (or blocked)
    post_chk = check_workload_budget("self_reflection", stats_dir=ws["stats_dir"], now_utc=t0)
    assert post_chk.daily_input_used == pre_in
    assert post_chk.daily_output_used == pre_out

    # Spenditure / usage stats MUST still be recorded in cache_telemetry.jsonl!
    telemetry = load_cache_telemetry_events(stats_dir=ws["stats_dir"])
    assert any(
        ev.get("operation") == "self_reflection"
        and int(ev.get("prompt_tokens") or 0) == 1234
        and int(ev.get("completion_tokens") or 0) == 56
        and str(ev.get("timestamp_utc") or "").startswith(day_key)
        for ev in telemetry
    )


def test_emotions_shelf_header_uses_companion_name_placeholder_and_refuses_bulletless_clobber(
    tmp_path: Path,
) -> None:
    from companion.guards.engine_policy import validate_write_sink_payload
    from companion.memory.shelf import load_shelf, parse_emotions_shelf

    ws = _setup_workspace(tmp_path)
    emo_path = ws["shelf_dir"] / "emotions.md"
    cfg_path = ws["cfg_dir"] / "companion.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cfg["name"] = "Morgana"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    # Preserve custom label + description across upsert_emotion and verify header uses {{COMPANION_NAME}}
    update_emotions_shelf(
        operation="upsert_emotion",
        label="chastened",
        description="Caught wrong by a fair correction.",
        rationale="Add chastened",
        shelf_dir=ws["shelf_dir"],
        backups_dir=ws["backups_dir"],
        changes_dir=ws["changes_dir"],
        changelog_path=ws["changelog_path"],
    )
    raw_written = emo_path.read_text(encoding="utf-8")
    assert raw_written.splitlines()[0] == "# Emotion Labels ({{COMPANION_NAME}}-Owned)"
    assert "(Azoth-Owned)" not in raw_written

    # Loader renders live resident name and preserves existing descriptions
    bundle = load_shelf(shelf_dir=ws["shelf_dir"], companion_cfg_path=cfg_path)
    emo_file = bundle.get_file("emotions.md")
    assert emo_file is not None
    assert emo_file.content.splitlines()[0] == "# Emotion Labels (Morgana-Owned)"
    assert parse_emotions_shelf(emo_file.content)["chastened"] == "Caught wrong by a fair correction."

    # Switching name in config immediately updates rendered owner header without touching disk file
    cfg["name"] = "Rowan"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    bundle2 = load_shelf(shelf_dir=ws["shelf_dir"], companion_cfg_path=cfg_path)
    assert bundle2.get_file("emotions.md").content.splitlines()[0] == "# Emotion Labels (Rowan-Owned)"

    # Non-empty bulletless emotions.md is refused by both writer and engine_policy dry-run (no silent overwrite)
    emo_path.write_text("# Corrupted prose without bullets\nDo not lose me.\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no valid"):
        update_emotions_shelf(
            operation="upsert_emotion",
            label="sad",
            description="Quiet loss.",
            rationale="Should refuse overwrite",
            shelf_dir=ws["shelf_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            changelog_path=ws["changelog_path"],
        )
    ok_bad, err_bad = validate_write_sink_payload(
        "self_reflection",
        "emotions",
        {"operation": "upsert_emotion", "label": "sad", "description": "Quiet loss.", "rationale": "x"},
        shelf_dir=ws["shelf_dir"],
    )
    assert ok_bad is False
    ok_repl_bad, _ = validate_write_sink_payload(
        "self_reflection",
        "emotions",
        {"operation": "replace_content", "content": "# No bullets at all\n", "rationale": "x"},
        shelf_dir=ws["shelf_dir"],
    )
    assert ok_repl_bad is False
