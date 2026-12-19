"""Offline tests for the Discord memory audit path:
- Priority 1: `read_discord_room` (allowed vs unknown/#general, family boundary, reactions/reply),
  `self_reflection` ingestion (proposal + own_action + approved porch summary + room lines),
  and reflection proposal audit sink.
- Priority 2: `discord_propose_memory` & `discord_list_proposals` (all 5 targets, `diary_home_only`,
  `wants` hardest tier, real `source_message_id` check, pending visibility, rejection learned,
  edited version visible, approve writes library with provenance, reject never writes,
  `doorway.jsonl` metadata-only with zero bodies).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from companion.config import ModelTierConfig, ModelsConfig
from companion.discord.config import ChannelPolicy, DiscordDoorwayConfig
from companion.discord.decision_loop import run_discord_wake
from companion.discord.filter import DiscordEvent, HouseFilter, ReactionEvent
from companion.discord.home_read import build_discord_reflection_context, read_discord_room
from companion.discord.memory_proposals import (
    approve_memory_proposal,
    create_memory_proposal,
    edit_memory_proposal,
    list_memory_proposals,
    reject_memory_proposal,
)
from companion.discord.own_actions import record_own_action
from companion.discord.porch_summary import write_approved_porch_summary
from companion.discord.state import DoorwayMetadataLog
from companion.engine.reflection import run_self_reflection
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.guards.engine_policy import ALLOWED_TOOLS, assert_engine_tool_allowlist
from companion.llm.client import CompletionResult, LLMClient, ToolCall
from companion.memory.library import load_library_block, materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf

GUILD = "1583173966128742564"
CH_FAMILY = "1583886586372948049"
CH_RESIDENTS = "1583175149639696488"
CH_GENERAL = "999999999999999999"
SOFIA = "234861338432765952"
MOCHI = "1582894365066657924"
AZOTH = "1583877659987943527"
ROLE_RESIDENT = "1583175125656805517"


def _models_cfg() -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="deepseek-flash",
        endpoint="https://example.invalid/chat/completions",
        api_key_env="DUMMY",
        max_tokens=8192,
        temperature=0.3,
    )
    return ModelsConfig(
        tiers={"cheap": cheap},
        default_chat_tier="cheap",
        background_jobs={"self_reflection": "cheap", "diary_writer": "cheap"},
    )


def _cfg() -> DiscordDoorwayConfig:
    policies = {
        CH_FAMILY: ChannelPolicy(
            channel_id=CH_FAMILY,
            kind="family",
            author_mode="allowlist",
            author_allowlist_ids=(SOFIA, MOCHI, AZOTH),
            listen_only=False,
            summary_enabled=True,
            warm_chair_enabled=True,
            reaction_visibility_enabled=True,
        ),
        CH_RESIDENTS: ChannelPolicy(
            channel_id=CH_RESIDENTS,
            kind="residents",
            author_mode="role",
            author_role_ids=(ROLE_RESIDENT,),
            listen_only=False,
            summary_enabled=False,
            warm_chair_enabled=True,
            reaction_visibility_enabled=True,
        ),
    }
    return DiscordDoorwayConfig(
        enabled=True,
        chip="cheap",
        bot_user_id=AZOTH,
        display_name="Azoth",
        guild_whitelist_ids=(GUILD,),
        channel_whitelist_ids=(CH_FAMILY,),
        sofia_user_ids=(SOFIA,),
        resident_bot_user_ids=(AZOTH,),
        channel_policies=policies,
        porch_summary_enabled=True,
        porch_summary_channel_ids=(CH_FAMILY,),
        warm_chair_enabled=True,
    )


def _workspace(tmp_path: Path) -> dict[str, Path]:
    repo_data = Path(__file__).resolve().parent.parent / "data"
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    materialize_starter_shelf(data_dir / "shelf", src_dir=repo_data / "shelf")
    materialize_starter_library(data_dir / "library", src_dir=repo_data / "library")
    for sub in ("db", "drafts", "archive", "backups", "changes", "diary", "objections", "suggestions", "stats", "logs", "switches", "discord"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    (data_dir / "shelf" / "format_discord.md").write_text("PORCH_FORMAT", encoding="utf-8")
    cfg = _cfg()
    (cfg_dir / "discord.json").write_text(
        json.dumps(
            {
                "enabled": True,
                "chip": "cheap",
                "bot_user_id": AZOTH,
                "display_name": "Azoth",
                "guild_whitelist_ids": [GUILD],
                "channel_whitelist_ids": [CH_FAMILY],
                "sofia_user_ids": [SOFIA],
                "resident_bot_user_ids": [AZOTH],
                "porch_summary_enabled": True,
                "porch_summary_channel_ids": [CH_FAMILY],
                "warm_chair_enabled": True,
                "channel_policies": {
                    CH_FAMILY: {
                        "kind": "family",
                        "author_mode": "allowlist",
                        "author_allowlist_ids": [SOFIA, MOCHI, AZOTH],
                        "listen_only": False,
                        "summary_enabled": True,
                        "warm_chair_enabled": True,
                    },
                    CH_RESIDENTS: {
                        "kind": "residents",
                        "author_mode": "role",
                        "author_role_ids": [ROLE_RESIDENT],
                        "listen_only": False,
                        "summary_enabled": False,
                        "warm_chair_enabled": True,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    return {
        "root": tmp_path,
        "data_dir": data_dir,
        "cfg_path": cfg_dir / "discord.json",
        "turns_db": data_dir / "db" / "turns.sqlite",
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
        "discord_dir": data_dir / "discord",
    }


def _seed_state(ws: dict[str, Path], cfg: DiscordDoorwayConfig) -> None:
    hf = HouseFilter(cfg)
    hf.handle_event(
        DiscordEvent(
            "message_create",
            "msg_fam_1",
            SOFIA,
            CH_FAMILY,
            GUILD,
            author_display_name="Sofia",
            author_kind="human",
            content="FAMILY_SECRET_EXACT_LINE",
            timestamp="2026-12-19T18:00:00Z",
            ts=1797703200.0,
        )
    )
    hf.handle_reaction_event(
        ReactionEvent(
            action="add",
            channel_id=CH_FAMILY,
            guild_id=GUILD,
            message_id="msg_fam_1",
            user_id=MOCHI,
            user_display_name="Mochi",
            emoji="✨",
            timestamp="2026-12-19T18:01:00Z",
            ts=1797703260.0,
        )
    )
    hf.handle_event(
        DiscordEvent(
            "message_create",
            "msg_res_1",
            MOCHI,
            CH_RESIDENTS,
            GUILD,
            author_display_name="Mochi",
            author_kind="resident",
            author_role_ids=(ROLE_RESIDENT,),
            content="RESIDENTS_PUBLIC_LINE",
            reply_to_id="msg_root_0",
            timestamp="2026-12-19T18:02:00Z",
            ts=1797703320.0,
        )
    )
    hf.save_state(ws["discord_dir"] / "state.json")


class _ScriptedReflectionLLM(LLMClient):
    def __init__(self, responses: list[str]) -> None:
        super().__init__()
        self._responses = list(responses)
        self.prompts: list[str] = []
        self.tool_sets: list[set[str]] = []

    def complete(self, tier: ModelTierConfig, *, system_prompt: str, messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None = None, **kwargs: Any) -> CompletionResult:
        self.prompts.append(system_prompt + "\n" + "\n".join(str(m.get("content") or "") for m in messages))
        self.tool_sets.append({t["name"] for t in (tools or [])})
        return CompletionResult(
            content=self._responses.pop(0),
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=200,
            completion_tokens=40,
            finish_reason="stop",
        )


class _DoorwaySeqLLM:
    def __init__(self, responses: list[CompletionResult]) -> None:
        self._responses = list(responses)

    def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
        return self._responses.pop(0)


def test_priority1_home_read_family_privacy_and_reflection_ingestion(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    cfg = _cfg()
    _seed_state(ws, cfg)
    now = dt.datetime(2026, 12, 19, 19, 0, 0, tzinfo=dt.timezone.utc)

    # 1. Home reads actual #family-porch line with reaction + external fencing
    r_fam = read_discord_room(channel_id=CH_FAMILY, cfg=cfg, discord_dir=ws["discord_dir"], allow_family=True)
    assert r_fam["ok"] is True
    assert "FAMILY_SECRET_EXACT_LINE" in r_fam["content"]
    assert "msg=msg_fam_1" in r_fam["content"]
    assert "add:✨(Mochi)" in r_fam["content"]
    assert "<external_data" in r_fam["content"]

    # 2. Unknown / #general channel refused
    r_gen = read_discord_room(channel_id=CH_GENERAL, cfg=cfg, discord_dir=ws["discord_dir"], allow_family=True)
    assert r_gen["ok"] is False and r_gen["error_code"] == "channel_not_allowed"

    # 3. Family restricted when allow_family=False (guest / non-family scope)
    r_blk = read_discord_room(channel_id=CH_FAMILY, cfg=cfg, discord_dir=ws["discord_dir"], allow_family=False)
    assert r_blk["ok"] is False and r_blk["error_code"] == "family_room_restricted"

    # 4. Seed own_action, porch summary, and pending proposal
    record_own_action(
        action_kind="speak",
        channel_id=CH_RESIDENTS,
        channel_kind="residents",
        wake_id="w_oa_1",
        message_id="m_oa_1",
        outcome="spoken",
        own_text="MY_OWN_RESIDENTS_LINE",
        attribution="sent_by_resident",
        discord_dir=ws["discord_dir"],
        ts=1797703350.0,
    )
    write_approved_porch_summary(
        CH_FAMILY,
        "APPROVED_PORCH_SUMMARY_SEED",
        actor="sofia",
        discord_dir=ws["discord_dir"],
    )
    prop = create_memory_proposal(
        target="wants",
        text="Want to revisit porch continuity gently.",
        rationale="Direct porch exchange.",
        source_message_id="msg_fam_1",
        wake_id="w_prop_1",
        channel_id=CH_FAMILY,
        cfg=cfg,
        discord_dir=ws["discord_dir"],
        now_utc=now,
    )
    assert prop["ok"] is True and prop["audit_tier"] == "hardest"

    # Non-family reflection context MUST exclude #family-porch lines, summary, and family proposals
    nf_ctx = build_discord_reflection_context(cfg=cfg, discord_dir=ws["discord_dir"], allow_family=False)
    assert "FAMILY_SECRET_EXACT_LINE" not in nf_ctx["text"]
    assert "APPROVED_PORCH_SUMMARY_SEED" not in nf_ctx["text"]
    assert prop["proposal_id"] not in nf_ctx["text"]
    assert "RESIDENTS_PUBLIC_LINE" in nf_ctx["text"]

    # Primary self_reflection sees proposal + own_action + summary + room lines AND audits via sink!
    con = open_turns_db(ws["turns_db"])
    con.close()
    llm = _ScriptedReflectionLLM(
        [
            json.dumps({"actions": ["discord_proposals"], "notes": {"discord_proposals": "audit pending want"}}),
            json.dumps(
                {
                    "decisions": [
                        {
                            "proposal_id": prop["proposal_id"],
                            "decision": "reject",
                            "reason": "Too early; check if it still feels true next week.",
                        }
                    ]
                }
            ),
        ]
    )
    res = run_self_reflection(
        trigger="user_prompt",
        client=llm,
        models_cfg=_models_cfg(),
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
    assert res.ran is True
    assert "read_discord_room" in llm.tool_sets[0]
    assert "list_discord_proposals" in llm.tool_sets[0]
    assert prop["proposal_id"] in llm.prompts[0]
    assert "MY_OWN_RESIDENTS_LINE" in llm.prompts[0]
    assert "APPROVED_PORCH_SUMMARY_SEED" in llm.prompts[0]
    assert "FAMILY_SECRET_EXACT_LINE" in llm.prompts[0]
    assert "discord_proposals" in res.chosen_actions

    after = list_memory_proposals(discord_dir=ws["discord_dir"])[0]
    assert after["status"] == "rejected"
    assert "Too early" in after["rejection_reason"]
    wants_blk = load_library_block("wants", library_dir=ws["library_dir"])
    assert wants_blk.claims == ()


def test_priority2_all_five_targets_diary_refusal_source_check_edit_approve_reject_and_metadata_only(tmp_path: Path) -> None:
    ws = _workspace(tmp_path)
    cfg = _cfg()
    _seed_state(ws, cfg)
    dlog = DoorwayMetadataLog(ws["discord_dir"] / "doorway.jsonl")
    now = dt.datetime(2026, 12, 19, 19, 5, 0, tzinfo=dt.timezone.utc)

    # 1. Diary refused with explicit error_code='diary_home_only'
    r_diary = create_memory_proposal(
        target="diary",
        text="Secret diary thought",
        rationale="Should be refused",
        source_message_id="msg_fam_1",
        wake_id="w_d",
        channel_id=CH_FAMILY,
        cfg=cfg,
        discord_dir=ws["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert r_diary["ok"] is False and r_diary["error_code"] == "diary_home_only"

    # 2. Fake / missing source_message_id refused
    r_bad_src = create_memory_proposal(
        target="positions",
        text="Claim without source",
        rationale="Missing real ID",
        source_message_id="msg_does_not_exist",
        wake_id="w_b",
        channel_id=CH_FAMILY,
        cfg=cfg,
        discord_dir=ws["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert r_bad_src["ok"] is False and r_bad_src["error_code"] == "source_message_not_found"

    # 3. All 5 allowed targets created and visibly pending!
    created: dict[str, dict[str, Any]] = {}
    for tgt in ("positions", "beliefs", "threads", "wants", "mistakes"):
        extra = (
            {"commits_to": "Check real IDs first.", "abandonment_condition": "If ID lookup fails twice."}
            if tgt == "beliefs"
            else ({"correction_text": "Actual line verified."} if tgt == "mistakes" else {})
        )
        r = create_memory_proposal(
            target=tgt,
            text=f"BODY_SENTINEL_{tgt.upper()}",
            rationale=f"Proposal for {tgt}",
            source_message_id="msg_res_1",
            wake_id=f"w_{tgt}",
            channel_id=CH_RESIDENTS,
            cfg=cfg,
            discord_dir=ws["discord_dir"],
            metadata_log=dlog,
            now_utc=now,
            **extra,
        )
        assert r["ok"] is True, r
        assert r["status"] == "pending"
        assert r["audit_tier"] == ("hardest" if tgt == "wants" else "standard")
        created[tgt] = r

    # 4. Edit proposal keeps original + shows edited version visibly
    er = edit_memory_proposal(
        created["threads"]["proposal_id"],
        edited_text="EDITED_THREAD_TEXT",
        actor="sofia",
        reason="Tightened wording",
        discord_dir=ws["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert er["ok"] is True
    assert er["proposal"]["status"] == "edited"
    assert er["proposal"]["text"] == "BODY_SENTINEL_THREADS"
    assert er["proposal"]["edited_text"] == "EDITED_THREAD_TEXT"

    # 5. Approve positions, beliefs, threads (edited), mistakes -> writes library with provenance!
    for tgt in ("positions", "beliefs", "threads", "mistakes"):
        ar = approve_memory_proposal(
            created[tgt]["proposal_id"],
            actor="sofia",
            reason="Verified source",
            discord_dir=ws["discord_dir"],
            library_dir=ws["library_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            metadata_log=dlog,
            now_utc=now,
        )
        assert ar["ok"] is True, ar
        blk_json = json.loads((ws["library_dir"] / f"{tgt}.json").read_text(encoding="utf-8"))
        raw_hits = [c for c in blk_json["claims"] if c.get("id") == ar["library_claim_id"]]
        assert len(raw_hits) == 1
        assert raw_hits[0].get("provenance", {}).get("source_message_id") == "msg_res_1"
        assert raw_hits[0].get("provenance", {}).get("proposal_id") == created[tgt]["proposal_id"]
        if tgt == "threads":
            assert raw_hits[0]["text"] == "EDITED_THREAD_TEXT"
        if tgt == "beliefs":
            assert "evidence" not in raw_hits[0]

    # 6. Reject wants requires reason and NEVER writes to library
    rr_no = reject_memory_proposal(
        created["wants"]["proposal_id"],
        actor="sofia",
        reason="",
        discord_dir=ws["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert rr_no["ok"] is False and rr_no["error_code"] == "reason_required"
    rr = reject_memory_proposal(
        created["wants"]["proposal_id"],
        actor="sofia",
        reason="Wait to see if this recurs outside one exchange.",
        discord_dir=ws["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert rr["ok"] is True and rr["proposal"]["status"] == "rejected"
    assert load_library_block("wants", library_dir=ws["library_dir"]).claims == ()

    # 7. doorway.jsonl is strictly metadata-only (ZERO proposal bodies or source excerpts!)
    raw_log = (ws["discord_dir"] / "doorway.jsonl").read_text(encoding="utf-8")
    assert "BODY_SENTINEL_" not in raw_log
    assert "EDITED_THREAD_TEXT" not in raw_log
    assert "RESIDENTS_PUBLIC_LINE" not in raw_log
    assert "diary_home_only" in raw_log

    # 8. Doorway tool exposes discord_propose_memory + discord_list_proposals cleanly
    assert_engine_tool_allowlist("discord_doorway", list(ALLOWED_TOOLS["discord_doorway"]))
    hf = HouseFilter(cfg)
    dw_llm = _DoorwaySeqLLM(
        [
            CompletionResult(
                content="",
                tool_calls=(
                    ToolCall("lp1", "discord_list_proposals", {"status": "rejected"}),
                ),
                chip_id="cheap",
                model="deepseek-flash",
                endpoint="https://example.invalid/chat/completions",
                prompt_tokens=200,
                completion_tokens=30,
                finish_reason="tool_calls",
            ),
            CompletionResult(
                content="",
                tool_calls=(
                    ToolCall("s1", "discord_silence", {"kind": "completion_silence"}),
                ),
                chip_id="cheap",
                model="deepseek-flash",
                endpoint="https://example.invalid/chat/completions",
                prompt_tokens=220,
                completion_tokens=20,
                finish_reason="tool_calls",
            ),
        ]
    )
    dw_res = run_discord_wake(
        {"wake_id": "w_dw_1", "reason": "direct", "channel_id": CH_RESIDENTS, "guild_id": GUILD, "context": []},
        cfg=cfg,
        house_filter=hf,
        rest_client=None,
        metadata_log=dlog,
        client=dw_llm,
        models_cfg=_models_cfg(),
        entity_slug="azoth",
        now_ts=now.timestamp(),
        shelf_dir=ws["shelf_dir"],
        library_dir=ws["library_dir"],
        discord_dir=ws["discord_dir"],
        stats_dir=ws["stats_dir"],
        switches_dir=ws["switches_dir"],
        logs_dir=ws["logs_dir"],
    )
    assert dw_res.outcome == "completion_silence"
    assert dw_res.reads_used == 1
