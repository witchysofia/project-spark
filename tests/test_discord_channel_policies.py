"""Offline tests for per-channel author policies (`allowlist` / `role`),
`listen_only` rooms, backward compatibility, and DM isolation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx

from companion.config import ModelTierConfig, ModelsConfig
from companion.discord.config import ChannelPolicy, DiscordDoorwayConfig, load_discord_config
from companion.discord.decision_loop import build_discord_tool_schemas, run_discord_wake
from companion.discord.filter import (
    DiscordEvent,
    HouseFilter,
    normalize_discord_message,
    normalize_discord_reaction,
)
from companion.discord.inspection import build_resident_inspection_packet
from companion.discord.porch_summary import write_approved_porch_summary
from companion.discord.rest import DiscordRestClient
from companion.discord.state import DoorwayMetadataLog
from companion.llm.client import CompletionResult, ToolCall

GUILD = "1583173966128742564"
CH_FAMILY = "1583886586372948049"
CH_RESIDENTS = "1583175149639696488"
CH_HUMANS = "1583175151992963292"
CH_GENERAL = "999999999999999999"

SOFIA = "234861338432765952"
MOCHI = "1582894365066657924"
AZOTH = "1583877659987943527"
MORGANA = "1583878059671560306"
OUTSIDER = "777777777777777777"

ROLE_HUMAN = "1583175123719032863"
ROLE_RESIDENT = "1583175125656805517"
ROLE_KEEPER = "1583175128135770233"


def _models_cfg() -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="deepseek-flash",
        endpoint="https://example.invalid/chat/completions",
        api_key_env="DUMMY",
        max_tokens=8192,
        temperature=0.5,
    )
    return ModelsConfig(tiers={"cheap": cheap}, default_chat_tier="cheap", background_jobs={})


class _SeqLLM:
    def __init__(self, responses: list[CompletionResult]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
        self.calls.append(kwargs)
        return self._responses.pop(0)


def _comp(
    tool_calls: tuple[ToolCall, ...] = (),
    *,
    content: str = "",
    finish_reason: str = "tool_calls",
) -> CompletionResult:
    return CompletionResult(
        content=content,
        tool_calls=tool_calls,
        chip_id="cheap",
        model="deepseek-flash",
        endpoint="https://example.invalid/chat/completions",
        prompt_tokens=200,
        completion_tokens=40,
        finish_reason=finish_reason,
    )


def _policy_cfg(**overrides: Any) -> DiscordDoorwayConfig:
    policies = {
        CH_FAMILY: ChannelPolicy(
            channel_id=CH_FAMILY,
            kind="family",
            author_mode="allowlist",
            author_allowlist_ids=(SOFIA, MOCHI, AZOTH, MORGANA),
            listen_only=False,
            summary_enabled=True,
            read_access_enabled=None,  # resident_specific_existing
            reaction_visibility_enabled=True,
            name_wake_enabled=True,
        ),
        CH_RESIDENTS: ChannelPolicy(
            channel_id=CH_RESIDENTS,
            kind="residents",
            author_mode="role",
            author_role_ids=(ROLE_RESIDENT, ROLE_KEEPER),
            listen_only=False,
            summary_enabled=False,
            read_access_enabled=False,
            reaction_visibility_enabled=True,
            name_wake_enabled=True,
        ),
        CH_HUMANS: ChannelPolicy(
            channel_id=CH_HUMANS,
            kind="humans",
            author_mode="role",
            author_role_ids=(ROLE_HUMAN, ROLE_KEEPER),
            listen_only=True,
            summary_enabled=False,
            read_access_enabled=False,
            reaction_visibility_enabled=False,
            name_wake_enabled=False,
        ),
    }
    base: dict[str, Any] = {
        "enabled": True,
        "chip": "cheap",
        "bot_user_id": AZOTH,
        "display_name": "Azoth",
        "guild_whitelist_ids": (GUILD,),
        "channel_whitelist_ids": (CH_FAMILY,),
        "dm_enabled": True,
        "dm_whitelist_user_ids": (SOFIA,),
        "sofia_user_ids": (SOFIA,),
        "resident_bot_user_ids": (AZOTH, MORGANA),
        "porch_read_access_enabled": True,
        "porch_read_access_channel_ids": (CH_FAMILY,),
        "channel_policies": policies,
        "ambient_min_messages": 1,
        "ambient_max_messages": 1,
        "ambient_settle_wait_seconds": 0.0,
        "ambient_min_decision_interval_seconds": 0.0,
        "post_speak_cooldown_seconds": 0.0,
        "per_person_direct_cooldown_seconds": 0.0,
    }
    base.update(overrides)
    return DiscordDoorwayConfig(**base)


def test_config_parses_sentinel_and_unknown_channel_closed(tmp_path: Path) -> None:
    cfg_path = tmp_path / "discord.json"
    cfg_path.write_text(
        json.dumps(
            {
                "enabled": True,
                "guild_whitelist_ids": [GUILD],
                "bot_user_id": AZOTH,
                "porch_read_access_enabled": False,
                "porch_read_access_channel_ids": [],
                "channel_policies": {
                    CH_FAMILY: {
                        "kind": "family",
                        "author_mode": "allowlist",
                        "author_allowlist_ids": [SOFIA, MOCHI, AZOTH, MORGANA],
                        "listen_only": False,
                        "summary_enabled": True,
                        "read_access_enabled": "resident_specific_existing",
                        "reaction_visibility_enabled": True,
                        "name_wake_enabled": True,
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    loaded = load_discord_config(cfg_path)
    assert loaded.is_channel_allowed(CH_FAMILY) is True
    assert loaded.is_channel_allowed(CH_GENERAL) is False
    # Morgana-style resident_specific_existing inherits False cleanly!
    assert loaded.is_porch_read_enabled_for(CH_FAMILY) is False
    assert loaded.is_porch_summary_enabled_for(CH_FAMILY) is True


def test_family_allowlist_residents_role_blocklist_and_dm() -> None:
    hf = HouseFilter(_policy_cfg(author_blocklist_ids=(MOCHI,)))

    # Unknown channel (#general) closed even though bot can see it
    assert hf.handle_event(DiscordEvent("message_create", "g1", SOFIA, CH_GENERAL, GUILD, mentions_bot=True))["reason"] == "channel_not_whitelisted"

    # #family-porch allowlist blocks outsider, allows Sofia
    assert hf.handle_event(DiscordEvent("message_create", "f1", OUTSIDER, CH_FAMILY, GUILD, mentions_bot=True))["reason"] == "author_not_allowlisted"
    ok_fam = hf.handle_event(DiscordEvent("message_create", "f2", SOFIA, CH_FAMILY, GUILD, mentions_bot=True, ts=100.0))
    assert ok_fam["wake"] is True and ok_fam["author_mode"] == "allowlist" and ok_fam["channel_kind"] == "family"

    # Blocklist ALWAYS wins (even in allowlist / role rooms!)
    assert hf.handle_event(DiscordEvent("message_create", "b1", MOCHI, CH_FAMILY, GUILD, mentions_bot=True))["reason"] == "author_blocked"
    assert hf.handle_event(DiscordEvent("message_create", "b2", MOCHI, CH_RESIDENTS, GUILD, mentions_bot=True, author_role_ids=(ROLE_RESIDENT,)))["reason"] == "author_blocked"

    # #residents role mode: allows Resident & Keeper, blocks Human role & missing roles for strangers
    ev_res = normalize_discord_message(
        {"id": "r1", "channel_id": CH_RESIDENTS, "guild_id": GUILD, "content": "hi", "author": {"id": OUTSIDER, "username": "peer"}, "member": {"roles": [ROLE_RESIDENT]}, "mentions": [{"id": AZOTH}]},
        hf.config,
    )
    res_ok = hf.handle_event(ev_res)
    assert res_ok["wake"] is True and res_ok["author_mode"] == "role" and res_ok["channel_kind"] == "residents"

    ev_keep = normalize_discord_message(
        {"id": "r2", "channel_id": CH_RESIDENTS, "guild_id": GUILD, "content": "hi", "author": {"id": OUTSIDER, "username": "keeper"}, "member": {"roles": [ROLE_KEEPER]}, "mentions": [{"id": AZOTH}]},
        hf.config,
    )
    assert hf.handle_event(ev_keep)["wake"] is True

    ev_hum = normalize_discord_message(
        {"id": "r3", "channel_id": CH_RESIDENTS, "guild_id": GUILD, "content": "hi", "author": {"id": OUTSIDER, "username": "guest"}, "member": {"roles": [ROLE_HUMAN]}, "mentions": [{"id": AZOTH}]},
        hf.config,
    )
    assert hf.handle_event(ev_hum)["reason"] == "author_role_not_allowed"

    # Missing roles fail closed for non-exempt outsider, allowed for Sofia / resident bot
    assert hf.handle_event(DiscordEvent("message_create", "r4", OUTSIDER, CH_RESIDENTS, GUILD, mentions_bot=True, author_role_ids=()))["reason"] == "author_roles_missing"
    assert hf.handle_event(DiscordEvent("message_create", "r5", SOFIA, CH_RESIDENTS, GUILD, mentions_bot=True, author_role_ids=(), ts=200.0))["wake"] is True
    assert hf.handle_event(DiscordEvent("message_create", "r6", MORGANA, CH_RESIDENTS, GUILD, mentions_bot=True, author_role_ids=(), ts=300.0))["wake"] is True

    # DM rules unchanged (Sofia only)
    assert hf.handle_event(DiscordEvent("message_create", "dm1", OUTSIDER, "dm_1", None, is_dm=True))["reason"] == "dm_not_whitelisted"
    assert hf.handle_event(DiscordEvent("message_create", "dm2", SOFIA, "dm_2", None, is_dm=True, ts=400.0))["wake"] is True

    # Reaction checks member roles in role rooms
    rx_bad = normalize_discord_reaction(
        {"channel_id": CH_RESIDENTS, "guild_id": GUILD, "message_id": "m1", "user_id": OUTSIDER, "emoji": {"name": "✨"}, "member": {"roles": [ROLE_HUMAN]}},
        hf.config,
    )
    assert hf.handle_reaction_event(rx_bad)["reason"] == "author_role_not_allowed"


def test_listen_only_strips_speak_refuses_salvage_and_per_channel_switches(tmp_path: Path) -> None:
    cfg = _policy_cfg(allow_edit_own=True)
    # Per-channel summary/read/reaction/name switches follow policy
    assert cfg.is_porch_summary_enabled_for(CH_FAMILY) is True
    assert cfg.is_porch_read_enabled_for(CH_FAMILY) is True  # inherited resident_specific_existing
    assert cfg.is_porch_summary_enabled_for(CH_RESIDENTS) is False
    assert cfg.is_porch_read_enabled_for(CH_RESIDENTS) is False
    assert cfg.is_reaction_visibility_enabled_for(CH_RESIDENTS) is True
    assert cfg.is_reaction_visibility_enabled_for(CH_HUMANS) is False
    assert cfg.is_name_wake_enabled_for(CH_HUMANS) is False

    # listen_only (#humans) strips speak, edit_own, propose_summary, and react (since reaction_visibility=false)
    hum_tools = [s["name"] for s in build_discord_tool_schemas(cfg, channel_id=CH_HUMANS)]
    assert "discord_speak" not in hum_tools
    assert "discord_edit_own" not in hum_tools
    assert "discord_propose_porch_summary" not in hum_tools
    assert "discord_react" not in hum_tools
    assert "discord_silence" in hum_tools

    # Even if model tries to call discord_speak OR return plain text salvage on listen_only -> REFUSED!
    sdir = tmp_path / "shelf"
    sdir.mkdir()
    (sdir / "format_discord.md").write_text("PORCH_OK", encoding="utf-8")
    ddir = tmp_path / "discord"
    ddir.mkdir()
    write_approved_porch_summary(CH_FAMILY, "seed", actor="sofia", discord_dir=ddir)
    log = DoorwayMetadataLog(ddir / "doorway.jsonl")
    posted: list[str] = []

    def _h(req: httpx.Request) -> httpx.Response:
        posted.append(str(req.url))
        return httpx.Response(200, json={"id": "should_not_exist"})

    with httpx.Client(transport=httpx.MockTransport(_h)) as hc:
        rest = DiscordRestClient("tok", http_client=hc)
        res_spk = run_discord_wake(
            {"wake_id": "w_lo_spk", "reason": "direct", "channel_id": CH_HUMANS, "guild_id": GUILD, "listen_only": True, "channel_kind": "humans", "author_mode": "role", "context": []},
            cfg=cfg,
            house_filter=HouseFilter(cfg),
            rest_client=rest,
            metadata_log=log,
            client=_SeqLLM([_comp((ToolCall("t1", "discord_speak", {"messages": ["nope"]}),))]),
            models_cfg=_models_cfg(),
            shelf_dir=sdir,
            library_dir=tmp_path / "lib",
            discord_dir=ddir,
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "sw",
            logs_dir=tmp_path / "logs",
            now_ts=1797702000.0,
        )
        assert res_spk.outcome == "system_silence" and res_spk.error == "listen_only"

        res_sal = run_discord_wake(
            {"wake_id": "w_lo_sal", "reason": "direct", "channel_id": CH_HUMANS, "guild_id": GUILD, "listen_only": True, "channel_kind": "humans", "author_mode": "role", "context": []},
            cfg=cfg,
            house_filter=HouseFilter(cfg),
            rest_client=rest,
            metadata_log=log,
            client=_SeqLLM([_comp((), content="Plain text leak attempt", finish_reason="stop"), _comp((), content="Plain text retry", finish_reason="stop")]),
            models_cfg=_models_cfg(),
            shelf_dir=sdir,
            library_dir=tmp_path / "lib",
            discord_dir=ddir,
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "sw",
            logs_dir=tmp_path / "logs",
            now_ts=1797702010.0,
        )
        assert res_sal.outcome == "system_silence" and res_sal.error == "listen_only"
        assert posted == []

        row = [
            r for r in log.tail(10)
            if r.get("event") == "wake_outcome" and r.get("wake_id") == "w_lo_sal"
        ][0]
        assert row["author_mode"] == "role"
        assert row["listen_only"] is True
        assert row["channel_kind"] == "humans"
        assert row["error_code"] == "listen_only"

    # Backward compatibility: empty channel_policies still uses channel_whitelist_ids + global author_allowlist_ids
    legacy_cfg = DiscordDoorwayConfig(
        enabled=True,
        bot_user_id=AZOTH,
        guild_whitelist_ids=(GUILD,),
        channel_whitelist_ids=(CH_FAMILY,),
        author_allowlist_ids=(SOFIA,),
        channel_policies={},
    )
    hf_leg = HouseFilter(legacy_cfg)
    assert hf_leg.handle_event(DiscordEvent("message_create", "l1", OUTSIDER, CH_FAMILY, GUILD, mentions_bot=True))["reason"] == "author_not_allowlisted"
    leg_ok = hf_leg.handle_event(DiscordEvent("message_create", "l2", SOFIA, CH_FAMILY, GUILD, mentions_bot=True, ts=500.0))
    assert leg_ok["wake"] is True and leg_ok["author_mode"] == "global_allowlist"

    # Inspection packet includes new visibility & room sections
    pkt = build_resident_inspection_packet(resident_slug="azoth", resident_name="Azoth", cfg=cfg, format_discord_adopted=True)
    assert "Visible != open" in pkt
    assert "Keeper role" in pkt
    assert "#residents" in pkt
    assert "#humans" in pkt
    assert "NOT enabled" in pkt
