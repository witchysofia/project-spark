"""Offline tests for wake-based soft caps, 30-min soft-cap sleep clamp,
direct-through-soft-cap, deliberate sleep sanctity, state migration, and knock seeds.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import pytest

from companion.config import ModelTierConfig, ModelsConfig
from companion.discord.config import ChannelPolicy, DiscordDoorwayConfig, load_discord_config
from companion.discord.context import build_discord_wake_user_message
from companion.discord.decision_loop import run_discord_wake
from companion.discord.filter import DiscordEvent, HouseFilter, ReactionEvent
from companion.discord.knock_seeds import (
    consume_oldest_knock_seed,
    drop_knock_seed,
    list_knock_seeds,
    park_knock_seed,
)
from companion.discord.state import DoorwayMetadataLog
from companion.llm.client import CompletionResult, ToolCall

GUILD = "1583173966128742564"
CH_FAMILY = "1583886586372948049"
CH_RESIDENTS = "1583175149639696488"
CH_HUMANS = "1583175151992963292"

SOFIA = "234861338432765952"
MOCHI = "1582894365066657924"
AZOTH = "1583877659987943527"
MORGANA = "1583878059671560306"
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


def _cfg(**overrides: Any) -> DiscordDoorwayConfig:
    policies = {
        CH_FAMILY: ChannelPolicy(
            channel_id=CH_FAMILY,
            kind="family",
            author_mode="allowlist",
            author_allowlist_ids=(SOFIA, MOCHI, AZOTH, MORGANA),
            listen_only=False,
            channel_soft_cap_per_hour=60,
            proactive_enabled=False,
            proactive_seed_required=False,
            reaction_visibility_enabled=True,
            name_wake_enabled=True,
        ),
        CH_RESIDENTS: ChannelPolicy(
            channel_id=CH_RESIDENTS,
            kind="residents",
            author_mode="role",
            author_role_ids=(ROLE_RESIDENT, ROLE_KEEPER),
            listen_only=False,
            channel_soft_cap_per_hour=20,
            proactive_enabled=True,
            proactive_seed_required=True,
            reaction_visibility_enabled=True,
            name_wake_enabled=True,
        ),
    }
    base: dict[str, Any] = {
        "enabled": True,
        "chip": "cheap",
        "bot_user_id": AZOTH,
        "display_name": "Azoth",
        "guild_whitelist_ids": (GUILD,),
        "channel_whitelist_ids": (CH_FAMILY,),
        "sofia_user_ids": (SOFIA,),
        "resident_bot_user_ids": (AZOTH, MORGANA),
        "sofia_exempt_soft_cap": True,
        "sofia_exempt_deliberate_sleep": False,
        "channel_soft_cap_per_hour": 20,
        "hard_cap_per_day": 300,
        "soft_cap_sleep_min_hours": 0.25,
        "soft_cap_sleep_max_hours": 0.5,
        "goodbye_window_seconds": 300.0,
        "channel_policies": policies,
        "ambient_min_decision_interval_seconds": 0.0,
        "post_speak_cooldown_seconds": 0.0,
        "per_person_direct_cooldown_seconds": 0.0,
    }
    base.update(overrides)
    return DiscordDoorwayConfig(**base)


def test_two_message_wake_counts_one_and_per_channel_cap_60() -> None:
    cfg = _cfg()
    hf = HouseFilter(cfg, rng=random.Random(0))

    # A 2-message spoken wake counts as 1 toward the soft cap (NOT 2), while sent_day tracks both messages!
    r1 = hf.record_decision(
        channel_id=CH_FAMILY,
        reason="direct",
        outcome="spoken",
        spoke=True,
        sent_count=2,
        trigger_author_id=MOCHI,
        ts=1000.0,
    )
    assert r1["cap_count_unit"] == "wake"
    assert r1["cap_limit"] == 60
    assert r1["cap_used"] == 1
    assert r1["soft_cap"] is False
    assert len(hf.room(CH_FAMILY).sent_timestamps) == 2
    assert len(hf.sent_day) == 2

    # Residents room uses its own per-channel soft cap (20)
    rr = hf.record_decision(
        channel_id=CH_RESIDENTS,
        reason="direct",
        outcome="spoken",
        spoke=True,
        sent_count=2,
        trigger_author_id=MOCHI,
        ts=1000.0,
    )
    assert rr["cap_limit"] == 20
    assert rr["cap_used"] == 1

    # Filling 59 more spoken wakes hits family cap at 60 and clamps soft-cap sleep <= 30 min (1800s)
    last_res = {}
    for i in range(59):
        last_res = hf.record_decision(
            channel_id=CH_FAMILY,
            reason="direct",
            outcome="spoken",
            spoke=True,
            sent_count=1,
            trigger_author_id=MOCHI,
            ts=1001.0 + i,
        )
    assert last_res["soft_cap"] is True
    assert last_res["cap_used"] == 60
    assert last_res["sleep_kind"] == "soft_cap"
    room = hf.room(CH_FAMILY)
    assert room.sleep_until - room.goodbye_until <= 1800.0 + 1e-6


def test_direct_wakes_through_soft_cap_but_ambient_and_deliberate_sleep_hold() -> None:
    hf = HouseFilter(_cfg(ambient_min_messages=1, ambient_max_messages=1))
    room = hf.room(CH_FAMILY)
    room.goodbye_until = 1000.0
    room.sleep_until = 2800.0  # 30 min soft-cap sleep

    # Direct tag from Mochi (non-Sofia allowed author) WAKES through soft-cap sleep!
    direct_res = hf.handle_event(
        DiscordEvent("message_create", "d1", MOCHI, CH_FAMILY, GUILD, content="hey", mentions_bot=True, ts=1500.0)
    )
    assert direct_res["wake"] is True
    assert direct_res["direct_through_soft_cap"] is True
    assert direct_res["sleep_kind"] == "soft_cap"
    assert "soft_cap_note:" in build_discord_wake_user_message(direct_res, cfg=hf.config)

    # Ambient, name-wake, and reaction are ALL held during soft-cap sleep!
    amb_res = hf.handle_event(
        DiscordEvent("message_create", "a1", MOCHI, CH_FAMILY, GUILD, content="ambient chatter", ts=1510.0)
    )
    assert amb_res["wake"] is False and amb_res["reason"] == "sleeping" and amb_res["sleep_kind"] == "soft_cap"
    nw_res = hf.handle_event(
        DiscordEvent("message_create", "n1", MOCHI, CH_FAMILY, GUILD, content="Azoth around?", ts=1520.0)
    )
    assert nw_res["wake"] is False and nw_res["reason"] == "sleeping" and nw_res["sleep_kind"] == "soft_cap"
    rx_res = hf.handle_reaction_event(
        ReactionEvent("add", CH_FAMILY, GUILD, "d1", MOCHI, "✨", target_author_id=AZOTH, ts=1530.0)
    )
    assert rx_res["wake"] is False and rx_res["reason"] == "sleeping" and rx_res["sleep_kind"] == "soft_cap"

    # Deliberate sleep remains sacred: even Sofia is held!
    hf.set_deliberate_sleep(3600.0, ts=1600.0)
    sof_del = hf.handle_event(
        DiscordEvent("message_create", "s1", SOFIA, CH_FAMILY, GUILD, content="ping", mentions_bot=True, ts=1700.0)
    )
    assert sof_del["wake"] is False and sof_del["reason"] == "sleeping" and sof_del["sleep_kind"] == "deliberate"


def test_config_clamp_and_legacy_state_sleep_migration(tmp_path: Path) -> None:
    # Legacy config with soft_cap_sleep_max_hours=3.0 clamps hard to 0.5h (30 min) and flags it!
    cfg_path = tmp_path / "discord.json"
    cfg_path.write_text(
        json.dumps(
            {
                "enabled": True,
                "guild_whitelist_ids": [GUILD],
                "channel_whitelist_ids": [CH_FAMILY],
                "bot_user_id": AZOTH,
                "soft_cap_sleep_min_hours": 1.0,
                "soft_cap_sleep_max_hours": 3.0,
            }
        ),
        encoding="utf-8",
    )
    cfg = load_discord_config(cfg_path)
    assert cfg.soft_cap_sleep_max_hours == 0.5
    assert cfg.soft_cap_sleep_min_hours == 0.5
    assert cfg.soft_cap_sleep_clamped is True

    # Legacy v3 state with 88.6-min soft-cap sleep (like Azoth live state) clamps on load!
    hf = HouseFilter(cfg)
    hf.load_state(
        {
            "version": 3,
            "disabled": False,
            "sent_day": [1000.0, 1001.0],
            "rooms": {
                CH_FAMILY: {
                    "sent_timestamps": [1000.0, 1001.0],
                    "goodbye_until": 1000.0,
                    "sleep_until": 1000.0 + 5316.0,  # 88.6 min
                },
                CH_RESIDENTS: {
                    "sent_timestamps": [],
                    "goodbye_until": 0.0,
                    "sleep_until": 9999.0,  # unidentifiable start -> reported, untouched
                },
            },
        }
    )
    assert hf.room(CH_FAMILY).sleep_until == 1000.0 + 1800.0
    assert hf.room(CH_FAMILY).soft_cap_sleep_clamped is True
    assert len(hf.room(CH_FAMILY).sent_timestamps) == 2  # preserved as history
    assert hf.room(CH_FAMILY).spoken_wake_timestamps == []
    assert hf.room(CH_RESIDENTS).sleep_until == 9999.0
    assert any("clamped" in n for n in hf.migration_notes)
    assert any("no goodbye_until start" in n for n in hf.migration_notes)


def test_knock_seeds_park_consume_expire_drop_and_proactive_gate(tmp_path: Path) -> None:
    ddir = tmp_path / "discord"
    log = DoorwayMetadataLog(ddir / "doorway.jsonl")
    cfg = _cfg(proactive_min_interval_seconds=600.0, proactive_max_interval_seconds=600.0)
    hf = HouseFilter(cfg, rng=random.Random(0))

    # First sweep only schedules next window (never auto-posts on boot!)
    assert hf.sweep_proactive_wakes(now=1000.0, discord_dir=ddir, metadata_log=log) == []
    assert hf.room(CH_RESIDENTS).next_proactive_ts == 1600.0

    # When due with seed_required=True and NO seeds -> skipped/system_silence (ZERO speech manufactured!)
    assert hf.sweep_proactive_wakes(now=1700.0, discord_dir=ddir, metadata_log=log) == []
    assert any(r.get("event") == "proactive_skipped_no_seed" for r in log.tail(10))

    # Park 1 expired seed, 1 dropped seed, and 2 valid seeds
    s_old = park_knock_seed(CH_RESIDENTS, "SECRET_EXPIRED_SEED", author="azoth", ttl_seconds=300.0, discord_dir=ddir, metadata_log=log, ts=1000.0)
    s_drop = park_knock_seed(CH_RESIDENTS, "SECRET_DROPPED_SEED", author="azoth", ttl_seconds=86400.0, discord_dir=ddir, metadata_log=log, ts=1100.0)
    s_1 = park_knock_seed(CH_RESIDENTS, "FIRST_VALID_SEED", author="azoth", ttl_seconds=86400.0, discord_dir=ddir, metadata_log=log, ts=1200.0)
    s_2 = park_knock_seed(CH_RESIDENTS, "SECOND_VALID_SEED", author="azoth", ttl_seconds=86400.0, discord_dir=ddir, metadata_log=log, ts=1300.0)
    assert drop_knock_seed(s_drop["seed_id"], channel_id=CH_RESIDENTS, discord_dir=ddir, metadata_log=log, ts=1350.0)["ok"] is True

    # Max active count & text cap enforced
    with pytest.raises(ValueError):
        park_knock_seed(CH_RESIDENTS, "x" * 600, max_chars=500, discord_dir=ddir, ts=1400.0)

    # Next proactive due wake consumes oldest valid seed (s_1), skipping expired s_old and dropped s_drop!
    hf.room(CH_RESIDENTS).next_proactive_ts = 2000.0
    wakes = hf.sweep_proactive_wakes(now=2000.0, discord_dir=ddir, metadata_log=log)
    assert len(wakes) == 1
    assert wakes[0]["reason"] == "proactive_knock"
    assert wakes[0]["knock_seed"]["seed_id"] == s_1["seed_id"]
    rendered = build_discord_wake_user_message(wakes[0], cfg=cfg)
    assert "<knock_seed" in rendered and "FIRST_VALID_SEED" in rendered

    # Family proactive is OFF -> never fires even if seed parked
    park_knock_seed(CH_FAMILY, "SHOULD_NOT_FIRE", discord_dir=ddir, ts=2000.0)
    assert len(list_knock_seeds(CH_RESIDENTS, discord_dir=ddir, ts=2000.0)) == 1  # only s_2 remains active

    # Consume s_2 leaves none
    c2 = consume_oldest_knock_seed(CH_RESIDENTS, discord_dir=ddir, metadata_log=log, ts=2100.0)
    assert c2 is not None and c2["seed_id"] == s_2["seed_id"]
    assert consume_oldest_knock_seed(CH_RESIDENTS, discord_dir=ddir, metadata_log=log, ts=2200.0) is None

    # Metadata log contains ZERO seed bodies!
    raw_log = (ddir / "doorway.jsonl").read_text(encoding="utf-8")
    for secret in ("SECRET_EXPIRED_SEED", "SECRET_DROPPED_SEED", "FIRST_VALID_SEED", "SECOND_VALID_SEED"):
        assert secret not in raw_log

    # Resident can park a knock seed via closed-toolset `discord_knock_seed` during a normal wake
    sdir = tmp_path / "shelf"
    sdir.mkdir()
    (sdir / "format_discord.md").write_text("PORCH_OK", encoding="utf-8")
    llm = _SeqLLM([
        CompletionResult(
            content="",
            tool_calls=(
                ToolCall("k1", "discord_knock_seed", {"action": "park", "target_channel_id": CH_RESIDENTS, "text": "Follow up later"}),
                ToolCall("s1", "discord_silence", {"kind": "completion_silence"}),
            ),
            chip_id="cheap",
            model="deepseek-flash",
            endpoint="https://example.invalid/chat/completions",
            prompt_tokens=100,
            completion_tokens=40,
            finish_reason="tool_calls",
        )
    ])
    res = run_discord_wake(
        {"wake_id": "w_seed_park", "reason": "direct", "channel_id": CH_FAMILY, "guild_id": GUILD, "context": []},
        cfg=cfg,
        house_filter=hf,
        rest_client=None,
        metadata_log=log,
        client=llm,
        models_cfg=_models_cfg(),
        shelf_dir=sdir,
        library_dir=tmp_path / "lib",
        discord_dir=ddir,
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "sw",
        logs_dir=tmp_path / "logs",
        entity_slug="azoth",
        now_ts=2300.0,
    )
    assert res.outcome == "completion_silence"
    assert res.extras["knock_seed_result"]["ok"] is True
    row = [r for r in log.tail(20) if r.get("event") == "wake_outcome" and r.get("wake_id") == "w_seed_park"][0]
    assert row["cap_count_unit"] == "wake"
    assert row["cap_limit"] == 60
