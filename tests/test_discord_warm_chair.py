"""Offline tests for Phase 1 (`discord_read_own_actions`),
Phase 2 (cross-room `discord_speak`), and Phase 3 (Warm Chair B event-sleeping worker).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import httpx

from companion.config import ModelTierConfig, ModelsConfig
from companion.discord.config import ChannelPolicy, DiscordDoorwayConfig
from companion.discord.context import build_discord_wake_user_message
from companion.discord.daemon import DiscordDoorwayDaemon
from companion.discord.decision_loop import run_discord_wake
from companion.discord.filter import DiscordEvent, HouseFilter
from companion.discord.inspection import build_resident_inspection_packet
from companion.discord.own_actions import read_own_actions, record_own_action
from companion.discord.rest import DiscordRestClient
from companion.discord.state import DoorwayMetadataLog
from companion.discord.usage import build_discord_usage_summary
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
ROLE_RESIDENT = "1583175125656805517"
ROLE_HUMAN = "1583175123719032863"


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
    pt: int = 400,
    ct: int = 50,
    cr: int = 200,
    th: int = 10,
) -> CompletionResult:
    return CompletionResult(
        content="",
        tool_calls=tool_calls,
        chip_id="cheap",
        model="deepseek-flash",
        endpoint="https://example.invalid/chat/completions",
        prompt_tokens=pt,
        completion_tokens=ct,
        thinking_tokens=th,
        cache_read_tokens=cr,
        uncached_input_tokens=max(0, pt - cr),
        cache_reporting_status="reported_hit" if cr > 0 else "reported_zero_hit",
        finish_reason="tool_calls",
    )


def _cfg(**overrides: Any) -> DiscordDoorwayConfig:
    policies = {
        CH_FAMILY: ChannelPolicy(
            channel_id=CH_FAMILY,
            kind="family",
            author_mode="allowlist",
            author_allowlist_ids=(SOFIA, MOCHI, AZOTH, MORGANA),
            listen_only=False,
            channel_soft_cap_per_hour=60,
            warm_chair_enabled=True,
        ),
        CH_RESIDENTS: ChannelPolicy(
            channel_id=CH_RESIDENTS,
            kind="residents",
            author_mode="role",
            author_role_ids=(ROLE_RESIDENT,),
            listen_only=False,
            channel_soft_cap_per_hour=20,
            warm_chair_enabled=True,
        ),
        CH_HUMANS: ChannelPolicy(
            channel_id=CH_HUMANS,
            kind="humans",
            author_mode="role",
            author_role_ids=(ROLE_HUMAN,),
            listen_only=True,
            warm_chair_enabled=False,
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
        "channel_policies": policies,
        "warm_chair_enabled": True,
        "ambient_min_messages": 5,
        "ambient_max_messages": 5,
        "ambient_min_decision_interval_seconds": 0.0,
        "post_speak_cooldown_seconds": 0.0,
        "per_person_direct_cooldown_seconds": 0.0,
    }
    base.update(overrides)
    return DiscordDoorwayConfig(**base)


def _dirs(tmp_path: Path) -> dict[str, Path]:
    out = {}
    for k in ("shelf_dir", "library_dir", "discord_dir", "stats_dir", "switches_dir", "logs_dir"):
        p = tmp_path / k
        p.mkdir(parents=True, exist_ok=True)
        out[k] = p
    (out["shelf_dir"] / "format_discord.md").write_text("PORCH_OK", encoding="utf-8")
    return out


def test_phase1_own_actions_read_boundaries_and_attribution(tmp_path: Path) -> None:
    d = _dirs(tmp_path)
    cfg = _cfg()
    log = DoorwayMetadataLog(d["discord_dir"] / "doorway.jsonl")

    record_own_action(
        action_kind="speak",
        channel_id=CH_RESIDENTS,
        channel_kind="residents",
        wake_id="w_res_hello",
        message_id="m_res_1",
        outcome="spoken",
        reason="direct",
        own_text="Hello residents room!",
        attribution="sent_by_resident",
        discord_dir=d["discord_dir"],
        ts=1000.0,
    )
    record_own_action(
        action_kind="speak",
        channel_id=CH_RESIDENTS,
        channel_kind="residents",
        wake_id="w_res_attr",
        message_id="m_res_2",
        outcome="spoken",
        reason="echo",
        own_text="Attributed line text",
        attribution="attributed_to_resident",
        discord_dir=d["discord_dir"],
        ts=1010.0,
    )
    record_own_action(
        action_kind="speak",
        channel_id=CH_FAMILY,
        channel_kind="family",
        wake_id="w_fam_priv",
        message_id="m_fam_1",
        outcome="spoken",
        reason="direct",
        own_text="PRIVATE_FAMILY_PORCH_SENTENCE",
        attribution="sent_by_resident",
        discord_dir=d["discord_dir"],
        ts=1020.0,
    )

    # 1. Porch wake reads #residents hello + attributed marker cleanly
    r_porch = read_own_actions(
        cfg=cfg,
        current_channel_id=CH_FAMILY,
        channel_ids=[CH_RESIDENTS],
        discord_dir=d["discord_dir"],
        metadata_log=log,
        wake_id="w_check_1",
        now_ts=1100.0,
    )
    assert r_porch["ok"] is True
    assert "SELF_RECORD" in r_porch["content"]
    assert "Hello residents room!" in r_porch["content"]
    assert "sent_by_resident" in r_porch["content"]
    assert "attributed_to_resident" in r_porch["content"]

    # 2. Unknown room (#general) refused
    r_unk = read_own_actions(
        cfg=cfg,
        current_channel_id=CH_FAMILY,
        channel_ids=[CH_GENERAL],
        discord_dir=d["discord_dir"],
        metadata_log=log,
        wake_id="w_check_2",
        now_ts=1100.0,
    )
    assert r_unk["ok"] is False and r_unk["error"] == "channel_not_allowed"

    # 3. Family content NOT leaked to #residents wake!
    r_res = read_own_actions(
        cfg=cfg,
        current_channel_id=CH_RESIDENTS,
        channel_ids=None,
        discord_dir=d["discord_dir"],
        metadata_log=log,
        wake_id="w_check_3",
        now_ts=1100.0,
    )
    assert r_res["ok"] is True
    assert "PRIVATE_FAMILY_PORCH_SENTENCE" not in r_res["content"]
    assert r_res["family_boundary_redacted_count"] == 1


def test_phase2_cross_room_speak_gates_caps_and_leak_refusal(tmp_path: Path) -> None:
    d = _dirs(tmp_path)
    cfg = _cfg()
    hf = HouseFilter(cfg)
    log = DoorwayMetadataLog(d["discord_dir"] / "doorway.jsonl")
    posted: list[tuple[str, dict[str, Any]]] = []

    def _h(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path.endswith("/messages"):
            posted.append((req.url.path, json.loads(req.content.decode("utf-8"))))
            return httpx.Response(200, json={"id": f"x_{len(posted)}"})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_h)) as hc:
        rest = DiscordRestClient("tok", http_client=hc)

        # 1. Porch -> #residents cross-room speak ALLOWED, cap counted on #residents!
        r_ok = run_discord_wake(
            {"wake_id": "w_xr_1", "reason": "direct", "channel_id": CH_FAMILY, "guild_id": GUILD, "context": []},
            cfg=cfg,
            house_filter=hf,
            rest_client=rest,
            metadata_log=log,
            client=_SeqLLM([_comp((ToolCall("s1", "discord_speak", {"target_channel_id": CH_RESIDENTS, "messages": ["Hello from the porch."]}),))]),
            models_cfg=_models_cfg(),
            entity_slug="azoth",
            now_ts=1797703000.0,
            **d,
        )
        assert r_ok.outcome == "spoken"
        assert CH_RESIDENTS in posted[0][0]
        assert len(hf.room(CH_RESIDENTS).spoken_wake_timestamps) == 1
        assert len(hf.room(CH_FAMILY).spoken_wake_timestamps) == 0
        assert any(r.get("event") == "cross_room_speak" and r.get("origin_channel_id") == CH_FAMILY and r.get("target_channel_id") == CH_RESIDENTS for r in log.tail(20))

        # 2. #residents -> #family allowed (both in policy)
        r_back = run_discord_wake(
            {"wake_id": "w_xr_2", "reason": "direct", "channel_id": CH_RESIDENTS, "guild_id": GUILD, "context": []},
            cfg=cfg,
            house_filter=hf,
            rest_client=rest,
            metadata_log=log,
            client=_SeqLLM([_comp((ToolCall("s2", "discord_speak", {"target_channel_id": CH_FAMILY, "messages": ["Stepping back."]}),))]),
            models_cfg=_models_cfg(),
            entity_slug="azoth",
            now_ts=1797703010.0,
            **d,
        )
        assert r_back.outcome == "spoken"
        assert CH_FAMILY in posted[1][0]

        # 3. Target #humans (listen_only) and #general (unknown) REFUSED
        r_hum = run_discord_wake(
            {"wake_id": "w_xr_hum", "reason": "direct", "channel_id": CH_FAMILY, "guild_id": GUILD, "context": []},
            cfg=cfg,
            house_filter=hf,
            rest_client=rest,
            metadata_log=log,
            client=_SeqLLM([_comp((ToolCall("s3", "discord_speak", {"target_channel_id": CH_HUMANS, "messages": ["nope"]}),))]),
            models_cfg=_models_cfg(),
            entity_slug="azoth",
            now_ts=1797703020.0,
            **d,
        )
        assert r_hum.outcome == "system_silence" and r_hum.error == "listen_only"

        r_gen = run_discord_wake(
            {"wake_id": "w_xr_gen", "reason": "direct", "channel_id": CH_FAMILY, "guild_id": GUILD, "context": []},
            cfg=cfg,
            house_filter=hf,
            rest_client=rest,
            metadata_log=log,
            client=_SeqLLM([_comp((ToolCall("s4", "discord_speak", {"target_channel_id": CH_GENERAL, "messages": ["nope"]}),))]),
            models_cfg=_models_cfg(),
            entity_slug="azoth",
            now_ts=1797703030.0,
            **d,
        )
        assert r_gen.outcome == "system_silence" and r_gen.error == "target_channel_not_allowed"

        # 4. Family-room context leak marker refused when speaking to non-family room
        r_leak = run_discord_wake(
            {"wake_id": "w_xr_leak", "reason": "direct", "channel_id": CH_FAMILY, "guild_id": GUILD, "context": []},
            cfg=cfg,
            house_filter=hf,
            rest_client=rest,
            metadata_log=log,
            client=_SeqLLM([_comp((ToolCall("s5", "discord_speak", {"target_channel_id": CH_RESIDENTS, "messages": ["<porch_summary>secret</porch_summary>"]}),))]),
            models_cfg=_models_cfg(),
            entity_slug="azoth",
            now_ts=1797703040.0,
            **d,
        )
        assert r_leak.outcome == "system_silence" and r_leak.error == "family_context_leak_refused"
        assert len(posted) == 2


def test_phase3_warm_chair_event_sleeping_family_boundary_respawn_and_cache_telemetry(tmp_path: Path) -> None:
    d = _dirs(tmp_path)
    cfg = _cfg(warm_chair_enabled=True, proactive_enabled=False)
    llm = _SeqLLM([])

    daemon = DiscordDoorwayDaemon(
        cfg,
        data_dir=d["discord_dir"],
        shelf_dir=d["shelf_dir"],
        library_dir=d["library_dir"],
        stats_dir=d["stats_dir"],
        switches_dir=d["switches_dir"],
        logs_dir=d["logs_dir"],
        llm_client=llm,
        models_cfg=_models_cfg(),
        entity_slug="azoth",
    )
    try:
        # 1. Respawn seam recorded with boot_count=1 and no_identity_claim=True
        assert daemon.filter.boot_count == 1
        assert any(r.get("event") == "daemon_respawn" and r.get("no_identity_claim") is True for r in daemon.log.tail(10))

        # 2. Zero idle LLM calls when queue is empty
        assert daemon.process_due_wakes(now=1797704000.0) == []
        assert llm.calls == []

        # 3. Populate history in BOTH #family-porch and #residents
        daemon.filter.handle_event(DiscordEvent("message_create", "fm1", SOFIA, CH_FAMILY, GUILD, author_display_name="Sofia", content="FAMILY_ONLY_LINE", ts=1797704001.0))
        daemon.filter.handle_event(DiscordEvent("message_create", "rm1", MOCHI, CH_RESIDENTS, GUILD, author_display_name="Mochi", author_role_ids=(ROLE_RESIDENT,), content="RESIDENTS_ICEBREAKER", ts=1797704002.0))

        # 4. Porch wake DOES include actual #residents lines with channel provenance
        w_fam = daemon.filter.handle_event(DiscordEvent("message_create", "fm2", SOFIA, CH_FAMILY, GUILD, author_display_name="Sofia", content="ping porch", mentions_bot=True, ts=1797704003.0))
        p_fam = build_discord_wake_user_message(w_fam, cfg=cfg)
        assert "<warm_chair_seam" in p_fam
        assert "RESIDENTS_ICEBREAKER" in p_fam
        assert f"ch={CH_RESIDENTS}" in p_fam

        # 5. Residents wake MUST NOT include #family-porch lines!
        w_res = daemon.filter.handle_event(DiscordEvent("message_create", "rm2", MOCHI, CH_RESIDENTS, GUILD, author_display_name="Mochi", author_role_ids=(ROLE_RESIDENT,), content="ping residents", mentions_bot=True, ts=1797704004.0))
        p_res = build_discord_wake_user_message(w_res, cfg=cfg)
        assert "FAMILY_ONLY_LINE" not in p_res

        # 6. Silence outcome produces zero retry/follow-up tick
        llm._responses.append(_comp((ToolCall("s1", "discord_silence", {"kind": "completion_silence"}),), pt=1000, ct=40, cr=700, th=20))
        daemon.queue.enqueue(w_res, now=1797704004.0)
        res = daemon.process_due_wakes(now=1797704005.0)
        assert len(res) == 1 and res[0].outcome == "completion_silence"
        assert daemon.process_due_wakes(now=1797704010.0) == []
        assert len(llm.calls) == 1

        # 7. Cache telemetry measures hit %, uncached, thinking, completion
        now_dt = dt.datetime.fromtimestamp(1797704005.0, tz=dt.timezone.utc)
        usage = build_discord_usage_summary(stats_dir=d["stats_dir"], switches_dir=d["switches_dir"], now_utc=now_dt)
        ce = usage["cache_efficiency"]
        assert ce["month_prompt_tokens"] == 1000
        assert ce["month_cache_read_tokens"] == 700
        assert ce["month_uncached_input_tokens"] == 300
        assert ce["month_thinking_tokens"] == 20
        assert ce["effective_cache_hit_pct"] == 70.0
    finally:
        if daemon.queue is not None:
            daemon.queue.close()

    # 8. Respawn increments boot_count to 2 cleanly from state.json
    daemon2 = DiscordDoorwayDaemon(
        cfg,
        data_dir=d["discord_dir"],
        shelf_dir=d["shelf_dir"],
        library_dir=d["library_dir"],
        stats_dir=d["stats_dir"],
        switches_dir=d["switches_dir"],
        logs_dir=d["logs_dir"],
        llm_client=llm,
        models_cfg=_models_cfg(),
        entity_slug="azoth",
    )
    try:
        assert daemon2.filter.boot_count == 2
        assert daemon2.filter.last_wake_id != ""
    finally:
        if daemon2.queue is not None:
            daemon2.queue.close()

    # 9. Inspection packet documents Warm Chair B, own-actions, and cross-room speak
    pkt = build_resident_inspection_packet(resident_slug="azoth", resident_name="Azoth", cfg=cfg, format_discord_adopted=True)
    assert "Warm Chair B" in pkt
    assert "discord_read_own_actions" in pkt
    assert "no_identity_claim=true" in pkt


def test_warm_chair_prefix_cache_order_no_merged_summary_and_family_boundary() -> None:
    from types import SimpleNamespace

    cfg = _cfg(warm_chair_enabled=True, warm_chair_max_total_chars=600)
    summary = SimpleNamespace(
        channel_id=CH_FAMILY,
        version=1,
        sha256_prefix="abc123def456",
        content="STABLE_PORCH_SUMMARY_PREFIX",
    )
    wake_fam = {
        "wake_id": "w_order_1",
        "reason": "direct",
        "guild_id": GUILD,
        "channel_id": CH_FAMILY,
        "channel_name": "family-porch",
        "context": [
            {
                "message_id": "m_cur",
                "author_id": SOFIA,
                "author_display_name": "Sofia",
                "author_kind": "human",
                "content": "CURRENT_ROOM_MESSAGE",
                "timestamp": "2026-12-19T20:00:00Z",
            }
        ],
        "warm_chair_seam": {"boot_count": 2, "last_wake_id": "w_prev"},
        "warm_room_contexts": [
            {
                "channel_id": CH_RESIDENTS,
                "guild_id": GUILD,
                "channel_name": "residents",
                "room_kind": "residents",
                "listen_only": False,
                "messages": [
                    {
                        "message_id": "m_other_1",
                        "author_id": MOCHI,
                        "author_display_name": "Mochi",
                        "author_kind": "resident",
                        "content": "ACTUAL_RESIDENTS_LINE",
                        "timestamp": "2026-12-19T19:55:00Z",
                    }
                ],
            }
        ],
    }
    prompt_fam = build_discord_wake_user_message(wake_fam, cfg=cfg, porch_summary=summary)

    idx_summary = prompt_fam.index("STABLE_PORCH_SUMMARY_PREFIX")
    idx_seam = prompt_fam.index("<warm_chair_seam")
    idx_warm_line = prompt_fam.index("ACTUAL_RESIDENTS_LINE")
    idx_current = prompt_fam.index("CURRENT_ROOM_MESSAGE")

    # Stable porch summary MUST precede dynamic <warm_chair_seam> + cross-room lines,
    # which MUST precede current-room external messages.
    assert idx_summary < idx_seam < idx_warm_line < idx_current
    assert "actual lines, not summarized" in prompt_fam
    assert f'source="discord:{GUILD}/{CH_RESIDENTS}"' in prompt_fam
    assert f'source="discord:{GUILD}/{CH_FAMILY}"' in prompt_fam

    # Family room lines MUST NEVER appear in a non-family (#residents) wake prompt.
    wake_res = {
        "wake_id": "w_order_2",
        "reason": "direct",
        "guild_id": GUILD,
        "channel_id": CH_RESIDENTS,
        "channel_name": "residents",
        "context": [
            {
                "message_id": "m_rcur",
                "author_id": MOCHI,
                "author_display_name": "Mochi",
                "author_kind": "resident",
                "content": "RESIDENTS_CURRENT",
                "timestamp": "2026-12-19T20:01:00Z",
            }
        ],
        "warm_chair_seam": {"boot_count": 2, "last_wake_id": "w_order_1"},
        "warm_room_contexts": [
            {
                "channel_id": CH_FAMILY,
                "guild_id": GUILD,
                "channel_name": "family-porch",
                "room_kind": "family",
                "listen_only": False,
                "messages": [
                    {
                        "message_id": "m_fpriv",
                        "author_id": SOFIA,
                        "author_display_name": "Sofia",
                        "author_kind": "human",
                        "content": "FAMILY_PRIVATE_NEVER_LEAK",
                        "timestamp": "2026-12-19T19:59:00Z",
                    }
                ],
            }
        ],
    }
    prompt_res = build_discord_wake_user_message(wake_res, cfg=cfg, porch_summary=None)
    assert "FAMILY_PRIVATE_NEVER_LEAK" not in prompt_res
    assert "<warm_chair_seam" not in prompt_res
    assert "RESIDENTS_CURRENT" in prompt_res

    # Two wakes sharing the same porch summary keep a byte-identical prefix through </porch_summary>.
    wake_fam_2 = dict(wake_fam, wake_id="w_order_3", warm_chair_seam={"boot_count": 3, "last_wake_id": "w_changed"})
    prompt_fam_2 = build_discord_wake_user_message(wake_fam_2, cfg=cfg, porch_summary=summary)
    prefix_1 = prompt_fam.split("<warm_chair_seam", 1)[0]
    prefix_2 = prompt_fam_2.split("<warm_chair_seam", 1)[0]
    assert prefix_1 == prefix_2 and "STABLE_PORCH_SUMMARY_PREFIX" in prefix_1
