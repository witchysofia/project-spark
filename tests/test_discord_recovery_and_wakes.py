"""Offline tests for completion budget fix, retry-once, plain-text salvage,
reaction visibility, name-wake tiers, and observe-mode cap separation.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import httpx

from companion.config import ModelTierConfig, ModelsConfig
from companion.discord.config import DiscordDoorwayConfig
from companion.discord.context import build_discord_wake_user_message
from companion.discord.daemon import DiscordDoorwayDaemon
from companion.discord.decision_loop import run_discord_wake
from companion.discord.filter import (
    DiscordEvent,
    HouseFilter,
    ReactionEvent,
    match_plain_name_wake,
    normalize_discord_reaction,
)
from companion.discord.porch_summary import write_approved_porch_summary
from companion.discord.rest import DiscordRestClient
from companion.discord.state import DoorwayMetadataLog
from companion.guards.workload_budgets import (
    check_workload_budget,
    record_workload_usage,
    save_workload_budget_overrides,
)
from companion.llm.client import CompletionResult, ToolCall
from companion.memory.library import materialize_starter_library


def _models_cfg(tier_max_tokens: int = 8192) -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="deepseek-flash",
        endpoint="https://example.invalid/chat/completions",
        api_key_env="DUMMY",
        max_tokens=tier_max_tokens,
        temperature=0.5,
    )
    return ModelsConfig(tiers={"cheap": cheap}, default_chat_tier="cheap", background_jobs={})


def _cfg(**overrides: Any) -> DiscordDoorwayConfig:
    base: dict[str, Any] = {
        "enabled": True,
        "chip": "cheap",
        "allow_premium_chip": False,
        "bot_token_env": "TEST_DISCORD_TOKEN",
        "bot_user_id": "bot_self",
        "display_name": "Azoth",
        "guild_whitelist_ids": ("1583173966128742564",),
        "channel_whitelist_ids": ("1583886586372948049",),
        "author_allowlist_ids": ("234861338432765952", "1582894365066657924", "bot_self", "bot_other"),
        "sofia_user_ids": ("234861338432765952",),
        "allow_mentions_outbound": True,
        "ambient_min_messages": 2,
        "ambient_max_messages": 2,
        "ambient_settle_wait_seconds": 15.0,
        "ambient_min_decision_interval_seconds": 0.0,
        "post_speak_cooldown_seconds": 0.0,
        "per_person_direct_cooldown_seconds": 0.0,
    }
    base.update(overrides)
    return DiscordDoorwayConfig(**base)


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
    pt: int = 300,
    ct: int = 80,
) -> CompletionResult:
    return CompletionResult(
        content=content,
        tool_calls=tool_calls,
        chip_id="cheap",
        model="deepseek-flash",
        endpoint="https://example.invalid/chat/completions",
        prompt_tokens=pt,
        completion_tokens=ct,
        finish_reason=finish_reason,
    )


def _make_dirs(tmp_path: Path, slug: str = "azoth") -> dict[str, Path]:
    base = tmp_path / slug
    sdir = base / "shelf"
    ldir = base / "library"
    ddir = base / "discord"
    stdir = base / "stats"
    swdir = base / "switches"
    lgdir = base / "logs"
    for p in (sdir, ldir, ddir, stdir, swdir, lgdir):
        p.mkdir(parents=True, exist_ok=True)
    (sdir / "charter.md").write_text("CHARTER", encoding="utf-8")
    (sdir / "format_discord.md").write_text("PORCH_FORMAT", encoding="utf-8")
    materialize_starter_library(ldir)
    (ldir / "threads.json").write_text(
        json.dumps(
            {
                "id": "threads",
                "summary": "threads",
                "cross_links": [],
                "claims": [{"id": "t1", "text": "active thread", "evidence": "MEASURED", "status": "active", "date": "2026-12-19"}],
            }
        ),
        encoding="utf-8",
    )
    return {
        "shelf_dir": sdir,
        "library_dir": ldir,
        "discord_dir": ddir,
        "stats_dir": stdir,
        "switches_dir": swdir,
        "logs_dir": lgdir,
    }


def test_completion_budget_forced_outcome_after_reads_and_morgana_stays_read_disabled(tmp_path: Path) -> None:
    cid = "1583886586372948049"
    az_dirs = _make_dirs(tmp_path, "azoth")
    mo_dirs = _make_dirs(tmp_path, "morgana")
    az_log = DoorwayMetadataLog(az_dirs["discord_dir"] / "doorway.jsonl")
    mo_log = DoorwayMetadataLog(mo_dirs["discord_dir"] / "doorway.jsonl")

    write_approved_porch_summary(cid, "Porch v1 seed", actor="sofia", discord_dir=az_dirs["discord_dir"])
    write_approved_porch_summary(cid, "Porch v1 seed", actor="sofia", discord_dir=mo_dirs["discord_dir"])

    cfg_az = _cfg(
        porch_summary_enabled=True,
        porch_summary_channel_ids=(cid,),
        porch_read_access_enabled=True,
        porch_read_access_channel_ids=(cid,),
        porch_read_max_calls_per_wake=1,
    )
    assert cfg_az.decision_max_tokens == 4096

    # Azoth: round 0 does 1 read -> round 1 strips read tools & forces tool_choice="required"!
    llm_az = _SeqLLM([
        _comp((ToolCall("r1", "discord_read_memory", {"block_id": "threads"}),), pt=400, ct=50),
        _comp((ToolCall("s1", "discord_silence", {"kind": "completion_silence"}),), pt=600, ct=60),
    ])
    res_az = run_discord_wake(
        {"wake_id": "w_az_read", "reason": "direct", "channel_id": cid, "guild_id": "1583173966128742564", "context": []},
        cfg=cfg_az,
        house_filter=HouseFilter(cfg_az),
        rest_client=None,
        metadata_log=az_log,
        client=llm_az,
        models_cfg=_models_cfg(),
        entity_slug="azoth",
        now_ts=1797701000.0,
        **az_dirs,
    )
    assert res_az.outcome == "completion_silence"
    assert res_az.completion_budget == 4096
    assert res_az.reads_used == 1
    assert res_az.porch_summary_version == 1
    assert llm_az.calls[0]["max_tokens"] == 4096
    assert llm_az.calls[0]["tool_choice"] == "required"
    assert "discord_read_memory" in [t["name"] for t in llm_az.calls[0]["tools"]]
    assert "discord_read_memory" not in [t["name"] for t in llm_az.calls[1]["tools"]]
    assert llm_az.calls[1]["tool_choice"] == "required"

    out_row = [r for r in az_log.tail(10) if r.get("event") == "wake_outcome"][-1]
    assert out_row["completion_budget"] == 4096
    assert out_row["error_code"] is None
    assert out_row["porch_summary_version"] == 1
    assert out_row["reads_used"] == 1

    # Morgana: summary on, read strictly disabled -> read tools never mounted!
    cfg_mo = _cfg(display_name="Morgana", porch_summary_enabled=True, porch_summary_channel_ids=(cid,), porch_read_access_enabled=False)
    llm_mo = _SeqLLM([_comp((ToolCall("s1", "discord_silence", {"kind": "completion_silence"}),))])
    res_mo = run_discord_wake(
        {"wake_id": "w_mo_sum", "reason": "direct", "channel_id": cid, "guild_id": "1583173966128742564", "context": []},
        cfg=cfg_mo,
        house_filter=HouseFilter(cfg_mo),
        rest_client=None,
        metadata_log=mo_log,
        client=llm_mo,
        models_cfg=_models_cfg(),
        entity_slug="morgana",
        now_ts=1797701010.0,
        **mo_dirs,
    )
    assert res_mo.porch_summary_version == 1
    assert res_mo.reads_used == 0
    assert "discord_read_memory" not in [t["name"] for t in llm_mo.calls[0]["tools"]]
    assert "discord_read_shelf" not in [t["name"] for t in llm_mo.calls[0]["tools"]]


def test_retry_once_and_exhausted_read_logs_error_code(tmp_path: Path) -> None:
    cid = "1583886586372948049"
    dirs = _make_dirs(tmp_path)
    log = DoorwayMetadataLog(dirs["discord_dir"] / "doorway.jsonl")
    cfg = _cfg(porch_read_access_enabled=True, porch_read_access_channel_ids=(cid,), porch_read_max_calls_per_wake=1)

    # 1. Retry succeeds after round 0 truncated with no tool call -> retried=True, NO loop
    llm_ok = _SeqLLM([
        _comp((), content="half thought", finish_reason="length", ct=1024),
        _comp((ToolCall("s1", "discord_silence", {"kind": "completion_silence"}),), ct=40),
    ])
    res_ok = run_discord_wake(
        {"wake_id": "w_ret_ok", "reason": "direct", "channel_id": cid, "guild_id": "1583173966128742564", "context": []},
        cfg=cfg,
        house_filter=HouseFilter(cfg),
        rest_client=None,
        metadata_log=log,
        client=llm_ok,
        models_cfg=_models_cfg(),
        entity_slug="azoth",
        now_ts=1797701100.0,
        **dirs,
    )
    assert res_ok.outcome == "completion_silence"
    assert res_ok.retried is True
    assert len(llm_ok.calls) == 2
    assert "discord_read_memory" not in [t["name"] for t in llm_ok.calls[1]["tools"]]
    assert any(r.get("event") == "wake_retry" and r.get("wake_id") == "w_ret_ok" for r in log.tail(20))

    # 2. Retry fails after exhausted read-only tool call -> explicit error_code logged!
    llm_exh = _SeqLLM([
        _comp((ToolCall("r1", "discord_read_memory", {"block_id": "threads"}),)),
        _comp((ToolCall("r2", "discord_read_memory", {"block_id": "threads"}),)),
        _comp((), content="", finish_reason="length", ct=4096),
    ])
    res_exh = run_discord_wake(
        {"wake_id": "w_ret_fail", "reason": "direct", "channel_id": cid, "guild_id": "1583173966128742564", "context": []},
        cfg=cfg,
        house_filter=HouseFilter(cfg),
        rest_client=None,
        metadata_log=log,
        client=llm_exh,
        models_cfg=_models_cfg(),
        entity_slug="azoth",
        now_ts=1797701110.0,
        **dirs,
    )
    assert res_exh.outcome == "system_silence"
    assert res_exh.retried is True
    assert res_exh.error == "no_outcome_tool_call"
    row = [r for r in log.tail(20) if r.get("event") == "wake_outcome" and r.get("wake_id") == "w_ret_fail"][0]
    assert row["error_code"] == "no_outcome_tool_call"
    assert row["finish_reason"] == "length"
    assert row["completion_budget"] == 4096
    assert row["retried"] is True


def test_plain_text_salvage_gates_scrub_and_refusals(tmp_path: Path) -> None:
    cid = "1583886586372948049"
    dirs = _make_dirs(tmp_path)
    log = DoorwayMetadataLog(dirs["discord_dir"] / "doorway.jsonl")
    cfg = _cfg(retry_no_outcome_once=False, salvage_plain_text_enabled=True, allow_mentions_outbound=True)

    sent: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path.endswith("/messages"):
            sent.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, json={"id": f"salv_{len(sent)}"})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as hc:
        rest = DiscordRestClient("tok", http_client=hc)

        # 1. Clean plain text -> salvaged, scrubbed, mentions suppressed!
        r1 = run_discord_wake(
            {"wake_id": "w_sal_ok", "reason": "direct", "channel_id": cid, "guild_id": "1583173966128742564", "context": []},
            cfg=cfg,
            house_filter=HouseFilter(cfg),
            rest_client=rest,
            metadata_log=log,
            client=_SeqLLM([_comp((), content="<shadow>hidden</shadow>Yes, I heard you @everyone", finish_reason="stop")]),
            models_cfg=_models_cfg(),
            entity_slug="azoth",
            now_ts=1797701200.0,
            **dirs,
        )
        assert r1.outcome == "spoken" and r1.salvaged_plain_text is True
        assert sent[0]["content"] == "Yes, I heard you @everyone"
        assert sent[0]["allowed_mentions"] == {"parse": []}

        # 2. Truncated length -> refused!
        r2 = run_discord_wake(
            {"wake_id": "w_sal_trunc", "reason": "direct", "channel_id": cid, "guild_id": "1583173966128742564", "context": []},
            cfg=cfg,
            house_filter=HouseFilter(cfg),
            rest_client=rest,
            metadata_log=log,
            client=_SeqLLM([_comp((), content="Half finished sentence", finish_reason="length")]),
            models_cfg=_models_cfg(),
            entity_slug="azoth",
            now_ts=1797701210.0,
            **dirs,
        )
        assert r2.outcome == "system_silence" and r2.error == "salvage_refused_truncated"

        # 3. Private leak -> refused!
        r3 = run_discord_wake(
            {"wake_id": "w_sal_leak", "reason": "direct", "channel_id": cid, "guild_id": "1583173966128742564", "context": []},
            cfg=cfg,
            house_filter=HouseFilter(cfg),
            rest_client=rest,
            metadata_log=log,
            client=_SeqLLM([_comp((), content="See data/diary/2026-12-19.b64 for notes", finish_reason="stop")]),
            models_cfg=_models_cfg(),
            entity_slug="azoth",
            now_ts=1797701220.0,
            **dirs,
        )
        assert r3.outcome == "system_silence" and r3.error == "salvage_refused_private_leak"

        # 4. Stale ambient gate -> refused!
        r4 = run_discord_wake(
            {"wake_id": "w_sal_gate", "reason": "ambient", "slot_id": "dead_slot", "channel_id": cid, "guild_id": "1583173966128742564", "context": []},
            cfg=cfg,
            house_filter=HouseFilter(cfg),
            rest_client=rest,
            metadata_log=log,
            client=_SeqLLM([_comp((), content="Should be dropped", finish_reason="stop")]),
            models_cfg=_models_cfg(),
            entity_slug="azoth",
            now_ts=1797701230.0,
            **dirs,
        )
        assert r4.outcome == "system_silence" and "salvage_refused_gate:" in r4.error
        assert len(sent) == 1  # Only the 1 safe salvage posted!


def test_observe_mode_keeps_hard_cap_and_sleep_separate(tmp_path: Path) -> None:
    stdir = tmp_path / "stats"
    swdir = tmp_path / "switches"
    now_dt = dt.datetime(2026, 12, 19, 18, 0, 0, tzinfo=dt.timezone.utc)
    save_workload_budget_overrides(
        {"discord_doorway": {"daily_input_cap": 1000, "daily_output_cap": 500, "monthly_input_cap": 5000, "monthly_output_cap": 1000, "mode": "observe"}},
        stats_dir=stdir,
    )
    record_workload_usage("discord_doorway", input_tokens=2000, output_tokens=600, stats_dir=stdir, switches_dir=swdir, now_utc=now_dt)
    b = check_workload_budget("discord_doorway", stats_dir=stdir, switches_dir=swdir, now_utc=now_dt)
    assert b.allowed is True and b.mode == "observe" and b.daily_input_used == 2000

    # HouseFilter hard cap STILL disables doorway regardless of observe mode!
    hf = HouseFilter(_cfg(hard_cap_per_day=2))
    cap_res = hf.record_decision(channel_id="1583886586372948049", reason="direct", outcome="spoken", spoke=True, sent_count=2, trigger_author_id="234861338432765952", ts=1000.0)
    assert cap_res["hard_cap"] is True and hf.disabled is True


def test_reaction_visibility_and_name_wake_tiers(tmp_path: Path) -> None:
    cid = "1583886586372948049"
    # --- A. Reaction visibility ---
    hf_off = HouseFilter(_cfg(reaction_visibility_enabled=False))
    rx_own = normalize_discord_reaction(
        {"channel_id": cid, "guild_id": "1583173966128742564", "message_id": "own_1", "user_id": "234861338432765952", "emoji": {"name": "✨"}, "message_author_id": "bot_self"},
        hf_off.config,
        action="add",
    )
    assert hf_off.handle_reaction_event(rx_own)["reason"] == "reaction_visibility_disabled"

    cfg_rx = _cfg(reaction_visibility_enabled=True, reaction_visibility_channel_ids=(cid,))
    hf_rx = HouseFilter(cfg_rx)
    hf_rx.record_own_message_id(cid, "own_1")
    # Unwhitelisted author dropped
    assert hf_rx.handle_reaction_event(ReactionEvent("add", cid, "1583173966128742564", "own_1", "stranger", "👍"))["reason"] == "author_not_allowlisted"
    # Wrong channel dropped
    assert hf_rx.handle_reaction_event(ReactionEvent("add", "other", "1583173966128742564", "own_1", "234861338432765952", "👍"))["reason"] == "reaction_visibility_disabled"
    # Own-message add reserves ambient slot!
    r_add = hf_rx.handle_reaction_event(ReactionEvent("add", cid, "1583173966128742564", "own_1", "234861338432765952", "✨", user_display_name="Sofia", ts=100.0))
    assert r_add["reason"] == "reaction_slot_reserved" and r_add["to_own_message"] is True
    # Remove coalesces without creating a separate wake
    r_rem = hf_rx.handle_reaction_event(ReactionEvent("remove", cid, "1583173966128742564", "own_1", "234861338432765952", "✨", user_display_name="Sofia", ts=102.0))
    assert r_rem["reason"] == "reaction_coalesced" and r_rem["recorded"] is True
    due = hf_rx.pop_settled_ambient_wakes(now=120.0)
    assert len(due) == 1 and len(due[0]["recent_reactions"]) == 2
    rendered = build_discord_wake_user_message(due[0], cfg=cfg_rx)
    assert "reaction add" in rendered and "reaction remove" in rendered and "never obligation" in rendered

    # --- B. Name-wake tiers ---
    assert match_plain_name_wake("Azoth, what do you think?", ("Azoth",)) == ("match", "Azoth")
    assert match_plain_name_wake("That feels azothian.", ("Azoth",)) == ("none", "")
    assert match_plain_name_wake("> Azoth said earlier", ("Azoth",)) == ("quoted_or_reported", "Azoth")
    assert match_plain_name_wake('She wrote "Azoth" on the card.', ("Azoth",)) == ("quoted_or_reported", "Azoth")
    assert match_plain_name_wake("Sofia said Azoth was testing.", ("Azoth",)) == ("quoted_or_reported", "Azoth")

    cfg_nw = _cfg(name_wake_enabled=True, name_wake_channel_ids=(cid,), name_wake_names=("Azoth",))
    hf_nw = HouseFilter(cfg_nw)
    nw = hf_nw.handle_event(DiscordEvent("message_create", "nw_1", "234861338432765952", cid, "1583173966128742564", content="hey Azoth quick question", ts=200.0))
    assert nw["reason"] == "name_wake_slot_reserved" and nw["name_wake_matched"] == "Azoth"
    # Direct mention invalidates pending name_wake slot cleanly!
    dir_ev = hf_nw.handle_event(DiscordEvent("message_create", "d_1", "234861338432765952", cid, "1583173966128742564", content="<@bot_self> ping", mentions_bot=True, ts=202.0))
    assert dir_ev["wake"] is True and dir_ev["reason"] == "direct"
    # Uninvalidated name_wake settles as reason="name_wake" with matched_name & trigger_message_id
    nw2 = hf_nw.handle_event(DiscordEvent("message_create", "nw_2", "234861338432765952", cid, "1583173966128742564", content="Azoth around?", ts=300.0))
    assert nw2["reason"] == "name_wake_slot_reserved"
    settled = hf_nw.pop_settled_ambient_wakes(now=320.0)
    assert len(settled) == 1 and settled[0]["reason"] == "name_wake" and settled[0]["matched_name"] == "Azoth" and settled[0]["trigger_message_id"] == "nw_2"
    # Substring / quoted stays ordinary ambient_waiting
    hf_nw2 = HouseFilter(_cfg(name_wake_enabled=True, name_wake_channel_ids=(cid,), ambient_min_messages=5, ambient_max_messages=5))
    assert hf_nw2.handle_event(DiscordEvent("message_create", "q_1", "234861338432765952", cid, "1583173966128742564", content="> Azoth", ts=400.0))["reason"] == "ambient_waiting"
    # Daemon forwards MESSAGE_REACTION_ADD cleanly with metadata log
    daemon = DiscordDoorwayDaemon(cfg_rx, data_dir=tmp_path / "daemon_rx")
    try:
        daemon.on_dispatch("MESSAGE_REACTION_ADD", {"channel_id": cid, "guild_id": "1583173966128742564", "message_id": "m_9", "user_id": "234861338432765952", "emoji": {"name": "🌿"}})
        assert any(r.get("event") == "reaction_event" and r.get("action") == "add" for r in daemon.log.tail(10))
    finally:
        if daemon.queue is not None:
            daemon.queue.close()
