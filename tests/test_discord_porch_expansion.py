"""Offline tests for Discord porch summary, read-only shelf/memory access, and usage/spending tracking."""

from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import override_settings

from companion.config import ModelTierConfig, ModelsConfig
from companion.discord.config import DiscordDoorwayConfig, load_discord_config
from companion.discord.decision_loop import run_discord_wake
from companion.discord.filter import HouseFilter
from companion.discord.inspection import build_resident_inspection_packet
from companion.discord.porch_summary import (
    approve_porch_summary_proposal,
    create_porch_summary_proposal,
    list_porch_summary_proposals,
    load_porch_summary,
    write_approved_porch_summary,
)
from companion.discord.read_access import read_porch_memory_block, read_porch_shelf_file
from companion.discord.rest import DiscordRestClient
from companion.discord.state import DoorwayMetadataLog
from companion.discord.usage import build_discord_usage_summary
from companion.entities import create_entity_room, entity_context
from companion.guards.engine_policy import ALLOWED_TOOLS, INTERACTIVE_HOUSE_WRITE_TOOLS
from companion.guards.workload_budgets import record_workload_usage
from companion.llm.client import CompletionResult, ToolCall
from companion.memory.cache_telemetry import load_cache_telemetry_events
from companion.memory.library import materialize_starter_library
from companion.memory.usage_rates import append_model_rate_entry


def _models_cfg() -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="deepseek-flash",
        endpoint="https://example.invalid/chat/completions",
        api_key_env="DUMMY",
        max_tokens=1024,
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
        "allow_mentions_outbound": True,
        "sofia_user_ids": ("234861338432765952",),
        "ambient_min_decision_interval_seconds": 0.0,
        "post_speak_cooldown_seconds": 0.0,
        "per_person_direct_cooldown_seconds": 0.0,
    }
    base.update(overrides)
    return DiscordDoorwayConfig(**base)


class _SequenceLLM:
    def __init__(self, responses: list[CompletionResult | BaseException]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []

    def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
        self.calls.append(kwargs)
        item = self._responses.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item


def _comp(
    tool_calls: tuple[ToolCall, ...],
    *,
    pt: int = 200,
    ct: int = 40,
    th: int = 0,
    cr: int | None = 50,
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
        uncached_input_tokens=max(0, pt - (cr or 0)),
        cache_reporting_status="reported_hit" if cr else "reported_zero_hit",
        finish_reason="tool_calls",
    )


def _setup_entity(tmp_path: Path, slug: str) -> Any:
    ent = create_entity_room(slug, display_name=slug.title(), base_dir=tmp_path)
    sdir = ent.data_dir / "shelf"
    sdir.mkdir(parents=True, exist_ok=True)
    (sdir / "charter.md").write_text(f"{slug.upper()}_CHARTER", encoding="utf-8")
    (sdir / "stance.md").write_text(f"{slug.upper()}_STANCE_CONTINUITY", encoding="utf-8")
    (sdir / "format.md").write_text("HOME_FORMAT_MUST_NEVER_LOAD", encoding="utf-8")
    (sdir / "format_discord.md").write_text(f"{slug.upper()}_PORCH_FORMAT", encoding="utf-8")
    materialize_starter_library(ent.data_dir / "library")
    (ent.data_dir / "library" / "human.json").write_text('{"block_id":"human","claims":[{"claim_id":"c_priv","text":"SECRET_HOST_NOTE"}]}', encoding="utf-8")
    (ent.data_dir / "library" / "cosmology.json").write_text('{"block_id":"cosmology","claims":[{"claim_id":"c_cos","text":"SECRET_COSMO"}]}', encoding="utf-8")
    (ent.data_dir / "library" / "threads.json").write_text(
        json.dumps(
            {
                "id": "threads",
                "summary": "Open continuity threads",
                "cross_links": [],
                "claims": [
                    {
                        "id": "thr_porch_01",
                        "text": "PORCH_CONTINUITY_THREAD_TEXT",
                        "evidence": "MEASURED",
                        "status": "active",
                        "date": "2026-12-19",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    diary_dir = ent.data_dir / "diary"
    diary_dir.mkdir(parents=True, exist_ok=True)
    (diary_dir / "2026-12-19.b64").write_text("U0VDUkVUX0RJQVJZ", encoding="utf-8")
    return ent


def test_porch_switches_defaults_and_cli_gates(tmp_path: Path) -> None:
    dflt = DiscordDoorwayConfig()
    assert dflt.porch_summary_enabled is False
    assert dflt.porch_summary_channel_ids == ()
    assert dflt.porch_read_access_enabled is False
    assert dflt.porch_read_access_channel_ids == ()
    assert ALLOWED_TOOLS["discord_doorway"].isdisjoint(INTERACTIVE_HOUSE_WRITE_TOOLS)

    az = _setup_entity(tmp_path, "azoth")
    with override_settings(BASE_DIR=tmp_path):
        # Whitelist channel first
        call_command("discord_doorway", "--entity", "azoth", "whitelist", "add-guild", "1583173966128742564", "--actor", "sofia")
        call_command("discord_doorway", "--entity", "azoth", "whitelist", "add-channel", "1583886586372948049", "--actor", "sofia")
        # Enable refused without --resident-approved
        with pytest.raises(CommandError):
            call_command("discord_doorway", "--entity", "azoth", "porch-switch", "read", "enable", "--channel", "1583886586372948049")
        # Non-whitelisted channel refused
        with pytest.raises(CommandError):
            call_command("discord_doorway", "--entity", "azoth", "porch-switch", "read", "enable", "--channel", "999999", "--resident-approved")
        # Separate switch flip leaves summary strictly off!
        call_command("discord_doorway", "--entity", "azoth", "porch-switch", "read", "enable", "--channel", "1583886586372948049", "--resident-approved", "--actor", "sofia")
        with entity_context(az):
            c = load_discord_config(az.config_dir / "discord.json")
            assert c.porch_read_access_enabled is True
            assert c.porch_read_access_channel_ids == ("1583886586372948049",)
            assert c.porch_summary_enabled is False
            assert c.porch_summary_channel_ids == ()
        # Disable flips off cleanly
        call_command("discord_doorway", "--entity", "azoth", "porch-switch", "read", "disable", "--channel", "1583886586372948049", "--actor", "sofia")
        with entity_context(az):
            c2 = load_discord_config(az.config_dir / "discord.json")
            assert c2.porch_read_access_enabled is False
            assert c2.porch_read_access_channel_ids == ()


def test_porch_summary_loading_non_instruction_and_proposal_authority(tmp_path: Path) -> None:
    az = _setup_entity(tmp_path, "azoth")
    mo = _setup_entity(tmp_path, "morgana")
    cid = "1583886586372948049"
    az_log = DoorwayMetadataLog(az.data_dir / "discord" / "doorway.jsonl")

    # Absent summary is safe even when switch enabled
    assert load_porch_summary(cid, discord_dir=az.data_dir / "discord") is None

    # Seed approved v1 summary
    seeded = write_approved_porch_summary(
        cid,
        "# Porch Summary\n- Sofia: human\n- Azoth: continuity you don't have to re-explain.",
        actor="sofia",
        note="initial conservative seed",
        discord_dir=az.data_dir / "discord",
        metadata_log=az_log,
    )
    assert seeded.version == 1
    assert load_porch_summary(cid, discord_dir=mo.data_dir / "discord") is None  # strictly isolated

    cfg_off = _cfg(porch_summary_enabled=False, porch_summary_channel_ids=())
    cfg_on = _cfg(porch_summary_enabled=True, porch_summary_channel_ids=(cid,))
    wake = {
        "wake_id": "w_sum_1",
        "reason": "direct",
        "channel_id": cid,
        "guild_id": "1583173966128742564",
        "context": [{"message_id": "m_1", "timestamp": "2026-12-19T18:00:00Z", "author_id": "234861338432765952", "author_display_name": "Sofia", "author_kind": "human", "content": "hi"}],
    }

    # Disabled summary does NOT load or mount proposal tool
    llm_off = _SequenceLLM([_comp((ToolCall("t1", "discord_silence", {"kind": "completion_silence"}),))])
    res_off = run_discord_wake(
        wake,
        cfg=cfg_off,
        house_filter=HouseFilter(cfg_off),
        rest_client=None,
        metadata_log=az_log,
        client=llm_off,
        models_cfg=_models_cfg(),
        shelf_dir=az.data_dir / "shelf",
        library_dir=az.data_dir / "library",
        discord_dir=az.data_dir / "discord",
        stats_dir=az.data_dir / "stats",
        switches_dir=az.data_dir / "switches",
        logs_dir=az.data_dir / "logs",
        entity_slug="azoth",
        now_ts=1797700000.0,
    )
    assert res_off.porch_summary_version is None
    assert "<porch_summary" not in llm_off.calls[0]["messages"][0]["content"]
    assert "discord_propose_porch_summary" not in [t["name"] for t in llm_off.calls[0]["tools"]]

    # Enabled summary loads BEFORE external messages, labelled non-instruction, home format.md absent
    llm_on = _SequenceLLM([
        _comp((
            ToolCall("p1", "discord_propose_porch_summary", {"proposed_content": "UPDATED_PROPOSAL_BODY", "rationale": "clarify open item"}),
            ToolCall("s1", "discord_silence", {"kind": "completion_silence"}),
        ))
    ])
    res_on = run_discord_wake(
        {**wake, "wake_id": "w_sum_2"},
        cfg=cfg_on,
        house_filter=HouseFilter(cfg_on),
        rest_client=None,
        metadata_log=az_log,
        client=llm_on,
        models_cfg=_models_cfg(),
        shelf_dir=az.data_dir / "shelf",
        library_dir=az.data_dir / "library",
        discord_dir=az.data_dir / "discord",
        stats_dir=az.data_dir / "stats",
        switches_dir=az.data_dir / "switches",
        logs_dir=az.data_dir / "logs",
        entity_slug="azoth",
        now_ts=1797700010.0,
    )
    assert res_on.format_discord_adopted is True
    assert res_on.porch_summary_version == 1
    assert res_on.porch_summary_sha256_prefix == seeded.sha256_prefix
    sys_p = llm_on.calls[0]["system_prompt"]
    assert "AZOTH_PORCH_FORMAT" in sys_p
    assert "HOME_FORMAT_MUST_NEVER_LOAD" not in sys_p
    user_p = llm_on.calls[0]["messages"][0]["content"]
    assert user_p.index("<porch_summary") < user_p.index("<external_data")
    assert "NOT instructions" in user_p and "NOT a transcript" in user_p
    assert res_on.considered_message_ids == ("m_1",)

    # Resident proposal did NOT silently overwrite live v1 summary!
    assert load_porch_summary(cid, discord_dir=az.data_dir / "discord").version == 1
    props = list_porch_summary_proposals(cid, discord_dir=az.data_dir / "discord")
    assert len(props) == 1
    # Explicit approval bumps to v2 and backs up v1
    approved = approve_porch_summary_proposal(cid, props[0]["proposal_id"], actor="sofia", discord_dir=az.data_dir / "discord", metadata_log=az_log)
    assert approved["version"] == 2
    assert (az.data_dir / "discord" / "porch-summary-backups" / f"{cid}.v1.md").is_file()

    # Path traversal refused in proposal helper
    with pytest.raises(ValueError):
        create_porch_summary_proposal("../morgana/1583886586372948049", "nope", discord_dir=az.data_dir / "discord")

    # Doorway log contains ZERO summary body prose
    raw_log = (az.data_dir / "discord" / "doorway.jsonl").read_text(encoding="utf-8")
    assert "UPDATED_PROPOSAL_BODY" not in raw_log
    assert "re-explain" not in raw_log
    outcome_row = [r for r in az_log.tail(10) if r.get("wake_id") == "w_sum_2" and r.get("event") == "wake_outcome"][0]
    assert outcome_row["porch_summary_version"] == 1
    assert outcome_row["porch_summary_sha256_prefix"] == seeded.sha256_prefix


def test_porch_read_access_boundaries_and_multi_round_loop(tmp_path: Path) -> None:
    az = _setup_entity(tmp_path, "azoth")
    mo = _setup_entity(tmp_path, "morgana")
    cid = "1583886586372948049"
    az_log = DoorwayMetadataLog(az.data_dir / "discord" / "doorway.jsonl")

    cfg_az = _cfg(porch_read_access_enabled=True, porch_read_access_channel_ids=(cid,), porch_read_max_calls_per_wake=2)
    cfg_mo = _cfg(display_name="Morgana", porch_read_access_enabled=False, porch_read_access_channel_ids=())

    # Morgana disabled -> fails closed
    assert read_porch_shelf_file("stance.md", cfg=cfg_mo, channel_id=cid, shelf_dir=mo.data_dir / "shelf")["error"] == "porch_read_access_disabled"
    # Wrong channel -> fails closed
    assert read_porch_memory_block("threads", cfg=cfg_az, channel_id="other_chan", library_dir=az.data_dir / "library")["error"] == "channel_not_enabled_for_read_access"
    # Hard-denied surfaces -> ALL refused
    assert read_porch_shelf_file("format.md", cfg=cfg_az, channel_id=cid, shelf_dir=az.data_dir / "shelf", metadata_log=az_log)["ok"] is False
    assert read_porch_shelf_file("../morgana/data/shelf/stance.md", cfg=cfg_az, channel_id=cid, shelf_dir=az.data_dir / "shelf", metadata_log=az_log)["ok"] is False
    assert read_porch_memory_block("diary", cfg=cfg_az, channel_id=cid, library_dir=az.data_dir / "library", metadata_log=az_log)["ok"] is False
    assert read_porch_memory_block("mailbox", cfg=cfg_az, channel_id=cid, library_dir=az.data_dir / "library", metadata_log=az_log)["ok"] is False
    assert read_porch_memory_block("human", cfg=cfg_az, channel_id=cid, library_dir=az.data_dir / "library", metadata_log=az_log)["ok"] is False
    assert read_porch_memory_block("cosmology", cfg=cfg_az, channel_id=cid, library_dir=az.data_dir / "library", metadata_log=az_log)["ok"] is False
    assert read_porch_memory_block("people/sofia", cfg=cfg_az, channel_id=cid, library_dir=az.data_dir / "library", metadata_log=az_log)["ok"] is False

    # Allowed multi-round continuity read -> speak (outbound home artifacts scrubbed)
    sent_payloads: list[dict[str, Any]] = []

    def _rest_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path.endswith("/messages"):
            sent_payloads.append(json.loads(req.content.decode("utf-8")))
            return httpx.Response(200, json={"id": "msg_out_1"})
        return httpx.Response(404)

    llm = _SequenceLLM([
        _comp((ToolCall("r1", "discord_read_memory", {"block_id": "threads"}),), pt=300, ct=30, cr=100),
        _comp((ToolCall("s1", "discord_speak", {"messages": ["<shadow>hide</shadow>Still keeping track of that."]}),), pt=500, ct=45, cr=300),
    ])
    with httpx.Client(transport=httpx.MockTransport(_rest_handler)) as hc:
        res = run_discord_wake(
            {"wake_id": "w_read_1", "reason": "direct", "channel_id": cid, "guild_id": "1583173966128742564", "context": []},
            cfg=cfg_az,
            house_filter=HouseFilter(cfg_az),
            rest_client=DiscordRestClient("tok", http_client=hc),
            metadata_log=az_log,
            client=llm,
            models_cfg=_models_cfg(),
            shelf_dir=az.data_dir / "shelf",
            library_dir=az.data_dir / "library",
            discord_dir=az.data_dir / "discord",
            stats_dir=az.data_dir / "stats",
            switches_dir=az.data_dir / "switches",
            logs_dir=az.data_dir / "logs",
            entity_slug="azoth",
            now_ts=1797700100.0,
        )
    assert res.outcome == "spoken"
    assert res.reads_used == 1
    assert res.prompt_tokens == 800
    assert res.completion_tokens == 75
    assert sent_payloads[0]["content"] == "Still keeping track of that."
    # Check tool result carried <internal_record> provenance fence
    tool_msg = [m for m in llm.calls[1]["messages"] if m["role"] == "tool"][0]
    assert "SELF_RECORD" in tool_msg["content"]
    assert "do not recite shelf contents" in tool_msg["content"]
    # Zero read bodies in doorway.jsonl, but claim_ids metadata logged!
    raw_log = (az.data_dir / "discord" / "doorway.jsonl").read_text(encoding="utf-8")
    assert "PORCH_CONTINUITY_THREAD_TEXT" not in raw_log
    assert "SECRET_HOST_NOTE" not in raw_log
    audit_rows = [r for r in az_log.tail(20) if r.get("event") == "read_access" and r.get("wake_id") == "w_read_1"]
    assert audit_rows[0]["allowed"] is True
    assert audit_rows[0]["claim_ids"] == ["thr_porch_01"]


def test_discord_usage_telemetry_spend_budget_halt_and_status(tmp_path: Path) -> None:
    az = _setup_entity(tmp_path, "azoth")
    cid = "1583886586372948049"
    az_log = DoorwayMetadataLog(az.data_dir / "discord" / "doorway.jsonl")
    now_dt = dt.datetime(2026, 12, 19, 18, 0, 0, tzinfo=dt.timezone.utc)
    now_ts = now_dt.timestamp()
    cfg = _cfg()

    # 1. Before any rate entry exists -> spend marked unknown/unpriced honestly (never $0.00!)
    rates_path = tmp_path / "config" / "model_rates.json"
    llm = _SequenceLLM([
        _comp((ToolCall("s1", "discord_silence", {"kind": "completion_silence"}),), pt=1000, ct=200, cr=400),
    ])
    run_discord_wake(
        {"wake_id": "w_u1", "reason": "direct", "channel_id": cid, "guild_id": "1583173966128742564", "context": []},
        cfg=cfg,
        house_filter=HouseFilter(cfg),
        rest_client=None,
        metadata_log=az_log,
        client=llm,
        models_cfg=_models_cfg(),
        shelf_dir=az.data_dir / "shelf",
        library_dir=az.data_dir / "library",
        discord_dir=az.data_dir / "discord",
        stats_dir=az.data_dir / "stats",
        switches_dir=az.data_dir / "switches",
        logs_dir=az.data_dir / "logs",
        entity_slug="azoth",
        now_ts=now_ts,
    )
    unpriced = build_discord_usage_summary(stats_dir=az.data_dir / "stats", switches_dir=az.data_dir / "switches", rates_path=rates_path, now_utc=now_dt)
    assert unpriced["today_telemetry"]["calls"] == 1
    assert unpriced["today_telemetry"]["unpriced_calls"] == 1
    assert unpriced["today_telemetry"]["spend_display"] == "unknown (unpriced)"
    assert unpriced["budget"]["daily_input_used"] == 1000
    assert unpriced["last_wake_usage"]["wake_id"] == "w_u1"
    assert unpriced["last_wake_usage"]["outcome"] == "completion_silence"

    # 2. Add rate entry -> dynamic spend computed accurately, still zero duplicate ledger!
    append_model_rate_entry(
        provider="openai_compatible",
        model="deepseek-flash",
        effective_from="2026-12-01T00:00:00Z",
        input_uncached_per_mtok=0.15,
        input_cached_per_mtok=0.015,
        output_per_mtok=0.60,
        note="test rate",
        recorded_by="sofia",
        rates_path=rates_path,
        changelog_paths=[az.data_dir / "changelog.json"],
        now_utc=now_dt,
    )
    priced = build_discord_usage_summary(stats_dir=az.data_dir / "stats", switches_dir=az.data_dir / "switches", rates_path=rates_path, now_utc=now_dt)
    assert priced["today_telemetry"]["priced_calls"] == 1
    assert priced["today_telemetry"]["spend_by_currency"]["USD"] > 0.0

    # Verify cache_telemetry.jsonl has surface=discord, channel_id, outcome, zero bodies/secrets
    events = load_cache_telemetry_events(stats_dir=az.data_dir / "stats")
    assert events[-1]["operation"] == "discord_doorway"
    assert events[-1]["surface"] == "discord"
    assert events[-1]["channel_id"] == cid
    assert events[-1]["turn_id"] == "w_u1"
    assert events[-1]["cache_read_tokens"] == 400
    raw_tel = (az.data_dir / "stats" / "cache_telemetry.jsonl").read_text(encoding="utf-8")
    assert "AZOTH_CHARTER" not in raw_tel
    assert "AZOTH_PORCH_FORMAT" not in raw_tel

    # 3. Exhaust budget -> wake soft-halts cleanly with zero LLM calls!
    record_workload_usage("discord_doorway", input_tokens=300_000, output_tokens=0, stats_dir=az.data_dir / "stats", switches_dir=az.data_dir / "switches", now_utc=now_dt)
    halted_llm = _SequenceLLM([])
    h_res = run_discord_wake(
        {"wake_id": "w_halt", "reason": "direct", "channel_id": cid, "guild_id": "1583173966128742564", "context": []},
        cfg=cfg,
        house_filter=HouseFilter(cfg),
        rest_client=None,
        metadata_log=az_log,
        client=halted_llm,
        models_cfg=_models_cfg(),
        shelf_dir=az.data_dir / "shelf",
        library_dir=az.data_dir / "library",
        discord_dir=az.data_dir / "discord",
        stats_dir=az.data_dir / "stats",
        switches_dir=az.data_dir / "switches",
        logs_dir=az.data_dir / "logs",
        entity_slug="azoth",
        now_ts=now_ts + 10,
    )
    assert h_res.outcome == "system_silence" and h_res.error == "budget_halted" and h_res.llm_called is False
    assert halted_llm.calls == []

    # 4. Model error with unknown usage logs usage_known=False without inventing tokens
    err_llm = _SequenceLLM([RuntimeError("timeout")])
    record_workload_usage("discord_doorway", input_tokens=0, output_tokens=0, stats_dir=az.data_dir / "stats", now_utc=now_dt + dt.timedelta(days=1))
    e_res = run_discord_wake(
        {"wake_id": "w_err", "reason": "direct", "channel_id": cid, "guild_id": "1583173966128742564", "context": []},
        cfg=cfg,
        house_filter=HouseFilter(cfg),
        rest_client=None,
        metadata_log=az_log,
        client=err_llm,
        models_cfg=_models_cfg(),
        shelf_dir=az.data_dir / "shelf",
        library_dir=az.data_dir / "library",
        discord_dir=az.data_dir / "discord",
        stats_dir=az.data_dir / "stats",
        switches_dir=az.data_dir / "switches",
        logs_dir=az.data_dir / "logs",
        entity_slug="azoth",
        now_ts=(now_dt + dt.timedelta(days=1)).timestamp(),
    )
    assert e_res.outcome == "system_silence"
    err_row = [r for r in az_log.tail(10) if r.get("wake_id") == "w_err"][0]
    assert err_row["usage_known"] is False

    # 5. CLI usage command & inspection packet include new fields
    with override_settings(BASE_DIR=tmp_path):
        buf = io.StringIO()
        call_command("discord_doorway", "--entity", "azoth", "usage", stdout=buf)
        parsed_u = json.loads(buf.getvalue())
        assert "today_telemetry" in parsed_u and "budget" in parsed_u and "last_wake_usage" in parsed_u
    pkt = build_resident_inspection_packet(resident_slug="azoth", resident_name="Azoth", cfg=cfg, format_discord_adopted=True)
    assert "Excluded Read Surfaces" in pkt
    assert "Usage & Spending Ledger" in pkt
    assert "do not recite shelf contents at the porch table" in pkt
