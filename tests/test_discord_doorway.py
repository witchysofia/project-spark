"""Comprehensive offline unit tests for the per-resident Discord Doorway (Spec Section 12).

Zero Discord tokens, zero network calls, invented events only.
"""

from __future__ import annotations

import json
import random
import threading
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import httpx
import pytest
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import override_settings

from companion.config import ModelTierConfig, ModelsConfig
from companion.discord.config import (
    DiscordDoorwayConfig,
    load_discord_config,
    validate_discord_config,
)
from companion.discord.context import (
    build_discord_wake_user_message,
    build_discord_wake_user_message_with_ids,
    load_discord_system_prompt,
)
from companion.discord.daemon import DiscordDoorwayDaemon, make_control_server
from companion.discord.decision_loop import run_discord_wake
from companion.discord.filter import DiscordEvent, HouseFilter
from companion.discord.gateway import FATAL_CLOSE_CODES, encode_frame, WebSocketClient
from companion.discord.inspection import build_resident_inspection_packet
from companion.discord.rest import DiscordRestClient, scrub_outbound_discord_text
from companion.discord.state import DoorwayMetadataLog, SingleInstanceLock
from companion.entities import create_entity_room, entity_context
from companion.guards.engine_policy import (
    ALLOWED_TOOLS,
    ALLOWED_WRITE_SINKS,
    validate_write_sink_payload,
)
from companion.llm.client import CompletionResult, ToolCall
from companion.logging_store import redact_secrets


def _cfg(**overrides: Any) -> DiscordDoorwayConfig:
    base: dict[str, Any] = {
        "enabled": True,
        "chip": "cheap",
        "allow_premium_chip": False,
        "bot_token_env": "TEST_DISCORD_TOKEN",
        "bot_user_id": "bot_self",
        "display_name": "Resident",
        "guild_whitelist_ids": ("guild_1",),
        "channel_whitelist_ids": ("chan_family",),
        "dm_enabled": False,
        "dm_whitelist_user_ids": (),
        "sofia_user_ids": ("sofia_1",),
        "sofia_exempt_soft_cap": True,
        "sofia_exempt_deliberate_sleep": False,
        "ambient_min_messages": 2,
        "ambient_max_messages": 2,
        "ambient_settle_wait_seconds": 15.0,
        "ambient_min_decision_interval_seconds": 0.0,
        "post_speak_cooldown_seconds": 0.0,
        "per_person_direct_cooldown_seconds": 0.0,
        "bell_ringing_cooldown_seconds": 300.0,
        "context_max_messages": 5,
        "context_max_chars": 450,
    }
    base.update(overrides)
    return DiscordDoorwayConfig(**base)


def _models_cfg() -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="mock-cheap",
        endpoint="https://example.invalid",
        api_key_env="DUMMY",
        max_tokens=1024,
        temperature=0.5,
    )
    return ModelsConfig(tiers={"cheap": cheap}, default_chat_tier="cheap", background_jobs={})


class _ScriptedLLM:
    def __init__(self, tool_calls: tuple[ToolCall, ...] = (), *, raise_exc: Exception | None = None) -> None:
        self.tool_calls = tool_calls
        self.raise_exc = raise_exc
        self.calls: list[dict[str, Any]] = []

    def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
        self.calls.append(kwargs)
        if self.raise_exc is not None:
            raise self.raise_exc
        return CompletionResult(
            content="",
            tool_calls=self.tool_calls,
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=120,
            completion_tokens=30,
            finish_reason="tool_calls",
        )


def _ev(
    msg_id: str,
    *,
    author_id: str = "human_1",
    channel_id: str = "chan_family",
    guild_id: str | None = "guild_1",
    content: str = "hello porch",
    mentions_bot: bool = False,
    reply_to_bot: bool = False,
    author_bot: bool = False,
    author_kind: str = "human",
    webhook_id: str | None = None,
    message_type: int = 0,
    is_dm: bool = False,
    ts: float = 1000.0,
) -> DiscordEvent:
    return DiscordEvent(
        kind="message_create",
        message_id=msg_id,
        author_id=author_id,
        channel_id=channel_id,
        guild_id=guild_id,
        author_username=author_id,
        author_display_name=author_id,
        author_kind=author_kind,
        author_bot=author_bot,
        webhook_id=webhook_id,
        message_type=message_type,
        content=content,
        mentions_bot=mentions_bot,
        reply_to_bot=reply_to_bot,
        is_dm=is_dm,
        ts=ts,
    )


def test_default_disabled_and_instant_disable_cancels_pending(tmp_path: Path) -> None:
    # Default config is disabled
    dcfg = DiscordDoorwayConfig()
    assert dcfg.enabled is False
    hf_off = HouseFilter(dcfg)
    r = hf_off.handle_event(_ev("m1", mentions_bot=True))
    assert r["wake"] is False and r["reason"] == "disabled"

    # Corrupt/missing config fails closed
    bad_cfg_path = tmp_path / "discord.json"
    bad_cfg_path.write_text("{not valid json", encoding="utf-8")
    loaded_bad = load_discord_config(bad_cfg_path)
    assert loaded_bad.enabled is False and loaded_bad.config_error

    # Instant disable cancels pending ambient slot & queued wakes
    cfg = _cfg()
    daemon = DiscordDoorwayDaemon(cfg, data_dir=tmp_path / "discord")
    try:
        daemon.filter.handle_event(_ev("a1", ts=100.0))
        daemon.filter.handle_event(_ev("a2", ts=101.0))
        assert len(daemon.filter.pending_ambient_slots) == 1
        assert daemon.queue is not None
        daemon.queue.enqueue({"reason": "direct", "channel_id": "chan_family"})
        assert daemon.queue.pending_count() == 1

        res = daemon.disable(actor="sofia", reason="pause_now")
        assert res["disabled"] is True
        assert res["cleared_slots"] == 1
        assert res["cancelled_wakes"] == 1
        assert daemon.queue.pending_count() == 0
        assert len(daemon.filter.pending_ambient_slots) == 0
        logs = daemon.log.tail(10)
        assert any(row.get("event") == "admin_disable" and row.get("actor") == "sofia" for row in logs)
    finally:
        if daemon.queue is not None:
            daemon.queue.close()


def test_whitelist_default_deny_echo_webhook_and_dedupe() -> None:
    hf = HouseFilter(_cfg())
    assert hf.handle_event(_ev("g_bad", guild_id="other_guild"))["reason"] == "guild_not_whitelisted"
    assert hf.handle_event(_ev("c_bad", channel_id="other_channel"))["reason"] == "channel_not_whitelisted"
    assert hf.handle_event(_ev("dm_bad", guild_id=None, is_dm=True))["reason"] == "dm_disabled"
    assert hf.handle_event(_ev("echo", author_id="bot_self"))["reason"] == "self_echo"
    assert hf.handle_event(_ev("wh", webhook_id="wh_99", author_kind="webhook"))["reason"] == "webhook_dropped"
    assert hf.handle_event(_ev("sys", message_type=7, author_kind="system"))["reason"] == "system_message_dropped"

    # Author allow/blocklist
    hf_auth = HouseFilter(_cfg(author_blocklist_ids=("blocked_1",)))
    assert hf_auth.handle_event(_ev("blk", author_id="blocked_1"))["reason"] == "author_blocked"

    # Dedupe
    assert hf.handle_event(_ev("dup1", ts=100.0))["reason"] == "ambient_waiting"
    assert hf.handle_event(_ev("dup1", ts=101.0))["reason"] == "duplicate"


def test_ambient_coalesce_settle_heat_bot_weight_and_direct_invalidation() -> None:
    hf = HouseFilter(_cfg(ambient_min_messages=2, ambient_max_messages=2, ambient_settle_wait_seconds=15.0), rng=random.Random(0))
    assert hf.handle_event(_ev("m1", ts=100.0))["reason"] == "ambient_waiting"
    r2 = hf.handle_event(_ev("m2", ts=101.0))
    assert r2["reason"] == "ambient_slot_reserved"
    slot_id = r2["slot_id"]

    # Fragment coalesces during settle wait
    r3 = hf.handle_event(_ev("m3", ts=105.0))
    assert r3["reason"] == "ambient_coalesced" and r3["slot_id"] == slot_id
    assert hf.pop_settled_ambient_wakes(now=110.0) == []
    settled = hf.pop_settled_ambient_wakes(now=120.0)
    assert len(settled) == 1 and settled[0]["slot_id"] == slot_id

    # Heat: bot weight lower than human, never zero
    hf_h = HouseFilter(_cfg(ambient_heat_bot_weight=0.35))
    hf_h.handle_event(_ev("h1", author_id="human_a", author_bot=False, ts=1000.0))
    h_score = hf_h.ambient_heat("chan_family", 1005.0)["score"]
    hf_b = HouseFilter(_cfg(ambient_heat_bot_weight=0.35))
    hf_b.handle_event(_ev("b1", author_id="bot_a", author_bot=True, author_kind="resident", ts=1000.0))
    b_score = hf_b.ambient_heat("chan_family", 1005.0)["score"]
    assert 0.0 < b_score < h_score

    # Direct wake invalidates pending ambient slot
    hf_inv = HouseFilter(_cfg(ambient_min_messages=2, ambient_max_messages=2))
    hf_inv.handle_event(_ev("x1", ts=200.0))
    s = hf_inv.handle_event(_ev("x2", ts=201.0))
    assert s["reason"] == "ambient_slot_reserved"
    direct = hf_inv.handle_event(_ev("x3", mentions_bot=True, ts=202.0))
    assert direct["wake"] is True and direct["invalidated_ambient_slot_id"] == s["slot_id"]
    assert len(hf_inv.pending_ambient_slots) == 0


def test_five_silences_backoff_caps_sleep_and_bell_ringing() -> None:
    hf = HouseFilter(_cfg(bell_ringing_cooldown_seconds=300.0, hard_cap_per_day=3, channel_soft_cap_per_hour=2))
    room = hf.room("chan_family")

    # waiting_silence and completion_silence produce ZERO ambient backoff
    hf.record_decision(channel_id="chan_family", reason="ambient", outcome="waiting_silence", ts=100.0)
    hf.record_decision(channel_id="chan_family", reason="ambient", outcome="completion_silence", ts=110.0)
    assert room.consecutive_ambient_quiet == 0

    # ambient declining_silence raises backoff; direct declining_silence does NOT
    hf.record_decision(channel_id="chan_family", reason="ambient", outcome="declining_silence", ts=120.0)
    assert room.consecutive_ambient_quiet == 1
    hf.record_decision(channel_id="chan_family", reason="direct", outcome="declining_silence", trigger_author_id="nag_1", ts=130.0)
    assert room.consecutive_ambient_quiet == 1
    assert hf.handle_event(_ev("n1", author_id="nag_1", mentions_bot=True, ts=140.0))["reason"] == "bell_ringing_cooldown"

    # ignored_silence triggers bell-ringing cooldown
    hf.record_decision(channel_id="chan_family", reason="direct", outcome="ignored_silence", trigger_author_id="nag_2", ts=150.0)
    assert hf.handle_event(_ev("n2", author_id="nag_2", mentions_bot=True, ts=160.0))["reason"] == "bell_ringing_cooldown"

    # system_silence never clears unseen messages
    room.unseen_message_ids = ["u_keep"]
    hf.record_decision(channel_id="chan_family", reason="ambient", outcome="system_silence", considered=["u_keep"], ts=170.0)
    assert "u_keep" in room.unseen_message_ids

    # Deliberate sleep clamping & Sofia sleep exemption default False
    sres = hf.set_deliberate_sleep(60.0, ts=500.0)  # below 0.25h min -> clamped
    assert sres["clamped"] is True and sres["duration_seconds"] == 900.0
    assert hf.handle_event(_ev("sof1", author_id="sofia_1", mentions_bot=True, ts=600.0))["reason"] == "sleeping"
    hf.wake_early(ts=610.0)

    # Hard cap disables doorway with zero bypass (even Sofia!)
    cap_res = hf.record_decision(channel_id="chan_family", reason="direct", outcome="spoken", spoke=True, sent_count=3, trigger_author_id="sofia_1", ts=700.0)
    assert cap_res["hard_cap"] is True and hf.disabled is True


def test_expect_reply_flag_trigger_keep_nag_burn_and_expiry() -> None:
    hf = HouseFilter(_cfg())
    set_res = hf.set_expecting_reply(person_id="human_1", channel_id="chan_family", question="Still free?", ttl_seconds=600.0, ts=1000.0)
    assert set_res["ok"] is True

    # Wakes on target person's ordinary message without mention
    w = hf.handle_event(_ev("er1", author_id="human_1", mentions_bot=False, ts=1050.0))
    assert w["wake"] is True and w["reason"] == "expecting_reply"

    # Keep leaves pending
    assert hf.apply_flag_action("chan_family", "human_1", "keep", ts=1060.0)["action"] == "keep"
    assert ("chan_family", "human_1") in hf.expecting_flags

    # Nag burns flag (second nag impossible)
    assert hf.apply_flag_action("chan_family", "human_1", "nag", ts=1070.0)["burned"] is True
    assert hf.apply_flag_action("chan_family", "human_1", "nag", ts=1080.0)["ok"] is False

    # Sleep holds without consuming flag; quiet age-out expires it
    hf.set_expecting_reply(person_id="human_2", channel_id="chan_family", ttl_seconds=120.0, ts=2000.0)
    hf.set_deliberate_sleep(1800.0, ts=2010.0)
    assert hf.handle_event(_ev("er_slp", author_id="human_2", ts=2020.0))["reason"] == "sleeping"
    assert ("chan_family", "human_2") in hf.expecting_flags
    assert hf.prune_expired_flags(ts=2200.0) == 1
    assert ("chan_family", "human_2") not in hf.expecting_flags


def test_rest_mention_suppression_scrub_429_and_edit_own() -> None:
    # Outbound home-format scrubbing
    raw = "<shadow>internal note</shadow>\nopened: intrigued\nHello friend!\n<emotion>warm | ok</emotion>"
    assert scrub_outbound_discord_text(raw) == "Hello friend!"
    assert scrub_outbound_discord_text("SILENT") == ""

    captured: list[dict[str, Any]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path.endswith("/messages"):
            body = json.loads(req.content.decode("utf-8"))
            captured.append(body)
            return httpx.Response(200, json={"id": "disc_msg_1"})
        if req.method == "PUT" and "/reactions/" in req.url.path:
            return httpx.Response(429, headers={"X-RateLimit-Scope": "user"}, json={"retry_after": 12.0})
        if req.method == "GET" and req.url.path.endswith("/other_msg"):
            return httpx.Response(200, json={"id": "other_msg", "author": {"id": "someone_else"}, "content": "hi"})
        if req.method == "GET" and req.url.path.endswith("/own_msg"):
            return httpx.Response(200, json={"id": "own_msg", "author": {"id": "bot_self"}, "content": "I am coming today"})
        if req.method == "PATCH" and req.url.path.endswith("/own_msg"):
            return httpx.Response(200, json={"id": "own_msg"})
        return httpx.Response(404)

    with httpx.Client(transport=httpx.MockTransport(_handler)) as hc:
        rest = DiscordRestClient("fake_token", http_client=hc)
        sent = rest.send_message("chan_family", "<shadow>x</shadow>Hi @everyone!<emotion>happy</emotion>")
        assert sent["ok"] is True and sent["message_id"] == "disc_msg_1"
        assert captured[0]["content"] == "Hi @everyone!"
        assert captured[0]["allowed_mentions"] == {"parse": []}

        # 429 scope halt
        rl = rest.add_reaction("chan_family", "m1", "✨")
        assert rl["ok"] is False and rl["error"] == "rate_limited" and rl["retry_after"] == 12.0

        # edit_own authorship refusal
        assert rest.edit_own_message("chan_family", "other_msg", "hacked", bot_user_id="bot_self")["error"] == "not_own_message"
        # edit_own silent meaning edit refusal (negation flip without correction marker)
        assert rest.edit_own_message("chan_family", "own_msg", "I am not coming today", bot_user_id="bot_self")["error"] == "meaning_edit_requires_visible_correction"
        # edit_own with visible correction succeeds
        assert rest.edit_own_message("chan_family", "own_msg", "Correction: I am not coming today", bot_user_id="bot_self")["ok"] is True


def test_porch_format_substitution_external_fence_and_context_bounds(tmp_path: Path) -> None:
    sdir = tmp_path / "shelf"
    sdir.mkdir(parents=True)
    (sdir / "charter.md").write_text("CHARTER_ANCHOR_OK", encoding="utf-8")
    (sdir / "format.md").write_text("HOME_FORMAT_MUST_NEVER_LOAD", encoding="utf-8")

    # Without format_discord.md adopted -> fallback contract, NEVER home format.md
    p1, adopted1 = load_discord_system_prompt(shelf_dir=sdir, resident_name="Azoth")
    assert adopted1 is False
    assert "CHARTER_ANCHOR_OK" in p1
    assert "HOME_FORMAT_MUST_NEVER_LOAD" not in p1

    # With format_discord.md adopted -> loads format_discord.md, still NEVER home format.md
    (sdir / "format_discord.md").write_text("DISCORD_PORCH_ETIQUETTE_V1", encoding="utf-8")
    p2, adopted2 = load_discord_system_prompt(shelf_dir=sdir, resident_name="Azoth")
    assert adopted2 is True
    assert "DISCORD_PORCH_ETIQUETTE_V1" in p2
    assert "HOME_FORMAT_MUST_NEVER_LOAD" not in p2

    # Context window bounds + EXTERNAL stamp
    cfg = _cfg(context_max_messages=5, context_max_chars=300)
    msgs = [
        {"message_id": f"m{i}", "timestamp": "2026-12-19T12:00:00Z", "author_id": "h1", "author_display_name": "Guest", "author_kind": "human", "content": f"line_{i} " + ("word " * 18)}
        for i in range(6)
    ]
    prompt = build_discord_wake_user_message({"reason": "ambient", "guild_id": "guild_1", "channel_id": "chan_family", "room_context": {"status": "missing"}, "context": msgs}, cfg=cfg)
    assert "<external_data" in prompt and 'provenance="TOLD"' in prompt
    assert "line_0" not in prompt  # older whole line dropped
    assert "line_5" in prompt


def test_engine_policy_stale_drop_metadata_log_and_token_redaction(tmp_path: Path) -> None:
    assert "discord_doorway" in ALLOWED_TOOLS
    assert "discord_doorway_state" in ALLOWED_WRITE_SINKS["discord_doorway"]
    assert validate_write_sink_payload("discord_doorway", "discord_doorway_state", {"outcome": "spoken"})[0] is True
    assert validate_write_sink_payload("discord_doorway", "diary", {"body": "nope"})[0] is False

    fake_token = "MTIzNDU2Nzg5MDEyMzQ1Njc4OTAxMjM0.ABCDEF.abcdefghijklmnopqrstuvwxyz1234567890"
    assert "[REDACTED_DISCORD_TOKEN]" in redact_secrets(f"leaked {fake_token}")

    log = DoorwayMetadataLog(tmp_path / "doorway.jsonl")
    log.write("wake_outcome", channel_id="chan_family", content="SECRET_BODY_MUST_DROP", token=fake_token, outcome="completion_silence")
    raw_log = (tmp_path / "doorway.jsonl").read_text(encoding="utf-8")
    assert "SECRET_BODY_MUST_DROP" not in raw_log
    assert fake_token not in raw_log

    # Stale ambient wake dropped before send when slot invalidated
    cfg = _cfg()
    hf = HouseFilter(cfg)
    posted: list[str] = []

    def _h(req: httpx.Request) -> httpx.Response:
        posted.append(str(req.url))
        return httpx.Response(200, json={"id": "should_not_send"})

    with httpx.Client(transport=httpx.MockTransport(_h)) as hc:
        rest = DiscordRestClient("tok", http_client=hc)
        llm = _ScriptedLLM(tool_calls=(ToolCall("t1", "discord_speak", {"messages": ["stale reply"]}),))
        res = run_discord_wake(
            {"reason": "ambient", "channel_id": "chan_family", "guild_id": "guild_1", "slot_id": "dead_slot", "context": []},
            cfg=cfg,
            house_filter=hf,
            rest_client=rest,
            metadata_log=log,
            client=llm,
            models_cfg=_models_cfg(),
            shelf_dir=tmp_path / "shelf",
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "switches",
            logs_dir=tmp_path / "logs",
            now_ts=1000.0,
        )
        assert res.outcome == "dropped_stale"
        assert res.dropped_reason == "ambient_slot_invalidated"
        assert posted == []

    # Model error fails closed to system_silence
    llm_err = _ScriptedLLM(raise_exc=RuntimeError("boom"))
    err_res = run_discord_wake(
        {"reason": "direct", "channel_id": "chan_family", "guild_id": "guild_1", "context": []},
        cfg=cfg,
        house_filter=hf,
        rest_client=None,
        metadata_log=log,
        client=llm_err,
        models_cfg=_models_cfg(),
        shelf_dir=tmp_path / "shelf",
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
        logs_dir=tmp_path / "logs",
        now_ts=1005.0,
    )
    assert err_res.outcome == "system_silence"


def test_corrupt_state_single_instance_lock_control_auth_and_isolation(tmp_path: Path) -> None:
    # 1. Corrupt state.json quarantines and latches disabled
    ddir_a = tmp_path / "ent_a" / "discord"
    ddir_a.mkdir(parents=True)
    (ddir_a / "state.json").write_text("{corrupt", encoding="utf-8")
    da = DiscordDoorwayDaemon(_cfg(), data_dir=ddir_a)
    try:
        assert da.filter.corrupt_state is True
        assert da.filter.disabled is True
        assert da.filter.disable_reason == "corrupt_state"
    finally:
        if da.queue is not None:
            da.queue.close()

    # 2. Resident B is completely isolated from Resident A's corruption
    ddir_b = tmp_path / "ent_b" / "discord"
    db = DiscordDoorwayDaemon(_cfg(), data_dir=ddir_b)
    try:
        assert db.filter.corrupt_state is False
        assert db.filter.is_effectively_enabled() is True

        # 3. Single-instance lock refuses duplicate acquisition
        with SingleInstanceLock(ddir_b / "daemon.lock"):
            with pytest.raises(RuntimeError):
                SingleInstanceLock(ddir_b / "daemon.lock").acquire()

        # 4. Control server requires secret and refuses missing secret
        with pytest.raises(ValueError):
            make_control_server(db, host="127.0.0.1", port=0, control_key="")

        srv = make_control_server(db, host="127.0.0.1", port=0, control_key="ctrl_secret_xyz")
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=3)
            assert exc_info.value.code == 401

            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/health",
                headers={"X-Doorway-Control-Key": "ctrl_secret_xyz"},
            )
            with urllib.request.urlopen(req, timeout=3) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                assert data["separate_outbound_surface"] is True
                assert data["enabled"] is True
        finally:
            srv.shutdown()
            srv.server_close()
    finally:
        if db.queue is not None:
            db.queue.close()


def test_fatal_gateway_codes_and_inspection_packet_and_admin_cli(tmp_path: Path) -> None:
    assert 4004 in FATAL_CLOSE_CODES and 4014 in FATAL_CLOSE_CODES
    assert validate_discord_config(_cfg(chip="premium", allow_premium_chip=False)) != []

    packet = build_resident_inspection_packet(
        resident_slug="alpha",
        resident_name="Alpha",
        cfg=DiscordDoorwayConfig(bot_token_env="DISCORD_BOT_TOKEN_ALPHA"),
        format_discord_adopted=False,
    )
    assert "Azoth's Four Reading Criteria" in packet
    assert "format_discord.example.md" in packet
    assert "<external_data" in packet
    assert "DISCORD_BOT_TOKEN_ALPHA" in packet

    # Multi-entity Admin CLI test (enable requires --resident-approved)
    alpha = create_entity_room("alpha", display_name="Alpha", base_dir=tmp_path)
    with override_settings(BASE_DIR=tmp_path):
        with pytest.raises(CommandError):
            call_command("discord_doorway", "--entity", "alpha", "enable")
        call_command("discord_doorway", "--entity", "alpha", "whitelist", "add-guild", "g_test", "--actor", "sofia")
        call_command("discord_doorway", "--entity", "alpha", "whitelist", "add-channel", "c_test", "--actor", "sofia")
        call_command("discord_doorway", "--entity", "alpha", "disable", "--actor", "sofia")
        with entity_context(alpha):
            reloaded = load_discord_config(alpha.config_dir / "discord.json")
            assert reloaded.enabled is False
            assert "g_test" in reloaded.guild_whitelist_ids
            assert "c_test" in reloaded.channel_whitelist_ids
            log_rows = DoorwayMetadataLog(alpha.data_dir / "discord" / "doorway.jsonl").tail(10)
            assert any(r.get("event") == "admin_whitelist_add_channel" and r.get("actor") == "sofia" for r in log_rows)


def test_read_provenance_considered_message_ids_all_outcomes(tmp_path: Path) -> None:
    # 1. Exact loaded IDs after context_max_messages and context_max_chars whole-line truncation
    cfg = _cfg(context_max_messages=4, context_max_chars=360)
    msgs = [
        {
            "message_id": f"m_{i}",
            "timestamp": "2026-12-19T12:00:00Z",
            "author_id": "human_1",
            "author_display_name": "Guest",
            "author_kind": "human",
            "content": f"SECRET_TEXT_{i} " + ("word " * 14),
        }
        for i in range(6)
    ]
    prompt, loaded_ids = build_discord_wake_user_message_with_ids(
        {
            "reason": "direct",
            "guild_id": "guild_1",
            "channel_id": "chan_family",
            "room_context": {"status": "fresh"},
            "context": msgs,
        },
        cfg=cfg,
    )
    assert "m_0" not in loaded_ids and "m_1" not in loaded_ids
    assert loaded_ids[-1] == "m_5"
    for mid in loaded_ids:
        assert f"id={mid}" in prompt
    for i in range(6):
        if f"m_{i}" not in loaded_ids:
            assert f"id=m_{i}" not in prompt

    # 2. Metadata log preserves >25 considered_message_ids (up to 200) while keeping other lists capped at 25
    big_log = DoorwayMetadataLog(tmp_path / "big_doorway.jsonl")
    forty_ids = [f"100000000000000{i:03d}" for i in range(40)]
    big_log.write(
        "wake_outcome",
        wake_id="w_big",
        channel_id="chan_family",
        outcome="completion_silence",
        considered_message_ids=forty_ids,
        sent_message_ids=[],
        other_list=[f"x_{i}" for i in range(40)],
    )
    big_row = big_log.tail(1)[0]
    assert len(big_row["considered_message_ids"]) == 40
    assert big_row["considered_message_ids"] == forty_ids
    assert len(big_row["other_list"]) == 25

    # 3. Verify spoken, reacted, silence, waiting, and system cases in wake_outcome metadata
    log = DoorwayMetadataLog(tmp_path / "doorway.jsonl")
    sdir = tmp_path / "shelf"
    sdir.mkdir()
    (sdir / "format_discord.md").write_text("PORCH_OK", encoding="utf-8")

    def _rest_handler(req: httpx.Request) -> httpx.Response:
        if req.method == "POST" and req.url.path.endswith("/messages"):
            return httpx.Response(200, json={"id": "disc_sent_1"})
        if req.method == "PUT" and "/reactions/" in req.url.path:
            return httpx.Response(204)
        return httpx.Response(404)

    common_kwargs = {
        "cfg": cfg,
        "models_cfg": _models_cfg(),
        "shelf_dir": sdir,
        "stats_dir": tmp_path / "stats",
        "switches_dir": tmp_path / "switches",
        "logs_dir": tmp_path / "logs",
    }

    with httpx.Client(transport=httpx.MockTransport(_rest_handler)) as hc:
        rest = DiscordRestClient("tok", http_client=hc)

        # (a) spoken
        hf_spoken = HouseFilter(cfg)
        res_spoken = run_discord_wake(
            {"wake_id": "w_spoken", "reason": "direct", "channel_id": "chan_family", "guild_id": "guild_1", "context": msgs},
            house_filter=hf_spoken,
            rest_client=rest,
            metadata_log=log,
            client=_ScriptedLLM((ToolCall("t1", "discord_speak", {"messages": ["hi there"]}),)),
            now_ts=1000.0,
            **common_kwargs,
        )
        assert res_spoken.outcome == "spoken"
        assert res_spoken.sent_message_ids == ("disc_sent_1",)
        assert res_spoken.considered_message_ids == tuple(loaded_ids)
        assert all(mid in hf_spoken.room("chan_family").considered for mid in loaded_ids)
        assert "m_0" not in hf_spoken.room("chan_family").considered

        # (b) reacted
        hf_react = HouseFilter(cfg)
        res_react = run_discord_wake(
            {"wake_id": "w_react", "reason": "direct", "channel_id": "chan_family", "guild_id": "guild_1", "context": msgs},
            house_filter=hf_react,
            rest_client=rest,
            metadata_log=log,
            client=_ScriptedLLM((ToolCall("t1", "discord_react", {"reactions": [{"message_id": "m_5", "emoji": "✨"}]}),)),
            now_ts=1010.0,
            **common_kwargs,
        )
        assert res_react.reacted is True
        assert res_react.sent_message_ids == ()
        assert res_react.considered_message_ids == tuple(loaded_ids)
        assert all(mid in hf_react.room("chan_family").considered for mid in loaded_ids)

        # (c) plain silence (completion_silence)
        hf_sil = HouseFilter(cfg)
        res_sil = run_discord_wake(
            {"wake_id": "w_silence", "reason": "direct", "channel_id": "chan_family", "guild_id": "guild_1", "context": msgs},
            house_filter=hf_sil,
            rest_client=rest,
            metadata_log=log,
            client=_ScriptedLLM((ToolCall("t1", "discord_silence", {"kind": "completion_silence"}),)),
            now_ts=1020.0,
            **common_kwargs,
        )
        assert res_sil.outcome == "completion_silence"
        assert res_sil.considered_message_ids == tuple(loaded_ids)
        assert all(mid in hf_sil.room("chan_family").considered for mid in loaded_ids)

        # (d) waiting_silence: metadata records what WAS loaded, room.considered stays empty!
        hf_wait = HouseFilter(cfg)
        res_wait = run_discord_wake(
            {"wake_id": "w_wait", "reason": "direct", "channel_id": "chan_family", "guild_id": "guild_1", "context": msgs},
            house_filter=hf_wait,
            rest_client=rest,
            metadata_log=log,
            client=_ScriptedLLM((ToolCall("t1", "discord_silence", {"kind": "waiting_silence"}),)),
            now_ts=1030.0,
            **common_kwargs,
        )
        assert res_wait.outcome == "waiting_silence"
        assert res_wait.considered_message_ids == tuple(loaded_ids)
        assert res_wait.sent_message_ids == ()
        assert hf_wait.room("chan_family").considered == {}

        # (e1) system_silence before LLM prompt load (disabled) -> considered_message_ids == []
        hf_off = HouseFilter(_cfg(enabled=False))
        res_sys_pre = run_discord_wake(
            {"wake_id": "w_sys_pre", "reason": "direct", "channel_id": "chan_family", "guild_id": "guild_1", "context": msgs},
            cfg=_cfg(enabled=False),
            house_filter=hf_off,
            rest_client=None,
            metadata_log=log,
            client=_ScriptedLLM(),
            models_cfg=_models_cfg(),
            shelf_dir=sdir,
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "switches",
            logs_dir=tmp_path / "logs",
            now_ts=1040.0,
        )
        assert res_sys_pre.outcome == "system_silence"
        assert res_sys_pre.considered_message_ids == ()

        # (e2) system_silence after LLM prompt load (model error) -> records loaded IDs, leaves room state untouched
        hf_err = HouseFilter(cfg)
        hf_err.room("chan_family").unseen_message_ids = ["m_5"]
        res_sys_post = run_discord_wake(
            {"wake_id": "w_sys_post", "reason": "direct", "channel_id": "chan_family", "guild_id": "guild_1", "context": msgs},
            house_filter=hf_err,
            rest_client=None,
            metadata_log=log,
            client=_ScriptedLLM(raise_exc=RuntimeError("boom")),
            now_ts=1050.0,
            **common_kwargs,
        )
        assert res_sys_post.outcome == "system_silence"
        assert res_sys_post.considered_message_ids == tuple(loaded_ids)
        assert hf_err.room("chan_family").considered == {}
        assert "m_5" in hf_err.room("chan_family").unseen_message_ids

    by_wake = {r["wake_id"]: r for r in log.tail(20) if r.get("event") == "wake_outcome"}
    assert by_wake["w_spoken"]["considered_message_ids"] == loaded_ids
    assert by_wake["w_spoken"]["sent_message_ids"] == ["disc_sent_1"]
    assert by_wake["w_spoken"]["channel_id"] == "chan_family"
    assert by_wake["w_spoken"]["outcome"] == "spoken"

    assert by_wake["w_react"]["considered_message_ids"] == loaded_ids
    assert by_wake["w_react"]["sent_message_ids"] == []
    assert by_wake["w_react"]["reacted"] is True

    assert by_wake["w_silence"]["considered_message_ids"] == loaded_ids
    assert by_wake["w_silence"]["sent_message_ids"] == []
    assert by_wake["w_silence"]["outcome"] == "completion_silence"

    assert by_wake["w_wait"]["considered_message_ids"] == loaded_ids
    assert by_wake["w_wait"]["sent_message_ids"] == []
    assert by_wake["w_wait"]["outcome"] == "waiting_silence"

    assert by_wake["w_sys_pre"]["considered_message_ids"] == []
    assert by_wake["w_sys_pre"]["sent_message_ids"] == []
    assert by_wake["w_sys_pre"]["outcome"] == "system_silence"

    assert by_wake["w_sys_post"]["considered_message_ids"] == loaded_ids
    assert by_wake["w_sys_post"]["sent_message_ids"] == []
    assert by_wake["w_sys_post"]["outcome"] == "system_silence"

    raw_jsonl = (tmp_path / "doorway.jsonl").read_text(encoding="utf-8")
    assert "SECRET_TEXT_" not in raw_jsonl
    assert "hi there" not in raw_jsonl


def test_shelf_policy_allows_format_discord_when_on_disk(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from companion.memory.shelf import active_shelf_filenames
    from companion.memory.shelf_policy import ShelfPolicyRow, validate_shelf_policy_for_entity

    assert "format_discord.md" not in active_shelf_filenames(include_format=True)

    sdir = tmp_path / "shelf"
    sdir.mkdir()
    for fname in ("charter.md", "stance.md", "voice_anchors.md", "tryouts.md", "emotions.md", "format_discord.md"):
        (sdir / fname).write_text("ok", encoding="utf-8")

    cfg = SimpleNamespace(format_shelf_enabled=False, tryouts_draft_enabled=True)
    rows = {
        ("alpha", "charter.md"): ShelfPolicyRow("alpha", "charter.md", "d", "erosion", "draft_approval"),
        ("alpha", "stance.md"): ShelfPolicyRow("alpha", "stance.md", "d", "erosion", "draft_approval"),
        ("alpha", "voice_anchors.md"): ShelfPolicyRow("alpha", "voice_anchors.md", "d", "erosion", "reverse_only"),
        ("alpha", "tryouts.md"): ShelfPolicyRow("alpha", "tryouts.md", "d", "loud", "draft_approval"),
        ("alpha", "emotions.md"): ShelfPolicyRow("alpha", "emotions.md", "d", "silent", "direct"),
        ("alpha", "format_discord.md"): ShelfPolicyRow("alpha", "format_discord.md", "d", "loud", "draft_approval"),
    }
    assert (
        validate_shelf_policy_for_entity(
            entity_slug="alpha",
            shelf_dir=sdir,
            companion_cfg=cfg,
            policy_table=rows,
        )
        == []
    )
    missing = dict(rows)
    missing.pop(("alpha", "format_discord.md"))
    errs = validate_shelf_policy_for_entity(
        entity_slug="alpha",
        shelf_dir=sdir,
        companion_cfg=cfg,
        policy_table=missing,
    )
    assert any("format_discord.md" in e for e in errs)


def test_daemon_worker_thread_preserves_entity_context_and_porch_format(tmp_path: Path) -> None:
    alpha = create_entity_room("alpha", display_name="Alpha", base_dir=tmp_path)

    # Plant a trap in base scaffold shelf so any contextvar leak loudly fails.
    base_shelf = tmp_path / "data" / "shelf"
    base_shelf.mkdir(parents=True, exist_ok=True)
    (base_shelf / "charter.md").write_text("BASE_SCAFFOLD_CHARTER_WRONG", encoding="utf-8")

    # Populate entity-scoped Tier 1A anchors, home format.md (must NOT load), and adopted format_discord.md.
    alpha_shelf = alpha.data_dir / "shelf"
    alpha_shelf.mkdir(parents=True, exist_ok=True)
    (alpha_shelf / "charter.md").write_text("ALPHA_CHARTER_ANCHOR", encoding="utf-8")
    (alpha_shelf / "stance.md").write_text("ALPHA_STANCE_ANCHOR", encoding="utf-8")
    (alpha_shelf / "voice_anchors.md").write_text("ALPHA_VOICE_ANCHOR", encoding="utf-8")
    (alpha_shelf / "format.md").write_text("ALPHA_HOME_FORMAT_MUST_NOT_LOAD", encoding="utf-8")
    (alpha_shelf / "format_discord.md").write_text(
        "§5 If a person asks what you are, answer in one plain, honest sentence.",
        encoding="utf-8",
    )

    cfg = _cfg(display_name="Alpha")
    llm = _ScriptedLLM((ToolCall("t1", "discord_silence", {"kind": "completion_silence"}),))

    with override_settings(BASE_DIR=tmp_path):
        # Create daemon inside entity_context WITHOUT explicitly passing shelf_dir/stats_dir.
        with entity_context(alpha):
            daemon = DiscordDoorwayDaemon(cfg, llm_client=llm, models_cfg=_models_cfg())
        try:
            assert daemon.queue is not None
            daemon.queue.enqueue(
                {
                    "reason": "direct",
                    "channel_id": "chan_family",
                    "guild_id": "guild_1",
                    "context": [
                        {
                            "message_id": "m_thread_1",
                            "timestamp": "2026-12-19T17:41:39Z",
                            "author_id": "sofia_1",
                            "author_display_name": "Sofia",
                            "author_kind": "human",
                            "content": "ping",
                        }
                    ],
                },
                now=1000.0,
            )

            # Run process_due_wakes on a brand-new thread (NO inherited contextvars).
            thread_results: list[Any] = []
            thread_errors: list[BaseException] = []

            def _worker_thread() -> None:
                try:
                    thread_results.extend(daemon.process_due_wakes(now=1000.0))
                except BaseException as exc:
                    thread_errors.append(exc)

            t = threading.Thread(target=_worker_thread)
            t.start()
            t.join(timeout=5.0)
            assert not t.is_alive()
            assert thread_errors == []
            assert len(thread_results) == 1
            res = thread_results[0]
            assert res.format_discord_adopted is True
            assert res.outcome == "completion_silence"

            sys_prompt = llm.calls[0]["system_prompt"]
            assert "ALPHA_CHARTER_ANCHOR" in sys_prompt
            assert "ALPHA_STANCE_ANCHOR" in sys_prompt
            assert "ALPHA_VOICE_ANCHOR" in sys_prompt
            assert "one plain, honest sentence" in sys_prompt
            assert "ALPHA_HOME_FORMAT_MUST_NOT_LOAD" not in sys_prompt
            assert "BASE_SCAFFOLD_CHARTER_WRONG" not in sys_prompt

            outcome_rows = [r for r in daemon.log.tail(10) if r.get("event") == "wake_outcome"]
            assert outcome_rows[-1]["format_discord_adopted"] is True
            assert outcome_rows[-1]["considered_message_ids"] == ["m_thread_1"]

            # Ensure workload stats landed inside the entity dir, NOT base scaffold data/stats.
            assert any((alpha.data_dir / "stats").iterdir())
            assert not (tmp_path / "data" / "stats").exists()
        finally:
            if daemon.queue is not None:
                daemon.queue.close()


def test_status_cli_reports_disk_snapshot_and_live_daemon_health(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io

    alpha = create_entity_room("alpha", display_name="Alpha", base_dir=tmp_path)
    (alpha.data_dir / "shelf").mkdir(parents=True, exist_ok=True)
    (alpha.data_dir / "shelf" / "format_discord.md").write_text("ADOPTED", encoding="utf-8")
    dlog = DoorwayMetadataLog(alpha.data_dir / "discord" / "doorway.jsonl")
    dlog.write("gateway_status", connected=True)

    with override_settings(BASE_DIR=tmp_path):
        # 1. control_port=0 -> honest disk_snapshot + last_logged_gateway_connected
        buf = io.StringIO()
        call_command("discord_doorway", "--entity", "alpha", "status", stdout=buf)
        snap = json.loads(buf.getvalue())
        assert snap["health_source"] == "disk_snapshot"
        assert snap["connected_known"] is False
        assert snap["connected"] is False
        assert snap["last_logged_gateway_connected"] is True
        assert snap["format_discord_adopted"] is True
        assert "control_port=0" in snap["health_note"]

        # 2. Live control API configured -> queries /health and returns connected=true
        monkeypatch.setenv("TEST_CTRL_KEY_ALPHA", "ctrl_live_secret_123")
        with entity_context(alpha):
            base_cfg = _cfg(control_port=0, control_key_env="TEST_CTRL_KEY_ALPHA")
            live_daemon = DiscordDoorwayDaemon(base_cfg)
        try:
            live_daemon.connected = True
            srv = make_control_server(
                live_daemon, host="127.0.0.1", port=0, control_key="ctrl_live_secret_123"
            )
            port = srv.server_address[1]
            t = threading.Thread(target=srv.serve_forever, daemon=True)
            t.start()
            try:
                cfg_path = alpha.config_dir / "discord.json"
                raw = json.loads(cfg_path.read_text(encoding="utf-8"))
                raw["control_port"] = port
                raw["control_key_env"] = "TEST_CTRL_KEY_ALPHA"
                cfg_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")

                buf2 = io.StringIO()
                call_command("discord_doorway", "--entity", "alpha", "status", stdout=buf2)
                live_snap = json.loads(buf2.getvalue())
                assert live_snap["health_source"] == "live_daemon"
                assert live_snap["connected_known"] is True
                assert live_snap["connected"] is True
                assert live_snap["format_discord_adopted"] is True
            finally:
                srv.shutdown()
                srv.server_close()
        finally:
            if live_daemon.queue is not None:
                live_daemon.queue.close()
