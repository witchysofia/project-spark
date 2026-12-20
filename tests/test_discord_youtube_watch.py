"""Offline tests for Discord doorway `watch_youtube` separate whitelist & Free Tier handoff."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

import pytest

from companion.config import ModelTierConfig, ModelsConfig
from companion.discord.config import ChannelPolicy, DiscordDoorwayConfig
from companion.discord.decision_loop import build_discord_tool_schemas, run_discord_wake
from companion.discord.filter import HouseFilter
from companion.discord.inspection import build_resident_inspection_packet
from companion.discord.state import DoorwayMetadataLog
from companion.guards.engine_policy import ALLOWED_TOOLS, assert_engine_tool_allowlist
from companion.llm.client import CompletionResult, ToolCall

GUILD = "1583173966128742564"
CH_LIVING = "1583886586372948049"
CH_RESIDENTS = "1583175149639696488"
SOFIA = "234861338432765952"
AZOTH = "1583877659987943527"
ROLE_RESIDENT = "1583175125656805517"
YT_URL = "https://www.youtube.com/watch?v=dQw4w9WgXcQ"


def _models_cfg() -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="deepseek-flash",
        endpoint="https://example.invalid/chat/completions",
        api_key_env="DUMMY",
        max_tokens=8192,
        temperature=0.2,
    )
    premium = ModelTierConfig(
        chip_id="premium",
        provider="gemini",
        model="gemini-3.8-flash",
        endpoint="https://generativelanguage.googleapis.com/v1beta",
        api_key_env="GEMINI_API_KEY",
        max_tokens=8192,
        temperature=0.2,
        supports_vision=True,
        supports_video=True,
    )
    return ModelsConfig(
        tiers={"cheap": cheap, "premium": premium},
        default_chat_tier="cheap",
        background_jobs={},
    )


def _cfg(*, yt_living: bool = True, yt_residents: bool = False) -> DiscordDoorwayConfig:
    return DiscordDoorwayConfig(
        enabled=True,
        chip="cheap",
        allow_premium_chip=False,
        bot_user_id=AZOTH,
        display_name="Azoth",
        guild_whitelist_ids=(GUILD,),
        channel_whitelist_ids=(CH_LIVING,),
        sofia_user_ids=(SOFIA,),
        resident_bot_user_ids=(AZOTH,),
        channel_policies={
            CH_LIVING: ChannelPolicy(
                channel_id=CH_LIVING,
                kind="family",
                author_mode="allowlist",
                author_allowlist_ids=(SOFIA, AZOTH),
                youtube_watch_enabled=yt_living,
            ),
            CH_RESIDENTS: ChannelPolicy(
                channel_id=CH_RESIDENTS,
                kind="residents",
                author_mode="role",
                author_role_ids=(ROLE_RESIDENT,),
                youtube_watch_enabled=yt_residents,
            ),
        },
        youtube_watch_enabled=False,  # global safe-off default
        youtube_watch_max_calls_per_wake=1,
    )


def _dirs(tmp_path: Path) -> dict[str, Path]:
    out = {}
    for k in ("shelf_dir", "library_dir", "discord_dir", "stats_dir", "switches_dir", "logs_dir"):
        p = tmp_path / k
        p.mkdir(parents=True, exist_ok=True)
        out[k] = p
    (out["shelf_dir"] / "format_discord.md").write_text("PORCH_OK", encoding="utf-8")
    return out


def test_youtube_watch_whitelist_kill_switch_and_free_key_only(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = _dirs(tmp_path)
    cfg = _cfg(yt_living=True, yt_residents=False)
    assert_engine_tool_allowlist("discord_doorway", list(ALLOWED_TOOLS["discord_doorway"]))

    # 1. Mounted on #living-room only, NOT on #residents!
    living_tools = {t["name"] for t in build_discord_tool_schemas(cfg, channel_id=CH_LIVING, switches_dir=d["switches_dir"])}
    res_tools = {t["name"] for t in build_discord_tool_schemas(cfg, channel_id=CH_RESIDENTS, switches_dir=d["switches_dir"])}
    assert "watch_youtube" in living_tools
    assert "watch_youtube" not in res_tools

    # 2. Kill switch watch_youtube.OFF removes it cleanly.
    (d["switches_dir"] / "watch_youtube.OFF").write_text("off", encoding="utf-8")
    off_tools = {t["name"] for t in build_discord_tool_schemas(cfg, channel_id=CH_LIVING, switches_dir=d["switches_dir"])}
    assert "watch_youtube" not in off_tools
    (d["switches_dir"] / "watch_youtube.OFF").unlink()

    # 3. Free-tier-only guard: PAID key present but FREE key missing -> refused cleanly!
    monkeypatch.delenv("GEMINI_API_KEY_FREE", raising=False)
    monkeypatch.setenv("GEMINI_API_KEY_PAID", "fake-paid-should-not-be-used")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-fallback-should-not-be-used")

    dlog = DoorwayMetadataLog(d["discord_dir"] / "doorway.jsonl")
    now = dt.datetime(2026, 12, 20, 16, 0, 0, tzinfo=dt.timezone.utc)

    class _NoKeyLLM:
        def __init__(self) -> None:
            self.n = 0

        def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
            self.n += 1
            if self.n == 1:
                return CompletionResult(
                    content="",
                    tool_calls=(ToolCall("y1", "watch_youtube", {"url": YT_URL}),),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=120,
                    completion_tokens=20,
                    finish_reason="tool_calls",
                )
            tool_msgs = [m for m in kwargs["messages"] if m.get("role") == "tool"]
            assert "youtube_free_key_missing" in tool_msgs[0]["content"]
            assert tier.api_key_env != "GEMINI_API_KEY_PAID"
            assert all(not m.get("videos") for m in kwargs["messages"])
            return CompletionResult(
                content="",
                tool_calls=(ToolCall("s1", "discord_silence", {"kind": "completion_silence"}),),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=140,
                completion_tokens=20,
                finish_reason="tool_calls",
            )

    wr_nokey = run_discord_wake(
        {"wake_id": "w_yt_nokey", "reason": "direct", "channel_id": CH_LIVING, "guild_id": GUILD, "context": []},
        cfg=cfg,
        house_filter=HouseFilter(cfg),
        rest_client=None,
        metadata_log=dlog,
        client=_NoKeyLLM(),
        models_cfg=_models_cfg(),
        entity_slug="azoth",
        now_ts=now.timestamp(),
        **d,
    )
    assert wr_nokey.outcome == "completion_silence"
    assert any(r.get("event") == "discord_youtube_watch" and r.get("error_code") == "youtube_free_key_missing" for r in dlog.tail(10))

    # 4. With GEMINI_API_KEY_FREE present -> hands off to Gemini pinned to FREE key, ephemeral 1 round only!
    monkeypatch.setenv("GEMINI_API_KEY_FREE", "fake-free-key")
    seen_tiers: list[tuple[str, str, bool]] = []

    class _FreeWatchLLM:
        def __init__(self) -> None:
            self.n = 0

        def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
            self.n += 1
            has_vid = any(bool(m.get("videos")) for m in kwargs["messages"])
            seen_tiers.append((tier.provider, tier.api_key_env, has_vid))
            if self.n == 1:
                assert not has_vid
                return CompletionResult(
                    content="",
                    tool_calls=(ToolCall("y2", "watch_youtube", {"url": YT_URL, "start_offset": "10s", "end_offset": "40s"}),),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=150,
                    completion_tokens=25,
                    finish_reason="tool_calls",
                )
            assert has_vid is True
            assert tier.provider == "gemini"
            assert tier.api_key_env == "GEMINI_API_KEY_FREE"
            tool_msgs = [m for m in kwargs["messages"] if m.get("role") == "tool"]
            assert "_inline_video" not in tool_msgs[0]["content"]
            return CompletionResult(
                content="",
                tool_calls=(ToolCall("s2", "discord_silence", {"kind": "completion_silence"}),),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=500,
                completion_tokens=30,
                finish_reason="tool_calls",
            )

    wr_ok = run_discord_wake(
        {"wake_id": "w_yt_ok", "reason": "direct", "channel_id": CH_LIVING, "guild_id": GUILD, "context": []},
        cfg=cfg,
        house_filter=HouseFilter(cfg),
        rest_client=None,
        metadata_log=dlog,
        client=_FreeWatchLLM(),
        models_cfg=_models_cfg(),
        entity_slug="azoth",
        now_ts=now.timestamp() + 10.0,
        **d,
    )
    assert wr_ok.outcome == "completion_silence"
    assert seen_tiers == [
        ("openai_compatible", "DUMMY", False),
        ("gemini", "GEMINI_API_KEY_FREE", True),
    ]
    rows = dlog.tail(20)
    assert any(
        r.get("event") == "discord_youtube_watch"
        and r.get("video_id") == "dQw4w9WgXcQ"
        and r.get("billing_tier") == "free"
        and r.get("outcome") == "ok"
        for r in rows
    )

    pkt = build_resident_inspection_packet(resident_slug="azoth", resident_name="Azoth", cfg=cfg, format_discord_adopted=True)
    assert "youtube_watch_enabled" in pkt
    assert "GEMINI_API_KEY_FREE" in pkt


def test_youtube_watch_free_to_paid_escalation_only_on_429(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    d = _dirs(tmp_path)
    cfg = DiscordDoorwayConfig(
        enabled=True,
        chip="cheap",
        allow_premium_chip=False,
        bot_user_id=AZOTH,
        display_name="Azoth",
        guild_whitelist_ids=(GUILD,),
        channel_whitelist_ids=(CH_LIVING,),
        sofia_user_ids=(SOFIA,),
        resident_bot_user_ids=(AZOTH,),
        channel_policies={
            CH_LIVING: ChannelPolicy(
                channel_id=CH_LIVING,
                kind="family",
                author_mode="allowlist",
                author_allowlist_ids=(SOFIA, AZOTH),
                youtube_watch_enabled=True,
                youtube_watch_allow_paid_fallback=True,
            ),
        },
        youtube_watch_enabled=False,
        youtube_watch_allow_paid_fallback=False,
    )
    monkeypatch.setenv("GEMINI_API_KEY_FREE", "fake-free")
    monkeypatch.setenv("GEMINI_API_KEY_PAID", "fake-paid")
    dlog = DoorwayMetadataLog(d["discord_dir"] / "doorway.jsonl")
    now = dt.datetime(2026, 12, 20, 16, 30, 0, tzinfo=dt.timezone.utc)

    class _QuotaErr(RuntimeError):
        status_code = 429

    calls: list[str] = []

    class _EscalateLLM:
        def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
            calls.append(tier.api_key_env)
            if len(calls) == 1:
                return CompletionResult(
                    content="",
                    tool_calls=(ToolCall("y1", "watch_youtube", {"url": YT_URL}),),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=100,
                    completion_tokens=20,
                    finish_reason="tool_calls",
                )
            if tier.api_key_env == "GEMINI_API_KEY_FREE":
                raise _QuotaErr("RESOURCE_EXHAUSTED: free quota exceeded")
            assert tier.api_key_env == "GEMINI_API_KEY_PAID"
            return CompletionResult(
                content="",
                tool_calls=(ToolCall("s1", "discord_silence", {"kind": "completion_silence"}),),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=450,
                completion_tokens=25,
                finish_reason="tool_calls",
            )

    wr_ok = run_discord_wake(
        {"wake_id": "w_esc_ok", "reason": "direct", "channel_id": CH_LIVING, "guild_id": GUILD, "context": []},
        cfg=cfg,
        house_filter=HouseFilter(cfg),
        rest_client=None,
        metadata_log=dlog,
        client=_EscalateLLM(),
        models_cfg=_models_cfg(),
        entity_slug="azoth",
        now_ts=now.timestamp(),
        **d,
    )
    assert wr_ok.outcome == "completion_silence"
    assert calls == ["DUMMY", "GEMINI_API_KEY_FREE", "GEMINI_API_KEY_PAID"]
    assert any(
        r.get("event") == "discord_youtube_watch_escalation"
        and r.get("from_tier") == "free"
        and r.get("to_tier") == "paid"
        and r.get("reason") == "quota_429"
        for r in dlog.tail(20)
    )

    # Non-quota error (e.g. 400) MUST NOT escalate to GEMINI_API_KEY_PAID!
    non_quota_calls: list[str] = []

    class _BadUrlErr(RuntimeError):
        status_code = 400

    class _NoEscalateLLM:
        def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
            non_quota_calls.append(tier.api_key_env)
            if len(non_quota_calls) == 1:
                return CompletionResult(
                    content="",
                    tool_calls=(ToolCall("y2", "watch_youtube", {"url": YT_URL}),),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=100,
                    completion_tokens=20,
                    finish_reason="tool_calls",
                )
            raise _BadUrlErr("400 Invalid video")

    wr_fail = run_discord_wake(
        {"wake_id": "w_esc_no", "reason": "direct", "channel_id": CH_LIVING, "guild_id": GUILD, "context": []},
        cfg=cfg,
        house_filter=HouseFilter(cfg),
        rest_client=None,
        metadata_log=dlog,
        client=_NoEscalateLLM(),
        models_cfg=_models_cfg(),
        entity_slug="azoth",
        now_ts=now.timestamp() + 10.0,
        **d,
    )
    assert wr_fail.outcome == "system_silence"
    assert non_quota_calls == ["DUMMY", "GEMINI_API_KEY_FREE"]
    assert "GEMINI_API_KEY_PAID" not in non_quota_calls
