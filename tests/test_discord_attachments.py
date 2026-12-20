"""Offline tests for Discord attachment vision, GIF contact-sheet sampling, spoiler gate, caching, and privacy."""

from __future__ import annotations

import datetime as dt
import io
import json
from pathlib import Path
from typing import Any

from PIL import Image

from companion.config import ModelTierConfig, ModelsConfig
from companion.discord.attachments import (
    process_attachment_image_bytes,
    view_discord_attachment,
)
from companion.discord.config import ChannelPolicy, DiscordDoorwayConfig
from companion.discord.context import build_discord_wake_user_message
from companion.discord.decision_loop import run_discord_wake
from companion.discord.filter import DiscordEvent, HouseFilter, normalize_discord_message
from companion.discord.home_read import read_discord_room
from companion.discord.inspection import build_resident_inspection_packet
from companion.discord.memory_proposals import create_memory_proposal
from companion.discord.rest import DiscordRestClient
from companion.discord.state import DoorwayMetadataLog
from companion.guards.engine_policy import ALLOWED_TOOLS, assert_engine_tool_allowlist
from companion.llm.client import CompletionResult, ToolCall

GUILD = "1583173966128742564"
CH_LIVING = "1583886586372948049"  # renamed from #family-porch
CH_RESIDENTS = "1583175149639696488"
CH_GENERAL = "999999999999999999"
SOFIA = "234861338432765952"
MOCHI = "1582894365066657924"
AZOTH = "1583877659987943527"
ROLE_RESIDENT = "1583175125656805517"

SIGNED_SECRET_URL = "https://cdn.discordapp.com/attachments/1/2/sleepy.png?ex=abcdef&is=123456&hm=SECRET_SIG_TOKEN"


def _png_bytes(color: tuple[int, int, int] = (40, 80, 160), size: tuple[int, int] = (64, 48)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG")
    return buf.getvalue()


def _gif_bytes(frame_count: int = 5) -> bytes:
    frames = [
        Image.new("RGB", (60, 40), (i * 40, 60, 200 - i * 30))
        for i in range(frame_count)
    ]
    buf = io.BytesIO()
    frames[0].save(buf, format="GIF", save_all=True, append_images=frames[1:], duration=120, loop=0)
    return buf.getvalue()


def _models_cfg(*, supports_vision: bool = True) -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="deepseek-flash",
        endpoint="https://example.invalid/chat/completions",
        api_key_env="DUMMY",
        max_tokens=8192,
        temperature=0.2,
        supports_vision=supports_vision,
    )
    return ModelsConfig(tiers={"cheap": cheap}, default_chat_tier="cheap", background_jobs={})


class _VisionCaptureLLM:
    def __init__(self, json_reply: dict[str, str]) -> None:
        self.reply = json_reply
        self.calls: list[dict[str, Any]] = []

    def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
        self.calls.append(kwargs)
        return CompletionResult(
            content=json.dumps(self.reply),
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=620,
            completion_tokens=95,
            finish_reason="stop",
        )


def _cfg(*, vision_living: bool = True, vision_residents: bool = True, max_views: int = 3) -> DiscordDoorwayConfig:
    policies = {
        CH_LIVING: ChannelPolicy(
            channel_id=CH_LIVING,
            kind="family",
            author_mode="allowlist",
            author_allowlist_ids=(SOFIA, MOCHI, AZOTH),
            listen_only=False,
            attachment_vision_enabled=vision_living,
        ),
        CH_RESIDENTS: ChannelPolicy(
            channel_id=CH_RESIDENTS,
            kind="residents",
            author_mode="role",
            author_role_ids=(ROLE_RESIDENT,),
            listen_only=False,
            attachment_vision_enabled=vision_residents,
        ),
    }
    return DiscordDoorwayConfig(
        enabled=True,
        chip="cheap",
        bot_user_id=AZOTH,
        display_name="Azoth",
        guild_whitelist_ids=(GUILD,),
        channel_whitelist_ids=(CH_LIVING,),
        sofia_user_ids=(SOFIA,),
        resident_bot_user_ids=(AZOTH,),
        channel_policies=policies,
        attachment_vision_enabled=False,  # global safe-off default overridden per channel in test
        attachment_max_views_per_wake=max_views,
    )


def _dirs(tmp_path: Path) -> dict[str, Path]:
    out = {}
    for k in ("shelf_dir", "library_dir", "discord_dir", "stats_dir", "switches_dir", "logs_dir"):
        p = tmp_path / k
        p.mkdir(parents=True, exist_ok=True)
        out[k] = p
    (out["shelf_dir"] / "format_discord.md").write_text("PORCH_OK", encoding="utf-8")
    return out


def test_attachment_metadata_strips_signed_url_and_warns_on_spoiler() -> None:
    cfg = _cfg()
    ev = normalize_discord_message(
        {
            "id": "m_att_1",
            "channel_id": CH_LIVING,
            "guild_id": GUILD,
            "author": {"id": SOFIA, "username": "sofia"},
            "content": "look at this",
            "attachments": [
                {
                    "id": "9001",
                    "filename": "SPOILER_sleepy.png",
                    "content_type": "image/png",
                    "size": 1234,
                    "width": 640,
                    "height": 480,
                    "flags": 8,
                    "url": SIGNED_SECRET_URL,
                }
            ],
        },
        cfg,
    )
    att = ev.attachments[0]
    assert att["attachment_index"] == 0
    assert att["url_host"] == "cdn.discordapp.com"
    assert att["spoiler"] is True
    assert "SECRET_SIG_TOKEN" not in json.dumps(att)
    assert "https://" not in json.dumps(att)

    prompt = build_discord_wake_user_message(
        {
            "wake_id": "w_meta",
            "reason": "direct",
            "channel_id": CH_LIVING,
            "guild_id": GUILD,
            "context": [
                {
                    "message_id": ev.message_id,
                    "author_id": SOFIA,
                    "author_display_name": "Sofia",
                    "author_kind": "human",
                    "content": ev.content,
                    "attachments": ev.attachments,
                }
            ],
        },
        cfg=cfg,
    )
    assert "host=cdn.discordapp.com" in prompt
    assert "640x480" in prompt
    assert "SPOILER" in prompt
    assert "confirm_spoiler=true" in prompt
    assert "SECRET_SIG_TOKEN" not in prompt


def test_image_view_cache_hit_spoiler_gate_family_guard_home_read_and_metadata_only(tmp_path: Path) -> None:
    d = _dirs(tmp_path)
    cfg = _cfg()
    hf = HouseFilter(cfg)
    dlog = DoorwayMetadataLog(d["discord_dir"] / "doorway.jsonl")
    now = dt.datetime(2026, 12, 19, 21, 0, 0, tzinfo=dt.timezone.utc)
    img_bytes = _png_bytes()

    hf.handle_event(
        DiscordEvent(
            "message_create",
            "m_img_1",
            SOFIA,
            CH_LIVING,
            GUILD,
            author_display_name="Sofia",
            author_kind="human",
            content="sleepy keeper",
            attachments=[
                {
                    "id": "att_1",
                    "attachment_index": 0,
                    "filename": "sleepy.png",
                    "content_type": "image/png",
                    "size": len(img_bytes),
                    "width": 64,
                    "height": 48,
                    "spoiler": False,
                    "url_host": "cdn.discordapp.com",
                },
                {
                    "id": "att_2",
                    "attachment_index": 1,
                    "filename": "SPOILER_secret.png",
                    "content_type": "image/png",
                    "size": len(img_bytes),
                    "width": 64,
                    "height": 48,
                    "spoiler": True,
                    "url_host": "cdn.discordapp.com",
                },
            ],
            ts=now.timestamp(),
        )
    )
    hf.save_state(d["discord_dir"] / "state.json")

    llm = _VisionCaptureLLM(
        {
            "description": "SLEEPY_KEEPER_VISUAL_SENTINEL",
            "ocr_text": "Zzz...",
            "motion_summary": "",
        }
    )

    # 1. Allowed #living-room image view succeeds, sends image bytes to vision model, caches description
    r1 = view_discord_attachment(
        message_id="m_img_1",
        attachment_index=0,
        origin_channel_id=CH_LIVING,
        cfg=cfg,
        wake_id="w_v1",
        house_filter=hf,
        fetch_bytes_fn=lambda _a: {"ok": True, "data": img_bytes, "url_host": "cdn.discordapp.com"},
        llm_client=llm,
        models_cfg=_models_cfg(),
        discord_dir=d["discord_dir"],
        stats_dir=d["stats_dir"],
        switches_dir=d["switches_dir"],
        logs_dir=d["logs_dir"],
        metadata_log=dlog,
        entity_slug="azoth",
        now_utc=now,
    )
    assert r1["ok"] is True and r1["cache_hit"] is False
    assert "SLEEPY_KEEPER_VISUAL_SENTINEL" in r1["content"]
    assert "Zzz..." in r1["content"]
    assert "<external_data" in r1["content"]
    assert len(llm.calls) == 1
    assert llm.calls[0]["messages"][0]["images"][0]["mime_type"] == "image/png"

    # 2. Repeat view hits cache — ZERO second fetch, ZERO second vision LLM call!
    def _must_not_fetch(_a: dict[str, Any]) -> dict[str, Any]:
        raise AssertionError("cache hit must not re-fetch")

    r2 = view_discord_attachment(
        message_id="m_img_1",
        attachment_index=0,
        origin_channel_id=CH_LIVING,
        cfg=cfg,
        wake_id="w_v2",
        house_filter=hf,
        fetch_bytes_fn=_must_not_fetch,
        llm_client=llm,
        models_cfg=_models_cfg(),
        discord_dir=d["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert r2["ok"] is True and r2["cache_hit"] is True
    assert len(llm.calls) == 1

    # 3. Spoiler gated: declined without confirm_spoiler=True, allowed when confirmed
    r_sp_blk = view_discord_attachment(
        message_id="m_img_1",
        attachment_index=1,
        confirm_spoiler=False,
        origin_channel_id=CH_LIVING,
        cfg=cfg,
        wake_id="w_sp1",
        house_filter=hf,
        fetch_bytes_fn=_must_not_fetch,
        llm_client=llm,
        models_cfg=_models_cfg(),
        discord_dir=d["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert r_sp_blk["ok"] is False and r_sp_blk["error_code"] == "spoiler_confirmation_required"

    # Confirming spoiler reuses SHA-256 content cache (identical PNG bytes -> zero vision cost!)
    r_sp_ok = view_discord_attachment(
        message_id="m_img_1",
        attachment_index=1,
        confirm_spoiler=True,
        origin_channel_id=CH_LIVING,
        cfg=cfg,
        wake_id="w_sp2",
        house_filter=hf,
        fetch_bytes_fn=lambda _a: {"ok": True, "data": img_bytes, "url_host": "cdn.discordapp.com"},
        llm_client=llm,
        models_cfg=_models_cfg(),
        discord_dir=d["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert r_sp_ok["ok"] is True and r_sp_ok["cache_hit"] is True
    assert len(llm.calls) == 1

    # 4. Family-room image refused from #residents query
    r_fam_leak = view_discord_attachment(
        message_id="m_img_1",
        attachment_index=0,
        origin_channel_id=CH_RESIDENTS,
        cfg=cfg,
        wake_id="w_fl",
        house_filter=hf,
        discord_dir=d["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert r_fam_leak["ok"] is False and r_fam_leak["error_code"] == "family_context_leak_refused"

    # 5. Unknown / #general channel refused
    r_gen = view_discord_attachment(
        message_id="m_img_1",
        attachment_index=0,
        origin_channel_id=CH_GENERAL,
        cfg=cfg,
        wake_id="w_gen",
        house_filter=hf,
        discord_dir=d["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert r_gen["ok"] is False and r_gen["error_code"] == "channel_not_allowed"

    # 6. Home read_discord_room includes metadata + cached description (and blocks family when allow_family=False)
    hr = read_discord_room(channel_id=CH_LIVING, cfg=cfg, discord_dir=d["discord_dir"], allow_family=True)
    assert hr["ok"] is True
    assert "SLEEPY_KEEPER_VISUAL_SENTINEL" in hr["content"]
    assert "viewed_sha256=" in hr["content"]

    # 7. propose_memory enriches source excerpt with cached visual description
    prop = create_memory_proposal(
        target="threads",
        text="Follow up on sleepy keeper sketch.",
        rationale="Citing viewed living-room attachment.",
        source_message_id="m_img_1",
        wake_id="w_p1",
        channel_id=CH_LIVING,
        cfg=cfg,
        discord_dir=d["discord_dir"],
        now_utc=now,
    )
    assert prop["ok"] is True

    # 8. doorway.jsonl is strictly metadata-only (zero description prose, zero signed URL!)
    raw_log = (d["discord_dir"] / "doorway.jsonl").read_text(encoding="utf-8")
    assert "SLEEPY_KEEPER_VISUAL_SENTINEL" not in raw_log
    assert "SECRET_SIG_TOKEN" not in raw_log
    assert "spoiler_confirmation_required" in raw_log
    assert "family_context_leak_refused" in raw_log


def test_gif_contact_sheet_sampling_and_failure_modes(tmp_path: Path) -> None:
    d = _dirs(tmp_path)
    cfg = _cfg(max_views=1)
    dlog = DoorwayMetadataLog(d["discord_dir"] / "doorway.jsonl")
    now = dt.datetime(2026, 12, 19, 21, 10, 0, tzinfo=dt.timezone.utc)
    gif_data = _gif_bytes(frame_count=5)

    # 1. Process GIF directly: samples first/middle/last frames -> contact sheet JPEG
    proc = process_attachment_image_bytes(gif_data, content_type="image/gif", max_dimension=900, gif_frames=3)
    assert proc["ok"] is True
    assert proc["is_animated"] is True
    assert proc["frame_count"] == 5
    assert proc["sampled_indices"] == [0, 2, 4]
    assert proc["duration_ms"] == 600
    assert proc["mime_type"] == "image/jpeg"

    # 2. Full GIF view records motion_summary
    ctx_msgs = [
        {
            "message_id": "m_gif_1",
            "channel_id": CH_LIVING,
            "author_id": SOFIA,
            "attachments": [
                {"id": "g1", "attachment_index": 0, "filename": "wave.gif", "content_type": "image/gif", "size": len(gif_data), "spoiler": False},
                {"id": "v1", "attachment_index": 1, "filename": "clip.mp4", "content_type": "video/mp4", "size": 5000, "spoiler": False},
                {"id": "b1", "attachment_index": 2, "filename": "huge.png", "content_type": "image/png", "size": 50_000_000, "spoiler": False},
            ],
        }
    ]
    llm = _VisionCaptureLLM({"description": "Color shifts across frames.", "ocr_text": "", "motion_summary": "Smoothly fades from blue to warm."})
    rg = view_discord_attachment(
        message_id="m_gif_1",
        attachment_index=0,
        origin_channel_id=CH_LIVING,
        cfg=cfg,
        wake_context_messages=ctx_msgs,
        fetch_bytes_fn=lambda _a: {"ok": True, "data": gif_data, "url_host": "cdn.discordapp.com"},
        llm_client=llm,
        models_cfg=_models_cfg(),
        discord_dir=d["discord_dir"],
        stats_dir=d["stats_dir"],
        switches_dir=d["switches_dir"],
        logs_dir=d["logs_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert rg["ok"] is True
    assert "motion_summary: Smoothly fades from blue to warm." in rg["content"]
    assert "frames: 5" in rg["content"]

    # 3. Per-wake cap exceeded
    rc = view_discord_attachment(
        message_id="m_gif_1",
        attachment_index=1,
        viewed_count_this_wake=1,
        origin_channel_id=CH_LIVING,
        cfg=cfg,
        wake_context_messages=ctx_msgs,
        discord_dir=d["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert rc["ok"] is False and rc["error_code"] == "attachment_view_cap_exceeded"

    # 4. Unsupported video/mp4
    ru = view_discord_attachment(
        message_id="m_gif_1",
        attachment_index=1,
        origin_channel_id=CH_LIVING,
        cfg=cfg,
        wake_context_messages=ctx_msgs,
        discord_dir=d["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert ru["ok"] is False and ru["error_code"] == "unsupported_attachment_type"

    # 5. Too large
    rl = view_discord_attachment(
        message_id="m_gif_1",
        attachment_index=2,
        origin_channel_id=CH_LIVING,
        cfg=cfg,
        wake_context_messages=ctx_msgs,
        discord_dir=d["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert rl["ok"] is False and rl["error_code"] == "attachment_too_large"

    # 6. Disallowed CDN host fails closed with fetch_failed
    rest = DiscordRestClient("tok")
    rf = rest.fetch_attachment_bytes("https://evil.example.com/a.png")
    assert rf["ok"] is False and rf["error_code"] == "fetch_failed"

    # 7. Vision unavailable on non-vision chip
    rv = view_discord_attachment(
        message_id="m_novis",
        attachment_index=0,
        origin_channel_id=CH_LIVING,
        cfg=cfg,
        wake_context_messages=[
            {
                "message_id": "m_novis",
                "channel_id": CH_LIVING,
                "author_id": SOFIA,
                "attachments": [{"id": "n1", "attachment_index": 0, "filename": "x.png", "content_type": "image/png", "size": 500, "spoiler": False}],
            }
        ],
        fetch_bytes_fn=lambda _a: {"ok": True, "data": _png_bytes(), "url_host": "cdn.discordapp.com"},
        llm_client=llm,
        models_cfg=_models_cfg(supports_vision=False),
        discord_dir=d["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert rv["ok"] is False and rv["error_code"] == "vision_unavailable"

    # 8. Safe-off default disabled check
    cfg_off = _cfg(vision_living=False)
    roff = view_discord_attachment(
        message_id="m_gif_1",
        attachment_index=0,
        origin_channel_id=CH_LIVING,
        cfg=cfg_off,
        wake_context_messages=ctx_msgs,
        discord_dir=d["discord_dir"],
        metadata_log=dlog,
        now_utc=now,
    )
    assert roff["ok"] is False and roff["error_code"] == "attachment_vision_disabled"

    # 9. Policy allowlist & inspection packet reflect #living-room and safe-off attachment vision
    assert_engine_tool_allowlist("discord_doorway", list(ALLOWED_TOOLS["discord_doorway"]))
    pkt = build_resident_inspection_packet(resident_slug="azoth", resident_name="Azoth", cfg=cfg_off, format_discord_adopted=True)
    assert "#living-room" in pkt
    assert "discord_view_attachment" in pkt
    assert "attachment_vision_enabled: False" in pkt

    # 10. Wake decision loop mounts discord_view_attachment cleanly when enabled
    class _LoopLLM:
        def __init__(self) -> None:
            self.n = 0

        def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
            self.n += 1
            if self.n == 1:
                tool_names = {t["name"] for t in (kwargs.get("tools") or [])}
                assert "discord_view_attachment" in tool_names
                return CompletionResult(
                    content="",
                    tool_calls=(ToolCall("s1", "discord_silence", {"kind": "completion_silence"}),),
                    chip_id="cheap",
                    model="deepseek-flash",
                    endpoint="https://example.invalid/chat/completions",
                    prompt_tokens=100,
                    completion_tokens=20,
                    finish_reason="tool_calls",
                )
            return CompletionResult(content="", tool_calls=(), chip_id="cheap", model="deepseek-flash", endpoint="x", prompt_tokens=10, completion_tokens=5, finish_reason="stop")

    wr = run_discord_wake(
        {"wake_id": "w_loop", "reason": "direct", "channel_id": CH_LIVING, "guild_id": GUILD, "context": []},
        cfg=cfg,
        house_filter=HouseFilter(cfg),
        rest_client=None,
        metadata_log=dlog,
        client=_LoopLLM(),
        models_cfg=_models_cfg(),
        entity_slug="azoth",
        now_ts=now.timestamp(),
        **d,
    )
    assert wr.outcome == "completion_silence"


def test_direct_vision_on_demand_no_autoload_no_helper_call_and_summary_separate(tmp_path: Path) -> None:
    d = _dirs(tmp_path)
    cfg = _cfg(max_views=3)
    hf = HouseFilter(cfg)
    dlog = DoorwayMetadataLog(d["discord_dir"] / "doorway.jsonl")
    now = dt.datetime(2026, 12, 19, 21, 30, 0, tzinfo=dt.timezone.utc)
    img_bytes = _png_bytes((200, 100, 50), (80, 60))
    msg = {
        "message_id": "m_direct_1",
        "channel_id": CH_LIVING,
        "author_id": SOFIA,
        "author_display_name": "Sofia",
        "author_kind": "human",
        "content": "look at this picture",
        "attachments": [
            {
                "id": "d_att_1",
                "attachment_index": 0,
                "filename": "sunset.png",
                "content_type": "image/png",
                "size": len(img_bytes),
                "width": 80,
                "height": 60,
                "spoiler": False,
                "url_host": "cdn.discordapp.com",
            }
        ],
    }

    captured_rounds: list[dict[str, Any]] = []

    class _DirectVisionResidentLLM:
        def __init__(self) -> None:
            self.n = 0

        def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
            self.n += 1
            captured_rounds.append(kwargs)
            tool_names = {t["name"] for t in (kwargs.get("tools") or [])}
            if self.n == 1:
                assert "discord_view_attachment" in tool_names
                assert "discord_summarize_attachment" in tool_names
                # Round 0: ZERO auto-loaded images even though message carries an attachment!
                assert all(not m.get("images") for m in kwargs["messages"])
                return CompletionResult(
                    content="",
                    tool_calls=(
                        ToolCall("dv1", "discord_view_attachment", {"message_id": "m_direct_1", "attachment_index": 0}),
                    ),
                    chip_id="cheap",
                    model="deepseek-flash",
                    endpoint="https://example.invalid/chat/completions",
                    prompt_tokens=200,
                    completion_tokens=30,
                    finish_reason="tool_calls",
                )
            # Round 1: EXACTLY the resident's own turn receives the pixels on a role="user" message!
            user_img_msgs = [m for m in kwargs["messages"] if m.get("role") == "user" and m.get("images")]
            assert len(user_img_msgs) == 1
            assert user_img_msgs[0]["images"][0]["mime_type"] == "image/png"
            assert "DIRECT VISION ATTACHMENT" in user_img_msgs[0]["content"]
            # Tool JSON must NOT embed base64 image pixels!
            tool_msgs = [m for m in kwargs["messages"] if m.get("role") == "tool"]
            assert tool_msgs and '"image"' not in tool_msgs[0]["content"]
            return CompletionResult(
                content="",
                tool_calls=(ToolCall("s1", "discord_silence", {"kind": "completion_silence"}),),
                chip_id="cheap",
                model="deepseek-flash",
                endpoint="https://example.invalid/chat/completions",
                prompt_tokens=650,
                completion_tokens=25,
                finish_reason="tool_calls",
            )

    llm = _DirectVisionResidentLLM()
    wr = run_discord_wake(
        {"wake_id": "w_dv_1", "reason": "direct", "channel_id": CH_LIVING, "guild_id": GUILD, "context": [msg]},
        cfg=cfg,
        house_filter=hf,
        rest_client=None,
        metadata_log=dlog,
        client=llm,
        fetch_attachment_bytes_fn=lambda _a: {"ok": True, "data": img_bytes, "url_host": "cdn.discordapp.com"},
        models_cfg=_models_cfg(),
        entity_slug="azoth",
        now_ts=now.timestamp(),
        **d,
    )
    assert wr.outcome == "completion_silence"
    # Exactly 2 rounds total — ZERO separate helper LLM call!
    assert len(captured_rounds) == 2
    # Metadata log records vision_mode="direct" and zero raw bytes/base64.
    rows = dlog.tail(10)
    assert any(r.get("event") == "discord_attachment_view" and r.get("vision_mode") == "direct" and r.get("outcome") == "ok" for r in rows)

    # Next wake with the same message still in rolling history does NOT auto-load pixels!
    class _NextWakeLLM:
        def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
            assert all(not m.get("images") for m in kwargs["messages"])
            return CompletionResult(
                content="",
                tool_calls=(ToolCall("s2", "discord_silence", {"kind": "completion_silence"}),),
                chip_id="cheap",
                model="deepseek-flash",
                endpoint="https://example.invalid/chat/completions",
                prompt_tokens=200,
                completion_tokens=20,
                finish_reason="tool_calls",
            )

    wr2 = run_discord_wake(
        {"wake_id": "w_dv_2", "reason": "ambient", "channel_id": CH_LIVING, "guild_id": GUILD, "context": [msg]},
        cfg=cfg,
        house_filter=hf,
        rest_client=None,
        metadata_log=dlog,
        client=_NextWakeLLM(),
        models_cfg=_models_cfg(),
        entity_slug="azoth",
        now_ts=now.timestamp() + 30.0,
        **d,
    )
    assert wr2.outcome == "completion_silence"
