"""Fail-closed per-resident Discord doorway configuration (`config/discord.json`).

Security invariants:
- Default `enabled: false`.
- Missing file, malformed JSON, non-object JSON, or non-boolean `enabled` fail closed
  to a disabled config with `config_error` populated (never raises into a live send path).
- Bot tokens and localhost control keys are referenced ONLY by environment variable name;
  plaintext secrets are never stored in config files or serialized into logs/packets.
"""

from __future__ import annotations

import json
import os
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from companion.config import get_config_dir

DISCORD_CONFIG_FILENAME = "discord.json"


def resolve_discord_config_path(cfg_path: str | Path | None = None) -> Path:
    if cfg_path is not None:
        return Path(cfg_path)
    return get_config_dir() / DISCORD_CONFIG_FILENAME


def _as_str_tuple(raw: Any) -> tuple[str, ...]:
    if not isinstance(raw, (list, tuple)):
        return ()
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        val = str(item or "").strip()
        if val and val not in seen:
            seen.add(val)
            out.append(val)
    return tuple(out)


def _as_str_dict(raw: Any) -> dict[str, str]:
    if not isinstance(raw, dict):
        return {}
    return {
        str(k).strip(): str(v).strip()
        for k, v in raw.items()
        if str(k).strip() and str(v).strip()
    }


def _as_float_dict(raw: Any) -> dict[str, float]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, float] = {}
    for k, v in raw.items():
        key = str(k).strip()
        if not key:
            continue
        try:
            out[key] = float(v)
        except (TypeError, ValueError):
            continue
    return out


def _clamp_int(val: Any, default: int, lo: int, hi: int) -> int:
    try:
        num = int(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, num))


def _clamp_float(val: Any, default: float, lo: float, hi: float) -> float:
    try:
        num = float(val)
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, num))


def _as_optional_bool(raw: Any) -> bool | None:
    if isinstance(raw, bool):
        return raw
    # Support explicit sentinel string e.g. "resident_specific_existing" / null -> inherit switch.
    return None


def _as_optional_int(raw: Any, lo: int = 1, hi: int = 500) -> int | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        return max(lo, min(hi, int(raw)))
    except (TypeError, ValueError):
        return None


HARD_MAX_SOFT_CAP_SLEEP_HOURS = 0.5  # 30 minutes hard ceiling for soft-cap sleep.


@dataclass(frozen=True)
class ChannelPolicy:
    channel_id: str
    kind: str = "family"
    author_mode: str = "allowlist"  # "allowlist" | "role"
    author_allowlist_ids: tuple[str, ...] = ()
    author_role_ids: tuple[str, ...] = ()
    listen_only: bool = False
    channel_soft_cap_per_hour: int | None = None
    proactive_enabled: bool | None = None
    proactive_seed_required: bool | None = None
    summary_enabled: bool | None = None
    read_access_enabled: bool | None = None
    reaction_visibility_enabled: bool | None = None
    name_wake_enabled: bool | None = None
    warm_chair_enabled: bool | None = None
    attachment_vision_enabled: bool | None = None
    youtube_watch_enabled: bool | None = None
    youtube_watch_allow_paid_fallback: bool | None = None
    associative_status_enabled: bool | None = None
    associative_search_enabled: bool | None = None
    people_lookup_enabled: bool | None = None
    people_proposals_enabled: bool | None = None


def _parse_channel_policies(raw: Any) -> dict[str, ChannelPolicy]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, ChannelPolicy] = {}
    for raw_cid, raw_pol in raw.items():
        cid = str(raw_cid or "").strip()
        if not cid or not isinstance(raw_pol, dict):
            continue
        mode = str(raw_pol.get("author_mode") or "allowlist").strip().lower()
        out[cid] = ChannelPolicy(
            channel_id=cid,
            kind=str(raw_pol.get("kind") or "unknown").strip().lower() or "unknown",
            author_mode=mode,
            author_allowlist_ids=_as_str_tuple(raw_pol.get("author_allowlist_ids")),
            author_role_ids=_as_str_tuple(raw_pol.get("author_role_ids")),
            listen_only=bool(raw_pol.get("listen_only", False)),
            channel_soft_cap_per_hour=_as_optional_int(raw_pol.get("channel_soft_cap_per_hour")),
            proactive_enabled=_as_optional_bool(raw_pol.get("proactive_enabled")),
            proactive_seed_required=_as_optional_bool(raw_pol.get("proactive_seed_required")),
            summary_enabled=_as_optional_bool(raw_pol.get("summary_enabled")),
            read_access_enabled=_as_optional_bool(raw_pol.get("read_access_enabled")),
            reaction_visibility_enabled=_as_optional_bool(raw_pol.get("reaction_visibility_enabled")),
            name_wake_enabled=_as_optional_bool(raw_pol.get("name_wake_enabled")),
            warm_chair_enabled=_as_optional_bool(raw_pol.get("warm_chair_enabled")),
            attachment_vision_enabled=_as_optional_bool(raw_pol.get("attachment_vision_enabled")),
            youtube_watch_enabled=_as_optional_bool(raw_pol.get("youtube_watch_enabled")),
            youtube_watch_allow_paid_fallback=_as_optional_bool(raw_pol.get("youtube_watch_allow_paid_fallback")),
            associative_status_enabled=_as_optional_bool(raw_pol.get("associative_status_enabled")),
            associative_search_enabled=_as_optional_bool(raw_pol.get("associative_search_enabled")),
            people_lookup_enabled=_as_optional_bool(raw_pol.get("people_lookup_enabled")),
            people_proposals_enabled=_as_optional_bool(raw_pol.get("people_proposals_enabled")),
        )
    return out


@dataclass(frozen=True)
class DiscordDoorwayConfig:
    # Master gate (strictly False by default).
    enabled: bool = False
    chip: str = "cheap"
    allow_premium_chip: bool = False

    # Identity (env var name ONLY — never plaintext token).
    bot_token_env: str = "DISCORD_BOT_TOKEN"
    application_id: str = ""
    bot_user_id: str = ""
    display_name: str = ""

    # Whitelists (default deny).
    guild_whitelist_ids: tuple[str, ...] = ()
    channel_whitelist_ids: tuple[str, ...] = ()
    dm_enabled: bool = False
    dm_whitelist_user_ids: tuple[str, ...] = ()
    dm_channels: dict[str, str] = field(default_factory=dict)
    author_allowlist_ids: tuple[str, ...] = ()
    author_blocklist_ids: tuple[str, ...] = ()
    resident_bot_user_ids: tuple[str, ...] = ()
    sofia_user_ids: tuple[str, ...] = ()
    sofia_exempt_soft_cap: bool = True
    sofia_exempt_deliberate_sleep: bool = False
    room_kinds: dict[str, str] = field(default_factory=dict)

    # Context bounds.
    context_max_messages: int = 50
    direct_context_messages: int = 15
    dm_context_messages: int = 25
    context_max_chars: int = 8000

    # Ambient waking, settle wait, heat & pacing.
    ambient_min_messages: int = 2
    ambient_max_messages: int = 5
    ambient_settle_wait_seconds: float = 15.0
    ambient_time_sweep_seconds: float = 3600.0
    ambient_heat_enabled: bool = True
    ambient_heat_floor_seconds: float = 180.0
    ambient_heat_window_seconds: float = 1800.0
    ambient_heat_bot_weight: float = 0.35
    ambient_heat_room_kind_weights: dict[str, float] = field(default_factory=dict)
    ambient_max_checks_per_10min: int = 8
    ambient_min_decision_interval_seconds: float = 45.0
    post_speak_cooldown_seconds: float = 15.0
    per_person_direct_cooldown_seconds: float = 15.0
    bell_ringing_cooldown_seconds: float = 300.0

    # Outbound behavior & safety caps.
    max_speaks_per_wake: int = 2
    max_reactions_per_wake: int = 3
    allow_mentions_outbound: bool = False
    allow_edit_own: bool = False
    channel_soft_cap_per_hour: int = 20
    dm_soft_cap_per_hour: int = 40
    hard_cap_per_day: int = 300
    goodbye_window_seconds: float = 300.0
    soft_cap_sleep_min_hours: float = 0.25
    soft_cap_sleep_max_hours: float = 0.5
    soft_cap_sleep_clamped: bool = False
    deliberate_sleep_min_hours: float = 0.25
    deliberate_sleep_max_hours: float = 12.0

    # Expecting-reply flags & proactive knock-first (default off).
    expecting_reply_default_ttl_seconds: float = 86400.0
    expecting_reply_max_ttl_seconds: float = 604800.0
    proactive_enabled: bool = False
    proactive_channel_ids: tuple[str, ...] = ()
    proactive_seed_required: bool = False
    knock_seed_default_ttl_seconds: float = 604800.0
    knock_seed_max_per_channel: int = 10
    knock_seed_max_chars: int = 500
    proactive_min_interval_seconds: float = 21600.0
    proactive_max_interval_seconds: float = 86400.0
    proactive_silence_backoff_multiplier: float = 1.5
    room_context_stale_seconds: float = 86400.0

    # Optional hallway indexing (v1 off by default).
    hallway_indexing_enabled: bool = False
    hallway_indexed_channel_ids: tuple[str, ...] = ()

    # Separate per-resident / per-channel porch continuity switches (safe-off defaults).
    porch_summary_enabled: bool = False
    porch_summary_channel_ids: tuple[str, ...] = ()
    porch_read_access_enabled: bool = False
    porch_read_access_channel_ids: tuple[str, ...] = ()
    porch_read_shelf_files: tuple[str, ...] = (
        "charter.md",
        "stance.md",
        "voice_anchors.md",
        "emotions.md",
        "tryouts.md",
        "cue_index.md",
        "format_discord.md",
    )
    porch_read_library_blocks: tuple[str, ...] = (
        "interests",
        "positions",
        "beliefs",
        "origin",
        "project",
        "threads",
        "mistakes",
        "questions",
        "wants",
        "regrets",
        "changes",
        "reading_log",
        "watching_log",
    )
    porch_read_max_calls_per_wake: int = 3
    porch_read_max_chars_per_result: int = 4000

    # Completion budget, retry & safe plain-text salvage (fixes 1024-token exhaustion).
    decision_max_tokens: int = 4096
    retry_no_outcome_once: bool = True
    salvage_plain_text_enabled: bool = True

    # Next-pass optional wake visibility (per-channel opt-in, safe-off defaults).
    reaction_visibility_enabled: bool = False
    reaction_visibility_channel_ids: tuple[str, ...] = ()
    name_wake_enabled: bool = False
    name_wake_channel_ids: tuple[str, ...] = ()
    name_wake_names: tuple[str, ...] = ()

    # Optional per-channel policy map (when non-empty, supersedes channel_whitelist_ids).
    channel_policies: dict[str, ChannelPolicy] = field(default_factory=dict)

    # Warm Chair B (event-sleeping multi-room context, safe-off default).
    warm_chair_enabled: bool = False
    warm_chair_max_messages_per_room: int = 8
    warm_chair_max_total_chars: int = 4000

    # Attachment vision + GIF frame sampling (safe-off default per resident/channel).
    attachment_vision_enabled: bool = False
    attachment_vision_channel_ids: tuple[str, ...] = ()
    attachment_vision_chip: str = ""
    attachment_max_views_per_wake: int = 3
    attachment_max_bytes: int = 8 * 1024 * 1024
    attachment_max_dimension: int = 1024
    attachment_gif_frames: int = 3

    # YouTube direct watch (`watch_youtube`, separate whitelist, safe-off default).
    youtube_watch_enabled: bool = False
    youtube_watch_channel_ids: tuple[str, ...] = ()
    youtube_watch_max_calls_per_wake: int = 1
    youtube_watch_allow_paid_fallback: bool = False

    # Separately gated doorway memory access (safe-off defaults; public rooms denied by default).
    associative_status_enabled: bool = False
    associative_search_enabled: bool = False
    people_lookup_enabled: bool = False
    people_proposals_enabled: bool = False

    # Retention & rotation.
    log_max_bytes: int = 2 * 1024 * 1024
    log_rotations: int = 3
    dedupe_max_ids_per_channel: int = 500

    # Gateway & localhost-only control API.
    presence_status: str = "online"
    presence_text: str = "present, may stay silent"
    gateway_url: str = "wss://gateway.discord.gg/?v=10&encoding=json"
    control_host: str = "127.0.0.1"
    control_port: int = 0
    control_key_env: str = "DISCORD_CONTROL_KEY"

    # Fail-closed diagnostic (never written back to JSON).
    config_error: str = ""

    def resolve_bot_token(self) -> str:
        env_name = (self.bot_token_env or "").strip()
        if not env_name:
            return ""
        return (os.environ.get(env_name) or "").strip()

    def resolve_control_key(self) -> str:
        env_name = (self.control_key_env or "").strip()
        if not env_name:
            return ""
        return (os.environ.get(env_name) or "").strip()

    def to_public_dict(self) -> dict[str, Any]:
        """Serialize non-secret config fields cleanly (zero tokens or resolved secrets)."""
        data = asdict(self)
        data.pop("config_error", None)
        for k, v in list(data.items()):
            if isinstance(v, tuple):
                data[k] = list(v)
        if isinstance(data.get("channel_policies"), dict):
            data["channel_policies"] = {
                cid: {
                    pk: (list(pv) if isinstance(pv, tuple) else pv)
                    for pk, pv in (pol.items() if isinstance(pol, dict) else asdict(pol).items())
                }
                for cid, pol in data["channel_policies"].items()
            }
        return data

    def cap_exempt_user_ids(self) -> frozenset[str]:
        if self.sofia_exempt_soft_cap:
            return frozenset(self.sofia_user_ids)
        return frozenset()

    def sleep_exempt_user_ids(self) -> frozenset[str]:
        if self.sofia_exempt_deliberate_sleep:
            return frozenset(self.sofia_user_ids)
        return frozenset()

    def get_channel_policy(self, channel_id: str) -> ChannelPolicy | None:
        cid = str(channel_id or "").strip()
        if not cid or not self.channel_policies:
            return None
        return self.channel_policies.get(cid)

    def is_channel_allowed(self, channel_id: str) -> bool:
        cid = str(channel_id or "").strip()
        if not cid:
            return False
        if self.channel_policies:
            return cid in self.channel_policies
        return cid in self.channel_whitelist_ids

    def is_listen_only_for(self, channel_id: str) -> bool:
        pol = self.get_channel_policy(channel_id)
        return bool(pol.listen_only) if pol is not None else False

    def channel_kind_for(self, channel_id: str) -> str:
        cid = str(channel_id or "").strip()
        pol = self.get_channel_policy(cid)
        if pol is not None and pol.kind:
            return pol.kind
        return self.room_kinds.get(cid, "")

    def effective_channel_soft_cap(self, channel_id: str, *, is_dm: bool = False) -> int:
        if is_dm:
            return int(self.dm_soft_cap_per_hour)
        pol = self.get_channel_policy(channel_id)
        if pol is not None and pol.channel_soft_cap_per_hour is not None:
            return int(pol.channel_soft_cap_per_hour)
        return int(self.channel_soft_cap_per_hour)

    def is_proactive_enabled_for(self, channel_id: str) -> bool:
        cid = str(channel_id or "").strip()
        if not cid:
            return False
        pol = self.get_channel_policy(cid)
        if pol is not None and pol.proactive_enabled is not None:
            return bool(pol.proactive_enabled)
        return bool(self.proactive_enabled and cid in self.proactive_channel_ids)

    def is_proactive_seed_required_for(self, channel_id: str) -> bool:
        cid = str(channel_id or "").strip()
        pol = self.get_channel_policy(cid)
        if pol is not None and pol.proactive_seed_required is not None:
            return bool(pol.proactive_seed_required)
        return bool(self.proactive_seed_required)

    def is_porch_summary_enabled_for(self, channel_id: str) -> bool:
        cid = str(channel_id or "").strip()
        pol = self.get_channel_policy(cid)
        if pol is not None and pol.summary_enabled is not None:
            return bool(pol.summary_enabled)
        return bool(self.porch_summary_enabled and cid and cid in self.porch_summary_channel_ids)

    def is_porch_read_enabled_for(self, channel_id: str) -> bool:
        cid = str(channel_id or "").strip()
        pol = self.get_channel_policy(cid)
        if pol is not None and pol.read_access_enabled is not None:
            return bool(pol.read_access_enabled)
        return bool(self.porch_read_access_enabled and cid and cid in self.porch_read_access_channel_ids)

    def is_reaction_visibility_enabled_for(self, channel_id: str) -> bool:
        cid = str(channel_id or "").strip()
        pol = self.get_channel_policy(cid)
        if pol is not None and pol.reaction_visibility_enabled is not None:
            return bool(pol.reaction_visibility_enabled)
        return bool(self.reaction_visibility_enabled and cid and cid in self.reaction_visibility_channel_ids)

    def is_name_wake_enabled_for(self, channel_id: str) -> bool:
        cid = str(channel_id or "").strip()
        pol = self.get_channel_policy(cid)
        if pol is not None and pol.name_wake_enabled is not None:
            return bool(pol.name_wake_enabled)
        return bool(self.name_wake_enabled and cid and cid in self.name_wake_channel_ids)

    def is_warm_chair_enabled_for(self, channel_id: str) -> bool:
        cid = str(channel_id or "").strip()
        pol = self.get_channel_policy(cid)
        if pol is not None and pol.warm_chair_enabled is not None:
            return bool(pol.warm_chair_enabled)
        return bool(self.warm_chair_enabled)

    def is_attachment_vision_enabled_for(self, channel_id: str) -> bool:
        cid = str(channel_id or "").strip()
        if not cid:
            return False
        pol = self.get_channel_policy(cid)
        if pol is not None and pol.attachment_vision_enabled is not None:
            return bool(pol.attachment_vision_enabled)
        if self.attachment_vision_channel_ids:
            return bool(self.attachment_vision_enabled and cid in self.attachment_vision_channel_ids)
        return bool(self.attachment_vision_enabled)

    def is_youtube_watch_enabled_for(self, channel_id: str) -> bool:
        cid = str(channel_id or "").strip()
        if not cid:
            return False
        pol = self.get_channel_policy(cid)
        if pol is not None and pol.youtube_watch_enabled is not None:
            return bool(pol.youtube_watch_enabled)
        if self.youtube_watch_channel_ids:
            return bool(self.youtube_watch_enabled and cid in self.youtube_watch_channel_ids)
        return bool(self.youtube_watch_enabled)

    def is_youtube_paid_fallback_allowed_for(self, channel_id: str) -> bool:
        cid = str(channel_id or "").strip()
        pol = self.get_channel_policy(cid) if cid else None
        if pol is not None and pol.youtube_watch_allow_paid_fallback is not None:
            return bool(pol.youtube_watch_allow_paid_fallback)
        return bool(self.youtube_watch_allow_paid_fallback)

    def is_doorway_memory_tool_enabled_for(self, channel_id: str, tool_kind: str) -> bool:
        """Per-resident, per-channel allowlist for doorway memory tools; denies public rooms by default."""
        cid = str(channel_id or "").strip()
        if not cid or not self.is_channel_allowed(cid):
            return False
        kind = self.channel_kind_for(cid).strip().lower()
        # Public / general / commons rooms NEVER inherit global memory exposure.
        is_public = kind in ("public", "general", "commons", "performance")
        pol = self.get_channel_policy(cid)
        attr_map = {
            "associative_status": "associative_status_enabled",
            "associative_search": "associative_search_enabled",
            "people_lookup": "people_lookup_enabled",
            "people_proposals": "people_proposals_enabled",
        }
        attr = attr_map.get(str(tool_kind or "").strip().lower())
        if not attr:
            return False
        if is_public:
            return False
        if pol is not None:
            pol_val = getattr(pol, attr, None)
            if pol_val is not None:
                return bool(pol_val)
        # Only private family/DM rooms may inherit a resident-level flag; non-family rooms require explicit ChannelPolicy opt-in.
        if kind not in ("family", "dm"):
            return False
        return bool(getattr(self, attr, False))

    def effective_name_wake_names(self) -> tuple[str, ...]:
        if self.name_wake_names:
            return self.name_wake_names
        dn = (self.display_name or "").strip()
        return (dn,) if dn else ()


def load_discord_config(cfg_path: str | Path | None = None) -> DiscordDoorwayConfig:
    """Load and validate `config/discord.json`, strictly failing closed on any error."""
    path = resolve_discord_config_path(cfg_path)
    if not path.is_file():
        return DiscordDoorwayConfig(enabled=False, config_error=f"missing config file: {path.name}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return DiscordDoorwayConfig(enabled=False, config_error=f"invalid config JSON: {exc}")
    if not isinstance(raw, dict):
        return DiscordDoorwayConfig(enabled=False, config_error="config root must be a JSON object")

    raw_enabled = raw.get("enabled", False)
    if not isinstance(raw_enabled, bool):
        return DiscordDoorwayConfig(
            enabled=False,
            config_error="config 'enabled' must be a strict JSON boolean",
        )

    amb_min = _clamp_int(raw.get("ambient_min_messages", 2), 2, 1, 50)
    amb_max = _clamp_int(raw.get("ambient_max_messages", 5), 5, amb_min, 100)
    raw_sc_min = raw.get("soft_cap_sleep_min_hours", 0.25)
    raw_sc_max = raw.get("soft_cap_sleep_max_hours", 0.5)
    sc_min = _clamp_float(raw_sc_min, 0.25, 0.01, HARD_MAX_SOFT_CAP_SLEEP_HOURS)
    sc_max = _clamp_float(raw_sc_max, 0.5, sc_min, HARD_MAX_SOFT_CAP_SLEEP_HOURS)
    sc_clamped = False
    try:
        sc_clamped = (
            float(raw_sc_min) > HARD_MAX_SOFT_CAP_SLEEP_HOURS
            or float(raw_sc_max) > HARD_MAX_SOFT_CAP_SLEEP_HOURS
        )
    except (TypeError, ValueError):
        sc_clamped = False
    ds_min = _clamp_float(raw.get("deliberate_sleep_min_hours", 0.25), 0.25, 0.05, 24.0)
    ds_max = _clamp_float(raw.get("deliberate_sleep_max_hours", 12.0), 12.0, ds_min, 72.0)
    pr_min = _clamp_float(raw.get("proactive_min_interval_seconds", 21600.0), 21600.0, 300.0, 604800.0)
    pr_max = _clamp_float(raw.get("proactive_max_interval_seconds", 86400.0), 86400.0, pr_min, 1209600.0)
    exp_def = _clamp_float(raw.get("expecting_reply_default_ttl_seconds", 86400.0), 86400.0, 60.0, 604800.0)
    exp_max = _clamp_float(raw.get("expecting_reply_max_ttl_seconds", 604800.0), 604800.0, exp_def, 2592000.0)

    return DiscordDoorwayConfig(
        enabled=raw_enabled,
        chip=str(raw.get("chip") or "cheap").strip() or "cheap",
        allow_premium_chip=bool(raw.get("allow_premium_chip", False)),
        bot_token_env=str(raw.get("bot_token_env") or "DISCORD_BOT_TOKEN").strip(),
        application_id=str(raw.get("application_id") or "").strip(),
        bot_user_id=str(raw.get("bot_user_id") or "").strip(),
        display_name=str(raw.get("display_name") or "").strip(),
        guild_whitelist_ids=_as_str_tuple(raw.get("guild_whitelist_ids")),
        channel_whitelist_ids=_as_str_tuple(raw.get("channel_whitelist_ids")),
        dm_enabled=bool(raw.get("dm_enabled", False)),
        dm_whitelist_user_ids=_as_str_tuple(raw.get("dm_whitelist_user_ids")),
        dm_channels=_as_str_dict(raw.get("dm_channels")),
        author_allowlist_ids=_as_str_tuple(raw.get("author_allowlist_ids")),
        author_blocklist_ids=_as_str_tuple(raw.get("author_blocklist_ids")),
        resident_bot_user_ids=_as_str_tuple(raw.get("resident_bot_user_ids")),
        sofia_user_ids=_as_str_tuple(raw.get("sofia_user_ids")),
        sofia_exempt_soft_cap=bool(raw.get("sofia_exempt_soft_cap", True)),
        sofia_exempt_deliberate_sleep=bool(raw.get("sofia_exempt_deliberate_sleep", False)),
        room_kinds=_as_str_dict(raw.get("room_kinds")),
        context_max_messages=_clamp_int(raw.get("context_max_messages", 50), 50, 1, 200),
        direct_context_messages=_clamp_int(raw.get("direct_context_messages", 15), 15, 1, 200),
        dm_context_messages=_clamp_int(raw.get("dm_context_messages", 25), 25, 1, 200),
        context_max_chars=_clamp_int(raw.get("context_max_chars", 8000), 8000, 500, 32000),
        ambient_min_messages=amb_min,
        ambient_max_messages=amb_max,
        ambient_settle_wait_seconds=_clamp_float(raw.get("ambient_settle_wait_seconds", 15.0), 15.0, 0.0, 120.0),
        ambient_time_sweep_seconds=_clamp_float(raw.get("ambient_time_sweep_seconds", 3600.0), 3600.0, 0.0, 86400.0),
        ambient_heat_enabled=bool(raw.get("ambient_heat_enabled", True)),
        ambient_heat_floor_seconds=_clamp_float(raw.get("ambient_heat_floor_seconds", 180.0), 180.0, 30.0, 3600.0),
        ambient_heat_window_seconds=_clamp_float(raw.get("ambient_heat_window_seconds", 1800.0), 1800.0, 60.0, 86400.0),
        ambient_heat_bot_weight=_clamp_float(raw.get("ambient_heat_bot_weight", 0.35), 0.35, 0.05, 1.0),
        ambient_heat_room_kind_weights=_as_float_dict(raw.get("ambient_heat_room_kind_weights")),
        ambient_max_checks_per_10min=_clamp_int(raw.get("ambient_max_checks_per_10min", 8), 8, 1, 60),
        ambient_min_decision_interval_seconds=_clamp_float(
            raw.get("ambient_min_decision_interval_seconds", 45.0), 45.0, 0.0, 3600.0
        ),
        post_speak_cooldown_seconds=_clamp_float(raw.get("post_speak_cooldown_seconds", 15.0), 15.0, 0.0, 3600.0),
        per_person_direct_cooldown_seconds=_clamp_float(
            raw.get("per_person_direct_cooldown_seconds", 15.0), 15.0, 0.0, 3600.0
        ),
        bell_ringing_cooldown_seconds=_clamp_float(
            raw.get("bell_ringing_cooldown_seconds", 300.0), 300.0, 0.0, 86400.0
        ),
        max_speaks_per_wake=_clamp_int(raw.get("max_speaks_per_wake", 2), 2, 1, 5),
        max_reactions_per_wake=_clamp_int(raw.get("max_reactions_per_wake", 3), 3, 1, 10),
        allow_mentions_outbound=bool(raw.get("allow_mentions_outbound", False)),
        allow_edit_own=bool(raw.get("allow_edit_own", False)),
        channel_soft_cap_per_hour=_clamp_int(raw.get("channel_soft_cap_per_hour", 20), 20, 1, 500),
        dm_soft_cap_per_hour=_clamp_int(raw.get("dm_soft_cap_per_hour", 40), 40, 1, 500),
        hard_cap_per_day=_clamp_int(raw.get("hard_cap_per_day", 300), 300, 1, 5000),
        goodbye_window_seconds=_clamp_float(raw.get("goodbye_window_seconds", 300.0), 300.0, 0.0, 3600.0),
        soft_cap_sleep_min_hours=sc_min,
        soft_cap_sleep_max_hours=sc_max,
        soft_cap_sleep_clamped=sc_clamped,
        deliberate_sleep_min_hours=ds_min,
        deliberate_sleep_max_hours=ds_max,
        expecting_reply_default_ttl_seconds=exp_def,
        expecting_reply_max_ttl_seconds=exp_max,
        proactive_enabled=bool(raw.get("proactive_enabled", False)),
        proactive_channel_ids=_as_str_tuple(raw.get("proactive_channel_ids")),
        proactive_seed_required=bool(raw.get("proactive_seed_required", False)),
        knock_seed_default_ttl_seconds=_clamp_float(
            raw.get("knock_seed_default_ttl_seconds", 604800.0), 604800.0, 300.0, 2592000.0
        ),
        knock_seed_max_per_channel=_clamp_int(raw.get("knock_seed_max_per_channel", 10), 10, 1, 100),
        knock_seed_max_chars=_clamp_int(raw.get("knock_seed_max_chars", 500), 500, 40, 2000),
        proactive_min_interval_seconds=pr_min,
        proactive_max_interval_seconds=pr_max,
        proactive_silence_backoff_multiplier=_clamp_float(
            raw.get("proactive_silence_backoff_multiplier", 1.5), 1.5, 1.0, 5.0
        ),
        room_context_stale_seconds=_clamp_float(raw.get("room_context_stale_seconds", 86400.0), 86400.0, 60.0, 2592000.0),
        hallway_indexing_enabled=bool(raw.get("hallway_indexing_enabled", False)),
        hallway_indexed_channel_ids=_as_str_tuple(raw.get("hallway_indexed_channel_ids")),
        porch_summary_enabled=bool(raw.get("porch_summary_enabled", False)),
        porch_summary_channel_ids=_as_str_tuple(raw.get("porch_summary_channel_ids")),
        porch_read_access_enabled=bool(raw.get("porch_read_access_enabled", False)),
        porch_read_access_channel_ids=_as_str_tuple(raw.get("porch_read_access_channel_ids")),
        porch_read_shelf_files=(
            _as_str_tuple(raw.get("porch_read_shelf_files"))
            if "porch_read_shelf_files" in raw
            else DiscordDoorwayConfig.porch_read_shelf_files
        ),
        porch_read_library_blocks=(
            _as_str_tuple(raw.get("porch_read_library_blocks"))
            if "porch_read_library_blocks" in raw
            else DiscordDoorwayConfig.porch_read_library_blocks
        ),
        porch_read_max_calls_per_wake=_clamp_int(
            raw.get("porch_read_max_calls_per_wake", 3), 3, 1, 10
        ),
        porch_read_max_chars_per_result=_clamp_int(
            raw.get("porch_read_max_chars_per_result", 4000), 4000, 200, 12000
        ),
        decision_max_tokens=_clamp_int(raw.get("decision_max_tokens", 4096), 4096, 512, 16384),
        retry_no_outcome_once=bool(raw.get("retry_no_outcome_once", True)),
        salvage_plain_text_enabled=bool(raw.get("salvage_plain_text_enabled", True)),
        reaction_visibility_enabled=bool(raw.get("reaction_visibility_enabled", False)),
        reaction_visibility_channel_ids=_as_str_tuple(raw.get("reaction_visibility_channel_ids")),
        name_wake_enabled=bool(raw.get("name_wake_enabled", False)),
        name_wake_channel_ids=_as_str_tuple(raw.get("name_wake_channel_ids")),
        name_wake_names=_as_str_tuple(raw.get("name_wake_names")),
        channel_policies=_parse_channel_policies(raw.get("channel_policies")),
        warm_chair_enabled=bool(raw.get("warm_chair_enabled", False)),
        warm_chair_max_messages_per_room=_clamp_int(raw.get("warm_chair_max_messages_per_room", 8), 8, 1, 25),
        warm_chair_max_total_chars=_clamp_int(raw.get("warm_chair_max_total_chars", 4000), 4000, 500, 16000),
        attachment_vision_enabled=bool(raw.get("attachment_vision_enabled", False)),
        attachment_vision_channel_ids=_as_str_tuple(raw.get("attachment_vision_channel_ids")),
        attachment_vision_chip=str(raw.get("attachment_vision_chip") or "").strip(),
        attachment_max_views_per_wake=_clamp_int(raw.get("attachment_max_views_per_wake", 3), 3, 1, 5),
        attachment_max_bytes=_clamp_int(
            raw.get("attachment_max_bytes", 8 * 1024 * 1024), 8 * 1024 * 1024, 65536, 25 * 1024 * 1024
        ),
        attachment_max_dimension=_clamp_int(raw.get("attachment_max_dimension", 1024), 1024, 256, 2048),
        attachment_gif_frames=_clamp_int(raw.get("attachment_gif_frames", 3), 3, 2, 6),
        youtube_watch_enabled=bool(raw.get("youtube_watch_enabled", False)),
        youtube_watch_channel_ids=_as_str_tuple(raw.get("youtube_watch_channel_ids")),
        youtube_watch_max_calls_per_wake=_clamp_int(raw.get("youtube_watch_max_calls_per_wake", 1), 1, 1, 3),
        youtube_watch_allow_paid_fallback=bool(raw.get("youtube_watch_allow_paid_fallback", False)),
        associative_status_enabled=bool(raw.get("associative_status_enabled", False)),
        associative_search_enabled=bool(raw.get("associative_search_enabled", False)),
        people_lookup_enabled=bool(raw.get("people_lookup_enabled", False)),
        people_proposals_enabled=bool(raw.get("people_proposals_enabled", False)),
        log_max_bytes=_clamp_int(raw.get("log_max_bytes", 2 * 1024 * 1024), 2 * 1024 * 1024, 65536, 50 * 1024 * 1024),
        log_rotations=_clamp_int(raw.get("log_rotations", 3), 3, 1, 20),
        dedupe_max_ids_per_channel=_clamp_int(raw.get("dedupe_max_ids_per_channel", 500), 500, 50, 10000),
        presence_status=str(raw.get("presence_status") or "online").strip() or "online",
        presence_text=str(raw.get("presence_text") or "").strip()[:128],
        gateway_url=str(raw.get("gateway_url") or "wss://gateway.discord.gg/?v=10&encoding=json").strip(),
        control_host=str(raw.get("control_host") or "127.0.0.1").strip() or "127.0.0.1",
        control_port=_clamp_int(raw.get("control_port", 0), 0, 0, 65535),
        control_key_env=str(raw.get("control_key_env") or "DISCORD_CONTROL_KEY").strip(),
    )


def validate_discord_config(
    cfg: DiscordDoorwayConfig,
    *,
    require_token: bool = False,
) -> list[str]:
    """Return a list of config problems (never containing plaintext tokens)."""
    problems: list[str] = []
    if cfg.config_error:
        problems.append(cfg.config_error)
    if cfg.control_host not in ("127.0.0.1", "localhost", "::1"):
        problems.append("control_host must be localhost (127.0.0.1, localhost, or ::1)")
    if cfg.control_port > 0 and not cfg.resolve_control_key():
        problems.append(
            f"control_port={cfg.control_port} requires non-empty env var {cfg.control_key_env!r}"
        )
    if cfg.enabled or require_token:
        if not cfg.bot_token_env:
            problems.append("bot_token_env must be configured")
        elif not cfg.resolve_bot_token():
            problems.append(f"bot token env var {cfg.bot_token_env!r} is missing or empty")
        if not cfg.bot_user_id:
            problems.append("bot_user_id must be set when enabled")
        if not cfg.guild_whitelist_ids and not (cfg.dm_enabled and cfg.dm_whitelist_user_ids):
            problems.append("whitelist is empty (default deny): configure guild_whitelist_ids/channel_whitelist_ids")
        if cfg.guild_whitelist_ids and not cfg.channel_whitelist_ids and not cfg.channel_policies:
            problems.append("channel_whitelist_ids (or channel_policies) must be non-empty when guild_whitelist_ids is set")
        for cid, pol in cfg.channel_policies.items():
            if pol.author_mode not in ("allowlist", "role"):
                problems.append(f"channel_policies[{cid}].author_mode must be 'allowlist' or 'role'")
    if cfg.chip == "premium" and not cfg.allow_premium_chip:
        problems.append("chip='premium' requires allow_premium_chip=true")
    return problems


def save_discord_config_updates(
    updates: dict[str, Any],
    *,
    cfg_path: str | Path | None = None,
) -> Path:
    """Atomically apply host/admin updates to `config/discord.json` (never writes secrets)."""
    path = resolve_discord_config_path(cfg_path)
    if path.is_file():
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            raise ValueError("existing discord.json is not a JSON object")
    else:
        raw = DiscordDoorwayConfig().to_public_dict()
    forbidden = {"bot_token", "token", "discord_bot_token", "control_key", "secret"}
    for key in updates:
        if str(key).strip().lower() in forbidden:
            raise ValueError(f"refusing to write secret field {key!r} into discord.json")
    raw.update(updates)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(raw, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise
    return path
