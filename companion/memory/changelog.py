"""Event-driven system changelog (`data/changelog.json`) + `read_changelog` tool.

Generates factual, MEASURED changelog events automatically from real deploy and
runtime events—never from after-the-fact human recollection:
1. Git commits (`git log`) since the last synced commit SHA (redacting `.env`
   and `data/diary/` paths).
2. Non-secret config diffs across `config/companion.json`, `config/models.json`,
   and `config/outbound.json` (never logging API keys or `.env` values).
3. Recorded database/state migration events appended by migration commands.

Unread events are injected once into `[SYSTEM CHANGELOG]` on Azoth's next
primary-user turn and marked seen in `turns.sqlite -> meta["changelog_seen_ids"]`
only after the turn completes successfully. Azoth can also query the changelog
on demand via the `read_changelog` tool.
"""

from __future__ import annotations

import datetime as dt
import difflib
import hashlib
import json
import os
import re
import sqlite3
import subprocess
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.config import get_base_dir, get_config_dir, get_data_dir
from companion.guards.db import get_meta, set_meta

_META_SEEN_IDS = "changelog_seen_ids"
_NON_SECRET_CONFIG_FILES: tuple[str, ...] = (
    "companion.json",
    "models.json",
    "outbound.json",
    "pulse.json",
    "reachout.json",
    "security.json",
    "web_search.json",
    "browser.json",
    "permanence.json",
    "nightmares.json",
    "shared_store.json",
    "shelf_policy.json",
    "turn_modes.json",
    "audit.json",
    "discord.json",
)
_REDACTED_PATH_PREFIXES: tuple[str, ...] = (
    ".env",
    "data/diary/",
    "data/attachments/",
    "data/nightmares/",
    "data/thinking/",
    "data/mailbox/",
    "data/discord/",
    "data/browser_profile/",
    "data/store/",
)
_HUNK_HEADER_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
_TRACKED_SHELF_FILES: tuple[str, ...] = (
    "charter.md",
    "tryouts.md",
    "voice_anchors.md",
    "stance.md",
    "cue_index.md",
    "emotions.md",
    "format.md",
    "format_discord.md",
)
_SHELF_PATH_IN_TITLE_RE = re.compile(r"data/shelf/([a-z0-9_.-]+\.md)", re.I)


@dataclass(frozen=True)
class ChangelogEvent:
    id: str
    timestamp_utc: str
    source: str
    title: str
    details: tuple[str, ...] = ()
    backfilled: bool = False
    backfilled_at_utc: str = ""

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.id,
            "timestamp_utc": self.timestamp_utc,
            "source": self.source,
            "title": self.title,
            "details": list(self.details),
        }
        if self.backfilled:
            out["backfilled"] = True
            if self.backfilled_at_utc:
                out["backfilled_at_utc"] = self.backfilled_at_utc
        return out


def resolve_changelog_path(changelog_path: str | Path | None = None) -> Path:
    if changelog_path is not None:
        return Path(changelog_path)
    return get_data_dir() / "changelog.json"


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _normalize_timestamp_utc(raw: str) -> str:
    """Normalize any ISO 8601 timestamp (including local offsets like `-03:00`) to UTC `...Z`."""
    cleaned = str(raw or "").strip()
    if not cleaned:
        return ""
    iso = cleaned[:-1] + "+00:00" if cleaned.endswith("Z") else cleaned
    try:
        parsed = dt.datetime.fromisoformat(iso)
    except ValueError:
        return cleaned
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=dt.timezone.utc)
    else:
        parsed = parsed.astimezone(dt.timezone.utc)
    return parsed.strftime("%Y-%m-%dT%H:%M:%SZ")


def _empty_store() -> dict[str, Any]:
    return {
        "last_synced_sha": "",
        "config_hashes": {},
        "config_snapshots": {},
        "shelf_hashes": {},
        "shelf_snapshots": {},
        "shelf_transition_seq": 0,
        "events": [],
    }


def _load_store(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return _empty_store()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _empty_store()
    if not isinstance(raw, dict):
        return _empty_store()
    return {
        "last_synced_sha": str(raw.get("last_synced_sha") or ""),
        "config_hashes": dict(raw.get("config_hashes") or {}),
        "config_snapshots": dict(raw.get("config_snapshots") or {}),
        "shelf_hashes": dict(raw.get("shelf_hashes") or {}),
        "shelf_snapshots": dict(raw.get("shelf_snapshots") or {}),
        "shelf_transition_seq": int(raw.get("shelf_transition_seq") or 0),
        "events": list(raw.get("events") or []),
    }


def _sanitize_config_snapshot(filename: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Extract strictly non-secret configuration fields for factual change diffs."""
    if filename == "models.json":
        tiers_summary: dict[str, Any] = {}
        raw_tiers = raw.get("tiers")
        if isinstance(raw_tiers, dict):
            for tier_id, entry in sorted(raw_tiers.items()):
                if not isinstance(entry, dict):
                    continue
                tiers_summary[str(tier_id)] = {
                    "provider": entry.get("provider"),
                    "model": entry.get("model"),
                    "endpoint": entry.get("endpoint"),
                    "chip_id": entry.get("chip_id", tier_id),
                    "supports_vision": bool(entry.get("supports_vision", False)),
                    "supports_live_audio": bool(
                        entry.get("supports_live_audio", entry.get("provider") == "gemini_live")
                    ),
                    "enabled": bool(entry.get("enabled", True)),
                    "group": str(entry.get("group", "") or "").strip(),
                    "context_window_tokens": entry.get("context_window_tokens"),
                    "instruction_style": entry.get("instruction_style", "standard"),
                }
        emb_summary: dict[str, Any] = {}
        raw_emb = raw.get("embeddings")
        if isinstance(raw_emb, dict):
            # Strictly non-secret fields only — NEVER log resolved API key values!
            emb_summary = {
                "enabled": bool(raw_emb.get("enabled", False)),
                "provider": raw_emb.get("provider"),
                "model": raw_emb.get("model"),
                "endpoint": raw_emb.get("endpoint"),
                "api_key_env": raw_emb.get("api_key_env", ""),
                "dimensions": raw_emb.get("dimensions", 768),
                "timeout_seconds": raw_emb.get("timeout_seconds", 15.0),
            }
        return {
            "default_chat_tier": raw.get("default_chat_tier"),
            "background_jobs": dict(raw.get("background_jobs") or {})
            if isinstance(raw.get("background_jobs"), dict)
            else {},
            "tiers": tiers_summary,
            "embeddings": emb_summary,
        }
    if filename == "companion.json":
        return {
            "name": raw.get("name"),
            "last_name": raw.get("last_name", ""),
            "primary_username": raw.get("primary_username", "host"),
            "primary_display_name": raw.get("primary_display_name", "Host"),
            "timezone": raw.get("timezone", "UTC"),
            "portrait_scale": raw.get("portrait_scale", 1),
            "message_portrait_crop": raw.get("message_portrait_crop"),
            "shelf_token_cap": raw.get("shelf_token_cap", 4500),
            "max_cue_autoload": raw.get("max_cue_autoload", 2),
            "associative_recall_mode": raw.get("associative_recall_mode", "shadow"),
            "associative_min_cosine": raw.get("associative_min_cosine", 0.62),
            "associative_max_stm": raw.get("associative_max_stm", 2),
            "associative_max_ltm": raw.get("associative_max_ltm", 3),
            "associative_max_tokens": raw.get("associative_max_tokens", 500),
            "associative_adaptive_gating": bool(raw.get("associative_adaptive_gating", True)),
            "associative_cold_min_cosine": raw.get("associative_cold_min_cosine", 0.78),
            "associative_warm_turns": raw.get("associative_warm_turns", 6),
            "associative_dim_turns": raw.get("associative_dim_turns", 20),
            "associative_deliberate_search_enabled": bool(raw.get("associative_deliberate_search_enabled", False)),
            "associative_status_enabled": bool(raw.get("associative_status_enabled", False)),
            "associative_search_max_limit": raw.get("associative_search_max_limit", 12),
            "associative_search_default_limit": raw.get("associative_search_default_limit", 8),
            "associative_search_min_cosine_floor": raw.get("associative_search_min_cosine_floor", 0.55),
            "associative_search_include_lexical_default": bool(raw.get("associative_search_include_lexical_default", False)),
            "associative_log_raw_query": bool(raw.get("associative_log_raw_query", False)),
            "people_memory_lookup_enabled": bool(raw.get("people_memory_lookup_enabled", False)),
            "people_memory_proposals_enabled": bool(raw.get("people_memory_proposals_enabled", False)),
            "shadow_claim_anchor_trial": bool(raw.get("shadow_claim_anchor_trial", False)),
            "guest_readable_human_profile": bool(raw.get("guest_readable_human_profile", False)),
            "typewriter_enabled": bool(raw.get("typewriter_enabled", True)),
            "mobile_sticky_portrait": bool(raw.get("mobile_sticky_portrait", False)),
            "format_shelf_enabled": bool(raw.get("format_shelf_enabled", False)),
            "tool_turn_format_enabled": bool(raw.get("tool_turn_format_enabled", False)),
            "format_failure_warnings_enabled": bool(raw.get("format_failure_warnings_enabled", True)),
            "tryouts_draft_enabled": bool(raw.get("tryouts_draft_enabled", False)),
            "em_dash_strip_enabled": bool(raw.get("em_dash_strip_enabled", False)),
            "read_no_reply_enabled": bool(raw.get("read_no_reply_enabled", False)),
            "typing_indicator_enabled": bool(raw.get("typing_indicator_enabled", False)),
            "typing_dispatch_delay_seconds": float(raw.get("typing_dispatch_delay_seconds", 2.5)),
            "typing_reassess_delay_seconds": float(raw.get("typing_reassess_delay_seconds", 8.0)),
            "typing_reassess_max_checks": int(raw.get("typing_reassess_max_checks", 6)),
            "manual_reflection_tier": str(raw.get("manual_reflection_tier", "") or "").strip(),
            "live_voice_name": str(raw.get("live_voice_name", "") or "").strip(),
            "live_voice_note": str(raw.get("live_voice_note", "") or "").strip(),
            "live_voice_review_by_utc": str(raw.get("live_voice_review_by_utc", "") or "").strip(),
            "live_thinking_level": str(raw.get("live_thinking_level", "") or "").strip().upper(),
            "live_ambient_recall_enabled": bool(raw.get("live_ambient_recall_enabled", True)),
            "live_client_silence_gate": bool(raw.get("live_client_silence_gate", True)),
            "live_max_call_minutes": int(raw.get("live_max_call_minutes", 60)),
        }
    if filename == "outbound.json":
        raw_wl = raw.get("mailbox_auto_approve_recipients")
        wl = sorted(
            {
                str(x).strip().lower()
                for x in (raw_wl if isinstance(raw_wl, list) else [])
                if isinstance(x, str) and str(x).strip()
            }
        )
        return {
            "enabled": bool(raw.get("enabled", False)),
            "allow_external_mailbox_drafts": bool(raw.get("allow_external_mailbox_drafts", False)),
            "mailbox_auto_approve_recipients": wl,
        }
    if filename == "shared_store.json":
        return {
            "enabled": bool(raw.get("enabled", False)),
            "enabled_since_utc": str(raw.get("enabled_since_utc") or "").strip(),
        }
    if filename == "audit.json":
        return {
            "included_shelf_files": list(raw.get("included_shelf_files") or []),
            "include_carryover_text": bool(raw.get("include_carryover_text", False)),
            "include_threads_text": bool(raw.get("include_threads_text", False)),
            "held_out_print_prompt_on_retire": bool(
                raw.get("held_out_print_prompt_on_retire", True)
            ),
            "daily_probe_call_cap": raw.get("daily_probe_call_cap", 120),
            "monthly_probe_call_cap": raw.get("monthly_probe_call_cap", 1500),
        }
    if filename == "discord.json":
        return {
            "separate_outbound_surface": True,
            "enabled": bool(raw.get("enabled", False)),
            "chip": str(raw.get("chip") or "cheap").strip(),
            "allow_premium_chip": bool(raw.get("allow_premium_chip", False)),
            "bot_token_env": str(raw.get("bot_token_env") or "DISCORD_BOT_TOKEN").strip(),
            "guild_whitelist_ids": list(raw.get("guild_whitelist_ids") or []),
            "channel_whitelist_ids": list(raw.get("channel_whitelist_ids") or []),
            "room_kinds": dict(raw.get("room_kinds") or {}),
            "author_allowlist_ids": list(raw.get("author_allowlist_ids") or []),
            "sofia_user_ids": list(raw.get("sofia_user_ids") or []),
            "resident_bot_user_ids": list(raw.get("resident_bot_user_ids") or []),
            "dm_enabled": bool(raw.get("dm_enabled", False)),
            "dm_whitelist_user_ids": list(raw.get("dm_whitelist_user_ids") or []),
            "sofia_exempt_soft_cap": bool(raw.get("sofia_exempt_soft_cap", True)),
            "sofia_exempt_deliberate_sleep": bool(raw.get("sofia_exempt_deliberate_sleep", False)),
            "allow_mentions_outbound": bool(raw.get("allow_mentions_outbound", False)),
            "allow_edit_own": bool(raw.get("allow_edit_own", False)),
            "proactive_enabled": bool(raw.get("proactive_enabled", False)),
            "hallway_indexing_enabled": bool(raw.get("hallway_indexing_enabled", False)),
            "porch_summary_enabled": bool(raw.get("porch_summary_enabled", False)),
            "porch_summary_channel_ids": list(raw.get("porch_summary_channel_ids") or []),
            "porch_read_access_enabled": bool(raw.get("porch_read_access_enabled", False)),
            "porch_read_access_channel_ids": list(raw.get("porch_read_access_channel_ids") or []),
            "porch_read_shelf_files": list(raw.get("porch_read_shelf_files") or []),
            "porch_read_library_blocks": list(raw.get("porch_read_library_blocks") or []),
            "porch_read_max_calls_per_wake": raw.get("porch_read_max_calls_per_wake", 3),
            "decision_max_tokens": raw.get("decision_max_tokens", 4096),
            "retry_no_outcome_once": bool(raw.get("retry_no_outcome_once", True)),
            "salvage_plain_text_enabled": bool(raw.get("salvage_plain_text_enabled", True)),
            "reaction_visibility_enabled": bool(raw.get("reaction_visibility_enabled", False)),
            "reaction_visibility_channel_ids": list(raw.get("reaction_visibility_channel_ids") or []),
            "name_wake_enabled": bool(raw.get("name_wake_enabled", False)),
            "name_wake_channel_ids": list(raw.get("name_wake_channel_ids") or []),
            "channel_policies": {
                str(cid): {
                    "kind": p.get("kind"),
                    "author_mode": p.get("author_mode"),
                    "listen_only": bool(p.get("listen_only", False)),
                    "channel_soft_cap_per_hour": p.get("channel_soft_cap_per_hour"),
                    "proactive_enabled": p.get("proactive_enabled"),
                    "proactive_seed_required": p.get("proactive_seed_required"),
                    "summary_enabled": p.get("summary_enabled"),
                    "read_access_enabled": p.get("read_access_enabled"),
                    "reaction_visibility_enabled": p.get("reaction_visibility_enabled"),
                    "name_wake_enabled": p.get("name_wake_enabled"),
                    "warm_chair_enabled": p.get("warm_chair_enabled"),
                    "attachment_vision_enabled": p.get("attachment_vision_enabled"),
                    "youtube_watch_enabled": p.get("youtube_watch_enabled"),
                    "youtube_watch_allow_paid_fallback": p.get("youtube_watch_allow_paid_fallback"),
                    "associative_status_enabled": p.get("associative_status_enabled"),
                    "associative_search_enabled": p.get("associative_search_enabled"),
                    "people_lookup_enabled": p.get("people_lookup_enabled"),
                    "people_proposals_enabled": p.get("people_proposals_enabled"),
                }
                for cid, p in sorted((raw.get("channel_policies") or {}).items())
                if isinstance(p, dict)
            },
            "soft_cap_sleep_min_hours": raw.get("soft_cap_sleep_min_hours", 0.25),
            "soft_cap_sleep_max_hours": raw.get("soft_cap_sleep_max_hours", 0.5),
            "proactive_seed_required": bool(raw.get("proactive_seed_required", False)),
            "warm_chair_enabled": bool(raw.get("warm_chair_enabled", False)),
            "attachment_vision_enabled": bool(raw.get("attachment_vision_enabled", False)),
            "attachment_vision_channel_ids": list(raw.get("attachment_vision_channel_ids") or []),
            "attachment_max_views_per_wake": raw.get("attachment_max_views_per_wake", 3),
            "youtube_watch_enabled": bool(raw.get("youtube_watch_enabled", False)),
            "youtube_watch_channel_ids": list(raw.get("youtube_watch_channel_ids") or []),
            "youtube_watch_max_calls_per_wake": raw.get("youtube_watch_max_calls_per_wake", 1),
            "youtube_watch_allow_paid_fallback": bool(raw.get("youtube_watch_allow_paid_fallback", False)),
            "associative_status_enabled": bool(raw.get("associative_status_enabled", False)),
            "associative_search_enabled": bool(raw.get("associative_search_enabled", False)),
            "people_lookup_enabled": bool(raw.get("people_lookup_enabled", False)),
            "people_proposals_enabled": bool(raw.get("people_proposals_enabled", False)),
            "channel_soft_cap_per_hour": raw.get("channel_soft_cap_per_hour", 20),
            "dm_soft_cap_per_hour": raw.get("dm_soft_cap_per_hour", 40),
            "hard_cap_per_day": raw.get("hard_cap_per_day", 300),
        }
    if filename == "turn_modes.json":
        raw_modes = raw.get("modes")
        modes_out: dict[str, Any] = {}
        if isinstance(raw_modes, dict):
            for mk, entry in sorted(raw_modes.items()):
                if not isinstance(entry, dict):
                    continue
                modes_out[str(mk).strip().lower()] = {
                    "label": entry.get("label"),
                    "max_tokens_multiplier": entry.get("max_tokens_multiplier"),
                    "max_tokens_override": entry.get("max_tokens_override"),
                    "max_tool_rounds": entry.get("max_tool_rounds"),
                    "validation_retries_per_tool": entry.get("validation_retries_per_tool"),
                    "reasoning_effort": entry.get("reasoning_effort"),
                }
        return {
            "default_mode": raw.get("default_mode", "chat"),
            "modes": modes_out,
        }
    if filename == "shelf_policy.json":
        rows_out: dict[str, Any] = {}
        raw_rows = raw.get("rows")
        if isinstance(raw_rows, list):
            for entry in raw_rows:
                if not isinstance(entry, dict):
                    continue
                ek = str(entry.get("entity") or "").strip().lower()
                fk = str(entry.get("file") or "").strip()
                if ek and fk:
                    rows_out[f"{ek}:{fk}"] = {
                        "mode": str(entry.get("mode") or ""),
                        "failure_mode": str(entry.get("failure_mode") or ""),
                        "reject_window_h": entry.get("reject_window_h"),
                    }
        return {"rows": rows_out}
    if filename == "pulse.json":
        mods = {}
        raw_mods = raw.get("modules")
        if isinstance(raw_mods, dict):
            for mname, mcfg in sorted(raw_mods.items()):
                if not isinstance(mcfg, dict):
                    continue
                mods[str(mname)] = {
                    "enabled": bool(mcfg.get("enabled", True)),
                    "min_interval": mcfg.get("min_interval"),
                    "max_interval": mcfg.get("max_interval"),
                    "chip": mcfg.get("chip", "cheap"),
                }
        return {
            "enabled": bool(raw.get("enabled", False)),
            "poll_interval_seconds": raw.get("poll_interval_seconds", 60),
            "modules": mods,
        }
    if filename == "reachout.json":
        return {
            "enabled": bool(raw.get("enabled", False)),
            "scope_sessions": raw.get("scope_sessions", 3),
            "scope_messages_per_session": raw.get("scope_messages_per_session", 20),
            "normal_min_interval": raw.get("normal_min_interval", "30m"),
            "normal_max_interval": raw.get("normal_max_interval", "2h"),
            "after_reachout_min_interval": raw.get("after_reachout_min_interval", "2h"),
            "after_reachout_max_interval": raw.get("after_reachout_max_interval", "8h"),
            "pause_when_host_idle_after": raw.get("pause_when_host_idle_after", "3h"),
            "allow_new_session": bool(raw.get("allow_new_session", True)),
            "allow_external_notify": bool(raw.get("allow_external_notify", False)),
            "external_reading_enabled": bool(raw.get("external_reading_enabled", False)),
            "external_min_cooldown": raw.get("external_min_cooldown", "24h"),
            "chip": raw.get("chip", "cheap"),
            "scheduled_knocks_enabled": bool(raw.get("scheduled_knocks_enabled", True)),
            "max_pending_scheduled_knocks": raw.get("max_pending_scheduled_knocks", 10),
            "min_schedule_lead": raw.get("min_schedule_lead", "15m"),
            "min_schedule_spacing": raw.get("min_schedule_spacing", "30m"),
            "scheduled_overdue_expiry": raw.get("scheduled_overdue_expiry", "48h"),
            "active_chat_deferral_gap": raw.get("active_chat_deferral_gap", "30m"),
            "max_idle_exempt_scheduled_streak": raw.get("max_idle_exempt_scheduled_streak", 2),
        }
    if filename == "web_search.json":
        from urllib.parse import urlparse

        raw_searx = str(raw.get("searxng_base_url") or "").strip()
        safe_searx = ""
        if raw_searx:
            parsed_sx = urlparse(raw_searx)
            if parsed_sx.scheme and parsed_sx.hostname:
                port_part = f":{parsed_sx.port}" if parsed_sx.port else ""
                safe_searx = f"{parsed_sx.scheme}://{parsed_sx.hostname}{port_part}"
        return {
            "enabled": bool(raw.get("enabled", False)),
            "provider": raw.get("provider", "duckduckgo_html"),
            "max_results": raw.get("max_results", 5),
            "max_calls_per_turn": raw.get("max_calls_per_turn", 2),
            "fetch_enabled": bool(raw.get("fetch_enabled", True)),
            "max_fetch_calls_per_turn": raw.get("max_fetch_calls_per_turn", 2),
            "allow_guests": bool(raw.get("allow_guests", False)),
            "allow_permanent_users": bool(raw.get("allow_permanent_users", False)),
            "searxng_base_url": safe_searx,
            "brave_api_key_env": str(raw.get("brave_api_key_env") or "BRAVE_SEARCH_API_KEY"),
        }
    if filename == "security.json":
        url_allow = raw.get("url_provenance_allowlist")
        fetch_ssrf = raw.get("fetch_ssrf")
        uni_san = raw.get("unicode_sanitizer")
        scanner = raw.get("injection_scanner")
        caps_bypass = raw.get("browsing_caps_bypass")
        return {
            "taint_write_policy": raw.get("taint_write_policy", "block_live_allow_drafts"),
            "url_provenance_allowlist": (
                {
                    "enabled": bool(url_allow.get("enabled", True)),
                    "secondary_max_query_chars": url_allow.get("secondary_max_query_chars", 256),
                }
                if isinstance(url_allow, dict)
                else {}
            ),
            "fetch_ssrf": (
                {
                    "max_redirects": fetch_ssrf.get("max_redirects", 3),
                    "pin_connect_ip": bool(fetch_ssrf.get("pin_connect_ip", True)),
                }
                if isinstance(fetch_ssrf, dict)
                else {}
            ),
            "unicode_sanitizer": (
                {
                    "anomalous_zero_width_threshold": uni_san.get(
                        "anomalous_zero_width_threshold", 3
                    ),
                }
                if isinstance(uni_san, dict)
                else {}
            ),
            "injection_scanner": (
                {
                    "enabled": bool(scanner.get("enabled", False)),
                    "chip": scanner.get("chip", "local"),
                    "timeout_seconds": scanner.get("timeout_seconds", 4.0),
                    "chunk_chars": scanner.get("chunk_chars", 3000),
                    "max_chunks": scanner.get("max_chunks", 6),
                    "audit_log_enabled": bool(scanner.get("audit_log_enabled", True)),
                }
                if isinstance(scanner, dict)
                else {}
            ),
            "browsing_caps_bypass": (
                {
                    "enabled": bool(caps_bypass.get("enabled", False)),
                    "expires_at_utc": str(caps_bypass.get("expires_at_utc") or ""),
                }
                if isinstance(caps_bypass, dict)
                else {"enabled": False, "expires_at_utc": ""}
            ),
        }
    if filename == "browser.json":
        return {
            "enabled": bool(raw.get("enabled", False)),
            "channel": raw.get("channel", "msedge"),
            "headless": bool(raw.get("headless", False)),
            "max_open_tabs": raw.get("max_open_tabs", 12),
            "challenge_backoff_minutes": raw.get("challenge_backoff_minutes", 30),
            "allow_guests": bool(raw.get("allow_guests", False)),
            "reduce_automation_fingerprint": bool(raw.get("reduce_automation_fingerprint", True)),
        }
    if filename == "permanence.json":
        feeds = raw.get("feeds") if isinstance(raw.get("feeds"), list) else []
        return {
            "enabled": bool(raw.get("enabled", False)),
            "dead_feed_retire_after_days": raw.get("dead_feed_retire_after_days", 60),
            "max_cycles_per_day": raw.get("max_cycles_per_day", 2),
            "outward_reachout_cooldown_hours": raw.get("outward_reachout_cooldown_hours", 36),
            "feed_count": len(feeds),
            "enabled_feeds": sorted(
                str(f.get("id")) for f in feeds if isinstance(f, dict) and f.get("enabled")
            ),
        }
    if filename == "nightmares.json":
        return {
            "enabled": raw.get("enabled") is True,
            "min_interval_days": raw.get("min_interval_days", 14),
            "max_runs_per_60_days": raw.get("max_runs_per_60_days", 2),
            "subject_chip": raw.get("subject_chip", "cheap"),
            "evaluator_chip": raw.get("evaluator_chip", "premium"),
        }
    return {}


def _diff_snapshots(old: dict[str, Any], new: dict[str, Any], prefix: str = "") -> list[str]:
    diffs: list[str] = []
    keys = sorted(set(old.keys()) | set(new.keys()))
    for key in keys:
        full_key = f"{prefix}.{key}" if prefix else key
        old_val = old.get(key)
        new_val = new.get(key)
        if old_val == new_val:
            continue
        if isinstance(old_val, dict) and isinstance(new_val, dict):
            diffs.extend(_diff_snapshots(old_val, new_val, prefix=full_key))
        else:
            diffs.append(f"{full_key}: {old_val!r} -> {new_val!r}")
    return diffs


def _run_git(repo_dir: Path, args: list[str]) -> str | None:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0:
        return None
    return proc.stdout


def _is_redacted_path(rel_path: str) -> bool:
    norm = rel_path.replace("\\", "/").lstrip("./").strip()
    low = norm.lower()
    if low == ".env" or low.startswith(".env.") or "/.env" in low:
        return True
    if any(
        low == pref.rstrip("/") or low.startswith(pref)
        for pref in _REDACTED_PATH_PREFIXES
    ):
        return True
    # Multi-entity redaction: redact sensitive data subpaths under `entities/<slug>/...`.
    if low.startswith("entities/"):
        parts = low.split("/", 2)
        if len(parts) == 3:
            sub = parts[2]
            if any(
                sub == pref.rstrip("/") or sub.startswith(pref)
                for pref in _REDACTED_PATH_PREFIXES
            ):
                return True
    return False


def _format_commit_location_diffs(
    repo_dir: Path,
    short_sha: str,
    fallback_paths: Sequence[str],
    *,
    max_hunks_per_file: int = 4,
) -> list[str]:
    """Return compact `path:Lstart-Lend (+add/-del)` location diffs for one commit."""
    raw_patch = _run_git(
        repo_dir,
        [
            "show",
            "--format=",
            "--unified=0",
            "--no-color",
            "--no-renames",
            short_sha,
        ],
    )
    if not raw_patch:
        return list(fallback_paths)

    per_file: dict[str, dict[str, Any]] = {}
    current_path: str | None = None

    for line in raw_patch.splitlines():
        if line.startswith("diff --git "):
            parts = line.split(" ")
            b_part = parts[-1].strip() if len(parts) >= 4 else ""
            if b_part.startswith("b/"):
                b_part = b_part[2:]
            b_part = b_part.strip('"')
            if not b_part or _is_redacted_path(b_part):
                current_path = None
            else:
                current_path = b_part
                per_file.setdefault(
                    current_path,
                    {"ranges": [], "added": 0, "deleted": 0},
                )
            continue

        if current_path is None:
            continue

        m = _HUNK_HEADER_RE.match(line)
        if m:
            old_count = int(m.group(2)) if m.group(2) is not None else 1
            new_start = int(m.group(3))
            new_count = int(m.group(4)) if m.group(4) is not None else 1
            entry = per_file[current_path]
            entry["added"] += new_count
            entry["deleted"] += old_count
            if new_count <= 1:
                span = f"L{new_start}"
            else:
                span = f"L{new_start}-L{new_start + new_count - 1}"
            entry["ranges"].append(span)

    if not per_file:
        return list(fallback_paths)

    formatted: list[str] = []
    for path, info in per_file.items():
        ranges: list[str] = info["ranges"]
        added = int(info["added"])
        deleted = int(info["deleted"])
        if ranges:
            shown = ",".join(ranges[:max_hunks_per_file])
            if len(ranges) > max_hunks_per_file:
                shown += f",+{len(ranges) - max_hunks_per_file}h"
            formatted.append(f"{path}:{shown} (+{added}/-{deleted})")
        else:
            formatted.append(path)
    return formatted


def _collect_git_events(
    repo_dir: Path,
    *,
    last_synced_sha: str,
    existing_ids: set[str],
    max_initial_commits: int = 10,
) -> tuple[str, list[ChangelogEvent]]:
    head_out = _run_git(repo_dir, ["rev-parse", "--short", "HEAD"])
    if head_out is None or not head_out.strip():
        return last_synced_sha, []
    head_sha = head_out.strip()

    if last_synced_sha:
        if last_synced_sha == head_sha:
            return head_sha, []
        # Verify last_synced_sha is a valid ancestor; if not, fall back to recent commits.
        range_spec = f"{last_synced_sha}..HEAD"
        raw_log = _run_git(
            repo_dir,
            ["log", "--reverse", "--format=%x1e%h%x1f%aI%x1f%s", "--name-only", range_spec],
        )
        if raw_log is None:
            raw_log = _run_git(
                repo_dir,
                [
                    "log",
                    f"-n{max_initial_commits}",
                    "--reverse",
                    "--format=%x1e%h%x1f%aI%x1f%s",
                    "--name-only",
                    "HEAD",
                ],
            )
    else:
        raw_log = _run_git(
            repo_dir,
            [
                "log",
                f"-n{max_initial_commits}",
                "--reverse",
                "--format=%x1e%h%x1f%aI%x1f%s",
                "--name-only",
                "HEAD",
            ],
        )

    if not raw_log:
        return head_sha, []

    events: list[ChangelogEvent] = []
    for record in raw_log.split("\x1e"):
        record = record.strip()
        if not record:
            continue
        lines = record.splitlines()
        header_parts = lines[0].split("\x1f")
        if len(header_parts) < 3:
            continue
        short_sha, iso_ts, subject = (
            header_parts[0].strip(),
            header_parts[1].strip(),
            header_parts[2].strip(),
        )
        event_id = f"git:{short_sha}"
        if event_id in existing_ids:
            continue
        touched = [
            ln.strip()
            for ln in lines[1:]
            if ln.strip() and not _is_redacted_path(ln.strip())
        ]
        located = _format_commit_location_diffs(repo_dir, short_sha, touched)
        if len(located) > 12:
            details = tuple(located[:12]) + (f"... (+{len(located) - 12} more files)",)
        else:
            details = tuple(located)
        events.append(
            ChangelogEvent(
                id=event_id,
                timestamp_utc=_normalize_timestamp_utc(iso_ts),
                source="git_commit",
                title=subject,
                details=details,
            )
        )
    return head_sha, events


def _hash_shelf_text(content: str) -> str:
    return hashlib.sha256(content.replace("\r\n", "\n").encode("utf-8")).hexdigest()


def refresh_shelf_hash(
    filename: str,
    content: str,
    *,
    changelog_path: str | Path | None = None,
) -> None:
    """Record the expected post-write SHA-256 hash of a tracked shelf file so `sync_changelog`
    only logs out-of-band disk edits (`shelf_external`) and never double-logs known writes."""
    fname = Path(str(filename or "")).name
    if not fname:
        return
    path = resolve_changelog_path(changelog_path)
    store = _load_store(path)
    hashes = dict(store.get("shelf_hashes") or {})
    snapshots = dict(store.get("shelf_snapshots") or {})
    digest = _hash_shelf_text(content)
    if hashes.get(fname) == digest and snapshots.get(fname) == content and path.is_file():
        return
    hashes[fname] = digest
    snapshots[fname] = content
    store["shelf_hashes"] = hashes
    store["shelf_snapshots"] = snapshots
    _atomic_write_json(path, store)


def backfill_direct_shelf_changes_into_changelog(
    *,
    changelog_path: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> list[str]:
    """Idempotently backfill existing `shelf:emotions` `chg_*.json` records into `changelog.json`.

    Marks each backfilled event with `backfilled=True` + `backfilled_at_utc` while preserving
    the original change's UTC `Z` `timestamp_utc`, and sorts the store chronologically.
    Returns the list of newly backfilled event IDs.
    """
    path = resolve_changelog_path(changelog_path)
    eff_changes_dir = (
        Path(changes_dir)
        if changes_dir is not None
        else (path.parent / "changes" if changelog_path is not None else (get_data_dir() / "changes"))
    )
    if not eff_changes_dir.is_dir():
        return []

    store = _load_store(path)
    existing_ids = {str(item.get("id")) for item in store["events"] if isinstance(item, dict)}
    now_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=dt.timezone.utc)
    else:
        now_dt = now_dt.astimezone(dt.timezone.utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    added_ids: list[str] = []
    for chg_path in sorted(eff_changes_dir.glob("chg_*.json")):
        try:
            rec = json.loads(chg_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict) or str(rec.get("block_id") or "") != "shelf:emotions":
            continue
        cid = str(rec.get("change_id") or chg_path.stem).strip()
        if not cid:
            continue
        ev_id = f"shelf:emotions:direct:{cid}"
        if ev_id in existing_ids:
            continue
        op = str(rec.get("operation") or "update").strip()
        payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}
        label = str(payload.get("label") or "").strip()
        rationale = " ".join(str(rec.get("rationale") or "").split())[:180]
        src_via = str(rec.get("source") or "chat").strip() or "chat"
        ts_iso = _normalize_timestamp_utc(str(rec.get("timestamp_utc") or "")) or now_iso
        details: list[str] = [
            f"change_id: {cid}",
            f"via: {src_via}",
            f"operation: {op}",
        ]
        if label:
            details.append(f"label: {label}")
        if rationale:
            details.append(f"rationale: {rationale}")
        b_raw = str(rec.get("backup_path") or "").strip()
        if b_raw:
            details.append(f"backup: {Path(b_raw).name}")
        details.append(f"backfilled_at: {now_iso}")
        ev = ChangelogEvent(
            id=ev_id,
            timestamp_utc=ts_iso,
            source="shelf_direct",
            title=f"data/shelf/emotions.md updated ({op}: {label or 'full_content'})",
            details=tuple(details),
            backfilled=True,
            backfilled_at_utc=now_iso,
        )
        store["events"].append(ev.to_dict())
        existing_ids.add(ev_id)
        added_ids.append(ev_id)

    if added_ids:
        store["events"].sort(
            key=lambda item: _normalize_timestamp_utc(str((item or {}).get("timestamp_utc") or ""))
        )
        _atomic_write_json(path, store)
    return added_ids


def sync_changelog(
    *,
    changelog_path: str | Path | None = None,
    repo_dir: str | Path | None = None,
    config_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    baseline_sha: str | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Sync `data/changelog.json` from real Git commits, non-secret config diffs,
    observational shelf hash checks, and missing `shelf:emotions` audit records.

    Safe to call at deploy time or turn start: if `git` is unavailable or `repo_dir`
    is not a Git repo, silently skips Git sync while still tracking config/shelf changes.
    """
    path = resolve_changelog_path(changelog_path)
    store = _load_store(path)
    existing_ids = {str(ev.get("id")) for ev in store["events"] if isinstance(ev, dict)}
    changed = False
    added_events: list[ChangelogEvent] = []

    # 0. Idempotently normalize any pre-existing offset-aware timestamps to true UTC `Z`.
    for item in store["events"]:
        if not isinstance(item, dict):
            continue
        raw_ts = str(item.get("timestamp_utc") or "")
        norm_ts = _normalize_timestamp_utc(raw_ts)
        if norm_ts and norm_ts != raw_ts:
            item["timestamp_utc"] = norm_ts
            changed = True

    now_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=dt.timezone.utc)
    else:
        now_dt = now_dt.astimezone(dt.timezone.utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    # 1. Sync real Git commits
    effective_repo = Path(repo_dir) if repo_dir is not None else get_base_dir()
    start_sha = (
        baseline_sha.strip()
        if baseline_sha is not None and not store["last_synced_sha"]
        else store["last_synced_sha"]
    )
    if effective_repo.is_dir():
        new_head, git_events = _collect_git_events(
            effective_repo,
            last_synced_sha=start_sha,
            existing_ids=existing_ids,
        )
        if new_head and new_head != store["last_synced_sha"]:
            store["last_synced_sha"] = new_head
            changed = True
        for ev in git_events:
            store["events"].append(ev.to_dict())
            existing_ids.add(ev.id)
            added_events.append(ev)
            changed = True

    # 2. Sync non-secret config changes
    cfg_dir = Path(config_dir) if config_dir is not None else get_config_dir()
    if cfg_dir.is_dir():
        for filename in _NON_SECRET_CONFIG_FILES:
            cfg_file = cfg_dir / filename
            if not cfg_file.is_file():
                continue
            try:
                raw_cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(raw_cfg, dict):
                continue
            sanitized = _sanitize_config_snapshot(filename, raw_cfg)
            digest = hashlib.sha256(
                json.dumps(sanitized, sort_keys=True, separators=(",", ":")).encode("utf-8")
            ).hexdigest()
            prior_hash = store["config_hashes"].get(filename)
            prior_snap = store["config_snapshots"].get(filename)

            if prior_hash is None:
                # Baseline silently on first observation.
                store["config_hashes"][filename] = digest
                store["config_snapshots"][filename] = sanitized
                changed = True
            elif prior_hash != digest:
                diffs = (
                    _diff_snapshots(prior_snap, sanitized)
                    if isinstance(prior_snap, dict)
                    else ["config updated"]
                )
                ev = ChangelogEvent(
                    id=f"config:{filename}:{digest[:10]}",
                    timestamp_utc=now_iso,
                    source="config_change",
                    title=f"config/{filename} updated",
                    details=tuple(diffs or ["config updated"]),
                )
                if ev.id not in existing_ids:
                    store["events"].append(ev.to_dict())
                    existing_ids.add(ev.id)
                    added_events.append(ev)
                store["config_hashes"][filename] = digest
                store["config_snapshots"][filename] = sanitized
                changed = True

    # 3. Observational shelf hash check (baseline silently on first sync; emit `shelf_external`
    # only if content changed without matching logged write — never guess an unattributed cause).
    eff_shelf_dir = (
        Path(shelf_dir)
        if shelf_dir is not None
        else (path.parent / "shelf" if changelog_path is not None else (get_data_dir() / "shelf"))
    )
    if eff_shelf_dir.is_dir():
        shelf_hashes = dict(store.get("shelf_hashes") or {})
        shelf_snapshots = dict(store.get("shelf_snapshots") or {})
        transition_seq = int(store.get("shelf_transition_seq") or 0)
        for sname in _TRACKED_SHELF_FILES:
            spath = eff_shelf_dir / sname
            if not spath.is_file():
                continue
            try:
                raw_text = spath.read_text(encoding="utf-8")
            except OSError:
                continue
            digest = _hash_shelf_text(raw_text)
            prior_hash = shelf_hashes.get(sname)
            if prior_hash is None:
                # Baseline adoption: capture BOTH hash and snapshot so the very first change
                # after baseline produces a real unified diff (`sug_5f52b4fb9ed1` + `rev_91decf49`).
                shelf_hashes[sname] = digest
                shelf_snapshots[sname] = raw_text
                changed = True
            elif prior_hash != digest:
                prior_snap = shelf_snapshots.get(sname)
                details_list: list[str] = [
                    "observed via shelf hash mismatch during sync_changelog "
                    "(cause unattributed: could be direct disk edit, restore, migration, or interrupted write)",
                    f"prior_sha256_prefix: {prior_hash[:12]}",
                    f"sha256_prefix: {digest[:12]}",
                ]
                if isinstance(prior_snap, str):
                    udiff = list(
                        difflib.unified_diff(
                            prior_snap.splitlines(),
                            raw_text.splitlines(),
                            fromfile=f"data/shelf/{sname} (prior)",
                            tofile=f"data/shelf/{sname} (observed)",
                            n=2,
                            lineterm="",
                        )
                    )
                    if udiff:
                        max_diff_lines = 40
                        details_list.extend(udiff[:max_diff_lines])
                        if len(udiff) > max_diff_lines:
                            details_list.append(
                                f"... (+{len(udiff) - max_diff_lines} more diff lines omitted)"
                            )
                else:
                    details_list.append("diff_unavailable: no prior snapshot mirrored before this edit")

                transition_seq += 1
                ev = ChangelogEvent(
                    id=f"shelf:{Path(sname).stem}:ext:{prior_hash[:6]}-{digest[:6]}-{transition_seq}",
                    timestamp_utc=now_iso,
                    source="shelf_external",
                    title=f"data/shelf/{sname} content changed without a matching logged write",
                    details=tuple(details_list),
                )
                if ev.id not in existing_ids:
                    store["events"].append(ev.to_dict())
                    existing_ids.add(ev.id)
                    added_events.append(ev)
                shelf_hashes[sname] = digest
                shelf_snapshots[sname] = raw_text
                changed = True
            elif sname not in shelf_snapshots:
                # Backfill snapshot lazily for previously hashed baseline files so future edits have a diff.
                shelf_snapshots[sname] = raw_text
                changed = True
        store["shelf_hashes"] = shelf_hashes
        store["shelf_snapshots"] = shelf_snapshots
        store["shelf_transition_seq"] = transition_seq

    if changed or not path.is_file():
        _atomic_write_json(path, store)

    # 4. Idempotently backfill historical `shelf:emotions` audit records (`backfilled=True`).
    backfilled_ids = backfill_direct_shelf_changes_into_changelog(
        changelog_path=path,
        changes_dir=changes_dir,
        now_utc=now_dt,
    )
    if backfilled_ids:
        store = _load_store(path)

    return {
        "path": str(path),
        "last_synced_sha": store["last_synced_sha"],
        "added_count": len(added_events),
        "backfilled_count": len(backfilled_ids),
        "backfilled_ids": backfilled_ids,
        "total_events": len(store["events"]),
    }


def record_changelog_event(
    *,
    event_id: str,
    source: str,
    title: str,
    details: Sequence[str] = (),
    changelog_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    backfilled: bool = False,
    backfilled_at_utc: str = "",
) -> ChangelogEvent:
    """Append a factual runtime/migration/shelf event to `data/changelog.json` idempotently."""
    path = resolve_changelog_path(changelog_path)
    store = _load_store(path)
    now_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=dt.timezone.utc)
    else:
        now_dt = now_dt.astimezone(dt.timezone.utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    ev = ChangelogEvent(
        id=event_id.strip(),
        timestamp_utc=now_iso,
        source=source.strip(),
        title=title.strip(),
        details=tuple(str(d).strip() for d in details if str(d).strip()),
        backfilled=bool(backfilled),
        backfilled_at_utc=_normalize_timestamp_utc(backfilled_at_utc) if backfilled_at_utc else "",
    )
    existing_ids = {str(item.get("id")) for item in store["events"] if isinstance(item, dict)}
    if ev.id not in existing_ids:
        store["events"].append(ev.to_dict())
        _atomic_write_json(path, store)
    return ev


def load_changelog_events(
    *,
    changelog_path: str | Path | None = None,
) -> list[ChangelogEvent]:
    path = resolve_changelog_path(changelog_path)
    store = _load_store(path)
    out: list[ChangelogEvent] = []
    for item in store["events"]:
        if not isinstance(item, dict) or not item.get("id"):
            continue
        out.append(
            ChangelogEvent(
                id=str(item["id"]),
                timestamp_utc=_normalize_timestamp_utc(str(item.get("timestamp_utc") or "")),
                source=str(item.get("source") or "unknown"),
                title=str(item.get("title") or ""),
                details=tuple(str(d) for d in (item.get("details") or [])),
                backfilled=bool(item.get("backfilled", False)),
                backfilled_at_utc=_normalize_timestamp_utc(str(item.get("backfilled_at_utc") or "")),
            )
        )
    return out


def _describe_shelf_provenance(ev: ChangelogEvent) -> str:
    if ev.source == "shelf_direct":
        if ":revert:" in ev.id or "reverted" in ev.title.lower():
            return "reverted by host"
        return "mine via update_emotions"
    if ev.source == "shelf_update":
        if ":proposal:" in ev.id:
            return "proposal-applied"
        return "draft-approved"
    if ev.source == "shelf_external":
        return "unlogged content change"
    return ev.source


def summarize_recent_shelf_changes(
    *,
    changelog_path: str | Path | None = None,
    session_started_at: float | None = None,
    now_utc: dt.datetime | None = None,
    max_age_days: int = 7,
) -> str:
    """Render one cache-safe Block 3 line summarizing recent Tier 1 shelf changes + authorship."""
    events = load_changelog_events(changelog_path=changelog_path)
    ref_now = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=dt.timezone.utc)
    else:
        ref_now = ref_now.astimezone(dt.timezone.utc)
    cutoff_ts = (ref_now - dt.timedelta(days=max(1, int(max_age_days)))).timestamp()

    by_file: dict[str, dict[str, Any]] = {}
    for ev in events:
        if ev.source not in ("shelf_direct", "shelf_update", "shelf_external"):
            continue
        m = _SHELF_PATH_IN_TITLE_RE.search(ev.title)
        if m:
            fname = m.group(1)
        elif ev.id.startswith("shelf:"):
            stem = ev.id.split(":", 2)[1]
            fname = f"{stem}.md"
        else:
            continue
        ev_ts = 0.0
        if ev.timestamp_utc:
            try:
                iso = ev.timestamp_utc[:-1] + "+00:00" if ev.timestamp_utc.endswith("Z") else ev.timestamp_utc
                ev_ts = dt.datetime.fromisoformat(iso).timestamp()
            except ValueError:
                ev_ts = 0.0
        in_session = bool(
            session_started_at is not None and ev_ts > 0.0 and ev_ts >= float(session_started_at) - 1.0
        )
        if ev_ts > 0.0 and ev_ts < cutoff_ts and not in_session:
            continue
        bucket = by_file.get(fname)
        if bucket is None:
            bucket = {
                "count": 0,
                "latest_ts": ev_ts,
                "latest_iso": ev.timestamp_utc,
                "latest_prov": _describe_shelf_provenance(ev),
                "in_session": in_session,
            }
            by_file[fname] = bucket
        bucket["count"] += 1
        if in_session:
            bucket["in_session"] = True
        if ev_ts >= float(bucket["latest_ts"]):
            bucket["latest_ts"] = ev_ts
            bucket["latest_iso"] = ev.timestamp_utc
            bucket["latest_prov"] = _describe_shelf_provenance(ev)

    if not by_file:
        return f"shelf_recent_changes: none in last {int(max_age_days)}d"

    ordered = sorted(by_file.items(), key=lambda kv: float(kv[1]["latest_ts"]), reverse=True)
    parts: list[str] = []
    for fname, info in ordered[:6]:
        tags: list[str] = [str(info["latest_prov"])]
        if info["latest_iso"]:
            tags.append(f"last {info['latest_iso']}")
        if int(info["count"]) > 1:
            tags.append(f"{info['count']} edits in {int(max_age_days)}d")
        if info["in_session"]:
            tags.append("changed in this session")
        parts.append(f"{fname} ({', '.join(tags)})")
    if len(ordered) > 6:
        parts.append(f"+{len(ordered) - 6} more")
    return "shelf_recent_changes: " + "; ".join(parts)


def _get_seen_ids(turns_con: sqlite3.Connection) -> set[str]:
    raw = get_meta(turns_con, _META_SEEN_IDS)
    if not raw:
        return set()
    try:
        parsed = json.loads(raw)
    except ValueError:
        return set()
    return {str(x) for x in parsed} if isinstance(parsed, list) else set()


def get_unseen_changelog_events(
    turns_con: sqlite3.Connection,
    *,
    changelog_path: str | Path | None = None,
) -> list[ChangelogEvent]:
    seen = _get_seen_ids(turns_con)
    return [ev for ev in load_changelog_events(changelog_path=changelog_path) if ev.id not in seen]


def mark_changelog_events_seen(
    turns_con: sqlite3.Connection,
    event_ids: Sequence[str],
) -> None:
    if not event_ids:
        return
    seen = _get_seen_ids(turns_con)
    seen.update(str(eid) for eid in event_ids if eid)
    set_meta(turns_con, _META_SEEN_IDS, json.dumps(sorted(seen)))


def render_unseen_changelog_block(
    events: Sequence[ChangelogEvent],
    *,
    max_inline: int = 15,
) -> str:
    if not events:
        return ""
    shown = list(events[-max_inline:])
    omitted = len(events) - len(shown)
    lines = [
        "\n\n=== SYSTEM CHANGELOG (MEASURED DEPLOY/CONFIG EVENTS SINCE LAST ACTIVE) ==="
    ]
    if omitted > 0:
        lines.append(
            f"({omitted} earlier unseen events omitted here; call `read_changelog` to inspect full history.)"
        )
    for ev in shown:
        ts_short = _normalize_timestamp_utc(ev.timestamp_utc) if ev.timestamp_utc else ""
        header = f"- [{ev.source} | {ev.id} | {ts_short}] {ev.title}"
        if ev.details:
            detail_preview = ", ".join(ev.details[:6])
            if len(ev.details) > 6:
                detail_preview += f", +{len(ev.details) - 6} more"
            header += f" ({detail_preview})"
        lines.append(header)
    return "\n".join(lines)


READ_CHANGELOG_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_changelog",
    "description": (
        "Read-only tool to inspect measured system changelog events (Git commits, "
        "non-secret config diffs, state migrations, direct/approved shelf updates, "
        "and Tier 2 reference-block promotions) recorded in `data/changelog.json`."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "Maximum number of most recent events to return (1 to 50, default 10).",
            },
            "source": {
                "type": "string",
                "enum": [
                    "all",
                    "git_commit",
                    "config_change",
                    "migration",
                    "shelf_update",
                    "shelf_direct",
                    "shelf_external",
                    "memory_promotion",
                    "rate_table_update",
                ],
                "description": "Optional filter by event source.",
            },
            "since_date": {
                "type": "string",
                "description": "Optional ISO date prefix YYYY-MM-DD to return events on or after that date.",
            },
            "query": {
                "type": "string",
                "description": "Optional case-insensitive substring filter matched across id, title, and details.",
            },
        },
    },
}


def make_read_changelog_tool_handler(
    *,
    changelog_path: str | Path | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        events = load_changelog_events(changelog_path=changelog_path)
        source = str(args.get("source") or "all").strip()
        if source and source != "all":
            events = [e for e in events if e.source == source]

        since_date = str(args.get("since_date") or "").strip()
        if since_date:
            events = [e for e in events if e.timestamp_utc[:10] >= since_date]

        query = str(args.get("query") or "").strip().lower()
        if query:
            events = [
                e
                for e in events
                if query in e.id.lower()
                or query in e.title.lower()
                or any(query in d.lower() for d in e.details)
            ]

        raw_limit = args.get("limit", 10)
        try:
            limit = max(1, min(50, int(raw_limit)))
        except (TypeError, ValueError):
            limit = 10

        sliced = events[-limit:]
        return {
            "events": [e.to_dict() for e in sliced],
            "returned": len(sliced),
            "total_matching": len(events),
        }

    return _handler
