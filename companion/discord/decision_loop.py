"""Closed-toolset Discord doorway decision engine (`engine='discord_doorway'`).

Strict guarantees:
- Calls `assert_engine_tool_allowlist("discord_doorway", mounted_tools)` before every LLM call.
- Zero shelf, diary, library, mailbox, scratchpad, memory, web, or house-write tools ever mounted.
- Checks `workload_budgets` (`discord_doorway`) & `data/switches/discord_doorway.OFF` BEFORE any LLM call.
- Runs 6-point pre-send re-verification (`house_filter.verify_send_allowed`) right before every
  Discord REST call so late/stale/disabled answers are dropped cleanly.
- Records delivery ONLY after Discord confirms a message ID.
- Any error, timeout, missing token, or malformed output fails closed to `system_silence`
  (never logged as resident choice, never invents speech).
"""

from __future__ import annotations

import datetime as dt
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from companion.config import ModelsConfig, load_models_config
from companion.discord.config import DiscordDoorwayConfig
from companion.discord.context import (
    build_discord_wake_user_message_with_ids,
    load_discord_system_prompt,
)
from companion.discord.filter import (
    RESIDENT_DISCORD_SILENCE_KINDS,
    HouseFilter,
)
from companion.discord.rest import DiscordRestClient, scrub_outbound_discord_text
from companion.discord.state import DoorwayMetadataLog
from companion.guards.chip_policy import resolve_background_chip
from companion.guards.engine_policy import assert_engine_tool_allowlist
from companion.guards.workload_budgets import check_workload_budget, record_workload_usage
from companion.llm.client import LLMClient


def build_discord_tool_schemas(cfg: DiscordDoorwayConfig) -> list[dict[str, Any]]:
    schemas: list[dict[str, Any]] = [
        {
            "name": "discord_speak",
            "description": (
                f"Send 1 to {cfg.max_speaks_per_wake} short Discord message(s) as yourself. "
                "Do NOT include `<shadow>`, `<emotion>`, `<turn_open>`, `<turn_close>`, or `opened:`."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "messages": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                        "maxItems": cfg.max_speaks_per_wake,
                    },
                    "reply_to_message_id": {"type": "string"},
                    "ping_user_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "Only honored if allow_mentions_outbound is true.",
                    },
                    "internal_summary": {
                        "type": "string",
                        "description": "Optional short metadata summary (never sent to Discord).",
                    },
                },
                "required": ["messages"],
            },
        },
        {
            "name": "discord_react",
            "description": (
                f"Add 1 to {cfg.max_reactions_per_wake} emoji reaction(s) to messages in this channel. "
                "Valid as a complete turn with or without text."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "reactions": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": cfg.max_reactions_per_wake,
                        "items": {
                            "type": "object",
                            "properties": {
                                "message_id": {"type": "string"},
                                "emoji": {"type": "string"},
                            },
                            "required": ["message_id", "emoji"],
                        },
                    },
                    "silence_kind": {
                        "type": "string",
                        "enum": sorted(RESIDENT_DISCORD_SILENCE_KINDS),
                        "description": "Optional silence kind when reacting without speaking (defaults to completion_silence).",
                    },
                },
                "required": ["reactions"],
            },
        },
        {
            "name": "discord_silence",
            "description": (
                "End this wake silently (no speech owed). "
                "Choose waiting_silence (expecting more), completion_silence (landed, nothing owed), "
                "declining_silence (choosing not to respond), or ignored_silence (boundary)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "kind": {
                        "type": "string",
                        "enum": sorted(RESIDENT_DISCORD_SILENCE_KINDS),
                    },
                    "summary": {"type": "string"},
                },
                "required": ["kind"],
            },
        },
        {
            "name": "discord_sleep",
            "description": (
                f"Choose deliberate sleep ({cfg.deliberate_sleep_min_hours}h–{cfg.deliberate_sleep_max_hours}h). "
                "Holds ambient and non-exempt direct wakes."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "duration_hours": {"type": "number"},
                    "goodnight_message": {"type": "string"},
                },
                "required": ["duration_hours"],
            },
        },
        {
            "name": "discord_expect_reply",
            "description": (
                "Manage a one-shot expecting-reply flag for one person in this channel "
                "(set, keep pending, clear, or one gentle nag that burns the flag)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["set", "keep", "clear", "nag"],
                    },
                    "person_id": {"type": "string"},
                    "question": {"type": "string"},
                    "message_id": {"type": "string"},
                    "context_tag": {"type": "string"},
                    "ttl_seconds": {"type": "number"},
                },
                "required": ["action", "person_id"],
            },
        },
    ]
    if cfg.allow_edit_own:
        schemas.append(
            {
                "name": "discord_edit_own",
                "description": (
                    "Edit one of your own prior Discord messages. Meaning edits require a visible "
                    "correction marker (e.g. 'Correction: ...')."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "message_id": {"type": "string"},
                        "new_content": {"type": "string"},
                        "visible_correction": {"type": "boolean"},
                    },
                    "required": ["message_id", "new_content"],
                },
            }
        )
    return schemas


@dataclass
class DiscordWakeResult:
    outcome: str  # spoken | reacted | waiting_silence | completion_silence | declining_silence | ignored_silence | system_silence | sleep | dropped_stale
    spoke: bool = False
    reacted: bool = False
    sent_count: int = 0
    sent_message_ids: tuple[str, ...] = ()
    considered_message_ids: tuple[str, ...] = ()
    dropped_reason: str = ""
    llm_called: bool = False
    prompt_tokens: int = 0
    completion_tokens: int = 0
    format_discord_adopted: bool = False
    error: str = ""
    extras: dict[str, Any] = field(default_factory=dict)


def run_discord_wake(
    wake_payload: dict[str, Any],
    *,
    cfg: DiscordDoorwayConfig,
    house_filter: HouseFilter,
    rest_client: DiscordRestClient | None,
    metadata_log: DoorwayMetadataLog,
    client: LLMClient | None = None,
    models_cfg: ModelsConfig | None = None,
    shelf_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_ts: float | None = None,
) -> DiscordWakeResult:
    """Execute one Discord wake decision using the closed `discord_doorway` toolset."""
    ts = now_ts if now_ts is not None else time.time()
    channel_id = str(wake_payload.get("channel_id") or "")
    reason = str(wake_payload.get("reason") or "")
    slot_id = str(wake_payload.get("slot_id") or "")
    is_dm = bool(wake_payload.get("is_dm"))
    trigger_author_id = str((wake_payload.get("trigger") or {}).get("author_id") or "")
    wake_id = str(wake_payload.get("wake_id") or "")
    # Populated strictly with the message IDs actually kept inside the wake prompt
    # after context_max_messages and context_max_chars whole-line truncation.
    loaded_message_ids: list[str] = []

    def _finish_system_silence(err: str, *, llm_called: bool = False, pt: int = 0, ct: int = 0) -> DiscordWakeResult:
        house_filter.last_error = err
        house_filter.record_decision(
            channel_id=channel_id,
            reason=reason,
            outcome="system_silence",
            spoke=False,
            reacted=False,
            sent_count=0,
            is_dm=is_dm,
            trigger_author_id=trigger_author_id,
            considered=None,
            slot_id=slot_id,
            ts=ts,
        )
        metadata_log.write(
            "wake_outcome",
            wake_id=wake_id,
            channel_id=channel_id,
            reason=reason,
            outcome="system_silence",
            sent_message_ids=[],
            considered_message_ids=list(loaded_message_ids),
            system_silence=True,
            error_code=err,
            llm_called=llm_called,
            prompt_tokens=pt,
            completion_tokens=ct,
        )
        return DiscordWakeResult(
            outcome="system_silence",
            considered_message_ids=tuple(loaded_message_ids),
            llm_called=llm_called,
            prompt_tokens=pt,
            completion_tokens=ct,
            error=err,
        )

    # 1. Pre-flight enabled & workload budget / .OFF switch check (ZERO LLM calls when halted).
    if not house_filter.is_effectively_enabled():
        return _finish_system_silence(house_filter.disable_reason or "disabled")

    now_dt = dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc)
    budget = check_workload_budget(
        "discord_doorway",
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        now_utc=now_dt,
    )
    if not budget.allowed:
        return _finish_system_silence("switched_off" if budget.switched_off else "budget_halted")

    # 2. Resolve LLM chip strictly via background chip policy.
    mcfg = models_cfg if models_cfg is not None else load_models_config()
    try:
        resolved_chip_id = resolve_background_chip(
            cfg.chip,
            allow_premium=bool(cfg.allow_premium_chip),
        )
        tier = mcfg.tiers[resolved_chip_id]
    except Exception as exc:
        return _finish_system_silence(f"chip_policy_error:{type(exc).__name__}")

    # 3. Build closed toolset and enforce exact engine allowlist BEFORE any LLM call.
    schemas = build_discord_tool_schemas(cfg)
    assert_engine_tool_allowlist("discord_doorway", [s["name"] for s in schemas])

    # 4. Build system prompt from Tier 1A anchors + format_discord.md (NEVER home format.md).
    sys_prompt, fmt_adopted = load_discord_system_prompt(
        shelf_dir=shelf_dir,
        resident_name=cfg.display_name,
    )
    user_msg, loaded_message_ids = build_discord_wake_user_message_with_ids(wake_payload, cfg=cfg)

    llm = client if client is not None else LLMClient()
    try:
        comp = llm.complete(
            tier,
            system_prompt=sys_prompt,
            messages=[{"role": "user", "content": user_msg}],
            tools=schemas,
            max_tokens=min(1024, tier.max_tokens),
            temperature=tier.temperature,
        )
    except Exception as exc:
        return _finish_system_silence(f"model_error:{type(exc).__name__}", llm_called=True)

    pt = int(getattr(comp, "prompt_tokens", 0) or 0)
    ct = int(getattr(comp, "completion_tokens", 0) or 0)
    try:
        record_workload_usage(
            "discord_doorway",
            input_tokens=pt,
            output_tokens=ct,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
            now_utc=now_dt,
        )
    except Exception:
        pass

    tcalls = list(getattr(comp, "tool_calls", ()) or ())
    if not tcalls:
        # Fail closed: plain prose without an explicit outcome tool call is never auto-posted.
        return _finish_system_silence("no_outcome_tool_call", llm_called=True, pt=pt, ct=ct)

    sent_ids: list[str] = []
    spoke = False
    reacted = False
    outcome = ""
    dropped_reason = ""
    flag_consumed = False
    sleep_applied = False
    extras: dict[str, Any] = {}

    for tc in tcalls:
        tname = str(getattr(tc, "name", "") or "")
        args = dict(getattr(tc, "arguments", {}) or {})

        if tname == "discord_speak":
            allowed, deny_reason = house_filter.verify_send_allowed(
                wake_payload, target_channel_id=channel_id, ts=ts
            )
            if not allowed:
                dropped_reason = deny_reason
                continue
            if rest_client is None:
                return _finish_system_silence("rest_client_unavailable", llm_called=True, pt=pt, ct=ct)
            raw_msgs = [str(m) for m in (args.get("messages") or []) if isinstance(m, str)]
            raw_msgs = raw_msgs[: cfg.max_speaks_per_wake]
            reply_to = str(args.get("reply_to_message_id") or "").strip() or None
            ping_ids = tuple(str(x).strip() for x in (args.get("ping_user_ids") or []) if str(x).strip())
            for msg_text in raw_msgs:
                scrubbed = scrub_outbound_discord_text(msg_text)
                if not scrubbed:
                    continue
                res = rest_client.send_message(
                    channel_id,
                    scrubbed,
                    reply_to_message_id=reply_to if not sent_ids else None,
                    allow_mentions=bool(cfg.allow_mentions_outbound and ping_ids),
                    allowed_user_ids=ping_ids if cfg.allow_mentions_outbound else (),
                )
                if res.get("error") == "rate_limited":
                    house_filter.apply_rate_limit(
                        channel_id,
                        float(res.get("retry_after") or 5.0),
                        is_global=bool(res.get("is_global")),
                        ts=ts,
                    )
                    dropped_reason = "rate_limited"
                    break
                if res.get("ok") and res.get("message_id"):
                    mid = str(res["message_id"])
                    sent_ids.append(mid)
                    house_filter.record_own_message_id(channel_id, mid)
                    spoke = True
                else:
                    dropped_reason = str(res.get("error") or "send_failed")
            if spoke and not outcome:
                outcome = "spoken"

        elif tname == "discord_react":
            allowed, deny_reason = house_filter.verify_send_allowed(
                wake_payload, target_channel_id=channel_id, ts=ts
            )
            if not allowed:
                dropped_reason = deny_reason
                continue
            if rest_client is None:
                return _finish_system_silence("rest_client_unavailable", llm_called=True, pt=pt, ct=ct)
            rx_list = list(args.get("reactions") or [])[: cfg.max_reactions_per_wake]
            for rx in rx_list:
                if not isinstance(rx, dict):
                    continue
                mid = str(rx.get("message_id") or "").strip()
                emoji = str(rx.get("emoji") or "").strip()
                if not mid or not emoji:
                    continue
                res = rest_client.add_reaction(channel_id, mid, emoji)
                if res.get("error") == "rate_limited":
                    house_filter.apply_rate_limit(
                        channel_id,
                        float(res.get("retry_after") or 5.0),
                        is_global=bool(res.get("is_global")),
                        ts=ts,
                    )
                    dropped_reason = "rate_limited"
                    break
                if res.get("ok"):
                    reacted = True
            if reacted and not outcome:
                req_sk = str(args.get("silence_kind") or "").strip()
                outcome = req_sk if req_sk in RESIDENT_DISCORD_SILENCE_KINDS else "completion_silence"

        elif tname == "discord_silence":
            kind = str(args.get("kind") or "").strip()
            if kind in RESIDENT_DISCORD_SILENCE_KINDS and not spoke and not reacted:
                outcome = kind

        elif tname == "discord_sleep":
            dur_h = float(args.get("duration_hours") or 0.0)
            goodnight = str(args.get("goodnight_message") or "").strip()
            if goodnight and rest_client is not None:
                allowed, deny_reason = house_filter.verify_send_allowed(
                    wake_payload, target_channel_id=channel_id, ts=ts
                )
                if allowed:
                    res = rest_client.send_message(channel_id, goodnight)
                    if res.get("ok") and res.get("message_id"):
                        mid = str(res["message_id"])
                        sent_ids.append(mid)
                        house_filter.record_own_message_id(channel_id, mid)
                        spoke = True
                else:
                    dropped_reason = deny_reason
            extras["sleep_result"] = house_filter.set_deliberate_sleep(dur_h * 3600.0, ts=ts)
            sleep_applied = True
            if not outcome:
                outcome = "sleep"

        elif tname == "discord_expect_reply":
            act = str(args.get("action") or "").strip().lower()
            pid = str(args.get("person_id") or "").strip()
            if act == "set":
                extras["expecting_reply_result"] = house_filter.set_expecting_reply(
                    person_id=pid,
                    channel_id=channel_id,
                    question=str(args.get("question") or ""),
                    message_id=str(args.get("message_id") or ""),
                    context_tag=str(args.get("context_tag") or ""),
                    ttl_seconds=args.get("ttl_seconds"),
                    ts=ts,
                )
            elif act in ("keep", "clear", "nag"):
                extras["flag_result"] = house_filter.apply_flag_action(
                    channel_id, pid, act, ts=ts
                )
                flag_consumed = True

        elif tname == "discord_edit_own" and cfg.allow_edit_own:
            allowed, deny_reason = house_filter.verify_send_allowed(
                wake_payload, target_channel_id=channel_id, ts=ts
            )
            if not allowed:
                dropped_reason = deny_reason
                continue
            if rest_client is None:
                return _finish_system_silence("rest_client_unavailable", llm_called=True, pt=pt, ct=ct)
            res = rest_client.edit_own_message(
                channel_id,
                str(args.get("message_id") or ""),
                str(args.get("new_content") or ""),
                bot_user_id=cfg.bot_user_id,
                visible_correction=bool(args.get("visible_correction", False)),
            )
            extras["edit_own_result"] = {
                "ok": bool(res.get("ok")),
                "error": str(res.get("error") or ""),
            }
            if res.get("ok"):
                outcome = outcome or "edited_own"
            else:
                dropped_reason = str(res.get("error") or "edit_failed")

    # One-shot expecting-reply flag clears by default if wake carried a flag and model didn't explicitly keep it.
    if wake_payload.get("expecting_reply") and not flag_consumed:
        er = wake_payload["expecting_reply"]
        house_filter.apply_flag_action(channel_id, str(er.get("person_id") or ""), "clear", ts=ts)

    if not outcome:
        if dropped_reason:
            outcome = "dropped_stale"
        elif spoke:
            outcome = "spoken"
        elif reacted:
            outcome = "completion_silence"
        elif sleep_applied:
            outcome = "sleep"
        else:
            outcome = "system_silence"

    # Read-provenance semantics:
    # - metadata `wake_outcome.considered_message_ids` ALWAYS records the exact IDs loaded into
    #   the wake prompt (after whole-line truncation), joined with `sent_message_ids`, `outcome`,
    #   `channel_id`, and `wake_id`.
    # - In room state (`house_filter.record_decision`), `waiting_silence` intentionally does NOT
    #   mark those IDs considered so they remain unconsumed when more messages arrive, and
    #   `system_silence` leaves unseen messages intact for recovery sweep.
    cap_res = house_filter.record_decision(
        channel_id=channel_id,
        reason=reason,
        outcome=outcome,
        spoke=spoke,
        reacted=reacted,
        sent_count=len(sent_ids),
        is_dm=is_dm,
        trigger_author_id=trigger_author_id,
        considered=loaded_message_ids,
        slot_id=slot_id,
        ts=ts,
    )
    metadata_log.write(
        "wake_outcome",
        wake_id=wake_id,
        channel_id=channel_id,
        reason=reason,
        outcome=outcome,
        spoke=spoke,
        reacted=reacted,
        sent_count=len(sent_ids),
        sent_message_ids=sent_ids,
        considered_message_ids=list(loaded_message_ids),
        dropped_reason=dropped_reason or None,
        system_silence=(outcome == "system_silence"),
        format_discord_adopted=fmt_adopted,
        prompt_tokens=pt,
        completion_tokens=ct,
        soft_cap=bool(cap_res.get("soft_cap")),
        hard_cap=bool(cap_res.get("hard_cap")),
    )
    return DiscordWakeResult(
        outcome=outcome,
        spoke=spoke,
        reacted=reacted,
        sent_count=len(sent_ids),
        sent_message_ids=tuple(sent_ids),
        considered_message_ids=tuple(loaded_message_ids),
        dropped_reason=dropped_reason,
        llm_called=True,
        prompt_tokens=pt,
        completion_tokens=ct,
        format_discord_adopted=fmt_adopted,
        extras={**extras, "cap_result": cap_res},
    )
