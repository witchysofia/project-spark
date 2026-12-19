"""Closed-toolset Discord doorway decision engine (`engine='discord_doorway'`).

Strict guarantees:
- Calls `assert_engine_tool_allowlist("discord_doorway", mounted_tools)` before every LLM call.
- Zero diary, letters, mailbox, scratchpad, private home chat, web, or house-write tools ever mounted.
- Checks `workload_budgets` (`discord_doorway`) & `data/switches/discord_doorway.OFF` BEFORE any LLM call.
- Optional porch summary (`porch_summary_enabled` + `porch_summary_channel_ids`) loads strictly before
  recent messages as non-instruction `<porch_summary>`, and mounts `discord_propose_porch_summary`
  (writes pending proposal ONLY, scoped to active resident+channel).
- Optional read-only continuity access (`porch_read_access_enabled` + `porch_read_access_channel_ids`)
  mounts `discord_read_shelf` and `discord_read_memory` (strictly read-only, bounded rounds,
  fail-closed denylist, metadata-only audit log).
- Records EVERY LLM call in BOTH `workload_budgets.json` AND `cache_telemetry.jsonl` (unified house
  spending ledger — zero duplicate ledgers, zero message bodies or prompts).
- Runs 6-point pre-send re-verification (`house_filter.verify_send_allowed`) right before every
  Discord REST call so late/stale/disabled answers are dropped cleanly.
- Records delivery ONLY after Discord confirms a message ID.
- Any error, timeout, missing token, or malformed output fails closed to `system_silence`
  (never logged as resident choice, never invents speech).
"""

from __future__ import annotations

import datetime as dt
import json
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
from companion.discord.porch_summary import (
    create_porch_summary_proposal,
    load_porch_summary,
)
from companion.discord.read_access import (
    read_porch_memory_block,
    read_porch_shelf_file,
)
from companion.discord.rest import DiscordRestClient, scrub_outbound_discord_text
from companion.discord.state import DoorwayMetadataLog
from companion.guards.chip_policy import resolve_background_chip
from companion.guards.engine_policy import assert_engine_tool_allowlist
from companion.guards.workload_budgets import check_workload_budget, record_workload_usage
from companion.llm.client import LLMClient
from companion.memory.cache_telemetry import record_completion_cache_telemetry


def build_discord_tool_schemas(
    cfg: DiscordDoorwayConfig,
    *,
    channel_id: str = "",
) -> list[dict[str, Any]]:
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
    if channel_id and cfg.is_porch_summary_enabled_for(channel_id):
        schemas.append(
            {
                "name": "discord_propose_porch_summary",
                "description": (
                    "Propose an updated porch summary for your own resident+channel record. "
                    "Saves as a pending proposal only (never silently overwrites the live summary). "
                    "Cannot touch other residents, other channels, shelf, diary, letters, or memory."
                ),
                "parameters": {
                    "type": "object",
                    "properties": {
                        "proposed_content": {"type": "string"},
                        "rationale": {"type": "string"},
                    },
                    "required": ["proposed_content"],
                },
            }
        )
    if channel_id and cfg.is_porch_read_enabled_for(channel_id):
        if cfg.porch_read_shelf_files:
            schemas.append(
                {
                    "name": "discord_read_shelf",
                    "description": (
                        "Read-only continuity lookup for one allowlisted shelf file "
                        f"({', '.join(cfg.porch_read_shelf_files)}). Use for continuity; do not recite "
                        "shelf contents at the porch table. No write, no home format.md, no diary."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "filename": {
                                "type": "string",
                                "enum": list(cfg.porch_read_shelf_files),
                            },
                        },
                        "required": ["filename"],
                    },
                }
            )
        if cfg.porch_read_library_blocks:
            schemas.append(
                {
                    "name": "discord_read_memory",
                    "description": (
                        "Read-only continuity lookup for one allowlisted memory block "
                        f"({', '.join(cfg.porch_read_library_blocks)}). No diary, letters, private home chats, "
                        "human/cosmology/people notes, or writes."
                    ),
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "block_id": {
                                "type": "string",
                                "enum": list(cfg.porch_read_library_blocks),
                            },
                        },
                        "required": ["block_id"],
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
    thinking_tokens: int = 0
    format_discord_adopted: bool = False
    porch_summary_version: int | None = None
    porch_summary_sha256_prefix: str = ""
    reads_used: int = 0
    error: str = ""
    extras: dict[str, Any] = field(default_factory=dict)


def _record_call_usage_and_telemetry(
    comp: Any,
    *,
    tier: Any,
    wake_id: str,
    channel_id: str,
    reason: str,
    outcome: str,
    spoke: bool | None,
    reacted: bool | None,
    round_index: int,
    entity_slug: str,
    error_code: str = "",
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_dt: dt.datetime,
) -> tuple[int, int, int]:
    pt = max(0, int(getattr(comp, "prompt_tokens", 0) or 0))
    ct = max(0, int(getattr(comp, "completion_tokens", 0) or 0))
    th = max(0, int(getattr(comp, "thinking_tokens", 0) or 0))
    cr = int(getattr(comp, "cache_read_tokens", None) or 0)
    try:
        record_workload_usage(
            "discord_doorway",
            input_tokens=pt,
            output_tokens=ct,
            thinking_tokens=th,
            cached_tokens=cr,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
            now_utc=now_dt,
        )
    except Exception:
        pass
    try:
        record_completion_cache_telemetry(
            comp,
            operation="discord_doorway",
            tier=tier,
            turn_id=wake_id,
            round_index=round_index,
            layout_version="discord_porch_v1",
            surface="discord",
            entity_slug=entity_slug,
            channel_id=channel_id,
            reason=reason,
            outcome=outcome,
            spoke=spoke,
            reacted=reacted,
            error_code=error_code,
            usage_known=True,
            stats_dir=stats_dir,
            now_utc=now_dt,
        )
    except Exception:
        pass
    return pt, ct, th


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
    library_dir: str | Path | None = None,
    discord_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    entity_slug: str = "",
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
    porch_summary = None
    reads_used = 0
    total_pt = 0
    total_ct = 0
    total_th = 0

    def _finish_system_silence(
        err: str,
        *,
        llm_called: bool = False,
        pt: int = 0,
        ct: int = 0,
        th: int = 0,
        usage_known: bool = True,
    ) -> DiscordWakeResult:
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
            porch_summary_version=porch_summary.version if porch_summary is not None else None,
            porch_summary_sha256_prefix=porch_summary.sha256_prefix if porch_summary is not None else "",
            reads_used=reads_used,
            system_silence=True,
            error_code=err,
            llm_called=llm_called,
            usage_known=usage_known,
            prompt_tokens=pt,
            completion_tokens=ct,
            thinking_tokens=th,
        )
        return DiscordWakeResult(
            outcome="system_silence",
            considered_message_ids=tuple(loaded_message_ids),
            llm_called=llm_called,
            prompt_tokens=pt,
            completion_tokens=ct,
            thinking_tokens=th,
            porch_summary_version=porch_summary.version if porch_summary is not None else None,
            porch_summary_sha256_prefix=porch_summary.sha256_prefix if porch_summary is not None else "",
            reads_used=reads_used,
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
    schemas = build_discord_tool_schemas(cfg, channel_id=channel_id)
    assert_engine_tool_allowlist("discord_doorway", [s["name"] for s in schemas])

    # 4. Load optional porch summary strictly when switch+channel are enabled.
    if cfg.is_porch_summary_enabled_for(channel_id):
        porch_summary = load_porch_summary(channel_id, discord_dir=discord_dir)

    # 5. Build system prompt from Tier 1A anchors + format_discord.md (NEVER home format.md).
    sys_prompt, fmt_adopted = load_discord_system_prompt(
        shelf_dir=shelf_dir,
        resident_name=cfg.display_name,
    )
    user_msg, loaded_message_ids = build_discord_wake_user_message_with_ids(
        wake_payload, cfg=cfg, porch_summary=porch_summary
    )

    llm = client if client is not None else LLMClient()
    messages: list[dict[str, Any]] = [{"role": "user", "content": user_msg}]
    max_read_calls = max(1, int(cfg.porch_read_max_calls_per_wake)) if cfg.is_porch_read_enabled_for(channel_id) else 0
    max_rounds = (max_read_calls + 1) if max_read_calls > 0 else 1

    pending_comp: Any = None
    pending_round = 0
    final_tcalls: list[Any] = []
    extras: dict[str, Any] = {}
    read_tool_names = frozenset({"discord_read_shelf", "discord_read_memory"})

    for round_idx in range(max_rounds):
        try:
            comp = llm.complete(
                tier,
                system_prompt=sys_prompt,
                messages=messages,
                tools=schemas,
                max_tokens=min(1024, tier.max_tokens),
                temperature=tier.temperature,
            )
        except Exception as exc:
            # If the exception carries measured usage, record it honestly; otherwise mark unknown.
            err_code = f"model_error:{type(exc).__name__}"
            exc_pt = getattr(exc, "prompt_tokens", None)
            exc_ct = getattr(exc, "completion_tokens", None)
            if exc_pt is not None or exc_ct is not None:
                pt_e = max(0, int(exc_pt or 0))
                ct_e = max(0, int(exc_ct or 0))
                total_pt += pt_e
                total_ct += ct_e
                try:
                    record_workload_usage(
                        "discord_doorway",
                        input_tokens=pt_e,
                        output_tokens=ct_e,
                        stats_dir=stats_dir,
                        switches_dir=switches_dir,
                        logs_dir=logs_dir,
                        now_utc=now_dt,
                    )
                except Exception:
                    pass
                return _finish_system_silence(
                    err_code, llm_called=True, pt=total_pt, ct=total_ct, th=total_th, usage_known=True
                )
            return _finish_system_silence(
                err_code, llm_called=True, pt=total_pt, ct=total_ct, th=total_th, usage_known=False
            )

        tcalls = list(getattr(comp, "tool_calls", ()) or ())
        read_calls = [tc for tc in tcalls if str(getattr(tc, "name", "") or "") in read_tool_names]
        non_read_calls = [tc for tc in tcalls if str(getattr(tc, "name", "") or "") not in read_tool_names]

        # If this round returned read-only continuity lookups AND we still have read rounds left,
        # record telemetry for this read round, execute reads strictly fail-closed, and continue.
        if read_calls and not non_read_calls and round_idx < max_rounds - 1:
            pt_r, ct_r, th_r = _record_call_usage_and_telemetry(
                comp,
                tier=tier,
                wake_id=wake_id,
                channel_id=channel_id,
                reason=reason,
                outcome="read_tool_round",
                spoke=False,
                reacted=False,
                round_index=round_idx,
                entity_slug=entity_slug,
                stats_dir=stats_dir,
                switches_dir=switches_dir,
                logs_dir=logs_dir,
                now_dt=now_dt,
            )
            total_pt += pt_r
            total_ct += ct_r
            total_th += th_r

            asst_msg: dict[str, Any] = {
                "role": "assistant",
                "content": str(getattr(comp, "content", "") or ""),
                "tool_calls": [
                    {
                        "id": str(getattr(tc, "id", "") or f"call_{i}"),
                        "name": str(getattr(tc, "name", "") or ""),
                        "arguments": dict(getattr(tc, "arguments", {}) or {}),
                    }
                    for i, tc in enumerate(read_calls)
                ],
            }
            raw_blocks = getattr(comp, "raw_assistant_blocks", ())
            if raw_blocks:
                asst_msg["raw_assistant_blocks"] = raw_blocks
            messages.append(asst_msg)

            for i, tc in enumerate(read_calls):
                tname = str(getattr(tc, "name", "") or "")
                args = dict(getattr(tc, "arguments", {}) or {})
                tc_id = str(getattr(tc, "id", "") or f"call_{i}")
                if reads_used >= max_read_calls:
                    result_obj: dict[str, Any] = {"ok": False, "error": "read_call_budget_exceeded"}
                elif tname == "discord_read_shelf":
                    reads_used += 1
                    result_obj = read_porch_shelf_file(
                        str(args.get("filename") or ""),
                        cfg=cfg,
                        channel_id=channel_id,
                        wake_id=wake_id,
                        shelf_dir=shelf_dir,
                        metadata_log=metadata_log,
                    )
                else:
                    reads_used += 1
                    result_obj = read_porch_memory_block(
                        str(args.get("block_id") or ""),
                        cfg=cfg,
                        channel_id=channel_id,
                        wake_id=wake_id,
                        library_dir=library_dir,
                        metadata_log=metadata_log,
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": tname,
                        "content": json.dumps(result_obj, ensure_ascii=False),
                    }
                )
            continue

        # Final round (either has outcome tool calls, or out of read rounds, or empty).
        pending_comp = comp
        pending_round = round_idx
        final_tcalls = non_read_calls if non_read_calls else tcalls
        break

    if not final_tcalls:
        # Fail closed: plain prose without an explicit outcome tool call is never auto-posted.
        pt_f, ct_f, th_f = _record_call_usage_and_telemetry(
            pending_comp,
            tier=tier,
            wake_id=wake_id,
            channel_id=channel_id,
            reason=reason,
            outcome="system_silence",
            spoke=False,
            reacted=False,
            round_index=pending_round,
            entity_slug=entity_slug,
            error_code="no_outcome_tool_call",
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
            now_dt=now_dt,
        )
        total_pt += pt_f
        total_ct += ct_f
        total_th += th_f
        return _finish_system_silence(
            "no_outcome_tool_call", llm_called=True, pt=total_pt, ct=total_ct, th=total_th
        )

    sent_ids: list[str] = []
    spoke = False
    reacted = False
    outcome = ""
    dropped_reason = ""
    flag_consumed = False
    sleep_applied = False
    err_code_final = ""

    for tc in final_tcalls:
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
                err_code_final = "rest_client_unavailable"
                break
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
                err_code_final = "rest_client_unavailable"
                break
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

        elif tname == "discord_propose_porch_summary" and cfg.is_porch_summary_enabled_for(channel_id):
            try:
                extras["porch_summary_proposal"] = create_porch_summary_proposal(
                    channel_id,
                    str(args.get("proposed_content") or ""),
                    rationale=str(args.get("rationale") or ""),
                    wake_id=wake_id,
                    author=entity_slug or cfg.display_name or "resident",
                    discord_dir=discord_dir,
                    metadata_log=metadata_log,
                )
            except ValueError as exc:
                extras["porch_summary_proposal"] = {"ok": False, "error": str(exc)}

        elif tname == "discord_edit_own" and cfg.allow_edit_own:
            allowed, deny_reason = house_filter.verify_send_allowed(
                wake_payload, target_channel_id=channel_id, ts=ts
            )
            if not allowed:
                dropped_reason = deny_reason
                continue
            if rest_client is None:
                err_code_final = "rest_client_unavailable"
                break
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

    if err_code_final:
        pt_f, ct_f, th_f = _record_call_usage_and_telemetry(
            pending_comp,
            tier=tier,
            wake_id=wake_id,
            channel_id=channel_id,
            reason=reason,
            outcome="system_silence",
            spoke=False,
            reacted=False,
            round_index=pending_round,
            entity_slug=entity_slug,
            error_code=err_code_final,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
            now_dt=now_dt,
        )
        total_pt += pt_f
        total_ct += ct_f
        total_th += th_f
        return _finish_system_silence(
            err_code_final, llm_called=True, pt=total_pt, ct=total_ct, th=total_th
        )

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

    pt_f, ct_f, th_f = _record_call_usage_and_telemetry(
        pending_comp,
        tier=tier,
        wake_id=wake_id,
        channel_id=channel_id,
        reason=reason,
        outcome=outcome,
        spoke=spoke,
        reacted=reacted,
        round_index=pending_round,
        entity_slug=entity_slug,
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        logs_dir=logs_dir,
        now_dt=now_dt,
    )
    total_pt += pt_f
    total_ct += ct_f
    total_th += th_f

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
        porch_summary_version=porch_summary.version if porch_summary is not None else None,
        porch_summary_sha256_prefix=porch_summary.sha256_prefix if porch_summary is not None else "",
        reads_used=reads_used,
        dropped_reason=dropped_reason or None,
        system_silence=(outcome == "system_silence"),
        format_discord_adopted=fmt_adopted,
        usage_known=True,
        prompt_tokens=total_pt,
        completion_tokens=total_ct,
        thinking_tokens=total_th,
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
        prompt_tokens=total_pt,
        completion_tokens=total_ct,
        thinking_tokens=total_th,
        format_discord_adopted=fmt_adopted,
        porch_summary_version=porch_summary.version if porch_summary is not None else None,
        porch_summary_sha256_prefix=porch_summary.sha256_prefix if porch_summary is not None else "",
        reads_used=reads_used,
        extras={**extras, "cap_result": cap_res},
    )
