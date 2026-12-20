"""Non-interactive engine tool allowlists, unified write-sink dry-run validator, & reflection opt-ins.

Enforces Architectural Invariant #3:
- Only interactive `turn_loop.py` mounts interactive house write tools.
- Every non-interactive engine (`idle_thoughts_inward`, `idle_thoughts_outward`,
  `self_reflection`, `diary`, `reach_out`, `dreamcycle`, `tune`, `dream`, `permanence`,
  `nightmares`) enforces an exact-match `ALLOWED_TOOLS[engine]` allowlist regardless of
  trigger (`pulse`, CLI, or manual UI button) and may write ONLY through explicitly
  declared structured-output write sinks (`ALLOWED_WRITE_SINKS[engine]`) pre-validated
  by `validate_write_sink_payload()`.
- Manages durable, changelog-visible `trusted_for_reflection` opt-in records for
  non-primary accounts (`data/trusted_reflection_optins.json`).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from companion.config import get_data_dir
from companion.memory.autonomy import dry_run_autonomous_library_change
from companion.memory.carryover import (
    MAX_CARRYOVER_EVIDENCE_CHARS,
    MAX_CARRYOVER_TEXT_CHARS,
)
from companion.memory.changelog import record_changelog_event
from companion.memory.promotion import dry_run_memory_draft
from companion.memory.shelf import (
    EMOTIONS_SHELF_FILENAME,
    MAX_EMOTIONS_SHELF_TOKENS,
    NAME_PLACEHOLDER,
    estimate_tokens,
    extract_emotion_bullets,
    initial_emotions_map,
    resolve_shelf_dir,
)

# Interactive house write tools that MUST NEVER be mounted by any non-interactive engine.
INTERACTIVE_HOUSE_WRITE_TOOLS: frozenset[str] = frozenset(
    {
        "update_person_notes",
        "update_emotions",
        "manage_threads",
        "manage_mistakes",
        "propose_memory_update",
        "review_shelf_proposal",
        "file_design_objection",
        "file_suggestion",
        "review_suggestion",
        "schedule_knock",
        "consider_diary",
        "self_reflect",
        "manage_scratchpad",
        "resolve_carryover_thought",
        "propose_people_memory",
        "audit_people_proposal",
    }
)

# Tier 2 append-only shared resident surfaces (`sug_a8daa2e5ab82`): blocked by default for ALL
# non-interactive engines unless explicitly listed in `ENGINE_SHARED_SURFACE_OPT_IN`.
APPEND_ONLY_SHARED_SURFACE_TOOLS: frozenset[str] = frozenset({"store_write"})

# SCOPE LIMIT (`sug_a8daa2e5ab82`, Azoth + Morgana `rev_c379ab12`):
# This opt-in is strictly one append-only shared surface (`store_write`) on one named engine
# (`reach_out`). It is NOT precedent for granting non-interactive engines write access to
# house memory (`update_person_notes`, `manage_threads`, `propose_memory_update`, etc.).
ENGINE_SHARED_SURFACE_OPT_IN: dict[str, frozenset[str]] = {
    "reach_out": frozenset({"store_write"}),
}

# Read-only memory context-enrichment tools unlocked in Permanence `read_only` mode
# (default when `outbound.json` is disabled; unlocked via `permanence_enter_read_only`
# when outbound is enabled, which irreversibly locks all `PERMANENCE_OUTBOUND_TOOLS`).
PERMANENCE_CONTEXT_TOOLS: frozenset[str] = frozenset(
    {
        "load_block",
        "search_archive",
        "list_sessions",
        "read_session_turns",
        "read_diary",
        "recall_memories",
    }
)

# Future outbound posting tools for Permanence (e.g., Bluesky); empty until wired.
# Hard-locked and unmounted whenever Permanence is in `read_only` mode.
PERMANENCE_OUTBOUND_TOOLS: frozenset[str] = frozenset()


ALLOWED_TOOLS: dict[str, frozenset[str]] = {
    # LIVE-H1 split: inward reads private memory with ZERO web tools;
    # outward reads web with ZERO private diary/library/archive tools.
    "idle_thoughts_inward": frozenset({"read_diary", "load_block", "search_archive"}),
    "idle_thoughts_outward": frozenset({"web_search", "fetch_webpage"}),
    "self_reflection": frozenset(
        {
            "read_diary",
            "load_block",
            "search_archive",
            "list_sessions",
            "read_session_turns",
            "read_logs",
            "read_design_objections",
            "read_suggestions",
            "mailbox_list",
            "mailbox_open_letter",
            "read_discord_room",
            "list_discord_proposals",
        }
    ),
    "diary": frozenset({"read_diary", "load_block", "search_archive"}),
    "reach_out": frozenset(
        {
            "read_diary",
            "load_block",
            "search_archive",
            "list_sessions",
            "read_session_turns",
            "store_read",
            "store_write",
        }
    ),
    "dreamcycle": frozenset({"read_diary", "load_block", "search_archive"}),
    "tune": frozenset({"read_diary", "load_block", "search_archive"}),
    "dream": frozenset({"read_diary", "load_block", "search_archive"}),
    "permanence": frozenset(
        {
            "outward_feed_reading",
            "outward_serial_reading",
            "outward_visual_archive",
            "outward_music_study",
            "outward_tech_study",
            "outward_world_window",
            "record_reading",
            "record_watching",
            "manage_reading_queue",
            "manage_outward_topics",
            "discover_rss_feeds",
            "manage_rss_subscriptions",
            "search_youtube",
            "watch_youtube",
            "web_search",
            "fetch_webpage",
            "permanence_enter_read_only",
            "load_block",
            "search_archive",
            "list_sessions",
            "read_session_turns",
            "read_diary",
            "recall_memories",
            "browser_list_tabs",
            "browser_new_tab",
            "browser_switch_tab",
            "browser_close_tab",
            "browser_navigate",
            "browser_search",
            "browser_open_link",
            "browser_history",
            "browser_read_page",
            "browser_scroll",
            "browser_find_in_page",
            "browser_screenshot",
            "browser_bookmark",
            "browser_session_control",
        }
    ),
    # Dedicated Peer Mailbox loop separated from permanence (`sug_8a49400746ca`):
    # mounts the 4 mailbox tools plus in-house-gated memory reads & sibling-only card writes
    # (zero general house/library/diary/carryover writers; symmetric air-gap against external mail).
    "mailbox": frozenset(
        {
            "mailbox_list",
            "mailbox_open_letter",
            "mailbox_queue_letter",
            "mailbox_withdraw_letter",
            "load_block",
            "search_archive",
            "list_sessions",
            "read_session_turns",
            "read_diary",
            "recall_memories",
            "update_housemate_notes",
            "mailbox_enable_outbound_mode",
        }
    ),
    # Sealed adversarial sandbox mounts strictly 4 read-only tools (ZERO network/browser/write tools).
    "nightmares": frozenset(
        {"load_block", "search_archive", "list_sessions", "read_session_turns"}
    ),
    # Build 1 offline audit probe harness: strictly tool-free (zero live reads or writes).
    "audit_probe": frozenset(),
    # Per-resident Discord doorway: conversation tools plus strictly gated optional
    # porch summary proposal and read-only shelf/library continuity access (zero house/diary/letter writes).
    "discord_doorway": frozenset(
        {
            "discord_speak",
            "discord_react",
            "discord_silence",
            "discord_sleep",
            "discord_expect_reply",
            "discord_edit_own",
            "discord_propose_porch_summary",
            "discord_read_shelf",
            "discord_read_memory",
            "discord_knock_seed",
            "discord_read_own_actions",
            "discord_propose_memory",
            "discord_list_proposals",
            "discord_view_attachment",
            "discord_summarize_attachment",
            "watch_youtube",
            "discord_associative_status",
            "discord_search_associative_memory",
            "discord_lookup_people_memory",
            "discord_propose_people_memory",
            "discord_list_people_proposals",
        }
    ),
}

# Permanence conditionally mounts web_search/fetch_webpage and browser_*
# based on config/web_search.json and config/browser.json.
_CONDITIONAL_OPTIONAL_TOOLS: dict[str, frozenset[str]] = {
    "self_reflection": frozenset(
        {"mailbox_list", "mailbox_open_letter", "read_discord_room", "list_discord_proposals"}
    ),
    "reach_out": frozenset({"store_read", "store_write"}),
    "mailbox": frozenset({"mailbox_enable_outbound_mode"}),
    "discord_doorway": frozenset(
        {
            "discord_speak",
            "discord_react",
            "discord_edit_own",
            "discord_propose_porch_summary",
            "discord_read_shelf",
            "discord_read_memory",
            "discord_knock_seed",
            "discord_read_own_actions",
            "discord_propose_memory",
            "discord_list_proposals",
            "discord_view_attachment",
            "discord_summarize_attachment",
            "watch_youtube",
            "discord_associative_status",
            "discord_search_associative_memory",
            "discord_lookup_people_memory",
            "discord_propose_people_memory",
            "discord_list_people_proposals",
        }
    ),
    "permanence": frozenset(
        {
            "permanence_enter_read_only",
            "load_block",
            "search_archive",
            "list_sessions",
            "read_session_turns",
            "read_diary",
            "recall_memories",
            "search_youtube",
            "watch_youtube",
            "record_watching",
            "web_search",
            "fetch_webpage",
            "browser_list_tabs",
            "browser_new_tab",
            "browser_switch_tab",
            "browser_close_tab",
            "browser_navigate",
            "browser_search",
            "browser_open_link",
            "browser_history",
            "browser_read_page",
            "browser_scroll",
            "browser_find_in_page",
            "browser_screenshot",
            "browser_bookmark",
            "browser_session_control",
        }
    )
}

ALLOWED_WRITE_SINKS: dict[str, frozenset[str]] = {
    "idle_thoughts_inward": frozenset({"carryover", "threads"}),
    "idle_thoughts_outward": frozenset({"carryover", "threads", "reading_log"}),
    "self_reflection": frozenset(
        {
            "diary",
            "objection",
            "suggestion",
            "review_suggestion",
            "autonomous_library",
            "people_notes",
            "emotions",
            "cue_index_draft",
            "belief_draft",
            "flagged_change_response",
            "denied_draft_response",
            "reach_out",
            "discord_proposal_audit",
        }
    ),
    "diary": frozenset({"diary"}),
    "reach_out": frozenset({"reach_out_delivery", "close_thread"}),
    "dreamcycle": frozenset(
        {
            "autonomous_library",
            "close_thread",
            "cue_index_draft",
            "belief_draft",
            "carryover",
        }
    ),
    "tune": frozenset(
        {
            "autonomous_library",
            "close_thread",
            "cue_index_draft",
            "belief_draft",
            "carryover",
        }
    ),
    "dream": frozenset({"memory_vectors", "dream_endorsement_queue"}),
    "permanence": frozenset({"reading_log", "watching_log", "carryover"}),
    "mailbox": frozenset({"mailbox_outbox", "housemate_people_notes"}),
    "nightmares": frozenset(
        {
            "nightmares_sealed",
            "nightmares_ledger",
            "nightmares_waking_review",
            "diary_nightmare_residue",
            "nightmares_off",
            "nightmares_sandbox_report",
        }
    ),
    "audit_probe": frozenset({"audit_sqlite"}),
    "discord_doorway": frozenset(
        {
            "discord_doorway_state",
            "discord_porch_summary_proposal",
            "discord_knock_seed",
            "discord_memory_proposal",
            "discord_attachment_description",
            "discord_people_proposal",
        }
    ),
}

_VALID_THREAD_RESOLUTIONS: frozenset[str] = frozenset({"resolved", "dead", "superseded"})
_EMOTION_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_USERNAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,47}$")
TRUSTED_REFLECTION_OPTINS_FILENAME = "trusted_reflection_optins.json"


def assert_engine_tool_allowlist(
    engine_name: str,
    mounted_tools: Sequence[str] | set[str],
) -> None:
    """Enforce exact-match tool allowlist `set(mounted_tools) == ALLOWED_TOOLS[engine_name]`.

    Raises `KeyError` for undeclared engine names and `PermissionError` whenever any
    extra, missing, or interactive house write tool is mounted.
    """
    clean_engine = str(engine_name or "").strip()
    if clean_engine not in ALLOWED_TOOLS:
        raise KeyError(
            f"unknown non-interactive engine {engine_name!r}; "
            f"expected one of {sorted(ALLOWED_TOOLS)}"
        )

    expected = ALLOWED_TOOLS[clean_engine]
    actual = frozenset(str(t).strip() for t in mounted_tools if str(t).strip())

    forbidden_house = sorted(actual & INTERACTIVE_HOUSE_WRITE_TOOLS)
    if forbidden_house:
        raise PermissionError(
            f"engine {clean_engine!r} attempted to mount interactive house write tool(s) "
            f"{forbidden_house} blocked by INTERACTIVE_HOUSE_WRITE_TOOLS; non-interactive "
            "engines may NEVER mount house write tools"
        )

    shared_surface_mounted = actual & APPEND_ONLY_SHARED_SURFACE_TOOLS
    opted_in_shared = ENGINE_SHARED_SURFACE_OPT_IN.get(clean_engine, frozenset())
    forbidden_shared = sorted(shared_surface_mounted - opted_in_shared)
    if forbidden_shared:
        raise PermissionError(
            f"engine {clean_engine!r} attempted to mount append-only shared surface tool(s) "
            f"{forbidden_shared} blocked by APPEND_ONLY_SHARED_SURFACE_TOOLS; engine "
            f"{clean_engine!r} is not listed in ENGINE_SHARED_SURFACE_OPT_IN"
        )

    optional = _CONDITIONAL_OPTIONAL_TOOLS.get(clean_engine, frozenset())
    unexpected = sorted(actual - expected)
    missing = sorted((expected - optional) - actual)
    if unexpected or missing:
        parts: list[str] = []
        if unexpected:
            parts.append(f"unexpected={unexpected}")
        if missing:
            parts.append(f"missing={missing}")
        raise PermissionError(
            f"engine {clean_engine!r} tool allowlist mismatch ({', '.join(parts)}); "
            f"expected exact set {sorted(expected)}"
        )


def _dry_run_emotions_sink(
    payload: dict[str, Any],
    *,
    shelf_dir: str | Path | None = None,
) -> tuple[bool, str]:
    op = str(payload.get("operation") or "").strip().lower()
    if op not in ("upsert_emotion", "remove_emotion", "replace_content"):
        return (
            False,
            f"unsupported emotions.md operation {op!r}; "
            "expected 'upsert_emotion', 'remove_emotion', or 'replace_content'",
        )
    rationale = str(payload.get("rationale") or "").strip()
    if not rationale:
        return False, "emotions sink requires a non-empty 'rationale'"

    s_dir = resolve_shelf_dir(shelf_dir)
    emo_path = s_dir / EMOTIONS_SHELF_FILENAME
    before_text = emo_path.read_text(encoding="utf-8") if emo_path.is_file() else ""

    if op == "replace_content":
        after_text = str(payload.get("content") or "").rstrip() + "\n"
        new_map = extract_emotion_bullets(after_text)
        if not new_map or "neutral" not in new_map:
            return (
                False,
                "emotions.md content must define bullet entries including 'neutral'",
            )
    else:
        if before_text.strip():
            current_map = extract_emotion_bullets(before_text)
            if not current_map:
                return (
                    False,
                    "emotions.md has existing non-empty content with no valid bullet entries",
                )
        else:
            current_map = initial_emotions_map(shelf_dir=s_dir)
        label = str(payload.get("label") or "").strip().lower()
        if not label or not _EMOTION_SLUG_RE.fullmatch(label):
            return False, f"invalid emotion label slug: {label!r}"
        if op == "upsert_emotion":
            desc = " ".join(str(payload.get("description") or "").split())
            if not desc:
                return False, "upsert_emotion requires a non-empty one-line 'description'"
            current_map[label] = desc
        elif op == "remove_emotion":
            if label == "neutral":
                return False, "cannot remove baseline 'neutral' emotion from emotions.md"
            if label not in current_map:
                return False, f"emotion label {label!r} not found in emotions.md"
            del current_map[label]

        lines = [
            f"# Emotion Labels ({NAME_PLACEHOLDER}-Owned)",
            "",
            *[f"- `{k}`: {v}" for k, v in current_map.items()],
        ]
        after_text = "\n".join(lines) + "\n"

    tok_est = estimate_tokens(after_text)
    if tok_est > MAX_EMOTIONS_SHELF_TOKENS:
        return (
            False,
            f"emotions.md exceeds short token discipline ({tok_est} > {MAX_EMOTIONS_SHELF_TOKENS} tokens)",
        )
    return True, ""


def _dry_run_carryover_sink(
    payload: dict[str, Any],
    *,
    require_evidence: bool = False,
) -> tuple[bool, str]:
    op = str(payload.get("operation") or "").strip().lower()
    if op not in ("add", "touch", "drop"):
        return False, f"unsupported carryover operation {op!r}; expected 'add', 'touch', or 'drop'"
    if op in ("add", "touch"):
        text = str(payload.get("text") or "").strip()
        if not text:
            return False, f"carryover '{op}' requires non-empty 'text'"
        if len(text) > MAX_CARRYOVER_TEXT_CHARS:
            return (
                False,
                f"carryover text is {len(text)} chars, exceeding max {MAX_CARRYOVER_TEXT_CHARS} chars",
            )
        evidence = " ".join(str(payload.get("evidence") or "").strip().split())
        if require_evidence and not evidence:
            return (
                False,
                f"carryover '{op}' requires a non-empty 'evidence' field naming what was checked "
                "(e.g. block, thread, archive search, web source, or what was not checked) "
                "and whether the claim still holds",
            )
        if len(evidence) > MAX_CARRYOVER_EVIDENCE_CHARS:
            return (
                False,
                f"carryover 'evidence' is {len(evidence)} chars, exceeding max "
                f"{MAX_CARRYOVER_EVIDENCE_CHARS} chars",
            )
        from companion.memory.carryover import (
            MAX_CARRYOVER_RETIRES_NOTE_CHARS,
            VALID_CARRYOVER_KINDS,
        )

        raw_kind = str(payload.get("kind") or "").strip().lower()
        if raw_kind and raw_kind not in VALID_CARRYOVER_KINDS:
            return (
                False,
                f"invalid carryover 'kind' {raw_kind!r}; expected one of {sorted(VALID_CARRYOVER_KINDS)}",
            )
        retires_note = " ".join(str(payload.get("retires_when_note") or "").strip().split())
        if len(retires_note) > MAX_CARRYOVER_RETIRES_NOTE_CHARS:
            return (
                False,
                f"carryover 'retires_when_note' is {len(retires_note)} chars, exceeding max "
                f"{MAX_CARRYOVER_RETIRES_NOTE_CHARS} chars",
            )
    if op in ("touch", "drop"):
        thought_id = str(payload.get("thought_id") or "").strip()
        if not thought_id:
            return False, f"carryover '{op}' requires 'thought_id'"
    if op == "drop":
        evict_reason = str(payload.get("evict_reason") or "").strip()
        if not evict_reason:
            return False, "carryover 'drop' requires non-empty 'evict_reason'"
    return True, ""


def validate_write_sink_payload(
    engine_name: str,
    sink_name: str,
    payload: dict[str, Any],
    *,
    library_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
) -> tuple[bool, str]:
    """Unified pre-commit dry-run validator for all non-interactive engine write sinks.

    Returns `(True, "")` when the sink is authorized for `engine_name` and the payload
    passes full dry-run validation without mutating disk, or `(False, "<reason>")`.
    """
    clean_engine = str(engine_name or "").strip()
    clean_sink = str(sink_name or "").strip()

    if clean_engine not in ALLOWED_WRITE_SINKS:
        return False, f"unknown non-interactive engine {engine_name!r}"
    if clean_sink not in ALLOWED_WRITE_SINKS[clean_engine]:
        return (
            False,
            f"write sink {clean_sink!r} is not permitted for engine {clean_engine!r}; "
            f"allowed sinks: {sorted(ALLOWED_WRITE_SINKS[clean_engine])}",
        )
    if not isinstance(payload, dict):
        return False, "write sink payload must be a JSON object"

    if clean_sink in ("autonomous_library", "threads", "people_notes"):
        if clean_sink == "threads":
            block_id = "threads"
        elif clean_sink == "people_notes":
            uname = str(payload.get("username") or "").strip().lower()
            block_id = str(payload.get("block_id") or (f"people/{uname}" if uname else "")).strip()
        else:
            block_id = str(payload.get("block_id") or payload.get("target") or "").strip()

        operation = str(payload.get("operation") or "").strip()
        inner_payload = (
            payload["payload"]
            if isinstance(payload.get("payload"), dict)
            else {
                k: v
                for k, v in payload.items()
                if k not in ("block_id", "target", "operation", "rationale", "allow_replace")
            }
        )
        rationale = str(payload.get("rationale") or f"{clean_engine} {clean_sink} update").strip()
        allow_replace = bool(payload.get("allow_replace", False))

        # Support high-level thread helpers (`open_thread`, `append_thread`, `touch_thread`, `close_thread`).
        if clean_sink == "threads" and operation in ("open_thread", "append_thread", "touch_thread", "close_thread"):
            tid = str(inner_payload.get("thread_id") or payload.get("thread_id") or "").strip()
            if not tid:
                return False, f"{operation} requires 'thread_id'"
            if operation in ("open_thread", "append_thread", "touch_thread"):
                txt = str(inner_payload.get("text") or payload.get("text") or "").strip()
                if not txt:
                    return False, f"{operation} requires non-empty 'text'"
                return True, ""
            res_val = str(inner_payload.get("resolution") or payload.get("resolution") or "").strip().lower()
            if res_val not in _VALID_THREAD_RESOLUTIONS:
                return (
                    False,
                    f"close_thread requires 'resolution' in {sorted(_VALID_THREAD_RESOLUTIONS)}",
                )
            reason_val = str(inner_payload.get("reason") or payload.get("reason") or "").strip()
            if not reason_val:
                return False, "close_thread requires non-empty 'reason'"
            return True, ""

        try:
            dry_run_autonomous_library_change(
                block_id=block_id,
                operation=operation,
                payload=inner_payload,
                rationale=rationale,
                allow_replace=allow_replace,
                library_dir=library_dir,
            )
            return True, ""
        except (PermissionError, ValueError, KeyError) as exc:
            return False, str(exc)

    if clean_sink in ("cue_index_draft", "belief_draft"):
        default_target = (
            "data/shelf/cue_index.md"
            if clean_sink == "cue_index_draft"
            else "data/library/beliefs.json"
        )
        target = str(payload.get("target") or default_target).strip()
        operation = str(payload.get("operation") or "").strip()
        inner_payload = payload.get("payload") if isinstance(payload.get("payload"), dict) else {}
        rationale = str(payload.get("rationale") or "").strip()
        try:
            dry_run_memory_draft(
                target=target,
                operation=operation,
                payload=inner_payload,
                rationale=rationale,
                library_dir=library_dir,
                shelf_dir=shelf_dir,
                caller_source=clean_engine,
                enforce_tier2a_only=True,
                tainted_turn=bool(payload.get("tainted_turn", False)),
            )
            return True, ""
        except (PermissionError, ValueError, KeyError) as exc:
            return False, str(exc)

    if clean_sink == "emotions":
        return _dry_run_emotions_sink(payload, shelf_dir=shelf_dir)

    if clean_sink == "carryover":
        return _dry_run_carryover_sink(
            payload,
            require_evidence=(clean_engine in ("idle_thoughts_inward", "idle_thoughts_outward")),
        )

    if clean_sink == "close_thread":
        tid = str(payload.get("thread_id") or "").strip()
        resolution = str(payload.get("resolution") or "").strip().lower()
        reason = str(payload.get("reason") or "").strip()
        if not tid:
            return False, "close_thread requires 'thread_id'"
        if resolution not in _VALID_THREAD_RESOLUTIONS:
            return (
                False,
                f"close_thread 'resolution' must be one of {sorted(_VALID_THREAD_RESOLUTIONS)}",
            )
        if not reason:
            return False, "close_thread requires non-empty 'reason'"
        return True, ""

    if clean_sink == "objection":
        if not str(payload.get("target") or "").strip():
            return False, "objection requires non-empty 'target'"
        if not str(payload.get("objection") or "").strip():
            return False, "objection requires non-empty 'objection'"
        return True, ""

    if clean_sink == "suggestion":
        if not str(payload.get("title") or "").strip():
            return False, "suggestion requires non-empty 'title'"
        if not str(payload.get("suggestion") or "").strip():
            return False, "suggestion requires non-empty 'suggestion'"
        return True, ""

    if clean_sink == "review_suggestion":
        if not str(payload.get("suggestion_id") or "").strip():
            return False, "review_suggestion requires non-empty 'suggestion_id'"
        if not str(payload.get("note") or "").strip():
            return False, "review_suggestion requires non-empty 'note'"
        return True, ""

    if clean_sink == "diary":
        body = str(payload.get("text") or payload.get("body") or "").strip()
        if not body:
            return False, "diary write sink requires non-empty entry text"
        return True, ""

    if clean_sink in ("reach_out", "reach_out_delivery"):
        grounds_type = str(payload.get("grounds_type") or "").strip()
        if grounds_type == "time_passed":
            return False, "reach_out hard-refuses 'time_passed' as sole grounds"
        if not str(payload.get("grounds_summary") or "").strip():
            return False, "reach_out requires non-empty 'grounds_summary'"
        if not str(payload.get("message") or "").strip():
            return False, "reach_out requires non-empty 'message'"
        return True, ""

    if clean_sink == "reading_log":
        if not str(payload.get("url") or "").strip():
            return False, "reading_log requires non-empty 'url'"
        if not str(payload.get("title") or "").strip():
            return False, "reading_log requires non-empty 'title'"
        return True, ""

    if clean_sink in ("flagged_change_response", "denied_draft_response"):
        if not str(payload.get("decision") or "").strip():
            return False, f"{clean_sink} requires non-empty 'decision'"
        note_val = str(payload.get("companion_note") or "").strip()
        if not note_val and clean_sink == "flagged_change_response":
            note_val = str(payload.get("azoth_note") or "").strip()
        if not note_val:
            return False, f"{clean_sink} requires non-empty 'companion_note'"
        return True, ""

    if clean_sink in (
        "memory_vectors",
        "dream_endorsement_queue",
        "mailbox_outbox",
        "housemate_people_notes",
        "nightmares_sandbox_report",
        "discord_doorway_state",
        "discord_porch_summary_proposal",
        "discord_knock_seed",
        "discord_memory_proposal",
        "discord_proposal_audit",
        "discord_attachment_description",
        "discord_people_proposal",
    ):
        if not payload:
            return False, f"{clean_sink} requires a non-empty payload object"
        return True, ""

    return False, f"no dry-run validator registered for sink {clean_sink!r}"


# ---------------------------------------------------------------------------
# Dated durable `trusted_for_reflection` opt-in store (H3 reflection quarantine)
# ---------------------------------------------------------------------------


def resolve_trusted_reflection_optins_path(
    optins_path: str | Path | None = None,
) -> Path:
    if optins_path is not None:
        return Path(optins_path)
    return get_data_dir() / TRUSTED_REFLECTION_OPTINS_FILENAME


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


def _load_optins_store(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"accounts": {}}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"accounts": {}}
    if not isinstance(raw, dict) or not isinstance(raw.get("accounts"), dict):
        return {"accounts": {}}
    return {"accounts": dict(raw["accounts"])}


def is_account_trusted_for_reflection(
    username: str,
    *,
    optins_path: str | Path | None = None,
) -> bool:
    """Return True only if `username` has an active durable `trusted_for_reflection` opt-in."""
    clean = (username or "").strip().lower()
    if not clean or not _USERNAME_RE.fullmatch(clean):
        return False
    store = _load_optins_store(resolve_trusted_reflection_optins_path(optins_path))
    entry = store["accounts"].get(clean)
    return isinstance(entry, dict) and entry.get("trusted") is True


def set_account_trusted_for_reflection(
    username: str,
    *,
    trusted: bool,
    note: str = "",
    optins_path: str | Path | None = None,
    changelog_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Grant or revoke dated `trusted_for_reflection` opt-in and record a `[SYSTEM CHANGELOG]` event."""
    clean = (username or "").strip().lower()
    if not clean or not _USERNAME_RE.fullmatch(clean):
        raise ValueError(f"invalid username for reflection trust opt-in: {username!r}")
    if not isinstance(trusted, bool):
        raise ValueError("'trusted' must be a boolean")

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    clean_note = (note or "").strip()

    path = resolve_trusted_reflection_optins_path(optins_path)
    store = _load_optins_store(path)
    existing = store["accounts"].get(clean)
    history = list(existing.get("history") or []) if isinstance(existing, dict) else []
    history.append(
        {
            "trusted": trusted,
            "timestamp_utc": ts_iso,
            "note": clean_note,
        }
    )
    record: dict[str, Any] = {
        "username": clean,
        "trusted": trusted,
        "updated_at_utc": ts_iso,
        "note": clean_note,
        "history": history,
    }
    store["accounts"][clean] = record
    _atomic_write_json(path, store)

    verb = "granted" if trusted else "revoked"
    ev_id = f"trust_reflection:{clean}:{verb}:{ts_dt.strftime('%Y%m%dT%H%M%SZ')}:{uuid.uuid4().hex[:6]}"
    details = [
        f"username=@{clean}",
        f"trusted_for_reflection={str(trusted).lower()}",
        f"effective_utc={ts_iso}",
    ]
    if clean_note:
        details.append(f"note={clean_note}")
    record_changelog_event(
        event_id=ev_id,
        source="config_change",
        title=f"trusted_for_reflection {verb} for @{clean}",
        details=details,
        changelog_path=changelog_path,
        now_utc=ts_dt,
    )
    return record
