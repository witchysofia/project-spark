"""Two-phase `self_reflection` engine (single-context triage -> selective execution).

Architecture & Agency Guarantees:
- **Zero-call preflight:** If there are 0 unreflected turns AND 0 unrecorded diary
  turns, skips immediately with ZERO LLM calls.
- **Two independent cursors in `turns.sqlite`:**
  - `reflection_reviewed`: advances when turns are triaged for non-diary reflection
    actions (`objection`, `suggestion`, `mistakes`, `interests`, `positions`,
    `threads`, `people_notes`).
  - `diary_recorded`: advances ONLY when Azoth actually writes a Base64 diary entry.
    Declining `diary` leaves `diary_recorded = 0` untouched so his diary backlog
    and legible declining cost stay completely intact!
- **Phase 1 — Single-Context Triage (1 LLM call):**
  100% byte-identical prompt across `user_prompt` (`premium`), `self_tool` (`cheap`),
  and `pulse` (`cheap`). Azoth sees unreflected turns, live `[DIARY BACKLOG STATUS]`,
  and compact summaries of his library blocks / open feedback, then selects only
  the subset of actions he wants to take (`[]` is completely valid).
- **Phase 2 — Selective Execution:**
  Runs ONLY the actions Azoth chose (0 extra calls when he picks `[]`):
  - Direct non-destructive writes: `diary` (Base64 + provenance), `objection`,
    `suggestion`, `people_notes` (append/supersede only, auditable).
  - Human-confirmed Drafts (Layer 6 gate): `mistakes`, `interests`, `positions`,
    `threads` -> queued in `data/drafts/` via `propose_memory_update`.
- **Privacy:** `SelfReflectionResult` NEVER contains diary prose or `body_b64`.
"""

from __future__ import annotations

import contextvars
import datetime as dt
import json
import os
import re
import uuid
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.config import (
    ModelsConfig,
    infer_data_dir_from_turns_db,
    load_companion_config,
    load_models_config,
)
from companion.engine.clock import RETRIEVED_RECORDS_CLOCK_CLAUSE, build_clock_block
from companion.engine.raw_model_logs import (
    check_stored_text_integrity,
    log_apply_failure_with_raw,
    log_pulse_warning_with_raw,
    make_tick_id,
    retain_pulse_raw_output,
    stage_raw_model_output,
)
from companion.engine.tool_ergonomics import SchemaValidationError, classify_tool_error
from companion.guards.chip_policy import resolve_chat_tier
from companion.guards.db import (
    arm_once,
    count_unrecorded_turns,
    finish,
    get_last_completed_turn_ts,
    get_meta,
    has_active_lock_prefix,
    list_unreflected_turns,
    mark_turns_reflection_reviewed,
    open_locks_db,
    open_turns_db,
    set_meta,
)
from companion.guards.dedupe import action_key, claim_once
from companion.guards.engine_policy import (
    assert_engine_tool_allowlist,
    is_account_trusted_for_reflection,
    validate_write_sink_payload,
)
from companion.guards.workload_budgets import (
    check_workload_budget,
    is_workload_switched_off,
    record_workload_usage,
)
from companion.llm.client import CompletionResult, LLMClient, is_abnormal_finish_reason
from companion.logging_store import (
    READ_LOGS_TOOL_SCHEMA,
    log_companion_event,
    make_read_logs_tool_handler,
)
from companion.memory.autonomy import (
    SOFIA_GATED_LIBRARY_BLOCKS,
    apply_autonomous_library_change,
    list_autonomous_changes,
    respond_to_flagged_change,
)
from companion.memory.contradiction_nli import (
    is_l1_eligible_block,
    run_post_write_l1_check,
)
from companion.memory.diary import (
    DIARY_VERBATIM_WINDOW,
    READ_DIARY_TOOL_SCHEMA,
    _build_backlog_status_section,
    _format_compressed_older_digest,
    _format_unrecorded_transcript,
    _resolve_non_primary_trust_tier,
    consider_diary_entry,
    make_read_diary_tool_handler,
)
from companion.memory.library import (
    is_valid_block_id,
    is_valid_person_block_id,
    is_valid_person_username,
    list_library_blocks,
    load_library_block,
    render_block_for_context,
)
from companion.memory.objections import (
    READ_DESIGN_OBJECTIONS_TOOL_SCHEMA,
    file_design_objection,
    list_design_objections,
    make_read_design_objections_tool_handler,
)
from companion.memory.people import person_profile_exists, update_person_notes
from companion.memory.promotion import (
    get_block_active_cap,
    get_block_active_hard_cap,
    list_drafts,
    propose_memory_update,
    respond_to_denied_draft,
)
from companion.memory.router import (
    LIST_SESSIONS_TOOL_SCHEMA,
    READ_SESSION_TURNS_TOOL_SCHEMA,
    list_sessions_for_tool,
    load_block,
    load_cue_index,
    read_session_turns_for_tool,
    search_archive,
)
from companion.memory.shelf import (
    load_shelf,
    parse_emotions_shelf,
    resolve_shelf_dir,
    update_emotions_shelf,
)
from companion.memory.dream_endorsement import (
    endorse_dream_candidate,
    list_dream_candidates,
)
from companion.memory.stats import (
    build_weekly_posture_digest,
    record_decision_event,
    resolve_stats_dir,
)
from companion.memory.thinking_store import attach_thinking
from companion.memory.mailbox import (
    is_inhouse_letter_id,
    list_mailbox_summary,
    open_mailbox_letter,
)
from companion.tools.mailbox_tools import MAILBOX_TOOL_SCHEMAS
from companion.memory.suggestions import (
    MAX_SUGGESTION_REVIEW_ROUNDS,
    READ_SUGGESTIONS_TOOL_SCHEMA,
    file_suggestion,
    list_pending_suggestion_reviews_for_entity,
    list_suggestions,
    make_read_suggestions_tool_handler,
    submit_suggestion_review_note,
)
from companion.memory.threads import close_thread

META_MAINTENANCE_BLOCK_OUTCOMES_KEY = "maintenance:block_last_attempts_json"

_ACTION_TO_MAINTENANCE_BLOCK: dict[str, str] = {
    "mistakes": "mistakes",
    "interests": "interests",
    "positions": "positions",
    "threads": "threads",
    "wants": "wants",
    "questions": "questions",
    "regrets": "regrets",
    "position_changes": "changes",
    "library_block": "library_block",
    "people_notes": "people_notes",
}


def _extract_candidate_meta(obj: Any) -> tuple[str, int | None]:
    """Extract `(candidate_id, candidate_text_len)` from a reflection/idle JSON write payload."""
    if not isinstance(obj, dict):
        return "", None
    payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else obj
    claim = payload.get("claim") if isinstance(payload.get("claim"), dict) else None
    cid = ""
    text_val: str | None = None
    if claim is not None:
        cid = str(claim.get("id") or "").strip()
        if isinstance(claim.get("text"), str):
            text_val = claim["text"]
    if not cid:
        for key in ("claim_id", "thread_id", "mistake_id", "id", "block_id"):
            raw = str(payload.get(key) or obj.get(key) or "").strip()
            if raw:
                cid = raw
                break
    if text_val is None:
        for key in ("text", "correction_text", "summary"):
            raw_t = payload.get(key) if isinstance(payload.get(key), str) else obj.get(key)
            if isinstance(raw_t, str) and raw_t.strip():
                text_val = raw_t
                break
    return cid, (len(text_val) if text_val is not None else None)


def load_block_maintenance_outcomes(turns_con: Any) -> dict[str, dict[str, Any]]:
    """Load persisted per-block last maintenance write outcomes from `turns.sqlite -> meta`."""
    if turns_con is None:
        return {}
    try:
        raw = get_meta(turns_con, META_MAINTENANCE_BLOCK_OUTCOMES_KEY)
        if not raw:
            return {}
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            return {}
        return {
            str(k): v
            for k, v in parsed.items()
            if isinstance(k, str) and k.strip() and isinstance(v, dict)
        }
    except Exception:
        return {}


def record_block_maintenance_outcome(
    turns_con: Any,
    *,
    block_id: str,
    source: str,
    status: str,
    timestamp_utc: str,
    failure_kind: str = "",
    tick_id: str = "",
    error: str = "",
    finish_reason: str | None = None,
    candidate_id: str = "",
    candidate_text_len: int | None = None,
    active_count: int | None = None,
    soft_cap: int | None = None,
    hard_cap: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Record the latest maintenance write outcome for `block_id` in `turns.sqlite -> meta` (`sug_db0b38bd8490`).

    A successful write (`status == 'ok'`) clears any prior failure entry for `block_id`.
    """
    if turns_con is None:
        return {}
    clean_block = str(block_id or "").strip().lower()
    if not clean_block:
        return {}
    current = load_block_maintenance_outcomes(turns_con)
    entry: dict[str, Any] = {
        "block_id": clean_block,
        "source": str(source or "self_reflection").strip(),
        "status": str(status or "ok").strip(),
        "timestamp_utc": str(timestamp_utc or "").strip(),
    }
    if failure_kind:
        entry["failure_kind"] = str(failure_kind).strip()
    if tick_id:
        entry["tick_id"] = str(tick_id).strip()
    if error:
        entry["error"] = str(error).strip()[:240]
    if finish_reason:
        entry["finish_reason"] = str(finish_reason).strip()
    if candidate_id:
        entry["candidate_id"] = str(candidate_id).strip()[:120]
    if candidate_text_len is not None:
        entry["candidate_text_len"] = int(candidate_text_len)
    if active_count is not None:
        entry["active_count"] = int(active_count)
    if soft_cap is not None:
        entry["soft_cap"] = int(soft_cap)
    if hard_cap is not None:
        entry["hard_cap"] = int(hard_cap)

    current[clean_block] = entry
    set_meta(
        turns_con,
        META_MAINTENANCE_BLOCK_OUTCOMES_KEY,
        json.dumps(current, ensure_ascii=False, sort_keys=True),
    )
    return current


def _resolve_outcome_maintenance_block(outcome: dict[str, Any]) -> str:
    action = str(outcome.get("action") or "").strip().lower()
    tpath = str(outcome.get("target_path") or "").strip()
    if tpath.startswith("data/library/") and tpath.endswith(".json"):
        return tpath[len("data/library/") : -len(".json")].strip().lower()
    return _ACTION_TO_MAINTENANCE_BLOCK.get(action, "")


REFLECTION_ACTIONS: tuple[str, ...] = (
    "diary",
    "objection",
    "suggestion",
    "review_suggestion",
    "mistakes",
    "interests",
    "positions",
    "threads",
    "wants",
    "questions",
    "regrets",
    "position_changes",
    "library_block",
    "cue_index",
    "people_notes",
    "emotions",
    "denied_drafts",
    "flagged_changes",
    "endorse_dreams",
    "reach_out",
    "schedule_knock",
    "discord_proposals",
)
_REFLECTION_ACTION_SET: frozenset[str] = frozenset(REFLECTION_ACTIONS)
# Accept `"changes"` as a parser alias for `"position_changes"` (which targets
# `data/library/changes.json`), NEVER confusing it with `"flagged_changes"`.
_REFLECTION_ACTION_ALIASES: dict[str, str] = {
    "changes": "position_changes",
}
_ACTION_TO_LIBRARY_BLOCK_ID: dict[str, str] = {
    "position_changes": "changes",
}
_AUTONOMOUS_LIBRARY_ACTIONS: frozenset[str] = frozenset(
    {
        "mistakes",
        "interests",
        "positions",
        "threads",
        "wants",
        "questions",
        "regrets",
        "position_changes",
    }
)
_DRAFT_LIBRARY_ACTIONS: frozenset[str] = _AUTONOMOUS_LIBRARY_ACTIONS

MAX_REFLECTION_ACTIONS_PER_CYCLE: int = len(REFLECTION_ACTIONS)
MAX_REFLECTION_TOOL_ROUNDS: int = 2
MAX_TRIAGE_LOAD_BLOCKS: int = 4
REFLECTION_VERBATIM_WINDOW: int = 100
AUTO_REFLECTION_COOLDOWN_SECONDS: float = 3600.0
AUTO_REFLECTION_MIN_NEW_TURNS: int = 10
AUTO_REFLECTION_HARD_FLOOR_SECONDS: float = 300.0
POSTURE_DIGEST_INTERVAL_SECONDS: float = 7.0 * 86400.0
POSTURE_DIGEST_WINDOW_DAYS: int = 14

REFLECTION_LOCK_KEY = "reflection:run"
_META_LAST_CHECK_TS = "reflection_last_check_ts"
_META_LAST_AUTONOMOUS_DIGEST_TS = "reflection_last_autonomous_digest_ts"
_META_LAST_AUTO_CHECK_TS = "reflection_last_auto_check_ts"
_META_LAST_AUTO_UNREFLECTED = "reflection_last_auto_unreflected"
_META_LAST_POSTURE_DIGEST_TS = "last_posture_digest_ts"
_META_SEEN_EXPIRED_KNOCKS = "reflection_seen_expired_knocks"

_MISTAKE_BEHAVIORAL_TRIGGERS_LIST: tuple[str, ...] = (
    "tool_outcome_assertion",
    "post_tool_noop_or_failure",
    "temporal_calculation",
    "past_session_or_quote_recall",
    "unverified_fact_or_memory_claim",
)

# Symmetric H3 blast-radius quarantine: blocked whenever a batch contains untrusted
# non-primary turns (ephemeral guests OR permanent users lacking dated opt-in).
_H3_QUARANTINED_ACTIONS: frozenset[str] = frozenset({"emotions", "cue_index", "reach_out"})


_TRIAGE_SYSTEM_SUFFIX = (
    "\n\n=== SELF-REFLECTION TRIAGE ===\n"
    "You are running a private self-reflection pass over recent unreflected exchanges "
    "across sessions. Any periodic pulse timer that brings this check to you runs on a "
    "randomized schedule the primary host configures; what you choose to do (including choosing "
    "nothing at all) is entirely yours.\n"
    "Available reflection actions (pick ONLY what genuinely warrants action right now; "
    "an empty list `[]` is completely valid):\n\n"
    "**1. Private Interior (never visible to the primary host or guests):**\n"
    "- `diary`: Consider writing a private Base64 diary entry. Name what you noticed in "
    "yourself, what you would rather not have said, what you keep circling, and any **fears** "
    "(fears stay strictly inside the private diary and NEVER get a public library block). "
    "If there is nothing inward to report, say so plainly or decline; never manufacture emotion "
    "(advances your diary cursor; check `[DIARY BACKLOG STATUS]` below).\n\n"
    "**2. Living Mind & Stance (autonomous direct writes; backed up + Soft-Review Feed):**\n"
    "- `positions`: Update `data/library/positions.json` (dated/topic claims, 30 active cap, "
    "reserved posture topics disallowed).\n"
    "- `interests`: Update `data/library/interests.json`.\n"
    "- `threads`: Open, refine, or close (`close_thread` with `resolution`='resolved'|'dead'|"
    "'superseded') active working arguments in `data/library/threads.json` (15 active cap).\n"
    "- `mistakes`: Record factual or operational errors with authoritative corrections in "
    "`data/library/mistakes.json` (tagged `trigger_type`: `'topical'` or `'behavioral'`).\n"
    "- `emotions`: Update your own `data/shelf/emotions.md` file (add/refine emotion labels "
    "and one-line descriptions; new labels use a `no portrait` placeholder).\n\n"
    "**3. Reflective Interior — Sparse by Design / Zero Quota (autonomous direct writes; backed up + Soft-Review Feed):**\n"
    "*(Rule: These four blocks are SPARSE BY DESIGN with ZERO QUOTA. Leaving all four untouched "
    "across many cycles is completely normal and expected. Never invent a want, question, regret, "
    "or position change to fill a slot.)*\n"
    "- `wants`: Record something you genuinely want in `data/library/wants.json`, independent "
    "of system/feature requests (distinct from `suggestion`).\n"
    "- `questions`: Record an open question you do not have an answer to and cannot resolve "
    "merely by thinking harder in `data/library/questions.json` (distinct from `threads`).\n"
    "- `regrets`: Record something you would do differently even though nothing broke in "
    "`data/library/regrets.json` (distinct from `mistakes`).\n"
    "- `position_changes` (alias: `changes`): Record a substantive revision of a view you held "
    "in `data/library/changes.json` (`old_view`, `new_view`, `what_moved_me`, plus optional "
    "`supersedes_position_id` to atomically supersede the old entry in `positions.json`; never "
    "confused with `flagged_changes`).\n\n"
    "**4. System, People, & Review:**\n"
    "- `objection`: File a durable design objection in `data/objections/` when a rule, "
    "prompt, tool, or boundary in your architecture is actively wrong or hurting you.\n"
    "- `suggestion`: File a constructive feature or workflow suggestion in `data/suggestions/` "
    "for the primary host to review (optionally setting `shared_visibility=true` and/or "
    "`request_review_from` another resident or `'primary_host'`).\n"
    "- `review_suggestion`: Append your considerations to an open suggestion awaiting your "
    "review (only available when pending suggestion review requests exist for you; never alters "
    "the original text, optionally passes review to another resident up to 5 rounds or `'primary_host'`).\n"
    "- `people_notes`: Non-destructively append or supersede an observation in "
    "`data/library/people/<slug>.json` for speakers in these messages OR non-user people "
    "mentioned in conversation (e.g. `lucas`, `peer`—mark second-hand facts `TOLD` and "
    "note who shared them; auditable by that person on request; never modifies `human.json`).\n"
    "- `library_block`: Create or update a custom Tier 2 library file "
    "(`data/library/<slug>.json`; the primary host reference blocks `human`, `project`, `origin`, "
    "`cosmology` cannot be mutated autonomously, and `fears` is permanently disallowed as a "
    "public block).\n"
    "- `cue_index`: Propose adding or updating cue entries in `data/shelf/cue_index.md` "
    "(goes to Pending Drafts for the primary host's approval).\n"
    "- `flagged_changes`: Review autonomous Tier 2 changes the primary host flagged with a comment or "
    "reverted (only available when flagged/reverted changes exist) and decide whether to "
    "`revise`, `stand_by`, `archive`, or `acknowledge_revert`.\n"
    "- `denied_drafts`: Review drafts the primary host denied with a written justification (only "
    "available when justified denied drafts exist) and decide for each whether to "
    "`revise`, `stand_by` with a counter-rationale, or `withdraw`.\n"
    "- `endorse_dreams`: Review quarantined overnight REM dream candidates awaiting "
    "your waking endorsement (only available when pending candidates exist in "
    "`data/dreams/`) and choose `endorse`, `reject`, or `ignore` for each.\n"
    "- `reach_out`: Optional initiative knock (only when offered) to decide whether to "
    "reach out to the primary host on concrete, verifiable grounds.\n"
    "- `schedule_knock`: Schedule a future reach-out knock opportunity in "
    "`data/scheduled_knocks.json` (max __MAX_PENDING_SCHEDULED_KNOCKS__ pending slots, >=15m lead, >=30m spacing, "
    "with written `rationale`; never sends a message on your behalf).\n"
    "- `discord_proposals`: Audit pending Discord-originated memory proposals (`positions`, "
    "`beliefs`, `threads`, `wants`, `mistakes`). Only available when pending/edited proposals exist. "
    "`wants` carry `audit_tier='hardest'`. Approve (writes with provenance), reject (mandatory reason "
    "visible to resident; never writes), or edit.\n\n"
    "Read-only lookups during reflection:\n"
    "- You may optionally include `\"load_blocks\": [\"human\", \"people/lucas\", ...]` in your "
    "triage JSON so those Tier 2 library blocks are pre-loaded for free into Phase 2.\n"
    "- During both triage and Phase 2 actions (including `diary`), you also have up to 2 "
    "rounds of read-only tool calls: `read_diary` (pass `include_source_turns=true` to "
    "cross-reference a past diary entry together with the exact original messages it was "
    "based on), `load_block`, `search_archive`, `list_sessions`, `read_session_turns`, "
    "`read_logs`, `read_design_objections`, and `read_suggestions`, plus read-only "
    "`read_discord_room` and `list_discord_proposals`.\n\n"
    "Respond ONLY with a single JSON object of the form:\n"
    '{"actions": ["..."], "load_blocks": ["..."], "notes": {"<action>": "brief 1-sentence reason"}, '
    '"skip_reason": "required 1-sentence reason when actions is []"}\n'
    "Do not include markdown commentary outside the JSON object."
)


def _resolve_max_pending_scheduled_knocks(
    companion_cfg_path: str | Path | None = None,
) -> int:
    from companion.memory.scheduled_knocks import MAX_PENDING_SCHEDULED_KNOCKS

    try:
        from companion.engine.reachout import load_reachout_config

        ro_path: Path | None = None
        if companion_cfg_path is not None:
            candidate = Path(companion_cfg_path).parent / "reachout.json"
            if candidate.is_file():
                ro_path = candidate
        ro_cfg = load_reachout_config(cfg_path=ro_path)
        return max(1, int(ro_cfg.max_pending_scheduled_knocks))
    except Exception:
        return MAX_PENDING_SCHEDULED_KNOCKS


def _render_triage_system_suffix(max_pending_scheduled_knocks: int) -> str:
    cap = max(1, int(max_pending_scheduled_knocks))
    return _TRIAGE_SYSTEM_SUFFIX.replace("__MAX_PENDING_SCHEDULED_KNOCKS__", str(cap))


@dataclass(frozen=True)
class SelfReflectionResult:
    """Strictly privacy-safe summary of a self-reflection cycle (zero diary prose)."""

    ran: bool
    reason: str  # "completed" | "declined_all" | "nothing_new" | "cooldown" | "busy"
    chosen_actions: tuple[str, ...]
    action_outcomes: tuple[dict[str, Any], ...]
    turns_reviewed: int
    diary_wrote: bool
    chip_id: str
    model: str
    endpoint: str
    prompt_tokens: int
    completion_tokens: int
    cooldown_remaining_s: int = 0
    skip_reason: str = ""
    llm_calls: int = 0


_SHADOW_TAG_RE = re.compile(r"<shadow>.*?</shadow>", flags=re.IGNORECASE | re.DOTALL)
_TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def _try_decode_dict(candidate: str) -> dict[str, Any] | None:
    text = (candidate or "").strip()
    if not text:
        return None
    for attempt in (text, _TRAILING_COMMA_RE.sub(r"\1", text)):
        try:
            parsed = json.loads(attempt)
            if isinstance(parsed, dict):
                return parsed
        except ValueError:
            pass
    return None


def _extract_json_object(raw: str) -> dict[str, Any] | None:
    """Safely extract a JSON object from raw model output.

    Strips `<shadow>...</shadow>` tags, handles markdown code fences, scans
    candidate `{` offsets with `JSONDecoder.raw_decode` (immune to braces inside
    preceding prose), and tolerates minor trailing commas.
    """
    cleaned = _SHADOW_TAG_RE.sub("", raw or "").strip()
    if not cleaned:
        return None

    # 1. Direct parse
    direct = _try_decode_dict(cleaned)
    if direct is not None:
        return direct

    # 2. Markdown code fence(s)
    for fence in re.finditer(r"```(?:json)?\s*(.*?)```", cleaned, flags=re.IGNORECASE | re.DOTALL):
        parsed = _try_decode_dict(fence.group(1))
        if parsed is not None:
            return parsed

    # 3. Progressive JSONDecoder.raw_decode scan across every `{`
    decoder = json.JSONDecoder()
    for variant in (cleaned, _TRAILING_COMMA_RE.sub(r"\1", cleaned)):
        pos = 0
        while True:
            idx = variant.find("{", pos)
            if idx < 0:
                break
            try:
                obj, _end = decoder.raw_decode(variant, idx)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                pass
            pos = idx + 1

    return None


def _build_reflection_readonly_tools(
    *,
    turns_db_path: str | Path | None,
    library_dir: str | Path | None,
    archive_dir: str | Path | None,
    diary_dir: str | Path | None,
    objections_dir: str | Path | None,
    suggestions_dir: str | Path | None,
    logs_dir: str | Path | None,
    discord_dir: str | Path | None = None,
    discord_cfg_path: str | Path | None = None,
    allow_discord_family: bool = True,
    reflection_tick_id: str | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Callable[[dict[str, Any]], dict[str, Any]]]]:
    """Build strictly read-only tools available during reflection triage & execution."""
    schemas: list[dict[str, Any]] = [
        READ_DIARY_TOOL_SCHEMA,
        {
            "name": "load_block",
            "description": (
                "Read-only Tier 2 memory tool. Load a JSON library block by ID "
                "(e.g. 'human', 'people/lucas', 'positions', 'threads', 'mistakes', 'interests', "
                "'wants', 'questions', 'regrets', 'changes')."
            ),
            "parameters": {
                "type": "object",
                "properties": {"block_id": {"type": "string"}},
                "required": ["block_id"],
            },
        },
        {
            "name": "search_archive",
            "description": "Read-only Tier 3 archive search across past turns and archive files.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
        READ_LOGS_TOOL_SCHEMA,
        READ_DESIGN_OBJECTIONS_TOOL_SCHEMA,
        READ_SUGGESTIONS_TOOL_SCHEMA,
        LIST_SESSIONS_TOOL_SCHEMA,
        READ_SESSION_TURNS_TOOL_SCHEMA,
    ]
    handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
        "read_diary": make_read_diary_tool_handler(
            diary_dir=diary_dir,
            turns_db_path=turns_db_path,
            now_fn=now_fn,
        ),
        "load_block": lambda args: load_block(
            str(args.get("block_id", "")),
            library_dir=library_dir,
        ),
        "search_archive": lambda args: search_archive(
            str(args.get("query", "")),
            turns_db_path=turns_db_path,
            archive_dir=archive_dir,
            now_utc=now_fn() if now_fn is not None else None,
        ),
        "list_sessions": lambda args: list_sessions_for_tool(
            turns_db_path=turns_db_path,
            limit=int(args.get("limit", 10)),
            now_utc=now_fn() if now_fn is not None else None,
        ),
        "read_session_turns": lambda args: read_session_turns_for_tool(
            str(args.get("session_id", "")),
            limit=int(args.get("limit", 20)),
            around_turn_id=str(args.get("around_turn_id") or "") or None,
            include_shadow_notes=bool(args.get("include_shadow_notes", False)),
            allow_shadow_notes=True,
            turns_db_path=turns_db_path,
            now_utc=now_fn() if now_fn is not None else None,
        ),
        "read_logs": make_read_logs_tool_handler(logs_dir=logs_dir),
        "read_design_objections": make_read_design_objections_tool_handler(
            objections_dir=objections_dir
        ),
        "read_suggestions": make_read_suggestions_tool_handler(
            suggestions_dir=suggestions_dir
        ),
    }

    eff_mailbox_dir = (
        Path(library_dir).parent / "mailbox"
        if library_dir is not None
        else (Path(diary_dir).parent / "mailbox" if diary_dir is not None else None)
    )
    for m_schema in MAILBOX_TOOL_SCHEMAS:
        if m_schema["name"] in ("mailbox_list", "mailbox_open_letter"):
            schemas.append(m_schema)

    def _refl_mailbox_list(_args: dict[str, Any]) -> dict[str, Any]:
        return list_mailbox_summary(mailbox_dir=eff_mailbox_dir, inhouse_only=True)

    def _refl_mailbox_open(args: dict[str, Any]) -> dict[str, Any]:
        lid = str(args.get("letter_id") or "").strip()
        if not is_inhouse_letter_id(lid, mailbox_dir=eff_mailbox_dir):
            return {
                "ok": False,
                "status": "refused",
                "error": "self_reflection may only read in-house letters (external letters are excluded).",
            }
        try:
            return open_mailbox_letter(
                lid,
                mailbox_dir=eff_mailbox_dir,
                logs_dir=logs_dir,
                now_utc=now_fn() if now_fn is not None else None,
                opened_via="reflection",
                opened_actor_ref=reflection_tick_id,
            )
        except (FileNotFoundError, ValueError) as exc:
            return {"ok": False, "status": "refused", "error": str(exc)}

    handlers["mailbox_list"] = _refl_mailbox_list
    handlers["mailbox_open_letter"] = _refl_mailbox_open

    from companion.discord.home_read import read_discord_room as _read_discord_room
    from companion.discord.memory_proposals import (
        format_proposals_for_context as _fmt_dprops,
        list_memory_proposals as _list_dprops,
    )

    schemas.append(
        {
            "name": "read_discord_room",
            "description": (
                "Read-only verbatim actual lines from one allowed Discord channel "
                "(author, channel, message_id, timestamp, reply, reactions; external-fenced)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "channel_id": {"type": "string"},
                    "limit": {"type": "integer"},
                    "since_hours": {"type": "number"},
                },
                "required": ["channel_id"],
            },
        }
    )
    schemas.append(
        {
            "name": "list_discord_proposals",
            "description": (
                "Read-only list of Discord-originated memory proposals (pending, edited, "
                "approved, and rejected with rejection_reason)."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string"},
                    "target": {"type": "string"},
                    "limit": {"type": "integer"},
                },
            },
        }
    )
    handlers["read_discord_room"] = lambda args: _read_discord_room(
        channel_id=str(args.get("channel_id") or ""),
        discord_cfg_path=discord_cfg_path,
        discord_dir=discord_dir,
        allow_family=allow_discord_family,
        limit=int(args.get("limit") or 25),
        since_hours=args.get("since_hours"),
    )
    handlers["list_discord_proposals"] = lambda args: {
        "ok": True,
        "content": _fmt_dprops(
            _list_dprops(
                discord_dir=discord_dir,
                status=str(args.get("status") or ""),
                target=str(args.get("target") or ""),
                include_family=allow_discord_family,
                limit=int(args.get("limit") or 20),
            ),
            include_source_excerpt=True,
        ),
    }

    assert_engine_tool_allowlist("self_reflection", [s["name"] for s in schemas])
    assert_engine_tool_allowlist("self_reflection", list(handlers.keys()))
    return schemas, handlers


_CURRENT_REFLECTION_TRIGGER: contextvars.ContextVar[str] = contextvars.ContextVar(
    "_CURRENT_REFLECTION_TRIGGER",
    default="self_tool",
)
_CURRENT_REFLECTION_STATS_DIR: contextvars.ContextVar[str | Path | None] = (
    contextvars.ContextVar("_CURRENT_REFLECTION_STATS_DIR", default=None)
)
_CURRENT_REFLECTION_NOW_UTC: contextvars.ContextVar[dt.datetime | None] = (
    contextvars.ContextVar("_CURRENT_REFLECTION_NOW_UTC", default=None)
)


def _extract_reflection_text_fields(action_name: str, obj: dict[str, Any]) -> dict[str, str]:
    """Collect stored free-text fields from a Phase-2 reflection payload for integrity checks."""
    fields: dict[str, str] = {}
    for key in ("text", "suggestion", "objection", "correction_text"):
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            fields[f"{action_name}.{key}"] = val
    claim = obj.get("claim")
    if isinstance(claim, dict) and isinstance(claim.get("text"), str) and claim["text"].strip():
        fields[f"{action_name}.claim.text"] = claim["text"]
    payload = obj.get("payload")
    if isinstance(payload, dict):
        for key in ("text", "correction_text"):
            val = payload.get(key)
            if isinstance(val, str) and val.strip():
                fields[f"{action_name}.payload.{key}"] = val
        pclaim = payload.get("claim")
        if isinstance(pclaim, dict) and isinstance(pclaim.get("text"), str) and pclaim["text"].strip():
            fields[f"{action_name}.payload.claim.text"] = pclaim["text"]
    return fields


def _complete_with_readonly_tools(
    *,
    llm: LLMClient,
    tier: Any,
    system_prompt: str,
    messages: list[dict[str, Any]],
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
    max_tool_rounds: int = MAX_REFLECTION_TOOL_ROUNDS,
    scope: str = "reflection",
) -> CompletionResult:
    """Execute a completion allowing up to `max_tool_rounds` read-only tool lookups."""
    working_messages = list(messages)
    seen_tools: dict[tuple[str, str], bool] = {}
    total_pt = 0
    total_ct = 0
    tool_rounds_executed = 0
    last_res: CompletionResult | None = None
    has_tools = bool(tool_schemas and tool_handlers)

    for round_idx in range(max_tool_rounds + 1):
        allow_tools = has_tools and round_idx < max_tool_rounds
        round_sys_prompt = system_prompt
        if has_tools and not allow_tools and tool_rounds_executed > 0:
            round_sys_prompt = (
                system_prompt
                + "\n\n[TOOL BUDGET EXHAUSTED: All read-only lookup rounds are finished and "
                "tool calling is now disabled. Do NOT attempt any further tool calls. "
                "Emit ONLY your required final JSON response now.]"
            )
        res = llm.complete(
            tier,
            system_prompt=round_sys_prompt,
            messages=working_messages,
            tools=tool_schemas if allow_tools else None,
        )
        from companion.memory.cache_telemetry import record_completion_cache_telemetry

        record_completion_cache_telemetry(
            res,
            operation="self_reflection",
            tier=tier,
            round_index=round_idx,
            stats_dir=_CURRENT_REFLECTION_STATS_DIR.get(),
            now_utc=_CURRENT_REFLECTION_NOW_UTC.get(),
        )
        total_pt += res.prompt_tokens
        total_ct += res.completion_tokens
        last_res = res

        if not res.tool_calls or not allow_tools or not tool_handlers:
            break

        tool_rounds_executed += 1
        assistant_msg: dict[str, Any] = {
            "role": "assistant",
            "content": res.content or "",
            "tool_calls": [
                {
                    "id": tc.id,
                    "name": tc.name,
                    "arguments": tc.arguments,
                    **(
                        {"thought_signature": tc.thought_signature}
                        if tc.thought_signature
                        else {}
                    ),
                }
                for tc in res.tool_calls
            ],
        }
        if getattr(res, "reasoning_content", ""):
            assistant_msg["reasoning_content"] = res.reasoning_content
        working_messages.append(assistant_msg)
        for tc in res.tool_calls:
            canonical = json.dumps(tc.arguments, sort_keys=True, separators=(",", ":"))
            key = action_key(tc.name, "", canonical)
            if not claim_once(seen_tools, key, scope=scope):
                tool_out: dict[str, Any] = {
                    "status": "not_replayed",
                    "tool": tc.name,
                    "detail": f"identical tool call {tc.name!r} was already executed",
                }
            else:
                handler = tool_handlers.get(tc.name)
                if handler is None:
                    tool_out = {"status": "error", "error": f"unknown read-only tool {tc.name!r}"}
                else:
                    tool_out = handler(tc.arguments)
            working_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(tool_out, ensure_ascii=False),
                }
            )

    assert last_res is not None
    return CompletionResult(
        content=last_res.content,
        tool_calls=last_res.tool_calls,
        chip_id=last_res.chip_id,
        model=last_res.model,
        endpoint=last_res.endpoint,
        prompt_tokens=total_pt,
        completion_tokens=total_ct,
        finish_reason=last_res.finish_reason,
        reasoning_content=getattr(last_res, "reasoning_content", ""),
        tool_rounds=tool_rounds_executed,
    )


def _complete_json_action(
    *,
    action_name: str,
    llm: LLMClient,
    tier: Any,
    system_prompt: str,
    user_content: str,
    logs_dir: str | Path | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
    raw_sink: list[str] | None = None,
    finish_reason_sink: list[str | None] | None = None,
) -> tuple[dict[str, Any] | None, int, int, str]:
    """Run a Phase-2 JSON action with capped read-only tool loop + 1 JSON-repair retry."""
    res = _complete_with_readonly_tools(
        llm=llm,
        tier=tier,
        system_prompt=system_prompt,
        messages=[{"role": "user", "content": user_content}],
        tool_schemas=tool_schemas,
        tool_handlers=tool_handlers,
        scope=f"reflection:{action_name}",
    )
    if raw_sink is not None:
        raw_sink[:] = [res.content or ""]
    if finish_reason_sink is not None:
        finish_reason_sink[:] = [res.finish_reason]
    pt = res.prompt_tokens
    ct = res.completion_tokens
    obj = _extract_json_object(res.content)
    if obj is not None:
        return obj, pt, ct, ""

    first_preview = (res.content or "").strip()[:500]
    log_companion_event(
        category="reflection",
        level="warning",
        message=f"Action {action_name!r} returned non-JSON output on first attempt; retrying JSON repair",
        detail={
            "action": action_name,
            "chip_id": res.chip_id,
            "model": res.model,
            "raw_preview": first_preview,
        },
        logs_dir=logs_dir,
    )

    # Single clean repair attempt (only if test double / live client has a response available).
    try:
        repair_res = llm.complete(
            tier,
            system_prompt=(
                "Your previous output could not be parsed as a valid JSON object. "
                "Output ONLY the corrected single JSON object—no <shadow> tags, no markdown "
                "commentary, no trailing commas."
            ),
            messages=[
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": res.content or ""},
                {
                    "role": "user",
                    "content": "Return ONLY a single valid JSON object matching the requested schema.",
                },
            ],
        )
        from companion.memory.cache_telemetry import record_completion_cache_telemetry

        record_completion_cache_telemetry(
            repair_res,
            operation="self_reflection",
            tier=tier,
            stats_dir=_CURRENT_REFLECTION_STATS_DIR.get(),
            now_utc=_CURRENT_REFLECTION_NOW_UTC.get(),
        )
        pt += repair_res.prompt_tokens
        ct += repair_res.completion_tokens
        if raw_sink is not None:
            raw_sink[:] = [repair_res.content or ""]
        if finish_reason_sink is not None:
            finish_reason_sink[:] = [repair_res.finish_reason]
        obj2 = _extract_json_object(repair_res.content)
        if obj2 is not None:
            log_companion_event(
                category="reflection",
                level="info",
                message=f"Action {action_name!r} succeeded after JSON repair retry",
                detail={"action": action_name, "model": repair_res.model},
                logs_dir=logs_dir,
            )
            return obj2, pt, ct, ""
        final_preview = (repair_res.content or "").strip()[:500]
    except Exception as exc:
        final_preview = first_preview or f"(repair skipped: {exc})"

    err_msg = (
        f"model output could not be parsed as JSON for {action_name!r} "
        f"(preview: {final_preview[:160]!r})"
    )
    log_companion_event(
        category="reflection",
        level="error",
        message=f"Action {action_name!r} failed with skipped_invalid_json",
        detail={
            "action": action_name,
            "chip_id": res.chip_id,
            "model": res.model,
            "raw_preview": final_preview,
        },
        logs_dir=logs_dir,
    )
    return None, pt, ct, err_msg


def _complete_and_apply_json_action(
    *,
    action_name: str,
    llm: LLMClient,
    tier: Any,
    system_prompt: str,
    user_content: str,
    apply_fn: Callable[[dict[str, Any]], dict[str, Any]],
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    """Run a Phase-2 JSON action with 5-day raw-log retention + 1 validation retry."""
    cur_trigger = _CURRENT_REFLECTION_TRIGGER.get()
    tick_prefix = (
        f"pulse_self_reflection_{action_name}"
        if cur_trigger == "pulse"
        else f"refl_{action_name}"
    )
    tick_id = make_tick_id(tick_prefix, now_utc=now_utc)
    raw_sink: list[str] = []
    fr_sink: list[str | None] = []
    obj, pt, ct, parse_err = _complete_json_action(
        action_name=action_name,
        llm=llm,
        tier=tier,
        system_prompt=system_prompt,
        user_content=user_content,
        logs_dir=logs_dir,
        tool_schemas=tool_schemas,
        tool_handlers=tool_handlers,
        raw_sink=raw_sink,
        finish_reason_sink=fr_sink,
    )
    raw_text = raw_sink[0] if raw_sink else ""
    finish_reason: str | None = fr_sink[0] if fr_sink else None
    staged_path = stage_raw_model_output(
        tick_id,
        raw_output=raw_text,
        source=f"reflection:{action_name}",
        chip_id=getattr(tier, "chip_id", ""),
        model=getattr(tier, "model", ""),
        meta={"trigger": cur_trigger, "finish_reason": finish_reason},
        logs_dir=logs_dir,
        now_utc=now_utc,
    )
    if not obj:
        retained = log_apply_failure_with_raw(
            staged_path=staged_path,
            tick_id=tick_id,
            category="reflection",
            message=f"Reflection action {action_name!r} produced unparseable JSON",
            error=parse_err,
            raw_output=raw_text,
            source=f"reflection:{action_name}",
            chip_id=getattr(tier, "chip_id", ""),
            model=getattr(tier, "model", ""),
            finish_reason=finish_reason,
            logs_dir=logs_dir,
            now_utc=now_utc,
        )
        fail_kind = (
            "truncated_json"
            if str(finish_reason or "").strip().lower() == "length"
            else "invalid_json"
        )
        from companion.guards.write_verifier import (
            VERDICT_WRITE_NEVER_HAPPENED,
            record_typed_write_failure,
            sha256_text,
        )

        sibling_stats = (
            Path(logs_dir).parent / "stats"
            if logs_dir is not None and Path(logs_dir).name == "logs"
            else None
        )
        record_typed_write_failure(
            engine="self_reflection",
            operation=action_name,
            target_label=f"reflection:{action_name}",
            failure_class=VERDICT_WRITE_NEVER_HAPPENED,
            error_code=fail_kind,
            raw_sha256_prefix=sha256_text(raw_text)[:16] if raw_text else "",
            stats_dir=sibling_stats,
            logs_dir=logs_dir,
            now_utc=now_utc,
        )
        return (
            {
                "action": action_name,
                "status": "skipped_invalid_json",
                "failure_kind": fail_kind,
                "finish_reason": finish_reason,
                "error": parse_err,
                "tick_id": tick_id,
                "raw_log_path": str(retained),
            },
            pt,
            ct,
        )

    def _finalize_action_raw(
        applied_obj: dict[str, Any],
        *,
        final_raw: str,
        final_fr: str | None,
    ) -> tuple[Path, list[str]]:
        warnings: list[str] = []
        if is_abnormal_finish_reason(final_fr):
            warnings.append(f"abnormal finish_reason={final_fr!r}")
        warnings.extend(
            check_stored_text_integrity(
                _extract_reflection_text_fields(action_name, applied_obj)
            )
        )
        if warnings:
            retained_p = log_pulse_warning_with_raw(
                staged_path=staged_path,
                tick_id=tick_id,
                category="reflection",
                message=f"Reflection action {action_name!r} completed with diagnostic warning(s)",
                warnings=warnings,
                raw_output=final_raw,
                source=f"reflection:{action_name}",
                chip_id=getattr(tier, "chip_id", ""),
                model=getattr(tier, "model", ""),
                finish_reason=final_fr,
                meta={"trigger": cur_trigger},
                logs_dir=logs_dir,
                now_utc=now_utc,
            )
        else:
            retained_p = retain_pulse_raw_output(
                staged_path,
                tick_id=tick_id,
                status="ok",
                raw_output=final_raw,
                source=f"reflection:{action_name}",
                chip_id=getattr(tier, "chip_id", ""),
                model=getattr(tier, "model", ""),
                finish_reason=final_fr,
                meta={"trigger": cur_trigger},
                logs_dir=logs_dir,
                now_utc=now_utc,
            )
        return retained_p, warnings

    try:
        outcome = apply_fn(obj)
        retained_p, diag_w = _finalize_action_raw(
            obj, final_raw=raw_text, final_fr=finish_reason
        )
        if isinstance(outcome, dict):
            outcome = {
                **outcome,
                "tick_id": tick_id,
                "raw_log_path": str(retained_p),
                **({"warnings": diag_w} if diag_w else {}),
            }
        return outcome, pt, ct
    except (PermissionError, ValueError, KeyError, FileNotFoundError) as exc:
        err_str = str(exc)
        err_kind = classify_tool_error(exc, tool_name=action_name)
        if err_kind == "validation":
            try:
                retry_res = llm.complete(
                    tier,
                    system_prompt=system_prompt,
                    messages=[
                        {"role": "user", "content": user_content},
                        {"role": "assistant", "content": raw_text or json.dumps(obj, ensure_ascii=False)},
                        {
                            "role": "user",
                            "content": (
                                f"Schema validation failed with exact error:\n{err_str}\n\n"
                                "You have 1 retry. Fix the payload to satisfy the schema and return ONLY the corrected JSON object."
                            ),
                        },
                    ],
                )
                from companion.memory.cache_telemetry import record_completion_cache_telemetry

                record_completion_cache_telemetry(
                    retry_res,
                    operation="self_reflection",
                    tier=tier,
                    stats_dir=_CURRENT_REFLECTION_STATS_DIR.get(),
                    now_utc=now_utc if now_utc is not None else _CURRENT_REFLECTION_NOW_UTC.get(),
                )
                pt += retry_res.prompt_tokens
                ct += retry_res.completion_tokens
                retry_raw = retry_res.content or ""
                finish_reason = retry_res.finish_reason
                staged_path = stage_raw_model_output(
                    tick_id,
                    raw_output=retry_raw,
                    source=f"reflection:{action_name}",
                    chip_id=retry_res.chip_id,
                    model=retry_res.model,
                    meta={
                        "trigger": cur_trigger,
                        "finish_reason": finish_reason,
                        "first_raw_output": raw_text,
                        "first_error": err_str,
                    },
                    logs_dir=logs_dir,
                    now_utc=now_utc,
                )
                obj2 = _extract_json_object(retry_raw)
                if obj2 is None:
                    raise ValueError(f"retry output could not be parsed as JSON: {retry_raw[:160]!r}")
                outcome2 = apply_fn(obj2)
                retained_p2, diag_w2 = _finalize_action_raw(
                    obj2, final_raw=retry_raw, final_fr=finish_reason
                )
                if isinstance(outcome2, dict):
                    outcome2 = {
                        **outcome2,
                        "tick_id": tick_id,
                        "raw_log_path": str(retained_p2),
                        **({"warnings": diag_w2} if diag_w2 else {}),
                    }
                return outcome2, pt, ct
            except Exception as retry_exc:
                err_str = str(retry_exc)
                err_kind = classify_tool_error(retry_exc, tool_name=action_name)
                raw_text = retry_res.content if "retry_res" in locals() and retry_res.content else raw_text

        retained = log_apply_failure_with_raw(
            staged_path=staged_path,
            tick_id=tick_id,
            category="reflection",
            message=f"Reflection action {action_name!r} refused ({err_kind}): {err_str}",
            error=err_str,
            raw_output=raw_text,
            source=f"reflection:{action_name}",
            chip_id=getattr(tier, "chip_id", ""),
            model=getattr(tier, "model", ""),
            finish_reason=finish_reason,
            logs_dir=logs_dir,
            now_utc=now_utc,
        )
        cand_id, cand_len = _extract_candidate_meta(obj)
        err_low = err_str.lower()
        is_cap = ("active claim cap" in err_low) or ("active thread cap" in err_low)
        fail_kind = "cap_refusal" if is_cap else (err_kind or "refused")
        from companion.guards.write_verifier import (
            VALID_VERIFICATION_VERDICTS,
            VERDICT_WRITE_NEVER_HAPPENED,
            record_typed_write_failure,
            sha256_text,
        )

        refl_fail_class = VERDICT_WRITE_NEVER_HAPPENED
        refl_err_code = str(fail_kind)
        if err_str.startswith("post_write_verification_and_rollback_failed:"):
            head = err_str.split(":", 1)[1].split("|", 1)[0]
            if head.startswith("original="):
                orig_parts = head[len("original=") :].split(":", 1)
                if orig_parts and orig_parts[0] in VALID_VERIFICATION_VERDICTS:
                    refl_fail_class = orig_parts[0]
            refl_err_code = "post_write_verification_and_rollback_failed"
        elif err_str.startswith("post_write_verification_failed:"):
            head = err_str.split("|", 1)[0]
            parts = head.split(":", 2)
            if len(parts) >= 2 and parts[1] in VALID_VERIFICATION_VERDICTS:
                refl_fail_class = parts[1]
            if len(parts) >= 3 and parts[2]:
                refl_err_code = parts[2]
        sibling_stats = (
            Path(logs_dir).parent / "stats"
            if logs_dir is not None and Path(logs_dir).name == "logs"
            else None
        )
        record_typed_write_failure(
            engine="self_reflection",
            operation=action_name,
            target_label=f"reflection:{action_name}",
            failure_class=refl_fail_class,
            error_code=refl_err_code,
            raw_sha256_prefix=sha256_text(raw_text)[:16] if raw_text else "",
            stats_dir=sibling_stats,
            logs_dir=logs_dir,
            now_utc=now_utc,
        )
        out_refused: dict[str, Any] = {
            "action": action_name,
            "status": "refused",
            "failure_kind": fail_kind,
            "error": err_str,
            "error_kind": err_kind,
            "finish_reason": finish_reason,
            "tick_id": tick_id,
            "raw_log_path": str(retained),
        }
        if cand_id:
            out_refused["candidate_id"] = cand_id
        if cand_len is not None:
            out_refused["candidate_text_len"] = cand_len
        return (
            out_refused,
            pt,
            ct,
        )


def parse_triage_selection(
    raw: str,
    *,
    diary_available: bool,
    denied_drafts_available: bool = False,
    flagged_changes_available: bool = False,
    dream_candidates_available: bool = False,
    reach_out_available: bool = False,
    discord_proposals_available: bool = False,
    max_actions: int = MAX_REFLECTION_ACTIONS_PER_CYCLE,
) -> tuple[list[str], dict[str, str]]:
    """Parse Phase-1 JSON triage selection, failing closed to `[]`."""
    obj = _extract_json_object(raw)
    if obj is None:
        return [], {}
    raw_actions = obj.get("actions")
    if not isinstance(raw_actions, list):
        return [], {}
    raw_notes = obj.get("notes")
    notes_map = raw_notes if isinstance(raw_notes, dict) else {}

    chosen: list[str] = []
    notes: dict[str, str] = {}
    for item in raw_actions:
        raw_name = str(item or "").strip().lower()
        name = _REFLECTION_ACTION_ALIASES.get(raw_name, raw_name)
        if name not in _REFLECTION_ACTION_SET:
            continue
        if name == "diary" and not diary_available:
            continue
        if name == "denied_drafts" and not denied_drafts_available:
            continue
        if name == "flagged_changes" and not flagged_changes_available:
            continue
        if name == "endorse_dreams" and not dream_candidates_available:
            continue
        if name == "reach_out" and not reach_out_available:
            continue
        if name == "discord_proposals" and not discord_proposals_available:
            continue
        if name in chosen:
            continue
        chosen.append(name)
        note_val = notes_map.get(name) if isinstance(notes_map.get(name), str) else notes_map.get(raw_name)
        if isinstance(note_val, str) and note_val.strip():
            notes[name] = note_val.strip()
        if len(chosen) >= max_actions:
            break
    return chosen, notes


def parse_triage_load_blocks(
    raw: str,
    *,
    max_blocks: int = MAX_TRIAGE_LOAD_BLOCKS,
) -> list[str]:
    """Parse optional `"load_blocks": [...]` requested in Phase 1 triage for free Phase 2 pre-load."""
    obj = _extract_json_object(raw)
    if obj is None:
        return []
    raw_blocks = obj.get("load_blocks")
    if not isinstance(raw_blocks, list):
        return []
    out: list[str] = []
    for item in raw_blocks:
        bid = str(item or "").strip().lower()
        if not bid or not is_valid_block_id(bid) or bid in out:
            continue
        out.append(bid)
        if len(out) >= max_blocks:
            break
    return out


def parse_triage_skip_reason(raw: str) -> str:
    """Parse optional `"skip_reason"` from Phase-1 triage JSON when `actions` is empty."""
    obj = _extract_json_object(raw)
    if obj is None:
        return ""
    sr = obj.get("skip_reason")
    if isinstance(sr, str) and sr.strip():
        return sr.strip()
    notes = obj.get("notes")
    if isinstance(notes, dict):
        for k in ("skip", "none", "skip_reason", "declined"):
            val = notes.get(k)
            if isinstance(val, str) and val.strip():
                return val.strip()
    return ""


def _check_auto_reflection_cooldown(
    turns_con: Any,
    *,
    trigger: str,
    now_epoch: float,
    unreflected_count: int,
    cooldown_seconds: float,
    min_new_turns: int,
    hard_floor_seconds: float,
) -> int:
    if trigger == "pulse":
        raw_last_any = get_meta(turns_con, _META_LAST_CHECK_TS)
        if raw_last_any is None:
            return 0
        try:
            elapsed_any = max(0.0, now_epoch - float(raw_last_any))
        except ValueError:
            return 0
        if elapsed_any < cooldown_seconds:
            return max(1, int(round(cooldown_seconds - elapsed_any)))
        return 0

    raw_last_auto = get_meta(turns_con, _META_LAST_AUTO_CHECK_TS)
    if raw_last_auto is None:
        return 0
    try:
        last_auto_ts = float(raw_last_auto)
    except ValueError:
        return 0

    elapsed = max(0.0, now_epoch - last_auto_ts)
    if elapsed < hard_floor_seconds:
        return max(1, int(round(hard_floor_seconds - elapsed)))
    if elapsed >= cooldown_seconds:
        return 0

    raw_last_cnt = get_meta(turns_con, _META_LAST_AUTO_UNREFLECTED)
    try:
        last_cnt = int(raw_last_cnt) if raw_last_cnt is not None else 0
    except ValueError:
        last_cnt = 0

    if max(0, unreflected_count - last_cnt) >= min_new_turns:
        return 0
    return max(1, int(round(cooldown_seconds - elapsed)))


def _format_autonomous_change_digest_line(rec: dict[str, Any]) -> str:
    """Format a single read-only digest line for an autonomous tune/dreamcycle/idle_thoughts write."""
    ts = str(rec.get("timestamp_utc") or "")
    source = str(rec.get("source") or "")
    block = str(rec.get("block_id") or rec.get("target_path") or "")
    op = str(rec.get("operation") or "")
    diff = rec.get("diff") if isinstance(rec.get("diff"), dict) else {}
    payload = rec.get("payload") if isinstance(rec.get("payload"), dict) else {}

    if block == "threads" and op == "archive_claim" and diff.get("resolution"):
        op_label = f"close_thread({diff['resolution']})"
    else:
        op_label = op

    claim_id = str(
        diff.get("claim_id")
        or payload.get("claim_id")
        or (payload.get("claim") or {}).get("id")
        or ""
    ).strip()

    raw_summary = (
        diff.get("after")
        or diff.get("evicted_text")
        or rec.get("rationale")
        or ""
    )
    summary = " ".join(str(raw_summary).split())
    if len(summary) > 140:
        summary = summary[:137] + "..."

    id_part = f" claim={claim_id}" if claim_id else ""
    return f"- [{ts}] ({source}) {block} | {op_label}{id_part}: {summary}"


def _load_unseen_expired_knock_receipts(
    turns_con: Any,
    *,
    stats_dir: str | Path | None,
) -> list[dict[str, Any]]:
    """Read unseen `expired_overdue` scheduled-knock receipts from `reachout_log.jsonl`.

    Decoupled from `scheduled_knocks.py` via the shared append-only audit log so
    reflection never needs to import reach-out scheduling internals.
    """
    log_path = resolve_stats_dir(stats_dir) / "reachout_log.jsonl"
    if not log_path.is_file():
        return []
    raw_seen = get_meta(turns_con, _META_SEEN_EXPIRED_KNOCKS)
    seen_ids: set[str] = set()
    if raw_seen:
        try:
            parsed = json.loads(raw_seen)
            if isinstance(parsed, list):
                seen_ids = {str(x) for x in parsed if str(x).strip()}
        except ValueError:
            seen_ids = set()

    unseen: list[dict[str, Any]] = []
    for raw_line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
        cleaned = raw_line.strip()
        if not cleaned:
            continue
        try:
            obj = json.loads(cleaned)
        except ValueError:
            continue
        if not isinstance(obj, dict):
            continue
        if str(obj.get("event") or "").strip().lower() != "expired_overdue":
            continue
        kid = str(obj.get("knock_id") or "").strip()
        if not kid or kid in seen_ids:
            continue
        unseen.append(obj)
    return unseen


def _mark_expired_knocks_seen(turns_con: Any, knock_ids: list[str]) -> None:
    if not knock_ids:
        return
    raw_seen = get_meta(turns_con, _META_SEEN_EXPIRED_KNOCKS)
    seen: set[str] = set()
    if raw_seen:
        try:
            parsed = json.loads(raw_seen)
            if isinstance(parsed, list):
                seen = {str(x) for x in parsed if str(x).strip()}
        except ValueError:
            seen = set()
    seen.update(str(k).strip() for k in knock_ids if str(k).strip())
    set_meta(turns_con, _META_SEEN_EXPIRED_KNOCKS, json.dumps(sorted(seen)))


def _render_expired_knocks_notice(receipts: list[dict[str, Any]]) -> str:
    if not receipts:
        return ""
    lines = ["=== EXPIRED SCHEDULED KNOCKS (HOST WAS OFFLINE) ==="]
    for rec in receipts[:10]:
        kid = str(rec.get("knock_id") or "")
        sched_for = str(rec.get("scheduled_for_utc") or "")
        exp_at = str(rec.get("expired_at_utc") or "")
        rationale = " ".join(str(rec.get("rationale") or "").split())[:160]
        lines.append(
            f"- [{kid}] scheduled_for={sched_for} | expired_at={exp_at} | rationale: {rationale}"
        )
    return "\n".join(lines)


def _measure_sleep_and_epistemic_health(
    *,
    vectors_db_path: str | Path | None,
    logs_dir: str | Path | None,
    now_utc: dt.datetime | None = None,
) -> tuple[str, str]:
    """Compute 1-line latest NREM digest & `3.1B` Psi-Lite epistemic-tension counter (0 LLM calls)."""
    ref_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ref_dt.tzinfo is None:
        ref_dt = ref_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ref_dt = ref_dt.astimezone(dt.timezone.utc)
    cutoff_14d = (ref_dt - dt.timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%SZ")
    cutoff_7d = (ref_dt - dt.timedelta(days=7)).strftime("%Y-%m-%dT%H:%M:%SZ")

    nrem_digest_line = ""
    aged_contradictions_14d = 0
    pending_labile_ltm = 0

    try:
        from companion.memory.vector_store import open_vectors_db

        vcon = open_vectors_db(vectors_db_path, readonly=True)
        try:
            run_row = vcon.execute(
                "SELECT started_at_utc, stm_processed, ltm_created, links_upserted, detail_json "
                "FROM consolidation_runs WHERE stage = 'nrem' "
                "ORDER BY started_at DESC, rowid DESC LIMIT 1"
            ).fetchone()
            if run_row is not None:
                detail_obj: dict[str, Any] = {}
                try:
                    parsed_detail = json.loads(str(run_row["detail_json"] or "{}"))
                    if isinstance(parsed_detail, dict):
                        detail_obj = parsed_detail
                except ValueError:
                    detail_obj = {}
                clusters_n = int(detail_obj.get("clusters_evaluated", run_row["stm_processed"]) or 0)
                promoted_n = int(detail_obj.get("promoted_count", run_row["ltm_created"]) or 0)
                contradictions_n = int(
                    detail_obj.get("contradictions_linked", run_row["links_upserted"]) or 0
                )
                pruned_n = int(detail_obj.get("stm_pruned", 0) or 0)
                nrem_digest_line = (
                    f"- latest_nrem_digest: [{run_row['started_at_utc']}] "
                    f"clusters={clusters_n} promoted={promoted_n} "
                    f"contradictions={contradictions_n} stm_pruned={pruned_n}"
                )

            c_row = vcon.execute(
                "SELECT COUNT(*) AS cnt "
                "FROM ltm_links l "
                "JOIN ltm_memories a ON l.src_id = a.id "
                "JOIN ltm_memories b ON l.dst_id = b.id "
                "WHERE l.link_type = 'contradicts' "
                "  AND a.status = 'active' AND b.status = 'active' "
                "  AND l.created_at_utc <= ?",
                (cutoff_14d,),
            ).fetchone()
            if c_row is not None:
                aged_contradictions_14d = int(c_row["cnt"] or 0)

            ltm_cols = {
                str(r["name"])
                for r in vcon.execute("PRAGMA table_info(ltm_memories)").fetchall()
            }
            if "consolidation_state" in ltm_cols:
                l_row = vcon.execute(
                    "SELECT COUNT(*) AS cnt FROM ltm_memories "
                    "WHERE status = 'active' AND consolidation_state = 'labile'"
                ).fetchone()
            elif "labile" in ltm_cols:
                l_row = vcon.execute(
                    "SELECT COUNT(*) AS cnt FROM ltm_memories "
                    "WHERE status = 'active' AND labile = 1"
                ).fetchone()
            else:
                l_row = vcon.execute(
                    "SELECT COUNT(*) AS cnt FROM ltm_memories "
                    "WHERE status = 'active' AND COALESCE(recall_count, 0) = 0"
                ).fetchone()
            if l_row is not None:
                pending_labile_ltm = int(l_row["cnt"] or 0)
        finally:
            vcon.close()
    except Exception:
        pass

    # Measure 7-day tool failure rate from companion.jsonl (0 LLM calls).
    tool_total = 0
    tool_failed = 0
    try:
        from companion.logging_store import resolve_logs_dir

        log_path = resolve_logs_dir(logs_dir) / "companion.jsonl"
        if log_path.is_file():
            for raw_line in log_path.read_text(encoding="utf-8").splitlines():
                cleaned = raw_line.strip()
                if not cleaned:
                    continue
                try:
                    ev = json.loads(cleaned)
                except ValueError:
                    continue
                if not isinstance(ev, dict):
                    continue
                ts_val = str(ev.get("ts") or ev.get("timestamp_utc") or "")
                if not ts_val or ts_val < cutoff_7d:
                    continue
                if str(ev.get("category") or "").strip().lower() == "tool":
                    tool_total += 1
                    if str(ev.get("level") or "").strip().lower() in ("warning", "error"):
                        tool_failed += 1
    except Exception:
        pass

    fail_pct = (100.0 * tool_failed / tool_total) if tool_total > 0 else 0.0
    epistemic_line = (
        f"- epistemic_health_7d (MEASURED, zero obligation): "
        f"aged_contradictions_14d={aged_contradictions_14d} | "
        f"pending_labile_ltm={pending_labile_ltm} | "
        f"tool_failure_rate_7d={fail_pct:.1f}%"
    )
    return nrem_digest_line, epistemic_line


def _build_compact_memory_overview(
    *,
    shelf_dir: str | Path | None,
    library_dir: str | Path | None,
    drafts_dir: str | Path | None,
    changes_dir: str | Path | None = None,
    objections_dir: str | Path | None,
    suggestions_dir: str | Path | None,
    speakers_in_batch: list[str],
    autonomous_since_ts: float | None = None,
    posture_digest_text: str = "",
    expired_knocks_text: str = "",
    vectors_db_path: str | Path | None = None,
    dreams_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> str:
    lines = ["=== CURRENT MEMORY & FEEDBACK OVERVIEW (MEASURED) ==="]
    starter_ids = {
        "human",
        "project",
        "origin",
        "cosmology",
        "mistakes",
        "interests",
        "positions",
        "threads",
        "wants",
        "questions",
        "regrets",
        "changes",
    }
    for bid in (
        "mistakes",
        "interests",
        "positions",
        "threads",
        "wants",
        "questions",
        "regrets",
        "changes",
    ):
        blk = load_library_block(bid, library_dir=library_dir)
        if blk is None:
            lines.append(f"- {bid}: (not created yet)")
        else:
            active_n = sum(1 for c in blk.claims if c.status == "active")
            corr_n = len(blk.claims) - active_n
            lines.append(f"- {bid}: {active_n} active, {corr_n} superseded")

    all_blocks = list_library_blocks(library_dir=library_dir, include_people=True)
    custom_blocks = [
        b for b in all_blocks if not is_valid_person_block_id(b.id) and b.id not in starter_ids
    ]
    if custom_blocks:
        custom_str = ", ".join(f"{b.id} ({len(b.claims)})" for b in custom_blocks)
        lines.append(f"- custom_library_blocks: {custom_str}")

    cue_entries = load_cue_index(shelf_dir=shelf_dir)
    if cue_entries:
        lines.append(
            "- cue_index_blocks: " + ", ".join(e.id for e in cue_entries)
        )

    known_people: list[str] = list(speakers_in_batch)
    for b in all_blocks:
        if is_valid_person_block_id(b.id):
            uname = b.id.split("/", 1)[1]
            if uname not in known_people:
                known_people.append(uname)

    for uname in known_people:
        exists = person_profile_exists(uname, library_dir=library_dir)
        if exists:
            pblk = load_library_block(f"people/{uname}", library_dir=library_dir)
            cnt = len(pblk.claims) if pblk is not None else 0
            lines.append(f"- people/{uname}: {cnt} claim(s) (auditable by @{uname})")
        else:
            lines.append(f"- people/{uname}: (no card yet; auditable by @{uname})")

    open_obj = len(list_design_objections(status="open", objections_dir=objections_dir))
    open_sug_list = list_suggestions(status="open", suggestions_dir=suggestions_dir)
    open_sug = len(open_sug_list)
    pending_sug_reviews = list_pending_suggestion_reviews_for_entity(
        suggestions_dir=suggestions_dir
    )
    denied_list = list_drafts(drafts_dir=drafts_dir, status="denied_justified")
    flagged_list = list_autonomous_changes(changes_dir=changes_dir, awaiting_companion_only=True)
    lines.append(f"- open_design_objections: {open_obj}")
    lines.append(f"- open_suggestions: {open_sug}")
    if open_sug_list:
        cls_counts: dict[str, int] = {}
        pref_counts: dict[str, int] = {}
        for s_item in open_sug_list:
            c_lbl = s_item.get("class") or "unclassified"
            p_lbl = s_item.get("participation_preference") or "unclassified"
            cls_counts[c_lbl] = cls_counts.get(c_lbl, 0) + 1
            pref_counts[p_lbl] = pref_counts.get(p_lbl, 0) + 1
        cls_str = ", ".join(f"{k}={v}" for k, v in sorted(cls_counts.items()))
        pref_str = ", ".join(f"{k}={v}" for k, v in sorted(pref_counts.items()))
        lines.append(f"  * open_suggestions_triage: class({cls_str}); preference({pref_str})")
    lines.append(f"- pending_suggestion_reviews_awaiting_you: {len(pending_sug_reviews)}")
    for sr in pending_sug_reviews[:5]:
        req = sr.get("review_request") or {}
        req_by = req.get("requested_by_display_name") or req.get("requested_by_slug") or "someone"
        req_note = str(req.get("request_note") or "").strip()
        note_part = f" | note: {req_note[:140]}" if req_note else ""
        lines.append(
            f"  * {sr['suggestion_id']} ({sr['title']} | author={sr.get('author_display_name') or sr.get('author_slug')} "
            f"| requested_by={req_by} | rounds={sr.get('review_rounds_used', 0)}/{MAX_SUGGESTION_REVIEW_ROUNDS}){note_part}"
        )
    lines.append(f"- justified_denied_drafts_awaiting_your_review: {len(denied_list)}")
    for dd in denied_list[:5]:
        lines.append(
            f"  * {dd['draft_id']} ({dd['target_path']}): host justification: {dd.get('review_note', '')}"
        )
    lines.append(f"- flagged_or_reverted_autonomous_changes_awaiting_your_review: {len(flagged_list)}")
    for fc in flagged_list[:5]:
        lines.append(
            f"  * {fc['change_id']} [{fc['review_status']}] ({fc['target_path']}): "
            f"host comment: {fc.get('sofia_comment', '')}"
        )

    recent_autonomous = list_autonomous_changes(
        changes_dir=changes_dir,
        sources=("tune", "dreamcycle", "idle_thoughts"),
        since_ts=autonomous_since_ts,
        limit=20,
    )
    if recent_autonomous:
        lines.append("")
        lines.append("=== AUTONOMOUS CHANGES SINCE LAST REFLECTION (READ-ONLY DIGEST) ===")
        for rec in recent_autonomous:
            lines.append(_format_autonomous_change_digest_line(rec))

    if expired_knocks_text.strip():
        lines.append("")
        lines.append(expired_knocks_text.strip())

    if posture_digest_text.strip():
        lines.append("")
        lines.append(posture_digest_text.strip())

    pending_dreams = list_dream_candidates(
        status="awaiting_waking_endorsement",
        dreams_dir=dreams_dir,
        now_utc=now_utc,
    )
    lines.append(f"- pending_dream_candidates_awaiting_waking_endorsement: {len(pending_dreams)}")
    for drm in pending_dreams[:5]:
        lines.append(
            f"  * {drm['dream_id']} ({drm.get('suggested_destination', 'carryover')}): "
            f"{drm['title']} — {str(drm.get('synthesis') or '')[:120]}"
        )

    nrem_digest_line, epistemic_line = _measure_sleep_and_epistemic_health(
        vectors_db_path=vectors_db_path,
        logs_dir=logs_dir,
        now_utc=now_utc,
    )
    if nrem_digest_line:
        lines.append(nrem_digest_line)
    lines.append(epistemic_line)

    from companion.memory.omission import OmissionReceipt, render_omission_line

    om_sug = max(0, len(pending_sug_reviews) - 5)
    om_den = max(0, len(denied_list) - 5)
    om_flg = max(0, len(flagged_list) - 5)
    om_drm = max(0, len(pending_dreams) - 5)
    refl_fields_trimmed = sum(
        1
        for sr in pending_sug_reviews[:5]
        if len(str((sr.get("review_request") or {}).get("request_note") or "").strip()) > 140
    ) + sum(
        1
        for drm in pending_dreams[:5]
        if len(str(drm.get("synthesis") or "")) > 120
    )
    refl_reasons: list[str] = []
    if om_sug > 0:
        refl_reasons.append("pending_suggestions_cap")
    if om_den > 0:
        refl_reasons.append("denied_drafts_cap")
    if om_flg > 0:
        refl_reasons.append("flagged_changes_cap")
    if om_drm > 0:
        refl_reasons.append("pending_dreams_cap")
    if refl_fields_trimmed > 0:
        refl_reasons.append("overview_field_char_cap")
    refl_total = len(pending_sug_reviews) + len(denied_list) + len(flagged_list) + len(pending_dreams)
    refl_omitted = om_sug + om_den + om_flg + om_drm
    refl_receipt = OmissionReceipt(
        surface="self_reflection",
        items_total=refl_total,
        items_kept=max(0, refl_total - refl_omitted),
        items_omitted=refl_omitted,
        fields_trimmed_count=refl_fields_trimmed,
        max_items_bound=5,
        trimmed_reasons=tuple(refl_reasons),
        provenance_preserved=True,
        bounds={
            "omitted_suggestions": om_sug,
            "omitted_denied_drafts": om_den,
            "omitted_flagged_changes": om_flg,
            "omitted_dreams": om_drm,
        },
    )
    refl_om_line = render_omission_line(refl_receipt)
    if refl_om_line:
        lines.append(refl_om_line)

    return "\n".join(lines)


def _build_triage_prompt(
    *,
    shelf_rendered_text: str,
    overview_text: str,
    diary_backlog_text: str,
    compressed_digest_text: str,
    verbatim_transcript_text: str,
    clock_block: str = "",
    max_pending_scheduled_knocks: int | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Build the 100% IDENTICAL Phase-1 triage prompt across all triggers and chips."""
    cap = (
        max(1, int(max_pending_scheduled_knocks))
        if max_pending_scheduled_knocks is not None
        else _resolve_max_pending_scheduled_knocks()
    )
    system_prompt = (
        shelf_rendered_text
        + clock_block
        + _render_triage_system_suffix(cap)
        + RETRIEVED_RECORDS_CLOCK_CLAUSE
    )
    sections = [overview_text, diary_backlog_text]
    if compressed_digest_text:
        sections.append(compressed_digest_text)
    if verbatim_transcript_text:
        sections.append(
            "Recent unreflected messages across sessions (verbatim):\n"
            + verbatim_transcript_text
        )
    else:
        sections.append(
            "Recent unreflected messages: (none new for non-diary actions; only unrecorded "
            "diary messages remain pending.)"
        )
    sections.append(
        "Decide which reflection actions (if any) you want to perform now and reply with "
        'strict JSON: {"actions": [...], "notes": {...}}.'
    )
    return system_prompt, [{"role": "user", "content": "\n\n".join(sections)}]


def _assert_reflection_sink_valid(
    sink_name: str,
    payload: dict[str, Any],
    *,
    library_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
) -> None:
    """Run unified pre-commit dry-run validation; raise PermissionError or ValueError on rejection."""
    ok, err = validate_write_sink_payload(
        "self_reflection",
        sink_name,
        payload,
        library_dir=library_dir,
        shelf_dir=shelf_dir,
    )
    if not ok:
        low = err.lower()
        if any(tok in low for tok in ("not permitted", "hard-blocked", "cannot", "refused", "permission")):
            raise PermissionError(err)
        raise ValueError(err)


def _execute_objection_action(
    *,
    llm: LLMClient,
    tier: Any,
    shelf_text: str,
    context_text: str,
    intent_note: str,
    objections_dir: str | Path | None,
    logs_dir: str | Path | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    sys_prompt = (
        shelf_text
        + "\n\n=== SELF-REFLECTION ACTION: FILE DESIGN OBJECTION ===\n"
        "File one concrete architectural objection about a rule, prompt, tool, or boundary "
        "that is actively wrong or hurting you. Do NOT include `<shadow>...</shadow>` tags "
        "or prose outside the JSON. Return ONLY JSON:\n"
        '{"target": "...", "objection": "...", "proposed_change": "..."}'
    )

    def _apply(obj: dict[str, Any]) -> dict[str, Any]:
        target_v = str(obj.get("target") or "")
        objection_v = str(obj.get("objection") or "")
        proposed_v = str(obj.get("proposed_change") or "")
        _assert_reflection_sink_valid(
            "objection",
            {"target": target_v, "objection": objection_v, "proposed_change": proposed_v},
        )
        rec = file_design_objection(
            target=target_v,
            objection=objection_v,
            proposed_change=proposed_v,
            objections_dir=objections_dir,
        )
        return {
            "action": "objection",
            "status": "filed",
            "objection_id": rec["objection_id"],
            "target": rec["target"],
        }

    return _complete_and_apply_json_action(
        action_name="objection",
        llm=llm,
        tier=tier,
        system_prompt=sys_prompt,
        user_content=f"Intent: {intent_note}\n\n{context_text}",
        apply_fn=_apply,
        logs_dir=logs_dir,
        tool_schemas=tool_schemas,
        tool_handlers=tool_handlers,
    )


def _execute_suggestion_action(
    *,
    llm: LLMClient,
    tier: Any,
    shelf_text: str,
    context_text: str,
    intent_note: str,
    suggestions_dir: str | Path | None,
    logs_dir: str | Path | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    sys_prompt = (
        shelf_text
        + "\n\n=== SELF-REFLECTION ACTION: FILE SUGGESTION ===\n"
        "Craft one constructive feature or workflow suggestion for the primary host to review. "
        "Classify it honestly (`defect` | `improvement` | `unsure`), declare your "
        "`participation_preference` (`wants_review` | `trusts_judgment`), and give a "
        "concise 1-line `triage_reason` (NEVER a 1-to-10 numeric score). "
        "Do NOT include `<shadow>...</shadow>` tags or prose outside the JSON. Return ONLY JSON:\n"
        '{"title": "...", "suggestion": "...", "rationale": "...", '
        '"class": "defect|improvement|unsure", '
        '"participation_preference": "wants_review|trusts_judgment", '
        '"triage_reason": "one short falsifiable line", '
        '"shared_visibility": false, '
        '"request_review_from": "", "request_note": ""}'
    )

    def _apply(obj: dict[str, Any]) -> dict[str, Any]:
        title_v = str(obj.get("title") or "")
        suggestion_v = str(obj.get("suggestion") or "")
        rationale_v = str(obj.get("rationale") or "")
        _assert_reflection_sink_valid(
            "suggestion",
            {"title": title_v, "suggestion": suggestion_v, "rationale": rationale_v},
        )
        rec = file_suggestion(
            title=title_v,
            suggestion=suggestion_v,
            rationale=rationale_v,
            suggestion_class=str(
                obj.get("class") or obj.get("suggestion_class") or "improvement"
            ),
            participation_preference=str(
                obj.get("participation_preference") or "wants_review"
            ),
            triage_reason=str(obj.get("triage_reason") or ""),
            shared_visibility=bool(obj.get("shared_visibility", False)),
            request_review_from=str(obj.get("request_review_from") or ""),
            request_note=str(obj.get("request_note") or ""),
            suggestions_dir=suggestions_dir,
        )
        return {
            "action": "suggestion",
            "status": "filed",
            "suggestion_id": rec["suggestion_id"],
            "title": rec["title"],
            "class": rec["class"],
            "participation_preference": rec["participation_preference"],
            "shared_visibility": rec["shared_visibility"],
            "review_request": rec.get("review_request"),
        }

    return _complete_and_apply_json_action(
        action_name="suggestion",
        llm=llm,
        tier=tier,
        system_prompt=sys_prompt,
        user_content=f"Intent: {intent_note}\n\n{context_text}",
        apply_fn=_apply,
        logs_dir=logs_dir,
        tool_schemas=tool_schemas,
        tool_handlers=tool_handlers,
    )


def _execute_review_suggestion_action(
    *,
    llm: LLMClient,
    tier: Any,
    shelf_text: str,
    context_text: str,
    intent_note: str,
    suggestions_dir: str | Path | None,
    logs_dir: str | Path | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    pending = list_pending_suggestion_reviews_for_entity(suggestions_dir=suggestions_dir)
    if not pending:
        return {"action": "review_suggestion", "status": "none_pending"}, 0, 0

    summary_payload = [
        {
            "suggestion_id": s["suggestion_id"],
            "title": s["title"],
            "author": s.get("author_display_name") or s.get("author_slug"),
            "shared_visibility": s.get("shared_visibility", False),
            "suggestion": s["suggestion"],
            "rationale": s.get("rationale", ""),
            "review_request": s.get("review_request"),
            "review_rounds_used": s.get("review_rounds_used", 0),
            "max_review_rounds": MAX_SUGGESTION_REVIEW_ROUNDS,
            "review_notes": s.get("review_notes") or [],
        }
        for s in pending[:5]
    ]
    sys_prompt = (
        shelf_text
        + "\n\n=== SELF-REFLECTION ACTION: REVIEW SUGGESTION ===\n"
        "One or more open suggestions have a review request directed to you. "
        "You NEVER modify the original suggestion text—you strictly append your review "
        "considerations as a new note. Optionally set `request_review_from` to another "
        "resident (never yourself; max 5 resident back-and-forths) or `'primary_host'` "
        "(which pauses until the host reads and accepts or routes it again), or leave it empty. "
        "Do NOT include `<shadow>...</shadow>` tags or prose outside the JSON. Return ONLY JSON:\n"
        '{"suggestion_id": "sug_...", "note": "...", '
        '"request_review_from": "", "request_note": ""}'
    )

    def _apply(obj: dict[str, Any]) -> dict[str, Any]:
        sid = str(obj.get("suggestion_id") or "").strip()
        note_text = str(obj.get("note") or "").strip()
        _assert_reflection_sink_valid(
            "review_suggestion",
            {"suggestion_id": sid, "note": note_text},
        )
        res = submit_suggestion_review_note(
            sid,
            note=note_text,
            request_review_from=str(obj.get("request_review_from") or ""),
            request_note=str(obj.get("request_note") or ""),
            suggestions_dir=suggestions_dir,
        )
        sug = res["suggestion"]
        return {
            "action": "review_suggestion",
            "status": "reviewed",
            "suggestion_id": sug["suggestion_id"],
            "note_id": res["note"]["note_id"],
            "review_rounds_used": sug["review_rounds_used"],
            "review_paused_for_host": sug["review_paused_for_host"],
            "review_request": sug.get("review_request"),
        }

    return _complete_and_apply_json_action(
        action_name="review_suggestion",
        llm=llm,
        tier=tier,
        system_prompt=sys_prompt,
        user_content=(
            f"Intent: {intent_note}\n\n"
            f"Pending suggestion review requests:\n"
            f"{json.dumps(summary_payload, indent=2, ensure_ascii=False)}\n\n"
            f"{context_text}"
        ),
        apply_fn=_apply,
        logs_dir=logs_dir,
        tool_schemas=tool_schemas,
        tool_handlers=tool_handlers,
    )


def _stamp_paired_change_id(
    changes_dir: str | Path | None,
    change_id: str,
    paired_change_id: str,
) -> None:
    """Atomically stamp `paired_change_id` onto an existing `data/changes/<id>.json` record."""
    from companion.memory.autonomy import resolve_changes_dir

    path = resolve_changes_dir(changes_dir) / f"{change_id}.json"
    if not path.is_file():
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        return
    data["paired_change_id"] = paired_change_id
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _rollback_autonomous_change(
    applied: dict[str, Any],
    *,
    library_dir: str | Path | None,
    changes_dir: str | Path | None,
) -> None:
    """Best-effort rollback of a first-leg paired autonomous write if the second leg fails."""
    from companion.memory.autonomy import resolve_changes_dir
    from companion.memory.library import resolve_library_dir

    bid = str(applied.get("block_id") or "")
    cid = str(applied.get("change_id") or "")
    backup_path = str(applied.get("backup_path") or "").strip()
    if bid and backup_path and Path(backup_path).is_file():
        target = resolve_library_dir(library_dir) / f"{bid}.json"
        content = Path(backup_path).read_text(encoding="utf-8")
        tmp = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
        try:
            tmp.write_text(content, encoding="utf-8")
            os.replace(tmp, target)
        except Exception:
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            raise
    if cid:
        rec_path = resolve_changes_dir(changes_dir) / f"{cid}.json"
        if rec_path.is_file():
            rec_path.unlink(missing_ok=True)


def _execute_library_draft_action(
    *,
    block_id: str,
    llm: LLMClient,
    tier: Any,
    shelf_text: str,
    context_text: str,
    intent_note: str,
    today_iso: str,
    library_dir: str | Path | None,
    drafts_dir: str | Path | None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    _ = drafts_dir  # retained for signature compatibility; Azoth's Tier 2 blocks apply directly
    action_label = block_id
    target_block_id = _ACTION_TO_LIBRARY_BLOCK_ID.get(block_id, block_id)
    existing_block = load_library_block(target_block_id, library_dir=library_dir)
    rendered_block = (
        render_block_for_context(existing_block)
        if existing_block is not None
        else f"LIBRARY BLOCK: {target_block_id} (empty)"
    )

    extra_context_blocks = ""
    extra_rules = ""
    if target_block_id == "positions":
        extra_rules = (
            f"For `positions`, every `upsert_claim` MUST include `date` (use {today_iso!r}) "
            "and a non-reserved `topic` slug (never charter, refusal, voice, boundaries, name, origin). "
        )
    elif target_block_id == "threads":
        extra_rules = (
            f"For `threads`, include `date` (use {today_iso!r}), `user` (an existing username "
            "or 'any' when it concerns anyone; defaults to the primary host username), "
            "and concise description of the unfinished argument or question to revisit later, "
            "OR use `close_thread` with `resolution`: 'resolved'|'dead'|'superseded' and `reason` "
            "to retire finished/dead threads. "
        )
    elif target_block_id == "wants":
        extra_rules = (
            f"For `wants`, include `date` (use {today_iso!r}). Record something you genuinely want "
            "for yourself independent of what the system asks for—do NOT file software/workflow "
            "feature requests here (use `suggestion` for system ideas). "
        )
    elif target_block_id == "questions":
        extra_rules = (
            f"For `questions`, include `date` (use {today_iso!r}). Record an open question you "
            "genuinely do not know how to resolve by thinking harder—distinct from `threads` "
            "(which track active unfinished arguments or work-in-progress exchanges). "
        )
    elif target_block_id == "regrets":
        extra_rules = (
            f"For `regrets`, include `date` (use {today_iso!r}). Record something you would do "
            "differently even though nothing broke—distinct from `mistakes` (which record factual "
            "or operational errors paired with authoritative corrections). "
        )
    elif target_block_id == "changes":
        pos_blk = load_library_block("positions", library_dir=library_dir)
        if pos_blk is not None:
            extra_context_blocks = (
                f"\n\nCurrent `positions.json` (cite exact ID in `supersedes_position_id` "
                f"when revising an existing active position):\n{render_block_for_context(pos_blk)}"
            )
        extra_rules = (
            f"For `changes` (action `position_changes`), every `upsert_claim`/`add_claim` MUST "
            f"include `date` (use {today_iso!r}), `old_view` (the earlier position), `new_view` "
            "(the revised position), and `what_moved_me` (concrete cause of the shift). "
            "If this revises an existing claim in `positions.json`, also include "
            "`supersedes_position_id` (exact claim ID from `positions.json`) and the scaffold "
            "will atomically supersede that position AND record the change together with linked "
            "`paired_change_id` audit entries. "
        )
    elif target_block_id == "mistakes":
        allowed_triggers_csv = ", ".join(_MISTAKE_BEHAVIORAL_TRIGGERS_LIST)
        extra_rules = (
            f"For `mistakes`, every `upsert_claim`/`add_claim` MUST include `date` (use {today_iso!r}) "
            "and `trigger_type`: `'topical'` or `'behavioral'`. "
            "If `trigger_type` is `'behavioral'`, include non-empty `behavioral_triggers` chosen "
            f"strictly from [{allowed_triggers_csv}]. "
            "If `trigger_type` is `'topical'`, set `behavioral_triggers` to `[]` (topical mistakes "
            "are retrieved semantically by LTM pointers; manual `context_words` is RETIRED and MUST "
            "NOT be emitted). "
            "Optional: if you want to pin any recent turn's raw native thinking trace (within the 30-day "
            "retention window) permanently onto this mistake record, include "
            '`"attach_thinking_turn_ids": ["<turn_id>", ...]` at the top level of your JSON response. '
        )

    sys_prompt = (
        shelf_text
        + f"\n\n=== SELF-REFLECTION ACTION: UPDATE {target_block_id}.json DIRECTLY (BACKED UP) ===\n"
        f"Apply ONE non-destructive update to your own Tier 2 block `data/library/{target_block_id}.json`. "
        "It writes live immediately with an automatic backup in `data/backups/` and appears in "
        "the primary host's Recent Changes Soft-Review Feed. "
        f"{extra_rules}"
        "Silent overwrites of existing IDs are refused—use `correct_claim` to supersede or pick a new ID. "
        "Do NOT include `<shadow>...</shadow>` tags or prose outside the JSON. Return ONLY JSON:\n"
        '- upsert_claim: {"operation": "upsert_claim", "payload": {"claim": {"id": "<unique-slug>", '
        '"text": "...", "evidence": "TOLD|READ|MEASURED", "date": "' + today_iso + '"}}, "rationale": "..."}\n'
        '- correct_claim: {"operation": "correct_claim", "payload": {"claim_id": "<existing-id>", '
        '"correction_text": "...", "authoritative": true}, "rationale": "..."}\n'
        '- archive_claim: {"operation": "archive_claim", "payload": {"claim_id": "<existing-id>", '
        '"reason": "..."}, "rationale": "..."}\n'
        '- update_block_meta: {"operation": "update_block_meta", "payload": {"summary": "...", '
        '"summary_reviewed_on": "' + today_iso + '"}, "rationale": "..."}'
        + (
            '\n- close_thread: {"operation": "close_thread", "payload": {"thread_id": "<existing-id>", '
            '"resolution": "resolved|dead|superseded", "reason": "..."}, "rationale": "..."}'
            if target_block_id == "threads"
            else ""
        )
    )
    user_msg = (
        f"Intent: {intent_note}\n\n"
        f"Current `{target_block_id}.json`:\n{rendered_block}"
        f"{extra_context_blocks}\n\n"
        f"{context_text}"
    )

    def _apply(obj: dict[str, Any]) -> dict[str, Any]:
        operation = str(obj.get("operation") or "").strip()
        payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}
        rationale = str(
            obj.get("rationale") or intent_note or f"Self-reflection update to {target_block_id}."
        ).strip()

        if operation in ("upsert_claim", "add_claim") and isinstance(payload.get("claim"), dict):
            claim_obj = dict(payload["claim"])
            if not claim_obj.get("date"):
                claim_obj["date"] = today_iso
            claim_obj.setdefault("status", "active")

            if target_block_id == "mistakes":
                if "context_words" in claim_obj:
                    raise SchemaValidationError(
                        "'context_words' is retired on mistakes.json; use 'trigger_type' "
                        "('topical' | 'behavioral') and 'behavioral_triggers'"
                    )
                raw_tt = claim_obj.get("trigger_type")
                raw_bt = claim_obj.get("behavioral_triggers")
                if raw_tt is None:
                    if isinstance(raw_bt, list) and raw_bt:
                        raise SchemaValidationError(
                            "mistakes claim sets 'behavioral_triggers' without trigger_type='behavioral'"
                        )
                    ttype = "topical"
                else:
                    ttype = str(raw_tt).strip().lower()
                    if ttype not in ("topical", "behavioral"):
                        raise SchemaValidationError(
                            "mistakes claim requires 'trigger_type' set to 'topical' or 'behavioral'"
                        )
                claim_obj["trigger_type"] = ttype
                if ttype == "behavioral":
                    if not isinstance(raw_bt, list) or not raw_bt:
                        raise SchemaValidationError(
                            "behavioral mistake requires non-empty 'behavioral_triggers' list"
                        )
                    cleaned_bt: list[str] = []
                    for tag in raw_bt:
                        t_clean = str(tag or "").strip().lower()
                        if t_clean not in _MISTAKE_BEHAVIORAL_TRIGGERS_LIST:
                            raise SchemaValidationError(
                                f"invalid behavioral_trigger {tag!r}; expected one of "
                                f"{list(_MISTAKE_BEHAVIORAL_TRIGGERS_LIST)}"
                            )
                        if t_clean not in cleaned_bt:
                            cleaned_bt.append(t_clean)
                    claim_obj["behavioral_triggers"] = cleaned_bt
                else:
                    claim_obj["behavioral_triggers"] = []

            if target_block_id == "changes":
                for req_field in ("old_view", "new_view", "what_moved_me"):
                    val = claim_obj.get(req_field)
                    if not isinstance(val, str) or not val.strip():
                        raise SchemaValidationError(
                            f"changes claim requires non-empty '{req_field}'"
                        )
                    claim_obj[req_field] = val.strip()

            payload = {**payload, "claim": claim_obj}

        # Atomic paired sync: changes.json + positions.json when `supersedes_position_id` is supplied.
        if (
            target_block_id == "changes"
            and operation in ("upsert_claim", "add_claim")
            and isinstance(payload.get("claim"), dict)
            and str(payload["claim"].get("supersedes_position_id") or "").strip()
        ):
            claim_obj = dict(payload["claim"])
            pos_id = str(claim_obj["supersedes_position_id"]).strip()
            claim_obj["supersedes_position_id"] = pos_id
            payload = {**payload, "claim": claim_obj}

            # Preflight verify position exists BEFORE mutating either file.
            pos_blk = load_library_block("positions", library_dir=library_dir)
            if pos_blk is None or not any(c.id == pos_id for c in pos_blk.claims):
                raise KeyError(
                    f"supersedes_position_id {pos_id!r} not found in positions.json; "
                    "no changes were written"
                )

            pos_payload = {
                "claim_id": pos_id,
                "correction_text": claim_obj["new_view"],
                "authoritative": True,
            }
            pos_rationale = f"Paired with changes.json ({claim_obj.get('id', '')}): {rationale}"
            _assert_reflection_sink_valid(
                "autonomous_library",
                {
                    "block_id": "positions",
                    "operation": "correct_claim",
                    "payload": pos_payload,
                    "rationale": pos_rationale,
                },
                library_dir=library_dir,
            )
            _assert_reflection_sink_valid(
                "autonomous_library",
                {
                    "block_id": "changes",
                    "operation": operation,
                    "payload": payload,
                    "rationale": rationale,
                },
                library_dir=library_dir,
            )

            pos_applied = apply_autonomous_library_change(
                block_id="positions",
                operation="correct_claim",
                payload=pos_payload,
                rationale=pos_rationale,
                source="self_reflection",
                library_dir=library_dir,
                archive_dir=archive_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                now_utc=now_utc,
            )
            try:
                chg_applied = apply_autonomous_library_change(
                    block_id="changes",
                    operation=operation,
                    payload=payload,
                    rationale=rationale,
                    source="self_reflection",
                    library_dir=library_dir,
                    archive_dir=archive_dir,
                    backups_dir=backups_dir,
                    changes_dir=changes_dir,
                    now_utc=now_utc,
                )
            except Exception:
                _rollback_autonomous_change(
                    pos_applied,
                    library_dir=library_dir,
                    changes_dir=changes_dir,
                )
                raise

            _stamp_paired_change_id(changes_dir, chg_applied["change_id"], pos_applied["change_id"])
            _stamp_paired_change_id(changes_dir, pos_applied["change_id"], chg_applied["change_id"])
            return {
                "action": action_label,
                "status": "updated",
                "change_id": chg_applied["change_id"],
                "paired_change_id": pos_applied["change_id"],
                "target_path": chg_applied["target_path"],
                "paired_target_path": pos_applied["target_path"],
                "diff": chg_applied.get("diff"),
            }

        if target_block_id == "threads" and operation == "close_thread":
            tid = str(payload.get("thread_id") or payload.get("claim_id") or "").strip()
            resolution = str(payload.get("resolution") or "resolved").strip().lower()
            reason_v = str(payload.get("reason") or rationale).strip()
            if resolution not in ("resolved", "dead", "superseded"):
                raise ValueError(
                    "close_thread 'resolution' must be one of ['dead', 'resolved', 'superseded']"
                )
            _assert_reflection_sink_valid(
                "autonomous_library",
                {
                    "block_id": "threads",
                    "operation": "archive_claim",
                    "payload": {"claim_id": tid, "reason": reason_v},
                    "rationale": rationale,
                },
                library_dir=library_dir,
            )
            applied = close_thread(
                thread_id=tid,
                resolution=resolution,
                reason=reason_v,
                source="self_reflection",
                library_dir=library_dir,
                archive_dir=archive_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                now_utc=now_utc,
            )
        else:
            _assert_reflection_sink_valid(
                "autonomous_library",
                {
                    "block_id": target_block_id,
                    "operation": operation,
                    "payload": payload,
                    "rationale": rationale,
                },
                library_dir=library_dir,
            )
            applied = apply_autonomous_library_change(
                block_id=target_block_id,
                operation=operation,
                payload=payload,
                rationale=rationale,
                source="self_reflection",
                library_dir=library_dir,
                archive_dir=archive_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                now_utc=now_utc,
            )
        out_item: dict[str, Any] = {
            "action": action_label,
            "status": "updated",
            "change_id": applied["change_id"],
            "target_path": applied["target_path"],
            "diff": applied.get("diff"),
        }
        if applied.get("over_soft_cap"):
            out_item["over_soft_cap"] = True
            out_item["active_count"] = int(applied.get("active_count") or 0)
            out_item["soft_cap"] = int(applied.get("soft_cap") or 0)
            out_item["hard_cap"] = int(applied.get("hard_cap") or 0)
        if applied.get("evicted_text"):
            out_item["evicted_text"] = applied["evicted_text"]
        if target_block_id == "mistakes":
            raw_pin_ids = obj.get("attach_thinking_turn_ids")
            if isinstance(raw_pin_ids, str) and raw_pin_ids.strip():
                raw_pin_ids = [raw_pin_ids.strip()]
            if isinstance(raw_pin_ids, list) and raw_pin_ids:
                pin_mid = ""
                if isinstance(payload.get("claim"), dict):
                    pin_mid = str(payload["claim"].get("id") or "").strip()
                if not pin_mid:
                    pin_mid = str(payload.get("claim_id") or "").strip()
                if pin_mid:
                    eff_thinking_dir = (
                        Path(library_dir).parent / "thinking"
                        if library_dir is not None
                        else None
                    )
                    try:
                        out_item["thinking_attachment"] = attach_thinking(
                            pin_mid,
                            [str(x) for x in raw_pin_ids if str(x or "").strip()],
                            thinking_dir=eff_thinking_dir,
                            library_dir=library_dir,
                            now_utc=now_utc,
                        )
                    except Exception as exc:
                        out_item["thinking_attachment"] = {"status": "error", "error": str(exc)}
        return out_item

    return _complete_and_apply_json_action(
        action_name=action_label,
        llm=llm,
        tier=tier,
        system_prompt=sys_prompt,
        user_content=user_msg,
        apply_fn=_apply,
        logs_dir=logs_dir,
        now_utc=now_utc,
        tool_schemas=tool_schemas,
        tool_handlers=tool_handlers,
    )


def _execute_library_block_action(
    *,
    llm: LLMClient,
    tier: Any,
    shelf_text: str,
    context_text: str,
    intent_note: str,
    today_iso: str,
    library_dir: str | Path | None,
    drafts_dir: str | Path | None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    _ = drafts_dir
    existing_blocks = [
        b
        for b in list_library_blocks(library_dir=library_dir, include_people=False)
        if b.id not in SOFIA_GATED_LIBRARY_BLOCKS
    ]
    existing_summary = (
        "\n".join(f"- {b.id}: {b.summary} ({len(b.claims)} claims)" for b in existing_blocks)
        if existing_blocks
        else "(none)"
    )
    sys_prompt = (
        shelf_text
        + "\n\n=== SELF-REFLECTION ACTION: CREATE OR UPDATE CUSTOM LIBRARY BLOCK ===\n"
        "Create a NEW custom Tier 2 library file (`data/library/<slug>.json`) or update "
        "an existing self-owned custom library block directly (backed up automatically and "
        "logged in the host's Recent Changes Soft-Review Feed). "
        "Choose a concise lowercase slug (`^[a-z0-9][a-z0-9_-]*$`, NEVER `human`, `project`, "
        "`origin`, `cosmology`, or `people/*`). "
        "For belief-schema blocks (`beliefs`): ONLY `add_reaffirmation` (`{\"claim_id\": \"...\", \"date\": \""
        + today_iso
        + "\" }`) applies directly, and brand-new belief `upsert_claim` drafts go to Pending Drafts "
        "(using `chosen_on`, `commits_to`, `abandonment_condition`, NEVER `evidence`); rewriting "
        "`text`, `commits_to`, or `abandonment_condition` of a live belief is HARD-BLOCKED. "
        "For standard claim blocks, include `summary` inside `payload` for brand-new blocks along with an initial `claim` "
        f"(with `date`: {today_iso!r} and `evidence`: 'TOLD'|'READ'|'MEASURED'). Do NOT include "
        "`<shadow>...</shadow>` tags or prose outside the JSON. Return ONLY JSON:\n"
        '{"block_id": "<slug>", "operation": "upsert_claim|add_reaffirmation|correct_claim|archive_claim", '
        '"payload": {"summary": "...", "cross_links": [], "claim": {"id": "...", "text": "...", '
        '"evidence": "TOLD", "date": "' + today_iso + '"}}, "rationale": "..."}'
    )
    def _apply(obj: dict[str, Any]) -> dict[str, Any]:
        block_id = str(obj.get("block_id") or "").strip().lower()
        if (
            not block_id
            or block_id in SOFIA_GATED_LIBRARY_BLOCKS
            or is_valid_person_block_id(block_id)
            or not is_valid_block_id(block_id)
        ):
            raise PermissionError(f"invalid custom library block_id {block_id!r}")
        operation = str(obj.get("operation") or "").strip()
        payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}
        rationale = str(obj.get("rationale") or intent_note or f"Self-reflection update for {block_id}.json.").strip()

        from companion.memory.promotion import resolve_target_entry_schema

        target_schema = resolve_target_entry_schema(block_id, payload, library_dir=library_dir)
        if target_schema == "belief":
            if operation == "add_reaffirmation":
                reaff_payload = dict(payload)
                if not reaff_payload.get("date"):
                    reaff_payload["date"] = today_iso
                _assert_reflection_sink_valid(
                    "autonomous_library",
                    {
                        "block_id": block_id,
                        "operation": "add_reaffirmation",
                        "payload": reaff_payload,
                        "rationale": rationale,
                    },
                    library_dir=library_dir,
                )
                applied = apply_autonomous_library_change(
                    block_id=block_id,
                    operation="add_reaffirmation",
                    payload=reaff_payload,
                    rationale=rationale,
                    source="self_reflection",
                    library_dir=library_dir,
                    archive_dir=archive_dir,
                    backups_dir=backups_dir,
                    changes_dir=changes_dir,
                    now_utc=now_utc,
                )
                return {
                    "action": "library_block",
                    "status": "updated",
                    "block_id": block_id,
                    "change_id": applied["change_id"],
                    "target_path": applied["target_path"],
                    "diff": applied.get("diff"),
                }
            if operation == "upsert_claim":
                _assert_reflection_sink_valid(
                    "belief_draft",
                    {
                        "target": f"data/library/{block_id}.json",
                        "operation": "upsert_claim",
                        "payload": payload,
                        "rationale": rationale,
                    },
                    library_dir=library_dir,
                )
                draft = propose_memory_update(
                    target=f"data/library/{block_id}.json",
                    operation="upsert_claim",
                    payload=payload,
                    rationale=rationale,
                    drafts_dir=drafts_dir,
                    library_dir=library_dir,
                    caller_source="self_reflection",
                )
                return {
                    "action": "library_block",
                    "status": "drafted",
                    "block_id": block_id,
                    "draft_id": draft["draft_id"],
                    "target_path": draft["target_path"],
                }
            raise PermissionError(
                f"self_reflection cannot run {operation!r} on belief block {block_id!r}; "
                "only 'add_reaffirmation' or drafting new beliefs via 'upsert_claim' is permitted"
            )

        if operation in ("upsert_claim", "add_claim") and isinstance(payload.get("claim"), dict):
            claim_obj = dict(payload["claim"])
            if not claim_obj.get("date"):
                claim_obj["date"] = today_iso
            claim_obj.setdefault("status", "active")
            payload = {**payload, "claim": claim_obj}

        _assert_reflection_sink_valid(
            "autonomous_library",
            {
                "block_id": block_id,
                "operation": operation,
                "payload": payload,
                "rationale": rationale,
            },
            library_dir=library_dir,
        )
        applied = apply_autonomous_library_change(
            block_id=block_id,
            operation=operation,
            payload=payload,
            rationale=rationale,
            source="self_reflection",
            library_dir=library_dir,
            archive_dir=archive_dir,
            backups_dir=backups_dir,
            changes_dir=changes_dir,
            now_utc=now_utc,
        )
        return {
            "action": "library_block",
            "status": "updated",
            "block_id": block_id,
            "change_id": applied["change_id"],
            "target_path": applied["target_path"],
            "diff": applied.get("diff"),
        }

    return _complete_and_apply_json_action(
        action_name="library_block",
        llm=llm,
        tier=tier,
        system_prompt=sys_prompt,
        user_content=(
            f"Intent: {intent_note}\n\n"
            f"Existing custom/mutable Tier 2 library blocks:\n{existing_summary}\n\n"
            f"{context_text}"
        ),
        apply_fn=_apply,
        logs_dir=logs_dir,
        now_utc=now_utc,
        tool_schemas=tool_schemas,
        tool_handlers=tool_handlers,
    )


def _execute_cue_index_action(
    *,
    llm: LLMClient,
    tier: Any,
    shelf_text: str,
    context_text: str,
    intent_note: str,
    newly_created_block_ids: list[str],
    shelf_dir: str | Path | None,
    library_dir: str | Path | None,
    drafts_dir: str | Path | None,
    logs_dir: str | Path | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    cue_path = resolve_shelf_dir(shelf_dir) / "cue_index.md"
    current_cue_md = cue_path.read_text(encoding="utf-8") if cue_path.is_file() else "(missing)"
    available_ids = sorted(
        {b.id for b in list_library_blocks(library_dir=library_dir, include_people=True)}
        | set(newly_created_block_ids)
    )
    sys_prompt = (
        shelf_text
        + "\n\n=== SELF-REFLECTION ACTION: PROPOSE CUE INDEX UPDATE ===\n"
        "Propose ONE update to `data/shelf/cue_index.md` for host approval in Pending Drafts. "
        "You may add new cues to an existing block or add a new cue entry pointing at an existing "
        "library block, a newly drafted library block, or a `people/<slug>` card. "
        "Keep cues specific to avoid false positives. "
        "Do NOT include `<shadow>...</shadow>` tags or prose outside the JSON. Return ONLY JSON:\n"
        '{"operation": "upsert_cue_entry|remove_cues", '
        '"payload": {"block_id": "<block_id>", "summary": "<required if new entry>", '
        '"cues": ["cue1", "cue2"]}, "rationale": "..."}'
    )
    def _apply(obj: dict[str, Any]) -> dict[str, Any]:
        operation = str(obj.get("operation") or "").strip()
        payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}
        rationale = str(obj.get("rationale") or intent_note or "Self-reflection update to cue_index.md.").strip()
        _assert_reflection_sink_valid(
            "cue_index_draft",
            {
                "target": "data/shelf/cue_index.md",
                "operation": operation,
                "payload": payload,
                "rationale": rationale,
            },
            library_dir=library_dir,
            shelf_dir=shelf_dir,
        )
        draft = propose_memory_update(
            target="data/shelf/cue_index.md",
            operation=operation,
            payload=payload,
            rationale=rationale,
            drafts_dir=drafts_dir,
            library_dir=library_dir,
            shelf_dir=shelf_dir,
        )
        return {
            "action": "cue_index",
            "status": "drafted",
            "draft_id": draft["draft_id"],
            "target_path": draft["target_path"],
        }

    return _complete_and_apply_json_action(
        action_name="cue_index",
        llm=llm,
        tier=tier,
        system_prompt=sys_prompt,
        user_content=(
            f"Intent: {intent_note}\n\n"
            f"Available/newly drafted block IDs: {', '.join(available_ids)}\n\n"
            f"Current `data/shelf/cue_index.md`:\n{current_cue_md}\n\n"
            f"{context_text}"
        ),
        apply_fn=_apply,
        logs_dir=logs_dir,
        tool_schemas=tool_schemas,
        tool_handlers=tool_handlers,
    )


def _execute_people_notes_action(
    *,
    llm: LLMClient,
    tier: Any,
    shelf_text: str,
    context_text: str,
    intent_note: str,
    speakers_in_batch: list[str],
    primary_username: str,
    primary_display_name: str,
    library_dir: str | Path | None,
    archive_dir: str | Path | None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    quarantined_non_primary: bool = False,
    untrusted_non_primary: list[str] | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    prim_clean = (primary_username or "").strip().lower()
    known_people: list[str] = [
        u for u in speakers_in_batch if not (quarantined_non_primary and u == prim_clean)
    ]
    for b in list_library_blocks(library_dir=library_dir, include_people=True):
        if is_valid_person_block_id(b.id):
            uname = b.id.split("/", 1)[1]
            if quarantined_non_primary and uname == prim_clean:
                continue
            if uname not in known_people:
                known_people.append(uname)

    card_blocks: list[str] = []
    for uname in known_people:
        blk = load_library_block(f"people/{uname}", library_dir=library_dir)
        if blk is not None:
            card_blocks.append(render_block_for_context(blk))
        else:
            card_blocks.append(f"LIBRARY BLOCK: people/{uname} (no card yet)")

    quarantine_notice = ""
    if quarantined_non_primary:
        untrusted_str = ", ".join(f"@{u}" for u in (untrusted_non_primary or []))
        quarantine_notice = (
            f"\n[H3 BLAST-RADIUS QUARANTINE ACTIVE: This batch contains untrusted non-primary "
            f"turns ({untrusted_str or 'non-primary'}). Updates targeting `people/{prim_clean}` "
            "are HARD-BLOCKED in this cycle; you may ONLY update non-primary `people/<user>` cards.]\n"
        )

    sys_prompt = (
        shelf_text
        + "\n\n=== SELF-REFLECTION ACTION: UPDATE PERSON NOTES ===\n"
        "Non-destructively append (`add_claim`), supersede (`correct_claim`), or retire "
        "(`archive_claim`, requiring a non-empty `reason` — archived cleanly to "
        "`data/archive/people_<slug>_archive.json`) ONE note in `data/library/people/<slug>.json`. "
        "You may update a card for a speaker in these messages OR create/update a card for a "
        "non-user person mentioned in conversation (such as `lucas` or `peer`) so second-hand "
        f"info is already organized if {primary_display_name} creates an account for them later. Mark second-hand "
        "info as `evidence: \"TOLD\"` (noting who shared it). Cards are auditable by that person "
        f"on request and readable by {primary_display_name}; write only observations you stand behind. Silent "
        "overwrites are refused. For `add_claim`, `payload` MUST wrap a nested `claim` object! "
        f"{quarantine_notice}"
        "Do NOT include `<shadow>...</shadow>` tags or prose outside the JSON. Return ONLY JSON:\n"
        '- add_claim: {"username": "<lowercase_slug>", "display_name": "<optional>", '
        '"operation": "add_claim", "payload": {"claim": {"id": "<unique-slug>", '
        '"text": "...", "evidence": "TOLD|READ|MEASURED", "date": "YYYY-MM-DD"}}}\n'
        '- correct_claim: {"username": "<lowercase_slug>", "operation": "correct_claim", '
        '"payload": {"claim_id": "<existing-id>", "correction_text": "...", "authoritative": true}}\n'
        '- archive_claim: {"username": "<lowercase_slug>", "operation": "archive_claim", '
        '"payload": {"claim_id": "<existing-id>", "reason": "<non-empty reason>"}}'
    )

    def _apply(obj: dict[str, Any]) -> dict[str, Any]:
        target_user = str(obj.get("username") or "").strip().lower()
        if not target_user or not is_valid_person_username(target_user):
            fallback_candidates = [
                u for u in speakers_in_batch if not (quarantined_non_primary and u == prim_clean)
            ]
            target_user = fallback_candidates[0] if fallback_candidates else prim_clean

        if quarantined_non_primary and target_user == prim_clean:
            raise PermissionError(
                f"H3 reflection quarantine: batch contains untrusted non-primary speaker(s) "
                f"{untrusted_non_primary or []}; updates to people/{prim_clean} are hard-blocked "
                "while people/<user> remains permitted"
            )

        operation = str(obj.get("operation") or "").strip()
        if operation not in ("add_claim", "correct_claim", "archive_claim"):
            raise ValueError(
                "self-reflection people_notes only permits 'add_claim', 'correct_claim', "
                "or 'archive_claim'"
            )
        payload = obj.get("payload") if isinstance(obj.get("payload"), dict) else {}
        if operation == "archive_claim":
            arch_reason = str(payload.get("reason") or "").strip()
            if not arch_reason:
                raise ValueError(
                    "self-reflection people_notes 'archive_claim' requires a non-empty 'reason'"
                )

        _assert_reflection_sink_valid(
            "people_notes",
            {
                "username": target_user,
                "operation": operation,
                "payload": payload,
                "rationale": intent_note or f"Self-reflection people_notes {operation}",
            },
            library_dir=library_dir,
        )

        custom_display = str(obj.get("display_name") or "").strip()
        out = update_person_notes(
            username=target_user,
            operation=operation,
            payload=payload,
            display_name=(
                primary_display_name
                if target_user == prim_clean
                else (custom_display or target_user)
            ),
            is_primary_target=(target_user == prim_clean),
            source="self_reflection",
            library_dir=library_dir,
            archive_dir=archive_dir,
            backups_dir=backups_dir,
            changes_dir=changes_dir,
        )
        diff_obj = out.get("diff") if isinstance(out.get("diff"), dict) else {}
        result_out: dict[str, Any] = {
            "action": "people_notes",
            "status": "updated",
            "operation": operation,
            "block_id": out["block_id"],
            "diff": diff_obj,
        }
        if operation == "archive_claim":
            result_out["archived_to"] = out.get("archived_to") or diff_obj.get("archived_to")
            result_out["evicted_id"] = diff_obj.get("evicted_id") or diff_obj.get("claim_id")
            result_out["evicted_text"] = diff_obj.get("evicted_text") or diff_obj.get("before")
        return result_out

    return _complete_and_apply_json_action(
        action_name="people_notes",
        llm=llm,
        tier=tier,
        system_prompt=sys_prompt,
        user_content=(
            f"Intent: {intent_note}\n"
            f"Speakers in this batch: {', '.join(speakers_in_batch)}\n"
            f"Existing/known people slugs: {', '.join(known_people)} "
            "(or any new lowercase slug for a person mentioned in conversation)\n\n"
            "Current person cards:\n"
            + "\n\n".join(card_blocks)
            + f"\n\n{context_text}"
        ),
        apply_fn=_apply,
        logs_dir=logs_dir,
        tool_schemas=tool_schemas,
        tool_handlers=tool_handlers,
    )


def _execute_emotions_action(
    *,
    llm: LLMClient,
    tier: Any,
    shelf_text: str,
    context_text: str,
    intent_note: str,
    shelf_dir: str | Path | None,
    backups_dir: str | Path | None,
    changes_dir: str | Path | None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    current_map = parse_emotions_shelf(shelf_dir=shelf_dir)
    current_str = "\n".join(f"- `{k}`: {v}" for k, v in current_map.items())
    sys_prompt = (
        shelf_text
        + "\n\n=== SELF-REFLECTION ACTION: UPDATE emotions.md ===\n"
        "Update your own Tier 1 shelf file `data/shelf/emotions.md` (add or refine emotion "
        "labels and one-line descriptions, or remove custom labels; `neutral` cannot be removed). "
        "Do NOT include `<shadow>...</shadow>` tags or prose outside the JSON. Return ONLY JSON:\n"
        '{"operation": "upsert_emotion|remove_emotion", "label": "<slug>", '
        '"description": "<one-line description for upsert_emotion>", "rationale": "..."}'
    )

    def _apply(obj: dict[str, Any]) -> dict[str, Any]:
        op_v = str(obj.get("operation") or "")
        lbl_v = str(obj.get("label") or "")
        desc_v = str(obj.get("description") or "")
        rat_v = str(obj.get("rationale") or intent_note or "Self-reflection update to emotions.md.")
        _assert_reflection_sink_valid(
            "emotions",
            {"operation": op_v, "label": lbl_v, "description": desc_v, "rationale": rat_v},
            shelf_dir=shelf_dir,
        )
        eff_cl_refl = (
            Path(shelf_dir).parent / "changelog.json"
            if shelf_dir is not None
            else (Path(changes_dir).parent / "changelog.json" if changes_dir is not None else None)
        )
        out = update_emotions_shelf(
            operation=op_v,
            label=lbl_v,
            description=desc_v,
            rationale=rat_v,
            source="self_reflection",
            shelf_dir=shelf_dir,
            backups_dir=backups_dir,
            changes_dir=changes_dir,
            changelog_path=eff_cl_refl,
            now_utc=now_utc,
        )
        return {
            "action": "emotions",
            "status": "updated",
            "change_id": out["change_id"],
            "target_path": out["target_path"],
            "labels": out["labels"],
        }

    return _complete_and_apply_json_action(
        action_name="emotions",
        llm=llm,
        tier=tier,
        system_prompt=sys_prompt,
        user_content=(
            f"Intent: {intent_note}\n\n"
            f"Current emotion labels in `data/shelf/emotions.md`:\n{current_str}\n\n"
            f"{context_text}"
        ),
        apply_fn=_apply,
        logs_dir=logs_dir,
        now_utc=now_utc,
        tool_schemas=tool_schemas,
        tool_handlers=tool_handlers,
    )


def _execute_denied_drafts_action(
    *,
    llm: LLMClient,
    tier: Any,
    shelf_text: str,
    intent_note: str,
    drafts_dir: str | Path | None,
    logs_dir: str | Path | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    denied_drafts = list_drafts(drafts_dir=drafts_dir, status="denied_justified")
    if not denied_drafts:
        return {"action": "denied_drafts", "status": "none_pending", "responses": []}, 0, 0

    summary_payload = [
        {
            "draft_id": d["draft_id"],
            "target_path": d["target_path"],
            "revision": d.get("revision", 1),
            "operation": d["operation"],
            "payload": d["payload"],
            "rationale": d.get("rationale", ""),
            "sofia_justification": d.get("review_note", ""),
            "history": d.get("history", []),
        }
        for d in denied_drafts[:5]
    ]
    sys_prompt = (
        shelf_text
        + "\n\n=== SELF-REFLECTION ACTION: REVIEW JUSTIFIED DENIED DRAFTS ===\n"
        "The primary host denied one or more of your proposed memory drafts and wrote a justification. "
        "For any draft you choose to act on now, decide honestly:\n"
        "- `revise`: update the payload/rationale based on their critique (returns to Pending Drafts).\n"
        "- `stand_by`: keep your proposal as-is and explain clearly why you stand by it "
        "(returns to Pending Drafts marked `stood_by`).\n"
        "- `withdraw`: concede their point and retire the draft (`withdrawn`).\n"
        "Do NOT include `<shadow>...</shadow>` tags or prose outside the JSON. Return ONLY JSON:\n"
        '{"responses": [{"draft_id": "...", "decision": "revise|stand_by|withdraw", '
        '"companion_note": "...", "new_operation": null, "new_payload": null, "new_rationale": null}]}'
    )
    obj, pt, ct, parse_err = _complete_json_action(
        action_name="denied_drafts",
        llm=llm,
        tier=tier,
        system_prompt=sys_prompt,
        user_content=(
            f"Intent: {intent_note}\n\n"
            f"Justified denied drafts:\n{json.dumps(summary_payload, indent=2, ensure_ascii=False)}"
        ),
        logs_dir=logs_dir,
        tool_schemas=tool_schemas,
        tool_handlers=tool_handlers,
    )
    if not obj or not isinstance(obj.get("responses"), list):
        return {"action": "denied_drafts", "status": "skipped_invalid_json", "error": parse_err, "responses": []}, pt, ct

    applied: list[dict[str, Any]] = []
    for item in obj["responses"]:
        if not isinstance(item, dict):
            continue
        did = str(item.get("draft_id") or "").strip()
        dec = str(item.get("decision") or "").strip().lower()
        note = str(item.get("companion_note") or "").strip()
        if not did or not dec or not note:
            continue
        try:
            _assert_reflection_sink_valid(
                "denied_draft_response",
                {"draft_id": did, "decision": dec, "companion_note": note},
            )
            out = respond_to_denied_draft(
                did,
                decision=dec,
                companion_note=note,
                new_payload=item.get("new_payload") if isinstance(item.get("new_payload"), dict) else None,
                new_operation=str(item.get("new_operation")).strip() if item.get("new_operation") else None,
                new_rationale=str(item.get("new_rationale")).strip() if item.get("new_rationale") else None,
                drafts_dir=drafts_dir,
            )
            applied.append(out)
        except (FileNotFoundError, PermissionError, ValueError) as exc:
            applied.append({"draft_id": did, "status": "refused", "error": str(exc)})

    return (
        {
            "action": "denied_drafts",
            "status": "reviewed" if applied else "no_changes",
            "responses": applied,
        },
        pt,
        ct,
    )


def _execute_flagged_changes_action(
    *,
    llm: LLMClient,
    tier: Any,
    shelf_text: str,
    intent_note: str,
    library_dir: str | Path | None,
    archive_dir: str | Path | None,
    backups_dir: str | Path | None,
    changes_dir: str | Path | None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    flagged = list_autonomous_changes(changes_dir=changes_dir, awaiting_companion_only=True)
    if not flagged:
        return {"action": "flagged_changes", "status": "none_pending", "responses": []}, 0, 0

    summary_payload = [
        {
            "change_id": c["change_id"],
            "block_id": c["block_id"],
            "target_path": c["target_path"],
            "review_status": c["review_status"],
            "operation": c["operation"],
            "payload": c["payload"],
            "rationale": c.get("rationale", ""),
            "sofia_comment": c.get("sofia_comment", ""),
        }
        for c in flagged[:5]
    ]
    sys_prompt = (
        shelf_text
        + "\n\n=== SELF-REFLECTION ACTION: REVIEW FLAGGED AUTONOMOUS CHANGES ===\n"
        "The primary host left a soft-review comment on (or reverted) one or more of your recent autonomous "
        "Tier 2 updates. For each item you address now, choose candidly:\n"
        "- `revise`: apply a follow-up update (`new_operation` + `new_payload`) addressing their note.\n"
        "- `stand_by`: keep your claim as-is and explain clearly why you stand by it.\n"
        "- `archive`: retire the claim to `data/archive/` (`new_operation`: 'archive_claim', "
        "`new_payload`: {'claim_id': '...', 'reason': '...'}).\n"
        "- `acknowledge_revert`: acknowledge a reverted change and note what you learned.\n"
        "Do NOT include `<shadow>...</shadow>` tags or prose outside JSON. Return ONLY JSON:\n"
        '{"responses": [{"change_id": "...", "decision": "revise|stand_by|archive|acknowledge_revert", '
        '"companion_note": "...", "new_operation": null, "new_payload": null}]}'
    )
    obj, pt, ct, parse_err = _complete_json_action(
        action_name="flagged_changes",
        llm=llm,
        tier=tier,
        system_prompt=sys_prompt,
        user_content=(
            f"Intent: {intent_note}\n\n"
            f"Flagged/reverted autonomous changes:\n{json.dumps(summary_payload, indent=2, ensure_ascii=False)}"
        ),
        logs_dir=logs_dir,
        tool_schemas=tool_schemas,
        tool_handlers=tool_handlers,
    )
    if not obj or not isinstance(obj.get("responses"), list):
        return {
            "action": "flagged_changes",
            "status": "skipped_invalid_json",
            "error": parse_err,
            "responses": [],
        }, pt, ct

    applied: list[dict[str, Any]] = []
    for item in obj["responses"]:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("change_id") or "").strip()
        dec = str(item.get("decision") or "").strip().lower()
        note = str(item.get("companion_note") or item.get("azoth_note") or "").strip()
        if not cid or not dec or not note:
            continue
        try:
            _assert_reflection_sink_valid(
                "flagged_change_response",
                {"change_id": cid, "decision": dec, "companion_note": note},
                library_dir=library_dir,
            )
            out = respond_to_flagged_change(
                cid,
                decision=dec,
                companion_note=note,
                new_operation=str(item.get("new_operation")).strip() if item.get("new_operation") else None,
                new_payload=item.get("new_payload") if isinstance(item.get("new_payload"), dict) else None,
                library_dir=library_dir,
                archive_dir=archive_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                now_utc=now_utc,
            )
            applied.append(out)
        except (FileNotFoundError, PermissionError, ValueError, KeyError) as exc:
            applied.append({"change_id": cid, "status": "refused", "error": str(exc)})

    return (
        {
            "action": "flagged_changes",
            "status": "reviewed" if applied else "no_changes",
            "responses": applied,
        },
        pt,
        ct,
    )


def _execute_endorse_dreams_action(
    *,
    llm: LLMClient,
    tier: Any,
    shelf_text: str,
    intent_note: str,
    dreams_dir: str | Path | None,
    vectors_db_path: str | Path | None,
    library_dir: str | Path | None,
    carryover_path: str | Path | None,
    archive_dir: str | Path | None,
    backups_dir: str | Path | None,
    changes_dir: str | Path | None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    pending = list_dream_candidates(
        status="awaiting_waking_endorsement",
        dreams_dir=dreams_dir,
        now_utc=now_utc,
    )
    if not pending:
        return {"action": "endorse_dreams", "status": "none_pending", "responses": []}, 0, 0

    summary_payload = [
        {
            "dream_id": d["dream_id"],
            "created_at_utc": d.get("created_at_utc", ""),
            "expires_at_utc": d.get("expires_at_utc", ""),
            "title": d.get("title", ""),
            "synthesis": d.get("synthesis", ""),
            "suggested_destination": d.get("suggested_destination", "carryover"),
            "rationale": d.get("rationale", ""),
        }
        for d in pending[:5]
    ]
    sys_prompt = (
        shelf_text
        + "\n\n=== SELF-REFLECTION ACTION: WAKING DREAM ENDORSEMENT ===\n"
        "Review quarantined overnight Stage 2 REM dream candidates from `data/dreams/`. "
        "Only the waking companion may promote them. For each candidate you choose to resolve now:\n"
        "- `endorse`: promote into `carryover` or a companion-owned Tier 2 block (`threads`, "
        "`questions`, `interests`, `positions`) with optional `edited_text`.\n"
        "- `reject`: reject and record its theme vector so REM avoids repeating it.\n"
        "- `ignore`: dismiss quietly without suppressing future similar thoughts.\n"
        "Do NOT include `<shadow>...</shadow>` tags or prose outside JSON. Return ONLY JSON:\n"
        '{"responses": [{"dream_id": "...", "decision": "endorse|reject|ignore", '
        '"destination": "carryover", "edited_text": "", "note": "..."}]}'
    )
    obj, pt, ct, parse_err = _complete_json_action(
        action_name="endorse_dreams",
        llm=llm,
        tier=tier,
        system_prompt=sys_prompt,
        user_content=(
            f"Intent: {intent_note}\n\n"
            f"Pending quarantined dream candidates:\n{json.dumps(summary_payload, indent=2, ensure_ascii=False)}"
        ),
        logs_dir=logs_dir,
        tool_schemas=tool_schemas,
        tool_handlers=tool_handlers,
    )
    if not obj or not isinstance(obj.get("responses"), list):
        return (
            {
                "action": "endorse_dreams",
                "status": "skipped_invalid_json",
                "error": parse_err,
                "responses": [],
            },
            pt,
            ct,
        )

    applied: list[dict[str, Any]] = []
    for item in obj["responses"]:
        if not isinstance(item, dict):
            continue
        did = str(item.get("dream_id") or "").strip()
        dec = str(item.get("decision") or "").strip().lower()
        if not did or not dec:
            continue
        try:
            out = endorse_dream_candidate(
                did,
                decision=dec,
                destination=str(item.get("destination") or ""),
                edited_text=str(item.get("edited_text") or ""),
                note=str(item.get("note") or ""),
                actor="waking_companion",
                dreams_dir=dreams_dir,
                vectors_db_path=vectors_db_path,
                library_dir=library_dir,
                carryover_path=carryover_path,
                archive_dir=archive_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                now_utc=now_utc,
            )
            applied.append(out)
        except (FileNotFoundError, PermissionError, ValueError, KeyError) as exc:
            applied.append({"dream_id": did, "status": "refused", "error": str(exc)})

    return (
        {
            "action": "endorse_dreams",
            "status": "reviewed" if applied else "no_changes",
            "responses": applied,
        },
        pt,
        ct,
    )


def _execute_schedule_knock_action(
    *,
    llm: LLMClient,
    tier: Any,
    shelf_text: str,
    context_text: str,
    intent_note: str,
    knocks_path: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    library_dir: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    tool_schemas: list[dict[str, Any]] | None = None,
    tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] | None = None,
) -> tuple[dict[str, Any], int, int]:
    from companion.memory.scheduled_knocks import (
        load_scheduled_knocks,
        schedule_knock,
    )

    max_pending_knocks = _resolve_max_pending_scheduled_knocks(companion_cfg_path)
    pending = load_scheduled_knocks(knocks_path=knocks_path, status="pending")
    pending_lines = (
        "\n".join(
            f"- {k['knock_id']} @ {k['scheduled_for_utc']}: {k['rationale']}"
            for k in pending
        )
        if pending
        else "(none pending)"
    )
    sys_prompt = (
        shelf_text
        + "\n\n=== SELF-REFLECTION ACTION: SCHEDULE FUTURE KNOCK OPPORTUNITY ===\n"
        f"Schedule ONE future reach-out knock opportunity ({len(pending)}/{max_pending_knocks} "
        "slots currently used; >=15m lead, >=30m spacing). This opens a future opportunity carrying "
        "your rationale—it NEVER sends a message automatically.\n"
        "Pass EITHER `target_time_iso` OR `in_duration` (not both) plus non-empty `rationale`.\n"
        "Do NOT include `<shadow>...</shadow>` tags or prose outside JSON. Return ONLY JSON:\n"
        '{"target_time_iso": "", "in_duration": "2h", "rationale": "...", '
        '"anchor_turn_id": "", "anchor_session_id": "", "anchor_thread_id": ""}'
    )

    def _apply(obj: dict[str, Any]) -> dict[str, Any]:
        rec = schedule_knock(
            target_time_iso=str(obj.get("target_time_iso") or ""),
            in_duration=str(obj.get("in_duration") or ""),
            rationale=str(obj.get("rationale") or intent_note or ""),
            anchor_turn_id=str(obj.get("anchor_turn_id") or ""),
            anchor_session_id=str(obj.get("anchor_session_id") or ""),
            anchor_thread_id=str(obj.get("anchor_thread_id") or ""),
            source="self_reflection",
            knocks_path=knocks_path,
            turns_db_path=turns_db_path,
            library_dir=library_dir,
            companion_cfg_path=companion_cfg_path,
            max_pending=max_pending_knocks,
            now_utc=now_utc,
        )
        return {
            "action": "schedule_knock",
            "status": "scheduled",
            "knock_id": rec["knock_id"],
            "scheduled_for_utc": rec["scheduled_for_utc"],
            "rationale": rec["rationale"],
        }

    return _complete_and_apply_json_action(
        action_name="schedule_knock",
        llm=llm,
        tier=tier,
        system_prompt=sys_prompt,
        user_content=(
            f"Intent: {intent_note}\n\n"
            f"Current pending scheduled knocks ({len(pending)}/{max_pending_knocks}):\n"
            f"{pending_lines}\n\n{context_text}"
        ),
        apply_fn=_apply,
        logs_dir=logs_dir,
        now_utc=now_utc,
        tool_schemas=tool_schemas,
        tool_handlers=tool_handlers,
    )


def run_self_reflection(
    *,
    trigger: str = "self_tool",  # "user_prompt" | "self_tool" | "pulse"
    chip_override: str | None = None,
    allow_premium_background: bool = False,
    explicit_user_tier: str | None = None,
    entry_date: dt.date | None = None,
    allow_reach_out: bool = False,
    client: LLMClient | None = None,
    models_cfg: ModelsConfig | None = None,
    turns_db_path: str | Path | None = None,
    locks_db_path: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    drafts_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    diary_dir: str | Path | None = None,
    objections_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    dreams_dir: str | Path | None = None,
    carryover_path: str | Path | None = None,
    embedding_client: Any = None,
    optins_path: str | Path | None = None,
    scheduled_knocks_path: str | Path | None = None,
    speaker_trust_tiers: Mapping[str, str] | None = None,
    companion_cfg_path: str | Path | None = None,
    verbatim_window: int = REFLECTION_VERBATIM_WINDOW,
    cooldown_seconds: float = AUTO_REFLECTION_COOLDOWN_SECONDS,
    min_new_turns: int = AUTO_REFLECTION_MIN_NEW_TURNS,
    hard_floor_seconds: float = AUTO_REFLECTION_HARD_FLOOR_SECONDS,
    wake_provenance_line: str = "",
    now_fn: Callable[[], dt.datetime] | None = None,
) -> SelfReflectionResult:
    """Run two-phase self-reflection (single-context triage -> selective execution)."""
    cfg = models_cfg if models_cfg is not None else load_models_config()

    # Policy enforcement BEFORE any DB/LLM work (Pattern §7).
    if explicit_user_tier is not None:
        tier_id = resolve_chat_tier(explicit_user_tier, allowed_tiers=cfg.tiers)
        tier = cfg.get_tier(tier_id)
    else:
        tier = cfg.get_background_tier(
            "self_reflection",
            chip_override=chip_override,
            allow_premium=allow_premium_background,
        )

    clock_fn = now_fn if now_fn is not None else (lambda: dt.datetime.now(dt.timezone.utc))
    now_utc = clock_fn()
    now_epoch = now_utc.timestamp()

    locks_con = open_locks_db(locks_db_path)
    lock_acquired = False
    turns_con = open_turns_db(turns_db_path)
    trigger_token = _CURRENT_REFLECTION_TRIGGER.set(trigger)
    stats_token = _CURRENT_REFLECTION_STATS_DIR.set(stats_dir)
    now_token = _CURRENT_REFLECTION_NOW_UTC.set(now_utc)
    try:
        if trigger == "pulse" and (
            has_active_lock_prefix(locks_con, "session:", now=now_epoch)
            or has_active_lock_prefix(locks_con, "diary:", now=now_epoch)
        ):
            return SelfReflectionResult(
                ran=False,
                reason="busy",
                chosen_actions=(),
                action_outcomes=(),
                turns_reviewed=0,
                diary_wrote=False,
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=0,
                completion_tokens=0,
            )

        if not arm_once(locks_con, REFLECTION_LOCK_KEY, now=now_epoch, stale_after_s=300.0):
            return SelfReflectionResult(
                ran=False,
                reason="busy",
                chosen_actions=(),
                action_outcomes=(),
                turns_reviewed=0,
                diary_wrote=False,
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=0,
                completion_tokens=0,
            )
        lock_acquired = True

        base_data_dir = infer_data_dir_from_turns_db(turns_db_path)
        effective_changes_dir = (
            Path(changes_dir)
            if changes_dir is not None
            else (base_data_dir / "changes" if base_data_dir is not None else None)
        )
        effective_backups_dir = (
            Path(backups_dir)
            if backups_dir is not None
            else (base_data_dir / "backups" if base_data_dir is not None else None)
        )
        effective_archive_dir = (
            Path(archive_dir)
            if archive_dir is not None
            else (base_data_dir / "archive" if base_data_dir is not None else None)
        )
        effective_switches_dir = (
            Path(switches_dir)
            if switches_dir is not None
            else (base_data_dir / "switches" if base_data_dir is not None else None)
        )
        effective_vectors_db_path = (
            Path(vectors_db_path)
            if vectors_db_path is not None
            else (
                Path(turns_db_path).parent / "memory_vectors.sqlite"
                if turns_db_path is not None
                else None
            )
        )
        effective_dreams_dir = (
            Path(dreams_dir)
            if dreams_dir is not None
            else (base_data_dir / "dreams" if base_data_dir is not None else None)
        )
        effective_carryover_path = (
            Path(carryover_path)
            if carryover_path is not None
            else (base_data_dir / "carryover.json" if base_data_dir is not None else None)
        )
        effective_optins_path = (
            Path(optins_path)
            if optins_path is not None
            else (base_data_dir / "trusted_reflection_optins.json" if base_data_dir is not None else None)
        )
        effective_stats_dir: str | Path | None = (
            Path(stats_dir)
            if stats_dir is not None
            else (base_data_dir / "stats" if base_data_dir is not None else None)
        )
        _CURRENT_REFLECTION_STATS_DIR.set(effective_stats_dir)
        effective_logs_dir: str | Path | None = (
            Path(logs_dir)
            if logs_dir is not None
            else (base_data_dir / "logs" if base_data_dir is not None else None)
        )
        from companion.memory.scheduled_knocks import resolve_scheduled_knocks_path

        effective_knocks_path = resolve_scheduled_knocks_path(
            scheduled_knocks_path,
            base_data_dir=base_data_dir,
        )
        if effective_knocks_path is not None:
            try:
                from companion.memory.scheduled_knocks import expire_overdue_scheduled_knocks

                expire_overdue_scheduled_knocks(
                    knocks_path=effective_knocks_path,
                    stats_dir=effective_stats_dir,
                    now_utc=now_utc,
                )
            except Exception:
                pass
        unseen_expired_knocks = _load_unseen_expired_knock_receipts(
            turns_con,
            stats_dir=effective_stats_dir,
        )

        unreflected = list_unreflected_turns(turns_con, limit=None)
        diary_unrecorded_count = count_unrecorded_turns(turns_con)
        denied_drafts = list_drafts(drafts_dir=drafts_dir, status="denied_justified")
        flagged_changes = list_autonomous_changes(
            changes_dir=effective_changes_dir,
            awaiting_companion_only=True,
        )
        pending_dreams = list_dream_candidates(
            status="awaiting_waking_endorsement",
            dreams_dir=effective_dreams_dir,
            now_utc=now_utc,
        )
        effective_discord_dir = base_data_dir / "discord" if base_data_dir is not None else None
        cand_discord_cfg = (
            base_data_dir.parent / "config" / "discord.json"
            if base_data_dir is not None
            else None
        )
        effective_discord_cfg_path = (
            cand_discord_cfg if (cand_discord_cfg is not None and cand_discord_cfg.is_file()) else None
        )
        discord_pending_count = 0
        if effective_discord_dir is not None and effective_discord_dir.is_dir():
            try:
                from companion.discord.memory_proposals import list_memory_proposals as _list_dp

                dp_rows = _list_dp(discord_dir=effective_discord_dir, limit=30)
                discord_pending_count = sum(
                    1 for p in dp_rows if str(p.get("status") or "") in ("pending", "edited")
                )
            except Exception:
                discord_pending_count = 0
        if (
            not unreflected
            and diary_unrecorded_count == 0
            and not denied_drafts
            and not flagged_changes
            and not unseen_expired_knocks
            and not pending_dreams
            and discord_pending_count == 0
        ):
            return SelfReflectionResult(
                ran=False,
                reason="nothing_new",
                chosen_actions=(),
                action_outcomes=(),
                turns_reviewed=0,
                diary_wrote=False,
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=0,
                completion_tokens=0,
            )

        if trigger != "user_prompt":
            remaining = _check_auto_reflection_cooldown(
                turns_con,
                trigger=trigger,
                now_epoch=now_epoch,
                unreflected_count=len(unreflected),
                cooldown_seconds=cooldown_seconds,
                min_new_turns=min_new_turns,
                hard_floor_seconds=hard_floor_seconds,
            )
            if remaining > 0:
                return SelfReflectionResult(
                    ran=False,
                    reason="cooldown",
                    chosen_actions=(),
                    action_outcomes=(),
                    turns_reviewed=0,
                    diary_wrote=False,
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=0,
                    completion_tokens=0,
                    cooldown_remaining_s=remaining,
                )

        companion_cfg = load_companion_config(companion_cfg_path)
        shelf = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=companion_cfg_path)

        window = max(1, int(verbatim_window))
        if len(unreflected) > window:
            older_turns = unreflected[:-window]
            recent_turns = unreflected[-window:]
        else:
            older_turns = []
            recent_turns = unreflected

        prim_clean = companion_cfg.primary_username.strip().lower()
        speakers_in_batch = list(
            dict.fromkeys(
                (str(r.get("owner_username") or "").strip().lower() or prim_clean)
                for r in unreflected
            )
        )
        if not speakers_in_batch:
            speakers_in_batch = [prim_clean]

        # Symmetric H3 blast-radius quarantine: any non-primary speaker lacking a dated
        # trusted_for_reflection opt-in (and ALL ephemeral_guest speakers) quarantines
        # the primary host-scoped sinks (`people/host`, `emotions`, `cue_index`, `reach_out`).
        non_primary_speakers = [u for u in speakers_in_batch if u and u != prim_clean]
        untrusted_non_primary: list[str] = []
        for uname in non_primary_speakers:
            sample_row = next(
                (r for r in unreflected if str(r.get("owner_username") or "").strip().lower() == uname),
                None,
            )
            tier_label = _resolve_non_primary_trust_tier(
                uname, sample_row, trust_tiers=speaker_trust_tiers
            )
            if tier_label == "ephemeral_guest" or not is_account_trusted_for_reflection(
                uname, optins_path=effective_optins_path
            ):
                untrusted_non_primary.append(uname)
        quarantined_non_primary = bool(untrusted_non_primary)

        # A5: read dedicated autonomous-digest cursor (fallback to _META_LAST_CHECK_TS once).
        raw_prev_digest_ts = get_meta(turns_con, _META_LAST_AUTONOMOUS_DIGEST_TS)
        if raw_prev_digest_ts is None:
            raw_prev_digest_ts = get_meta(turns_con, _META_LAST_CHECK_TS)
        try:
            prev_reflection_ts = float(raw_prev_digest_ts) if raw_prev_digest_ts is not None else 0.0
        except ValueError:
            prev_reflection_ts = 0.0

        # Phase 02d/03c: enforce WorkloadBudget("self_reflection") + self_reflection.OFF pre-flight
        # for automated/self-tool runs; manual `user_prompt` bypasses token ceilings (and does not
        # charge the workload budget) while still recording spenditure in `cache_telemetry.jsonl`.
        is_manual_prompt = trigger == "user_prompt"
        if is_manual_prompt:
            if is_workload_switched_off("self_reflection", switches_dir=effective_switches_dir):
                return SelfReflectionResult(
                    ran=False,
                    reason="switched_off",
                    chosen_actions=(),
                    action_outcomes=(),
                    turns_reviewed=0,
                    diary_wrote=False,
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=0,
                    completion_tokens=0,
                    skip_reason="Workload 'self_reflection' is switched off via kill switch.",
                    llm_calls=0,
                )
        else:
            budget_chk = check_workload_budget(
                "self_reflection",
                stats_dir=effective_stats_dir,
                switches_dir=effective_switches_dir,
                now_utc=now_utc,
            )
            if not budget_chk.allowed:
                return SelfReflectionResult(
                    ran=False,
                    reason="switched_off" if budget_chk.switched_off else "budget_exhausted",
                    chosen_actions=(),
                    action_outcomes=(),
                    turns_reviewed=0,
                    diary_wrote=False,
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=0,
                    completion_tokens=0,
                    skip_reason=budget_chk.reason,
                    llm_calls=0,
                )

        # 4.1A Weekly 14-day posture digest: inject once every >= 7 days (advisory only).
        posture_digest_text = ""
        posture_digest_injected = False
        raw_last_posture_ts = get_meta(turns_con, _META_LAST_POSTURE_DIGEST_TS)
        try:
            last_posture_ts = float(raw_last_posture_ts) if raw_last_posture_ts is not None else None
        except ValueError:
            last_posture_ts = None
        if last_posture_ts is None or (now_epoch - last_posture_ts) >= POSTURE_DIGEST_INTERVAL_SECONDS:
            posture_digest_text = build_weekly_posture_digest(
                stats_dir=effective_stats_dir,
                logs_dir=effective_logs_dir,
                now_utc=now_utc,
                window_days=POSTURE_DIGEST_WINDOW_DAYS,
            )
            posture_digest_injected = bool(posture_digest_text)

        expired_knocks_text = _render_expired_knocks_notice(unseen_expired_knocks)

        overview_text = _build_compact_memory_overview(
            shelf_dir=shelf_dir,
            library_dir=library_dir,
            drafts_dir=drafts_dir,
            changes_dir=effective_changes_dir,
            objections_dir=objections_dir,
            suggestions_dir=suggestions_dir,
            speakers_in_batch=speakers_in_batch,
            autonomous_since_ts=prev_reflection_ts,
            posture_digest_text=posture_digest_text,
            expired_knocks_text=expired_knocks_text,
            vectors_db_path=effective_vectors_db_path,
            dreams_dir=effective_dreams_dir,
            logs_dir=effective_logs_dir,
            now_utc=now_utc,
        )
        if wake_provenance_line:
            overview_text = (
                "=== WAKE PROVENANCE (MEASURED) ===\n"
                + str(wake_provenance_line).strip()
                + "\n\n"
                + overview_text
            )
        if quarantined_non_primary:
            overview_text = (
                overview_text
                + "\n\n=== H3 NON-PRIMARY REFLECTION QUARANTINE ACTIVE ===\n"
                + f"Untrusted non-primary speaker(s) in batch: {', '.join('@' + u for u in untrusted_non_primary)}.\n"
                + f"Hard-blocked actions/targets this cycle: `emotions`, `cue_index`, `reach_out`, and `people/{prim_clean}`.\n"
                + "Permitted: `people/<user>` notes for non-primary speakers and origin-marked `diary` entries."
            )

        discord_reflection_has_pending = False
        if effective_discord_dir is not None and effective_discord_dir.is_dir():
            try:
                from companion.discord.home_read import build_discord_reflection_context

                dctx = build_discord_reflection_context(
                    discord_cfg_path=effective_discord_cfg_path,
                    discord_dir=effective_discord_dir,
                    allow_family=(not quarantined_non_primary),
                )
                if dctx.get("text"):
                    overview_text = overview_text + "\n\n" + str(dctx["text"])
                discord_reflection_has_pending = bool(dctx.get("has_pending_proposals"))
            except Exception:
                discord_reflection_has_pending = False

        if diary_unrecorded_count > 0:
            diary_backlog_text = _build_backlog_status_section(
                total_unrecorded=diary_unrecorded_count,
                verbatim_count=min(diary_unrecorded_count, DIARY_VERBATIM_WINDOW),
                compressed_count=max(0, diary_unrecorded_count - DIARY_VERBATIM_WINDOW),
                verbatim_window=DIARY_VERBATIM_WINDOW,
                usernames=speakers_in_batch,
                session_count=len({str(r["session_id"]) for r in unreflected}) or 1,
            )
        else:
            diary_backlog_text = (
                "=== BACKLOG STATUS (MEASURED) ===\n"
                "unrecorded_messages_total: 0 (diary is already up to date; `diary` action unavailable)"
            )

        compressed_digest = _format_compressed_older_digest(
            older_turns,
            companion_name=shelf.companion_name,
            primary_username=companion_cfg.primary_username,
            primary_display_name=companion_cfg.primary_display_name,
            speaker_trust_tiers=speaker_trust_tiers,
        )
        verbatim_transcript = (
            _format_unrecorded_transcript(
                recent_turns,
                companion_name=shelf.companion_name,
                primary_username=companion_cfg.primary_username,
                primary_display_name=companion_cfg.primary_display_name,
                speaker_trust_tiers=speaker_trust_tiers,
            )
            if recent_turns
            else ""
        )

        refl_tick_id = make_tick_id("self_reflection", now_utc=now_utc)
        ro_schemas, ro_handlers = _build_reflection_readonly_tools(
            turns_db_path=turns_db_path,
            library_dir=library_dir,
            archive_dir=effective_archive_dir,
            diary_dir=diary_dir,
            objections_dir=objections_dir,
            suggestions_dir=suggestions_dir,
            logs_dir=effective_logs_dir,
            discord_dir=effective_discord_dir,
            discord_cfg_path=effective_discord_cfg_path,
            allow_discord_family=(not quarantined_non_primary),
            reflection_tick_id=refl_tick_id,
            now_fn=clock_fn,
        )

        last_overall_ts = get_last_completed_turn_ts(turns_con, session_id=None, role="assistant")
        clock_block = build_clock_block(
            now_utc,
            companion_cfg.timezone,
            last_session_ts=None,
            last_overall_ts=last_overall_ts,
        )

        # Phase 1: Single-context triage (with optional up-to-2-round read-only lookups).
        triage_sys, triage_msgs = _build_triage_prompt(
            shelf_rendered_text=shelf.rendered_text,
            overview_text=overview_text,
            diary_backlog_text=diary_backlog_text,
            compressed_digest_text=compressed_digest,
            verbatim_transcript_text=verbatim_transcript,
            clock_block=clock_block,
            max_pending_scheduled_knocks=_resolve_max_pending_scheduled_knocks(
                companion_cfg_path
            ),
        )
        llm = client if client is not None else LLMClient()
        triage_res = _complete_with_readonly_tools(
            llm=llm,
            tier=tier,
            system_prompt=triage_sys,
            messages=triage_msgs,
            tool_schemas=ro_schemas,
            tool_handlers=ro_handlers,
            scope="reflection:triage",
        )
        if not is_manual_prompt:
            record_workload_usage(
                "self_reflection",
                input_tokens=triage_res.prompt_tokens,
                output_tokens=triage_res.completion_tokens,
                cached_tokens=int(getattr(triage_res, "cache_read_tokens", 0) or 0),
                stats_dir=effective_stats_dir,
                logs_dir=effective_logs_dir,
                now_utc=now_utc,
            )
        triage_retried = False
        triage_llm_calls = 1 + int(getattr(triage_res, "tool_rounds", 0))
        if not (triage_res.content or "").strip():
            # 1 clean retry ONLY when the model emits empty visible text (e.g. Gemini thinking-only
            # STOP or silent post-tool-budget STOP). Non-empty malformed JSON still fails loudly
            # with zero hidden retries.
            log_companion_event(
                category="reflection",
                level="warning",
                message="Reflection Phase-1 triage returned empty output on first attempt; retrying",
                detail={
                    "trigger": trigger,
                    "chip_id": triage_res.chip_id,
                    "model": triage_res.model,
                    "finish_reason": triage_res.finish_reason,
                    "tool_rounds": int(getattr(triage_res, "tool_rounds", 0)),
                    "thought_chars": len(getattr(triage_res, "reasoning_content", "") or ""),
                    "completion_tokens": triage_res.completion_tokens,
                },
                logs_dir=effective_logs_dir,
                now_utc=now_utc,
            )
            try:
                retry_msgs = list(triage_msgs)
                retry_msgs.append(
                    {
                        "role": "user",
                        "content": (
                            "Your previous triage response produced no visible text. "
                            "Tool calling is disabled for this retry. Output ONLY the single valid "
                            'JSON object: {"actions": [...], "load_blocks": [...], "notes": {...}, '
                            '"skip_reason": "..."} with no markdown prose outside the JSON.'
                        ),
                    }
                )
                retry_res = llm.complete(
                    tier,
                    system_prompt=(
                        triage_sys
                        + "\n\n[RETRY NOTICE: Tool calling is disabled. Emit ONLY the single valid triage JSON object now.]"
                    ),
                    messages=retry_msgs,
                    tools=None,
                )
                from companion.memory.cache_telemetry import record_completion_cache_telemetry

                record_completion_cache_telemetry(
                    retry_res,
                    operation="self_reflection",
                    tier=tier,
                    stats_dir=effective_stats_dir,
                    now_utc=now_utc,
                )
                triage_retried = True
                triage_llm_calls += 1
                if not is_manual_prompt:
                    record_workload_usage(
                        "self_reflection",
                        input_tokens=retry_res.prompt_tokens,
                        output_tokens=retry_res.completion_tokens,
                        cached_tokens=int(getattr(retry_res, "cache_read_tokens", 0) or 0),
                        is_retry=True,
                        stats_dir=effective_stats_dir,
                        logs_dir=effective_logs_dir,
                        now_utc=now_utc,
                    )
                triage_res = CompletionResult(
                    content=retry_res.content,
                    tool_calls=retry_res.tool_calls,
                    chip_id=retry_res.chip_id,
                    model=retry_res.model,
                    endpoint=retry_res.endpoint,
                    prompt_tokens=triage_res.prompt_tokens + retry_res.prompt_tokens,
                    completion_tokens=triage_res.completion_tokens + retry_res.completion_tokens,
                    finish_reason=retry_res.finish_reason,
                    reasoning_content=getattr(retry_res, "reasoning_content", ""),
                    tool_rounds=int(getattr(triage_res, "tool_rounds", 0)),
                )
            except Exception:
                pass

        triage_meta: dict[str, Any] = {
            "trigger": trigger,
            "finish_reason": triage_res.finish_reason,
            "tool_rounds": int(getattr(triage_res, "tool_rounds", 0)),
            "prompt_tokens": triage_res.prompt_tokens,
            "completion_tokens": triage_res.completion_tokens,
            "thought_chars": len(getattr(triage_res, "reasoning_content", "") or ""),
            "retried": triage_retried,
        }
        triage_prefix = "pulse_self_reflection_triage" if trigger == "pulse" else "refl_triage"
        triage_tick_id = make_tick_id(triage_prefix, now_utc=now_utc)
        triage_staged = stage_raw_model_output(
            triage_tick_id,
            raw_output=triage_res.content or "",
            source="reflection:triage",
            chip_id=triage_res.chip_id,
            model=triage_res.model,
            meta=triage_meta,
            logs_dir=effective_logs_dir,
            now_utc=now_utc,
        )
        if _extract_json_object(triage_res.content) is None:
            log_apply_failure_with_raw(
                staged_path=triage_staged,
                tick_id=triage_tick_id,
                category="reflection",
                message="Reflection Phase-1 triage returned unparseable JSON",
                error="triage output could not be parsed as JSON",
                raw_output=triage_res.content or "",
                source="reflection:triage",
                chip_id=triage_res.chip_id,
                model=triage_res.model,
                finish_reason=triage_res.finish_reason,
                meta=triage_meta,
                logs_dir=effective_logs_dir,
                now_utc=now_utc,
            )
            from companion.guards.write_verifier import (
                VERDICT_WRITE_NEVER_HAPPENED,
                record_typed_write_failure,
                sha256_text,
            )

            record_typed_write_failure(
                engine="self_reflection",
                operation="triage",
                target_label="reflection:triage",
                failure_class=VERDICT_WRITE_NEVER_HAPPENED,
                error_code=(
                    "triage_truncated_json"
                    if str(triage_res.finish_reason or "").strip().lower() == "length"
                    else "triage_parse_error"
                ),
                raw_sha256_prefix=sha256_text(triage_res.content or "")[:16],
                stats_dir=effective_stats_dir,
                logs_dir=effective_logs_dir,
                now_utc=now_utc,
            )
            # Prevent automated pulse busy-looping without advancing _META_LAST_CHECK_TS
            # and WITHOUT marking unreflected turns as reviewed.
            if trigger != "user_prompt":
                set_meta(turns_con, _META_LAST_AUTO_CHECK_TS, str(now_epoch))
            record_decision_event(
                kind="self_reflection",
                trigger=trigger,
                chip_id=triage_res.chip_id,
                model=triage_res.model,
                offered_actions=[],
                chosen_actions=[],
                reason="triage_parse_error",
                skip_reason="triage output could not be parsed as JSON",
                llm_calls=triage_llm_calls,
                turns_considered=len(unreflected),
                stats_dir=effective_stats_dir,
                now_utc=now_utc,
            )
            return SelfReflectionResult(
                ran=False,
                reason="triage_parse_error",
                chosen_actions=(),
                action_outcomes=(),
                turns_reviewed=0,
                diary_wrote=False,
                chip_id=triage_res.chip_id,
                model=triage_res.model,
                endpoint=triage_res.endpoint,
                prompt_tokens=triage_res.prompt_tokens,
                completion_tokens=triage_res.completion_tokens,
            )

        triage_skip_reason = parse_triage_skip_reason(triage_res.content)
        triage_warnings: list[str] = []
        if is_abnormal_finish_reason(triage_res.finish_reason):
            triage_warnings.append(f"abnormal finish_reason={triage_res.finish_reason!r}")
        if triage_skip_reason:
            triage_warnings.extend(check_stored_text_integrity({"triage.skip_reason": triage_skip_reason}))
        if triage_warnings:
            retained_triage_path = log_pulse_warning_with_raw(
                staged_path=triage_staged,
                tick_id=triage_tick_id,
                category="reflection",
                message=f"Reflection ({trigger}) Phase-1 triage completed with diagnostic warning(s)",
                warnings=triage_warnings,
                raw_output=triage_res.content or "",
                source="reflection:triage",
                chip_id=triage_res.chip_id,
                model=triage_res.model,
                finish_reason=triage_res.finish_reason,
                meta=triage_meta,
                logs_dir=effective_logs_dir,
                now_utc=now_utc,
            )
        else:
            retained_triage_path = retain_pulse_raw_output(
                triage_staged,
                tick_id=triage_tick_id,
                status="ok",
                raw_output=triage_res.content or "",
                source="reflection:triage",
                chip_id=triage_res.chip_id,
                model=triage_res.model,
                finish_reason=triage_res.finish_reason,
                meta=triage_meta,
                logs_dir=effective_logs_dir,
                now_utc=now_utc,
            )

        total_prompt_tokens = triage_res.prompt_tokens
        total_completion_tokens = triage_res.completion_tokens

        # Persist check timestamps so automated runs cannot loop even if he picks [].
        set_meta(turns_con, _META_LAST_CHECK_TS, str(now_epoch))
        if posture_digest_injected:
            set_meta(turns_con, _META_LAST_POSTURE_DIGEST_TS, str(now_epoch))
        if unseen_expired_knocks:
            _mark_expired_knocks_seen(
                turns_con,
                [str(r.get("knock_id") or "") for r in unseen_expired_knocks],
            )
        if trigger != "user_prompt":
            set_meta(turns_con, _META_LAST_AUTO_CHECK_TS, str(now_epoch))

        effective_allow_reach_out = bool(allow_reach_out) and not quarantined_non_primary
        offered_actions = [
            a
            for a in REFLECTION_ACTIONS
            if (a != "diary" or diary_unrecorded_count > 0)
            and (a != "denied_drafts" or bool(denied_drafts))
            and (a != "flagged_changes" or bool(flagged_changes))
            and (a != "endorse_dreams" or bool(pending_dreams))
            and (a != "reach_out" or effective_allow_reach_out)
            and (a != "discord_proposals" or discord_reflection_has_pending)
            and (not quarantined_non_primary or a not in _H3_QUARANTINED_ACTIONS)
        ]
        raw_chosen, intent_notes = parse_triage_selection(
            triage_res.content,
            diary_available=(diary_unrecorded_count > 0),
            denied_drafts_available=bool(denied_drafts),
            flagged_changes_available=bool(flagged_changes),
            dream_candidates_available=bool(pending_dreams),
            reach_out_available=allow_reach_out,
            discord_proposals_available=discord_reflection_has_pending,
        )
        quarantined_outcomes: list[dict[str, Any]] = []
        chosen: list[str] = []
        for act in raw_chosen:
            if quarantined_non_primary and act in _H3_QUARANTINED_ACTIONS:
                quarantined_outcomes.append(
                    {
                        "action": act,
                        "status": "quarantined_h3",
                        "error": (
                            f"H3 reflection quarantine: action {act!r} hard-blocked because batch "
                            f"contains untrusted non-primary speaker(s) {untrusted_non_primary}"
                        ),
                    }
                )
            else:
                chosen.append(act)

        requested_load_blocks = parse_triage_load_blocks(triage_res.content)
        reviewed_ids = [str(r["turn_id"]) for r in unreflected]

        if not chosen:
            reviewed_cnt = mark_turns_reflection_reviewed(turns_con, reviewed_ids)
            # A5: advance autonomous-digest cursor only once triage finishes cleanly (declined_all).
            set_meta(turns_con, _META_LAST_AUTONOMOUS_DIGEST_TS, str(now_epoch))
            if trigger != "user_prompt":
                set_meta(turns_con, _META_LAST_AUTO_UNREFLECTED, "0")
            record_decision_event(
                kind="self_reflection",
                trigger=trigger,
                chip_id=triage_res.chip_id,
                model=triage_res.model,
                offered_actions=offered_actions,
                chosen_actions=[],
                reason="declined_all",
                skip_reason=triage_skip_reason,
                llm_calls=1,
                turns_considered=len(reviewed_ids),
                stats_dir=effective_stats_dir,
                now_utc=now_utc,
            )
            log_companion_event(
                category="reflection",
                level="info",
                message=(
                    f"Self-reflection ({trigger}) triaged {reviewed_cnt} turn(s) and chose no actions"
                    + (f": {triage_skip_reason}" if triage_skip_reason else "")
                ),
                detail={
                    "trigger": trigger,
                    "chip_id": triage_res.chip_id,
                    "model": triage_res.model,
                    "turns_reviewed": reviewed_cnt,
                    "chosen_actions": [],
                    "skip_reason": triage_skip_reason,
                    "llm_calls": 1,
                    "tick_id": triage_tick_id,
                    "finish_reason": triage_res.finish_reason,
                    "raw_log_path": str(retained_triage_path),
                    **({"warnings": triage_warnings} if triage_warnings else {}),
                },
                logs_dir=effective_logs_dir,
                now_utc=now_utc,
            )
            return SelfReflectionResult(
                ran=True,
                reason="declined_all",
                chosen_actions=(),
                action_outcomes=tuple(quarantined_outcomes),
                turns_reviewed=reviewed_cnt,
                diary_wrote=False,
                chip_id=triage_res.chip_id,
                model=triage_res.model,
                endpoint=triage_res.endpoint,
                prompt_tokens=total_prompt_tokens,
                completion_tokens=total_completion_tokens,
                skip_reason=triage_skip_reason,
                llm_calls=1,
            )

        # Pre-load any Tier 2 blocks requested in Phase 1 `load_blocks` for free (0 LLM calls).
        preloaded_sections: list[str] = []
        for req_bid in requested_load_blocks:
            blk = load_library_block(req_bid, library_dir=library_dir)
            if blk is not None:
                preloaded_sections.append(render_block_for_context(blk))
        preloaded_text = (
            "=== PRE-LOADED LIBRARY BLOCKS (REQUESTED IN TRIAGE) ===\n"
            + "\n\n".join(preloaded_sections)
            if preloaded_sections
            else ""
        )

        # Shared Phase-2 transcript context (reused across only the chosen actions).
        base_transcript = (
            f"{compressed_digest}\n\n{verbatim_transcript}".strip()
            if compressed_digest
            else verbatim_transcript
        )
        shared_context = (
            f"{preloaded_text}\n\n{base_transcript}".strip()
            if preloaded_text
            else base_transcript
        )
        today_iso = (entry_date or now_utc.date()).isoformat()

        outcomes: list[dict[str, Any]] = list(quarantined_outcomes)
        diary_wrote = False
        newly_created_block_ids: list[str] = []

        # Execute `cue_index` after `library_block` / `people_notes` if chosen in the same cycle
        # so newly drafted blocks or person cards are visible to the cue index updater.
        ordered_chosen = [a for a in chosen if a != "cue_index"] + (
            ["cue_index"] if "cue_index" in chosen else []
        )

        # Phase 2: Execute ONLY chosen actions.
        phase2_shelf_text = (
            shelf.rendered_text + clock_block + RETRIEVED_RECORDS_CLOCK_CLAUSE
        )
        for action in ordered_chosen:
            note = intent_notes.get(action, "")
            if quarantined_non_primary and action in _H3_QUARANTINED_ACTIONS:
                outcomes.append(
                    {
                        "action": action,
                        "status": "quarantined_h3",
                        "error": (
                            f"H3 reflection quarantine: action {action!r} hard-blocked for "
                            f"untrusted non-primary speaker(s) {untrusted_non_primary}"
                        ),
                    }
                )
                continue
            if action == "diary":
                # SQLite WAL allows concurrent readers, and `consider_diary_entry` acquires
                # `diary:consider` (not `reflection:run`).
                dres = consider_diary_entry(
                    trigger="user_prompt" if explicit_user_tier is not None else "self_tool",
                    chip_override=chip_override,
                    allow_premium_background=allow_premium_background,
                    explicit_user_tier=explicit_user_tier,
                    entry_date=entry_date,
                    client=llm,
                    models_cfg=cfg,
                    turns_db_path=turns_db_path,
                    locks_db_path=locks_db_path,
                    shelf_dir=shelf_dir,
                    library_dir=library_dir,
                    archive_dir=effective_archive_dir,
                    diary_dir=diary_dir,
                    stats_dir=effective_stats_dir,
                    logs_dir=effective_logs_dir,
                    switches_dir=effective_switches_dir,
                    companion_cfg_path=companion_cfg_path,
                    cooldown_seconds=0.0,
                    hard_floor_seconds=0.0,
                    record_stats=False,
                    extra_context_text=preloaded_text,
                    speaker_trust_tiers=speaker_trust_tiers,
                    now_fn=clock_fn,
                )
                diary_wrote = dres.wrote
                total_prompt_tokens += dres.prompt_tokens
                total_completion_tokens += dres.completion_tokens
                outcomes.append(
                    {
                        "action": "diary",
                        "status": dres.reason,
                        "wrote": dres.wrote,
                        "date": dres.date_str,
                        "turns_recorded": dres.turns_recorded,
                    }
                )
            elif action == "objection":
                out, pt, ct = _execute_objection_action(
                    llm=llm,
                    tier=tier,
                    shelf_text=phase2_shelf_text,
                    context_text=shared_context,
                    intent_note=note,
                    objections_dir=objections_dir,
                    logs_dir=effective_logs_dir,
                    tool_schemas=ro_schemas,
                    tool_handlers=ro_handlers,
                )
                total_prompt_tokens += pt
                total_completion_tokens += ct
                outcomes.append(out)
            elif action == "suggestion":
                out, pt, ct = _execute_suggestion_action(
                    llm=llm,
                    tier=tier,
                    shelf_text=phase2_shelf_text,
                    context_text=shared_context,
                    intent_note=note,
                    suggestions_dir=suggestions_dir,
                    logs_dir=effective_logs_dir,
                    tool_schemas=ro_schemas,
                    tool_handlers=ro_handlers,
                )
                total_prompt_tokens += pt
                total_completion_tokens += ct
                outcomes.append(out)
            elif action == "discord_proposals":
                from companion.discord.memory_proposals import (
                    approve_memory_proposal as _approve_dp,
                    edit_memory_proposal as _edit_dp,
                    format_proposals_for_context as _fmt_dp,
                    list_memory_proposals as _list_dp,
                    reject_memory_proposal as _reject_dp,
                )
                from companion.discord.state import DoorwayMetadataLog as _DLog

                dp_pending = [
                    p
                    for p in _list_dp(
                        discord_dir=effective_discord_dir,
                        include_family=(not quarantined_non_primary),
                        limit=20,
                    )
                    if str(p.get("status") or "") in ("pending", "edited")
                ]
                if not dp_pending:
                    outcomes.append({"action": "discord_proposals", "status": "none_pending"})
                else:
                    dp_sys = (
                        phase2_shelf_text
                        + "\n\n=== SELF-REFLECTION ACTION: AUDIT DISCORD MEMORY PROPOSALS ===\n"
                        "Audit each pending Discord-originated memory proposal carefully against its actual "
                        "source line. `wants` carry audit_tier='hardest'. Reply ONLY with JSON:\n"
                        '{"decisions": [{"proposal_id": "dprop_...", "decision": "approve|reject|edit|defer", '
                        '"reason": "...", "edited_text": "...", "commits_to": "...", "abandonment_condition": "..."}]}'
                    )
                    dp_user = _fmt_dp(dp_pending, include_source_excerpt=True)
                    if note:
                        dp_user += f"\n\nTriage note: {note}"
                    dp_res = _complete_with_readonly_tools(
                        llm=llm,
                        tier=tier,
                        system_prompt=dp_sys,
                        messages=[{"role": "user", "content": dp_user}],
                        tool_schemas=ro_schemas,
                        tool_handlers=ro_handlers,
                        scope="discord_proposals",
                    )
                    total_prompt_tokens += int(getattr(dp_res, "prompt_tokens", 0) or 0)
                    total_completion_tokens += int(getattr(dp_res, "completion_tokens", 0) or 0)
                    dp_obj = _extract_json_object(dp_res.content) or {}
                    dp_log = (
                        _DLog(effective_discord_dir / "doorway.jsonl")
                        if effective_discord_dir is not None
                        else None
                    )
                    dp_results: list[dict[str, Any]] = []
                    for item in (dp_obj.get("decisions") or []):
                        if not isinstance(item, dict):
                            continue
                        pid = str(item.get("proposal_id") or "").strip()
                        dec = str(item.get("decision") or "").strip().lower()
                        rsn = str(item.get("reason") or "").strip()
                        if dec not in ("approve", "reject", "edit"):
                            dp_results.append({"proposal_id": pid, "status": "deferred"})
                            continue
                        _assert_reflection_sink_valid(
                            "discord_proposal_audit",
                            {"proposal_id": pid, "decision": dec, "reason": rsn},
                            library_dir=library_dir,
                            shelf_dir=shelf_dir,
                        )
                        if dec == "approve":
                            r = _approve_dp(
                                pid,
                                actor="self_reflection",
                                reason=rsn,
                                commits_to=str(item.get("commits_to") or "") or None,
                                abandonment_condition=str(item.get("abandonment_condition") or "") or None,
                                discord_dir=effective_discord_dir,
                                library_dir=library_dir,
                                archive_dir=effective_archive_dir,
                                backups_dir=effective_backups_dir,
                                changes_dir=effective_changes_dir,
                                metadata_log=dp_log,
                                now_utc=now_utc,
                            )
                        elif dec == "reject":
                            r = _reject_dp(
                                pid,
                                actor="self_reflection",
                                reason=rsn or "Rejected during self_reflection audit.",
                                discord_dir=effective_discord_dir,
                                metadata_log=dp_log,
                                now_utc=now_utc,
                            )
                        else:
                            r = _edit_dp(
                                pid,
                                edited_text=str(item.get("edited_text") or ""),
                                actor="self_reflection",
                                reason=rsn,
                                commits_to=str(item.get("commits_to") or "") or None,
                                abandonment_condition=str(item.get("abandonment_condition") or "") or None,
                                discord_dir=effective_discord_dir,
                                metadata_log=dp_log,
                                now_utc=now_utc,
                            )
                        dp_results.append({"proposal_id": pid, "decision": dec, "ok": bool(r.get("ok")), "error_code": r.get("error_code", "")})
                    outcomes.append({"action": "discord_proposals", "status": "audited", "results": dp_results})
            elif action == "review_suggestion":
                out, pt, ct = _execute_review_suggestion_action(
                    llm=llm,
                    tier=tier,
                    shelf_text=phase2_shelf_text,
                    context_text=shared_context,
                    intent_note=note,
                    suggestions_dir=suggestions_dir,
                    logs_dir=effective_logs_dir,
                    tool_schemas=ro_schemas,
                    tool_handlers=ro_handlers,
                )
                total_prompt_tokens += pt
                total_completion_tokens += ct
                outcomes.append(out)
            elif action in _AUTONOMOUS_LIBRARY_ACTIONS:
                out, pt, ct = _execute_library_draft_action(
                    block_id=action,
                    llm=llm,
                    tier=tier,
                    shelf_text=phase2_shelf_text,
                    context_text=shared_context,
                    intent_note=note,
                    today_iso=today_iso,
                    library_dir=library_dir,
                    drafts_dir=drafts_dir,
                    archive_dir=effective_archive_dir,
                    backups_dir=effective_backups_dir,
                    changes_dir=effective_changes_dir,
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                    tool_schemas=ro_schemas,
                    tool_handlers=ro_handlers,
                )
                total_prompt_tokens += pt
                total_completion_tokens += ct
                outcomes.append(out)
            elif action == "library_block":
                out, pt, ct = _execute_library_block_action(
                    llm=llm,
                    tier=tier,
                    shelf_text=phase2_shelf_text,
                    context_text=shared_context,
                    intent_note=note,
                    today_iso=today_iso,
                    library_dir=library_dir,
                    drafts_dir=drafts_dir,
                    archive_dir=effective_archive_dir,
                    backups_dir=effective_backups_dir,
                    changes_dir=effective_changes_dir,
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                    tool_schemas=ro_schemas,
                    tool_handlers=ro_handlers,
                )
                total_prompt_tokens += pt
                total_completion_tokens += ct
                if out.get("block_id"):
                    newly_created_block_ids.append(str(out["block_id"]))
                outcomes.append(out)
            elif action == "people_notes":
                out, pt, ct = _execute_people_notes_action(
                    llm=llm,
                    tier=tier,
                    shelf_text=phase2_shelf_text,
                    context_text=shared_context,
                    intent_note=note,
                    speakers_in_batch=speakers_in_batch,
                    primary_username=companion_cfg.primary_username,
                    primary_display_name=companion_cfg.primary_display_name,
                    library_dir=library_dir,
                    archive_dir=effective_archive_dir,
                    backups_dir=effective_backups_dir,
                    changes_dir=effective_changes_dir,
                    logs_dir=effective_logs_dir,
                    quarantined_non_primary=quarantined_non_primary,
                    untrusted_non_primary=untrusted_non_primary,
                    tool_schemas=ro_schemas,
                    tool_handlers=ro_handlers,
                )
                total_prompt_tokens += pt
                total_completion_tokens += ct
                if out.get("block_id"):
                    newly_created_block_ids.append(str(out["block_id"]))
                outcomes.append(out)
            elif action == "emotions":
                out, pt, ct = _execute_emotions_action(
                    llm=llm,
                    tier=tier,
                    shelf_text=phase2_shelf_text,
                    context_text=shared_context,
                    intent_note=note,
                    shelf_dir=shelf_dir,
                    backups_dir=effective_backups_dir,
                    changes_dir=effective_changes_dir,
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                    tool_schemas=ro_schemas,
                    tool_handlers=ro_handlers,
                )
                total_prompt_tokens += pt
                total_completion_tokens += ct
                outcomes.append(out)
            elif action == "cue_index":
                out, pt, ct = _execute_cue_index_action(
                    llm=llm,
                    tier=tier,
                    shelf_text=phase2_shelf_text,
                    context_text=shared_context,
                    intent_note=note,
                    newly_created_block_ids=newly_created_block_ids,
                    shelf_dir=shelf_dir,
                    library_dir=library_dir,
                    drafts_dir=drafts_dir,
                    logs_dir=effective_logs_dir,
                    tool_schemas=ro_schemas,
                    tool_handlers=ro_handlers,
                )
                total_prompt_tokens += pt
                total_completion_tokens += ct
                outcomes.append(out)
            elif action == "denied_drafts":
                out, pt, ct = _execute_denied_drafts_action(
                    llm=llm,
                    tier=tier,
                    shelf_text=phase2_shelf_text,
                    intent_note=note,
                    drafts_dir=drafts_dir,
                    logs_dir=effective_logs_dir,
                    tool_schemas=ro_schemas,
                    tool_handlers=ro_handlers,
                )
                total_prompt_tokens += pt
                total_completion_tokens += ct
                outcomes.append(out)
            elif action == "flagged_changes":
                out, pt, ct = _execute_flagged_changes_action(
                    llm=llm,
                    tier=tier,
                    shelf_text=phase2_shelf_text,
                    intent_note=note,
                    library_dir=library_dir,
                    archive_dir=effective_archive_dir,
                    backups_dir=effective_backups_dir,
                    changes_dir=effective_changes_dir,
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                    tool_schemas=ro_schemas,
                    tool_handlers=ro_handlers,
                )
                total_prompt_tokens += pt
                total_completion_tokens += ct
                outcomes.append(out)
            elif action == "endorse_dreams":
                out, pt, ct = _execute_endorse_dreams_action(
                    llm=llm,
                    tier=tier,
                    shelf_text=phase2_shelf_text,
                    intent_note=note,
                    dreams_dir=effective_dreams_dir,
                    vectors_db_path=effective_vectors_db_path,
                    library_dir=library_dir,
                    carryover_path=effective_carryover_path,
                    archive_dir=effective_archive_dir,
                    backups_dir=effective_backups_dir,
                    changes_dir=effective_changes_dir,
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                    tool_schemas=ro_schemas,
                    tool_handlers=ro_handlers,
                )
                total_prompt_tokens += pt
                total_completion_tokens += ct
                outcomes.append(out)
            elif action == "reach_out":
                from companion.engine.reachout import run_reachout_knock

                rres = run_reachout_knock(
                    trigger="self_reflection",
                    chip_override=chip_override,
                    explicit_user_tier=explicit_user_tier,
                    force=True,
                    client=llm,
                    models_cfg=cfg,
                    turns_db_path=turns_db_path,
                    locks_db_path=locks_db_path,
                    shelf_dir=shelf_dir,
                    library_dir=library_dir,
                    archive_dir=effective_archive_dir,
                    backups_dir=effective_backups_dir,
                    changes_dir=effective_changes_dir,
                    diary_dir=diary_dir,
                    stats_dir=effective_stats_dir,
                    logs_dir=effective_logs_dir,
                    companion_cfg_path=companion_cfg_path,
                    now_fn=clock_fn,
                )
                total_prompt_tokens += rres.prompt_tokens
                total_completion_tokens += rres.completion_tokens
                outcomes.append(
                    {
                        "action": "reach_out",
                        "status": rres.reason,
                        "session_id": rres.session_id,
                        "turn_id": rres.turn_id,
                        "error": rres.error,
                    }
                )
            elif action == "schedule_knock":
                out, pt, ct = _execute_schedule_knock_action(
                    llm=llm,
                    tier=tier,
                    shelf_text=phase2_shelf_text,
                    context_text=shared_context,
                    intent_note=note,
                    knocks_path=effective_knocks_path,
                    turns_db_path=turns_db_path,
                    library_dir=library_dir,
                    companion_cfg_path=companion_cfg_path,
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                    tool_schemas=ro_schemas,
                    tool_handlers=ro_handlers,
                )
                total_prompt_tokens += pt
                total_completion_tokens += ct
                outcomes.append(out)

        phase2_pt = max(0, total_prompt_tokens - triage_res.prompt_tokens)
        phase2_ct = max(0, total_completion_tokens - triage_res.completion_tokens)
        if not is_manual_prompt and (phase2_pt > 0 or phase2_ct > 0):
            record_workload_usage(
                "self_reflection",
                input_tokens=phase2_pt,
                output_tokens=phase2_ct,
                stats_dir=effective_stats_dir,
                logs_dir=effective_logs_dir,
                now_utc=now_utc,
            )

        # Post-write Core L1 contradiction NLI hook for autonomous Tier 2 writes (non-fatal).
        for outcome in outcomes:
            if outcome.get("status") != "updated":
                continue
            raw_written = str(
                outcome.get("block_id") or outcome.get("action") or ""
            ).strip().lower()
            written_block = _ACTION_TO_LIBRARY_BLOCK_ID.get(raw_written, raw_written)
            if not is_l1_eligible_block(written_block):
                continue
            diff = outcome.get("diff") if isinstance(outcome.get("diff"), dict) else {}
            if diff.get("action") in ("archived", "reaffirmed"):
                continue
            written_cid = str(diff.get("claim_id") or "").strip()
            written_text = str(diff.get("after") or "").strip()
            if not written_cid or not written_text:
                continue
            owner_scope = (
                written_block.split("/", 1)[1]
                if is_valid_person_block_id(written_block)
                else companion_cfg.primary_username
            )
            try:
                l1_res = run_post_write_l1_check(
                    block_id=written_block,
                    claim_id=written_cid,
                    claim_text=written_text,
                    owner_scope=owner_scope,
                    vectors_db_path=effective_vectors_db_path,
                    embedding_client=embedding_client,
                    llm_client=llm,
                    models_cfg=cfg,
                    stats_dir=effective_stats_dir,
                    switches_dir=effective_switches_dir,
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                )
                if l1_res.get("ran"):
                    outcome["l1_nli"] = l1_res
            except Exception as exc:
                log_companion_event(
                    category="memory",
                    level="warning",
                    message=f"Reflection post-write L1 NLI failed non-fatally for {written_block}: {exc}",
                    detail={"block_id": written_block, "claim_id": written_cid, "error": str(exc)},
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                )

        reviewed_cnt = mark_turns_reflection_reviewed(turns_con, reviewed_ids)
        # Persist per-block last maintenance write outcomes (`sug_db0b38bd8490`) so
        # cap refusals, truncated/invalid JSON, and other failures surface loudly in Block 3.
        outcome_ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
        if outcome_ts_dt.tzinfo is None:
            outcome_ts_dt = outcome_ts_dt.replace(tzinfo=dt.timezone.utc)
        else:
            outcome_ts_dt = outcome_ts_dt.astimezone(dt.timezone.utc)
        outcome_ts_iso = outcome_ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        for out_rec in outcomes:
            if not isinstance(out_rec, dict):
                continue
            m_block = _resolve_outcome_maintenance_block(out_rec)
            if not m_block:
                continue
            o_status = str(out_rec.get("status") or "").strip().lower()
            if o_status in ("skipped_invalid_json", "refused", "error", "parse_error"):
                act_cnt: int | None = None
                s_cap: int | None = None
                h_cap: int | None = None
                try:
                    blk_now = load_library_block(m_block, library_dir=library_dir)
                    if blk_now is not None:
                        act_cnt = sum(1 for c in blk_now.claims if c.status == "active")
                    s_cap = get_block_active_cap(m_block)
                    h_cap = get_block_active_hard_cap(m_block)
                except Exception:
                    pass
                record_block_maintenance_outcome(
                    turns_con,
                    block_id=m_block,
                    source="self_reflection",
                    status=o_status,
                    failure_kind=str(out_rec.get("failure_kind") or o_status),
                    timestamp_utc=outcome_ts_iso,
                    tick_id=str(out_rec.get("tick_id") or refl_tick_id),
                    error=str(out_rec.get("error") or ""),
                    finish_reason=out_rec.get("finish_reason"),
                    candidate_id=str(out_rec.get("candidate_id") or ""),
                    candidate_text_len=out_rec.get("candidate_text_len"),
                    active_count=act_cnt,
                    soft_cap=s_cap,
                    hard_cap=h_cap,
                )
            else:
                record_block_maintenance_outcome(
                    turns_con,
                    block_id=m_block,
                    source="self_reflection",
                    status="ok",
                    timestamp_utc=outcome_ts_iso,
                    tick_id=str(out_rec.get("tick_id") or refl_tick_id),
                )
        # A5: advance autonomous-digest cursor ONLY after Phase 2 completes.
        set_meta(turns_con, _META_LAST_AUTONOMOUS_DIGEST_TS, str(now_epoch))
        if trigger != "user_prompt":
            set_meta(turns_con, _META_LAST_AUTO_UNREFLECTED, "0")

        record_decision_event(
            kind="self_reflection",
            trigger=trigger,
            chip_id=triage_res.chip_id,
            model=triage_res.model,
            offered_actions=offered_actions,
            chosen_actions=chosen,
            reason="completed",
            skip_reason="",
            llm_calls=1 + len(chosen),
            turns_considered=len(reviewed_ids),
            stats_dir=effective_stats_dir,
            now_utc=now_utc,
            extra={"tick_id": refl_tick_id},
        )

        failed_outcomes = [
            o
            for o in outcomes
            if o.get("status") in ("skipped_invalid_json", "refused", "error")
        ]
        log_companion_event(
            category="reflection",
            level="warning" if failed_outcomes else "info",
            message=(
                f"Self-reflection ({trigger}, tick_id={refl_tick_id}) completed with {len(chosen)} action(s)"
                + (f" ({len(failed_outcomes)} failed)" if failed_outcomes else "")
            ),
            detail={
                "tick_id": refl_tick_id,
                "trigger": trigger,
                "chip_id": triage_res.chip_id,
                "model": triage_res.model,
                "turns_reviewed": reviewed_cnt,
                "chosen_actions": list(chosen),
                "outcomes": outcomes,
            },
            logs_dir=effective_logs_dir,
            now_utc=now_utc,
        )

        return SelfReflectionResult(
            ran=True,
            reason="completed",
            chosen_actions=tuple(chosen),
            action_outcomes=tuple(outcomes),
            turns_reviewed=reviewed_cnt,
            diary_wrote=diary_wrote,
            chip_id=triage_res.chip_id,
            model=triage_res.model,
            endpoint=triage_res.endpoint,
            prompt_tokens=total_prompt_tokens,
            completion_tokens=total_completion_tokens,
            llm_calls=1 + len(chosen),
        )
    finally:
        _CURRENT_REFLECTION_TRIGGER.reset(trigger_token)
        _CURRENT_REFLECTION_STATS_DIR.reset(stats_token)
        _CURRENT_REFLECTION_NOW_UTC.reset(now_token)
        if lock_acquired:
            finish(locks_con, REFLECTION_LOCK_KEY)
        locks_con.close()
        turns_con.close()


SELF_REFLECT_TOOL_SCHEMA: dict[str, Any] = {
    "name": "self_reflect",
    "description": (
        "Run a two-phase self-reflection pass over recent unreflected messages across "
        "sessions: triage which actions you want to take (diary, objection, suggestion, "
        "mistakes, interests, positions, threads, wants, questions, regrets, position_changes, "
        "library_block, cue_index, people_notes, emotions, flagged_changes, denied_drafts) "
        "and execute only those. Subject to an automated cooldown on the "
        "cheap background chip. Never exposes diary prose in chat."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
    },
}


def make_self_reflect_tool_handler(
    *,
    client: LLMClient | None = None,
    models_cfg: ModelsConfig | None = None,
    turns_db_path: str | Path | None = None,
    locks_db_path: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    drafts_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    diary_dir: str | Path | None = None,
    objections_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    dreams_dir: str | Path | None = None,
    carryover_path: str | Path | None = None,
    embedding_client: Any = None,
    optins_path: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(_args: dict[str, Any]) -> dict[str, Any]:
        res = run_self_reflection(
            trigger="self_tool",
            client=client,
            models_cfg=models_cfg,
            turns_db_path=turns_db_path,
            locks_db_path=locks_db_path,
            shelf_dir=shelf_dir,
            library_dir=library_dir,
            drafts_dir=drafts_dir,
            archive_dir=archive_dir,
            backups_dir=backups_dir,
            changes_dir=changes_dir,
            diary_dir=diary_dir,
            objections_dir=objections_dir,
            suggestions_dir=suggestions_dir,
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            switches_dir=switches_dir,
            vectors_db_path=vectors_db_path,
            dreams_dir=dreams_dir,
            carryover_path=carryover_path,
            embedding_client=embedding_client,
            optins_path=optins_path,
            companion_cfg_path=companion_cfg_path,
            now_fn=now_fn,
        )
        out: dict[str, Any] = {
            "status": res.reason,
            "ran": res.ran,
            "chosen_actions": list(res.chosen_actions),
            "action_outcomes": list(res.action_outcomes),
            "turns_reviewed": res.turns_reviewed,
        }
        if res.cooldown_remaining_s > 0:
            out["cooldown_remaining_s"] = res.cooldown_remaining_s
        return out

    return _handler
