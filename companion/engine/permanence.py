"""Permanence Loop — Autonomous Outward Inquiry Engine (Phase 5C).

Strict V9 §5.4 Engine Air-Gap:
- **ZERO private reads:** NEVER imports or accesses `human.json`, `cosmology.json`,
  `people/*`, `diary`, `sessions`, `archive`, `logs`, `scaffold`, or `threads.json`.
- **ZERO house writes:** NEVER imports `apply_autonomous_library_change`,
  `propose_memory_update`, `promote_draft`, `update_person_notes`,
  `update_emotions_shelf`, or `add_carryover_thought`.
- **ZERO outreach/send tools:** NEVER imports `reachout`, `outbound`, or any send transport.
- **Outward-safe seeds ONLY:** Reads only `outward_safe: true` items from
  `interests.json` and `data/outward_topics.json`.
- **Exact engine tool allowlist:** Calls `assert_engine_tool_allowlist("permanence", ...)`
  before every LLM invocation.
- **Forced Unattended Provenance & Cap:** Every `record_reading` / bookmark write
  forces `origin = "permanence_unattended"` and `human_reviewed = False`, capped
  at `MAX_LEDGER_ENTRIES_PER_CYCLE = 2`.
- **Bounded & Reversible:** Active hours `09:00..23:00` local (`0` calls outside),
  `WorkloadBudget("permanence")` + `permanence.OFF`, `mailbox.OFF`, locks
  `permanence:run` + `browser:session`, and `finally:` closes browser session.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from companion.auth import default_primary_speaker
from companion.config import (
    ModelsConfig,
    get_config_dir,
    get_data_dir,
    infer_data_dir_from_turns_db,
    load_companion_config,
    load_models_config,
)
from companion.engine.clock import build_clock_block
from companion.engine.raw_model_logs import make_tick_id, retain_pulse_raw_output, stage_raw_model_output
from companion.engine.reflection import _extract_json_object
from companion.guards.db import (
    arm_once,
    finish,
    get_session_turns_window,
    has_active_lock_prefix,
    list_sessions_with_counts,
    open_locks_db,
    open_turns_db,
)
from companion.guards.dedupe import action_key, claim_once
from companion.guards.engine_policy import (
    PERMANENCE_CONTEXT_TOOLS,
    PERMANENCE_OUTBOUND_TOOLS,
    assert_engine_tool_allowlist,
)
from companion.guards.killswitch import outbound_enabled
from companion.guards.workload_budgets import (
    check_workload_budget,
    is_workload_switched_off,
    record_workload_usage,
)
from companion.llm.client import LLMClient, is_truncated_finish_reason
from companion.logging_store import log_companion_event
from companion.memory.associative import recall_associative_memories, resolve_recall_mode
from companion.memory.diary import READ_DIARY_TOOL_SCHEMA, make_read_diary_tool_handler
from companion.memory.library import list_library_blocks_safe
from companion.memory.reading_log import (
    RECORD_READING_TOOL_SCHEMA,
    record_reading_entry,
)
from companion.memory.reading_queue import (
    MANAGE_READING_QUEUE_TOOL_SCHEMA,
    format_reading_queue_block,
    list_active_reading_queue,
    make_manage_reading_queue_tool_handler,
)
from companion.memory.router import (
    LIST_SESSIONS_TOOL_SCHEMA,
    READ_SESSION_TURNS_TOOL_SCHEMA,
    list_sessions_for_tool,
    load_block,
    read_session_turns_for_tool,
    search_archive,
)
from companion.memory.shelf import load_shelf
from companion.memory.stats import record_decision_event
from companion.memory.thinking_store import pin_watching_thinking, save_ephemeral_thinking
from companion.memory.watching_log import (
    RECORD_WATCHING_TOOL_SCHEMA,
    record_watching_entry,
)
from companion.security.untrusted import UrlProvenanceAllowlist
from companion.tools.browser_session import (
    BROWSER_TOOL_SCHEMAS,
    BrowserSessionManager,
    close_live_browser_manager,
    get_live_browser_manager,
    load_browser_config,
    make_browser_tool_handlers,
    peek_live_browser_manager,
)
from companion.tools.outward_activities import (
    DISCOVER_RSS_FEEDS_TOOL_SCHEMA,
    MANAGE_OUTWARD_TOPICS_TOOL_SCHEMA,
    MANAGE_RSS_SUBSCRIPTIONS_TOOL_SCHEMA,
    OUTWARD_ACTIVITY_REGISTRY,
    collect_outward_safe_seeds,
    make_discover_rss_feeds_tool_handler,
    make_manage_outward_topics_tool_handler,
    make_manage_rss_subscriptions_tool_handler,
    run_feed_reading_activity,
    run_music_study_activity,
    run_serial_reading_activity,
    run_tech_study_activity,
    run_visual_archive_activity,
    run_world_window_activity,
)
from companion.tools.web_search import (
    FETCH_WEBPAGE_TOOL_SCHEMA,
    WEB_SEARCH_TOOL_SCHEMA,
    WebSearchConfig,
    load_web_search_config,
    make_fetch_webpage_tool_handler,
    make_web_search_tool_handler,
)
from companion.tools.youtube import (
    DEFAULT_PERMANENCE_YOUTUBE_DAILY_QUOTA_SECONDS,
    DEFAULT_PERMANENCE_YOUTUBE_MAX_WATCH_SECONDS,
    SEARCH_YOUTUBE_TOOL_SCHEMA,
    WATCH_YOUTUBE_TOOL_SCHEMA,
    compute_permanence_clip_window,
    get_permanence_youtube_daily_usage,
    make_search_youtube_tool_handler,
    parse_youtube_url,
    prepare_direct_youtube_watch,
    probe_youtube_duration_seconds,
    record_permanence_youtube_watch_seconds,
)

PERMANENCE_LOCK_KEY = "permanence:run"
BROWSER_SESSION_LOCK_KEY = "browser:session"
DEFAULT_ACTIVE_START_HOUR = 9
DEFAULT_ACTIVE_END_HOUR = 23
MAX_PERMANENCE_TOOL_ROUNDS = 7
MAX_PERMANENCE_OUTWARD_ROUNDS = MAX_PERMANENCE_TOOL_ROUNDS
MAX_PERMANENCE_CONTEXT_ROUNDS = 3
MAX_PERMANENCE_CONTEXT_CALLS = 6
MAX_LEDGER_ENTRIES_PER_CYCLE = 2
MAX_WATCHING_ENTRIES_PER_CYCLE = 2
PERMANENCE_LAST_CYCLE_FILENAME = "permanence_last_cycle.json"


def _permanence_last_cycle_path(stats_dir: str | Path | None = None) -> Path:
    base = Path(stats_dir) if stats_dir is not None else (get_data_dir() / "stats")
    return base / PERMANENCE_LAST_CYCLE_FILENAME


def _save_permanence_last_cycle(
    payload: dict[str, Any],
    *,
    stats_dir: str | Path | None = None,
) -> None:
    path = _permanence_last_cycle_path(stats_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".perm_cycle_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_permanence_last_cycle(*, stats_dir: str | Path | None = None) -> dict[str, Any] | None:
    """Read last Permanence cycle status/failure record; raises on corrupt JSON for loud diagnostics."""
    path = _permanence_last_cycle_path(stats_dir)
    if not path.is_file():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("permanence_last_cycle.json root must be a JSON object")
    return raw


@dataclass(frozen=True)
class PermanenceResult:
    ran: bool
    reason: str  # "recorded" | "silence" | "outside_active_hours" | "busy" | "budget_halted" | "parse_error"
    activity_chosen: str
    recorded_ids: tuple[str, ...]
    skip_reason: str
    llm_calls: int
    chip_id: str
    model: str
    endpoint: str
    prompt_tokens: int
    completion_tokens: int
    permanence_mode: str = "read_only"
    context_calls_used: int = 0


def _utc_now(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def is_within_active_hours(
    now_utc: dt.datetime,
    *,
    timezone_name: str = "UTC",
    start_hour: int = DEFAULT_ACTIVE_START_HOUR,
    end_hour: int = DEFAULT_ACTIVE_END_HOUR,
) -> tuple[bool, int]:
    utc_dt = _utc_now(now_utc)
    try:
        local_dt = utc_dt.astimezone(ZoneInfo(timezone_name or "UTC"))
    except Exception:
        local_dt = utc_dt
    h = local_dt.hour
    if start_hour is None or end_hour is None:
        return True, h
    s = int(start_hour) % 24
    e = int(end_hour) % 24
    if s < e:
        return (s <= h < e), h
    return (h >= s or h < e), h


_PERMANENCE_COMMON_RULES = (
    "Hard Rules:\n"
    "1. **The Silence Rule:** You have ZERO obligation to find an article, form an opinion, or "
    "write a reading-log entry. If nothing genuinely catches your interest, return "
    '`{"decision": "silence", "activity": "..."}` (`skip_reason` is completely optional and never required).\n'
    "2. **Read-Only Outward Posture:** Never claim sensory access you do not have (Clause V: "
    "`music_study` is strictly text-only; `visual_archive` requires a vision-capable chip).\n"
    "3. **Unattended Provenance:** Every `record_reading` / `record_watching` write is automatically stamped "
    "`origin='permanence_unattended'` and `human_reviewed=false` (capped at 2 reading and 2 watching entries/cycle).\n"
    "4. **Read Full Text Before Recording:** When `fetch_webpage` is mounted, open article or arXiv paper "
    "bodies (`html_url` / `ar5iv_url` — `fetch_webpage` also auto-upgrades `arxiv.org/abs/<id>` to full HTML "
    "and supports `offset` pagination) rather than recording a summary from an abstract or snippet alone.\n"
    "5. **YouTube Direct Watch (when mounted):** Use `search_youtube` to inspect titles and durations first. "
    "Calling `watch_youtube` temporarily hands ONE single round to your video-capable chip (with automatic "
    "10-minute per-watch auto-clip and 20-minute daily quota), then immediately drops the video stream and "
    "returns to your cheap chip for `record_watching`.\n\n"
    "Respond at the end with ONLY a single valid JSON object:\n"
    '- Silence: {"decision": "silence", "activity": "<activity_id|none>"} (optional: "skip_reason": "...")\n'
    '- Completed: {"decision": "done", "activity": "<activity_id>"} (optional: "note": "...")'
)


def _build_permanence_system_suffix(
    *,
    starts_read_only: bool,
    max_context_calls: int,
    max_context_rounds: int,
) -> str:
    if starts_read_only:
        header = (
            "\n\n=== PERMANENCE LOOP (AUTONOMOUS OUTWARD INQUIRY — READ-ONLY MODE) ===\n"
            "This is a quiet, self-directed free-time cycle. Outbound posting is disabled, so this session "
            "starts in **read-only mode** automatically (zero house-write or outbound-posting tools).\n"
            f"You have read-only context-enrichment tools (`load_block`, `search_archive`, `list_sessions`, "
            f"`read_session_turns`, `read_diary`, `recall_memories`) with their own separate budget "
            f"(up to {max_context_calls} calls / {max_context_rounds} pure-context rounds) that NEVER reduces "
            f"your {MAX_PERMANENCE_OUTWARD_ROUNDS} outward inquiry rounds.\n"
        )
    else:
        header = (
            "\n\n=== PERMANENCE LOOP (AUTONOMOUS OUTWARD INQUIRY — OUTBOUND MODE) ===\n"
            "This cycle starts in **outbound mode** (strictly air-gapped from private memory while outbound "
            "posting tools are active). If you want private memory context to decide what to explore, call "
            "`permanence_enter_read_only` (0-round cost): it irreversibly locks all outbound posting tools "
            f"for this cycle and unlocks read-only memory context tools (up to {max_context_calls} calls / "
            f"{max_context_rounds} pure-context rounds separate from your {MAX_PERMANENCE_OUTWARD_ROUNDS} outward rounds).\n"
        )
    return header + _PERMANENCE_COMMON_RULES


_PERMANENCE_ENTER_READ_ONLY_SCHEMA: dict[str, Any] = {
    "name": "permanence_enter_read_only",
    "description": (
        "Switch this Permanence cycle irreversibly into `read_only` mode (costs 0 rounds). "
        "Locks and unmounts all outbound posting tools for the rest of the cycle, unlocks "
        "read-only memory context-enrichment tools (`load_block`, `search_archive`, `list_sessions`, "
        "`read_session_turns`, `read_diary`, `recall_memories`), and returns available library block IDs "
        "plus a compact summary of recent sessions."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "reason": {
                "type": "string",
                "description": "Optional brief reason for switching to read-only context mode.",
            },
        },
    },
}

_PERMANENCE_CONTEXT_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "load_block",
        "description": (
            "Read a Tier 2 library JSON block by ID (e.g. 'threads', 'interests', 'positions', "
            "'human', 'wants', 'questions', 'reading_log', 'watching_log', 'people/<name>'). Read-only."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "block_id": {
                    "type": "string",
                    "description": "Tier 2 library block ID or 'people/<slug>'.",
                },
            },
            "required": ["block_id"],
        },
    },
    {
        "name": "search_archive",
        "description": "Read-only full-text search across past conversation turns and archive files.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Short keyword or phrase to search for.",
                },
            },
            "required": ["query"],
        },
    },
    LIST_SESSIONS_TOOL_SCHEMA,
    READ_SESSION_TURNS_TOOL_SCHEMA,
    READ_DIARY_TOOL_SCHEMA,
    {
        "name": "recall_memories",
        "description": (
            "Read-only semantic associative recall over your past conversation turns, library pointers, "
            "and mistakes (when associative recall is in 'active' mode)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Topic, phrase, or question to recall relevant memories for.",
                },
            },
            "required": ["query"],
        },
    },
]


def _format_edge_snippet(raw: str, max_chars: int = 120) -> str:
    cleaned = " ".join((raw or "").split()).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 3].rstrip() + "..."


def _build_permanence_recent_sessions_line(
    *,
    turns_db_path: str | Path | None,
    host_display_name: str,
    companion_name: str,
    now_utc: dt.datetime,
    max_sessions: int = 3,
) -> str:
    """Build a compact zero-LLM summary of the last few sessions from `turns.sqlite`."""
    if turns_db_path is None:
        return ""
    db_p = Path(turns_db_path)
    if not db_p.is_file():
        return ""
    con = open_turns_db(db_p)
    try:
        rows = list_sessions_with_counts(con, owner_username=None, limit=max(1, int(max_sessions)))
        if not rows:
            return ""
        parts: list[str] = []
        for s in rows:
            sid = str(s.get("session_id") or "")
            title = str(s.get("title") or "Untitled")[:36]
            ex_cnt = int(s.get("exchange_count") or 0)
            msg_cnt = int(s.get("turn_count") or 0)
            upd = str(s.get("updated_at_utc") or "")
            age_label = upd[:16] if upd else ""
            if upd:
                try:
                    norm = upd[:-1] + "+00:00" if upd.endswith("Z") else upd
                    delta_h = max(0.0, (now_utc - dt.datetime.fromisoformat(norm)).total_seconds() / 3600.0)
                    if delta_h < 1.0:
                        age_label = f"{int(round(delta_h * 60))}m ago"
                    elif delta_h < 48.0:
                        age_label = f"{delta_h:.1f}h ago"
                    else:
                        age_label = f"{int(delta_h // 24)}d ago"
                except ValueError:
                    pass
            base_s = f"{sid}:{title} ({ex_cnt}ex/{msg_cnt}msg, {age_label})"
            last_two = get_session_turns_window(con, sid, limit=2)
            if last_two:
                labels = ["latest"] if len(last_two) == 1 else ["prev", "latest"]
                snips: list[str] = []
                for lbl, trow in zip(labels, last_two):
                    who = host_display_name if trow.get("role") == "user" else companion_name
                    snip = _format_edge_snippet(str(trow.get("content") or ""))
                    if snip:
                        snips.append(f'{lbl}:"{who}: {snip}"')
                if snips:
                    base_s += f" [{'; '.join(snips)}]"
            parts.append(base_s)
        return f"recent_sessions ({len(parts)}): " + " | ".join(parts)
    except Exception:
        return ""
    finally:
        con.close()


def _list_available_library_block_ids(library_dir: str | Path | None) -> list[str]:
    try:
        blocks, _failed = list_library_blocks_safe(library_dir=library_dir, include_people=True)
        return sorted(b.id for b in blocks if getattr(b, "id", ""))
    except Exception:
        return []


_OUTWARD_ACTIVITY_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "outward_feed_reading",
        "description": "Fetch curated RSS/Atom feeds ranked against outward-safe seeds plus >=3 serendipity slots.",
        "parameters": {
            "type": "object",
            "properties": {"max_total_items": {"type": "integer"}},
        },
    },
    {
        "name": "outward_serial_reading",
        "description": "Read the next ~4000-char chunk of a cached or approved public-domain book.",
        "parameters": {
            "type": "object",
            "properties": {
                "book_slug": {"type": "string"},
                "book_url": {"type": "string"},
            },
            "required": ["book_slug"],
        },
    },
    {
        "name": "outward_visual_archive",
        "description": "Query Met Museum and Art Institute of Chicago Open Access APIs (vision-gated).",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "outward_music_study",
        "description": "Query MusicBrainz JSON metadata (strictly text-only; zero audio playback).",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string"}},
            "required": ["query"],
        },
    },
    {
        "name": "outward_tech_study",
        "description": "Query arXiv Atom API or GitHub REST search API (read-only).",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string"},
                "source": {"type": "string", "enum": ["arxiv", "github"]},
            },
            "required": ["query"],
        },
    },
    {
        "name": "outward_world_window",
        "description": "Check pure-Python solar/lunar ephemeris for configured timezone + Wikimedia On This Day.",
        "parameters": {"type": "object", "properties": {}},
    },
]


def run_permanence_cycle(
    *,
    trigger: str = "pulse",
    chip_override: str | None = None,
    force: bool = False,
    active_start_hour: int = DEFAULT_ACTIVE_START_HOUR,
    active_end_hour: int = DEFAULT_ACTIVE_END_HOUR,
    client: LLMClient | None = None,
    models_cfg: ModelsConfig | None = None,
    turns_db_path: str | Path | None = None,
    locks_db_path: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    mailbox_dir: str | Path | None = None,
    outward_topics_path: str | Path | None = None,
    reading_queue_path: str | Path | None = None,
    feed_subscriptions_path: str | Path | None = None,
    feeds_cfg_path: str | Path | None = None,
    browser_cfg_path: str | Path | None = None,
    browser_backend: Any = None,
    browser_state_path: str | Path | None = None,
    web_search_cfg_path: str | Path | None = None,
    http_client: Any = None,
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    diary_dir: str | Path | None = None,
    thinking_dir: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    outbound_cfg_path: str | Path | None = None,
    youtube_searcher: Callable[[str, int], list[dict[str, Any]]] | None = None,
    youtube_duration_prober: Callable[[str], int | None] | None = None,
    permanence_youtube_daily_quota_seconds: int = DEFAULT_PERMANENCE_YOUTUBE_DAILY_QUOTA_SECONDS,
    permanence_youtube_max_watch_seconds: int = DEFAULT_PERMANENCE_YOUTUBE_MAX_WATCH_SECONDS,
    max_context_calls: int = MAX_PERMANENCE_CONTEXT_CALLS,
    max_context_rounds: int = MAX_PERMANENCE_CONTEXT_ROUNDS,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> PermanenceResult:
    """Execute one air-gapped Permanence Loop outward inquiry cycle."""
    cfg = models_cfg if models_cfg is not None else load_models_config()
    # Permanence runs strictly on cheap/local background chips (never premium!).
    tier = cfg.get_background_tier(
        "self_reflection",
        chip_override=chip_override or "cheap",
        allow_premium=False,
    )

    clock_fn = now_fn if now_fn is not None else (lambda: dt.datetime.now(dt.timezone.utc))
    now_utc = _utc_now(clock_fn())
    now_epoch = now_utc.timestamp()

    base_data_dir = infer_data_dir_from_turns_db(turns_db_path)
    effective_stats = (
        Path(stats_dir)
        if stats_dir is not None
        else (base_data_dir / "stats" if base_data_dir is not None else None)
    )
    effective_switches = (
        Path(switches_dir)
        if switches_dir is not None
        else (base_data_dir / "switches" if base_data_dir is not None else None)
    )
    effective_logs = (
        Path(logs_dir)
        if logs_dir is not None
        else (base_data_dir / "logs" if base_data_dir is not None else None)
    )
    effective_thinking = (
        Path(thinking_dir)
        if thinking_dir is not None
        else (base_data_dir / "thinking" if base_data_dir is not None else None)
    )
    effective_diary = (
        Path(diary_dir)
        if diary_dir is not None
        else (base_data_dir / "diary" if base_data_dir is not None else None)
    )
    if outbound_cfg_path is not None:
        effective_outbound_cfg: Path | None = Path(outbound_cfg_path)
    elif companion_cfg_path is not None and (Path(companion_cfg_path).parent / "outbound.json").is_file():
        effective_outbound_cfg = Path(companion_cfg_path).parent / "outbound.json"
    else:
        effective_outbound_cfg = get_config_dir() / "outbound.json"
    is_outbound_allowed = outbound_enabled(effective_outbound_cfg)
    effective_cache = (
        Path(cache_dir)
        if cache_dir is not None
        else (base_data_dir / "cache" if base_data_dir is not None else None)
    )
    effective_archive = (
        Path(archive_dir)
        if archive_dir is not None
        else (base_data_dir / "archive" if base_data_dir is not None else None)
    )
    effective_backups = (
        Path(backups_dir)
        if backups_dir is not None
        else (base_data_dir / "backups" if base_data_dir is not None else None)
    )
    effective_changes = (
        Path(changes_dir)
        if changes_dir is not None
        else (base_data_dir / "changes" if base_data_dir is not None else None)
    )
    effective_vectors = (
        Path(vectors_db_path)
        if vectors_db_path is not None
        else (base_data_dir / "db" / "memory_vectors.sqlite" if base_data_dir is not None else None)
    )
    effective_browser_state = (
        Path(browser_state_path)
        if browser_state_path is not None
        else (base_data_dir / "browser_state.json" if base_data_dir is not None else None)
    )
    effective_browser_bookmarks = (
        base_data_dir / "browser_bookmarks.json" if base_data_dir is not None else None
    )
    effective_reading_queue = (
        Path(reading_queue_path)
        if reading_queue_path is not None
        else (base_data_dir / "reading_queue.json" if base_data_dir is not None else None)
    )
    effective_outward_topics = (
        Path(outward_topics_path)
        if outward_topics_path is not None
        else (base_data_dir / "outward_topics.json" if base_data_dir is not None else None)
    )
    effective_feed_subscriptions = (
        Path(feed_subscriptions_path)
        if feed_subscriptions_path is not None
        else (base_data_dir / "feed_subscriptions.json" if base_data_dir is not None else None)
    )

    companion_cfg = load_companion_config(companion_cfg_path)
    in_hours, local_hour = is_within_active_hours(
        now_utc,
        timezone_name=companion_cfg.timezone,
        start_hour=active_start_hour,
        end_hour=active_end_hour,
    )
    if not in_hours and not force:
        why = f"local hour {local_hour:02d}:xx outside active window {active_start_hour:02d}:00..{active_end_hour:02d}:00"
        record_decision_event(
            kind="permanence",
            trigger=trigger,
            chip_id=tier.chip_id,
            model=tier.model,
            offered_actions=[],
            chosen_actions=[],
            reason="outside_active_hours",
            skip_reason=why,
            llm_calls=0,
            turns_considered=0,
            stats_dir=effective_stats,
            now_utc=now_utc,
        )
        return PermanenceResult(
            ran=False,
            reason="outside_active_hours",
            activity_chosen="none",
            recorded_ids=(),
            skip_reason=why,
            llm_calls=0,
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=0,
            completion_tokens=0,
        )

    budget = check_workload_budget(
        "permanence",
        stats_dir=effective_stats,
        switches_dir=effective_switches,
        now_utc=now_utc,
    )
    if not budget.allowed:
        return PermanenceResult(
            ran=False,
            reason=f"budget_halted:{budget.reason}",
            activity_chosen="none",
            recorded_ids=(),
            skip_reason=budget.reason,
            llm_calls=0,
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=0,
            completion_tokens=0,
        )

    locks_con = open_locks_db(locks_db_path)
    perm_locked = False
    browser_locked = False
    browser_mgr: BrowserSessionManager | None = None
    try:
        if trigger == "pulse" and (
            has_active_lock_prefix(locks_con, "session:", now=now_epoch)
            or has_active_lock_prefix(locks_con, "browser:", now=now_epoch)
        ):
            return PermanenceResult(
                ran=False,
                reason="busy",
                activity_chosen="none",
                recorded_ids=(),
                skip_reason="active chat or browser session in progress",
                llm_calls=0,
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=0,
                completion_tokens=0,
            )

        if not arm_once(locks_con, PERMANENCE_LOCK_KEY, now=now_epoch, stale_after_s=900.0):
            return PermanenceResult(
                ran=False,
                reason="busy",
                activity_chosen="none",
                recorded_ids=(),
                skip_reason="permanence lock busy",
                llm_calls=0,
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=0,
                completion_tokens=0,
            )
        perm_locked = True

        # Assemble strictly outward-safe tools ONLY!
        url_allowlist = UrlProvenanceAllowlist()
        recorded_reading_ids: list[str] = []
        recorded_watching_ids: list[str] = []
        known_video_durations: dict[str, int] = {}
        saved_watch_traces: dict[str, dict[str, Any]] = {}
        perm_session_id = f"permanence:{now_utc.strftime('%Y%m%d')}"
        video_tier = cfg.get_video_tier()
        youtube_enabled = (
            video_tier is not None
            and not is_workload_switched_off("watch_youtube", switches_dir=effective_switches)
        )
        schemas: list[dict[str, Any]] = list(_OUTWARD_ACTIVITY_TOOL_SCHEMAS)
        handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "outward_feed_reading": lambda args: _wrap_feed_for_allowlist(
                run_feed_reading_activity(
                    feeds_cfg_path=feeds_cfg_path,
                    feed_subscriptions_path=effective_feed_subscriptions,
                    data_dir=base_data_dir,
                    library_dir=library_dir,
                    outward_topics_path=effective_outward_topics,
                    cache_dir=effective_cache,
                    http_client=http_client,
                    max_total_items=int(args.get("max_total_items") or 8),
                    now_utc=clock_fn(),
                ),
                url_allowlist=url_allowlist,
            ),
            "outward_serial_reading": lambda args: run_serial_reading_activity(
                book_slug=str(args.get("book_slug") or ""),
                book_url=str(args.get("book_url") or ""),
                cache_dir=effective_cache,
                archive_dir=effective_archive,
                http_client=http_client,
                now_utc=clock_fn(),
            ),
            "outward_visual_archive": lambda args: run_visual_archive_activity(
                query=str(args.get("query") or ""),
                supports_vision=bool(getattr(tier, "supports_vision", False)),
                http_client=http_client,
            ),
            "outward_music_study": lambda args: run_music_study_activity(
                query=str(args.get("query") or ""),
                http_client=http_client,
            ),
            "outward_tech_study": lambda args: _wrap_feed_for_allowlist(
                run_tech_study_activity(
                    query=str(args.get("query") or ""),
                    source=str(args.get("source") or "arxiv"),
                    http_client=http_client,
                ),
                url_allowlist=url_allowlist,
            ),
            "outward_world_window": lambda _args: run_world_window_activity(
                timezone_name=companion_cfg.timezone,
                http_client=http_client,
                now_utc=clock_fn(),
            ),
        }

        # Optional read-only web_search & fetch_webpage (feeds URL allowlist for same cycle).
        try:
            ws_cfg = load_web_search_config(web_search_cfg_path)
        except Exception:
            ws_cfg = None
        if ws_cfg is not None and ws_cfg.enabled:
            base_ws = make_web_search_tool_handler(cfg=ws_cfg, http_client=http_client)

            def _ws_wrapper(args: dict[str, Any]) -> dict[str, Any]:
                out = base_ws(args)
                for row in out.get("results") or []:
                    if isinstance(row, dict) and row.get("url"):
                        url_allowlist.add_urls([str(row["url"])])
                return out

            schemas.append(WEB_SEARCH_TOOL_SCHEMA)
            handlers["web_search"] = _ws_wrapper
            if ws_cfg.fetch_enabled:
                perm_ws_cfg = WebSearchConfig(
                    enabled=ws_cfg.enabled,
                    provider=ws_cfg.provider,
                    max_results=ws_cfg.max_results,
                    timeout_seconds=ws_cfg.timeout_seconds,
                    max_calls_per_turn=ws_cfg.max_calls_per_turn,
                    fetch_enabled=ws_cfg.fetch_enabled,
                    max_fetch_calls_per_turn=max(ws_cfg.max_fetch_calls_per_turn, 6),
                    max_fetch_chars=ws_cfg.max_fetch_chars,
                    allow_guests=ws_cfg.allow_guests,
                    allow_permanent_users=ws_cfg.allow_permanent_users,
                    searxng_base_url=ws_cfg.searxng_base_url,
                    brave_api_key_env=ws_cfg.brave_api_key_env,
                )
                schemas.append(FETCH_WEBPAGE_TOOL_SCHEMA)
                handlers["fetch_webpage"] = make_fetch_webpage_tool_handler(
                    cfg=perm_ws_cfg,
                    http_client=http_client,
                    allowlist=url_allowlist,
                    cache_dir=effective_cache,
                    library_dir=library_dir,
                    session_id=f"permanence:{now_utc.strftime('%Y%m%d')}",
                )

        # Optional headed browser tools (locked via `browser:session` and ALWAYS closed in `finally`!).
        try:
            b_cfg = load_browser_config(browser_cfg_path)
        except Exception:
            b_cfg = None
        browser_uses_live_registry = False
        browser_was_already_running = False
        if b_cfg is not None and b_cfg.enabled and arm_once(
            locks_con, BROWSER_SESSION_LOCK_KEY, now=now_epoch, stale_after_s=900.0
        ):
            browser_locked = True
            if browser_backend is None and browser_state_path is None:
                existing_live = peek_live_browser_manager()
                browser_was_already_running = bool(
                    existing_live is not None and existing_live.is_live_running()
                )
                browser_mgr = get_live_browser_manager(
                    cfg=b_cfg,
                    locks_db_path=locks_db_path,
                    state_path=effective_browser_state,
                    bookmarks_path=effective_browser_bookmarks,
                    source="permanence",
                )
                browser_uses_live_registry = True
            else:
                browser_mgr = BrowserSessionManager(
                    cfg=b_cfg,
                    backend=browser_backend,
                    locks_db_path=locks_db_path,
                    state_path=effective_browser_state,
                    bookmarks_path=effective_browser_bookmarks,
                    resolve_dns=False if browser_backend is not None else None,
                    source="permanence",
                )
            browser_mgr.begin_turn(f"permanence:{now_epoch}")
            b_handlers = make_browser_tool_handlers(
                manager=browser_mgr,
                origin="permanence_unattended",
            )
            schemas.extend(BROWSER_TOOL_SCHEMAS)
            handlers.update(b_handlers)

        # Forced-provenance `record_reading` capped at MAX_LEDGER_ENTRIES_PER_CYCLE = 2!
        def _handle_permanence_record_reading(args: dict[str, Any]) -> dict[str, Any]:
            if len(recorded_reading_ids) >= MAX_LEDGER_ENTRIES_PER_CYCLE:
                return {
                    "status": "refused",
                    "error": (
                        f"permanence cycle cap reached ({MAX_LEDGER_ENTRIES_PER_CYCLE} reading ledger "
                        "entries per cycle)"
                    ),
                }
            # FORCE unattended provenance regardless of any model-supplied arguments!
            try:
                entry = record_reading_entry(
                    source_url=str(args.get("source_url") or ""),
                    title=str(args.get("title") or ""),
                    summary=str(args.get("summary") or ""),
                    activity_kind=str(args.get("activity_kind") or "article"),
                    companion_take=str(args.get("companion_take") or ""),
                    share_worthy=bool(args.get("share_worthy", False)),
                    origin="permanence_unattended",
                    human_reviewed=False,
                    topic=str(args.get("topic") or "") or None,
                    source="permanence",
                    resolve_dns=False,
                    library_dir=library_dir,
                    archive_dir=effective_archive,
                    backups_dir=effective_backups,
                    changes_dir=effective_changes,
                    vectors_db_path=effective_vectors,
                    now_utc=clock_fn(),
                )
            except (PermissionError, ValueError) as exc:
                return {"status": "refused", "error": str(exc)}
            claim_id = str(entry.get("entry_id") or entry.get("existing_id") or "")
            if entry.get("status") == "recorded" and claim_id:
                recorded_reading_ids.append(claim_id)
            return {
                "status": str(entry.get("status") or "recorded"),
                "claim_id": claim_id,
                "origin": "permanence_unattended",
                "human_reviewed": False,
                "remaining_cycle_cap": MAX_LEDGER_ENTRIES_PER_CYCLE - len(recorded_reading_ids),
            }

        schemas.append(RECORD_READING_TOOL_SCHEMA)
        handlers["record_reading"] = _handle_permanence_record_reading

        # Optional direct YouTube search + 20m/day quota + 10m auto-clip single-round video-chip handoff
        yt_quota_summary: dict[str, Any] | None = None
        if youtube_enabled and video_tier is not None:
            yt_quota_summary = get_permanence_youtube_daily_usage(
                stats_dir=effective_stats,
                timezone_name=companion_cfg.timezone,
                daily_quota_seconds=permanence_youtube_daily_quota_seconds,
                now_utc=now_utc,
            )
            schemas.append(SEARCH_YOUTUBE_TOOL_SCHEMA)
            handlers["search_youtube"] = make_search_youtube_tool_handler(
                allowlist=url_allowlist,
                known_durations=known_video_durations,
                ytdlp_searcher=youtube_searcher,
                max_calls_per_turn=3,
            )

            watch_calls_in_cycle = {"count": 0}

            def _handle_permanence_watch_youtube(args: dict[str, Any]) -> dict[str, Any]:
                if watch_calls_in_cycle["count"] >= MAX_WATCHING_ENTRIES_PER_CYCLE:
                    return {
                        "ok": False,
                        "status": "refused",
                        "error_code": "cycle_watch_cap",
                        "error": (
                            f"permanence cycle watch cap reached "
                            f"({MAX_WATCHING_ENTRIES_PER_CYCLE} watches per cycle)"
                        ),
                    }
                raw_url = str(args.get("url") or "").strip()
                try:
                    canonical_url, vid = parse_youtube_url(raw_url)
                except ValueError as exc:
                    return {"ok": False, "status": "refused", "error_code": "invalid_url", "error": str(exc)}

                usage_now = get_permanence_youtube_daily_usage(
                    stats_dir=effective_stats,
                    timezone_name=companion_cfg.timezone,
                    daily_quota_seconds=permanence_youtube_daily_quota_seconds,
                    now_utc=clock_fn(),
                )
                dur_sec = known_video_durations.get(vid)
                if dur_sec is None:
                    dur_sec = probe_youtube_duration_seconds(
                        canonical_url,
                        duration_prober=youtube_duration_prober,
                    )
                    if dur_sec is not None:
                        known_video_durations[vid] = dur_sec

                clip_plan = compute_permanence_clip_window(
                    start_offset=args.get("start_offset"),
                    end_offset=args.get("end_offset"),
                    video_duration_seconds=dur_sec,
                    max_watch_seconds=permanence_youtube_max_watch_seconds,
                    remaining_daily_seconds=usage_now["seconds_remaining"],
                )
                if not clip_plan.get("allowed"):
                    return {
                        "ok": False,
                        "status": "refused",
                        "error_code": str(clip_plan.get("error_code") or "quota_refused"),
                        "error": str(clip_plan.get("error") or "watch refused"),
                        "daily_seconds_used": usage_now["seconds_used"],
                        "daily_quota_seconds": usage_now["daily_quota_seconds"],
                        "daily_seconds_remaining": usage_now["seconds_remaining"],
                    }

                watch_turn_id = f"perm_watch_{_utc_now(clock_fn()).strftime('%Y%m%dT%H%M%SZ')}_{watch_calls_in_cycle['count']}"
                prep = prepare_direct_youtube_watch(
                    url=canonical_url,
                    start_offset=clip_plan["start_offset"],
                    end_offset=clip_plan["end_offset"],
                    supports_video=True,
                    allowlist=url_allowlist,
                    stats_dir=effective_stats,
                    switches_dir=effective_switches,
                    logs_dir=effective_logs,
                    cache_dir=effective_cache,
                    session_id=perm_session_id,
                    turn_id=watch_turn_id,
                    watch_mode="direct",
                    source_tool="watch_youtube",
                    now_utc=clock_fn(),
                )
                if not prep.get("ok"):
                    return prep

                watch_calls_in_cycle["count"] += 1
                updated_quota = record_permanence_youtube_watch_seconds(
                    video_id=vid,
                    url=canonical_url,
                    watched_seconds=int(clip_plan["watched_seconds"]),
                    clip_window=prep.get("clip_window"),
                    auto_clipped=bool(clip_plan["auto_clipped"]),
                    stats_dir=effective_stats,
                    timezone_name=companion_cfg.timezone,
                    daily_quota_seconds=permanence_youtube_daily_quota_seconds,
                    now_utc=clock_fn(),
                )
                prep["auto_clipped"] = bool(clip_plan["auto_clipped"])
                prep["clip_reason"] = str(clip_plan.get("clip_reason") or "")
                prep["watched_seconds"] = int(clip_plan["watched_seconds"])
                prep["video_duration_seconds"] = clip_plan.get("video_duration_seconds")
                prep["has_more_video"] = bool(clip_plan["has_more_video"])
                prep["resume_from_offset"] = clip_plan.get("resume_from_offset")
                prep["daily_seconds_used"] = updated_quota["seconds_used"]
                prep["daily_quota_seconds"] = updated_quota["daily_quota_seconds"]
                prep["daily_seconds_remaining"] = updated_quota["seconds_remaining"]
                prep["_perm_watch_meta"] = {
                    "turn_id": watch_turn_id,
                    "video_id": vid,
                    "url": canonical_url,
                    "clip_window": prep.get("clip_window"),
                }
                if clip_plan["auto_clipped"]:
                    prep["auto_clip_notice"] = (
                        f"Auto-clipped to {clip_plan['start_offset']}..{clip_plan['end_offset']} "
                        f"({clip_plan['watched_seconds']}s; reason={clip_plan['clip_reason']}). "
                        + (
                            f"More video remains; resume from start_offset={clip_plan['resume_from_offset']} later."
                            if clip_plan.get("resume_from_offset")
                            else ""
                        )
                    ).strip()
                return prep

            schemas.append(WATCH_YOUTUBE_TOOL_SCHEMA)
            handlers["watch_youtube"] = _handle_permanence_watch_youtube

            def _handle_permanence_record_watching(args: dict[str, Any]) -> dict[str, Any]:
                if len(recorded_watching_ids) >= MAX_WATCHING_ENTRIES_PER_CYCLE:
                    return {
                        "status": "refused",
                        "error": (
                            f"permanence cycle cap reached ({MAX_WATCHING_ENTRIES_PER_CYCLE} watching "
                            "ledger entries per cycle)"
                        ),
                    }
                try:
                    entry = record_watching_entry(
                        source_url=str(args.get("source_url") or ""),
                        title=str(args.get("title") or ""),
                        summary=str(args.get("summary") or ""),
                        companion_take=str(args.get("companion_take") or ""),
                        share_worthy=bool(args.get("share_worthy", False)),
                        origin="permanence_unattended",
                        human_reviewed=False,
                        topic=str(args.get("topic") or "") or None,
                        receipt_id=str(args.get("receipt_id") or "") or None,
                        processing_mode="direct",
                        clip_window=args.get("clip_window") if isinstance(args.get("clip_window"), dict) else None,
                        cache_dir=effective_cache,
                        session_id=perm_session_id,
                        source="permanence",
                        library_dir=library_dir,
                        archive_dir=effective_archive,
                        backups_dir=effective_backups,
                        changes_dir=effective_changes,
                        now_utc=clock_fn(),
                    )
                except (PermissionError, ValueError) as exc:
                    return {"status": "refused", "error": str(exc)}
                entry_id = str(entry.get("entry_id") or entry.get("existing_id") or "")
                if entry.get("status") == "recorded" and entry_id:
                    recorded_watching_ids.append(entry_id)
                pinned_trace = False
                try:
                    _cu, vid = parse_youtube_url(str(args.get("source_url") or ""))
                    trace_meta = saved_watch_traces.get(vid)
                    if entry_id and trace_meta and trace_meta.get("turn_id"):
                        pin_watching_thinking(
                            entry_id,
                            str(trace_meta["turn_id"]),
                            watch_mode="direct",
                            clip_window=trace_meta.get("clip_window"),
                            thinking_dir=effective_thinking,
                            library_dir=library_dir,
                            archive_dir=effective_archive,
                            now_utc=clock_fn(),
                        )
                        pinned_trace = True
                except Exception:
                    pinned_trace = False
                return {
                    "status": str(entry.get("status") or "recorded"),
                    "entry_id": entry_id,
                    "origin": "permanence_unattended",
                    "human_reviewed": False,
                    "processing_mode": "direct",
                    "thinking_pinned": pinned_trace,
                    "remaining_cycle_cap": MAX_WATCHING_ENTRIES_PER_CYCLE - len(recorded_watching_ids),
                }

            schemas.append(RECORD_WATCHING_TOOL_SCHEMA)
            handlers["record_watching"] = _handle_permanence_record_watching

        schemas.append(MANAGE_READING_QUEUE_TOOL_SCHEMA)
        handlers["manage_reading_queue"] = make_manage_reading_queue_tool_handler(
            reading_queue_path=effective_reading_queue,
            data_dir=base_data_dir,
            added_by="permanence",
            url_allowlist=url_allowlist,
            resolve_dns=False,
            now_fn=clock_fn,
        )
        schemas.append(MANAGE_OUTWARD_TOPICS_TOOL_SCHEMA)
        handlers["manage_outward_topics"] = make_manage_outward_topics_tool_handler(
            outward_topics_path=effective_outward_topics,
            data_dir=base_data_dir,
            now_fn=clock_fn,
        )
        schemas.append(DISCOVER_RSS_FEEDS_TOOL_SCHEMA)
        handlers["discover_rss_feeds"] = make_discover_rss_feeds_tool_handler(
            web_search_cfg=ws_cfg,
            http_client=http_client,
        )
        schemas.append(MANAGE_RSS_SUBSCRIPTIONS_TOOL_SCHEMA)
        handlers["manage_rss_subscriptions"] = make_manage_rss_subscriptions_tool_handler(
            feed_subscriptions_path=effective_feed_subscriptions,
            data_dir=base_data_dir,
            feeds_cfg_path=feeds_cfg_path,
            http_client=http_client,
            now_fn=clock_fn,
        )
        active_queue = list_active_reading_queue(
            reading_queue_path=effective_reading_queue,
            data_dir=base_data_dir,
            limit=8,
        )
        if active_queue:
            url_allowlist.add_urls([str(r["url"]) for r in active_queue if r.get("url")])

        # Dual-mode Permanence state machine:
        # - When `outbound.json` is disabled (`is_outbound_allowed == False`), start in `read_only`
        #   mode automatically with zero switch call needed and full read-only memory context.
        # - When `outbound.json` is enabled, start in `outbound` mode (air-gapped) and mount
        #   `permanence_enter_read_only` (0-round cost, irreversible one-way latch locking outbound).
        read_only_mode = not is_outbound_allowed
        outbound_locked = not is_outbound_allowed
        mode_switch_count = 0
        eff_max_ctx_calls = max(0, int(max_context_calls))
        eff_max_ctx_rounds = max(0, int(max_context_rounds))
        context_calls_used = 0
        context_rounds_used = 0
        outward_rounds_used = 0
        primary_speaker = default_primary_speaker(companion_cfg=companion_cfg)
        base_diary_handler = make_read_diary_tool_handler(
            diary_dir=effective_diary,
            turns_db_path=turns_db_path,
            now_fn=clock_fn,
        )

        shelf = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=companion_cfg_path)

        def _check_context_tool_allowed(tool_name: str) -> dict[str, Any] | None:
            if not read_only_mode:
                return {
                    "ok": False,
                    "status": "refused",
                    "error": (
                        f"{tool_name} is unavailable while Permanence is in 'outbound' mode; "
                        "call `permanence_enter_read_only` first to lock outbound tools and unlock memory reads."
                    ),
                }
            if context_calls_used >= eff_max_ctx_calls:
                return {
                    "ok": False,
                    "status": "refused",
                    "error_code": "context_cap_reached",
                    "error": (
                        f"Permanence context-enrichment cap reached ({context_calls_used}/{eff_max_ctx_calls} calls); "
                        "proceed with your outward exploration rounds or choose silence."
                    ),
                }
            return None

        def _handle_perm_load_block(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal context_calls_used
            ref = _check_context_tool_allowed("load_block")
            if ref is not None:
                return ref
            context_calls_used += 1
            return load_block(str(args.get("block_id", "")), library_dir=library_dir)

        def _handle_perm_search_archive(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal context_calls_used
            ref = _check_context_tool_allowed("search_archive")
            if ref is not None:
                return ref
            context_calls_used += 1
            return search_archive(
                str(args.get("query", "")),
                turns_db_path=turns_db_path,
                archive_dir=effective_archive,
                owner_username=None,
                include_archive_files=True,
                library_dir=library_dir,
                now_utc=clock_fn(),
            )

        def _handle_perm_list_sessions(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal context_calls_used
            ref = _check_context_tool_allowed("list_sessions")
            if ref is not None:
                return ref
            context_calls_used += 1
            return list_sessions_for_tool(
                limit=int(args.get("limit", 10)),
                turns_db_path=turns_db_path,
                owner_username=None,
                now_utc=clock_fn(),
            )

        def _handle_perm_read_session_turns(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal context_calls_used
            ref = _check_context_tool_allowed("read_session_turns")
            if ref is not None:
                return ref
            context_calls_used += 1
            return read_session_turns_for_tool(
                str(args.get("session_id", "")),
                limit=int(args.get("limit", 20)),
                around_turn_id=str(args.get("around_turn_id") or "") or None,
                include_shadow_notes=bool(args.get("include_shadow_notes", False)),
                allow_shadow_notes=True,
                turns_db_path=turns_db_path,
                owner_username=None,
                now_utc=clock_fn(),
            )

        def _handle_perm_read_diary(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal context_calls_used
            ref = _check_context_tool_allowed("read_diary")
            if ref is not None:
                return ref
            context_calls_used += 1
            return base_diary_handler(args)

        def _handle_perm_recall_memories(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal context_calls_used
            ref = _check_context_tool_allowed("recall_memories")
            if ref is not None:
                return ref
            context_calls_used += 1
            mode = resolve_recall_mode(companion_cfg)
            if mode != "active":
                return {
                    "ok": True,
                    "mode": mode,
                    "rendered_block": "",
                    "note": (
                        f"Associative recall is currently in {mode!r} mode; "
                        "use `search_archive` or `load_block` for explicit lookup."
                    ),
                }
            q = str(args.get("query") or "").strip()
            if not q:
                return {"ok": False, "status": "refused", "error": "recall_memories requires non-empty 'query'"}
            try:
                rec = recall_associative_memories(
                    user_prompt=q,
                    speaker=primary_speaker,
                    turn_id="permanence",
                    session_id=perm_session_id,
                    companion_cfg=companion_cfg,
                    vectors_db_path=effective_vectors,
                    logs_dir=effective_logs,
                    now_utc=clock_fn(),
                )
                return {
                    "ok": True,
                    "mode": rec.mode,
                    "rendered_block": rec.rendered_block,
                    "stm_count": len(rec.stm_items),
                    "ltm_count": len(rec.ltm_items),
                    "mistake_count": len(rec.mistake_items),
                }
            except Exception as exc:
                return {"ok": False, "status": "error", "error": str(exc)}

        context_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            "load_block": _handle_perm_load_block,
            "search_archive": _handle_perm_search_archive,
            "list_sessions": _handle_perm_list_sessions,
            "read_session_turns": _handle_perm_read_session_turns,
            "read_diary": _handle_perm_read_diary,
            "recall_memories": _handle_perm_recall_memories,
        }

        def _handle_enter_read_only(args: dict[str, Any]) -> dict[str, Any]:
            nonlocal read_only_mode, outbound_locked, mode_switch_count
            if read_only_mode:
                return {
                    "ok": True,
                    "mode": "read_only",
                    "outbound_locked": True,
                    "note": "Already in read_only mode.",
                }
            read_only_mode = True
            outbound_locked = True
            mode_switch_count += 1
            block_ids = _list_available_library_block_ids(library_dir)
            recent_line = _build_permanence_recent_sessions_line(
                turns_db_path=turns_db_path,
                host_display_name=companion_cfg.primary_display_name or "Host",
                companion_name=shelf.companion_name or companion_cfg.name or "Companion",
                now_utc=clock_fn(),
                max_sessions=3,
            )
            return {
                "ok": True,
                "mode": "read_only",
                "outbound_locked": True,
                "round_cost": 0,
                "context_calls_budget": eff_max_ctx_calls,
                "context_rounds_budget": eff_max_ctx_rounds,
                "available_library_blocks": block_ids,
                "recent_sessions": recent_line or "none",
                "reason_recorded": str(args.get("reason") or "").strip()[:200],
                "note": (
                    "Switched irreversibly to read_only mode for this cycle. All outbound posting "
                    "tools are now locked and unmounted; read-only memory context tools are unlocked."
                ),
            }

        handlers.update(context_handlers)
        handlers["permanence_enter_read_only"] = _handle_enter_read_only

        base_outward_schemas = list(schemas)

        def _current_active_schemas() -> list[dict[str, Any]]:
            active: list[dict[str, Any]] = []
            for s in base_outward_schemas:
                if outbound_locked and str(s.get("name") or "") in PERMANENCE_OUTBOUND_TOOLS:
                    continue
                active.append(s)
            if read_only_mode:
                if context_calls_used < eff_max_ctx_calls and context_rounds_used < eff_max_ctx_rounds:
                    active.extend(_PERMANENCE_CONTEXT_TOOL_SCHEMAS)
            else:
                if mode_switch_count == 0:
                    active.append(_PERMANENCE_ENTER_READ_ONLY_SCHEMA)
            return active

        # HARD V9 §5.4 ENGINE ALLOWLIST ASSERTION BEFORE ANY LLM CALL!
        initial_schemas = _current_active_schemas()
        assert_engine_tool_allowlist("permanence", [s["name"] for s in initial_schemas])
        assert_engine_tool_allowlist("permanence", list(handlers.keys()))

        # Build outward-safe seeds ONLY (ZERO threads.json, ZERO private blocks!).
        seeds = collect_outward_safe_seeds(
            library_dir=library_dir,
            outward_topics_path=effective_outward_topics,
            data_dir=base_data_dir,
        )
        seed_lines = (
            [f"- [{s['source']}:{s['seed_id']}] {s['text'][:180]}" for s in seeds[:12]]
            if seeds
            else ["(no explicit outward_safe seeds configured; free serendipity / world_window / feeds)"]
        )

        clock_block = build_clock_block(now_utc, companion_cfg.timezone)
        sys_prompt = (
            shelf.rendered_text
            + clock_block
            + _build_permanence_system_suffix(
                starts_read_only=read_only_mode,
                max_context_calls=eff_max_ctx_calls,
                max_context_rounds=eff_max_ctx_rounds,
            )
        )

        avail_activities = ", ".join(
            sorted(k for k in OUTWARD_ACTIVITY_REGISTRY.keys() if k != "mailbox")
        )
        queue_block = format_reading_queue_block(active_queue, max_items=8)
        queue_section = f"\n\n{queue_block}" if queue_block else ""
        yt_line = ""
        if yt_quota_summary is not None:
            rem_min = yt_quota_summary["seconds_remaining"] // 60
            tot_min = yt_quota_summary["daily_quota_seconds"] // 60
            max_w_min = permanence_youtube_max_watch_seconds // 60
            yt_line = (
                f"youtube_daily_watch_remaining: {yt_quota_summary['seconds_remaining']}s "
                f"(~{rem_min}m / {tot_min}m daily quota; videos longer than {max_w_min}m auto-clip)\n"
            )
        mode_section = ""
        if read_only_mode:
            avail_blocks = _list_available_library_block_ids(library_dir)
            recent_sess_line = _build_permanence_recent_sessions_line(
                turns_db_path=turns_db_path,
                host_display_name=companion_cfg.primary_display_name or "Host",
                companion_name=shelf.companion_name or companion_cfg.name or "Companion",
                now_utc=now_utc,
                max_sessions=3,
            )
            mode_lines = [
                f"permanence_mode: read_only (outbound disabled; context budget: {eff_max_ctx_calls} calls / "
                f"{eff_max_ctx_rounds} pure-context rounds separate from {MAX_PERMANENCE_OUTWARD_ROUNDS} outward rounds)"
            ]
            if avail_blocks:
                mode_lines.append("available_library_blocks: " + ", ".join(avail_blocks))
            if recent_sess_line:
                mode_lines.append(recent_sess_line)
            mode_section = "\n".join(mode_lines) + "\n"
        else:
            mode_section = (
                "permanence_mode: outbound (air-gapped; call `permanence_enter_read_only` at 0-round cost "
                "if you want to lock outbound tools and unlock read-only memory context for this cycle)\n"
            )
        user_msg = (
            mode_section
            + f"available_activities: {avail_activities}\n"
            + f"max_reading_ledger_entries_this_cycle: {MAX_LEDGER_ENTRIES_PER_CYCLE}\n"
            + yt_line
            + "\n=== OUTWARD-SAFE CURIOSITY SEEDS (STRICTLY NON-PRIVATE) ===\n"
            + "\n".join(seed_lines)
            + queue_section
            + "\n\nExplore using your read-only outward tools if curious (or choose `silence` immediately). "
            "Use `manage_reading_queue` to park long papers/articles or save your `cursor_offset` across cycles. "
            "Finish with a single valid JSON object."
        )

        llm = client if client is not None else LLMClient()
        messages: list[dict[str, Any]] = [{"role": "user", "content": user_msg}]
        seen_tools: dict[tuple[str, str], bool] = {}
        total_pt = 0
        total_ct = 0
        llm_calls = 0
        last_res: Any = None
        pending_video_handoff = False
        pending_video_meta: dict[str, Any] | None = None
        max_total_rounds = MAX_PERMANENCE_OUTWARD_ROUNDS + eff_max_ctx_rounds + 1
        round_idx = 0

        while round_idx <= max_total_rounds:
            round_is_video = bool(pending_video_handoff and video_tier is not None)
            active_tier = video_tier if round_is_video else tier
            assert active_tier is not None
            budget_workload = "watch_youtube" if round_is_video else "permanence"
            b_now = check_workload_budget(
                budget_workload,
                stats_dir=effective_stats,
                switches_dir=effective_switches,
                now_utc=clock_fn(),
            )
            if not b_now.allowed:
                break
            allow_tools = (
                outward_rounds_used < MAX_PERMANENCE_OUTWARD_ROUNDS
                and round_idx < max_total_rounds
            )
            round_schemas = _current_active_schemas() if allow_tools else None
            if round_schemas is not None:
                assert_engine_tool_allowlist("permanence", [s["name"] for s in round_schemas])
            complete_kwargs: dict[str, Any] = {
                "system_prompt": sys_prompt,
                "messages": messages,
                "tools": round_schemas,
            }
            if round_is_video:
                complete_kwargs["include_thoughts"] = True

            round_billing_tier = ""
            if round_is_video and active_tier.provider == "gemini":
                from dataclasses import replace as _dc_replace

                from companion.llm.client import LLMError
                from companion.tools.youtube import (
                    is_gemini_quota_exhausted_error,
                    resolve_youtube_gemini_api_keys,
                )

                vid_cascade = resolve_youtube_gemini_api_keys(
                    fallback_env=active_tier.api_key_env
                )
                if not vid_cascade:
                    vid_cascade = [("paid", active_tier.api_key_env, "")]
                res = None
                for c_idx, (c_tier_name, c_env, _c_key) in enumerate(vid_cascade):
                    round_billing_tier = c_tier_name
                    call_tier = (
                        _dc_replace(active_tier, api_key_env=c_env)
                        if c_env and c_env != active_tier.api_key_env
                        else active_tier
                    )
                    try:
                        res = llm.complete(call_tier, **complete_kwargs)
                        break
                    except LLMError as exc:
                        http_st = int(getattr(exc, "status_code", 0) or 0)
                        raw_b = str(getattr(exc, "response_body", "") or str(exc))
                        if (
                            c_tier_name == "free"
                            and (c_idx + 1) < len(vid_cascade)
                            and is_gemini_quota_exhausted_error(
                                status_code=http_st, body=raw_b
                            )
                        ):
                            log_companion_event(
                                category="youtube",
                                level="info",
                                message=(
                                    f"[watch_youtube] Free Tier quota reached "
                                    f"(HTTP {http_st}), falling back to Paid Tier (permanence)"
                                ),
                                detail={
                                    "cycle_id": cycle_id,
                                    "http_status": http_st,
                                    "from_billing_tier": "free",
                                    "to_billing_tier": "paid",
                                },
                                logs_dir=effective_logs,
                                now_utc=clock_fn(),
                            )
                            continue
                        raise
                assert res is not None
            else:
                res = llm.complete(active_tier, **complete_kwargs)
            from companion.memory.cache_telemetry import record_completion_cache_telemetry

            record_completion_cache_telemetry(
                res,
                operation="watch_youtube" if round_is_video else "permanence",
                tier=active_tier,
                round_index=round_idx,
                billing_tier=round_billing_tier if round_is_video else "",
                stats_dir=effective_stats,
                now_utc=clock_fn(),
            )
            llm_calls += 1
            total_pt += res.prompt_tokens
            total_ct += res.completion_tokens
            last_res = res
            record_workload_usage(
                budget_workload,
                input_tokens=res.prompt_tokens,
                output_tokens=res.completion_tokens,
                thinking_tokens=int(getattr(res, "thinking_tokens", 0) or 0),
                stats_dir=effective_stats,
                logs_dir=effective_logs,
                switches_dir=effective_switches,
                now_utc=clock_fn(),
            )

            # Single-round direct video guarantee: immediately persist native thinking & strip
            # transient `"videos"` from `messages`, returning the next round back to `cheap`!
            if round_is_video:
                watch_thought = str(getattr(res, "reasoning_content", "") or "").strip()
                if watch_thought and pending_video_meta is not None:
                    w_tid = str(pending_video_meta.get("turn_id") or "")
                    w_vid = str(pending_video_meta.get("video_id") or "")
                    if w_tid and w_vid:
                        try:
                            saved_path = save_ephemeral_thinking(
                                turn_id=w_tid,
                                session_id=perm_session_id,
                                chip_id=active_tier.chip_id,
                                model=res.model,
                                turn_mode="permanence_watch",
                                rounds=[
                                    {
                                        "round_index": round_idx,
                                        "round_number": round_idx + 1,
                                        "text": watch_thought,
                                    }
                                ],
                                thinking_dir=effective_thinking,
                                now_utc=clock_fn(),
                            )
                            if saved_path is not None:
                                saved_watch_traces[w_vid] = dict(pending_video_meta)
                        except Exception:
                            pass
                for _m in messages:
                    if isinstance(_m, dict) and _m.get("videos"):
                        _v_uris = [
                            str(v.get("file_uri") or "")
                            for v in _m.get("videos") or []
                            if isinstance(v, dict)
                        ]
                        _m.pop("videos", None)
                        _prev_txt = str(_m.get("content") or "").strip()
                        _drop_note = (
                            f"[Direct video stream ({', '.join(u for u in _v_uris if u)}) "
                            "was viewed in the previous round and dropped from context to save tokens.]"
                        )
                        _m["content"] = f"{_prev_txt}\n{_drop_note}".strip()
                pending_video_handoff = False
                pending_video_meta = None

            if not res.tool_calls or not allow_tools:
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": res.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "name": tc.name,
                            "arguments": tc.arguments,
                            **(
                                {"thought_signature": tc.thought_signature}
                                if getattr(tc, "thought_signature", "")
                                else {}
                            ),
                        }
                        for tc in res.tool_calls
                    ],
                }
            )
            round_inline_videos: list[dict[str, Any]] = []
            round_watch_meta: dict[str, Any] | None = None
            called_names: list[str] = []
            for tc in res.tool_calls:
                called_names.append(tc.name)
                if outbound_locked and tc.name in PERMANENCE_OUTBOUND_TOOLS:
                    tool_out: dict[str, Any] = {
                        "ok": False,
                        "status": "refused",
                        "error": f"outbound tool {tc.name!r} is locked in read_only mode for this cycle",
                    }
                elif not read_only_mode and tc.name in PERMANENCE_CONTEXT_TOOLS:
                    tool_out = {
                        "ok": False,
                        "status": "refused",
                        "error": (
                            f"{tc.name} is unavailable while Permanence is in 'outbound' mode; "
                            "call `permanence_enter_read_only` first."
                        ),
                    }
                else:
                    canonical = json.dumps(tc.arguments, sort_keys=True, separators=(",", ":"))
                    key = action_key(tc.name, "", canonical)
                    if not claim_once(seen_tools, key, scope="permanence"):
                        tool_out = {
                            "status": "not_replayed",
                            "detail": f"identical tool call {tc.name!r} already executed",
                        }
                    else:
                        fn = handlers.get(tc.name)
                        tool_out = (
                            fn(tc.arguments)
                            if fn is not None
                            else {"status": "error", "error": f"disallowed tool {tc.name!r}"}
                        )
                if isinstance(tool_out, dict):
                    inline_vid = tool_out.pop("_inline_video", None)
                    w_meta = tool_out.pop("_perm_watch_meta", None)
                    if isinstance(inline_vid, dict) and inline_vid.get("file_uri"):
                        round_inline_videos.append(inline_vid)
                        if isinstance(w_meta, dict):
                            round_watch_meta = w_meta
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": json.dumps(tool_out, ensure_ascii=False),
                    }
                )
            if round_inline_videos and video_tier is not None:
                vid_captions = [
                    str(v.get("caption") or "").strip()
                    for v in round_inline_videos
                    if str(v.get("caption") or "").strip()
                ]
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            "\n\n".join(vid_captions)
                            if vid_captions
                            else "Attached YouTube video stream for single-round direct perception."
                        ),
                        "videos": [
                            {
                                "file_uri": str(v["file_uri"]),
                                **(
                                    {"start_offset": str(v["start_offset"])}
                                    if v.get("start_offset")
                                    else {}
                                ),
                                **(
                                    {"end_offset": str(v["end_offset"])}
                                    if v.get("end_offset")
                                    else {}
                                ),
                            }
                            for v in round_inline_videos
                        ],
                    }
                )
                pending_video_handoff = True
                pending_video_meta = round_watch_meta

            # Separate budget accounting:
            # - mode-switch-only round (`permanence_enter_read_only`) costs 0 outward & 0 context rounds
            # - pure context-enrichment round increments `context_rounds_used` (0 outward rounds!)
            # - outward or mixed round increments `outward_rounds_used`
            if called_names and all(n == "permanence_enter_read_only" for n in called_names):
                pass
            elif called_names and all(
                n in PERMANENCE_CONTEXT_TOOLS or n == "permanence_enter_read_only"
                for n in called_names
            ):
                context_rounds_used += 1
            else:
                outward_rounds_used += 1
            round_idx += 1

        final_mode = "read_only" if read_only_mode else "outbound"
        recorded_ids = recorded_reading_ids + recorded_watching_ids
        raw_final = (last_res.content if last_res is not None else "") or ""
        tick_id = make_tick_id("permanence", now_utc=now_utc)
        staged = stage_raw_model_output(
            tick_id,
            raw_output=raw_final,
            source="permanence",
            chip_id=tier.chip_id,
            model=tier.model,
            meta={"trigger": trigger, "recorded_count": len(recorded_ids)},
            logs_dir=effective_logs,
            now_utc=now_utc,
        )
        retain_pulse_raw_output(
            staged,
            tick_id=tick_id,
            status="ok",
            raw_output=raw_final,
            source="permanence",
            chip_id=tier.chip_id,
            model=tier.model,
            finish_reason=getattr(last_res, "finish_reason", None),
            meta={"trigger": trigger, "recorded_ids": recorded_ids},
            logs_dir=effective_logs,
            now_utc=now_utc,
        )

        parsed_obj = _extract_json_object(raw_final)
        obj = parsed_obj or {}
        decision = str(obj.get("decision") or ("done" if recorded_ids else "silence")).strip().lower()
        activity = str(obj.get("activity") or "none").strip().lower()
        skip_reason = str(obj.get("skip_reason") or "").strip()
        final_finish_reason = getattr(last_res, "finish_reason", None)
        cycle_status = "ok"
        if is_truncated_finish_reason(final_finish_reason):
            cycle_status = "truncated"
        elif parsed_obj is None and raw_final.strip():
            cycle_status = "parse_error"

        try:
            _save_permanence_last_cycle(
                {
                    "status": cycle_status,
                    "permanence_mode": final_mode,
                    "context_calls_used": context_calls_used,
                    "timestamp_utc": _utc_now(clock_fn()).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "activity": activity,
                    "recorded_ids": list(recorded_ids),
                    "finish_reason": str(final_finish_reason or ""),
                    "error_class": "",
                    "tick_id": tick_id,
                },
                stats_dir=effective_stats,
            )
        except Exception:
            pass

        final_reason = "recorded" if recorded_ids else ("silence" if decision == "silence" else "silence")
        # `skip_reason` is strictly optional and ONLY populated if explicitly provided by the resident.

        offered_actions = ["record_reading"] + (["record_watching"] if youtube_enabled else [])
        chosen_actions: list[str] = []
        if recorded_reading_ids:
            chosen_actions.append("record_reading")
        if recorded_watching_ids:
            chosen_actions.append("record_watching")
        record_decision_event(
            kind="permanence",
            trigger=trigger,
            chip_id=tier.chip_id,
            model=tier.model,
            offered_actions=offered_actions,
            chosen_actions=chosen_actions,
            reason=final_reason,
            skip_reason=skip_reason if not recorded_ids else "",
            llm_calls=llm_calls,
            turns_considered=0,
            stats_dir=effective_stats,
            now_utc=now_utc,
        )
        log_companion_event(
            category="permanence",
            level="info",
            message=(
                f"Permanence cycle ({trigger}) -> {final_reason} "
                f"(activity={activity}, recorded={len(recorded_ids)}, calls={llm_calls})"
            ),
            detail={
                "trigger": trigger,
                "activity": activity,
                "recorded_ids": recorded_ids,
                "skip_reason": skip_reason,
                "llm_calls": llm_calls,
            },
            logs_dir=effective_logs,
            now_utc=now_utc,
        )
        return PermanenceResult(
            ran=True,
            reason=final_reason,
            activity_chosen=activity,
            recorded_ids=tuple(recorded_ids),
            skip_reason=skip_reason,
            llm_calls=llm_calls,
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=total_pt,
            completion_tokens=total_ct,
            permanence_mode=final_mode,
            context_calls_used=context_calls_used,
        )
    except Exception as exc:
        try:
            _save_permanence_last_cycle(
                {
                    "status": "error",
                    "timestamp_utc": _utc_now(clock_fn()).strftime("%Y-%m-%dT%H:%M:%SZ"),
                    "activity": "unknown",
                    "recorded_ids": [],
                    "finish_reason": "",
                    "error_class": type(exc).__name__,
                    "tick_id": make_tick_id("permanence", now_utc=now_utc),
                },
                stats_dir=effective_stats,
            )
        except Exception:
            pass
        raise
    finally:
        if browser_mgr is not None:
            if browser_uses_live_registry:
                if not browser_was_already_running:
                    try:
                        close_live_browser_manager()
                    except Exception:
                        pass
            else:
                try:
                    browser_mgr.session_control("stop")
                except Exception:
                    pass
                try:
                    browser_mgr.close()
                except Exception:
                    pass
        if browser_locked:
            finish(locks_con, BROWSER_SESSION_LOCK_KEY)
        if perm_locked:
            finish(locks_con, PERMANENCE_LOCK_KEY)
        locks_con.close()


def _wrap_feed_for_allowlist(
    feed_result: dict[str, Any],
    *,
    url_allowlist: UrlProvenanceAllowlist,
) -> dict[str, Any]:
    urls: list[str] = []
    for item in feed_result.get("items") or []:
        if not isinstance(item, dict):
            continue
        for key in ("url", "abs_url", "html_url", "ar5iv_url"):
            val = str(item.get(key) or "").strip()
            if val:
                urls.append(val)
    if urls:
        url_allowlist.add_urls(urls)
    return feed_result
