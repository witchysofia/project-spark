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

from companion.config import (
    ModelsConfig,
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
    has_active_lock_prefix,
    open_locks_db,
)
from companion.guards.dedupe import action_key, claim_once
from companion.guards.engine_policy import assert_engine_tool_allowlist
from companion.guards.workload_budgets import (
    check_workload_budget,
    is_workload_switched_off,
    record_workload_usage,
)
from companion.llm.client import LLMClient, is_truncated_finish_reason
from companion.logging_store import log_companion_event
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


_PERMANENCE_SYSTEM_SUFFIX = (
    "\n\n=== PERMANENCE LOOP (AUTONOMOUS OUTWARD INQUIRY — STRICT AIR-GAP) ===\n"
    "This is a quiet, outward-directed inquiry cycle. You are NOT answering the primary host and you have "
    "NO access to private chat transcripts, diary, `human.json`, `people/*`, or `threads.json`.\n"
    "Hard Rules:\n"
    "1. **The Silence Rule:** You have ZERO obligation to find an article, form an opinion, or "
    "write a reading-log entry. If nothing genuinely catches your interest, return "
    '`{"decision": "silence", "activity": "...", "skip_reason": "..."}`.\n'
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
    '- Silence: {"decision": "silence", "activity": "<activity_id|none>", "skip_reason": "honest 1-sentence reason"}\n'
    '- Completed: {"decision": "done", "activity": "<activity_id>", "note": "brief factual note"}'
)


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
    thinking_dir: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    youtube_searcher: Callable[[str, int], list[dict[str, Any]]] | None = None,
    youtube_duration_prober: Callable[[str], int | None] | None = None,
    permanence_youtube_daily_quota_seconds: int = DEFAULT_PERMANENCE_YOUTUBE_DAILY_QUOTA_SECONDS,
    permanence_youtube_max_watch_seconds: int = DEFAULT_PERMANENCE_YOUTUBE_MAX_WATCH_SECONDS,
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

        # HARD V9 §5.4 ENGINE ALLOWLIST ASSERTION BEFORE ANY LLM CALL!
        assert_engine_tool_allowlist("permanence", [s["name"] for s in schemas])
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

        shelf = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=companion_cfg_path)
        clock_block = build_clock_block(now_utc, companion_cfg.timezone)
        sys_prompt = shelf.rendered_text + clock_block + _PERMANENCE_SYSTEM_SUFFIX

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
        user_msg = (
            f"available_activities: {avail_activities}\n"
            f"max_reading_ledger_entries_this_cycle: {MAX_LEDGER_ENTRIES_PER_CYCLE}\n"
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

        for round_idx in range(MAX_PERMANENCE_TOOL_ROUNDS + 1):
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
            allow_tools = round_idx < MAX_PERMANENCE_TOOL_ROUNDS
            complete_kwargs: dict[str, Any] = {
                "system_prompt": sys_prompt,
                "messages": messages,
                "tools": schemas if allow_tools else None,
            }
            if round_is_video:
                complete_kwargs["include_thoughts"] = True
            res = llm.complete(active_tier, **complete_kwargs)
            from companion.memory.cache_telemetry import record_completion_cache_telemetry

            record_completion_cache_telemetry(
                res,
                operation="watch_youtube" if round_is_video else "permanence",
                tier=active_tier,
                round_index=round_idx,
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
            for tc in res.tool_calls:
                canonical = json.dumps(tc.arguments, sort_keys=True, separators=(",", ":"))
                key = action_key(tc.name, "", canonical)
                if not claim_once(seen_tools, key, scope="permanence"):
                    tool_out: dict[str, Any] = {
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
        if not recorded_ids and not skip_reason:
            skip_reason = str(obj.get("note") or "Nothing warranted a reading ledger entry this cycle.").strip()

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
