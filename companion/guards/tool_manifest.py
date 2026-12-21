"""Live-Generated Tool Capability Manifests & Drift Checks (Stage 2 Governance Plumbing).

Design Invariants (Azoth, Morgana & Sofia Stage 2 Rulings & Follow-Up Hardening):
- **Generated from live tool registration/schema lists:** Never a hand-maintained prose
  document. Manifests are generated directly from the live schemas mounted at each
  entry point (`turn_loop._make_default_tool_handlers`, `discord.decision_loop.build_discord_tool_schemas`,
  and `engine_policy.ALLOWED_TOOLS`), and verified by `assert_manifest_matches_live_tools(...)`.
- **Honest enforcement status (descriptive / test-only today):** Currently, NO production
  runtime caller invokes `assert_manifest_matches_live_tools` or `is_tool_allowed_in_room`.
  Therefore all live generators emit `enforcement: "none"`,
  `enforcement_note: "describes_not_entitles"`, `runtime_enforced_by_manifest: False`, and
  `runtime_status: "descriptive_test_only"`, while naming the separate runtime guard
  (`external_runtime_guard`) that actually enforces tool mounting/gating at bind or call time.
  This module NEVER smuggles a runtime gate through a static data file and NEVER claims
  call-time enforcement where no production caller enforces it.
- **Default-deny rooms & fail-closed `resident_facing`:** `per_room_allowlist.default_policy == "deny"`
  (an empty room/kind list means ZERO rooms allowed, NEVER "all rooms"), and `_spec(...)`
  defaults `resident_facing=False` so every resident-facing tool must opt in explicitly.
- **Concrete stores & secret references only:** Every tool enumerates concrete stores touched
  (`reads_stores`, `writes_stores`), secret handling by reference token (`env:...` only, NEVER
  secret values), external-content fencing mode, `resident_facing` boolean, and exact
  `enabling_config_flag`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

TOOL_MANIFEST_SCHEMA_VERSION = 1

VALID_ENFORCEMENT_MODES: frozenset[str] = frozenset({"none", "policy"})
# Production callers that actually invoke `is_tool_allowed_in_room` at call time.
# Empty until a real production runtime guard is wired; any attempt to stamp
# `enforcement="policy"` while empty raises `ValueError("policy_enforcement_not_wired")`.
REGISTERED_POLICY_GUARDS: frozenset[str] = frozenset()
_SECRET_REF_RE = re.compile(r"^(env|vault|keyring):[A-Za-z0-9_.:/-]{1,80}$")

REQUIRED_MANIFEST_ENTRY_FIELDS: frozenset[str] = frozenset(
    {
        "schema_version",
        "tool_name",
        "entry_point",
        "enforcement",
        "enforcement_note",
        "runtime_status",
        "runtime_enforced_by_manifest",
        "external_runtime_guard",
        "bind_limit_note",
        "namespace",
        "schema_summary",
        "side_effects",
        "secret_handling",
        "per_room_allowlist",
        "external_content_fencing",
        "resident_facing",
        "enabling_config_flag",
    }
)


@dataclass(frozen=True)
class ToolCapabilitySpec:
    namespace: str
    effect_class: str  # read_only | write_pending | write_autonomous | write_private | outbound_network | outbound_discord | state_local
    reads_stores: tuple[str, ...]
    writes_stores: tuple[str, ...]
    secret_refs: tuple[str, ...]
    ingests_external_data: bool
    fencing_mode: str  # external_data_fenced_told | metadata_only | not_applicable
    resident_facing: bool
    enabling_config_flag: str
    default_allowed_room_kinds: tuple[str, ...] = ()


def _spec(
    namespace: str,
    effect_class: str,
    *,
    reads: Sequence[str] = (),
    writes: Sequence[str] = (),
    secrets: Sequence[str] = (),
    external: bool = False,
    fencing: str = "not_applicable",
    resident_facing: bool = False,
    flag: str = "default_mounted_primary",
    room_kinds: Sequence[str] = (),
) -> ToolCapabilitySpec:
    for sref in secrets:
        if not _SECRET_REF_RE.fullmatch(sref):
            raise ValueError(f"invalid secret_ref in tool capability spec: {sref!r}")
    return ToolCapabilitySpec(
        namespace=namespace,
        effect_class=effect_class,
        reads_stores=tuple(reads),
        writes_stores=tuple(writes),
        secret_refs=tuple(secrets),
        ingests_external_data=bool(external),
        fencing_mode=fencing,
        resident_facing=bool(resident_facing),
        enabling_config_flag=flag,
        default_allowed_room_kinds=tuple(room_kinds),
    )


# Complete capability spec registry keyed by exact tool name.
# Any live tool registered at an entry point MUST exist here so drift fails loudly!
TOOL_CAPABILITY_SPECS: dict[str, ToolCapabilitySpec] = {
    # --- Tier 2 Library & Archive ---
    "load_block": _spec(
        "memory.library", "read_only",
        reads=("data/library/*.json", "data/library/people/*.json"),
        resident_facing=True, flag="default_mounted_all_speakers", room_kinds=("home_primary", "home_guest"),
    ),
    "search_archive": _spec(
        "memory.archive", "read_only",
        reads=("data/db/turns.sqlite", "data/archive/*.json"),
        resident_facing=True, flag="default_mounted_all_speakers", room_kinds=("home_primary", "home_guest"),
    ),
    "list_sessions": _spec(
        "memory.archive", "read_only",
        reads=("data/db/turns.sqlite",),
        resident_facing=True, flag="default_mounted_all_speakers", room_kinds=("home_primary", "home_guest"),
    ),
    "read_session_turns": _spec(
        "memory.archive", "read_only",
        reads=("data/db/turns.sqlite",),
        resident_facing=True, flag="default_mounted_all_speakers", room_kinds=("home_primary", "home_guest"),
    ),
    "propose_memory_update": _spec(
        "memory.library", "write_pending",
        reads=("data/library/*.json", "data/shelf/*.md"),
        writes=("data/drafts/*.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "list_drafts": _spec(
        "memory.library", "read_only",
        reads=("data/drafts/*.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "manage_threads": _spec(
        "memory.library", "write_autonomous",
        reads=("data/library/threads.json",),
        writes=("data/library/threads.json", "data/backups/*", "data/changes/*.json", "data/approvals/*.json", "data/archive/*"),
        resident_facing=True, flag="default_mounted_all_speakers", room_kinds=("home_primary", "home_guest"),
    ),
    "manage_mistakes": _spec(
        "memory.library", "write_autonomous",
        reads=("data/library/mistakes.json",),
        writes=("data/library/mistakes.json", "data/backups/*", "data/changes/*.json", "data/approvals/*.json", "data/archive/*"),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "update_emotions": _spec(
        "memory.shelf", "write_autonomous",
        reads=("data/shelf/emotions.md",),
        writes=("data/shelf/emotions.md", "data/backups/*", "data/changes/*.json"),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "update_person_notes": _spec(
        "memory.people", "write_autonomous",
        reads=("data/library/people/*.json", "data/archive/people_*_archive.json"),
        writes=("data/library/people/*.json", "data/backups/*", "data/changes/*.json", "data/archive/people_*_archive.json"),
        resident_facing=True, flag="default_mounted_all_speakers", room_kinds=("home_primary", "home_guest"),
    ),
    "update_housemate_notes": _spec(
        "memory.people", "write_autonomous",
        reads=("data/library/people/*.json",),
        writes=("data/library/people/*.json", "data/backups/*", "data/changes/*.json"),
        resident_facing=False, flag="engine_policy.ALLOWED_TOOLS.mailbox",
    ),
    "read_recent_changes": _spec(
        "memory.library", "read_only",
        reads=("data/changes/*.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    # --- Associative Memory & People Lookup / Proposals (opt-in false by default) ---
    "associative_memory_status": _spec(
        "memory.associative", "read_only",
        reads=("data/db/memory_vectors.sqlite", "data/db/turns.sqlite", "config/companion.json", "config/pulse.json"),
        resident_facing=True, flag="companion.associative_status_enabled", room_kinds=("home_primary", "home_guest"),
    ),
    "search_associative_memory": _spec(
        "memory.associative", "read_only",
        reads=("data/db/memory_vectors.sqlite", "data/db/turns.sqlite", "data/archive/*.json"),
        writes=("data/stats/associative_search_audit.jsonl",),
        secrets=("env:GEMINI_API_KEY",),
        resident_facing=True, flag="companion.associative_deliberate_search_enabled", room_kinds=("home_primary", "home_guest"),
    ),
    "recall_memories": _spec(
        "memory.associative", "read_only",
        reads=("data/db/memory_vectors.sqlite",),
        resident_facing=False, flag="engine_policy.ALLOWED_TOOLS.<engine>",
    ),
    "recall_associative": _spec(
        "memory.associative", "read_only",
        reads=("data/db/memory_vectors.sqlite",),
        resident_facing=False, flag="internal_pre_turn_recall",
    ),
    "lookup_people_memory": _spec(
        "memory.people", "read_only",
        reads=("data/library/people/*.json", "data/people_proposals/*.json"),
        writes=("data/stats/people_memory_audit.jsonl",),
        resident_facing=True, flag="companion.people_memory_lookup_enabled", room_kinds=("home_primary", "home_guest"),
    ),
    "propose_people_memory": _spec(
        "memory.people", "write_pending",
        reads=("data/library/people/*.json", "data/people_proposals/*.json"),
        writes=("data/people_proposals/*.json", "data/stats/people_memory_audit.jsonl"),
        resident_facing=True, flag="companion.people_memory_proposals_enabled", room_kinds=("home_primary", "home_guest"),
    ),
    "list_people_proposals": _spec(
        "memory.people", "read_only",
        reads=("data/people_proposals/*.json",),
        resident_facing=True, flag="companion.people_memory_lookup_enabled|companion.people_memory_proposals_enabled",
        room_kinds=("home_primary", "home_guest"),
    ),
    "audit_people_proposal": _spec(
        "memory.people", "write_autonomous",
        reads=("data/people_proposals/*.json", "data/library/people/*.json"),
        writes=("data/people_proposals/*.json", "data/library/people/*.json", "data/backups/*", "data/changes/*.json", "data/approvals/*.json", "data/stats/people_memory_audit.jsonl"),
        resident_facing=True, flag="companion.people_memory_proposals_enabled", room_kinds=("home_primary",),
    ),
    # --- Diary, Thinking, Scratchpad, Carryover, Dreams ---
    "read_diary": _spec(
        "memory.diary", "read_only",
        reads=("data/diary/*",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "consider_diary": _spec(
        "memory.diary", "write_private",
        reads=("data/diary/*",),
        writes=("data/diary/*",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "attach_thinking": _spec(
        "memory.thinking", "write_private",
        reads=("data/thinking/*.json",),
        writes=("data/thinking/*.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "read_session_thinking": _spec(
        "memory.thinking", "read_only",
        reads=("data/thinking/*.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "read_mistake_thinking": _spec(
        "memory.thinking", "read_only",
        reads=("data/thinking/*.json", "data/library/mistakes.json"),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "read_watching_thinking": _spec(
        "memory.thinking", "read_only",
        reads=("data/thinking/*.json", "data/library/watching_log.json"),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "manage_scratchpad": _spec(
        "memory.scratchpad", "state_local",
        reads=("data/scratchpad/*.json",),
        writes=("data/scratchpad/*.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "resolve_carryover_thought": _spec(
        "memory.carryover", "state_local",
        reads=("data/carryover.json",),
        writes=("data/carryover.json", "data/archive/*"),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "review_dream_candidates": _spec(
        "memory.dreams", "write_autonomous",
        reads=("data/dreams/*.json",),
        writes=("data/dreams/*.json", "data/carryover.json"),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "manage_nightmare_consent": _spec(
        "memory.nightmares", "state_local",
        reads=("data/nightmares/*.json",),
        writes=("data/nightmares/*.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    # --- Shelf, Governance, Changelog, Logs, Scaffold Inspection ---
    "review_shelf_proposal": _spec(
        "memory.shelf", "write_pending",
        reads=("data/shelf_proposals/*.json", "data/shelf/*.md"),
        writes=("data/shelf_proposals/*.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "read_audit_shelf": _spec(
        "memory.shelf", "read_only",
        reads=("data/shelf/*.md",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "read_changelog": _spec(
        "house.governance", "read_only",
        reads=("data/changelog.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "read_logs": _spec(
        "house.governance", "read_only",
        reads=("data/logs/*",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "file_design_objection": _spec(
        "house.governance", "write_pending",
        reads=("data/objections/*.json",),
        writes=("data/objections/*.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "read_design_objections": _spec(
        "house.governance", "read_only",
        reads=("data/objections/*.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "file_suggestion": _spec(
        "house.governance", "write_pending",
        reads=("data/suggestions/*.json",),
        writes=("data/suggestions/*.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "read_suggestions": _spec(
        "house.governance", "read_only",
        reads=("data/suggestions/*.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "review_suggestion": _spec(
        "house.governance", "write_pending",
        reads=("data/suggestions/*.json",),
        writes=("data/suggestions/*.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "annotate_drift_report": _spec(
        "house.governance", "write_autonomous",
        reads=("data/stats/drift_reports/*.json",),
        writes=("data/stats/drift_reports/*.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "self_reflect": _spec(
        "house.engines", "write_autonomous",
        reads=("data/db/turns.sqlite", "data/library/*.json", "data/diary/*"),
        writes=("data/library/*.json", "data/changes/*.json", "data/backups/*", "data/approvals/*.json", "data/stats/*"),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "schedule_knock": _spec(
        "house.schedule", "state_local",
        reads=("data/scheduled_knocks.json",),
        writes=("data/scheduled_knocks.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "list_scaffold_files": _spec(
        "house.scaffold", "read_only",
        reads=("repo:tracked_source_files",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "search_scaffold_files": _spec(
        "house.scaffold", "read_only",
        reads=("repo:tracked_source_files",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "read_scaffold_span": _spec(
        "house.scaffold", "read_only",
        reads=("repo:tracked_source_files",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "lookup_scaffold_symbol": _spec(
        "house.scaffold", "read_only",
        reads=("repo:tracked_source_files",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "list_env_var_names": _spec(
        "house.scaffold", "read_only",
        reads=("process:env_var_names_only",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "read_telemetry_summary": _spec(
        "house.scaffold", "read_only",
        reads=("data/stats/*.jsonl",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "verify_plan_citations": _spec(
        "house.scaffold", "read_only",
        reads=("repo:tracked_source_files",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    # --- Shared Store & Mailbox ---
    "read_shared": _spec(
        "house.store", "read_only",
        reads=("data/shared/*",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "store_read": _spec(
        "house.store", "read_only",
        reads=("data/shared_store/*",),
        resident_facing=True, flag="multi_entity_shared_store_enabled", room_kinds=("home_primary",),
    ),
    "store_write": _spec(
        "house.store", "write_autonomous",
        reads=("data/shared_store/*",),
        writes=("data/shared_store/*",),
        resident_facing=True, flag="multi_entity_shared_store_enabled|engine_policy.ENGINE_SHARED_SURFACE_OPT_IN.reach_out",
        room_kinds=("home_primary",),
    ),
    "mailbox_list": _spec(
        "house.mailbox", "read_only",
        reads=("data/mailbox/*",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "mailbox_open_letter": _spec(
        "house.mailbox", "state_local",
        reads=("data/mailbox/*",),
        writes=("data/mailbox/*",),
        external=True, fencing="external_data_fenced_told",
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "mailbox_queue_letter": _spec(
        "house.mailbox", "write_pending",
        reads=("data/mailbox/*",),
        writes=("data/mailbox/outbox/*",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "mailbox_withdraw_letter": _spec(
        "house.mailbox", "state_local",
        reads=("data/mailbox/outbox/*",),
        writes=("data/mailbox/outbox/*",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "mailbox_enable_outbound_mode": _spec(
        "house.mailbox", "state_local",
        reads=("data/mailbox/*",),
        writes=("data/mailbox/*",),
        resident_facing=False, flag="engine_policy.ALLOWED_TOOLS.mailbox",
    ),
    # --- Web, Reading, Browser, YouTube, Outward ---
    "web_search": _spec(
        "web.search", "outbound_network",
        reads=("config/web_search.json",),
        writes=("data/stats/*",),
        secrets=("env:TAVILY_API_KEY",),
        external=True, fencing="external_data_fenced_told",
        resident_facing=True, flag="web_search.enabled", room_kinds=("home_primary",),
    ),
    "fetch_webpage": _spec(
        "web.search", "outbound_network",
        reads=("config/web_search.json",),
        writes=("data/cache/web/*", "data/stats/*"),
        external=True, fencing="external_data_fenced_told",
        resident_facing=True, flag="web_search.enabled", room_kinds=("home_primary",),
    ),
    "read_reading_source": _spec(
        "web.reading", "read_only",
        reads=("data/cache/reading/*", "data/library/reading_log.json"),
        external=True, fencing="external_data_fenced_told",
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "record_reading": _spec(
        "web.reading", "write_autonomous",
        reads=("data/library/reading_log.json",),
        writes=("data/library/reading_log.json", "data/backups/*", "data/changes/*.json", "data/approvals/*.json"),
        resident_facing=True, flag="browser.enabled|engine_policy.ALLOWED_TOOLS.permanence", room_kinds=("home_primary",),
    ),
    "manage_reading_queue": _spec(
        "web.reading", "state_local",
        reads=("data/reading_queue.json",),
        writes=("data/reading_queue.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "manage_outward_topics": _spec(
        "web.reading", "state_local",
        reads=("data/outward_topics.json",),
        writes=("data/outward_topics.json",),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "discover_rss_feeds": _spec(
        "web.reading", "outbound_network",
        reads=("data/rss_subscriptions.json",),
        external=True, fencing="external_data_fenced_told",
        resident_facing=False, flag="engine_policy.ALLOWED_TOOLS.permanence",
    ),
    "manage_rss_subscriptions": _spec(
        "web.reading", "state_local",
        reads=("data/rss_subscriptions.json",),
        writes=("data/rss_subscriptions.json",),
        resident_facing=False, flag="engine_policy.ALLOWED_TOOLS.permanence",
    ),
    "outward_feed_reading": _spec(
        "web.outward", "outbound_network",
        reads=("data/rss_subscriptions.json",),
        external=True, fencing="external_data_fenced_told",
        resident_facing=False, flag="engine_policy.ALLOWED_TOOLS.permanence",
    ),
    "outward_music_study": _spec(
        "web.outward", "outbound_network",
        reads=("data/outward_topics.json",),
        external=True, fencing="external_data_fenced_told",
        resident_facing=False, flag="engine_policy.ALLOWED_TOOLS.permanence",
    ),
    "outward_serial_reading": _spec(
        "web.outward", "outbound_network",
        reads=("data/reading_queue.json",),
        external=True, fencing="external_data_fenced_told",
        resident_facing=False, flag="engine_policy.ALLOWED_TOOLS.permanence",
    ),
    "outward_tech_study": _spec(
        "web.outward", "outbound_network",
        reads=("data/outward_topics.json",),
        external=True, fencing="external_data_fenced_told",
        resident_facing=False, flag="engine_policy.ALLOWED_TOOLS.permanence",
    ),
    "outward_visual_archive": _spec(
        "web.outward", "outbound_network",
        reads=("data/outward_topics.json",),
        external=True, fencing="external_data_fenced_told",
        resident_facing=False, flag="engine_policy.ALLOWED_TOOLS.permanence",
    ),
    "outward_world_window": _spec(
        "web.outward", "outbound_network",
        reads=("data/outward_topics.json",),
        external=True, fencing="external_data_fenced_told",
        resident_facing=False, flag="engine_policy.ALLOWED_TOOLS.permanence",
    ),
    "permanence_enter_read_only": _spec(
        "house.engines", "state_local",
        reads=("config/outbound.json",),
        resident_facing=False, flag="engine_policy.ALLOWED_TOOLS.permanence",
    ),
    "search_youtube": _spec(
        "media.youtube", "outbound_network",
        reads=("config/web_search.json",),
        external=True, fencing="external_data_fenced_told",
        resident_facing=True, flag="!switches/watch_youtube.OFF", room_kinds=("home_primary",),
    ),
    "secondhand_youtube_summary": _spec(
        "media.youtube", "outbound_network",
        reads=("data/cache/youtube/*",),
        writes=("data/cache/youtube/*", "data/stats/*"),
        secrets=("env:GEMINI_API_KEY_FREE", "env:GEMINI_API_KEY_PAID"),
        external=True, fencing="external_data_fenced_told",
        resident_facing=True, flag="!switches/watch_youtube.OFF", room_kinds=("home_primary",),
    ),
    "watch_youtube": _spec(
        "media.youtube", "outbound_network",
        reads=("data/cache/youtube/*",),
        writes=("data/cache/youtube/*", "data/stats/*"),
        secrets=("env:GEMINI_API_KEY_FREE", "env:GEMINI_API_KEY_PAID"),
        external=True, fencing="external_data_fenced_told",
        resident_facing=True, flag="tier.supports_video|env:GEMINI_API_KEY_FREE|discord.channel_policies.<cid>.youtube_watch_enabled + !switches/watch_youtube.OFF",
        room_kinds=("home_primary",),
    ),
    "rewatch_youtube": _spec(
        "media.youtube", "outbound_network",
        reads=("data/library/watching_log.json", "data/cache/youtube/*"),
        writes=("data/stats/*",),
        secrets=("env:GEMINI_API_KEY_FREE", "env:GEMINI_API_KEY_PAID"),
        external=True, fencing="external_data_fenced_told",
        resident_facing=True, flag="tier.supports_video|env:GEMINI_API_KEY_FREE + !switches/watch_youtube.OFF",
        room_kinds=("home_primary",),
    ),
    "capture_youtube_frame": _spec(
        "media.youtube", "outbound_network",
        reads=("data/cache/youtube/*",),
        writes=("data/cache/youtube/*", "data/stats/*"),
        external=True, fencing="external_data_fenced_told",
        resident_facing=True, flag="tier.supports_vision + !switches/watch_youtube.OFF + !switches/video_frame.OFF",
        room_kinds=("home_primary",),
    ),
    "record_watching": _spec(
        "media.youtube", "write_autonomous",
        reads=("data/library/watching_log.json",),
        writes=("data/library/watching_log.json", "data/backups/*", "data/changes/*.json", "data/approvals/*.json"),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "read_watching_source": _spec(
        "media.youtube", "read_only",
        reads=("data/cache/youtube/*", "data/library/watching_log.json"),
        external=True, fencing="external_data_fenced_told",
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    # --- Browser tools ---
    **{
        bname: _spec(
            "web.browser",
            "state_local" if bname in ("browser_bookmark", "browser_close_tab", "browser_new_tab", "browser_switch_tab", "browser_session_control", "browser_scroll") else ("read_only" if bname in ("browser_history", "browser_list_tabs", "browser_find_in_page") else "outbound_network"),
            reads=("data/browser/*",),
            writes=("data/browser/*",) if bname in ("browser_bookmark", "browser_close_tab", "browser_new_tab", "browser_switch_tab", "browser_session_control", "browser_navigate", "browser_open_link", "browser_screenshot") else (),
            external=bname in ("browser_navigate", "browser_open_link", "browser_read_page", "browser_screenshot", "browser_search", "browser_find_in_page"),
            fencing="external_data_fenced_told" if bname in ("browser_navigate", "browser_open_link", "browser_read_page", "browser_screenshot", "browser_search", "browser_find_in_page") else "not_applicable",
            resident_facing=True, flag="browser.enabled",
            room_kinds=("home_primary",),
        )
        for bname in (
            "browser_bookmark",
            "browser_close_tab",
            "browser_find_in_page",
            "browser_history",
            "browser_list_tabs",
            "browser_navigate",
            "browser_new_tab",
            "browser_open_link",
            "browser_read_page",
            "browser_screenshot",
            "browser_scroll",
            "browser_search",
            "browser_session_control",
            "browser_switch_tab",
        )
    },
    # --- Turn Runtime / Home Silence & Reaction / Live Call ---
    "mark_read_no_reply": _spec(
        "turn.format", "state_local",
        writes=("data/db/turns.sqlite", "data/stats/*"),
        flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "react_to_message": _spec(
        "turn.format", "state_local",
        reads=("data/db/turns.sqlite",),
        writes=("data/db/turns.sqlite", "data/stats/*"),
        resident_facing=True, flag="default_mounted_primary", room_kinds=("home_primary",),
    ),
    "turn_open": _spec(
        "turn.format", "state_local",
        writes=("data/db/turns.sqlite",),
        resident_facing=True, flag="companion.tool_turn_format_enabled", room_kinds=("home_primary",),
    ),
    "turn_close": _spec(
        "turn.format", "state_local",
        writes=("data/db/turns.sqlite",),
        resident_facing=True, flag="companion.tool_turn_format_enabled", room_kinds=("home_primary",),
    ),
    "set_turn_emotion": _spec(
        "turn.format", "state_local",
        writes=("data/db/turns.sqlite",),
        resident_facing=True, flag="live_voice_call_enabled", room_kinds=("home_primary",),
    ),
    "call_open": _spec(
        "turn.live_call", "state_local",
        writes=("data/db/turns.sqlite",),
        resident_facing=True, flag="live_voice_call_enabled", room_kinds=("home_primary",),
    ),
    "call_close": _spec(
        "turn.live_call", "state_local",
        writes=("data/db/turns.sqlite",),
        resident_facing=True, flag="live_voice_call_enabled", room_kinds=("home_primary",),
    ),
    # --- Home Discord Readers / Auditors ---
    "read_discord_room": _spec(
        "discord.read", "read_only",
        reads=("data/discord/state.json", "data/discord/attachment_cache.json"),
        external=True, fencing="external_data_fenced_told",
        resident_facing=True, flag="discord.channel_policies_non_empty", room_kinds=("home_primary",),
    ),
    "list_discord_proposals": _spec(
        "discord.proposals", "read_only",
        reads=("data/discord/memory_proposals/*.json",),
        resident_facing=True, flag="discord.channel_policies_non_empty", room_kinds=("home_primary",),
    ),
    "audit_discord_proposal": _spec(
        "discord.proposals", "write_autonomous",
        reads=("data/discord/memory_proposals/*.json", "data/library/*.json"),
        writes=("data/discord/memory_proposals/*.json", "data/library/*.json", "data/backups/*", "data/changes/*.json", "data/approvals/*.json"),
        resident_facing=True, flag="discord.channel_policies_non_empty", room_kinds=("home_primary",),
    ),
    # --- Discord Doorway Closed Toolset (Per-Channel Policy Enforced) ---
    "discord_speak": _spec(
        "discord.outbound", "outbound_discord",
        reads=("data/discord/state.json",),
        writes=("data/discord/state.json", "data/discord/doorway.jsonl"),
        secrets=("env:DISCORD_BOT_TOKEN_ENTITY",),
        resident_facing=True, flag="discord.enabled + !channel_policies.<cid>.listen_only",
    ),
    "discord_react": _spec(
        "discord.outbound", "outbound_discord",
        reads=("data/discord/state.json",),
        writes=("data/discord/state.json", "data/discord/doorway.jsonl"),
        secrets=("env:DISCORD_BOT_TOKEN_ENTITY",),
        resident_facing=True, flag="discord.enabled + (!listen_only | reaction_visibility_enabled)",
    ),
    "discord_silence": _spec(
        "discord.outcome", "state_local",
        writes=("data/discord/state.json", "data/discord/doorway.jsonl"),
        resident_facing=True, flag="discord.enabled",
    ),
    "discord_sleep": _spec(
        "discord.outcome", "state_local",
        writes=("data/discord/state.json", "data/discord/doorway.jsonl"),
        resident_facing=True, flag="discord.enabled",
    ),
    "discord_expect_reply": _spec(
        "discord.outcome", "state_local",
        reads=("data/discord/state.json",),
        writes=("data/discord/state.json", "data/discord/doorway.jsonl"),
        resident_facing=True, flag="discord.enabled",
    ),
    "discord_edit_own": _spec(
        "discord.outbound", "outbound_discord",
        reads=("data/discord/state.json",),
        writes=("data/discord/doorway.jsonl",),
        secrets=("env:DISCORD_BOT_TOKEN_ENTITY",),
        resident_facing=True, flag="discord.enabled + discord.allow_edit_own + !listen_only",
    ),
    "discord_propose_porch_summary": _spec(
        "discord.proposals", "write_pending",
        reads=("data/discord/porch-summary-<cid>.md",),
        writes=("data/discord/porch_summary_proposals/<cid>/*.json", "data/discord/doorway.jsonl"),
        resident_facing=True, flag="discord.enabled + channel_policies.<cid>.summary_enabled + !listen_only",
    ),
    "discord_propose_memory": _spec(
        "discord.proposals", "write_pending",
        reads=("data/discord/state.json",),
        writes=("data/discord/memory_proposals/*.json", "data/discord/doorway.jsonl"),
        resident_facing=True, flag="discord.enabled + !listen_only",
    ),
    "discord_knock_seed": _spec(
        "discord.outcome", "state_local",
        reads=("data/discord/knock_seeds.json",),
        writes=("data/discord/knock_seeds.json", "data/discord/doorway.jsonl"),
        resident_facing=True, flag="discord.enabled + !listen_only",
    ),
    "discord_read_own_actions": _spec(
        "discord.read", "read_only",
        reads=("data/discord/state.json", "data/discord/doorway.jsonl"),
        resident_facing=True, flag="discord.enabled",
    ),
    "discord_list_proposals": _spec(
        "discord.proposals", "read_only",
        reads=("data/discord/memory_proposals/*.json",),
        resident_facing=True, flag="discord.enabled",
    ),
    "discord_view_attachment": _spec(
        "discord.media", "outbound_network",
        reads=("data/discord/state.json", "data/discord/attachment_cache.json"),
        writes=("data/discord/doorway.jsonl",),
        secrets=("env:DISCORD_BOT_TOKEN_ENTITY",),
        external=True, fencing="external_data_fenced_told",
        resident_facing=True, flag="discord.enabled + channel_policies.<cid>.attachment_vision_enabled",
    ),
    "discord_summarize_attachment": _spec(
        "discord.media", "outbound_network",
        reads=("data/discord/state.json", "data/discord/attachment_cache.json"),
        writes=("data/discord/attachment_cache.json", "data/discord/doorway.jsonl"),
        secrets=("env:DISCORD_BOT_TOKEN_ENTITY",),
        external=True, fencing="external_data_fenced_told",
        resident_facing=True, flag="discord.enabled + channel_policies.<cid>.attachment_vision_enabled",
    ),
    "discord_read_shelf": _spec(
        "discord.read", "read_only",
        reads=("data/shelf/*.md",),
        resident_facing=True, flag="discord.enabled + channel_policies.<cid>.read_access_enabled",
    ),
    "discord_read_memory": _spec(
        "discord.read", "read_only",
        reads=("data/library/*.json",),
        resident_facing=True, flag="discord.enabled + channel_policies.<cid>.read_access_enabled",
    ),
    "discord_associative_status": _spec(
        "discord.memory", "read_only",
        reads=("data/db/memory_vectors.sqlite", "config/companion.json", "config/pulse.json"),
        resident_facing=True, flag="discord.enabled + channel_policies.<cid>.associative_status_enabled",
    ),
    "discord_search_associative_memory": _spec(
        "discord.memory", "read_only",
        reads=("data/db/memory_vectors.sqlite", "data/db/turns.sqlite"),
        writes=("data/stats/associative_search_audit.jsonl",),
        secrets=("env:GEMINI_API_KEY",),
        resident_facing=True, flag="discord.enabled + channel_policies.<cid>.associative_search_enabled",
    ),
    "discord_lookup_people_memory": _spec(
        "discord.memory", "read_only",
        reads=("data/library/people/*.json", "data/people_proposals/*.json"),
        writes=("data/stats/people_memory_audit.jsonl",),
        resident_facing=True, flag="discord.enabled + channel_policies.<cid>.people_lookup_enabled",
    ),
    "discord_propose_people_memory": _spec(
        "discord.memory", "write_pending",
        reads=("data/library/people/*.json", "data/people_proposals/*.json"),
        writes=("data/people_proposals/*.json", "data/stats/people_memory_audit.jsonl"),
        resident_facing=True, flag="discord.enabled + channel_policies.<cid>.people_proposals_enabled + !listen_only",
    ),
    "discord_list_people_proposals": _spec(
        "discord.memory", "read_only",
        reads=("data/people_proposals/*.json",),
        resident_facing=True, flag="discord.enabled + (people_lookup_enabled | people_proposals_enabled)",
    ),
}


def _summarize_live_schema(schema: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(schema, dict):
        return {
            "required_params": [],
            "optional_params": [],
            "description_sha256_prefix": "",
            "description_first_line": "",
        }
    desc = str(schema.get("description") or "").strip()
    first_line = desc.splitlines()[0][:160] if desc else ""
    params = schema.get("parameters") if isinstance(schema.get("parameters"), dict) else {}
    props = params.get("properties") if isinstance(params.get("properties"), dict) else {}
    req = sorted(str(r) for r in (params.get("required") or []) if str(r))
    req_set = set(req)
    opt = sorted(str(k) for k in props.keys() if str(k) not in req_set)
    return {
        "required_params": req,
        "optional_params": opt,
        "description_sha256_prefix": hashlib.sha256(desc.encode("utf-8")).hexdigest()[:16] if desc else "",
        "description_first_line": first_line,
    }


def build_manifest_entry(
    tool_name: str,
    *,
    entry_point: str,
    live_schema: dict[str, Any] | None = None,
    enforcement: str = "none",
    allowed_rooms: Sequence[str] | None = None,
    allowed_room_kinds: Sequence[str] | None = None,
    enabling_config_flag: str | None = None,
    external_runtime_guard: str = "",
) -> dict[str, Any]:
    """Build one canonical tool capability manifest entry from live registration data."""
    tname = str(tool_name or "").strip()
    if tname not in TOOL_CAPABILITY_SPECS:
        raise KeyError(
            f"unregistered_tool_in_manifest: live tool {tname!r} at {entry_point!r} "
            "has no ToolCapabilitySpec in companion.guards.tool_manifest"
        )
    enf = str(enforcement or "none").strip().lower()
    if enf not in VALID_ENFORCEMENT_MODES:
        raise ValueError(f"invalid enforcement mode {enf!r}; expected 'none' or 'policy'")
    if enf == "policy":
        guard_key = str(external_runtime_guard or "").strip()
        if not guard_key or guard_key not in REGISTERED_POLICY_GUARDS:
            raise ValueError(
                "policy_enforcement_not_wired: tool_manifest has no registered production "
                "policy guard for this entry; use enforcement='none' until a production "
                "caller actually enforces it at call time"
            )

    spec = TOOL_CAPABILITY_SPECS[tname]
    rooms_list = sorted({str(r).strip() for r in (allowed_rooms or ()) if str(r).strip()})
    kinds_list = (
        sorted({str(k).strip() for k in allowed_room_kinds if str(k).strip()})
        if allowed_room_kinds is not None
        else sorted(spec.default_allowed_room_kinds)
    )

    if enf == "none":
        enforcement_note = "describes_not_entitles"
        runtime_status = "descriptive_test_only"
        runtime_enforced = False
        bind_limit_note = (
            "Descriptive/test-only metadata (describes, does not entitle or gate calls). "
            "No production caller currently invokes tool_manifest.is_tool_allowed_in_room or "
            "assert_manifest_matches_live_tools; actual mounting/gating happens separately at "
            "turn/daemon bind time or in the named external_runtime_guard and requires config/process reload."
        )
    else:
        enforcement_note = "enforced_at_call_time"
        runtime_status = "policy_enforced"
        runtime_enforced = True
        bind_limit_note = (
            "Per-room allowlist is enforced at call time via is_tool_allowed_in_room."
        )

    return {
        "schema_version": TOOL_MANIFEST_SCHEMA_VERSION,
        "tool_name": tname,
        "entry_point": str(entry_point or "unknown").strip(),
        "enforcement": enf,
        "enforcement_note": enforcement_note,
        "runtime_status": runtime_status,
        "runtime_enforced_by_manifest": runtime_enforced,
        "external_runtime_guard": str(external_runtime_guard or "").strip(),
        "bind_limit_note": bind_limit_note,
        "namespace": spec.namespace,
        "schema_summary": _summarize_live_schema(live_schema),
        "side_effects": {
            "effect_class": spec.effect_class,
            "reads_stores": list(spec.reads_stores),
            "writes_stores": list(spec.writes_stores),
        },
        "secret_handling": {
            "uses_secrets": bool(spec.secret_refs),
            "secret_refs": list(spec.secret_refs),
            "exposes_secret_values": False,
        },
        "per_room_allowlist": {
            "default_policy": "deny",
            "allowed_rooms": rooms_list,
            "allowed_room_kinds": kinds_list,
        },
        "external_content_fencing": {
            "ingests_external_data": spec.ingests_external_data,
            "fencing_mode": spec.fencing_mode,
            "external_text_can_grant_permission": False,
        },
        "resident_facing": spec.resident_facing,
        "enabling_config_flag": str(enabling_config_flag or spec.enabling_config_flag),
    }


def is_tool_allowed_in_room(
    entry: dict[str, Any],
    *,
    room_id: str = "",
    room_kind: str = "",
) -> tuple[bool, str]:
    """Evaluate per-room allowlist under strict default-deny semantics.

    Empty `allowed_rooms` AND empty `allowed_room_kinds` ALWAYS denies (`default_deny_no_rooms_listed`).
    """
    allow = entry.get("per_room_allowlist")
    if not isinstance(allow, dict):
        return False, "default_deny_missing_allowlist"
    rooms = [str(r).strip() for r in (allow.get("allowed_rooms") or []) if str(r).strip()]
    kinds = [str(k).strip() for k in (allow.get("allowed_room_kinds") or []) if str(k).strip()]
    if not rooms and not kinds:
        return False, "default_deny_no_rooms_listed"

    clean_room = str(room_id or "").strip()
    clean_kind = str(room_kind or "").strip()
    if clean_room and clean_room in rooms:
        return True, "allowed_by_room_id"
    if clean_kind and clean_kind in kinds:
        return True, "allowed_by_room_kind"
    return False, "default_deny_room_not_listed"


def generate_manifest_from_live_schemas(
    schemas: Sequence[dict[str, Any]],
    *,
    entry_point: str,
    enforcement: str = "none",
    allowed_rooms: Sequence[str] | None = None,
    allowed_room_kinds: Sequence[str] | None = None,
    external_runtime_guard: str = "",
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Generate a deterministic tool capability manifest directly from live mounted schemas."""
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=dt.timezone.utc)
    else:
        ts = ts.astimezone(dt.timezone.utc)

    enf = str(enforcement or "none").strip().lower()
    if enf == "policy":
        guard_key = str(external_runtime_guard or "").strip()
        if not guard_key or guard_key not in REGISTERED_POLICY_GUARDS:
            raise ValueError(
                "policy_enforcement_not_wired: tool_manifest has no registered production "
                "policy guard; use enforcement='none' until a production caller enforces it"
            )

    by_name: dict[str, dict[str, Any]] = {}
    for sc in schemas:
        if not isinstance(sc, dict):
            continue
        tname = str(sc.get("name") or "").strip()
        if not tname:
            continue
        by_name[tname] = sc

    tools_out = [
        build_manifest_entry(
            tname,
            entry_point=entry_point,
            live_schema=by_name[tname],
            enforcement=enforcement,
            allowed_rooms=allowed_rooms,
            allowed_room_kinds=allowed_room_kinds,
            external_runtime_guard=external_runtime_guard,
        )
        for tname in sorted(by_name.keys())
    ]
    return {
        "schema_version": TOOL_MANIFEST_SCHEMA_VERSION,
        "entry_point": entry_point,
        "enforcement": enforcement,
        "enforcement_note": (
            "describes_not_entitles" if enforcement == "none" else "enforced_at_call_time"
        ),
        "runtime_status": "descriptive_test_only" if enforcement == "none" else "policy_enforced",
        "runtime_enforced_by_manifest": enforcement != "none",
        "external_runtime_guard": str(external_runtime_guard or "").strip(),
        "default_room_policy": "deny",
        "generated_at_utc": ts.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "tool_count": len(tools_out),
        "tool_names": [t["tool_name"] for t in tools_out],
        "tools": tools_out,
    }


def generate_home_chat_manifest(
    *,
    is_primary: bool = True,
    companion_cfg: Any = None,
    models_cfg: Any = None,
    supports_vision: bool = True,
    supports_video: bool = False,
    include_turn_runtime_tools: bool = True,
    tmp_base: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Generate a live home waking-chat manifest directly from `turn_loop._make_default_tool_handlers`.

    Uses `enforcement='none'` (`describes_not_entitles`) because home waking-chat tool mounting
    is decided at turn bind time, not enforced by this manifest data structure.
    """
    import tempfile
    from companion.auth import SpeakerIdentity
    from companion.config import CompanionSettings, load_models_config
    from companion.engine.turn_loop import (
        MARK_READ_NO_REPLY_TOOL_SCHEMA,
        REACT_TO_MESSAGE_TOOL_SCHEMA,
        _make_default_tool_handlers,
        build_turn_close_schema,
        build_turn_open_schema,
    )

    speaker = SpeakerIdentity(
        username="host" if is_primary else "guest",
        display_name="Host" if is_primary else "Guest",
        is_primary=bool(is_primary),
    )
    eff_cfg = (
        companion_cfg
        if companion_cfg is not None
        else CompanionSettings(name="Companion", portrait_scale=1.0, shelf_token_cap=4000)
    )
    eff_mcfg = models_cfg if models_cfg is not None else load_models_config()
    ts_now = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)

    def _run_in(td: Path) -> list[dict[str, Any]]:
        schemas, _handlers = _make_default_tool_handlers(
            speaker=speaker,
            block_filter=lambda _b: True,
            library_dir=td / "library",
            drafts_dir=td / "drafts",
            turns_db_path=td / "turns.sqlite",
            locks_db_path=td / "locks.sqlite",
            archive_dir=td / "archive",
            backups_dir=td / "backups",
            changes_dir=td / "changes",
            shelf_proposals_dir=td / "shelf_proposals",
            shelf_dir=td / "shelf",
            diary_dir=td / "diary",
            objections_dir=td / "objections",
            suggestions_dir=td / "suggestions",
            logs_dir=td / "logs",
            changelog_path=td / "changelog.json",
            companion_cfg_path=td / "companion.json",
            web_search_cfg_path=td / "web_search.json",
            web_search_http_client=None,
            client=None,
            now_fn=lambda: ts_now,
            companion_cfg=eff_cfg,
            models_cfg=eff_mcfg,
            switches_dir=td / "switches",
            stats_dir=td / "stats",
            supports_vision=supports_vision,
            supports_video=supports_video,
        )
        out_schemas = list(schemas)
        if include_turn_runtime_tools and is_primary:
            existing_names = {str(t.get("name")) for t in out_schemas}
            for rt in (MARK_READ_NO_REPLY_TOOL_SCHEMA, REACT_TO_MESSAGE_TOOL_SCHEMA):
                if str(rt.get("name")) not in existing_names:
                    out_schemas.append(rt)
                    existing_names.add(str(rt.get("name")))
            if getattr(eff_cfg, "tool_turn_format_enabled", False):
                for tf in (build_turn_open_schema(["neutral"]), build_turn_close_schema(["neutral"])):
                    if str(tf.get("name")) not in existing_names:
                        out_schemas.append(tf)
                        existing_names.add(str(tf.get("name")))
        return out_schemas

    if tmp_base is not None:
        live_schemas = _run_in(Path(tmp_base))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            live_schemas = _run_in(Path(tmp))

    room_kinds = ["home_primary"] if is_primary else ["home_guest"]
    return generate_manifest_from_live_schemas(
        live_schemas,
        entry_point="home_chat_primary" if is_primary else "home_chat_guest",
        enforcement="none",
        allowed_rooms=[],
        allowed_room_kinds=room_kinds,
        external_runtime_guard="companion.engine.turn_loop._make_default_tool_handlers",
        now_utc=ts_now,
    )


def generate_discord_doorway_manifest(
    cfg: Any,
    *,
    channel_id: str,
    include_read_tools: bool = True,
    switches_dir: str | Path | None = None,
    companion_cfg: Any = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Generate a live Discord doorway manifest for one channel directly from `build_discord_tool_schemas`.

    Honesty note: this manifest itself is `enforcement='none'` (`describes_not_entitles`,
    `runtime_status='descriptive_test_only'`); actual call-time room enforcement lives
    separately in `companion.discord.filter.HouseFilter` and `build_discord_tool_schemas`.
    """
    from companion.discord.decision_loop import build_discord_tool_schemas

    cid = str(channel_id or "").strip()
    schemas = build_discord_tool_schemas(
        cfg,
        channel_id=cid,
        include_read_tools=include_read_tools,
        switches_dir=switches_dir,
        companion_cfg=companion_cfg,
    )
    # Default-deny: only explicitly whitelisted channel_id (never empty -> all!).
    allowed_rooms = [cid] if (cid and cfg.is_channel_allowed(cid)) else []
    return generate_manifest_from_live_schemas(
        schemas,
        entry_point=f"discord_doorway:{cid or 'none'}",
        enforcement="none",
        allowed_rooms=allowed_rooms,
        allowed_room_kinds=[],
        external_runtime_guard="companion.discord.filter.HouseFilter + build_discord_tool_schemas",
        now_utc=now_utc,
    )


def generate_engine_manifest(
    engine_name: str,
    *,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Generate a live non-interactive engine manifest directly from `engine_policy.ALLOWED_TOOLS`.

    Honesty note: this manifest itself is `enforcement='none'` (`describes_not_entitles`,
    `runtime_status='descriptive_test_only'`); actual runtime allowlist enforcement lives
    separately in `companion.guards.engine_policy.assert_engine_tool_allowlist`.
    """
    from companion.guards.engine_policy import ALLOWED_TOOLS

    if engine_name not in ALLOWED_TOOLS:
        raise KeyError(f"unknown engine_name: {engine_name!r}")
    names = sorted(ALLOWED_TOOLS[engine_name])
    pseudo_schemas = [{"name": n} for n in names]
    return generate_manifest_from_live_schemas(
        pseudo_schemas,
        entry_point=f"engine:{engine_name}",
        enforcement="none",
        allowed_rooms=[],
        allowed_room_kinds=[],
        external_runtime_guard="companion.guards.engine_policy.assert_engine_tool_allowlist",
        now_utc=now_utc,
    )


def assert_manifest_matches_live_tools(
    manifest: dict[str, Any],
    live_tool_names: Sequence[str],
    *,
    entry_point: str = "",
) -> None:
    """Strict drift assertion: manifest tool-name set MUST equal live mounted tool-name set."""
    live_set = {str(n).strip() for n in live_tool_names if str(n).strip()}
    tools = manifest.get("tools")
    if not isinstance(tools, list):
        raise AssertionError("manifest missing 'tools' list")
    manifest_set: set[str] = set()
    for entry in tools:
        if not isinstance(entry, dict):
            raise AssertionError("manifest entry must be a dict")
        missing_fields = REQUIRED_MANIFEST_ENTRY_FIELDS - set(entry.keys())
        if missing_fields:
            raise AssertionError(
                f"manifest entry {entry.get('tool_name')!r} missing required fields: {sorted(missing_fields)}"
            )
        if not isinstance(entry["resident_facing"], bool):
            raise AssertionError(f"manifest entry {entry.get('tool_name')!r} resident_facing must be bool")
        if entry["enforcement"] == "none" and entry["enforcement_note"] != "describes_not_entitles":
            raise AssertionError(
                f"manifest entry {entry.get('tool_name')!r} with enforcement='none' must say describes_not_entitles"
            )
        if (entry.get("per_room_allowlist") or {}).get("default_policy") != "deny":
            raise AssertionError(
                f"manifest entry {entry.get('tool_name')!r} must declare default_policy='deny'"
            )
        if (entry.get("secret_handling") or {}).get("exposes_secret_values") is not False:
            raise AssertionError(
                f"manifest entry {entry.get('tool_name')!r} must set exposes_secret_values=False"
            )
        manifest_set.add(str(entry["tool_name"]))

    missing_in_manifest = sorted(live_set - manifest_set)
    extra_in_manifest = sorted(manifest_set - live_set)
    if missing_in_manifest or extra_in_manifest:
        ep = entry_point or manifest.get("entry_point") or "unknown"
        raise AssertionError(
            f"Tool manifest drift at {ep!r}: "
            f"missing_in_manifest={missing_in_manifest}, extra_in_manifest={extra_in_manifest}"
        )
