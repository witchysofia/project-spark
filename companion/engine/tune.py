"""Offline `tune` mechanical shelf-hygiene engine (reads aged material, zero chat transcript).

Renamed from `dreamcycle` per `sug_5f1925f2ab6c`:
- Mechanical hygiene ONLY: `archive_claim` (with echoed receipt), `close_thread`,
  duplicate/dated factual cleanup (`correct_claim`), `cue_index.md` Pending Drafts,
  `beliefs.json` reaffirmation dates (`add_reaffirmation`), and `carryover.json` notes.
- Anti-smoothing: NEVER resolves a substantive contradiction or tension by deleting or
  overwriting one side. Spotlight-initiated direct Tier 2 mutations are REMOVED; spotlight
  pairings that survive plain statement route ONLY to `data/carryover.json`.
- Staleness exemptions: `questions`, `wants`, `regrets`, `changes`, and `beliefs` are
  NEVER tagged with `[STALE>=7d]` or `[AGED>=30d]`.
- Preflight guards: enforces `WorkloadBudget("tune")` + `tune.OFF`, exact-match tool
  allowlist `assert_engine_tool_allowlist("tune", ...)`, unified write-sink dry-run
  validation (`validate_write_sink_payload`), and `verify_ltm_pointer_consistency()`
  (graceful no-op when `memory_vectors.sqlite` is absent).
"""

from __future__ import annotations

import dataclasses
import datetime as dt
import hashlib
import json
import random
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from companion.config import (
    ModelsConfig,
    get_data_dir,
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
from companion.engine.reflection import _extract_json_object
from companion.engine.tool_ergonomics import classify_tool_error
from companion.guards.chip_policy import resolve_chat_tier
from companion.guards.db import (
    arm_once,
    finish,
    get_last_completed_turn_ts,
    get_meta,
    has_active_lock_prefix,
    open_locks_db,
    open_turns_db,
    set_meta,
)
from companion.guards.dedupe import action_key, claim_once
from companion.guards.engine_policy import (
    assert_engine_tool_allowlist,
    validate_write_sink_payload,
)
from companion.guards.workload_budgets import (
    check_workload_budget,
    record_workload_usage,
)
from companion.llm.client import CompletionResult, LLMClient, is_abnormal_finish_reason
from companion.logging_store import log_companion_event
from companion.memory.autonomy import (
    SOFIA_GATED_LIBRARY_BLOCKS,
    apply_autonomous_library_change,
    is_autonomous_library_block,
    normalize_autonomous_block_id,
)
from companion.memory.carryover import (
    CarryoverLengthError,
    MAX_CARRYOVER_TEXT_CHARS,
    add_carryover_thought,
    archive_rejected_carryover_thought,
    load_carryover_items,
)
from companion.memory.diary import (
    READ_DIARY_TOOL_SCHEMA,
    list_diary_manifest,
    make_read_diary_tool_handler,
)
from companion.memory.library import (
    is_valid_person_block_id,
    list_library_blocks,
    load_library_block,
    render_block_for_context,
)
from companion.memory.objections import list_design_objections
from companion.memory.people import MAX_ACTIVE_PERSON_CLAIMS
from companion.memory.pointer_audit import verify_ltm_pointer_consistency
from companion.memory.promotion import (
    get_block_active_cap,
    propose_memory_update,
    resolve_archive_dir,
    resolve_target_entry_schema,
)
from companion.memory.router import load_block, search_archive
from companion.memory.shelf import load_shelf, resolve_shelf_dir
from companion.memory.stats import record_decision_event
from companion.memory.suggestions import list_suggestions
from companion.memory.threads import close_thread

TUNE_LOCK_KEY = "tune:run"
_META_TUNE_LAST_SIG = "tune_last_sig"
_META_TUNE_LAST_TS = "tune_last_ts"
_LEGACY_META_DREAMCYCLE_LAST_SIG = "dreamcycle_last_sig"
_LEGACY_META_DREAMCYCLE_LAST_TS = "dreamcycle_last_ts"
MAX_TUNE_OPS = 4
MAX_TUNE_TOOL_ROUNDS = 2
SPOTLIGHT_TIER2_QUOTA_EVERY_N = 0

# Interior blocks and Register-2 chosen beliefs are NEVER flagged as stale or aged.
STALE_EXEMPT_BLOCKS: frozenset[str] = frozenset(
    {"questions", "wants", "regrets", "changes", "beliefs"}
)

# Mechanical hygiene operations permitted on Tier 2 blocks during `tune`.
TUNE_HYGIENE_OPERATIONS: frozenset[str] = frozenset(
    {
        "archive_claim",
        "close_thread",
        "correct_claim",
        "upsert_cue_entry",
        "remove_cues",
        "add_carryover",
        "add_reaffirmation",
        "upsert_claim",
    }
)


@dataclass(frozen=True)
class TuneResult:
    ran: bool
    reason: str  # "consolidated" | "silence" | "nothing_aged" | "busy" | "switched_off" | "budget_exceeded"
    decision: str  # "consolidate" | "silence" | "none"
    skip_reason: str
    operations_drafted: tuple[dict[str, Any], ...]
    llm_calls: int
    chip_id: str
    model: str
    endpoint: str
    prompt_tokens: int
    completion_tokens: int
    spotlight_sample: dict[str, Any] = field(default_factory=dict)
    pointer_audit_report: dict[str, Any] = field(default_factory=dict)


_TUNE_SYSTEM_SUFFIX = (
    "\n\n=== TUNE: OFFLINE MECHANICAL SHELF HYGIENE (NO TRANSCRIPT) ===\n"
    "You are running an offline `tune` pass over your existing Tier 2 library blocks, "
    "`people/*` cards, `cue_index.md`, Carryover Pad, diary date manifest, and responded "
    "objections/suggestions. Notice that NO recent chat transcript is present: your job here "
    "is strictly mechanical shelf hygiene and noticing what is out of tune across time:\n"
    "- Merging redundant near-duplicate claims or applying explicit dated factual updates "
    "(`correct_claim`). NEVER resolve a substantive contradiction or tension between two "
    "positions or claims by deleting or overwriting one side to force agreement; leave both "
    "intact.\n"
    "- Retiring decayed, stale, or resolved claims to `data/archive/` (`archive_claim`, or "
    "`close_thread` with `resolution`='resolved'|'dead'|'superseded' for `threads.json`) "
    "with a clear eviction reason—especially for stale threads (>= 7d) or blocks near cap.\n"
    "- Interior blocks (`questions`, `wants`, `regrets`, `changes`) and Register-2 `beliefs` "
    "are NOT subject to staleness decay. NEVER rewrite `beliefs.json` protected fields "
    "(`text`, `commits_to`, `abandonment_condition`)—only `add_reaffirmation` applies "
    "directly, and new beliefs go to Pending Drafts.\n"
    "- Cross-checking `people/*` and `positions` against the read-only the primary host reference blocks "
    "(`human.json`, `origin.json`, `cosmology.json`) WITHOUT ever mutating those reference blocks.\n"
    "- Adding missing `cue_index.md` links (`upsert_cue_entry` / `remove_cues`) for blocks "
    "or `people/<slug>` cards (goes to Pending Drafts for the primary host's approval).\n\n"
    "Autonomy & eviction rules stated out loud:\n"
    "- Mechanical hygiene writes to your own Tier 2 blocks apply directly with an automatic "
    "backup (`data/backups/`) and appear in the primary host's Recent Changes Soft-Review Feed. "
    "`cue_index.md` goes to Pending Drafts.\n"
    "- NEVER mutate read-only reference blocks (`human.json`, `project.json`, `origin.json`, "
    "`cosmology.json`)—they will be hard-refused.\n"
    "- Every Tier 2 block has an active-claim ceiling (`positions`: 30, `threads`: 15, "
    "`interests`: 25, `mistakes`: 25, custom blocks: 30, `people/*`: 30).\n"
    "- You decide what leaves the live shelf via `archive_claim` / `close_thread` (moved with "
    "an echoed-text receipt to `data/archive/<block>_archive.json`, recoverable via `search_archive`).\n\n"
    "You have up to 2 rounds of read-only tool calls (`read_diary` with "
    "`include_source_turns=true`, `search_archive`, `load_block`) if you want to verify "
    "context or inspect a diary entry listed in the manifest before tuning.\n\n"
    "Spotlight Pair & Serendipitous Sampling (silence-by-default; carryover-only):\n"
    "- When a `SPOTLIGHT PAIR` (two claims from different blocks) or older diary/archive "
    "samples appear below, treat them as noise by default. Most random pairs are unrelated "
    "and should resolve to `silence` (or be ignored while doing normal hygiene).\n"
    "- NEVER force a connection or try to 'find something worth writing.'\n"
    "- Higher writing bar for spotlight-initiated notes: only write if the pairing yields "
    "a specific, plain one-sentence claim (e.g. 'these contradict on X' or 'this is a special "
    "case of that'), supplied in `\"spotlight_tension\"`. If you cannot state the tension in "
    "one plain sentence, write nothing.\n"
    "- HARD RULE FOR `tune`: Spotlight-initiated direct Tier 2 mutations are DISABLED. Any "
    "operation prompted by a spotlight pair or serendipitous sample MUST set "
    "`\"origin\": \"spotlight\"`, provide `\"spotlight_tension\"`, and target ONLY "
    "`data/carryover.json` (`\"operation\": \"add_carryover\"`, `text` <= "
    f"{MAX_CARRYOVER_TEXT_CHARS} chars—over-length notes are rejected rather than clipped), "
    "NEVER mutating `threads`, `positions`, or any Tier 2 library block directly.\n\n"
    "Permission to reach no conclusion:\n"
    "- If your stored blocks are already coherent and nothing needs hygiene, archiving, or "
    "re-linking right now, choose `\"decision\": \"silence\"` with a 1-sentence `skip_reason`.\n"
    "- HARD RULE: Never output `\"decision\": \"consolidate\"` with an empty `\"operations\": []` "
    "list—that is treated as a hard error. Only choose `consolidate` when proposing at "
    "least 1 concrete operation.\n\n"
    "Respond ONLY with a single valid JSON object (no `<shadow>` tags, no markdown prose outside JSON):\n"
    '1) When consolidating (1 to 4 operations):\n'
    '{"decision": "consolidate", "operations": ['
    '{"target": "data/library/<block>.json|data/shelf/cue_index.md|data/carryover.json", '
    '"operation": "correct_claim|archive_claim|close_thread|add_reaffirmation|upsert_cue_entry|remove_cues|add_carryover", '
    '"origin": "hygiene|spotlight", "spotlight_tension": "(required if origin=spotlight)", '
    '"payload": {...}, "rationale": "..."}]}\n'
    '2) When nothing needs tuning:\n'
    '{"decision": "silence", "skip_reason": "brief 1-sentence reason why the shelf needs no tuning right now"}'
)


def _render_block_with_ages(blk: Any, *, today: dt.date) -> tuple[str, list[str]]:
    """Render a Tier 2 block with `(age: Nd)` tags, exempting interior & belief blocks from staleness."""
    base_lines = [
        f"LIBRARY BLOCK: {blk.id}",
        f"Summary: {blk.summary}",
    ]
    is_belief_block = getattr(blk, "entry_schema", "claim") == "belief"
    is_stale_exempt = blk.id in STALE_EXEMPT_BLOCKS or is_belief_block
    if is_belief_block:
        base_lines.append(
            "Governance: BELIEF BLOCK (automated rewrites of text, commits_to, or "
            "abandonment_condition are HARD-BLOCKED; only add_reaffirmation or drafting new "
            "beliefs for human approval is permitted)"
        )
    elif blk.id in STALE_EXEMPT_BLOCKS:
        base_lines.append(
            "Governance: INTERIOR BLOCK (exempt from staleness decay; never archive solely due to age)"
        )
    if getattr(blk, "rules", ()):
        base_lines.append("Rules:")
        for rule in blk.rules:
            base_lines.append(f"- {rule}")
    if blk.cross_links:
        base_lines.append(f"Cross-links: {', '.join(blk.cross_links)}")

    staleness_markers: list[str] = []
    for c in blk.claims:
        age_tag = ""
        ref_date = c.chosen_on if is_belief_block else c.date
        if ref_date:
            try:
                cdate = dt.date.fromisoformat(ref_date)
                age_days = max(0, (today - cdate).days)
                age_tag = f" | age:{age_days}d"
                if not is_stale_exempt:
                    if blk.id == "threads" and c.status == "active" and age_days >= 7:
                        bucket = age_days // 7
                        age_tag += " [STALE>=7d]"
                        staleness_markers.append(f"thread:{c.id}:w{bucket}")
                    elif blk.id == "positions" and c.status == "active" and age_days >= 30:
                        bucket = age_days // 7
                        age_tag += " [AGED>=30d]"
                        staleness_markers.append(f"pos:{c.id}:w{bucket}")
            except ValueError:
                pass
        if is_belief_block:
            meta = f"{c.id} | chosen:{c.chosen_on or ''} | {c.status}"
            if getattr(c, "reaffirmed_on", ()):
                meta += " | reaffirmed:" + ",".join(c.reaffirmed_on)
            if c.topic:
                meta += f" | topic:{c.topic}"
            if getattr(c, "source_refs", ()):
                meta += " | refs:" + ",".join(c.source_refs)
            meta += age_tag
            base_lines.append(f"- [{meta}] {c.text}")
            if getattr(c, "commits_to", None):
                base_lines.append(f"  Commits to: {c.commits_to}")
            if getattr(c, "abandonment_condition", None):
                base_lines.append(f"  Abandonment condition: {c.abandonment_condition}")
            continue

        meta = f"{c.id} | {c.evidence} | {c.status}"
        if c.date:
            meta += f" | {c.date}"
        if c.topic:
            meta += f" | topic:{c.topic}"
        if getattr(c, "source_refs", ()):
            meta += " | refs:" + ",".join(c.source_refs)
        meta += age_tag
        if c.correction is not None:
            base_lines.append(f"- [{meta}] Original: {c.text}")
            base_lines.append(f"  CORRECTION: {c.correction.text}")
        else:
            base_lines.append(f"- [{meta}] {c.text}")

    if not blk.claims:
        base_lines.append("Beliefs: (none)" if is_belief_block else "Claims: (none)")
    return "\n".join(base_lines), staleness_markers


def compute_tune_shelf_fingerprint(
    *,
    library_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    diary_dir: str | Path | None = None,
    carryover_path: str | Path | None = None,
    objections_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> tuple[str, int, str]:
    """Return `(sha256_hex, total_material_units, rendered_blocks_snapshot)` with ZERO chat transcript."""
    today = (now_utc or dt.datetime.now(dt.timezone.utc)).date()
    all_blocks = list_library_blocks(library_dir=library_dir, include_people=True)
    mutable_blocks = [b for b in all_blocks if b.id not in SOFIA_GATED_LIBRARY_BLOCKS]

    hasher = hashlib.sha256()
    total_material = 0
    rendered_parts: list[str] = []
    all_staleness: list[str] = []

    for blk in mutable_blocks:
        total_material += len(blk.claims)
        active_n = sum(1 for c in blk.claims if c.status == "active")
        cap = (
            MAX_ACTIVE_PERSON_CLAIMS
            if is_valid_person_block_id(blk.id)
            else get_block_active_cap(blk.id)
        )
        rendered, stale_tags = _render_block_with_ages(blk, today=today)
        all_staleness.extend(stale_tags)
        header = f"[{blk.id} | active: {active_n}/{cap} | total: {len(blk.claims)}]"
        section = f"{header}\n{rendered}"
        rendered_parts.append(section)
        hasher.update(section.encode("utf-8"))

    if all_staleness:
        hasher.update(("|".join(sorted(all_staleness))).encode("utf-8"))

    cue_path = resolve_shelf_dir(shelf_dir) / "cue_index.md"
    cue_text = cue_path.read_text(encoding="utf-8") if cue_path.is_file() else ""
    hasher.update(cue_text.encode("utf-8"))

    # Privacy-safe diary manifest (dates, counts, entry_ids ONLY — NEVER decodes body_b64).
    diary_manifest = list_diary_manifest(diary_dir=diary_dir)
    diary_lines: list[str] = []
    for dm in diary_manifest[:14]:
        e_count = int(dm.get("entry_count") or 0)
        total_material += e_count
        ids_preview = ", ".join(dm.get("entry_ids") or [])
        line = f"- {dm['date']}: {e_count} entry(s) [{ids_preview}]"
        diary_lines.append(line)
        hasher.update(line.encode("utf-8"))

    pad_items = load_carryover_items(carryover_path)
    pad_lines: list[str] = []
    for it in pad_items:
        total_material += 1
        line = f"- [{it['id']} | {it['updated_at_utc']}] {it['text']}"
        pad_lines.append(line)
        hasher.update(line.encode("utf-8"))

    feedback_lines: list[str] = []
    for obj in list_design_objections(objections_dir=objections_dir):
        if obj.get("status") != "open":
            line = (
                f"- objection {obj.get('objection_id')} [{obj.get('status')}]: "
                f"target={obj.get('target', '')} | host={obj.get('sofia_response', '')[:160]}"
            )
            feedback_lines.append(line)
            hasher.update(line.encode("utf-8"))
    for sug in list_suggestions(suggestions_dir=suggestions_dir):
        if sug.get("status") != "open":
            line = (
                f"- suggestion {sug.get('suggestion_id')} [{sug.get('status')}]: "
                f"title={sug.get('title', '')} | host={sug.get('sofia_response', '')[:160]}"
            )
            feedback_lines.append(line)
            hasher.update(line.encode("utf-8"))

    ref_parts: list[str] = []
    for ref_id in ("human", "origin", "cosmology"):
        rblk = load_library_block(ref_id, library_dir=library_dir)
        if rblk is not None:
            ref_rendered = render_block_for_context(rblk)
            ref_parts.append(ref_rendered)
            hasher.update(ref_rendered.encode("utf-8"))

    sections: list[str] = [
        "=== AGED TIER 2 LIBRARY & PEOPLE SHELF (MEASURED, NO TRANSCRIPT) ===\n"
        + ("\n\n".join(rendered_parts) if rendered_parts else "(no mutable blocks)"),
        "=== CURRENT CUE INDEX (data/shelf/cue_index.md) ===\n"
        + (cue_text.strip() or "(empty)"),
    ]
    if diary_lines:
        sections.append(
            "=== PRIVATE DIARY MANIFEST (DATES & ENTRY IDS ONLY; USE `read_diary` IF NEEDED) ===\n"
            + "\n".join(diary_lines)
        )
    if pad_lines:
        sections.append("=== LIVE CARRYOVER PAD (TIER 1) ===\n" + "\n".join(pad_lines))
    if feedback_lines:
        sections.append(
            "=== RESPONDED OBJECTIONS & SUGGESTIONS ===\n" + "\n".join(feedback_lines[:12])
        )
    if ref_parts:
        sections.append(
            "=== READ-ONLY REFERENCE BLOCKS (DO NOT MUTATE) ===\n" + "\n\n".join(ref_parts)
        )

    snapshot = "\n\n".join(sections)
    return hasher.hexdigest(), total_material, snapshot


def _sample_tune_associations(
    *,
    library_dir: str | Path | None,
    diary_dir: str | Path | None,
    archive_dir: str | Path | None,
    rng: random.Random | None = None,
) -> tuple[str, dict[str, Any]]:
    """Sample bounded serendipitous pairs AFTER preflight passes (carryover-only spotlight rule)."""
    gen = rng if rng is not None else random.Random()

    manifest = list_diary_manifest(diary_dir=diary_dir)
    older_diary_pool: list[dict[str, str]] = []
    for row in manifest[14:]:
        d_str = str(row.get("date") or "")
        for eid in row.get("entry_ids") or []:
            older_diary_pool.append({"date": d_str, "entry_id": str(eid)})
    sampled_diary: list[dict[str, str]] = (
        gen.sample(older_diary_pool, min(2, len(older_diary_pool)))
        if older_diary_pool
        else []
    )

    arch_dir = resolve_archive_dir(archive_dir)
    archive_pool: list[dict[str, str]] = []
    if arch_dir.is_dir():
        for apath in sorted(arch_dir.glob("*_archive.json")):
            try:
                raw = json.loads(apath.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            entries = raw.get("entries") if isinstance(raw, dict) else None
            if not isinstance(entries, list):
                continue
            default_block = apath.stem.removesuffix("_archive")
            for ent in entries:
                if not isinstance(ent, dict):
                    continue
                etext = str(ent.get("evicted_text") or "").strip()
                if not etext:
                    continue
                archive_pool.append(
                    {
                        "archive_file": apath.name,
                        "source_block": str(ent.get("source_block") or default_block),
                        "evicted_id": str(ent.get("evicted_id") or ""),
                        "evicted_text": etext[:200],
                        "reason": str(ent.get("reason") or ent.get("evict_reason") or "")[:120],
                    }
                )
    sampled_archive: list[dict[str, str]] = (
        gen.sample(archive_pool, min(2, len(archive_pool)))
        if archive_pool
        else []
    )

    all_blocks = list_library_blocks(library_dir=library_dir, include_people=True)
    eligible_blocks = [
        b for b in all_blocks if b.id not in SOFIA_GATED_LIBRARY_BLOCKS and len(b.claims) > 0
    ]
    spotlight_pair: list[dict[str, str]] = []
    if len(eligible_blocks) >= 2:
        blk_a, blk_b = gen.sample(eligible_blocks, 2)
        for blk in (blk_a, blk_b):
            active_claims = [c for c in blk.claims if c.status == "active"]
            chosen_claim = gen.choice(active_claims if active_claims else list(blk.claims))
            eff_text = (
                chosen_claim.correction.text
                if chosen_claim.correction is not None
                else chosen_claim.text
            )
            spotlight_pair.append(
                {
                    "block_id": blk.id,
                    "claim_id": chosen_claim.id,
                    "text": eff_text[:220],
                }
            )

    audit_sample: dict[str, Any] = {
        "spotlight_pair": spotlight_pair,
        "sampled_diary_ids": sampled_diary,
        "sampled_archive_claims": sampled_archive,
    }

    if not spotlight_pair and not sampled_diary and not sampled_archive:
        return "", audit_sample

    lines = [
        "=== BOUNDED RANDOMNESS: SERENDIPITOUS SAMPLE & SPOTLIGHT PAIR ===",
        "Most random pairings are noise—default to `silence` unless a genuine, plain "
        "one-sentence tension or connection survives scrutiny.",
        "Spotlight write policy in `tune`: direct Tier 2 mutations are DISABLED; any spotlight "
        "tension that survives scrutiny may ONLY land on `data/carryover.json` without smoothing either side.",
    ]
    if spotlight_pair:
        lines.append("Spotlight Pair (two different blocks):")
        for sp in spotlight_pair:
            lines.append(f"- [{sp['block_id']} / {sp['claim_id']}] {sp['text']}")
    if sampled_diary:
        lines.append("Older Diary IDs (outside 14-day window; use `read_diary` only if curious):")
        for sd in sampled_diary:
            lines.append(f"- {sd['date']} [{sd['entry_id']}]")
    if sampled_archive:
        lines.append("Random Archived Claims (from `data/archive/`):")
        for sa in sampled_archive:
            lines.append(
                f"- [{sa['source_block']} / {sa['evicted_id']}] {sa['evicted_text']}"
            )
    return "\n".join(lines), audit_sample


def _run_pointer_audit_preflight(
    *,
    vectors_db_path: str | Path | None,
    base_data_dir: Path | None,
    library_dir: str | Path | None,
    logs_dir: str | Path | None,
    now_utc: dt.datetime,
    primary_username: str = "host",
    embedding_client: Any = None,
) -> dict[str, Any]:
    """Run `2.1B` `verify_ltm_pointer_consistency()` preflight (graceful no-op if DB absent).

    When coverage gaps (`missing_claims_count > 0`) or drifted pointers are detected,
    performs a best-effort `sync_library_pointers_to_ltm()` self-heal pass and logs any
    sync failure loudly (`category="memory"`).
    """
    if vectors_db_path is not None:
        vpath = Path(vectors_db_path)
    elif base_data_dir is not None:
        vpath = base_data_dir / "db" / "memory_vectors.sqlite"
    else:
        vpath = get_data_dir() / "db" / "memory_vectors.sqlite"

    if not vpath.is_file():
        return {
            "vectors_db_present": False,
            "checked_count": 0,
            "healthy_count": 0,
            "disk_active_claims": 0,
            "missing_claims_count": 0,
            "unindexed_blocks": [],
            "orphans_archived": [],
            "drifted_flagged": [],
            "notes": ["memory_vectors.sqlite absent; pointer audit skipped cleanly"],
        }

    try:
        from companion.memory.vector_store import open_vectors_db
    except ImportError:
        return {
            "vectors_db_present": True,
            "checked_count": 0,
            "healthy_count": 0,
            "disk_active_claims": 0,
            "missing_claims_count": 0,
            "unindexed_blocks": [],
            "orphans_archived": [],
            "drifted_flagged": [],
            "notes": ["vector_store module not installed yet; pointer audit deferred"],
        }

    vcon = open_vectors_db(vpath)
    try:
        rep = verify_ltm_pointer_consistency(
            vcon,
            library_dir=library_dir,
            now_utc=now_utc,
        )
        rep_dict = dataclasses.asdict(rep) if dataclasses.is_dataclass(rep) else dict(rep)
        orphans = list(rep_dict.get("orphans_archived") or [])
        drifted = list(rep_dict.get("drifted_flagged") or [])
        missing_count = int(rep_dict.get("missing_claims_count") or 0)
        unindexed_blocks = list(rep_dict.get("unindexed_blocks") or [])

        if missing_count > 0 or drifted:
            try:
                from companion.memory.associative import sync_library_pointers_to_ltm
                from companion.memory.embeddings import EmbeddingClient

                client = (
                    embedding_client
                    if embedding_client is not None
                    else EmbeddingClient(allow_fallback=False)
                )
                sync_res = sync_library_pointers_to_ltm(
                    vcon,
                    library_dir=library_dir,
                    embedding_client=client,
                    primary_username=primary_username,
                    logs_dir=logs_dir,
                    now_utc=now_utc,
                )
                rep_dict["self_heal_sync"] = {
                    "synced": int(sync_res.get("synced") or 0),
                    "skipped_unchanged": int(sync_res.get("skipped_unchanged") or 0),
                    "archived_stale": int(sync_res.get("archived_stale") or 0),
                }
            except Exception as sync_exc:
                log_companion_event(
                    category="memory",
                    level="warning",
                    message=(
                        f"Tune preflight pointer self-heal sync failed "
                        f"(missing_claims={missing_count}, drifted={len(drifted)}): "
                        f"{type(sync_exc).__name__}: {sync_exc}"
                    ),
                    detail={
                        "missing_claims_count": missing_count,
                        "unindexed_blocks": unindexed_blocks,
                        "drifted_flagged": drifted,
                        "error": f"{type(sync_exc).__name__}: {sync_exc}",
                    },
                    logs_dir=logs_dir,
                    now_utc=now_utc,
                )
    finally:
        vcon.close()

    if orphans or drifted or missing_count > 0:
        log_companion_event(
            category="tune",
            level="warning",
            message=(
                f"Tune preflight pointer audit repaired/flagged LTM pointers "
                f"(orphans_archived={len(orphans)}, drifted_flagged={len(drifted)}, "
                f"missing_claims={missing_count})"
            ),
            detail=rep_dict,
            logs_dir=logs_dir,
            now_utc=now_utc,
        )
    return rep_dict


def _run_tune_completion(
    *,
    llm: LLMClient,
    tier: Any,
    system_prompt: str,
    user_content: str,
    turns_db_path: str | Path | None,
    library_dir: str | Path | None,
    archive_dir: str | Path | None,
    diary_dir: str | Path | None,
    now_fn: Callable[[], dt.datetime] | None = None,
    stats_dir: str | Path | None = None,
) -> tuple[CompletionResult, int]:
    schemas: list[dict[str, Any]] = [
        READ_DIARY_TOOL_SCHEMA,
        {
            "name": "search_archive",
            "description": "Read-only Tier 3 archive search across past turns and archive files.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
        {
            "name": "load_block",
            "description": "Read-only Tier 2 memory tool.",
            "parameters": {
                "type": "object",
                "properties": {"block_id": {"type": "string"}},
                "required": ["block_id"],
            },
        },
    ]
    handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
        "read_diary": make_read_diary_tool_handler(
            diary_dir=diary_dir,
            turns_db_path=turns_db_path,
            now_fn=now_fn,
        ),
        "search_archive": lambda args: search_archive(
            str(args.get("query", "")),
            turns_db_path=turns_db_path,
            archive_dir=archive_dir,
            now_utc=now_fn() if now_fn is not None else None,
        ),
        "load_block": lambda args: load_block(
            str(args.get("block_id", "")),
            library_dir=library_dir,
        ),
    }
    assert_engine_tool_allowlist("tune", [s["name"] for s in schemas])
    assert_engine_tool_allowlist("tune", list(handlers.keys()))

    messages: list[dict[str, Any]] = [{"role": "user", "content": user_content}]
    seen_tools: dict[tuple[str, str], bool] = {}
    total_pt = 0
    total_ct = 0
    llm_calls = 0
    tool_rounds_executed = 0
    last_res: CompletionResult | None = None

    for round_idx in range(MAX_TUNE_TOOL_ROUNDS + 1):
        allow_tools = round_idx < MAX_TUNE_TOOL_ROUNDS
        round_sys_prompt = system_prompt
        if not allow_tools and tool_rounds_executed > 0:
            round_sys_prompt = (
                system_prompt
                + "\n\n[TOOL BUDGET EXHAUSTED: All read-only lookup rounds are finished and "
                "tool calling is now disabled. Do NOT attempt any further tool calls. "
                "Emit ONLY your required final strict JSON response now.]"
            )
        res = llm.complete(
            tier,
            system_prompt=round_sys_prompt,
            messages=messages,
            tools=schemas if allow_tools else None,
        )
        from companion.memory.cache_telemetry import record_completion_cache_telemetry

        record_completion_cache_telemetry(
            res,
            operation="tune",
            tier=tier,
            round_index=round_idx,
            stats_dir=stats_dir,
            now_utc=now_fn() if now_fn is not None else None,
        )
        llm_calls += 1
        total_pt += res.prompt_tokens
        total_ct += res.completion_tokens
        last_res = res

        if not res.tool_calls or not allow_tools:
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
        messages.append(assistant_msg)
        for tc in res.tool_calls:
            canonical = json.dumps(tc.arguments, sort_keys=True, separators=(",", ":"))
            key = action_key(tc.name, "", canonical)
            if not claim_once(seen_tools, key, scope="tune"):
                tool_out: dict[str, Any] = {
                    "status": "not_replayed",
                    "tool": tc.name,
                    "detail": f"identical tool call {tc.name!r} was already executed",
                }
            else:
                handler = handlers.get(tc.name)
                tool_out = (
                    handler(tc.arguments)
                    if handler is not None
                    else {"status": "error", "error": f"unknown tool {tc.name!r}"}
                )
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "name": tc.name,
                    "content": json.dumps(tool_out, ensure_ascii=False),
                }
            )

    assert last_res is not None
    return (
        CompletionResult(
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
        ),
        llm_calls,
    )


def run_tune(
    *,
    trigger: str = "pulse",  # "user_prompt" | "self_tool" | "pulse"
    chip_override: str | None = None,
    allow_premium_background: bool = False,
    explicit_user_tier: str | None = None,
    force: bool = False,
    client: LLMClient | None = None,
    models_cfg: ModelsConfig | None = None,
    turns_db_path: str | Path | None = None,
    locks_db_path: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    drafts_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    diary_dir: str | Path | None = None,
    carryover_path: str | Path | None = None,
    objections_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
    rng: random.Random | None = None,
    spotlight_quota_every_n: int = SPOTLIGHT_TIER2_QUOTA_EVERY_N,
) -> TuneResult:
    """Execute an offline `tune` mechanical shelf-hygiene pass (zero chat transcript)."""
    _ = spotlight_quota_every_n  # retained for legacy caller compatibility; spotlight Tier 2 writes disabled
    cfg = models_cfg if models_cfg is not None else load_models_config()
    if explicit_user_tier is not None:
        tier = cfg.get_tier(resolve_chat_tier(explicit_user_tier, allowed_tiers=cfg.tiers))
    else:
        tier = cfg.get_background_tier(
            "self_reflection",
            chip_override=chip_override,
            allow_premium=allow_premium_background,
        )

    clock_fn = now_fn if now_fn is not None else (lambda: dt.datetime.now(dt.timezone.utc))
    now_utc = clock_fn()
    now_epoch = now_utc.timestamp()

    base_data_dir = infer_data_dir_from_turns_db(turns_db_path)
    effective_stats_dir = (
        Path(stats_dir)
        if stats_dir is not None
        else (base_data_dir / "stats" if base_data_dir is not None else None)
    )
    effective_logs_dir = (
        Path(logs_dir)
        if logs_dir is not None
        else (base_data_dir / "logs" if base_data_dir is not None else None)
    )
    effective_switches_dir = (
        Path(switches_dir)
        if switches_dir is not None
        else (base_data_dir / "switches" if base_data_dir is not None else None)
    )
    effective_diary_dir = (
        Path(diary_dir)
        if diary_dir is not None
        else (base_data_dir / "diary" if base_data_dir is not None else None)
    )
    effective_carryover = (
        Path(carryover_path)
        if carryover_path is not None
        else (base_data_dir / "carryover.json" if base_data_dir is not None else None)
    )
    effective_objections_dir = (
        Path(objections_dir)
        if objections_dir is not None
        else (base_data_dir / "objections" if base_data_dir is not None else None)
    )
    effective_suggestions_dir = (
        Path(suggestions_dir)
        if suggestions_dir is not None
        else (base_data_dir / "suggestions" if base_data_dir is not None else None)
    )
    effective_backups_dir = (
        Path(backups_dir)
        if backups_dir is not None
        else (base_data_dir / "backups" if base_data_dir is not None else None)
    )
    effective_changes_dir = (
        Path(changes_dir)
        if changes_dir is not None
        else (base_data_dir / "changes" if base_data_dir is not None else None)
    )
    effective_archive_dir = (
        Path(archive_dir)
        if archive_dir is not None
        else (base_data_dir / "archive" if base_data_dir is not None else None)
    )

    # Hard `.OFF` switch & WorkloadBudget("tune") pre-flight gate before opening locks or calling LLM.
    budget_check = check_workload_budget(
        "tune",
        stats_dir=effective_stats_dir,
        switches_dir=effective_switches_dir,
        now_utc=now_utc,
    )
    if not budget_check.allowed:
        halt_reason = "switched_off" if budget_check.switched_off else "budget_exceeded"
        halt_detail = str(budget_check.reason or halt_reason)
        return TuneResult(
            ran=False,
            reason=halt_reason,
            decision="none",
            skip_reason=halt_detail,
            operations_drafted=(),
            llm_calls=0,
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=0,
            completion_tokens=0,
        )

    locks_con = open_locks_db(locks_db_path)
    lock_acquired = False
    turns_con = open_turns_db(turns_db_path)
    try:
        if trigger == "pulse" and (
            has_active_lock_prefix(locks_con, "session:", now=now_epoch)
            or has_active_lock_prefix(locks_con, "diary:", now=now_epoch)
            or has_active_lock_prefix(locks_con, "reflection:", now=now_epoch)
        ):
            return TuneResult(
                ran=False,
                reason="busy",
                decision="none",
                skip_reason="",
                operations_drafted=(),
                llm_calls=0,
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=0,
                completion_tokens=0,
            )

        if not arm_once(locks_con, TUNE_LOCK_KEY, now=now_epoch, stale_after_s=300.0):
            return TuneResult(
                ran=False,
                reason="busy",
                decision="none",
                skip_reason="",
                operations_drafted=(),
                llm_calls=0,
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=0,
                completion_tokens=0,
            )
        lock_acquired = True

        # Preflight 2.1B: LTM pointer consistency audit (graceful no-op if memory_vectors.sqlite absent).
        try:
            _tune_primary_user = load_companion_config(companion_cfg_path).primary_username
        except Exception:
            _tune_primary_user = "host"
        pointer_report = _run_pointer_audit_preflight(
            vectors_db_path=vectors_db_path,
            base_data_dir=base_data_dir,
            library_dir=library_dir,
            logs_dir=effective_logs_dir,
            now_utc=now_utc,
            primary_username=_tune_primary_user,
        )

        # Zero-call preflight: exit before generation if shelf/diary/carryover has not changed/aged.
        current_sig, total_material, shelf_snapshot = compute_tune_shelf_fingerprint(
            library_dir=library_dir,
            shelf_dir=shelf_dir,
            diary_dir=effective_diary_dir,
            carryover_path=effective_carryover,
            objections_dir=effective_objections_dir,
            suggestions_dir=effective_suggestions_dir,
            now_utc=now_utc,
        )
        prior_sig = get_meta(turns_con, _META_TUNE_LAST_SIG) or get_meta(
            turns_con, _LEGACY_META_DREAMCYCLE_LAST_SIG
        )
        if not force and (total_material < 1 or prior_sig == current_sig):
            empty_why = (
                "preflight: no mutable claims, diary entries, or carryover items on shelf"
                if total_material < 1
                else "preflight: library shelf unchanged since last tune pass"
            )
            record_decision_event(
                kind="tune",
                trigger=trigger,
                chip_id=tier.chip_id,
                model=tier.model,
                offered_actions=[],
                chosen_actions=[],
                reason="skipped_empty",
                skip_reason=empty_why,
                llm_calls=0,
                turns_considered=0,
                stats_dir=effective_stats_dir,
                now_utc=now_utc,
            )
            return TuneResult(
                ran=False,
                reason="nothing_aged",
                decision="none",
                skip_reason=empty_why,
                operations_drafted=(),
                llm_calls=0,
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=0,
                completion_tokens=0,
                pointer_audit_report=pointer_report,
            )

        companion_cfg = load_companion_config(companion_cfg_path)
        shelf = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=companion_cfg_path)
        last_overall_ts = get_last_completed_turn_ts(turns_con, session_id=None, role="assistant")
        clock_block = build_clock_block(
            now_utc,
            companion_cfg.timezone,
            last_session_ts=None,
            last_overall_ts=last_overall_ts,
        )
        spotlight_section, audit_sample = _sample_tune_associations(
            library_dir=library_dir,
            diary_dir=effective_diary_dir,
            archive_dir=effective_archive_dir,
            rng=rng,
        )
        sys_prompt = (
            shelf.rendered_text
            + clock_block
            + _TUNE_SYSTEM_SUFFIX
            + RETRIEVED_RECORDS_CLOCK_CLAUSE
        )
        spotlight_block = f"\n\n{spotlight_section}" if spotlight_section else ""
        user_msg = (
            f"{shelf_snapshot}{spotlight_block}\n\n"
            "Inspect the stored blocks above for mechanical hygiene: duplicate or dated factual "
            "updates, decayed claims near cap, resolved/dead threads, or missing cue links "
            "(leaving genuine tensions intact). Reply with strict JSON (`decision`: `consolidate` "
            "with 1..4 `operations`, or `silence` with `skip_reason`)."
        )

        llm = client if client is not None else LLMClient()
        res, llm_calls = _run_tune_completion(
            llm=llm,
            tier=tier,
            system_prompt=sys_prompt,
            user_content=user_msg,
            turns_db_path=turns_db_path,
            library_dir=library_dir,
            archive_dir=effective_archive_dir,
            diary_dir=effective_diary_dir,
            now_fn=clock_fn,
            stats_dir=effective_stats_dir,
        )
        record_workload_usage(
            "tune",
            input_tokens=res.prompt_tokens,
            output_tokens=res.completion_tokens,
            cached_tokens=int(getattr(res, "cache_read_tokens", 0) or 0),
            is_retry=False,
            stats_dir=effective_stats_dir,
            logs_dir=effective_logs_dir,
            switches_dir=effective_switches_dir,
            now_utc=now_utc,
        )

        tick_prefix = "pulse_tune" if trigger == "pulse" else "tune"
        tick_id = make_tick_id(tick_prefix, now_utc=now_utc)
        staged_path = stage_raw_model_output(
            tick_id,
            raw_output=res.content or "",
            source="tune",
            chip_id=res.chip_id,
            model=res.model,
            meta={
                "trigger": trigger,
                "finish_reason": res.finish_reason,
                "tool_rounds": int(getattr(res, "tool_rounds", 0)),
                "prompt_tokens": res.prompt_tokens,
                "completion_tokens": res.completion_tokens,
                "thought_chars": len(getattr(res, "reasoning_content", "") or ""),
            },
            logs_dir=effective_logs_dir,
            now_utc=now_utc,
        )

        retry_used = False
        retained_raw_path: Path | None = None
        diag_warnings: list[str] = []
        partial_op_errors: list[str] = []
        archived_carryover_receipts: list[dict[str, Any]] = []
        while True:
            obj = _extract_json_object(res.content)
            if obj is None:
                err_msg = (
                    f"tune output could not be parsed as JSON (preview: {(res.content or '')[:160]!r})"
                )
                if not retry_used:
                    retry_used = True
                    try:
                        retry_res = llm.complete(
                            tier,
                            system_prompt=sys_prompt,
                            messages=[
                                {"role": "user", "content": user_msg},
                                {"role": "assistant", "content": res.content or ""},
                                {
                                    "role": "user",
                                    "content": (
                                        f"Schema validation failed with exact error:\n{err_msg}\n\n"
                                        "You have 1 retry. Return ONLY a single valid JSON object."
                                    ),
                                },
                            ],
                        )
                        from companion.memory.cache_telemetry import record_completion_cache_telemetry

                        record_completion_cache_telemetry(
                            retry_res,
                            operation="tune",
                            tier=tier,
                            stats_dir=effective_stats_dir,
                            now_utc=now_utc,
                        )
                        llm_calls += 1
                        record_workload_usage(
                            "tune",
                            input_tokens=retry_res.prompt_tokens,
                            output_tokens=retry_res.completion_tokens,
                            cached_tokens=int(getattr(retry_res, "cache_read_tokens", 0) or 0),
                            is_retry=True,
                            stats_dir=effective_stats_dir,
                            logs_dir=effective_logs_dir,
                            switches_dir=effective_switches_dir,
                            now_utc=now_utc,
                        )
                        res = CompletionResult(
                            content=retry_res.content,
                            tool_calls=retry_res.tool_calls,
                            chip_id=retry_res.chip_id,
                            model=retry_res.model,
                            endpoint=retry_res.endpoint,
                            prompt_tokens=res.prompt_tokens + retry_res.prompt_tokens,
                            completion_tokens=res.completion_tokens + retry_res.completion_tokens,
                            finish_reason=retry_res.finish_reason,
                        )
                        staged_path = stage_raw_model_output(
                            tick_id,
                            raw_output=res.content or "",
                            source="tune",
                            chip_id=res.chip_id,
                            model=res.model,
                            meta={
                                "trigger": trigger,
                                "finish_reason": res.finish_reason,
                                "first_error": err_msg,
                            },
                            logs_dir=effective_logs_dir,
                            now_utc=now_utc,
                        )
                        continue
                    except Exception:
                        pass
                log_apply_failure_with_raw(
                    staged_path=staged_path,
                    tick_id=tick_id,
                    category="tune",
                    message=err_msg,
                    error=err_msg,
                    raw_output=res.content or "",
                    source="tune",
                    chip_id=res.chip_id,
                    model=res.model,
                    finish_reason=res.finish_reason,
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                )
                raise ValueError(err_msg)

            decision = str(obj.get("decision") or "").strip().lower()
            if decision == "silence":
                skip_reason = (
                    str(obj.get("skip_reason") or "").strip()
                    or "Shelf is coherent; no tuning needed."
                )
                sil_warnings: list[str] = []
                if is_abnormal_finish_reason(res.finish_reason):
                    sil_warnings.append(f"abnormal finish_reason={res.finish_reason!r}")
                sil_warnings.extend(check_stored_text_integrity({"skip_reason": skip_reason}))
                if sil_warnings:
                    retained_sil = log_pulse_warning_with_raw(
                        staged_path=staged_path,
                        tick_id=tick_id,
                        category="tune",
                        message=f"Tune ({trigger}) chose SILENCE with diagnostic warning(s)",
                        warnings=sil_warnings,
                        raw_output=res.content or "",
                        source="tune",
                        chip_id=res.chip_id,
                        model=res.model,
                        finish_reason=res.finish_reason,
                        meta={"trigger": trigger, "decision": "silence"},
                        logs_dir=effective_logs_dir,
                        now_utc=now_utc,
                    )
                else:
                    retained_sil = retain_pulse_raw_output(
                        staged_path,
                        tick_id=tick_id,
                        status="ok",
                        raw_output=res.content or "",
                        source="tune",
                        chip_id=res.chip_id,
                        model=res.model,
                        finish_reason=res.finish_reason,
                        meta={"trigger": trigger, "decision": "silence"},
                        logs_dir=effective_logs_dir,
                        now_utc=now_utc,
                    )
                set_meta(turns_con, _META_TUNE_LAST_SIG, current_sig)
                set_meta(turns_con, _META_TUNE_LAST_TS, str(now_epoch))
                record_decision_event(
                    kind="tune",
                    trigger=trigger,
                    chip_id=res.chip_id,
                    model=res.model,
                    offered_actions=["consolidate"],
                    chosen_actions=[],
                    reason="silence",
                    skip_reason=skip_reason,
                    llm_calls=llm_calls,
                    turns_considered=0,
                    stats_dir=effective_stats_dir,
                    now_utc=now_utc,
                    extra={
                        "spotlight_sample": audit_sample,
                        "spotlight_tier2_budget_available": False,
                        "spotlight_tier2_write": False,
                        "spotlight_decision": "silence",
                    },
                )
                log_companion_event(
                    category="tune",
                    level="info",
                    message=f"Tune ({trigger}) chose SILENCE ({llm_calls} call(s)): {skip_reason}",
                    detail={
                        "trigger": trigger,
                        "llm_calls": llm_calls,
                        "skip_reason": skip_reason,
                        "spotlight_sample": audit_sample,
                        "tick_id": tick_id,
                        "finish_reason": res.finish_reason,
                        "raw_log_path": str(retained_sil),
                    },
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                )
                return TuneResult(
                    ran=True,
                    reason="silence",
                    decision="silence",
                    skip_reason=skip_reason,
                    operations_drafted=(),
                    llm_calls=llm_calls,
                    chip_id=res.chip_id,
                    model=res.model,
                    endpoint=res.endpoint,
                    prompt_tokens=res.prompt_tokens,
                    completion_tokens=res.completion_tokens,
                    spotlight_sample=audit_sample,
                    pointer_audit_report=pointer_report,
                )

            if decision != "consolidate":
                err_msg = f"invalid tune decision {decision!r}; expected 'consolidate' or 'silence'"
                log_apply_failure_with_raw(
                    staged_path=staged_path,
                    tick_id=tick_id,
                    category="tune",
                    message=err_msg,
                    error=err_msg,
                    raw_output=res.content or "",
                    source="tune",
                    chip_id=res.chip_id,
                    model=res.model,
                    finish_reason=res.finish_reason,
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                )
                raise ValueError(err_msg)

            raw_ops = obj.get("operations")
            if not isinstance(raw_ops, list) or len(raw_ops) == 0:
                err_msg = "tune decision='consolidate' with an empty operations[] list is a hard error, not a pass"
                log_apply_failure_with_raw(
                    staged_path=staged_path,
                    tick_id=tick_id,
                    category="tune",
                    message="Tune returned decision='consolidate' with empty operations[] (hard error)",
                    error=err_msg,
                    raw_output=res.content or "",
                    source="tune",
                    chip_id=res.chip_id,
                    model=res.model,
                    finish_reason=res.finish_reason,
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                )
                raise ValueError(err_msg)

            drafted_ops: list[dict[str, Any]] = []
            op_errors: list[str] = []
            op_error_kinds: list[str] = []
            failed_carryover_drafts: list[dict[str, Any]] = []
            stored_text_fields: dict[str, str] = {}

            for op_idx, item in enumerate(raw_ops[:MAX_TUNE_OPS]):
                if not isinstance(item, dict):
                    op_errors.append("non-object operation item")
                    op_error_kinds.append("validation")
                    continue
                target = str(item.get("target") or "").strip()
                operation = str(item.get("operation") or "").strip()
                origin = str(item.get("origin") or "hygiene").strip().lower()
                spotlight_tension = str(item.get("spotlight_tension") or "").strip()
                payload = item.get("payload") if isinstance(item.get("payload"), dict) else {}
                rationale = str(item.get("rationale") or "Tune mechanical shelf hygiene.").strip()
                try:
                    norm_lower = target.replace("\\", "/").lower()
                    is_carryover_op = norm_lower in ("carryover", "data/carryover.json") or operation in (
                        "add_carryover",
                        "carryover",
                    )

                    if origin == "spotlight" and not spotlight_tension:
                        raise ValueError(
                            "spotlight-initiated write requires a plain one-sentence 'spotlight_tension' claim"
                        )

                    if is_carryover_op:
                        carry_text = str(payload.get("text") or spotlight_tension or "").strip()
                        carry_kind = str(payload.get("kind") or "").strip()
                        carry_retires = str(payload.get("retires_when_note") or "").strip()
                        ok_sink, sink_err = validate_write_sink_payload(
                            "tune",
                            "carryover",
                            {
                                "operation": "add",
                                "text": carry_text,
                                "kind": carry_kind,
                                "retires_when_note": carry_retires,
                            },
                            library_dir=library_dir,
                            shelf_dir=shelf_dir,
                        )
                        if not ok_sink and len(carry_text) <= MAX_CARRYOVER_TEXT_CHARS:
                            raise ValueError(sink_err)
                        try:
                            carry_out = add_carryover_thought(
                                carry_text,
                                thought_id=str(payload.get("thought_id") or "").strip() or None,
                                source_thread_id=str(payload.get("source_thread_id") or ""),
                                kind=carry_kind,
                                retires_when_note=carry_retires,
                                evict_id=str(payload.get("evict_id") or "").strip() or None,
                                evict_reason=str(payload.get("evict_reason") or ""),
                                carryover_path=effective_carryover,
                                archive_dir=effective_archive_dir,
                                now_utc=now_utc,
                            )
                        except CarryoverLengthError as c_exc:
                            failed_carryover_drafts.append(
                                {
                                    "text": c_exc.draft_text,
                                    "actual_chars": c_exc.actual_chars,
                                    "max_chars": c_exc.max_chars,
                                    "overrun_chars": c_exc.overrun_chars,
                                    "thought_id": str(payload.get("thought_id") or "").strip(),
                                    "source_thread_id": str(payload.get("source_thread_id") or "").strip(),
                                }
                            )
                            raise
                        stored_text_fields[f"op[{op_idx}].carryover.text"] = str(
                            carry_out.get("text") or ""
                        )
                        drafted_ops.append(
                            {
                                "mode": "carryover",
                                "origin": origin,
                                "thought_id": carry_out["thought_id"],
                                "target_path": "data/carryover.json",
                                "operation": "add_carryover",
                            }
                        )
                        continue

                    # Refuse mutations to read-only primary host reference blocks.
                    if any(
                        norm_lower in (ref, f"data/library/{ref}.json", f"library/{ref}.json")
                        for ref in SOFIA_GATED_LIBRARY_BLOCKS
                    ):
                        raise PermissionError(
                            f"tune cannot mutate read-only reference block {target!r}"
                        )

                    # Hard anti-smoothing rule: spotlight-initiated ops NEVER mutate Tier 2 directly!
                    if origin == "spotlight":
                        raise PermissionError(
                            "tune does not allow spotlight-initiated direct Tier 2 mutations; "
                            "route spotlight tensions to data/carryover.json without smoothing either side"
                        )

                    if operation == "close_thread":
                        tid = str(payload.get("thread_id") or payload.get("claim_id") or "").strip()
                        res_val = str(payload.get("resolution") or "resolved").strip().lower()
                        reason_val = str(payload.get("reason") or rationale).strip()
                        ok_sink, sink_err = validate_write_sink_payload(
                            "tune",
                            "close_thread",
                            {"thread_id": tid, "resolution": res_val, "reason": reason_val},
                            library_dir=library_dir,
                            shelf_dir=shelf_dir,
                        )
                        if not ok_sink:
                            raise ValueError(sink_err)
                        closed = close_thread(
                            thread_id=tid,
                            resolution=res_val,
                            reason=reason_val,
                            source="tune",
                            library_dir=library_dir,
                            archive_dir=effective_archive_dir,
                            backups_dir=effective_backups_dir,
                            changes_dir=effective_changes_dir,
                            now_utc=now_utc,
                        )
                        drafted_ops.append(
                            {
                                "mode": "autonomous",
                                "origin": origin,
                                "change_id": closed["change_id"],
                                "target_path": closed["target_path"],
                                "operation": "close_thread",
                                "evicted_text": closed.get("evicted_text", ""),
                            }
                        )
                    elif is_autonomous_library_block(target):
                        norm_bid = normalize_autonomous_block_id(target)
                        target_schema = resolve_target_entry_schema(
                            norm_bid,
                            payload,
                            library_dir=library_dir,
                        )
                        if target_schema == "belief":
                            if operation == "upsert_claim":
                                ok_sink, sink_err = validate_write_sink_payload(
                                    "tune",
                                    "belief_draft",
                                    {
                                        "target": target,
                                        "operation": operation,
                                        "payload": payload,
                                        "rationale": rationale,
                                    },
                                    library_dir=library_dir,
                                    shelf_dir=shelf_dir,
                                )
                                if not ok_sink:
                                    if any(
                                        tok in sink_err.lower()
                                        for tok in ("hard-blocked", "cannot", "not permitted", "refused")
                                    ):
                                        raise PermissionError(sink_err)
                                    raise ValueError(sink_err)
                                draft = propose_memory_update(
                                    target=target,
                                    operation=operation,
                                    payload=payload,
                                    rationale=rationale,
                                    drafts_dir=drafts_dir,
                                    library_dir=library_dir,
                                    shelf_dir=shelf_dir,
                                    caller_source="tune",
                                )
                                drafted_ops.append(
                                    {
                                        "mode": "draft",
                                        "origin": origin,
                                        "draft_id": draft["draft_id"],
                                        "target_path": draft["target_path"],
                                        "operation": operation,
                                    }
                                )
                                continue
                            if operation != "add_reaffirmation":
                                raise PermissionError(
                                    f"tune is hard-blocked from running {operation!r} on belief "
                                    f"block {norm_bid!r}: cannot rewrite text, commits_to, or "
                                    "abandonment_condition of beliefs autonomously"
                                )
                        elif operation not in ("archive_claim", "correct_claim"):
                            raise PermissionError(
                                f"tune permits mechanical hygiene operations only on {norm_bid!r} "
                                f"('archive_claim', 'correct_claim'); refusing {operation!r}"
                            )

                        ok_sink, sink_err = validate_write_sink_payload(
                            "tune",
                            "autonomous_library",
                            {
                                "block_id": norm_bid,
                                "operation": operation,
                                "payload": payload,
                                "rationale": rationale,
                            },
                            library_dir=library_dir,
                            shelf_dir=shelf_dir,
                        )
                        if not ok_sink:
                            if any(
                                tok in sink_err.lower()
                                for tok in ("hard-blocked", "cannot mutate", "not permitted", "refused")
                            ):
                                raise PermissionError(sink_err)
                            raise ValueError(sink_err)

                        applied = apply_autonomous_library_change(
                            block_id=norm_bid,
                            operation=operation,
                            payload=payload,
                            rationale=rationale,
                            source="tune",
                            library_dir=library_dir,
                            archive_dir=effective_archive_dir,
                            backups_dir=effective_backups_dir,
                            changes_dir=effective_changes_dir,
                            now_utc=now_utc,
                        )
                        if isinstance(payload.get("claim"), dict) and payload["claim"].get("text"):
                            stored_text_fields[f"op[{op_idx}].claim.text"] = str(
                                payload["claim"]["text"]
                            )
                        elif payload.get("correction_text"):
                            stored_text_fields[f"op[{op_idx}].correction_text"] = str(
                                payload["correction_text"]
                            )
                        entry_op: dict[str, Any] = {
                            "mode": "autonomous",
                            "origin": origin,
                            "change_id": applied["change_id"],
                            "target_path": applied["target_path"],
                            "operation": operation,
                        }
                        if applied.get("evicted_text"):
                            entry_op["evicted_text"] = applied["evicted_text"]
                        drafted_ops.append(entry_op)
                    else:
                        # cue_index.md stays strictly pre-approved in Pending Drafts.
                        ok_sink, sink_err = validate_write_sink_payload(
                            "tune",
                            "cue_index_draft",
                            {
                                "target": target,
                                "operation": operation,
                                "payload": payload,
                                "rationale": rationale,
                            },
                            library_dir=library_dir,
                            shelf_dir=shelf_dir,
                        )
                        if not ok_sink:
                            if any(
                                tok in sink_err.lower()
                                for tok in ("protected", "hard-blocked", "cannot", "not permitted", "refused")
                            ):
                                raise PermissionError(sink_err)
                            raise ValueError(sink_err)
                        draft = propose_memory_update(
                            target=target,
                            operation=operation,
                            payload=payload,
                            rationale=rationale,
                            drafts_dir=drafts_dir,
                            library_dir=library_dir,
                            shelf_dir=shelf_dir,
                            caller_source="tune",
                        )
                        drafted_ops.append(
                            {
                                "mode": "draft",
                                "origin": origin,
                                "draft_id": draft["draft_id"],
                                "target_path": draft["target_path"],
                                "operation": operation,
                            }
                        )
                except (PermissionError, ValueError, KeyError) as exc:
                    op_errors.append(str(exc))
                    op_error_kinds.append(classify_tool_error(exc, tool_name="tune"))

            if not drafted_ops:
                err_detail = "; ".join(op_errors) if op_errors else "zero valid operations"
                has_validation = any(k == "validation" for k in op_error_kinds) and not any(
                    k == "semantic_refusal" for k in op_error_kinds
                )
                if has_validation and not retry_used:
                    retry_used = True
                    if failed_carryover_drafts:
                        first_fc = failed_carryover_drafts[0]
                        retry_prompt = (
                            f"Schema validation failed with exact error:\n{err_detail}\n\n"
                            f"Carryover length limit: Tier 1 carryover notes must be <= {first_fc['max_chars']} characters. "
                            f"Your draft was {first_fc['actual_chars']} characters (over by {first_fc['overrun_chars']} characters). "
                            f"Compress it in your own words by at least {first_fc['overrun_chars']} characters so it ends cleanly "
                            f"within {first_fc['max_chars']} characters. If this second attempt still fails validation, the draft "
                            "will be evicted directly to data/archive/carryover_archive.json instead of storing a fragment.\n\n"
                            "You have 1 retry. Fix the payload and return ONLY the corrected JSON object."
                        )
                    else:
                        retry_prompt = (
                            f"Schema validation failed with exact error:\n{err_detail}\n\n"
                            "You have 1 retry. Fix the payload and return ONLY the corrected JSON object."
                        )
                    try:
                        retry_res = llm.complete(
                            tier,
                            system_prompt=sys_prompt,
                            messages=[
                                {"role": "user", "content": user_msg},
                                {"role": "assistant", "content": res.content or ""},
                                {"role": "user", "content": retry_prompt},
                            ],
                        )
                        from companion.memory.cache_telemetry import record_completion_cache_telemetry

                        record_completion_cache_telemetry(
                            retry_res,
                            operation="tune",
                            tier=tier,
                            stats_dir=effective_stats_dir,
                            now_utc=now_utc,
                        )
                        llm_calls += 1
                        record_workload_usage(
                            "tune",
                            input_tokens=retry_res.prompt_tokens,
                            output_tokens=retry_res.completion_tokens,
                            cached_tokens=int(getattr(retry_res, "cache_read_tokens", 0) or 0),
                            is_retry=True,
                            stats_dir=effective_stats_dir,
                            logs_dir=effective_logs_dir,
                            switches_dir=effective_switches_dir,
                            now_utc=now_utc,
                        )
                        res = CompletionResult(
                            content=retry_res.content,
                            tool_calls=retry_res.tool_calls,
                            chip_id=retry_res.chip_id,
                            model=retry_res.model,
                            endpoint=retry_res.endpoint,
                            prompt_tokens=res.prompt_tokens + retry_res.prompt_tokens,
                            completion_tokens=res.completion_tokens + retry_res.completion_tokens,
                            finish_reason=retry_res.finish_reason,
                        )
                        staged_path = stage_raw_model_output(
                            tick_id,
                            raw_output=res.content or "",
                            source="tune",
                            chip_id=res.chip_id,
                            model=res.model,
                            meta={
                                "trigger": trigger,
                                "finish_reason": res.finish_reason,
                                "first_error": err_detail,
                            },
                            logs_dir=effective_logs_dir,
                            now_utc=now_utc,
                        )
                        continue
                    except Exception:
                        pass

                for fc in failed_carryover_drafts:
                    try:
                        archive_rejected_carryover_thought(
                            fc["text"],
                            thought_id=fc["thought_id"],
                            source_thread_id=fc["source_thread_id"],
                            evict_reason="validation_failed_after_retry",
                            archive_dir=effective_archive_dir,
                            now_utc=now_utc,
                        )
                    except Exception:
                        pass

                log_apply_failure_with_raw(
                    staged_path=staged_path,
                    tick_id=tick_id,
                    category="tune",
                    message=f"Tune decision='consolidate' produced 0 valid operations: {err_detail}",
                    error=err_detail,
                    raw_output=res.content or "",
                    source="tune",
                    chip_id=res.chip_id,
                    model=res.model,
                    finish_reason=res.finish_reason,
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                )
                raise ValueError(
                    f"tune decision='consolidate' produced 0 valid operations ({err_detail})"
                )

            partial_op_errors = list(op_errors)
            for fc in failed_carryover_drafts:
                try:
                    rec = archive_rejected_carryover_thought(
                        fc["text"],
                        thought_id=fc["thought_id"],
                        source_thread_id=fc["source_thread_id"],
                        evict_reason="validation_failed_partial_apply",
                        archive_dir=effective_archive_dir,
                        now_utc=now_utc,
                    )
                    archived_carryover_receipts.append(rec)
                except Exception:
                    pass

            diag_warnings = []
            if is_abnormal_finish_reason(res.finish_reason):
                diag_warnings.append(f"abnormal finish_reason={res.finish_reason!r}")
            diag_warnings.extend(check_stored_text_integrity(stored_text_fields))
            for perr in partial_op_errors:
                diag_warnings.append(f"partial op_error: {perr}")

            if diag_warnings:
                retained_raw_path = log_pulse_warning_with_raw(
                    staged_path=staged_path,
                    tick_id=tick_id,
                    category="tune",
                    message=f"Tune ({trigger}) consolidated with diagnostic warning(s)",
                    warnings=diag_warnings,
                    raw_output=res.content or "",
                    source="tune",
                    chip_id=res.chip_id,
                    model=res.model,
                    finish_reason=res.finish_reason,
                    meta={
                        "trigger": trigger,
                        "operations_drafted": len(drafted_ops),
                        "partial_op_errors": partial_op_errors,
                    },
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                )
            else:
                retained_raw_path = retain_pulse_raw_output(
                    staged_path,
                    tick_id=tick_id,
                    status="ok",
                    raw_output=res.content or "",
                    source="tune",
                    chip_id=res.chip_id,
                    model=res.model,
                    finish_reason=res.finish_reason,
                    meta={"trigger": trigger, "operations_drafted": len(drafted_ops)},
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                )
            break

        post_sig, _, _ = compute_tune_shelf_fingerprint(
            library_dir=library_dir,
            shelf_dir=shelf_dir,
            diary_dir=effective_diary_dir,
            carryover_path=effective_carryover,
            objections_dir=effective_objections_dir,
            suggestions_dir=effective_suggestions_dir,
            now_utc=now_utc,
        )
        set_meta(turns_con, _META_TUNE_LAST_SIG, post_sig)
        set_meta(turns_con, _META_TUNE_LAST_TS, str(now_epoch))
        record_decision_event(
            kind="tune",
            trigger=trigger,
            chip_id=res.chip_id,
            model=res.model,
            offered_actions=["consolidate"],
            chosen_actions=["consolidate"],
            reason="consolidated",
            skip_reason="",
            llm_calls=llm_calls,
            turns_considered=0,
            stats_dir=effective_stats_dir,
            now_utc=now_utc,
            extra={
                "spotlight_sample": audit_sample,
                "spotlight_tier2_budget_available": False,
                "spotlight_tier2_write": False,
                "spotlight_decision": (
                    "carryover"
                    if any(op.get("origin") == "spotlight" for op in drafted_ops)
                    else "hygiene_only"
                ),
            },
        )
        log_companion_event(
            category="tune",
            level="info",
            message=f"Tune ({trigger}) applied/drafted {len(drafted_ops)} hygiene operation(s)",
            detail={
                "trigger": trigger,
                "llm_calls": llm_calls,
                "operations_drafted": drafted_ops,
                "spotlight_sample": audit_sample,
                "pointer_audit_report": pointer_report,
                "tick_id": tick_id,
                "finish_reason": res.finish_reason,
                "raw_log_path": str(retained_raw_path) if retained_raw_path is not None else "",
                **({"partial_op_errors": partial_op_errors} if partial_op_errors else {}),
                **(
                    {"archived_carryover_count": len(archived_carryover_receipts)}
                    if archived_carryover_receipts
                    else {}
                ),
                **({"warnings": diag_warnings} if diag_warnings else {}),
            },
            logs_dir=effective_logs_dir,
            now_utc=now_utc,
        )
        return TuneResult(
            ran=True,
            reason="consolidated",
            decision="consolidate",
            skip_reason="",
            operations_drafted=tuple(drafted_ops),
            llm_calls=llm_calls,
            chip_id=res.chip_id,
            model=res.model,
            endpoint=res.endpoint,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            spotlight_sample=audit_sample,
            pointer_audit_report=pointer_report,
        )
    finally:
        if lock_acquired:
            finish(locks_con, TUNE_LOCK_KEY)
        locks_con.close()
        turns_con.close()
