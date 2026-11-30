"""Offline `dreamcycle` consolidation engine (reads aged material, zero chat transcript).

Four-Column Discriminator:
1. **Trigger:** Aged/changed Tier 2 material exists (`fingerprint != dreamcycle_last_sig`
   and `>= 2` total claims across mutable library blocks / person cards).
2. **Inputs:** Strictly ZERO chat transcript. Reads Tier 1 shelf, full rendered
   mutable Tier 2 blocks (`positions`, `threads`, `interests`, `mistakes`, custom
   blocks, `people/*`), `cue_index.md`, active claim caps, and up to 2 rounds of
   read-only tools (`read_diary` with `include_source_turns=true`, `search_archive`,
   `load_block`).
3. **Permitted Outputs:**
   - `{"decision": "consolidate", "operations": [...]}` -> queues 1..4 consolidation
     drafts (`correct_claim`, `archive_claim`, `upsert_claim`, `upsert_cue_entry`,
     `remove_cues`) into `data/drafts/`.
   - **Hard Error Invariant:** `decision: "consolidate"` with an empty `operations: []`
     (or zero valid operations) raises a hard `ValueError`—never a silent no-op pass!
   - `{"decision": "silence", "skip_reason": "..."}` -> logs `SILENCE` with exact
     `llm_calls` count and `skip_reason` in `decision_log.jsonl`.
4. **When Input Is Empty:** Exits in Python before generation (`0` LLM calls).
"""

from __future__ import annotations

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
from companion.memory.promotion import (
    get_block_active_cap,
    propose_memory_update,
    resolve_archive_dir,
)
from companion.memory.router import load_block, search_archive
from companion.memory.shelf import load_shelf, resolve_shelf_dir
from companion.memory.stats import load_decision_events, record_decision_event
from companion.memory.suggestions import list_suggestions
from companion.memory.threads import close_thread

DREAMCYCLE_LOCK_KEY = "dreamcycle:run"
_META_DREAMCYCLE_LAST_SIG = "dreamcycle_last_sig"
_META_DREAMCYCLE_LAST_TS = "dreamcycle_last_ts"
MAX_DREAMCYCLE_OPS = 4
MAX_DREAMCYCLE_TOOL_ROUNDS = 2
SPOTLIGHT_TIER2_QUOTA_EVERY_N = 5


@dataclass(frozen=True)
class DreamcycleResult:
    ran: bool
    reason: str  # "consolidated" | "silence" | "nothing_aged" | "busy" | "switched_off" | "budget_exhausted"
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


_DREAMCYCLE_SYSTEM_SUFFIX = (
    "\n\n=== DREAMCYCLE: OFFLINE MEMORY CONSOLIDATION (NO TRANSCRIPT) ===\n"
    "You are running an offline `dreamcycle` consolidation pass over your existing Tier 2 "
    "library blocks, `people/*` cards, `cue_index.md`, Carryover Pad, diary date manifest, "
    "and responded objections/suggestions. Notice that NO recent chat transcript is present: "
    "your job here is NOT inbox triage of new messages, it is consolidation across time:\n"
    "- Merging redundant near-duplicate claims or applying explicit dated factual updates "
    "(`correct_claim`). NEVER resolve a substantive contradiction or tension between two "
    "positions or claims by deleting or overwriting one side to force agreement; leave both "
    "intact.\n"
    "- Retiring decayed, stale, or resolved claims to `data/archive/` (`archive_claim`, or "
    "`close_thread` with `resolution`='resolved'|'dead'|'superseded' for `threads.json`) "
    "with a clear eviction reason—especially for stale threads (>= 7d) or blocks near cap.\n"
    "- Cross-checking `people/*` and `positions` against the read-only host reference blocks "
    "(`human.json`, `origin.json`, `cosmology.json`) WITHOUT ever mutating those reference blocks.\n"
    "- Adding missing `cue_index.md` links (`upsert_cue_entry` / `remove_cues`) for blocks "
    "or `people/<slug>` cards (goes to Pending Drafts for host approval).\n\n"
    "Autonomy & eviction rules stated out loud:\n"
    "- Writes to your own Tier 2 blocks (`positions`, `threads`, `interests`, `mistakes`, custom "
    "blocks, `people/*`) apply directly with an automatic backup (`data/backups/`) and appear "
    "in the host's Recent Changes Soft-Review Feed. `cue_index.md` goes to Pending Drafts.\n"
    "- NEVER mutate read-only reference blocks (`human.json`, `project.json`, `origin.json`, "
    "`cosmology.json`)—they will be hard-refused.\n"
    "- Every Tier 2 block has an active-claim ceiling (`positions`: 30, `threads`: 15, "
    "`interests`: 25, `mistakes`: 25, custom blocks: 30, `people/*`: 30).\n"
    "- You decide what leaves the live shelf via `archive_claim` / `close_thread` (moved with "
    "an echoed-text receipt to `data/archive/<block>_archive.json`, recoverable via `search_archive`).\n\n"
    "You have up to 2 rounds of read-only tool calls (`read_diary` with "
    "`include_source_turns=true`, `search_archive`, `load_block`) if you want to verify "
    "context or inspect a diary entry listed in the manifest before consolidating.\n\n"
    "Spotlight Pair & Serendipitous Sampling (silence-by-default):\n"
    "- When a `SPOTLIGHT PAIR` (two claims from different blocks) or older diary/archive "
    "samples appear below, treat them as noise by default. Most random pairs are unrelated "
    "and should resolve to `silence` (or be ignored while doing normal hygiene).\n"
    "- NEVER force a connection or try to 'find something worth writing.'\n"
    "- Higher writing bar for spotlight-initiated writes: only write if the pairing yields "
    "a specific, plain one-sentence claim (e.g. 'these contradict on X' or 'this is a special "
    "case of that'), supplied in `\"spotlight_tension\"`. If you cannot state the tension in "
    "one plain sentence, write nothing.\n"
    "- Any operation prompted by a spotlight pair or serendipitous sample MUST set "
    "`\"origin\": \"spotlight\"` and `\"spotlight_tension\": \"...\"`. If the spotlight Tier 2 "
    "write budget is spent, spotlight thoughts may ONLY target `data/carryover.json` "
    f"(`\"operation\": \"add_carryover\"`, `text` <= {MAX_CARRYOVER_TEXT_CHARS} chars—over-length "
    "notes are rejected rather than clipped), NEVER `threads` or `positions`.\n\n"
    "Permission to reach no conclusion:\n"
    "- If your stored blocks are already coherent and nothing needs merging, archiving, or "
    "re-linking right now, choose `\"decision\": \"silence\"` with a 1-sentence `skip_reason`.\n"
    "- HARD RULE: Never output `\"decision\": \"consolidate\"` with an empty `\"operations\": []` "
    "list—that is treated as a hard error. Only choose `consolidate` when proposing at "
    "least 1 concrete operation.\n\n"
    "Respond ONLY with a single valid JSON object (no `<shadow>` tags, no markdown prose outside JSON):\n"
    '1) When consolidating (1 to 4 operations):\n'
    '{"decision": "consolidate", "operations": ['
    '{"target": "data/library/<block>.json|data/shelf/cue_index.md|data/carryover.json", '
    '"operation": "correct_claim|archive_claim|close_thread|upsert_claim|upsert_cue_entry|remove_cues|add_carryover", '
    '"origin": "hygiene|spotlight", "spotlight_tension": "(required if origin=spotlight)", '
    '"payload": {...}, "rationale": "..."}]}\n'
    '2) When nothing needs consolidation:\n'
    '{"decision": "silence", "skip_reason": "brief 1-sentence reason why the shelf needs no consolidation right now"}'
)


def _render_block_with_ages(blk: Any, *, today: dt.date) -> tuple[str, list[str]]:
    """Render a Tier 2 block with `(age: Nd)` tags and staleness bucket markers."""
    base_lines = [
        f"LIBRARY BLOCK: {blk.id}",
        f"Summary: {blk.summary}",
    ]
    is_belief_block = getattr(blk, "entry_schema", "claim") == "belief"
    if is_belief_block:
        base_lines.append(
            "Governance: BELIEF BLOCK (automated rewrites of text, commits_to, or "
            "abandonment_condition are HARD-BLOCKED; only add_reaffirmation or drafting new "
            "beliefs for human approval is permitted)"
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


def compute_dreamcycle_shelf_fingerprint(
    *,
    library_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    diary_dir: str | Path | None = None,
    carryover_path: str | Path | None = None,
    objections_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> tuple[str, int, str]:
    """Return `(sha256_hex, total_material_units, rendered_blocks_snapshot)`.

    Full-spectrum fingerprint (strictly zero chat transcript and zero diary prose):
    1. All mutable Tier 2 blocks (`positions`, `threads`, `interests`, `mistakes`,
       custom blocks, `people/*`) with claim ages (`age: Nd`) & weekly staleness buckets.
    2. `data/shelf/cue_index.md`.
    3. Privacy-safe `data/diary/` entry-ID manifest (dates + entry counts + IDs ONLY).
    4. `data/carryover.json` live carryover items.
    5. Responded `data/objections/` and `data/suggestions/` metadata.
    6. Read-only reference blocks (`human.json`, `origin.json`, `cosmology.json`)
       appended under a read-only cross-check header.
    """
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

    # Weekly staleness buckets ensure aging threads/positions eventually trigger review.
    if all_staleness:
        hasher.update(("|".join(sorted(all_staleness))).encode("utf-8"))

    cue_path = resolve_shelf_dir(shelf_dir) / "cue_index.md"
    cue_text = cue_path.read_text(encoding="utf-8") if cue_path.is_file() else ""
    hasher.update(cue_text.encode("utf-8"))

    # Privacy-safe diary manifest (dates, counts, entry_ids ONLY — NEVER decodes body_b64!).
    diary_manifest = list_diary_manifest(diary_dir=diary_dir)
    diary_lines: list[str] = []
    for dm in diary_manifest[:14]:
        e_count = int(dm.get("entry_count") or 0)
        total_material += e_count
        ids_preview = ", ".join(dm.get("entry_ids") or [])
        line = f"- {dm['date']}: {e_count} entry(s) [{ids_preview}]"
        diary_lines.append(line)
        hasher.update(line.encode("utf-8"))

    # Carryover pad items (Tier 1).
    pad_items = load_carryover_items(carryover_path)
    pad_lines: list[str] = []
    for it in pad_items:
        total_material += 1
        line = f"- [{it['id']} | {it['updated_at_utc']}] {it['text']}"
        pad_lines.append(line)
        hasher.update(line.encode("utf-8"))

    # Responded objections & suggestions (architectural continuity across time).
    feedback_lines: list[str] = []
    for obj in list_design_objections(objections_dir=objections_dir):
        if obj.get("status") != "open":
            line = (
                f"- objection {obj.get('objection_id')} [{obj.get('status')}]: "
                f"target={obj.get('target', '')} | sofia={obj.get('sofia_response', '')[:160]}"
            )
            feedback_lines.append(line)
            hasher.update(line.encode("utf-8"))
    for sug in list_suggestions(suggestions_dir=suggestions_dir):
        if sug.get("status") != "open":
            line = (
                f"- suggestion {sug.get('suggestion_id')} [{sug.get('status')}]: "
                f"title={sug.get('title', '')} | sofia={sug.get('sofia_response', '')[:160]}"
            )
            feedback_lines.append(line)
            hasher.update(line.encode("utf-8"))

    # Read-only reference blocks for cross-checking (explicitly non-mutable).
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


def _is_spotlight_tier2_budget_available(
    *,
    stats_dir: str | Path | None,
    every_n: int = SPOTLIGHT_TIER2_QUOTA_EVERY_N,
) -> bool:
    """Return True if at most 0 spotlight-initiated Tier 2 writes occurred in the last N-1 runs."""
    if every_n <= 1:
        return True
    events = load_decision_events(stats_dir=stats_dir)
    dream_runs = [
        ev
        for ev in events
        if ev.get("kind") == "dreamcycle" and bool(ev.get("offered_actions"))
    ]
    recent = dream_runs[-(every_n - 1) :]
    return not any(bool(ev.get("spotlight_tier2_write")) for ev in recent)


def _sample_dreamcycle_associations(
    *,
    library_dir: str | Path | None,
    diary_dir: str | Path | None,
    archive_dir: str | Path | None,
    spotlight_budget_available: bool,
    rng: random.Random | None = None,
) -> tuple[str, dict[str, Any]]:
    """Sample bounded associative material AFTER preflight passes (never touches preflight hash).

    Draws:
    - Up to 2 older diary entry IDs from OUTSIDE the recent 14-day manifest window.
    - Up to 2 random archived claims from `data/archive/*_archive.json`.
    - 1 Spotlight Pair of claims from 2 DIFFERENT mutable Tier 2 blocks.
    """
    gen = rng if rng is not None else random.Random()

    # 1. Older diary entry IDs outside the recent 14-day window (dates & IDs only).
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

    # 2. Random archived claims from data/archive/*_archive.json.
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

    # 3. Spotlight Pair: 2 claims from 2 DIFFERENT mutable Tier 2 blocks.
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

    budget_line = (
        "Spotlight Tier 2 write budget: AVAILABLE (at most 1 spotlight-initiated Tier 2 write "
        "allowed this pass; requires a plain one-sentence `spotlight_tension`)."
        if spotlight_budget_available
        else "Spotlight Tier 2 write budget: SPENT (do NOT write spotlight thoughts to `threads` "
        "or `positions`; any spotlight thought may ONLY land on `data/carryover.json`)."
    )
    lines = [
        "=== BOUNDED RANDOMNESS: SERENDIPITOUS SAMPLE & SPOTLIGHT PAIR ===",
        "Most random pairings are noise—default to `silence` unless a genuine, plain "
        "one-sentence tension or connection survives scrutiny.",
        budget_line,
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


def _run_dreamcycle_completion(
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
    assert_engine_tool_allowlist("dreamcycle", [s["name"] for s in schemas])
    assert_engine_tool_allowlist("dreamcycle", list(handlers.keys()))

    messages: list[dict[str, Any]] = [{"role": "user", "content": user_content}]
    seen_tools: dict[tuple[str, str], bool] = {}
    total_pt = 0
    total_ct = 0
    llm_calls = 0
    tool_rounds_executed = 0
    last_res: CompletionResult | None = None

    for round_idx in range(MAX_DREAMCYCLE_TOOL_ROUNDS + 1):
        allow_tools = round_idx < MAX_DREAMCYCLE_TOOL_ROUNDS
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
            if not claim_once(seen_tools, key, scope="dreamcycle"):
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


def run_dreamcycle(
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
) -> DreamcycleResult:
    """Execute an offline `dreamcycle` memory consolidation pass (zero chat transcript)."""
    cfg = models_cfg if models_cfg is not None else load_models_config()
    if explicit_user_tier is not None:
        tier = cfg.get_tier(resolve_chat_tier(explicit_user_tier))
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
    effective_switches_dir = (
        Path(switches_dir)
        if switches_dir is not None
        else (base_data_dir / "switches" if base_data_dir is not None else None)
    )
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

    locks_con = open_locks_db(locks_db_path)
    lock_acquired = False
    turns_con = open_turns_db(turns_db_path)
    try:
        if trigger == "pulse" and (
            has_active_lock_prefix(locks_con, "session:", now=now_epoch)
            or has_active_lock_prefix(locks_con, "diary:", now=now_epoch)
            or has_active_lock_prefix(locks_con, "reflection:", now=now_epoch)
        ):
            return DreamcycleResult(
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

        if not arm_once(locks_con, DREAMCYCLE_LOCK_KEY, now=now_epoch, stale_after_s=300.0):
            return DreamcycleResult(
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

        # Zero-call preflight: exit before generation if shelf/diary/carryover has not changed/aged.
        current_sig, total_material, shelf_snapshot = compute_dreamcycle_shelf_fingerprint(
            library_dir=library_dir,
            shelf_dir=shelf_dir,
            diary_dir=effective_diary_dir,
            carryover_path=effective_carryover,
            objections_dir=effective_objections_dir,
            suggestions_dir=effective_suggestions_dir,
            now_utc=now_utc,
        )
        prior_sig = get_meta(turns_con, _META_DREAMCYCLE_LAST_SIG)
        if not force and (total_material < 1 or prior_sig == current_sig):
            empty_why = (
                "preflight: no mutable claims, diary entries, or carryover items on shelf"
                if total_material < 1
                else "preflight: library shelf unchanged since last dreamcycle consolidation"
            )
            record_decision_event(
                kind="dreamcycle",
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
            return DreamcycleResult(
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
        spotlight_budget_ok = _is_spotlight_tier2_budget_available(
            stats_dir=effective_stats_dir,
            every_n=spotlight_quota_every_n,
        )
        spotlight_section, audit_sample = _sample_dreamcycle_associations(
            library_dir=library_dir,
            diary_dir=effective_diary_dir,
            archive_dir=effective_archive_dir,
            spotlight_budget_available=spotlight_budget_ok,
            rng=rng,
        )
        sys_prompt = (
            shelf.rendered_text
            + clock_block
            + _DREAMCYCLE_SYSTEM_SUFFIX
            + RETRIEVED_RECORDS_CLOCK_CLAUSE
        )
        spotlight_block = f"\n\n{spotlight_section}" if spotlight_section else ""
        user_msg = (
            f"{shelf_snapshot}{spotlight_block}\n\n"
            "Inspect the stored blocks above for cross-time contradictions, duplicates, decayed "
            "claims near cap, or missing cue links. Reply with strict JSON (`decision`: "
            "`consolidate` with 1..4 `operations`, or `silence` with `skip_reason`)."
        )

        # Phase 02d/03d: enforce WorkloadBudget("tune") + tune.OFF BEFORE any LLM call.
        budget_chk = check_workload_budget(
            "tune",
            stats_dir=effective_stats_dir,
            switches_dir=effective_switches_dir,
            now_utc=now_utc,
        )
        if not budget_chk.allowed:
            return DreamcycleResult(
                ran=False,
                reason="switched_off" if budget_chk.switched_off else "budget_exhausted",
                decision="none",
                skip_reason=budget_chk.reason,
                operations_drafted=(),
                llm_calls=0,
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=0,
                completion_tokens=0,
            )

        llm = client if client is not None else LLMClient()
        res, llm_calls = _run_dreamcycle_completion(
            llm=llm,
            tier=tier,
            system_prompt=sys_prompt,
            user_content=user_msg,
            turns_db_path=turns_db_path,
            library_dir=library_dir,
            archive_dir=effective_archive_dir,
            diary_dir=effective_diary_dir,
            now_fn=clock_fn,
        )
        record_workload_usage(
            "tune",
            input_tokens=res.prompt_tokens,
            output_tokens=res.completion_tokens,
            cached_tokens=int(getattr(res, "cache_read_tokens", 0) or 0),
            stats_dir=effective_stats_dir,
            logs_dir=effective_logs_dir,
            switches_dir=effective_switches_dir,
            now_utc=now_utc,
        )

        tick_prefix = "pulse_dreamcycle" if trigger == "pulse" else "dream"
        tick_id = make_tick_id(tick_prefix, now_utc=now_utc)
        staged_path = stage_raw_model_output(
            tick_id,
            raw_output=res.content or "",
            source="dreamcycle",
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
                    f"dreamcycle output could not be parsed as JSON (preview: {(res.content or '')[:160]!r})"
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
                            source="dreamcycle",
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
                    category="dreamcycle",
                    message=err_msg,
                    error=err_msg,
                    raw_output=res.content or "",
                    source="dreamcycle",
                    chip_id=res.chip_id,
                    model=res.model,
                    finish_reason=res.finish_reason,
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                )
                raise ValueError(err_msg)

            decision = str(obj.get("decision") or "").strip().lower()
            if decision == "silence":
                skip_reason = str(obj.get("skip_reason") or "").strip() or "Shelf is coherent; no consolidation needed."
                sil_warnings: list[str] = []
                if is_abnormal_finish_reason(res.finish_reason):
                    sil_warnings.append(f"abnormal finish_reason={res.finish_reason!r}")
                sil_warnings.extend(check_stored_text_integrity({"skip_reason": skip_reason}))
                if sil_warnings:
                    retained_sil = log_pulse_warning_with_raw(
                        staged_path=staged_path,
                        tick_id=tick_id,
                        category="dreamcycle",
                        message=f"Dreamcycle ({trigger}) chose SILENCE with diagnostic warning(s)",
                        warnings=sil_warnings,
                        raw_output=res.content or "",
                        source="dreamcycle",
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
                        source="dreamcycle",
                        chip_id=res.chip_id,
                        model=res.model,
                        finish_reason=res.finish_reason,
                        meta={"trigger": trigger, "decision": "silence"},
                        logs_dir=effective_logs_dir,
                        now_utc=now_utc,
                    )
                set_meta(turns_con, _META_DREAMCYCLE_LAST_SIG, current_sig)
                set_meta(turns_con, _META_DREAMCYCLE_LAST_TS, str(now_epoch))
                record_decision_event(
                    kind="dreamcycle",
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
                        "spotlight_tier2_budget_available": spotlight_budget_ok,
                        "spotlight_tier2_write": False,
                        "spotlight_decision": "silence",
                    },
                )
                log_companion_event(
                    category="dreamcycle",
                    level="info",
                    message=f"Dreamcycle ({trigger}) chose SILENCE ({llm_calls} call(s)): {skip_reason}",
                    detail={
                        "trigger": trigger,
                        "llm_calls": llm_calls,
                        "skip_reason": skip_reason,
                        "spotlight_sample": audit_sample,
                        "spotlight_tier2_budget_available": spotlight_budget_ok,
                        "spotlight_tier2_write": False,
                        "tick_id": tick_id,
                        "finish_reason": res.finish_reason,
                        "raw_log_path": str(retained_sil),
                    },
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                )
                return DreamcycleResult(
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
                )

            if decision != "consolidate":
                err_msg = f"invalid dreamcycle decision {decision!r}; expected 'consolidate' or 'silence'"
                log_apply_failure_with_raw(
                    staged_path=staged_path,
                    tick_id=tick_id,
                    category="dreamcycle",
                    message=err_msg,
                    error=err_msg,
                    raw_output=res.content or "",
                    source="dreamcycle",
                    chip_id=res.chip_id,
                    model=res.model,
                    finish_reason=res.finish_reason,
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                )
                raise ValueError(err_msg)

            raw_ops = obj.get("operations")
            # HARD INVARIANT #1: decision: "consolidate" with empty operations[] is a HARD ERROR!
            if not isinstance(raw_ops, list) or len(raw_ops) == 0:
                err_msg = "dreamcycle decision='consolidate' with an empty operations[] list is a hard error, not a pass"
                log_apply_failure_with_raw(
                    staged_path=staged_path,
                    tick_id=tick_id,
                    category="dreamcycle",
                    message="Dreamcycle returned decision='consolidate' with empty operations[] (hard error)",
                    error=err_msg,
                    raw_output=res.content or "",
                    source="dreamcycle",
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
            spotlight_tier2_written = False
            for op_idx, item in enumerate(raw_ops[:MAX_DREAMCYCLE_OPS]):
                if not isinstance(item, dict):
                    op_errors.append("non-object operation item")
                    op_error_kinds.append("validation")
                    continue
                target = str(item.get("target") or "").strip()
                operation = str(item.get("operation") or "").strip()
                origin = str(item.get("origin") or "hygiene").strip().lower()
                spotlight_tension = str(item.get("spotlight_tension") or "").strip()
                payload = item.get("payload") if isinstance(item.get("payload"), dict) else {}
                rationale = str(item.get("rationale") or "Dreamcycle cross-time consolidation.").strip()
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
                        sink_ok, sink_err = validate_write_sink_payload(
                            "dreamcycle",
                            "carryover",
                            {"operation": "add", "text": carry_text},
                            library_dir=library_dir,
                            shelf_dir=shelf_dir,
                        )
                        if not sink_ok:
                            if len(carry_text) > MAX_CARRYOVER_TEXT_CHARS:
                                c_exc = CarryoverLengthError(carry_text, MAX_CARRYOVER_TEXT_CHARS)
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
                                raise c_exc
                            raise ValueError(sink_err)
                        try:
                            carry_out = add_carryover_thought(
                                carry_text,
                                thought_id=str(payload.get("thought_id") or "").strip() or None,
                                source_thread_id=str(payload.get("source_thread_id") or ""),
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
                        stored_text_fields[f"op[{op_idx}].carryover.text"] = str(carry_out.get("text") or "")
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

                    # Explicitly refuse mutations to read-only primary host reference blocks.
                    if any(
                        norm_lower in (ref, f"data/library/{ref}.json", f"library/{ref}.json")
                        for ref in SOFIA_GATED_LIBRARY_BLOCKS
                    ):
                        raise PermissionError(
                            f"dreamcycle cannot mutate read-only reference block {target!r}"
                        )

                    if origin == "spotlight" and (not spotlight_budget_ok or spotlight_tier2_written):
                        raise PermissionError(
                            "spotlight Tier 2 write quota spent; further spotlight thoughts may only land on data/carryover.json"
                        )

                    if operation == "close_thread":
                        tid = str(payload.get("thread_id") or payload.get("claim_id") or "").strip()
                        resolution = str(payload.get("resolution") or "resolved").strip().lower()
                        reason_v = str(payload.get("reason") or rationale).strip()
                        sink_ok, sink_err = validate_write_sink_payload(
                            "dreamcycle",
                            "close_thread",
                            {"thread_id": tid, "resolution": resolution, "reason": reason_v},
                            library_dir=library_dir,
                            shelf_dir=shelf_dir,
                        )
                        if not sink_ok:
                            raise ValueError(sink_err)
                        closed = close_thread(
                            thread_id=tid,
                            resolution=resolution,
                            reason=reason_v,
                            source="dreamcycle",
                            library_dir=library_dir,
                            archive_dir=effective_archive_dir,
                            backups_dir=effective_backups_dir,
                            changes_dir=effective_changes_dir,
                            now_utc=now_utc,
                        )
                        if origin == "spotlight":
                            spotlight_tier2_written = True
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
                        from companion.memory.autonomy import normalize_autonomous_block_id
                        from companion.memory.promotion import resolve_target_entry_schema

                        norm_bid = normalize_autonomous_block_id(target)
                        target_schema = resolve_target_entry_schema(
                            norm_bid,
                            payload,
                            library_dir=library_dir,
                        )
                        if target_schema == "belief" and operation == "upsert_claim":
                            # New beliefs from dreamcycle go to Pending Drafts; live belief rewrites are hard-blocked.
                            sink_ok, sink_err = validate_write_sink_payload(
                                "dreamcycle",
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
                            if not sink_ok:
                                if any(k in sink_err.lower() for k in ("hard-blocked", "cannot", "not permitted")):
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
                                caller_source="dreamcycle",
                            )
                            if origin == "spotlight":
                                spotlight_tier2_written = True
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
                        # Pre-commit dry-run validation closes `correct_claim requires 'correction_text'`
                        # and belief/cap seams BEFORE writing any backup or live file.
                        sink_ok, sink_err = validate_write_sink_payload(
                            "dreamcycle",
                            "autonomous_library",
                            {
                                "block_id": target,
                                "operation": operation,
                                "payload": payload,
                                "rationale": rationale,
                            },
                            library_dir=library_dir,
                            shelf_dir=shelf_dir,
                        )
                        if not sink_ok:
                            if any(k in sink_err.lower() for k in ("hard-blocked", "cannot", "not permitted", "refused")):
                                raise PermissionError(sink_err)
                            raise ValueError(sink_err)
                        applied = apply_autonomous_library_change(
                            block_id=target,
                            operation=operation,
                            payload=payload,
                            rationale=rationale,
                            source="dreamcycle",
                            library_dir=library_dir,
                            archive_dir=effective_archive_dir,
                            backups_dir=effective_backups_dir,
                            changes_dir=effective_changes_dir,
                            now_utc=now_utc,
                        )
                        if origin == "spotlight":
                            spotlight_tier2_written = True
                        if isinstance(payload.get("claim"), dict) and payload["claim"].get("text"):
                            stored_text_fields[f"op[{op_idx}].claim.text"] = str(payload["claim"]["text"])
                        elif payload.get("correction_text"):
                            stored_text_fields[f"op[{op_idx}].correction_text"] = str(payload["correction_text"])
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
                        # cue_index.md stays strictly pre-approved in Pending Drafts (with shelf_dir forwarded!).
                        sink_ok, sink_err = validate_write_sink_payload(
                            "dreamcycle",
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
                        if not sink_ok:
                            if any(k in sink_err.lower() for k in ("hard-blocked", "cannot", "not permitted", "refused")):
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
                            caller_source="dreamcycle",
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
                    op_error_kinds.append(classify_tool_error(exc, tool_name="dreamcycle"))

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
                            source="dreamcycle",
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
                    category="dreamcycle",
                    message=f"Dreamcycle decision='consolidate' produced 0 valid operations: {err_detail}",
                    error=err_detail,
                    raw_output=res.content or "",
                    source="dreamcycle",
                    chip_id=res.chip_id,
                    model=res.model,
                    finish_reason=res.finish_reason,
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                )
                raise ValueError(
                    f"dreamcycle decision='consolidate' produced 0 valid operations ({err_detail})"
                )

            # Never silently swallow partial op_errors when sibling ops succeeded.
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
                    category="dreamcycle",
                    message=f"Dreamcycle ({trigger}) consolidated with diagnostic warning(s)",
                    warnings=diag_warnings,
                    raw_output=res.content or "",
                    source="dreamcycle",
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
                    source="dreamcycle",
                    chip_id=res.chip_id,
                    model=res.model,
                    finish_reason=res.finish_reason,
                    meta={"trigger": trigger, "operations_drafted": len(drafted_ops)},
                    logs_dir=effective_logs_dir,
                    now_utc=now_utc,
                )
            break

        # Recompute post-consolidation fingerprint so autonomous edits don't immediately re-trigger.
        post_sig, _, _ = compute_dreamcycle_shelf_fingerprint(
            library_dir=library_dir,
            shelf_dir=shelf_dir,
            diary_dir=effective_diary_dir,
            carryover_path=effective_carryover,
            objections_dir=effective_objections_dir,
            suggestions_dir=effective_suggestions_dir,
            now_utc=now_utc,
        )
        set_meta(turns_con, _META_DREAMCYCLE_LAST_SIG, post_sig)
        set_meta(turns_con, _META_DREAMCYCLE_LAST_TS, str(now_epoch))
        record_decision_event(
            kind="dreamcycle",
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
                "spotlight_tier2_budget_available": spotlight_budget_ok,
                "spotlight_tier2_write": spotlight_tier2_written,
                "spotlight_decision": "write" if any(op.get("origin") == "spotlight" for op in drafted_ops) else "hygiene_only",
            },
        )
        log_companion_event(
            category="dreamcycle",
            level="info",
            message=f"Dreamcycle ({trigger}) drafted {len(drafted_ops)} consolidation operation(s)",
            detail={
                "trigger": trigger,
                "llm_calls": llm_calls,
                "operations_drafted": drafted_ops,
                "spotlight_sample": audit_sample,
                "spotlight_tier2_budget_available": spotlight_budget_ok,
                "spotlight_tier2_write": spotlight_tier2_written,
                "tick_id": tick_id,
                "finish_reason": res.finish_reason,
                "raw_log_path": str(retained_raw_path) if retained_raw_path is not None else "",
                **({"partial_op_errors": partial_op_errors} if partial_op_errors else {}),
                **({"archived_carryover_count": len(archived_carryover_receipts)} if archived_carryover_receipts else {}),
                **({"warnings": diag_warnings} if diag_warnings else {}),
            },
            logs_dir=effective_logs_dir,
            now_utc=now_utc,
        )
        return DreamcycleResult(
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
        )
    finally:
        if lock_acquired:
            finish(locks_con, DREAMCYCLE_LOCK_KEY)
        locks_con.close()
        turns_con.close()
