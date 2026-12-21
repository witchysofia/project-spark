"""Two-Stage Biological Sleep Engine (Phase 5B: NREM Consolidation + REM Synthesis).

Strict Sleep Authority Air-Gap (Invariant #5 & `sug_e215416ddbd4`):
- This module MUST NEVER import or call `apply_autonomous_library_change`,
  `promote_draft`, or `update_person_notes`.
- Stage 1 NREM writes ONLY to `memory_vectors.sqlite` (`ltm_memories`, `ltm_links`,
  `consolidation_runs`, and deterministic `stm_memories` pruning; NEVER mutates
  `turns.sqlite` turns).
- Stage 2 REM writes ONLY to quarantined candidate files in `data/dreams/<dream_id>.json`
  with `status = "awaiting_waking_endorsement"` (+7d expiry). Only the waking companion
  may endorse, reject, or ignore candidates via `dream_endorsement.py`.
- Asserts `assert_engine_tool_allowlist("dream", ())` before any model call.
- Bounded by independent `WorkloadBudget("dream_nrem")` + `dream_nrem.OFF` and
  `WorkloadBudget("dream_rem")` + `dream_rem.OFF`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sqlite3
import uuid
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from companion.config import (
    ModelsConfig,
    infer_data_dir_from_turns_db,
    load_companion_config,
    load_models_config,
)
from companion.engine.clock import RETRIEVED_RECORDS_CLOCK_CLAUSE, build_clock_block
from companion.engine.raw_model_logs import (
    log_apply_failure_with_raw,
    make_tick_id,
    retain_pulse_raw_output,
    stage_raw_model_output,
)
from companion.engine.reflection import _extract_json_object
from companion.guards.chip_policy import resolve_chat_tier
from companion.guards.db import (
    arm_once,
    finish,
    get_meta,
    has_active_lock_prefix,
    list_turns_in_utc_window,
    open_locks_db,
    open_turns_db,
    set_meta,
)
from companion.guards.engine_policy import (
    ALLOWED_TOOLS,
    INTERACTIVE_HOUSE_WRITE_TOOLS,
    assert_engine_tool_allowlist,
)
from companion.guards.host_idle import get_host_idle_seconds
from companion.guards.workload_budgets import check_workload_budget, record_workload_usage
from companion.guards.write_verifier import (
    record_typed_write_failure,
    verify_sqlite_row_persisted,
)
from companion.llm.client import LLMClient
from companion.logging_store import log_companion_event
from companion.memory.attribution import build_artifact_header
from companion.memory.dream_endorsement import (
    decode_vector_b64,
    list_dream_candidates,
    load_rejected_dream_vectors,
    save_quarantined_dream_candidate,
)
from companion.memory.embeddings import EmbedInput, EmbedPart, EmbeddingClient, l2_normalize
from companion.memory.shelf import load_shelf
from companion.memory.stats import record_decision_event
from companion.memory.vector_store import (
    cosine_similarity_unit,
    insert_ltm_memory,
    open_vectors_db,
    query_visible_ltm,
    record_consolidation_run,
    supersede_ltm_memory,
    unpack_f32_vector,
    upsert_ltm_link,
)

DREAM_LOCK_KEY = "dream:run"
_META_LAST_SLEEP_TS = "dream_last_sleep_ts"
_META_LAST_REM_SIG = "dream_last_sig"

DEFAULT_SLEEP_MIN_HOURS = 20.0
DEFAULT_SLEEP_MAX_HOURS = 36.0
DEFAULT_QUIET_IDLE_SECONDS = 1800.0  # 30 minutes
DEFAULT_NIGHT_START_HOUR = 2
DEFAULT_NIGHT_END_HOUR = 8

NREM_SEMANTIC_COSINE = 0.78
NREM_POR_MAX_DELTA_SECONDS = 600.0
NREM_POR_MIN_COSINE = 0.55
NREM_POR_MIN_SALIENCE = 0.60
NREM_MAX_CLUSTER_SIZE = 8
NREM_MAX_CLUSTERS_PER_RUN = 10
STM_PRUNE_AGE_DAYS = 14
STM_PRUNE_CONSOLIDATED_DAYS = 3
STM_PRUNE_LOW_SALIENCE = 0.50

# Bounded operator-local retention for per-cluster Stage 1 NREM parser verification.
# Stored ONLY under `data/logs/raw_model_logs/nrem_audit/<run_id>.json` — never in
# resident-facing status, never in `companion.jsonl`, never in Discord logs.
NREM_RAW_AUDIT_SUBDIR = "nrem_audit"
NREM_RAW_AUDIT_MAX_RUNS = 3
NREM_RAW_AUDIT_TTL_DAYS = 7
NREM_RAW_AUDIT_MAX_RAW_CHARS = 4000

REM_TURN_WINDOW_HOURS = 36.0
REM_CREATIVE_COSINE_LOW = 0.40
REM_CREATIVE_COSINE_HIGH = 0.68
REM_MAX_WEAK_ASSOCIATES = 3
REM_MAX_CANDIDATES = 3
REM_DEDUPE_COSINE_THRESHOLD = 0.82
REM_RECENT_CANDIDATES_WINDOW = 30

_VALID_NREM_ACTIONS: frozenset[str] = frozenset(
    {"PROMOTE_SEMANTIC", "PROMOTE_EPISODIC", "REINFORCE_OR_LINK", "LET_DECAY"}
)
_VALID_NREM_RELATIONS: frozenset[str] = frozenset(
    {"SUPERSEDE", "LINK_CONTRADICTION", "KEEP_AS_IS"}
)


@dataclass(frozen=True)
class SleepScheduleDecision:
    eligible: bool
    reason: str  # "forced" | "too_soon" | "ceiling_reached" | "quiet_host_idle" | "quiet_night_hours" | "waiting_for_quiet_window"
    hours_since_last: float | None
    host_idle_seconds: float | None
    local_hour: int


@dataclass(frozen=True)
class NremConsolidationResult:
    ran: bool
    reason: str
    scopes_processed: tuple[str, ...]
    clusters_evaluated: int
    ltm_promoted: int
    ltm_reinforced: int
    ltm_superseded: int
    contradictions_linked: int
    stm_pruned: int
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    observability: dict[str, Any] | None = None


@dataclass(frozen=True)
class RemSynthesisResult:
    ran: bool
    reason: str  # "candidates_quarantined" | "nothing_surfaced" | "unchanged_sig" | "no_recent_turns" | "budget_halted" | "parse_error"
    candidates_written: tuple[str, ...]
    candidates_deduped: int
    weak_associates_used: int
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    observability: dict[str, Any] | None = None
    note: str = ""


@dataclass(frozen=True)
class BiologicalSleepResult:
    ran: bool
    reason: str
    schedule: SleepScheduleDecision
    nrem: NremConsolidationResult | None
    rem: RemSynthesisResult | None
    chip_id: str
    model: str
    endpoint: str
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    observability: dict[str, Any] | None = None


def _utc_now(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def resolve_nrem_raw_audit_dir(logs_dir: str | Path | None = None) -> Path:
    """Resolve the operator-local `raw_model_logs/nrem_audit/` directory."""
    from companion.logging_store import resolve_logs_dir

    return resolve_logs_dir(logs_dir) / "raw_model_logs" / NREM_RAW_AUDIT_SUBDIR


def _write_nrem_raw_audit_record(
    *,
    run_id: str,
    chip_id: str,
    model: str,
    model_ops: dict[str, Any],
    parser_stats: dict[str, Any],
    db_writes: dict[str, Any],
    clusters: list[dict[str, Any]],
    logs_dir: str | Path | None,
    now_utc: dt.datetime,
    max_runs: int = NREM_RAW_AUDIT_MAX_RUNS,
    ttl_days: int = NREM_RAW_AUDIT_TTL_DAYS,
) -> Path | None:
    """Persist bounded per-cluster NREM audit JSON and prune expired/excess files.

    Access boundary: local host/operator filesystem only (`raw_model_logs/nrem_audit/`).
    Never surfaced in resident-facing status, general logs, or Discord doorway logs.
    """
    if not clusters:
        return None
    audit_dir = resolve_nrem_raw_audit_dir(logs_dir)
    audit_dir.mkdir(parents=True, exist_ok=True)
    ts_utc = _utc_now(now_utc)
    payload: dict[str, Any] = {
        "run_id": str(run_id or f"run_{uuid.uuid4().hex[:12]}"),
        "recorded_at": ts_utc.timestamp(),
        "recorded_at_utc": ts_utc.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "chip_id": str(chip_id or ""),
        "model": str(model or ""),
        "retention_policy": {
            "operator_only": True,
            "max_runs": int(max(1, max_runs)),
            "ttl_days": int(max(1, ttl_days)),
            "raw_text_pruned": False,
            "raw_text_pruned_at_utc": "",
        },
        "model_ops": model_ops,
        "parser_stats": parser_stats,
        "db_writes": db_writes,
        "clusters": clusters,
    }
    target = audit_dir / f"{payload['run_id']}.json"
    tmp = audit_dir / f".{target.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        return None

    # Enforce short retention automatically: delete files older than TTL or beyond max_runs.
    cutoff_epoch = ts_utc.timestamp() - (max(1, int(ttl_days)) * 86400.0)
    surviving: list[tuple[float, Path]] = []
    for fpath in sorted(audit_dir.glob("*.json")):
        rec_ts = fpath.stat().st_mtime
        try:
            doc = json.loads(fpath.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and doc.get("recorded_at") is not None:
                rec_ts = float(doc["recorded_at"])
        except (OSError, ValueError):
            pass
        if rec_ts < cutoff_epoch and fpath != target:
            fpath.unlink(missing_ok=True)
        else:
            surviving.append((rec_ts, fpath))

    surviving.sort(key=lambda item: item[0], reverse=True)
    keep = max(1, int(max_runs))
    for _ts, stale_path in surviving[keep:]:
        if stale_path != target:
            stale_path.unlink(missing_ok=True)
    return target


def prune_nrem_raw_audit_text(
    *,
    logs_dir: str | Path | None = None,
    run_id: str | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Strip raw per-cluster response text after inspection while retaining hashes, verdicts, and counts."""
    audit_dir = resolve_nrem_raw_audit_dir(logs_dir)
    if not audit_dir.is_dir():
        return {"ok": True, "files_pruned": 0, "clusters_scrubbed": 0}
    ts_iso = _utc_now(now_utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    targets = (
        [audit_dir / f"{run_id}.json"]
        if run_id
        else sorted(audit_dir.glob("*.json"))
    )
    files_pruned = 0
    clusters_scrubbed = 0
    for fpath in targets:
        if not fpath.is_file():
            continue
        try:
            doc = json.loads(fpath.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(doc, dict):
            continue
        changed = False
        for cl in doc.get("clusters") or []:
            if isinstance(cl, dict) and "raw_response" in cl:
                cl.pop("raw_response", None)
                clusters_scrubbed += 1
                changed = True
        rp = doc.get("retention_policy")
        if isinstance(rp, dict):
            if not rp.get("raw_text_pruned"):
                rp["raw_text_pruned"] = True
                rp["raw_text_pruned_at_utc"] = ts_iso
                changed = True
        if changed:
            tmp = fpath.parent / f".{fpath.name}.{uuid.uuid4().hex}.tmp"
            try:
                tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
                os.replace(tmp, fpath)
                files_pruned += 1
            except Exception:
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
    return {"ok": True, "files_pruned": files_pruned, "clusters_scrubbed": clusters_scrubbed}


def _assert_dream_policy() -> None:
    """Verify `dream` engine policy before any model call (0 tools mounted to LLM)."""
    expected = ALLOWED_TOOLS["dream"]
    if not expected.isdisjoint(INTERACTIVE_HOUSE_WRITE_TOOLS):
        raise PermissionError("dream allowlist contains interactive house write tool")
    assert_engine_tool_allowlist("dream", sorted(expected))


def _in_local_hour_window(local_hour: int, start_hour: int, end_hour: int) -> bool:
    s = int(start_hour) % 24
    e = int(end_hour) % 24
    h = int(local_hour) % 24
    if s == e:
        return True
    if s < e:
        return s <= h < e
    return h >= s or h < e


def is_sleep_window_eligible(
    turns_con: sqlite3.Connection,
    *,
    now_utc: dt.datetime,
    timezone_name: str = "UTC",
    force: bool = False,
    min_interval_hours: float = DEFAULT_SLEEP_MIN_HOURS,
    max_interval_hours: float = DEFAULT_SLEEP_MAX_HOURS,
    idle_threshold_seconds: float = DEFAULT_QUIET_IDLE_SECONDS,
    night_start_hour: int = DEFAULT_NIGHT_START_HOUR,
    night_end_hour: int = DEFAULT_NIGHT_END_HOUR,
    turns_db_path: str | Path | None = None,
    idle_seconds_fn: Callable[[], float | None] | None = None,
) -> SleepScheduleDecision:
    """Decide with 0 LLM calls whether Biological Sleep is eligible to run right now."""
    utc_dt = _utc_now(now_utc)
    now_epoch = utc_dt.timestamp()
    try:
        local_dt = utc_dt.astimezone(ZoneInfo(timezone_name or "UTC"))
    except Exception:
        local_dt = utc_dt
    local_hour = local_dt.hour

    raw_last = get_meta(turns_con, _META_LAST_SLEEP_TS)
    hours_since_last: float | None = None
    if raw_last is not None:
        try:
            hours_since_last = max(0.0, (now_epoch - float(raw_last)) / 3600.0)
        except ValueError:
            hours_since_last = None

    idle_s = get_host_idle_seconds(
        turns_db_path=turns_db_path,
        now_epoch=now_epoch,
        idle_seconds_fn=idle_seconds_fn,
    )

    if force:
        return SleepScheduleDecision(
            eligible=True,
            reason="forced",
            hours_since_last=hours_since_last,
            host_idle_seconds=idle_s,
            local_hour=local_hour,
        )

    if hours_since_last is not None and hours_since_last < float(min_interval_hours):
        return SleepScheduleDecision(
            eligible=False,
            reason="too_soon",
            hours_since_last=hours_since_last,
            host_idle_seconds=idle_s,
            local_hour=local_hour,
        )

    if hours_since_last is None or hours_since_last >= float(max_interval_hours):
        return SleepScheduleDecision(
            eligible=True,
            reason="ceiling_reached",
            hours_since_last=hours_since_last,
            host_idle_seconds=idle_s,
            local_hour=local_hour,
        )

    if idle_s is not None and idle_s >= float(idle_threshold_seconds):
        return SleepScheduleDecision(
            eligible=True,
            reason="quiet_host_idle",
            hours_since_last=hours_since_last,
            host_idle_seconds=idle_s,
            local_hour=local_hour,
        )

    if _in_local_hour_window(local_hour, night_start_hour, night_end_hour):
        return SleepScheduleDecision(
            eligible=True,
            reason="quiet_night_hours",
            hours_since_last=hours_since_last,
            host_idle_seconds=idle_s,
            local_hour=local_hour,
        )

    return SleepScheduleDecision(
        eligible=False,
        reason="waiting_for_quiet_window",
        hours_since_last=hours_since_last,
        host_idle_seconds=idle_s,
        local_hour=local_hour,
    )


def _parse_iso_epoch(raw: str, fallback: float = 0.0) -> float:
    cleaned = (raw or "").strip()
    if not cleaned:
        return fallback
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(cleaned)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.timestamp()
    except ValueError:
        return fallback


def _mean_unit_vector(vectors: list[list[float]]) -> list[float]:
    valid = [v for v in vectors if v]
    if not valid:
        return []
    dim = len(valid[0])
    acc = [0.0] * dim
    count = 0
    for vec in valid:
        if len(vec) != dim:
            continue
        for idx, val in enumerate(vec):
            acc[idx] += float(val)
        count += 1
    if count == 0:
        return []
    return list(l2_normalize([v / count for v in acc]))


def _embed_text_or_fallback(
    text: str,
    *,
    embedding_client: EmbeddingClient | None,
    fallback_vectors: list[list[float]],
) -> list[float]:
    if embedding_client is not None:
        try:
            res = embedding_client.embed(
                EmbedInput(
                    parts=(EmbedPart(kind="text", text=text),),
                    task_type="RETRIEVAL_DOCUMENT",
                )
            )
            if res and res.vector:
                return list(l2_normalize(list(res.vector)))
        except Exception:
            pass
    return _mean_unit_vector(fallback_vectors)


def _cluster_stm_rows_for_scope(rows: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Connected-component clustering inside ONE `owner_scope` partition.

    Links `(a, b)` when:
    - `cosine(a, b) >= 0.78`, OR
    - `por-` Temporal Adjacency: `b.prev_stm_id == a.stm_id` (or reverse) AND
      `0 <= delta_seconds <= 600` AND `cosine(a, b) >= 0.55` AND
      `max(a.salience, b.salience) >= 0.60`.
    """
    n = len(rows)
    if n == 0:
        return []

    vectors: list[list[float]] = []
    epochs: list[float] = []
    for row in rows:
        blob = row.get("embedding") or row.get("vector")
        vec = list(unpack_f32_vector(blob)) if blob else []
        vectors.append(vec)
        ts_val = row.get("created_at")
        if ts_val is not None:
            epochs.append(float(ts_val))
        else:
            epochs.append(_parse_iso_epoch(str(row.get("created_at_utc") or "")))

    adj: list[list[int]] = [[] for _ in range(n)]
    for i in range(n):
        vi = vectors[i]
        if not vi:
            continue
        id_i = str(rows[i].get("stm_id") or rows[i].get("id") or "")
        prev_i = str(rows[i].get("prev_stm_id") or "")
        sal_i = float(rows[i].get("salience") or 0.0)
        for j in range(i + 1, n):
            vj = vectors[j]
            if not vj or len(vj) != len(vi):
                continue
            sim = cosine_similarity_unit(vi, vj)
            linked = sim >= NREM_SEMANTIC_COSINE
            if not linked:
                id_j = str(rows[j].get("stm_id") or rows[j].get("id") or "")
                prev_j = str(rows[j].get("prev_stm_id") or "")
                sal_j = float(rows[j].get("salience") or 0.0)
                is_por = False
                if prev_j and prev_j == id_i:
                    delta = epochs[j] - epochs[i]
                    is_por = 0.0 <= delta <= NREM_POR_MAX_DELTA_SECONDS
                elif prev_i and prev_i == id_j:
                    delta = epochs[i] - epochs[j]
                    is_por = 0.0 <= delta <= NREM_POR_MAX_DELTA_SECONDS
                if is_por and sim >= NREM_POR_MIN_COSINE and max(sal_i, sal_j) >= NREM_POR_MIN_SALIENCE:
                    linked = True
            if linked:
                adj[i].append(j)
                adj[j].append(i)

    visited = [False] * n
    components: list[list[dict[str, Any]]] = []
    for start in range(n):
        if visited[start]:
            continue
        q: deque[int] = deque([start])
        visited[start] = True
        idxs: list[int] = []
        while q:
            cur = q.popleft()
            idxs.append(cur)
            for nxt in adj[cur]:
                if not visited[nxt]:
                    visited[nxt] = True
                    q.append(nxt)
        idxs.sort()
        comp_rows = [rows[k] for k in idxs]
        if len(comp_rows) > NREM_MAX_CLUSTER_SIZE:
            # Keep highest-salience items, re-ordered chronologically.
            comp_rows = sorted(
                comp_rows,
                key=lambda r: float(r.get("salience") or 0.0),
                reverse=True,
            )[:NREM_MAX_CLUSTER_SIZE]
            comp_rows.sort(key=lambda r: str(r.get("created_at_utc") or ""))
        components.append(comp_rows)

    # Prioritize multi-node & high-salience clusters first.
    components.sort(
        key=lambda c: (
            len(c) > 1,
            sum(float(r.get("salience") or 0.0) for r in c) / max(1, len(c)),
            len(c),
        ),
        reverse=True,
    )
    return components


def _prune_decayed_stm(
    vectors_con: sqlite3.Connection,
    *,
    now_utc: dt.datetime,
    ttl_days: int = STM_PRUNE_AGE_DAYS,
    consolidated_days: int = STM_PRUNE_CONSOLIDATED_DAYS,
    low_salience_floor: float = STM_PRUNE_LOW_SALIENCE,
) -> int:
    """Deterministic 0-LLM-call STM pruning inside `memory_vectors.sqlite` ONLY.

    NEVER touches `turns.sqlite`.
    """
    cutoff_old = (_utc_now(now_utc) - dt.timedelta(days=max(1, int(ttl_days)))).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    cutoff_cons = (_utc_now(now_utc) - dt.timedelta(days=max(1, int(consolidated_days)))).strftime(
        "%Y-%m-%dT%H:%M:%SZ"
    )
    cols = {
        str(r["name"])
        for r in vectors_con.execute("PRAGMA table_info(stm_memories)").fetchall()
    }
    has_consolidated = "consolidated" in cols

    vectors_con.execute("BEGIN IMMEDIATE")
    try:
        if has_consolidated:
            cur = vectors_con.execute(
                "DELETE FROM stm_memories "
                "WHERE created_at_utc < ? "
                "   OR (consolidated = 1 AND created_at_utc < ? AND salience < ?)",
                (cutoff_old, cutoff_cons, float(low_salience_floor)),
            )
        else:
            cur = vectors_con.execute(
                "DELETE FROM stm_memories WHERE created_at_utc < ?",
                (cutoff_old,),
            )
        vectors_con.execute("COMMIT")
        return int(cur.rowcount)
    except Exception:
        if vectors_con.in_transaction:
            vectors_con.execute("ROLLBACK")
        raise


def _scope_visibility(owner_scope: str, primary_username: str) -> str:
    norm = (owner_scope or "").strip().lower()
    if norm == "external":
        return "external"
    if norm == (primary_username or "host").strip().lower():
        return "primary"
    return "guest_only"


_NREM_SYSTEM_SUFFIX = (
    "\n\n=== BIOLOGICAL SLEEP — STAGE 1 NREM CONSOLIDATION (VECTOR STORE ONLY) ===\n"
    "You are consolidating a single owner-scoped cluster of short-term memory traces "
    "into `memory_vectors.sqlite` ONLY. You are NOT editing Tier 1 shelf files or Tier 2 "
    "JSON library files.\n"
    "Choose ONE action:\n"
    "- `PROMOTE_SEMANTIC`: Durable distilled fact/pattern worth storing as semantic LTM.\n"
    "- `PROMOTE_EPISODIC`: Distinct dated lived event worth keeping as episodic LTM.\n"
    "- `REINFORCE_OR_LINK`: Existing LTM neighbor already captures this; reinforce/link it.\n"
    "- `LET_DECAY`: Ephemeral chatter with no lasting value; let it decay cleanly.\n"
    "And choose `relation_to_existing` relative to the listed LTM neighbors:\n"
    "- `SUPERSEDE`: The new memory clearly replaces an outdated factual LTM row (`target_ltm_id`).\n"
    "- `LINK_CONTRADICTION`: Genuine disagreement or tension; KEEP BOTH dated rows active and "
    "link them with `contradicts` (`target_ltm_id`). NEVER flatten real contradictions.\n"
    "- `KEEP_AS_IS`: Independent memory (no supersede or contradiction).\n\n"
    "Reply ONLY with a single valid JSON object:\n"
    '{"action": "PROMOTE_SEMANTIC|PROMOTE_EPISODIC|REINFORCE_OR_LINK|LET_DECAY", '
    '"relation_to_existing": "SUPERSEDE|LINK_CONTRADICTION|KEEP_AS_IS", '
    '"target_ltm_id": "", "summary_text": "...", "confidence": 0.8, "reason": "..."}'
)


def _run_nrem_consolidation(
    *,
    vectors_con: sqlite3.Connection,
    llm: LLMClient,
    tier: Any,
    shelf_text: str,
    clock_block: str,
    primary_username: str,
    embedding_client: EmbeddingClient | None,
    stats_dir: str | Path | None,
    switches_dir: str | Path | None,
    logs_dir: str | Path | None,
    now_utc: dt.datetime,
) -> NremConsolidationResult:
    """Stage 1 Per-Scope NREM consolidation into `memory_vectors.sqlite` ONLY."""
    _assert_dream_policy()

    budget = check_workload_budget(
        "dream_nrem",
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        now_utc=now_utc,
    )
    if not budget.allowed:
        return NremConsolidationResult(
            ran=False,
            reason=f"budget_halted:{budget.reason}",
            scopes_processed=(),
            clusters_evaluated=0,
            ltm_promoted=0,
            ltm_reinforced=0,
            ltm_superseded=0,
            contradictions_linked=0,
            stm_pruned=0,
            llm_calls=0,
            prompt_tokens=0,
            completion_tokens=0,
        )

    stm_cols = {
        str(r["name"])
        for r in vectors_con.execute("PRAGMA table_info(stm_memories)").fetchall()
    }
    has_consolidated = "consolidated" in stm_cols
    where_clause = "WHERE consolidated = 0" if has_consolidated else ""
    scope_rows = vectors_con.execute(
        f"SELECT DISTINCT owner_scope FROM stm_memories {where_clause} ORDER BY owner_scope ASC"
    ).fetchall()
    scopes = [
        str(r["owner_scope"] or "").strip().lower()
        for r in scope_rows
        if str(r["owner_scope"] or "").strip()
    ]

    scopes_processed: list[str] = []
    clusters_evaluated = 0
    ltm_promoted = 0
    ltm_reinforced = 0
    ltm_superseded = 0
    supersede_links_upserted = 0
    contradictions_linked = 0
    llm_calls = 0
    total_pt = 0
    total_ct = 0

    # Morgana's invariant: model intent, parser acceptance, and database write are
    # three separate facts and MUST NEVER be collapsed into a single counter.
    # Zero private memory excerpts are retained here — operation tokens, counts,
    # and redacted structural metadata/hashes only.
    model_ops_actions: dict[str, int] = {
        "PROMOTE_SEMANTIC": 0,
        "PROMOTE_EPISODIC": 0,
        "REINFORCE_OR_LINK": 0,
        "LET_DECAY": 0,
        "UNKNOWN_ACTION": 0,
    }
    model_ops_relations: dict[str, int] = {
        "SUPERSEDE": 0,
        "LINK_CONTRADICTION": 0,
        "KEEP_AS_IS": 0,
        "UNKNOWN_RELATION": 0,
    }
    parser_stats: dict[str, int] = {
        "json_parsed": 0,
        "json_parse_failed": 0,
        "action_accepted": 0,
        "action_rejected_unknown": 0,
        "relation_accepted": 0,
        "relation_rejected_unknown": 0,
        "target_id_valid": 0,
        "target_id_missing_or_unmatched": 0,
        "summary_empty_rejected": 0,
        "relation_dropped_non_promote": 0,
        "relation_dropped_no_target": 0,
    }
    redacted_samples: list[dict[str, Any]] = []
    raw_audit_clusters: list[dict[str, Any]] = []
    verified_writes: dict[str, int] = {
        "ltm_created_verified": 0,
        "ltm_superseded_verified": 0,
        "verification_failures": 0,
        "independent_connection_checks": 0,
        "fallback_connection_checks": 0,
    }

    sys_prompt = shelf_text + clock_block + _NREM_SYSTEM_SUFFIX + RETRIEVED_RECORDS_CLOCK_CLAUSE

    for scope in scopes:
        if clusters_evaluated >= NREM_MAX_CLUSTERS_PER_RUN:
            break
        sql = (
            "SELECT * FROM stm_memories WHERE owner_scope = ? "
            + ("AND consolidated = 0 " if has_consolidated else "")
            + "ORDER BY created_at_utc ASC, rowid ASC"
        )
        raw_rows = [dict(r) for r in vectors_con.execute(sql, (scope,)).fetchall()]
        if not raw_rows:
            continue
        scopes_processed.append(scope)
        clusters = _cluster_stm_rows_for_scope(raw_rows)

        for cluster in clusters:
            if clusters_evaluated >= NREM_MAX_CLUSTERS_PER_RUN:
                break
            bcheck = check_workload_budget(
                "dream_nrem",
                stats_dir=stats_dir,
                switches_dir=switches_dir,
                now_utc=now_utc,
            )
            if not bcheck.allowed:
                break

            cluster_vecs = [
                list(unpack_f32_vector(r.get("embedding") or r.get("vector")))
                for r in cluster
                if (r.get("embedding") or r.get("vector"))
            ]
            centroid = _mean_unit_vector(cluster_vecs)
            neighbors: list[dict[str, Any]] = []
            if centroid:
                allowed_vis = (
                    ("external",)
                    if scope == "external"
                    else (
                        ("primary", "shared")
                        if scope == primary_username
                        else ("guest_only",)
                    )
                )
                neighbors = query_visible_ltm(
                    vectors_con,
                    centroid,
                    owner_scope=scope,
                    allowed_visibilities=allowed_vis,
                    limit=4,
                )

            cluster_lines = [
                f"- [{r.get('stm_id') or r.get('id')} | {r.get('created_at_utc', '')} | salience={float(r.get('salience') or 0.0):.2f}] "
                f"{str(r.get('text') or '').strip()[:400]}"
                for r in cluster
            ]
            neighbor_lines = (
                [
                    f"- [{nb.get('ltm_id') or nb.get('id')} | {nb.get('kind', '')} | {nb.get('created_at_utc', '')} | sim={float(nb.get('similarity') or 0.0):.2f}] "
                    f"{str(nb.get('text') or '').strip()[:300]}"
                    for nb in neighbors
                ]
                if neighbors
                else ["(none)"]
            )
            user_msg = (
                f"owner_scope: {scope}\n"
                f"cluster_size: {len(cluster)}\n\n"
                "=== STM CLUSTER ===\n"
                + "\n".join(cluster_lines)
                + "\n\n=== EXISTING SAME-SCOPE LTM NEIGHBORS ===\n"
                + "\n".join(neighbor_lines)
                + "\n\nRespond with strict JSON."
            )

            res = llm.complete(
                tier,
                system_prompt=sys_prompt,
                messages=[{"role": "user", "content": user_msg}],
                tools=None,
            )
            from companion.memory.cache_telemetry import record_completion_cache_telemetry

            record_completion_cache_telemetry(
                res,
                operation="dream_nrem",
                tier=tier,
                stats_dir=stats_dir,
                now_utc=now_utc,
            )
            llm_calls += 1
            clusters_evaluated += 1
            total_pt += res.prompt_tokens
            total_ct += res.completion_tokens
            record_workload_usage(
                "dream_nrem",
                input_tokens=res.prompt_tokens,
                output_tokens=res.completion_tokens,
                stats_dir=stats_dir,
                logs_dir=logs_dir,
                now_utc=now_utc,
            )

            raw_content = str(res.content or "")
            resp_hash = hashlib.sha256(raw_content.encode("utf-8")).hexdigest()[:16]
            obj = _extract_json_object(raw_content)
            if obj is None:
                parser_stats["json_parse_failed"] += 1
                sample_fail = {
                    "cluster_index": clusters_evaluated,
                    "owner_scope": scope,
                    "response_sha256_prefix": resp_hash,
                    "json_keys": [],
                    "raw_action": "",
                    "raw_relation": "",
                    "target_ltm_id_present": False,
                    "target_ltm_id_matched": False,
                    "summary_chars": 0,
                    "parser_verdict": "json_parse_failed",
                    "drop_reason": "json_parse_failed",
                    "db_write_effect": "none",
                }
                redacted_samples.append(sample_fail)
                raw_audit_clusters.append(
                    {**sample_fail, "raw_response": raw_content[:NREM_RAW_AUDIT_MAX_RAW_CHARS]}
                )
                continue

            parser_stats["json_parsed"] += 1
            raw_action = str(obj.get("action") or "LET_DECAY").strip().upper()
            if raw_action in _VALID_NREM_ACTIONS:
                model_ops_actions[raw_action] += 1
                parser_stats["action_accepted"] += 1
                action = raw_action
            else:
                model_ops_actions["UNKNOWN_ACTION"] += 1
                parser_stats["action_rejected_unknown"] += 1
                action = "LET_DECAY"

            raw_relation = str(obj.get("relation_to_existing") or "KEEP_AS_IS").strip().upper()
            if raw_relation in _VALID_NREM_RELATIONS:
                model_ops_relations[raw_relation] += 1
                parser_stats["relation_accepted"] += 1
                relation = raw_relation
            else:
                model_ops_relations["UNKNOWN_RELATION"] += 1
                parser_stats["relation_rejected_unknown"] += 1
                relation = "KEEP_AS_IS"

            raw_target_ltm_id = str(obj.get("target_ltm_id") or "").strip()
            valid_neighbor_ids = {
                str(nb.get("ltm_id") or nb.get("id") or "") for nb in neighbors
            }
            target_matched = bool(raw_target_ltm_id and raw_target_ltm_id in valid_neighbor_ids)
            if raw_target_ltm_id:
                if target_matched:
                    parser_stats["target_id_valid"] += 1
                    target_ltm_id = raw_target_ltm_id
                else:
                    parser_stats["target_id_missing_or_unmatched"] += 1
                    target_ltm_id = ""
            else:
                target_ltm_id = ""
            summary_text = str(obj.get("summary_text") or "").strip()
            confidence = max(0.0, min(1.0, float(obj.get("confidence") or 0.7)))

            # Force strict scope/visibility/kind invariants for external memories!
            visibility = _scope_visibility(scope, primary_username)
            if scope == "external":
                ltm_kind = "external_source"
                visibility = "external"
            elif action == "PROMOTE_EPISODIC":
                ltm_kind = "episodic"
            else:
                ltm_kind = "semantic"

            utc_times = sorted(
                str(r.get("created_at_utc") or "")
                for r in cluster
                if str(r.get("created_at_utc") or "")
            )
            utc_window = (
                f"{utc_times[0]}..{utc_times[-1]}"
                if utc_times
                else now_utc.strftime("%Y-%m-%dT%H:%M:%SZ")
            )
            header = build_artifact_header(
                producer_pass="dream_nrem",
                chip_id=res.chip_id or getattr(tier, "chip_id", "cheap"),
                model=res.model or getattr(tier, "model", ""),
                endpoint=res.endpoint or getattr(tier, "endpoint", ""),
                temperature=float(getattr(tier, "temperature", 0.7)),
                audience="internal_memory",
                purpose="nrem_consolidation",
                utc_window=utc_window,
                now_utc=now_utc,
            )

            parser_verdict = "accepted"
            drop_reason = ""
            db_write_effect = "none"

            if action in ("PROMOTE_SEMANTIC", "PROMOTE_EPISODIC") and summary_text:
                vec = _embed_text_or_fallback(
                    summary_text,
                    embedding_client=embedding_client,
                    fallback_vectors=cluster_vecs,
                )
                new_ltm_id = f"ltm_{uuid.uuid4().hex[:12]}"
                insert_ltm_memory(
                    vectors_con,
                    ltm_id=new_ltm_id,
                    owner_scope=scope,
                    visibility=visibility,
                    kind=ltm_kind,
                    text=summary_text,
                    embedding=vec,
                    salience=max(float(r.get("salience") or 0.5) for r in cluster),
                    confidence=confidence,
                    source_refs=[str(r.get("stm_id") or r.get("id") or "") for r in cluster],
                    producer_json=json.dumps(header, ensure_ascii=False),
                    meta={"artifact_header": header, "reason": str(obj.get("reason") or "")},
                    now_utc=now_utc,
                )
                ltm_promoted += 1
                db_write_effect = f"promoted_{ltm_kind}"
                ins_check = verify_sqlite_row_persisted(
                    writer_con=vectors_con,
                    table="ltm_memories",
                    id_col="id",
                    row_id=new_ltm_id,
                    expected_status="active",
                    expected_text=summary_text,
                    now_utc=now_utc,
                )
                if ins_check.get("independent_connection"):
                    verified_writes["independent_connection_checks"] += 1
                else:
                    verified_writes["fallback_connection_checks"] += 1
                if ins_check.get("verified"):
                    verified_writes["ltm_created_verified"] += 1
                else:
                    verified_writes["verification_failures"] += 1
                    record_typed_write_failure(
                        engine="dream_nrem",
                        operation="insert_ltm_memory",
                        target_label=f"ltm_memories:{new_ltm_id}",
                        failure_class=str(ins_check.get("verdict") or "verifier_unreadable"),
                        error_code=str(ins_check.get("error_code") or "sqlite_verify_failed"),
                        stats_dir=stats_dir,
                        logs_dir=logs_dir,
                        now_utc=now_utc,
                    )

                if relation == "SUPERSEDE":
                    if target_ltm_id:
                        sup_ok = supersede_ltm_memory(
                            vectors_con,
                            old_ltm_id=target_ltm_id,
                            new_ltm_id=new_ltm_id,
                            now_utc=now_utc,
                        )
                        upsert_ltm_link(
                            vectors_con,
                            source_ltm_id=new_ltm_id,
                            target_ltm_id=target_ltm_id,
                            link_type="supersedes",
                            weight=1.0,
                            created_by="dream_nrem",
                            now_utc=now_utc,
                        )
                        supersede_links_upserted += 1
                        if sup_ok:
                            ltm_superseded += 1
                            db_write_effect = f"{db_write_effect}+superseded+link_supersedes"
                            sup_check = verify_sqlite_row_persisted(
                                writer_con=vectors_con,
                                table="ltm_memories",
                                id_col="id",
                                row_id=target_ltm_id,
                                expected_status="superseded",
                                expected_superseded_by=new_ltm_id,
                                now_utc=now_utc,
                            )
                            if sup_check.get("independent_connection"):
                                verified_writes["independent_connection_checks"] += 1
                            else:
                                verified_writes["fallback_connection_checks"] += 1
                            if sup_check.get("verified"):
                                verified_writes["ltm_superseded_verified"] += 1
                            else:
                                verified_writes["verification_failures"] += 1
                                record_typed_write_failure(
                                    engine="dream_nrem",
                                    operation="supersede_ltm_memory",
                                    target_label=f"ltm_memories:{target_ltm_id}",
                                    failure_class=str(
                                        sup_check.get("verdict") or "verifier_unreadable"
                                    ),
                                    error_code=str(
                                        sup_check.get("error_code") or "sqlite_verify_failed"
                                    ),
                                    stats_dir=stats_dir,
                                    logs_dir=logs_dir,
                                    now_utc=now_utc,
                                )
                        else:
                            drop_reason = "supersede_target_not_updated"
                            db_write_effect = f"{db_write_effect}+link_supersedes_only"
                    else:
                        parser_stats["relation_dropped_no_target"] += 1
                        drop_reason = (
                            "target_ltm_id_unmatched"
                            if raw_target_ltm_id
                            else "target_ltm_id_missing"
                        )
                elif relation == "LINK_CONTRADICTION":
                    if target_ltm_id:
                        # Keep BOTH dated LTM rows active; link with `contradicts`!
                        upsert_ltm_link(
                            vectors_con,
                            source_ltm_id=new_ltm_id,
                            target_ltm_id=target_ltm_id,
                            link_type="contradicts",
                            weight=confidence,
                            created_by="dream_nrem",
                            now_utc=now_utc,
                        )
                        contradictions_linked += 1
                        db_write_effect = f"{db_write_effect}+link_contradicts"
                    else:
                        parser_stats["relation_dropped_no_target"] += 1
                        drop_reason = (
                            "target_ltm_id_unmatched"
                            if raw_target_ltm_id
                            else "target_ltm_id_missing"
                        )

            elif action in ("PROMOTE_SEMANTIC", "PROMOTE_EPISODIC") and not summary_text:
                parser_stats["summary_empty_rejected"] += 1
                parser_verdict = "rejected"
                drop_reason = "summary_text_empty"

            elif action == "REINFORCE_OR_LINK":
                if relation in ("SUPERSEDE", "LINK_CONTRADICTION"):
                    parser_stats["relation_dropped_non_promote"] += 1
                    drop_reason = f"relation_{relation.lower()}_ignored_on_reinforce"
                if target_ltm_id:
                    vectors_con.execute("BEGIN IMMEDIATE")
                    try:
                        vectors_con.execute(
                            "UPDATE ltm_memories SET recall_count = COALESCE(recall_count, 0) + 1 "
                            "WHERE id = ? OR ltm_id = ?",
                            (target_ltm_id, target_ltm_id),
                        )
                        vectors_con.execute("COMMIT")
                    except Exception:
                        if vectors_con.in_transaction:
                            vectors_con.execute("ROLLBACK")
                        raise
                    ltm_reinforced += 1
                    db_write_effect = "reinforced_recall_count"
                else:
                    parser_verdict = "rejected"
                    drop_reason = (
                        "target_ltm_id_unmatched"
                        if raw_target_ltm_id
                        else "target_ltm_id_missing"
                    )
            else:
                if relation in ("SUPERSEDE", "LINK_CONTRADICTION"):
                    parser_stats["relation_dropped_non_promote"] += 1
                    drop_reason = f"relation_{relation.lower()}_ignored_on_{action.lower()}"
                elif raw_action not in _VALID_NREM_ACTIONS:
                    parser_verdict = "rejected_unknown_action"
                    drop_reason = "unknown_action_coerced_to_let_decay"

            sample_ok = {
                "cluster_index": clusters_evaluated,
                "owner_scope": scope,
                "response_sha256_prefix": resp_hash,
                "json_keys": sorted(str(k) for k in obj.keys()),
                "raw_action": raw_action,
                "raw_relation": raw_relation,
                "target_ltm_id_present": bool(raw_target_ltm_id),
                "target_ltm_id_matched": target_matched,
                "summary_chars": len(summary_text),
                "parser_verdict": parser_verdict,
                "drop_reason": drop_reason,
                "db_write_effect": db_write_effect,
            }
            redacted_samples.append(sample_ok)
            raw_audit_clusters.append(
                {**sample_ok, "raw_response": raw_content[:NREM_RAW_AUDIT_MAX_RAW_CHARS]}
            )

            if has_consolidated:
                stm_ids = [
                    str(r.get("stm_id") or r.get("id") or "")
                    for r in cluster
                    if (r.get("stm_id") or r.get("id"))
                ]
                if stm_ids:
                    placeholders = ",".join("?" for _ in stm_ids)
                    vectors_con.execute("BEGIN IMMEDIATE")
                    try:
                        vectors_con.execute(
                            f"UPDATE stm_memories SET consolidated = 1 "
                            f"WHERE stm_id IN ({placeholders}) OR id IN ({placeholders})",
                            [*stm_ids, *stm_ids],
                        )
                        vectors_con.execute("COMMIT")
                    except Exception:
                        if vectors_con.in_transaction:
                            vectors_con.execute("ROLLBACK")
                        raise

    stm_pruned = _prune_decayed_stm(vectors_con, now_utc=now_utc)
    links_upserted_total = supersede_links_upserted + contradictions_linked
    observability: dict[str, Any] = {
        "model_ops": {
            "actions": model_ops_actions,
            "relations": model_ops_relations,
        },
        "parser_stats": parser_stats,
        "db_writes": {
            "ltm_created": ltm_promoted,
            "ltm_reinforced": ltm_reinforced,
            "ltm_superseded": ltm_superseded,
            "supersede_links_upserted": supersede_links_upserted,
            "contradiction_links_upserted": contradictions_linked,
            "links_upserted_total": links_upserted_total,
            "stm_pruned": stm_pruned,
        },
        "verified_writes": verified_writes,
        "redacted_samples": redacted_samples,
    }

    run_rec = record_consolidation_run(
        vectors_con,
        stage="nrem",
        scopes=scopes_processed,
        clusters_evaluated=clusters_evaluated,
        promoted_count=ltm_promoted,
        reinforced_count=ltm_reinforced,
        superseded_count=ltm_superseded,
        links_upserted=links_upserted_total,
        contradictions_linked=contradictions_linked,
        stm_pruned=stm_pruned,
        meta={
            "chip_id": getattr(tier, "chip_id", "cheap"),
            "model": getattr(tier, "model", ""),
            "llm_calls": llm_calls,
            "clusters_evaluated": clusters_evaluated,
            "promoted_count": ltm_promoted,
            "contradictions_linked": contradictions_linked,
            "stm_pruned": stm_pruned,
            "observability": observability,
        },
        now_utc=now_utc,
    )
    _write_nrem_raw_audit_record(
        run_id=str(run_rec.get("run_id") or ""),
        chip_id=getattr(tier, "chip_id", "cheap"),
        model=getattr(tier, "model", ""),
        model_ops=observability["model_ops"],
        parser_stats=observability["parser_stats"],
        db_writes=observability["db_writes"],
        clusters=raw_audit_clusters,
        logs_dir=logs_dir,
        now_utc=now_utc,
    )
    log_companion_event(
        category="dream",
        level="info",
        message=(
            f"NREM observability (clusters={clusters_evaluated}): "
            f"model_ops={model_ops_actions}/{model_ops_relations}; "
            f"db_writes=created:{ltm_promoted},reinf:{ltm_reinforced},"
            f"sup:{ltm_superseded},links:{links_upserted_total},pruned:{stm_pruned}"
        ),
        detail=observability,
        logs_dir=logs_dir,
        now_utc=now_utc,
    )

    return NremConsolidationResult(
        ran=True,
        reason="completed" if clusters_evaluated > 0 or stm_pruned > 0 else "nothing_to_consolidate",
        scopes_processed=tuple(scopes_processed),
        clusters_evaluated=clusters_evaluated,
        ltm_promoted=ltm_promoted,
        ltm_reinforced=ltm_reinforced,
        ltm_superseded=ltm_superseded,
        contradictions_linked=contradictions_linked,
        stm_pruned=stm_pruned,
        llm_calls=llm_calls,
        prompt_tokens=total_pt,
        completion_tokens=total_ct,
        observability=observability,
    )


_REM_NO_VELVET_CAPE_SUFFIX = (
    "\n\n=== BIOLOGICAL SLEEP — STAGE 2 REM SYNTHESIS (NO VELVET CAPE) ===\n"
    "You are running an optional overnight REM cross-connection pass over recent primary turns "
    "paired with a few distant weak-associate long-term memories (cosine band 0.40..0.68).\n"
    "Hard Rules ('No Velvet Cape' & Waking Endorsement):\n"
    "1. **Explicit permission to return nothing:** Returning `{\"status\": \"nothing_surfaced\", "
    "\"reason\": \"...\"}` is a complete, honest, respected outcome. Zero length quotas, zero "
    "mandatory poetic framing, zero velvet cape.\n"
    "2. **Quarantine only:** Anything you surface goes ONLY into `data/dreams/` awaiting your "
    "own waking endorsement—it will NEVER overwrite your library or carryover automatically.\n"
    "3. **At most 1 to 3 concrete candidates:** Surface something only if a real cross-domain "
    "connection, unresolved tension, or quiet question actually sparked.\n\n"
    "Respond ONLY with a single valid JSON object:\n"
    '- Nothing surfaced: {"status": "nothing_surfaced", "reason": "brief honest 1-sentence reason"}\n'
    '- Candidates: {"status": "candidates", "candidates": [{"title": "...", "synthesis": "...", '
    '"suggested_destination": "carryover|threads|questions|interests|positions|none", '
    '"supporting_ltm_ids": ["..."], "supporting_turn_ids": ["..."], "rationale": "..."}]}'
)


def _select_weak_associates(
    vectors_con: sqlite3.Connection,
    query_vec: list[float],
    *,
    primary_username: str,
    rejected_vectors: list[list[float]],
    limit: int = REM_MAX_WEAK_ASSOCIATES,
) -> list[dict[str, Any]]:
    """Select up to `limit` primary-visible LTM nodes in the creative cosine band `[0.40, 0.68]`."""
    if not query_vec:
        return []
    rows = vectors_con.execute(
        "SELECT ltm_id, id, owner_scope, visibility, kind, text, embedding, created_at_utc "
        "FROM ltm_memories "
        "WHERE status = 'active' "
        "  AND ((owner_scope = ? AND visibility IN ('primary', 'shared')) "
        "       OR (owner_scope = 'external' AND visibility = 'external'))",
        (primary_username,),
    ).fetchall()

    band_hits: list[tuple[float, dict[str, Any]]] = []
    for row in rows:
        blob = row["embedding"]
        if not blob:
            continue
        vec = list(unpack_f32_vector(blob))
        if len(vec) != len(query_vec):
            continue
        sim = cosine_similarity_unit(query_vec, vec)
        if not (REM_CREATIVE_COSINE_LOW <= sim <= REM_CREATIVE_COSINE_HIGH):
            continue
        if any(
            len(rv) == len(vec) and cosine_similarity_unit(vec, rv) >= REM_DEDUPE_COSINE_THRESHOLD
            for rv in rejected_vectors
        ):
            continue
        item = dict(row)
        item["similarity"] = sim
        # Prefer center of the creative band (~0.54).
        band_hits.append((abs(sim - 0.54), item))

    band_hits.sort(key=lambda pair: pair[0])
    return [item for _dist, item in band_hits[: max(1, int(limit))]]


def _collect_rem_dedupe_vectors(
    vectors_con: sqlite3.Connection,
    *,
    primary_username: str,
    dreams_dir: str | Path | None,
    vectors_db_path: str | Path | None,
    now_utc: dt.datetime,
) -> list[list[float]]:
    """Collect unit vectors for anti-loop suppression (`>= 0.82` cosine).

    Sources:
    1. Active `threads` / `questions` LTM rows in `memory_vectors.sqlite`.
    2. Last 30 quarantined/historical dream candidates in `data/dreams/`.
    3. `vector_meta["rejected_dream_vectors"]`.
    """
    pool: list[list[float]] = []

    rows = vectors_con.execute(
        "SELECT embedding FROM ltm_memories "
        "WHERE status = 'active' "
        "  AND owner_scope = ? "
        "  AND (kind IN ('thread_pointer', 'question_pointer', 'threads', 'questions') "
        "       OR source_block_id IN ('threads', 'questions') "
        "       OR block_id IN ('threads', 'questions'))",
        (primary_username,),
    ).fetchall()
    for row in rows:
        if row["embedding"]:
            vec = list(unpack_f32_vector(row["embedding"]))
            if vec:
                pool.append(vec)

    recent_dreams = list_dream_candidates(
        status="all",
        dreams_dir=dreams_dir,
        now_utc=now_utc,
        limit=REM_RECENT_CANDIDATES_WINDOW,
        include_embedding=True,
    )
    for drm in recent_dreams:
        vec = decode_vector_b64(str(drm.get("embedding_b64") or ""))
        if vec:
            pool.append(vec)

    pool.extend(load_rejected_dream_vectors(vectors_db_path=vectors_db_path))
    return pool


def _run_rem_synthesis(
    *,
    turns_con: sqlite3.Connection,
    vectors_con: sqlite3.Connection,
    llm: LLMClient,
    tier: Any,
    shelf_text: str,
    clock_block: str,
    primary_username: str,
    embedding_client: EmbeddingClient | None,
    dreams_dir: str | Path | None,
    vectors_db_path: str | Path | None,
    stats_dir: str | Path | None,
    switches_dir: str | Path | None,
    logs_dir: str | Path | None,
    force: bool,
    now_utc: dt.datetime,
) -> RemSynthesisResult:
    """Stage 2 REM Synthesis with deterministic UTC window, SHA-256 preflight, & quarantine."""
    _assert_dream_policy()

    budget = check_workload_budget(
        "dream_rem",
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        now_utc=now_utc,
    )
    if not budget.allowed:
        return RemSynthesisResult(
            ran=False,
            reason=f"budget_halted:{budget.reason}",
            candidates_written=(),
            candidates_deduped=0,
            weak_associates_used=0,
            llm_calls=0,
            prompt_tokens=0,
            completion_tokens=0,
        )

    end_utc = _utc_now(now_utc)
    start_utc = end_utc - dt.timedelta(hours=REM_TURN_WINDOW_HOURS)
    recent_turns = list_turns_in_utc_window(
        turns_con,
        start_epoch=start_utc.timestamp(),
        end_epoch=end_utc.timestamp(),
        owner_username=primary_username,
        limit=60,
    )
    if not recent_turns:
        return RemSynthesisResult(
            ran=False,
            reason="no_recent_turns",
            candidates_written=(),
            candidates_deduped=0,
            weak_associates_used=0,
            llm_calls=0,
            prompt_tokens=0,
            completion_tokens=0,
            note="0 primary turns in last 36h UTC window",
        )

    hasher = hashlib.sha256()
    for t in recent_turns:
        hasher.update(
            f"{t.get('turn_id', '')}|{t.get('created_at_utc', '')}|{t.get('content', '')}\n".encode(
                "utf-8"
            )
        )
    window_sig = hasher.hexdigest()
    prior_sig = get_meta(turns_con, _META_LAST_REM_SIG)
    if not force and prior_sig == window_sig:
        return RemSynthesisResult(
            ran=False,
            reason="unchanged_sig",
            candidates_written=(),
            candidates_deduped=0,
            weak_associates_used=0,
            llm_calls=0,
            prompt_tokens=0,
            completion_tokens=0,
            note="recent 36h primary turns unchanged since last REM pass",
        )

    # Build centroid vector of recent primary turns to locate weak associates in [0.40, 0.68].
    recent_turn_ids = [str(t.get("turn_id") or "") for t in recent_turns if t.get("turn_id")]
    turn_vecs: list[list[float]] = []
    if recent_turn_ids:
        placeholders = ",".join("?" for _ in recent_turn_ids)
        vrows = vectors_con.execute(
            f"SELECT embedding FROM stm_memories WHERE owner_scope = ? AND turn_id IN ({placeholders})",
            [primary_username, *recent_turn_ids],
        ).fetchall()
        for r in vrows:
            if r["embedding"]:
                turn_vecs.append(list(unpack_f32_vector(r["embedding"])))

    combined_recent_text = "\n".join(
        f"[{t.get('turn_id', '')} | {t.get('created_at_utc', '')} | {t.get('speaker', '')}] "
        f"{str(t.get('content') or '').strip()[:360]}"
        for t in recent_turns[-24:]
    )
    query_vec = _mean_unit_vector(turn_vecs)
    if not query_vec and embedding_client is not None:
        query_vec = _embed_text_or_fallback(
            combined_recent_text[:2400],
            embedding_client=embedding_client,
            fallback_vectors=[],
        )

    rejected_vecs = load_rejected_dream_vectors(vectors_db_path=vectors_db_path)
    weak_associates = _select_weak_associates(
        vectors_con,
        query_vec,
        primary_username=primary_username,
        rejected_vectors=rejected_vecs,
        limit=REM_MAX_WEAK_ASSOCIATES,
    )

    assoc_lines = (
        [
            f"- [{wa.get('ltm_id') or wa.get('id')} | {wa.get('kind', '')} | {wa.get('created_at_utc', '')} | cos={wa['similarity']:.2f}] "
            f"{str(wa.get('text') or '').strip()[:320]}"
            for wa in weak_associates
        ]
        if weak_associates
        else ["(none in [0.40, 0.68] band)"]
    )

    sys_prompt = shelf_text + clock_block + _REM_NO_VELVET_CAPE_SUFFIX + RETRIEVED_RECORDS_CLOCK_CLAUSE
    utc_window_str = f"{start_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}..{end_utc.strftime('%Y-%m-%dT%H:%M:%SZ')}"
    user_msg = (
        f"utc_window: {utc_window_str}\n\n"
        f"=== RECENT PRIMARY TURNS (MEASURED UTC WINDOW) ===\n{combined_recent_text}\n\n"
        f"=== WEAK-ASSOCIATE LTM NODES (COSINE BAND 0.40..0.68) ===\n"
        + "\n".join(assoc_lines)
        + "\n\nRespond with strict JSON."
    )

    tick_id = make_tick_id("dream_rem", now_utc=end_utc)
    res = llm.complete(
        tier,
        system_prompt=sys_prompt,
        messages=[{"role": "user", "content": user_msg}],
        tools=None,
    )
    from companion.memory.cache_telemetry import record_completion_cache_telemetry

    record_completion_cache_telemetry(
        res,
        operation="dream_rem",
        tier=tier,
        stats_dir=stats_dir,
        now_utc=end_utc,
    )
    record_workload_usage(
        "dream_rem",
        input_tokens=res.prompt_tokens,
        output_tokens=res.completion_tokens,
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        now_utc=end_utc,
    )
    staged = stage_raw_model_output(
        tick_id,
        raw_output=res.content or "",
        source="dream:rem",
        chip_id=res.chip_id,
        model=res.model,
        meta={"utc_window": utc_window_str, "finish_reason": res.finish_reason},
        logs_dir=logs_dir,
        now_utc=end_utc,
    )

    obj = _extract_json_object(res.content or "")
    if obj is None:
        log_apply_failure_with_raw(
            staged_path=staged,
            tick_id=tick_id,
            category="dream",
            message="Stage 2 REM returned unparseable JSON",
            error="invalid json",
            raw_output=res.content or "",
            source="dream:rem",
            chip_id=res.chip_id,
            model=res.model,
            finish_reason=res.finish_reason,
            logs_dir=logs_dir,
            now_utc=end_utc,
        )
        return RemSynthesisResult(
            ran=True,
            reason="parse_error",
            candidates_written=(),
            candidates_deduped=0,
            weak_associates_used=len(weak_associates),
            llm_calls=1,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            note="REM output could not be parsed as JSON",
        )

    retain_pulse_raw_output(
        staged,
        tick_id=tick_id,
        status="ok",
        raw_output=res.content or "",
        source="dream:rem",
        chip_id=res.chip_id,
        model=res.model,
        finish_reason=res.finish_reason,
        meta={"utc_window": utc_window_str},
        logs_dir=logs_dir,
        now_utc=end_utc,
    )

    set_meta(turns_con, _META_LAST_REM_SIG, window_sig)

    status = str(obj.get("status") or "").strip().lower()
    if status == "nothing_surfaced":
        return RemSynthesisResult(
            ran=True,
            reason="nothing_surfaced",
            candidates_written=(),
            candidates_deduped=0,
            weak_associates_used=len(weak_associates),
            llm_calls=1,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            note=str(obj.get("reason") or "Nothing genuinely surfaced.").strip(),
        )

    raw_candidates = obj.get("candidates")
    if not isinstance(raw_candidates, list) or not raw_candidates:
        return RemSynthesisResult(
            ran=True,
            reason="nothing_surfaced",
            candidates_written=(),
            candidates_deduped=0,
            weak_associates_used=len(weak_associates),
            llm_calls=1,
            prompt_tokens=res.prompt_tokens,
            completion_tokens=res.completion_tokens,
            note="0 candidates returned",
        )

    dedupe_pool = _collect_rem_dedupe_vectors(
        vectors_con,
        primary_username=primary_username,
        dreams_dir=dreams_dir,
        vectors_db_path=vectors_db_path,
        now_utc=end_utc,
    )

    header = build_artifact_header(
        producer_pass="dream_rem",
        chip_id=res.chip_id or getattr(tier, "chip_id", "cheap"),
        model=res.model or getattr(tier, "model", ""),
        endpoint=res.endpoint or getattr(tier, "endpoint", ""),
        temperature=float(getattr(tier, "temperature", 0.7)),
        audience="waking_companion_quarantine",
        purpose="rem_synthesis_candidate",
        utc_window=utc_window_str,
        now_utc=end_utc,
    )

    written_ids: list[str] = []
    deduped_count = 0
    for item in raw_candidates[:REM_MAX_CANDIDATES]:
        if not isinstance(item, dict):
            continue
        title = str(item.get("title") or "").strip()
        synthesis = str(item.get("synthesis") or "").strip()
        if not title or not synthesis:
            continue
        cand_vec = _embed_text_or_fallback(
            f"{title}\n{synthesis}",
            embedding_client=embedding_client,
            fallback_vectors=[query_vec] if query_vec else [],
        )
        if cand_vec and any(
            len(dv) == len(cand_vec)
            and cosine_similarity_unit(cand_vec, dv) >= REM_DEDUPE_COSINE_THRESHOLD
            for dv in dedupe_pool
        ):
            deduped_count += 1
            continue

        saved = save_quarantined_dream_candidate(
            title=title,
            synthesis=synthesis,
            suggested_destination=str(item.get("suggested_destination") or "carryover"),
            rationale=str(item.get("rationale") or ""),
            supporting_ltm_ids=item.get("supporting_ltm_ids") or (),
            supporting_turn_ids=item.get("supporting_turn_ids") or (),
            artifact_header=header,
            embedding=cand_vec,
            dreams_dir=dreams_dir,
            now_utc=end_utc,
        )
        written_ids.append(saved["dream_id"])
        if cand_vec:
            dedupe_pool.append(cand_vec)

    final_reason = "candidates_quarantined" if written_ids else "nothing_surfaced"
    note = (
        f"quarantined {len(written_ids)} candidate(s) (deduped {deduped_count})"
        if written_ids
        else f"all {deduped_count} candidate(s) suppressed by >= {REM_DEDUPE_COSINE_THRESHOLD} anti-loop dedupe"
    )
    return RemSynthesisResult(
        ran=True,
        reason=final_reason,
        candidates_written=tuple(written_ids),
        candidates_deduped=deduped_count,
        weak_associates_used=len(weak_associates),
        llm_calls=1,
        prompt_tokens=res.prompt_tokens,
        completion_tokens=res.completion_tokens,
        note=note,
    )


def run_biological_sleep(
    *,
    trigger: str = "pulse",
    chip_override: str | None = None,
    explicit_user_tier: str | None = None,
    allow_premium_background: bool = False,
    force: bool = False,
    min_interval_hours: float = DEFAULT_SLEEP_MIN_HOURS,
    max_interval_hours: float = DEFAULT_SLEEP_MAX_HOURS,
    idle_threshold_seconds: float = DEFAULT_QUIET_IDLE_SECONDS,
    night_start_hour: int = DEFAULT_NIGHT_START_HOUR,
    night_end_hour: int = DEFAULT_NIGHT_END_HOUR,
    client: LLMClient | None = None,
    embedding_client: EmbeddingClient | None = None,
    models_cfg: ModelsConfig | None = None,
    turns_db_path: str | Path | None = None,
    locks_db_path: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    dreams_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
    idle_seconds_fn: Callable[[], float | None] | None = None,
) -> BiologicalSleepResult:
    """Orchestrate Stage 1 Per-Scope NREM Consolidation + Stage 2 REM Synthesis."""
    _assert_dream_policy()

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
    now_utc = _utc_now(clock_fn())
    now_epoch = now_utc.timestamp()

    base_data_dir = infer_data_dir_from_turns_db(turns_db_path)
    effective_vectors = (
        Path(vectors_db_path)
        if vectors_db_path is not None
        else (base_data_dir / "db" / "memory_vectors.sqlite" if base_data_dir is not None else None)
    )
    effective_dreams = (
        Path(dreams_dir)
        if dreams_dir is not None
        else (base_data_dir / "dreams" if base_data_dir is not None else None)
    )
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

    companion_cfg = load_companion_config(companion_cfg_path)
    locks_con = open_locks_db(locks_db_path)
    turns_con = open_turns_db(turns_db_path)
    lock_acquired = False
    try:
        schedule = is_sleep_window_eligible(
            turns_con,
            now_utc=now_utc,
            timezone_name=companion_cfg.timezone,
            force=force,
            min_interval_hours=min_interval_hours,
            max_interval_hours=max_interval_hours,
            idle_threshold_seconds=idle_threshold_seconds,
            night_start_hour=night_start_hour,
            night_end_hour=night_end_hour,
            turns_db_path=turns_db_path,
            idle_seconds_fn=idle_seconds_fn,
        )
        if not schedule.eligible:
            record_decision_event(
                kind="dream",
                trigger=trigger,
                chip_id=tier.chip_id,
                model=tier.model,
                offered_actions=[],
                chosen_actions=[],
                reason=schedule.reason,
                skip_reason=f"sleep window preflight: {schedule.reason}",
                llm_calls=0,
                turns_considered=0,
                stats_dir=effective_stats,
                now_utc=now_utc,
            )
            return BiologicalSleepResult(
                ran=False,
                reason=schedule.reason,
                schedule=schedule,
                nrem=None,
                rem=None,
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                llm_calls=0,
                prompt_tokens=0,
                completion_tokens=0,
            )

        if trigger == "pulse" and (
            has_active_lock_prefix(locks_con, "session:", now=now_epoch)
            or has_active_lock_prefix(locks_con, "reflection:", now=now_epoch)
            or has_active_lock_prefix(locks_con, "diary:", now=now_epoch)
        ):
            return BiologicalSleepResult(
                ran=False,
                reason="busy",
                schedule=schedule,
                nrem=None,
                rem=None,
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                llm_calls=0,
                prompt_tokens=0,
                completion_tokens=0,
            )

        if not arm_once(locks_con, DREAM_LOCK_KEY, now=now_epoch, stale_after_s=900.0):
            return BiologicalSleepResult(
                ran=False,
                reason="busy",
                schedule=schedule,
                nrem=None,
                rem=None,
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                llm_calls=0,
                prompt_tokens=0,
                completion_tokens=0,
            )
        lock_acquired = True

        shelf = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=companion_cfg_path)
        clock_block = build_clock_block(
            now_utc,
            companion_cfg.timezone,
            last_session_ts=None,
            last_overall_ts=None,
        )
        llm = client if client is not None else LLMClient()
        vectors_con = open_vectors_db(effective_vectors)
        try:
            nrem = _run_nrem_consolidation(
                vectors_con=vectors_con,
                llm=llm,
                tier=tier,
                shelf_text=shelf.rendered_text,
                clock_block=clock_block,
                primary_username=companion_cfg.primary_username,
                embedding_client=embedding_client,
                stats_dir=effective_stats,
                switches_dir=effective_switches,
                logs_dir=effective_logs,
                now_utc=now_utc,
            )
            rem = _run_rem_synthesis(
                turns_con=turns_con,
                vectors_con=vectors_con,
                llm=llm,
                tier=tier,
                shelf_text=shelf.rendered_text,
                clock_block=clock_block,
                primary_username=companion_cfg.primary_username,
                embedding_client=embedding_client,
                dreams_dir=effective_dreams,
                vectors_db_path=effective_vectors,
                stats_dir=effective_stats,
                switches_dir=effective_switches,
                logs_dir=effective_logs,
                force=force,
                now_utc=now_utc,
            )
        finally:
            vectors_con.close()

        set_meta(turns_con, _META_LAST_SLEEP_TS, str(now_epoch))

        total_calls = nrem.llm_calls + rem.llm_calls
        total_pt = nrem.prompt_tokens + rem.prompt_tokens
        total_ct = nrem.completion_tokens + rem.completion_tokens
        chosen_actions: list[str] = []
        if nrem.ltm_promoted or nrem.ltm_reinforced or nrem.contradictions_linked:
            chosen_actions.append("nrem_consolidate")
        if rem.candidates_written:
            chosen_actions.append("rem_quarantine")

        final_reason = "completed" if chosen_actions else "quiet_sleep"
        record_decision_event(
            kind="dream",
            trigger=trigger,
            chip_id=tier.chip_id,
            model=tier.model,
            offered_actions=["nrem_consolidate", "rem_quarantine"],
            chosen_actions=chosen_actions,
            reason=final_reason,
            skip_reason=rem.note if not chosen_actions else "",
            llm_calls=total_calls,
            turns_considered=nrem.clusters_evaluated,
            stats_dir=effective_stats,
            now_utc=now_utc,
        )
        log_companion_event(
            category="dream",
            level="info",
            message=(
                f"Biological sleep ({trigger}, {schedule.reason}): "
                f"NREM promoted={nrem.ltm_promoted} contradictions={nrem.contradictions_linked} "
                f"pruned={nrem.stm_pruned}; REM quarantined={len(rem.candidates_written)} ({rem.reason})"
            ),
            detail={
                "trigger": trigger,
                "schedule_reason": schedule.reason,
                "nrem_clusters": nrem.clusters_evaluated,
                "nrem_promoted": nrem.ltm_promoted,
                "nrem_contradictions": nrem.contradictions_linked,
                "nrem_stm_pruned": nrem.stm_pruned,
                "rem_reason": rem.reason,
                "rem_candidates": list(rem.candidates_written),
                "rem_deduped": rem.candidates_deduped,
                "llm_calls": total_calls,
            },
            logs_dir=effective_logs,
            now_utc=now_utc,
        )
        return BiologicalSleepResult(
            ran=True,
            reason=final_reason,
            schedule=schedule,
            nrem=nrem,
            rem=rem,
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            llm_calls=total_calls,
            prompt_tokens=total_pt,
            completion_tokens=total_ct,
        )
    finally:
        if lock_acquired:
            finish(locks_con, DREAM_LOCK_KEY)
        locks_con.close()
        turns_con.close()
