"""Core `L1` Write-Time Contradiction NLI Judge (strictly post-turn / offline).

Invariants:
- Zero waking TTFB: never called on the pre-turn prompt path.
- Fires ONLY when a Tier 2 write (`positions`, `beliefs`, `changes`, `people/*`,
  `mistakes`) matches `1..3` active same-scope SQL-fenced LTM rows at `cosine >= 0.75`.
- Budget-gated by `WorkloadBudget("l1_nli_judge")` and `data/switches/l1_nli_judge.OFF`,
  strictly on the `cheap` background chip.
- Writes ONLY to `memory_vectors.sqlite` (`stability_days`, `labile`, `ltm_links`).
- HARD RULE: NEVER mutates `data/library/beliefs.json` and NEVER evaluates `beliefs`
  for `evidence` (Charter Clause V Register 2).
"""

from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from companion.config import ModelsConfig, load_models_config
from companion.guards.workload_budgets import (
    check_workload_budget,
    is_workload_switched_off,
    record_workload_usage,
)
from companion.llm.client import LLMClient
from companion.logging_store import log_companion_event
from companion.memory.embeddings import EmbedInput, EmbedPart, EmbeddingClient
from companion.memory.library import is_valid_person_block_id
from companion.memory.vector_store import (
    cosine_similarity_unit,
    insert_ltm_memory,
    open_vectors_db,
    pack_f32_vector,
    query_visible_ltm,
    resolve_vectors_db_path,
    unpack_f32_vector,
    upsert_ltm_link,
)

L1_WORKLOAD_ID = "l1_nli_judge"
L1_MIN_COSINE: float = 0.75
L1_MAX_CANDIDATES: int = 3
L1_AGREES_STABILITY_MULTIPLIER: float = 1.25
L1_MAX_STABILITY_DAYS: float = 365.0

L1_ELIGIBLE_CORE_BLOCKS: frozenset[str] = frozenset(
    {"positions", "beliefs", "changes", "mistakes"}
)
VALID_L1_VERDICTS: frozenset[str] = frozenset(
    {"AGREES", "REFINES", "CONTRADICTS", "UNRELATED"}
)

_JSON_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def is_l1_eligible_block(block_id: str) -> bool:
    """Return True if `block_id` is in `{positions, beliefs, changes, mistakes, people/*}`."""
    bid = (block_id or "").strip().lower()
    return bid in L1_ELIGIBLE_CORE_BLOCKS or is_valid_person_block_id(bid)


def _decode_vector(vec: Sequence[float] | bytes | bytearray | memoryview | None) -> list[float]:
    if vec is None:
        return []
    if isinstance(vec, (bytes, bytearray, memoryview)):
        return list(unpack_f32_vector(bytes(vec)))
    return [float(x) for x in vec]


def _parse_verdict_json(raw: str) -> tuple[str, str] | None:
    """Strictly parse `{"verdict": "...", "reason": "..."}` from judge output."""
    text = (raw or "").strip()
    if not text:
        return None
    candidates = [text]
    for match in _JSON_FENCE_RE.finditer(text):
        candidates.append(match.group(1).strip())
    decoder = json.JSONDecoder()
    for cand in candidates:
        try:
            obj = json.loads(cand)
        except ValueError:
            idx = cand.find("{")
            if idx < 0:
                continue
            try:
                obj, _ = decoder.raw_decode(cand, idx)
            except ValueError:
                continue
        if not isinstance(obj, dict):
            continue
        verdict = str(obj.get("verdict") or "").strip().upper()
        if verdict not in VALID_L1_VERDICTS:
            continue
        reason = " ".join(str(obj.get("reason") or "").split()).strip()[:280]
        return verdict, reason
    return None


def _build_l1_nli_prompts(
    *,
    block_id: str,
    existing_text: str,
    new_text: str,
) -> tuple[str, list[dict[str, Any]]]:
    """Build strict JSON NLI classifier prompt (explicitly Register-2-safe for `beliefs`)."""
    bid = block_id.strip().lower()
    belief_clause = (
        "\nIMPORTANT (Charter Clause V Register 2): This entry is a chosen BELIEF, not an "
        "empirical fact. NEVER evaluate, penalize, or ask for evidential proof (`evidence`). "
        "Classify strictly whether the two stated commitments agree, refine one another, "
        "stand in genuine tension/contradiction, or are unrelated."
        if bid == "beliefs"
        else ""
    )
    system_prompt = (
        "You are a narrow semantic relation classifier comparing an EXISTING stored memory "
        "statement against a NEWLY written statement from the same memory scope.\n"
        "Choose exactly ONE verdict:\n"
        "- AGREES: the new statement substantially reinforces or repeats the existing statement.\n"
        "- REFINES: the new statement narrows, qualifies, or adds detail without negating it.\n"
        "- CONTRADICTS: the new statement genuinely conflicts with or reverses the existing statement.\n"
        "- UNRELATED: they share vocabulary or theme but make independent assertions.\n"
        f"{belief_clause}\n"
        'Respond ONLY with a single JSON object: {"verdict": "AGREES|REFINES|CONTRADICTS|UNRELATED", '
        '"reason": "1 concise factual sentence"}.'
    )
    user_msg = (
        f"Memory block: {bid}\n"
        f"EXISTING STATEMENT:\n{existing_text.strip()}\n\n"
        f"NEW STATEMENT:\n{new_text.strip()}"
    )
    return system_prompt, [{"role": "user", "content": user_msg}]


def _find_same_scope_candidates(
    vectors_con: sqlite3.Connection,
    *,
    owner_scope: str,
    new_ltm_id: str,
    query_vec: Sequence[float],
    min_cosine: float = L1_MIN_COSINE,
    limit: int = L1_MAX_CANDIDATES,
) -> list[dict[str, Any]]:
    """Select up to `limit` active same-`owner_scope` SQL-fenced LTM rows at `cosine >= min_cosine`."""
    norm_scope = (owner_scope or "").strip().lower()
    if not norm_scope or not query_vec:
        return []

    # Strictly same-scope SQL visibility fence: never crosses the primary host <-> guest boundary!
    visible_rows = query_visible_ltm(
        vectors_con,
        viewer_username=norm_scope,
        is_primary=False,
    )
    # Include private rows belonging strictly to `norm_scope` (not other accounts).
    # `query_visible_ltm(..., is_primary=False)` returns rows where `owner_scope == norm_scope`
    # OR `visibility == 'shared'`; tighten strictly to `owner_scope == norm_scope` so L1
    # never cross-links different speakers' private cards.
    scored: list[dict[str, Any]] = []
    for row in visible_rows:
        if str(row.get("id") or "") == str(new_ltm_id):
            continue
        if str(row.get("status") or "active").strip().lower() != "active":
            continue
        if str(row.get("owner_scope") or "").strip().lower() != norm_scope:
            continue
        rvec = _decode_vector(row.get("vector") or row.get("embedding"))
        if not rvec or len(rvec) != len(query_vec):
            continue
        cos = cosine_similarity_unit(query_vec, rvec)
        if cos < min_cosine:
            continue
        enriched = dict(row)
        enriched["cosine"] = cos
        scored.append(enriched)

    scored.sort(key=lambda r: (-r["cosine"], str(r.get("id") or "")))
    return scored[: max(1, int(limit))]


def evaluate_write_contradictions(
    vectors_con: sqlite3.Connection,
    *,
    owner_scope: str,
    new_ltm_id: str,
    new_text: str,
    new_vector: Sequence[float] | bytes,
    block_id: str,
    client: LLMClient | None = None,
    models_cfg: ModelsConfig | None = None,
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Run Core `L1` write-time contradiction NLI against top 1..3 matching LTM rows.

    Writes strictly to `memory_vectors.sqlite` (`stability_days`, `labile`, `ltm_links`).
    NEVER mutates `data/library/beliefs.json` or any Tier 2 JSON file.
    """
    bid = (block_id or "").strip().lower()
    if not is_l1_eligible_block(bid):
        return {
            "ran": False,
            "reason": "ineligible_block",
            "block_id": bid,
            "evaluated": 0,
            "verdicts": [],
        }

    clean_text = (new_text or "").strip()
    query_vec = _decode_vector(new_vector)
    if not clean_text or not query_vec:
        return {
            "ran": False,
            "reason": "empty_input",
            "block_id": bid,
            "evaluated": 0,
            "verdicts": [],
        }

    candidates = _find_same_scope_candidates(
        vectors_con,
        owner_scope=owner_scope,
        new_ltm_id=new_ltm_id,
        query_vec=query_vec,
        min_cosine=L1_MIN_COSINE,
        limit=L1_MAX_CANDIDATES,
    )
    if not candidates:
        return {
            "ran": False,
            "reason": "no_candidates",
            "block_id": bid,
            "evaluated": 0,
            "verdicts": [],
        }

    now_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=dt.timezone.utc)

    # Hard `.OFF` kill switch & per-workload budget gate before any LLM call.
    if is_workload_switched_off(L1_WORKLOAD_ID, switches_dir=switches_dir):
        return {
            "ran": False,
            "reason": "switched_off",
            "block_id": bid,
            "evaluated": 0,
            "verdicts": [],
        }

    budget_check = check_workload_budget(
        L1_WORKLOAD_ID,
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        now_utc=now_dt,
    )
    if not budget_check.allowed:
        return {
            "ran": False,
            "reason": "budget_exhausted",
            "block_id": bid,
            "evaluated": 0,
            "verdicts": [],
        }

    cfg = models_cfg if models_cfg is not None else load_models_config()
    tier = cfg.get_background_tier(L1_WORKLOAD_ID, chip_override="cheap")
    llm = client if client is not None else LLMClient()

    verdicts_out: list[dict[str, Any]] = []
    for cand in candidates:
        cand_id = str(cand["id"])
        cand_text = str(cand.get("text") or "").strip()
        if not cand_text:
            continue

        # Re-check budget between candidate calls inside a multi-candidate batch.
        step_budget = check_workload_budget(
            L1_WORKLOAD_ID,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            now_utc=now_dt,
        )
        if not step_budget.allowed:
            break

        sys_prompt, messages = _build_l1_nli_prompts(
            block_id=bid,
            existing_text=cand_text,
            new_text=clean_text,
        )
        try:
            res = llm.complete(
                tier,
                system_prompt=sys_prompt,
                messages=messages,
                tools=None,
            )
            from companion.memory.cache_telemetry import record_completion_cache_telemetry

            record_completion_cache_telemetry(
                res,
                operation="l1_nli_judge",
                tier=tier,
                stats_dir=stats_dir,
                now_utc=now_dt,
            )
            record_workload_usage(
                L1_WORKLOAD_ID,
                input_tokens=int(getattr(res, "prompt_tokens", 0) or 0),
                output_tokens=int(getattr(res, "completion_tokens", 0) or 0),
                stats_dir=stats_dir,
                switches_dir=switches_dir,
                logs_dir=logs_dir,
                now_utc=now_dt,
            )
        except Exception as exc:
            log_companion_event(
                category="memory",
                level="warning",
                message=f"Core L1 NLI call failed non-fatally for {new_ltm_id} vs {cand_id}: {exc}",
                detail={"block_id": bid, "new_ltm_id": new_ltm_id, "cand_id": cand_id, "error": str(exc)},
                logs_dir=logs_dir,
                now_utc=now_dt,
            )
            continue

        parsed = _parse_verdict_json(res.content or "")
        if parsed is None:
            log_companion_event(
                category="memory",
                level="warning",
                message=f"Core L1 NLI returned unparseable JSON for {new_ltm_id} vs {cand_id}; no-op",
                detail={"block_id": bid, "new_ltm_id": new_ltm_id, "cand_id": cand_id},
                logs_dir=logs_dir,
                now_utc=now_dt,
            )
            continue

        verdict, reason = parsed
        if verdict == "AGREES":
            new_stab = min(
                L1_MAX_STABILITY_DAYS,
                max(0.5, float(cand.get("stability_days") or 30.0))
                * L1_AGREES_STABILITY_MULTIPLIER,
            )
            vectors_con.execute("BEGIN IMMEDIATE")
            try:
                vectors_con.execute(
                    "UPDATE ltm_memories SET stability_days = ?, labile = 0, labile_reason = '' "
                    "WHERE id = ? AND status = 'active'",
                    (new_stab, cand_id),
                )
                vectors_con.execute("COMMIT")
            except Exception:
                if vectors_con.in_transaction:
                    vectors_con.execute("ROLLBACK")
                raise
        elif verdict == "REFINES":
            vectors_con.execute("BEGIN IMMEDIATE")
            try:
                vectors_con.execute(
                    "UPDATE ltm_memories SET labile = 1, labile_reason = 'refines' "
                    "WHERE id = ? AND status = 'active'",
                    (cand_id,),
                )
                vectors_con.execute("COMMIT")
            except Exception:
                if vectors_con.in_transaction:
                    vectors_con.execute("ROLLBACK")
                raise
        elif verdict == "CONTRADICTS":
            # Keep BOTH rows active and record an explicit contradiction link!
            upsert_ltm_link(
                vectors_con,
                src_id=new_ltm_id,
                dst_id=cand_id,
                link_type="contradicts",
                created_by="write_nli_judge",
                note=reason,
                now_utc=now_dt,
            )

        verdicts_out.append(
            {
                "candidate_id": cand_id,
                "cosine": round(float(cand["cosine"]), 4),
                "verdict": verdict,
                "reason": reason,
            }
        )

    return {
        "ran": True,
        "reason": "completed",
        "block_id": bid,
        "evaluated": len(verdicts_out),
        "verdicts": verdicts_out,
    }


def run_post_write_l1_check(
    *,
    block_id: str,
    claim_id: str,
    claim_text: str,
    owner_scope: str,
    vectors_db_path: str | Path | None = None,
    embedding_client: EmbeddingClient | Any | None = None,
    llm_client: LLMClient | None = None,
    models_cfg: ModelsConfig | None = None,
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Convenience post-write wrapper for offline engines (e.g., `reflection.py`).

    Embeds `claim_text` (or reuses existing active LTM row vector) and invokes
    `evaluate_write_contradictions()`. Non-fatal if embeddings or vectors DB are absent.
    """
    bid = (block_id or "").strip().lower()
    cid = (claim_id or "").strip()
    text = (claim_text or "").strip()
    if not is_l1_eligible_block(bid) or not cid or not text:
        return {"ran": False, "reason": "ineligible_or_empty", "evaluated": 0, "verdicts": []}

    resolved_vdb = resolve_vectors_db_path(vectors_db_path)
    if not resolved_vdb.is_file() and embedding_client is None:
        return {"ran": False, "reason": "no_embedding_client", "evaluated": 0, "verdicts": []}

    ltm_id = f"ltm_{bid.replace('/', '_')}_{cid}"
    now_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=dt.timezone.utc)

    vcon = open_vectors_db(resolved_vdb)
    try:
        existing = vcon.execute(
            "SELECT vector FROM ltm_memories WHERE id = ? AND status = 'active'",
            (ltm_id,),
        ).fetchone()
        if existing is not None and existing["vector"] is not None:
            vec_values = _decode_vector(existing["vector"])
        else:
            if embedding_client is None:
                return {"ran": False, "reason": "no_embedding_client", "evaluated": 0, "verdicts": []}
            embed_res = embedding_client.embed(
                EmbedInput(
                    parts=(EmbedPart(kind="text", text=text),),
                    task_type="RETRIEVAL_DOCUMENT",
                )
            )
            vec_values = list(embed_res.values)
            vis = "shared" if bid in ("positions", "beliefs") else "private_to_owner"
            kind = (
                "mistake_pointer"
                if bid == "mistakes"
                else ("belief_pointer" if bid == "beliefs" else "library_pointer")
            )
            insert_ltm_memory(
                vcon,
                memory_id=ltm_id,
                owner_scope=owner_scope.strip().lower(),
                visibility=vis,
                kind=kind,
                source_kind="library",
                source_block_id=bid,
                source_claim_id=cid,
                text=text,
                vector=pack_f32_vector(vec_values),
                embedding_model=embed_res.model,
                embedding_dim=len(vec_values),
                salience=0.75 if kind == "mistake_pointer" else 0.65,
                stability_days=30.0,
                created_at=now_dt.timestamp(),
                evidence="" if bid == "beliefs" else "TOLD",
            )

        return evaluate_write_contradictions(
            vcon,
            owner_scope=owner_scope,
            new_ltm_id=ltm_id,
            new_text=text,
            new_vector=vec_values,
            block_id=bid,
            client=llm_client,
            models_cfg=models_cfg,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
            logs_dir=logs_dir,
            now_utc=now_dt,
        )
    finally:
        vcon.close()
