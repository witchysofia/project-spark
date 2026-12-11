"""LTM Pointer Consistency Audit (`2.1B`, `sug_5f1925f2ab6c` / Phase 08a safety).

Audits `ltm_memories` rows with `kind IN ('library_pointer', 'mistake_pointer')`
in `data/db/memory_vectors.sqlite` against canonical disk Tier 2 JSON blocks in
`data/library/`:
- Gracefully no-ops when `vectors_con is None` or `ltm_memories` does not exist
  yet (safe to ship in Phase 06 before Phase 07c creates `memory_vectors.sqlite`).
- Archives orphaned pointers (where the source block or claim ID was removed or
  archived off disk) so vector recall never resurrects deleted claims.
- Detects SHA-256 text drift (`source_text_sha256` != current disk claim hash):
  re-embeds drifted pointers when an `embedding_client` is provided, or flags
  them cleanly in `metadata_json` without silent deletion.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import sqlite3
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from companion.memory.library import list_library_blocks_safe, load_library_block

POINTER_LTM_KINDS: tuple[str, ...] = (
    "library_pointer",
    "mistake_pointer",
    "belief_pointer",
)


@dataclass(frozen=True)
class PointerConsistencyReport:
    """Measured outcome of auditing LTM pointer rows against disk JSON blocks."""

    vectors_db_present: bool
    checked_count: int
    healthy_count: int
    orphans_archived: tuple[str, ...]
    drifted_flagged: tuple[str, ...]
    reembedded_ids: tuple[str, ...]
    missing_blocks: tuple[str, ...]
    notes: tuple[str, ...]
    disk_active_claims: int = 0
    missing_claims_count: int = 0
    unindexed_blocks: tuple[str, ...] = ()
    missing_by_block: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "vectors_db_present": self.vectors_db_present,
            "checked_count": self.checked_count,
            "healthy_count": self.healthy_count,
            "orphans_archived": list(self.orphans_archived),
            "drifted_flagged": list(self.drifted_flagged),
            "reembedded_ids": list(self.reembedded_ids),
            "missing_blocks": list(self.missing_blocks),
            "disk_active_claims": self.disk_active_claims,
            "missing_claims_count": self.missing_claims_count,
            "unindexed_blocks": list(self.unindexed_blocks),
            "missing_by_block": dict(self.missing_by_block),
            "notes": list(self.notes),
        }


def build_canonical_claim_pointer_text(block_id: str, claim_dict: dict[str, Any]) -> str:
    """Build deterministic canonical text for pointer hashing and re-embedding."""
    cid = str(claim_dict.get("id") or "").strip()
    base_text = " ".join(str(claim_dict.get("text") or "").split())
    corr = claim_dict.get("correction")
    if isinstance(corr, dict) and str(corr.get("text") or "").strip():
        corr_text = " ".join(str(corr["text"]).split())
        return f"[{block_id}:{cid}] {base_text} | CORRECTION: {corr_text}"
    return f"[{block_id}:{cid}] {base_text}"


def compute_claim_source_sha256(block_id: str, claim_dict: dict[str, Any]) -> str:
    """Compute canonical SHA-256 hex digest of a disk claim for pointer drift detection."""
    canonical = build_canonical_claim_pointer_text(block_id, claim_dict)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _pack_normalized_f32(values: list[float]) -> bytes:
    floats = [float(v) for v in values]
    norm = math.sqrt(sum(v * v for v in floats))
    if norm > 0.0:
        floats = [v / norm for v in floats]
    return struct.pack(f"<{len(floats)}f", *floats)


def _embed_text_via_client(embedding_client: Any, text: str) -> bytes | None:
    """Call any compatible embedding client (`embed_text`, `embed_one`, `EmbeddingClient.embed`, or batch mock)."""
    raw_vec: Any = None
    if hasattr(embedding_client, "embed_text") and callable(embedding_client.embed_text):
        raw_vec = embedding_client.embed_text(text)
    elif hasattr(embedding_client, "embed_one") and callable(embedding_client.embed_one):
        raw_vec = embedding_client.embed_one(text)
    elif hasattr(embedding_client, "embed") and callable(embedding_client.embed):
        from companion.memory.embeddings import EmbedInput, EmbedPart

        try:
            raw_vec = embedding_client.embed(
                EmbedInput(
                    parts=(EmbedPart(kind="text", text=text),),
                    task_type="RETRIEVAL_DOCUMENT",
                )
            )
        except TypeError:
            batch = embedding_client.embed([text])
            if isinstance(batch, (list, tuple)) and batch:
                raw_vec = batch[0]
            else:
                raw_vec = batch
    if raw_vec is None:
        return None
    if isinstance(raw_vec, bytes):
        return raw_vec
    if hasattr(raw_vec, "values"):
        raw_vec = getattr(raw_vec, "values")
    elif hasattr(raw_vec, "vector"):
        raw_vec = getattr(raw_vec, "vector")
    if isinstance(raw_vec, (list, tuple)) and raw_vec:
        return _pack_normalized_f32(list(raw_vec))
    return None


def _table_exists(con: sqlite3.Connection, table_name: str) -> bool:
    row = con.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def _extract_pointer_fields(
    row_dict: dict[str, Any],
) -> tuple[str, str, str, dict[str, Any]]:
    """Extract `(block_id, claim_id, source_text_sha256, meta_dict)` from columns or `metadata_json`."""
    meta: dict[str, Any] = {}
    raw_meta = row_dict.get("metadata_json")
    if isinstance(raw_meta, str) and raw_meta.strip():
        try:
            parsed = json.loads(raw_meta)
            if isinstance(parsed, dict):
                meta = parsed
        except ValueError:
            meta = {}

    block_id = str(
        row_dict.get("source_block_id")
        or row_dict.get("block_id")
        or meta.get("source_block_id")
        or meta.get("block_id")
        or ""
    ).strip().lower()
    claim_id = str(
        row_dict.get("source_claim_id")
        or row_dict.get("claim_id")
        or meta.get("source_claim_id")
        or meta.get("claim_id")
        or ""
    ).strip()
    stored_sha = str(
        row_dict.get("source_text_sha256")
        or meta.get("source_text_sha256")
        or ""
    ).strip().lower()
    return block_id, claim_id, stored_sha, meta


def verify_ltm_pointer_consistency(
    vectors_con: sqlite3.Connection | None,
    *,
    library_dir: str | Path | None = None,
    embedding_client: Any = None,
    dry_run: bool = False,
    now_utc: dt.datetime | None = None,
) -> PointerConsistencyReport:
    """Audit active LTM `library_pointer` & `mistake_pointer` rows against disk JSON files."""
    if vectors_con is None or not _table_exists(vectors_con, "ltm_memories"):
        return PointerConsistencyReport(
            vectors_db_present=False,
            checked_count=0,
            healthy_count=0,
            orphans_archived=(),
            drifted_flagged=(),
            reembedded_ids=(),
            missing_blocks=(),
            notes=("memory_vectors.sqlite / ltm_memories not initialized yet; skipping pointer audit",),
        )

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_epoch = ts_dt.timestamp()
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    cols = {
        str(r[1])
        for r in vectors_con.execute("PRAGMA table_info(ltm_memories)").fetchall()
    }
    id_col = "ltm_id" if "ltm_id" in cols else "id"
    has_status = "status" in cols
    has_updated_at = "updated_at" in cols
    has_meta_json = "metadata_json" in cols
    has_sha_col = "source_text_sha256" in cols
    has_content_col = "content" in cols
    has_text_col = "text" in cols
    embed_cols = [c for c in ("vector", "embedding", "embedding_blob") if c in cols]

    kinds_sql = ", ".join(f"'{k}'" for k in POINTER_LTM_KINDS)
    where_sql = f"kind IN ({kinds_sql})"
    if has_status:
        where_sql += " AND status = 'active'"

    prev_factory = vectors_con.row_factory
    vectors_con.row_factory = sqlite3.Row
    try:
        rows = [
            dict(r)
            for r in vectors_con.execute(
                f"SELECT * FROM ltm_memories WHERE {where_sql}"
            ).fetchall()
        ]
    finally:
        vectors_con.row_factory = prev_factory

    block_cache: dict[str, dict[str, dict[str, Any]] | None] = {}
    missing_blocks: list[str] = []
    orphans_archived: list[str] = []
    drifted_flagged: list[str] = []
    reembedded_ids: list[str] = []
    notes: list[str] = []
    healthy_count = 0

    for row in rows:
        ltm_id = str(row.get(id_col) or "").strip()
        if not ltm_id:
            continue
        block_id, claim_id, stored_sha, meta = _extract_pointer_fields(row)
        if not block_id or not claim_id:
            orphans_archived.append(ltm_id)
            notes.append(f"{ltm_id}: missing source_block_id or source_claim_id; archived")
            if not dry_run and has_status:
                _archive_pointer_row(
                    vectors_con,
                    id_col=id_col,
                    ltm_id=ltm_id,
                    has_updated_at=has_updated_at,
                    has_meta_json=has_meta_json,
                    meta=meta,
                    ts_epoch=ts_epoch,
                    ts_iso=ts_iso,
                    reason="missing_pointer_reference",
                )
            continue

        if block_id not in block_cache:
            blk = load_library_block(block_id, library_dir=library_dir)
            if blk is None:
                block_cache[block_id] = None
                if block_id not in missing_blocks:
                    missing_blocks.append(block_id)
            else:
                block_cache[block_id] = {c.id: c.to_dict() for c in blk.claims}

        claims_map = block_cache[block_id]
        if claims_map is None or claim_id not in claims_map:
            orphans_archived.append(ltm_id)
            if not dry_run and has_status:
                _archive_pointer_row(
                    vectors_con,
                    id_col=id_col,
                    ltm_id=ltm_id,
                    has_updated_at=has_updated_at,
                    has_meta_json=has_meta_json,
                    meta=meta,
                    ts_epoch=ts_epoch,
                    ts_iso=ts_iso,
                    reason=f"orphan_claim_absent:{block_id}:{claim_id}",
                )
            continue

        claim_dict = claims_map[claim_id]
        disk_sha = compute_claim_source_sha256(block_id, claim_dict)
        if stored_sha == disk_sha:
            healthy_count += 1
            continue

        drifted_flagged.append(ltm_id)
        canonical_text = build_canonical_claim_pointer_text(block_id, claim_dict)

        if embedding_client is not None and not dry_run:
            new_blob = _embed_text_via_client(embedding_client, canonical_text)
            if new_blob is not None:
                new_meta = dict(meta)
                new_meta["source_text_sha256"] = disk_sha
                new_meta["reembedded_at_utc"] = ts_iso
                new_meta.pop("drift_detected_at_utc", None)
                new_meta.pop("disk_sha256", None)

                set_clauses: list[str] = []
                params: list[Any] = []
                if has_content_col:
                    set_clauses.append("content = ?")
                    params.append(canonical_text)
                if has_text_col:
                    set_clauses.append("text = ?")
                    params.append(canonical_text)
                if has_sha_col:
                    set_clauses.append("source_text_sha256 = ?")
                    params.append(disk_sha)
                for ec in embed_cols:
                    set_clauses.append(f"{ec} = ?")
                    params.append(new_blob)
                if has_meta_json:
                    set_clauses.append("metadata_json = ?")
                    params.append(json.dumps(new_meta, ensure_ascii=False))
                if has_updated_at:
                    set_clauses.append("updated_at = ?")
                    params.append(ts_epoch)

                if set_clauses:
                    params.append(ltm_id)
                    vectors_con.execute("BEGIN IMMEDIATE")
                    try:
                        vectors_con.execute(
                            f"UPDATE ltm_memories SET {', '.join(set_clauses)} WHERE {id_col} = ?",
                            params,
                        )
                        vectors_con.execute("COMMIT")
                    except Exception:
                        if vectors_con.in_transaction:
                            vectors_con.execute("ROLLBACK")
                        raise
                    reembedded_ids.append(ltm_id)
                    continue

        if not dry_run and has_meta_json:
            flagged_meta = dict(meta)
            flagged_meta["drift_detected_at_utc"] = ts_iso
            flagged_meta["disk_sha256"] = disk_sha
            set_clauses = ["metadata_json = ?"]
            params = [json.dumps(flagged_meta, ensure_ascii=False)]
            if has_updated_at:
                set_clauses.append("updated_at = ?")
                params.append(ts_epoch)
            params.append(ltm_id)
            vectors_con.execute("BEGIN IMMEDIATE")
            try:
                vectors_con.execute(
                    f"UPDATE ltm_memories SET {', '.join(set_clauses)} WHERE {id_col} = ?",
                    params,
                )
                vectors_con.execute("COMMIT")
            except Exception:
                if vectors_con.in_transaction:
                    vectors_con.execute("ROLLBACK")
                raise

    # Measure disk-vs-vector coverage so unindexed active claims and missing blocks fail loudly!
    active_pointer_keys: set[tuple[str, str]] = set()
    active_pointer_blocks: set[str] = set()
    orphans_set = set(orphans_archived)
    for row in rows:
        ltm_id = str(row.get(id_col) or "").strip()
        if not ltm_id or ltm_id in orphans_set:
            continue
        bid, cid, _sha, _meta = _extract_pointer_fields(row)
        if bid and cid:
            active_pointer_keys.add((bid, cid))
            active_pointer_blocks.add(bid)

    disk_blocks, parse_errors = list_library_blocks_safe(
        library_dir=library_dir,
        include_people=True,
    )
    for err in parse_errors:
        notes.append(f"library parse error ({err['block_id']}): {err['error']}")

    disk_active_claims = 0
    missing_claims_count = 0
    missing_by_block: dict[str, int] = {}
    unindexed_blocks: list[str] = []
    for blk in disk_blocks:
        blk_active = [c for c in blk.claims if c.status == "active"]
        if not blk_active:
            continue
        disk_active_claims += len(blk_active)
        blk_missing = sum(
            1 for c in blk_active if (blk.id, c.id) not in active_pointer_keys
        )
        if blk_missing > 0:
            missing_claims_count += blk_missing
            missing_by_block[blk.id] = blk_missing
            if blk.id not in active_pointer_blocks:
                unindexed_blocks.append(blk.id)

    return PointerConsistencyReport(
        vectors_db_present=True,
        checked_count=len(rows),
        healthy_count=healthy_count,
        orphans_archived=tuple(orphans_archived),
        drifted_flagged=tuple(drifted_flagged),
        reembedded_ids=tuple(reembedded_ids),
        missing_blocks=tuple(sorted(missing_blocks)),
        notes=tuple(notes),
        disk_active_claims=disk_active_claims,
        missing_claims_count=missing_claims_count,
        unindexed_blocks=tuple(sorted(unindexed_blocks)),
        missing_by_block=missing_by_block,
    )


def _archive_pointer_row(
    con: sqlite3.Connection,
    *,
    id_col: str,
    ltm_id: str,
    has_updated_at: bool,
    has_meta_json: bool,
    meta: dict[str, Any],
    ts_epoch: float,
    ts_iso: str,
    reason: str,
) -> None:
    set_clauses = ["status = 'archived'"]
    params: list[Any] = []
    if has_updated_at:
        set_clauses.append("updated_at = ?")
        params.append(ts_epoch)
    if has_meta_json:
        new_meta = dict(meta)
        new_meta["archived_at_utc"] = ts_iso
        new_meta["archive_reason"] = reason
        set_clauses.append("metadata_json = ?")
        params.append(json.dumps(new_meta, ensure_ascii=False))
    params.append(ltm_id)
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(
            f"UPDATE ltm_memories SET {', '.join(set_clauses)} WHERE {id_col} = ?",
            params,
        )
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
