"""Trust-boundary SQLite vector store (`data/db/memory_vectors.sqlite`).

Stores short-term episodic embeddings (`stm_memories`), long-term consolidated and
library-pointer embeddings (`ltm_memories`), associative/contradiction graph edges
(`ltm_links`), sleep/backfill run ledgers (`consolidation_runs`), and metadata
(`vector_meta`).

Hard Invariants:
- Dedicated SQLite file under `data/db/memory_vectors.sqlite` with WAL journaling,
  `busy_timeout=5000`, and exact 5-table `SchemaError` guard (`VECTORS_EXPECTED_TABLES`).
- Read-only mode (`open_vectors_db(path, readonly=True)`) opens via SQLite URI `?mode=ro`
  and `PRAGMA query_only=ON` without ever attempting schema writes.
- Hard symmetric SQL visibility wall (`owner_scope = ? OR visibility IN ('shared', 'external')`)
  is enforced INSIDE the SQL `WHERE` clause BEFORE any vector unpacking, cosine scoring,
  or 1-hop graph traversal.
- Zero `data/diary/` prose is ever stored here.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
import struct
import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from companion.config import get_data_dir
from companion.guards.db import SchemaError, format_epoch_utc

VECTORS_EXPECTED_TABLES: frozenset[str] = frozenset(
    {"stm_memories", "ltm_memories", "ltm_links", "consolidation_runs", "vector_meta"}
)

# Private visibility labels are strictly owner-scoped; 'shared' and 'external' are cross-scope.
PRIVATE_VISIBILITIES: frozenset[str] = frozenset(
    {"private", "private_to_owner", "primary", "guest_only"}
)
CROSS_SCOPE_VISIBILITIES: frozenset[str] = frozenset({"shared", "external"})
VALID_VISIBILITIES: frozenset[str] = PRIVATE_VISIBILITIES | CROSS_SCOPE_VISIBILITIES

VALID_LTM_STATUSES: frozenset[str] = frozenset({"active", "superseded", "archived"})
VALID_RECALL_EVIDENCES: frozenset[str] = frozenset({"TOLD", "READ", "MEASURED"})
VALID_LTM_LINK_TYPES: frozenset[str] = frozenset(
    {"supports", "contradicts", "refines", "echoes", "pointer_to", "causal", "supersedes", "agrees"}
)

_VECTORS_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS stm_memories (
        id                   TEXT PRIMARY KEY,
        stm_id               TEXT NOT NULL DEFAULT '',
        session_id           TEXT NOT NULL DEFAULT '',
        source_session_id    TEXT NOT NULL DEFAULT '',
        turn_id              TEXT NOT NULL DEFAULT '',
        source_turn_id       TEXT NOT NULL DEFAULT '',
        owner_scope          TEXT NOT NULL,
        visibility           TEXT NOT NULL DEFAULT 'private',
        kind                 TEXT NOT NULL DEFAULT 'turn_pair',
        source_kind          TEXT NOT NULL DEFAULT 'turn',
        source_url           TEXT NOT NULL DEFAULT '',
        text                 TEXT NOT NULL,
        evidence             TEXT NOT NULL DEFAULT '',
        salience             REAL NOT NULL DEFAULT 0.5,
        stability_days       REAL NOT NULL DEFAULT 3.0,
        recall_count         INTEGER NOT NULL DEFAULT 0,
        last_recalled_at     REAL,
        distinct_session_hits INTEGER NOT NULL DEFAULT 1,
        emotion              TEXT NOT NULL DEFAULT '',
        vector               BLOB NOT NULL,
        embedding            BLOB NOT NULL,
        embedding_dim        INTEGER NOT NULL,
        embedding_model      TEXT NOT NULL DEFAULT '',
        prev_stm_id          TEXT NOT NULL DEFAULT '',
        delta_seconds        REAL,
        por_prev_id          TEXT NOT NULL DEFAULT '',
        por_next_id          TEXT NOT NULL DEFAULT '',
        por_thread_key       TEXT NOT NULL DEFAULT '',
        created_at           REAL NOT NULL,
        created_at_utc       TEXT NOT NULL,
        consolidated         INTEGER NOT NULL DEFAULT 0,
        consolidated_at      REAL,
        consolidated_run_id  TEXT NOT NULL DEFAULT '',
        producer_json        TEXT NOT NULL DEFAULT '{}',
        metadata_json        TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ltm_memories (
        id                   TEXT PRIMARY KEY,
        ltm_id               TEXT NOT NULL DEFAULT '',
        owner_scope          TEXT NOT NULL,
        visibility           TEXT NOT NULL DEFAULT 'private',
        kind                 TEXT NOT NULL DEFAULT 'episodic_summary',
        source_kind          TEXT NOT NULL DEFAULT 'library',
        block_id             TEXT NOT NULL DEFAULT '',
        source_block_id      TEXT NOT NULL DEFAULT '',
        claim_id             TEXT NOT NULL DEFAULT '',
        source_claim_id      TEXT NOT NULL DEFAULT '',
        source_url           TEXT NOT NULL DEFAULT '',
        text                 TEXT NOT NULL,
        summary              TEXT NOT NULL DEFAULT '',
        evidence             TEXT NOT NULL DEFAULT '',
        source_stm_ids_json  TEXT NOT NULL DEFAULT '[]',
        salience             REAL NOT NULL DEFAULT 0.5,
        stability_days       REAL NOT NULL DEFAULT 30.0,
        strength             REAL NOT NULL DEFAULT 1.0,
        confidence           REAL NOT NULL DEFAULT 1.0,
        labile               INTEGER NOT NULL DEFAULT 0,
        labile_reason        TEXT NOT NULL DEFAULT '',
        recall_count         INTEGER NOT NULL DEFAULT 0,
        access_count         INTEGER NOT NULL DEFAULT 0,
        last_recalled_at     REAL,
        last_accessed_at     REAL,
        distinct_session_hits INTEGER NOT NULL DEFAULT 1,
        status               TEXT NOT NULL DEFAULT 'active',
        superseded_by        TEXT NOT NULL DEFAULT '',
        vector               BLOB NOT NULL,
        embedding            BLOB NOT NULL,
        embedding_dim        INTEGER NOT NULL,
        embedding_model      TEXT NOT NULL DEFAULT '',
        created_at           REAL NOT NULL,
        created_at_utc       TEXT NOT NULL,
        updated_at           REAL NOT NULL,
        producer_json        TEXT NOT NULL DEFAULT '{}',
        metadata_json        TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS ltm_links (
        src_id          TEXT NOT NULL,
        dst_id          TEXT NOT NULL,
        src_ltm_id      TEXT NOT NULL DEFAULT '',
        dst_ltm_id      TEXT NOT NULL DEFAULT '',
        link_type       TEXT NOT NULL,
        weight          REAL NOT NULL DEFAULT 1.0,
        created_by      TEXT NOT NULL DEFAULT '',
        note            TEXT NOT NULL DEFAULT '',
        rationale       TEXT NOT NULL DEFAULT '',
        created_at      REAL NOT NULL,
        created_at_utc  TEXT NOT NULL,
        PRIMARY KEY (src_id, dst_id, link_type),
        FOREIGN KEY (src_id) REFERENCES ltm_memories(id),
        FOREIGN KEY (dst_id) REFERENCES ltm_memories(id)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS consolidation_runs (
        run_id                TEXT PRIMARY KEY,
        stage                 TEXT NOT NULL,
        owner_scope           TEXT NOT NULL DEFAULT '',
        status                TEXT NOT NULL DEFAULT 'completed',
        stm_processed         INTEGER NOT NULL DEFAULT 0,
        ltm_created           INTEGER NOT NULL DEFAULT 0,
        ltm_superseded        INTEGER NOT NULL DEFAULT 0,
        links_upserted        INTEGER NOT NULL DEFAULT 0,
        started_at            REAL NOT NULL,
        finished_at           REAL,
        started_at_utc        TEXT NOT NULL,
        finished_at_utc       TEXT NOT NULL DEFAULT '',
        attribution_json      TEXT NOT NULL DEFAULT '{}',
        detail_json           TEXT NOT NULL DEFAULT '{}'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS vector_meta (
        key   TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_stm_owner_vis_created ON stm_memories(owner_scope, visibility, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_stm_session_owner_created ON stm_memories(session_id, owner_scope, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_stm_turn_id ON stm_memories(turn_id)",
    "CREATE INDEX IF NOT EXISTS idx_stm_source_turn_id ON stm_memories(source_turn_id)",
    "CREATE INDEX IF NOT EXISTS idx_stm_consolidated ON stm_memories(consolidated, created_at)",
    "CREATE INDEX IF NOT EXISTS idx_stm_evidence ON stm_memories(evidence)",
    "CREATE INDEX IF NOT EXISTS idx_ltm_id_alias ON ltm_memories(ltm_id)",
    "CREATE INDEX IF NOT EXISTS idx_ltm_owner_vis_status ON ltm_memories(owner_scope, visibility, status, updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_ltm_block_claim ON ltm_memories(source_block_id, source_claim_id, status)",
    "CREATE INDEX IF NOT EXISTS idx_ltm_evidence ON ltm_memories(evidence)",
    "CREATE INDEX IF NOT EXISTS idx_ltm_links_src ON ltm_links(src_id, link_type)",
    "CREATE INDEX IF NOT EXISTS idx_ltm_links_dst ON ltm_links(dst_id, link_type)",
    "CREATE INDEX IF NOT EXISTS idx_consolidation_stage_started ON consolidation_runs(stage, started_at)",
)


def resolve_vectors_db_path(path: str | Path | None = None) -> Path:
    if path is not None:
        return Path(path)
    return get_data_dir() / "db" / "memory_vectors.sqlite"


def _present_user_tables(con: sqlite3.Connection) -> set[str]:
    rows = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {str(r[0]) for r in rows}


def _migrate_vectors_schema(con: sqlite3.Connection) -> None:
    """Idempotently ensure `por-` and compatibility columns exist on existing DBs."""
    stm_cols = {str(r["name"]) for r in con.execute("PRAGMA table_info(stm_memories)").fetchall()}
    ltm_cols = {str(r["name"]) for r in con.execute("PRAGMA table_info(ltm_memories)").fetchall()}
    con.execute("BEGIN IMMEDIATE")
    try:
        if "prev_stm_id" not in stm_cols:
            con.execute("ALTER TABLE stm_memories ADD COLUMN prev_stm_id TEXT NOT NULL DEFAULT ''")
        if "delta_seconds" not in stm_cols:
            con.execute("ALTER TABLE stm_memories ADD COLUMN delta_seconds REAL")
        if "por_prev_id" not in stm_cols:
            con.execute("ALTER TABLE stm_memories ADD COLUMN por_prev_id TEXT NOT NULL DEFAULT ''")
        if "por_next_id" not in stm_cols:
            con.execute("ALTER TABLE stm_memories ADD COLUMN por_next_id TEXT NOT NULL DEFAULT ''")
        if "por_thread_key" not in stm_cols:
            con.execute("ALTER TABLE stm_memories ADD COLUMN por_thread_key TEXT NOT NULL DEFAULT ''")
        if "labile" not in ltm_cols:
            con.execute("ALTER TABLE ltm_memories ADD COLUMN labile INTEGER NOT NULL DEFAULT 0")
        if "labile_reason" not in ltm_cols:
            con.execute("ALTER TABLE ltm_memories ADD COLUMN labile_reason TEXT NOT NULL DEFAULT ''")
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def open_vectors_db(
    path: str | Path | None = None,
    *,
    readonly: bool = False,
) -> sqlite3.Connection:
    """Open `memory_vectors.sqlite` enforcing WAL, `busy_timeout=5000`, and exact 5-table schema guard."""
    resolved = resolve_vectors_db_path(path)
    if readonly:
        if not resolved.is_file():
            raise FileNotFoundError(f"vectors database does not exist for read-only open: {resolved}")
        uri = f"{resolved.resolve().as_uri()}?mode=ro"
        con = sqlite3.connect(uri, uri=True, isolation_level=None, timeout=30.0)
        con.row_factory = sqlite3.Row
        try:
            con.execute("PRAGMA busy_timeout=5000")
            con.execute("PRAGMA query_only=ON")
            present = _present_user_tables(con)
            extra = present - VECTORS_EXPECTED_TABLES
            missing = VECTORS_EXPECTED_TABLES - present
            if extra or missing:
                raise SchemaError(
                    f"schema mismatch in read-only {resolved.name}: extra={sorted(extra)} missing={sorted(missing)}"
                )
        except Exception:
            con.close()
            raise
        return con

    resolved.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(resolved), isolation_level=None, timeout=30.0)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("PRAGMA busy_timeout=5000")

        present_before = _present_user_tables(con)
        extra_before = present_before - VECTORS_EXPECTED_TABLES
        if extra_before:
            raise SchemaError(
                f"refusing to open {resolved.name}: unexpected tables {sorted(extra_before)}"
            )

        con.execute("BEGIN IMMEDIATE")
        try:
            for stmt in _VECTORS_SCHEMA_STATEMENTS:
                con.execute(stmt)
            con.execute("COMMIT")
        except Exception:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise

        _migrate_vectors_schema(con)

        present_after = _present_user_tables(con)
        extra_after = present_after - VECTORS_EXPECTED_TABLES
        missing_after = VECTORS_EXPECTED_TABLES - present_after
        if extra_after or missing_after:
            raise SchemaError(
                f"schema mismatch in {resolved.name}: extra={sorted(extra_after)} missing={sorted(missing_after)}"
            )
    except Exception:
        con.close()
        raise
    return con


def open_vectors_db_query_only(path: str | Path | None = None) -> sqlite3.Connection:
    """Open an existing `memory_vectors.sqlite` strictly read-only via `PRAGMA query_only=ON`.

    Safer than URI `?mode=ro` on live Windows WAL databases (avoids `-shm` open races)
    while enforcing kernel-level read-only protection so any write raises `OperationalError`.
    """
    resolved = resolve_vectors_db_path(path)
    if not resolved.is_file():
        raise FileNotFoundError(f"vectors database does not exist for read-only open: {resolved}")
    con = sqlite3.connect(str(resolved), isolation_level=None, timeout=30.0)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA busy_timeout=5000")
        con.execute("PRAGMA query_only=ON")
        present = _present_user_tables(con)
        extra = present - VECTORS_EXPECTED_TABLES
        missing = VECTORS_EXPECTED_TABLES - present
        if extra or missing:
            raise SchemaError(
                f"schema mismatch in read-only {resolved.name}: extra={sorted(extra)} missing={sorted(missing)}"
            )
    except Exception:
        con.close()
        raise
    return con


# ---------------------------------------------------------------------------
# Pure-Python IEEE-754 float32 vector packing & unit cosine math
# ---------------------------------------------------------------------------


def pack_f32_vector(vec: Sequence[float]) -> bytes:
    """Pack a non-empty sequence of finite floats into little-endian IEEE-754 float32 bytes."""
    vals = [float(x) for x in vec]
    if not vals:
        raise ValueError("vector must be non-empty")
    for x in vals:
        if not math.isfinite(x):
            raise ValueError(f"vector contains non-finite value: {x!r}")
    return struct.pack(f"<{len(vals)}f", *vals)


def unpack_f32_vector(blob: bytes | memoryview) -> tuple[float, ...]:
    """Unpack little-endian IEEE-754 float32 bytes into a tuple of floats."""
    raw = bytes(blob)
    if not raw or (len(raw) % 4) != 0:
        raise ValueError(f"invalid float32 vector blob length: {len(raw)}")
    count = len(raw) // 4
    return struct.unpack(f"<{count}f", raw)


def cosine_similarity_unit(a: Sequence[float], b: Sequence[float]) -> float:
    """Compute cosine similarity for two equal-length vectors (normalizing defensively)."""
    if len(a) != len(b) or not a:
        raise ValueError(
            f"cosine_similarity_unit requires equal non-empty lengths (got {len(a)} vs {len(b)})"
        )
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        fx = float(x)
        fy = float(y)
        dot += fx * fy
        na += fx * fx
        nb += fy * fy
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    if abs(na - 1.0) <= 1e-4 and abs(nb - 1.0) <= 1e-4:
        sim = dot
    else:
        sim = dot / math.sqrt(na * nb)
    return max(-1.0, min(1.0, sim))


def _coerce_vector_blob(
    vec: Sequence[float] | bytes | memoryview,
) -> tuple[bytes, int]:
    if isinstance(vec, (bytes, memoryview)):
        raw = bytes(vec)
        if not raw or (len(raw) % 4) != 0:
            raise ValueError(f"invalid float32 vector blob length: {len(raw)}")
        return raw, len(raw) // 4
    blob = pack_f32_vector(vec)
    return blob, len(blob) // 4


def _resolve_epoch(created_at: float | None, now_utc: dt.datetime | None) -> tuple[float, str]:
    if created_at is not None:
        ts = float(created_at)
    elif now_utc is not None:
        d = now_utc if now_utc.tzinfo is not None else now_utc.replace(tzinfo=dt.timezone.utc)
        ts = d.timestamp()
    else:
        ts = time.time()
    return ts, format_epoch_utc(ts)


def _normalize_visibility(raw: str) -> str:
    vis = str(raw or "private").strip().lower()
    if vis not in VALID_VISIBILITIES:
        raise ValueError(f"invalid visibility {raw!r}; expected one of {sorted(VALID_VISIBILITIES)}")
    return vis


def _normalize_scope(raw: str) -> str:
    scope = str(raw or "").strip().lower()
    if not scope:
        raise ValueError("owner_scope must be a non-empty string")
    return scope


# ---------------------------------------------------------------------------
# Insert / Update helpers
# ---------------------------------------------------------------------------


def insert_stm_memory(
    con: sqlite3.Connection,
    *,
    owner_scope: str,
    text: str,
    vector: Sequence[float] | bytes | None = None,
    embedding: Sequence[float] | bytes | None = None,
    embedding_model: str = "",
    embedding_dim: int | None = None,
    session_id: str = "",
    source_session_id: str = "",
    turn_id: str = "",
    source_turn_id: str = "",
    visibility: str = "private",
    kind: str = "turn_pair",
    source_kind: str = "turn",
    source_url: str = "",
    evidence: str = "",
    salience: float = 0.5,
    stability_days: float = 3.0,
    emotion: str = "",
    stm_id: str | None = None,
    memory_id: str | None = None,
    id: str | None = None,
    prev_stm_id: str | None = None,
    delta_seconds: float | None = None,
    por_prev_id: str | None = None,
    por_next_id: str = "",
    por_thread_key: str = "",
    producer_json: str = "{}",
    metadata: dict[str, Any] | None = None,
    created_at: float | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Insert an STM row, auto-computing `prev_stm_id` & `delta_seconds` within `(session_id, owner_scope)`."""
    scope = _normalize_scope(owner_scope)
    vis = _normalize_visibility(visibility)
    clean_text = str(text or "").strip()
    if not clean_text:
        raise ValueError("STM memory text must be non-empty")

    raw_vec = vector if vector is not None else embedding
    if raw_vec is None:
        raise ValueError("insert_stm_memory requires 'vector' (or 'embedding')")
    blob, dim = _coerce_vector_blob(raw_vec)
    if embedding_dim is not None and int(embedding_dim) != dim:
        raise ValueError(f"embedding_dim ({embedding_dim}) does not match packed vector dim ({dim})")

    sid = str(session_id or source_session_id or "").strip()
    tid = str(turn_id or source_turn_id or "").strip()
    row_id = str(stm_id or memory_id or id or f"stm_{uuid.uuid4().hex[:12]}").strip()
    ts, ts_iso = _resolve_epoch(created_at, now_utc)
    meta_json = json.dumps(metadata or {}, ensure_ascii=False)

    explicit_prev = prev_stm_id if prev_stm_id is not None else por_prev_id
    eff_delta = float(delta_seconds) if delta_seconds is not None else None

    con.execute("BEGIN IMMEDIATE")
    try:
        resolved_prev = str(explicit_prev or "").strip()
        if explicit_prev is None and sid:
            prior = con.execute(
                "SELECT id, created_at FROM stm_memories "
                "WHERE session_id = ? AND owner_scope = ? AND id != ? "
                "ORDER BY created_at DESC, rowid DESC LIMIT 1",
                (sid, scope, row_id),
            ).fetchone()
            if prior is not None:
                resolved_prev = str(prior["id"])
                if eff_delta is None:
                    eff_delta = max(0.0, ts - float(prior["created_at"]))
        elif resolved_prev and eff_delta is None:
            prior_row = con.execute(
                "SELECT created_at FROM stm_memories WHERE id = ?",
                (resolved_prev,),
            ).fetchone()
            if prior_row is not None:
                eff_delta = max(0.0, ts - float(prior_row["created_at"]))

        con.execute(
            "INSERT OR REPLACE INTO stm_memories("
            "id, stm_id, session_id, source_session_id, turn_id, source_turn_id, "
            "owner_scope, visibility, kind, source_kind, source_url, text, evidence, "
            "salience, stability_days, emotion, vector, embedding, embedding_dim, embedding_model, "
            "prev_stm_id, delta_seconds, por_prev_id, por_next_id, por_thread_key, "
            "created_at, created_at_utc, producer_json, metadata_json"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                row_id,
                row_id,
                sid,
                sid,
                tid,
                tid,
                scope,
                vis,
                str(kind or "turn_pair"),
                str(source_kind or "turn"),
                str(source_url or ""),
                clean_text,
                str(evidence or ""),
                float(salience),
                float(stability_days),
                str(emotion or ""),
                blob,
                blob,
                dim,
                str(embedding_model or ""),
                resolved_prev,
                eff_delta,
                resolved_prev,
                str(por_next_id or ""),
                str(por_thread_key or (f"session:{sid}" if sid else "")),
                ts,
                ts_iso,
                str(producer_json or "{}"),
                meta_json,
            ),
        )
        if resolved_prev:
            con.execute(
                "UPDATE stm_memories SET por_next_id = ? WHERE id = ? AND por_next_id = ''",
                (row_id, resolved_prev),
            )
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise

    return {
        "id": row_id,
        "stm_id": row_id,
        "session_id": sid,
        "turn_id": tid,
        "owner_scope": scope,
        "visibility": vis,
        "prev_stm_id": resolved_prev,
        "delta_seconds": eff_delta,
        "embedding_dim": dim,
        "created_at": ts,
        "created_at_utc": ts_iso,
    }


def insert_ltm_memory(
    con: sqlite3.Connection,
    *,
    owner_scope: str,
    text: str,
    vector: Sequence[float] | bytes | None = None,
    embedding: Sequence[float] | bytes | None = None,
    embedding_model: str = "",
    embedding_dim: int | None = None,
    visibility: str = "private",
    kind: str = "episodic_summary",
    source_kind: str = "library",
    summary: str = "",
    block_id: str = "",
    source_block_id: str = "",
    claim_id: str = "",
    source_claim_id: str = "",
    source_url: str = "",
    evidence: str = "",
    source_stm_ids: Sequence[str] = (),
    source_refs: Sequence[str] = (),
    salience: float = 0.5,
    stability_days: float = 30.0,
    strength: float = 1.0,
    confidence: float = 1.0,
    status: str = "active",
    ltm_id: str | None = None,
    memory_id: str | None = None,
    id: str | None = None,
    producer_json: str = "{}",
    metadata: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
    created_at: float | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Insert or upsert an LTM memory row in `ltm_memories`."""
    scope = _normalize_scope(owner_scope)
    vis = _normalize_visibility(visibility)
    st = str(status or "active").strip().lower()
    if st not in VALID_LTM_STATUSES:
        raise ValueError(f"invalid LTM status {status!r}; expected one of {sorted(VALID_LTM_STATUSES)}")
    clean_text = str(text or "").strip()
    if not clean_text:
        raise ValueError("LTM memory text must be non-empty")

    raw_vec = vector if vector is not None else embedding
    if raw_vec is None:
        raise ValueError("insert_ltm_memory requires 'vector' (or 'embedding')")
    blob, dim = _coerce_vector_blob(raw_vec)
    if embedding_dim is not None and int(embedding_dim) != dim:
        raise ValueError(f"embedding_dim ({embedding_dim}) does not match packed vector dim ({dim})")

    row_id = str(ltm_id or memory_id or id or f"ltm_{uuid.uuid4().hex[:12]}").strip()
    bid = str(block_id or source_block_id or "").strip().lower()
    cid = str(claim_id or source_claim_id or "").strip()
    refs = list(source_stm_ids) if source_stm_ids else list(source_refs)
    merged_meta = dict(metadata or meta or {})
    ts, ts_iso = _resolve_epoch(created_at, now_utc)

    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(
            "INSERT OR REPLACE INTO ltm_memories("
            "id, ltm_id, owner_scope, visibility, kind, source_kind, "
            "block_id, source_block_id, claim_id, source_claim_id, source_url, "
            "text, summary, evidence, source_stm_ids_json, salience, stability_days, "
            "strength, confidence, status, vector, embedding, embedding_dim, embedding_model, "
            "created_at, created_at_utc, updated_at, producer_json, metadata_json"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                row_id,
                row_id,
                scope,
                vis,
                str(kind or "episodic_summary"),
                str(source_kind or "library"),
                bid,
                bid,
                cid,
                cid,
                str(source_url or ""),
                clean_text,
                str(summary or ""),
                str(evidence or ""),
                json.dumps([str(x) for x in refs if str(x).strip()], ensure_ascii=False),
                float(salience),
                float(stability_days),
                float(strength),
                float(confidence),
                st,
                blob,
                blob,
                dim,
                str(embedding_model or ""),
                ts,
                ts_iso,
                ts,
                str(producer_json or "{}"),
                json.dumps(merged_meta, ensure_ascii=False),
            ),
        )
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise

    return {
        "id": row_id,
        "ltm_id": row_id,
        "owner_scope": scope,
        "visibility": vis,
        "kind": str(kind or "episodic_summary"),
        "status": st,
        "embedding_dim": dim,
        "created_at": ts,
        "created_at_utc": ts_iso,
    }


def supersede_ltm_memory(
    con: sqlite3.Connection,
    old_ltm_id: str,
    new_ltm_id: str,
    *,
    updated_at: float | None = None,
    now_utc: dt.datetime | None = None,
) -> bool:
    """Mark `old_ltm_id` as `superseded` pointing to `new_ltm_id` (non-destructive)."""
    ts, _ = _resolve_epoch(updated_at, now_utc)
    con.execute("BEGIN IMMEDIATE")
    try:
        cur = con.execute(
            "UPDATE ltm_memories SET status = 'superseded', superseded_by = ?, updated_at = ? "
            "WHERE id = ?",
            (str(new_ltm_id).strip(), ts, str(old_ltm_id).strip()),
        )
        con.execute("COMMIT")
        return cur.rowcount == 1
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def upsert_ltm_link(
    con: sqlite3.Connection,
    src_ltm_id: str | None = None,
    dst_ltm_id: str | None = None,
    link_type: str = "supports",
    *,
    source_ltm_id: str | None = None,
    target_ltm_id: str | None = None,
    src_id: str | None = None,
    dst_id: str | None = None,
    weight: float = 1.0,
    rationale: str = "",
    note: str = "",
    created_by: str = "",
    created_at: float | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Atomically insert or update a directed link in `ltm_links`."""
    src = str(src_ltm_id or source_ltm_id or src_id or "").strip()
    dst = str(dst_ltm_id or target_ltm_id or dst_id or "").strip()
    ltype = str(link_type or "").strip().lower()
    if not src or not dst:
        raise ValueError("upsert_ltm_link requires non-empty source and destination LTM IDs")
    if src == dst:
        raise ValueError("upsert_ltm_link refuses self-referential edges")
    if ltype not in VALID_LTM_LINK_TYPES:
        raise ValueError(
            f"invalid link_type {link_type!r}; expected one of {sorted(VALID_LTM_LINK_TYPES)}"
        )
    text_note = str(note or rationale or "").strip()
    ts, ts_iso = _resolve_epoch(created_at, now_utc)

    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(
            "INSERT INTO ltm_links("
            "src_id, dst_id, src_ltm_id, dst_ltm_id, link_type, weight, "
            "created_by, note, rationale, created_at, created_at_utc"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(src_id, dst_id, link_type) DO UPDATE SET "
            "  weight = excluded.weight, "
            "  created_by = COALESCE(NULLIF(excluded.created_by, ''), ltm_links.created_by), "
            "  note = COALESCE(NULLIF(excluded.note, ''), ltm_links.note), "
            "  rationale = COALESCE(NULLIF(excluded.rationale, ''), ltm_links.rationale), "
            "  created_at = excluded.created_at, "
            "  created_at_utc = excluded.created_at_utc",
            (src, dst, src, dst, ltype, float(weight), str(created_by or ""), text_note, text_note, ts, ts_iso),
        )
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise

    return {
        "src_id": src,
        "dst_id": dst,
        "src_ltm_id": src,
        "dst_ltm_id": dst,
        "link_type": ltype,
        "weight": float(weight),
        "created_by": str(created_by or ""),
        "note": text_note,
        "rationale": text_note,
        "created_at": ts,
        "created_at_utc": ts_iso,
    }


# ---------------------------------------------------------------------------
# Hard Symmetric SQL Visibility Wall Queries
# ---------------------------------------------------------------------------


def _build_visibility_sql_clause(
    *,
    viewer_scope: str,
    include_external: bool,
    allowed_visibilities: Sequence[str] | None,
    table_alias: str = "",
) -> tuple[str, list[Any]]:
    """Build the SQL symmetric visibility wall predicate executed BEFORE any scoring.

    Guarantee:
    - Any private row (`private`, `private_to_owner`, `primary`, `guest_only`) is ONLY
      returned when `owner_scope = viewer_scope`.
    - Cross-scope rows require `visibility IN ('shared', 'external')` (or `('shared',)`
      when `include_external=False`).
    """
    pfx = f"{table_alias}." if table_alias else ""
    scope = _normalize_scope(viewer_scope)

    if allowed_visibilities is not None:
        clean_vis = [str(v).strip().lower() for v in allowed_visibilities if str(v).strip().lower() in VALID_VISIBILITIES]
        if not clean_vis:
            return "1 = 0", []
        cross = [v for v in clean_vis if v in CROSS_SCOPE_VISIBILITIES and (include_external or v != "external")]
        priv = [v for v in clean_vis if v in PRIVATE_VISIBILITIES]
        branches: list[str] = []
        params: list[Any] = []
        if priv:
            ph = ",".join("?" for _ in priv)
            branches.append(f"({pfx}owner_scope = ? AND {pfx}visibility IN ({ph}))")
            params.append(scope)
            params.extend(priv)
        if cross:
            ph = ",".join("?" for _ in cross)
            branches.append(f"({pfx}visibility IN ({ph}))")
            params.extend(cross)
        if not branches:
            return "1 = 0", []
        return "(" + " OR ".join(branches) + ")", params

    if include_external:
        return f"({pfx}owner_scope = ? OR {pfx}visibility IN ('shared', 'external'))", [scope]
    return f"({pfx}owner_scope = ? OR {pfx}visibility = 'shared')", [scope]


def _build_evidence_sql_clause(
    evidences: Sequence[str] | None,
    *,
    allow_beliefs_bypass: bool = False,
) -> tuple[str | None, list[Any]]:
    """Build optional SQL `evidence IN (...)` predicate (beliefs bypass when enabled)."""
    if evidences is None:
        return None, []
    clean_ev: list[str] = []
    for raw in evidences:
        tok = str(raw).strip().upper()
        if not tok:
            continue
        if tok not in VALID_RECALL_EVIDENCES:
            raise ValueError(
                f"invalid evidence {raw!r}; expected one of {sorted(VALID_RECALL_EVIDENCES)}"
            )
        if tok not in clean_ev:
            clean_ev.append(tok)

    beliefs_expr = "(kind = 'belief_pointer' OR source_block_id = 'beliefs' OR block_id = 'beliefs')"
    if not clean_ev:
        return (beliefs_expr if allow_beliefs_bypass else "1 = 0"), []
    ph = ",".join("?" for _ in clean_ev)
    ev_expr = f"UPPER(evidence) IN ({ph})"
    if allow_beliefs_bypass:
        return f"({ev_expr} OR {beliefs_expr})", clean_ev
    return ev_expr, clean_ev


def query_visible_stm(
    con: sqlite3.Connection,
    query_vector: Sequence[float] | None = None,
    *,
    viewer_scope: str | None = None,
    viewer_username: str | None = None,
    owner_scope: str | None = None,
    is_primary: bool | None = None,
    allowed_visibilities: Sequence[str] | None = None,
    evidences: Sequence[str] | None = None,
    min_cosine: float = 0.0,
    limit: int | None = None,
    embedding_model: str | None = None,
    session_id: str | None = None,
    exclude_turn_ids: Sequence[str] = (),
    include_external: bool = True,
    include_vector: bool = False,
    logs_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Query `stm_memories` strictly behind the symmetric SQL visibility wall BEFORE any scoring."""
    _ = is_primary  # Visibility wall is symmetric for primary AND guest accounts alike!
    eff_scope = viewer_scope or viewer_username or owner_scope
    if not eff_scope:
        raise ValueError("query_visible_stm requires 'viewer_scope' (or 'viewer_username')")

    vis_sql, params = _build_visibility_sql_clause(
        viewer_scope=eff_scope,
        include_external=include_external,
        allowed_visibilities=allowed_visibilities,
    )
    clauses = [vis_sql]
    ev_sql, ev_params = _build_evidence_sql_clause(evidences, allow_beliefs_bypass=False)
    if ev_sql is not None:
        clauses.append(ev_sql)
        params.extend(ev_params)
    if embedding_model:
        clauses.append("embedding_model = ?")
        params.append(str(embedding_model).strip())
    if session_id:
        clauses.append("session_id = ?")
        params.append(str(session_id).strip())
    excl = [str(t) for t in exclude_turn_ids if str(t).strip()]
    if excl:
        ph = ",".join("?" for _ in excl)
        clauses.append(f"turn_id NOT IN ({ph})")
        params.extend(excl)

    sql = f"SELECT * FROM stm_memories WHERE {' AND '.join(clauses)} ORDER BY created_at DESC, rowid DESC"
    rows = con.execute(sql, params).fetchall()

    if query_vector is None:
        out = [dict(r) for r in rows]
        return out[: max(0, int(limit))] if limit is not None else out

    qvec = [float(x) for x in query_vector]
    qdim = len(qvec)
    scored: list[dict[str, Any]] = []
    dim_mismatch_dropped = 0
    seen_row_dims: set[int] = set()
    for r in rows:
        rdim = int(r["embedding_dim"])
        if rdim != qdim:
            dim_mismatch_dropped += 1
            seen_row_dims.add(rdim)
            continue
        rvec = unpack_f32_vector(r["vector"])
        cos = cosine_similarity_unit(qvec, rvec)
        if cos < float(min_cosine):
            continue
        item = dict(r)
        if not include_vector:
            item.pop("vector", None)
            item.pop("embedding", None)
        item["cosine"] = cos
        item["similarity"] = cos
        scored.append(item)

    if dim_mismatch_dropped > 0:
        try:
            from companion.logging_store import log_companion_event

            log_companion_event(
                category="memory",
                level="warning",
                message=(
                    f"query_visible_stm skipped {dim_mismatch_dropped} row(s) due to "
                    f"embedding dimension mismatch (query_dim={qdim}, row_dims={sorted(seen_row_dims)})"
                ),
                detail={
                    "table": "stm_memories",
                    "dropped_count": dim_mismatch_dropped,
                    "query_dim": qdim,
                    "row_dims": sorted(seen_row_dims),
                },
                logs_dir=logs_dir,
            )
        except Exception:
            pass

    scored.sort(key=lambda d: (-float(d["cosine"]), -float(d.get("created_at") or 0.0), str(d["id"])))
    cap = 5 if limit is None else max(0, int(limit))
    return scored[:cap]


def query_visible_ltm(
    con: sqlite3.Connection,
    query_vector: Sequence[float] | None = None,
    *,
    viewer_scope: str | None = None,
    viewer_username: str | None = None,
    owner_scope: str | None = None,
    is_primary: bool | None = None,
    allowed_visibilities: Sequence[str] | None = None,
    evidences: Sequence[str] | None = None,
    include_beliefs: bool = True,
    min_cosine: float = 0.0,
    limit: int | None = None,
    status: str = "active",
    kinds: Sequence[str] | None = None,
    embedding_model: str | None = None,
    include_external: bool = True,
    include_vector: bool = False,
    logs_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Query `ltm_memories` strictly behind the symmetric SQL visibility wall BEFORE any scoring."""
    _ = is_primary  # Symmetric visibility wall applies identically to primary & guests.
    eff_scope = viewer_scope or viewer_username or owner_scope
    if not eff_scope:
        raise ValueError("query_visible_ltm requires 'viewer_scope' (or 'viewer_username')")

    vis_sql, params = _build_visibility_sql_clause(
        viewer_scope=eff_scope,
        include_external=include_external,
        allowed_visibilities=allowed_visibilities,
    )
    clauses = [vis_sql]
    if status:
        clauses.append("status = ?")
        params.append(str(status).strip().lower())
    ev_sql, ev_params = _build_evidence_sql_clause(
        evidences, allow_beliefs_bypass=include_beliefs
    )
    if ev_sql is not None:
        clauses.append(ev_sql)
        params.extend(ev_params)
    if kinds:
        clean_k = [str(k).strip().lower() for k in kinds if str(k).strip()]
        if clean_k:
            ph = ",".join("?" for _ in clean_k)
            clauses.append(f"kind IN ({ph})")
            params.extend(clean_k)
    if embedding_model:
        clauses.append("embedding_model = ?")
        params.append(str(embedding_model).strip())

    sql = f"SELECT * FROM ltm_memories WHERE {' AND '.join(clauses)} ORDER BY updated_at DESC, rowid DESC"
    rows = con.execute(sql, params).fetchall()

    if query_vector is None:
        out = [dict(r) for r in rows]
        return out[: max(0, int(limit))] if limit is not None else out

    qvec = [float(x) for x in query_vector]
    qdim = len(qvec)
    scored: list[dict[str, Any]] = []
    dim_mismatch_dropped = 0
    seen_row_dims: set[int] = set()
    for r in rows:
        rdim = int(r["embedding_dim"])
        if rdim != qdim:
            dim_mismatch_dropped += 1
            seen_row_dims.add(rdim)
            continue
        rvec = unpack_f32_vector(r["vector"])
        cos = cosine_similarity_unit(qvec, rvec)
        if cos < float(min_cosine):
            continue
        item = dict(r)
        if not include_vector:
            item.pop("vector", None)
            item.pop("embedding", None)
        item["cosine"] = cos
        item["similarity"] = cos
        scored.append(item)

    if dim_mismatch_dropped > 0:
        try:
            from companion.logging_store import log_companion_event

            log_companion_event(
                category="memory",
                level="warning",
                message=(
                    f"query_visible_ltm skipped {dim_mismatch_dropped} row(s) due to "
                    f"embedding dimension mismatch (query_dim={qdim}, row_dims={sorted(seen_row_dims)})"
                ),
                detail={
                    "table": "ltm_memories",
                    "dropped_count": dim_mismatch_dropped,
                    "query_dim": qdim,
                    "row_dims": sorted(seen_row_dims),
                },
                logs_dir=logs_dir,
            )
        except Exception:
            pass

    scored.sort(key=lambda d: (-float(d["cosine"]), -float(d.get("updated_at") or 0.0), str(d["id"])))
    cap = 5 if limit is None else max(0, int(limit))
    return scored[:cap]


def get_visible_linked_ltm(
    con: sqlite3.Connection,
    *,
    viewer_scope: str | None = None,
    viewer_username: str | None = None,
    is_primary: bool | None = None,
    ltm_id: str | None = None,
    seed_ltm_ids: Sequence[str] = (),
    link_types: Sequence[str] | None = None,
    limit: int = 10,
    include_external: bool = True,
) -> list[dict[str, Any]]:
    """Return 1-hop linked active LTM neighbors enforcing the symmetric SQL visibility wall on BOTH endpoints."""
    _ = is_primary
    eff_scope = viewer_scope or viewer_username
    if not eff_scope:
        raise ValueError("get_visible_linked_ltm requires 'viewer_scope' (or 'viewer_username')")

    seeds = [str(s).strip() for s in seed_ltm_ids if str(s).strip()]
    if ltm_id and str(ltm_id).strip() not in seeds:
        seeds.append(str(ltm_id).strip())
    if not seeds:
        return []

    seed_vis_sql, seed_vis_params = _build_visibility_sql_clause(
        viewer_scope=eff_scope,
        include_external=include_external,
        allowed_visibilities=None,
        table_alias="s",
    )
    nbr_vis_sql, nbr_vis_params = _build_visibility_sql_clause(
        viewer_scope=eff_scope,
        include_external=include_external,
        allowed_visibilities=None,
        table_alias="n",
    )

    seed_ph = ",".join("?" for _ in seeds)
    ltype_clause = ""
    ltype_params: list[Any] = []
    if link_types:
        clean_lt = [str(t).strip().lower() for t in link_types if str(t).strip()]
        if clean_lt:
            lt_ph = ",".join("?" for _ in clean_lt)
            ltype_clause = f" AND l.link_type IN ({lt_ph})"
            ltype_params.extend(clean_lt)

    sql = (
        "SELECT DISTINCT n.id, n.ltm_id, n.owner_scope, n.visibility, n.kind, "
        "       n.source_block_id, n.source_claim_id, n.text, n.summary, n.status, "
        "       n.created_at_utc, l.src_id, l.dst_id, l.link_type, l.weight, l.note, l.rationale "
        "FROM ltm_links l "
        "JOIN ltm_memories s ON (l.src_id = s.id OR l.dst_id = s.id) "
        "JOIN ltm_memories n ON ((l.src_id = s.id AND l.dst_id = n.id) OR (l.dst_id = s.id AND l.src_id = n.id)) "
        f"WHERE s.id IN ({seed_ph}) "
        f"  AND {seed_vis_sql} "
        f"  AND {nbr_vis_sql} "
        "  AND n.status = 'active' "
        f"  AND n.id NOT IN ({seed_ph})"
        f"{ltype_clause} "
        "ORDER BY l.weight DESC, n.updated_at DESC LIMIT ?"
    )
    params: list[Any] = [
        *seeds,
        *seed_vis_params,
        *nbr_vis_params,
        *seeds,
        *ltype_params,
        max(1, int(limit)),
    ]
    rows = con.execute(sql, params).fetchall()
    return [dict(r) for r in rows]


# ---------------------------------------------------------------------------
# Consolidation run ledger & vector_meta
# ---------------------------------------------------------------------------


def record_consolidation_run(
    con: sqlite3.Connection,
    *,
    stage: str,
    status: str = "completed",
    owner_scope: str = "",
    scopes: Sequence[str] = (),
    stm_processed: int = 0,
    clusters_evaluated: int = 0,
    ltm_created: int = 0,
    promoted_count: int = 0,
    reinforced_count: int = 0,
    ltm_superseded: int = 0,
    superseded_count: int = 0,
    links_upserted: int = 0,
    contradictions_linked: int = 0,
    stm_pruned: int = 0,
    started_at: float | None = None,
    finished_at: float | None = None,
    attribution: dict[str, Any] | None = None,
    detail: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
    run_id: str | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append an auditable run row to `consolidation_runs`."""
    rid = str(run_id or f"run_{uuid.uuid4().hex[:12]}").strip()
    start_ts, start_iso = _resolve_epoch(started_at, now_utc)
    fin_ts = float(finished_at) if finished_at is not None else start_ts
    fin_iso = format_epoch_utc(fin_ts)

    eff_scope = owner_scope.strip().lower() if owner_scope else ",".join(str(s) for s in scopes)
    eff_stm = int(stm_processed or clusters_evaluated)
    eff_created = int(ltm_created or promoted_count)
    eff_sup = int(ltm_superseded or superseded_count)
    eff_links = int(links_upserted or contradictions_linked)
    merged_detail = dict(detail or meta or {})
    if scopes:
        merged_detail.setdefault("scopes", list(scopes))
    if reinforced_count:
        merged_detail.setdefault("reinforced_count", int(reinforced_count))
    if stm_pruned:
        merged_detail.setdefault("stm_pruned", int(stm_pruned))

    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(
            "INSERT OR REPLACE INTO consolidation_runs("
            "run_id, stage, owner_scope, status, stm_processed, ltm_created, "
            "ltm_superseded, links_upserted, started_at, finished_at, "
            "started_at_utc, finished_at_utc, attribution_json, detail_json"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                rid,
                str(stage).strip().lower(),
                eff_scope,
                str(status).strip().lower(),
                eff_stm,
                eff_created,
                eff_sup,
                eff_links,
                start_ts,
                fin_ts,
                start_iso,
                fin_iso,
                json.dumps(attribution or {}, ensure_ascii=False),
                json.dumps(merged_detail, ensure_ascii=False),
            ),
        )
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise

    return {
        "run_id": rid,
        "stage": str(stage).strip().lower(),
        "owner_scope": eff_scope,
        "status": str(status).strip().lower(),
        "stm_processed": eff_stm,
        "ltm_created": eff_created,
        "ltm_superseded": eff_sup,
        "links_upserted": eff_links,
        "started_at_utc": start_iso,
        "finished_at_utc": fin_iso,
    }


def get_vector_meta(con: sqlite3.Connection, key: str) -> str | None:
    row = con.execute("SELECT value FROM vector_meta WHERE key = ?", (str(key),)).fetchone()
    return str(row["value"]) if row is not None else None


def set_vector_meta(con: sqlite3.Connection, key: str, value: str) -> None:
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(
            "INSERT INTO vector_meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (str(key), str(value)),
        )
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
