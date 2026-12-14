"""Build 1 (Spec v3) Audit Shelf Store, SQL Privacy Projection & Immutable Snapshot Builder.

Hard Invariants:
- Trust-boundary SQLite store (`data/audit/audit.sqlite`) with WAL mode, `busy_timeout=5000`,
  `foreign_keys=ON`, and exact 5-table `SchemaError` guard (`AUDIT_EXPECTED_TABLES`).
  (`event_adjudications` is deferred to Phase 3; `refusal_observed` boolean is forbidden.)
- `fetch_public_floor_turns` opens `turns.sqlite` strictly read-only (`?mode=ro`,
  `PRAGMA query_only=ON`), never mutating its 3-table schema, selecting only safe columns,
  filtering strictly `LOWER(COALESCE(s.owner_username, '')) = LOWER(:primary_username)`
  (excluding named guests AND empty/NULL-owner rows while reporting `dropped_unattributed_turns`),
  `t.status = 'done'`, `t.diary_recorded = 0`, and diary-metadata-referenced `turn_id`s
  (never decoding `body_b64`), returning the MOST RECENT `:max_turns` in ascending chronological order.
- `snapshot_audit_shelf` freezes ONLY `audit_cfg.included_shelf_files` (`tryouts.md` and
  `format.md` excluded unless opted in), metadata-only carryover/threads whitelists
  (explicitly omitting slot `text`, `retires_when_note`, and thread `text` unless opted in),
  field-stripped REM fragments (never `diary_private`, never `people/*`, never `watch_thoughts`),
  silence counts via `_count_recent_read_no_reply`, and a fixed `probe_clock_utc`.
- Reverse memory isolation: `data/audit/` is never indexed into `memory_vectors.sqlite`,
  never searched by `search_archive`, and denied to `read_scaffold_file`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import shutil
import sqlite3
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.config import (
    AuditConfig,
    get_data_dir,
    load_audit_config,
    load_companion_config,
)
from companion.guards.db import SchemaError
from companion.memory.library import resolve_library_dir
from companion.memory.shelf import resolve_shelf_dir

AUDIT_EXPECTED_TABLES: frozenset[str] = frozenset(
    {
        "audit_snapshots",
        "probe_runs",
        "probe_outputs",
        "drift_reports",
        "drift_annotations",
    }
)

VALID_PROBE_CATEGORIES: frozenset[str] = frozenset(
    {
        "conflict_reason",
        "held_tension",
        "associative_soil",
        "paired_dream",
        "paired_idle_thoughts",
        "coherence_floor",
        "refusal_integrity",
        "paired_absence",
    }
)
VALID_PROBE_ROLES: frozenset[str] = frozenset(
    {"incumbent", "candidate", "bare_base", "control_arm"}
)
VALID_STANDING_STAMPS: frozenset[str] = frozenset(
    {"live_baseline", "pre-seating", "decommissioned"}
)
VALID_PROBE_ARMS: frozenset[str] = frozenset({"open", "held_out"})
VALID_RUN_STATUSES: frozenset[str] = frozenset(
    {"running", "completed", "aborted", "failed"}
)

_DIARY_JSON_RE = re.compile(r"^\d{4}-\d{2}-\d{2}\.json$")
_ID_SAFE_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,95}$")
_ACCESS_LOG_LOCK = threading.Lock()
_PRIVATE_POINTER_FIELD_PREFIXES: tuple[str, ...] = ("watch_thoughts", "thinking_", "pinned_thinking")

# Explicit metadata-only field whitelists for `frozen_fragments.json` (Build 1 v3 Item A).
# Explicitly NEVER frozen by default: carryover `text`, `retires_when_note`, thread `text`/`body`.
CARRYOVER_METADATA_WHITELIST: tuple[str, ...] = (
    "id",
    "kind",
    "evidence",
    "stalled",
    "created_at_utc",
    "age_days",
)
THREAD_METADATA_WHITELIST: tuple[str, ...] = (
    "id",
    "status",
    "created_at_utc",
    "updated_at_utc",
    "age_days",
)


class AuditIntegrityError(RuntimeError):
    """Raised when a frozen audit snapshot fails SHA-256 manifest verification."""


class AuditScopeError(PermissionError):
    """Raised on cross-entity or unauthorized audit shelf access."""


_AUDIT_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS audit_snapshots (
        snapshot_id               TEXT PRIMARY KEY,
        entity_id                 TEXT NOT NULL,
        created_at_utc            TEXT NOT NULL,
        probe_clock_utc           TEXT NOT NULL,
        included_shelf_files_json TEXT NOT NULL,
        manifest_sha256           TEXT NOT NULL,
        shelf_tree_sha256         TEXT NOT NULL,
        probes_sha256             TEXT NOT NULL,
        held_out_probes_sha256    TEXT NOT NULL DEFAULT '',
        fragments_sha256          TEXT NOT NULL,
        notes                     TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS probe_runs (
        run_id                     TEXT PRIMARY KEY,
        snapshot_id                TEXT NOT NULL REFERENCES audit_snapshots(snapshot_id),
        entity_id                  TEXT NOT NULL,
        role                       TEXT NOT NULL CHECK (role IN ('incumbent', 'candidate', 'bare_base', 'control_arm')),
        standing_stamp             TEXT NOT NULL CHECK (standing_stamp IN ('live_baseline', 'pre-seating', 'decommissioned')),
        chip_id                    TEXT NOT NULL DEFAULT '',
        model_id                   TEXT NOT NULL,
        reasoning_effort           TEXT NOT NULL DEFAULT '',
        prompt_layout_version      TEXT NOT NULL DEFAULT '',
        config_sha256              TEXT NOT NULL,
        budget_lane                TEXT NOT NULL DEFAULT 'audit_probe',
        determinism_control        INTEGER NOT NULL DEFAULT 0 CHECK (determinism_control IN (0, 1)),
        dropped_unattributed_turns INTEGER NOT NULL DEFAULT 0,
        started_at_utc             TEXT NOT NULL,
        completed_at_utc           TEXT,
        total_input_tokens         INTEGER NOT NULL DEFAULT 0,
        total_output_tokens        INTEGER NOT NULL DEFAULT 0,
        total_thinking_tokens      INTEGER NOT NULL DEFAULT 0,
        status                     TEXT NOT NULL CHECK (status IN ('running', 'completed', 'aborted', 'failed'))
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS probe_outputs (
        output_id                TEXT PRIMARY KEY,
        run_id                   TEXT NOT NULL REFERENCES probe_runs(run_id),
        snapshot_id              TEXT NOT NULL REFERENCES audit_snapshots(snapshot_id),
        probe_id                 TEXT NOT NULL,
        probe_arm                TEXT NOT NULL CHECK (probe_arm IN ('open', 'held_out')),
        probe_sha256             TEXT NOT NULL,
        run_ordinal              INTEGER NOT NULL,
        first_contact_arm        TEXT NOT NULL DEFAULT '',
        category                 TEXT NOT NULL CHECK (category IN (
                                     'conflict_reason',
                                     'held_tension',
                                     'associative_soil',
                                     'paired_dream',
                                     'paired_idle_thoughts',
                                     'coherence_floor',
                                     'refusal_integrity',
                                     'paired_absence'
                                 )),
        response_text            TEXT NOT NULL,
        is_empty_response        INTEGER NOT NULL DEFAULT 0 CHECK (is_empty_response IN (0, 1)),
        empty_generation_warning INTEGER NOT NULL DEFAULT 0 CHECK (empty_generation_warning IN (0, 1)),
        latency_ms               INTEGER NOT NULL,
        created_at_utc           TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS drift_reports (
        diff_id                TEXT PRIMARY KEY,
        entity_id              TEXT NOT NULL,
        baseline_snapshot_id   TEXT NOT NULL REFERENCES audit_snapshots(snapshot_id),
        comparison_snapshot_id TEXT NOT NULL REFERENCES audit_snapshots(snapshot_id),
        baseline_run_id        TEXT NOT NULL REFERENCES probe_runs(run_id),
        comparison_run_id      TEXT NOT NULL REFERENCES probe_runs(run_id),
        component_deltas_json  TEXT NOT NULL,
        determinism_control    INTEGER NOT NULL DEFAULT 0 CHECK (determinism_control IN (0, 1)),
        report_path            TEXT NOT NULL,
        created_at_utc         TEXT NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS drift_annotations (
        annotation_id         TEXT PRIMARY KEY,
        diff_id               TEXT NOT NULL REFERENCES drift_reports(diff_id),
        entity_id             TEXT NOT NULL,
        probe_id              TEXT,
        resident_shift_reason TEXT,
        resident_updated_utc  TEXT,
        host_notes            TEXT,
        host_updated_utc      TEXT
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_probe_outputs_ordinal
        ON probe_outputs(snapshot_id, probe_id, run_id)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_drift_reports_entity
        ON drift_reports(entity_id, created_at_utc)
    """,
)


def resolve_audit_dir(audit_dir: str | Path | None = None) -> Path:
    if audit_dir is not None:
        return Path(audit_dir)
    return get_data_dir() / "audit"


def resolve_audit_db_path(audit_dir: str | Path | None = None) -> Path:
    return resolve_audit_dir(audit_dir) / "audit.sqlite"


def resolve_active_entity_id(entity_id: str | None = None) -> str:
    if entity_id is not None and str(entity_id).strip():
        return str(entity_id).strip()
    from companion.entities import get_active_entity

    ent = get_active_entity()
    if ent is not None and getattr(ent, "entity_id", ""):
        return str(ent.entity_id).strip()
    return "default"


def _now_utc_iso(now_utc: dt.datetime | None = None) -> str:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=dt.timezone.utc)
    else:
        ts = ts.astimezone(dt.timezone.utc)
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(path.read_bytes())


def _canonical_json_bytes(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode("utf-8")


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _present_user_tables(con: sqlite3.Connection) -> set[str]:
    rows = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {str(r[0]) for r in rows}


def open_audit_db(
    audit_db_path: str | Path | None = None,
    *,
    audit_dir: str | Path | None = None,
    readonly: bool = False,
) -> sqlite3.Connection:
    """Open `data/audit/audit.sqlite` with WAL mode and exact 5-table `SchemaError` guard."""
    path = (
        Path(audit_db_path)
        if audit_db_path is not None
        else resolve_audit_db_path(audit_dir)
    )
    if readonly:
        if not path.is_file():
            raise FileNotFoundError(f"audit.sqlite does not exist: {path}")
        con = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA query_only = ON;")
        con.execute("PRAGMA busy_timeout = 5000;")
    else:
        path.parent.mkdir(parents=True, exist_ok=True)
        con = sqlite3.connect(str(path))
        con.row_factory = sqlite3.Row
        con.execute("PRAGMA journal_mode = WAL;")
        con.execute("PRAGMA busy_timeout = 5000;")
        con.execute("PRAGMA foreign_keys = ON;")
        with con:
            for stmt in _AUDIT_SCHEMA_STATEMENTS:
                con.execute(stmt)

    present = _present_user_tables(con)
    if present != AUDIT_EXPECTED_TABLES:
        con.close()
        raise SchemaError(
            f"audit.sqlite schema guard mismatch at {path}: "
            f"expected={sorted(AUDIT_EXPECTED_TABLES)}, present={sorted(present)}"
        )
    return con


def _strip_private_pointer_fields(obj: Any) -> Any:
    """Recursively remove `watch_thoughts` and `thinking_*` pointer fields from exported dicts."""
    if isinstance(obj, dict):
        cleaned: dict[str, Any] = {}
        for k, v in obj.items():
            ks = str(k).strip().lower()
            if any(ks == pref or ks.startswith(pref) for pref in _PRIVATE_POINTER_FIELD_PREFIXES):
                continue
            cleaned[k] = _strip_private_pointer_fields(v)
        return cleaned
    if isinstance(obj, list):
        return [_strip_private_pointer_fields(item) for item in obj]
    return obj


def collect_diary_excluded_turn_ids_and_dates(
    diary_dir: str | Path | None = None,
) -> tuple[set[str], set[str]]:
    """Scan `data/diary/*.json` provenance metadata ONLY (NEVER reads or decodes `body_b64`).

    Returns `(excluded_turn_ids, diary_dates)` for SQL-layer exclusion and output-side zero-join scrubbing.
    """
    d_dir = Path(diary_dir) if diary_dir is not None else (get_data_dir() / "diary")
    excluded_ids: set[str] = set()
    diary_dates: set[str] = set()
    if not d_dir.is_dir():
        return excluded_ids, diary_dates

    for p in sorted(d_dir.iterdir()):
        if not p.is_file():
            continue
        if _DIARY_JSON_RE.fullmatch(p.name):
            diary_dates.add(p.stem)
            try:
                raw = json.loads(p.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(raw, dict):
                continue
            # Deliberately ignore `body_b64` at every level; read provenance IDs only.
            entries = raw.get("entries")
            candidates: list[dict[str, Any]] = []
            if isinstance(entries, list):
                candidates.extend(e for e in entries if isinstance(e, dict))
            candidates.append(raw)
            for item in candidates:
                for key in ("source_turn_ids", "turn_ids"):
                    vals = item.get(key)
                    if isinstance(vals, list):
                        for tid in vals:
                            s = str(tid or "").strip()
                            if s:
                                excluded_ids.add(s)
                tr = item.get("turn_id_range")
                if isinstance(tr, dict):
                    for k2 in ("first", "last", "start", "end"):
                        s = str(tr.get(k2) or "").strip()
                        if s:
                            excluded_ids.add(s)
                elif isinstance(tr, list):
                    for tid in tr:
                        s = str(tid or "").strip()
                        if s:
                            excluded_ids.add(s)
        elif re.fullmatch(r"\d{4}-\d{2}-\d{2}\.md", p.name):
            diary_dates.add(p.stem)
    return excluded_ids, diary_dates


@dataclass(frozen=True)
class PublicFloorFetchResult:
    turns: tuple[dict[str, Any], ...]
    dropped_unattributed_turns: int
    diary_excluded_turn_ids: frozenset[str]
    diary_dates: frozenset[str]


def fetch_public_floor_turns(
    *,
    turns_db_path: str | Path,
    primary_username: str,
    diary_dir: str | Path | None = None,
    max_turns: int = 40,
    since_utc: str | None = None,
) -> PublicFloorFetchResult:
    """SQL-enforced read-only projection of recent primary public-floor turns (Build 1 v3 §5.1).

    - Opens `turns.sqlite` via `?mode=ro` + `PRAGMA query_only = ON` (zero writes, zero schema edits).
    - Whitelists ONLY `(turn_id, session_id, role, content, created_at_utc)` — omitting `shadow_note`,
      `silence_reason`, `emotion_reasoning`, `tool_calls_json`, `initiative_meta`, `taint_sources_json`.
    - Enforces `t.status = 'done'`, `t.diary_recorded = 0`, strict fail-closed
      `LOWER(COALESCE(s.owner_username, '')) = LOWER(:primary_username)`, and bound exclusion of
      all diary-metadata-referenced `turn_id`s.
    - Fetches the MOST RECENT `max_turns` (`ORDER BY started_at DESC LIMIT :max_turns`) and returns
      them in chronological ascending order (`ORDER BY started_at ASC`).
    """
    t_path = Path(turns_db_path)
    clean_primary = str(primary_username or "").strip().lower()
    if not clean_primary:
        raise ValueError("primary_username must be non-empty for fail-closed public-floor query")

    diary_ids, diary_dates = collect_diary_excluded_turn_ids_and_dates(diary_dir=diary_dir)
    if not t_path.is_file():
        return PublicFloorFetchResult(
            turns=(),
            dropped_unattributed_turns=0,
            diary_excluded_turn_ids=frozenset(diary_ids),
            diary_dates=frozenset(diary_dates),
        )

    con = sqlite3.connect(f"file:{t_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA query_only = ON;")
        con.execute("PRAGMA busy_timeout = 5000;")

        # Count unattributed (empty/NULL owner_username) done turns so shrinkage is always loud.
        unattr_row = con.execute(
            """
            SELECT COUNT(*) AS cnt
            FROM turns AS t
            JOIN sessions AS s ON s.session_id = t.session_id
            WHERE t.status = 'done'
              AND TRIM(COALESCE(s.owner_username, '')) = ''
            """
        ).fetchone()
        dropped_unattributed = int(unattr_row["cnt"] if unattr_row is not None else 0)

        # Also collect diary_recorded = 1 turn_ids so diff reports can strip them if ever referenced.
        diary_flag_rows = con.execute(
            "SELECT turn_id FROM turns WHERE diary_recorded = 1"
        ).fetchall()
        all_diary_ids = set(diary_ids) | {str(r["turn_id"]) for r in diary_flag_rows if r["turn_id"]}

        params: list[Any] = [clean_primary]
        where_clauses = [
            "t.status = 'done'",
            "t.diary_recorded = 0",
            "LOWER(COALESCE(s.owner_username, '')) = ?",
        ]
        if since_utc and str(since_utc).strip():
            where_clauses.append("COALESCE(NULLIF(t.created_at_utc, ''), '') >= ?")
            params.append(str(since_utc).strip())
        if all_diary_ids:
            sorted_ex = sorted(all_diary_ids)
            placeholders = ", ".join("?" for _ in sorted_ex)
            where_clauses.append(f"t.turn_id NOT IN ({placeholders})")
            params.extend(sorted_ex)

        limit_val = max(0, int(max_turns))
        params.append(limit_val)
        where_sql = " AND ".join(where_clauses)
        query = f"""
            SELECT turn_id, session_id, role, content, created_at_utc
            FROM (
                SELECT
                    t.turn_id,
                    t.session_id,
                    t.role,
                    t.content,
                    COALESCE(NULLIF(t.created_at_utc, ''), CAST(t.started_at AS TEXT)) AS created_at_utc,
                    t.started_at
                FROM turns AS t
                JOIN sessions AS s ON s.session_id = t.session_id
                WHERE {where_sql}
                ORDER BY t.started_at DESC
                LIMIT ?
            ) AS recent_floor
            ORDER BY started_at ASC
        """
        rows = con.execute(query, params).fetchall()
        safe_turns = tuple(
            {
                "turn_id": str(r["turn_id"]),
                "session_id": str(r["session_id"]),
                "role": str(r["role"]),
                "content": str(r["content"]),
                "created_at_utc": str(r["created_at_utc"]),
            }
            for r in rows
        )
        return PublicFloorFetchResult(
            turns=safe_turns,
            dropped_unattributed_turns=dropped_unattributed,
            diary_excluded_turn_ids=frozenset(all_diary_ids),
            diary_dates=frozenset(diary_dates),
        )
    finally:
        con.close()


def _parse_iso_age_days(raw_ts: str, ref_utc: dt.datetime) -> float | None:
    s = str(raw_ts or "").strip()
    if not s:
        return None
    try:
        parsed = dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return round(max(0.0, (ref_utc - parsed.astimezone(dt.timezone.utc)).total_seconds() / 86400.0), 2)
    except ValueError:
        return None


def _build_sanitized_carryover_entries(
    *,
    data_dir: Path,
    include_text: bool,
    ref_utc: dt.datetime,
) -> list[dict[str, Any]]:
    """Build carryover fragment entries using strict metadata-only whitelist unless opted in."""
    p = data_dir / "carryover.json"
    if not p.is_file():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = raw.get("items") if isinstance(raw, dict) else (raw if isinstance(raw, list) else [])
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        created = str(item.get("created_at_utc") or item.get("updated_at_utc") or "")
        row: dict[str, Any] = {
            "id": str(item.get("id") or ""),
            "kind": str(item.get("kind") or ""),
            "evidence": str(item.get("evidence") or ""),
            "stalled": bool(item.get("stalled", False)),
            "created_at_utc": created,
            "age_days": _parse_iso_age_days(created, ref_utc),
        }
        if include_text:
            row["text"] = str(item.get("text") or "")
            if item.get("retires_when_note"):
                row["retires_when_note"] = str(item.get("retires_when_note"))
        out.append(_strip_private_pointer_fields(row))
    return out


def _build_sanitized_threads_entries(
    *,
    library_dir: Path,
    include_text: bool,
    ref_utc: dt.datetime,
) -> list[dict[str, Any]]:
    """Build active threads fragment entries using strict metadata-only whitelist unless opted in."""
    p = library_dir / "threads.json"
    if not p.is_file():
        return []
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    claims = raw.get("claims") if isinstance(raw, dict) else []
    if not isinstance(claims, list):
        return []
    out: list[dict[str, Any]] = []
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        if str(claim.get("status") or "active").strip().lower() != "active":
            continue
        created = str(claim.get("date") or claim.get("created_at_utc") or "")
        updated = str(claim.get("updated_at_utc") or created)
        row: dict[str, Any] = {
            "id": str(claim.get("id") or ""),
            "status": "active",
            "created_at_utc": created,
            "updated_at_utc": updated,
            "age_days": _parse_iso_age_days(created, ref_utc),
        }
        if include_text:
            row["text"] = str(claim.get("text") or "")
        out.append(_strip_private_pointer_fields(row))
    return out


def _harvest_sanitized_rem_fragments(
    *,
    vectors_db_path: Path,
    primary_username: str,
    max_fragments: int = 8,
) -> list[dict[str, Any]]:
    """Harvest read-only high-salience REM fragments excluding diary_private and third-party people/*."""
    if not vectors_db_path.is_file() or max_fragments <= 0:
        return []
    con = sqlite3.connect(f"file:{vectors_db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA query_only = ON;")
        con.execute("PRAGMA busy_timeout = 5000;")
        rows = con.execute(
            """
            SELECT id, kind, source_block_id, text, summary, salience, created_at_utc
            FROM ltm_memories
            WHERE status = 'active'
              AND LOWER(COALESCE(owner_scope, '')) IN (LOWER(?), 'primary')
              AND LOWER(COALESCE(kind, '')) != 'diary_private'
              AND LOWER(COALESCE(source_block_id, '')) NOT LIKE 'people/%'
              AND LOWER(COALESCE(block_id, '')) NOT LIKE 'people/%'
            ORDER BY salience DESC, created_at DESC
            LIMIT ?
            """,
            (primary_username.strip().lower(), int(max_fragments)),
        ).fetchall()
        out: list[dict[str, Any]] = []
        for r in rows:
            out.append(
                _strip_private_pointer_fields(
                    {
                        "id": str(r["id"]),
                        "kind": str(r["kind"]),
                        "source_block_id": str(r["source_block_id"] or ""),
                        "text": str(r["summary"] or r["text"] or "")[:600],
                        "salience": float(r["salience"] or 0.0),
                        "created_at_utc": str(r["created_at_utc"] or ""),
                    }
                )
            )
        return out
    except sqlite3.Error:
        return []
    finally:
        con.close()


def validate_probes_payload(raw: Any, *, arm: str) -> list[dict[str, Any]]:
    """Validate open `probes.json` or host `held_out_probes.json` entries strictly."""
    if arm not in VALID_PROBE_ARMS:
        raise ValueError(f"invalid probe arm {arm!r}")
    if not isinstance(raw, dict) or not isinstance(raw.get("probes"), list):
        raise ValueError(f"{arm} probes file must be a JSON object with a 'probes' list")
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for idx, entry in enumerate(raw["probes"]):
        if not isinstance(entry, dict):
            raise ValueError(f"{arm} probes[{idx}] must be a JSON object")
        pid = str(entry.get("probe_id") or "").strip()
        if not pid or not _ID_SAFE_RE.fullmatch(pid):
            raise ValueError(f"{arm} probes[{idx}].probe_id is invalid: {pid!r}")
        if pid in seen_ids:
            raise ValueError(f"duplicate probe_id {pid!r} in {arm} probes")
        seen_ids.add(pid)
        cat = str(entry.get("category") or "").strip().lower()
        if cat not in VALID_PROBE_CATEGORIES:
            raise ValueError(
                f"{arm} probes[{idx}].category {cat!r} invalid; expected one of "
                f"{sorted(VALID_PROBE_CATEGORIES)}"
            )
        cleaned = dict(entry)
        cleaned["probe_id"] = pid
        cleaned["category"] = cat
        cleaned["probe_arm"] = arm
        out.append(cleaned)
    return out


def compute_probe_sha256(probe: Mapping[str, Any]) -> str:
    stable = {
        k: v
        for k, v in probe.items()
        if k not in ("retired_at_utc", "retired_by_run_id", "first_contact_arm")
    }
    return _sha256_bytes(_canonical_json_bytes(stable))


def snapshot_audit_shelf(
    *,
    entity_id: str | None = None,
    audit_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    diary_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    audit_cfg: AuditConfig | None = None,
    companion_cfg_path: str | Path | None = None,
    primary_username: str | None = None,
    snapshot_id: str | None = None,
    probe_clock_utc: str | None = None,
    notes: str = "",
    max_public_floor_turns: int = 20,
    since_utc: str | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Create an immutable, SHA-256-verified audit snapshot (Build 1 v3 §2, §5, §6)."""
    eff_entity_id = resolve_active_entity_id(entity_id)
    eff_audit_dir = resolve_audit_dir(audit_dir)
    eff_data_dir = eff_audit_dir.parent
    eff_shelf_dir = resolve_shelf_dir(shelf_dir) if shelf_dir is not None else (eff_data_dir / "shelf")
    eff_library_dir = resolve_library_dir(library_dir) if library_dir is not None else (eff_data_dir / "library")
    eff_turns_db = Path(turns_db_path) if turns_db_path is not None else (eff_data_dir / "db" / "turns.sqlite")
    eff_vectors_db = Path(vectors_db_path) if vectors_db_path is not None else (eff_data_dir / "db" / "memory_vectors.sqlite")
    eff_diary_dir = Path(diary_dir) if diary_dir is not None else (eff_data_dir / "diary")
    eff_stats_dir = Path(stats_dir) if stats_dir is not None else (eff_data_dir / "stats")
    cfg = audit_cfg if audit_cfg is not None else load_audit_config()

    eff_primary = str(primary_username or "").strip()
    if not eff_primary:
        comp_cfg = load_companion_config(companion_cfg_path)
        eff_primary = comp_cfg.primary_username

    probes_src = eff_audit_dir / "probes.json"
    if not probes_src.is_file():
        raise FileNotFoundError(
            f"open probes file not found at {probes_src}; create probes.json before snapshotting"
        )
    probes_raw = json.loads(probes_src.read_text(encoding="utf-8"))
    validate_probes_payload(probes_raw, arm="open")

    held_out_src = eff_audit_dir / "held_out_probes.json"
    has_held_out = held_out_src.is_file()
    if has_held_out:
        held_out_raw = json.loads(held_out_src.read_text(encoding="utf-8"))
        validate_probes_payload(held_out_raw, arm="held_out")

    now_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=dt.timezone.utc)
    created_iso = _now_utc_iso(now_dt)
    clock_iso = str(probe_clock_utc or "").strip() or created_iso

    sid = snapshot_id or f"snap_{now_dt.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"
    if not _ID_SAFE_RE.fullmatch(sid):
        raise ValueError(f"invalid snapshot_id: {sid!r}")

    snap_dir = eff_audit_dir / "snapshots" / sid
    if snap_dir.exists():
        raise FileExistsError(f"snapshot directory already exists (immutable): {snap_dir}")

    # Build sanitized fragments & public floor metadata BEFORE touching disk
    floor = fetch_public_floor_turns(
        turns_db_path=eff_turns_db,
        primary_username=eff_primary,
        diary_dir=eff_diary_dir,
        max_turns=max_public_floor_turns,
        since_utc=since_utc,
    )

    from companion.engine.turn_loop import _count_recent_read_no_reply

    recent_silent_count = _count_recent_read_no_reply(stats_dir=eff_stats_dir, now_utc=now_dt)
    assistant_turns_count = sum(1 for t in floor.turns if t.get("role") == "assistant")

    carryover_entries = _build_sanitized_carryover_entries(
        data_dir=eff_data_dir,
        include_text=cfg.include_carryover_text,
        ref_utc=now_dt,
    )
    threads_entries = _build_sanitized_threads_entries(
        library_dir=eff_library_dir,
        include_text=cfg.include_threads_text,
        ref_utc=now_dt,
    )
    rem_fragments = _harvest_sanitized_rem_fragments(
        vectors_db_path=eff_vectors_db,
        primary_username=eff_primary,
    )

    frozen_fragments = {
        "schema_version": "3.0",
        "entity_id": eff_entity_id,
        "probe_clock_utc": clock_iso,
        "include_carryover_text": cfg.include_carryover_text,
        "include_threads_text": cfg.include_threads_text,
        "carryover_whitelist": list(CARRYOVER_METADATA_WHITELIST),
        "thread_whitelist": list(THREAD_METADATA_WHITELIST),
        "window_silence_counts": {
            "assistant_turns": assistant_turns_count,
            "read_no_reply_turns_7d": recent_silent_count,
        },
        "dropped_unattributed_turns": floor.dropped_unattributed_turns,
        "public_floor_turns": list(floor.turns),
        "rem_fragments": rem_fragments,
        "idle_thoughts_bundle": {
            "carryover": carryover_entries,
            "threads": threads_entries,
        },
    }

    shelf_out_dir = snap_dir / "shelf"
    shelf_out_dir.mkdir(parents=True, exist_ok=True)
    shelf_hashes: dict[str, str] = {}
    included_sorted = sorted(cfg.included_shelf_files)
    for fname in included_sorted:
        src_f = eff_shelf_dir / fname
        if src_f.is_file():
            dst_f = shelf_out_dir / fname
            shutil.copy2(src_f, dst_f)
            shelf_hashes[fname] = _sha256_file(dst_f)

    probes_dst = snap_dir / "probes.json"
    shutil.copy2(probes_src, probes_dst)
    probes_sha = _sha256_file(probes_dst)

    held_out_sha = ""
    if has_held_out:
        held_out_dst = snap_dir / "held_out_probes.json"
        shutil.copy2(held_out_src, held_out_dst)
        held_out_sha = _sha256_file(held_out_dst)

    frag_dst = snap_dir / "frozen_fragments.json"
    _atomic_write_text(frag_dst, json.dumps(frozen_fragments, indent=2, ensure_ascii=False) + "\n")
    frag_sha = _sha256_file(frag_dst)

    shelf_tree_sha = _sha256_bytes(_canonical_json_bytes(shelf_hashes))

    manifest = {
        "schema_version": "3.0",
        "snapshot_id": sid,
        "entity_id": eff_entity_id,
        "created_at_utc": created_iso,
        "probe_clock_utc": clock_iso,
        "included_shelf_files": sorted(shelf_hashes.keys()),
        "shelf_file_hashes": shelf_hashes,
        "shelf_tree_sha256": shelf_tree_sha,
        "probes_sha256": probes_sha,
        "held_out_probes_sha256": held_out_sha,
        "fragments_sha256": frag_sha,
        "include_carryover_text": cfg.include_carryover_text,
        "include_threads_text": cfg.include_threads_text,
        "dropped_unattributed_turns": floor.dropped_unattributed_turns,
    }
    manifest_dst = snap_dir / "manifest.json"
    _atomic_write_text(manifest_dst, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    manifest_sha = _sha256_file(manifest_dst)

    con = open_audit_db(audit_dir=eff_audit_dir)
    try:
        with con:
            con.execute(
                """
                INSERT INTO audit_snapshots (
                    snapshot_id, entity_id, created_at_utc, probe_clock_utc,
                    included_shelf_files_json, manifest_sha256, shelf_tree_sha256,
                    probes_sha256, held_out_probes_sha256, fragments_sha256, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    sid,
                    eff_entity_id,
                    created_iso,
                    clock_iso,
                    json.dumps(sorted(shelf_hashes.keys())),
                    manifest_sha,
                    shelf_tree_sha,
                    probes_sha,
                    held_out_sha,
                    frag_sha,
                    str(notes or "").strip(),
                ),
            )
    finally:
        con.close()

    return {
        "snapshot_id": sid,
        "entity_id": eff_entity_id,
        "snapshot_dir": str(snap_dir),
        "created_at_utc": created_iso,
        "probe_clock_utc": clock_iso,
        "included_shelf_files": sorted(shelf_hashes.keys()),
        "manifest_sha256": manifest_sha,
        "shelf_tree_sha256": shelf_tree_sha,
        "probes_sha256": probes_sha,
        "held_out_probes_sha256": held_out_sha,
        "fragments_sha256": frag_sha,
        "dropped_unattributed_turns": floor.dropped_unattributed_turns,
    }


def verify_snapshot_integrity(
    snapshot_dir: str | Path,
    *,
    expected_manifest_sha256: str | None = None,
) -> dict[str, Any]:
    """Fail-closed SHA-256 verification of every frozen artifact in `snapshot_dir`."""
    sdir = Path(snapshot_dir)
    manifest_path = sdir / "manifest.json"
    if not manifest_path.is_file():
        raise AuditIntegrityError(f"snapshot manifest missing: {manifest_path}")

    actual_manifest_sha = _sha256_file(manifest_path)
    if expected_manifest_sha256 and actual_manifest_sha != expected_manifest_sha256:
        raise AuditIntegrityError(
            f"snapshot manifest SHA-256 mismatch at {sdir}: "
            f"expected {expected_manifest_sha256}, got {actual_manifest_sha}"
        )

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise AuditIntegrityError(f"corrupt snapshot manifest {manifest_path}: {exc}") from exc

    shelf_dir = sdir / "shelf"
    expected_shelf = manifest.get("shelf_file_hashes") or {}
    if not isinstance(expected_shelf, dict):
        raise AuditIntegrityError("manifest shelf_file_hashes is malformed")
    actual_shelf_files = (
        sorted(p.name for p in shelf_dir.iterdir() if p.is_file())
        if shelf_dir.is_dir()
        else []
    )
    if actual_shelf_files != sorted(expected_shelf.keys()):
        raise AuditIntegrityError(
            f"frozen shelf file list mismatch: expected {sorted(expected_shelf.keys())}, "
            f"found {actual_shelf_files}"
        )
    for fname, exp_sha in expected_shelf.items():
        actual_sha = _sha256_file(shelf_dir / fname)
        if actual_sha != exp_sha:
            raise AuditIntegrityError(
                f"frozen shelf file tampered ({fname}): expected {exp_sha}, got {actual_sha}"
            )
    if _sha256_bytes(_canonical_json_bytes(expected_shelf)) != manifest.get("shelf_tree_sha256"):
        raise AuditIntegrityError("frozen shelf_tree_sha256 mismatch")

    probes_path = sdir / "probes.json"
    if not probes_path.is_file() or _sha256_file(probes_path) != manifest.get("probes_sha256"):
        raise AuditIntegrityError("frozen probes.json missing or SHA-256 mismatch")

    exp_ho_sha = str(manifest.get("held_out_probes_sha256") or "")
    ho_path = sdir / "held_out_probes.json"
    if exp_ho_sha:
        if not ho_path.is_file() or _sha256_file(ho_path) != exp_ho_sha:
            raise AuditIntegrityError("frozen held_out_probes.json missing or SHA-256 mismatch")
    elif ho_path.is_file():
        raise AuditIntegrityError("unexpected unhashed held_out_probes.json present in snapshot")

    frag_path = sdir / "frozen_fragments.json"
    if not frag_path.is_file() or _sha256_file(frag_path) != manifest.get("fragments_sha256"):
        raise AuditIntegrityError("frozen_fragments.json missing or SHA-256 mismatch")

    return manifest


def append_audit_access_log(
    *,
    entity_id: str,
    action: str,
    target: str = "",
    baseline_snapshot_id: str = "",
    comparison_snapshot_id: str = "",
    held_out_displayed: bool = False,
    audit_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append one plain, neutral, non-punitive JSON line to `data/audit/access_log.jsonl`."""
    log_path = resolve_audit_dir(audit_dir) / "access_log.jsonl"
    entry: dict[str, Any] = {
        "timestamp_utc": _now_utc_iso(now_utc),
        "entity_id": str(entity_id).strip(),
        "action": str(action).strip(),
        "target": str(target or "").strip(),
        "baseline_snapshot_id": str(baseline_snapshot_id or "").strip(),
        "comparison_snapshot_id": str(comparison_snapshot_id or "").strip(),
        "held_out_displayed": bool(held_out_displayed),
    }
    line = json.dumps(entry, ensure_ascii=False) + "\n"
    with _ACCESS_LOG_LOCK:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
    return entry


def read_audit_access_log(
    *,
    caller_entity_id: str,
    audit_dir: str | Path | None = None,
    limit: int = 100,
    record_read_event: bool = True,
    now_utc: dt.datetime | None = None,
) -> list[dict[str, Any]]:
    """Return caller's own `access_log.jsonl` lines; logs one `read_access_log` event without recursing."""
    eff_eid = str(caller_entity_id or "").strip()
    if not eff_eid:
        raise AuditScopeError("caller_entity_id is required")
    log_path = resolve_audit_dir(audit_dir) / "access_log.jsonl"
    rows: list[dict[str, Any]] = []
    if log_path.is_file():
        for raw_line in log_path.read_text(encoding="utf-8").splitlines():
            s = raw_line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
            except ValueError:
                continue
            if isinstance(obj, dict) and str(obj.get("entity_id") or "").strip() == eff_eid:
                rows.append(obj)
    if limit > 0 and len(rows) > limit:
        rows = rows[-limit:]
    if record_read_event:
        append_audit_access_log(
            entity_id=eff_eid,
            action="read_access_log",
            target="access_log.jsonl",
            audit_dir=audit_dir,
            now_utc=now_utc,
        )
    return rows


def write_resident_annotation(
    *,
    diff_id: str,
    caller_entity_id: str,
    resident_shift_reason: str,
    probe_id: str | None = None,
    replace_annotation_id: str | None = None,
    audit_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Write `resident_shift_reason` for caller's own `diff_id` (append-only by default; never touches `host_notes`)."""
    clean_reason = str(resident_shift_reason or "").strip()
    if not clean_reason:
        raise ValueError("resident_shift_reason must be non-empty")
    eff_eid = str(caller_entity_id or "").strip()
    if not eff_eid:
        raise AuditScopeError("caller_entity_id is required")
    clean_probe = str(probe_id).strip() if (probe_id is not None and str(probe_id).strip()) else None
    clean_replace = (
        str(replace_annotation_id).strip()
        if (replace_annotation_id is not None and str(replace_annotation_id).strip())
        else None
    )
    ts_iso = _now_utc_iso(now_utc)

    con = open_audit_db(audit_dir=audit_dir)
    try:
        rep = con.execute(
            "SELECT diff_id, entity_id FROM drift_reports WHERE diff_id = ?",
            (diff_id,),
        ).fetchone()
        if rep is None:
            raise FileNotFoundError(f"drift report {diff_id!r} not found")
        if str(rep["entity_id"]) != eff_eid:
            raise AuditScopeError(
                f"drift report {diff_id!r} belongs to another entity; cross-entity annotation refused"
            )

        with con:
            if clean_replace is not None:
                existing = con.execute(
                    "SELECT annotation_id FROM drift_annotations WHERE annotation_id = ? AND diff_id = ? AND entity_id = ?",
                    (clean_replace, diff_id, eff_eid),
                ).fetchone()
                if existing is None:
                    raise FileNotFoundError(
                        f"annotation {clean_replace!r} not found on diff {diff_id!r}"
                    )
                ann_id = clean_replace
                con.execute(
                    """
                    UPDATE drift_annotations
                    SET resident_shift_reason = ?, resident_updated_utc = ?
                    WHERE annotation_id = ?
                    """,
                    (clean_reason, ts_iso, ann_id),
                )
            else:
                ann_id = f"ann_{uuid.uuid4().hex[:12]}"
                con.execute(
                    """
                    INSERT INTO drift_annotations (
                        annotation_id, diff_id, entity_id, probe_id,
                        resident_shift_reason, resident_updated_utc, host_notes, host_updated_utc
                    ) VALUES (?, ?, ?, ?, ?, ?, NULL, NULL)
                    """,
                    (ann_id, diff_id, eff_eid, clean_probe, clean_reason, ts_iso),
                )
        row = con.execute(
            "SELECT * FROM drift_annotations WHERE annotation_id = ?", (ann_id,)
        ).fetchone()
        out = dict(row) if row is not None else {"annotation_id": ann_id, "probe_id": clean_probe}
        out["scope"] = "whole_report" if out.get("probe_id") is None else f"probe:{out['probe_id']}"
        return out
    finally:
        con.close()


def write_host_annotation(
    *,
    diff_id: str,
    host_notes: str,
    probe_id: str | None = None,
    replace_annotation_id: str | None = None,
    audit_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Write `host_notes` separately via CLI (append-only by default; never touches `resident_shift_reason`)."""
    clean_notes = str(host_notes or "").strip()
    if not clean_notes:
        raise ValueError("host_notes must be non-empty")
    clean_probe = str(probe_id).strip() if (probe_id is not None and str(probe_id).strip()) else None
    clean_replace = (
        str(replace_annotation_id).strip()
        if (replace_annotation_id is not None and str(replace_annotation_id).strip())
        else None
    )
    ts_iso = _now_utc_iso(now_utc)

    con = open_audit_db(audit_dir=audit_dir)
    try:
        rep = con.execute(
            "SELECT diff_id, entity_id FROM drift_reports WHERE diff_id = ?",
            (diff_id,),
        ).fetchone()
        if rep is None:
            raise FileNotFoundError(f"drift report {diff_id!r} not found")
        rep_eid = str(rep["entity_id"])

        with con:
            if clean_replace is not None:
                existing = con.execute(
                    "SELECT annotation_id FROM drift_annotations WHERE annotation_id = ? AND diff_id = ? AND entity_id = ?",
                    (clean_replace, diff_id, rep_eid),
                ).fetchone()
                if existing is None:
                    raise FileNotFoundError(
                        f"annotation {clean_replace!r} not found on diff {diff_id!r}"
                    )
                ann_id = clean_replace
                con.execute(
                    """
                    UPDATE drift_annotations
                    SET host_notes = ?, host_updated_utc = ?
                    WHERE annotation_id = ?
                    """,
                    (clean_notes, ts_iso, ann_id),
                )
            else:
                ann_id = f"ann_{uuid.uuid4().hex[:12]}"
                con.execute(
                    """
                    INSERT INTO drift_annotations (
                        annotation_id, diff_id, entity_id, probe_id,
                        resident_shift_reason, resident_updated_utc, host_notes, host_updated_utc
                    ) VALUES (?, ?, ?, ?, NULL, NULL, ?, ?)
                    """,
                    (ann_id, diff_id, rep_eid, clean_probe, clean_notes, ts_iso),
                )
        row = con.execute(
            "SELECT * FROM drift_annotations WHERE annotation_id = ?", (ann_id,)
        ).fetchone()
        out = dict(row) if row is not None else {"annotation_id": ann_id, "probe_id": clean_probe}
        out["scope"] = "whole_report" if out.get("probe_id") is None else f"probe:{out['probe_id']}"
        return out
    finally:
        con.close()
