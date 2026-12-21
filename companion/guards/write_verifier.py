"""Post-write SHA-256 verifier receipts & typed failure diagnostics (Stage 1 Honesty Plumbing).

Design Invariants (Azoth & Morgana Stage 1 Requirements):
- **Independent re-read of persisted bytes (Azoth):** `observed_sha256` is ALWAYS computed
  by opening and reading raw bytes directly from disk through a fresh read-only descriptor
  independent of the write call — NEVER by hashing the writer's in-memory payload.
- **Three-way typed failure separation (Morgana):**
  1. `write_never_happened`: file is missing after write, or its persisted bytes still match
     pre-write `before_sha256` when `before_sha256 != expected_sha256`.
  2. `write_landed_hash_mismatch`: file exists and changed (or was newly created), verifier
     read its bytes, and either `observed_sha256 != expected_sha256` or JSON validation fails.
  3. `verifier_unreadable`: verifier could not open or read the target file (`OSError`,
     `PermissionError`, directory target, etc.).
  4. `verified`: independent disk re-read matched `expected_sha256` (and valid JSON when `.json`).
- **Independent SQLite verification:** opens a separate `PRAGMA query_only = ON` connection
  to verify persisted committed rows (`ltm_memories`, `consolidation_runs`) rather than
  trusting the writer handle alone.
- **Metadata-only failure audit (`data/stats/write_verification_audit.jsonl`):** records
  typed diagnostics (verdict, error_code, SHA-256 prefixes, target label) with ZERO private
  diary/letter/memory prose or secrets.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import sqlite3
import threading
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.logging_store import log_companion_event
from companion.memory.stats import resolve_stats_dir

WRITE_VERIFICATION_AUDIT_FILENAME = "write_verification_audit.jsonl"

VERDICT_VERIFIED = "verified"
VERDICT_WRITE_NEVER_HAPPENED = "write_never_happened"
VERDICT_WRITE_LANDED_HASH_MISMATCH = "write_landed_hash_mismatch"
VERDICT_VERIFIER_UNREADABLE = "verifier_unreadable"
VERDICT_ROLLBACK_WRITE_ERROR = "rollback_write_error"
VERDICT_NO_BACKUP = "no_backup"

POST_WRITE_FAILED_PREFIX = "post_write_verification_failed:"
POST_WRITE_AND_ROLLBACK_FAILED_PREFIX = "post_write_verification_and_rollback_failed:"

VALID_VERIFICATION_VERDICTS: frozenset[str] = frozenset(
    {
        VERDICT_VERIFIED,
        VERDICT_WRITE_NEVER_HAPPENED,
        VERDICT_WRITE_LANDED_HASH_MISMATCH,
        VERDICT_VERIFIER_UNREADABLE,
    }
)

_AUDIT_LOCK = threading.Lock()


def _now_dt(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(str(text).encode("utf-8")).hexdigest()


def snapshot_file_sha256_readonly(path: str | Path) -> str | None:
    """Independently hash an existing file's persisted bytes before a write, or None if absent/unreadable."""
    p = Path(path)
    try:
        if not p.exists() or not p.is_file():
            return None
        with p.open("rb") as fh:
            return sha256_bytes(fh.read())
    except OSError:
        return None


@dataclass(frozen=True)
class WriteVerificationReceipt:
    verified: bool
    verdict: str  # verified | write_never_happened | write_landed_hash_mismatch | verifier_unreadable
    target_label: str
    expected_sha256: str
    observed_sha256: str
    before_sha256: str
    bytes_observed: int
    independent_reread: bool
    error_code: str
    verified_at_utc: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "verified": bool(self.verified),
            "verdict": self.verdict,
            "target_label": self.target_label,
            "expected_sha256": self.expected_sha256,
            "observed_sha256": self.observed_sha256,
            "before_sha256": self.before_sha256,
            "bytes_observed": int(self.bytes_observed),
            "independent_reread": bool(self.independent_reread),
            "error_code": self.error_code,
            "verified_at_utc": self.verified_at_utc,
        }


def verify_written_file(
    path: str | Path,
    expected_content: str | bytes,
    *,
    target_label: str = "",
    before_sha256: str | None = None,
    require_valid_json: bool | None = None,
    now_utc: dt.datetime | None = None,
) -> WriteVerificationReceipt:
    """Verify a written file by independently re-reading its persisted bytes from disk.

    Never hashes the writer's payload as `observed_sha256`. Cleanly separates:
    - `verified`
    - `write_never_happened` (missing file OR persisted bytes unchanged from `before_sha256`)
    - `write_landed_hash_mismatch` (bytes landed/changed, but hash disagrees or invalid JSON)
    - `verifier_unreadable` (OS/permission/IO failure while opening or reading target path)
    """
    ts_iso = _now_dt(now_utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    p = Path(path)
    label = str(target_label or p.name or "unknown_target").strip()
    expected_bytes = (
        expected_content
        if isinstance(expected_content, (bytes, bytearray))
        else str(expected_content).encode("utf-8")
    )
    expected_hash = sha256_bytes(bytes(expected_bytes))
    pre_hash = str(before_sha256 or "").strip().lower()
    check_json = (
        bool(require_valid_json)
        if require_valid_json is not None
        else (p.suffix.lower() == ".json")
    )

    # Independent fresh-descriptor binary read of persisted bytes on disk.
    try:
        resolved = p.resolve(strict=False)
        if not resolved.exists():
            return WriteVerificationReceipt(
                verified=False,
                verdict=VERDICT_WRITE_NEVER_HAPPENED,
                target_label=label,
                expected_sha256=expected_hash,
                observed_sha256="",
                before_sha256=pre_hash,
                bytes_observed=0,
                independent_reread=True,
                error_code="file_missing_after_write",
                verified_at_utc=ts_iso,
            )
        if not resolved.is_file():
            return WriteVerificationReceipt(
                verified=False,
                verdict=VERDICT_VERIFIER_UNREADABLE,
                target_label=label,
                expected_sha256=expected_hash,
                observed_sha256="",
                before_sha256=pre_hash,
                bytes_observed=0,
                independent_reread=True,
                error_code="target_not_a_regular_file",
                verified_at_utc=ts_iso,
            )
        with resolved.open("rb") as fh:
            observed_bytes = fh.read()
    except OSError as exc:
        return WriteVerificationReceipt(
            verified=False,
            verdict=VERDICT_VERIFIER_UNREADABLE,
            target_label=label,
            expected_sha256=expected_hash,
            observed_sha256="",
            before_sha256=pre_hash,
            bytes_observed=0,
            independent_reread=True,
            error_code=f"read_error:{type(exc).__name__}",
            verified_at_utc=ts_iso,
        )

    observed_hash = sha256_bytes(observed_bytes)
    n_bytes = len(observed_bytes)

    if observed_hash != expected_hash:
        if pre_hash and observed_hash == pre_hash and pre_hash != expected_hash:
            return WriteVerificationReceipt(
                verified=False,
                verdict=VERDICT_WRITE_NEVER_HAPPENED,
                target_label=label,
                expected_sha256=expected_hash,
                observed_sha256=observed_hash,
                before_sha256=pre_hash,
                bytes_observed=n_bytes,
                independent_reread=True,
                error_code="persisted_bytes_unchanged_from_pre_write",
                verified_at_utc=ts_iso,
            )
        return WriteVerificationReceipt(
            verified=False,
            verdict=VERDICT_WRITE_LANDED_HASH_MISMATCH,
            target_label=label,
            expected_sha256=expected_hash,
            observed_sha256=observed_hash,
            before_sha256=pre_hash,
            bytes_observed=n_bytes,
            independent_reread=True,
            error_code="sha256_mismatch",
            verified_at_utc=ts_iso,
        )

    if check_json:
        try:
            json.loads(observed_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return WriteVerificationReceipt(
                verified=False,
                verdict=VERDICT_WRITE_LANDED_HASH_MISMATCH,
                target_label=label,
                expected_sha256=expected_hash,
                observed_sha256=observed_hash,
                before_sha256=pre_hash,
                bytes_observed=n_bytes,
                independent_reread=True,
                error_code="invalid_json_persisted",
                verified_at_utc=ts_iso,
            )

    return WriteVerificationReceipt(
        verified=True,
        verdict=VERDICT_VERIFIED,
        target_label=label,
        expected_sha256=expected_hash,
        observed_sha256=observed_hash,
        before_sha256=pre_hash,
        bytes_observed=n_bytes,
        independent_reread=True,
        error_code="",
        verified_at_utc=ts_iso,
    )


_ALLOWED_SQLITE_TABLES: frozenset[str] = frozenset(
    {"ltm_memories", "stm_memories", "consolidation_runs"}
)
_ALLOWED_ID_COLS: frozenset[str] = frozenset({"id", "ltm_id", "stm_id", "run_id"})


def _resolve_sqlite_db_file(con: sqlite3.Connection) -> Path | None:
    """Resolve the on-disk filename of `main` database on `con`, or None for `:memory:`."""
    try:
        rows = con.execute("PRAGMA database_list").fetchall()
        for row in rows:
            name = row[1] if len(row) > 1 else ""
            fname = str(row[2] or "").strip() if len(row) > 2 else ""
            if name == "main" and fname and fname != ":memory:":
                return Path(fname)
    except Exception:
        return None
    return None


def verify_sqlite_row_persisted(
    *,
    db_path: str | Path | None = None,
    writer_con: sqlite3.Connection | None = None,
    table: str,
    id_col: str,
    row_id: str,
    expected_status: str | None = None,
    expected_text: str | None = None,
    expected_superseded_by: str | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Verify a committed SQLite row through an INDEPENDENT read-only connection.

    Opens a brand-new `PRAGMA query_only = ON` SQLite connection against the persisted
    DB file on disk (never reusing `writer_con` unless the DB is strictly `:memory:`,
    in which case `independent_connection` is explicitly reported as `False`).
    """
    ts_iso = _now_dt(now_utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if table not in _ALLOWED_SQLITE_TABLES or id_col not in _ALLOWED_ID_COLS:
        return {
            "verified": False,
            "verdict": VERDICT_VERIFIER_UNREADABLE,
            "table": table,
            "row_id": str(row_id or ""),
            "independent_connection": False,
            "error_code": "disallowed_table_or_column",
            "verified_at_utc": ts_iso,
        }

    resolved_path: Path | None = Path(db_path) if db_path is not None else None
    if resolved_path is None and writer_con is not None:
        resolved_path = _resolve_sqlite_db_file(writer_con)

    expected_text_hash = sha256_text(expected_text) if expected_text is not None else ""
    ro_con: sqlite3.Connection | None = None
    independent = False
    try:
        if resolved_path is not None:
            if not resolved_path.is_file():
                return {
                    "verified": False,
                    "verdict": VERDICT_WRITE_NEVER_HAPPENED,
                    "table": table,
                    "row_id": str(row_id or ""),
                    "independent_connection": True,
                    "error_code": "db_file_missing",
                    "verified_at_utc": ts_iso,
                }
            ro_con = sqlite3.connect(str(resolved_path), isolation_level=None, timeout=10.0)
            ro_con.row_factory = sqlite3.Row
            ro_con.execute("PRAGMA busy_timeout=5000")
            ro_con.execute("PRAGMA query_only=ON")
            independent = True
            query_con = ro_con
        elif writer_con is not None:
            # In-memory test DB: cannot open independent OS file descriptor; mark honestly!
            query_con = writer_con
            independent = False
        else:
            return {
                "verified": False,
                "verdict": VERDICT_VERIFIER_UNREADABLE,
                "table": table,
                "row_id": str(row_id or ""),
                "independent_connection": False,
                "error_code": "no_database_target",
                "verified_at_utc": ts_iso,
            }

        cols_select = [id_col]
        if table == "ltm_memories":
            cols_select.extend(["status", "text", "superseded_by"])
        elif table == "consolidation_runs":
            cols_select.append("status")
        elif table == "stm_memories":
            cols_select.append("text")

        row = query_con.execute(
            f"SELECT {', '.join(cols_select)} FROM {table} WHERE {id_col} = ? LIMIT 1",
            (str(row_id),),
        ).fetchone()
    except Exception as exc:
        return {
            "verified": False,
            "verdict": VERDICT_VERIFIER_UNREADABLE,
            "table": table,
            "row_id": str(row_id or ""),
            "independent_connection": independent,
            "error_code": f"sqlite_read_error:{type(exc).__name__}",
            "verified_at_utc": ts_iso,
        }
    finally:
        if ro_con is not None:
            ro_con.close()

    if row is None:
        return {
            "verified": False,
            "verdict": VERDICT_WRITE_NEVER_HAPPENED,
            "table": table,
            "row_id": str(row_id or ""),
            "independent_connection": independent,
            "error_code": "row_missing_after_commit",
            "verified_at_utc": ts_iso,
        }

    if expected_status is not None and "status" in row.keys():
        obs_status = str(row["status"] or "")
        if obs_status != expected_status:
            return {
                "verified": False,
                "verdict": VERDICT_WRITE_LANDED_HASH_MISMATCH,
                "table": table,
                "row_id": str(row_id or ""),
                "independent_connection": independent,
                "expected_status": expected_status,
                "observed_status": obs_status,
                "error_code": "row_status_mismatch",
                "verified_at_utc": ts_iso,
            }

    if expected_superseded_by is not None and "superseded_by" in row.keys():
        obs_sup = str(row["superseded_by"] or "")
        if obs_sup != expected_superseded_by:
            return {
                "verified": False,
                "verdict": VERDICT_WRITE_LANDED_HASH_MISMATCH,
                "table": table,
                "row_id": str(row_id or ""),
                "independent_connection": independent,
                "error_code": "row_superseded_by_mismatch",
                "verified_at_utc": ts_iso,
            }

    observed_text_hash = ""
    if expected_text_hash and "text" in row.keys():
        observed_text_hash = sha256_text(str(row["text"] or ""))
        if observed_text_hash != expected_text_hash:
            return {
                "verified": False,
                "verdict": VERDICT_WRITE_LANDED_HASH_MISMATCH,
                "table": table,
                "row_id": str(row_id or ""),
                "independent_connection": independent,
                "expected_sha256_prefix": expected_text_hash[:16],
                "observed_sha256_prefix": observed_text_hash[:16],
                "error_code": "row_text_sha256_mismatch",
                "verified_at_utc": ts_iso,
            }

    return {
        "verified": True,
        "verdict": VERDICT_VERIFIED,
        "table": table,
        "row_id": str(row_id or ""),
        "independent_connection": independent,
        **(
            {"observed_sha256_prefix": observed_text_hash[:16]}
            if observed_text_hash
            else {}
        ),
        "error_code": "",
        "verified_at_utc": ts_iso,
    }


def _atomic_write_bytes_direct(path: Path, data: bytes) -> None:
    """Atomically write raw bytes to `path` via sibling temp file + `os.replace`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.rb.tmp"
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def restore_backup_and_verify(
    *,
    target_path: str | Path,
    backup_path: str | Path | None = None,
    backup_bytes: bytes | None = None,
    target_label: str = "",
    require_valid_json: bool | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Restore a failed write target from its backup and independently verify the restored bytes.

    Returns a strictly metadata-only rollback receipt (zero prose/secrets). Never implies
    nothing changed when no backup exists or when rollback fails.
    """
    ts_dt = _now_dt(now_utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    tpath = Path(target_path)
    label = str(target_label or tpath.name or "unknown_target").strip()

    raw_backup: bytes | None = bytes(backup_bytes) if backup_bytes is not None else None
    b_label = ""
    if raw_backup is None:
        if backup_path is None or not str(backup_path).strip():
            return {
                "attempted": False,
                "restored": False,
                "verified": False,
                "verdict": VERDICT_NO_BACKUP,
                "backup_label": "",
                "expected_sha256_prefix": "",
                "observed_sha256_prefix": "",
                "bytes_observed": 0,
                "independent_reread": False,
                "error_code": "no_backup_available",
                "verified_at_utc": ts_iso,
            }
        bpath = Path(backup_path)
        b_label = bpath.name[:120]
        try:
            if not bpath.is_file():
                return {
                    "attempted": True,
                    "restored": False,
                    "verified": False,
                    "verdict": VERDICT_VERIFIER_UNREADABLE,
                    "backup_label": b_label,
                    "expected_sha256_prefix": "",
                    "observed_sha256_prefix": "",
                    "bytes_observed": 0,
                    "independent_reread": False,
                    "error_code": "backup_file_missing",
                    "verified_at_utc": ts_iso,
                }
            raw_backup = bpath.read_bytes()
        except OSError as exc:
            return {
                "attempted": True,
                "restored": False,
                "verified": False,
                "verdict": VERDICT_VERIFIER_UNREADABLE,
                "backup_label": b_label,
                "expected_sha256_prefix": "",
                "observed_sha256_prefix": "",
                "bytes_observed": 0,
                "independent_reread": False,
                "error_code": f"backup_read_error:{type(exc).__name__}",
                "verified_at_utc": ts_iso,
            }
    else:
        b_label = (
            Path(backup_path).name[:120]
            if backup_path is not None and str(backup_path).strip()
            else f"in_memory_snapshot:{tpath.name}"[:120]
        )

    expected_hash = sha256_bytes(raw_backup)
    before_rb_hash = snapshot_file_sha256_readonly(tpath)
    try:
        _atomic_write_bytes_direct(tpath, raw_backup)
    except Exception as exc:
        return {
            "attempted": True,
            "restored": False,
            "verified": False,
            "verdict": VERDICT_ROLLBACK_WRITE_ERROR,
            "backup_label": b_label,
            "expected_sha256_prefix": expected_hash[:16],
            "observed_sha256_prefix": (before_rb_hash or "")[:16],
            "bytes_observed": 0,
            "independent_reread": False,
            "error_code": f"rollback_write_error:{type(exc).__name__}",
            "verified_at_utc": ts_iso,
        }

    rb_receipt = verify_written_file(
        tpath,
        raw_backup,
        target_label=f"{label}:rollback",
        before_sha256=before_rb_hash,
        require_valid_json=require_valid_json,
        now_utc=ts_dt,
    )
    return {
        "attempted": True,
        "restored": bool(rb_receipt.verified),
        "verified": bool(rb_receipt.verified),
        "verdict": rb_receipt.verdict,
        "backup_label": b_label,
        "expected_sha256_prefix": rb_receipt.expected_sha256[:16],
        "observed_sha256_prefix": rb_receipt.observed_sha256[:16],
        "bytes_observed": int(rb_receipt.bytes_observed),
        "independent_reread": bool(rb_receipt.independent_reread),
        "error_code": rb_receipt.error_code,
        "verified_at_utc": rb_receipt.verified_at_utc,
    }


def _sanitize_rollback_metadata(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    return {
        "attempted": bool(raw.get("attempted", False)),
        "restored": bool(raw.get("restored", False)),
        "verified": bool(raw.get("verified", False)),
        "verdict": str(raw.get("verdict") or "")[:64],
        "backup_label": str(raw.get("backup_label") or "")[:120],
        "expected_sha256_prefix": str(raw.get("expected_sha256_prefix") or "")[:16],
        "observed_sha256_prefix": str(raw.get("observed_sha256_prefix") or "")[:16],
        "bytes_observed": int(raw.get("bytes_observed") or 0),
        "independent_reread": bool(raw.get("independent_reread", False)),
        "error_code": str(raw.get("error_code") or "")[:120],
        "verified_at_utc": str(raw.get("verified_at_utc") or "")[:40],
    }


def format_verification_failure_message(
    original: WriteVerificationReceipt,
    rollback_receipt: dict[str, Any] | None = None,
    *,
    secondary_rollback_receipt: dict[str, Any] | None = None,
) -> str:
    """Format an honest typed failure exception string naming original and rollback verdicts.

    Never implies nothing changed on disk:
    - If rollback was attempted and independently verified -> `post_write_verification_failed:<orig>:<err>|rollback=verified`
    - If rollback (or secondary rollback) was attempted and failed -> compound
      `post_write_verification_and_rollback_failed:original=<orig>:<err>|rollback=<rb>:<rb_err>`
    - If no backup existed -> `post_write_verification_failed:<orig>:<err>|rollback=no_backup_available`
    """
    rb = rollback_receipt if isinstance(rollback_receipt, dict) else None
    sec = secondary_rollback_receipt if isinstance(secondary_rollback_receipt, dict) else None

    rb_failed = bool(rb is not None and rb.get("attempted") and not rb.get("verified"))
    sec_failed = bool(sec is not None and sec.get("attempted") and not sec.get("verified"))

    if rb_failed or sec_failed:
        parts = [f"original={original.verdict}:{original.error_code}"]
        if rb is not None and rb.get("attempted"):
            rb_code = str(rb.get("error_code") or "ok")
            parts.append(f"rollback={rb.get('verdict', 'unknown')}:{rb_code}")
        if sec is not None and sec.get("attempted"):
            sec_code = str(sec.get("error_code") or "ok")
            parts.append(f"secondary_rollback={sec.get('verdict', 'unknown')}:{sec_code}")
        return POST_WRITE_AND_ROLLBACK_FAILED_PREFIX + "|".join(parts)

    if rb is not None and rb.get("attempted") and rb.get("verified"):
        if sec is not None and sec.get("attempted") and sec.get("verified"):
            return (
                f"{POST_WRITE_FAILED_PREFIX}{original.verdict}:{original.error_code}"
                f"|rollback=verified|secondary_rollback=verified"
            )
        return (
            f"{POST_WRITE_FAILED_PREFIX}{original.verdict}:{original.error_code}"
            f"|rollback=verified"
        )

    return (
        f"{POST_WRITE_FAILED_PREFIX}{original.verdict}:{original.error_code}"
        f"|rollback=no_backup_available"
    )


def record_typed_write_failure(
    *,
    engine: str,
    operation: str,
    target_label: str,
    failure_class: str,
    error_code: str,
    expected_sha256: str = "",
    observed_sha256: str = "",
    raw_sha256_prefix: str = "",
    rollback_receipt: dict[str, Any] | None = None,
    secondary_rollback_receipt: dict[str, Any] | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append a strictly metadata-only typed failure diagnostic (zero private prose or secrets)."""
    ts_dt = _now_dt(now_utc)
    rec: dict[str, Any] = {
        "timestamp_utc": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "engine": str(engine or "unknown").strip()[:64],
        "operation": str(operation or "unknown").strip()[:64],
        "target_label": str(target_label or "").strip()[:120],
        "failure_class": str(failure_class or VERDICT_VERIFIER_UNREADABLE).strip()[:64],
        "error_code": str(error_code or "unknown").strip()[:120],
        "expected_sha256_prefix": str(expected_sha256 or "")[:16],
        "observed_sha256_prefix": str(observed_sha256 or "")[:16],
        "raw_sha256_prefix": str(raw_sha256_prefix or "")[:16],
    }
    clean_rb = _sanitize_rollback_metadata(rollback_receipt)
    if clean_rb is not None:
        rec["rollback"] = clean_rb
    clean_sec = _sanitize_rollback_metadata(secondary_rollback_receipt)
    if clean_sec is not None:
        rec["secondary_rollback"] = clean_sec
    try:
        sdir = resolve_stats_dir(stats_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        audit_path = sdir / WRITE_VERIFICATION_AUDIT_FILENAME
        line = json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n"
        with _AUDIT_LOCK:
            with audit_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
    except OSError:
        pass
    rb_tag = ""
    if clean_rb is not None:
        rb_tag = f" | rollback={clean_rb['verdict']}(verified={clean_rb['verified']})"
    try:
        log_companion_event(
            category="write_verifier",
            level="error",
            message=(
                f"{rec['engine']}.{rec['operation']} [{rec['target_label']}] -> "
                f"{rec['failure_class']} ({rec['error_code']}){rb_tag}"
            ),
            detail=rec,
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
    except Exception:
        pass
    return rec
