"""Trust-boundary SQLite stores and fixed atomic guard primitives.

Each trust boundary lives in its own SQLite file under `data/db/` with an
exact expected-table schema guard (Pattern §4) and WAL journaling:
- `turns.sqlite`: sessions, turns (with chip/model/endpoint metadata), meta
- `ops.sqlite`: atomic operation records (fixed Pattern §5, BEGIN IMMEDIATE)
- `locks.sqlite`: persistent turn/watcher locks + recovery log (fixed Pattern §13)
- `outbound.sqlite`: queued outbound approval gate (fixed Patterns §1 & §2)

Django's internal tables remain isolated in `data/db/django.sqlite` and must
never share a file with any store in this module.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import os
import sqlite3
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from companion.config import get_data_dir, load_companion_config
from companion.guards.killswitch import require_outbound


class SchemaError(RuntimeError):
    """Raised when a trust-boundary SQLite DB contains foreign or missing tables."""


class OperationInterruptedError(RuntimeError):
    """Raised when an operation key is already in state 'running' and requires human inspection."""


TURNS_EXPECTED_TABLES: frozenset[str] = frozenset({"sessions", "turns", "meta"})
OPS_EXPECTED_TABLES: frozenset[str] = frozenset({"operations"})
LOCKS_EXPECTED_TABLES: frozenset[str] = frozenset(
    {"active_locks", "lock_recoveries", "suppressions"}
)
OUTBOUND_EXPECTED_TABLES: frozenset[str] = frozenset({"outbound"})

_TURNS_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS sessions (
        session_id     TEXT PRIMARY KEY,
        title          TEXT NOT NULL,
        owner_username TEXT NOT NULL DEFAULT '',
        created_at     REAL NOT NULL,
        updated_at     REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS turns (
        turn_id           TEXT PRIMARY KEY,
        session_id        TEXT NOT NULL,
        role              TEXT NOT NULL,
        status            TEXT NOT NULL,
        content           TEXT NOT NULL,
        shadow_note       TEXT NOT NULL,
        emotion           TEXT NOT NULL,
        chip_id           TEXT NOT NULL,
        model             TEXT NOT NULL,
        endpoint          TEXT NOT NULL,
        prompt_tokens     INTEGER NOT NULL,
        completion_tokens INTEGER NOT NULL,
        started_at        REAL NOT NULL,
        finished_at       REAL,
        diary_recorded    INTEGER NOT NULL DEFAULT 0,
        reflection_reviewed INTEGER NOT NULL DEFAULT 0,
        speaker           TEXT NOT NULL DEFAULT '',
        created_at_utc           TEXT NOT NULL DEFAULT '',
        initiative_meta          TEXT NOT NULL DEFAULT '',
        emotion_reasoning        TEXT NOT NULL DEFAULT '',
        emotion_source           TEXT NOT NULL DEFAULT '',
        opened_emotion           TEXT NOT NULL DEFAULT '',
        attachments_json         TEXT NOT NULL DEFAULT '',
        speaker_username_at_turn TEXT NOT NULL DEFAULT '',
        trust_tier_at_turn       TEXT NOT NULL DEFAULT '',
        silence_kind             TEXT NOT NULL DEFAULT '',
        silence_reason           TEXT NOT NULL DEFAULT '',
        typing_char_count        INTEGER,
        typing_checked_at_utc    TEXT NOT NULL DEFAULT '',
        taint_sources_json       TEXT,
        tool_calls_json          TEXT NOT NULL DEFAULT '',
        reactions_json           TEXT NOT NULL DEFAULT '',
        FOREIGN KEY (session_id) REFERENCES sessions(session_id)
    )
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_turns_session_started
        ON turns(session_id, started_at)
    """,
    """
    CREATE INDEX IF NOT EXISTS idx_turns_status_started
        ON turns(status, started_at)
    """,
    """
    CREATE TABLE IF NOT EXISTS meta (
        key   TEXT PRIMARY KEY,
        value TEXT NOT NULL
    )
    """,
)

_OPS_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS operations (
        key        TEXT PRIMARY KEY,
        state      TEXT NOT NULL,
        detail     TEXT NOT NULL,
        updated_at REAL NOT NULL
    )
    """,
)

_LOCKS_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS active_locks (
        key        TEXT PRIMARY KEY,
        started_at REAL NOT NULL,
        owner_meta TEXT NOT NULL DEFAULT ''
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS lock_recoveries (
        id           INTEGER PRIMARY KEY,
        key          TEXT NOT NULL,
        stale_for    REAL NOT NULL,
        recovered_at REAL NOT NULL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS suppressions (
        target_channel TEXT PRIMARY KEY,
        mode           TEXT NOT NULL,
        reason         TEXT NOT NULL,
        source_layer   TEXT NOT NULL,
        created_at     REAL NOT NULL,
        expires_at     REAL NOT NULL
    )
    """,
)

_OUTBOUND_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS outbound (
        send_id    TEXT PRIMARY KEY,
        kind       TEXT NOT NULL,
        target     TEXT NOT NULL,
        body       TEXT NOT NULL,
        state      TEXT NOT NULL,
        created_at REAL NOT NULL,
        sent_at    REAL,
        error      TEXT
    )
    """,
)


def _db_path(filename: str, path: str | Path | None) -> Path:
    if path is not None:
        return Path(path)
    return get_data_dir() / "db" / filename


def _present_user_tables(con: sqlite3.Connection) -> set[str]:
    rows = con.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
    ).fetchall()
    return {r[0] for r in rows}


def _open_guarded_db(
    path: Path,
    expected_tables: frozenset[str],
    schema_statements: tuple[str, ...],
) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    # isolation_level=None gives explicit BEGIN IMMEDIATE / COMMIT / ROLLBACK control.
    con = sqlite3.connect(str(path), isolation_level=None, timeout=30.0)
    con.row_factory = sqlite3.Row
    try:
        con.execute("PRAGMA journal_mode=WAL")
        con.execute("PRAGMA foreign_keys=ON")
        con.execute("PRAGMA busy_timeout=5000")

        present_before = _present_user_tables(con)
        extra_before = present_before - expected_tables
        if extra_before:
            raise SchemaError(
                f"refusing to open {path.name}: unexpected tables {sorted(extra_before)}"
            )

        con.execute("BEGIN IMMEDIATE")
        try:
            for stmt in schema_statements:
                con.execute(stmt)
            con.execute("COMMIT")
        except Exception:
            con.execute("ROLLBACK")
            raise

        present_after = _present_user_tables(con)
        extra_after = present_after - expected_tables
        missing_after = expected_tables - present_after
        if extra_after or missing_after:
            raise SchemaError(
                f"schema mismatch in {path.name}: extra={sorted(extra_after)} "
                f"missing={sorted(missing_after)}"
            )
    except Exception:
        con.close()
        raise
    return con


def format_epoch_utc(ts: float | None) -> str:
    """Format a Unix epoch timestamp into ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`)."""
    if ts is None:
        return ""
    return dt.datetime.fromtimestamp(float(ts), tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_turn_speaker(
    role: str,
    *,
    owner_username: str = "",
    companion_name: str = "Digital Being",
    primary_username: str = "host",
    primary_display_name: str = "Host",
) -> str:
    """Resolve a speaker display label (`companion_name`, `primary_display_name`, or `@guest`)."""
    norm_role = (role or "").strip().lower()
    if norm_role == "assistant":
        return (companion_name or "Digital Being").strip()
    if norm_role == "user":
        owner = (owner_username or "").strip().lower()
        prim = (primary_username or "host").strip().lower()
        if not owner or owner == prim:
            return (primary_display_name or "Host").strip()
        return f"@{owner}"
    return norm_role or "system"


def _safe_companion_names() -> tuple[str, str, str]:
    try:
        cfg = load_companion_config()
        return cfg.effective_name, cfg.primary_username, cfg.primary_display_name
    except Exception:
        return "Digital Being", "host", "Host"


def _migrate_turns_schema(con: sqlite3.Connection) -> None:
    """Idempotently add v3/v6 columns, indexes, and backfill speaker/timestamp fields."""
    sess_cols = {
        str(row["name"])
        for row in con.execute("PRAGMA table_info(sessions)").fetchall()
    }
    turn_cols = {
        str(row["name"])
        for row in con.execute("PRAGMA table_info(turns)").fetchall()
    }
    con.execute("BEGIN IMMEDIATE")
    try:
        if "owner_username" not in sess_cols:
            con.execute(
                "ALTER TABLE sessions ADD COLUMN owner_username TEXT NOT NULL DEFAULT ''"
            )
        if "diary_recorded" not in turn_cols:
            con.execute(
                "ALTER TABLE turns ADD COLUMN diary_recorded INTEGER NOT NULL DEFAULT 0"
            )
        if "reflection_reviewed" not in turn_cols:
            con.execute(
                "ALTER TABLE turns ADD COLUMN reflection_reviewed INTEGER NOT NULL DEFAULT 0"
            )
        if "speaker" not in turn_cols:
            con.execute(
                "ALTER TABLE turns ADD COLUMN speaker TEXT NOT NULL DEFAULT ''"
            )
        if "created_at_utc" not in turn_cols:
            con.execute(
                "ALTER TABLE turns ADD COLUMN created_at_utc TEXT NOT NULL DEFAULT ''"
            )
        if "initiative_meta" not in turn_cols:
            con.execute(
                "ALTER TABLE turns ADD COLUMN initiative_meta TEXT NOT NULL DEFAULT ''"
            )
        if "emotion_reasoning" not in turn_cols:
            con.execute(
                "ALTER TABLE turns ADD COLUMN emotion_reasoning TEXT NOT NULL DEFAULT ''"
            )
        if "emotion_source" not in turn_cols:
            con.execute(
                "ALTER TABLE turns ADD COLUMN emotion_source TEXT NOT NULL DEFAULT ''"
            )
        if "opened_emotion" not in turn_cols:
            con.execute(
                "ALTER TABLE turns ADD COLUMN opened_emotion TEXT NOT NULL DEFAULT ''"
            )
        if "attachments_json" not in turn_cols:
            con.execute(
                "ALTER TABLE turns ADD COLUMN attachments_json TEXT NOT NULL DEFAULT ''"
            )
        if "speaker_username_at_turn" not in turn_cols:
            con.execute(
                "ALTER TABLE turns ADD COLUMN speaker_username_at_turn TEXT NOT NULL DEFAULT ''"
            )
        if "trust_tier_at_turn" not in turn_cols:
            con.execute(
                "ALTER TABLE turns ADD COLUMN trust_tier_at_turn TEXT NOT NULL DEFAULT ''"
            )
        if "silence_kind" not in turn_cols:
            con.execute(
                "ALTER TABLE turns ADD COLUMN silence_kind TEXT NOT NULL DEFAULT ''"
            )
        if "silence_reason" not in turn_cols:
            con.execute(
                "ALTER TABLE turns ADD COLUMN silence_reason TEXT NOT NULL DEFAULT ''"
            )
        if "typing_char_count" not in turn_cols:
            con.execute("ALTER TABLE turns ADD COLUMN typing_char_count INTEGER")
        if "typing_checked_at_utc" not in turn_cols:
            con.execute(
                "ALTER TABLE turns ADD COLUMN typing_checked_at_utc TEXT NOT NULL DEFAULT ''"
            )
        if "taint_sources_json" not in turn_cols:
            # Nullable with NO default so pre-migration historical rows stay NULL ("not recorded"),
            # distinct from recorded clean turns ("[]") and tainted turns ('["url", ...]').
            # Auditability only — never treated as cross-turn enforcement.
            con.execute("ALTER TABLE turns ADD COLUMN taint_sources_json TEXT")
        if "tool_calls_json" not in turn_cols:
            con.execute("ALTER TABLE turns ADD COLUMN tool_calls_json TEXT NOT NULL DEFAULT ''")
        if "reactions_json" not in turn_cols:
            con.execute("ALTER TABLE turns ADD COLUMN reactions_json TEXT NOT NULL DEFAULT ''")

        # Backfill missing speaker & created_at_utc on existing rows cleanly.
        missing_rows = con.execute(
            "SELECT t.turn_id, t.role, t.started_at, t.speaker, t.created_at_utc, "
            "       COALESCE(s.owner_username, '') AS owner_username "
            "FROM turns t "
            "LEFT JOIN sessions s ON t.session_id = s.session_id "
            "WHERE t.speaker = '' OR t.created_at_utc = ''"
        ).fetchall()
        if missing_rows:
            comp_name, prim_user, prim_display = _safe_companion_names()
            for r in missing_rows:
                spk = r["speaker"] or resolve_turn_speaker(
                    r["role"],
                    owner_username=r["owner_username"],
                    companion_name=comp_name,
                    primary_username=prim_user,
                    primary_display_name=prim_display,
                )
                iso_ts = r["created_at_utc"] or format_epoch_utc(r["started_at"])
                con.execute(
                    "UPDATE turns SET speaker = ?, created_at_utc = ? WHERE turn_id = ?",
                    (spk, iso_ts, r["turn_id"]),
                )

        # Backfill immutable provenance once on legacy rows where both fields are still empty.
        missing_prov = con.execute(
            "SELECT t.turn_id, COALESCE(s.owner_username, '') AS owner_username "
            "FROM turns t "
            "LEFT JOIN sessions s ON t.session_id = s.session_id "
            "WHERE t.speaker_username_at_turn = '' AND t.trust_tier_at_turn = ''"
        ).fetchall()
        if missing_prov:
            _, prim_user, _ = _safe_companion_names()
            norm_prim = prim_user.strip().lower()
            for r in missing_prov:
                owner = str(r["owner_username"] or "").strip().lower() or norm_prim
                tier_val = "primary_human" if owner == norm_prim else "permanent_user"
                con.execute(
                    "UPDATE turns SET speaker_username_at_turn = ?, trust_tier_at_turn = ? "
                    "WHERE turn_id = ? AND speaker_username_at_turn = '' AND trust_tier_at_turn = ''",
                    (owner, tier_val, r["turn_id"]),
                )

        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_sessions_owner_updated "
            "ON sessions(owner_username, updated_at)"
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_turns_diary_recorded "
            "ON turns(diary_recorded, status, started_at)"
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_turns_reflection_reviewed "
            "ON turns(reflection_reviewed, status, started_at)"
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_turns_status_started "
            "ON turns(status, started_at)"
        )
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def open_turns_db(path: str | Path | None = None) -> sqlite3.Connection:
    con = _open_guarded_db(
        _db_path("turns.sqlite", path),
        TURNS_EXPECTED_TABLES,
        _TURNS_SCHEMA_STATEMENTS,
    )
    try:
        _migrate_turns_schema(con)
    except Exception:
        con.close()
        raise
    return con


def open_ops_db(path: str | Path | None = None) -> sqlite3.Connection:
    return _open_guarded_db(
        _db_path("ops.sqlite", path),
        OPS_EXPECTED_TABLES,
        _OPS_SCHEMA_STATEMENTS,
    )


def open_locks_db(path: str | Path | None = None) -> sqlite3.Connection:
    con = _open_guarded_db(
        _db_path("locks.sqlite", path),
        LOCKS_EXPECTED_TABLES,
        _LOCKS_SCHEMA_STATEMENTS,
    )
    try:
        cols = {
            str(r["name"])
            for r in con.execute("PRAGMA table_info(active_locks)").fetchall()
        }
        if "owner_meta" not in cols:
            con.execute("BEGIN IMMEDIATE")
            try:
                con.execute(
                    "ALTER TABLE active_locks ADD COLUMN owner_meta TEXT NOT NULL DEFAULT ''"
                )
                con.execute("COMMIT")
            except Exception:
                if con.in_transaction:
                    con.execute("ROLLBACK")
                raise
    except Exception:
        con.close()
        raise
    return con


def open_outbound_db(path: str | Path | None = None) -> sqlite3.Connection:
    return _open_guarded_db(
        _db_path("outbound.sqlite", path),
        OUTBOUND_EXPECTED_TABLES,
        _OUTBOUND_SCHEMA_STATEMENTS,
    )


# ---------------------------------------------------------------------------
# turns.sqlite helpers
# ---------------------------------------------------------------------------


def create_session(
    con: sqlite3.Connection,
    *,
    title: str = "New Session",
    session_id: str | None = None,
    owner_username: str = "",
    now: float | None = None,
) -> dict[str, Any]:
    sid = session_id or uuid.uuid4().hex
    owner = (owner_username or "").strip().lower()
    ts = time.time() if now is None else float(now)
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(
            "INSERT INTO sessions(session_id, title, owner_username, created_at, updated_at) "
            "VALUES (?, ?, ?, ?, ?)",
            (sid, title, owner, ts, ts),
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return {
        "session_id": sid,
        "title": title,
        "owner_username": owner,
        "created_at": ts,
        "updated_at": ts,
    }


def get_session(con: sqlite3.Connection, session_id: str) -> dict[str, Any] | None:
    row = con.execute(
        "SELECT session_id, title, owner_username, created_at, updated_at "
        "FROM sessions WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    return dict(row) if row is not None else None


def list_sessions(
    con: sqlite3.Connection,
    *,
    owner_username: str | None = None,
) -> list[dict[str, Any]]:
    """Return sessions ordered by most recent completed turn (falling back to session creation time)."""
    if owner_username is not None:
        owner = owner_username.strip().lower()
        rows = con.execute(
            "SELECT s.session_id, s.title, s.owner_username, s.created_at, s.updated_at "
            "FROM sessions s "
            "LEFT JOIN turns t ON s.session_id = t.session_id AND t.status IN ('done', 'read_no_reply') "
            "WHERE s.owner_username = ? "
            "GROUP BY s.session_id "
            "ORDER BY COALESCE(MAX(COALESCE(t.finished_at, t.started_at)), s.created_at) DESC, "
            "         s.created_at DESC",
            (owner,),
        ).fetchall()
    else:
        rows = con.execute(
            "SELECT s.session_id, s.title, s.owner_username, s.created_at, s.updated_at "
            "FROM sessions s "
            "LEFT JOIN turns t ON s.session_id = t.session_id AND t.status IN ('done', 'read_no_reply') "
            "GROUP BY s.session_id "
            "ORDER BY COALESCE(MAX(COALESCE(t.finished_at, t.started_at)), s.created_at) DESC, "
            "         s.created_at DESC"
        ).fetchall()
    return [dict(r) for r in rows]


def assign_unowned_sessions(con: sqlite3.Connection, owner_username: str) -> int:
    """Assign any sessions with empty `owner_username` to `owner_username`."""
    owner = owner_username.strip().lower()
    if not owner:
        raise ValueError("owner_username must be non-empty")
    con.execute("BEGIN IMMEDIATE")
    try:
        cur = con.execute(
            "UPDATE sessions SET owner_username = ? WHERE owner_username = ''",
            (owner,),
        )
        con.execute("COMMIT")
        return int(cur.rowcount)
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def update_session_title(
    con: sqlite3.Connection,
    session_id: str,
    title: str,
    *,
    now: float | None = None,
) -> None:
    ts = time.time() if now is None else float(now)
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(
            "UPDATE sessions SET title = ?, updated_at = ? WHERE session_id = ?",
            (title, ts, session_id),
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise


def update_session_title_if_matches(
    con: sqlite3.Connection,
    session_id: str,
    expected_title: str,
    new_title: str,
) -> bool:
    """Atomically rename `session_id` to `new_title` ONLY if its title still equals `expected_title`.

    Prevents an async background title thread from clobbering a concurrent manual rename.
    Returns True if the row was updated, False otherwise.
    """
    con.execute("BEGIN IMMEDIATE")
    try:
        cur = con.execute(
            "UPDATE sessions SET title = ? WHERE session_id = ? AND title = ?",
            (new_title, session_id, expected_title),
        )
        con.execute("COMMIT")
        return cur.rowcount == 1
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def count_completed_assistant_turns(con: sqlite3.Connection, session_id: str) -> int:
    """Count completed (`status='done'`) assistant turns in `session_id`."""
    row = con.execute(
        "SELECT COUNT(*) AS cnt FROM turns "
        "WHERE session_id = ? AND role = 'assistant' AND status = 'done'",
        (session_id,),
    ).fetchone()
    return int(row["cnt"]) if row is not None else 0


def delete_session(con: sqlite3.Connection, session_id: str) -> bool:
    """Atomically delete a session and all its turns (respecting FK order)."""
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute("DELETE FROM turns WHERE session_id = ?", (session_id,))
        cur = con.execute("DELETE FROM sessions WHERE session_id = ?", (session_id,))
        con.execute("COMMIT")
        return cur.rowcount == 1
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def reassign_sessions_owner(
    con: sqlite3.Connection,
    *,
    old_owner: str,
    new_owner: str,
    session_ids: Sequence[str] | None = None,
) -> list[str]:
    """Re-scope `sessions.owner_username` WITHOUT EVER modifying immutable `turns.*_at_turn` columns."""
    src = (old_owner or "").strip().lower()
    dst = (new_owner or "").strip().lower()
    if not src or not dst:
        raise ValueError("old_owner and new_owner must be non-empty")
    con.execute("BEGIN IMMEDIATE")
    try:
        if session_ids is not None:
            target_ids = [str(sid) for sid in session_ids if sid]
            if not target_ids:
                con.execute("COMMIT")
                return []
            placeholders = ",".join("?" for _ in target_ids)
            con.execute(
                f"UPDATE sessions SET owner_username = ? "
                f"WHERE owner_username = ? AND session_id IN ({placeholders})",
                [dst, src, *target_ids],
            )
            con.execute("COMMIT")
            return target_ids
        rows = con.execute(
            "SELECT session_id FROM sessions WHERE owner_username = ?",
            (src,),
        ).fetchall()
        moved = [str(r["session_id"]) for r in rows]
        if moved:
            con.execute(
                "UPDATE sessions SET owner_username = ? WHERE owner_username = ?",
                (dst, src),
            )
        con.execute("COMMIT")
        return moved
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def create_turn(
    con: sqlite3.Connection,
    *,
    session_id: str,
    role: str,
    status: str = "done",
    content: str = "",
    shadow_note: str = "",
    emotion: str = "neutral",
    chip_id: str = "",
    model: str = "",
    endpoint: str = "",
    prompt_tokens: int = 0,
    completion_tokens: int = 0,
    started_at: float | None = None,
    finished_at: float | None = None,
    turn_id: str | None = None,
    speaker: str = "",
    created_at_utc: str = "",
    initiative_meta: str = "",
    emotion_reasoning: str = "",
    emotion_source: str = "",
    opened_emotion: str = "",
    attachments_json: str = "",
    speaker_username_at_turn: str = "",
    trust_tier_at_turn: str = "",
) -> dict[str, Any]:
    tid = turn_id or uuid.uuid4().hex
    started = time.time() if started_at is None else float(started_at)
    iso_ts = (created_at_utc or "").strip() or format_epoch_utc(started)
    sess_row = con.execute(
        "SELECT owner_username FROM sessions WHERE session_id = ?",
        (session_id,),
    ).fetchone()
    owner_u = str(sess_row["owner_username"]).strip().lower() if sess_row is not None else ""
    comp_name, prim_user, prim_display = _safe_companion_names()
    norm_prim = prim_user.strip().lower()

    resolved_speaker = (speaker or "").strip()
    if not resolved_speaker:
        resolved_speaker = resolve_turn_speaker(
            role,
            owner_username=owner_u,
            companion_name=comp_name,
            primary_username=prim_user,
            primary_display_name=prim_display,
        )

    stamped_username = (speaker_username_at_turn or "").strip().lower() or owner_u or norm_prim
    stamped_tier = (trust_tier_at_turn or "").strip()
    if not stamped_tier:
        stamped_tier = "primary_human" if stamped_username == norm_prim else "permanent_user"

    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(
            "INSERT INTO turns("
            "turn_id, session_id, role, status, content, shadow_note, emotion, "
            "emotion_reasoning, emotion_source, opened_emotion, "
            "chip_id, model, endpoint, prompt_tokens, completion_tokens, started_at, finished_at, "
            "speaker, created_at_utc, initiative_meta, attachments_json, "
            "speaker_username_at_turn, trust_tier_at_turn"
            ") VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                tid,
                session_id,
                role,
                status,
                content,
                shadow_note,
                emotion,
                str(emotion_reasoning or ""),
                str(emotion_source or ""),
                str(opened_emotion or ""),
                chip_id,
                model,
                endpoint,
                int(prompt_tokens),
                int(completion_tokens),
                started,
                finished_at,
                resolved_speaker,
                iso_ts,
                initiative_meta or "",
                attachments_json or "",
                stamped_username,
                stamped_tier,
            ),
        )
        con.execute(
            "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
            (finished_at if finished_at is not None else started, session_id),
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return get_turn(con, tid)  # type: ignore[return-value]


def parse_reactions_json(raw: str | None) -> list[dict[str, Any]]:
    """Parse stored `turns.reactions_json` into a clean list of reaction dicts."""
    text = str(raw or "").strip()
    if not text:
        return []
    try:
        parsed = json.loads(text)
    except ValueError:
        return []
    if not isinstance(parsed, list):
        return []
    out: list[dict[str, Any]] = []
    for item in parsed:
        if not isinstance(item, dict):
            continue
        emoji = str(item.get("emoji") or "").strip()
        if not emoji:
            continue
        out.append(
            {
                "emoji": emoji[:16],
                "speaker": str(item.get("speaker") or "").strip()[:64],
                "by_turn_id": str(item.get("by_turn_id") or "").strip()[:64],
                "created_at_utc": str(item.get("created_at_utc") or "").strip()[:64],
            }
        )
    return out


def add_turn_reaction(
    con: sqlite3.Connection,
    target_turn_id: str,
    *,
    emoji: str,
    speaker: str = "",
    by_turn_id: str = "",
    created_at_utc: str = "",
) -> list[dict[str, Any]]:
    """Atomically append an emoji reaction onto `target_turn_id`'s `reactions_json`."""
    clean_emoji = str(emoji or "").strip()[:16]
    if not clean_emoji:
        raise ValueError("emoji must be non-empty")
    clean_speaker = str(speaker or "").strip()[:64]
    clean_by = str(by_turn_id or "").strip()[:64]
    clean_ts = str(created_at_utc or "").strip() or format_epoch_utc(time.time())

    con.execute("BEGIN IMMEDIATE")
    try:
        row = con.execute(
            "SELECT reactions_json FROM turns WHERE turn_id = ?",
            (str(target_turn_id),),
        ).fetchone()
        if row is None:
            raise LookupError(f"target turn not found: {target_turn_id!r}")
        existing = parse_reactions_json(row["reactions_json"])
        already = any(
            r["emoji"] == clean_emoji and r["speaker"].lower() == clean_speaker.lower()
            for r in existing
        )
        if not already:
            existing.append(
                {
                    "emoji": clean_emoji,
                    "speaker": clean_speaker,
                    "by_turn_id": clean_by,
                    "created_at_utc": clean_ts,
                }
            )
            con.execute(
                "UPDATE turns SET reactions_json = ? WHERE turn_id = ?",
                (json.dumps(existing, ensure_ascii=False), str(target_turn_id)),
            )
        con.execute("COMMIT")
        return existing
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def format_silence_turn_summary(row: dict[str, Any]) -> str:
    """Deterministic auditable one-line summary for a `status='read_no_reply'` turn row."""
    reactions = parse_reactions_json(row.get("reactions_json"))
    kind = str(row.get("silence_kind") or "").strip()
    reason = " ".join(str(row.get("silence_reason") or "").split()).strip()
    if reactions:
        emojis = " ".join(r["emoji"] for r in reactions)
        parts = [f"reacted {emojis}"]
    else:
        parts = ["chose not to speak"]
    if kind:
        parts.append(f"kind={kind}")
    if reason:
        parts.append(f"reason={reason}")
    raw_tc = row.get("typing_char_count")
    if raw_tc is not None:
        try:
            parts.append(f"composer_chars_at_read={int(raw_tc)}")
        except (TypeError, ValueError):
            pass
    return "[" + " | ".join(parts) + "]"


def cancel_pending_turn(con: sqlite3.Connection, turn_id: str) -> bool:
    """Delete an unstarted `status='pending'` assistant turn superseded during dispatch delay."""
    con.execute("BEGIN IMMEDIATE")
    try:
        cur = con.execute(
            "DELETE FROM turns WHERE turn_id = ? AND status = 'pending'",
            (str(turn_id),),
        )
        con.execute("COMMIT")
        return int(cur.rowcount) > 0
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def cancel_pending_session_assistant_turns(
    con: sqlite3.Connection,
    session_id: str,
) -> list[str]:
    """Delete unstarted `status='pending'` assistant turns in `session_id` and return their turn IDs."""
    con.execute("BEGIN IMMEDIATE")
    try:
        rows = con.execute(
            "SELECT turn_id FROM turns WHERE session_id = ? AND role = 'assistant' AND status = 'pending'",
            (str(session_id),),
        ).fetchall()
        cancelled_ids = [str(r["turn_id"]) for r in rows]
        if cancelled_ids:
            con.execute(
                "DELETE FROM turns WHERE session_id = ? AND role = 'assistant' AND status = 'pending'",
                (str(session_id),),
            )
        con.execute("COMMIT")
        return cancelled_ids
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def parse_turn_taint_sources(raw: Any) -> list[str] | None:
    """Decode `turns.taint_sources_json`, preserving `None` for unrecorded/pre-migration rows.

    Returns:
    - `None` when `raw` is SQL `NULL` / empty (pre-migration or unrecorded; NEVER fabricated as clean).
    - `[]` when explicitly recorded as clean (`"[]"`).
    - Non-empty `list[str]` when external taint sources entered the turn.
    """
    if raw is None:
        return None
    if isinstance(raw, (list, tuple)):
        return [str(x).strip() for x in raw if str(x).strip()]
    cleaned = str(raw).strip()
    if not cleaned:
        return None
    try:
        parsed = json.loads(cleaned)
    except ValueError:
        return None
    if not isinstance(parsed, list):
        return None
    return [str(x).strip() for x in parsed if str(x).strip()]


def parse_tool_calls_json(raw: Any) -> list[dict[str, Any]]:
    """Decode `turns.tool_calls_json` into a safe list of redacted tool call dicts (`sug_f88c4111c42f`)."""
    if isinstance(raw, list):
        return [item for item in raw if isinstance(item, dict)]
    s = str(raw or "").strip()
    if not s:
        return []
    try:
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [item for item in parsed if isinstance(item, dict)]
    except ValueError:
        pass
    return []


def complete_turn(
    con: sqlite3.Connection,
    turn_id: str,
    *,
    status: str = "done",
    content: str,
    shadow_note: str,
    emotion: str,
    emotion_reasoning: str = "",
    emotion_source: str = "",
    opened_emotion: str = "",
    silence_kind: str = "",
    silence_reason: str = "",
    typing_char_count: int | None = None,
    typing_checked_at_utc: str = "",
    taint_sources: Sequence[str] | None = None,
    tool_calls: Sequence[dict[str, Any]] | None = None,
    chip_id: str,
    model: str,
    endpoint: str,
    prompt_tokens: int,
    completion_tokens: int,
    finished_at: float | None = None,
) -> dict[str, Any]:
    finished = time.time() if finished_at is None else float(finished_at)
    tc_val = None if typing_char_count is None else max(0, int(typing_char_count))
    taint_json: str | None = (
        None
        if taint_sources is None
        else json.dumps(
            [str(s).strip() for s in taint_sources if str(s).strip()],
            ensure_ascii=False,
        )
    )
    tool_calls_json = (
        json.dumps([dict(item) for item in tool_calls if isinstance(item, dict)], ensure_ascii=False)
        if tool_calls
        else ""
    )
    con.execute("BEGIN IMMEDIATE")
    try:
        row = con.execute(
            "SELECT session_id FROM turns WHERE turn_id = ?", (turn_id,)
        ).fetchone()
        if row is None:
            raise KeyError(f"turn not found: {turn_id!r}")
        con.execute(
            "UPDATE turns SET "
            "status = ?, content = ?, shadow_note = ?, emotion = ?, "
            "emotion_reasoning = ?, emotion_source = ?, opened_emotion = ?, "
            "silence_kind = ?, silence_reason = ?, "
            "typing_char_count = ?, typing_checked_at_utc = ?, taint_sources_json = ?, "
            "tool_calls_json = ?, "
            "chip_id = ?, model = ?, endpoint = ?, "
            "prompt_tokens = ?, completion_tokens = ?, finished_at = ? "
            "WHERE turn_id = ?",
            (
                status,
                content,
                shadow_note,
                emotion,
                str(emotion_reasoning or ""),
                str(emotion_source or ""),
                str(opened_emotion or ""),
                str(silence_kind or "").strip(),
                " ".join(str(silence_reason or "").split()).strip()[:280],
                tc_val,
                str(typing_checked_at_utc or "").strip(),
                taint_json,
                tool_calls_json,
                chip_id,
                model,
                endpoint,
                int(prompt_tokens),
                int(completion_tokens),
                finished,
                turn_id,
            ),
        )
        con.execute(
            "UPDATE sessions SET updated_at = ? WHERE session_id = ?",
            (finished, row["session_id"]),
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return get_turn(con, turn_id)  # type: ignore[return-value]


def get_turn(con: sqlite3.Connection, turn_id: str) -> dict[str, Any] | None:
    row = con.execute(
        "SELECT * FROM turns WHERE turn_id = ?", (turn_id,)
    ).fetchone()
    return dict(row) if row is not None else None


def list_session_turns(
    con: sqlite3.Connection,
    session_id: str,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    if limit is not None:
        rows = con.execute(
            "SELECT * FROM turns WHERE session_id = ? "
            "ORDER BY started_at DESC, rowid DESC LIMIT ?",
            (session_id, int(limit)),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]
    rows = con.execute(
        "SELECT * FROM turns WHERE session_id = ? ORDER BY started_at ASC, rowid ASC",
        (session_id,),
    ).fetchall()
    return [dict(r) for r in rows]


def get_last_settled_emotion(
    con: sqlite3.Connection,
    session_id: str,
    *,
    default: str = "neutral",
) -> str:
    row = con.execute(
        "SELECT emotion FROM turns "
        "WHERE session_id = ? AND role = 'assistant' AND status = 'done' "
        "ORDER BY started_at DESC, rowid DESC LIMIT 1",
        (session_id,),
    ).fetchone()
    if row is None or not row["emotion"]:
        return default
    return str(row["emotion"])


def get_last_completed_turn_ts(
    con: sqlite3.Connection,
    *,
    session_id: str | None = None,
    role: str | None = "assistant",
    exclude_turn_ids: tuple[str, ...] = (),
) -> float | None:
    """Return the most recent completed turn timestamp (defaults to role='assistant')."""
    clauses = ["status = 'done'"]
    params: list[Any] = []
    if role is not None:
        clauses.append("role = ?")
        params.append(role)
    if session_id is not None:
        clauses.append("session_id = ?")
        params.append(session_id)
    if exclude_turn_ids:
        placeholders = ",".join("?" for _ in exclude_turn_ids)
        clauses.append(f"turn_id NOT IN ({placeholders})")
        params.extend(exclude_turn_ids)

    sql = (
        "SELECT COALESCE(finished_at, started_at) AS ts FROM turns "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY COALESCE(finished_at, started_at) DESC, rowid DESC LIMIT 1"
    )
    row = con.execute(sql, params).fetchone()
    if row is None or row["ts"] is None:
        return None
    return float(row["ts"])


def get_meta(con: sqlite3.Connection, key: str) -> str | None:
    """Read a key from `turns.sqlite -> meta`."""
    row = con.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
    return str(row["value"]) if row is not None else None


def count_completed_turns_for_owner(
    con: sqlite3.Connection,
    owner_username: str,
    *,
    exclude_turn_ids: tuple[str, ...] = (),
) -> int:
    """Count completed user/assistant turns across all sessions owned by `owner_username`."""
    owner = owner_username.strip().lower()
    clauses = [
        "s.owner_username = ?",
        "t.status IN ('done', 'read_no_reply')",
        "t.role IN ('user', 'assistant')",
    ]
    params: list[Any] = [owner]
    if exclude_turn_ids:
        placeholders = ",".join("?" for _ in exclude_turn_ids)
        clauses.append(f"t.turn_id NOT IN ({placeholders})")
        params.extend(exclude_turn_ids)
    sql = (
        "SELECT COUNT(*) AS cnt FROM turns t "
        "JOIN sessions s ON t.session_id = s.session_id "
        f"WHERE {' AND '.join(clauses)}"
    )
    row = con.execute(sql, params).fetchone()
    return int(row["cnt"]) if row is not None else 0


def list_unrecorded_turns(
    con: sqlite3.Connection,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Return completed turns across all sessions not yet recorded in the private diary."""
    base_sql = (
        "SELECT t.*, s.title AS session_title, s.owner_username AS owner_username "
        "FROM turns t "
        "JOIN sessions s ON t.session_id = s.session_id "
        "WHERE t.status IN ('done', 'read_no_reply') "
        "  AND t.role IN ('user', 'assistant') "
        "  AND t.diary_recorded = 0 "
        "ORDER BY t.started_at ASC, t.rowid ASC"
    )
    if limit is not None:
        rows = con.execute(f"{base_sql} LIMIT ?", (int(limit),)).fetchall()
    else:
        rows = con.execute(base_sql).fetchall()
    return [dict(r) for r in rows]


def count_unrecorded_turns(con: sqlite3.Connection) -> int:
    """Count completed user/assistant turns across all sessions awaiting diary consideration."""
    row = con.execute(
        "SELECT COUNT(*) AS cnt FROM turns "
        "WHERE status IN ('done', 'read_no_reply') AND role IN ('user', 'assistant') AND diary_recorded = 0"
    ).fetchone()
    return int(row["cnt"]) if row is not None else 0


def mark_turns_diary_recorded(
    con: sqlite3.Connection,
    turn_ids: Sequence[str],
) -> int:
    """Atomically mark the specified turn IDs as `diary_recorded = 1`."""
    ids = [str(tid) for tid in turn_ids if tid]
    if not ids:
        return 0
    placeholders = ",".join("?" for _ in ids)
    con.execute("BEGIN IMMEDIATE")
    try:
        cur = con.execute(
            f"UPDATE turns SET diary_recorded = 1 WHERE turn_id IN ({placeholders})",
            ids,
        )
        con.execute("COMMIT")
        return int(cur.rowcount)
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def mark_all_turns_diary_recorded(con: sqlite3.Connection) -> int:
    """Atomically mark all existing completed turns as `diary_recorded = 1`."""
    con.execute("BEGIN IMMEDIATE")
    try:
        cur = con.execute(
            "UPDATE turns SET diary_recorded = 1 "
            "WHERE status IN ('done', 'read_no_reply') AND role IN ('user', 'assistant') AND diary_recorded = 0"
        )
        con.execute("COMMIT")
        return int(cur.rowcount)
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def list_unreflected_turns(
    con: sqlite3.Connection,
    *,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Return completed turns across all sessions not yet reviewed by `self_reflection`."""
    base_sql = (
        "SELECT t.*, s.title AS session_title, s.owner_username AS owner_username "
        "FROM turns t "
        "JOIN sessions s ON t.session_id = s.session_id "
        "WHERE t.status IN ('done', 'read_no_reply') "
        "  AND t.role IN ('user', 'assistant') "
        "  AND t.reflection_reviewed = 0 "
        "ORDER BY t.started_at ASC, t.rowid ASC"
    )
    if limit is not None:
        rows = con.execute(f"{base_sql} LIMIT ?", (int(limit),)).fetchall()
    else:
        rows = con.execute(base_sql).fetchall()
    return [dict(r) for r in rows]


def count_unreflected_turns(con: sqlite3.Connection) -> int:
    """Count completed user/assistant turns awaiting `self_reflection` triage."""
    row = con.execute(
        "SELECT COUNT(*) AS cnt FROM turns "
        "WHERE status IN ('done', 'read_no_reply') AND role IN ('user', 'assistant') AND reflection_reviewed = 0"
    ).fetchone()
    return int(row["cnt"]) if row is not None else 0


def mark_turns_reflection_reviewed(
    con: sqlite3.Connection,
    turn_ids: Sequence[str],
) -> int:
    """Atomically mark the specified turn IDs as `reflection_reviewed = 1`."""
    ids = [str(tid) for tid in turn_ids if tid]
    if not ids:
        return 0
    placeholders = ",".join("?" for _ in ids)
    con.execute("BEGIN IMMEDIATE")
    try:
        cur = con.execute(
            f"UPDATE turns SET reflection_reviewed = 1 WHERE turn_id IN ({placeholders})",
            ids,
        )
        con.execute("COMMIT")
        return int(cur.rowcount)
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def mark_all_turns_reflection_reviewed(con: sqlite3.Connection) -> int:
    """Atomically mark all existing completed turns as `reflection_reviewed = 1`."""
    con.execute("BEGIN IMMEDIATE")
    try:
        cur = con.execute(
            "UPDATE turns SET reflection_reviewed = 1 "
            "WHERE status IN ('done', 'read_no_reply') AND role IN ('user', 'assistant') AND reflection_reviewed = 0"
        )
        con.execute("COMMIT")
        return int(cur.rowcount)
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def list_sessions_with_counts(
    con: sqlite3.Connection,
    *,
    owner_username: str | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Return sessions ordered newest-first with completed turn counts & timestamps."""
    params: list[Any] = []
    where = ""
    if owner_username is not None:
        where = "WHERE s.owner_username = ? "
        params.append(owner_username.strip().lower())
    limit_sql = ""
    if limit is not None:
        limit_sql = "LIMIT ?"
        params.append(max(1, int(limit)))
    rows = con.execute(
        "SELECT s.session_id, s.title, s.owner_username, s.created_at, s.updated_at, "
        "       COUNT(CASE WHEN t.status IN ('done', 'read_no_reply') THEN 1 END) AS turn_count, "
        "       COUNT(CASE WHEN t.role = 'assistant' AND t.status IN ('done', 'read_no_reply') THEN 1 END) AS exchange_count, "
        "       MAX(CASE WHEN t.status IN ('done', 'read_no_reply') THEN COALESCE(t.finished_at, t.started_at) END) AS last_turn_at "
        "FROM sessions s "
        "LEFT JOIN turns t ON s.session_id = t.session_id "
        f"{where}"
        "GROUP BY s.session_id "
        "ORDER BY COALESCE(MAX(CASE WHEN t.status IN ('done', 'read_no_reply') THEN COALESCE(t.finished_at, t.started_at) END), s.created_at) DESC, "
        "         s.created_at DESC "
        f"{limit_sql}",
        params,
    ).fetchall()
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["created_at_utc"] = format_epoch_utc(item.get("created_at"))
        item["updated_at_utc"] = format_epoch_utc(item.get("updated_at"))
        item["last_turn_at_utc"] = (
            format_epoch_utc(item.get("last_turn_at"))
            if item.get("last_turn_at") is not None
            else ""
        )
        out.append(item)
    return out


def get_session_turns_window(
    con: sqlite3.Connection,
    session_id: str,
    *,
    limit: int = 20,
    around_turn_id: str | None = None,
) -> list[dict[str, Any]]:
    """Return completed turns from a session: either the last `limit` or centered around `around_turn_id`."""
    cap = max(1, min(100, int(limit)))
    if not around_turn_id:
        rows = con.execute(
            "SELECT * FROM turns WHERE session_id = ? AND status IN ('done', 'read_no_reply') "
            "ORDER BY started_at DESC, rowid DESC LIMIT ?",
            (session_id, cap),
        ).fetchall()
        return [dict(r) for r in reversed(rows)]

    all_rows = con.execute(
        "SELECT * FROM turns WHERE session_id = ? AND status IN ('done', 'read_no_reply') "
        "ORDER BY started_at ASC, rowid ASC",
        (session_id,),
    ).fetchall()
    target_idx: int | None = None
    for idx, row in enumerate(all_rows):
        if row["turn_id"] == around_turn_id:
            target_idx = idx
            break
    if target_idx is None:
        return [dict(r) for r in all_rows[-cap:]]
    half = cap // 2
    start = max(0, target_idx - half)
    end = min(len(all_rows), start + cap)
    start = max(0, end - cap)
    return [dict(r) for r in all_rows[start:end]]


def get_turns_by_ids(
    con: sqlite3.Connection,
    turn_ids: Sequence[str],
) -> list[dict[str, Any]]:
    """Read completed turns by exact `turn_id` list in chronological order."""
    ids = [str(tid) for tid in turn_ids if tid]
    if not ids:
        return []
    placeholders = ",".join("?" for _ in ids)
    rows = con.execute(
        "SELECT t.turn_id, t.session_id, t.role, t.status, t.speaker, t.created_at_utc, t.initiative_meta, "
        "       t.content, t.shadow_note, t.silence_kind, t.silence_reason, "
        "       t.typing_char_count, t.typing_checked_at_utc, t.taint_sources_json, "
        "       t.started_at, t.finished_at, "
        "       s.title AS session_title, s.owner_username AS owner_username "
        "FROM turns t "
        "JOIN sessions s ON t.session_id = s.session_id "
        f"WHERE t.turn_id IN ({placeholders}) AND t.status IN ('done', 'read_no_reply') "
        "ORDER BY t.started_at ASC, t.rowid ASC",
        ids,
    ).fetchall()
    return [dict(r) for r in rows]


def list_turns_in_utc_window(
    con: sqlite3.Connection,
    *,
    start_epoch: float,
    end_epoch: float,
    owner_username: str | None = None,
    limit: int = 200,
) -> list[dict[str, Any]]:
    """Return completed turns strictly inside `[start_epoch, end_epoch]` (deterministic UTC bounds)."""
    lo = float(start_epoch)
    hi = float(end_epoch)
    if lo > hi:
        raise ValueError(f"start_epoch ({lo}) must be <= end_epoch ({hi})")
    cap = max(1, int(limit))
    clauses = [
        "t.status IN ('done', 'read_no_reply')",
        "t.role IN ('user', 'assistant')",
        "t.started_at >= ?",
        "t.started_at <= ?",
    ]
    params: list[Any] = [lo, hi]
    if owner_username is not None:
        clauses.append("s.owner_username = ?")
        params.append(owner_username.strip().lower())
    params.append(cap)
    rows = con.execute(
        "SELECT t.*, s.title AS session_title, s.owner_username AS owner_username "
        "FROM turns t "
        "JOIN sessions s ON t.session_id = s.session_id "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY t.started_at ASC, t.rowid ASC LIMIT ?",
        params,
    ).fetchall()
    return [dict(r) for r in rows]


def set_meta(con: sqlite3.Connection, key: str, value: str) -> None:
    """Atomically upsert a key/value pair into `turns.sqlite -> meta`."""
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


# ---------------------------------------------------------------------------
# ops.sqlite: atomic operation records (fixed Pattern §5)
# ---------------------------------------------------------------------------


def run_operation(
    con: sqlite3.Connection,
    key: str,
    fn: Callable[[], Any],
    *,
    detail: str = "",
) -> Any:
    """Execute `fn` at most once for a stable intent `key`.

    Uses a `BEGIN IMMEDIATE` transaction enforcing PRIMARY KEY uniqueness on
    `operations.key` so concurrent callers cannot race between SELECT and INSERT:
    - If `key` already exists with state `'done'`, returns `{"status": "not_replayed", ...}`.
    - If `key` already exists with state `'running'`, raises `OperationInterruptedError`
      for human inspection rather than auto-retrying an uncertain mutation.
    - If `fn()` raises, state intentionally remains `'running'` on disk.
    """
    now = time.time()
    con.execute("BEGIN IMMEDIATE")
    try:
        try:
            con.execute(
                "INSERT INTO operations(key, state, detail, updated_at) "
                "VALUES (?, 'running', ?, ?)",
                (key, detail, now),
            )
            con.execute("COMMIT")
        except sqlite3.IntegrityError:
            row = con.execute(
                "SELECT state, detail FROM operations WHERE key = ?",
                (key,),
            ).fetchone()
            con.execute("ROLLBACK")
            if row is None:
                raise
            state = row["state"]
            if state == "running":
                raise OperationInterruptedError(
                    f"operation {key!r} was interrupted while running; inspect before retrying"
                )
            return {
                "status": "not_replayed",
                "prior": state,
                "detail": row["detail"],
            }
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise

    # Execute outside the SQLite write lock; if this raises, state stays 'running'.
    result = fn()

    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(
            "UPDATE operations SET state = 'done', updated_at = ? WHERE key = ?",
            (time.time(), key),
        )
        con.execute("COMMIT")
    except Exception:
        con.execute("ROLLBACK")
        raise
    return result


# ---------------------------------------------------------------------------
# locks.sqlite: persistent arm-once + stale-lock recovery (fixed Pattern §13)
# ---------------------------------------------------------------------------


def is_pid_alive(pid: int | None) -> bool:
    """Return True if OS process `pid` is currently alive (cross-platform, zero external deps)."""
    if pid is None or isinstance(pid, bool):
        return False
    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return False
    if pid_int <= 0:
        return False
    if pid_int == os.getpid():
        return True
    if os.name == "nt":
        import ctypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        STILL_ACTIVE = 259
        ERROR_ACCESS_DENIED = 5
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid_int)
        if not handle:
            err = kernel32.GetLastError()
            return err == ERROR_ACCESS_DENIED
        try:
            exit_code = ctypes.c_ulong(0)
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return int(exit_code.value) == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid_int, 0)
        return True
    except PermissionError:
        return True
    except OSError:
        return False


def _decode_owner_meta(raw: Any) -> dict[str, Any]:
    if not raw or not isinstance(raw, str):
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except ValueError:
        return {}


def get_active_lock_info(
    con: sqlite3.Connection,
    key: str,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Inspect an active lock row including owner metadata and PID liveness."""
    row = con.execute(
        "SELECT key, started_at, owner_meta FROM active_locks WHERE key = ?",
        (key,),
    ).fetchone()
    if row is None:
        return None
    ts = time.time() if now is None else float(now)
    started_at = float(row["started_at"])
    meta = _decode_owner_meta(row["owner_meta"])
    raw_pid = meta.get("pid")
    pid_val = int(raw_pid) if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) else None
    return {
        "key": str(row["key"]),
        "started_at": started_at,
        "started_at_utc": str(meta.get("started_at_utc") or format_epoch_utc(started_at)),
        "age_s": max(0.0, ts - started_at),
        "owner_meta": meta,
        "pid": pid_val,
        "pid_alive": is_pid_alive(pid_val) if pid_val is not None else None,
    }


def arm_once(
    con: sqlite3.Connection,
    key: str,
    now: float | None = None,
    *,
    stale_after_s: float = 900.0,
    owner_meta: dict[str, Any] | None = None,
    reclaim_if_dead_pid: bool = False,
) -> bool:
    """Claim `key` atomically in `locks.sqlite`.

    - Returns True if no lock existed, recording `started_at = now` and optional `owner_meta`.
    - Returns False if an active lock exists with `now - started_at < stale_after_s`
      (unless `reclaim_if_dead_pid=True` and the recorded owner PID is dead).
    - If stale (or dead PID when enabled), recovers the lock by overwriting `started_at`
      and `owner_meta`, inserting a visible row in `lock_recoveries`, and returning True.
    """
    ts = time.time() if now is None else float(now)
    meta_json = json.dumps(owner_meta, ensure_ascii=False) if owner_meta else ""
    con.execute("BEGIN IMMEDIATE")
    try:
        row = con.execute(
            "SELECT started_at, owner_meta FROM active_locks WHERE key = ?",
            (key,),
        ).fetchone()
        if row is None:
            con.execute(
                "INSERT INTO active_locks(key, started_at, owner_meta) VALUES (?, ?, ?)",
                (key, ts, meta_json),
            )
            con.execute("COMMIT")
            return True

        started_at = float(row["started_at"])
        stale_for = max(0.0, ts - started_at)
        dead_owner = False
        if reclaim_if_dead_pid and stale_for < stale_after_s:
            existing_meta = _decode_owner_meta(row["owner_meta"])
            raw_pid = existing_meta.get("pid")
            if isinstance(raw_pid, int) and not isinstance(raw_pid, bool) and not is_pid_alive(raw_pid):
                dead_owner = True

        if stale_for < stale_after_s and not dead_owner:
            con.execute("ROLLBACK")
            return False

        con.execute(
            "UPDATE active_locks SET started_at = ?, owner_meta = ? WHERE key = ?",
            (ts, meta_json, key),
        )
        con.execute(
            "INSERT INTO lock_recoveries(key, stale_for, recovered_at) VALUES (?, ?, ?)",
            (key, stale_for, ts),
        )
        con.execute("COMMIT")
        return True
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def finish(
    con: sqlite3.Connection,
    key: str,
    *,
    expected_manager_id: str | None = None,
) -> bool:
    """Release an active lock key cleanly (optionally guarding by `expected_manager_id`)."""
    con.execute("BEGIN IMMEDIATE")
    try:
        if expected_manager_id:
            row = con.execute(
                "SELECT owner_meta FROM active_locks WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None:
                con.execute("COMMIT")
                return False
            existing_meta = _decode_owner_meta(row["owner_meta"])
            holder_mgr = str(existing_meta.get("manager_id") or "").strip()
            if holder_mgr and holder_mgr != expected_manager_id:
                con.execute("ROLLBACK")
                return False
        cur = con.execute("DELETE FROM active_locks WHERE key = ?", (key,))
        con.execute("COMMIT")
        return bool(cur.rowcount)
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def list_lock_recoveries(
    con: sqlite3.Connection,
    *,
    key: str | None = None,
) -> list[dict[str, Any]]:
    if key is not None:
        rows = con.execute(
            "SELECT id, key, stale_for, recovered_at FROM lock_recoveries "
            "WHERE key = ? ORDER BY id ASC",
            (key,),
        ).fetchall()
    else:
        rows = con.execute(
            "SELECT id, key, stale_for, recovered_at FROM lock_recoveries ORDER BY id ASC"
        ).fetchall()
    return [dict(r) for r in rows]


def has_active_lock_prefix(
    con: sqlite3.Connection,
    prefix: str,
    *,
    now: float | None = None,
    stale_after_s: float = 900.0,
) -> bool:
    """Return True if any non-stale active lock starts with `prefix`."""
    ts = time.time() if now is None else float(now)
    rows = con.execute(
        "SELECT key, started_at FROM active_locks WHERE key LIKE ?",
        (f"{prefix}%",),
    ).fetchall()
    for row in rows:
        if (ts - float(row["started_at"])) < stale_after_s:
            return True
    return False


# ---------------------------------------------------------------------------
# locks.sqlite -> suppressions: strictly operational auto-expiring backoff/inhibit leases (A5)
# ---------------------------------------------------------------------------

VALID_SUPPRESSION_MODES: frozenset[str] = frozenset({"backoff", "inhibit"})


def set_suppression_lease(
    con: sqlite3.Connection,
    target_channel: str,
    *,
    duration_s: float,
    reason: str,
    source_layer: str,
    mode: str = "backoff",
    now: float | None = None,
) -> dict[str, Any]:
    """Create or extend an operational auto-expiring suppression lease in `locks.sqlite`."""
    channel = (target_channel or "").strip()
    if not channel:
        raise ValueError("target_channel must be non-empty")
    clean_mode = (mode or "").strip().lower()
    if clean_mode not in VALID_SUPPRESSION_MODES:
        raise ValueError(
            f"invalid suppression mode {mode!r}; expected one of {sorted(VALID_SUPPRESSION_MODES)}"
        )
    dur = float(duration_s)
    if dur <= 0.0:
        raise ValueError("duration_s must be positive")
    clean_reason = (reason or "").strip()
    clean_source = (source_layer or "").strip()
    if not clean_reason or not clean_source:
        raise ValueError("reason and source_layer must be non-empty")

    ts = time.time() if now is None else float(now)
    expires = ts + dur
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(
            "INSERT INTO suppressions(target_channel, mode, reason, source_layer, created_at, expires_at) "
            "VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(target_channel) DO UPDATE SET "
            "  mode = excluded.mode, "
            "  reason = excluded.reason, "
            "  source_layer = excluded.source_layer, "
            "  created_at = excluded.created_at, "
            "  expires_at = MAX(suppressions.expires_at, excluded.expires_at)",
            (channel, clean_mode, clean_reason, clean_source, ts, expires),
        )
        row = con.execute(
            "SELECT target_channel, mode, reason, source_layer, created_at, expires_at "
            "FROM suppressions WHERE target_channel = ?",
            (channel,),
        ).fetchone()
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    assert row is not None
    return dict(row)


def get_active_suppression(
    con: sqlite3.Connection,
    target_channel: str,
    *,
    now: float | None = None,
) -> dict[str, Any] | None:
    """Return active suppression lease for `target_channel` (auto-clearing if expired)."""
    channel = (target_channel or "").strip()
    if not channel:
        return None
    ts = time.time() if now is None else float(now)
    row = con.execute(
        "SELECT target_channel, mode, reason, source_layer, created_at, expires_at "
        "FROM suppressions WHERE target_channel = ?",
        (channel,),
    ).fetchone()
    if row is None:
        return None
    remaining = float(row["expires_at"]) - ts
    if remaining <= 0.0:
        con.execute("BEGIN IMMEDIATE")
        try:
            con.execute(
                "DELETE FROM suppressions WHERE target_channel = ? AND expires_at <= ?",
                (channel, ts),
            )
            con.execute("COMMIT")
        except Exception:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        return None
    out = dict(row)
    out["remaining_s"] = remaining
    return out


def clear_suppression_lease(con: sqlite3.Connection, target_channel: str) -> bool:
    """Clear a suppression lease explicitly, returning True if one existed."""
    channel = (target_channel or "").strip()
    if not channel:
        return False
    con.execute("BEGIN IMMEDIATE")
    try:
        cur = con.execute("DELETE FROM suppressions WHERE target_channel = ?", (channel,))
        con.execute("COMMIT")
        return cur.rowcount == 1
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise


def list_active_suppressions(
    con: sqlite3.Connection,
    *,
    now: float | None = None,
) -> list[dict[str, Any]]:
    """Return all currently active suppression leases (pruning expired rows)."""
    ts = time.time() if now is None else float(now)
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute("DELETE FROM suppressions WHERE expires_at <= ?", (ts,))
        rows = con.execute(
            "SELECT target_channel, mode, reason, source_layer, created_at, expires_at "
            "FROM suppressions ORDER BY expires_at ASC"
        ).fetchall()
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    out: list[dict[str, Any]] = []
    for r in rows:
        item = dict(r)
        item["remaining_s"] = max(0.0, float(item["expires_at"]) - ts)
        out.append(item)
    return out


# ---------------------------------------------------------------------------
# outbound.sqlite: queued approval gate (fixed Patterns §1 & §2)
# ---------------------------------------------------------------------------


def make_approval_code(send_id: str, secret: str) -> str:
    """Generate a send-ID-bound approval code."""
    return hmac.new(
        secret.encode("utf-8"),
        send_id.encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()[:16]


def verify_approval_code(approval_code: str, send_id: str, secret: str) -> bool:
    """Constant-time check that an approval code is bound to `send_id`."""
    expected = make_approval_code(send_id, secret)
    return hmac.compare_digest(str(approval_code), expected)


def queue_send(
    con: sqlite3.Connection,
    kind: str,
    target: str,
    body: str,
    *,
    cfg_path: str | Path | None = None,
) -> str:
    """Queue an outbound payload for human approval.

    Checks `require_outbound()` before creating the queued record.
    """
    require_outbound(cfg_path)
    send_id = uuid.uuid4().hex
    now = time.time()
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(
            "INSERT INTO outbound(send_id, kind, target, body, state, created_at, sent_at, error) "
            "VALUES (?, ?, ?, ?, 'queued', ?, NULL, NULL)",
            (send_id, kind, target, body, now),
        )
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    return send_id


def release_send(
    con: sqlite3.Connection,
    send_id: str,
    approval_code: str,
    *,
    verify_code: Callable[[str, str], bool],
    transport: Callable[[dict[str, Any]], Any],
    cfg_path: str | Path | None = None,
) -> dict[str, Any]:
    """Release a queued outbound send using atomic `queued -> sending -> sent | failed`.

    - Double-checks `require_outbound(cfg_path)` immediately before claiming and
      dispatching so flipping the kill switch stops queued sends cleanly.
    - Verifies the approval code is bound to `send_id`.
    - Claims the row atomically from `queued` to `sending` inside `BEGIN IMMEDIATE`
      before invoking `transport`, preventing duplicate sends on double clicks.
    - Updates to `sent` on success or `failed` (with error message) on exception.
    """
    require_outbound(cfg_path)

    con.execute("BEGIN IMMEDIATE")
    try:
        row = con.execute(
            "SELECT send_id, kind, target, body, state FROM outbound WHERE send_id = ?",
            (send_id,),
        ).fetchone()
        if row is None:
            con.execute("ROLLBACK")
            raise KeyError(f"no queued send with id {send_id!r}")

        if not verify_code(approval_code, send_id):
            con.execute("ROLLBACK")
            raise PermissionError("approval code refused for this send")

        # Re-check kill switch right before transitioning state.
        require_outbound(cfg_path)

        cur = con.execute(
            "UPDATE outbound SET state = 'sending', error = NULL "
            "WHERE send_id = ? AND state = 'queued'",
            (send_id,),
        )
        if cur.rowcount != 1:
            con.execute("ROLLBACK")
            raise RuntimeError(
                f"send {send_id!r} already claimed or finalized (state={row['state']!r})"
            )
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise

    payload = {
        "send_id": row["send_id"],
        "kind": row["kind"],
        "target": row["target"],
        "body": row["body"],
    }

    try:
        transport(payload)
    except Exception as exc:
        con.execute("BEGIN IMMEDIATE")
        try:
            con.execute(
                "UPDATE outbound SET state = 'failed', error = ? "
                "WHERE send_id = ? AND state = 'sending'",
                (str(exc), send_id),
            )
            con.execute("COMMIT")
        except Exception:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
        raise

    sent_at = time.time()
    con.execute("BEGIN IMMEDIATE")
    try:
        con.execute(
            "UPDATE outbound SET state = 'sent', sent_at = ?, error = NULL "
            "WHERE send_id = ? AND state = 'sending'",
            (sent_at, send_id),
        )
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise

    return {"send_id": send_id, "state": "sent", "sent_at": sent_at}


def get_outbound(con: sqlite3.Connection, send_id: str) -> dict[str, Any] | None:
    row = con.execute(
        "SELECT * FROM outbound WHERE send_id = ?", (send_id,)
    ).fetchone()
    return dict(row) if row is not None else None
