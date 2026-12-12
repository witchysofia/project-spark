"""Shared Resident Store v1 (`sug_166dd1715713` — four-week artifact test).

Authoritative specification (settled per Sofia's `rev_ca63bebe`, Azoth R3 `rev_cd2aff50`,
and Morgana R2):
- House-wide SQLite at `<repo_root>/data/store/entries.sqlite` (resolved strictly via
  `get_base_dir()`, NEVER `get_data_dir()`).
- Append-only `entries` table: `entry_id`, `author`, `timestamp_utc`, `body`,
  `seen_ids_json` + `seen_ids_capture_status` (`"ok" | "error"` so empty `[]` is
  distinguishable from capture failure), `web_tainted`, `taint_sources_json`.
  No subject, no tags, no reason field, no expiry, and no deletion/tombstones in v1.
- One write tool `store_write(body)` (one caller-supplied field only). `author`,
  `timestamp_utc`, `seen_ids`, and web-taint provenance are stamped by the harness.
- One read shape `store_read` returning discrete entries since the reader's cursor in
  insertion order, with explicit `truncated` reporting and ZERO visible counters,
  ZERO digests/summaries, and ZERO wake/knock notifications.
- Kill switch at `<repo_root>/config/shared_store.json` (`enabled: false` default).
- Host-only evaluation query (`evaluate_shared_store` / `manage.py eval_shared_store`)
  strictly invisible to both writers.
"""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.config import get_base_dir
from companion.entities import get_active_entity
from companion.guards.db import _open_guarded_db

SHARED_STORE_CONFIG_FILENAME = "shared_store.json"
SHARED_STORE_DB_REL = Path("data") / "store" / "entries.sqlite"
MAX_STORE_BODY_CHARS: int = 4000
DEFAULT_STORE_READ_LIMIT: int = 20
MAX_STORE_READ_LIMIT: int = 50
NO_START_TIMESTAMP_LITERAL: str = "no start timestamp recorded"

_SHARED_STORE_SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE TABLE IF NOT EXISTS entries (
        seq INTEGER PRIMARY KEY AUTOINCREMENT,
        entry_id TEXT NOT NULL UNIQUE,
        author TEXT NOT NULL,
        timestamp_utc TEXT NOT NULL,
        body TEXT NOT NULL,
        seen_ids_json TEXT,
        seen_ids_capture_status TEXT NOT NULL DEFAULT 'ok',
        web_tainted INTEGER NOT NULL DEFAULT 0,
        taint_sources_json TEXT NOT NULL DEFAULT '[]'
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS reader_cursors (
        reader TEXT PRIMARY KEY,
        last_seen_seq INTEGER NOT NULL DEFAULT 0,
        updated_at_utc TEXT NOT NULL
    )
    """,
    "CREATE INDEX IF NOT EXISTS idx_shared_store_entries_author ON entries (author)",
    "CREATE INDEX IF NOT EXISTS idx_shared_store_entries_ts ON entries (timestamp_utc)",
)


@dataclass(frozen=True)
class SharedStoreConfig:
    enabled: bool = False


def resolve_shared_store_config_path(cfg_path: str | Path | None = None) -> Path:
    if cfg_path is not None:
        return Path(cfg_path)
    try:
        from django.conf import settings

        if settings.configured and hasattr(settings, "COMPANION_CONFIG_DIR"):
            return Path(settings.COMPANION_CONFIG_DIR) / SHARED_STORE_CONFIG_FILENAME
    except ImportError:
        pass
    return get_base_dir() / "config" / SHARED_STORE_CONFIG_FILENAME


def resolve_shared_store_db_path(db_path: str | Path | None = None) -> Path:
    if db_path is not None:
        return Path(db_path)
    return get_base_dir() / SHARED_STORE_DB_REL


def load_shared_store_config(cfg_path: str | Path | None = None) -> SharedStoreConfig:
    """Fail-closed loader for `config/shared_store.json` (default `enabled=False`)."""
    path = resolve_shared_store_config_path(cfg_path)
    if not path.is_file():
        return SharedStoreConfig(enabled=False)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return SharedStoreConfig(enabled=False)
    if not isinstance(raw, dict):
        return SharedStoreConfig(enabled=False)
    return SharedStoreConfig(enabled=bool(raw.get("enabled", False)))


def open_shared_store_db(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = resolve_shared_store_db_path(db_path)
    return _open_guarded_db(
        path,
        frozenset({"entries", "reader_cursors"}),
        _SHARED_STORE_SCHEMA_STATEMENTS,
    )


def _utc_now(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def _current_resident_author(author: str | None = None) -> str:
    clean = str(author or "").strip().lower()
    if clean:
        return clean
    ent = get_active_entity()
    if ent is not None and ent.slug:
        return ent.slug.strip().lower()
    return "companion"


class StoreSeenTracker:
    """Per-turn server-side capture of `entry_id`s rendered by `store_read`."""

    def __init__(self) -> None:
        self._seen_ids: list[str] = []
        self._capture_error: bool = False

    def record_rendered(self, entry_ids: Sequence[str]) -> None:
        for eid in entry_ids:
            clean = str(eid or "").strip()
            if clean and clean not in self._seen_ids:
                self._seen_ids.append(clean)

    def mark_capture_error(self) -> None:
        self._capture_error = True

    def snapshot(self) -> tuple[list[str] | None, str]:
        if self._capture_error:
            return None, "error"
        return list(self._seen_ids), "ok"


def store_write(
    body: str,
    *,
    author: str | None = None,
    seen_ids: Sequence[str] | None = (),
    seen_ids_capture_status: str = "ok",
    web_tainted: bool = False,
    taint_sources: Sequence[str] = (),
    db_path: str | Path | None = None,
    cfg_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append one entry to the house-wide shared resident store."""
    if not load_shared_store_config(cfg_path).enabled:
        raise PermissionError(
            "shared resident store is disabled (`config/shared_store.json` enabled=false)"
        )
    clean_body = str(body or "").strip()
    if not clean_body:
        raise ValueError("store_write requires a non-empty 'body'")
    if len(clean_body) > MAX_STORE_BODY_CHARS:
        over = len(clean_body) - MAX_STORE_BODY_CHARS
        raise ValueError(
            f"store_write 'body' is {len(clean_body)} chars, exceeding max {MAX_STORE_BODY_CHARS} "
            f"chars by {over} chars (never silently clipped)"
        )
    eff_author = _current_resident_author(author)
    ts_dt = _utc_now(now_utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    entry_id = f"st_{uuid.uuid4().hex[:12]}"

    cap_status = "error" if str(seen_ids_capture_status or "").strip().lower() == "error" else "ok"
    if cap_status == "error" or seen_ids is None:
        seen_json: str | None = None
        cap_status = "error"
    else:
        seen_clean = [str(x).strip() for x in seen_ids if str(x).strip()]
        seen_json = json.dumps(seen_clean, ensure_ascii=False)

    clean_sources = [str(u).strip() for u in (taint_sources or ()) if str(u).strip()]
    sources_json = json.dumps(clean_sources, ensure_ascii=False)
    tainted_int = 1 if web_tainted else 0

    con = open_shared_store_db(db_path)
    try:
        con.execute("BEGIN IMMEDIATE")
        con.execute(
            "INSERT INTO entries "
            "(entry_id, author, timestamp_utc, body, seen_ids_json, seen_ids_capture_status, "
            " web_tainted, taint_sources_json) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (
                entry_id,
                eff_author,
                ts_iso,
                clean_body,
                seen_json,
                cap_status,
                tainted_int,
                sources_json,
            ),
        )
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()

    return {
        "status": "written",
        "entry_id": entry_id,
        "author": eff_author,
        "timestamp_utc": ts_iso,
        "web_tainted": bool(web_tainted),
        "taint_sources": clean_sources,
        "seen_ids_capture_status": cap_status,
    }


def store_read(
    *,
    reader: str | None = None,
    limit: int = DEFAULT_STORE_READ_LIMIT,
    db_path: str | Path | None = None,
    cfg_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Read discrete entries since the reader's cursor in insertion order (zero counters/digests)."""
    if not load_shared_store_config(cfg_path).enabled:
        raise PermissionError(
            "shared resident store is disabled (`config/shared_store.json` enabled=false)"
        )
    eff_reader = _current_resident_author(reader)
    try:
        eff_limit = max(1, min(MAX_STORE_READ_LIMIT, int(limit or DEFAULT_STORE_READ_LIMIT)))
    except (TypeError, ValueError):
        eff_limit = DEFAULT_STORE_READ_LIMIT
    ts_iso = _utc_now(now_utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    con = open_shared_store_db(db_path)
    try:
        con.execute("BEGIN IMMEDIATE")
        cur_row = con.execute(
            "SELECT last_seen_seq FROM reader_cursors WHERE reader = ?",
            (eff_reader,),
        ).fetchone()
        last_seq = int(cur_row["last_seen_seq"]) if cur_row is not None else 0

        rows = con.execute(
            "SELECT seq, entry_id, author, timestamp_utc, body, web_tainted, taint_sources_json "
            "FROM entries WHERE seq > ? ORDER BY seq ASC LIMIT ?",
            (last_seq, eff_limit + 1),
        ).fetchall()

        truncated = len(rows) > eff_limit
        delivered = rows[:eff_limit]
        entries_out: list[dict[str, Any]] = []
        new_last_seq = last_seq
        for r in delivered:
            new_last_seq = int(r["seq"])
            try:
                t_sources = json.loads(str(r["taint_sources_json"] or "[]"))
                if not isinstance(t_sources, list):
                    t_sources = []
            except ValueError:
                t_sources = []
            entries_out.append(
                {
                    "entry_id": str(r["entry_id"]),
                    "author": str(r["author"]),
                    "timestamp_utc": str(r["timestamp_utc"]),
                    "body": str(r["body"]),
                    "web_tainted": bool(r["web_tainted"]),
                    "taint_sources": [str(u) for u in t_sources if str(u).strip()],
                }
            )

        if delivered:
            con.execute(
                "INSERT INTO reader_cursors (reader, last_seen_seq, updated_at_utc) "
                "VALUES (?, ?, ?) "
                "ON CONFLICT(reader) DO UPDATE SET last_seen_seq = excluded.last_seen_seq, "
                "updated_at_utc = excluded.updated_at_utc",
                (eff_reader, new_last_seq, ts_iso),
            )
        con.commit()
    except Exception:
        con.rollback()
        raise
    finally:
        con.close()

    return {
        "status": "ok",
        "entries": entries_out,
        "truncated": truncated,
    }


def evaluate_shared_store(
    *,
    db_path: str | Path | None = None,
    cfg_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Host-only evaluation query (NEVER exposed to residents, tools, or telemetry)."""
    cfg = load_shared_store_config(cfg_path)
    path = resolve_shared_store_db_path(db_path)
    now_dt = _utc_now(now_utc)
    if not path.is_file():
        return {
            "enabled": cfg.enabled,
            "db_exists": False,
            "total_entries": 0,
            "by_author": {},
            "start_at": NO_START_TIMESTAMP_LITERAL,
            "elapsed_seconds": None,
            "elapsed_days": None,
            "azoth_entry_count": 0,
            "azoth_floor_15_met": False,
            "tainted_entries": 0,
            "seen_ids_capture_errors": 0,
        }

    con = open_shared_store_db(path)
    try:
        total = int(con.execute("SELECT COUNT(*) FROM entries").fetchone()[0])
        min_ts_row = con.execute("SELECT MIN(timestamp_utc) FROM entries").fetchone()
        min_ts = str(min_ts_row[0] or "").strip() if min_ts_row is not None else ""
        author_rows = con.execute(
            "SELECT author, COUNT(*) AS cnt FROM entries GROUP BY author ORDER BY author ASC"
        ).fetchall()
        by_author = {str(r["author"]): int(r["cnt"]) for r in author_rows}
        tainted_entries = int(
            con.execute("SELECT COUNT(*) FROM entries WHERE web_tainted != 0").fetchone()[0]
        )
        capture_errors = int(
            con.execute(
                "SELECT COUNT(*) FROM entries WHERE seen_ids_capture_status != 'ok'"
            ).fetchone()[0]
        )
    finally:
        con.close()

    elapsed_seconds: float | None = None
    elapsed_days: float | None = None
    if min_ts:
        try:
            norm = min_ts[:-1] + "+00:00" if min_ts.endswith(("Z", "z")) else min_ts
            start_dt = dt.datetime.fromisoformat(norm)
            if start_dt.tzinfo is None:
                start_dt = start_dt.replace(tzinfo=dt.timezone.utc)
            elapsed_seconds = max(0.0, (now_dt - start_dt.astimezone(dt.timezone.utc)).total_seconds())
            elapsed_days = round(elapsed_seconds / 86400.0, 2)
        except ValueError:
            pass

    azoth_cnt = int(by_author.get("azoth", 0))
    return {
        "enabled": cfg.enabled,
        "db_exists": True,
        "total_entries": total,
        "by_author": by_author,
        "start_at": min_ts if min_ts else NO_START_TIMESTAMP_LITERAL,
        "elapsed_seconds": elapsed_seconds,
        "elapsed_days": elapsed_days,
        "azoth_entry_count": azoth_cnt,
        "azoth_floor_15_met": azoth_cnt >= 15,
        "tainted_entries": tainted_entries,
        "seen_ids_capture_errors": capture_errors,
    }


STORE_WRITE_TOOL_SCHEMA: dict[str, Any] = {
    "name": "store_write",
    "description": (
        "Append a discrete entry to the shared resident store (`data/store/entries.sqlite`). "
        "Takes only `body`; author, UTC timestamp, rendered seen_ids, and web-taint provenance "
        "are stamped automatically. Append-only in v1 (no deletion, no wake/notification, no counters)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "body": {
                "type": "string",
                "description": f"Entry body text (non-empty, max {MAX_STORE_BODY_CHARS} chars).",
            }
        },
        "required": ["body"],
    },
}


STORE_READ_TOOL_SCHEMA: dict[str, Any] = {
    "name": "store_read",
    "description": (
        "Read unread discrete entries from the shared resident store in insertion order since your "
        "last read cursor. Returns discrete entries with author, timestamp_utc, body, and web-taint "
        "provenance, plus `truncated: true|false` when more unread entries remain."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": f"Maximum discrete entries to return (1..{MAX_STORE_READ_LIMIT}, default {DEFAULT_STORE_READ_LIMIT}).",
            }
        },
        "required": [],
    },
}


def make_shared_store_tool_handlers(
    *,
    is_primary: bool = True,
    author: str | None = None,
    tracker: StoreSeenTracker | None = None,
    turn_taint: Any | None = None,
    db_path: str | Path | None = None,
    cfg_path: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Build primary-only `store_read` and `store_write` handlers sharing a per-turn `StoreSeenTracker`."""
    eff_tracker = tracker if tracker is not None else StoreSeenTracker()

    def _read_handler(args: dict[str, Any]) -> dict[str, Any]:
        if not is_primary:
            return {
                "status": "refused",
                "error": "store_read is restricted to primary-host sessions",
                "error_kind": "semantic_refusal",
            }
        now_utc = now_fn() if now_fn is not None else None
        try:
            res = store_read(
                reader=author,
                limit=int(args.get("limit") or DEFAULT_STORE_READ_LIMIT),
                db_path=db_path,
                cfg_path=cfg_path,
                now_utc=now_utc,
            )
            try:
                eff_tracker.record_rendered([e["entry_id"] for e in res.get("entries") or []])
            except Exception:
                eff_tracker.mark_capture_error()
            return res
        except PermissionError as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "semantic_refusal"}
        except Exception as exc:
            eff_tracker.mark_capture_error()
            return {"status": "error", "error": str(exc), "error_kind": "transient"}

    def _write_handler(args: dict[str, Any]) -> dict[str, Any]:
        if not is_primary:
            return {
                "status": "refused",
                "error": "store_write is restricted to primary-host sessions",
                "error_kind": "semantic_refusal",
            }
        now_utc = now_fn() if now_fn is not None else None
        tainted_now = bool(getattr(turn_taint, "web_tainted", False)) if turn_taint is not None else False
        taint_urls = list(getattr(turn_taint, "taint_sources", ()) or ()) if turn_taint is not None else []
        seen_ids, cap_status = eff_tracker.snapshot()
        try:
            return store_write(
                str(args.get("body") or ""),
                author=author,
                seen_ids=seen_ids,
                seen_ids_capture_status=cap_status,
                web_tainted=tainted_now,
                taint_sources=taint_urls,
                db_path=db_path,
                cfg_path=cfg_path,
                now_utc=now_utc,
            )
        except PermissionError as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "semantic_refusal"}
        except ValueError as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "validation"}

    return {
        "store_read": _read_handler,
        "store_write": _write_handler,
    }
