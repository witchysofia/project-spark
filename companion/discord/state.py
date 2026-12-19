"""Per-resident Discord doorway persistence: WakeQueue, metadata log, and single-instance lock.

Invariants:
- All files live under `<data_dir>/discord/` (completely isolated per entity).
- `doorway.jsonl` is STRICTLY metadata-only: never writes tokens, raw message bodies,
  room topics, expecting-reply question text, or signed attachment URLs.
- `SingleInstanceLock` uses OS-level exclusive file locking (`msvcrt.locking` on Windows,
  `fcntl.flock` on POSIX) so a duplicate daemon for the same resident fails closed immediately.
- Corrupt `wakes.sqlite3` or `state.json` fails closed (quarantined aside, never silently reset).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from companion.config import get_data_dir
from companion.logging_store import redact_secrets

_FORBIDDEN_LOG_KEYS: frozenset[str] = frozenset(
    {
        "token",
        "bot_token",
        "content",
        "body",
        "text",
        "message",
        "message_text",
        "proposed_content",
        "summary_text",
        "prompt",
        "completion",
        "topic",
        "question",
        "url",
        "proxy_url",
        "authorization",
        "control_key",
    }
)


def resolve_discord_data_dir(data_dir: str | Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir)
    return get_data_dir() / "discord"


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _scrub_log_value(val: Any, *, max_list_items: int = 25) -> Any:
    if isinstance(val, str):
        return redact_secrets(val)[:300]
    if isinstance(val, dict):
        return {
            str(k): _scrub_log_value(v)
            for k, v in val.items()
            if str(k).strip().lower() not in _FORBIDDEN_LOG_KEYS
        }
    if isinstance(val, (list, tuple)):
        return [_scrub_log_value(x) for x in val[:max_list_items]]
    if isinstance(val, (int, float, bool)) or val is None:
        return val
    return redact_secrets(str(val))[:200]


class DoorwayMetadataLog:
    """Size-rotated, strictly metadata-only JSONL audit log (`data/discord/doorway.jsonl`)."""

    def __init__(
        self,
        path: str | Path,
        *,
        max_bytes: int = 2 * 1024 * 1024,
        rotations: int = 3,
    ) -> None:
        self.path = Path(path)
        self.max_bytes = max(4096, int(max_bytes))
        self.rotations = max(1, int(rotations))
        self._lock = threading.Lock()

    def _rotate_if_needed(self) -> None:
        try:
            if not self.path.is_file() or self.path.stat().st_size < self.max_bytes:
                return
            for idx in range(self.rotations, 0, -1):
                src = self.path if idx == 1 else self.path.with_name(f"{self.path.name}.{idx - 1}")
                dst = self.path.with_name(f"{self.path.name}.{idx}")
                if src.is_file():
                    os.replace(src, dst)
        except OSError:
            pass

    def write(self, event: str, **fields: Any) -> dict[str, Any]:
        record: dict[str, Any] = {
            "ts_utc": _now_iso(),
            "event": str(event or "unknown").strip()[:64],
        }
        for k, v in fields.items():
            key = str(k).strip()
            if not key or key.lower() in _FORBIDDEN_LOG_KEYS:
                continue
            max_items = 200 if key.endswith("_message_ids") else 25
            record[key] = _scrub_log_value(v, max_list_items=max_items)
        line = json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._rotate_if_needed()
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        return record

    def tail(self, limit: int = 30) -> list[dict[str, Any]]:
        if not self.path.is_file():
            return []
        try:
            lines = self.path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            return []
        out: list[dict[str, Any]] = []
        for raw in lines[-max(1, min(limit, 500)):]:
            try:
                parsed = json.loads(raw)
                if isinstance(parsed, dict):
                    out.append(parsed)
            except ValueError:
                continue
        return out


class SingleInstanceLock:
    """Exclusive OS file lock preventing two daemon processes for the same resident."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._fh: Any = None
        self.acquired = False

    def acquire(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fh = open(self.path, "a+", encoding="utf-8")
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fh.seek(0)
            fh.truncate()
            fh.write(json.dumps({"pid": os.getpid(), "started_at_utc": _now_iso()}) + "\n")
            fh.flush()
            self._fh = fh
            self.acquired = True
        except OSError as exc:
            fh.close()
            raise RuntimeError(
                f"Another discord daemon instance already holds lock {self.path}"
            ) from exc

    def release(self) -> None:
        fh = self._fh
        self._fh = None
        self.acquired = False
        if fh is None:
            return
        try:
            if os.name == "nt":
                import msvcrt

                fh.seek(0)
                msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                import fcntl

                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
        except OSError:
            pass
        finally:
            try:
                fh.close()
            except OSError:
                pass

    def __enter__(self) -> SingleInstanceLock:
        self.acquire()
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.release()


def quarantine_corrupt_file(path: Path) -> Path | None:
    """Move a corrupt state/queue file aside for admin inspection (never silently delete)."""
    if not path.exists():
        return None
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    dst = path.with_name(f"{path.name}.corrupt.{stamp}.{uuid.uuid4().hex[:6]}")
    try:
        os.replace(path, dst)
        return dst
    except OSError:
        return None


class WakeQueue:
    """WAL-mode SQLite wake queue (`data/discord/wakes.sqlite3`) with cancellation support."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        with self._lock, self._conn:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA busy_timeout=5000")
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS wakes (
                    id TEXT PRIMARY KEY,
                    created_at REAL NOT NULL,
                    available_at REAL NOT NULL,
                    reason TEXT NOT NULL,
                    channel_id TEXT NOT NULL,
                    slot_id TEXT NOT NULL DEFAULT '',
                    is_dm INTEGER NOT NULL,
                    payload_json TEXT NOT NULL,
                    status TEXT NOT NULL DEFAULT 'pending',
                    ack_json TEXT
                )
                """
            )
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)"
            )
            self._conn.execute(
                "INSERT OR IGNORE INTO meta(key, value) VALUES('version', '0')"
            )

    def _bump_version(self) -> int:
        row = self._conn.execute("SELECT value FROM meta WHERE key='version'").fetchone()
        version = int(row["value"]) + 1 if row else 1
        self._conn.execute("UPDATE meta SET value=? WHERE key='version'", (str(version),))
        return version

    def enqueue(self, payload: dict[str, Any], *, now: float | None = None) -> str:
        stamp = now if now is not None else time.time()
        wake_id = uuid.uuid4().hex
        delay = max(0.0, float(payload.get("delay_seconds") or 0.0))
        stored = dict(payload)
        stored["wake_id"] = wake_id
        with self._lock, self._conn:
            self._conn.execute(
                "INSERT INTO wakes(id, created_at, available_at, reason, channel_id, slot_id, is_dm, payload_json) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (
                    wake_id,
                    stamp,
                    stamp + delay,
                    str(payload.get("reason") or ""),
                    str(payload.get("channel_id") or ""),
                    str(payload.get("slot_id") or ""),
                    1 if payload.get("is_dm") else 0,
                    json.dumps(stored, sort_keys=True),
                ),
            )
            self._bump_version()
        return wake_id

    def pending_count(self) -> int:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n FROM wakes WHERE status='pending'"
            ).fetchone()
            return int(row["n"]) if row else 0

    def fetch_pending_metadata(self, limit: int = 25) -> list[dict[str, Any]]:
        """Metadata-only queue inspection (strictly zero message bodies)."""
        lim = max(1, min(int(limit), 100))
        with self._lock:
            rows = self._conn.execute(
                "SELECT id, created_at, available_at, reason, channel_id, slot_id, is_dm, status "
                "FROM wakes WHERE status='pending' ORDER BY created_at ASC LIMIT ?",
                (lim,),
            ).fetchall()
        return [
            {
                "wake_id": str(r["id"]),
                "reason": str(r["reason"]),
                "channel_id": str(r["channel_id"]),
                "slot_id": str(r["slot_id"]),
                "is_dm": bool(r["is_dm"]),
                "created_at": float(r["created_at"]),
                "available_at": float(r["available_at"]),
                "status": str(r["status"]),
            }
            for r in rows
        ]

    def fetch_due(self, *, limit: int = 10, now: float | None = None) -> list[dict[str, Any]]:
        stamp = now if now is not None else time.time()
        lim = max(1, min(int(limit), 50))
        with self._lock:
            rows = self._conn.execute(
                "SELECT payload_json FROM wakes WHERE status='pending' AND available_at<=? "
                "ORDER BY created_at ASC LIMIT ?",
                (stamp, lim),
            ).fetchall()
        return [json.loads(r["payload_json"]) for r in rows]

    def cancel_pending_ambient_for_channel(self, channel_id: str) -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE wakes SET status='cancelled', ack_json=? "
                "WHERE status='pending' AND channel_id=? AND reason IN ('ambient', 'ambient_time_sweep')",
                (json.dumps({"cancelled_reason": "superseded_by_direct"}), str(channel_id)),
            )
            if cur.rowcount:
                self._bump_version()
            return int(cur.rowcount)

    def cancel_all_pending(self, reason: str = "disabled") -> int:
        with self._lock, self._conn:
            cur = self._conn.execute(
                "UPDATE wakes SET status='cancelled', ack_json=? WHERE status='pending'",
                (json.dumps({"cancelled_reason": reason}),),
            )
            if cur.rowcount:
                self._bump_version()
            return int(cur.rowcount)

    def ack(self, wake_id: str, decision: dict[str, Any]) -> dict[str, Any] | None:
        with self._lock, self._conn:
            row = self._conn.execute(
                "SELECT status, payload_json FROM wakes WHERE id=?", (wake_id,)
            ).fetchone()
            if row is None:
                return None
            if row["status"] != "pending":
                return {"ok": True, "already_acked": True, "status": str(row["status"])}
            self._conn.execute(
                "UPDATE wakes SET status='acked', ack_json=? WHERE id=?",
                (json.dumps(decision, sort_keys=True), wake_id),
            )
            version = self._bump_version()
            return {"ok": True, "already_acked": False, "version": version}

    def close(self) -> None:
        with self._lock:
            self._conn.close()
