"""Persistent outward-only Read-Later Queue with multi-cycle cursor continuation.

Stored per-entity at `data/reading_queue.json` (strictly outward-only, `.gitignore`d,
zero private host data). Allows Permanence cycles and waking primary turns to park
URLs/papers for later reading and resume long documents at exact `fetch_webpage`
character offsets (`cursor_offset`).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import tempfile
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from companion.config import get_data_dir
from companion.security.untrusted import UrlProvenanceAllowlist
from companion.tools.web_search import validate_public_http_url

MAX_READING_QUEUE_ITEMS = 25
MAX_DONE_HISTORY_ITEMS = 40
VALID_QUEUE_STATUSES: frozenset[str] = frozenset({"queued", "in_progress", "done"})


def _utc_iso(now_utc: dt.datetime | None = None) -> str:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=dt.timezone.utc)
    else:
        ts = ts.astimezone(dt.timezone.utc)
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_reading_queue_path(
    reading_queue_path: str | Path | None = None,
    *,
    data_dir: str | Path | None = None,
) -> Path:
    if reading_queue_path is not None:
        return Path(reading_queue_path)
    if data_dir is not None:
        return Path(data_dir) / "reading_queue.json"
    return get_data_dir() / "reading_queue.json"


def _normalize_queue_url(url: str) -> str:
    raw = (url or "").strip()
    try:
        parsed = urlparse(raw)
        scheme = (parsed.scheme or "https").lower()
        netloc = (parsed.netloc or "").lower()
        path = (parsed.path or "").rstrip("/")
        query = f"?{parsed.query}" if parsed.query else ""
        return f"{scheme}://{netloc}{path}{query}"
    except Exception:
        return raw.rstrip("/")


def _load_store(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"version": 1, "items": []}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {"version": 1, "items": []}
    if not isinstance(raw, dict):
        return {"version": 1, "items": []}
    items = raw.get("items")
    if not isinstance(items, list):
        items = []
    return {
        "version": int(raw.get("version") or 1),
        "items": [dict(row) for row in items if isinstance(row, dict)],
    }


def _save_store(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Keep active items intact; prune oldest `done` items beyond history bound.
    items = data.get("items") or []
    active = [row for row in items if row.get("status") in ("queued", "in_progress")]
    done = [row for row in items if row.get("status") == "done"]
    done.sort(key=lambda r: str(r.get("updated_at_utc") or ""), reverse=True)
    data_to_write = {"version": 1, "items": active + done[:MAX_DONE_HISTORY_ITEMS]}
    payload = json.dumps(data_to_write, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".reading_queue_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def load_reading_queue(
    *,
    reading_queue_path: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    path = resolve_reading_queue_path(reading_queue_path, data_dir=data_dir)
    return list(_load_store(path).get("items") or [])


def list_active_reading_queue(
    *,
    reading_queue_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    limit: int = MAX_READING_QUEUE_ITEMS,
) -> list[dict[str, Any]]:
    items = load_reading_queue(reading_queue_path=reading_queue_path, data_dir=data_dir)
    in_prog = [r for r in items if r.get("status") == "in_progress"]
    queued = [r for r in items if r.get("status") == "queued"]
    in_prog.sort(key=lambda r: str(r.get("updated_at_utc") or ""), reverse=True)
    queued.sort(key=lambda r: str(r.get("added_at_utc") or ""))
    return (in_prog + queued)[: max(1, int(limit))]


def enqueue_reading_item(
    *,
    url: str,
    title: str = "",
    note: str = "",
    topic: str = "",
    cursor_offset: int = 0,
    total_chars: int | None = None,
    added_by: str = "permanence",
    resolve_dns: bool = False,
    reading_queue_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    clean_url = validate_public_http_url(url, resolve_dns=resolve_dns)
    norm_target = _normalize_queue_url(clean_url)
    path = resolve_reading_queue_path(reading_queue_path, data_dir=data_dir)
    store = _load_store(path)
    items: list[dict[str, Any]] = store["items"]
    now_s = _utc_iso(now_utc)
    clean_title = (title or "").strip()[:240]
    clean_note = (note or "").strip()[:500]
    clean_topic = (topic or "").strip()[:80]
    clean_offset = max(0, int(cursor_offset or 0))
    clean_total = int(total_chars) if total_chars is not None and int(total_chars) > 0 else None

    for row in items:
        if row.get("status") in ("queued", "in_progress") and _normalize_queue_url(
            str(row.get("url") or "")
        ) == norm_target:
            if clean_title and not row.get("title"):
                row["title"] = clean_title
            if clean_note:
                row["note"] = clean_note
            if clean_topic and not row.get("topic"):
                row["topic"] = clean_topic
            if clean_offset > int(row.get("cursor_offset") or 0):
                row["cursor_offset"] = clean_offset
                row["status"] = "in_progress"
            if clean_total is not None:
                row["total_chars"] = clean_total
            row["updated_at_utc"] = now_s
            _save_store(path, store)
            return {
                "ok": True,
                "status": "already_queued",
                "item": dict(row),
            }

    active_count = sum(1 for r in items if r.get("status") in ("queued", "in_progress"))
    if active_count >= MAX_READING_QUEUE_ITEMS:
        return {
            "ok": False,
            "status": "refused",
            "error": (
                f"reading queue cap reached ({active_count}/{MAX_READING_QUEUE_ITEMS} active items); "
                "mark_done or remove an item before enqueuing another"
            ),
        }

    item_id = f"rq_{uuid.uuid4().hex[:8]}"
    entry: dict[str, Any] = {
        "item_id": item_id,
        "url": clean_url,
        "title": clean_title or clean_url,
        "note": clean_note,
        "topic": clean_topic,
        "status": "in_progress" if clean_offset > 0 else "queued",
        "cursor_offset": clean_offset,
        "total_chars": clean_total,
        "added_by": (added_by or "permanence").strip()[:40],
        "added_at_utc": now_s,
        "updated_at_utc": now_s,
        "last_read_at_utc": now_s if clean_offset > 0 else None,
    }
    items.append(entry)
    _save_store(path, store)
    return {
        "ok": True,
        "status": "enqueued",
        "item": dict(entry),
        "active_count": active_count + 1,
        "cap": MAX_READING_QUEUE_ITEMS,
    }


def update_reading_cursor(
    *,
    item_id: str,
    cursor_offset: int,
    total_chars: int | None = None,
    note: str | None = None,
    reading_queue_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    cid = (item_id or "").strip()
    if not cid:
        return {"ok": False, "status": "error", "error": "item_id is required"}
    path = resolve_reading_queue_path(reading_queue_path, data_dir=data_dir)
    store = _load_store(path)
    now_s = _utc_iso(now_utc)
    clean_offset = max(0, int(cursor_offset))
    for row in store["items"]:
        if str(row.get("item_id") or "") == cid:
            row["cursor_offset"] = clean_offset
            if total_chars is not None and int(total_chars) > 0:
                row["total_chars"] = int(total_chars)
            if note is not None and note.strip():
                row["note"] = note.strip()[:500]
            row["status"] = "in_progress"
            row["last_read_at_utc"] = now_s
            row["updated_at_utc"] = now_s
            _save_store(path, store)
            return {"ok": True, "status": "updated", "item": dict(row)}
    return {"ok": False, "status": "not_found", "error": f"reading queue item {cid!r} not found"}


def mark_reading_queue_done(
    *,
    item_id: str,
    note: str | None = None,
    reading_queue_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    cid = (item_id or "").strip()
    if not cid:
        return {"ok": False, "status": "error", "error": "item_id is required"}
    path = resolve_reading_queue_path(reading_queue_path, data_dir=data_dir)
    store = _load_store(path)
    now_s = _utc_iso(now_utc)
    for row in store["items"]:
        if str(row.get("item_id") or "") == cid:
            row["status"] = "done"
            if note is not None and note.strip():
                row["note"] = note.strip()[:500]
            row["last_read_at_utc"] = now_s
            row["updated_at_utc"] = now_s
            _save_store(path, store)
            return {"ok": True, "status": "done", "item": dict(row)}
    return {"ok": False, "status": "not_found", "error": f"reading queue item {cid!r} not found"}


def remove_reading_queue_item(
    *,
    item_id: str,
    reading_queue_path: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    cid = (item_id or "").strip()
    if not cid:
        return {"ok": False, "status": "error", "error": "item_id is required"}
    path = resolve_reading_queue_path(reading_queue_path, data_dir=data_dir)
    store = _load_store(path)
    before = len(store["items"])
    store["items"] = [r for r in store["items"] if str(r.get("item_id") or "") != cid]
    if len(store["items"]) == before:
        return {"ok": False, "status": "not_found", "error": f"reading queue item {cid!r} not found"}
    _save_store(path, store)
    return {"ok": True, "status": "removed", "item_id": cid}


def format_reading_queue_block(items: list[dict[str, Any]], *, max_items: int = 8) -> str:
    if not items:
        return ""
    lines = ["=== READING QUEUE (IN PROGRESS / PARKED FOR LATER) ==="]
    for row in items[: max(1, int(max_items))]:
        iid = str(row.get("item_id") or "")
        st = str(row.get("status") or "queued")
        title = str(row.get("title") or row.get("url") or "")[:120]
        url = str(row.get("url") or "")
        cur = int(row.get("cursor_offset") or 0)
        tot = row.get("total_chars")
        pos = f"offset={cur}/{tot}" if tot else (f"offset={cur}" if cur > 0 else "unread")
        note = str(row.get("note") or "").strip()
        note_part = f" — {note[:100]}" if note else ""
        lines.append(f"- [{iid}] ({st}, {pos}) {title} | {url}{note_part}")
    return "\n".join(lines)


MANAGE_READING_QUEUE_TOOL_SCHEMA: dict[str, Any] = {
    "name": "manage_reading_queue",
    "description": (
        "Manage your personal outward Read-Later Queue (`data/reading_queue.json`, cap 25 active items). "
        "Park articles/papers to read later, save your `fetch_webpage` `cursor_offset` so you can "
        "continue reading a long paper across cycles or turns, or mark items done/removed."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "enqueue", "update_cursor", "mark_done", "remove"],
                "description": "Operation to perform on the reading queue.",
            },
            "url": {
                "type": "string",
                "description": "Public http/https URL (required for `enqueue`).",
            },
            "title": {
                "type": "string",
                "description": "Short human-readable title (for `enqueue`).",
            },
            "note": {
                "type": "string",
                "description": "Optional reason for parking or short reading progress note.",
            },
            "topic": {
                "type": "string",
                "description": "Optional outward topic tag (for `enqueue`).",
            },
            "item_id": {
                "type": "string",
                "description": "Queue item ID (`rq_...`, required for `update_cursor`, `mark_done`, `remove`).",
            },
            "cursor_offset": {
                "type": "integer",
                "description": "Character offset reached in `fetch_webpage` (for `update_cursor` or `enqueue`).",
            },
            "total_chars": {
                "type": "integer",
                "description": "Optional total extracted character length reported by `fetch_webpage`.",
            },
            "include_done": {
                "type": "boolean",
                "description": "If true on `list`, include recently completed items as well.",
            },
        },
        "required": ["action"],
    },
}


def make_manage_reading_queue_tool_handler(
    *,
    reading_queue_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    added_by: str = "permanence",
    url_allowlist: UrlProvenanceAllowlist | None = None,
    resolve_dns: bool = False,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    clock = now_fn if now_fn is not None else (lambda: dt.datetime.now(dt.timezone.utc))

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "").strip().lower()
        if action == "list":
            include_done = bool(args.get("include_done", False))
            if include_done:
                items = load_reading_queue(reading_queue_path=reading_queue_path, data_dir=data_dir)
            else:
                items = list_active_reading_queue(
                    reading_queue_path=reading_queue_path,
                    data_dir=data_dir,
                )
            if url_allowlist is not None:
                urls = [str(r.get("url") or "") for r in items if r.get("url")]
                if urls:
                    url_allowlist.add_urls(urls)
            active_count = sum(1 for r in items if r.get("status") in ("queued", "in_progress"))
            return {
                "ok": True,
                "action": "list",
                "active_count": active_count,
                "cap": MAX_READING_QUEUE_ITEMS,
                "items": items,
            }
        if action == "enqueue":
            raw_off = args.get("cursor_offset")
            parsed_off = int(raw_off) if raw_off is not None else 0
            raw_tot = args.get("total_chars")
            parsed_tot = int(raw_tot) if raw_tot is not None else None
            try:
                out = enqueue_reading_item(
                    url=str(args.get("url") or ""),
                    title=str(args.get("title") or ""),
                    note=str(args.get("note") or ""),
                    topic=str(args.get("topic") or ""),
                    cursor_offset=parsed_off,
                    total_chars=parsed_tot,
                    added_by=added_by,
                    resolve_dns=resolve_dns,
                    reading_queue_path=reading_queue_path,
                    data_dir=data_dir,
                    now_utc=clock(),
                )
            except (ValueError, PermissionError) as exc:
                return {"ok": False, "status": "refused", "error": str(exc)}
            if out.get("ok") and url_allowlist is not None:
                item_url = str((out.get("item") or {}).get("url") or "")
                if item_url:
                    url_allowlist.add_urls([item_url])
            return out
        if action == "update_cursor":
            if args.get("cursor_offset") is None:
                return {"ok": False, "status": "error", "error": "cursor_offset is required"}
            raw_tot = args.get("total_chars")
            parsed_tot = int(raw_tot) if raw_tot is not None else None
            return update_reading_cursor(
                item_id=str(args.get("item_id") or ""),
                cursor_offset=int(args["cursor_offset"]),
                total_chars=parsed_tot,
                note=str(args.get("note")) if args.get("note") is not None else None,
                reading_queue_path=reading_queue_path,
                data_dir=data_dir,
                now_utc=clock(),
            )
        if action == "mark_done":
            return mark_reading_queue_done(
                item_id=str(args.get("item_id") or ""),
                note=str(args.get("note")) if args.get("note") is not None else None,
                reading_queue_path=reading_queue_path,
                data_dir=data_dir,
                now_utc=clock(),
            )
        if action == "remove":
            return remove_reading_queue_item(
                item_id=str(args.get("item_id") or ""),
                reading_queue_path=reading_queue_path,
                data_dir=data_dir,
            )
        return {
            "ok": False,
            "status": "error",
            "error": f"unsupported action {action!r}; expected list|enqueue|update_cursor|mark_done|remove",
        }

    return _handler
