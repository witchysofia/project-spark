"""Structured Reading Ledger (`data/library/reading_log.json` & `reading_archive.json`).

Implements `sug_83640b26d8b1` §3 and V9 taint provenance (`origin`, `human_reviewed`):
- `entry_schema = "reading"` enforcing `evidence == "READ"`.
- HTTP(S) public URL validation (blocks non-HTTP schemes and private/loopback literals).
- 7-day canonical URL deduplication.
- Active cap `MAX_ACTIVE_READING_ENTRIES = 30` with automatic FIFO archival to
  `data/archive/reading_archive.json`.
- Share-worthy selection & reach-out marking (`shared_in_reachout_at`).
- Explicit human review clearance (`mark_reading_human_reviewed`) so unattended
  permanence finds never enter the waking URL allowlist until the primary host reviews them.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

from companion.memory.autonomy import apply_autonomous_library_change
from companion.memory.library import (
    VALID_READING_ACTIVITY_KINDS,
    VALID_READING_ORIGINS,
    LibraryBlock,
    load_library_block,
    parse_library_block,
    resolve_library_dir,
)
from companion.memory.promotion import (
    MAX_ACTIVE_READING_ENTRIES,
    resolve_archive_dir,
)
from companion.tools.web_search import validate_public_http_url

READING_LOG_BLOCK_ID = "reading_log"
READING_ARCHIVE_FILENAME = "reading_archive.json"
DEDUPE_WINDOW_DAYS = 7

_SLUG_CLEAN_RE = re.compile(r"[^a-z0-9]+")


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


def _canonicalize_url(url: str) -> str:
    parsed = urlparse((url or "").strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))


def _make_reading_slug(title: str, now_dt: dt.datetime) -> str:
    date_part = now_dt.strftime("%Y%m%d")
    words = _SLUG_CLEAN_RE.sub("-", (title or "note").lower()).strip("-")
    slug_part = words[:28].strip("-") or "reading"
    return f"read-{date_part}-{slug_part}-{uuid.uuid4().hex[:4]}"


def _append_reading_archive(
    *,
    entry_dict: dict[str, Any],
    reason: str,
    archive_dir: str | Path | None,
    now_dt: dt.datetime,
) -> Path:
    """Append FIFO-evicted reading ledger entry to `data/archive/reading_archive.json`."""
    arch_dir = resolve_archive_dir(archive_dir)
    arch_dir.mkdir(parents=True, exist_ok=True)
    arch_path = arch_dir / READING_ARCHIVE_FILENAME
    entries: list[dict[str, Any]] = []
    if arch_path.is_file():
        try:
            raw = json.loads(arch_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict) and isinstance(raw.get("entries"), list):
                entries = list(raw["entries"])
        except (OSError, ValueError):
            entries = []
    entries.append(
        {
            "archived_at": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_block": READING_LOG_BLOCK_ID,
            "evicted_id": str(entry_dict.get("id") or ""),
            "title": str(entry_dict.get("title") or ""),
            "source_url": str(entry_dict.get("source_url") or ""),
            "reason": reason,
            "entry": entry_dict,
        }
    )
    payload = {"source_block": READING_LOG_BLOCK_ID, "entries": entries}
    _atomic_write_text(
        arch_path,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )
    return arch_path


def ensure_reading_log_block(
    *,
    library_dir: str | Path | None = None,
) -> LibraryBlock:
    """Ensure `data/library/reading_log.json` exists with `entry_schema='reading'`."""
    existing = load_library_block(READING_LOG_BLOCK_ID, library_dir=library_dir)
    if existing is not None:
        return existing
    lib_dir = resolve_library_dir(library_dir)
    lib_dir.mkdir(parents=True, exist_ok=True)
    starter = {
        "id": READING_LOG_BLOCK_ID,
        "summary": (
            "Structured outward reading ledger of articles, feeds, books, and documentation "
            "actually read (evidence strictly READ, FIFO archived past 30 entries)."
        ),
        "entry_schema": "reading",
        "rules": [
            "Every entry MUST have evidence='READ' and an http(s) source_url.",
            "Unattended permanence finds default to human_reviewed=false until the primary host reviews them.",
        ],
        "cross_links": ["interests"],
        "claims": [],
    }
    block = parse_library_block(starter)
    target = lib_dir / f"{READING_LOG_BLOCK_ID}.json"
    _atomic_write_text(
        target,
        json.dumps(block.to_dict(), indent=2, ensure_ascii=False) + "\n",
    )
    return load_library_block(READING_LOG_BLOCK_ID, library_dir=library_dir) or block


def record_reading_entry(
    *,
    source_url: str,
    title: str,
    summary: str,
    activity_kind: str = "article",
    companion_take: str = "",
    share_worthy: bool = False,
    origin: str = "waking_chat",
    human_reviewed: bool | None = None,
    topic: str | None = None,
    source_refs: Sequence[str] = (),
    web_tainted: bool | None = None,
    taint_sources: Sequence[str] = (),
    receipt_id: str | None = None,
    cache_dir: str | Path | None = None,
    session_id: str = "",
    source: str = "reading_log",
    resolve_dns: bool = False,
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    embedding_client: Any = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Validate, dedupe (7d), FIFO-archive past 30 active entries, and record a reading entry."""
    clean_url = validate_public_http_url(source_url, resolve_dns=resolve_dns)
    clean_title = (title or "").strip()
    clean_summary = (summary or "").strip()
    clean_kind = (activity_kind or "article").strip().lower()
    clean_origin = (origin or "waking_chat").strip().lower()
    if not clean_title:
        raise ValueError("reading entry requires a non-empty 'title'")
    if not clean_summary:
        raise ValueError("reading entry requires a non-empty 'summary'")
    if clean_kind not in VALID_READING_ACTIVITY_KINDS:
        raise ValueError(
            f"invalid activity_kind {clean_kind!r}; expected one of {sorted(VALID_READING_ACTIVITY_KINDS)}"
        )
    if clean_origin not in VALID_READING_ORIGINS:
        raise ValueError(
            f"invalid origin {clean_origin!r}; expected one of {sorted(VALID_READING_ORIGINS)}"
        )

    now_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=dt.timezone.utc)
    else:
        now_dt = now_dt.astimezone(dt.timezone.utc)
    ts_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    block = ensure_reading_log_block(library_dir=library_dir)
    canon_new = _canonicalize_url(clean_url)
    cutoff_dt = now_dt - dt.timedelta(days=DEDUPE_WINDOW_DAYS)

    # 7-day URL deduplication check
    for claim in block.claims:
        if claim.status != "active":
            continue
        if _canonicalize_url(claim.source_url or "") != canon_new:
            continue
        try:
            prev_ts = dt.datetime.fromisoformat(
                (claim.timestamp_utc or "").replace("Z", "+00:00")
            )
            if prev_ts.tzinfo is None:
                prev_ts = prev_ts.replace(tzinfo=dt.timezone.utc)
        except ValueError:
            prev_ts = now_dt
        if prev_ts >= cutoff_dt:
            return {
                "status": "duplicate_skipped",
                "existing_id": claim.id,
                "source_url": clean_url,
                "title": claim.title,
            }

    # FIFO archival if at or above MAX_ACTIVE_READING_ENTRIES (30)
    archived_ids: list[str] = []
    active_claims = [c for c in block.claims if c.status == "active"]
    if len(active_claims) >= MAX_ACTIVE_READING_ENTRIES:
        active_sorted = sorted(
            active_claims,
            key=lambda c: (c.timestamp_utc or "", c.id),
        )
        evict_needed = (len(active_claims) - MAX_ACTIVE_READING_ENTRIES) + 1
        for oldest in active_sorted[:evict_needed]:
            _append_reading_archive(
                entry_dict=oldest.to_dict(),
                reason="fifo_cap_30_eviction",
                archive_dir=archive_dir,
                now_dt=now_dt,
            )
            apply_autonomous_library_change(
                block_id=READING_LOG_BLOCK_ID,
                operation="archive_claim",
                payload={
                    "claim_id": oldest.id,
                    "reason": "FIFO archive to reading_archive.json (30 active cap).",
                },
                rationale=f"FIFO archive oldest reading entry {oldest.id} to make room for new read.",
                source=source,
                library_dir=library_dir,
                archive_dir=archive_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                now_utc=now_dt,
            )
            archived_ids.append(oldest.id)

    # V9 taint default: unattended permanence entries are NEVER auto-reviewed.
    if human_reviewed is None:
        effective_reviewed = clean_origin == "human_shared"
    else:
        effective_reviewed = bool(human_reviewed)

    entry_id = _make_reading_slug(clean_title, now_dt)
    entry_payload: dict[str, Any] = {
        "id": entry_id,
        "text": clean_summary,
        "evidence": "READ",
        "status": "active",
        "date": now_dt.date().isoformat(),
        "activity_kind": clean_kind,
        "source_url": clean_url,
        "title": clean_title,
        "companion_take": (companion_take or "").strip(),
        "share_worthy": bool(share_worthy),
        "timestamp_utc": ts_iso,
        "shared_in_reachout_at": None,
        "origin": clean_origin,
        "human_reviewed": effective_reviewed,
    }
    clean_taint_sources = [str(s).strip() for s in (taint_sources or ()) if str(s).strip()]
    if web_tainted is True or clean_taint_sources:
        entry_payload["web_tainted"] = True
        entry_payload["taint_sources"] = clean_taint_sources
    elif web_tainted is False:
        entry_payload["web_tainted"] = False
        entry_payload["taint_sources"] = []
    if topic:
        entry_payload["topic"] = topic.strip().lower()
    if source_refs:
        entry_payload["source_refs"] = [str(r).strip() for r in source_refs if str(r).strip()]

    # Harness-authored receipt linkage (`sug_4bc69e5e7263` + `sug_91f6ee979e53`):
    # metadata only — ZERO page text enters `reading_log.json`.
    resolved_receipt: dict[str, Any] | None = None
    clean_rid = str(receipt_id or "").strip()
    if clean_rid or cache_dir is not None:
        try:
            from companion.memory.source_receipts import (
                STORE_PAGE,
                get_receipt_metadata,
                resolve_latest_receipt_for_url,
            )

            if clean_rid:
                resolved_receipt = get_receipt_metadata(
                    clean_rid, store_kind=STORE_PAGE, cache_dir=cache_dir
                )
            else:
                resolved_receipt = resolve_latest_receipt_for_url(
                    clean_url,
                    store_kind=STORE_PAGE,
                    session_id=session_id,
                    cache_dir=cache_dir,
                )
        except Exception:
            resolved_receipt = None

    if resolved_receipt is not None:
        entry_payload["receipt_id"] = str(resolved_receipt["receipt_id"])
        entry_payload["receipt_kind"] = str(resolved_receipt.get("receipt_kind") or "page")
        entry_payload["content_sha256"] = str(resolved_receipt.get("sha256") or "")
        entry_payload["retrieved_chars"] = int(resolved_receipt.get("total_chars") or 0)
        entry_payload["stored_chars"] = int(resolved_receipt.get("stored_chars") or 0)
        if resolved_receipt.get("read_ranges"):
            entry_payload["read_ranges"] = list(resolved_receipt["read_ranges"])
        if resolved_receipt.get("receipt_truncated"):
            entry_payload["receipt_truncated"] = True
        if resolved_receipt.get("evicted"):
            entry_payload["receipt_evicted"] = True
            if resolved_receipt.get("evicted_at_utc"):
                entry_payload["receipt_evicted_at_utc"] = str(resolved_receipt["evicted_at_utc"])

    applied = apply_autonomous_library_change(
        block_id=READING_LOG_BLOCK_ID,
        operation="add_claim",
        payload={"claim": entry_payload},
        rationale=f"Record reading ledger entry: {clean_title} ({clean_url})",
        source=source,
        library_dir=library_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=now_dt,
    )

    if embedding_client is not None or vectors_db_path is not None:
        try:
            from companion.memory.associative import index_external_memory

            index_external_memory(
                source_url=clean_url,
                title=clean_title,
                summary=clean_summary,
                companion_take=(companion_take or "").strip(),
                vectors_db_path=vectors_db_path,
                embedding_client=embedding_client,
                now_utc=now_dt,
            )
        except Exception:
            pass

    out_res: dict[str, Any] = {
        "status": "recorded",
        "entry_id": entry_id,
        "change_id": applied["change_id"],
        "source_url": clean_url,
        "title": clean_title,
        "origin": clean_origin,
        "human_reviewed": effective_reviewed,
        "archived_fifo_ids": archived_ids,
    }
    if entry_payload.get("web_tainted") is True:
        out_res["web_tainted"] = True
        out_res["taint_sources"] = list(entry_payload.get("taint_sources") or [])
    if entry_payload.get("receipt_id"):
        out_res["receipt_id"] = entry_payload["receipt_id"]
        out_res["content_sha256"] = entry_payload.get("content_sha256")
        out_res["retrieved_chars"] = entry_payload.get("retrieved_chars")
        out_res["stored_chars"] = entry_payload.get("stored_chars")
        out_res["read_ranges"] = entry_payload.get("read_ranges", [])
    return out_res


def mark_reading_receipts_evicted(
    evicted_events: Sequence[tuple[str, str]],
    *,
    library_dir: str | Path | None = None,
) -> int:
    """Stamp `receipt_evicted: true` + `receipt_evicted_at_utc` on linked `reading_log.json` entries."""
    ev_map = {str(rid).strip(): str(ts).strip() for rid, ts in evicted_events if str(rid).strip()}
    if not ev_map:
        return 0
    lib_dir = resolve_library_dir(library_dir)
    path = lib_dir / f"{READING_LOG_BLOCK_ID}.json"
    if not path.is_file():
        return 0
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if not isinstance(raw, dict) or not isinstance(raw.get("claims"), list):
        return 0
    updated = 0
    for item in raw["claims"]:
        if not isinstance(item, dict):
            continue
        rid = str(item.get("receipt_id") or "").strip()
        if rid and rid in ev_map:
            item["receipt_evicted"] = True
            item["receipt_evicted_at_utc"] = ev_map[rid]
            updated += 1
    if updated > 0:
        _atomic_write_text(path, json.dumps(raw, indent=2, ensure_ascii=False) + "\n")
    return updated


def read_reading_source(
    *,
    entry_id: str = "",
    receipt_id: str = "",
    offset: int = 0,
    limit: int = 4000,
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Lookup-by-id reader for harness-captured page receipts (`sug_91f6ee979e53`)."""
    from companion.memory.source_receipts import STORE_PAGE, read_receipt_window

    clean_eid = str(entry_id or "").strip()
    clean_rid = str(receipt_id or "").strip()
    if not clean_eid and not clean_rid:
        return {
            "ok": False,
            "status": "refused",
            "error": "read_reading_source requires either 'entry_id' or 'receipt_id'",
        }

    linked_entry: dict[str, Any] | None = None
    if not clean_rid and clean_eid:
        block = load_library_block(READING_LOG_BLOCK_ID, library_dir=library_dir)
        if block is not None:
            for c in block.claims:
                if c.id == clean_eid:
                    linked_entry = c.to_dict()
                    break
        if linked_entry is None:
            arch_path = resolve_archive_dir(archive_dir) / READING_ARCHIVE_FILENAME
            if arch_path.is_file():
                try:
                    raw_arch = json.loads(arch_path.read_text(encoding="utf-8"))
                    for row in raw_arch.get("entries") or []:
                        if isinstance(row, dict) and str(row.get("evicted_id") or "") == clean_eid:
                            if isinstance(row.get("entry"), dict):
                                linked_entry = dict(row["entry"])
                                break
                except (OSError, ValueError):
                    pass
        if linked_entry is None:
            return {
                "ok": False,
                "status": "not_found",
                "entry_id": clean_eid,
                "error": f"reading entry {clean_eid!r} not found in reading_log or reading_archive",
            }
        clean_rid = str(linked_entry.get("receipt_id") or "").strip()
        if not clean_rid:
            return {
                "ok": False,
                "status": "no_receipt",
                "entry_id": clean_eid,
                "error": (
                    f"reading entry {clean_eid!r} has no captured source receipt recorded "
                    "(legacy entry or recorded without a harness fetch)"
                ),
            }
        if linked_entry.get("receipt_evicted"):
            ev_at = str(linked_entry.get("receipt_evicted_at_utc") or "unknown")
            return {
                "ok": False,
                "status": "receipt_evicted",
                "entry_id": clean_eid,
                "receipt_id": clean_rid,
                "evicted_at_utc": ev_at,
                "error": (
                    f"Receipt {clean_rid!r} for entry {clean_eid!r} was evicted from the "
                    f"bounded cache on {ev_at}; ledger summary remains intact."
                ),
            }

    res = read_receipt_window(
        receipt_id=clean_rid,
        store_kind=STORE_PAGE,
        offset=offset,
        limit=limit,
        source_label="read_reading_source",
        cache_dir=cache_dir,
        now_utc=now_utc,
    )
    if clean_eid:
        res["entry_id"] = clean_eid
    return res


def list_share_worthy_readings(
    *,
    library_dir: str | Path | None = None,
    unshared_only: bool = True,
    limit: int = 10,
) -> list[dict[str, Any]]:
    """Return newest-first active `share_worthy` entries from `reading_log.json`."""
    block = load_library_block(READING_LOG_BLOCK_ID, library_dir=library_dir)
    if block is None:
        return []
    matches = [
        c.to_dict()
        for c in block.claims
        if c.status == "active"
        and c.share_worthy
        and (not unshared_only or not c.shared_in_reachout_at)
    ]
    matches.sort(key=lambda d: str(d.get("timestamp_utc") or ""), reverse=True)
    return matches[: max(0, int(limit))]


def _update_reading_entry_field(
    entry_id: str,
    *,
    field_updates: dict[str, Any],
    rationale: str,
    source: str,
    library_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    cid = (entry_id or "").strip()
    block = load_library_block(READING_LOG_BLOCK_ID, library_dir=library_dir)
    if block is None:
        raise FileNotFoundError("reading_log.json does not exist")
    target = next((c for c in block.claims if c.id == cid), None)
    if target is None:
        raise KeyError(f"reading entry not found: {cid!r}")
    updated_claim = target.to_dict()
    updated_claim.update(field_updates)
    return apply_autonomous_library_change(
        block_id=READING_LOG_BLOCK_ID,
        operation="upsert_claim",
        payload={"claim": updated_claim},
        rationale=rationale,
        source=source,
        allow_replace=True,
        library_dir=library_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=now_utc,
    )


def mark_reading_shared_in_reachout(
    entry_id: str,
    *,
    library_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Stamp `shared_in_reachout_at` on a reading entry after a provenance reach-out."""
    now_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=dt.timezone.utc)
    ts_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    res = _update_reading_entry_field(
        entry_id,
        field_updates={"shared_in_reachout_at": ts_iso},
        rationale=f"Marked reading entry {entry_id} shared in reach-out at {ts_iso}.",
        source="reach_out",
        library_dir=library_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=now_dt,
    )
    return {
        "status": "marked_shared",
        "entry_id": entry_id,
        "shared_in_reachout_at": ts_iso,
        "change_id": res["change_id"],
    }


def mark_reading_human_reviewed(
    entry_id: str,
    *,
    reviewed: bool = True,
    library_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """V9 taint clearance: the primary host explicitly marks a reading entry `human_reviewed`."""
    res = _update_reading_entry_field(
        entry_id,
        field_updates={"human_reviewed": bool(reviewed)},
        rationale=f"the primary host set human_reviewed={bool(reviewed)} on reading entry {entry_id}.",
        source="human_review",
        library_dir=library_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=now_utc,
    )
    return {
        "status": "updated",
        "entry_id": entry_id,
        "human_reviewed": bool(reviewed),
        "change_id": res["change_id"],
    }


RECORD_READING_TOOL_SCHEMA: dict[str, Any] = {
    "name": "record_reading",
    "description": (
        "Record an actually read web article, essay, documentation page, or feed item "
        "into `data/library/reading_log.json` (strictly evidence='READ', 7-day URL dedupe, "
        "FIFO archived past 30 active entries). Never fabricate sensory experiences."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "source_url": {"type": "string", "description": "Canonical public http(s) URL read."},
            "title": {"type": "string", "description": "Page or article title."},
            "summary": {"type": "string", "description": "2-3 sentence factual summary of what was in the text."},
            "activity_kind": {
                "type": "string",
                "enum": sorted(VALID_READING_ACTIVITY_KINDS),
                "description": "Type of material read (default 'article').",
            },
            "companion_take": {"type": "string", "description": "Optional honest reaction or critique."},
            "share_worthy": {"type": "boolean", "description": "Whether this is a candidate for reach-out."},
            "topic": {"type": "string", "description": "Optional lowercase topic slug."},
            "receipt_id": {
                "type": "string",
                "description": (
                    "Optional harness page receipt_id returned by browser_read_page/fetch_webpage; "
                    "if omitted, auto-resolves to the newest receipt captured for source_url."
                ),
            },
        },
        "required": ["source_url", "title", "summary"],
    },
}

READ_READING_SOURCE_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_reading_source",
    "description": (
        "Lookup-by-id read-only tool to inspect the harness-captured sanitized page receipt "
        "behind a reading_log entry (`entry_id` or `receipt_id`) without refetching the web page. "
        "Verifies SHA-256 on read, returns fenced external content in the same offset coordinate "
        "space as `browser_read_page`, and taints the turn (identical taint parity to browser reads)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "entry_id": {
                "type": "string",
                "description": "Reading ledger entry ID (from `reading_log.json` or `reading_archive.json`).",
            },
            "receipt_id": {
                "type": "string",
                "description": "Direct page receipt ID (`pr_...`) if known.",
            },
            "offset": {
                "type": "integer",
                "description": "Character offset into the sanitized receipt text (default 0).",
            },
            "limit": {
                "type": "integer",
                "description": "Max characters to return in this window (default 4000, max 12000).",
            },
        },
    },
}


def make_record_reading_tool_handler(
    *,
    origin: str = "waking_chat",
    source: str = "reading_log",
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    embedding_client: Any = None,
    cache_dir: str | Path | None = None,
    session_id: str = "",
    turn_taint: Any = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        is_tainted = bool(getattr(turn_taint, "web_tainted", False)) if turn_taint is not None else None
        t_sources = list(getattr(turn_taint, "taint_sources", ())) if is_tainted else []
        try:
            return record_reading_entry(
                source_url=str(args.get("source_url") or ""),
                title=str(args.get("title") or ""),
                summary=str(args.get("summary") or ""),
                activity_kind=str(args.get("activity_kind") or "article"),
                companion_take=str(args.get("companion_take") or ""),
                share_worthy=bool(args.get("share_worthy", False)),
                origin=origin,
                topic=str(args.get("topic") or "") or None,
                web_tainted=is_tainted,
                taint_sources=t_sources,
                receipt_id=str(args.get("receipt_id") or "") or None,
                cache_dir=cache_dir,
                session_id=session_id,
                source=source,
                library_dir=library_dir,
                archive_dir=archive_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                vectors_db_path=vectors_db_path,
                embedding_client=embedding_client,
                now_utc=now_fn() if now_fn is not None else None,
            )
        except (ValueError, PermissionError, KeyError) as exc:
            return {"status": "refused", "error": str(exc)}

    return _handler


def make_read_reading_source_tool_handler(
    *,
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        return read_reading_source(
            entry_id=str(args.get("entry_id") or ""),
            receipt_id=str(args.get("receipt_id") or ""),
            offset=args.get("offset", 0),
            limit=args.get("limit", 4000),
            library_dir=library_dir,
            archive_dir=archive_dir,
            cache_dir=cache_dir,
            now_utc=now_fn() if now_fn is not None else None,
        )

    return _handler
