"""Structured Video Watching Ledger (`data/library/watching_log.json` & `watching_archive.json`).

Mirrors `reading_log.py` cleanly for Gemini YouTube video analysis entries:
- `entry_schema = "watching"` enforcing `evidence == "READ"` and canonical YouTube URL + `video_id`.
- Metadata-only ledger entries: ZERO raw video analysis prose is copied into `watching_log.json`;
  full derived Gemini analysis reports live strictly in the bounded LRU receipt store
  `data/cache/watch_receipts/` (`receipt_kind = "gemini_video_analysis"`).
- Active cap `MAX_ACTIVE_WATCHING_ENTRIES = 30` with automatic FIFO archival to
  `data/archive/watching_archive.json`.
- Lookup-by-id `read_watching_source` retrieves the cached Gemini video analysis receipt at
  zero API cost, verifies SHA-256 on every read, distinguishes `receipt_truncated` vs
  `receipt_evicted`, surfaces `question_asked` + `processing_mode` coverage limits, enforces
  full turn-taint parity, and NEVER enters vector/similarity recall.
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

from companion.memory.autonomy import apply_autonomous_library_change
from companion.memory.library import (
    VALID_READING_ORIGINS,
    LibraryBlock,
    load_library_block,
    parse_library_block,
    resolve_library_dir,
)
from companion.memory.promotion import (
    MAX_ACTIVE_WATCHING_ENTRIES,
    resolve_archive_dir,
)
from companion.tools.youtube import parse_youtube_url

WATCHING_LOG_BLOCK_ID = "watching_log"
WATCHING_ARCHIVE_FILENAME = "watching_archive.json"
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


def _make_watching_slug(title: str, video_id: str, now_dt: dt.datetime) -> str:
    date_part = now_dt.strftime("%Y%m%d")
    words = _SLUG_CLEAN_RE.sub("-", (title or video_id or "video").lower()).strip("-")
    slug_part = words[:24].strip("-") or "video"
    return f"watch-{date_part}-{slug_part}-{uuid.uuid4().hex[:4]}"


def _append_watching_archive(
    *,
    entry_dict: dict[str, Any],
    reason: str,
    archive_dir: str | Path | None,
    now_dt: dt.datetime,
) -> Path:
    """Append FIFO-evicted watching ledger entry to `data/archive/watching_archive.json`."""
    arch_dir = resolve_archive_dir(archive_dir)
    arch_dir.mkdir(parents=True, exist_ok=True)
    arch_path = arch_dir / WATCHING_ARCHIVE_FILENAME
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
            "source_block": WATCHING_LOG_BLOCK_ID,
            "evicted_id": str(entry_dict.get("id") or ""),
            "video_id": str(entry_dict.get("video_id") or ""),
            "title": str(entry_dict.get("title") or ""),
            "source_url": str(entry_dict.get("source_url") or ""),
            "reason": reason,
            "entry": entry_dict,
        }
    )
    payload = {"source_block": WATCHING_LOG_BLOCK_ID, "entries": entries}
    _atomic_write_text(
        arch_path,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )
    return arch_path


def ensure_watching_log_block(
    *,
    library_dir: str | Path | None = None,
) -> LibraryBlock:
    """Ensure `data/library/watching_log.json` exists with `entry_schema='watching'`."""
    existing = load_library_block(WATCHING_LOG_BLOCK_ID, library_dir=library_dir)
    if existing is not None:
        return existing
    lib_dir = resolve_library_dir(library_dir)
    lib_dir.mkdir(parents=True, exist_ok=True)
    starter = {
        "id": WATCHING_LOG_BLOCK_ID,
        "summary": (
            "Metadata-only ledger of YouTube videos analyzed via watch_youtube "
            "(evidence strictly READ, anchored to Gemini analysis receipts in data/cache/watch_receipts/, "
            "FIFO archived past 30 active entries)."
        ),
        "entry_schema": "watching",
        "rules": [
            "Every entry MUST have evidence='READ', a canonical public YouTube source_url, and video_id.",
            "Ledger entries hold metadata and concise summaries ONLY; derived Gemini analysis prose stays in data/cache/watch_receipts/.",
            "Receipts are derived Gemini analyses of untrusted video content (not raw video frames) and are read strictly by ID via read_watching_source.",
        ],
        "cross_links": ["interests", "reading_log"],
        "claims": [],
    }
    block = parse_library_block(starter)
    target = lib_dir / f"{WATCHING_LOG_BLOCK_ID}.json"
    _atomic_write_text(
        target,
        json.dumps(block.to_dict(), indent=2, ensure_ascii=False) + "\n",
    )
    return load_library_block(WATCHING_LOG_BLOCK_ID, library_dir=library_dir) or block


def _clip_key(clip_window: dict[str, Any] | None) -> tuple[str, str]:
    if not isinstance(clip_window, dict):
        return ("", "")
    return (
        str(clip_window.get("start_offset") or "").strip(),
        str(clip_window.get("end_offset") or "").strip(),
    )


def record_watching_entry(
    *,
    source_url: str,
    title: str,
    summary: str,
    companion_take: str = "",
    share_worthy: bool = False,
    origin: str = "waking_chat",
    human_reviewed: bool | None = None,
    topic: str | None = None,
    source_refs: Sequence[str] = (),
    web_tainted: bool | None = None,
    taint_sources: Sequence[str] = (),
    receipt_id: str | None = None,
    question_asked: str | None = None,
    processing_mode: str | None = None,
    clip_window: dict[str, Any] | None = None,
    cache_dir: str | Path | None = None,
    session_id: str = "",
    source: str = "watching_log",
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Validate, anchor to a harness watch receipt, dedupe (7d), FIFO-archive past 30, and record a watching entry."""
    canonical_url, video_id = parse_youtube_url(source_url)
    clean_title = (title or "").strip()
    clean_summary = (summary or "").strip()
    clean_origin = (origin or "waking_chat").strip().lower()
    if not clean_title:
        raise ValueError("watching entry requires a non-empty 'title'")
    if not clean_summary:
        raise ValueError("watching entry requires a non-empty 'summary'")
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

    # Resolve harness watch receipt metadata first (so processing_mode / clip_window / question_asked
    # are authority-populated from the actual Gemini call whenever available).
    # sug_29dcf4fbd573: NEVER auto-resolve a cached secondhand receipt when the caller explicitly
    # declared `processing_mode="direct"` (or `"direct_rewatch"`) with no explicit `receipt_id` —
    # otherwise a direct watch of a previously secondhand-summarized video silently inherits the
    # older secondhand receipt and collides on dedupe!
    resolved_receipt: dict[str, Any] | None = None
    clean_rid = str(receipt_id or "").strip()
    requested_mode = str(processing_mode or "").strip().lower()
    skip_receipt_autoresolve = (not clean_rid) and requested_mode in ("direct", "direct_rewatch")
    if (clean_rid or cache_dir is not None) and not skip_receipt_autoresolve:
        try:
            from companion.memory.source_receipts import (
                STORE_WATCH,
                get_receipt_metadata,
                resolve_latest_receipt_for_url,
            )

            if clean_rid:
                resolved_receipt = get_receipt_metadata(
                    clean_rid, store_kind=STORE_WATCH, cache_dir=cache_dir
                )
            else:
                resolved_receipt = resolve_latest_receipt_for_url(
                    canonical_url,
                    store_kind=STORE_WATCH,
                    session_id=session_id,
                    cache_dir=cache_dir,
                )
        except Exception:
            resolved_receipt = None

    eff_rid = str(resolved_receipt["receipt_id"]) if resolved_receipt is not None else (clean_rid or None)
    eff_mode = (
        str(resolved_receipt.get("processing_mode") or "").strip().lower()
        if resolved_receipt is not None and resolved_receipt.get("processing_mode")
        else (str(processing_mode or "").strip().lower() or None)
    )
    eff_clip = (
        dict(resolved_receipt["clip_window"])
        if resolved_receipt is not None and isinstance(resolved_receipt.get("clip_window"), dict) and resolved_receipt["clip_window"]
        else (dict(clip_window) if isinstance(clip_window, dict) and clip_window else None)
    )
    eff_question = (
        str(resolved_receipt.get("question_asked") or "").strip()
        if resolved_receipt is not None and resolved_receipt.get("question_asked")
        else (str(question_asked or "").strip() or None)
    )

    block = ensure_watching_log_block(library_dir=library_dir)
    cutoff_dt = now_dt - dt.timedelta(days=DEDUPE_WINDOW_DAYS)

    # 7-day dedupe (sug_29dcf4fbd573):
    # - Anchored entries dedupe on exact same (video_id, receipt_id).
    # - Unanchored entries dedupe ONLY when BOTH sides have no receipt_id, matching non-empty
    #   `processing_mode`, AND at least one non-empty comparison field (`clip_window` or
    #   `question_asked`) matches — never treating two empty fields as a match.
    for claim in block.claims:
        if claim.status != "active":
            continue
        if (claim.video_id or "") != video_id:
            continue
        same_analysis = False
        if eff_rid and claim.receipt_id and claim.receipt_id == eff_rid:
            same_analysis = True
        elif not eff_rid and not claim.receipt_id:
            prev_mode = (claim.processing_mode or "").strip().lower()
            curr_mode = (eff_mode or "").strip().lower()
            prev_clip = _clip_key(claim.clip_window)
            curr_clip = _clip_key(eff_clip)
            prev_q = (claim.question_asked or "").strip().lower()
            curr_q = (eff_question or "").strip().lower()
            has_non_empty_match_key = (curr_clip != ("", "")) or bool(curr_q)
            if (
                curr_mode
                and prev_mode == curr_mode
                and has_non_empty_match_key
                and prev_clip == curr_clip
                and prev_q == curr_q
            ):
                same_analysis = True
        if not same_analysis:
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
                "source_url": canonical_url,
                "video_id": video_id,
                "title": claim.title,
                "receipt_id": claim.receipt_id,
            }

    # FIFO archival if at or above MAX_ACTIVE_WATCHING_ENTRIES (30)
    archived_ids: list[str] = []
    active_claims = [c for c in block.claims if c.status == "active"]
    if len(active_claims) >= MAX_ACTIVE_WATCHING_ENTRIES:
        active_sorted = sorted(
            active_claims,
            key=lambda c: (c.timestamp_utc or "", c.id),
        )
        evict_needed = (len(active_claims) - MAX_ACTIVE_WATCHING_ENTRIES) + 1
        for oldest in active_sorted[:evict_needed]:
            _append_watching_archive(
                entry_dict=oldest.to_dict(),
                reason="fifo_cap_30_eviction",
                archive_dir=archive_dir,
                now_dt=now_dt,
            )
            apply_autonomous_library_change(
                block_id=WATCHING_LOG_BLOCK_ID,
                operation="archive_claim",
                payload={
                    "claim_id": oldest.id,
                    "reason": "FIFO archive to watching_archive.json (30 active cap).",
                },
                rationale=f"FIFO archive oldest watching entry {oldest.id} to make room for new watch.",
                source=source,
                library_dir=library_dir,
                archive_dir=archive_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                now_utc=now_dt,
            )
            archived_ids.append(oldest.id)

    if human_reviewed is None:
        effective_reviewed = clean_origin == "human_shared"
    else:
        effective_reviewed = bool(human_reviewed)

    entry_id = _make_watching_slug(clean_title, video_id, now_dt)
    entry_payload: dict[str, Any] = {
        "id": entry_id,
        "text": clean_summary,
        "evidence": "READ",
        "status": "active",
        "date": now_dt.date().isoformat(),
        "source_url": canonical_url,
        "video_id": video_id,
        "title": clean_title,
        "companion_take": (companion_take or "").strip(),
        "share_worthy": bool(share_worthy),
        "timestamp_utc": ts_iso,
        "shared_in_reachout_at": None,
        "origin": clean_origin,
        "human_reviewed": effective_reviewed,
    }
    if eff_mode:
        entry_payload["processing_mode"] = eff_mode
    if eff_clip:
        entry_payload["clip_window"] = eff_clip
    if eff_question:
        entry_payload["question_asked"] = eff_question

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

    # Harness-authored watch receipt metadata ONLY — ZERO analysis prose enters `watching_log.json`.
    if resolved_receipt is not None:
        entry_payload["receipt_id"] = str(resolved_receipt["receipt_id"])
        entry_payload["receipt_kind"] = str(
            resolved_receipt.get("receipt_kind") or "gemini_video_analysis"
        )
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
    elif eff_mode in ("direct", "direct_rewatch"):
        entry_payload["receipt_kind"] = "direct_video_watch"

    applied = apply_autonomous_library_change(
        block_id=WATCHING_LOG_BLOCK_ID,
        operation="add_claim",
        payload={"claim": entry_payload},
        rationale=f"Record watching ledger entry: {clean_title} ({canonical_url})",
        source=source,
        library_dir=library_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=now_dt,
    )

    out_res: dict[str, Any] = {
        "status": "recorded",
        "entry_id": entry_id,
        "change_id": applied["change_id"],
        "source_url": canonical_url,
        "video_id": video_id,
        "title": clean_title,
        "origin": clean_origin,
        "human_reviewed": effective_reviewed,
        "archived_fifo_ids": archived_ids,
    }
    if eff_mode:
        out_res["processing_mode"] = eff_mode
    if eff_clip:
        out_res["clip_window"] = eff_clip
    if eff_question:
        out_res["question_asked"] = eff_question
    if entry_payload.get("web_tainted") is True:
        out_res["web_tainted"] = True
        out_res["taint_sources"] = list(entry_payload.get("taint_sources") or [])
    if entry_payload.get("receipt_id"):
        out_res["receipt_id"] = entry_payload["receipt_id"]
        out_res["receipt_kind"] = entry_payload.get("receipt_kind")
        out_res["content_sha256"] = entry_payload.get("content_sha256")
        out_res["retrieved_chars"] = entry_payload.get("retrieved_chars")
        out_res["stored_chars"] = entry_payload.get("stored_chars")
        out_res["read_ranges"] = entry_payload.get("read_ranges", [])
    return out_res


def mark_watching_receipts_evicted(
    evicted_events: Sequence[tuple[str, str]],
    *,
    library_dir: str | Path | None = None,
) -> int:
    """Stamp `receipt_evicted: true` + `receipt_evicted_at_utc` on linked `watching_log.json` entries."""
    ev_map = {str(rid).strip(): str(ts).strip() for rid, ts in evicted_events if str(rid).strip()}
    if not ev_map:
        return 0
    lib_dir = resolve_library_dir(library_dir)
    path = lib_dir / f"{WATCHING_LOG_BLOCK_ID}.json"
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


def read_watching_source(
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
    """Lookup-by-id reader for a previously recorded Gemini video analysis receipt (zero API cost)."""
    from companion.memory.source_receipts import STORE_WATCH, read_receipt_window

    clean_eid = str(entry_id or "").strip()
    clean_rid = str(receipt_id or "").strip()
    if not clean_eid and not clean_rid:
        return {
            "ok": False,
            "status": "refused",
            "error": "read_watching_source requires either 'entry_id' or 'receipt_id'",
        }

    linked_entry: dict[str, Any] | None = None
    if not clean_rid and clean_eid:
        block = load_library_block(WATCHING_LOG_BLOCK_ID, library_dir=library_dir)
        if block is not None:
            for c in block.claims:
                if c.id == clean_eid:
                    linked_entry = c.to_dict()
                    break
        if linked_entry is None:
            arch_path = resolve_archive_dir(archive_dir) / WATCHING_ARCHIVE_FILENAME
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
                "error": f"watching entry {clean_eid!r} not found in watching_log or watching_archive",
            }
        clean_rid = str(linked_entry.get("receipt_id") or "").strip()
        if not clean_rid:
            if (
                str(linked_entry.get("receipt_kind") or "") == "direct_video_watch"
                or str(linked_entry.get("processing_mode") or "") in ("direct", "direct_rewatch")
            ):
                return {
                    "ok": False,
                    "status": "no_receipt",
                    "entry_id": clean_eid,
                    "error": (
                        f"watching entry {clean_eid!r} was watched directly by a video-capable chip "
                        "(no secondhand text summary receipt exists)"
                    ),
                }
            return {
                "ok": False,
                "status": "no_receipt",
                "entry_id": clean_eid,
                "error": (
                    f"watching entry {clean_eid!r} has no captured Gemini video analysis receipt recorded"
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
                    f"Watch analysis receipt {clean_rid!r} for entry {clean_eid!r} was evicted from the "
                    f"bounded cache on {ev_at}; ledger summary remains intact."
                ),
            }

    res = read_receipt_window(
        receipt_id=clean_rid,
        store_kind=STORE_WATCH,
        offset=offset,
        limit=limit,
        source_label="read_watching_source",
        cache_dir=cache_dir,
        now_utc=now_utc,
    )
    if clean_eid:
        res["entry_id"] = clean_eid
    if linked_entry is not None and res.get("ok") is True:
        if not res.get("video_id") and linked_entry.get("video_id"):
            res["video_id"] = str(linked_entry["video_id"])
        if not res.get("question_asked") and linked_entry.get("question_asked"):
            res["question_asked"] = str(linked_entry["question_asked"])
        if not res.get("clip_window") and linked_entry.get("clip_window"):
            res["clip_window"] = dict(linked_entry["clip_window"])
        if not res.get("title") and linked_entry.get("title"):
            res["title"] = str(linked_entry["title"])
    return res


RECORD_WATCHING_TOOL_SCHEMA: dict[str, Any] = {
    "name": "record_watching",
    "description": (
        "Record a YouTube video watched directly via `watch_youtube` or summarized via "
        "`secondhand_youtube_summary` into `data/library/watching_log.json` "
        "(strictly evidence='READ', metadata-only — secondhand Gemini summary prose remains in "
        "`data/cache/watch_receipts/`, FIFO archived past 30 active entries). Automatically anchors "
        "the harness watch receipt (`receipt_id`, `question_asked`, `processing_mode`, `clip_window`) "
        "when a secondhand summary receipt exists, or stamps `processing_mode='direct'` for direct watches."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "source_url": {
                "type": "string",
                "description": "Public YouTube URL watched via watch_youtube or secondhand_youtube_summary.",
            },
            "title": {"type": "string", "description": "Video title or short descriptive label."},
            "summary": {
                "type": "string",
                "description": "2-3 sentence factual summary of what was seen/heard or reported.",
            },
            "companion_take": {
                "type": "string",
                "description": "Optional honest reaction, critique, or connection to ongoing threads.",
            },
            "share_worthy": {
                "type": "boolean",
                "description": "Whether this video is worth bringing up later.",
            },
            "topic": {"type": "string", "description": "Optional lowercase topic slug."},
            "processing_mode": {
                "type": "string",
                "enum": ["direct", "static", "agentic"],
                "description": (
                    "Optional; pass 'direct' if watched directly via `watch_youtube` on a video-capable chip. "
                    "When anchored to a secondhand summary receipt, auto-populated from the receipt."
                ),
            },
            "receipt_id": {
                "type": "string",
                "description": (
                    "Optional harness watch receipt_id (`wr_...`) returned by secondhand_youtube_summary; "
                    "if omitted, auto-resolves to the newest watch receipt captured for this video."
                ),
            },
        },
        "required": ["source_url", "title", "summary"],
    },
}

READ_WATCHING_SOURCE_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_watching_source",
    "description": (
        "Lookup-by-id read-only tool to read a previously recorded Gemini video analysis receipt "
        "behind a `watching_log` entry (`entry_id` or `receipt_id`) at zero API cost. "
        "Returns derived Gemini analysis of untrusted video content (NOT raw video frames), "
        "prominently surfaces the original `question_asked`, `processing_mode` (noting coverage "
        "limits for agentic zoom or clip windows), and `clip_window`, verifies SHA-256 on read, "
        "and taints the turn (identical taint parity to `watch_youtube`)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "entry_id": {
                "type": "string",
                "description": "Watching ledger entry ID (from `watching_log.json` or `watching_archive.json`).",
            },
            "receipt_id": {
                "type": "string",
                "description": "Direct watch analysis receipt ID (`wr_...`) if known.",
            },
            "offset": {
                "type": "integer",
                "description": "Character offset into the stored Gemini analysis receipt (default 0).",
            },
            "limit": {
                "type": "integer",
                "description": "Max characters to return in this window (default 4000, max 12000).",
            },
        },
    },
}


def make_record_watching_tool_handler(
    *,
    origin: str = "waking_chat",
    source: str = "watching_log",
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    session_id: str = "",
    turn_taint: Any = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        is_tainted = bool(getattr(turn_taint, "web_tainted", False)) if turn_taint is not None else None
        t_sources = list(getattr(turn_taint, "taint_sources", ())) if is_tainted else []
        try:
            return record_watching_entry(
                source_url=str(args.get("source_url") or ""),
                title=str(args.get("title") or ""),
                summary=str(args.get("summary") or ""),
                companion_take=str(args.get("companion_take") or ""),
                share_worthy=bool(args.get("share_worthy", False)),
                origin=origin,
                topic=str(args.get("topic") or "") or None,
                web_tainted=is_tainted,
                taint_sources=t_sources,
                processing_mode=str(args.get("processing_mode") or "") or None,
                receipt_id=str(args.get("receipt_id") or "") or None,
                cache_dir=cache_dir,
                session_id=session_id,
                source=source,
                library_dir=library_dir,
                archive_dir=archive_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                now_utc=now_fn() if now_fn is not None else None,
            )
        except (ValueError, PermissionError, KeyError) as exc:
            return {"status": "refused", "error": str(exc)}

    return _handler


def make_read_watching_source_tool_handler(
    *,
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    cache_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        return read_watching_source(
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
