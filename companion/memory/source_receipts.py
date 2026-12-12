"""Bounded, harness-authored source receipt stores (`data/cache/page_receipts/` & `data/cache/watch_receipts/`).

Implements `sug_4bc69e5e7263` + `sug_91f6ee979e53` (page receipts) and the parallel
video-analysis receipt store for `watch_youtube` (`watching_log`):
- Authority-stamped by the harness from retrieved bytes / Gemini analysis text (never self-stamped
  by the companion's summary writer).
- Independent size-capped LRU stores (`512 KB` per receipt, `25 MB` total per entity per store)
  so video analyses never evict web page receipts.
- Persists BOTH `stored_chars` and `total_chars` (plus `receipt_truncated: bool`), and
  distinguishes truncation cleanly from eviction (`status="receipt_truncated"` vs
  `status="receipt_evicted"`).
- Recomputes SHA-256 on every read and refuses to serve on hash mismatch (`status="integrity_error"`).
- Lookup-by-id ONLY: never indexed into `memory_vectors.sqlite` and never similarity-recalled.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any
from urllib.parse import urlparse, urlunparse

from companion.config import get_data_dir
from companion.security.untrusted import fence_external_data

STORE_PAGE = "page"
STORE_WATCH = "watch"
_STORE_DIR_NAMES: dict[str, str] = {
    STORE_PAGE: "page_receipts",
    STORE_WATCH: "watch_receipts",
}
_STORE_ID_PREFIXES: dict[str, str] = {
    STORE_PAGE: "pr",
    STORE_WATCH: "wr",
}

DEFAULT_MAX_RECEIPT_BYTES: int = 512 * 1024  # 512 KB per receipt
DEFAULT_MAX_STORE_BYTES: int = 25 * 1024 * 1024  # 25 MB per store per entity
DEFAULT_READ_LIMIT: int = 4000
MAX_READ_LIMIT: int = 12000

_RECEIPT_STORE_LOCK = threading.Lock()


def canonicalize_receipt_url(url: str) -> str:
    parsed = urlparse((url or "").strip())
    scheme = parsed.scheme.lower()
    netloc = parsed.netloc.lower()
    path = parsed.path.rstrip("/") or "/"
    return urlunparse((scheme, netloc, path, "", parsed.query, ""))


def resolve_cache_dir(cache_dir: str | Path | None = None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir)
    return get_data_dir() / "cache"


def resolve_receipt_store_dir(
    store_kind: str = STORE_PAGE,
    *,
    cache_dir: str | Path | None = None,
) -> Path:
    clean_kind = str(store_kind or STORE_PAGE).strip().lower()
    if clean_kind not in _STORE_DIR_NAMES:
        raise ValueError(f"invalid receipt store_kind: {store_kind!r}")
    return resolve_cache_dir(cache_dir) / _STORE_DIR_NAMES[clean_kind]


def _normalize_utc(now_utc: dt.datetime | None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    raw = (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    _atomic_write_bytes(path, raw)


def _load_index(store_dir: Path) -> dict[str, Any]:
    idx_path = store_dir / "index.json"
    if not idx_path.is_file():
        return {"schema_version": 1, "by_url": {}, "by_id": {}}
    try:
        raw = json.loads(idx_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"schema_version": 1, "by_url": {}, "by_id": {}}
    if not isinstance(raw, dict):
        return {"schema_version": 1, "by_url": {}, "by_id": {}}
    by_url = raw.get("by_url") if isinstance(raw.get("by_url"), dict) else {}
    by_id = raw.get("by_id") if isinstance(raw.get("by_id"), dict) else {}
    return {
        "schema_version": 1,
        "by_url": {str(k): [str(x) for x in v if str(x)] for k, v in by_url.items() if isinstance(v, list)},
        "by_id": {str(k): dict(v) for k, v in by_id.items() if isinstance(v, dict)},
    }


def merge_read_ranges(ranges: Sequence[Sequence[int]]) -> list[list[int]]:
    """Sort and merge overlapping or adjacent `[start, end]` read windows."""
    cleaned: list[tuple[int, int]] = []
    for item in ranges:
        if not isinstance(item, (list, tuple)) or len(item) != 2:
            continue
        try:
            lo = max(0, int(item[0]))
            hi = max(0, int(item[1]))
        except (TypeError, ValueError):
            continue
        if hi > lo:
            cleaned.append((lo, hi))
    if not cleaned:
        return []
    cleaned.sort()
    merged: list[list[int]] = [[cleaned[0][0], cleaned[0][1]]]
    for lo, hi in cleaned[1:]:
        if lo <= merged[-1][1]:
            if hi > merged[-1][1]:
                merged[-1][1] = hi
        else:
            merged.append([lo, hi])
    return merged


def _truncate_utf8_to_bytes(text: str, max_bytes: int) -> tuple[str, bytes]:
    """Encode `text` as UTF-8, truncating cleanly on a character boundary at `max_bytes`."""
    cap = max(1, int(max_bytes))
    encoded = text.encode("utf-8")
    if len(encoded) <= cap:
        return text, encoded
    clipped = encoded[:cap]
    while clipped:
        try:
            decoded = clipped.decode("utf-8")
            return decoded, decoded.encode("utf-8")
        except UnicodeDecodeError:
            clipped = clipped[:-1]
    return "", b""


def capture_receipt(
    *,
    store_kind: str = STORE_PAGE,
    url: str,
    full_text: str,
    title: str = "",
    tool: str = "",
    read_window: tuple[int, int] | None = None,
    sanitizer_counts: Mapping[str, int] | None = None,
    session_id: str = "",
    turn_id: str = "",
    receipt_kind: str = "",
    extra_meta: Mapping[str, Any] | None = None,
    cache_dir: str | Path | None = None,
    max_receipt_bytes: int = DEFAULT_MAX_RECEIPT_BYTES,
    max_store_bytes: int = DEFAULT_MAX_STORE_BYTES,
    on_evict: Callable[[list[tuple[str, str]]], None] | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Persist a harness-captured sanitized receipt, update `read_ranges`, and enforce LRU caps."""
    clean_kind = str(store_kind or STORE_PAGE).strip().lower()
    if clean_kind not in _STORE_DIR_NAMES:
        raise ValueError(f"invalid receipt store_kind: {store_kind!r}")
    store_dir = resolve_receipt_store_dir(clean_kind, cache_dir=cache_dir)
    ts_iso = _normalize_utc(now_utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    clean_url = str(url or "").strip()
    canon_url = canonicalize_receipt_url(clean_url)
    body = str(full_text or "")
    total_chars = len(body)
    stored_text, stored_bytes = _truncate_utf8_to_bytes(body, max_receipt_bytes)
    stored_chars = len(stored_text)
    receipt_truncated = stored_chars < total_chars
    digest = hashlib.sha256(stored_bytes).hexdigest()
    byte_len = len(stored_bytes)

    eff_receipt_kind = (
        str(receipt_kind or "").strip()
        or ("gemini_video_analysis" if clean_kind == STORE_WATCH else "page")
    )
    san_clean = {
        "hidden_stripped_nodes": max(0, int((sanitizer_counts or {}).get("hidden_stripped_nodes") or 0)),
        "hidden_stripped_chars": max(0, int((sanitizer_counts or {}).get("hidden_stripped_chars") or 0)),
        "invisible_unicode_stripped": max(0, int((sanitizer_counts or {}).get("invisible_unicode_stripped") or 0)),
    }
    clean_extra = dict(extra_meta or {})

    win_list: list[list[int]] = []
    if read_window is not None and len(read_window) == 2:
        w_lo = max(0, int(read_window[0]))
        w_hi = max(0, int(read_window[1]))
        if w_hi > w_lo:
            win_list.append([w_lo, w_hi])

    evicted_events: list[tuple[str, str]] = []
    with _RECEIPT_STORE_LOCK:
        store_dir.mkdir(parents=True, exist_ok=True)
        index = _load_index(store_dir)
        by_url: dict[str, list[str]] = index["by_url"]
        by_id: dict[str, dict[str, Any]] = index["by_id"]

        # Deduplicate matching (canonical_url, sha256) (and question/mode/clip for watch receipts).
        existing_rid: str | None = None
        for cand_rid in reversed(by_url.get(canon_url, [])):
            cand = by_id.get(cand_rid)
            if not cand or cand.get("evicted"):
                continue
            if cand.get("sha256") != digest:
                continue
            if clean_kind == STORE_WATCH:
                if (
                    cand.get("question_asked") != clean_extra.get("question_asked")
                    or cand.get("processing_mode") != clean_extra.get("processing_mode")
                    or cand.get("clip_window") != clean_extra.get("clip_window")
                ):
                    continue
            existing_rid = cand_rid
            break

        txt_path = store_dir / f"{digest}.txt"
        if not txt_path.is_file():
            _atomic_write_bytes(txt_path, stored_bytes)

        if existing_rid is not None:
            rec = by_id[existing_rid]
            rec["read_ranges"] = merge_read_ranges(list(rec.get("read_ranges") or []) + win_list)
            rec["last_accessed_utc"] = ts_iso
            if title and not rec.get("title"):
                rec["title"] = str(title).strip()
            if session_id:
                rec["session_id"] = str(session_id)
            if turn_id:
                rec["turn_id"] = str(turn_id)
            active_rid = existing_rid
            result_rec = dict(rec)
        else:
            prefix = _STORE_ID_PREFIXES[clean_kind]
            active_rid = f"{prefix}_{digest[:12]}_{uuid.uuid4().hex[:4]}"
            rec = {
                "receipt_id": active_rid,
                "store_kind": clean_kind,
                "receipt_kind": eff_receipt_kind,
                "url": clean_url,
                "canonical_url": canon_url,
                "title": str(title or "").strip(),
                "tool": str(tool or "").strip(),
                "fetched_at_utc": ts_iso,
                "last_accessed_utc": ts_iso,
                "total_chars": total_chars,
                "stored_chars": stored_chars,
                "receipt_truncated": receipt_truncated,
                "byte_len": byte_len,
                "sha256": digest,
                "sanitizer_counts": san_clean,
                "read_ranges": merge_read_ranges(win_list),
                "session_id": str(session_id or ""),
                "turn_id": str(turn_id or ""),
                "evicted": False,
                "evicted_at_utc": None,
            }
            for k, v in clean_extra.items():
                if k not in rec:
                    rec[k] = v
            by_id[active_rid] = rec
            url_list = by_url.setdefault(canon_url, [])
            if active_rid not in url_list:
                url_list.append(active_rid)
            result_rec = dict(rec)

        # Enforce total store byte cap via LRU eviction (never evicting `active_rid` itself).
        store_cap = max(1, int(max_store_bytes))
        active_entries = [
            (rid, r)
            for rid, r in by_id.items()
            if not r.get("evicted")
        ]
        total_bytes = sum(max(0, int(r.get("byte_len") or 0)) for _rid, r in active_entries)
        if total_bytes > store_cap:
            evict_candidates = [
                (rid, r)
                for rid, r in active_entries
                if rid != active_rid
            ]
            evict_candidates.sort(
                key=lambda pair: (
                    str(pair[1].get("last_accessed_utc") or pair[1].get("fetched_at_utc") or ""),
                    pair[0],
                )
            )
            for ev_rid, ev_rec in evict_candidates:
                if total_bytes <= store_cap:
                    break
                ev_rec["evicted"] = True
                ev_rec["evicted_at_utc"] = ts_iso
                ev_sha = str(ev_rec.get("sha256") or "")
                total_bytes -= max(0, int(ev_rec.get("byte_len") or 0))
                evicted_events.append((ev_rid, ts_iso))
                still_referenced = any(
                    not other.get("evicted") and other.get("sha256") == ev_sha
                    for other in by_id.values()
                )
                if ev_sha and not still_referenced:
                    stale_file = store_dir / f"{ev_sha}.txt"
                    if stale_file.is_file():
                        try:
                            stale_file.unlink()
                        except OSError:
                            pass

        _atomic_write_json(store_dir / "index.json", index)

    if evicted_events and on_evict is not None:
        try:
            on_evict(evicted_events)
        except Exception:
            pass

    return result_rec


def resolve_latest_receipt_for_url(
    url: str,
    *,
    store_kind: str = STORE_PAGE,
    session_id: str = "",
    cache_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return newest non-evicted receipt metadata for `url` (preferring `session_id` if given)."""
    store_dir = resolve_receipt_store_dir(store_kind, cache_dir=cache_dir)
    canon_url = canonicalize_receipt_url(url)
    with _RECEIPT_STORE_LOCK:
        index = _load_index(store_dir)
    rids = list(index["by_url"].get(canon_url) or [])
    if not rids:
        return None
    by_id = index["by_id"]
    if session_id:
        for rid in reversed(rids):
            rec = by_id.get(rid)
            if rec and not rec.get("evicted") and str(rec.get("session_id") or "") == str(session_id):
                return dict(rec)
    for rid in reversed(rids):
        rec = by_id.get(rid)
        if rec and not rec.get("evicted"):
            return dict(rec)
    return None


def get_receipt_metadata(
    receipt_id: str,
    *,
    store_kind: str = STORE_PAGE,
    cache_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    rid = str(receipt_id or "").strip()
    if not rid:
        return None
    store_dir = resolve_receipt_store_dir(store_kind, cache_dir=cache_dir)
    with _RECEIPT_STORE_LOCK:
        index = _load_index(store_dir)
    rec = index["by_id"].get(rid)
    return dict(rec) if rec is not None else None


def get_video_frame_usage(
    *,
    video_id: str,
    session_id: str = "",
    cache_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Count recorded `capture_youtube_frame` grabs for a video (lifetime) and session (`sug_e7506b638ff8`)."""
    clean_vid = str(video_id or "").strip()
    clean_sid = str(session_id or "").strip()
    store_dir = resolve_receipt_store_dir(STORE_WATCH, cache_dir=cache_dir)
    with _RECEIPT_STORE_LOCK:
        index = _load_index(store_dir)
    video_count = 0
    session_count = 0
    video_timestamps: list[int] = []
    for rec in (index.get("by_id") or {}).values():
        if not isinstance(rec, dict):
            continue
        grabs = rec.get("frame_grabs")
        if not isinstance(grabs, list):
            continue
        rec_vid = str(rec.get("video_id") or "").strip()
        for g in grabs:
            if not isinstance(g, dict):
                continue
            if clean_vid and rec_vid == clean_vid:
                video_count += 1
                try:
                    video_timestamps.append(int(g.get("timestamp_seconds")))
                except (TypeError, ValueError):
                    pass
            if clean_sid and str(g.get("session_id") or "").strip() == clean_sid:
                session_count += 1
    return {
        "video_count": video_count,
        "session_count": session_count,
        "video_timestamps": video_timestamps,
    }


def record_watch_receipt_frame_grab(
    *,
    receipt_id: str,
    timestamp_seconds: int,
    timestamp_label: str,
    sha256: str,
    session_id: str = "",
    cache_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any] | None:
    """Append a captured still frame's SHA-256 and timestamp onto its gating `watch_receipt`."""
    rid = str(receipt_id or "").strip()
    if not rid:
        return None
    store_dir = resolve_receipt_store_dir(STORE_WATCH, cache_dir=cache_dir)
    ts_iso = _normalize_utc(now_utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entry = {
        "timestamp_seconds": int(timestamp_seconds),
        "timestamp_label": str(timestamp_label or ""),
        "sha256": str(sha256 or ""),
        "session_id": str(session_id or ""),
        "captured_at_utc": ts_iso,
    }
    with _RECEIPT_STORE_LOCK:
        store_dir.mkdir(parents=True, exist_ok=True)
        index = _load_index(store_dir)
        rec = index["by_id"].get(rid)
        if not isinstance(rec, dict):
            return None
        grabs = list(rec.get("frame_grabs") or [])
        grabs.append(entry)
        rec["frame_grabs"] = grabs
        _atomic_write_json(store_dir / "index.json", index)
    return entry


def read_receipt_window(
    *,
    receipt_id: str,
    store_kind: str = STORE_PAGE,
    offset: int = 0,
    limit: int = DEFAULT_READ_LIMIT,
    source_label: str = "read_reading_source",
    cache_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Read a fenced window from a persisted receipt with SHA-256 verification and distinct truncation/eviction states."""
    clean_kind = str(store_kind or STORE_PAGE).strip().lower()
    rid = str(receipt_id or "").strip()
    if not rid:
        return {"ok": False, "status": "refused", "error": "receipt_id is required"}

    store_dir = resolve_receipt_store_dir(clean_kind, cache_dir=cache_dir)
    ts_iso = _normalize_utc(now_utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    with _RECEIPT_STORE_LOCK:
        index = _load_index(store_dir)
        rec = index["by_id"].get(rid)
        if rec is None:
            return {
                "ok": False,
                "status": "not_found",
                "receipt_id": rid,
                "error": f"receipt {rid!r} not found in {clean_kind} receipt store",
            }
        if rec.get("evicted"):
            ev_date = str(rec.get("evicted_at_utc") or "unknown")
            return {
                "ok": False,
                "status": "receipt_evicted",
                "receipt_id": rid,
                "url": str(rec.get("url") or ""),
                "evicted_at_utc": ev_date,
                "total_chars": int(rec.get("total_chars") or 0),
                "stored_chars": int(rec.get("stored_chars") or 0),
                "sha256": str(rec.get("sha256") or ""),
                "fetched_at_utc": str(rec.get("fetched_at_utc") or ""),
                "read_ranges": list(rec.get("read_ranges") or []),
                "error": (
                    f"Receipt {rid!r} was evicted from the bounded cache on {ev_date}; "
                    "the ledger summary remains intact, but cached source bytes are no longer stored."
                ),
            }

        expected_sha = str(rec.get("sha256") or "")
        txt_path = store_dir / f"{expected_sha}.txt"
        if not expected_sha or not txt_path.is_file():
            return {
                "ok": False,
                "status": "integrity_error",
                "receipt_id": rid,
                "error": f"Receipt file for {rid!r} is missing on disk; refusing to serve.",
            }
        raw_bytes = txt_path.read_bytes()
        actual_sha = hashlib.sha256(raw_bytes).hexdigest()
        if actual_sha != expected_sha:
            return {
                "ok": False,
                "status": "integrity_error",
                "receipt_id": rid,
                "expected_sha256": expected_sha,
                "actual_sha256": actual_sha,
                "error": (
                    f"Receipt {rid!r} failed SHA-256 integrity verification "
                    f"(expected {expected_sha[:12]}, got {actual_sha[:12]}); refusing to serve."
                ),
            }

        stored_text = raw_bytes.decode("utf-8", errors="replace")
        stored_chars = len(stored_text)
        total_chars = max(stored_chars, int(rec.get("total_chars") or stored_chars))
        is_truncated = stored_chars < total_chars

        try:
            off = max(0, int(offset or 0))
        except (TypeError, ValueError):
            off = 0
        try:
            eff_limit = max(1, min(MAX_READ_LIMIT, int(limit or DEFAULT_READ_LIMIT)))
        except (TypeError, ValueError):
            eff_limit = DEFAULT_READ_LIMIT

        if is_truncated and off >= stored_chars:
            return {
                "ok": False,
                "status": "receipt_truncated",
                "receipt_id": rid,
                "url": str(rec.get("url") or ""),
                "title": str(rec.get("title") or ""),
                "sha256": expected_sha,
                "fetched_at_utc": str(rec.get("fetched_at_utc") or ""),
                "stored_chars": stored_chars,
                "total_chars": total_chars,
                "receipt_truncated": True,
                "offset_requested": off,
                "read_ranges": list(rec.get("read_ranges") or []),
                "error": (
                    f"Receipt {rid!r} was truncated at capture cap "
                    f"(stored_chars={stored_chars} of total_chars={total_chars}); "
                    f"requested offset {off} exceeds stored_chars and cannot be served."
                ),
            }

        end = min(stored_chars, off + eff_limit)
        body_slice = stored_text[off:end] if off < stored_chars else ""
        has_more_stored = end < stored_chars
        truncated_at_stored_cap = is_truncated and not has_more_stored

        rec["last_accessed_utc"] = ts_iso
        if end > off:
            rec["read_ranges"] = merge_read_ranges(list(rec.get("read_ranges") or []) + [[off, end]])
        updated_ranges = list(rec.get("read_ranges") or [])
        _atomic_write_json(store_dir / "index.json", index)

    extra_attrs: dict[str, str] = {"receipt_id": rid, "sha256": expected_sha[:16]}
    if clean_kind == STORE_WATCH:
        extra_attrs["receipt_kind"] = str(rec.get("receipt_kind") or "gemini_video_analysis")
        if rec.get("processing_mode"):
            extra_attrs["processing_mode"] = str(rec["processing_mode"])
    fenced = fence_external_data(
        body_slice,
        source=source_label,
        url=str(rec.get("url") or ""),
        provenance="READ",
        extra_attrs=extra_attrs,
    )

    out: dict[str, Any] = {
        "ok": True,
        "status": "ok",
        "receipt_id": rid,
        "receipt_kind": str(rec.get("receipt_kind") or ("gemini_video_analysis" if clean_kind == STORE_WATCH else "page")),
        "url": str(rec.get("url") or ""),
        "title": str(rec.get("title") or ""),
        "content": fenced,
        "total_chars": total_chars,
        "stored_chars": stored_chars,
        "receipt_truncated": is_truncated,
        "truncated_past_stored_chars": truncated_at_stored_cap,
        "offset_used": off,
        "limit_used": eff_limit,
        "returned_chars": len(body_slice),
        "has_more": has_more_stored,
        "next_offset": end if has_more_stored else None,
        "sha256": expected_sha,
        "fetched_at_utc": str(rec.get("fetched_at_utc") or ""),
        "read_ranges": updated_ranges,
        "evidence": "READ",
    }
    if clean_kind == STORE_WATCH:
        mode = str(rec.get("processing_mode") or "static")
        out["video_id"] = str(rec.get("video_id") or "")
        out["question_asked"] = str(rec.get("question_asked") or "")
        out["processing_mode"] = mode
        out["clip_window"] = rec.get("clip_window")
        out["model"] = str(rec.get("model") or "")
        out["coverage_note"] = (
            "agentic processing inspects selectively — negative claims ('video did not mention X') are coverage-limited"
            if mode == "agentic"
            else (
                f"static clip window {rec.get('clip_window')} — coverage limited to requested clip"
                if rec.get("clip_window")
                else "static 1 FPS pass — derived Gemini analysis of untrusted video, not raw video frames"
            )
        )
    return out
