"""Tier 1 Live Carryover Pad (`data/carryover.json`) with mandatory archived eviction receipts.

Design & Invariants (Collette's Item 1, 3, & 4):
- Holds up to `MAX_CARRYOVER_ITEMS = 3` half-formed thoughts, open curiosities, or
  lingering observations from `idle_thoughts` so they appear unconditionally in
  Azoth's next primary-user turn without needing a keyword cue match or formal
  justification.
- **Strict 3-item cap & eviction receipt:** Adding a 4th item when 3 are already
  on the pad is HARD-REFUSED unless `evict_id` and a non-empty `evict_reason` are
  supplied.
- **No memory write without a receipt:** Whenever a thought is evicted (pushed off
  by item 4, superseded in place, or explicitly dropped), a permanent receipt is
  appended to `data/archive/carryover_archive.json` echoing the exact
  `evicted_text`, `evicted_id`, `evict_reason`, and timestamp. Because
  `search_archive` searches `data/archive/`, any evicted carryover thought can be
  recalled mid-conversation.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import uuid
from pathlib import Path
from typing import Any

from companion.config import get_data_dir
from companion.engine.tool_ergonomics import SchemaValidationError

CARRYOVER_FILENAME = "carryover.json"
CARRYOVER_ARCHIVE_FILENAME = "carryover_archive.json"
MAX_CARRYOVER_ITEMS: int = 3
MAX_CARRYOVER_TEXT_CHARS: int = 600


class CarryoverLengthError(SchemaValidationError):
    """Raised when carryover text exceeds `MAX_CARRYOVER_TEXT_CHARS` (never silently clipped)."""

    def __init__(self, draft_text: str, max_chars: int = MAX_CARRYOVER_TEXT_CHARS) -> None:
        self.draft_text = draft_text
        self.actual_chars = len(draft_text)
        self.max_chars = int(max_chars)
        self.overrun_chars = self.actual_chars - self.max_chars
        super().__init__(
            f"carryover thought 'text' is {self.actual_chars} chars, exceeding the "
            f"{self.max_chars}-char Tier 1 limit by {self.overrun_chars} chars; "
            f"compress it by at least {self.overrun_chars} chars so it stores intact without clipping"
        )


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


def resolve_carryover_path(
    carryover_path: str | Path | None = None,
    *,
    data_dir: str | Path | None = None,
) -> Path:
    if carryover_path is not None:
        return Path(carryover_path)
    base = Path(data_dir) if data_dir is not None else get_data_dir()
    return base / CARRYOVER_FILENAME


def resolve_carryover_archive_path(
    archive_dir: str | Path | None = None,
    *,
    data_dir: str | Path | None = None,
) -> Path:
    if archive_dir is not None:
        return Path(archive_dir) / CARRYOVER_ARCHIVE_FILENAME
    base = Path(data_dir) if data_dir is not None else get_data_dir()
    return base / "archive" / CARRYOVER_ARCHIVE_FILENAME


def load_carryover_items(
    carryover_path: str | Path | None = None,
    *,
    data_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    path = resolve_carryover_path(carryover_path, data_dir=data_dir)
    if not path.is_file():
        return []
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    items = raw.get("items") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return []
    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        tid = str(item.get("id") or "").strip()
        text = str(item.get("text") or "").strip()
        if not tid or not text:
            continue
        out.append(
            {
                "id": tid,
                "text": text,
                "created_at_utc": str(item.get("created_at_utc") or ""),
                "updated_at_utc": str(item.get("updated_at_utc") or ""),
                "source_thread_id": str(item.get("source_thread_id") or ""),
            }
        )
    return out[:MAX_CARRYOVER_ITEMS]


def _save_carryover_items(
    items: list[dict[str, Any]],
    *,
    carryover_path: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> Path:
    path = resolve_carryover_path(carryover_path, data_dir=data_dir)
    payload = {
        "max_items": MAX_CARRYOVER_ITEMS,
        "items": items[:MAX_CARRYOVER_ITEMS],
    }
    _atomic_write_text(
        path,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )
    return path


def _append_carryover_archive_receipt(
    *,
    evicted_item: dict[str, Any],
    evict_reason: str,
    replaced_by_id: str = "",
    archive_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    clean_reason = (evict_reason or "").strip()
    if not clean_reason:
        raise ValueError("carryover eviction requires a non-empty 'evict_reason'")

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)

    arch_path = resolve_carryover_archive_path(archive_dir, data_dir=data_dir)
    if arch_path.is_file():
        try:
            existing = json.loads(arch_path.read_text(encoding="utf-8"))
            entries = list(existing.get("entries", [])) if isinstance(existing, dict) else []
        except (OSError, ValueError):
            entries = []
    else:
        entries = []

    receipt: dict[str, Any] = {
        "archived_at": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source_block": "carryover",
        "evicted_id": str(evicted_item.get("id") or ""),
        "evicted_text": str(evicted_item.get("text") or ""),
        "evict_reason": clean_reason,
        "replaced_by_id": replaced_by_id,
        "thought": dict(evicted_item),
    }
    entries.append(receipt)
    _atomic_write_text(
        arch_path,
        json.dumps(
            {"source_block": "carryover", "entries": entries},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
    )
    return receipt


def add_carryover_thought(
    text: str,
    *,
    thought_id: str | None = None,
    source_thread_id: str = "",
    evict_id: str | None = None,
    evict_reason: str = "",
    carryover_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Add a half-formed thought to the Tier 1 Carryover Pad (capped at 3).

    If 3 items are already on the pad, `evict_id` and `evict_reason` are REQUIRED;
    the evicted thought is archived to `data/archive/carryover_archive.json` and
    its exact `evicted_text` is echoed back in the receipt.
    """
    clean_text = " ".join((text or "").strip().split())
    if not clean_text:
        raise ValueError("carryover thought 'text' must be non-empty")
    if len(clean_text) > MAX_CARRYOVER_TEXT_CHARS:
        raise CarryoverLengthError(clean_text, MAX_CARRYOVER_TEXT_CHARS)

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_str = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    items = load_carryover_items(carryover_path, data_dir=data_dir)
    tid = (thought_id or "").strip() or f"pad_{uuid.uuid4().hex[:8]}"
    if any(it["id"] == tid for it in items):
        raise ValueError(
            f"carryover thought {tid!r} already exists; use 'touch' to update it or pick a new id"
        )

    eviction_receipt: dict[str, Any] | None = None
    target_evict_id = (evict_id or "").strip()

    if len(items) >= MAX_CARRYOVER_ITEMS or target_evict_id:
        if not target_evict_id:
            current_ids = ", ".join(f"{it['id']} ({it['text'][:40]!r})" for it in items)
            raise ValueError(
                f"carryover pad is at capacity ({MAX_CARRYOVER_ITEMS}/{MAX_CARRYOVER_ITEMS}: {current_ids}); "
                "specify 'evict_id' and 'evict_reason' to archive one thought before adding a new one"
            )
        if not (evict_reason or "").strip():
            raise ValueError(
                "carryover eviction requires a non-empty 'evict_reason' when evicting an existing thought"
            )
        evicted_item: dict[str, Any] | None = None
        remaining: list[dict[str, Any]] = []
        for it in items:
            if it["id"] == target_evict_id and evicted_item is None:
                evicted_item = it
            else:
                remaining.append(it)
        if evicted_item is None:
            raise KeyError(f"evict_id {target_evict_id!r} not found on carryover pad")

        eviction_receipt = _append_carryover_archive_receipt(
            evicted_item=evicted_item,
            evict_reason=evict_reason,
            replaced_by_id=tid,
            archive_dir=archive_dir,
            data_dir=data_dir,
            now_utc=ts_dt,
        )
        items = remaining

    new_item = {
        "id": tid,
        "text": clean_text,
        "created_at_utc": ts_str,
        "updated_at_utc": ts_str,
        "source_thread_id": (source_thread_id or "").strip(),
    }
    items.append(new_item)
    _save_carryover_items(items, carryover_path=carryover_path, data_dir=data_dir)

    result: dict[str, Any] = {
        "status": "added",
        "thought_id": tid,
        "text": clean_text,
        "active_count": len(items),
        "cap": MAX_CARRYOVER_ITEMS,
    }
    if eviction_receipt is not None:
        result["evicted"] = {
            "evicted_id": eviction_receipt["evicted_id"],
            "evicted_text": eviction_receipt["evicted_text"],
            "evict_reason": eviction_receipt["evict_reason"],
            "archived_to": CARRYOVER_ARCHIVE_FILENAME,
        }
    return result


def touch_carryover_thought(
    thought_id: str,
    new_text: str,
    *,
    reason: str = "refined on carryover pad",
    carryover_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Update an existing carryover thought in place, archiving its prior text as a receipt."""
    target_id = (thought_id or "").strip()
    clean_text = " ".join((new_text or "").strip().split())
    if not target_id:
        raise ValueError("touch requires 'thought_id'")
    if not clean_text:
        raise ValueError("touch requires non-empty 'new_text'")
    if len(clean_text) > MAX_CARRYOVER_TEXT_CHARS:
        raise CarryoverLengthError(clean_text, MAX_CARRYOVER_TEXT_CHARS)

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_str = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    items = load_carryover_items(carryover_path, data_dir=data_dir)
    prior_item: dict[str, Any] | None = None
    for it in items:
        if it["id"] == target_id:
            prior_item = dict(it)
            it["text"] = clean_text
            it["updated_at_utc"] = ts_str
            break
    if prior_item is None:
        raise KeyError(f"carryover thought {target_id!r} not found")

    receipt = _append_carryover_archive_receipt(
        evicted_item=prior_item,
        evict_reason=(reason or "refined on carryover pad").strip(),
        replaced_by_id=target_id,
        archive_dir=archive_dir,
        data_dir=data_dir,
        now_utc=ts_dt,
    )
    _save_carryover_items(items, carryover_path=carryover_path, data_dir=data_dir)
    return {
        "status": "touched",
        "thought_id": target_id,
        "text": clean_text,
        "evicted": {
            "evicted_id": receipt["evicted_id"],
            "evicted_text": receipt["evicted_text"],
            "evict_reason": receipt["evict_reason"],
            "archived_to": CARRYOVER_ARCHIVE_FILENAME,
        },
    }


def drop_carryover_thought(
    thought_id: str,
    *,
    evict_reason: str,
    carryover_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Evict a thought from the live pad into `carryover_archive.json` with its exact text echoed."""
    target_id = (thought_id or "").strip()
    clean_reason = (evict_reason or "").strip()
    if not target_id:
        raise ValueError("drop requires 'thought_id'")
    if not clean_reason:
        raise ValueError("drop requires a non-empty 'evict_reason'")

    items = load_carryover_items(carryover_path, data_dir=data_dir)
    evicted_item: dict[str, Any] | None = None
    remaining: list[dict[str, Any]] = []
    for it in items:
        if it["id"] == target_id and evicted_item is None:
            evicted_item = it
        else:
            remaining.append(it)
    if evicted_item is None:
        raise KeyError(f"carryover thought {target_id!r} not found")

    receipt = _append_carryover_archive_receipt(
        evicted_item=evicted_item,
        evict_reason=clean_reason,
        archive_dir=archive_dir,
        data_dir=data_dir,
        now_utc=now_utc,
    )
    _save_carryover_items(remaining, carryover_path=carryover_path, data_dir=data_dir)
    return {
        "status": "dropped",
        "active_count": len(remaining),
        "evicted": {
            "evicted_id": receipt["evicted_id"],
            "evicted_text": receipt["evicted_text"],
            "evict_reason": receipt["evict_reason"],
            "archived_to": CARRYOVER_ARCHIVE_FILENAME,
        },
    }


def archive_rejected_carryover_thought(
    text: str,
    *,
    thought_id: str = "",
    source_thread_id: str = "",
    evict_reason: str = "validation_failed_after_retry",
    archive_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Archive a rejected/over-length carryover draft directly to `carryover_archive.json`.

    Preserves the full unclipped text for `search_archive` without writing a broken
    fragment onto the Tier 1 live Carryover Pad.
    """
    clean_text = " ".join((text or "").strip().split())
    if not clean_text:
        raise ValueError("rejected carryover archive requires non-empty 'text'")

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_str = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    tid = (thought_id or "").strip() or f"pad_rej_{uuid.uuid4().hex[:8]}"
    rejected_item = {
        "id": tid,
        "text": clean_text,
        "created_at_utc": ts_str,
        "updated_at_utc": ts_str,
        "source_thread_id": (source_thread_id or "").strip(),
    }
    return _append_carryover_archive_receipt(
        evicted_item=rejected_item,
        evict_reason=(evict_reason or "validation_failed_after_retry").strip(),
        replaced_by_id="",
        archive_dir=archive_dir,
        data_dir=data_dir,
        now_utc=ts_dt,
    )


def render_carryover_pad_for_prompt(
    carryover_path: str | Path | None = None,
    *,
    data_dir: str | Path | None = None,
    include_when_empty: bool = False,
) -> str:
    """Render the Tier 1 Live Carryover Pad for unconditional primary-turn or idle_thoughts context."""
    items = load_carryover_items(carryover_path, data_dir=data_dir)
    if not items and not include_when_empty:
        return ""
    lines = [
        f"\n\n=== LIVE CARRYOVER PAD (TIER 1, CAP: {len(items)}/{MAX_CARRYOVER_ITEMS}) ===",
        "Half-formed thoughts and lingering questions carried over from your own idle thinking.",
        "Eviction rule: Capped at 3 active thoughts. Pushing off or dropping a thought archives its "
        "exact text and eviction reason to `data/archive/carryover_archive.json` (recoverable mid-conversation "
        "via `search_archive`). You are under no obligation to bring these up unless they fit naturally.",
    ]
    if not items:
        lines.append("(empty)")
    else:
        for it in items:
            src = f" | thread:{it['source_thread_id']}" if it.get("source_thread_id") else ""
            lines.append(f"- [{it['id']} | {it['updated_at_utc']}{src}] {it['text']}")
    return "\n".join(lines)
