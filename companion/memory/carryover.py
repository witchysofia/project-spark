"""Tier 1 Live Carryover Pad (`data/carryover.json`) with mandatory archived eviction receipts.

Design & Invariants (Collette's Item 1, 3, & 4):
- Holds up to `MAX_CARRYOVER_ITEMS = 3` half-formed thoughts, open curiosities, or
  lingering observations from `idle_thoughts` so they appear unconditionally in
  the resident's next primary-user turn without needing a keyword cue match or formal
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
import re
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from companion.config import get_data_dir
from companion.engine.tool_ergonomics import SchemaValidationError, classify_tool_error

CARRYOVER_FILENAME = "carryover.json"
CARRYOVER_ARCHIVE_FILENAME = "carryover_archive.json"
MAX_CARRYOVER_ITEMS: int = 3
MAX_CARRYOVER_TEXT_CHARS: int = 600
MAX_CARRYOVER_EVIDENCE_CHARS: int = 240
MAX_CARRYOVER_RETIRES_NOTE_CHARS: int = 240
MAX_CARRYOVER_NOTE_CHARS: int = 600
STALL_TOUCH_THRESHOLD: int = 2

VALID_CARRYOVER_KINDS: frozenset[str] = frozenset({"debt", "claim", "decision", "test"})
VALID_RESOLUTION_OUTCOMES: frozenset[str] = frozenset(
    {"done", "promoted", "dropped", "superseded"}
)
DONE_REF_TYPES: frozenset[str] = frozenset({"mailbox", "knock", "suggestion", "turn"})
PROMOTED_REF_TYPES: frozenset[str] = frozenset({"thread", "claim", "suggestion", "knock"})
ALL_RESOLUTION_REF_TYPES: frozenset[str] = DONE_REF_TYPES | PROMOTED_REF_TYPES

_WORD_TOKEN_RE = re.compile(r"[a-z0-9_'-]+")
_SUGGESTION_ID_RE = re.compile(r"^sug_[a-f0-9]{8,32}$")
_LETTER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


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
        try:
            touch_count = max(0, int(item.get("touch_count") or 0))
        except (TypeError, ValueError):
            touch_count = 0
        try:
            stall_touch_count = max(0, int(item.get("stall_touch_count") or 0))
        except (TypeError, ValueError):
            stall_touch_count = 0
        stalled = bool(item.get("stalled", False)) or (
            stall_touch_count >= STALL_TOUCH_THRESHOLD
        )
        raw_kind = str(item.get("kind") or "").strip().lower()
        clean_kind = raw_kind if raw_kind in VALID_CARRYOVER_KINDS else ""
        out.append(
            {
                "id": tid,
                "text": text,
                "kind": clean_kind,
                "retires_when_note": str(item.get("retires_when_note") or "").strip(),
                "created_at_utc": str(item.get("created_at_utc") or ""),
                "updated_at_utc": str(item.get("updated_at_utc") or ""),
                "source_thread_id": str(item.get("source_thread_id") or ""),
                "evidence": str(item.get("evidence") or "").strip(),
                "touch_count": touch_count,
                "stall_touch_count": stall_touch_count,
                "stalled": stalled,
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


def _clean_evidence(evidence: str) -> str:
    cleaned = " ".join((evidence or "").strip().split())
    if len(cleaned) > MAX_CARRYOVER_EVIDENCE_CHARS:
        raise ValueError(
            f"carryover 'evidence' is {len(cleaned)} chars, exceeding max "
            f"{MAX_CARRYOVER_EVIDENCE_CHARS} chars"
        )
    return cleaned


def _clean_kind(kind: str | None) -> str:
    cleaned = str(kind or "").strip().lower()
    if not cleaned:
        return ""
    if cleaned not in VALID_CARRYOVER_KINDS:
        raise ValueError(
            f"invalid carryover 'kind' {kind!r}; expected one of {sorted(VALID_CARRYOVER_KINDS)} or empty"
        )
    return cleaned


def _clean_retires_when_note(note: str | None) -> str:
    cleaned = " ".join(str(note or "").strip().split())
    if len(cleaned) > MAX_CARRYOVER_RETIRES_NOTE_CHARS:
        raise ValueError(
            f"carryover 'retires_when_note' is {len(cleaned)} chars, exceeding max "
            f"{MAX_CARRYOVER_RETIRES_NOTE_CHARS} chars"
        )
    return cleaned


def _parse_iso_utc(raw: str) -> dt.datetime | None:
    text = (raw or "").strip()
    if not text:
        return None
    norm = text[:-1] + "+00:00" if text.endswith(("Z", "z")) else text
    try:
        parsed = dt.datetime.fromisoformat(norm)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _is_material_carryover_change(
    prior_item: dict[str, Any],
    new_text: str,
    new_evidence: str,
    material_change: bool | None,
) -> bool:
    """Return True only when a touch represents a genuine material change, not re-description."""
    if material_change is not True:
        return False
    prior_text = " ".join(str(prior_item.get("text") or "").strip().lower().split())
    clean_new_text = " ".join((new_text or "").strip().lower().split())
    prior_ev = " ".join(str(prior_item.get("evidence") or "").strip().lower().split())
    clean_new_ev = " ".join((new_evidence or "").strip().lower().split())

    if clean_new_text == prior_text and clean_new_ev == prior_ev:
        return False
    old_tokens = set(_WORD_TOKEN_RE.findall(prior_text))
    new_tokens = set(_WORD_TOKEN_RE.findall(clean_new_text))
    union = old_tokens | new_tokens
    jaccard = (len(old_tokens & new_tokens) / len(union)) if union else 1.0
    if jaccard >= 0.80 and clean_new_ev == prior_ev:
        return False
    return True


def _append_carryover_archive_receipt(
    *,
    evicted_item: dict[str, Any],
    evict_reason: str,
    replaced_by_id: str = "",
    resolution_outcome: str = "",
    resolution_ref_type: str = "",
    resolution_ref_id: str = "",
    resolution_turn_id: str = "",
    resolved_by: str = "",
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
    if resolution_outcome:
        receipt["resolution_outcome"] = resolution_outcome
        receipt["resolution_ref_type"] = resolution_ref_type
        receipt["resolution_ref_id"] = resolution_ref_id
        if resolution_turn_id:
            receipt["resolution_turn_id"] = resolution_turn_id
        receipt["resolved_by"] = resolved_by or "waking"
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
    evidence: str = "",
    kind: str = "",
    retires_when_note: str = "",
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
    clean_evidence = _clean_evidence(evidence)
    clean_kind = _clean_kind(kind)
    clean_retires = _clean_retires_when_note(retires_when_note)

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
        "kind": clean_kind,
        "retires_when_note": clean_retires,
        "created_at_utc": ts_str,
        "updated_at_utc": ts_str,
        "source_thread_id": (source_thread_id or "").strip(),
        "evidence": clean_evidence,
        "touch_count": 0,
        "stall_touch_count": 0,
        "stalled": False,
    }
    items.append(new_item)
    _save_carryover_items(items, carryover_path=carryover_path, data_dir=data_dir)

    result: dict[str, Any] = {
        "status": "added",
        "thought_id": tid,
        "text": clean_text,
        "kind": clean_kind,
        "retires_when_note": clean_retires,
        "evidence": clean_evidence,
        "touch_count": 0,
        "stalled": False,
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
    evidence: str = "",
    kind: str | None = None,
    retires_when_note: str | None = None,
    material_change: bool | None = None,
    carryover_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Update an existing carryover thought in place, archiving its prior text as a receipt.

    Tracks `touch_count` and `stall_touch_count`: two touches with no material change
    mark the entry `stalled = True` so the pad block surfaces stagnation explicitly.
    """
    target_id = (thought_id or "").strip()
    clean_text = " ".join((new_text or "").strip().split())
    if not target_id:
        raise ValueError("touch requires 'thought_id'")
    if not clean_text:
        raise ValueError("touch requires non-empty 'new_text'")
    if len(clean_text) > MAX_CARRYOVER_TEXT_CHARS:
        raise CarryoverLengthError(clean_text, MAX_CARRYOVER_TEXT_CHARS)
    clean_evidence = _clean_evidence(evidence)
    clean_kind = _clean_kind(kind) if kind is not None and str(kind).strip() else None
    clean_retires = (
        _clean_retires_when_note(retires_when_note)
        if retires_when_note is not None and str(retires_when_note).strip()
        else None
    )

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_str = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    items = load_carryover_items(carryover_path, data_dir=data_dir)
    prior_item: dict[str, Any] | None = None
    updated_item: dict[str, Any] | None = None
    for it in items:
        if it["id"] == target_id:
            prior_item = dict(it)
            eff_evidence = clean_evidence or str(it.get("evidence") or "").strip()
            is_material = _is_material_carryover_change(
                prior_item,
                clean_text,
                eff_evidence,
                material_change,
            )
            new_touch_count = int(it.get("touch_count") or 0) + 1
            if is_material:
                new_stall_count = 0
                new_stalled = False
            else:
                new_stall_count = int(it.get("stall_touch_count") or 0) + 1
                new_stalled = bool(it.get("stalled", False)) or (
                    new_stall_count >= STALL_TOUCH_THRESHOLD
                )
            it["text"] = clean_text
            if clean_kind is not None:
                it["kind"] = clean_kind
            if clean_retires is not None:
                it["retires_when_note"] = clean_retires
            it["updated_at_utc"] = ts_str
            it["evidence"] = eff_evidence
            it["touch_count"] = new_touch_count
            it["stall_touch_count"] = new_stall_count
            it["stalled"] = new_stalled
            updated_item = dict(it)
            break
    if prior_item is None or updated_item is None:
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
        "kind": str(updated_item.get("kind") or ""),
        "retires_when_note": str(updated_item.get("retires_when_note") or ""),
        "evidence": updated_item["evidence"],
        "touch_count": updated_item["touch_count"],
        "stall_touch_count": updated_item["stall_touch_count"],
        "stalled": updated_item["stalled"],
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


def _format_resolution_entry(res: dict[str, Any]) -> str:
    tid = str(res.get("thought_id") or res.get("evicted_id") or "").strip()
    outcome = str(res.get("outcome") or res.get("resolution_outcome") or "").strip().lower()
    rtype = str(res.get("ref_type") or res.get("resolution_ref_type") or "").strip().lower()
    rid = str(res.get("ref_id") or res.get("resolution_ref_id") or "").strip()
    if outcome == "promoted" and rtype and rid:
        return f"{tid} (promoted -> {rtype}:{rid})"
    if outcome == "done" and rtype and rid:
        if rtype == "turn":
            return f"{tid} (done via turn:{rid} [turn ref])"
        return f"{tid} (done via {rtype}:{rid})"
    if rtype and rid:
        suffix = " [turn ref]" if rtype == "turn" else ""
        return f"{tid} ({outcome} via {rtype}:{rid}{suffix})"
    return f"{tid} ({outcome}, no ref)"


def load_carryover_archive_entries(
    *,
    archive_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Read raw entries from `data/archive/carryover_archive.json` (read-only)."""
    arch_path = resolve_carryover_archive_path(archive_dir, data_dir=data_dir)
    if not arch_path.is_file():
        return []
    try:
        raw = json.loads(arch_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    entries = raw.get("entries") if isinstance(raw, dict) else None
    if not isinstance(entries, list):
        return []
    return [dict(e) for e in entries if isinstance(e, dict)]


def load_recent_carryover_resolutions(
    *,
    since_utc: dt.datetime | None = None,
    prev_turn_id: str = "",
    archive_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return waking carryover resolutions recorded during or after the previous turn."""
    if since_utc is None and not (prev_turn_id or "").strip():
        return []
    eff_since = since_utc
    if eff_since is not None and eff_since.tzinfo is None:
        eff_since = eff_since.replace(tzinfo=dt.timezone.utc)
    elif eff_since is not None:
        eff_since = eff_since.astimezone(dt.timezone.utc)
    clean_prev_tid = (prev_turn_id or "").strip()

    entries = load_carryover_archive_entries(archive_dir=archive_dir, data_dir=data_dir)
    out: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()
    for entry in entries:
        outcome = str(entry.get("resolution_outcome") or "").strip().lower()
        if not outcome:
            continue
        res_turn = str(entry.get("resolution_turn_id") or "").strip()
        arch_ts = _parse_iso_utc(str(entry.get("archived_at") or ""))
        matches_prev_turn = bool(clean_prev_tid and res_turn == clean_prev_tid)
        matches_since = bool(eff_since is not None and arch_ts is not None and arch_ts >= eff_since)
        if not (matches_prev_turn or matches_since):
            continue
        tid = str(entry.get("evicted_id") or "").strip()
        arch_str = str(entry.get("archived_at") or "")
        key = (tid, arch_str)
        if not tid or key in seen:
            continue
        seen.add(key)
        out.append(
            {
                "thought_id": tid,
                "outcome": outcome,
                "ref_type": str(entry.get("resolution_ref_type") or "").strip().lower(),
                "ref_id": str(entry.get("resolution_ref_id") or "").strip(),
                "archived_at": arch_str,
                "resolution_turn_id": res_turn,
            }
        )
    return out


def verify_carryover_reference(
    ref_type: str,
    ref_id: str,
    *,
    outcome: str,
    library_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    scheduled_knocks_path: str | Path | None = None,
    mailbox_dir: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    active_turn_id: str = "",
    speaker: Any = None,
    base_dir: str | Path | None = None,
) -> tuple[str, str, dict[str, Any]]:
    """Verify a resolution reference exists on disk with matching type/status (read-only).

    Returns `(canonical_ref_type, canonical_ref_id, meta)`.
    """
    rtype = (ref_type or "").strip().lower()
    rid = (ref_id or "").strip()
    clean_outcome = (outcome or "").strip().lower()
    if rtype not in ALL_RESOLUTION_REF_TYPES:
        raise ValueError(
            f"unsupported ref_type {ref_type!r}; expected one of {sorted(ALL_RESOLUTION_REF_TYPES)}"
        )
    if not rid:
        raise ValueError(f"ref_id is required when ref_type={rtype!r}")

    if rtype == "thread":
        from companion.memory.library import load_library_block

        blk = load_library_block("threads", library_dir=library_dir)
        claims = list(blk.claims) if blk is not None else []
        match = next((c for c in claims if c.id == rid), None)
        if match is None:
            raise ValueError(f"thread {rid!r} does not exist in threads.json")
        if clean_outcome == "promoted" and match.status != "active":
            raise ValueError(
                f"thread {rid!r} has status={match.status!r}, not 'active'; "
                "promoted carryover items must reference an active open thread"
            )
        return "thread", match.id, {"status": match.status}

    if rtype == "claim":
        from companion.memory.library import list_library_blocks, load_library_block

        if ":" in rid:
            block_id, claim_id = rid.split(":", 1)
            block_id = block_id.strip()
            claim_id = claim_id.strip()
            if not block_id or not claim_id:
                raise ValueError(
                    f"invalid claim reference {rid!r}; use '<block_id>:<claim_id>' or '<claim_id>'"
                )
            blk = load_library_block(block_id, library_dir=library_dir)
            if blk is None:
                raise ValueError(f"library block {block_id!r} not found for claim {rid!r}")
            match = next((c for c in blk.claims if c.id == claim_id), None)
            if match is None:
                raise ValueError(f"claim {claim_id!r} not found in library block {block_id!r}")
            if clean_outcome == "promoted" and match.status != "active":
                raise ValueError(
                    f"claim {block_id}:{claim_id} has status={match.status!r}, not 'active'"
                )
            return "claim", f"{blk.id}:{match.id}", {"block_id": blk.id, "status": match.status}

        matches: list[tuple[str, Any]] = []
        for blk in list_library_blocks(library_dir=library_dir, include_people=True):
            for c in blk.claims:
                if c.id == rid:
                    matches.append((blk.id, c))
        if not matches:
            raise ValueError(
                f"claim {rid!r} not found in any Tier 2 library or people/* block"
            )
        if len(matches) > 1:
            block_names = ", ".join(b for b, _ in matches)
            raise ValueError(
                f"claim {rid!r} matches multiple blocks ({block_names}); "
                "qualify it as '<block_id>:<claim_id>'"
            )
        blk_id, claim_obj = matches[0]
        if clean_outcome == "promoted" and claim_obj.status != "active":
            raise ValueError(
                f"claim {blk_id}:{claim_obj.id} has status={claim_obj.status!r}, not 'active'"
            )
        return "claim", f"{blk_id}:{claim_obj.id}", {"block_id": blk_id, "status": claim_obj.status}

    if rtype == "suggestion":
        if not _SUGGESTION_ID_RE.fullmatch(rid):
            raise ValueError(f"invalid suggestion id format: {rid!r}")
        rec: dict[str, Any] | None = None
        if suggestions_dir is not None:
            direct = Path(suggestions_dir) / f"{rid}.json"
            if direct.is_file():
                try:
                    loaded = json.loads(direct.read_text(encoding="utf-8"))
                    if isinstance(loaded, dict):
                        rec = loaded
                except (OSError, ValueError):
                    rec = None
        if rec is None:
            from companion.memory.suggestions import _locate_suggestion_file

            try:
                _p, found, _owner = _locate_suggestion_file(
                    rid,
                    suggestions_dir=suggestions_dir,
                    base_dir=base_dir,
                    include_house=(suggestions_dir is None or base_dir is not None),
                )
                rec = found
            except FileNotFoundError:
                rec = None
        if rec is None:
            raise ValueError(f"suggestion {rid!r} not found on disk")
        sug_status = str(rec.get("status") or "open").strip().lower()
        if clean_outcome == "promoted" and sug_status not in ("open", "acknowledged"):
            raise ValueError(
                f"suggestion {rid!r} has status={sug_status!r}; "
                "promoted carryover items must reference an open or acknowledged suggestion"
            )
        return "suggestion", rid, {"status": sug_status}

    if rtype == "knock":
        from companion.memory.scheduled_knocks import load_scheduled_knocks

        knocks = load_scheduled_knocks(knocks_path=scheduled_knocks_path)
        match = next((k for k in knocks if str(k.get("knock_id") or "") == rid), None)
        if match is None:
            raise ValueError(f"scheduled knock {rid!r} not found in scheduled_knocks.json")
        k_status = str(match.get("status") or "").strip().lower()
        if clean_outcome == "promoted" and k_status != "pending":
            raise ValueError(
                f"scheduled knock {rid!r} has status={k_status!r}, not 'pending'; "
                "promoted carryover items must reference a pending scheduled knock"
            )
        if clean_outcome == "done" and k_status == "cancelled":
            raise ValueError(
                f"scheduled knock {rid!r} was cancelled and cannot verify a 'done' resolution"
            )
        return "knock", rid, {"status": k_status}

    if rtype == "mailbox":
        from companion.memory.mailbox import resolve_mailbox_dir

        if not _LETTER_ID_RE.fullmatch(rid):
            raise ValueError(f"invalid mailbox letter id format: {rid!r}")
        m_root = resolve_mailbox_dir(mailbox_dir)
        found_folder = ""
        found_rec: dict[str, Any] | None = None
        for folder_name in ("outbox", "inbox"):
            folder_path = (m_root / folder_name).resolve()
            candidate = (folder_path / f"{rid}.json").resolve()
            if candidate.parent == folder_path and candidate.is_file():
                try:
                    raw = json.loads(candidate.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        found_folder = folder_name
                        found_rec = raw
                        break
                except (OSError, ValueError):
                    continue
        if found_rec is None:
            raise ValueError(f"mailbox letter {rid!r} not found in mailbox outbox or inbox")
        m_status = str(found_rec.get("status") or "").strip().lower()
        if clean_outcome == "done" and found_folder == "outbox" and m_status == "withdrawn":
            raise ValueError(
                f"outbox letter {rid!r} has status='withdrawn' and cannot verify a 'done' resolution"
            )
        return "mailbox", rid, {"folder": found_folder, "status": m_status}

    # rtype == "turn"
    from companion.guards.db import get_session, get_turn, open_turns_db

    target_tid = active_turn_id if (rid.lower() == "current" and active_turn_id) else rid
    con = open_turns_db(turns_db_path)
    try:
        row = get_turn(con, target_tid)
        if row is None:
            raise ValueError(f"turn {target_tid!r} does not exist in turns.sqlite")
        t_status = str(row.get("status") or "").strip().lower()
        is_active = bool(active_turn_id and target_tid == active_turn_id)
        if not is_active and t_status not in ("done", "read_no_reply"):
            raise ValueError(
                f"turn {target_tid!r} has status={t_status!r} and is neither completed nor the current turn"
            )
        sess = get_session(con, str(row.get("session_id") or ""))
        if sess is None:
            raise ValueError(f"session for turn {target_tid!r} not found on disk")
        if speaker is not None and not getattr(speaker, "is_primary", False):
            owner = str(sess.get("owner_username") or "").strip().lower()
            spk_user = str(getattr(speaker, "username", "") or "").strip().lower()
            if owner and owner != spk_user:
                raise PermissionError(
                    f"turn {target_tid!r} belongs to another account and is not accessible"
                )
        return (
            "turn",
            target_tid,
            {
                "session_id": str(row.get("session_id") or ""),
                "status": t_status,
                "is_current_turn": is_active,
            },
        )
    finally:
        con.close()


def resolve_carryover_thought(
    thought_id: str,
    *,
    outcome: str,
    note: str,
    ref_type: str = "",
    ref_id: str = "",
    carryover_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    scheduled_knocks_path: str | Path | None = None,
    mailbox_dir: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    active_turn_id: str = "",
    speaker: Any = None,
    base_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Resolve and retire an active carryover thought from a waking primary turn.

    Asymmetric falsifiability rules (`sug_2b5c633c6ce2`):
    - `done` REQUIRES a verified reference (`mailbox`, `knock`, `suggestion`, or `turn`).
    - `promoted` REQUIRES a verified open container (`thread`, `claim`, `suggestion`, or `knock`).
    - `dropped` and `superseded` REQUIRE a non-empty `note` and accept an optional verified ref.
    """
    if speaker is not None and not getattr(speaker, "is_primary", False):
        raise PermissionError(
            "resolve_carryover_thought is restricted to primary-user sessions"
        )

    target_id = (thought_id or "").strip()
    if not target_id:
        raise ValueError("resolve_carryover_thought requires 'thought_id'")

    clean_outcome = (outcome or "").strip().lower()
    if clean_outcome not in VALID_RESOLUTION_OUTCOMES:
        raise ValueError(
            f"invalid outcome {outcome!r}; expected one of {sorted(VALID_RESOLUTION_OUTCOMES)}"
        )

    clean_note = " ".join((note or "").strip().split())
    if not clean_note:
        raise ValueError(
            "resolve_carryover_thought requires a non-empty 'note' explaining the resolution"
        )
    if len(clean_note) > MAX_CARRYOVER_NOTE_CHARS:
        raise ValueError(
            f"resolution 'note' is {len(clean_note)} chars, exceeding max {MAX_CARRYOVER_NOTE_CHARS} chars"
        )

    clean_rtype = (ref_type or "").strip().lower()
    clean_rid = (ref_id or "").strip()

    if bool(clean_rtype) != bool(clean_rid):
        raise ValueError(
            "provide BOTH 'ref_type' and 'ref_id' together when supplying a reference"
        )

    if clean_outcome == "done":
        if not clean_rtype or not clean_rid:
            raise ValueError(
                "outcome='done' requires a verified reference ('ref_type' in "
                f"{sorted(DONE_REF_TYPES)} and 'ref_id')"
            )
        if clean_rtype not in DONE_REF_TYPES:
            raise ValueError(
                f"outcome='done' only accepts ref_type in {sorted(DONE_REF_TYPES)}; "
                f"got {clean_rtype!r} (use outcome='promoted' for open containers like threads/claims)"
            )
    elif clean_outcome == "promoted":
        if not clean_rtype or not clean_rid:
            raise ValueError(
                "outcome='promoted' requires an existing open container ('ref_type' in "
                f"{sorted(PROMOTED_REF_TYPES)} and 'ref_id')"
            )
        if clean_rtype not in PROMOTED_REF_TYPES:
            raise ValueError(
                f"outcome='promoted' only accepts open containers in {sorted(PROMOTED_REF_TYPES)}; "
                f"got {clean_rtype!r} (closed objects like mailbox/turn resolve as outcome='done')"
            )
    else:
        if clean_rtype and clean_rtype not in ALL_RESOLUTION_REF_TYPES:
            raise ValueError(
                f"unsupported optional ref_type {clean_rtype!r}; "
                f"expected one of {sorted(ALL_RESOLUTION_REF_TYPES)}"
            )

    items = load_carryover_items(carryover_path, data_dir=data_dir)
    target_item: dict[str, Any] | None = None
    remaining: list[dict[str, Any]] = []
    for it in items:
        if it["id"] == target_id and target_item is None:
            target_item = it
        else:
            remaining.append(it)
    if target_item is None:
        raise KeyError(f"carryover thought {target_id!r} not found on active pad")

    verified_rtype = ""
    verified_rid = ""
    ref_meta: dict[str, Any] = {}
    if clean_rtype and clean_rid:
        verified_rtype, verified_rid, ref_meta = verify_carryover_reference(
            clean_rtype,
            clean_rid,
            outcome=clean_outcome,
            library_dir=library_dir,
            suggestions_dir=suggestions_dir,
            scheduled_knocks_path=scheduled_knocks_path,
            mailbox_dir=mailbox_dir,
            turns_db_path=turns_db_path,
            active_turn_id=active_turn_id,
            speaker=speaker,
            base_dir=base_dir,
        )

    receipt = _append_carryover_archive_receipt(
        evicted_item=target_item,
        evict_reason=clean_note,
        replaced_by_id="",
        resolution_outcome=clean_outcome,
        resolution_ref_type=verified_rtype,
        resolution_ref_id=verified_rid,
        resolution_turn_id=(active_turn_id or "").strip(),
        resolved_by="waking",
        archive_dir=archive_dir,
        data_dir=data_dir,
        now_utc=now_utc,
    )
    _save_carryover_items(remaining, carryover_path=carryover_path, data_dir=data_dir)

    return {
        "ok": True,
        "status": "resolved",
        "thought_id": target_id,
        "outcome": clean_outcome,
        "note": clean_note,
        "ref_type": verified_rtype,
        "ref_id": verified_rid,
        "ref_meta": ref_meta,
        "active_count": len(remaining),
        "cap": MAX_CARRYOVER_ITEMS,
        "evicted": {
            "evicted_id": receipt["evicted_id"],
            "evicted_text": receipt["evicted_text"],
            "evict_reason": receipt["evict_reason"],
            "resolution_outcome": clean_outcome,
            "resolution_ref_type": verified_rtype,
            "resolution_ref_id": verified_rid,
            "archived_to": CARRYOVER_ARCHIVE_FILENAME,
        },
    }


RESOLVE_CARRYOVER_THOUGHT_TOOL_SCHEMA: dict[str, Any] = {
    "name": "resolve_carryover_thought",
    "description": (
        "Resolve and retire an active item from your Tier 1 Live Carryover Pad (`data/carryover.json`) "
        "into `data/archive/carryover_archive.json` with a named outcome and backward-compatible receipt. "
        "Primary sessions only; blocked on tainted turns. "
        "Does NOT create or modify the destination object—create the letter, thread, claim, suggestion, "
        "or knock with its owning tool first, then pass its verified ID here. "
        "Reference rules: `done` REQUIRES `ref_type` in ['mailbox', 'knock', 'suggestion', 'turn'] "
        "(use `ref_id='current'` or the current turn_id for an in-turn completion); "
        "`promoted` REQUIRES an existing open container (`ref_type` in ['thread', 'claim', 'suggestion', 'knock']); "
        "`dropped` and `superseded` REQUIRE a non-empty `note` with optional reference."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "thought_id": {
                "type": "string",
                "description": "Active carryover pad ID to retire (e.g. 'pad_7cfb5665').",
            },
            "outcome": {
                "type": "string",
                "enum": ["done", "promoted", "dropped", "superseded"],
                "description": "Named resolution outcome.",
            },
            "note": {
                "type": "string",
                "description": (
                    "Required non-empty concise note explaining why the item closed "
                    "(<= 600 chars; for 'dropped', state plainly why you stopped carrying it)."
                ),
            },
            "ref_type": {
                "type": "string",
                "enum": ["mailbox", "knock", "suggestion", "turn", "thread", "claim"],
                "description": (
                    "Required for 'done' (mailbox/knock/suggestion/turn) and 'promoted' "
                    "(thread/claim/suggestion/knock); optional for 'dropped'/'superseded'."
                ),
            },
            "ref_id": {
                "type": "string",
                "description": (
                    "Existing verified ID matching `ref_type` (e.g. 'out_0779af48fffc', "
                    "'thread-slug', 'people/<username>:<claim-id>', 'sug_...', 'knock_...', or turn_id/'current')."
                ),
            },
        },
        "required": ["thought_id", "outcome", "note"],
    },
}


def make_resolve_carryover_thought_tool_handler(
    *,
    speaker: Any = None,
    carryover_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    scheduled_knocks_path: str | Path | None = None,
    mailbox_dir: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    active_turn_id: str = "",
    base_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build the waking `resolve_carryover_thought` tool handler bound to entity paths."""

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        now_dt = now_fn() if now_fn is not None else dt.datetime.now(dt.timezone.utc)
        try:
            return resolve_carryover_thought(
                thought_id=str(args.get("thought_id") or ""),
                outcome=str(args.get("outcome") or ""),
                note=str(args.get("note") or ""),
                ref_type=str(args.get("ref_type") or ""),
                ref_id=str(args.get("ref_id") or ""),
                carryover_path=carryover_path,
                archive_dir=archive_dir,
                data_dir=data_dir,
                library_dir=library_dir,
                suggestions_dir=suggestions_dir,
                scheduled_knocks_path=scheduled_knocks_path,
                mailbox_dir=mailbox_dir,
                turns_db_path=turns_db_path,
                active_turn_id=active_turn_id,
                speaker=speaker,
                base_dir=base_dir,
                now_utc=now_dt,
            )
        except Exception as exc:
            return {
                "ok": False,
                "status": "error",
                "error": str(exc),
                "error_kind": classify_tool_error(exc, tool_name="resolve_carryover_thought"),
            }

    return _handler


def summarize_carryover_metrics(
    *,
    carryover_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
    data_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    recent_limit: int = 10,
) -> dict[str, Any]:
    """Compute measured carryover lifecycle metrics (zero raw carryover text prose).

    Primary diagnostic metric (`sug_2b5c633c6ce2` Morgana/Azoth consensus):
    `untouched_evictions` — entries displaced by a newer entry while `touch_count == 0`
    (measuring both idler noise and whether the waking resolve verb is being used).
    """
    now_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=dt.timezone.utc)
    else:
        now_dt = now_dt.astimezone(dt.timezone.utc)
    cutoff_30d = now_dt - dt.timedelta(days=30)

    active_items = load_carryover_items(carryover_path, data_dir=data_dir)
    entries = load_carryover_archive_entries(archive_dir=archive_dir, data_dir=data_dir)

    def _empty_bucket() -> dict[str, Any]:
        return {
            "total_events": 0,
            "waking_resolutions": 0,
            "by_resolution_outcome": {
                "done": 0,
                "promoted": 0,
                "dropped": 0,
                "superseded": 0,
            },
            "by_resolution_ref_type": {},
            "displaced_evictions": 0,
            "untouched_evictions": 0,
            "idle_drops": 0,
            "touches": 0,
            "rejected_drafts": 0,
            "by_kind": {
                "debt": 0,
                "claim": 0,
                "decision": 0,
                "test": 0,
                "unset": 0,
            },
            "kind_filled_count": 0,
            "terminal_events": 0,
            "retires_when_note_outcomes": {
                "with_note": {
                    "waking_resolutions": 0,
                    "displaced_evictions": 0,
                    "idle_drops": 0,
                },
                "without_note": {
                    "waking_resolutions": 0,
                    "displaced_evictions": 0,
                    "idle_drops": 0,
                },
            },
            "stalled_pathology": {
                "stalled_resolutions": 0,
                "stalled_evictions": 0,
                "stalled_idle_drops": 0,
            },
        }

    all_time = _empty_bucket()
    last_30d = _empty_bucket()
    touches_by_id: dict[str, int] = {}
    recent_rows: list[dict[str, Any]] = []

    for entry in entries:
        eid = str(entry.get("evicted_id") or "").strip()
        rep = str(entry.get("replaced_by_id") or "").strip()
        outcome = str(entry.get("resolution_outcome") or "").strip().lower()
        rtype = str(entry.get("resolution_ref_type") or "").strip().lower()
        rid = str(entry.get("resolution_ref_id") or "").strip()
        thought_obj = entry.get("thought") if isinstance(entry.get("thought"), dict) else {}
        item_kind_raw = str(thought_obj.get("kind") or "").strip().lower()
        item_kind = item_kind_raw if item_kind_raw in VALID_CARRYOVER_KINDS else ""
        has_retires_note = bool(str(thought_obj.get("retires_when_note") or "").strip())
        was_stalled = bool(thought_obj.get("stalled", False))
        arch_str = str(entry.get("archived_at") or "")
        arch_dt = _parse_iso_utc(arch_str)
        in_30d = bool(arch_dt is not None and arch_dt >= cutoff_30d)
        buckets = (all_time, last_30d) if in_30d else (all_time,)

        # Determine touch_count prior to this event (prefer explicit stored count, fall back to replay).
        if "touch_count" in thought_obj and thought_obj.get("touch_count") is not None:
            try:
                prior_touches = max(0, int(thought_obj.get("touch_count") or 0))
            except (TypeError, ValueError):
                prior_touches = touches_by_id.get(eid, 0)
        else:
            prior_touches = touches_by_id.get(eid, 0)

        event_kind = "idle_drop"
        untouched = False
        if outcome or str(entry.get("resolved_by") or "").strip().lower() == "waking":
            event_kind = "waking_resolution"
            for b in buckets:
                b["total_events"] += 1
                b["waking_resolutions"] += 1
                b["terminal_events"] += 1
                if outcome in b["by_resolution_outcome"]:
                    b["by_resolution_outcome"][outcome] += 1
                ref_key = rtype or "none"
                b["by_resolution_ref_type"][ref_key] = (
                    b["by_resolution_ref_type"].get(ref_key, 0) + 1
                )
                b["by_kind"][item_kind or "unset"] += 1
                if item_kind:
                    b["kind_filled_count"] += 1
                r_key = "with_note" if has_retires_note else "without_note"
                b["retires_when_note_outcomes"][r_key]["waking_resolutions"] += 1
                if was_stalled:
                    b["stalled_pathology"]["stalled_resolutions"] += 1
        elif eid and rep == eid:
            event_kind = "touch"
            touches_by_id[eid] = touches_by_id.get(eid, 0) + 1
            for b in buckets:
                b["total_events"] += 1
                b["touches"] += 1
        elif eid.startswith("pad_rej_"):
            event_kind = "rejected_draft"
            for b in buckets:
                b["total_events"] += 1
                b["rejected_drafts"] += 1
        elif rep and rep != eid:
            event_kind = "displaced_eviction"
            untouched = prior_touches == 0
            for b in buckets:
                b["total_events"] += 1
                b["displaced_evictions"] += 1
                b["terminal_events"] += 1
                if untouched:
                    b["untouched_evictions"] += 1
                b["by_kind"][item_kind or "unset"] += 1
                if item_kind:
                    b["kind_filled_count"] += 1
                r_key = "with_note" if has_retires_note else "without_note"
                b["retires_when_note_outcomes"][r_key]["displaced_evictions"] += 1
                if was_stalled:
                    b["stalled_pathology"]["stalled_evictions"] += 1
        else:
            event_kind = "idle_drop"
            for b in buckets:
                b["total_events"] += 1
                b["idle_drops"] += 1
                b["terminal_events"] += 1
                b["by_kind"][item_kind or "unset"] += 1
                if item_kind:
                    b["kind_filled_count"] += 1
                r_key = "with_note" if has_retires_note else "without_note"
                b["retires_when_note_outcomes"][r_key]["idle_drops"] += 1
                if was_stalled:
                    b["stalled_pathology"]["stalled_idle_drops"] += 1

        recent_rows.append(
            {
                "archived_at": arch_str,
                "evicted_id": eid,
                "event_kind": event_kind,
                "kind": item_kind,
                "has_retires_when_note": has_retires_note,
                "resolution_outcome": outcome,
                "resolution_ref_type": rtype,
                "resolution_ref_id": rid,
                "prior_touch_count": prior_touches,
                "untouched_eviction": untouched,
                "stalled": was_stalled,
            }
        )

    for b in (all_time, last_30d):
        term = int(b["terminal_events"])
        b["kind_filled_rate"] = round(b["kind_filled_count"] / term, 4) if term > 0 else 0.0

    eff_limit = max(1, min(50, int(recent_limit or 10)))
    return {
        "active_count": len(active_items),
        "cap": MAX_CARRYOVER_ITEMS,
        "stalled_active_count": sum(1 for it in active_items if it.get("stalled")),
        "active_kind_filled_count": sum(1 for it in active_items if str(it.get("kind") or "").strip()),
        "active_items_meta": [
            {
                "id": it["id"],
                "kind": str(it.get("kind") or ""),
                "has_retires_when_note": bool(str(it.get("retires_when_note") or "").strip()),
                "created_at_utc": it["created_at_utc"],
                "updated_at_utc": it["updated_at_utc"],
                "touch_count": int(it.get("touch_count") or 0),
                "stall_touch_count": int(it.get("stall_touch_count") or 0),
                "stalled": bool(it.get("stalled", False)),
                "has_evidence": bool(str(it.get("evidence") or "").strip()),
            }
            for it in active_items
        ],
        "all_time": all_time,
        "last_30d": last_30d,
        "recent": recent_rows[-eff_limit:],
    }


def render_carryover_pad_for_prompt(
    carryover_path: str | Path | None = None,
    *,
    data_dir: str | Path | None = None,
    include_when_empty: bool = False,
    recent_resolutions: Sequence[dict[str, Any]] = (),
) -> str:
    """Render the Tier 1 Live Carryover Pad for unconditional primary-turn or idle_thoughts context."""
    items = load_carryover_items(carryover_path, data_dir=data_dir)
    recent_list = list(recent_resolutions or ())
    if not items and not recent_list and not include_when_empty:
        return ""
    lines = [
        f"\n\n=== LIVE CARRYOVER PAD (TIER 1, CAP: {len(items)}/{MAX_CARRYOVER_ITEMS}) ===",
        "Half-formed thoughts and lingering questions carried over from your own idle thinking.",
        "Eviction rule: Capped at 3 active thoughts. Entries retire via `resolve_carryover_thought` "
        "or archive with their exact text and reason to `data/archive/carryover_archive.json` "
        "(recoverable via `search_archive`). You are under no obligation to bring these up unless they fit naturally.",
    ]
    if not items:
        lines.append("(empty)")
    else:
        for it in items:
            meta_parts = [it["id"]]
            if it.get("kind"):
                meta_parts.append(str(it["kind"]))
            meta_parts.append(it["updated_at_utc"])
            if it.get("stalled"):
                meta_parts.append("stalled")
            if it.get("source_thread_id"):
                meta_parts.append(f"thread:{it['source_thread_id']}")
            suffixes: list[str] = []
            if str(it.get("retires_when_note") or "").strip():
                suffixes.append(f"(retires when: {it['retires_when_note']})")
            if str(it.get("evidence") or "").strip():
                suffixes.append(f"(checked: {it['evidence']})")
            suffix_str = (" " + " ".join(suffixes)) if suffixes else ""
            lines.append(f"- [{' | '.join(p for p in meta_parts if p)}] {it['text']}{suffix_str}")
    if recent_list:
        folded = "; ".join(_format_resolution_entry(r) for r in recent_list)
        lines.append(f"Resolved since previous turn: {folded}")
    return "\n".join(lines)
