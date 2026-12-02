"""Mistake-gated 7-day persistent native thinking store (`sug_d754e4361c95`).

Design & Privacy Guarantees:
- Raw native thinking (`reasoning_content` / Gemini thought summaries) is saved per
  completed primary-user turn in `data/thinking/ephemeral/<turn_id>.json` with a
  strict **7-day retention window** from the turn timestamp.
- Unattached ephemeral traces older than 7 days are permanently discarded by
  `prune_expired_thinking()`.
- `attach_thinking(mistake_id, turn_ids)` copies still-in-retention turn traces into
  `data/thinking/pinned/<mistake_id>/<turn_id>.json`, exempting them permanently from
  the 7-day expiration sweep.
- `read_thinking(mistake_id, turn_id?)` **structurally requires** an existing
  `mistake_id` in `data/library/mistakes.json` and reads ONLY from
  `data/thinking/pinned/<mistake_id>/`. There is NO retrieval path by bare `turn_id`
  or `session_id`, and `data/thinking` is hard-denied in `scaffold_read.py`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from companion.config import get_data_dir
from companion.memory.library import load_library_block

THINKING_RETENTION_DAYS: int = 7
THINKING_RETENTION_SECONDS: float = float(THINKING_RETENTION_DAYS * 86400)
_MAX_CHARS_PER_ROUND: int = 32_000
_SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9_-]{0,80}$")


def resolve_thinking_dir(thinking_dir: str | Path | None = None) -> Path:
    if thinking_dir is not None:
        return Path(thinking_dir)
    return get_data_dir() / "thinking"


def _ephemeral_dir(thinking_dir: str | Path | None = None) -> Path:
    return resolve_thinking_dir(thinking_dir) / "ephemeral"


def _pinned_dir(mistake_id: str, thinking_dir: str | Path | None = None) -> Path:
    return resolve_thinking_dir(thinking_dir) / "pinned" / mistake_id


def _now_dt(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _validate_safe_id(raw: str, *, field_name: str) -> str:
    clean = str(raw or "").strip()
    if not _SAFE_ID_RE.fullmatch(clean):
        raise ValueError(f"invalid {field_name}: {raw!r}")
    return clean


def _require_mistake_exists(
    mistake_id: str,
    *,
    library_dir: str | Path | None = None,
) -> str:
    mid = _validate_safe_id(mistake_id, field_name="mistake_id")
    blk = load_library_block("mistakes", library_dir=library_dir)
    if blk is None or not any(c.id == mid for c in blk.claims):
        raise KeyError(
            f"mistake_id {mid!r} does not exist in active mistakes.json; "
            "thinking can only be attached to or read through an existing mistake record"
        )
    return mid


def prune_expired_thinking(
    *,
    thinking_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> int:
    """Permanently delete unattached ephemeral thinking files older than 7 days."""
    eph = _ephemeral_dir(thinking_dir)
    if not eph.is_dir():
        return 0
    now_ts = _now_dt(now_utc).timestamp() if now_utc is not None else time.time()
    cutoff = now_ts - THINKING_RETENTION_SECONDS
    removed = 0
    for path in sorted(eph.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            created_at = float(raw.get("created_at") or 0.0) if isinstance(raw, dict) else 0.0
        except (OSError, ValueError, TypeError):
            created_at = 0.0
        if created_at <= 0.0:
            try:
                created_at = path.stat().st_mtime
            except OSError:
                continue
        if created_at < cutoff:
            try:
                path.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
    return removed


def save_ephemeral_thinking(
    *,
    turn_id: str,
    session_id: str,
    chip_id: str,
    model: str,
    turn_mode: str = "chat",
    rounds: Sequence[dict[str, Any]],
    is_summary: bool = False,
    created_at: float | None = None,
    created_at_utc: str = "",
    thinking_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> Path | None:
    """Persist a completed primary-user turn's native thinking for 7 days."""
    tid = _validate_safe_id(turn_id, field_name="turn_id")
    clean_rounds: list[dict[str, Any]] = []
    total_chars = 0
    for item in rounds:
        if not isinstance(item, dict):
            continue
        raw_text = str(item.get("text") or "").strip()
        if not raw_text:
            continue
        clipped = raw_text[:_MAX_CHARS_PER_ROUND]
        r_idx = int(item.get("round_index", len(clean_rounds)))
        clean_rounds.append(
            {
                "round_index": r_idx,
                "round_number": int(item.get("round_number", r_idx + 1)),
                "text": clipped,
            }
        )
        total_chars += len(clipped)

    if not clean_rounds:
        return None

    ts_dt = _now_dt(now_utc)
    eff_created = float(created_at) if created_at is not None else ts_dt.timestamp()
    eff_iso = created_at_utc.strip() or dt.datetime.fromtimestamp(
        eff_created, tz=dt.timezone.utc
    ).strftime("%Y-%m-%dT%H:%M:%SZ")

    payload: dict[str, Any] = {
        "turn_id": tid,
        "session_id": str(session_id or ""),
        "chip_id": str(chip_id or ""),
        "model": str(model or ""),
        "turn_mode": str(turn_mode or "chat"),
        "is_summary": bool(is_summary),
        "created_at": eff_created,
        "created_at_utc": eff_iso,
        "total_chars": total_chars,
        "rounds": clean_rounds,
    }
    target = _ephemeral_dir(thinking_dir) / f"{tid}.json"
    _atomic_write_json(target, payload)
    prune_expired_thinking(thinking_dir=thinking_dir, now_utc=ts_dt)
    return target


def attach_thinking(
    mistake_id: str,
    turn_ids: Sequence[str] | str,
    *,
    thinking_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Pin one or more turns' native thinking permanently to an existing `mistake_id`."""
    mid = _require_mistake_exists(mistake_id, library_dir=library_dir)
    raw_list = [turn_ids] if isinstance(turn_ids, str) else list(turn_ids or ())
    clean_ids: list[str] = []
    for raw_tid in raw_list:
        tid = _validate_safe_id(str(raw_tid or ""), field_name="turn_id")
        if tid not in clean_ids:
            clean_ids.append(tid)
    if not clean_ids:
        raise ValueError("attach_thinking requires at least one turn_id")

    ts_dt = _now_dt(now_utc)
    prune_expired_thinking(thinking_dir=thinking_dir, now_utc=ts_dt)

    pin_dir = _pinned_dir(mid, thinking_dir)
    eph_dir = _ephemeral_dir(thinking_dir)
    attached: list[str] = []
    already_attached: list[str] = []
    missing_or_expired: list[str] = []

    for tid in clean_ids:
        pinned_path = pin_dir / f"{tid}.json"
        if pinned_path.is_file():
            already_attached.append(tid)
            continue
        eph_path = eph_dir / f"{tid}.json"
        if not eph_path.is_file():
            missing_or_expired.append(tid)
            continue
        try:
            rec = json.loads(eph_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            missing_or_expired.append(tid)
            continue
        if not isinstance(rec, dict):
            missing_or_expired.append(tid)
            continue
        pinned_rec = {
            **rec,
            "attached_to_mistake_id": mid,
            "attached_at_utc": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        _atomic_write_json(pinned_path, pinned_rec)
        attached.append(tid)

    return {
        "status": "ok" if (attached or already_attached) else "not_found",
        "mistake_id": mid,
        "attached": attached,
        "already_attached": already_attached,
        "missing_or_expired": missing_or_expired,
    }


def read_thinking(
    mistake_id: str,
    turn_id: str | None = None,
    *,
    thinking_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Retrieve native thinking ONLY through an existing `mistake_id` (zero bare turn/session path)."""
    mid = _require_mistake_exists(mistake_id, library_dir=library_dir)
    pin_dir = _pinned_dir(mid, thinking_dir)

    if turn_id is not None and str(turn_id).strip():
        tid = _validate_safe_id(str(turn_id), field_name="turn_id")
        target = pin_dir / f"{tid}.json"
        if not target.is_file():
            return {
                "status": "not_found",
                "found": False,
                "mistake_id": mid,
                "turn_id": tid,
                "artifacts": [],
            }
        rec = json.loads(target.read_text(encoding="utf-8"))
        return {
            "status": "ok",
            "found": True,
            "mistake_id": mid,
            "turn_id": tid,
            "artifacts": [rec],
        }

    artifacts: list[dict[str, Any]] = []
    if pin_dir.is_dir():
        for path in sorted(pin_dir.glob("*.json")):
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if isinstance(rec, dict):
                artifacts.append(rec)
    artifacts.sort(key=lambda r: float(r.get("created_at") or 0.0))
    return {
        "status": "ok" if artifacts else "not_found",
        "found": bool(artifacts),
        "mistake_id": mid,
        "count": len(artifacts),
        "artifacts": artifacts,
    }


ATTACH_THINKING_TOOL_SCHEMA: dict[str, Any] = {
    "name": "attach_thinking",
    "description": (
        "Pin one or more recent turns' raw native thinking traces (within the 7-day retention window) "
        "permanently onto an existing mistake record in mistakes.json so they survive expiration."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "mistake_id": {
                "type": "string",
                "description": "Existing mistake ID in mistakes.json (e.g. 'mistake-clock-guess').",
            },
            "turn_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "One or more turn_id values (from the 7-day retention window) to attach.",
            },
        },
        "required": ["mistake_id", "turn_ids"],
    },
}

READ_THINKING_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_thinking",
    "description": (
        "Read raw native thinking traces ONLY when already attached to an existing mistake record "
        "(requires mistake_id; never retrieves unattached turns or sessions)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "mistake_id": {
                "type": "string",
                "description": "Required existing mistake ID in mistakes.json.",
            },
            "turn_id": {
                "type": "string",
                "description": "Optional specific attached turn_id to inspect.",
            },
        },
        "required": ["mistake_id"],
    },
}


def make_thinking_tool_handlers(
    *,
    is_primary: bool = True,
    thinking_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Build primary-only `attach_thinking` and `read_thinking` handlers (hard-refusing guests)."""

    def _attach(args: dict[str, Any]) -> dict[str, Any]:
        if not is_primary:
            return {
                "status": "refused",
                "error": "attach_thinking is not accessible in guest sessions",
                "error_kind": "semantic_refusal",
            }
        try:
            raw_turns = args.get("turn_ids")
            if raw_turns is None and args.get("turn_id"):
                raw_turns = [str(args.get("turn_id"))]
            return attach_thinking(
                str(args.get("mistake_id") or ""),
                raw_turns or (),
                thinking_dir=thinking_dir,
                library_dir=library_dir,
                now_utc=now_fn() if now_fn is not None else None,
            )
        except (KeyError, ValueError) as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "semantic_refusal"}

    def _read(args: dict[str, Any]) -> dict[str, Any]:
        if not is_primary:
            return {
                "status": "refused",
                "error": "read_thinking is not accessible in guest sessions",
                "error_kind": "semantic_refusal",
            }
        try:
            tid = str(args.get("turn_id") or "").strip() or None
            return read_thinking(
                str(args.get("mistake_id") or ""),
                turn_id=tid,
                thinking_dir=thinking_dir,
                library_dir=library_dir,
            )
        except (KeyError, ValueError) as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "semantic_refusal"}

    return {
        "attach_thinking": _attach,
        "read_thinking": _read,
    }
