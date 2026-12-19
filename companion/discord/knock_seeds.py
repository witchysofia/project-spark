"""Resident-authored proactive knock seed store (`data/discord/knock_seeds.json`).

Invariants:
- Strictly scoped per entity (`discord_dir`) and per `channel_id`.
- Every seed carries explicit provenance (`resident_authored`), `created_at`, `expires_at`,
  `channel_id`, and `consumed_at` / `dropped_at`.
- NEVER manufactures seeds from timers or room context.
- Metadata logs record `seed_id`, `text_sha256_prefix`, `channel_id`, `provenance`, and
  timestamps only — ZERO seed body prose.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import time
import uuid
from pathlib import Path
from typing import Any

from companion.discord.state import DoorwayMetadataLog, resolve_discord_data_dir

_CHANNEL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SEED_ID_RE = re.compile(r"^seed_[a-f0-9]{10,24}$")
KNOCK_SEEDS_FILENAME = "knock_seeds.json"
DEFAULT_SEED_TTL_SECONDS = 7 * 86400.0  # 7 days
MAX_SEED_TTL_SECONDS = 30 * 86400.0


def _ts_to_iso(ts: float | None) -> str:
    if not ts or ts <= 0:
        return ""
    return dt.datetime.fromtimestamp(float(ts), tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256_prefix(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _validate_channel_id(channel_id: str) -> str:
    cid = str(channel_id or "").strip()
    if not cid or not _CHANNEL_ID_RE.fullmatch(cid) or ".." in cid:
        raise ValueError(f"invalid channel_id for knock seed: {channel_id!r}")
    return cid


def resolve_knock_seeds_path(discord_dir: str | Path | None = None) -> Path:
    return resolve_discord_data_dir(discord_dir).resolve() / KNOCK_SEEDS_FILENAME


def _load_raw_store(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"version": 1, "seeds": []}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": 1, "seeds": [], "corrupt": True}
    if not isinstance(raw, dict) or not isinstance(raw.get("seeds"), list):
        return {"version": 1, "seeds": [], "corrupt": True}
    return {"version": 1, "seeds": [dict(s) for s in raw["seeds"] if isinstance(s, dict)]}


def _save_raw_store(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _is_active_seed(seed: dict[str, Any], stamp: float) -> bool:
    if seed.get("consumed_at") or seed.get("dropped_at"):
        return False
    exp = float(seed.get("expires_at") or 0.0)
    if exp > 0 and stamp >= exp:
        return False
    return bool(str(seed.get("text") or "").strip())


def park_knock_seed(
    channel_id: str,
    text: str,
    *,
    author: str = "resident",
    ttl_seconds: float | None = None,
    max_per_channel: int = 10,
    max_chars: int = 500,
    discord_dir: str | Path | None = None,
    metadata_log: DoorwayMetadataLog | None = None,
    ts: float | None = None,
) -> dict[str, Any]:
    """Park a resident-authored knock seed for future proactive wake use."""
    cid = _validate_channel_id(channel_id)
    cleaned = str(text or "").strip()
    if not cleaned:
        raise ValueError("knock seed text cannot be empty")
    if len(cleaned) > max_chars:
        raise ValueError(f"knock seed exceeds max length ({len(cleaned)} > {max_chars} chars)")
    stamp = ts if ts is not None else time.time()
    ttl = DEFAULT_SEED_TTL_SECONDS if ttl_seconds is None else float(ttl_seconds)
    ttl = max(300.0, min(ttl, MAX_SEED_TTL_SECONDS))
    path = resolve_knock_seeds_path(discord_dir)
    store = _load_raw_store(path)
    if store.get("corrupt"):
        raise RuntimeError("knock_seeds.json is corrupt; refusing to overwrite")

    active_for_ch = [
        s for s in store["seeds"]
        if str(s.get("channel_id") or "") == cid and _is_active_seed(s, stamp)
    ]
    if len(active_for_ch) >= max(1, int(max_per_channel)):
        raise ValueError(f"channel {cid} already has max active knock seeds ({max_per_channel})")

    seed_id = f"seed_{uuid.uuid4().hex[:12]}"
    digest = _sha256_prefix(cleaned)
    expires_at = stamp + ttl
    record: dict[str, Any] = {
        "seed_id": seed_id,
        "channel_id": cid,
        "provenance": "resident_authored",
        "author": str(author or "resident").strip()[:64],
        "text": cleaned,
        "text_sha256_prefix": digest,
        "created_at": stamp,
        "created_at_utc": _ts_to_iso(stamp),
        "expires_at": expires_at,
        "expires_at_utc": _ts_to_iso(expires_at),
        "consumed_at": None,
        "consumed_at_utc": "",
        "dropped_at": None,
        "dropped_at_utc": "",
    }
    store["seeds"].append(record)
    # Keep historical entries bounded.
    if len(store["seeds"]) > 200:
        store["seeds"] = store["seeds"][-200:]
    _save_raw_store(path, store)

    if metadata_log is not None:
        metadata_log.write(
            "knock_seed_parked",
            seed_id=seed_id,
            channel_id=cid,
            provenance="resident_authored",
            author=record["author"],
            text_sha256_prefix=digest,
            chars=len(cleaned),
            expires_at_utc=record["expires_at_utc"],
        )
    return {
        "ok": True,
        "seed_id": seed_id,
        "channel_id": cid,
        "provenance": "resident_authored",
        "text_sha256_prefix": digest,
        "created_at_utc": record["created_at_utc"],
        "expires_at_utc": record["expires_at_utc"],
    }


def list_knock_seeds(
    channel_id: str | None = None,
    *,
    include_inactive: bool = False,
    discord_dir: str | Path | None = None,
    ts: float | None = None,
) -> list[dict[str, Any]]:
    stamp = ts if ts is not None else time.time()
    cid = _validate_channel_id(channel_id) if channel_id else ""
    path = resolve_knock_seeds_path(discord_dir)
    store = _load_raw_store(path)
    out: list[dict[str, Any]] = []
    for s in store.get("seeds") or []:
        if cid and str(s.get("channel_id") or "") != cid:
            continue
        active = _is_active_seed(s, stamp)
        if not include_inactive and not active:
            continue
        expired = (not s.get("consumed_at") and not s.get("dropped_at") and float(s.get("expires_at") or 0.0) > 0 and stamp >= float(s.get("expires_at") or 0.0))
        out.append({**s, "active": active, "expired": expired})
    return out


def drop_knock_seed(
    seed_id: str,
    *,
    channel_id: str | None = None,
    actor: str = "resident",
    discord_dir: str | Path | None = None,
    metadata_log: DoorwayMetadataLog | None = None,
    ts: float | None = None,
) -> dict[str, Any]:
    sid = str(seed_id or "").strip()
    if not sid or not _SEED_ID_RE.fullmatch(sid):
        raise ValueError(f"invalid seed_id: {seed_id!r}")
    stamp = ts if ts is not None else time.time()
    cid_filter = _validate_channel_id(channel_id) if channel_id else ""
    path = resolve_knock_seeds_path(discord_dir)
    store = _load_raw_store(path)
    if store.get("corrupt"):
        return {"ok": False, "error": "knock_seeds_corrupt"}
    for s in store["seeds"]:
        if str(s.get("seed_id") or "") != sid:
            continue
        if cid_filter and str(s.get("channel_id") or "") != cid_filter:
            return {"ok": False, "error": "channel_mismatch"}
        if s.get("consumed_at"):
            return {"ok": False, "error": "already_consumed"}
        if s.get("dropped_at"):
            return {"ok": False, "error": "already_dropped"}
        s["dropped_at"] = stamp
        s["dropped_at_utc"] = _ts_to_iso(stamp)
        _save_raw_store(path, store)
        if metadata_log is not None:
            metadata_log.write(
                "knock_seed_dropped",
                seed_id=sid,
                channel_id=str(s.get("channel_id") or ""),
                actor=str(actor or "resident").strip()[:64],
                text_sha256_prefix=str(s.get("text_sha256_prefix") or ""),
            )
        return {"ok": True, "seed_id": sid, "channel_id": str(s.get("channel_id") or ""), "dropped_at_utc": s["dropped_at_utc"]}
    return {"ok": False, "error": "not_found"}


def consume_oldest_knock_seed(
    channel_id: str,
    *,
    discord_dir: str | Path | None = None,
    metadata_log: DoorwayMetadataLog | None = None,
    ts: float | None = None,
) -> dict[str, Any] | None:
    """Atomically consume the oldest valid non-expired seed for `channel_id`, or return `None`."""
    cid = _validate_channel_id(channel_id)
    stamp = ts if ts is not None else time.time()
    path = resolve_knock_seeds_path(discord_dir)
    store = _load_raw_store(path)
    if store.get("corrupt"):
        return None
    candidates = [
        s for s in store["seeds"]
        if str(s.get("channel_id") or "") == cid and _is_active_seed(s, stamp)
    ]
    if not candidates:
        return None
    candidates.sort(key=lambda item: float(item.get("created_at") or 0.0))
    chosen = candidates[0]
    chosen["consumed_at"] = stamp
    chosen["consumed_at_utc"] = _ts_to_iso(stamp)
    _save_raw_store(path, store)
    if metadata_log is not None:
        metadata_log.write(
            "knock_seed_consumed",
            seed_id=str(chosen.get("seed_id") or ""),
            channel_id=cid,
            provenance=str(chosen.get("provenance") or "resident_authored"),
            text_sha256_prefix=str(chosen.get("text_sha256_prefix") or ""),
        )
    return dict(chosen)
