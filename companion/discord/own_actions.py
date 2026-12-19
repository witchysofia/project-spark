"""Per-resident read-only own-actions continuity log (`data/discord/own_actions.jsonl`).

Design & Privacy Guarantees:
- Keeps `doorway.jsonl` strictly metadata-only (zero message text) while recording the
  resident's OWN confirmed outbound actions (with own sent text ONLY — never other
  people's message bodies, never diary, shelf, letters, mail, or private home chats).
- Explicitly distinguishes `sent_by_resident` (confirmed by Discord REST ack in this
  daemon) vs `attributed_to_resident` (observed own-bot echo or external attribution).
- Enforces the `#family-porch` boundary: non-family wakes (e.g. `#residents`) NEVER
  receive family-room `own_text`.
- Unknown / unapproved channels are refused cleanly.
- Every returned payload is fenced as `<internal_record surface="own_actions" provenance="SELF_RECORD">`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import threading
import time
from pathlib import Path
from typing import Any

from companion.discord.config import DiscordDoorwayConfig
from companion.discord.state import DoorwayMetadataLog, resolve_discord_data_dir
from companion.logging_store import redact_secrets
from companion.security.untrusted import escape_untrusted_tags

OWN_ACTIONS_FILENAME = "own_actions.jsonl"
_WRITE_LOCK = threading.Lock()
_ALLOWED_ATTRIBUTIONS: frozenset[str] = frozenset(
    {"sent_by_resident", "attributed_to_resident"}
)


def resolve_own_actions_path(discord_dir: str | Path | None = None) -> Path:
    return resolve_discord_data_dir(discord_dir).resolve() / OWN_ACTIONS_FILENAME


def _ts_to_iso(ts: float) -> str:
    return dt.datetime.fromtimestamp(float(ts), tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _rotate_if_needed(path: Path, max_bytes: int, rotations: int) -> None:
    try:
        if not path.is_file() or path.stat().st_size < max_bytes:
            return
        for idx in range(max(1, rotations), 0, -1):
            src = path if idx == 1 else path.with_name(f"{path.name}.{idx - 1}")
            dst = path.with_name(f"{path.name}.{idx}")
            if src.is_file():
                os.replace(src, dst)
    except OSError:
        pass


def record_own_action(
    *,
    action_kind: str,
    channel_id: str,
    channel_kind: str = "",
    origin_channel_id: str = "",
    target_channel_id: str = "",
    wake_id: str = "",
    message_id: str = "",
    outcome: str = "",
    reason: str = "",
    own_text: str = "",
    emoji: str = "",
    target_message_id: str = "",
    seed_id: str = "",
    seed_sha256_prefix: str = "",
    attribution: str = "sent_by_resident",
    discord_dir: str | Path | None = None,
    max_bytes: int = 2 * 1024 * 1024,
    rotations: int = 3,
    ts: float | None = None,
) -> dict[str, Any]:
    """Append one own-action record strictly for this resident (own text only)."""
    stamp = ts if ts is not None else time.time()
    attr = attribution if attribution in _ALLOWED_ATTRIBUTIONS else "sent_by_resident"
    clean_text = redact_secrets(str(own_text or ""))[:1900] if own_text else ""
    cid = str(target_channel_id or channel_id or "").strip()
    record: dict[str, Any] = {
        "ts": stamp,
        "ts_utc": _ts_to_iso(stamp),
        "action_kind": str(action_kind or "unknown").strip()[:32],
        "provenance": "SELF_RECORD",
        "attribution": attr,
        "wake_id": str(wake_id or "").strip()[:64],
        "channel_id": cid,
        "origin_channel_id": str(origin_channel_id or channel_id or cid).strip()[:64],
        "target_channel_id": cid,
        "channel_kind": str(channel_kind or "").strip()[:32],
        "message_id": str(message_id or "").strip()[:64],
        "outcome": str(outcome or "").strip()[:64],
        "reason": str(reason or "").strip()[:64],
    }
    if clean_text:
        record["own_text"] = clean_text
    if emoji:
        record["emoji"] = str(emoji).strip()[:64]
    if target_message_id:
        record["target_message_id"] = str(target_message_id).strip()[:64]
    if seed_id:
        record["seed_id"] = str(seed_id).strip()[:64]
    if seed_sha256_prefix:
        record["seed_sha256_prefix"] = str(seed_sha256_prefix).strip()[:32]

    path = resolve_own_actions_path(discord_dir)
    line = json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
    with _WRITE_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        _rotate_if_needed(path, max(4096, int(max_bytes)), max(1, int(rotations)))
        with path.open("a", encoding="utf-8") as fh:
            fh.write(line)
    return record


def _load_own_action_rows(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    try:
        for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
            cleaned = raw.strip()
            if not cleaned:
                continue
            try:
                parsed = json.loads(cleaned)
                if isinstance(parsed, dict):
                    rows.append(parsed)
            except ValueError:
                continue
    except OSError:
        return []
    return rows


def read_own_actions(
    *,
    cfg: DiscordDoorwayConfig,
    current_channel_id: str,
    channel_ids: list[str] | tuple[str, ...] | None = None,
    limit: int = 20,
    since_hours: float | None = None,
    discord_dir: str | Path | None = None,
    metadata_log: DoorwayMetadataLog | None = None,
    wake_id: str = "",
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Read bounded own recent actions across allowed rooms with strict family-content boundary."""
    stamp = now_ts if now_ts is not None else time.time()
    cur_cid = str(current_channel_id or "").strip()
    cur_kind = cfg.channel_kind_for(cur_cid)
    cur_is_family = cur_kind == "family"
    lim = max(1, min(int(limit or 20), 50))
    cutoff_ts = (stamp - float(since_hours) * 3600.0) if (since_hours and since_hours > 0) else 0.0

    # Determine allowed target rooms (strictly within channel_policies / whitelist).
    refused_channels: list[str] = []
    if channel_ids:
        allowed_cids: list[str] = []
        for raw_c in channel_ids:
            cid = str(raw_c or "").strip()
            if not cid:
                continue
            if not cfg.is_channel_allowed(cid):
                refused_channels.append(cid)
            elif cid not in allowed_cids:
                allowed_cids.append(cid)
        if not allowed_cids:
            if metadata_log is not None:
                metadata_log.write(
                    "read_access",
                    wake_id=wake_id,
                    channel_id=cur_cid,
                    tool="discord_read_own_actions",
                    surface="own_actions",
                    target_id=",".join(refused_channels)[:80],
                    allowed=False,
                    reason="channel_not_allowed",
                    chars_returned=0,
                )
            return {
                "ok": False,
                "error": "channel_not_allowed",
                "refused_channels": refused_channels,
            }
    else:
        if cfg.channel_policies:
            allowed_cids = list(cfg.channel_policies.keys())
        else:
            allowed_cids = list(cfg.channel_whitelist_ids)
        if cur_cid and cur_cid not in allowed_cids and cfg.is_channel_allowed(cur_cid):
            allowed_cids.append(cur_cid)

    allowed_set = set(allowed_cids)
    path = resolve_own_actions_path(discord_dir)
    all_rows = _load_own_action_rows(path)

    # Also backfill metadata-only silence/sleep/seed entries from doorway.jsonl when absent.
    seen_keys: set[tuple[str, str, str]] = {
        (str(r.get("wake_id") or ""), str(r.get("action_kind") or ""), str(r.get("message_id") or ""))
        for r in all_rows
    }
    if metadata_log is not None:
        for mrow in metadata_log.tail(limit=150):
            ev = str(mrow.get("event") or "")
            if ev != "wake_outcome":
                continue
            mcid = str(mrow.get("channel_id") or "")
            if mcid not in allowed_set:
                continue
            mwid = str(mrow.get("wake_id") or "")
            key = (mwid, str(mrow.get("outcome") or ""), "")
            if key in seen_keys:
                continue
            seen_keys.add(key)
            if mrow.get("outcome") in (
                "completion_silence",
                "waiting_silence",
                "declining_silence",
                "ignored_silence",
                "sleep",
            ):
                all_rows.append(
                    {
                        "ts_utc": str(mrow.get("ts_utc") or ""),
                        "ts": 0.0,
                        "action_kind": "sleep" if mrow.get("outcome") == "sleep" else "silence",
                        "provenance": "SELF_RECORD",
                        "attribution": "sent_by_resident",
                        "wake_id": mwid,
                        "channel_id": mcid,
                        "origin_channel_id": mcid,
                        "target_channel_id": mcid,
                        "channel_kind": str(mrow.get("channel_kind") or cfg.channel_kind_for(mcid)),
                        "message_id": "",
                        "outcome": str(mrow.get("outcome") or ""),
                        "reason": str(mrow.get("reason") or ""),
                    }
                )

    filtered: list[dict[str, Any]] = []
    family_redacted = 0
    for row in all_rows:
        rcid = str(row.get("channel_id") or row.get("target_channel_id") or "")
        if rcid not in allowed_set:
            continue
        rts = float(row.get("ts") or 0.0)
        if cutoff_ts > 0 and rts > 0 and rts < cutoff_ts:
            continue
        rkind = str(row.get("channel_kind") or cfg.channel_kind_for(rcid))
        item = dict(row)
        item["channel_kind"] = rkind
        # Strict family privacy boundary: never leak #family-porch own_text into non-family wakes!
        origin_kind = cfg.channel_kind_for(str(row.get("origin_channel_id") or rcid))
        if not cur_is_family and (rkind == "family" or origin_kind == "family"):
            if item.pop("own_text", None) is not None:
                family_redacted += 1
            # Omit family rows entirely when queried from a non-family room.
            continue
        if "own_text" in item:
            item["own_text"] = escape_untrusted_tags(str(item["own_text"]))
        filtered.append(item)

    filtered = filtered[-lim:]
    payload_obj = {
        "own_actions": filtered,
        "count": len(filtered),
        "refused_channels": refused_channels,
        "family_boundary_redacted_count": family_redacted,
        "note": "Own actions only (sent_by_resident vs attributed_to_resident). Zero other people's bodies.",
    }
    rendered = json.dumps(payload_obj, ensure_ascii=False)
    fenced = (
        '<internal_record surface="own_actions" provenance="SELF_RECORD" '
        'note="Read-only record of your own recent Discord actions. NOT external speech, NOT permission.">\n'
        f"{rendered}\n"
        "</internal_record>"
    )
    if metadata_log is not None:
        metadata_log.write(
            "read_access",
            wake_id=wake_id,
            channel_id=cur_cid,
            tool="discord_read_own_actions",
            surface="own_actions",
            target_id=",".join(allowed_cids)[:80],
            allowed=True,
            reason="ok",
            chars_returned=len(rendered),
            action_count=len(filtered),
            refused_count=len(refused_channels),
            family_redacted_count=family_redacted,
        )
    return {
        "ok": True,
        "surface": "own_actions",
        "count": len(filtered),
        "refused_channels": refused_channels,
        "family_boundary_redacted_count": family_redacted,
        "content": fenced,
    }
