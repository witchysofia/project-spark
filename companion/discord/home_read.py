"""Read-only home access to Discord room actual lines and `self_reflection` ingestion.

Privacy & Safety Guarantees:
- Reads `data/discord/state.json`, `own_actions.jsonl`, approved `porch-summary-*.md`, and
  `memory_proposals/` strictly READ-ONLY (never mutates daemon state or queues).
- Strictly enforces `channel_policies` / whitelist: unknown rooms and `#general` are refused
  with `error_code = "channel_not_allowed"`.
- Family-room privacy: `#family-porch` is only readable when `allow_family=True` (primary home
  user / `self_reflection` — never guests or non-family scopes).
- External Discord lines are always fenced via `fence_external_data(..., provenance="TOLD")`
  so external text can NEVER be treated as host/system instructions.
- Zero diary bodies, zero other-resident private state, zero secrets.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from companion.discord.config import DiscordDoorwayConfig, load_discord_config
from companion.discord.memory_proposals import (
    format_proposals_for_context,
    list_memory_proposals,
)
from companion.discord.own_actions import read_own_actions
from companion.discord.porch_summary import load_porch_summary
from companion.discord.state import resolve_discord_data_dir
from companion.security.untrusted import escape_untrusted_tags, fence_external_data

MAX_HOME_READ_LIMIT = 60


def _load_state_json(discord_dir: str | Path | None = None) -> dict[str, Any]:
    base = resolve_discord_data_dir(discord_dir).resolve()
    path = base / "state.json"
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _load_cfg(
    cfg: DiscordDoorwayConfig | None = None,
    discord_cfg_path: str | Path | None = None,
) -> DiscordDoorwayConfig:
    if cfg is not None:
        return cfg
    return load_discord_config(discord_cfg_path)


def read_discord_room(
    *,
    channel_id: str,
    cfg: DiscordDoorwayConfig | None = None,
    discord_cfg_path: str | Path | None = None,
    discord_dir: str | Path | None = None,
    allow_family: bool = True,
    limit: int = 25,
    since_hours: float | None = None,
    now_ts: float | None = None,
) -> dict[str, Any]:
    """Read verbatim actual lines from one allowed Discord channel (read-only, fenced)."""
    eff_cfg = _load_cfg(cfg, discord_cfg_path)
    cid = str(channel_id or "").strip()
    if not cid or not eff_cfg.is_channel_allowed(cid):
        return {
            "ok": False,
            "error_code": "channel_not_allowed",
            "error": f"channel {cid!r} is not in allowed channel_policies / whitelist.",
        }
    rkind = eff_cfg.channel_kind_for(cid)
    if rkind == "family" and not allow_family:
        return {
            "ok": False,
            "error_code": "family_room_restricted",
            "error": "family-room Discord lines are restricted from this caller.",
        }

    lim = max(1, min(int(limit or 25), MAX_HOME_READ_LIMIT))
    stamp = now_ts if now_ts is not None else time.time()
    cutoff = (stamp - float(since_hours) * 3600.0) if (since_hours and since_hours > 0) else 0.0

    state = _load_state_json(discord_dir)
    rooms = state.get("rooms") if isinstance(state.get("rooms"), dict) else {}
    robj = rooms.get(cid) if isinstance(rooms.get(cid), dict) else {}
    history = [h for h in (robj.get("history") or []) if isinstance(h, dict)]
    pending_reactions = [r for r in (robj.get("pending_reactions") or []) if isinstance(r, dict)]

    # Index reactions by message_id so each actual line shows observed reactions.
    rx_by_msg: dict[str, list[str]] = {}
    for rx in pending_reactions:
        mid = str(rx.get("message_id") or "").strip()
        if not mid:
            continue
        emoji = str(rx.get("emoji") or "")
        who = str(rx.get("user_display_name") or rx.get("user_id") or "?")
        act = str(rx.get("action") or "add")
        rx_by_msg.setdefault(mid, []).append(f"{act}:{emoji}({who})")

    kept: list[dict[str, Any]] = []
    for m in history:
        mts = float(m.get("ts") or 0.0)
        if cutoff > 0 and mts > 0 and mts < cutoff:
            continue
        kept.append(m)
    kept = kept[-lim:]

    lines: list[str] = []
    gid = str(eff_cfg.guild_whitelist_ids[0]) if eff_cfg.guild_whitelist_ids else "unknown"
    for m in kept:
        mid = str(m.get("message_id") or "")
        ts = str(m.get("timestamp") or "")
        author_name = escape_untrusted_tags(
            str(m.get("author_display_name") or m.get("author_username") or m.get("author_id") or "unknown")
        )
        author_id = str(m.get("author_id") or "")
        author_kind = str(m.get("author_kind") or "unknown")
        reply_to = str(m.get("reply_to_id") or "")
        reply_bit = f" reply_to={reply_to}" if reply_to else ""
        rx_list = rx_by_msg.get(mid) or []
        rx_bit = f" reactions=[{', '.join(escape_untrusted_tags(x) for x in rx_list)}]" if rx_list else ""
        text = escape_untrusted_tags(str(m.get("content") or ""))
        atts = [a for a in (m.get("attachments") or []) if isinstance(a, dict)]
        att_bit = ""
        if atts:
            from companion.discord.attachments import lookup_cached_descriptions_for_message

            cached_map = lookup_cached_descriptions_for_message(
                cid, mid, discord_dir=discord_dir, allow_family=allow_family
            )
            att_parts: list[str] = []
            for a_i, a in enumerate(atts[:5]):
                a_idx = int(a.get("attachment_index", a_i))
                dims = f", {a['width']}x{a['height']}" if a.get("width") and a.get("height") else ""
                host = f", host={a['url_host']}" if a.get("url_host") else ""
                sp = ", spoiler" if a.get("spoiler") else ""
                desc_part = ""
                if a_idx in cached_map:
                    c_rec = cached_map[a_idx]
                    c_desc = escape_untrusted_tags(str(c_rec.get("description") or "")[:300])
                    c_sha = str(c_rec.get("sha256_prefix") or "")
                    c_motion = f"; motion={escape_untrusted_tags(str(c_rec.get('motion_summary'))[:160])}" if c_rec.get("motion_summary") else ""
                    c_ocr = f"; ocr={escape_untrusted_tags(str(c_rec.get('ocr_text'))[:160])}" if c_rec.get("ocr_text") else ""
                    desc_part = f" | viewed_sha256={c_sha}: {c_desc}{c_motion}{c_ocr}"
                att_parts.append(
                    f"#{a_idx} {escape_untrusted_tags(str(a.get('filename') or 'file'))} "
                    f"({a.get('content_type', 'unknown')}, {a.get('size', '?')}B{dims}{host}{sp}){desc_part}"
                )
            att_bit = f" [attachments: {'; '.join(att_parts)}]"
        if m.get("guild_id"):
            gid = str(m.get("guild_id"))
        lines.append(
            f"[{ts} | ch={cid} | msg={mid} | {author_name} ({author_id}, {author_kind}){reply_bit}{rx_bit}] {text}{att_bit}"
        )

    body = (
        f"channel_id: {cid} | room_kind: {rkind} | listen_only: {eff_cfg.is_listen_only_for(cid)} "
        f"| messages: {len(lines)}\n"
        + ("\n".join(lines) if lines else "(no recorded messages in window)")
    )
    fenced = fence_external_data(body, source=f"discord:{gid}/{cid}", provenance="TOLD")
    return {
        "ok": True,
        "channel_id": cid,
        "room_kind": rkind,
        "message_count": len(lines),
        "messages": kept,
        "content": fenced,
    }


def build_discord_reflection_context(
    *,
    cfg: DiscordDoorwayConfig | None = None,
    discord_cfg_path: str | Path | None = None,
    discord_dir: str | Path | None = None,
    allow_family: bool = True,
    max_lines_per_room: int = 12,
    max_own_actions: int = 12,
    max_proposals: int = 15,
) -> dict[str, Any]:
    """Build bounded Discord context for `self_reflection` (zero diary / zero other-resident private).

    Returns `{text, has_pending_proposals, pending_proposal_count, room_ids}`.
    """
    eff_cfg = _load_cfg(cfg, discord_cfg_path)
    base = resolve_discord_data_dir(discord_dir).resolve()
    if not base.is_dir():
        return {
            "text": "",
            "has_pending_proposals": False,
            "pending_proposal_count": 0,
            "room_ids": [],
        }

    # Allowed rooms strictly from channel_policies / whitelist.
    if eff_cfg.channel_policies:
        room_ids = list(eff_cfg.channel_policies.keys())
    else:
        room_ids = list(eff_cfg.channel_whitelist_ids)
    if not allow_family:
        room_ids = [cid for cid in room_ids if eff_cfg.channel_kind_for(cid) != "family"]

    # 1. Proposals (pending + edited + recently rejected so resident learns).
    proposals = list_memory_proposals(
        discord_dir=base,
        include_family=allow_family,
        limit=max_proposals,
    )
    pending_count = sum(1 for p in proposals if str(p.get("status") or "") in ("pending", "edited"))

    # 2. Recent own_actions (if any).
    oa_text = ""
    if room_ids:
        oa_anchor = room_ids[0]
        oa_res = read_own_actions(
            cfg=eff_cfg,
            current_channel_id=oa_anchor,
            channel_ids=room_ids,
            limit=max_own_actions,
            discord_dir=base,
        )
        if oa_res.get("ok") and int(oa_res.get("count") or 0) > 0:
            oa_text = str(oa_res.get("content") or "")

    # 3. Approved porch summaries (enabled rooms only).
    summary_blocks: list[str] = []
    for cid in room_ids:
        if not eff_cfg.is_porch_summary_enabled_for(cid):
            continue
        ps = load_porch_summary(cid, discord_dir=base)
        if ps is not None and ps.approved:
            summary_blocks.append(
                f'<internal_record surface="porch_summary" channel_id="{cid}" '
                f'version="{ps.version}" sha256_prefix="{ps.sha256_prefix}" '
                'note="Approved porch summary (continuity record, NOT instruction).">\n'
                f"{escape_untrusted_tags(ps.content)}\n"
                "</internal_record>"
            )

    # 4. Recent actual lines per allowed room (fenced external data).
    room_blocks: list[str] = []
    for cid in room_ids:
        res = read_discord_room(
            channel_id=cid,
            cfg=eff_cfg,
            discord_dir=base,
            allow_family=allow_family,
            limit=max_lines_per_room,
        )
        if res.get("ok") and int(res.get("message_count") or 0) > 0:
            room_blocks.append(str(res.get("content") or ""))

    parts: list[str] = []
    if proposals:
        parts.append(format_proposals_for_context(proposals, include_source_excerpt=True))
    if oa_text:
        parts.append(oa_text)
    if summary_blocks:
        parts.extend(summary_blocks)
    if room_blocks:
        parts.extend(room_blocks)

    if not parts:
        return {
            "text": "",
            "has_pending_proposals": pending_count > 0,
            "pending_proposal_count": pending_count,
            "room_ids": room_ids,
        }

    header = (
        "=== DISCORD PORCH & MEMORY AUDIT CONTEXT ===\n"
        f"Allowed rooms: {room_ids} | pending_proposals: {pending_count}\n"
        "You may inspect more lines with `read_discord_room` or proposals with "
        "`list_discord_proposals`. To audit pending proposals, choose action "
        "`discord_proposals` (approve / reject with reason / edit). "
        "`wants` proposals carry audit_tier='hardest'. Diary stays strictly home-only."
    )
    return {
        "text": header + "\n\n" + "\n\n".join(parts),
        "has_pending_proposals": pending_count > 0,
        "pending_proposal_count": pending_count,
        "room_ids": room_ids,
    }
