"""Admin CLI for the per-resident Discord doorway (`manage.py discord_doorway ...`).

Every state-changing admin action logs `actor` into `data/discord/doorway.jsonl` (metadata-only).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
from django.core.management.base import BaseCommand, CommandError

from companion.config import get_data_dir, load_companion_config
from companion.discord.config import (
    load_discord_config,
    resolve_discord_config_path,
    save_discord_config_updates,
    validate_discord_config,
)
from companion.discord.daemon import DiscordDoorwayDaemon
from companion.discord.inspection import build_resident_inspection_packet
from companion.discord.knock_seeds import (
    drop_knock_seed,
    list_knock_seeds,
    park_knock_seed,
)
from companion.discord.memory_proposals import (
    approve_memory_proposal,
    edit_memory_proposal,
    list_memory_proposals,
    load_memory_proposal,
    reject_memory_proposal,
)
from companion.discord.porch_summary import (
    approve_porch_summary_proposal,
    list_porch_summary_proposals,
    load_porch_summary,
    reject_porch_summary_proposal,
    write_approved_porch_summary,
)
from companion.discord.state import DoorwayMetadataLog, resolve_discord_data_dir
from companion.discord.usage import build_discord_usage_summary
from companion.entities import entity_context
from companion.management.entity_command import EntityScopedCommandMixin


def _try_control_get(cfg: Any, path: str) -> dict[str, Any] | None:
    if not cfg.control_port or cfg.control_port <= 0:
        return None
    key = cfg.resolve_control_key()
    if not key:
        return None
    url = f"http://{cfg.control_host}:{cfg.control_port}{path}"
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.get(url, headers={"X-Doorway-Control-Key": key})
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        return None
    return None


def _last_gateway_status(dlog: DoorwayMetadataLog) -> tuple[bool | None, str]:
    rows = dlog.tail(limit=200)
    for row in reversed(rows):
        if row.get("event") == "gateway_status":
            return bool(row.get("connected")), str(row.get("ts_utc") or "")
    return None, ""


def _try_control_post(cfg: Any, path: str, body: dict[str, Any]) -> dict[str, Any] | None:
    if not cfg.control_port or cfg.control_port <= 0:
        return None
    key = cfg.resolve_control_key()
    if not key:
        return None
    url = f"http://{cfg.control_host}:{cfg.control_port}{path}"
    try:
        with httpx.Client(timeout=3.0) as client:
            resp = client.post(url, headers={"X-Doorway-Control-Key": key}, json=body)
            if resp.status_code == 200:
                return resp.json()
    except Exception:
        return None
    return None


class Command(EntityScopedCommandMixin, BaseCommand):
    help = "Manage per-resident Discord doorway config, caps, sleep, queue, logs, and inspection packets."

    def add_arguments(self, parser: Any) -> None:
        self.add_entity_arguments(parser)
        sub = parser.add_subparsers(dest="subcommand", required=True)

        sub.add_parser("status", help="Show metadata-only doorway health snapshot.")
        sub.add_parser("health", help="Alias for status.")
        sub.add_parser("validate", help="Validate config/discord.json and token env presence.")

        p_en = sub.add_parser("enable", help="Enable doorway (requires --resident-approved).")
        p_en.add_argument("--actor", default="sofia")
        p_en.add_argument("--resident-approved", action="store_true")

        p_dis = sub.add_parser("disable", help="Disable doorway immediately and cancel pending wakes.")
        p_dis.add_argument("--actor", default="sofia")
        p_dis.add_argument("--reason", default="admin_disabled")

        p_wl = sub.add_parser("whitelist", help="Manage guild/channel whitelist.")
        p_wl.add_argument("wl_action", choices=["list", "add-guild", "add-channel", "remove-channel"])
        p_wl.add_argument("target_id", nargs="?", default="")
        p_wl.add_argument("--actor", default="sofia")

        p_caps = sub.add_parser("caps", help="View or update soft/hard caps.")
        p_caps.add_argument("caps_action", choices=["view", "set"])
        p_caps.add_argument("--channel-per-hour", type=int)
        p_caps.add_argument("--dm-per-hour", type=int)
        p_caps.add_argument("--hard-per-day", type=int)
        p_caps.add_argument("--actor", default="sofia")

        p_sl = sub.add_parser("sleep", help="Set deliberate sleep duration in hours.")
        p_sl.add_argument("--hours", type=float, required=True)
        p_sl.add_argument("--actor", default="sofia")

        p_wk = sub.add_parser("wake", help="Wake early from deliberate sleep.")
        p_wk.add_argument("--actor", default="sofia")

        p_q = sub.add_parser("queue", help="Inspect pending wake queue (metadata only).")
        p_q.add_argument("--limit", type=int, default=25)

        p_lg = sub.add_parser("logs", help="Tail metadata-only doorway.jsonl.")
        p_lg.add_argument("--tail", type=int, default=30)

        p_ip = sub.add_parser("inspection-packet", help="Generate Resident Inspection Packet Markdown.")
        p_ip.add_argument("--out", default="", help="Optional output file path.")

        sub.add_parser("usage", help="Show Discord tokens, spend, budget remaining, and last wake usage.")

        p_ps = sub.add_parser("porch-switch", help="Enable/disable separate porch summary or read-access switch per channel.")
        p_ps.add_argument("switch_kind", choices=["summary", "read"])
        p_ps.add_argument("switch_action", choices=["enable", "disable"])
        p_ps.add_argument("--channel", required=True)
        p_ps.add_argument("--actor", default="sofia")
        p_ps.add_argument("--resident-approved", action="store_true")

        p_sum = sub.add_parser("summary", help="View, edit (approved), or resolve proposals for per-channel porch summary.")
        p_sum.add_argument("summary_action", choices=["view", "set", "proposals", "approve", "reject"])
        p_sum.add_argument("--channel", required=True)
        p_sum.add_argument("--file", default="")
        p_sum.add_argument("--proposal-id", default="")
        p_sum.add_argument("--note", default="")
        p_sum.add_argument("--reason", default="")
        p_sum.add_argument("--actor", default="")
        p_sum.add_argument("--resident-approved", action="store_true")

        p_sd = sub.add_parser("seeds", help="List, park, or drop resident-authored proactive knock seeds.")
        p_sd.add_argument("seed_action", choices=["list", "park", "drop"])
        p_sd.add_argument("--channel", default="")
        p_sd.add_argument("--text", default="")
        p_sd.add_argument("--seed-id", default="")
        p_sd.add_argument("--ttl-days", type=float, default=7.0)
        p_sd.add_argument("--include-inactive", action="store_true")
        p_sd.add_argument("--actor", default="resident")

        p_mp = sub.add_parser("proposals", help="List, view, approve, edit, or reject Discord memory proposals.")
        p_mp.add_argument("prop_action", choices=["list", "view", "approve", "reject", "edit"])
        p_mp.add_argument("--proposal-id", default="")
        p_mp.add_argument("--status", default="")
        p_mp.add_argument("--target", default="")
        p_mp.add_argument("--edited-text", default="")
        p_mp.add_argument("--reason", default="")
        p_mp.add_argument("--commits-to", default="")
        p_mp.add_argument("--abandonment-condition", default="")
        p_mp.add_argument("--actor", default="sofia")

    def handle(self, *args: Any, **options: Any) -> None:
        targets = self.resolve_entity_targets(options)
        subcmd = str(options["subcommand"])
        for ctx in targets:
            slug = ctx.slug if ctx is not None else "default"
            with entity_context(ctx):
                cfg = load_discord_config()
                cfg_path = resolve_discord_config_path()
                ddir = resolve_discord_data_dir()
                dlog = DoorwayMetadataLog(ddir / "doorway.jsonl")
                actor = str(options.get("actor") or "sofia").strip()

                if subcmd in ("status", "health"):
                    live = _try_control_get(cfg, "/health")
                    if isinstance(live, dict):
                        live["entity"] = slug
                        live.setdefault("health_source", "live_daemon")
                        live.setdefault("connected_known", True)
                        self.stdout.write(json.dumps(live, indent=2))
                    else:
                        daemon = DiscordDoorwayDaemon(cfg, data_dir=ddir, cfg_path=cfg_path)
                        try:
                            snap = daemon.health_snapshot()
                        finally:
                            if daemon.queue is not None:
                                daemon.queue.close()
                        last_conn, last_conn_ts = _last_gateway_status(dlog)
                        snap["entity"] = slug
                        snap["health_source"] = "disk_snapshot"
                        snap["connected_known"] = False
                        snap["last_logged_gateway_connected"] = last_conn
                        snap["last_logged_gateway_status_utc"] = last_conn_ts
                        if int(cfg.control_port or 0) <= 0:
                            snap["health_note"] = (
                                "control_port=0: standalone daemon runs in a separate process, so CLI status "
                                "reads disk state only (connected=false here does not mean the running daemon "
                                "is disconnected). Check last_logged_gateway_connected or configure control_port."
                            )
                        else:
                            snap["health_note"] = (
                                f"control API on {cfg.control_host}:{cfg.control_port} unreachable; "
                                "showing disk state only."
                            )
                        self.stdout.write(json.dumps(snap, indent=2))
                elif subcmd == "validate":
                    problems = validate_discord_config(cfg, require_token=True)
                    self.stdout.write(
                        json.dumps({"entity": slug, "ok": not problems, "problems": problems}, indent=2)
                    )
                elif subcmd == "enable":
                    if not options.get("resident_approved"):
                        raise CommandError(
                            "Refusing to enable without --resident-approved after resident inspection."
                        )
                    save_discord_config_updates({"enabled": True}, cfg_path=cfg_path)
                    daemon = DiscordDoorwayDaemon(load_discord_config(cfg_path), data_dir=ddir, cfg_path=cfg_path)
                    try:
                        daemon.filter.enable()
                        daemon.filter.save_state(daemon.state_path)
                    finally:
                        if daemon.queue is not None:
                            daemon.queue.close()
                    dlog.write("admin_enable", actor=actor, entity=slug)
                    self.stdout.write(f"Enabled Discord doorway for '{slug}' (actor={actor}).")
                elif subcmd == "disable":
                    reason = str(options.get("reason") or "admin_disabled")
                    save_discord_config_updates({"enabled": False}, cfg_path=cfg_path)
                    daemon = DiscordDoorwayDaemon(load_discord_config(cfg_path), data_dir=ddir, cfg_path=cfg_path)
                    try:
                        res = daemon.disable(actor=actor, reason=reason)
                    finally:
                        if daemon.queue is not None:
                            daemon.queue.close()
                    _try_control_post(cfg, "/control/disable", {"actor": actor, "reason": reason})
                    self.stdout.write(json.dumps({"entity": slug, **res}, indent=2))
                elif subcmd == "whitelist":
                    act = options["wl_action"]
                    tid = str(options.get("target_id") or "").strip()
                    if act == "list":
                        self.stdout.write(
                            json.dumps(
                                {
                                    "entity": slug,
                                    "guild_whitelist_ids": list(cfg.guild_whitelist_ids),
                                    "channel_whitelist_ids": list(cfg.channel_whitelist_ids),
                                    "dm_enabled": cfg.dm_enabled,
                                    "dm_whitelist_user_ids": list(cfg.dm_whitelist_user_ids),
                                },
                                indent=2,
                            )
                        )
                    elif act == "add-guild":
                        if not tid:
                            raise CommandError("guild ID required")
                        guilds = list(cfg.guild_whitelist_ids)
                        if tid not in guilds:
                            guilds.append(tid)
                        save_discord_config_updates({"guild_whitelist_ids": guilds}, cfg_path=cfg_path)
                        dlog.write("admin_whitelist_add_guild", actor=actor, guild_id=tid)
                        self.stdout.write(f"Added guild {tid} to '{slug}'.")
                    elif act == "add-channel":
                        if not tid:
                            raise CommandError("channel ID required")
                        chans = list(cfg.channel_whitelist_ids)
                        if tid not in chans:
                            chans.append(tid)
                        save_discord_config_updates({"channel_whitelist_ids": chans}, cfg_path=cfg_path)
                        dlog.write("admin_whitelist_add_channel", actor=actor, channel_id=tid)
                        self.stdout.write(f"Added channel {tid} to '{slug}'.")
                    elif act == "remove-channel":
                        chans = [c for c in cfg.channel_whitelist_ids if c != tid]
                        save_discord_config_updates({"channel_whitelist_ids": chans}, cfg_path=cfg_path)
                        dlog.write("admin_whitelist_remove_channel", actor=actor, channel_id=tid)
                        self.stdout.write(f"Removed channel {tid} from '{slug}'.")
                elif subcmd == "caps":
                    if options["caps_action"] == "view":
                        self.stdout.write(
                            json.dumps(
                                {
                                    "entity": slug,
                                    "channel_soft_cap_per_hour": cfg.channel_soft_cap_per_hour,
                                    "dm_soft_cap_per_hour": cfg.dm_soft_cap_per_hour,
                                    "hard_cap_per_day": cfg.hard_cap_per_day,
                                },
                                indent=2,
                            )
                        )
                    else:
                        updates: dict[str, Any] = {}
                        if options.get("channel_per_hour") is not None:
                            updates["channel_soft_cap_per_hour"] = int(options["channel_per_hour"])
                        if options.get("dm_per_hour") is not None:
                            updates["dm_soft_cap_per_hour"] = int(options["dm_per_hour"])
                        if options.get("hard_per_day") is not None:
                            updates["hard_cap_per_day"] = int(options["hard_per_day"])
                        if not updates:
                            raise CommandError("Provide at least one cap flag to set.")
                        save_discord_config_updates(updates, cfg_path=cfg_path)
                        dlog.write("admin_caps_set", actor=actor, updates=updates)
                        self.stdout.write(json.dumps({"entity": slug, "updated": updates}, indent=2))
                elif subcmd == "sleep":
                    hrs = float(options["hours"])
                    daemon = DiscordDoorwayDaemon(cfg, data_dir=ddir, cfg_path=cfg_path)
                    try:
                        res = daemon.sleep(duration_hours=hrs, actor=actor)
                    finally:
                        if daemon.queue is not None:
                            daemon.queue.close()
                    _try_control_post(cfg, "/control/sleep", {"actor": actor, "duration_hours": hrs})
                    self.stdout.write(json.dumps({"entity": slug, **res}, indent=2))
                elif subcmd == "wake":
                    daemon = DiscordDoorwayDaemon(cfg, data_dir=ddir, cfg_path=cfg_path)
                    try:
                        res = daemon.wake(actor=actor)
                    finally:
                        if daemon.queue is not None:
                            daemon.queue.close()
                    _try_control_post(cfg, "/control/wake", {"actor": actor})
                    self.stdout.write(json.dumps({"entity": slug, **res}, indent=2))
                elif subcmd == "queue":
                    daemon = DiscordDoorwayDaemon(cfg, data_dir=ddir, cfg_path=cfg_path)
                    try:
                        rows = daemon.queue.fetch_pending_metadata(limit=int(options["limit"])) if daemon.queue else []
                    finally:
                        if daemon.queue is not None:
                            daemon.queue.close()
                    self.stdout.write(json.dumps({"entity": slug, "pending": rows}, indent=2))
                elif subcmd == "logs":
                    rows = dlog.tail(limit=int(options["tail"]))
                    self.stdout.write(json.dumps({"entity": slug, "logs": rows}, indent=2))
                elif subcmd == "usage":
                    data_dir = get_data_dir()
                    summary = build_discord_usage_summary(
                        stats_dir=data_dir / "stats",
                        switches_dir=data_dir / "switches",
                    )
                    summary["entity"] = slug
                    self.stdout.write(json.dumps(summary, indent=2))
                elif subcmd == "porch-switch":
                    kind = str(options["switch_kind"])
                    action = str(options["switch_action"])
                    cid = str(options["channel"]).strip()
                    if not cid:
                        raise CommandError("--channel is required")
                    flag_key = "porch_summary_enabled" if kind == "summary" else "porch_read_access_enabled"
                    list_key = "porch_summary_channel_ids" if kind == "summary" else "porch_read_access_channel_ids"
                    cur_list = list(getattr(cfg, list_key))
                    if action == "enable":
                        if not options.get("resident_approved"):
                            raise CommandError(
                                f"Refusing to enable porch {kind} switch without --resident-approved."
                            )
                        if cid not in cfg.channel_whitelist_ids:
                            raise CommandError(
                                f"Channel {cid} is not in channel_whitelist_ids for '{slug}'."
                            )
                        if cid not in cur_list:
                            cur_list.append(cid)
                        updates = {flag_key: True, list_key: cur_list}
                    else:
                        cur_list = [c for c in cur_list if c != cid]
                        updates = {flag_key: bool(cur_list), list_key: cur_list}
                    save_discord_config_updates(updates, cfg_path=cfg_path)
                    dlog.write(
                        "admin_porch_switch",
                        actor=actor,
                        entity=slug,
                        switch_kind=kind,
                        switch_action=action,
                        channel_id=cid,
                        enabled=bool(updates[flag_key]),
                    )
                    self.stdout.write(json.dumps({"entity": slug, "updated": updates}, indent=2))
                elif subcmd == "summary":
                    act = str(options["summary_action"])
                    cid = str(options["channel"]).strip()
                    if act == "view":
                        rec = load_porch_summary(cid, discord_dir=ddir)
                        if rec is None:
                            self.stdout.write(json.dumps({"entity": slug, "channel_id": cid, "present": False}, indent=2))
                        else:
                            self.stdout.write(
                                json.dumps(
                                    {
                                        "entity": slug,
                                        "present": True,
                                        "channel_id": rec.channel_id,
                                        "version": rec.version,
                                        "sha256": rec.sha256,
                                        "sha256_prefix": rec.sha256_prefix,
                                        "updated_at_utc": rec.updated_at_utc,
                                        "updated_by": rec.updated_by,
                                        "note": rec.note,
                                        "content": rec.content,
                                    },
                                    indent=2,
                                )
                            )
                    elif act == "set":
                        if not options.get("resident_approved"):
                            raise CommandError(
                                "Refusing to overwrite porch summary without --resident-approved."
                            )
                        fpath = str(options.get("file") or "").strip()
                        if not fpath:
                            raise CommandError("--file is required for summary set")
                        text = Path(fpath).read_text(encoding="utf-8")
                        rec = write_approved_porch_summary(
                            cid,
                            text,
                            actor=actor,
                            note=str(options.get("note") or ""),
                            discord_dir=ddir,
                            metadata_log=dlog,
                        )
                        self.stdout.write(
                            json.dumps(
                                {
                                    "entity": slug,
                                    "channel_id": rec.channel_id,
                                    "version": rec.version,
                                    "sha256_prefix": rec.sha256_prefix,
                                    "updated_by": rec.updated_by,
                                },
                                indent=2,
                            )
                        )
                    elif act == "proposals":
                        rows = list_porch_summary_proposals(cid, discord_dir=ddir, status="pending")
                        self.stdout.write(json.dumps({"entity": slug, "channel_id": cid, "proposals": rows}, indent=2))
                    elif act == "approve":
                        pid = str(options.get("proposal_id") or "").strip()
                        raw_sum_actor = str(options.get("actor") or "").strip() or None
                        res = approve_porch_summary_proposal(
                            cid,
                            pid,
                            actor=raw_sum_actor,
                            approver_channel="cli_host",
                            approver_verified_by="local_cli",
                            discord_dir=ddir,
                            metadata_log=dlog,
                        )
                        self.stdout.write(json.dumps({"entity": slug, **res}, indent=2))
                    elif act == "reject":
                        pid = str(options.get("proposal_id") or "").strip()
                        res = reject_porch_summary_proposal(
                            cid,
                            pid,
                            actor=actor,
                            reason=str(options.get("reason") or ""),
                            discord_dir=ddir,
                            metadata_log=dlog,
                        )
                        self.stdout.write(json.dumps({"entity": slug, **res}, indent=2))
                elif subcmd == "seeds":
                    sact = str(options["seed_action"])
                    cid = str(options.get("channel") or "").strip() or None
                    if sact == "list":
                        rows = list_knock_seeds(
                            cid,
                            include_inactive=bool(options.get("include_inactive")),
                            discord_dir=ddir,
                        )
                        self.stdout.write(json.dumps({"entity": slug, "seeds": rows}, indent=2))
                    elif sact == "park":
                        if not cid:
                            raise CommandError("--channel is required for seeds park")
                        res = park_knock_seed(
                            cid,
                            str(options.get("text") or ""),
                            author=actor,
                            ttl_seconds=float(options.get("ttl_days") or 7.0) * 86400.0,
                            max_per_channel=cfg.knock_seed_max_per_channel,
                            max_chars=cfg.knock_seed_max_chars,
                            discord_dir=ddir,
                            metadata_log=dlog,
                        )
                        self.stdout.write(json.dumps({"entity": slug, **res}, indent=2))
                    elif sact == "drop":
                        res = drop_knock_seed(
                            str(options.get("seed_id") or ""),
                            channel_id=cid,
                            actor=actor,
                            discord_dir=ddir,
                            metadata_log=dlog,
                        )
                        self.stdout.write(json.dumps({"entity": slug, **res}, indent=2))
                elif subcmd == "proposals":
                    pact = str(options["prop_action"])
                    actor = str(options.get("actor") or "sofia")
                    data_root = get_data_dir()
                    if pact == "list":
                        rows = list_memory_proposals(
                            discord_dir=ddir,
                            status=str(options.get("status") or ""),
                            target=str(options.get("target") or ""),
                        )
                        self.stdout.write(json.dumps({"entity": slug, "proposals": rows}, indent=2, ensure_ascii=False))
                    elif pact == "view":
                        pid = str(options.get("proposal_id") or "").strip()
                        rec = load_memory_proposal(pid, discord_dir=ddir)
                        if rec is None:
                            raise CommandError(f"proposal {pid!r} not found")
                        self.stdout.write(json.dumps({"entity": slug, "proposal": rec}, indent=2, ensure_ascii=False))
                    elif pact == "edit":
                        pid = str(options.get("proposal_id") or "").strip()
                        res = edit_memory_proposal(
                            pid,
                            edited_text=str(options.get("edited_text") or ""),
                            actor=actor,
                            reason=str(options.get("reason") or ""),
                            commits_to=str(options.get("commits_to") or "") or None,
                            abandonment_condition=str(options.get("abandonment_condition") or "") or None,
                            discord_dir=ddir,
                            metadata_log=dlog,
                        )
                        self.stdout.write(json.dumps({"entity": slug, **res}, indent=2, ensure_ascii=False))
                    elif pact == "approve":
                        pid = str(options.get("proposal_id") or "").strip()
                        res = approve_memory_proposal(
                            pid,
                            actor=actor,
                            reason=str(options.get("reason") or ""),
                            edited_text=str(options.get("edited_text") or "") or None,
                            commits_to=str(options.get("commits_to") or "") or None,
                            abandonment_condition=str(options.get("abandonment_condition") or "") or None,
                            discord_dir=ddir,
                            library_dir=data_root / "library",
                            archive_dir=data_root / "archive",
                            backups_dir=data_root / "backups",
                            changes_dir=data_root / "changes",
                            metadata_log=dlog,
                        )
                        self.stdout.write(json.dumps({"entity": slug, **res}, indent=2, ensure_ascii=False))
                    elif pact == "reject":
                        pid = str(options.get("proposal_id") or "").strip()
                        res = reject_memory_proposal(
                            pid,
                            actor=actor,
                            reason=str(options.get("reason") or ""),
                            discord_dir=ddir,
                            metadata_log=dlog,
                        )
                        self.stdout.write(json.dumps({"entity": slug, **res}, indent=2, ensure_ascii=False))
                elif subcmd == "inspection-packet":
                    try:
                        name = load_companion_config().effective_name
                    except Exception:
                        name = slug
                    adopted = (get_data_dir() / "shelf" / "format_discord.md").is_file()
                    packet = build_resident_inspection_packet(
                        resident_slug=slug,
                        resident_name=name,
                        cfg=cfg,
                        format_discord_adopted=adopted,
                    )
                    out_path = str(options.get("out") or "").strip()
                    if out_path:
                        p = Path(out_path)
                        p.parent.mkdir(parents=True, exist_ok=True)
                        p.write_text(packet, encoding="utf-8")
                        self.stdout.write(f"Wrote inspection packet for '{slug}' to {p}")
                    else:
                        self.stdout.write(packet)
