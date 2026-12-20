"""Standalone per-resident Discord doorway daemon with single-instance lock & localhost control API.

Isolation & security:
- One OS process per resident (`manage.py run_discord_daemon --entity <slug>`).
- Exclusive `SingleInstanceLock` (`data/discord/daemon.lock`) fails closed on duplicate daemons.
- Localhost-only control/health HTTP server (`127.0.0.1:<port>`) requires constant-time
  `X-Doorway-Control-Key` or `Authorization: Bearer <secret>` (refuses to bind without secret).
- Health snapshot is strictly metadata-only (zero message bodies, zero tokens).
- Instant `disable(actor, reason)` cancels pending ambient slots & pending wakes and stops gateway.
"""

from __future__ import annotations

import datetime as dt
import hmac
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from companion.config import get_data_dir
from companion.discord.config import (
    DiscordDoorwayConfig,
    save_discord_config_updates,
)
from companion.discord.decision_loop import DiscordWakeResult, run_discord_wake
from companion.discord.filter import (
    HouseFilter,
    normalize_discord_message,
    normalize_discord_reaction,
)
from companion.discord.gateway import GatewayClient
from companion.discord.rest import DiscordRestClient
from companion.discord.state import (
    DoorwayMetadataLog,
    SingleInstanceLock,
    WakeQueue,
    quarantine_corrupt_file,
    resolve_discord_data_dir,
)
from companion.discord.usage import build_discord_usage_summary
from companion.entities import entity_context, get_active_entity


def _ts_to_iso(ts: float) -> str:
    if not ts or ts <= 0:
        return ""
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _extract_control_token(headers: Any) -> str:
    direct = str(headers.get("X-Doorway-Control-Key") or "").strip()
    if direct:
        return direct
    auth = str(headers.get("Authorization") or "").strip()
    if auth.lower().startswith("bearer "):
        return auth[7:].strip()
    return ""


def make_control_server(
    daemon: DiscordDoorwayDaemon,
    *,
    host: str,
    port: int,
    control_key: str,
) -> ThreadingHTTPServer:
    """Create localhost-only, constant-time-authenticated metadata control server."""
    if host not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError(f"refusing to bind Discord control server to non-localhost host {host!r}")
    if not control_key:
        raise ValueError("refusing to start Discord control server without a non-empty control secret")

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, _format: str, *_args: Any) -> None:
            return  # Quiet; metadata logged via DoorwayMetadataLog.

        def _send_json(self, code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _authorized(self) -> bool:
            presented = _extract_control_token(self.headers)
            return bool(presented and hmac.compare_digest(presented, control_key))

        def do_GET(self) -> None:
            if not self._authorized():
                self._send_json(401, {"ok": False, "error": "unauthorized"})
                return
            if self.path.split("?", 1)[0] == "/health":
                snap = daemon.health_snapshot()
                snap["health_source"] = "live_daemon"
                snap["connected_known"] = True
                self._send_json(200, snap)
                return
            self._send_json(404, {"ok": False, "error": "not_found"})

        def do_POST(self) -> None:
            if not self._authorized():
                self._send_json(401, {"ok": False, "error": "unauthorized"})
                return
            length = int(self.headers.get("Content-Length") or "0")
            raw = self.rfile.read(min(max(0, length), 65536)) if length > 0 else b"{}"
            try:
                body = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            except ValueError:
                self._send_json(400, {"ok": False, "error": "invalid_json"})
                return
            if not isinstance(body, dict):
                self._send_json(400, {"ok": False, "error": "json_object_required"})
                return
            route = self.path.split("?", 1)[0]
            actor = str(body.get("actor") or "control_api").strip()[:64]
            if route == "/control/disable":
                res = daemon.disable(actor=actor, reason=str(body.get("reason") or "control_disable"))
                self._send_json(200, res)
                return
            if route == "/control/sleep":
                hrs = float(body.get("duration_hours") or 0.0)
                res = daemon.sleep(duration_hours=hrs, actor=actor)
                self._send_json(200, res)
                return
            if route == "/control/wake":
                res = daemon.wake(actor=actor)
                self._send_json(200, res)
                return
            self._send_json(404, {"ok": False, "error": "not_found"})

    return ThreadingHTTPServer((host, port), _Handler)


class DiscordDoorwayDaemon:
    """Isolated per-resident Discord doorway runtime."""

    def __init__(
        self,
        cfg: DiscordDoorwayConfig,
        *,
        data_dir: str | Path | None = None,
        cfg_path: str | Path | None = None,
        shelf_dir: str | Path | None = None,
        library_dir: str | Path | None = None,
        stats_dir: str | Path | None = None,
        switches_dir: str | Path | None = None,
        logs_dir: str | Path | None = None,
        entity_ctx: Any = None,
        entity_slug: str = "",
        rest_client: DiscordRestClient | None = None,
        llm_client: Any = None,
        models_cfg: Any = None,
    ) -> None:
        self.cfg = cfg
        self.cfg_path = Path(cfg_path) if cfg_path is not None else None
        # Capture entity context & resolve entity-scoped paths eagerly on the caller thread.
        # Background worker threads in Python do NOT inherit contextvars, so relying on
        # lazy get_data_dir() inside _worker() falls back to the base scaffold.
        self._entity_ctx = entity_ctx if entity_ctx is not None else get_active_entity()
        self._entity_slug = str(
            entity_slug or getattr(self._entity_ctx, "slug", "") or "default"
        ).strip().lower()
        with entity_context(self._entity_ctx):
            base_data_dir = get_data_dir()
            self.discord_dir = resolve_discord_data_dir(data_dir)
            self.shelf_dir = Path(shelf_dir) if shelf_dir is not None else (base_data_dir / "shelf")
            self.library_dir = Path(library_dir) if library_dir is not None else (base_data_dir / "library")
            self.stats_dir = Path(stats_dir) if stats_dir is not None else (base_data_dir / "stats")
            self.switches_dir = Path(switches_dir) if switches_dir is not None else (base_data_dir / "switches")
            self.logs_dir = Path(logs_dir) if logs_dir is not None else (base_data_dir / "logs")
            self.vectors_db_path = base_data_dir / "db" / "memory_vectors.sqlite"
            self.turns_db_path = base_data_dir / "db" / "turns.sqlite"
            self.companion_cfg_path = (
                self.cfg_path.parent / "companion.json"
                if self.cfg_path is not None
                else (base_data_dir.parent / "config" / "companion.json")
            )
        self.discord_dir.mkdir(parents=True, exist_ok=True)
        self.state_path = self.discord_dir / "state.json"
        self.queue_path = self.discord_dir / "wakes.sqlite3"
        self.lock_path = self.discord_dir / "daemon.lock"
        self.log = DoorwayMetadataLog(
            self.discord_dir / "doorway.jsonl",
            max_bytes=cfg.log_max_bytes,
            rotations=cfg.log_rotations,
        )
        self.filter = HouseFilter(cfg)
        self._lock = threading.Lock()
        self.stop_event = threading.Event()
        self.connected = False
        self._llm_client = llm_client
        self._models_cfg = models_cfg
        self._rest_client = rest_client

        # Fail closed on corrupt state.json or wakes.sqlite3.
        self.filter.restore_state(self.state_path)
        self.filter.boot_count += 1
        self.log.write(
            "daemon_respawn",
            boot_count=self.filter.boot_count,
            last_wake_id=self.filter.last_wake_id,
            no_identity_claim=True,
        )
        for note in self.filter.migration_notes:
            self.log.write("state_migration", note=note)
        if self.filter.migration_notes and not self.filter.corrupt_state:
            try:
                self.filter.save_state(self.state_path)
            except Exception:
                pass
        if self.filter.corrupt_state:
            self.log.write("corrupt_state_quarantined", target="state.json", reason=self.filter.last_error)
        try:
            self.queue: WakeQueue | None = WakeQueue(self.queue_path)
        except Exception as exc:
            quarantine_corrupt_file(self.queue_path)
            self.queue = None
            self.filter.corrupt_state = True
            self.filter.disabled = True
            self.filter.disable_reason = "corrupt_queue"
            self.filter.last_error = f"corrupt queue quarantined: {type(exc).__name__}"
            self.log.write("corrupt_state_quarantined", target="wakes.sqlite3", reason=self.filter.last_error)

    def _on_gateway_status(self, connected: bool, err: str) -> None:
        with self._lock:
            self.connected = connected
            if err:
                self.filter.last_error = err
                self.log.write("gateway_status", connected=connected, error_code=err)
            else:
                self.log.write("gateway_status", connected=connected)

    def on_dispatch(self, event_type: str, data: dict[str, Any]) -> None:
        if event_type in (
            "READY",
            "RESUMED",
            "GUILD_CREATE",
            "GUILD_UPDATE",
            "GUILD_DELETE",
            "CHANNEL_CREATE",
            "CHANNEL_UPDATE",
            "CHANNEL_DELETE",
        ):
            with self._lock:
                if event_type == "READY":
                    self.filter.ingest_ready(data)
                elif event_type == "GUILD_CREATE":
                    self.filter.ingest_guild(data, source="guild_create")
                elif event_type == "GUILD_UPDATE":
                    self.filter.ingest_guild_update(data)
                elif event_type == "GUILD_DELETE":
                    self.filter.ingest_guild_delete(data)
                elif event_type == "CHANNEL_DELETE":
                    self.filter.ingest_channel_delete(data)
                elif event_type in ("CHANNEL_CREATE", "CHANNEL_UPDATE"):
                    self.filter.update_room_context(data, source=event_type.lower())
                self.filter.save_state(self.state_path)
            self.log.write("gateway_event", event_type=event_type.lower())
            return

        if event_type in ("MESSAGE_REACTION_ADD", "MESSAGE_REACTION_REMOVE"):
            rx_action = "remove" if event_type == "MESSAGE_REACTION_REMOVE" else "add"
            rx = normalize_discord_reaction(data, self.cfg, action=rx_action)
            with self._lock:
                res = self.filter.handle_reaction_event(rx)
                self.filter.save_state(self.state_path)
            if res.get("recorded") or res.get("reason") not in ("reaction_visibility_disabled",):
                self.log.write(
                    "reaction_event",
                    action=rx_action,
                    channel_id=rx.channel_id,
                    message_id=rx.message_id,
                    user_id=rx.user_id,
                    emoji=rx.emoji,
                    to_own_message=bool(res.get("to_own_message")),
                    author_mode=res.get("author_mode"),
                    author_allowed=res.get("author_allowed"),
                    listen_only=res.get("listen_only"),
                    channel_kind=res.get("channel_kind"),
                    result_reason=res.get("reason"),
                )
            return

        if event_type not in ("MESSAGE_CREATE", "MESSAGE_UPDATE"):
            return
        kind = "message_create" if event_type == "MESSAGE_CREATE" else "message_update"
        ev = normalize_discord_message(data, self.cfg, kind=kind)
        with self._lock:
            result = self.filter.handle_event(ev)
            if result.get("invalidated_ambient_slot_id") and self.queue is not None:
                self.queue.cancel_pending_ambient_for_channel(ev.channel_id)
                self.log.write(
                    "ambient_slot_invalidated",
                    channel_id=ev.channel_id,
                    slot_id=result["invalidated_ambient_slot_id"],
                )
            if result.get("wake") and self.queue is not None:
                wake_id = self.queue.enqueue(result)
                self.log.write(
                    "wake_enqueued",
                    wake_id=wake_id,
                    channel_id=result["channel_id"],
                    reason=result["reason"],
                )
            elif not result.get("wake") and result.get("reason") not in ("ambient_waiting", "ambient_coalesced"):
                self.log.write(
                    "event_filtered",
                    channel_id=ev.channel_id,
                    reason=result.get("reason"),
                    author_mode=result.get("author_mode"),
                    author_allowed=result.get("author_allowed"),
                    listen_only=result.get("listen_only"),
                    channel_kind=result.get("channel_kind"),
                    sleep_kind=result.get("sleep_kind"),
                    direct_through_soft_cap=result.get("direct_through_soft_cap"),
                    system_silence=bool(result.get("system_silence")),
                )
            self.filter.save_state(self.state_path)

    def process_due_wakes(self, *, now: float | None = None) -> list[DiscordWakeResult]:
        stamp = now if now is not None else time.time()
        results: list[DiscordWakeResult] = []
        if self.queue is None:
            return results
        with self._lock:
            swept = self.filter.sweep_due_wakes(
                now=stamp,
                discord_dir=self.discord_dir,
                metadata_log=self.log,
            )
            for payload in swept:
                wid = self.queue.enqueue(payload, now=stamp)
                self.log.write(
                    "wake_enqueued",
                    wake_id=wid,
                    channel_id=payload["channel_id"],
                    reason=payload["reason"],
                    slot_id=payload.get("slot_id"),
                    matched_name=payload.get("matched_name"),
                    trigger_message_id=payload.get("trigger_message_id"),
                )
            due = self.queue.fetch_due(limit=5, now=stamp)
            self.filter.save_state(self.state_path)

        for wake in due:
            wid = str(wake.get("wake_id") or "")
            with entity_context(self._entity_ctx):
                res = run_discord_wake(
                    wake,
                    cfg=self.cfg,
                    house_filter=self.filter,
                    rest_client=self._rest_client,
                    metadata_log=self.log,
                    client=self._llm_client,
                    models_cfg=self._models_cfg,
                    shelf_dir=self.shelf_dir,
                    library_dir=self.library_dir,
                    discord_dir=self.discord_dir,
                    stats_dir=self.stats_dir,
                    switches_dir=self.switches_dir,
                    logs_dir=self.logs_dir,
                    vectors_db_path=self.vectors_db_path,
                    turns_db_path=self.turns_db_path,
                    companion_cfg_path=self.companion_cfg_path,
                    entity_slug=self._entity_slug,
                    now_ts=stamp,
                )
            with self._lock:
                self.queue.ack(wid, {"outcome": res.outcome, "sent_count": res.sent_count})
                self.filter.save_state(self.state_path)
            results.append(res)
        return results

    def disable(self, *, actor: str = "admin", reason: str = "admin_disabled") -> dict[str, Any]:
        with self._lock:
            cleared_slots = self.filter.disable(reason)
            cancelled = self.queue.cancel_all_pending(reason) if self.queue is not None else 0
            self.filter.save_state(self.state_path)
        self.stop_event.set()
        if self.cfg_path is not None:
            try:
                save_discord_config_updates({"enabled": False}, cfg_path=self.cfg_path)
            except Exception:
                pass
        self.log.write(
            "admin_disable",
            actor=actor,
            reason=reason,
            cleared_slots=len(cleared_slots),
            cancelled_wakes=cancelled,
        )
        return {
            "ok": True,
            "disabled": True,
            "cleared_slots": len(cleared_slots),
            "cancelled_wakes": cancelled,
        }

    def sleep(self, *, duration_hours: float, actor: str = "admin") -> dict[str, Any]:
        with self._lock:
            res = self.filter.set_deliberate_sleep(duration_hours * 3600.0)
            self.filter.save_state(self.state_path)
        self.log.write(
            "admin_sleep",
            actor=actor,
            duration_seconds=res.get("duration_seconds"),
            clamped=bool(res.get("clamped")),
        )
        return res

    def wake(self, *, actor: str = "admin") -> dict[str, Any]:
        with self._lock:
            res = self.filter.wake_early()
            self.filter.save_state(self.state_path)
        self.log.write("admin_wake", actor=actor, was_sleeping=bool(res.get("was_sleeping")))
        return res

    def health_snapshot(self, *, now: float | None = None) -> dict[str, Any]:
        """Strictly metadata-only health snapshot (zero message bodies, zero tokens)."""
        stamp = now if now is not None else time.time()
        day_sent = len([t for t in self.filter.sent_day if stamp - t < 86400.0])
        return {
            "enabled": self.filter.is_effectively_enabled(),
            "config_enabled": self.cfg.enabled,
            "separate_outbound_surface": True,
            "connected": self.connected,
            "corrupt_state": self.filter.corrupt_state,
            "disable_reason": self.filter.disable_reason,
            "queue_depth": self.queue.pending_count() if self.queue is not None else 0,
            "pending_ambient_slots": len(self.filter.pending_ambient_slots),
            "last_wake_at_utc": _ts_to_iso(self.filter.last_wake_at),
            "last_outcome": self.filter.last_outcome,
            "sent_today": day_sent,
            "hard_cap_per_day": self.cfg.hard_cap_per_day,
            "sleep_until_utc": _ts_to_iso(self.filter.deliberate_sleep_until)
            if self.filter.is_deliberate_sleeping(stamp)
            else "",
            "whitelisted_guilds_count": len(self.cfg.guild_whitelist_ids),
            "whitelisted_channels_count": len(self.cfg.channel_whitelist_ids),
            "active_expecting_flags": len(self.filter.expecting_flags),
            "dropped_counts": dict(self.filter.dropped_counts),
            "format_discord_adopted": (self.shelf_dir / "format_discord.md").is_file(),
            "warm_chair_enabled": bool(self.cfg.warm_chair_enabled),
            "boot_count": int(self.filter.boot_count),
            "porch_summary_enabled": bool(self.cfg.porch_summary_enabled),
            "porch_summary_channel_ids": list(self.cfg.porch_summary_channel_ids),
            "porch_read_access_enabled": bool(self.cfg.porch_read_access_enabled),
            "porch_read_access_channel_ids": list(self.cfg.porch_read_access_channel_ids),
            "control_port_configured": int(self.cfg.control_port or 0) > 0,
            "usage": build_discord_usage_summary(
                stats_dir=self.stats_dir,
                switches_dir=self.switches_dir,
                now_utc=dt.datetime.fromtimestamp(stamp, tz=dt.timezone.utc),
            ),
            "last_error": self.filter.last_error,
        }

    def run_forever(self) -> None:
        """Acquire exclusive single-instance lock, start localhost control & gateway loops."""
        bot_token = self.cfg.resolve_bot_token()
        if not bot_token:
            raise RuntimeError(f"missing bot token env var {self.cfg.bot_token_env!r}")
        if not self.filter.is_effectively_enabled():
            raise RuntimeError(f"doorway disabled ({self.filter.disable_reason})")

        if self._rest_client is None:
            self._rest_client = DiscordRestClient(bot_token)

        with SingleInstanceLock(self.lock_path):
            control_server: ThreadingHTTPServer | None = None
            if self.cfg.control_port > 0:
                ctrl_key = self.cfg.resolve_control_key()
                control_server = make_control_server(
                    self,
                    host=self.cfg.control_host,
                    port=self.cfg.control_port,
                    control_key=ctrl_key,
                )
                threading.Thread(target=control_server.serve_forever, daemon=True).start()
                self.log.write(
                    "control_server_started",
                    host=self.cfg.control_host,
                    port=self.cfg.control_port,
                )

            def _worker() -> None:
                with entity_context(self._entity_ctx):
                    while not self.stop_event.is_set():
                        try:
                            self.process_due_wakes()
                        except Exception as exc:
                            self.filter.last_error = f"worker_error:{type(exc).__name__}"
                            self.log.write("worker_error", error_code=self.filter.last_error)
                        self.stop_event.wait(timeout=2.0)

            threading.Thread(target=_worker, daemon=True).start()
            gw = GatewayClient(
                self.cfg,
                bot_token,
                self.on_dispatch,
                stop_event=self.stop_event,
                on_status=self._on_gateway_status,
            )
            try:
                gw.run_forever()
            finally:
                self.stop_event.set()
                if control_server is not None:
                    control_server.shutdown()
                    control_server.server_close()
                if self.queue is not None:
                    self.queue.close()
