"""Pure-stdlib Discord Gateway v10 WebSocket client (adapted from muse-discord-doorway).

Enhancements over reference:
- Detects fatal Discord close codes (`4004` auth failed, `4010`-`4014` disallowed intents/invalid API)
  and halts immediately instead of spinning in a reconnect loop.
- Cooperative `stop_event` allows instant clean shutdown on disable/admin stop.
- Zero message bodies or bot tokens logged.
"""

from __future__ import annotations

import base64
import hashlib
import json
import os
import socket
import ssl
import struct
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import urlparse

from companion.discord.config import DiscordDoorwayConfig

# GUILDS | GUILD_MESSAGES | GUILD_MESSAGE_REACTIONS | DIRECT_MESSAGES | DIRECT_MESSAGE_REACTIONS | MESSAGE_CONTENT
INTENTS = (1 << 0) | (1 << 9) | (1 << 10) | (1 << 12) | (1 << 13) | (1 << 15)

OP_DISPATCH = 0
OP_HEARTBEAT = 1
OP_IDENTIFY = 2
OP_PRESENCE = 3
OP_RESUME = 6
OP_RECONNECT = 7
OP_INVALID_SESSION = 9
OP_HELLO = 10
OP_HEARTBEAT_ACK = 11

FATAL_CLOSE_CODES: frozenset[int] = frozenset({4004, 4010, 4011, 4012, 4013, 4014})


class FatalGatewayError(RuntimeError):
    """Raised on non-recoverable Discord Gateway close codes (e.g. bad token / missing intent)."""

    def __init__(self, code: int, message: str = "") -> None:
        super().__init__(message or f"fatal Discord gateway close code {code}")
        self.code = code


def presence_payload(cfg: DiscordDoorwayConfig) -> dict[str, Any]:
    activities = []
    if cfg.presence_text:
        activities.append({"name": "custom", "type": 4, "state": cfg.presence_text})
    return {
        "op": OP_PRESENCE,
        "d": {
            "since": None,
            "activities": activities,
            "status": cfg.presence_status,
            "afk": False,
        },
    }


def identify_payload(cfg: DiscordDoorwayConfig, bot_token: str) -> dict[str, Any]:
    return {
        "op": OP_IDENTIFY,
        "d": {
            "token": bot_token,
            "intents": INTENTS,
            "properties": {
                "os": os.name,
                "browser": "project-spark-discord-doorway",
                "device": "project-spark-discord-doorway",
            },
            "presence": presence_payload(cfg)["d"],
        },
    }


def heartbeat_payload(sequence: int | None) -> dict[str, Any]:
    return {"op": OP_HEARTBEAT, "d": sequence}


def resume_payload(bot_token: str, session_id: str, sequence: int | None) -> dict[str, Any]:
    return {
        "op": OP_RESUME,
        "d": {"token": bot_token, "session_id": session_id, "seq": sequence},
    }


@dataclass
class GatewaySession:
    sequence: int | None = None
    session_id: str | None = None
    resume_gateway_url: str | None = None
    heartbeat_interval_ms: int | None = None
    last_heartbeat_ack: float = field(default_factory=time.time)
    ready: bool = False

    def handle_payload(self, payload: dict[str, Any]) -> dict[str, Any]:
        op = payload.get("op")
        if payload.get("s") is not None:
            self.sequence = int(payload["s"])
        if op == OP_HELLO:
            self.heartbeat_interval_ms = int(
                (payload.get("d") or {}).get("heartbeat_interval") or 41250
            )
            self.last_heartbeat_ack = time.time()
            return {
                "action": "identify_or_resume",
                "heartbeat_interval_ms": self.heartbeat_interval_ms,
            }
        if op == OP_HEARTBEAT_ACK:
            self.last_heartbeat_ack = time.time()
            return {"action": "heartbeat_ack"}
        if op == OP_HEARTBEAT:
            return {"action": "send_heartbeat"}
        if op == OP_RECONNECT:
            return {"action": "reconnect", "resume": bool(self.session_id)}
        if op == OP_INVALID_SESSION:
            resumable = bool(payload.get("d"))
            if not resumable:
                self.session_id = None
                self.sequence = None
            return {"action": "reconnect", "resume": resumable and bool(self.session_id)}
        if op == OP_DISPATCH:
            event_type = payload.get("t")
            data = payload.get("d") or {}
            if event_type == "READY":
                self.session_id = data.get("session_id")
                self.resume_gateway_url = data.get("resume_gateway_url")
                self.ready = True
            elif event_type == "RESUMED":
                self.ready = True
            return {"action": "dispatch", "event_type": event_type, "data": data}
        return {"action": "ignore", "op": op}


def encode_frame(payload: bytes, opcode: int = 0x1, mask_key: bytes | None = None) -> bytes:
    mask_key = mask_key or os.urandom(4)
    header = bytearray([0x80 | opcode])
    length = len(payload)
    if length < 126:
        header.append(0x80 | length)
    elif length <= 0xFFFF:
        header.append(0x80 | 126)
        header.extend(struct.pack("!H", length))
    else:
        header.append(0x80 | 127)
        header.extend(struct.pack("!Q", length))
    header.extend(mask_key)
    masked = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    return bytes(header) + masked


def decode_frame(buffer: bytes) -> tuple[dict[str, Any], bytes] | None:
    if len(buffer) < 2:
        return None
    fin = bool(buffer[0] & 0x80)
    opcode = buffer[0] & 0x0F
    masked = bool(buffer[1] & 0x80)
    length = buffer[1] & 0x7F
    offset = 2
    if length == 126:
        if len(buffer) < offset + 2:
            return None
        length = struct.unpack("!H", buffer[offset : offset + 2])[0]
        offset += 2
    elif length == 127:
        if len(buffer) < offset + 8:
            return None
        length = struct.unpack("!Q", buffer[offset : offset + 8])[0]
        offset += 8
    mask_key = b""
    if masked:
        if len(buffer) < offset + 4:
            return None
        mask_key = buffer[offset : offset + 4]
        offset += 4
    if len(buffer) < offset + length:
        return None
    payload = buffer[offset : offset + length]
    if masked:
        payload = bytes(b ^ mask_key[i % 4] for i, b in enumerate(payload))
    return {"fin": fin, "opcode": opcode, "payload": payload}, buffer[offset + length :]


class WebSocketClient:
    """Minimal blocking RFC 6455 WebSocket client for Discord Gateway v10."""

    def __init__(self, url: str, timeout: float = 30.0) -> None:
        self.url = url
        self.timeout = timeout
        self.sock: socket.socket | None = None
        self._buffer = b""
        self._fragments: list[bytes] = []

    def connect(self) -> None:
        parsed = urlparse(self.url)
        host = parsed.hostname or ""
        port = parsed.port or (443 if parsed.scheme == "wss" else 80)
        raw = socket.create_connection((host, port), timeout=self.timeout)
        if parsed.scheme == "wss":
            raw = ssl.create_default_context().wrap_socket(raw, server_hostname=host)
        self.sock = raw
        key = base64.b64encode(os.urandom(16)).decode("ascii")
        path = parsed.path or "/"
        if parsed.query:
            path += "?" + parsed.query
        request = (
            f"GET {path} HTTP/1.1\r\nHost: {host}\r\nUpgrade: websocket\r\n"
            f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n"
        )
        self.sock.sendall(request.encode("ascii"))
        response = b""
        while b"\r\n\r\n" not in response:
            chunk = self.sock.recv(4096)
            if not chunk:
                raise ConnectionError("websocket handshake closed")
            response += chunk
        head, _, rest = response.partition(b"\r\n\r\n")
        if b" 101" not in head.split(b"\r\n", 1)[0]:
            raise ConnectionError(f"websocket handshake failed: {head.splitlines()[0]!r}")
        accept = base64.b64encode(
            hashlib.sha1((key + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11").encode("ascii")).digest()
        ).decode("ascii")
        if accept.encode("ascii") not in head:
            raise ConnectionError("websocket accept key mismatch")
        self._buffer = rest
        self.sock.settimeout(1.0)

    def send_json(self, payload: dict[str, Any]) -> None:
        if self.sock is None:
            raise ConnectionError("websocket not connected")
        self.sock.sendall(encode_frame(json.dumps(payload, separators=(",", ":")).encode("utf-8")))

    def send_pong(self, payload: bytes) -> None:
        if self.sock is not None:
            self.sock.sendall(encode_frame(payload, opcode=0xA))

    def recv_json(self) -> dict[str, Any] | None:
        if self.sock is None:
            raise ConnectionError("websocket not connected")
        while True:
            decoded = decode_frame(self._buffer)
            if decoded is None:
                try:
                    chunk = self.sock.recv(65536)
                except (socket.timeout, TimeoutError):
                    return None
                if not chunk:
                    raise ConnectionError("websocket closed")
                self._buffer += chunk
                continue
            frame, self._buffer = decoded
            opcode = frame["opcode"]
            if opcode == 0x9:  # ping
                self.send_pong(frame["payload"])
                continue
            if opcode == 0x8:  # close frame
                raw_payload = frame["payload"]
                code = struct.unpack("!H", raw_payload[:2])[0] if len(raw_payload) >= 2 else 0
                if code in FATAL_CLOSE_CODES:
                    raise FatalGatewayError(code)
                raise ConnectionError(f"websocket close frame (code={code})")
            if opcode in (0x1, 0x2, 0x0):
                self._fragments.append(frame["payload"])
                if not frame["fin"]:
                    continue
                payload = b"".join(self._fragments)
                self._fragments = []
                return json.loads(payload.decode("utf-8"))

    def close(self) -> None:
        if self.sock is not None:
            try:
                self.sock.sendall(encode_frame(b"", opcode=0x8))
            except OSError:
                pass
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None


DispatchHandler = Callable[[str, dict[str, Any]], None]


class GatewayClient:
    """Managed Discord Gateway v10 client with stop_event and fatal close-code halt."""

    def __init__(
        self,
        cfg: DiscordDoorwayConfig,
        bot_token: str,
        on_dispatch: DispatchHandler,
        *,
        stop_event: threading.Event | None = None,
        on_status: Callable[[bool, str], None] | None = None,
    ) -> None:
        self.cfg = cfg
        self.bot_token = bot_token
        self.on_dispatch = on_dispatch
        self.stop_event = stop_event or threading.Event()
        self.on_status = on_status
        self.session = GatewaySession()

    def _notify(self, connected: bool, err: str = "") -> None:
        if self.on_status is not None:
            try:
                self.on_status(connected, err)
            except Exception:
                pass

    def run_forever(self) -> None:
        backoff = 1.0
        while not self.stop_event.is_set():
            url = self.session.resume_gateway_url or self.cfg.gateway_url
            if self.session.resume_gateway_url and "?" not in url:
                url += "?v=10&encoding=json"
            client = WebSocketClient(url)
            try:
                client.connect()
                backoff = 1.0
                next_heartbeat = time.time() + 30.0
                while not self.stop_event.is_set():
                    payload = client.recv_json()
                    now = time.time()
                    if self.session.heartbeat_interval_ms and now >= next_heartbeat:
                        if (
                            now - self.session.last_heartbeat_ack
                            > (self.session.heartbeat_interval_ms / 1000.0) * 2.0
                        ):
                            raise ConnectionError("heartbeat ack timeout")
                        client.send_json(heartbeat_payload(self.session.sequence))
                        next_heartbeat = now + self.session.heartbeat_interval_ms / 1000.0
                    if payload is None:
                        continue
                    action = self.session.handle_payload(payload)
                    kind = action["action"]
                    if kind == "identify_or_resume":
                        interval = action["heartbeat_interval_ms"] / 1000.0
                        next_heartbeat = now + interval * (0.5 + (os.urandom(1)[0] / 255.0) * 0.5)
                        if self.session.session_id:
                            client.send_json(
                                resume_payload(
                                    self.bot_token,
                                    self.session.session_id,
                                    self.session.sequence,
                                )
                            )
                        else:
                            client.send_json(identify_payload(self.cfg, self.bot_token))
                    elif kind == "send_heartbeat":
                        client.send_json(heartbeat_payload(self.session.sequence))
                    elif kind == "dispatch":
                        if action["event_type"] in ("READY", "RESUMED"):
                            self._notify(True, "")
                        self.on_dispatch(str(action["event_type"]), action["data"])
                    elif kind == "reconnect":
                        break
            except FatalGatewayError as exc:
                self._notify(False, f"fatal_gateway_close:{exc.code}")
                return
            except (OSError, ConnectionError, ValueError):
                self._notify(False, "gateway_disconnected")
                self.stop_event.wait(timeout=backoff)
                backoff = min(backoff * 2.0, 60.0)
            finally:
                client.close()
        self._notify(False, "")
