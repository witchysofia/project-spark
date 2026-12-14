"""Pure ASGI WebSocket entrypoint for primary-only Gemini Live voice calls.

Enforces before `websocket.accept`:
1. Origin / Host check (Cross-Site WebSocket Hijacking protection).
2. Authenticated Django session cookie + valid session auth hash.
3. Strict primary-user gate (`is_primary_user(user)` -> 4403 otherwise).
4. Multi-entity slug resolution & `ContextVar` binding (`companion.entities`).
5. Configured `live` tier (`supports_live_audio=True`) and session ownership check.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Awaitable, Callable
from http.cookies import SimpleCookie
from typing import Any
from urllib.parse import urlparse

from asgiref.sync import sync_to_async
from django.conf import settings
from django.contrib.auth import BACKEND_SESSION_KEY, HASH_SESSION_KEY, SESSION_KEY, get_user_model
from django.utils.crypto import constant_time_compare

from companion.auth import is_primary_user, resolve_speaker_from_user
from companion.config import load_companion_config, load_models_config
from companion.entities import (
    EntityContext,
    entity_context,
    is_multi_entity_mode,
    resolve_entity_with_alias,
)
from companion.guards.db import get_session, open_turns_db

_logger = logging.getLogger("companion.live.ws")

_WS_ROOM_RE = re.compile(
    r"^/e/(?P<entity_slug>[A-Za-z0-9_-]+)/ws/sessions/(?P<session_id>[A-Za-z0-9_-]+)/live/?$"
)
_WS_ROOT_RE = re.compile(
    r"^/ws/sessions/(?P<session_id>[A-Za-z0-9_-]+)/live/?$"
)


def parse_live_ws_path(path: str) -> tuple[str | None, str] | None:
    """Return `(entity_slug_or_none, session_id)` if `path` matches a Live WS route."""
    cleaned = str(path or "").strip()
    m = _WS_ROOM_RE.match(cleaned)
    if m:
        return m.group("entity_slug"), m.group("session_id")
    m = _WS_ROOT_RE.match(cleaned)
    if m:
        return None, m.group("session_id")
    return None


def _get_header(scope: dict[str, Any], name: bytes) -> str:
    target = name.lower()
    for raw_k, raw_v in scope.get("headers") or ():
        if raw_k.lower() == target:
            try:
                return raw_v.decode("latin-1").strip()
            except Exception:
                return ""
    return ""


def is_origin_allowed(scope: dict[str, Any]) -> bool:
    """Validate `Origin` against the request `Host` and Django `ALLOWED_HOSTS`."""
    origin = _get_header(scope, b"origin")
    if not origin:
        # Allow non-browser / test clients omitting Origin; browsers always send Origin.
        return True
    try:
        parsed = urlparse(origin)
        origin_host = (parsed.hostname or "").lower()
    except Exception:
        return False
    if not origin_host:
        return False

    host_header = _get_header(scope, b"host").lower()
    host_only = host_header.split(":", 1)[0] if host_header else ""
    if host_only and origin_host == host_only:
        return True

    allowed = [str(h).lower().lstrip(".") for h in getattr(settings, "ALLOWED_HOSTS", [])]
    if "*" in allowed:
        return True
    if origin_host in ("localhost", "127.0.0.1", "::1") and host_only in (
        "localhost",
        "127.0.0.1",
        "::1",
        "",
    ):
        return True
    return origin_host in allowed


def _authenticate_scope_sync(scope: dict[str, Any]) -> Any | None:
    """Resolve authenticated Django user from the WebSocket `Cookie` header."""
    # Support tests injecting a pre-authenticated user onto scope.
    injected_user = scope.get("user")
    if injected_user is not None and getattr(injected_user, "is_authenticated", False):
        return injected_user

    raw_cookie = _get_header(scope, b"cookie")
    if not raw_cookie:
        return None
    cookie = SimpleCookie()
    try:
        cookie.load(raw_cookie)
    except Exception:
        return None
    cookie_name = getattr(settings, "SESSION_COOKIE_NAME", "sessionid")
    morsel = cookie.get(cookie_name)
    if morsel is None or not morsel.value:
        return None

    from importlib import import_module

    engine = import_module(settings.SESSION_ENGINE)
    session = engine.SessionStore(morsel.value)
    user_id = session.get(SESSION_KEY)
    backend = session.get(BACKEND_SESSION_KEY)
    if not user_id or not backend:
        return None

    UserModel = get_user_model()
    try:
        user = UserModel._default_manager.get(pk=user_id)
    except UserModel.DoesNotExist:
        return None
    if not getattr(user, "is_active", True):
        return None

    session_hash = session.get(HASH_SESSION_KEY)
    if session_hash:
        expected_hash = user.get_session_auth_hash()
        if not constant_time_compare(str(session_hash), str(expected_hash)):
            return None
    return user


def _validate_live_handshake_sync(
    *,
    scope: dict[str, Any],
    entity_slug: str | None,
    session_id: str,
) -> tuple[int | None, str, dict[str, Any] | None]:
    """Run all sync DB/config checks before accepting the WebSocket.

    Returns `(close_code_or_none, reason, context_dict_or_none)`.
    """
    if not is_origin_allowed(scope):
        return 4403, "Origin not allowed.", None

    user = _authenticate_scope_sync(scope)
    if user is None:
        return 4401, "Authentication required.", None

    if not is_primary_user(user):
        return 4403, "Primary user access required for Live voice calls.", None

    ent_ctx: EntityContext | None = None
    if entity_slug:
        if not is_multi_entity_mode():
            return 4404, "Multi-entity house mode is not configured.", None
        resolved, _was_alias = resolve_entity_with_alias(entity_slug)
        if resolved is None or not resolved.enabled:
            return 4404, f"Unknown or disabled entity room: {entity_slug}", None
        ent_ctx = resolved
    elif is_multi_entity_mode():
        return 4403, "Multi-entity room prefix /e/<slug>/ required.", None

    with entity_context(ent_ctx):
        try:
            models_cfg = load_models_config()
            companion_cfg = load_companion_config()
        except Exception as exc:
            return 4500, f"Configuration error: {exc}", None

        live_tier = models_cfg.get_live_tier()
        if live_tier is None:
            return 4404, "Live audio tier is not configured.", None

        speaker = resolve_speaker_from_user(user)
        con = open_turns_db()
        try:
            sess = get_session(con, session_id)
        finally:
            con.close()
        if sess is None:
            return 4404, "Session not found.", None
        owner = str(sess.get("owner_username") or "").strip().lower()
        if owner and owner != speaker.username.lower():
            return 4404, "Session not found.", None

    return None, "", {
        "user": user,
        "speaker": speaker,
        "entity_ctx": ent_ctx,
        "session_id": session_id,
        "models_cfg": models_cfg,
        "companion_cfg": companion_cfg,
        "live_tier": live_tier,
    }


async def handle_live_websocket(
    scope: dict[str, Any],
    receive: Callable[[], Awaitable[dict[str, Any]]],
    send: Callable[[dict[str, Any]], Awaitable[None]],
    *,
    session_runner: Callable[..., Awaitable[None]] | None = None,
) -> None:
    """ASGI WebSocket handler for `/ws/sessions/<id>/live/` and `/e/<slug>/ws/sessions/<id>/live/`."""
    parsed = parse_live_ws_path(scope.get("path", ""))
    if parsed is None:
        await send({"type": "websocket.close", "code": 4404, "reason": "Unknown WebSocket route"})
        return

    entity_slug, session_id = parsed
    close_code, reason, ctx_data = await sync_to_async(
        _validate_live_handshake_sync, thread_sensitive=False
    )(scope=scope, entity_slug=entity_slug, session_id=session_id)

    if close_code is not None or ctx_data is None:
        await send({"type": "websocket.close", "code": close_code or 4403, "reason": reason[:120]})
        return

    await send({"type": "websocket.accept"})

    runner = session_runner
    if runner is None:
        from companion.live.session import run_live_voice_session

        runner = run_live_voice_session

    ent_ctx: EntityContext | None = ctx_data["entity_ctx"]
    with entity_context(ent_ctx):
        try:
            await runner(
                receive=receive,
                send=send,
                session_id=session_id,
                speaker=ctx_data["speaker"],
                models_cfg=ctx_data["models_cfg"],
                companion_cfg=ctx_data["companion_cfg"],
                live_tier=ctx_data["live_tier"],
                entity_ctx=ent_ctx,
            )
        except Exception:
            _logger.exception("Unhandled error in Live WebSocket session %s", session_id)
            try:
                await send(
                    {
                        "type": "websocket.close",
                        "code": 1011,
                        "reason": "Internal live session error",
                    }
                )
            except Exception:
                pass
