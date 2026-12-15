"""Silent scanner/probe blocking + optional public stealth knock gate (`COMPANION_PUBLIC_KNOCK_KEY`).

1. **Scanner Probe Blocking (`COMPANION_BLOCK_PROBES`, default `True`):**
   Drops automated vulnerability-scanner paths (`/.env`, `/.git/HEAD`,
   `/wp-config.php`, `/dump.sql`, `/actuator/heapdump`, path-traversal strings)
   with an immediate 0-byte HTTP 502 (matching a dead backend behind Tailscale
   Funnel) before session/auth/URL dispatch.
2. **Public Stealth Knock Gate (`COMPANION_PUBLIC_KNOCK_KEY`, optional):**
   When configured in `.env`, any request arriving over a public hostname or
   with Tailscale's `Tailscale-Funnel-Request` header MUST carry a valid
   HMAC-signed `HttpOnly` gate cookie (`pv_gate`). Without it, **every** URL —
   including `/` and `/login/` — returns a silent 0-byte HTTP 502 (no login
   form, no static portrait preloads, no CSRF cookie, no access-log spam).
   Invited users open `https://<host>/?k=<key>` once to set the cookie and
   redirect cleanly (stripping `?k=` from the URL). Direct local/LAN/Tailnet-IP
   requests without `Tailscale-Funnel-Request` bypass the gate automatically.
3. **Quiet Probe Log Filter (`COMPANION_QUIET_PROBE_LOGS`, default `True`):**
   Suppresses blocked 0-byte `502` and scanner-probe lines from `django.server`
   and `django.request` logs while keeping real gated traffic and `500` errors visible.
"""

from __future__ import annotations

import hashlib
import hmac
import ipaddress
import logging
import re
from collections.abc import Callable
from urllib.parse import unquote, urlencode

from django.conf import settings
from django.http import HttpRequest, HttpResponse, HttpResponseRedirect

KNOCK_COOKIE_NAME = "pv_gate"
KNOCK_QUERY_PARAM = "k"
KNOCK_HEADER_NAME = "HTTP_X_COMPANION_KNOCK"
KNOCK_COOKIE_MAX_AGE = 60 * 60 * 24 * 30  # 30 days

_LOCAL_HOSTNAMES: frozenset[str] = frozenset({"localhost", "testserver"})

_PROBE_PREFIXES: tuple[str, ...] = (
    "/wp-admin",
    "/wp-login",
    "/wp-content",
    "/wp-includes",
    "/wp-config",
    "/wordpress",
    "/_vti_pvt",
    "/_vti_bin",
    "/actuator",
    "/server-status",
    "/server-info",
    "/console",
    "/phpmyadmin",
    "/pma",
    "/cgi-bin",
    "/vendor/",
    "/storage/",
    "/meta-inf",
    "/web-inf",
    "/autodiscover",
    "/xmlrpc",
    "/json/version",
    "/download/resources",
)

_PROBE_EXACT_PATHS: frozenset[str] = frozenset(
    {
        "/server",
        "/secrets.json",
        "/config.json",
        "/env.json",
        "/credentials.json",
        "/package.json",
        "/composer.json",
        "/server-status",
        "/server-info",
        "/console",
        "/console/",
    }
)

_PROBE_EXTENSIONS: tuple[str, ...] = (
    ".php",
    ".phtml",
    ".asp",
    ".aspx",
    ".jsp",
    ".jspx",
    ".cgi",
    ".pl",
    ".sql",
    ".sqlite",
    ".sqlite3",
    ".db",
    ".bak",
    ".old",
    ".orig",
    ".swp",
    ".zip",
    ".tar",
    ".gz",
    ".tgz",
    ".7z",
    ".rar",
    ".key",
    ".pem",
    ".crt",
    ".p12",
    ".pwd",
    ".env",
    ".yml",
    ".yaml",
    ".xml",
    ".ini",
    ".conf",
    ".log",
    ".sh",
    ".bat",
    ".ps1",
    ".exe",
)

_SERVER_LOG_REQ_RE = re.compile(r'"[A-Z]+\s+([^\s"]+)\s+HTTP/[\d.]+"(?:\s+(\d{3})\s+(\d+|-))?')


def _strip_host_port(raw_host: str) -> str:
    host = (raw_host or "").strip().lower()
    if not host:
        return ""
    if host.startswith("["):
        # IPv6 literal like `[::1]:8000`
        end_bracket = host.find("]")
        return host[1:end_bracket] if end_bracket != -1 else host
    if ":" in host:
        return host.split(":", 1)[0]
    return host


def _is_local_or_private_host(raw_host: str) -> bool:
    host = _strip_host_port(raw_host)
    if not host:
        return True
    if host in _LOCAL_HOSTNAMES:
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    # Loopback (127.x, ::1), RFC1918 LAN (192.168.x, 10.x, 172.16-31.x),
    # and Tailscale CGNAT (100.64.0.0/10 — private Tailnet IP, NOT public Funnel).
    cgnat = ipaddress.ip_network("100.64.0.0/10")
    return bool(ip.is_loopback or ip.is_private or (ip.version == 4 and ip in cgnat))


def compute_knock_cookie_token(knock_key: str) -> str:
    """Derive an HMAC-SHA256 cookie token bound to `SECRET_KEY` and `knock_key`."""
    secret = str(getattr(settings, "SECRET_KEY", "")).encode("utf-8")
    msg = f"{KNOCK_COOKIE_NAME}:{knock_key}".encode("utf-8")
    return hmac.new(secret, msg, hashlib.sha256).hexdigest()


def is_scanner_probe_path(raw_path: str) -> bool:
    """Return True if `raw_path` matches known automated scanner/secret probe patterns."""
    if not raw_path:
        return False

    path_only = raw_path.split("?", 1)[0]
    decoded = unquote(path_only)
    lower_raw = path_only.lower()
    lower = decoded.lower()

    if ".." in lower_raw or ".." in lower or "\\" in lower:
        return True

    segments = [seg for seg in lower.split("/") if seg]
    for seg in segments:
        if seg.startswith(".") and seg != ".well-known":
            return True

    if lower in _PROBE_EXACT_PATHS:
        return True

    for prefix in _PROBE_PREFIXES:
        if lower == prefix or lower.startswith(prefix + "/") or (
            prefix.endswith("/") and lower.startswith(prefix)
        ):
            return True

    if segments:
        leaf = segments[-1]
        for ext in _PROBE_EXTENSIONS:
            if leaf.endswith(ext):
                return True

    return False


def _silent_drop_response() -> HttpResponse:
    """Return a minimal 0-byte 502 matching a stopped backend behind Tailscale Funnel."""
    resp = HttpResponse(b"", status=502, content_type="text/plain")
    if getattr(settings, "COMPANION_QUIET_PROBE_LOGS", True):
        # Prevent Django's BaseHandler.get_response() from logging
        # `[ERROR] django.request: Bad Gateway: <path>` on intentional stealth drops.
        resp._has_been_logged = True  # type: ignore[attr-defined]
    return resp


class ProbeBlockMiddleware:
    """Block automated scanner probes and enforce optional public stealth knock gate."""

    def __init__(self, get_response: Callable[[HttpRequest], HttpResponse]) -> None:
        self.get_response = get_response

    def __call__(self, request: HttpRequest) -> HttpResponse:
        path = request.path_info or request.path

        if getattr(settings, "COMPANION_BLOCK_PROBES", True):
            if is_scanner_probe_path(path):
                return _silent_drop_response()

        knock_key = str(getattr(settings, "COMPANION_PUBLIC_KNOCK_KEY", "") or "").strip()
        if knock_key:
            is_funnel = bool(request.META.get("HTTP_TAILSCALE_FUNNEL_REQUEST"))
            raw_host = request.META.get("HTTP_HOST", "")
            requires_knock = is_funnel or not _is_local_or_private_host(raw_host)
            if requires_knock:
                expected_token = compute_knock_cookie_token(knock_key)
                cookie_val = str(request.COOKIES.get(KNOCK_COOKIE_NAME) or "")
                header_val = str(request.META.get(KNOCK_HEADER_NAME) or "").strip()
                has_valid_cookie = bool(cookie_val and hmac.compare_digest(cookie_val, expected_token))
                has_valid_header = bool(header_val and hmac.compare_digest(header_val, knock_key))
                has_valid_correspondent_bearer = False
                if not (has_valid_cookie or has_valid_header) and path.startswith("/api/correspondent/"):
                    raw_auth = str(request.META.get("HTTP_AUTHORIZATION") or "").strip()
                    if raw_auth.lower().startswith("bearer "):
                        from companion.correspondent_tokens import verify_correspondent_bearer_token

                        bearer_secret = raw_auth[7:].strip()
                        if verify_correspondent_bearer_token(bearer_secret) is not None:
                            has_valid_correspondent_bearer = True
                if not (has_valid_cookie or has_valid_header or has_valid_correspondent_bearer):
                    provided = str(request.GET.get(KNOCK_QUERY_PARAM) or "")
                    if provided and hmac.compare_digest(provided, knock_key):
                        remaining = [
                            (k, v)
                            for k, v in request.GET.items()
                            if k != KNOCK_QUERY_PARAM
                        ]
                        clean_target = path or "/"
                        if remaining:
                            clean_target = f"{clean_target}?{urlencode(remaining)}"
                        resp = HttpResponseRedirect(clean_target)
                        resp.set_cookie(
                            KNOCK_COOKIE_NAME,
                            expected_token,
                            max_age=KNOCK_COOKIE_MAX_AGE,
                            httponly=True,
                            samesite="Lax",
                            secure=request.is_secure() or is_funnel,
                        )
                        return resp
                    return _silent_drop_response()

        return self.get_response(request)


class QuietProbeLogFilter(logging.Filter):
    """Drop blocked 0-byte 502 stealth drops and scanner-probe lines from server logs."""

    def filter(self, record: logging.LogRecord) -> bool:
        if not getattr(settings, "COMPANION_QUIET_PROBE_LOGS", True):
            return True
        if record.name not in ("django.server", "django.request"):
            return True
        try:
            msg = record.getMessage()
        except Exception:
            return True

        # `django.server`: '"GET /.env HTTP/1.1" 502 0' or '"GET / HTTP/1.1" 502 0'
        match = _SERVER_LOG_REQ_RE.search(msg)
        if match:
            req_path = match.group(1)
            status_code = match.group(2) or ""
            byte_len = match.group(3) or ""
            if isinstance(record.args, tuple) and len(record.args) >= 3:
                status_code = str(record.args[1])
                byte_len = str(record.args[2])
            if status_code == "502" and byte_len in ("0", "-"):
                return False
            if is_scanner_probe_path(req_path) and status_code in ("", "400", "403", "404", "502"):
                return False

        # `django.request`: 'Not Found: /.env' or 'Forbidden: /.env'
        if record.name == "django.request":
            for prefix in ("Not Found: ", "Forbidden: "):
                if msg.startswith(prefix):
                    req_path = msg[len(prefix) :].strip()
                    if is_scanner_probe_path(req_path):
                        return False

        return True
