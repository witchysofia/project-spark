"""Django settings for project-v.

Configured for local single-user development (Linux & cross-platform pathlib).
Django's default database is isolated strictly to data/db/django.sqlite so
companion trust-boundary SQLite stores maintain exact schema guards.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

SECRET_KEY = os.environ.get(
    "DJANGO_SECRET_KEY",
    "dev-only-insecure-secret-key-change-in-env",
)

DEBUG = os.environ.get("DJANGO_DEBUG", "1").strip().lower() in ("1", "true", "yes")

_raw_hosts = os.environ.get("DJANGO_ALLOWED_HOSTS", "127.0.0.1,localhost")
ALLOWED_HOSTS = [h.strip() for h in _raw_hosts.split(",") if h.strip()]
if "testserver" not in ALLOWED_HOSTS:
    ALLOWED_HOSTS.append("testserver")


def build_csrf_trusted_origins(
    allowed_hosts: list[str] | tuple[str, ...],
    raw_extra: str = "",
) -> list[str]:
    """Build Django `CSRF_TRUSTED_ORIGINS` from configured `ALLOWED_HOSTS` plus explicit env origins.

    Supports HTTPS reverse proxies / tunnels (such as ngrok) without disabling CSRF
    origin checks:
    - Plain hostnames (`foo.ngrok-free.dev`, `192.168.1.6`) -> `https://<host>` and `http://<host>`.
    - Leading-dot subdomain wildcards (`.ngrok-free.dev`) -> `https://*.ngrok-free.dev` and `http://*.ngrok-free.dev`.
    - Bare `*` and `testserver` are skipped so wildcard `ALLOWED_HOSTS` never opens CSRF to arbitrary sites.
    - Explicit entries in `DJANGO_CSRF_TRUSTED_ORIGINS` (comma-separated, with scheme) are appended verbatim.
    """
    origins: list[str] = []

    def _add(origin: str) -> None:
        cleaned = origin.strip().rstrip("/")
        if cleaned and cleaned not in origins:
            origins.append(cleaned)

    for raw_host in allowed_hosts:
        host = raw_host.strip()
        if not host or host in ("*", "testserver"):
            continue
        if "://" in host:
            _add(host)
            continue
        if host.startswith("."):
            host_pattern = f"*{host}"
        else:
            host_pattern = host
        _add(f"https://{host_pattern}")
        _add(f"http://{host_pattern}")

    for raw_origin in raw_extra.split(","):
        cleaned = raw_origin.strip()
        if cleaned and "://" in cleaned:
            _add(cleaned)

    return origins


CSRF_TRUSTED_ORIGINS = build_csrf_trusted_origins(
    ALLOWED_HOSTS,
    os.environ.get("DJANGO_CSRF_TRUSTED_ORIGINS", ""),
)

# Honor HTTPS scheme forwarded by reverse proxies / local tunnels (e.g., ngrok, Tailscale Funnel).
SECURE_PROXY_SSL_HEADER = ("HTTP_X_FORWARDED_PROTO", "https")

# Silent automated-scanner probe blocking (0-byte 502 + quiet server logs)
# and optional public stealth knock gate (`https://<host>/?k=<key>`).
COMPANION_BLOCK_PROBES = os.environ.get("COMPANION_BLOCK_PROBES", "1").strip().lower() in (
    "1",
    "true",
    "yes",
)
COMPANION_QUIET_PROBE_LOGS = os.environ.get("COMPANION_QUIET_PROBE_LOGS", "1").strip().lower() in (
    "1",
    "true",
    "yes",
)
COMPANION_PUBLIC_KNOCK_KEY = os.environ.get("COMPANION_PUBLIC_KNOCK_KEY", "").strip()
COMPANION_NATIVE_THINKING_DEBUG = os.environ.get(
    "COMPANION_NATIVE_THINKING_DEBUG", "0"
).strip().lower() in ("1", "true", "yes")
COMPANION_SCRATCHPAD_DEBUG = os.environ.get(
    "COMPANION_SCRATCHPAD_DEBUG", "0"
).strip().lower() in ("1", "true", "yes")

# Reverse-proxy IPs or CIDRs trusted to forward X-Forwarded-For (rightmost untrusted hop wins).
_raw_trusted_proxies = os.environ.get("COMPANION_TRUSTED_PROXY_IPS", "127.0.0.1,::1")
TRUSTED_PROXY_IPS: tuple[str, ...] = tuple(
    ip.strip() for ip in _raw_trusted_proxies.split(",") if ip.strip()
)

INSTALLED_APPS = [
    "django.contrib.admin",
    "django.contrib.auth",
    "django.contrib.contenttypes",
    "django.contrib.sessions",
    "django.contrib.messages",
    "django.contrib.staticfiles",
    "companion.apps.CompanionConfig",
]

MIDDLEWARE = [
    "companion.middleware.ProbeBlockMiddleware",
    "django.middleware.security.SecurityMiddleware",
    "django.contrib.sessions.middleware.SessionMiddleware",
    "django.middleware.common.CommonMiddleware",
    "django.middleware.csrf.CsrfViewMiddleware",
    "django.contrib.auth.middleware.AuthenticationMiddleware",
    "companion.entity_middleware.EntityContextMiddleware",
    "django.contrib.messages.middleware.MessageMiddleware",
    "django.middleware.clickjacking.XFrameOptionsMiddleware",
]

ROOT_URLCONF = "project_v.urls"

TEMPLATES = [
    {
        "BACKEND": "django.template.backends.django.DjangoTemplates",
        "DIRS": [],
        "APP_DIRS": True,
        "OPTIONS": {
            "context_processors": [
                "django.template.context_processors.debug",
                "django.template.context_processors.request",
                "django.contrib.auth.context_processors.auth",
                "django.contrib.messages.context_processors.messages",
            ],
        },
    },
]

WSGI_APPLICATION = "project_v.wsgi.application"
ASGI_APPLICATION = "project_v.asgi.application"

# Companion path configuration (overridable in tests)
COMPANION_CONFIG_DIR = BASE_DIR / "config"
COMPANION_DATA_DIR = BASE_DIR / "data"
COMPANION_STATIC_DIR = BASE_DIR / "static"

_DJANGO_DB_ENV = os.environ.get("DJANGO_DB_PATH", "").strip()
if _DJANGO_DB_ENV:
    _DJANGO_DB_PATH = Path(_DJANGO_DB_ENV)
    _DJANGO_DB_PATH.parent.mkdir(parents=True, exist_ok=True)
else:
    _DJANGO_DB_DIR = COMPANION_DATA_DIR / "db"
    _DJANGO_DB_DIR.mkdir(parents=True, exist_ok=True)
    _DJANGO_DB_PATH = _DJANGO_DB_DIR / "django.sqlite"

# Django owns ONLY django.sqlite. Never mix turns/ops/locks/outbound here.
DATABASES = {
    "default": {
        "ENGINE": "django.db.backends.sqlite3",
        "NAME": _DJANGO_DB_PATH,
    }
}

LANGUAGE_CODE = "en-us"
TIME_ZONE = "UTC"
USE_I18N = True
USE_TZ = True

STATIC_URL = "/static/"
STATICFILES_DIRS = [COMPANION_STATIC_DIR]

LOGIN_URL = "/login/"
LOGIN_REDIRECT_URL = "/"
LOGOUT_REDIRECT_URL = "/login/"

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# Structured rotating server log (`data/logs/server.log`) with automatic secret redaction.
_SERVER_LOG_DIR = (
    Path(_DJANGO_DB_ENV).parent.parent / "logs"
    if _DJANGO_DB_ENV
    else COMPANION_DATA_DIR / "logs"
)
_SERVER_LOG_DIR.mkdir(parents=True, exist_ok=True)
_SERVER_LOG_PATH = _SERVER_LOG_DIR / "server.log"

LOGGING = {
    "version": 1,
    "disable_existing_loggers": False,
    "filters": {
        "redact_secrets": {
            "()": "companion.logging_store.RedactingFilter",
        },
        "quiet_probes": {
            "()": "companion.middleware.QuietProbeLogFilter",
        },
    },
    "formatters": {
        "standard": {
            "format": "%(asctime)s [%(levelname)s] %(name)s: %(message)s",
            "datefmt": "%Y-%m-%dT%H:%M:%SZ",
        },
    },
    "handlers": {
        "console": {
            "class": "logging.StreamHandler",
            "formatter": "standard",
            "filters": ["quiet_probes", "redact_secrets"],
        },
        "server_file": {
            "class": "logging.handlers.RotatingFileHandler",
            "filename": str(_SERVER_LOG_PATH),
            "maxBytes": 2 * 1024 * 1024,
            "backupCount": 3,
            "encoding": "utf-8",
            "delay": True,
            "formatter": "standard",
            "filters": ["quiet_probes", "redact_secrets"],
        },
    },
    "loggers": {
        "django": {
            "handlers": ["console", "server_file"],
            "level": "INFO",
            "propagate": False,
        },
        "django.request": {
            "handlers": ["console", "server_file"],
            "level": "WARNING",
            "propagate": False,
        },
        "django.server": {
            "handlers": ["console", "server_file"],
            "level": "INFO",
            "propagate": False,
        },
        "companion": {
            "handlers": ["console", "server_file"],
            "level": "INFO",
            "propagate": False,
        },
    },
}
