"""Tests for silent scanner probe blocking, Option B stealth knock gate, quiet log filter, and DEBUG=False static serving."""

from __future__ import annotations

import logging

import pytest
from django.test import Client, override_settings

from companion.logging_store import redact_secrets
from companion.middleware import KNOCK_COOKIE_NAME, QuietProbeLogFilter, is_scanner_probe_path


@pytest.mark.parametrize(
    "probe_path",
    [
        "/.env",
        "/.env.production",
        "/api/.env",
        "/.git/HEAD",
        "/.svn/wc.db",
        "/.ssh/id_rsa",
        "/.ssh/id_ed25519",
        "/.bash_history",
        "/.npmrc",
        "/.vscode/sftp.json",
        "/_vti_pvt/service.pwd",
        "/config.xml",
        "/storage/logs/laravel.log",
        "/user_secrets.yml",
        "/wp-admin/setup-config.php",
        "/wp-config.php",
        "/phpinfo.php",
        "/docker-compose.yml",
        "/config.php",
        "/dump.sql",
        "/server.key",
        "/backup.sql",
        "/database.sql",
        "/database_backup.sql",
        "/backup.zip",
        "/backup.tar.gz",
        "/actuator/heapdump",
        "/secrets.json",
        "/console/",
        "/server",
        "/server-status",
        "/json/version",
        "/download/resources/jira.webresources:color-picker-popup/images/..::..::..::META-INF::pom.properties",
        "/static/../../.env",
    ],
)
def test_scanner_probes_dropped_with_empty_502(probe_path: str) -> None:
    assert is_scanner_probe_path(probe_path) is True
    client = Client()
    resp = client.get(probe_path)
    assert resp.status_code == 502
    assert resp.content == b""


@pytest.mark.parametrize(
    "legit_path",
    [
        "/",
        "/login/",
        "/logout/",
        "/sessions/new/",
        "/sessions/abc123/",
        "/sessions/abc123/attachments/att_1/",
        "/turns/t1/stream/",
        "/drawers/drafts/",
        "/drafts/draft_123/diff/",
        "/drawers/diary/",
        "/drawers/shelf/",
        "/api/menu-status/",
        "/api/menu-status/stream/",
        "/static/css/app.css",
        "/static/js/htmx.min.js",
        "/static/portraits/neutral.png",
        "/.well-known/security.txt",
    ],
)
def test_legitimate_routes_are_never_flagged_as_probes(legit_path: str) -> None:
    assert is_scanner_probe_path(legit_path) is False


def test_probe_blocking_can_be_toggled_off() -> None:
    client = Client()
    with override_settings(COMPANION_BLOCK_PROBES=False):
        resp = client.get("/.env")
        assert resp.status_code == 404


def test_option_b_stealth_knock_gate_hides_all_public_routes_until_knock() -> None:
    client = Client()
    public_host = "ruby.taile6a71d.ts.net"
    with override_settings(
        ALLOWED_HOSTS=[public_host, "127.0.0.1", "localhost", "testserver"],
        COMPANION_PUBLIC_KNOCK_KEY="s3cret-knock-token",
    ):
        # 1. Un-gated public visitor sees silent 0-byte 502 on EVERY route (/, /login/, /static/)!
        for path in ("/", "/login/", "/static/css/app.css", "/favicon.ico"):
            r = client.get(path, HTTP_HOST=public_host)
            assert r.status_code == 502
            assert r.content == b""

        # 2. Wrong knock key still gets silent 0-byte 502.
        bad = client.get("/?k=wrong-key", HTTP_HOST=public_host)
        assert bad.status_code == 502
        assert bad.content == b""

        # 3. Direct localhost bypasses knock gate automatically, UNLESS Tailscale-Funnel-Request is set!
        local_ok = client.get("/login/", HTTP_HOST="127.0.0.1:8000")
        assert local_ok.status_code == 200
        spoofed_funnel = client.get(
            "/login/",
            HTTP_HOST="127.0.0.1:8000",
            HTTP_TAILSCALE_FUNNEL_REQUEST="?1",
        )
        assert spoofed_funnel.status_code == 502
        assert spoofed_funnel.content == b""

        # 4. Valid knock sets HttpOnly cookie and strips `?k=` from URL via clean 302 redirect!
        knock = client.get(
            "/?k=s3cret-knock-token",
            HTTP_HOST=public_host,
            HTTP_X_FORWARDED_PROTO="https",
        )
        assert knock.status_code == 302
        assert knock["Location"] == "/"
        assert "s3cret-knock-token" not in knock["Location"]
        assert KNOCK_COOKIE_NAME in client.cookies
        assert client.cookies[KNOCK_COOKIE_NAME]["httponly"] is True
        assert client.cookies[KNOCK_COOKIE_NAME]["secure"] is True

        # 5. Subsequent public requests with cookie work normally!
        login_after = client.get("/login/", HTTP_HOST=public_host)
        assert login_after.status_code == 200
        # Scanner probes remain blocked even with a valid gate cookie!
        probe_after = client.get("/.env", HTTP_HOST=public_host)
        assert probe_after.status_code == 502
        assert probe_after.content == b""


def test_debug_false_serves_static_and_hides_urlconf_on_404() -> None:
    client = Client()
    with override_settings(DEBUG=False):
        login_resp = client.get("/login/")
        assert login_resp.status_code == 200

        # Non-probe unknown URL returns compact 404 without leaking project URL routes.
        missing_resp = client.get("/definitely-not-a-real-route")
        assert missing_resp.status_code == 404
        assert b"drawers/diary" not in missing_resp.content
        assert b"URLconf" not in missing_resp.content

        # Static assets serve cleanly under DEBUG=False via project_v.urls static fallback.
        import importlib
        from django.urls import clear_url_caches
        from project_v import urls as root_urls

        importlib.reload(root_urls)
        clear_url_caches()
        css_resp = client.get("/static/css/app.css")
        assert css_resp.status_code == 200
        assert len(b"".join(css_resp.streaming_content)) > 100


def test_quiet_probe_log_filter_and_knock_key_redaction() -> None:
    flt = QuietProbeLogFilter()

    # Silent 0-byte 502 drop (whether probe OR un-gated public root `/`) is suppressed from logs!
    stealth_root = logging.LogRecord(
        name="django.server",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg='"%s" %s %s',
        args=("GET / HTTP/1.1", "502", "0"),
        exc_info=None,
    )
    assert flt.filter(stealth_root) is False

    probe_req = logging.LogRecord(
        name="django.request",
        level=logging.WARNING,
        pathname=__file__,
        lineno=1,
        msg="Not Found: %s",
        args=("/wp-config.php",),
        exc_info=None,
    )
    assert flt.filter(probe_req) is False

    # Legitimate gated /login/ traffic and real 500 errors MUST remain visible!
    login_srv = logging.LogRecord(
        name="django.server",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg='"%s" %s %s',
        args=("POST /login/ HTTP/1.1", "200", "5000"),
        exc_info=None,
    )
    assert flt.filter(login_srv) is True

    real_500 = logging.LogRecord(
        name="django.server",
        level=logging.ERROR,
        pathname=__file__,
        lineno=1,
        msg='"%s" %s %s',
        args=("GET /login/ HTTP/1.1", "500", "200"),
        exc_info=None,
    )
    assert flt.filter(real_500) is True

    # Knock key in URL query string is scrubbed by RedactingFilter / redact_secrets!
    assert redact_secrets('"GET /?k=my-secret-knock HTTP/1.1" 302 0') == '"GET /?k=[REDACTED] HTTP/1.1" 302 0'


def test_silent_drops_emit_zero_django_request_error_logs() -> None:
    """Intentional 0-byte 502 drops must NOT spam `[ERROR] django.request: Bad Gateway`."""
    client = Client()
    public_host = "ruby.taile6a71d.ts.net"
    req_logger = logging.getLogger("django.request")
    captured: list[logging.LogRecord] = []

    class _ListHandler(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            captured.append(record)

    handler = _ListHandler()
    req_logger.addHandler(handler)
    try:
        with override_settings(
            ALLOWED_HOSTS=[public_host, "127.0.0.1", "localhost", "testserver"],
            COMPANION_PUBLIC_KNOCK_KEY="s3cret-knock-token",
            COMPANION_QUIET_PROBE_LOGS=True,
        ):
            r1 = client.get("/.env")
            r2 = client.get("/", HTTP_HOST=public_host)
            r3 = client.head("/", HTTP_HOST=public_host)
        assert (r1.status_code, r2.status_code, r3.status_code) == (502, 502, 502)
        assert captured == []

        # Sanity-check the harness: with quiet logs disabled, Django DOES log the 502.
        with override_settings(
            ALLOWED_HOSTS=[public_host, "127.0.0.1", "localhost", "testserver"],
            COMPANION_PUBLIC_KNOCK_KEY="s3cret-knock-token",
            COMPANION_QUIET_PROBE_LOGS=False,
        ):
            r4 = client.get("/.env")
        assert r4.status_code == 502
        assert len(captured) == 1
        assert "Bad Gateway" in captured[0].getMessage()
    finally:
        req_logger.removeHandler(handler)
