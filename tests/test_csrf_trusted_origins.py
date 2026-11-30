"""Regression tests for CSRF_TRUSTED_ORIGINS and HTTPS reverse-proxy/ngrok login."""

from __future__ import annotations

from django.contrib.auth import get_user_model
from django.test import Client, override_settings

from project_v.settings import build_csrf_trusted_origins


def test_build_csrf_trusted_origins_derives_https_and_http_from_allowed_hosts() -> None:
    origins = build_csrf_trusted_origins(
        [
            "127.0.0.1",
            "localhost",
            "absurd-childless-bullseye.ngrok-free.dev ",
            ".ngrok-free.app",
            "*",
            "testserver",
        ],
        raw_extra="https://custom.example.com/",
    )
    assert "https://absurd-childless-bullseye.ngrok-free.dev" in origins
    assert "http://absurd-childless-bullseye.ngrok-free.dev" in origins
    assert "https://*.ngrok-free.app" in origins
    assert "http://*.ngrok-free.app" in origins
    assert "https://custom.example.com" in origins
    assert "https://*" not in origins
    assert "http://*" not in origins
    assert "https://testserver" not in origins


def test_ngrok_https_login_passes_csrf_and_rejects_untrusted_origin() -> None:
    user_model = get_user_model()
    user, created = user_model.objects.get_or_create(username="sofia_csrf_test")
    user.set_password("test-password-123")
    user.save()

    ngrok_host = "absurd-childless-bullseye.ngrok-free.dev"
    allowed = ["127.0.0.1", "localhost", ngrok_host, "testserver"]
    trusted = build_csrf_trusted_origins(allowed)

    try:
        with override_settings(
            ALLOWED_HOSTS=allowed,
            CSRF_TRUSTED_ORIGINS=trusted,
            SECURE_PROXY_SSL_HEADER=("HTTP_X_FORWARDED_PROTO", "https"),
        ):
            client = Client(enforce_csrf_checks=True)
            get_resp = client.get(
                "/login/",
                HTTP_HOST=ngrok_host,
                HTTP_X_FORWARDED_PROTO="https",
            )
            assert get_resp.status_code == 200
            csrf_token = client.cookies["csrftoken"].value

            # Untrusted cross-site origin must still be rejected with 403.
            bad_resp = client.post(
                "/login/",
                data={
                    "username": "sofia_csrf_test",
                    "password": "test-password-123",
                    "csrfmiddlewaretoken": csrf_token,
                },
                HTTP_HOST=ngrok_host,
                HTTP_ORIGIN="https://evil.example.com",
                HTTP_X_FORWARDED_PROTO="https",
            )
            assert bad_resp.status_code == 403

            # Trusted ngrok HTTPS origin must pass CSRF and log in cleanly.
            ok_resp = client.post(
                "/login/",
                data={
                    "username": "sofia_csrf_test",
                    "password": "test-password-123",
                    "csrfmiddlewaretoken": csrf_token,
                },
                HTTP_HOST=ngrok_host,
                HTTP_ORIGIN=f"https://{ngrok_host}",
                HTTP_REFERER=f"https://{ngrok_host}/login/",
                HTTP_X_FORWARDED_PROTO="https",
            )
            assert ok_resp.status_code == 302
            assert ok_resp["Location"] == "/"
    finally:
        if created:
            user.delete()
