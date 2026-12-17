"""Tests for the pull-only external Correspondent Mailbox role, confinement, and HTTP API."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import Client, override_settings

from companion.auth import is_correspondent_user, is_primary_user
from companion.entities import create_entity_room, entity_context
from companion.memory.mailbox import (
    DELIVERY_MODE_EXTERNAL,
    host_decide_outbound_letter,
    open_mailbox_letter,
    queue_outbound_letter,
    withdraw_outbound_letter,
)


def _basic_auth_header(username: str, password: str) -> str:
    token = base64.b64encode(f"{username}:{password}".encode("utf-8")).decode("ascii")
    return f"Basic {token}"


def _setup_two_room_house(tmp_path: Path):
    alpha = create_entity_room(
        "alpha",
        display_name="Alpha",
        primary_username="hostuser",
        primary_display_name="Host",
        timezone_name="UTC",
        theme_preset="nocturnal_crimson",
        base_dir=tmp_path,
    )
    beta = create_entity_room(
        "beta",
        display_name="Beta",
        primary_username="hostuser",
        primary_display_name="Host",
        timezone_name="UTC",
        theme_preset="pastel_lavender",
        base_dir=tmp_path,
    )
    return alpha, beta


def test_create_user_correspondent_flag_and_mutual_exclusivity() -> None:
    call_command(
        "create_user",
        "penpal",
        display_name="Pen Pal",
        password="strong-secret-password-123",
        correspondent=True,
    )
    User = get_user_model()
    user = User.objects.get(username="penpal")
    assert user.first_name == "Pen Pal"
    assert is_correspondent_user(user) is True
    assert is_primary_user(user) is False
    assert user.is_staff is False

    with pytest.raises(CommandError):
        call_command(
            "create_user",
            "badcombo1",
            password="secret-password-123",
            correspondent=True,
            primary=True,
        )
    with pytest.raises(CommandError):
        call_command(
            "create_user",
            "badcombo2",
            password="secret-password-123",
            correspondent=True,
            family=True,
        )
    with pytest.raises(CommandError):
        call_command(
            "create_user",
            "badcombo3",
            password="secret-password-123",
            correspondent=True,
            staff=True,
        )


def test_correspondent_confinement_blocks_house_and_room_routes(tmp_path: Path) -> None:
    _setup_two_room_house(tmp_path)
    call_command(
        "create_user",
        "penpal",
        display_name="Pen Pal",
        password="penpal-password-123",
        correspondent=True,
    )

    with override_settings(BASE_DIR=tmp_path, COMPANION_DATA_DIR=tmp_path / "data"):
        client = Client()
        assert client.login(username="penpal", password="penpal-password-123") is True

        for blocked_path in (
            "/",
            "/house/correspondence/",
            "/house/usage/",
            "/e/alpha/",
            "/e/alpha/sessions/new/",
            "/e/alpha/drawers/mailbox/",
            "/e/alpha/api/menu-status/",
        ):
            resp = client.get(blocked_path)
            assert resp.status_code == 403, f"expected 403 on {blocked_path}, got {resp.status_code}"

        # Still allowed to reach the correspondent status endpoint via session auth.
        ok_resp = client.get("/api/correspondent/mailbox/status/")
        assert ok_resp.status_code == 200
        assert ok_resp.json()["correspondent"] == "penpal"


def test_correspondent_auth_rbac_and_knock_header(tmp_path: Path) -> None:
    _setup_two_room_house(tmp_path)
    call_command(
        "create_user",
        "hostuser",
        display_name="Host",
        password="host-password-123",
        primary=True,
    )
    call_command(
        "create_user",
        "guestuser",
        display_name="Guest",
        password="guest-password-123",
        family=True,
    )
    call_command(
        "create_user",
        "penpal",
        display_name="Pen Pal",
        password="penpal-password-123",
        correspondent=True,
    )

    with override_settings(BASE_DIR=tmp_path, COMPANION_DATA_DIR=tmp_path / "data"):
        client = Client()

        # Unauthenticated -> 401 with WWW-Authenticate.
        r_unauth = client.get("/api/correspondent/mailbox/status/")
        assert r_unauth.status_code == 401
        assert "Basic" in r_unauth["WWW-Authenticate"]

        # Wrong password -> 401.
        r_bad = client.get(
            "/api/correspondent/mailbox/status/",
            HTTP_AUTHORIZATION=_basic_auth_header("penpal", "wrong-password"),
        )
        assert r_bad.status_code == 401

        # Primary host and normal chat guest -> 403.
        for uname, pw in (("hostuser", "host-password-123"), ("guestuser", "guest-password-123")):
            r_forbid = client.get(
                "/api/correspondent/mailbox/status/",
                HTTP_AUTHORIZATION=_basic_auth_header(uname, pw),
            )
            assert r_forbid.status_code == 403

        # Valid correspondent -> 200.
        r_ok = client.get(
            "/api/correspondent/mailbox/status/",
            HTTP_AUTHORIZATION=_basic_auth_header("penpal", "penpal-password-123"),
        )
        assert r_ok.status_code == 200
        data = r_ok.json()
        assert data["ok"] is True
        assert data["correspondent"] == "penpal"
        assert data["multi_entity"] is True
        assert data["test_target"] == "system"
        assert [r["slug"] for r in data["residents"]] == ["alpha", "beta"]

        # Public knock key gate: Tailscale Funnel / public host requests require X-Companion-Knock.
        with override_settings(
            COMPANION_PUBLIC_KNOCK_KEY="test-knock-secret-999",
            ALLOWED_HOSTS=["*"],
        ):
            r_no_knock = client.get(
                "/api/correspondent/mailbox/status/",
                HTTP_AUTHORIZATION=_basic_auth_header("penpal", "penpal-password-123"),
                HTTP_HOST="house.example.ts.net",
                HTTP_TAILSCALE_FUNNEL_REQUEST="1",
            )
            assert r_no_knock.status_code == 502
            assert r_no_knock.content == b""

            r_wrong_knock = client.get(
                "/api/correspondent/mailbox/status/",
                HTTP_AUTHORIZATION=_basic_auth_header("penpal", "penpal-password-123"),
                HTTP_X_COMPANION_KNOCK="wrong-knock",
                HTTP_HOST="house.example.ts.net",
                HTTP_TAILSCALE_FUNNEL_REQUEST="1",
            )
            assert r_wrong_knock.status_code == 502

            r_good_knock = client.get(
                "/api/correspondent/mailbox/status/",
                HTTP_AUTHORIZATION=_basic_auth_header("penpal", "penpal-password-123"),
                HTTP_X_COMPANION_KNOCK="test-knock-secret-999",
                HTTP_HOST="house.example.ts.net",
                HTTP_TAILSCALE_FUNNEL_REQUEST="1",
            )
            assert r_good_knock.status_code == 200
            assert r_good_knock.json()["correspondent"] == "penpal"


def test_correspondent_inbox_system_test_and_resident_delivery(tmp_path: Path) -> None:
    alpha, beta = _setup_two_room_house(tmp_path)
    call_command(
        "create_user",
        "penpal",
        display_name="Pen Pal",
        password="penpal-password-123",
        correspondent=True,
    )
    auth = _basic_auth_header("penpal", "penpal-password-123")

    with override_settings(BASE_DIR=tmp_path, COMPANION_DATA_DIR=tmp_path / "data"):
        client = Client()

        # 1) System test ping: logs to house companion.jsonl, touches ZERO resident inboxes.
        r_ping = client.post(
            "/api/correspondent/mailbox/inbox/",
            data=json.dumps(
                {
                    "to_entity": "system",
                    "subject": "Connectivity check",
                    "body": "Hello house, testing pull-only mailbox bridge!",
                }
            ),
            content_type="application/json",
            HTTP_AUTHORIZATION=auth,
        )
        assert r_ping.status_code == 200
        ping_data = r_ping.json()
        assert ping_data["ok"] is True
        assert ping_data["mode"] == "system_test"
        assert ping_data["logged"] is True
        assert ping_data["correspondent"] == "penpal"
        assert ping_data["to_entity"] == "system"

        # Zero resident inbox files created.
        assert list((alpha.data_dir / "mailbox" / "inbox").glob("*.json")) == []
        assert list((beta.data_dir / "mailbox" / "inbox").glob("*.json")) == []

        # Log entry exists in house data/logs/companion.jsonl.
        log_path = tmp_path / "data" / "logs" / "companion.jsonl"
        assert log_path.is_file()
        events = [json.loads(line) for line in log_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        ping_events = [e for e in events if e.get("detail", {}).get("event") == "correspondent_system_test"]
        assert len(ping_events) == 1
        assert ping_events[0]["detail"]["correspondent"] == "penpal"
        assert "testing pull-only mailbox bridge" in ping_events[0]["detail"]["body_preview"]

        # 2) Real inbound letter to resident `alpha` (attempted sender spoofing is ignored).
        r_deliver = client.post(
            "/api/correspondent/mailbox/inbox/",
            data=json.dumps(
                {
                    "to_entity": "alpha",
                    "sender": "spoofed_attacker",
                    "subject": "First real letter",
                    "body": "Warm greetings from outside the house.",
                }
            ),
            content_type="application/json",
            HTTP_AUTHORIZATION=auth,
        )
        assert r_deliver.status_code == 201
        deliv = r_deliver.json()
        assert deliv["ok"] is True
        assert deliv["mode"] == "delivered"
        assert deliv["sender"] == "penpal"
        assert deliv["to_entity"] == "alpha"
        assert deliv["delivery_status"] == "delivered"
        assert "opened" not in deliv
        assert "opened_at_utc" not in deliv
        assert "body_b64" not in deliv

        # Resident can open and read the exact letter via normal mailbox core.
        opened = open_mailbox_letter(
            deliv["letter_id"],
            mailbox_dir=alpha.data_dir / "mailbox",
        )
        assert opened["sender"] == "penpal"
        assert opened["subject"] == "First real letter"
        assert "Warm greetings from outside the house." in opened["body"]

        # 3) Unknown target entity returns 404; missing body returns 400.
        r_unknown = client.post(
            "/api/correspondent/mailbox/inbox/",
            data=json.dumps({"to_entity": "nonexistent", "body": "Hello?"}),
            content_type="application/json",
            HTTP_AUTHORIZATION=auth,
        )
        assert r_unknown.status_code == 404

        r_empty = client.post(
            "/api/correspondent/mailbox/inbox/",
            data=json.dumps({"to_entity": "alpha", "body": "   "}),
            content_type="application/json",
            HTTP_AUTHORIZATION=auth,
        )
        assert r_empty.status_code == 400


def test_correspondent_outbox_filtering_and_ack_flow(tmp_path: Path) -> None:
    alpha, beta = _setup_two_room_house(tmp_path)
    call_command(
        "create_user",
        "penpal",
        display_name="Pen Pal",
        password="penpal-password-123",
        correspondent=True,
    )
    call_command(
        "create_user",
        "otherpal",
        display_name="Other Pal",
        password="other-password-123",
        correspondent=True,
    )

    with override_settings(BASE_DIR=tmp_path, COMPANION_DATA_DIR=tmp_path / "data"):
        alpha_mb = alpha.data_dir / "mailbox"
        beta_mb = beta.data_dir / "mailbox"

        # 1) Approved letter from alpha -> penpal (SHOULD appear).
        approved = queue_outbound_letter(
            body="Approved note from Alpha to Pen Pal.",
            subject="Hello Pen Pal",
            recipient="penpal",
            mailbox_dir=alpha_mb,
            sender_entity=alpha,
            base_dir=tmp_path,
        )
        host_decide_outbound_letter(
            approved["letter_id"],
            decision="approve_carry",
            mailbox_dir=alpha_mb,
        )

        # 2) Unapproved letter from alpha -> penpal (MUST NOT appear).
        unapproved = queue_outbound_letter(
            body="Still waiting for host approval.",
            subject="Pending",
            recipient="penpal",
            mailbox_dir=alpha_mb,
            sender_entity=alpha,
            base_dir=tmp_path,
        )

        # 3) Refused letter from alpha -> penpal (MUST NOT appear).
        refused = queue_outbound_letter(
            body="Refused letter.",
            subject="Refused",
            recipient="penpal",
            mailbox_dir=alpha_mb,
            sender_entity=alpha,
            base_dir=tmp_path,
        )
        host_decide_outbound_letter(
            refused["letter_id"],
            decision="refuse",
            refusal_statement="Not sending this one.",
            mailbox_dir=alpha_mb,
        )

        # 4) Withdrawn letter from alpha -> penpal (MUST NOT appear).
        withdrawn = queue_outbound_letter(
            body="Changed my mind.",
            subject="Withdrawn",
            recipient="penpal",
            mailbox_dir=alpha_mb,
            sender_entity=alpha,
            base_dir=tmp_path,
        )
        withdraw_outbound_letter(
            withdrawn["letter_id"],
            statement="Decided not to send it.",
            mailbox_dir=alpha_mb,
        )

        # 5) Approved letter from beta -> otherpal (MUST NOT appear to penpal).
        other_letter = queue_outbound_letter(
            body="Private letter for Other Pal.",
            subject="For Other Pal",
            recipient="otherpal",
            mailbox_dir=beta_mb,
            sender_entity=beta,
            base_dir=tmp_path,
        )
        host_decide_outbound_letter(
            other_letter["letter_id"],
            decision="approve_carry",
            mailbox_dir=beta_mb,
        )

        # 6) Direct in-house letter alpha -> beta (MUST NOT appear to any external correspondent).
        with entity_context(alpha, base_dir=tmp_path):
            queue_outbound_letter(
                body="In-house note between roommates.",
                subject="Roommate chat",
                recipient="beta",
                mailbox_dir=alpha_mb,
                sender_entity=alpha,
                base_dir=tmp_path,
            )

        client = Client()
        penpal_auth = _basic_auth_header("penpal", "penpal-password-123")

        # Poll outbox -> ONLY the single approved letter to penpal is returned.
        r_poll = client.get("/api/correspondent/mailbox/outbox/", HTTP_AUTHORIZATION=penpal_auth)
        assert r_poll.status_code == 200
        poll_data = r_poll.json()
        assert poll_data["ok"] is True
        assert poll_data["count"] == 1
        letter = poll_data["letters"][0]
        assert letter["letter_id"] == approved["letter_id"]
        assert letter["from_entity"] == "alpha"
        assert letter["from_display_name"] == "Alpha"
        assert letter["recipient"] == "penpal"
        assert letter["subject"] == "Hello Pen Pal"
        assert letter["body"] == "Approved note from Alpha to Pen Pal."
        assert letter["status"] == "approved_to_carry"
        assert "opened" not in letter
        assert "opened_at_utc" not in letter
        assert "body_b64" not in letter

        # Filter by from_entity=beta returns 0 letters; unknown returns 404.
        r_beta = client.get(
            "/api/correspondent/mailbox/outbox/?from_entity=beta",
            HTTP_AUTHORIZATION=penpal_auth,
        )
        assert r_beta.status_code == 200
        assert r_beta.json()["count"] == 0

        r_bad_ent = client.get(
            "/api/correspondent/mailbox/outbox/?from_entity=unknown",
            HTTP_AUTHORIZATION=penpal_auth,
        )
        assert r_bad_ent.status_code == 404

        # Trying to ack another correspondent's letter or an unapproved letter -> 404.
        r_other_ack = client.post(
            f"/api/correspondent/mailbox/outbox/beta/{other_letter['letter_id']}/ack/",
            data=json.dumps({"outcome": "delivered"}),
            content_type="application/json",
            HTTP_AUTHORIZATION=penpal_auth,
        )
        assert r_other_ack.status_code == 404

        r_unapproved_ack = client.post(
            f"/api/correspondent/mailbox/outbox/alpha/{unapproved['letter_id']}/ack/",
            data=json.dumps({"outcome": "delivered"}),
            content_type="application/json",
            HTTP_AUTHORIZATION=penpal_auth,
        )
        assert r_unapproved_ack.status_code == 404

        # Ack the approved letter -> transitions to delivered.
        r_ack = client.post(
            letter["ack_url"],
            data=json.dumps({"outcome": "delivered", "note": "Saved to peer inbox"}),
            content_type="application/json",
            HTTP_AUTHORIZATION=penpal_auth,
        )
        assert r_ack.status_code == 200
        ack_data = r_ack.json()
        assert ack_data["ok"] is True
        assert ack_data["status"] == "delivered"
        assert ack_data["delivery_note"] == "Saved to peer inbox"

        # Default poll now returns 0 letters; include_delivered=true returns the delivered letter.
        r_after = client.get("/api/correspondent/mailbox/outbox/", HTTP_AUTHORIZATION=penpal_auth)
        assert r_after.status_code == 200
        assert r_after.json()["count"] == 0

        r_hist = client.get(
            "/api/correspondent/mailbox/outbox/?include_delivered=true",
            HTTP_AUTHORIZATION=penpal_auth,
        )
        assert r_hist.status_code == 200
        assert r_hist.json()["count"] == 1
        assert r_hist.json()["letters"][0]["status"] == "delivered"
        assert DELIVERY_MODE_EXTERNAL == "external_host_carry"


def test_correspondent_single_entity_mode_confinement_and_system_ping(tmp_path: Path) -> None:
    call_command(
        "create_user",
        "singlepal",
        display_name="Single Pal",
        password="single-password-123",
        correspondent=True,
    )
    auth = _basic_auth_header("singlepal", "single-password-123")
    with override_settings(BASE_DIR=tmp_path, COMPANION_DATA_DIR=tmp_path / "data"):
        client = Client()
        assert client.login(username="singlepal", password="single-password-123") is True
        assert client.get("/").status_code == 403
        assert client.get("/drawers/mailbox/").status_code == 403

        r_status = client.get("/api/correspondent/mailbox/status/", HTTP_AUTHORIZATION=auth)
        assert r_status.status_code == 200
        sdata = r_status.json()
        assert sdata["multi_entity"] is False
        assert sdata["residents"][0]["slug"] == "default"

        r_ping = client.post(
            "/api/correspondent/mailbox/inbox/",
            data=json.dumps({"to_entity": "system", "subject": "Ping", "body": "Single mode ok"}),
            content_type="application/json",
            HTTP_AUTHORIZATION=auth,
        )
        assert r_ping.status_code == 200
        assert r_ping.json()["mode"] == "system_test"
        assert (tmp_path / "data" / "logs" / "companion.jsonl").is_file()
        assert list((tmp_path / "data" / "mailbox" / "inbox").glob("*.json")) == []


def test_correspondent_single_secret_bearer_token_funnel_and_emotion(tmp_path: Path) -> None:
    import io

    from companion.correspondent_tokens import resolve_tokens_path
    from companion.logging_store import redact_secrets
    from companion.memory.mailbox import list_mailbox_summary

    alpha, _beta = _setup_two_room_house(tmp_path)
    call_command(
        "create_user",
        "bearerpal",
        display_name="Bearer Pal",
        password="unused-initial-password-123",
        correspondent=True,
    )
    call_command(
        "create_user",
        "normalguest",
        display_name="Normal Guest",
        password="guest-password-123",
        family=True,
    )

    with override_settings(
        BASE_DIR=tmp_path,
        COMPANION_DATA_DIR=tmp_path / "data",
        COMPANION_PUBLIC_KNOCK_KEY="super-secret-knock-key",
        ALLOWED_HOSTS=["*"],
    ):
        # Issuing a token for a non-correspondent must fail.
        with pytest.raises(CommandError):
            call_command("correspondent_token", "normalguest")

        # Mint token via CLI.
        out1 = io.StringIO()
        call_command("correspondent_token", "bearerpal", stdout=out1)
        token_lines = [ln.strip() for ln in out1.getvalue().splitlines() if ln.strip().startswith("whc_")]
        assert len(token_lines) == 1
        token1 = token_lines[0]

        # Plaintext token must NEVER appear on disk in correspondent_tokens.json.
        raw_store = resolve_tokens_path().read_text(encoding="utf-8")
        assert token1 not in raw_store
        assert "[REDACTED_CORRESPONDENT_TOKEN]" in redact_secrets(f"leaked={token1}")

        client = Client()

        # Single-secret Bearer token passes Funnel stealth gate on /api/correspondent/* WITHOUT X-Companion-Knock!
        r_status = client.get(
            "/api/correspondent/mailbox/status/",
            HTTP_AUTHORIZATION=f"Bearer {token1}",
            HTTP_HOST="house.example.ts.net",
            HTTP_TAILSCALE_FUNNEL_REQUEST="1",
        )
        assert r_status.status_code == 200
        assert r_status.json()["correspondent"] == "bearerpal"

        # Invalid Bearer token on /api/correspondent/* gets silent 0-byte 502 behind Funnel.
        r_bad_bearer = client.get(
            "/api/correspondent/mailbox/status/",
            HTTP_AUTHORIZATION="Bearer whc_invalid_token_value_1234567890",
            HTTP_HOST="house.example.ts.net",
            HTTP_TAILSCALE_FUNNEL_REQUEST="1",
        )
        assert r_bad_bearer.status_code == 502
        assert r_bad_bearer.content == b""

        # Valid Bearer token MUST NOT bypass the knock gate on non-correspondent paths (e.g., / or /e/alpha/).
        for other_path in ("/", "/login/", "/e/alpha/"):
            r_other = client.get(
                other_path,
                HTTP_AUTHORIZATION=f"Bearer {token1}",
                HTTP_HOST="house.example.ts.net",
                HTTP_TAILSCALE_FUNNEL_REQUEST="1",
            )
            assert r_other.status_code == 502
            assert r_other.content == b""

        # Optional `emotion` slug on POST /inbox/ (both system test and resident letter).
        r_sys = client.post(
            "/api/correspondent/mailbox/inbox/",
            data=json.dumps(
                {
                    "to_entity": "system",
                    "subject": "Single-secret ping",
                    "body": "Testing Bearer + emotion",
                    "emotion": "curious",
                }
            ),
            content_type="application/json",
            HTTP_AUTHORIZATION=f"Bearer {token1}",
            HTTP_HOST="house.example.ts.net",
            HTTP_TAILSCALE_FUNNEL_REQUEST="1",
        )
        assert r_sys.status_code == 200
        assert r_sys.json()["emotion"] == "curious"

        r_msg = client.post(
            "/api/correspondent/mailbox/inbox/",
            data=json.dumps(
                {
                    "to_entity": "alpha",
                    "subject": "With emotion",
                    "body": "Hello Alpha via single Bearer token!",
                    "emotion": "warm",
                }
            ),
            content_type="application/json",
            HTTP_AUTHORIZATION=f"Bearer {token1}",
            HTTP_HOST="house.example.ts.net",
            HTTP_TAILSCALE_FUNNEL_REQUEST="1",
        )
        assert r_msg.status_code == 201
        msg_data = r_msg.json()
        assert msg_data["emotion"] == "warm"

        # Clause 1: list_mailbox_summary does NOT leak emotion or body before opening.
        listing = list_mailbox_summary(mailbox_dir=alpha.data_dir / "mailbox")
        assert len(listing["inbound"]) == 1
        assert "emotion" not in listing["inbound"][0]

        # Opening the letter surfaces the optional emotion slug.
        opened = open_mailbox_letter(msg_data["letter_id"], mailbox_dir=alpha.data_dir / "mailbox")
        assert opened["emotion"] == "warm"
        assert "Hello Alpha via single Bearer token!" in opened["body"]

        # Rotating the token immediately invalidates token1 and activates token2.
        out2 = io.StringIO()
        call_command("correspondent_token", "bearerpal", stdout=out2)
        token2 = [ln.strip() for ln in out2.getvalue().splitlines() if ln.strip().startswith("whc_")][0]
        assert token2 != token1

        assert (
            client.get(
                "/api/correspondent/mailbox/status/",
                HTTP_AUTHORIZATION=f"Bearer {token1}",
                HTTP_HOST="house.example.ts.net",
                HTTP_TAILSCALE_FUNNEL_REQUEST="1",
            ).status_code
            == 502
        )
        assert (
            client.get(
                "/api/correspondent/mailbox/status/",
                HTTP_AUTHORIZATION=f"Bearer {token2}",
                HTTP_HOST="house.example.ts.net",
                HTTP_TAILSCALE_FUNNEL_REQUEST="1",
            ).status_code
            == 200
        )

        # Revoking invalidates token2 immediately.
        call_command("correspondent_token", "bearerpal", revoke=True)
        assert (
            client.get(
                "/api/correspondent/mailbox/status/",
                HTTP_AUTHORIZATION=f"Bearer {token2}",
                HTTP_HOST="house.example.ts.net",
                HTTP_TAILSCALE_FUNNEL_REQUEST="1",
            ).status_code
            == 502
        )


def test_correspondent_outbound_auto_approve_whitelist_and_withdrawal(tmp_path: Path) -> None:
    import io

    from companion.guards.killswitch import (
        is_mailbox_recipient_auto_approved,
        mailbox_auto_approve_recipients,
    )
    from companion.memory.mailbox import list_host_mailbox_view

    alpha, _beta = _setup_two_room_house(tmp_path)
    call_command(
        "create_user",
        "whitelistedpal",
        display_name="Whitelisted Pal",
        password="pw-whitelisted-123",
        correspondent=True,
    )
    call_command(
        "create_user",
        "manualpal",
        display_name="Manual Pal",
        password="pw-manual-123",
        correspondent=True,
    )

    out_cfg = alpha.config_dir / "outbound.json"
    # Fail-closed check before whitelisting
    assert mailbox_auto_approve_recipients(out_cfg) == frozenset()
    assert is_mailbox_recipient_auto_approved("whitelistedpal", out_cfg) is False

    # Configure whitelist with mixed case + whitespace to verify normalization
    out_cfg.write_text(
        json.dumps(
            {
                "enabled": False,
                "allow_external_mailbox_drafts": True,
                "mailbox_auto_approve_recipients": [" WhitelistedPal "],
            }
        ),
        encoding="utf-8",
    )
    assert mailbox_auto_approve_recipients(out_cfg) == frozenset({"whitelistedpal"})
    assert is_mailbox_recipient_auto_approved("whitelistedpal", out_cfg) is True
    assert is_mailbox_recipient_auto_approved("manualpal", out_cfg) is False

    with override_settings(BASE_DIR=tmp_path, COMPANION_DATA_DIR=tmp_path / "data"):
        alpha_mb = alpha.data_dir / "mailbox"

        # 1) Letter to whitelistedpal auto-approves immediately without host_decide_outbound_letter!
        auto_letter = queue_outbound_letter(
            body="Direct auto-approved note to whitelisted correspondent.",
            subject="Auto-approved hello",
            recipient="whitelistedpal",
            mailbox_dir=alpha_mb,
            sender_entity=alpha,
            base_dir=tmp_path,
        )
        assert auto_letter["status"] == "approved_to_carry"
        assert auto_letter["auto_approved"] is True

        # 2) Second auto-approved letter to test Clause 7 withdrawal before pickup.
        retracted = queue_outbound_letter(
            body="Wait, never mind!",
            subject="Retracted",
            recipient="whitelistedpal",
            mailbox_dir=alpha_mb,
            sender_entity=alpha,
            base_dir=tmp_path,
        )
        assert retracted["status"] == "approved_to_carry"
        withdraw_outbound_letter(
            retracted["letter_id"],
            statement="Changed my mind before pickup.",
            mailbox_dir=alpha_mb,
        )

        # 3) Letter to non-whitelisted manualpal STILL requires host approval!
        manual_letter = queue_outbound_letter(
            body="Must wait for host approval.",
            subject="Needs approval",
            recipient="manualpal",
            mailbox_dir=alpha_mb,
            sender_entity=alpha,
            base_dir=tmp_path,
        )
        assert manual_letter["status"] == "awaiting_host_approval"
        assert "auto_approved" not in manual_letter

        # Host drawer view marks auto_approved cleanly.
        host_view = list_host_mailbox_view(mailbox_dir=alpha_mb)
        by_id = {row["letter_id"]: row for row in host_view["outbox"]}
        assert by_id[auto_letter["letter_id"]]["auto_approved"] is True
        assert by_id[auto_letter["letter_id"]]["host_decision"] == "auto_approve_whitelist"
        assert by_id[manual_letter["letter_id"]]["auto_approved"] is False

        # Mint Bearer tokens and verify outbox polling end-to-end.
        out_w = io.StringIO()
        call_command("correspondent_token", "whitelistedpal", stdout=out_w)
        tok_w = [ln.strip() for ln in out_w.getvalue().splitlines() if ln.strip().startswith("whc_")][0]

        out_m = io.StringIO()
        call_command("correspondent_token", "manualpal", stdout=out_m)
        tok_m = [ln.strip() for ln in out_m.getvalue().splitlines() if ln.strip().startswith("whc_")][0]

        client = Client()

        # Whitelisted correspondent immediately sees auto_letter (and NOT retracted)!
        r_w = client.get("/api/correspondent/mailbox/outbox/", HTTP_AUTHORIZATION=f"Bearer {tok_w}")
        assert r_w.status_code == 200
        w_letters = r_w.json()["letters"]
        assert [x["letter_id"] for x in w_letters] == [auto_letter["letter_id"]]
        assert w_letters[0]["body"] == "Direct auto-approved note to whitelisted correspondent."

        # Non-whitelisted correspondent sees 0 letters until host manually approves.
        r_m = client.get("/api/correspondent/mailbox/outbox/", HTTP_AUTHORIZATION=f"Bearer {tok_m}")
        assert r_m.status_code == 200
        assert r_m.json()["count"] == 0



