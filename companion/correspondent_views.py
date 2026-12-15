"""Pull-only external Correspondent Mailbox HTTP API (`/api/correspondent/mailbox/*`).

Allows an authenticated external correspondent account (a Django user belonging to the
`correspondent` group, strictly confined by `EntityContextMiddleware` to these routes) to:
1. `GET  /api/correspondent/mailbox/status/` — verify credentials and discover available residents.
2. `GET  /api/correspondent/mailbox/outbox/` — pull host-approved outbound letters addressed to them.
3. `POST /api/correspondent/mailbox/outbox/<entity_slug>/<letter_id>/ack/` — acknowledge delivery.
4. `POST /api/correspondent/mailbox/inbox/` — drop an inbound letter to a resident, or send to
   `to_entity: "system"` for a non-intrusive log-only connectivity smoke test.

Security & Privacy Invariants:
- Strictly pull-only: this server NEVER opens outbound network connections on behalf of mail.
- Authenticated via HTTP Basic Auth (`Authorization: Basic ...`) or an existing Django session,
  and restricted exclusively to active `is_correspondent_user(user)` accounts (primary hosts and
  normal chat guests receive 403).
- Clause 8 (Read Privacy): `opened`, `opened_at_utc`, and internal notes are NEVER exposed.
- Clause 11 (Host Carriage Gate): Only `external_host_carry` outbox letters already approved by
  the host (`status == "approved_to_carry"`, or `"delivered"` when `include_delivered=true`)
  and addressed to the authenticated correspondent are ever returned.
- Sender integrity: inbound `sender` is always bound to the authenticated Django username.
- Zero prose logging on real letters; `to_entity: "system"` smoke tests log a short redacted
  preview solely to confirm end-to-end wiring without touching any resident inbox.
"""

from __future__ import annotations

import base64
import datetime as dt
import json
from pathlib import Path
from typing import Any

from django.contrib.auth import authenticate, get_user_model
from django.http import HttpRequest, JsonResponse
from django.views.decorators.csrf import csrf_exempt

from companion.auth import is_correspondent_user, normalize_username
from companion.config import get_base_dir, get_data_dir, load_companion_config
from companion.correspondent_tokens import verify_correspondent_bearer_token
from companion.entities import (
    get_entity_display_name,
    is_multi_entity_mode,
    list_entities,
    resolve_entity,
)
from companion.logging_store import log_companion_event
from companion.memory.mailbox import (
    DELIVERY_MODE_EXTERNAL,
    VALID_DELIVERY_OUTCOMES,
    _iter_folder_records,
    _load_letter_file,
    _outbox_dir,
    decode_shrug_body,
    receive_inbound_letter,
    record_outbound_delivery_outcome,
)

MAX_INBOX_REQUEST_BYTES = 256 * 1024
MAX_INBOX_BODY_CHARS = 100_000
MAX_INBOX_SUBJECT_CHARS = 300
MAX_INBOX_EMOTION_CHARS = 64
MAX_ACK_NOTE_CHARS = 300
SYSTEM_TEST_ENTITY_SLUG = "system"
_AUTH_CHALLENGE_HEADER = 'Bearer realm="Correspondent Mailbox", Basic realm="Correspondent Mailbox"'


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _house_logs_dir() -> Path:
    if is_multi_entity_mode():
        return get_base_dir() / "data" / "logs"
    return get_data_dir() / "logs"


def _unauthorized(error: str = "authentication_required") -> JsonResponse:
    resp = JsonResponse({"ok": False, "error": error}, status=401)
    resp["WWW-Authenticate"] = _AUTH_CHALLENGE_HEADER
    return resp


def _forbidden(error: str = "correspondent_role_required") -> JsonResponse:
    return JsonResponse({"ok": False, "error": error}, status=403)


def _method_not_allowed(allowed: tuple[str, ...]) -> JsonResponse:
    resp = JsonResponse(
        {"ok": False, "error": "method_not_allowed", "allowed": list(allowed)},
        status=405,
    )
    resp["Allow"] = ", ".join(allowed)
    return resp


def _parse_basic_auth(header_value: str) -> tuple[str, str] | None:
    raw = (header_value or "").strip()
    if not raw.lower().startswith("basic "):
        return None
    token = raw[6:].strip()
    if not token:
        return None
    try:
        decoded = base64.b64decode(token.encode("ascii"), validate=True).decode("utf-8")
    except Exception:
        return None
    if ":" not in decoded:
        return None
    username, password = decoded.split(":", 1)
    return normalize_username(username), password


def _authenticate_correspondent(request: HttpRequest) -> tuple[Any | None, JsonResponse | None]:
    """Authenticate via Bearer token (preferred single-secret), HTTP Basic Auth, or Django session."""
    auth_header = str(request.META.get("HTTP_AUTHORIZATION") or "").strip()
    user: Any = None
    if auth_header:
        if auth_header.lower().startswith("bearer "):
            raw_token = auth_header[7:].strip()
            matched_username = verify_correspondent_bearer_token(raw_token)
            if not matched_username:
                return None, _unauthorized("invalid_bearer_token")
            User = get_user_model()
            user = User.objects.filter(username=matched_username).first()
            if user is None:
                return None, _unauthorized("invalid_bearer_token")
        elif auth_header.lower().startswith("basic "):
            parsed = _parse_basic_auth(auth_header)
            if parsed is None:
                return None, _unauthorized("invalid_basic_authorization")
            username, password = parsed
            if not username or not password:
                return None, _unauthorized("invalid_credentials")
            user = authenticate(request, username=username, password=password)
            if user is None:
                return None, _unauthorized("invalid_credentials")
        else:
            return None, _unauthorized("unsupported_authorization_scheme")
    else:
        session_user = getattr(request, "user", None)
        if session_user is not None and getattr(session_user, "is_authenticated", False):
            user = session_user
        else:
            return None, _unauthorized("authentication_required")

    if not is_correspondent_user(user):
        return None, _forbidden("correspondent_role_required")

    if not normalize_username(getattr(user, "username", "")):
        return None, _forbidden("invalid_correspondent_username")

    return user, None


def _parse_json_object(
    request: HttpRequest,
    *,
    allow_empty: bool = False,
) -> tuple[dict[str, Any] | None, JsonResponse | None]:
    raw_bytes = request.body or b""
    if len(raw_bytes) > MAX_INBOX_REQUEST_BYTES:
        return None, JsonResponse(
            {"ok": False, "error": "payload_too_large"},
            status=413,
        )
    if not raw_bytes.strip():
        if allow_empty:
            return {}, None
        return None, JsonResponse({"ok": False, "error": "empty_json_body"}, status=400)
    try:
        parsed = json.loads(raw_bytes.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return None, JsonResponse({"ok": False, "error": "invalid_json"}, status=400)
    if not isinstance(parsed, dict):
        return None, JsonResponse(
            {"ok": False, "error": "json_body_must_be_object"},
            status=400,
        )
    return parsed, None


def _list_target_residents() -> list[dict[str, Any]]:
    if is_multi_entity_mode():
        out: list[dict[str, Any]] = []
        for ent in list_entities(enabled_only=True):
            out.append(
                {
                    "slug": ent.slug,
                    "display_name": get_entity_display_name(ent),
                    "mailbox_dir": ent.data_dir / "mailbox",
                }
            )
        return out

    display_name = "Companion"
    try:
        cfg = load_companion_config()
        if cfg.name:
            display_name = cfg.name
    except Exception:
        pass
    return [
        {
            "slug": "default",
            "display_name": display_name,
            "mailbox_dir": get_data_dir() / "mailbox",
        }
    ]


def _resolve_target_resident(identifier: str) -> dict[str, Any] | None:
    clean = str(identifier or "").strip().lower()
    if not clean:
        return None
    if is_multi_entity_mode():
        ent = resolve_entity(clean)
        if ent is None or not ent.enabled:
            return None
        return {
            "slug": ent.slug,
            "display_name": get_entity_display_name(ent),
            "mailbox_dir": ent.data_dir / "mailbox",
        }

    residents = _list_target_residents()
    if not residents:
        return None
    only = residents[0]
    if clean == only["slug"] or clean == str(only["display_name"]).strip().lower():
        return only
    return None


@csrf_exempt
def correspondent_status_view(request: HttpRequest) -> JsonResponse:
    """`GET /api/correspondent/mailbox/status/` — verify auth and list targetable residents."""
    if request.method != "GET":
        return _method_not_allowed(("GET",))
    user, err = _authenticate_correspondent(request)
    if err is not None or user is None:
        return err or _unauthorized()

    correspondent = normalize_username(user.username)
    display_name = (getattr(user, "first_name", "") or "").strip() or correspondent
    residents = [
        {"slug": r["slug"], "display_name": r["display_name"]}
        for r in _list_target_residents()
    ]
    return JsonResponse(
        {
            "ok": True,
            "correspondent": correspondent,
            "display_name": display_name,
            "multi_entity": is_multi_entity_mode(),
            "residents": residents,
            "test_target": SYSTEM_TEST_ENTITY_SLUG,
            "endpoints": {
                "status": "/api/correspondent/mailbox/status/",
                "outbox": "/api/correspondent/mailbox/outbox/",
                "outbox_ack_template": "/api/correspondent/mailbox/outbox/{entity_slug}/{letter_id}/ack/",
                "inbox": "/api/correspondent/mailbox/inbox/",
            },
        }
    )


@csrf_exempt
def correspondent_outbox_view(request: HttpRequest) -> JsonResponse:
    """`GET /api/correspondent/mailbox/outbox/` — pull host-approved outbound letters."""
    if request.method != "GET":
        return _method_not_allowed(("GET",))
    user, err = _authenticate_correspondent(request)
    if err is not None or user is None:
        return err or _unauthorized()

    correspondent = normalize_username(user.username)
    include_delivered = str(request.GET.get("include_delivered") or "").strip().lower() in (
        "1",
        "true",
        "yes",
    )
    from_entity_raw = str(request.GET.get("from_entity") or "").strip()

    if from_entity_raw:
        resolved = _resolve_target_resident(from_entity_raw)
        if resolved is None:
            return JsonResponse(
                {"ok": False, "error": "unknown_entity", "from_entity": from_entity_raw},
                status=404,
            )
        targets = [resolved]
    else:
        targets = _list_target_residents()

    allowed_statuses = (
        {"approved_to_carry", "delivered"} if include_delivered else {"approved_to_carry"}
    )

    letters: list[dict[str, Any]] = []
    for target in targets:
        outbox_folder = _outbox_dir(target["mailbox_dir"])
        for rec in _iter_folder_records(outbox_folder):
            if str(rec.get("delivery_mode") or DELIVERY_MODE_EXTERNAL) != DELIVERY_MODE_EXTERNAL:
                continue
            if normalize_username(str(rec.get("recipient") or "")) != correspondent:
                continue
            status = str(rec.get("status") or "")
            if status not in allowed_statuses:
                continue
            letter_id = str(rec.get("letter_id") or "")
            body_b64 = str(rec.get("body_b64") or "")
            try:
                body_text = decode_shrug_body(body_b64) if body_b64 else ""
            except Exception as exc:
                log_companion_event(
                    category="correspondent_mailbox",
                    level="warning",
                    message=f"Skipping unreadable outbox letter {letter_id} during correspondent poll",
                    detail={
                        "event": "correspondent_outbox_decode_error",
                        "correspondent": correspondent,
                        "from_entity": target["slug"],
                        "letter_id": letter_id,
                        "error_type": type(exc).__name__,
                    },
                    logs_dir=_house_logs_dir(),
                    emit_python_log=True,
                )
                continue

            letters.append(
                {
                    "letter_id": letter_id,
                    "from_entity": target["slug"],
                    "from_display_name": target["display_name"],
                    "recipient": correspondent,
                    "subject": str(rec.get("subject") or ""),
                    "body": body_text,
                    "status": status,
                    "queued_at_utc": str(rec.get("queued_at_utc") or ""),
                    "approved_at_utc": rec.get("host_decided_at_utc"),
                    "delivery_recorded_at_utc": rec.get("delivery_recorded_at_utc"),
                    "ack_url": f"/api/correspondent/mailbox/outbox/{target['slug']}/{letter_id}/ack/",
                }
            )

    letters.sort(
        key=lambda item: (
            str(item.get("approved_at_utc") or item.get("queued_at_utc") or ""),
            str(item.get("letter_id") or ""),
        )
    )

    log_companion_event(
        category="correspondent_mailbox",
        level="info",
        message=f"Correspondent outbox poll by {correspondent} ({len(letters)} letter(s))",
        detail={
            "event": "correspondent_outbox_poll",
            "correspondent": correspondent,
            "count": len(letters),
            "include_delivered": include_delivered,
            "from_entity": from_entity_raw or None,
        },
        logs_dir=_house_logs_dir(),
        emit_python_log=False,
    )

    return JsonResponse(
        {
            "ok": True,
            "correspondent": correspondent,
            "include_delivered": include_delivered,
            "count": len(letters),
            "letters": letters,
        }
    )


@csrf_exempt
def correspondent_outbox_ack_view(
    request: HttpRequest,
    entity_slug: str,
    letter_id: str,
) -> JsonResponse:
    """`POST /api/correspondent/mailbox/outbox/<entity_slug>/<letter_id>/ack/` — ack delivery."""
    if request.method != "POST":
        return _method_not_allowed(("POST",))
    user, err = _authenticate_correspondent(request)
    if err is not None or user is None:
        return err or _unauthorized()

    correspondent = normalize_username(user.username)
    target = _resolve_target_resident(entity_slug)
    if target is None:
        return JsonResponse(
            {"ok": False, "error": "unknown_entity", "entity": entity_slug},
            status=404,
        )

    payload, parse_err = _parse_json_object(request, allow_empty=True)
    if parse_err is not None or payload is None:
        return parse_err or JsonResponse({"ok": False, "error": "invalid_json"}, status=400)

    outcome = str(payload.get("outcome") or "delivered").strip().lower()
    if outcome not in VALID_DELIVERY_OUTCOMES:
        return JsonResponse(
            {
                "ok": False,
                "error": "invalid_outcome",
                "allowed": sorted(VALID_DELIVERY_OUTCOMES),
            },
            status=400,
        )
    note = str(payload.get("note") or "").strip()[:MAX_ACK_NOTE_CHARS]

    try:
        _, rec = _load_letter_file(_outbox_dir(target["mailbox_dir"]), letter_id)
    except (FileNotFoundError, ValueError):
        return JsonResponse({"ok": False, "error": "letter_not_found"}, status=404)

    # Strict ownership, external-only, and approval-gate check (404 to prevent ID probing).
    if (
        str(rec.get("delivery_mode") or DELIVERY_MODE_EXTERNAL) != DELIVERY_MODE_EXTERNAL
        or normalize_username(str(rec.get("recipient") or "")) != correspondent
        or str(rec.get("status") or "") not in ("approved_to_carry", "delivered", "misdelivered")
    ):
        return JsonResponse({"ok": False, "error": "letter_not_found"}, status=404)

    try:
        result = record_outbound_delivery_outcome(
            letter_id,
            outcome=outcome,
            note=note,
            mailbox_dir=target["mailbox_dir"],
        )
    except (FileNotFoundError, ValueError) as exc:
        return JsonResponse({"ok": False, "error": str(exc)}, status=400)

    log_companion_event(
        category="correspondent_mailbox",
        level="info",
        message=f"Correspondent {correspondent} acked {target['slug']}/{letter_id} as {outcome}",
        detail={
            "event": "correspondent_outbox_ack",
            "correspondent": correspondent,
            "entity": target["slug"],
            "letter_id": letter_id,
            "outcome": outcome,
        },
        logs_dir=_house_logs_dir(),
        emit_python_log=True,
    )

    return JsonResponse(
        {
            "ok": True,
            "entity": target["slug"],
            "letter_id": result["letter_id"],
            "status": result["status"],
            "delivery_status": result["delivery_status"],
            "delivery_note": result["delivery_note"],
        }
    )


@csrf_exempt
def correspondent_inbox_view(request: HttpRequest) -> JsonResponse:
    """`POST /api/correspondent/mailbox/inbox/` — drop an inbound letter or send a `system` ping."""
    if request.method != "POST":
        return _method_not_allowed(("POST",))
    user, err = _authenticate_correspondent(request)
    if err is not None or user is None:
        return err or _unauthorized()

    correspondent = normalize_username(user.username)
    payload, parse_err = _parse_json_object(request, allow_empty=False)
    if parse_err is not None or payload is None:
        return parse_err or JsonResponse({"ok": False, "error": "invalid_json"}, status=400)

    to_entity_raw = str(payload.get("to_entity") or "").strip()
    if not to_entity_raw:
        return JsonResponse({"ok": False, "error": "missing_to_entity"}, status=400)

    body = payload.get("body")
    if not isinstance(body, str) or not body.strip():
        return JsonResponse({"ok": False, "error": "missing_body"}, status=400)
    if len(body) > MAX_INBOX_BODY_CHARS:
        return JsonResponse(
            {
                "ok": False,
                "error": "body_too_long",
                "max_chars": MAX_INBOX_BODY_CHARS,
            },
            status=400,
        )

    subject_raw = payload.get("subject", "")
    if subject_raw is None:
        subject_raw = ""
    if not isinstance(subject_raw, str):
        return JsonResponse({"ok": False, "error": "invalid_subject"}, status=400)
    subject = subject_raw.strip()
    if len(subject) > MAX_INBOX_SUBJECT_CHARS:
        return JsonResponse(
            {
                "ok": False,
                "error": "subject_too_long",
                "max_chars": MAX_INBOX_SUBJECT_CHARS,
            },
            status=400,
        )

    emotion_raw = payload.get("emotion", "")
    if emotion_raw is None:
        emotion_raw = ""
    if not isinstance(emotion_raw, str):
        return JsonResponse({"ok": False, "error": "invalid_emotion"}, status=400)
    emotion = emotion_raw.strip()
    if len(emotion) > MAX_INBOX_EMOTION_CHARS:
        return JsonResponse(
            {
                "ok": False,
                "error": "emotion_too_long",
                "max_chars": MAX_INBOX_EMOTION_CHARS,
            },
            status=400,
        )

    # Non-intrusive connectivity smoke test (`to_entity: "system"`):
    # Logs to `data/logs/companion.jsonl` and server console ONLY — touches zero resident inboxes.
    if to_entity_raw.lower() == SYSTEM_TEST_ENTITY_SLUG:
        received_iso = _now_iso()
        preview = body.strip().replace("\r\n", "\n").replace("\n", " ")[:240]
        detail: dict[str, Any] = {
            "event": "correspondent_system_test",
            "correspondent": correspondent,
            "to_entity": SYSTEM_TEST_ENTITY_SLUG,
            "subject": subject[:120],
            "body_chars": len(body),
            "body_preview": preview,
            "received_at_utc": received_iso,
        }
        if emotion:
            detail["emotion"] = emotion
        log_companion_event(
            category="correspondent_mailbox",
            level="info",
            message=f"[SYSTEM TEST MAIL] from={correspondent} subject={subject[:80]!r} ({len(body)} chars)",
            detail=detail,
            logs_dir=_house_logs_dir(),
            emit_python_log=True,
        )
        ping_resp: dict[str, Any] = {
            "ok": True,
            "mode": "system_test",
            "logged": True,
            "correspondent": correspondent,
            "to_entity": SYSTEM_TEST_ENTITY_SLUG,
            "subject": subject,
            "body_chars": len(body),
            "received_at_utc": received_iso,
        }
        if emotion:
            ping_resp["emotion"] = emotion
        return JsonResponse(ping_resp, status=200)

    target = _resolve_target_resident(to_entity_raw)
    if target is None:
        return JsonResponse(
            {"ok": False, "error": "unknown_entity", "to_entity": to_entity_raw},
            status=404,
        )

    try:
        summary = receive_inbound_letter(
            sender=correspondent,
            body=body,
            subject=subject,
            emotion=emotion,
            carried_by_host=f"Correspondent pull API ({correspondent})",
            delivery_mode=DELIVERY_MODE_EXTERNAL,
            mailbox_dir=target["mailbox_dir"],
        )
    except ValueError as exc:
        return JsonResponse({"ok": False, "error": str(exc)}, status=400)

    log_companion_event(
        category="correspondent_mailbox",
        level="info",
        message=f"Inbound external letter {summary['letter_id']} delivered from {correspondent} to {target['slug']}",
        detail={
            "event": "correspondent_inbox_deliver",
            "correspondent": correspondent,
            "to_entity": target["slug"],
            "letter_id": summary["letter_id"],
            "subject_present": bool(summary["subject"]),
            "emotion_present": bool(emotion),
            "body_chars": len(body),
        },
        logs_dir=_house_logs_dir(),
        emit_python_log=True,
    )

    deliver_resp: dict[str, Any] = {
        "ok": True,
        "mode": "delivered",
        "letter_id": summary["letter_id"],
        "sender": summary["sender"],
        "to_entity": target["slug"],
        "to_display_name": target["display_name"],
        "subject": summary["subject"],
        "arrival_at_utc": summary["arrival_at_utc"],
        "delivery_status": summary["delivery_status"],
    }
    if emotion:
        deliver_resp["emotion"] = emotion
    return JsonResponse(deliver_resp, status=201)
