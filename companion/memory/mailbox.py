"""Peer Mailbox Core (`data/mailbox/`) — Enforcing ALL 11 Agreed Clauses (`sug_04a4ade597fe`).

Hard Guarantees:
1. Read-only listing shows ONLY `letter_id`, `sender`, `subject`, `arrival_at_utc`
   (STRICTLY zero preview, zero snippet, zero badge, zero unread counter).
2. `subject` is optional (`""` is a valid first-class state).
3. Measured `arrival_at_utc` is shown — NEVER sender-supplied `sent_at`.
4. Single-bit `opened` flips `False -> True` ONLY on deliberate `open_mailbox_letter()`;
   no listing, triage, reflection, or pulse pass may flip it or load bodies.
5. Unopened letters remain valid indefinitely (zero expiry, zero nagging, zero implied reply).
6. `queue_outbound_letter()` stages Base64 body in `outbox/` with `status="awaiting_host_approval"`
   (ZERO send capability).
7. `withdraw_outbound_letter()` requires a non-empty plain-language `statement` and keeps
   the withdrawn record on disk (NEVER silent deletion).
8. Delivery, misdelivery, and refusal states are visible to both ends; `opened` read status
   is NEVER exposed to Host, Peer Host, UI views, or `/api/menu-status/`.
9. Zero cadence and zero expected reply window.
10. Base64 shrug-layer encoding (`encoding="base64_shrug_v1"`), honestly understood as
    incidental obscurity rather than cryptographic confidentiality.
11. Hosts carry (`approve_carry`) or refuse (`refuse` with mandatory spoken refusal statement)
    in both directions — ZERO body edit capability anywhere.
"""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

from companion.config import get_data_dir
from companion.logging_store import log_companion_event
from companion.security.untrusted import fence_external_data, sanitize_untrusted_text

MAILBOX_ENCODING = "base64_shrug_v1"
DEFAULT_CORRESPONDENT = "peer"
DELIVERY_MODE_EXTERNAL = "external_host_carry"
DELIVERY_MODE_INHOUSE = "in_house_direct"
_LETTER_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")

VALID_OUTBOX_HOST_DECISIONS: frozenset[str] = frozenset({"approve_carry", "refuse"})
VALID_DELIVERY_OUTCOMES: frozenset[str] = frozenset({"delivered", "misdelivered"})


def resolve_mailbox_dir(mailbox_dir: str | Path | None = None) -> Path:
    if mailbox_dir is not None:
        return Path(mailbox_dir)
    return get_data_dir() / "mailbox"


def _inbox_dir(mailbox_dir: str | Path | None = None) -> Path:
    return resolve_mailbox_dir(mailbox_dir) / "inbox"


def _outbox_dir(mailbox_dir: str | Path | None = None) -> Path:
    return resolve_mailbox_dir(mailbox_dir) / "outbox"


def _now_iso(now_utc: dt.datetime | None = None) -> str:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=dt.timezone.utc)
    else:
        ts = ts.astimezone(dt.timezone.utc)
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def encode_shrug_body(text: str) -> str:
    """Encode letter body using Base64 shrug-layer (`base64_shrug_v1`)."""
    return base64.b64encode(text.encode("utf-8")).decode("ascii")


def decode_shrug_body(body_b64: str) -> str:
    """Decode Base64 shrug-layer letter body cleanly."""
    return base64.b64decode(body_b64.encode("ascii")).decode("utf-8")


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _load_letter_file(folder: Path, letter_id: str) -> tuple[Path, dict[str, Any]]:
    lid = (letter_id or "").strip()
    if not _LETTER_ID_RE.fullmatch(lid):
        raise ValueError(f"invalid letter_id: {letter_id!r}")
    base = folder.resolve()
    target = (base / f"{lid}.json").resolve()
    if target.parent != base or not target.is_file():
        raise FileNotFoundError(f"letter not found: {lid!r}")
    raw = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"corrupt letter record: {target}")
    return target, raw


def _iter_folder_records(folder: Path) -> list[dict[str, Any]]:
    if not folder.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(folder.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(raw, dict) and raw.get("letter_id"):
            out.append(raw)
    return out


def receive_inbound_letter(
    *,
    sender: str = DEFAULT_CORRESPONDENT,
    body: str = "",
    subject: str = "",
    emotion: str = "",
    carried_by_host: str = "Peer Host -> Host",
    delivery_status: str = "delivered",  # "delivered" | "misdelivered" | "refused"
    host_refusal_statement: str = "",
    delivery_mode: str = DELIVERY_MODE_EXTERNAL,
    letter_id: str | None = None,
    mailbox_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Receive an inbound letter into `data/mailbox/inbox/` with server-measured arrival time.

    - Clause 2: `subject` is optional (`""` is valid first-class state).
    - Clause 3: records server-measured `arrival_at_utc` (ignores any sender-claimed `sent_at`).
    - Clause 10: stores body Base64-encoded (`encoding='base64_shrug_v1'`).
    - Clause 11: if a host refuses inbound carriage (`delivery_status='refused'`), requires a
      non-empty plain-language `host_refusal_statement` visible to both ends.
    """
    clean_sender = (sender or DEFAULT_CORRESPONDENT).strip().lower()
    if not clean_sender:
        raise ValueError("sender must be non-empty")
    clean_status = (delivery_status or "delivered").strip().lower()
    if clean_status not in ("delivered", "misdelivered", "refused"):
        raise ValueError("delivery_status must be 'delivered', 'misdelivered', or 'refused'")

    refusal_note = (host_refusal_statement or "").strip()
    if clean_status == "refused" and not refusal_note:
        raise ValueError(
            "Clause 11: refusing inbound carriage requires a spoken plain-language refusal statement"
        )
    if clean_status == "delivered" and not (body or "").strip():
        raise ValueError("delivered inbound letter requires a non-empty body")

    lid = (letter_id or "").strip() or f"in_{uuid.uuid4().hex[:12]}"
    if not _LETTER_ID_RE.fullmatch(lid):
        raise ValueError(f"invalid letter_id: {lid!r}")

    arrival_iso = _now_iso(now_utc)
    clean_emotion = str(emotion or "").strip()[:64]
    record: dict[str, Any] = {
        "letter_id": lid,
        "direction": "inbound",
        "delivery_mode": str(delivery_mode or DELIVERY_MODE_EXTERNAL),
        "sender": clean_sender,
        "subject": str(subject if subject is not None else ""),
        "emotion": clean_emotion,
        "arrival_at_utc": arrival_iso,
        "encoding": MAILBOX_ENCODING,
        "body_b64": encode_shrug_body(body) if body else "",
        "opened": False,
        "opened_at_utc": None,
        "opened_via": None,
        "opened_turn_id": None,
        "opened_tick_id": None,
        "carried_by_host": (carried_by_host or "").strip(),
        "delivery_status": clean_status,
        "refusal_statement": refusal_note,
    }
    target = _inbox_dir(mailbox_dir) / f"{lid}.json"
    _atomic_write_json(target, record)

    # Return host-safe summary (STRICTLY omitting `opened`, `opened_at_utc`, and `body_b64`).
    summary: dict[str, Any] = {
        "letter_id": lid,
        "sender": clean_sender,
        "subject": record["subject"],
        "arrival_at_utc": arrival_iso,
        "delivery_status": clean_status,
        "refusal_statement": refusal_note,
        "encoding": MAILBOX_ENCODING,
    }
    if clean_emotion:
        summary["emotion"] = clean_emotion
    return summary


def filter_mailbox_records(
    records: list[dict[str, Any]],
    *,
    inhouse_only: bool = False,
) -> list[dict[str, Any]]:
    """Shared filter used by both `list_mailbox_summary` and `build_mailbox_wake_counts`."""
    if not inhouse_only:
        return list(records)
    return [r for r in records if str(r.get("delivery_mode") or "") == DELIVERY_MODE_INHOUSE]


def compute_hidden_external_fingerprint(
    *,
    mailbox_dir: str | Path | None = None,
) -> str:
    """Return an opaque SHA-256 fingerprint of delivered unopened non-inhouse inbox letters (or '')."""
    inbound_records = _iter_folder_records(_inbox_dir(mailbox_dir))
    hidden_ids = sorted(
        str(r.get("letter_id") or "")
        for r in inbound_records
        if str(r.get("delivery_mode") or "") != DELIVERY_MODE_INHOUSE
        and str(r.get("delivery_status") or "delivered") == "delivered"
        and not bool(r.get("opened", False))
        and str(r.get("letter_id") or "")
    )
    if not hidden_ids:
        return ""
    return hashlib.sha256("\n".join(hidden_ids).encode("utf-8")).hexdigest()


def _wake_state_path(mailbox_dir: str | Path | None = None) -> Path:
    return resolve_mailbox_dir(mailbox_dir) / ".wake_state.json"


def get_surfaced_external_fingerprint(*, mailbox_dir: str | Path | None = None) -> str:
    """Return the last deduplicated hidden-external-inbox fingerprint recorded after a wake."""
    path = _wake_state_path(mailbox_dir)
    if not path.is_file():
        return ""
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            return str(raw.get("surfaced_external_fp") or "")
    except Exception:
        pass
    return ""


def set_surfaced_external_fingerprint(
    fingerprint: str,
    *,
    mailbox_dir: str | Path | None = None,
) -> None:
    """Persist the opaque hidden-external-inbox fingerprint (zero prose, zero letter IDs)."""
    path = _wake_state_path(mailbox_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(
        json.dumps({"surfaced_external_fp": str(fingerprint or "")}, indent=2),
        encoding="utf-8",
    )
    os.replace(tmp, path)


_VALID_OPENED_VIA: frozenset[str] = frozenset({"turn", "pulse", "reflection"})


def _extract_opened_provenance(rec: dict[str, Any]) -> dict[str, Any]:
    """Return honest companion-private open provenance without fabricating missing fields."""
    if not bool(rec.get("opened", False)):
        return {
            "opened_via": None,
            "opened_at_utc": None,
            "opened_turn_id": None,
            "opened_tick_id": None,
        }
    raw_via = str(rec.get("opened_via") or "").strip().lower() or None
    if raw_via not in _VALID_OPENED_VIA:
        raw_via = None
    opened_at = str(rec.get("opened_at_utc") or "").strip() or None
    turn_id = str(rec.get("opened_turn_id") or "").strip() or None
    tick_id = str(rec.get("opened_tick_id") or "").strip() or None
    return {
        "opened_via": raw_via,
        "opened_at_utc": opened_at,
        "opened_turn_id": turn_id,
        "opened_tick_id": tick_id,
    }


def list_mailbox_summary(
    *,
    mailbox_dir: str | Path | None = None,
    include_unopened_flag: bool = False,
    inhouse_only: bool = False,
) -> dict[str, Any]:
    """Read-only mailbox listing for the companion obeying Clauses 1, 2, 3, 4, 5, 8, and 9.

    - Inbound entries contain `letter_id`, `sender`, `subject`, `arrival_at_utc`,
      `opened_by_me: bool`, `opened_via` (`"turn" | "pulse" | "reflection" | None`),
      stored `opened_at_utc`, and `opened_turn_id` / `opened_tick_id` actor refs
      (plus `unopened: bool` when `include_unopened_flag=True`, and
      `delivery_status`/`refusal_statement` if applicable).
      Outbox stays strictly untouched (zero recipient read receipts).
    - When `inhouse_only=True`, filters both `inbound` and `outbox` strictly via
      `filter_mailbox_records(..., inhouse_only=True)` so external subject lines never leak
      into memory-enabled wakes or `self_reflection`.
    - STRICTLY ZERO preview, ZERO snippet, ZERO badge, ZERO body decoding, and ZERO mutation to `opened`.
    """
    inbound_records = filter_mailbox_records(
        _iter_folder_records(_inbox_dir(mailbox_dir)),
        inhouse_only=inhouse_only,
    )
    inbound_records.sort(key=lambda r: str(r.get("arrival_at_utc") or ""), reverse=True)

    inbound_list: list[dict[str, Any]] = []
    for rec in inbound_records:
        opened_flag = bool(rec.get("opened", False))
        prov = _extract_opened_provenance(rec)
        item: dict[str, Any] = {
            "letter_id": str(rec["letter_id"]),
            "sender": str(rec.get("sender") or DEFAULT_CORRESPONDENT),
            "subject": str(rec.get("subject", "")),  # Clause 2: "" is valid first-class state
            "arrival_at_utc": str(rec.get("arrival_at_utc") or ""),  # Clause 3: arrival, never sent_at
            "opened_by_me": opened_flag,
            **prov,
        }
        if include_unopened_flag:
            item["unopened"] = not opened_flag
        dstat = str(rec.get("delivery_status") or "delivered")
        if dstat != "delivered":
            item["delivery_status"] = dstat
            if rec.get("refusal_statement"):
                item["refusal_statement"] = str(rec["refusal_statement"])
        inbound_list.append(item)

    outbox_records = filter_mailbox_records(
        _iter_folder_records(_outbox_dir(mailbox_dir)),
        inhouse_only=inhouse_only,
    )
    outbox_records.sort(key=lambda r: str(r.get("queued_at_utc") or ""), reverse=True)
    outbox_list: list[dict[str, Any]] = [
        {
            "letter_id": str(rec["letter_id"]),
            "recipient": str(rec.get("recipient") or DEFAULT_CORRESPONDENT),
            "subject": str(rec.get("subject", "")),
            "queued_at_utc": str(rec.get("queued_at_utc") or ""),
            "status": str(rec.get("status") or "awaiting_host_approval"),
            "delivery_status": str(rec.get("delivery_status") or ""),
            "refusal_statement": str(rec.get("refusal_statement") or ""),
            "withdrawal_statement": str(rec.get("withdrawal_statement") or ""),
        }
        for rec in outbox_records
    ]

    return {
        "inbound": inbound_list,
        "outbox": outbox_list,
    }


def build_mailbox_wake_counts(
    *,
    mailbox_dir: str | Path | None = None,
    inhouse_only: bool = False,
) -> dict[str, int]:
    """Read-only counts for the resident's own dedicated mailbox wake payload.

    Uses the exact same `filter_mailbox_records` helper as `list_mailbox_summary`.
    When `inhouse_only=True`, also returns a bare `external_unopened_hidden` integer count
    (zero sender, zero subject, zero preview, zero mutation to `opened`).
    Never expose `inbox_unopened` or `external_unopened_hidden` to host UI views,
    `/api/menu-status/`, or other residents.
    """
    all_inbound = _iter_folder_records(_inbox_dir(mailbox_dir))
    all_outbox = _iter_folder_records(_outbox_dir(mailbox_dir))
    inbound_records = filter_mailbox_records(all_inbound, inhouse_only=inhouse_only)
    outbox_records = filter_mailbox_records(all_outbox, inhouse_only=inhouse_only)

    delivered_inbound = [
        r for r in inbound_records if str(r.get("delivery_status") or "delivered") == "delivered"
    ]
    unopened = sum(1 for r in delivered_inbound if not bool(r.get("opened", False)))

    external_unopened_hidden = 0
    if inhouse_only:
        external_unopened_hidden = sum(
            1
            for r in all_inbound
            if str(r.get("delivery_mode") or "") != DELIVERY_MODE_INHOUSE
            and str(r.get("delivery_status") or "delivered") == "delivered"
            and not bool(r.get("opened", False))
        )

    return {
        "inbox_total": len(delivered_inbound),
        "inbox_unopened": unopened,
        "outbox_total": len(outbox_records),
        "external_unopened_hidden": external_unopened_hidden,
    }


def is_inhouse_letter_id(
    letter_id: str,
    *,
    mailbox_dir: str | Path | None = None,
) -> bool:
    """Return True iff `letter_id` is an `in_house_direct` letter in `inbox/` or `outbox/`."""
    for folder in (_inbox_dir(mailbox_dir), _outbox_dir(mailbox_dir)):
        try:
            _, rec = _load_letter_file(folder, letter_id)
        except (FileNotFoundError, ValueError, OSError):
            continue
        return str(rec.get("delivery_mode") or "") == DELIVERY_MODE_INHOUSE
    return False


def is_outbox_letter_id(
    letter_id: str,
    *,
    mailbox_dir: str | Path | None = None,
) -> bool:
    """Return True iff `letter_id` corresponds to an existing file in `outbox/` (strictly read-only)."""
    lid = (letter_id or "").strip()
    if not _LETTER_ID_RE.fullmatch(lid):
        return False
    base = _outbox_dir(mailbox_dir).resolve()
    target = (base / f"{lid}.json").resolve()
    return target.parent == base and target.is_file()


def _default_logs_dir_for_mailbox(
    mailbox_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
) -> Path:
    if logs_dir is not None:
        return Path(logs_dir)
    if mailbox_dir is not None:
        return Path(mailbox_dir).parent / "logs"
    return get_data_dir() / "logs"


def _log_mailbox_read_error(
    *,
    letter_id: str,
    exc: Exception,
    mailbox_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> None:
    """Record a zero-prose, zero-`opened` debug event when a letter cannot be read/decoded."""
    try:
        log_companion_event(
            category="mailbox_error",
            level="error",
            message=f"mailbox_open_failed: {type(exc).__name__}",
            detail={
                "letter_id": str(letter_id or "")[:64],
                "error_type": type(exc).__name__,
                "error": str(exc)[:240],
            },
            logs_dir=_default_logs_dir_for_mailbox(mailbox_dir, logs_dir),
            now_utc=now_utc,
            emit_python_log=False,
        )
    except Exception:
        pass


def open_mailbox_letter(
    letter_id: str,
    *,
    mailbox_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    opened_via: str | None = None,
    opened_actor_ref: str | None = None,
) -> dict[str, Any]:
    """Deliberate full-letter open by the companion ONLY (Clauses 4 & 10 + untrusted fencing).

    - Flips single-bit `opened` (`False -> True`) at this exact moment and writes it to disk
      alongside `opened_at_utc`, `opened_via`, and the actor ref (`opened_turn_id` / `opened_tick_id`).
    - Decodes `body_b64` and wraps it in `<external_data source="mailbox:peer" provenance="TOLD" ...>`.
    - NEVER auto-trusts URLs inside the letter for `fetch_webpage`.
    - Logs corrupt JSON / Base64 decode errors under `category="mailbox_error"` (zero prose, zero `opened`).
    """
    clean_via: str | None = None
    if opened_via is not None and str(opened_via).strip():
        clean_via = str(opened_via).strip().lower()
        if clean_via not in _VALID_OPENED_VIA:
            raise ValueError(
                f"opened_via must be one of {sorted(_VALID_OPENED_VIA)}, got {opened_via!r}"
            )
    clean_ref = str(opened_actor_ref or "").strip() or None
    folder = "inbox"
    try:
        path, rec = _load_letter_file(_inbox_dir(mailbox_dir), letter_id)
    except FileNotFoundError:
        try:
            path, rec = _load_letter_file(_outbox_dir(mailbox_dir), letter_id)
            folder = "outbox"
        except FileNotFoundError:
            raise
        except (OSError, ValueError) as exc:
            _log_mailbox_read_error(
                letter_id=letter_id,
                exc=exc,
                mailbox_dir=mailbox_dir,
                logs_dir=logs_dir,
                now_utc=now_utc,
            )
            raise ValueError(f"failed to read letter {letter_id!r}: {exc}") from exc
    except (OSError, ValueError) as exc:
        _log_mailbox_read_error(
            letter_id=letter_id,
            exc=exc,
            mailbox_dir=mailbox_dir,
            logs_dir=logs_dir,
            now_utc=now_utc,
        )
        raise ValueError(f"failed to read letter {letter_id!r}: {exc}") from exc

    if folder == "outbox":
        try:
            raw_body = decode_shrug_body(str(rec.get("body_b64") or ""))
        except Exception as exc:
            _log_mailbox_read_error(
                letter_id=str(rec.get("letter_id") or letter_id),
                exc=exc,
                mailbox_dir=mailbox_dir,
                logs_dir=logs_dir,
                now_utc=now_utc,
            )
            raise ValueError(f"failed to decode letter {letter_id!r} body: {exc}") from exc
        return {
            "ok": True,
            "folder": "outbox",
            "letter_id": str(rec["letter_id"]),
            "recipient": str(rec.get("recipient") or DEFAULT_CORRESPONDENT).strip().lower(),
            "subject": str(rec.get("subject", "")),
            "queued_at_utc": str(rec.get("queued_at_utc") or ""),
            "status": str(rec.get("status") or ""),
            "delivery_mode": str(rec.get("delivery_mode") or DELIVERY_MODE_EXTERNAL),
            "delivered_inbox_id": str(rec.get("delivered_inbox_id") or ""),
            "encoding": str(rec.get("encoding") or MAILBOX_ENCODING),
            "body": raw_body,
            "url_auto_trust": False,
        }

    dstat = str(rec.get("delivery_status") or "delivered")
    if dstat != "delivered":
        return {
            "ok": False,
            "letter_id": str(rec["letter_id"]),
            "delivery_status": dstat,
            "refusal_statement": str(rec.get("refusal_statement") or ""),
            "error": f"Letter {letter_id!r} cannot be opened because delivery_status={dstat!r}.",
        }

    try:
        raw_body = decode_shrug_body(str(rec.get("body_b64") or ""))
    except Exception as exc:
        _log_mailbox_read_error(
            letter_id=str(rec.get("letter_id") or letter_id),
            exc=exc,
            mailbox_dir=mailbox_dir,
            logs_dir=logs_dir,
            now_utc=now_utc,
        )
        raise ValueError(f"failed to decode letter {letter_id!r} body: {exc}") from exc

    # Clause 4: single-bit `opened` flips ONLY here on deliberate read (after decode succeeds).
    # First-open provenance is immutable so later re-opens never overwrite pulse/reflection history.
    if not bool(rec.get("opened", False)):
        rec["opened"] = True
        rec["opened_at_utc"] = _now_iso(now_utc)
        rec["opened_via"] = clean_via
        rec["opened_turn_id"] = clean_ref if clean_via == "turn" else None
        rec["opened_tick_id"] = clean_ref if clean_via in ("pulse", "reflection") else None
        _atomic_write_json(path, rec)

    sanitized = sanitize_untrusted_text(raw_body)
    sender = str(rec.get("sender") or DEFAULT_CORRESPONDENT).strip().lower()
    fenced_body = fence_external_data(
        sanitized.text,
        source=f"mailbox:{sender}",
        provenance="TOLD",
        report=sanitized,
    )
    prov = _extract_opened_provenance(rec)
    result: dict[str, Any] = {
        "ok": True,
        "folder": "inbox",
        "letter_id": str(rec["letter_id"]),
        "sender": sender,
        "subject": str(rec.get("subject", "")),
        "arrival_at_utc": str(rec.get("arrival_at_utc") or ""),
        "encoding": str(rec.get("encoding") or MAILBOX_ENCODING),
        "delivery_mode": str(rec.get("delivery_mode") or DELIVERY_MODE_EXTERNAL),
        "opened": True,
        **prov,
        "body": fenced_body,
        "url_auto_trust": False,
    }
    rec_emotion = str(rec.get("emotion") or "").strip()
    if rec_emotion:
        result["emotion"] = rec_emotion
    return result


def _resolve_inhouse_recipient(
    recipient_raw: str,
    *,
    base_dir: str | Path | None = None,
):
    """Resolve `recipient_raw` to a sibling `EntityContext` by slug, alias, entity_id, or unique display name."""
    from companion.entities import (
        get_entity_display_name,
        is_multi_entity_mode,
        load_entity_registry,
        resolve_entity_with_alias,
    )

    if not is_multi_entity_mode(base_dir=base_dir):
        return None, None
    reg = load_entity_registry(base_dir=base_dir)
    if not reg.house_mailbox.direct_inhouse_delivery:
        return None, reg

    token = (recipient_raw or "").strip().lower()
    if not token:
        return None, reg

    ent, _ = resolve_entity_with_alias(token, base_dir=base_dir)
    if ent is not None:
        return ent, reg

    # Match by stable entity_id
    for candidate in reg.entities:
        if candidate.entity_id.lower() == token:
            return candidate, reg

    # Match by unique case-insensitive display name
    name_matches = [
        candidate
        for candidate in reg.entities
        if get_entity_display_name(candidate).strip().lower() == token
    ]
    if len(name_matches) == 1:
        return name_matches[0], reg
    return None, reg


def _count_inhouse_sent_on_utc_day(outbox_folder: Path, utc_day_prefix: str) -> int:
    count = 0
    for rec in _iter_folder_records(outbox_folder):
        if rec.get("delivery_mode") != DELIVERY_MODE_INHOUSE:
            continue
        if rec.get("status") == "withdrawn":
            continue
        ts = str(rec.get("queued_at_utc") or "")
        if ts.startswith(utc_day_prefix):
            count += 1
    return count


def queue_outbound_letter(
    *,
    body: str,
    subject: str = "",
    recipient: str = DEFAULT_CORRESPONDENT,
    letter_id: str | None = None,
    mailbox_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    sender_entity: Any | None = None,
    base_dir: str | Path | None = None,
    strip_em_dashes_enabled: bool | None = None,
    outbound_cfg_path: str | Path | None = None,
) -> dict[str, Any]:
    """Queue an outbound letter from the companion in `data/mailbox/outbox/`.

    - **External correspondents (Clauses 2, 6, 10):** Stages Base64 body in `outbox/` with
      `status="awaiting_host_approval"` (ZERO send capability; host carries or refuses).
    - **In-house residents (multi-entity mode with `direct_inhouse_delivery=True`):**
      Delivers directly to the recipient resident's `inbox/` (respecting self-send refusal,
      recipient `mailbox.OFF`, and `max_inhouse_letters_per_day`), while recording the
      delivered copy in sender's `outbox/` and remaining visible read-only to the host.
      Clause 8 (`opened` privacy) remains strictly enforced.
    """
    clean_body = (body or "").strip()
    if not clean_body:
        raise ValueError("outbound letter body must be non-empty")
    clean_recipient = (recipient or DEFAULT_CORRESPONDENT).strip().lower()
    if not clean_recipient:
        raise ValueError("recipient must be non-empty")

    lid = (letter_id or "").strip() or f"out_{uuid.uuid4().hex[:12]}"
    if not _LETTER_ID_RE.fullmatch(lid):
        raise ValueError(f"invalid letter_id: {lid!r}")

    queued_iso = _now_iso(now_utc)
    clean_subject = str(subject if subject is not None else "")

    # Check if this is a direct in-house delivery between two residents on the same server.
    from companion.entities import get_active_entity
    from companion.guards.workload_budgets import is_workload_switched_off

    active_sender = sender_entity if sender_entity is not None else get_active_entity()

    # Opt-in outbound em-dash stripping (`sug_597fd03c5b08`), fail-safe.
    em_dashes_stripped = 0
    if strip_em_dashes_enabled is None:
        try:
            from companion.config import load_companion_config

            cfg_path = (
                active_sender.config_dir / "companion.json"
                if active_sender is not None
                else None
            )
            comp_cfg = load_companion_config(cfg_path)
            strip_on = bool(getattr(comp_cfg, "em_dash_strip_enabled", False))
        except Exception:
            strip_on = False
    else:
        strip_on = bool(strip_em_dashes_enabled)

    if strip_on:
        from companion.engine.em_dash import strip_em_dashes

        clean_body, em_strip_stats = strip_em_dashes(clean_body)
        em_dashes_stripped = int(em_strip_stats.get("stripped_count") or 0)

    body_b64 = encode_shrug_body(clean_body)
    sender_mailbox_matches = active_sender is not None and (
        mailbox_dir is None
        or Path(mailbox_dir).resolve() == (active_sender.data_dir / "mailbox").resolve()
    )
    if sender_mailbox_matches:
        target_entity, reg = _resolve_inhouse_recipient(clean_recipient, base_dir=base_dir)
        if target_entity is not None and reg is not None:
            if target_entity.entity_id == active_sender.entity_id:
                raise ValueError("cannot send a peer mailbox letter to yourself")
            if not target_entity.enabled:
                raise ValueError(f"house resident {target_entity.slug!r} is disabled")
            if is_workload_switched_off(
                "mailbox", switches_dir=active_sender.data_dir / "switches"
            ):
                raise ValueError("sender mailbox is disabled (mailbox.OFF)")
            if is_workload_switched_off(
                "mailbox", switches_dir=target_entity.data_dir / "switches"
            ):
                raise ValueError(
                    f"recipient {target_entity.slug!r} has mailbox.OFF enabled"
                )

            outbox_folder = _outbox_dir(active_sender.data_dir / "mailbox")
            day_prefix = queued_iso[:10]
            sent_today = _count_inhouse_sent_on_utc_day(outbox_folder, day_prefix)
            daily_cap = max(1, int(reg.house_mailbox.max_inhouse_letters_per_day))
            if sent_today >= daily_cap:
                raise ValueError(
                    f"in-house mailbox daily limit reached ({daily_cap} letters/day per resident)"
                )

            in_lid = f"in_{uuid.uuid4().hex[:12]}"
            inbound_record: dict[str, Any] = {
                "letter_id": in_lid,
                "direction": "inbound",
                "delivery_mode": DELIVERY_MODE_INHOUSE,
                "sender": active_sender.slug,
                "sender_entity_id": active_sender.entity_id,
                "recipient_entity_id": target_entity.entity_id,
                "paired_outbox_id": lid,
                "subject": clean_subject,
                "arrival_at_utc": queued_iso,
                "encoding": MAILBOX_ENCODING,
                "body_b64": body_b64,
                "opened": False,
                "opened_at_utc": None,
                "carried_by_host": DELIVERY_MODE_INHOUSE,
                "delivery_status": "delivered",
                "refusal_statement": "",
            }
            outbox_record: dict[str, Any] = {
                "letter_id": lid,
                "direction": "outbound",
                "delivery_mode": DELIVERY_MODE_INHOUSE,
                "sender_entity_id": active_sender.entity_id,
                "recipient": target_entity.slug,
                "recipient_entity_id": target_entity.entity_id,
                "delivered_inbox_id": in_lid,
                "subject": clean_subject,
                "queued_at_utc": queued_iso,
                "encoding": MAILBOX_ENCODING,
                "body_b64": body_b64,
                "status": "delivered",
                "delivery_status": "delivered",
                "host_decision": DELIVERY_MODE_INHOUSE,
                "host_decided_at_utc": queued_iso,
                "refusal_statement": "",
                "withdrawal_statement": "",
                "withdrawn_at_utc": None,
                "delivery_note": "Delivered directly within the house (visible read-only to host).",
                "em_dashes_stripped": em_dashes_stripped,
            }
            target_inbox_path = target_entity.data_dir / "mailbox" / "inbox" / f"{in_lid}.json"
            _atomic_write_json(target_inbox_path, inbound_record)
            _atomic_write_json(outbox_folder / f"{lid}.json", outbox_record)
            return {
                "status": "delivered",
                "delivery_mode": DELIVERY_MODE_INHOUSE,
                "letter_id": lid,
                "delivered_inbox_id": in_lid,
                "recipient": target_entity.slug,
                "recipient_entity_id": target_entity.entity_id,
                "subject": clean_subject,
                "queued_at_utc": queued_iso,
                "encoding": MAILBOX_ENCODING,
                "em_dashes_stripped": em_dashes_stripped,
            }

    from companion.guards.killswitch import is_mailbox_recipient_auto_approved

    effective_outbound_cfg = (
        outbound_cfg_path
        if outbound_cfg_path is not None
        else (active_sender.config_dir / "outbound.json" if active_sender is not None else None)
    )
    auto_approved = is_mailbox_recipient_auto_approved(
        clean_recipient,
        effective_outbound_cfg,
    )
    record: dict[str, Any] = {
        "letter_id": lid,
        "direction": "outbound",
        "delivery_mode": DELIVERY_MODE_EXTERNAL,
        "recipient": clean_recipient,
        "subject": clean_subject,  # Clause 2: "" valid
        "queued_at_utc": queued_iso,
        "encoding": MAILBOX_ENCODING,
        "body_b64": body_b64,
        "status": "approved_to_carry" if auto_approved else "awaiting_host_approval",
        "delivery_status": "approved_to_carry" if auto_approved else "pending_host_decision",
        "host_decision": "auto_approve_whitelist" if auto_approved else "",
        "host_decided_at_utc": queued_iso if auto_approved else None,
        "auto_approved": auto_approved,
        "refusal_statement": "",
        "withdrawal_statement": "",
        "withdrawn_at_utc": None,
        "delivery_note": "",
        "em_dashes_stripped": em_dashes_stripped,
    }
    target = _outbox_dir(mailbox_dir) / f"{lid}.json"
    _atomic_write_json(target, record)
    result: dict[str, Any] = {
        "status": record["status"],
        "delivery_mode": DELIVERY_MODE_EXTERNAL,
        "letter_id": lid,
        "recipient": clean_recipient,
        "subject": record["subject"],
        "queued_at_utc": queued_iso,
        "em_dashes_stripped": em_dashes_stripped,
        "encoding": MAILBOX_ENCODING,
    }
    if auto_approved:
        result["auto_approved"] = True
    return result


def withdraw_outbound_letter(
    letter_id: str,
    statement: str,
    *,
    mailbox_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Clause 7: withdraw a queued outbound letter with a mandatory plain-language statement.

    NEVER silently deletes the file; records `status='withdrawn'` and `withdrawal_statement`.
    """
    clean_stmt = (statement or "").strip()
    if not clean_stmt:
        raise ValueError(
            "Clause 7: withdrawing a queued letter requires a non-empty plain-language statement"
        )
    path, rec = _load_letter_file(_outbox_dir(mailbox_dir), letter_id)
    can_withdraw = rec.get("status") == "awaiting_host_approval" or (
        rec.get("status") == "approved_to_carry"
        and rec.get("host_decision") == "auto_approve_whitelist"
    )
    if not can_withdraw:
        raise ValueError(
            f"cannot withdraw letter {letter_id!r} with status={rec.get('status')!r}"
        )
    ts_iso = _now_iso(now_utc)
    rec["status"] = "withdrawn"
    rec["delivery_status"] = "withdrawn"
    rec["withdrawal_statement"] = clean_stmt
    rec["withdrawn_at_utc"] = ts_iso
    _atomic_write_json(path, rec)
    return {
        "status": "withdrawn",
        "letter_id": str(rec["letter_id"]),
        "withdrawal_statement": clean_stmt,
        "withdrawn_at_utc": ts_iso,
    }


def host_decide_outbound_letter(
    letter_id: str,
    *,
    decision: str,  # "approve_carry" | "refuse"
    refusal_statement: str = "",
    mailbox_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Clause 11: the primary host carries or refuses a queued outbound letter — ZERO body edit capability!

    Refusing MUST include a non-empty spoken plain-language `refusal_statement`.
    """
    dec = (decision or "").strip().lower()
    if dec not in VALID_OUTBOX_HOST_DECISIONS:
        raise ValueError(
            f"invalid host decision {decision!r}; expected one of {sorted(VALID_OUTBOX_HOST_DECISIONS)}"
        )
    path, rec = _load_letter_file(_outbox_dir(mailbox_dir), letter_id)
    if rec.get("status") != "awaiting_host_approval":
        raise ValueError(
            f"letter {letter_id!r} has status={rec.get('status')!r} and is not awaiting approval"
        )
    ts_iso = _now_iso(now_utc)
    if dec == "refuse":
        clean_refusal = (refusal_statement or "").strip()
        if not clean_refusal:
            raise ValueError(
                "Clause 11: refusing to carry a letter requires a non-empty spoken refusal statement"
            )
        rec["status"] = "refused"
        rec["delivery_status"] = "refused"
        rec["host_decision"] = "refuse"
        rec["host_decided_at_utc"] = ts_iso
        rec["refusal_statement"] = clean_refusal
    else:
        rec["status"] = "approved_to_carry"
        rec["delivery_status"] = "approved_to_carry"
        rec["host_decision"] = "approve_carry"
        rec["host_decided_at_utc"] = ts_iso
        rec["refusal_statement"] = ""

    # Clause 11 guarantee: body_b64 is NEVER modified by host_decide_outbound_letter.
    _atomic_write_json(path, rec)
    return {
        "letter_id": str(rec["letter_id"]),
        "status": rec["status"],
        "delivery_status": rec["delivery_status"],
        "refusal_statement": rec["refusal_statement"],
        "host_decided_at_utc": ts_iso,
        "encoding": rec.get("encoding", MAILBOX_ENCODING),
    }


def record_outbound_delivery_outcome(
    letter_id: str,
    *,
    outcome: str,  # "delivered" | "misdelivered"
    note: str = "",
    mailbox_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Clause 8: record delivery or misdelivery visible to both ends (never read/opened status)."""
    clean_out = (outcome or "").strip().lower()
    if clean_out not in VALID_DELIVERY_OUTCOMES:
        raise ValueError(
            f"invalid delivery outcome {outcome!r}; expected 'delivered' or 'misdelivered'"
        )
    path, rec = _load_letter_file(_outbox_dir(mailbox_dir), letter_id)
    if rec.get("status") not in ("approved_to_carry", "delivered", "misdelivered"):
        raise ValueError(
            f"cannot record delivery outcome on letter {letter_id!r} with status={rec.get('status')!r}"
        )
    rec["status"] = clean_out
    rec["delivery_status"] = clean_out
    rec["delivery_note"] = (note or "").strip()
    rec["delivery_recorded_at_utc"] = _now_iso(now_utc)
    _atomic_write_json(path, rec)
    return {
        "letter_id": str(rec["letter_id"]),
        "status": clean_out,
        "delivery_status": clean_out,
        "delivery_note": rec["delivery_note"],
    }


def _safe_decode_inhouse_body(rec: dict[str, Any]) -> tuple[str, str]:
    """Decode `body_b64` ONLY for `in_house_direct` records. Never touches `opened`."""
    if str(rec.get("delivery_mode") or "") != DELIVERY_MODE_INHOUSE:
        return "", ""
    b64 = str(rec.get("body_b64") or "")
    if not b64:
        return "", ""
    try:
        return decode_shrug_body(b64), ""
    except Exception as exc:
        return "", f"{type(exc).__name__}: {exc}"[:160]


def inspect_mailbox_health(
    *,
    mailbox_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    max_recent_errors: int = 5,
) -> dict[str, Any]:
    """Technical readability & integrity diagnostics (ZERO prose, ZERO `opened`, ZERO unread counts).

    Checks that every JSON file in `inbox/` and `outbox/` parses cleanly and that Base64
    payloads decode as UTF-8, plus counts recent `category="mailbox_error"` log events.
    """
    corrupt_files: list[dict[str, str]] = []
    inbox_total = 0
    outbox_total = 0

    for folder_name, folder_path in (
        ("inbox", _inbox_dir(mailbox_dir)),
        ("outbox", _outbox_dir(mailbox_dir)),
    ):
        if not folder_path.is_dir():
            continue
        for path in sorted(folder_path.glob("*.json")):
            if folder_name == "inbox":
                inbox_total += 1
            else:
                outbox_total += 1
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict) or not raw.get("letter_id"):
                    raise ValueError("missing required letter_id or non-object JSON")
                b64 = raw.get("body_b64")
                dstat = str(raw.get("delivery_status") or "delivered")
                if b64:
                    decode_shrug_body(str(b64))
                elif folder_name == "inbox" and dstat == "delivered":
                    raise ValueError("delivered inbox letter has empty body_b64")
            except Exception as exc:
                corrupt_files.append(
                    {
                        "folder": folder_name,
                        "filename": path.name,
                        "error": f"{type(exc).__name__}: {exc}"[:160],
                    }
                )

    recent_errors: list[dict[str, str]] = []
    recent_errors_total = 0
    log_file = _default_logs_dir_for_mailbox(mailbox_dir, logs_dir) / "companion.jsonl"
    if log_file.is_file():
        try:
            lines = log_file.read_text(encoding="utf-8", errors="replace").splitlines()
            for line in lines:
                if '"mailbox_error"' not in line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    continue
                if ev.get("category") != "mailbox_error":
                    continue
                recent_errors_total += 1
                detail = ev.get("detail") if isinstance(ev.get("detail"), dict) else {}
                recent_errors.append(
                    {
                        "ts_utc": str(ev.get("ts_utc") or ""),
                        "message": str(ev.get("message") or "")[:120],
                        "letter_id": str(detail.get("letter_id") or "")[:64],
                        "error_type": str(detail.get("error_type") or "")[:64],
                    }
                )
        except OSError:
            pass

    if max_recent_errors > 0 and len(recent_errors) > max_recent_errors:
        recent_errors = recent_errors[-max_recent_errors:]

    return {
        "ok": len(corrupt_files) == 0 and recent_errors_total == 0,
        "inbox_files_total": inbox_total,
        "outbox_files_total": outbox_total,
        "corrupt_files_count": len(corrupt_files),
        "corrupt_files": corrupt_files,
        "recent_read_errors_count": recent_errors_total,
        "recent_read_errors": list(reversed(recent_errors)),
    }


def list_host_mailbox_view(
    *,
    mailbox_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    expose_opened: bool | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Host-safe metadata-only mailbox view for the primary host's drawer.

    - NEVER decodes or returns letter prose (`body_text` is omitted for all mail).
    - STRICTLY exposes zero unread counter and zero `opened_at_utc` / `opened_via`.
    - When `expose_opened` is False (default; or `host_expose_opened_status=False` in
      `entities/registry.json`), strictly omits `opened` everywhere (Clause 8 default).
    - When `expose_opened` is True (host opt-in in `entities/registry.json`), includes a
      boolean `opened` indicator ONLY on inbound rows (whether the addressed resident on
      this server has opened the letter) — NEVER on outbox rows and NEVER exposed to senders.
    - External approved letters retain opaque `carry_package_b64` for manual carry if needed.
    - Includes `health` technical readability diagnostics (zero prose, zero `opened`).
    """
    if expose_opened is None:
        effective_expose_opened = False
        try:
            from companion.entities import is_multi_entity_mode, load_entity_registry

            if is_multi_entity_mode(base_dir=base_dir):
                effective_expose_opened = bool(
                    load_entity_registry(base_dir=base_dir).house_mailbox.host_expose_opened_status
                )
        except Exception:
            effective_expose_opened = False
    else:
        effective_expose_opened = bool(expose_opened)

    inbound_raw = _iter_folder_records(_inbox_dir(mailbox_dir))
    inbound_raw.sort(key=lambda r: str(r.get("arrival_at_utc") or ""), reverse=True)
    inbound_host: list[dict[str, Any]] = []
    for r in inbound_raw:
        item: dict[str, Any] = {
            "letter_id": str(r["letter_id"]),
            "sender": str(r.get("sender") or DEFAULT_CORRESPONDENT),
            "sender_entity_id": str(r.get("sender_entity_id") or ""),
            "subject": str(r.get("subject", "")),
            "arrival_at_utc": str(r.get("arrival_at_utc") or ""),
            "carried_by_host": str(r.get("carried_by_host") or ""),
            "delivery_mode": str(r.get("delivery_mode") or DELIVERY_MODE_EXTERNAL),
            "delivery_status": str(r.get("delivery_status") or "delivered"),
            "refusal_statement": str(r.get("refusal_statement") or ""),
            "encoding": str(r.get("encoding") or MAILBOX_ENCODING),
        }
        if effective_expose_opened:
            item["opened"] = bool(r.get("opened", False))
        inbound_host.append(item)

    outbox_raw = _iter_folder_records(_outbox_dir(mailbox_dir))
    outbox_raw.sort(key=lambda r: str(r.get("queued_at_utc") or ""), reverse=True)
    outbox_host: list[dict[str, Any]] = []
    for r in outbox_raw:
        outbox_host.append(
            {
                "letter_id": str(r["letter_id"]),
                "recipient": str(r.get("recipient") or DEFAULT_CORRESPONDENT),
                "recipient_entity_id": str(r.get("recipient_entity_id") or ""),
                "subject": str(r.get("subject", "")),
                "queued_at_utc": str(r.get("queued_at_utc") or ""),
                "status": str(r.get("status") or "awaiting_host_approval"),
                "delivery_mode": str(r.get("delivery_mode") or DELIVERY_MODE_EXTERNAL),
                "delivery_status": str(r.get("delivery_status") or ""),
                "host_decision": str(r.get("host_decision") or ""),
                "auto_approved": bool(
                    r.get("auto_approved") or r.get("host_decision") == "auto_approve_whitelist"
                ),
                "refusal_statement": str(r.get("refusal_statement") or ""),
                "withdrawal_statement": str(r.get("withdrawal_statement") or ""),
                "delivery_note": str(r.get("delivery_note") or ""),
                "encoding": str(r.get("encoding") or MAILBOX_ENCODING),
                "body_b64_bytes": len(str(r.get("body_b64") or "")),
                "carry_package_b64": (
                    str(r.get("body_b64") or "")
                    if r.get("status") == "approved_to_carry"
                    else ""
                ),
            }
        )

    return {
        "inbound": inbound_host,
        "outbox": outbox_host,
        "health": inspect_mailbox_health(mailbox_dir=mailbox_dir, logs_dir=logs_dir),
        "host_expose_opened_status": effective_expose_opened,
    }


def list_house_correspondence(
    *,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Host-only, metadata-only unified chronological ledger of ALL house mailbox events.

    - Covers three event kinds:
      1. `in_house`: direct resident-to-resident letters (deduplicated on `paired_outbox_id`).
      2. `external_inbound`: external letters delivered to a resident's inbox.
      3. `external_outbound`: external letters queued/approved/delivered/refused/withdrawn by a resident.
    - NEVER decodes or returns letter body prose (`body_text` / `body_b64` strictly omitted).
    - Resolves live entity display names via stable `entity_id` (survives lossless renames).
    - Strictly omits `opened` whenever `host_expose_opened_status=False`; when `True`,
      includes boolean `opened` ONLY on addressed-resident events (`in_house` and
      `external_inbound`) and NEVER on `external_outbound` (and never shared with senders).
    - Aggregates per-room readability health diagnostics (`room_health`, `overall_health_ok`).
    """
    from companion.entities import get_entity_display_name, load_entity_registry

    reg = load_entity_registry(base_dir=base_dir)
    expose_opened = bool(reg.house_mailbox.host_expose_opened_status)

    id_to_meta: dict[str, dict[str, str]] = {}
    slug_to_id: dict[str, str] = {}
    for ent in reg.entities:
        disp = get_entity_display_name(ent)
        id_to_meta[ent.entity_id] = {"entity_id": ent.entity_id, "slug": ent.slug, "name": disp}
        slug_to_id[ent.slug] = ent.entity_id
        for alias in ent.aliases:
            slug_to_id[alias] = ent.entity_id

    def _label(eid: str, fallback_slug: str) -> tuple[str, str]:
        resolved_id = eid or slug_to_id.get(fallback_slug.lower(), "")
        if resolved_id and resolved_id in id_to_meta:
            m = id_to_meta[resolved_id]
            return m["name"], m["slug"]
        return fallback_slug or "Unknown", fallback_slug

    letters: list[dict[str, Any]] = []
    seen_inhouse_keys: set[str] = set()
    room_health: list[dict[str, Any]] = []

    for ent in reg.entities:
        mb_dir = ent.data_dir / "mailbox"
        health = inspect_mailbox_health(mailbox_dir=mb_dir, logs_dir=ent.data_dir / "logs")
        room_health.append(
            {
                "entity_id": ent.entity_id,
                "slug": ent.slug,
                "display_name": id_to_meta[ent.entity_id]["name"],
                **health,
            }
        )

        # 1. Inbound letters (both in-house direct and external inbound).
        for rec in _iter_folder_records(mb_dir / "inbox"):
            mode = str(rec.get("delivery_mode") or DELIVERY_MODE_EXTERNAL)
            is_inhouse = mode == DELIVERY_MODE_INHOUSE
            if is_inhouse:
                dedup_key = str(rec.get("paired_outbox_id") or rec.get("letter_id") or "")
                if dedup_key in seen_inhouse_keys:
                    continue
                seen_inhouse_keys.add(dedup_key)

            sender_name, sender_slug = _label(
                str(rec.get("sender_entity_id") or ""),
                str(rec.get("sender") or DEFAULT_CORRESPONDENT),
            )
            recip_name, recip_slug = _label(
                str(rec.get("recipient_entity_id") or ent.entity_id),
                ent.slug,
            )
            ts = str(rec.get("arrival_at_utc") or "")
            dstat = str(rec.get("delivery_status") or "delivered")
            entry: dict[str, Any] = {
                "event_kind": "in_house" if is_inhouse else "external_inbound",
                "delivery_mode": mode,
                "letter_id": str(rec.get("letter_id") or ""),
                "paired_outbox_id": str(rec.get("paired_outbox_id") or ""),
                "room_slug": ent.slug,
                "sender_name": sender_name,
                "sender_slug": sender_slug,
                "sender_entity_id": str(rec.get("sender_entity_id") or ""),
                "recipient_name": recip_name,
                "recipient_slug": recip_slug,
                "recipient_entity_id": str(rec.get("recipient_entity_id") or ent.entity_id),
                "subject": str(rec.get("subject", "")),
                "event_at_utc": ts,
                "arrival_at_utc": ts,
                "status": dstat,
                "delivery_status": dstat,
                "auto_approved": False,
                "refusal_statement": str(rec.get("refusal_statement") or ""),
                "withdrawal_statement": "",
                "delivery_note": "",
            }
            if expose_opened:
                entry["opened"] = bool(rec.get("opened", False))
            letters.append(entry)

        # 2. External outbound letters (in-house outbox copies are already represented above).
        for rec in _iter_folder_records(mb_dir / "outbox"):
            mode = str(rec.get("delivery_mode") or DELIVERY_MODE_EXTERNAL)
            if mode == DELIVERY_MODE_INHOUSE:
                continue
            sender_name, sender_slug = _label(ent.entity_id, ent.slug)
            recip_slug = str(rec.get("recipient") or DEFAULT_CORRESPONDENT).strip().lower()
            recip_name = recip_slug or "Unknown"
            ts = str(rec.get("queued_at_utc") or "")
            status = str(rec.get("status") or "awaiting_host_approval")
            dstat = str(rec.get("delivery_status") or status)
            letters.append(
                {
                    "event_kind": "external_outbound",
                    "delivery_mode": mode,
                    "letter_id": str(rec.get("letter_id") or ""),
                    "paired_outbox_id": "",
                    "room_slug": ent.slug,
                    "sender_name": sender_name,
                    "sender_slug": sender_slug,
                    "sender_entity_id": ent.entity_id,
                    "recipient_name": recip_name,
                    "recipient_slug": recip_slug,
                    "recipient_entity_id": "",
                    "subject": str(rec.get("subject", "")),
                    "event_at_utc": ts,
                    "arrival_at_utc": ts,
                    "status": status,
                    "delivery_status": dstat,
                    "host_decision": str(rec.get("host_decision") or ""),
                    "auto_approved": bool(
                        rec.get("auto_approved")
                        or rec.get("host_decision") == "auto_approve_whitelist"
                    ),
                    "refusal_statement": str(rec.get("refusal_statement") or ""),
                    "withdrawal_statement": str(rec.get("withdrawal_statement") or ""),
                    "delivery_note": str(rec.get("delivery_note") or ""),
                }
            )

    letters.sort(key=lambda item: str(item.get("event_at_utc") or ""), reverse=True)
    overall_ok = all(bool(rh.get("ok", True)) for rh in room_health)
    return {
        "house_name": reg.house_name,
        "direct_inhouse_delivery": reg.house_mailbox.direct_inhouse_delivery,
        "max_inhouse_letters_per_day": reg.house_mailbox.max_inhouse_letters_per_day,
        "host_expose_opened_status": expose_opened,
        "letters": letters,
        "room_health": room_health,
        "overall_health_ok": overall_ok,
    }
