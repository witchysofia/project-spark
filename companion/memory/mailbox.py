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
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

from companion.config import get_data_dir
from companion.security.untrusted import fence_external_data, sanitize_untrusted_text

MAILBOX_ENCODING = "base64_shrug_v1"
DEFAULT_CORRESPONDENT = "peer"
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
    carried_by_host: str = "Peer Host -> Host",
    delivery_status: str = "delivered",  # "delivered" | "misdelivered" | "refused"
    host_refusal_statement: str = "",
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
    record: dict[str, Any] = {
        "letter_id": lid,
        "direction": "inbound",
        "sender": clean_sender,
        "subject": str(subject if subject is not None else ""),
        "arrival_at_utc": arrival_iso,
        "encoding": MAILBOX_ENCODING,
        "body_b64": encode_shrug_body(body) if body else "",
        "opened": False,
        "opened_at_utc": None,
        "carried_by_host": (carried_by_host or "").strip(),
        "delivery_status": clean_status,
        "refusal_statement": refusal_note,
    }
    target = _inbox_dir(mailbox_dir) / f"{lid}.json"
    _atomic_write_json(target, record)

    # Return host-safe summary (STRICTLY omitting `opened`, `opened_at_utc`, and `body_b64`).
    return {
        "letter_id": lid,
        "sender": clean_sender,
        "subject": record["subject"],
        "arrival_at_utc": arrival_iso,
        "delivery_status": clean_status,
        "refusal_statement": refusal_note,
        "encoding": MAILBOX_ENCODING,
    }


def list_mailbox_summary(
    *,
    mailbox_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Read-only mailbox listing for the companion obeying Clauses 1, 2, 3, 4, 5, 8, and 9.

    - Inbound entries contain ONLY `letter_id`, `sender`, `subject`, `arrival_at_utc`
      (plus explicit `delivery_status`/`refusal_statement` if misdelivered/refused).
    - STRICTLY ZERO preview, ZERO snippet, ZERO badge, ZERO unread counter, ZERO body decoding,
      and ZERO mutation to `opened`.
    """
    inbound_records = _iter_folder_records(_inbox_dir(mailbox_dir))
    inbound_records.sort(key=lambda r: str(r.get("arrival_at_utc") or ""), reverse=True)

    inbound_list: list[dict[str, Any]] = []
    for rec in inbound_records:
        item: dict[str, Any] = {
            "letter_id": str(rec["letter_id"]),
            "sender": str(rec.get("sender") or DEFAULT_CORRESPONDENT),
            "subject": str(rec.get("subject", "")),  # Clause 2: "" is valid first-class state
            "arrival_at_utc": str(rec.get("arrival_at_utc") or ""),  # Clause 3: arrival, never sent_at
        }
        dstat = str(rec.get("delivery_status") or "delivered")
        if dstat != "delivered":
            item["delivery_status"] = dstat
            if rec.get("refusal_statement"):
                item["refusal_statement"] = str(rec["refusal_statement"])
        inbound_list.append(item)

    outbox_records = _iter_folder_records(_outbox_dir(mailbox_dir))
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


def open_mailbox_letter(
    letter_id: str,
    *,
    mailbox_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Deliberate full-letter open by the companion ONLY (Clauses 4 & 10 + untrusted fencing).

    - Flips single-bit `opened` (`False -> True`) at this exact moment and writes it to disk.
    - Decodes `body_b64` and wraps it in `<external_data source="mailbox:peer" provenance="TOLD" ...>`.
    - NEVER auto-trusts URLs inside the letter for `fetch_webpage`.
    """
    path, rec = _load_letter_file(_inbox_dir(mailbox_dir), letter_id)
    dstat = str(rec.get("delivery_status") or "delivered")
    if dstat != "delivered":
        return {
            "ok": False,
            "letter_id": str(rec["letter_id"]),
            "delivery_status": dstat,
            "refusal_statement": str(rec.get("refusal_statement") or ""),
            "error": f"Letter {letter_id!r} cannot be opened because delivery_status={dstat!r}.",
        }

    # Clause 4: single-bit `opened` flips ONLY here on deliberate read.
    if not bool(rec.get("opened", False)):
        rec["opened"] = True
        rec["opened_at_utc"] = _now_iso(now_utc)
        _atomic_write_json(path, rec)

    raw_body = decode_shrug_body(str(rec.get("body_b64") or ""))
    sanitized = sanitize_untrusted_text(raw_body)
    sender = str(rec.get("sender") or DEFAULT_CORRESPONDENT).strip().lower()
    fenced_body = fence_external_data(
        sanitized.text,
        source=f"mailbox:{sender}",
        provenance="TOLD",
        report=sanitized,
    )
    return {
        "ok": True,
        "letter_id": str(rec["letter_id"]),
        "sender": sender,
        "subject": str(rec.get("subject", "")),
        "arrival_at_utc": str(rec.get("arrival_at_utc") or ""),
        "encoding": str(rec.get("encoding") or MAILBOX_ENCODING),
        "opened": True,
        "body": fenced_body,
        "url_auto_trust": False,
    }


def queue_outbound_letter(
    *,
    body: str,
    subject: str = "",
    recipient: str = DEFAULT_CORRESPONDENT,
    letter_id: str | None = None,
    mailbox_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Queue an outbound letter from the companion in `data/mailbox/outbox/` (Clauses 2, 6, 10).

    Sets `status="awaiting_host_approval"`. NEVER sends or transmits anything.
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
    record: dict[str, Any] = {
        "letter_id": lid,
        "direction": "outbound",
        "recipient": clean_recipient,
        "subject": str(subject if subject is not None else ""),  # Clause 2: "" valid
        "queued_at_utc": queued_iso,
        "encoding": MAILBOX_ENCODING,
        "body_b64": encode_shrug_body(clean_body),
        "status": "awaiting_host_approval",  # Clause 6: hard human gate
        "delivery_status": "pending_host_decision",
        "host_decision": "",
        "host_decided_at_utc": None,
        "refusal_statement": "",
        "withdrawal_statement": "",
        "withdrawn_at_utc": None,
        "delivery_note": "",
    }
    target = _outbox_dir(mailbox_dir) / f"{lid}.json"
    _atomic_write_json(target, record)
    return {
        "status": "awaiting_host_approval",
        "letter_id": lid,
        "recipient": clean_recipient,
        "subject": record["subject"],
        "queued_at_utc": queued_iso,
        "encoding": MAILBOX_ENCODING,
    }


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
    if rec.get("status") != "awaiting_host_approval":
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


def list_host_mailbox_view(
    *,
    mailbox_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Host-safe mailbox view for the primary host's drawer (Clauses 1, 8, 10, 11).

    - STRICTLY strips `opened` and `opened_at_utc` (Clause 8: read status NEVER shared with hosts).
    - STRICTLY exposes zero unread counter, zero preview, zero snippet (Clause 1).
    - Exposes `body_b64` ONLY as opaque Base64 shrug-layer package for approved carry export
      on outbound letters, never decoded prose preview.
    """
    inbound_raw = _iter_folder_records(_inbox_dir(mailbox_dir))
    inbound_raw.sort(key=lambda r: str(r.get("arrival_at_utc") or ""), reverse=True)
    inbound_host = [
        {
            "letter_id": str(r["letter_id"]),
            "sender": str(r.get("sender") or DEFAULT_CORRESPONDENT),
            "subject": str(r.get("subject", "")),
            "arrival_at_utc": str(r.get("arrival_at_utc") or ""),
            "carried_by_host": str(r.get("carried_by_host") or ""),
            "delivery_status": str(r.get("delivery_status") or "delivered"),
            "refusal_statement": str(r.get("refusal_statement") or ""),
            "encoding": str(r.get("encoding") or MAILBOX_ENCODING),
        }
        for r in inbound_raw
    ]

    outbox_raw = _iter_folder_records(_outbox_dir(mailbox_dir))
    outbox_raw.sort(key=lambda r: str(r.get("queued_at_utc") or ""), reverse=True)
    outbox_host = [
        {
            "letter_id": str(r["letter_id"]),
            "recipient": str(r.get("recipient") or DEFAULT_CORRESPONDENT),
            "subject": str(r.get("subject", "")),
            "queued_at_utc": str(r.get("queued_at_utc") or ""),
            "status": str(r.get("status") or "awaiting_host_approval"),
            "delivery_status": str(r.get("delivery_status") or ""),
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
        for r in outbox_raw
    ]

    return {
        "inbound": inbound_host,
        "outbox": outbox_host,
    }
