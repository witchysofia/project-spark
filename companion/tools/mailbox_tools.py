"""Companion Mailbox Tools (`mailbox_list`, `mailbox_open_letter`, `mailbox_queue_letter`, `mailbox_withdraw_letter`).

Enforces `sug_04a4ade597fe`:
- ZERO send/transmit tool exists here or in any pulse engine (Clause 6).
- `mailbox_list` returns read-only metadata with zero preview, zero snippet, zero badge,
  and zero unread counter (Clauses 1, 2, 3, 4).
- `mailbox_open_letter` is the ONLY deliberate action that flips `opened` (`False -> True`),
  and wraps decoded prose in `<external_data source="mailbox:peer" ...>` without
  auto-trusting any URLs inside the letter (Clause 4 + Security Invariant #3).
- `mailbox_withdraw_letter` requires a non-empty plain-language `statement` (Clause 7).
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from pathlib import Path
from typing import Any

from companion.memory.mailbox import (
    DEFAULT_CORRESPONDENT,
    list_mailbox_summary,
    open_mailbox_letter,
    queue_outbound_letter,
    withdraw_outbound_letter,
)

MAILBOX_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "mailbox_list",
        "description": (
            "Read-only listing of the peer mailbox. On inbound letters, shows letter_id, sender, "
            "optional subject, measured arrival_at_utc, opened_by_me, opened_via ('turn' | 'pulse' | "
            "'reflection' | null), stored opened_at_utc, and opened_turn_id / opened_tick_id "
            "(plus outbox queue status). Never shows previews, snippets, badges, or unread counts, "
            "and never flips opened status."
        ),
        "parameters": {"type": "object", "properties": {}},
    },
    {
        "name": "mailbox_open_letter",
        "description": (
            "Deliberately open and read the full contents of a letter by letter_id (either an inbound "
            "letter in your inbox or your own sent/queued letter in your outbox from mailbox_list). "
            "For inbound letters, this is the ONLY act that flips the single-bit `opened` flag and "
            "returns contents fenced as untrusted external correspondence (URLs inside are not auto-trusted)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "letter_id": {
                    "type": "string",
                    "description": "Exact letter_id from mailbox_list.",
                }
            },
            "required": ["letter_id"],
        },
    },
    {
        "name": "mailbox_queue_letter",
        "description": (
            "Stage a Base64-encoded outbound letter in `data/mailbox/outbox/` with "
            "status='awaiting_host_approval'. Has ZERO send capability; the primary host decides "
            "whether to carry or refuse (never edit)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "body": {
                    "type": "string",
                    "description": "Full plain-text body of your letter.",
                },
                "subject": {
                    "type": "string",
                    "description": "Optional subject line (empty string '' is completely valid).",
                },
                "recipient": {
                    "type": "string",
                    "description": "Recipient slug (default 'peer').",
                },
            },
            "required": ["body"],
        },
    },
    {
        "name": "mailbox_withdraw_letter",
        "description": (
            "Withdraw a letter currently awaiting the primary host's approval in the outbox. Requires a "
            "plain-language `statement` explaining the withdrawal (never deletes quietly)."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "letter_id": {
                    "type": "string",
                    "description": "Queued outbound letter_id to withdraw.",
                },
                "statement": {
                    "type": "string",
                    "description": "Required plain-language statement of withdrawal.",
                },
            },
            "required": ["letter_id", "statement"],
        },
    },
]


def build_mailbox_tool_schemas(
    *,
    base_dir: str | Path | None = None,
    sender_entity: Any | None = None,
) -> list[dict[str, Any]]:
    """Return mailbox tool schemas, enriching `mailbox_queue_letter` with in-house residents when active."""
    import copy

    from companion.entities import (
        get_active_entity,
        get_entity_display_name,
        is_multi_entity_mode,
        load_entity_registry,
    )

    if not is_multi_entity_mode(base_dir=base_dir):
        return list(MAILBOX_TOOL_SCHEMAS)
    reg = load_entity_registry(base_dir=base_dir)
    if not reg.house_mailbox.direct_inhouse_delivery:
        return list(MAILBOX_TOOL_SCHEMAS)

    active = sender_entity if sender_entity is not None else get_active_entity()
    siblings = [
        e
        for e in reg.entities
        if e.enabled and (active is None or e.entity_id != active.entity_id)
    ]
    if not siblings:
        return list(MAILBOX_TOOL_SCHEMAS)

    sibling_labels = ", ".join(
        f"{e.slug!r} ({get_entity_display_name(e)})" for e in siblings
    )
    cap = reg.house_mailbox.max_inhouse_letters_per_day
    schemas = copy.deepcopy(MAILBOX_TOOL_SCHEMAS)
    for schema in schemas:
        if schema.get("name") == "mailbox_queue_letter":
            schema["description"] = (
                f"Write a letter via the Peer Mailbox. To a housemate on this server ({sibling_labels}), "
                f"the letter is delivered directly into their inbox (up to {cap}/day; visible read-only to the "
                "house host, while your read/opened status stays private). To any external correspondent "
                "(e.g. 'peer'), it is staged in outbox with status='awaiting_host_approval' for host carry/refuse."
            )
            props = schema.get("parameters", {}).get("properties", {})
            if "recipient" in props:
                props["recipient"]["description"] = (
                    f"Recipient slug — housemates: {sibling_labels}; or external correspondent slug (default 'peer')."
                )
    return schemas


def make_mailbox_tool_handlers(
    *,
    is_primary: bool = True,
    mailbox_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
    sender_entity: Any | None = None,
    base_dir: str | Path | None = None,
    include_unopened_flag: bool = False,
    inhouse_only_fn: Callable[[], bool] | None = None,
    opened_via: str | None = None,
    opened_actor_ref: str | None = None,
    outbound_cfg_path: str | Path | None = None,
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Build primary-only mailbox tool handlers (hard-refusing guest sessions)."""
    if not is_primary:
        raise PermissionError("Mailbox tools are strictly isolated to primary-user sessions.")

    def _now() -> dt.datetime | None:
        return now_fn() if now_fn is not None else None

    def _list(_args: dict[str, Any]) -> dict[str, Any]:
        return list_mailbox_summary(
            mailbox_dir=mailbox_dir,
            include_unopened_flag=include_unopened_flag,
            inhouse_only=bool(inhouse_only_fn()) if inhouse_only_fn is not None else False,
        )

    def _open(args: dict[str, Any]) -> dict[str, Any]:
        try:
            return open_mailbox_letter(
                str(args.get("letter_id") or ""),
                mailbox_dir=mailbox_dir,
                now_utc=_now(),
                opened_via=opened_via,
                opened_actor_ref=opened_actor_ref,
            )
        except (FileNotFoundError, ValueError) as exc:
            return {"ok": False, "status": "refused", "error": str(exc)}

    def _queue(args: dict[str, Any]) -> dict[str, Any]:
        raw_subject = args.get("subject")
        try:
            return queue_outbound_letter(
                body=str(args.get("body") or ""),
                subject=str(raw_subject) if raw_subject is not None else "",
                recipient=str(args.get("recipient") or DEFAULT_CORRESPONDENT),
                mailbox_dir=mailbox_dir,
                now_utc=_now(),
                sender_entity=sender_entity,
                base_dir=base_dir,
                outbound_cfg_path=outbound_cfg_path,
            )
        except ValueError as exc:
            return {"status": "refused", "error": str(exc)}

    def _withdraw(args: dict[str, Any]) -> dict[str, Any]:
        try:
            return withdraw_outbound_letter(
                str(args.get("letter_id") or ""),
                str(args.get("statement") or ""),
                mailbox_dir=mailbox_dir,
                now_utc=_now(),
            )
        except (FileNotFoundError, ValueError) as exc:
            return {"status": "refused", "error": str(exc)}

    return {
        "mailbox_list": _list,
        "mailbox_open_letter": _open,
        "mailbox_queue_letter": _queue,
        "mailbox_withdraw_letter": _withdraw,
    }
