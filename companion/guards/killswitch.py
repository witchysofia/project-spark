"""Fail-closed outbound kill switch (Pattern §1, with scope fix).

`config/outbound.json` strictly gates external/outbound actions and
`outbound.sqlite` dispatch. It does NOT block local interactive browser chat
with Sofia. Any outbound path must call `require_outbound()` both before
generating outbound content and again inside `release_send()` immediately
before network dispatch.
"""

from __future__ import annotations

import json
from pathlib import Path


class OutboundOff(RuntimeError):
    """Raised before any outbound work or dispatch when outbound is disabled."""


def _default_cfg_path() -> Path:
    from companion.config import get_config_dir

    return get_config_dir() / "outbound.json"


def outbound_enabled(cfg_path: str | Path | None = None) -> bool:
    """Return True only if outbound.json parses as a JSON object with enabled === True.

    Missing files, unreadable files, malformed JSON, non-object JSON, missing
    keys, and truthy non-booleans like "false" or 1 all fail closed to False.
    """
    path = Path(cfg_path) if cfg_path is not None else _default_cfg_path()
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(cfg, dict):
        return False
    return cfg.get("enabled") is True


def external_mailbox_drafts_enabled(cfg_path: str | Path | None = None) -> bool:
    """Return True when external host-approved mailbox drafts may be queued in mailbox wakes.

    Enabled if `outbound.json` has `enabled === True` OR explicitly sets
    `allow_external_mailbox_drafts === True` (keeping autonomous network outbound
    and Permanence air-gapped outbound mode strictly disabled). Fails closed to False.
    """
    path = Path(cfg_path) if cfg_path is not None else _default_cfg_path()
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    if not isinstance(cfg, dict):
        return False
    return cfg.get("enabled") is True or cfg.get("allow_external_mailbox_drafts") is True


def mailbox_auto_approve_recipients(cfg_path: str | Path | None = None) -> frozenset[str]:
    """Return normalized lowercase external recipient slugs whitelisted for outbound auto-approval.

    Reads `mailbox_auto_approve_recipients` from `config/outbound.json`. Missing files,
    malformed JSON, or non-list values all fail closed to an empty frozenset.
    """
    path = Path(cfg_path) if cfg_path is not None else _default_cfg_path()
    try:
        cfg = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return frozenset()
    if not isinstance(cfg, dict):
        return frozenset()
    raw = cfg.get("mailbox_auto_approve_recipients")
    if not isinstance(raw, list):
        return frozenset()
    cleaned: set[str] = set()
    for item in raw:
        if isinstance(item, str):
            slug = item.strip().lower()
            if slug:
                cleaned.add(slug)
    return frozenset(cleaned)


def is_mailbox_recipient_auto_approved(
    recipient: str,
    cfg_path: str | Path | None = None,
) -> bool:
    """Return True only when `recipient` matches an explicit entry in `mailbox_auto_approve_recipients`."""
    clean = str(recipient or "").strip().lower()
    if not clean:
        return False
    return clean in mailbox_auto_approve_recipients(cfg_path)


def require_outbound(cfg_path: str | Path | None = None) -> None:
    """Raise OutboundOff unless outbound.json explicitly enables outbound actions."""
    if not outbound_enabled(cfg_path):
        raise OutboundOff("outbound disabled")
