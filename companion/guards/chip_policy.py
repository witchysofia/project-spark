"""Explicit chip policy allowlist for background jobs (Pattern §7).

Background jobs (such as post-response emotion classification and private diary
drafting) must never silently inherit "default" or escalate to the premium chip.
Config may choose only among safe, explicitly allowlisted chips.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


class ConfigError(ValueError):
    """Raised when configuration is missing, invalid, or attempts privilege escalation."""


ALLOWED_FOR_BACKGROUND: frozenset[str] = frozenset({"cheap", "local"})
ALLOWED_CHAT_TIERS: frozenset[str] = frozenset(
    {"cheap", "premium", "local", "local-unbound", "free"}
)
ALLOWED_LIVE_TIERS: frozenset[str] = frozenset({"live"})


def resolve_background_chip(
    value: object,
    *,
    allow_premium: bool = False,
    allow_nightmare_evaluator: bool = False,
) -> str:
    """Validate and return an explicitly allowlisted background chip ID.

    Rejects None, empty strings, "default", non-strings, unknown values, and
    (unless `allow_premium=True` is explicitly passed by an opted-in pulse module
    or `allow_nightmare_evaluator=True` is passed by the independent Nightmares
    rubric evaluator) "premium".
    """
    if value is None or not isinstance(value, str):
        raise ConfigError(
            "background work must name its chip explicitly as a string; "
            f"got {value!r}"
        )
    cleaned = value.strip()
    if cleaned in ("", "default"):
        raise ConfigError(
            "background work must name its chip explicitly; "
            "'default' means 'whatever is loaded', which is not a policy"
        )
    allowed = (
        ALLOWED_FOR_BACKGROUND | {"premium"}
        if (allow_premium or allow_nightmare_evaluator)
        else ALLOWED_FOR_BACKGROUND
    )
    if cleaned not in allowed:
        raise ConfigError(f"{value!r} is not permitted on the background path")
    return cleaned


def resolve_chat_tier(
    value: object,
    *,
    allowed_tiers: Mapping[str, Any] | Iterable[str] | None = None,
) -> str:
    """Validate a user-selected interactive text-chat tier.

    When `allowed_tiers` (e.g. `models_cfg.tiers`) is provided, accepts any configured,
    enabled, non-live tier from `models.json` while still rejecting live-only, disabled,
    or unknown tier IDs.
    """
    if not isinstance(value, str) or not value.strip():
        raise ConfigError(f"{value!r} is not a valid chat tier")
    cleaned = value.strip()
    if cleaned in ALLOWED_LIVE_TIERS:
        raise ConfigError(
            f"{value!r} is a live-audio tier and cannot be used on the text-chat path"
        )
    if allowed_tiers is not None:
        if isinstance(allowed_tiers, Mapping):
            valid = {
                str(k).strip()
                for k, v in allowed_tiers.items()
                if str(k).strip() not in ALLOWED_LIVE_TIERS
                and bool(getattr(v, "enabled", True))
                and not bool(getattr(v, "supports_live_audio", False))
            }
        else:
            valid = {
                str(k).strip()
                for k in allowed_tiers
                if str(k).strip() and str(k).strip() not in ALLOWED_LIVE_TIERS
            }
    else:
        valid = set(ALLOWED_CHAT_TIERS)
    if cleaned not in valid:
        raise ConfigError(
            f"{value!r} is not a valid chat tier; "
            f"expected one of {sorted(valid)}"
        )
    return cleaned


def resolve_live_tier(value: object) -> str:
    """Validate a bidirectional live-audio tier (never permitted on text/background paths)."""
    if not isinstance(value, str) or value.strip() not in ALLOWED_LIVE_TIERS:
        raise ConfigError(
            f"{value!r} is not a valid live audio tier; "
            f"expected one of {sorted(ALLOWED_LIVE_TIERS)}"
        )
    return value.strip()
