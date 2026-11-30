"""Authenticated speaker identity and primary-user / guest access boundaries."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any

from django.http import HttpRequest, HttpResponse, HttpResponseForbidden

from companion.config import CompanionSettings, ModelsConfig, load_companion_config

# Non-primary users (guests and family) are strictly restricted to the `cheap` cloud tier
# (never `premium` or local models).
GUEST_ALLOWED_TIERS: frozenset[str] = frozenset({"cheap"})
FAMILY_GROUP_NAME = "family"


@dataclass(frozen=True)
class SpeakerIdentity:
    """Server-verified identity of the human currently talking to the companion."""

    username: str
    display_name: str
    is_primary: bool
    is_authenticated: bool = True
    is_family: bool = False

    @property
    def role_label(self) -> str:
        if self.is_primary:
            return "primary_human"
        if self.is_family:
            return "family"
        return "guest"

    @property
    def person_block_id(self) -> str:
        return f"people/{self.username}"


def normalize_username(username: str) -> str:
    return (username or "").strip().lower()


def default_primary_speaker(
    *,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
) -> SpeakerIdentity:
    cfg = (
        companion_cfg
        if companion_cfg is not None
        else load_companion_config(companion_cfg_path)
    )
    return SpeakerIdentity(
        username=normalize_username(cfg.primary_username),
        display_name=cfg.primary_display_name,
        is_primary=True,
        is_authenticated=True,
    )


def is_primary_user(
    user: Any,
    *,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
) -> bool:
    if user is None or not getattr(user, "is_authenticated", False):
        return False
    cfg = (
        companion_cfg
        if companion_cfg is not None
        else load_companion_config(companion_cfg_path)
    )
    return normalize_username(getattr(user, "username", "")) == normalize_username(
        cfg.primary_username
    )


def is_family_user(
    user: Any,
    *,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
) -> bool:
    """Return True if `user` is an authenticated non-primary user with the `family` qualifier."""
    if user is None or not getattr(user, "is_authenticated", False):
        return False
    if is_primary_user(
        user,
        companion_cfg=companion_cfg,
        companion_cfg_path=companion_cfg_path,
    ):
        return False
    groups = getattr(user, "groups", None)
    if groups is not None and hasattr(groups, "filter"):
        try:
            return bool(groups.filter(name=FAMILY_GROUP_NAME).exists())
        except Exception:
            pass
    return bool(getattr(user, "is_family", False))


def list_existing_usernames(
    *,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
) -> set[str]:
    """Return normalized usernames of existing accounts (always including `primary_username`)."""
    cfg = (
        companion_cfg
        if companion_cfg is not None
        else load_companion_config(companion_cfg_path)
    )
    usernames: set[str] = {normalize_username(cfg.primary_username)}
    try:
        from django.conf import settings

        if settings.configured:
            from django.contrib.auth import get_user_model

            User = get_user_model()
            for raw_u in User.objects.values_list("username", flat=True):
                norm_u = normalize_username(str(raw_u or ""))
                if norm_u:
                    usernames.add(norm_u)
    except Exception:
        pass
    return usernames


def validate_thread_user(
    raw_user: Any,
    *,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
) -> str:
    """Normalize and validate a thread's `user` target (`<existing-username>` or `'any'`)."""
    cfg = (
        companion_cfg
        if companion_cfg is not None
        else load_companion_config(companion_cfg_path)
    )
    if raw_user is None:
        return normalize_username(cfg.primary_username)
    if not isinstance(raw_user, str) or not raw_user.strip():
        raise ValueError("thread 'user' must be a non-empty username or 'any'")
    cleaned = normalize_username(raw_user)
    if cleaned == "any":
        return "any"
    existing = list_existing_usernames(companion_cfg=cfg)
    if cleaned not in existing:
        raise ValueError(
            f"thread 'user' must be an existing user ({sorted(existing)}) or 'any'; "
            f"got {raw_user!r}"
        )
    return cleaned


def resolve_speaker_from_user(
    user: Any,
    *,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
) -> SpeakerIdentity:
    """Build a server-verified `SpeakerIdentity` from a Django authenticated user."""
    if user is None or not getattr(user, "is_authenticated", False):
        raise PermissionError("user must be authenticated")

    cfg = (
        companion_cfg
        if companion_cfg is not None
        else load_companion_config(companion_cfg_path)
    )
    raw_username = str(getattr(user, "username", "")).strip()
    username = normalize_username(raw_username)
    primary = username == normalize_username(cfg.primary_username)
    family = (not primary) and is_family_user(user, companion_cfg=cfg)

    full_name = ""
    if hasattr(user, "get_full_name"):
        full_name = str(user.get_full_name() or "").strip()
    first_name = str(getattr(user, "first_name", "") or "").strip()

    if full_name:
        display_name = full_name
    elif first_name:
        display_name = first_name
    elif primary:
        display_name = cfg.primary_display_name
    else:
        display_name = raw_username

    return SpeakerIdentity(
        username=username,
        display_name=display_name,
        is_primary=primary,
        is_authenticated=True,
        is_family=family,
    )


def allowed_tiers_for_speaker(
    speaker: SpeakerIdentity,
    models_cfg: ModelsConfig,
) -> list[str]:
    """Return the ordered list of tier IDs a speaker is permitted to select."""
    if speaker.is_primary:
        return list(models_cfg.tiers.keys())
    return [t for t in models_cfg.tiers.keys() if t in GUEST_ALLOWED_TIERS]


def require_primary_user(view_func: Callable[..., HttpResponse]) -> Callable[..., HttpResponse]:
    """View decorator enforcing that the authenticated user is the primary human."""

    @wraps(view_func)
    def _wrapped(request: HttpRequest, *args: Any, **kwargs: Any) -> HttpResponse:
        if not is_primary_user(getattr(request, "user", None)):
            return HttpResponseForbidden("Primary user access required.")
        return view_func(request, *args, **kwargs)

    return _wrapped
