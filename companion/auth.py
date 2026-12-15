"""Authenticated speaker identity and primary-user / guest access boundaries."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any

from django.http import HttpRequest, HttpResponse, HttpResponseForbidden

from companion.config import CompanionSettings, ModelsConfig, get_config_dir, load_companion_config

# Non-primary users (guests and family) are strictly restricted to the `cheap` cloud tier
# (never `premium` or local models).
GUEST_ALLOWED_TIERS: frozenset[str] = frozenset({"cheap"})
FAMILY_GROUP_NAME = "family"
TRUSTED_GROUP_NAME = "trusted"
CORRESPONDENT_GROUP_NAME = "correspondent"

# 3-tier server-verified trust ladder (Clause VII).
TRUST_PRIMARY = "primary_human"
TRUST_PERMANENT = "permanent_user"
TRUST_EPHEMERAL = "ephemeral_guest"
EPHEMERAL_GUEST_GROUP = "ephemeral_guest"
VALID_TRUST_TIERS: frozenset[str] = frozenset(
    {TRUST_PRIMARY, TRUST_PERMANENT, TRUST_EPHEMERAL}
)


@dataclass(frozen=True)
class SpeakerIdentity:
    """Server-verified identity of the human currently talking to the companion."""

    username: str
    display_name: str
    is_primary: bool
    is_authenticated: bool = True
    is_family: bool = False
    is_trusted: bool = False
    trust_tier: str = TRUST_PRIMARY
    self_reported_name: str = ""

    def __post_init__(self) -> None:
        if self.is_primary:
            if self.trust_tier != TRUST_PRIMARY:
                object.__setattr__(self, "trust_tier", TRUST_PRIMARY)
        elif self.trust_tier == TRUST_PRIMARY:
            object.__setattr__(self, "trust_tier", TRUST_PERMANENT)
        elif self.trust_tier not in VALID_TRUST_TIERS:
            raise ValueError(f"invalid trust_tier: {self.trust_tier!r}")

    @property
    def is_ephemeral_guest(self) -> bool:
        return self.trust_tier == TRUST_EPHEMERAL

    @property
    def is_permanent_user(self) -> bool:
        return self.trust_tier == TRUST_PERMANENT

    @property
    def is_typing_cadence_eligible(self) -> bool:
        """Primary human, family, and trusted accounts (never guests)."""
        return bool(self.is_primary or self.is_family or self.is_trusted)

    @property
    def is_scratchpad_eligible(self) -> bool:
        """Primary human, family, and trusted accounts (never guests)."""
        return bool(self.is_primary or self.is_family or self.is_trusted)

    @property
    def role_label(self) -> str:
        if self.is_primary:
            return "primary_human"
        if self.is_family:
            return "family"
        if self.is_trusted:
            return "trusted"
        return "guest"

    @property
    def person_block_id(self) -> str:
        return f"people/{self.username}"


def normalize_username(username: str) -> str:
    return (username or "").strip().lower()


def _load_effective_companion_config(
    *,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
) -> CompanionSettings:
    """Resolve `CompanionSettings`, falling back to the first enabled entity at house root."""
    if companion_cfg is not None:
        return companion_cfg
    if companion_cfg_path is not None:
        return load_companion_config(companion_cfg_path)

    from companion.entities import get_active_entity, is_multi_entity_mode, list_entities

    if get_active_entity() is None and is_multi_entity_mode():
        root_cfg = get_config_dir() / "companion.json"
        if root_cfg.is_file():
            return load_companion_config(root_cfg)
        entities = list_entities(enabled_only=True) or list_entities(enabled_only=False)
        for ent in entities:
            ent_cfg = ent.config_dir / "companion.json"
            if ent_cfg.is_file():
                return load_companion_config(ent_cfg)
    return load_companion_config()


def default_primary_speaker(
    *,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
) -> SpeakerIdentity:
    cfg = _load_effective_companion_config(
        companion_cfg=companion_cfg,
        companion_cfg_path=companion_cfg_path,
    )
    return SpeakerIdentity(
        username=normalize_username(cfg.primary_username),
        display_name=cfg.primary_display_name,
        is_primary=True,
        is_authenticated=True,
        trust_tier=TRUST_PRIMARY,
    )


def is_primary_user(
    user: Any,
    *,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
) -> bool:
    if user is None or not getattr(user, "is_authenticated", False):
        return False
    cfg = _load_effective_companion_config(
        companion_cfg=companion_cfg,
        companion_cfg_path=companion_cfg_path,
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


def is_trusted_user(
    user: Any,
    *,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
) -> bool:
    """Return True if `user` is an authenticated non-primary user with the `trusted` qualifier."""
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
            return bool(groups.filter(name=TRUSTED_GROUP_NAME).exists())
        except Exception:
            pass
    return bool(getattr(user, "is_trusted", False))


def is_correspondent_user(
    user: Any,
    *,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
) -> bool:
    """Return True if `user` is an authenticated external pull-only mailbox correspondent.

    Correspondent accounts are strictly confined to `/api/correspondent/...` endpoints and
    may never access chat rooms, sessions, drawers, or house views.
    """
    if user is None or not getattr(user, "is_authenticated", False):
        return False
    if not getattr(user, "is_active", True):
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
            return bool(groups.filter(name=CORRESPONDENT_GROUP_NAME).exists())
        except Exception:
            pass
    return bool(getattr(user, "is_correspondent", False))


def list_existing_usernames(
    *,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
) -> set[str]:
    """Return normalized usernames of existing accounts (always including `primary_username`)."""
    cfg = _load_effective_companion_config(
        companion_cfg=companion_cfg,
        companion_cfg_path=companion_cfg_path,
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
    cfg = _load_effective_companion_config(
        companion_cfg=companion_cfg,
        companion_cfg_path=companion_cfg_path,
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


def _user_in_ephemeral_group(user: Any) -> bool:
    groups = getattr(user, "groups", None)
    if groups is None or not hasattr(groups, "filter"):
        return False
    try:
        return bool(groups.filter(name=EPHEMERAL_GUEST_GROUP).exists())
    except Exception:
        return False


def resolve_speaker_from_user(
    user: Any,
    *,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
) -> SpeakerIdentity:
    """Build a server-verified `SpeakerIdentity` from a Django authenticated user."""
    if user is None or not getattr(user, "is_authenticated", False):
        raise PermissionError("user must be authenticated")

    cfg = _load_effective_companion_config(
        companion_cfg=companion_cfg,
        companion_cfg_path=companion_cfg_path,
    )
    raw_username = str(getattr(user, "username", "")).strip()
    username = normalize_username(raw_username)
    primary = username == normalize_username(cfg.primary_username)
    ephemeral = (not primary) and _user_in_ephemeral_group(user)
    family = (not primary) and (not ephemeral) and is_family_user(user, companion_cfg=cfg)
    trusted = (not primary) and (not ephemeral) and (not family) and is_trusted_user(user, companion_cfg=cfg)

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

    if primary:
        trust_tier = TRUST_PRIMARY
        self_reported_name = ""
    elif ephemeral:
        trust_tier = TRUST_EPHEMERAL
        self_reported_name = display_name
    else:
        trust_tier = TRUST_PERMANENT
        self_reported_name = ""

    return SpeakerIdentity(
        username=username,
        display_name=display_name,
        is_primary=primary,
        is_authenticated=True,
        is_family=family,
        is_trusted=trusted,
        trust_tier=trust_tier,
        self_reported_name=self_reported_name,
    )


def allowed_tiers_for_speaker(
    speaker: SpeakerIdentity,
    models_cfg: ModelsConfig,
) -> list[str]:
    """Return the ordered list of text-chat tier IDs a speaker is permitted to select.

    WebSocket-only live audio tiers (`supports_live_audio=True`) are excluded here so
    they never leak into standard HTTP text turns; check `can_speaker_use_live_voice`
    for live call access.
    """
    if speaker.is_primary:
        return [
            t
            for t, tier_cfg in models_cfg.tiers.items()
            if bool(getattr(tier_cfg, "enabled", True))
            and not getattr(tier_cfg, "supports_live_audio", False)
        ]
    return [
        t
        for t, tier_cfg in models_cfg.tiers.items()
        if t in GUEST_ALLOWED_TIERS
        and bool(getattr(tier_cfg, "enabled", True))
        and not getattr(tier_cfg, "supports_live_audio", False)
    ]


def can_speaker_use_live_voice(
    speaker: SpeakerIdentity,
    models_cfg: ModelsConfig,
) -> bool:
    """Return True iff the speaker is primary and a live-audio tier is configured."""
    if not speaker.is_primary:
        return False
    return models_cfg.get_live_tier() is not None


def require_primary_user(view_func: Callable[..., HttpResponse]) -> Callable[..., HttpResponse]:
    """View decorator enforcing that the authenticated user is the primary human."""

    @wraps(view_func)
    def _wrapped(request: HttpRequest, *args: Any, **kwargs: Any) -> HttpResponse:
        if not is_primary_user(getattr(request, "user", None)):
            return HttpResponseForbidden("Primary user access required.")
        return view_func(request, *args, **kwargs)

    return _wrapped
