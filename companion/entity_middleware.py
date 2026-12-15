"""Django middleware binding `/e/<slug>/...` routes to thread-safe `EntityContext`.

Enforces:
- Canonical slug resolution + `302` redirect for retired aliases (preserving path & query).
- `404` for unknown or disabled room slugs.
- Strict guest single-room confinement in multi-entity mode:
  - Room-scoped guests (`request.session['guest_entity_id']`) receive `403` on any
    other room (`/e/<other>/...`), `/` (House Map), and `/house/...`.
  - Any authenticated non-primary user receives `403` on `/` (House Map) and `/house/...`.
- Zero behavioral change when `entities/registry.json` is absent (single-entity mode).
"""

from __future__ import annotations

import re
from collections.abc import Callable

from django.http import (
    Http404,
    HttpRequest,
    HttpResponse,
    HttpResponseForbidden,
    HttpResponseRedirect,
)

from companion.auth import is_correspondent_user, is_primary_user
from companion.entities import (
    entity_context,
    is_multi_entity_mode,
    resolve_entity_with_alias,
)

_ENTITY_PATH_RE = re.compile(r"^/e/([^/]+)(/.*)?$")
_HOUSE_PUBLIC_PREFIXES: tuple[str, ...] = (
    "/login",
    "/logout",
    "/static/",
    "/admin/",
    "/api/correspondent/",
)
_CORRESPONDENT_ALLOWED_PREFIXES: tuple[str, ...] = (
    "/api/correspondent/",
    "/login",
    "/logout",
)


class EntityContextMiddleware:
    """Bind `request.entity` and `companion.entities._ACTIVE_ENTITY` for `/e/<slug>/...`."""

    def __init__(self, get_response: Callable[[HttpRequest], HttpResponse]) -> None:
        self.get_response = get_response

    def __call__(self, request: HttpRequest) -> HttpResponse:
        request.entity = None  # type: ignore[attr-defined]
        path = request.path_info or request.path or "/"

        # Fail-closed confinement for pull-only external correspondent accounts (both single- and multi-entity).
        user = getattr(request, "user", None)
        if user is not None and getattr(user, "is_authenticated", False) and is_correspondent_user(user):
            if not any(path == pref or path.startswith(pref) for pref in _CORRESPONDENT_ALLOWED_PREFIXES):
                return HttpResponseForbidden(
                    "Correspondent accounts are strictly restricted to correspondent mailbox endpoints."
                )

        m = _ENTITY_PATH_RE.match(path)
        if m:
            raw_slug = m.group(1)
            rest = m.group(2) or "/"
            if not is_multi_entity_mode():
                raise Http404("Multi-entity house mode is not configured.")

            ctx, was_alias = resolve_entity_with_alias(raw_slug)
            if ctx is None or not ctx.enabled:
                raise Http404(f"Unknown or disabled house room: {raw_slug}")

            if was_alias or raw_slug.lower() != ctx.slug or m.group(2) is None:
                target = f"/e/{ctx.slug}{rest}"
                qs = request.META.get("QUERY_STRING", "")
                if qs:
                    target = f"{target}?{qs}"
                return HttpResponseRedirect(target)

            request.entity = ctx  # type: ignore[attr-defined]
            with entity_context(ctx):
                # Enforce guest single-room confinement (except login/logout paths).
                is_room_auth_path = rest.startswith("/login") or rest.startswith("/logout")
                user = getattr(request, "user", None)
                if (
                    not is_room_auth_path
                    and user is not None
                    and getattr(user, "is_authenticated", False)
                ):
                    if not is_primary_user(user):
                        scoped_eid = str(request.session.get("guest_entity_id") or "").strip()
                        if scoped_eid and scoped_eid != ctx.entity_id:
                            return HttpResponseForbidden(
                                "Guest access is strictly scoped to a single room."
                            )
                return self.get_response(request)

        # Non-room path in multi-entity mode: keep `/` (House Map) and `/house/...` primary-only.
        if is_multi_entity_mode():
            is_public_house = any(
                path == pref or path.startswith(pref) for pref in _HOUSE_PUBLIC_PREFIXES
            )
            if not is_public_house:
                user = getattr(request, "user", None)
                if user is not None and getattr(user, "is_authenticated", False):
                    if not is_primary_user(user):
                        return HttpResponseForbidden(
                            "House map and house-level routes are restricted to the primary host."
                        )

        return self.get_response(request)
