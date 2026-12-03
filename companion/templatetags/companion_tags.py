"""Django template tags for entity-aware room URLs and safe pixel-art portrait URLs."""

from __future__ import annotations

from typing import Any

from django import template
from django.conf import settings
from django.urls import reverse

from companion.entities import get_active_entity
from companion.portraits import (
    all_portrait_preload_urls,
    portrait_label,
    resolve_portrait_url,
)

register = template.Library()


@register.simple_tag
def room_url(view_name: str, *args: Any, **kwargs: Any) -> str:
    """Resolve a companion URL scoped to the active entity room (`/e/<slug>/...`) when set.

    Falls back to root `companion:<view_name>` in single-entity mode so all existing
    single-entity installations and tests remain 100% unchanged.
    """
    clean_name = str(view_name or "").strip()
    if clean_name.startswith("companion:"):
        clean_name = clean_name[len("companion:") :]
    ctx = get_active_entity()
    if ctx is not None:
        if kwargs:
            return reverse(
                f"companion:room:{clean_name}",
                kwargs={"entity_slug": ctx.slug, **kwargs},
            )
        return reverse(f"companion:room:{clean_name}", args=(ctx.slug, *args))
    if kwargs:
        return reverse(f"companion:{clean_name}", kwargs=kwargs)
    return reverse(f"companion:{clean_name}", args=args)


@register.simple_tag
def portrait_url(state: str) -> str:
    """Resolve portrait URL (entity room or static) with automatic fallback to `neutral.png`."""
    static_url = getattr(settings, "STATIC_URL", "/static/")
    return resolve_portrait_url(state, static_url=static_url)


@register.simple_tag
def portrait_preload_urls() -> list[str]:
    static_url = getattr(settings, "STATIC_URL", "/static/")
    return all_portrait_preload_urls(static_url=static_url)


@register.filter
def portrait_caption(state: str) -> str:
    return portrait_label(state)
