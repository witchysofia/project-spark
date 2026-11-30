"""Django template tags for safe pixel-art portrait URL resolution and preloading."""

from __future__ import annotations

from django import template
from django.conf import settings

from companion.portraits import (
    all_portrait_preload_urls,
    portrait_label,
    resolve_portrait_url,
)

register = template.Library()


@register.simple_tag
def portrait_url(state: str) -> str:
    """Resolve static portrait URL with automatic fallback to `neutral.png`."""
    static_url = getattr(settings, "STATIC_URL", "/static/")
    return resolve_portrait_url(state, static_url=static_url)


@register.simple_tag
def portrait_preload_urls() -> list[str]:
    static_url = getattr(settings, "STATIC_URL", "/static/")
    return all_portrait_preload_urls(static_url=static_url)


@register.filter
def portrait_caption(state: str) -> str:
    return portrait_label(state)
