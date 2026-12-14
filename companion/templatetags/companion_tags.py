"""Django template tags for entity-aware room URLs and safe pixel-art portrait URLs."""

from __future__ import annotations

import html
import re
from typing import Any

from django import template
from django.conf import settings
from django.urls import reverse
from django.utils.safestring import mark_safe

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


_FENCE_RE = re.compile(r"```([a-zA-Z0-9_-]*)\n?(.*?)```", re.DOTALL)
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_BOLD_RE = re.compile(r"\*\*(.+?)\*\*")
_ITALIC_RE = re.compile(r"(?<!\*)\*([^*\n]+?)\*(?!\*)")


@register.filter(name="render_safe_markdown")
def render_safe_markdown(value: Any) -> str:
    """Render lightweight Markdown safely: HTML-escapes everything first, zero CDN."""
    raw = str(value or "")
    if not raw:
        return ""

    escaped = html.escape(raw, quote=True)
    code_blocks: list[str] = []

    def _stash_fence(match: re.Match[str]) -> str:
        code_text = match.group(2).strip("\n")
        idx = len(code_blocks)
        code_blocks.append(f'<pre class="md-code-block"><code>{code_text}</code></pre>')
        return f"\x00CODEBLOCK{idx}\x00"

    escaped = _FENCE_RE.sub(_stash_fence, escaped)

    inline_codes: list[str] = []

    def _stash_inline(match: re.Match[str]) -> str:
        idx = len(inline_codes)
        inline_codes.append(f'<code class="md-inline-code">{match.group(1)}</code>')
        return f"\x00INLINECODE{idx}\x00"

    escaped = _INLINE_CODE_RE.sub(_stash_inline, escaped)
    escaped = _BOLD_RE.sub(r"<strong>\1</strong>", escaped)
    escaped = _ITALIC_RE.sub(r"<em>\1</em>", escaped)

    lines = escaped.split("\n")
    out_lines: list[str] = []
    in_list = False
    for line in lines:
        stripped = line.lstrip()
        if (stripped.startswith("- ") or stripped.startswith("* ")) and not stripped.startswith("---"):
            if not in_list:
                out_lines.append('<ul class="md-list">')
                in_list = True
            out_lines.append(f"<li>{stripped[2:]}</li>")
        else:
            if in_list:
                out_lines.append("</ul>")
                in_list = False
            out_lines.append(line)
    if in_list:
        out_lines.append("</ul>")

    joined = "\n".join(out_lines)
    joined = re.sub(r"(</ul>|<pre class=\"md-code-block\">.*?</pre>)\n", r"\1", joined, flags=re.DOTALL)
    joined = joined.replace("\n<ul class=\"md-list\">", "<ul class=\"md-list\">")
    joined = joined.replace("\n<li>", "<li>").replace("</li>\n", "</li>")
    joined = joined.replace("\n", "<br>")

    for idx, block in enumerate(code_blocks):
        joined = joined.replace(f"\x00CODEBLOCK{idx}\x00", block)
    for idx, code in enumerate(inline_codes):
        joined = joined.replace(f"\x00INLINECODE{idx}\x00", code)

    return mark_safe(joined)


@register.filter(name="render_assistant_markdown")
def render_assistant_markdown(value: Any) -> str:
    """Render assistant turn Markdown with display-layer cleanup (verbatim `turns.sqlite`).

    Stored `turns.sqlite` rows remain 100% verbatim:
    - When `tool_turn_format_enabled: true`, strips leaked literal control markup /
      typed closing blocks from rendered display (`sug_87744c21af49` / `sug_16b7ac7c4ead`).
    - When `em_dash_strip_enabled: true`, strips unprotected em-dashes at display time.
    """
    raw = str(value or "")
    if not raw:
        return ""
    try:
        from companion.config import load_companion_config
        from companion.engine.em_dash import maybe_strip_em_dashes
        from companion.memory.format_failures import strip_literal_control_markup_for_display

        cfg = load_companion_config()
        if bool(getattr(cfg, "tool_turn_format_enabled", False)):
            raw, _ = strip_literal_control_markup_for_display(raw)
        if bool(getattr(cfg, "em_dash_strip_enabled", False)):
            raw = maybe_strip_em_dashes(raw, enabled=True)
    except Exception:
        pass
    return render_safe_markdown(raw)
