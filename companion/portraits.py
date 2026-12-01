"""Portrait state registry and safe fallback resolver for static/portraits/."""

from __future__ import annotations

import re
from pathlib import Path

from companion.config import get_static_dir

_VALID_STATE_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
NO_PORTRAIT_FILENAME = "no_portrait.png"

PORTRAIT_STATES: tuple[str, ...] = (
    "neutral",
    "thinking",
    "talking_1",
    "talking_2",
    "smug",
    "displeased",
    "intrigued",
    "guarded",
    "flustered",
    "flustered_happy",
    "happy",
)

VALID_PORTRAIT_FILES: frozenset[str] = frozenset(PORTRAIT_STATES)

PORTRAIT_LABELS: dict[str, str] = {
    "neutral": "neutral",
    "thinking": "thinking...",
    "talking": "speaking",
    "talking_1": "speaking",
    "talking_2": "speaking",
    "smug": "smug",
    "displeased": "displeased",
    "intrigued": "intrigued",
    "guarded": "guarded",
    "flustered": "flustered",
    "flustered_happy": "flustered (pleased)",
    "happy": "happy",
}


def resolve_portraits_dir(portraits_dir: str | Path | None = None) -> Path:
    if portraits_dir is not None:
        return Path(portraits_dir)
    from companion.entities import get_active_entity

    ent = get_active_entity()
    if ent is not None:
        return ent.portraits_dir
    return get_static_dir() / "portraits"


def resolve_portrait_filename(
    state: str,
    *,
    portraits_dir: str | Path | None = None,
) -> str:
    """Resolve `<state>.png` inside the active portraits directory.

    - Invalid/traversal state strings fall back to `neutral.png`.
    - Core states missing their PNG fall back to `neutral.png`.
    - Newly added custom emotion slugs fall back to `no_portrait.png` if present,
      else `neutral.png`.
    """
    cleaned = (state or "").strip().lower()
    if not cleaned or not _VALID_STATE_SLUG_RE.fullmatch(cleaned):
        return "neutral.png"

    base_dir = resolve_portraits_dir(portraits_dir)
    candidate = base_dir / f"{cleaned}.png"
    if candidate.is_file():
        return f"{cleaned}.png"
    if cleaned not in VALID_PORTRAIT_FILES and (base_dir / NO_PORTRAIT_FILENAME).is_file():
        return NO_PORTRAIT_FILENAME
    return "neutral.png"


def _effective_portrait_url_prefix(
    *,
    portraits_dir: str | Path | None = None,
    static_url: str = "/static/",
    entity_slug: str | None = None,
) -> str:
    if entity_slug:
        return f"/e/{entity_slug}/portraits/"
    if portraits_dir is None:
        from companion.entities import get_active_entity

        ent = get_active_entity()
        if ent is not None:
            return f"/e/{ent.slug}/portraits/"
    prefix = static_url if static_url.endswith("/") else f"{static_url}/"
    return f"{prefix}portraits/"


def resolve_portrait_url(
    state: str,
    *,
    portraits_dir: str | Path | None = None,
    static_url: str = "/static/",
    entity_slug: str | None = None,
) -> str:
    url_prefix = _effective_portrait_url_prefix(
        portraits_dir=portraits_dir,
        static_url=static_url,
        entity_slug=entity_slug,
    )
    filename = resolve_portrait_filename(state, portraits_dir=portraits_dir)
    return f"{url_prefix}{filename}"


def all_portrait_preload_urls(
    *,
    portraits_dir: str | Path | None = None,
    static_url: str = "/static/",
    entity_slug: str | None = None,
) -> list[str]:
    """Return deduplicated URLs for preloading core and dynamically discovered portrait PNGs."""
    url_prefix = _effective_portrait_url_prefix(
        portraits_dir=portraits_dir,
        static_url=static_url,
        entity_slug=entity_slug,
    )
    base_dir = resolve_portraits_dir(portraits_dir)
    urls: list[str] = []
    seen: set[str] = set()
    for state in PORTRAIT_STATES:
        url = resolve_portrait_url(
            state,
            portraits_dir=base_dir,
            static_url=static_url,
            entity_slug=entity_slug,
        )
        if url not in seen:
            seen.add(url)
            urls.append(url)
    if base_dir.is_dir():
        for entry in sorted(base_dir.iterdir(), key=lambda p: p.name):
            if not entry.is_file() or entry.suffix != ".png":
                continue
            if not _VALID_STATE_SLUG_RE.fullmatch(entry.stem):
                continue
            url = f"{url_prefix}{entry.name}"
            if url not in seen:
                seen.add(url)
                urls.append(url)
    return urls


def portrait_label(state: str) -> str:
    cleaned = (state or "").strip().lower()
    if cleaned in PORTRAIT_LABELS:
        return PORTRAIT_LABELS[cleaned]
    if cleaned and _VALID_STATE_SLUG_RE.fullmatch(cleaned):
        return cleaned.replace("_", " ")
    return "neutral"
