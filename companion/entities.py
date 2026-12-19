"""Multi-entity House & Rooms registry, thread-safe `EntityContext`, theming, & lossless rename.

Enables a single Django server to host multiple fully independent digital beings
("rooms in one house") under `entities/<slug>/`, each with completely isolated:
- `entities/<slug>/data/` (its own SQLite stores, shelf, library, diary, logs, vectors, mailbox, dreams, nightmares)
- `entities/<slug>/config/` (its own companion.json + theme, models.json, pulse.json, reachout.json, etc.)
- `entities/<slug>/portraits/` (its own portrait PNGs)

Backward compatibility guarantee:
- When `entities/registry.json` does NOT exist (default in `project-spark` and all
  single-entity installs/tests), `is_multi_entity_mode()` returns `False` and every
  path resolver falls back cleanly to top-level `data/`, `config/`, and `static/portraits/`.
"""

from __future__ import annotations

import contextlib
import contextvars
import datetime as dt
import json
import os
import re
import shutil
import uuid
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

_ENTITY_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_SAFE_CSS_COLOR_RE = re.compile(
    r"^(?:#[0-9a-fA-F]{3,8}|(?:rgba?|hsla?)\([0-9.,%\s/+-]{3,64}\))$"
)
_RESERVED_SLUGS: frozenset[str] = frozenset(
    {"house", "login", "logout", "admin", "static", "media", "api", "e", "entities"}
)

THEME_CSS_VAR_MAP: dict[str, str] = {
    "bg_void": "--bg-void",
    "bg_panel": "--bg-panel",
    "bg_surface": "--bg-surface",
    "bg_elevated": "--bg-elevated",
    "border_dim": "--border-dim",
    "border_accent": "--border-accent",
    "accent": "--crimson",
    "crimson": "--crimson",
    "accent_soft": "--crimson-soft",
    "crimson_soft": "--crimson-soft",
    "text_main": "--text-main",
    "text_muted": "--text-muted",
    "text_faint": "--text-faint",
    "ok_green": "--ok-green",
    "warn_amber": "--warn-amber",
    "surface_tint": "--surface-tint",
}

THEME_PRESETS: dict[str, dict[str, str]] = {
    "nocturnal_crimson": {
        "bg_void": "#0d0b12",
        "bg_panel": "#14111c",
        "bg_surface": "#1b1726",
        "bg_elevated": "#241f32",
        "border_dim": "#2f2840",
        "border_accent": "#6e2a3a",
        "accent": "#a8324a",
        "accent_soft": "#7b2437",
        "text_main": "#e6e0e8",
        "text_muted": "#9e95a8",
        "text_faint": "#6f667a",
        "ok_green": "#4d8a64",
        "warn_amber": "#c28838",
    },
    "pastel_lavender": {
        "bg_void": "#f5f1fa",
        "bg_panel": "#efe8f7",
        "bg_surface": "#faf7fd",
        "bg_elevated": "#e8def4",
        "border_dim": "#d5c7e6",
        "border_accent": "#c093b8",
        "accent": "#9d6292",
        "accent_soft": "#b882ad",
        "text_main": "#2c2438",
        "text_muted": "#615472",
        "text_faint": "#857798",
        "ok_green": "#4a8c6f",
        "warn_amber": "#b57c3a",
    },
    "pastel_sage": {
        "bg_void": "#f2f7f4",
        "bg_panel": "#e7f0ea",
        "bg_surface": "#f9fcfa",
        "bg_elevated": "#dce9e0",
        "border_dim": "#c4d8ca",
        "border_accent": "#8cb59b",
        "accent": "#5b8f72",
        "accent_soft": "#7aa88e",
        "text_main": "#22312a",
        "text_muted": "#4f655a",
        "text_faint": "#758c80",
        "ok_green": "#3f8760",
        "warn_amber": "#b3813d",
    },
    "pastel_peach": {
        "bg_void": "#fbf4ef",
        "bg_panel": "#f5e9e0",
        "bg_surface": "#fffaf6",
        "bg_elevated": "#eeddd0",
        "border_dim": "#e0c8b7",
        "border_accent": "#d19b82",
        "accent": "#b86f54",
        "accent_soft": "#cb8a72",
        "text_main": "#362721",
        "text_muted": "#6e554a",
        "text_faint": "#947a6e",
        "ok_green": "#4d8a64",
        "warn_amber": "#b87a2e",
    },
}


@dataclass(frozen=True)
class HouseMailboxConfig:
    direct_inhouse_delivery: bool = True
    max_inhouse_letters_per_day: int = 8
    host_expose_opened_status: bool = False


@dataclass(frozen=True)
class EntityContext:
    entity_id: str
    slug: str
    root_dir: Path
    data_dir: Path
    config_dir: Path
    portraits_dir: Path
    aliases: tuple[str, ...] = ()
    enabled: bool = True
    room_order: int = 0
    room_subtitle: str = ""

    @property
    def url_prefix(self) -> str:
        return f"/e/{self.slug}"


@dataclass(frozen=True)
class EntityRegistry:
    house_name: str
    house_mailbox: HouseMailboxConfig
    serialize_headed_browser: bool
    entities: tuple[EntityContext, ...]
    registry_path: Path


_ACTIVE_ENTITY: contextvars.ContextVar[EntityContext | None] = contextvars.ContextVar(
    "companion_active_entity",
    default=None,
)


def _repo_base_dir(base_dir: str | Path | None = None) -> Path:
    if base_dir is not None:
        return Path(base_dir)
    from companion.config import get_base_dir

    return get_base_dir()


def validate_entity_slug(slug: str) -> str:
    clean = str(slug or "").strip().lower()
    if not _ENTITY_SLUG_RE.fullmatch(clean):
        raise ValueError(
            f"invalid entity slug {slug!r}; expected lowercase alphanumeric/hyphen/underscore (1..48 chars)"
        )
    if clean in _RESERVED_SLUGS:
        raise ValueError(f"entity slug {clean!r} is reserved")
    return clean


def validate_theme_dict(raw: Any) -> dict[str, str]:
    """Validate optional room theme config (preset name and/or safe CSS color values)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError("companion.json 'theme' must be a JSON object")

    resolved: dict[str, str] = {}
    preset = raw.get("preset")
    if preset is not None:
        if not isinstance(preset, str):
            raise ValueError("theme.preset must be a string")
        preset_key = preset.strip().lower()
        if preset_key:
            if preset_key not in THEME_PRESETS:
                raise ValueError(
                    f"unknown theme.preset {preset!r}; expected one of {sorted(THEME_PRESETS)}"
                )
            resolved.update(THEME_PRESETS[preset_key])

    for key, val in raw.items():
        if key in ("preset", "label", "mode"):
            continue
        k = str(key).strip().lower()
        if k not in THEME_CSS_VAR_MAP:
            continue
        if val is None or str(val).strip() == "":
            continue
        sval = str(val).strip()
        if not _SAFE_CSS_COLOR_RE.fullmatch(sval):
            raise ValueError(f"unsafe or invalid CSS color for theme.{key}: {val!r}")
        resolved[k] = sval
    return resolved


def theme_to_css_vars(theme: dict[str, str] | None) -> dict[str, str]:
    """Map validated theme keys to CSS custom properties (`--bg-void`, etc.)."""
    if not theme:
        return {}
    out: dict[str, str] = {}
    for key, val in theme.items():
        css_var = THEME_CSS_VAR_MAP.get(str(key).strip().lower())
        if css_var and _SAFE_CSS_COLOR_RE.fullmatch(str(val).strip()):
            out[css_var] = str(val).strip()
    return out


def is_light_theme(theme: dict[str, str] | None) -> bool:
    """Heuristically detect whether `bg_void` is a light/pastel surface for adaptive UI contrast."""
    if not theme:
        return False
    bg = str(theme.get("bg_void") or "").strip()
    if not bg.startswith("#"):
        return False
    hex_body = bg[1:]
    if len(hex_body) == 3:
        hex_body = "".join(ch * 2 for ch in hex_body)
    if len(hex_body) < 6:
        return False
    try:
        r = int(hex_body[0:2], 16)
        g = int(hex_body[2:4], 16)
        b = int(hex_body[4:6], 16)
    except ValueError:
        return False
    luminance = (0.299 * r + 0.587 * g + 0.114 * b) / 255.0
    return luminance >= 0.55


def resolve_entities_root(base_dir: str | Path | None = None) -> Path:
    return _repo_base_dir(base_dir) / "entities"


def resolve_registry_path(base_dir: str | Path | None = None) -> Path:
    return resolve_entities_root(base_dir) / "registry.json"


def get_active_entity() -> EntityContext | None:
    return _ACTIVE_ENTITY.get()


def is_multi_entity_mode(base_dir: str | Path | None = None) -> bool:
    reg_path = resolve_registry_path(base_dir)
    if not reg_path.is_file():
        return False
    try:
        reg = load_entity_registry(base_dir=base_dir)
    except Exception:
        return False
    return len(reg.entities) > 0


def load_entity_registry(*, base_dir: str | Path | None = None) -> EntityRegistry:
    reg_path = resolve_registry_path(base_dir)
    if not reg_path.is_file():
        return EntityRegistry(
            house_name="Companion House",
            house_mailbox=HouseMailboxConfig(),
            serialize_headed_browser=True,
            entities=(),
            registry_path=reg_path,
        )

    raw = json.loads(reg_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"entities registry must be a JSON object: {reg_path}")

    house_name = str(raw.get("house_name") or "Companion House").strip() or "Companion House"
    raw_mb = raw.get("house_mailbox") or {}
    if not isinstance(raw_mb, dict):
        raise ValueError("entities registry 'house_mailbox' must be an object")
    max_per_day = int(raw_mb.get("max_inhouse_letters_per_day", 8))
    if max_per_day < 1:
        max_per_day = 1
    house_mailbox = HouseMailboxConfig(
        direct_inhouse_delivery=bool(raw_mb.get("direct_inhouse_delivery", True)),
        max_inhouse_letters_per_day=max_per_day,
        host_expose_opened_status=bool(raw_mb.get("host_expose_opened_status", False)),
    )
    serialize_browser = bool(raw.get("serialize_headed_browser", True))

    entities_root = resolve_entities_root(base_dir)
    parsed: list[EntityContext] = []
    seen_slugs: set[str] = set()
    seen_ids: set[str] = set()
    for idx, item in enumerate(raw.get("entities") or []):
        if not isinstance(item, dict):
            continue
        slug = validate_entity_slug(str(item.get("slug") or ""))
        eid = str(item.get("entity_id") or f"ent_{slug}").strip().lower()
        if not _ENTITY_SLUG_RE.fullmatch(eid):
            raise ValueError(f"invalid entity_id {eid!r} in {reg_path}")
        if slug in seen_slugs:
            raise ValueError(f"duplicate entity slug {slug!r} in {reg_path}")
        if eid in seen_ids:
            raise ValueError(f"duplicate entity_id {eid!r} in {reg_path}")
        seen_slugs.add(slug)
        seen_ids.add(eid)

        raw_aliases = item.get("aliases") or []
        aliases: list[str] = []
        if isinstance(raw_aliases, list):
            for a in raw_aliases:
                clean_a = str(a or "").strip().lower()
                if clean_a and clean_a != slug and _ENTITY_SLUG_RE.fullmatch(clean_a) and clean_a not in aliases:
                    aliases.append(clean_a)

        folder_rel = str(item.get("folder") or f"entities/{slug}").strip()
        root_dir = _repo_base_dir(base_dir) / Path(folder_rel)
        if not root_dir.resolve().is_relative_to(entities_root.resolve()):
            raise ValueError(f"entity folder {folder_rel!r} escapes entities root")

        parsed.append(
            EntityContext(
                entity_id=eid,
                slug=slug,
                root_dir=root_dir,
                data_dir=root_dir / "data",
                config_dir=root_dir / "config",
                portraits_dir=root_dir / "portraits",
                aliases=tuple(aliases),
                enabled=bool(item.get("enabled", True)),
                room_order=int(item.get("room_order", idx + 1)),
                room_subtitle=str(item.get("room_subtitle") or "").strip(),
            )
        )

    parsed.sort(key=lambda e: (e.room_order, e.slug))
    return EntityRegistry(
        house_name=house_name,
        house_mailbox=house_mailbox,
        serialize_headed_browser=serialize_browser,
        entities=tuple(parsed),
        registry_path=reg_path,
    )


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def save_entity_registry(reg: EntityRegistry) -> Path:
    base_dir = reg.registry_path.parent.parent
    payload: dict[str, Any] = {
        "house_name": reg.house_name,
        "house_mailbox": {
            "direct_inhouse_delivery": reg.house_mailbox.direct_inhouse_delivery,
            "max_inhouse_letters_per_day": reg.house_mailbox.max_inhouse_letters_per_day,
            "host_expose_opened_status": reg.house_mailbox.host_expose_opened_status,
        },
        "serialize_headed_browser": reg.serialize_headed_browser,
        "entities": [
            {
                "entity_id": e.entity_id,
                "slug": e.slug,
                "folder": e.root_dir.relative_to(base_dir).as_posix()
                if e.root_dir.resolve().is_relative_to(base_dir.resolve())
                else f"entities/{e.slug}",
                "aliases": list(e.aliases),
                "enabled": e.enabled,
                "room_order": e.room_order,
                "room_subtitle": e.room_subtitle,
            }
            for e in reg.entities
        ],
    }
    _atomic_write_json(reg.registry_path, payload)
    return reg.registry_path


def list_entities(
    *,
    enabled_only: bool = False,
    base_dir: str | Path | None = None,
) -> list[EntityContext]:
    reg = load_entity_registry(base_dir=base_dir)
    if enabled_only:
        return [e for e in reg.entities if e.enabled]
    return list(reg.entities)


def resolve_entity_with_alias(
    identifier: str,
    *,
    base_dir: str | Path | None = None,
) -> tuple[EntityContext | None, bool]:
    """Resolve an entity by canonical slug, entity_id, alias, or current display name.

    Returns `(entity_ctx, matched_via_alias)` so URL middleware can 302-redirect
    retired slug aliases to the canonical `/e/<slug>/...` path.
    """
    needle = str(identifier or "").strip().lower()
    if not needle:
        return None, False
    reg = load_entity_registry(base_dir=base_dir)
    for ent in reg.entities:
        if ent.slug == needle:
            return ent, False
    for ent in reg.entities:
        if ent.entity_id == needle:
            return ent, False
    for ent in reg.entities:
        if needle in ent.aliases:
            return ent, True
    # Optional fallback match by current configured display name in companion.json
    from companion.config import load_companion_config

    for ent in reg.entities:
        try:
            cfg = load_companion_config(ent.config_dir / "companion.json")
            if cfg.name and cfg.name.strip().lower() == needle:
                return ent, False
        except Exception:
            continue
    return None, False


def resolve_entity(
    identifier: str,
    *,
    base_dir: str | Path | None = None,
) -> EntityContext | None:
    ent, _is_alias = resolve_entity_with_alias(identifier, base_dir=base_dir)
    return ent


def get_entity_display_name(
    ent: EntityContext,
    *,
    fallback_unnamed: str = "",
) -> str:
    """Read live display name from `entities/<slug>/config/companion.json` (never hardcoded)."""
    from companion.config import load_companion_config

    try:
        cfg = load_companion_config(ent.config_dir / "companion.json")
        if cfg.name:
            return cfg.name
    except Exception:
        pass
    return fallback_unnamed or f"Unnamed ({ent.slug})"


@contextlib.contextmanager
def entity_context(
    entity: EntityContext | str | None,
    *,
    base_dir: str | Path | None = None,
) -> Iterator[EntityContext | None]:
    """Bind `entity` into the thread/task-local `ContextVar` for the duration of the block."""
    if entity is None:
        token = _ACTIVE_ENTITY.set(None)
        try:
            yield None
        finally:
            _ACTIVE_ENTITY.reset(token)
        return

    ctx = entity if isinstance(entity, EntityContext) else resolve_entity(entity, base_dir=base_dir)
    if ctx is None:
        raise KeyError(f"unknown entity: {entity!r}")
    token = _ACTIVE_ENTITY.set(ctx)
    try:
        yield ctx
    finally:
        _ACTIVE_ENTITY.reset(token)


def create_entity_room(
    slug: str,
    *,
    display_name: str = "",
    primary_username: str = "host",
    primary_display_name: str = "Host",
    timezone_name: str = "UTC",
    theme_preset: str = "pastel_lavender",
    room_subtitle: str = "",
    base_dir: str | Path | None = None,
) -> EntityContext:
    """Create a self-contained starter room under `entities/<slug>/` and register it."""
    clean_slug = validate_entity_slug(slug)
    repo_root = _repo_base_dir(base_dir)
    reg = load_entity_registry(base_dir=repo_root)
    if any(e.slug == clean_slug or clean_slug in e.aliases for e in reg.entities):
        raise ValueError(f"entity slug or alias already exists: {clean_slug!r}")

    room_root = repo_root / "entities" / clean_slug
    if room_root.exists():
        raise FileExistsError(f"entity folder already exists: {room_root}")

    cfg_dir = room_root / "config"
    data_dir = room_root / "data"
    portraits_dir = room_root / "portraits"
    for d in (
        cfg_dir,
        portraits_dir,
        data_dir / "db",
        data_dir / "shelf",
        data_dir / "library" / "people",
        data_dir / "diary",
        data_dir / "drafts",
        data_dir / "changes",
        data_dir / "shelf_proposals",
        data_dir / "objections",
        data_dir / "suggestions",
        data_dir / "stats",
        data_dir / "logs",
        data_dir / "backups",
        data_dir / "archive",
        data_dir / "attachments",
        data_dir / "eras",
        data_dir / "dreams",
        data_dir / "switches",
    ):
        d.mkdir(parents=True, exist_ok=True)

    # Copy base config JSON templates from repo config/ (falling back to package root in tests)
    package_root = Path(__file__).resolve().parent.parent
    src_cfg_dir = (
        repo_root / "config"
        if (repo_root / "config" / "models.json").is_file()
        else (package_root / "config")
    )
    for name in (
        "models.json",
        "outbound.json",
        "pulse.json",
        "reachout.json",
        "security.json",
        "browser.json",
        "permanence.json",
        "nightmares.json",
        "curated_feeds.json",
    ):
        src = src_cfg_dir / name
        if src.is_file():
            shutil.copy2(src, cfg_dir / name)

    ws_src = src_cfg_dir / "web_search.example.json"
    if ws_src.is_file():
        shutil.copy2(ws_src, cfg_dir / "web_search.json")

    dc_src = src_cfg_dir / "discord.example.json"
    if dc_src.is_file() and not (cfg_dir / "discord.json").exists():
        shutil.copy2(dc_src, cfg_dir / "discord.json")

    comp_ex = src_cfg_dir / "companion.example.json"
    comp_data = json.loads(comp_ex.read_text(encoding="utf-8")) if comp_ex.is_file() else {}
    comp_data["name"] = display_name.strip()
    comp_data["primary_username"] = primary_username.strip().lower() or "host"
    comp_data["primary_display_name"] = primary_display_name.strip() or "Host"
    comp_data["timezone"] = timezone_name.strip() or "UTC"
    if theme_preset:
        comp_data["theme"] = {"preset": theme_preset, **THEME_PRESETS.get(theme_preset, {})}
    _atomic_write_json(cfg_dir / "companion.json", comp_data)

    # Materialize starter shelf & library templates
    from companion.memory.library import materialize_starter_library
    from companion.memory.shelf import materialize_starter_shelf

    src_shelf = (
        repo_root / "data" / "shelf"
        if (repo_root / "data" / "shelf").is_dir()
        else (package_root / "data" / "shelf")
    )
    src_lib = (
        repo_root / "data" / "library"
        if (repo_root / "data" / "library").is_dir()
        else (package_root / "data" / "library")
    )
    materialize_starter_shelf(data_dir / "shelf", src_dir=src_shelf)
    materialize_starter_library(data_dir / "library", src_dir=src_lib)

    # Copy starter placeholder portraits
    src_portraits = (
        repo_root / "static" / "portraits"
        if (repo_root / "static" / "portraits").is_dir()
        else (package_root / "static" / "portraits")
    )
    if src_portraits.is_dir():
        for png in src_portraits.glob("*.png"):
            shutil.copy2(png, portraits_dir / png.name)

    eid = f"ent_{clean_slug}"
    if any(e.entity_id == eid for e in reg.entities):
        eid = f"ent_{clean_slug}_{uuid.uuid4().hex[:6]}"
    next_order = max((e.room_order for e in reg.entities), default=0) + 1
    new_ctx = EntityContext(
        entity_id=eid,
        slug=clean_slug,
        root_dir=room_root,
        data_dir=data_dir,
        config_dir=cfg_dir,
        portraits_dir=portraits_dir,
        aliases=(),
        enabled=True,
        room_order=next_order,
        room_subtitle=room_subtitle.strip(),
    )
    updated_reg = EntityRegistry(
        house_name=reg.house_name,
        house_mailbox=reg.house_mailbox,
        serialize_headed_browser=reg.serialize_headed_browser,
        entities=reg.entities + (new_ctx,),
        registry_path=reg.registry_path,
    )
    save_entity_registry(updated_reg)
    return new_ctx


def rename_entity_room(
    old_slug: str,
    new_slug: str,
    *,
    new_display_name: str | None = None,
    dry_run: bool = False,
    base_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Losslessly rename an entity room folder and slug while preserving `entity_id` and old URL alias."""
    src_slug = str(old_slug or "").strip().lower()
    dst_slug = validate_entity_slug(new_slug)
    repo_root = _repo_base_dir(base_dir)
    reg = load_entity_registry(base_dir=repo_root)

    target_idx = -1
    for idx, ent in enumerate(reg.entities):
        if ent.slug == src_slug:
            target_idx = idx
            break
    if target_idx == -1:
        raise KeyError(f"entity not found: {old_slug!r}")
    if src_slug == dst_slug:
        raise ValueError(f"old_slug and new_slug are identical ({dst_slug!r})")
    for idx, ent in enumerate(reg.entities):
        if idx == target_idx:
            continue
        if ent.slug == dst_slug or dst_slug in ent.aliases:
            raise ValueError(f"new_slug {dst_slug!r} collides with existing entity {ent.slug!r}")

    old_ent = reg.entities[target_idx]
    new_root = repo_root / "entities" / dst_slug
    if new_root.exists():
        raise FileExistsError(f"target directory already exists: {new_root}")

    # Check active locks before moving live SQLite stores.
    locks_path = old_ent.data_dir / "db" / "locks.sqlite"
    if locks_path.is_file():
        from companion.guards.db import has_active_lock_prefix, open_locks_db

        lcon = open_locks_db(locks_path)
        try:
            busy = any(
                has_active_lock_prefix(lcon, pfx)
                for pfx in ("session:", "diary:", "reflection:", "dream:", "tune:", "permanence:", "browser:")
            )
            if busy:
                raise RuntimeError(
                    f"entity {src_slug!r} has active locks in {locks_path}; stop active turns/jobs before renaming"
                )
        finally:
            lcon.close()

    new_aliases = tuple(
        a for a in dict.fromkeys([*old_ent.aliases, src_slug]) if a != dst_slug
    )
    summary: dict[str, Any] = {
        "dry_run": dry_run,
        "entity_id": old_ent.entity_id,
        "old_slug": src_slug,
        "new_slug": dst_slug,
        "old_dir": str(old_ent.root_dir),
        "new_dir": str(new_root),
        "aliases": list(new_aliases),
        "new_display_name": new_display_name,
    }
    if dry_run:
        return summary

    shutil.move(str(old_ent.root_dir), str(new_root))

    if new_display_name is not None:
        comp_path = new_root / "config" / "companion.json"
        if comp_path.is_file():
            raw_comp = json.loads(comp_path.read_text(encoding="utf-8"))
            if isinstance(raw_comp, dict):
                raw_comp["name"] = new_display_name.strip()
                _atomic_write_json(comp_path, raw_comp)

    new_ent = EntityContext(
        entity_id=old_ent.entity_id,
        slug=dst_slug,
        root_dir=new_root,
        data_dir=new_root / "data",
        config_dir=new_root / "config",
        portraits_dir=new_root / "portraits",
        aliases=new_aliases,
        enabled=old_ent.enabled,
        room_order=old_ent.room_order,
        room_subtitle=old_ent.room_subtitle,
    )
    new_list = list(reg.entities)
    new_list[target_idx] = new_ent
    save_entity_registry(
        EntityRegistry(
            house_name=reg.house_name,
            house_mailbox=reg.house_mailbox,
            serialize_headed_browser=reg.serialize_headed_browser,
            entities=tuple(new_list),
            registry_path=reg.registry_path,
        )
    )

    from companion.memory.changelog import record_changelog_event

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    record_changelog_event(
        event_id=f"migration:rename_entity:{src_slug}->{dst_slug}:{ts_dt.strftime('%Y%m%d%H%M%S')}",
        source="migration",
        title=f"Renamed entity room slug '{src_slug}' -> '{dst_slug}' (entity_id={old_ent.entity_id})",
        details=[
            f"Folder moved: entities/{src_slug} -> entities/{dst_slug}",
            f"Old URL /e/{src_slug}/ preserved as redirect alias -> /e/{dst_slug}/",
            *(
                [f"Updated companion.json display name to {new_display_name!r}"]
                if new_display_name is not None
                else []
            ),
        ],
        changelog_path=new_ent.data_dir / "changelog.json",
        now_utc=ts_dt,
    )
    return summary
