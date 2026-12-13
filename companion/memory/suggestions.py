"""Durable constructive suggestions store (`data/suggestions/<suggestion_id>.json`).

Keeps constructive ideas separate from urgent/load-bearing `data/objections/`
so the primary host has an easy place to browse and respond to suggestions without
diluting architectural objections. Suggestions require a written response to
mark `acknowledged`, `implemented`, or `declined`—never silently discarded—and
residents can read responses back via `read_suggestions`.

Cross-entity sharing & review workflow:
- Each suggestion lives canonically in its author entity's `data/suggestions/`
  (zero duplicate copies to drift).
- Authors can set `shared_visibility=True` so every resident in the house can see
  the suggestion, OR leave it private (`False`) while still allowing targeted
  review requests.
- Both residents and the primary host can request a review (`request_review_from`)
  on an open suggestion:
  - Residents cannot target themselves; they may target another house resident
    (up to `MAX_SUGGESTION_REVIEW_ROUNDS = 5` back-and-forths per suggestion) or
    `'primary_host'`.
  - When a resident requests review from `'primary_host'`, the suggestion enters
    `review_paused_for_host=True` and resident review actions pause until the host
    accepts the pause, sends a new review request to a resident, or resolves the
    suggestion.
  - The primary host can request review from any entity (including the author of a
    non-shared suggestion) with an optional note.
  - Reviewers NEVER mutate the original `title`, `suggestion`, or `rationale`; they
    only append entries to `review_notes`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import threading
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from companion.config import get_data_dir
from companion.logging_store import log_companion_event

_SUGGESTION_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_SUGGESTION_IO_LOCK = threading.Lock()

VALID_SUGGESTION_STATUSES: frozenset[str] = frozenset(
    {"open", "acknowledged", "implemented", "declined"}
)
VALID_SUGGESTION_CLASSES: frozenset[str] = frozenset(
    {"defect", "improvement", "unsure"}
)
VALID_PARTICIPATION_PREFS: frozenset[str] = frozenset(
    {"wants_review", "trusts_judgment"}
)
MAX_TRIAGE_REASON_CHARS: int = 240
MAX_OUTCOME_NOTE_CHARS: int = 400
MAX_REVIEW_NOTE_CHARS: int = 4000
MAX_REQUEST_NOTE_CHARS: int = 1000
MAX_SUGGESTION_REVIEW_ROUNDS: int = 5

_HOST_TARGET_ALIASES: frozenset[str] = frozenset(
    {"host", "primary_host", "primary", "primary_user", "user"}
)


def resolve_suggestions_dir(suggestions_dir: str | Path | None = None) -> Path:
    if suggestions_dir is not None:
        return Path(suggestions_dir)
    return get_data_dir() / "suggestions"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _now_utc_dt(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def _clean_single_line(text: str, *, max_chars: int, field_name: str) -> str:
    collapsed = " ".join((text or "").split()).strip()
    if len(collapsed) > max_chars:
        raise ValueError(
            f"suggestion '{field_name}' must be a concise single line <= {max_chars} characters"
        )
    return collapsed


def _clean_multiline(text: str, *, max_chars: int, field_name: str) -> str:
    cleaned = (text or "").strip()
    if len(cleaned) > max_chars:
        raise ValueError(
            f"suggestion '{field_name}' must be <= {max_chars} characters"
        )
    return cleaned


def _resolve_primary_host_info(companion_cfg: Any = None) -> tuple[str, str]:
    """Return `(primary_username, primary_display_name)` without failing in minimal test envs."""
    if companion_cfg is not None:
        uname = str(getattr(companion_cfg, "primary_username", "") or "").strip()
        dname = str(getattr(companion_cfg, "primary_display_name", "") or "").strip()
        if uname or dname:
            return uname or "host", dname or uname or "Host"
    try:
        from companion.config import load_companion_config

        cfg = load_companion_config()
        return (
            str(cfg.primary_username or "host").strip(),
            str(cfg.primary_display_name or "Host").strip(),
        )
    except Exception:
        return "host", "Host"


def _resolve_active_resident_meta(
    *,
    entity: Any = None,
    companion_cfg: Any = None,
    suggestions_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Return normalized identity metadata for the active resident (`entity_id`, `slug`, `display_name`, `aliases`)."""
    from companion.entities import get_active_entity, get_entity_display_name

    ent = entity if entity is not None else get_active_entity()
    # If caller passed an isolated custom `suggestions_dir` that doesn't belong to `ent`,
    # treat as single-entity test scope unless `entity` was explicitly passed.
    if (
        entity is None
        and ent is not None
        and suggestions_dir is not None
        and Path(suggestions_dir).resolve() != (ent.data_dir / "suggestions").resolve()
    ):
        ent = None

    if ent is not None:
        return {
            "entity_id": str(ent.entity_id),
            "slug": str(ent.slug),
            "display_name": get_entity_display_name(ent),
            "aliases": tuple(str(a).lower() for a in getattr(ent, "aliases", ()) if a),
            "suggestions_dir": ent.data_dir / "suggestions",
            "is_multi_entity": True,
        }

    name = "Companion"
    slug = "companion"
    if companion_cfg is not None:
        raw_n = str(getattr(companion_cfg, "name", "") or "").strip()
        if raw_n and raw_n != "UNSET":
            name = raw_n
            slug = re.sub(r"[^a-z0-9_-]+", "-", raw_n.lower()).strip("-") or "companion"
    else:
        try:
            from companion.config import load_companion_config

            cfg = load_companion_config()
            if cfg.has_chosen_name and cfg.name:
                name = cfg.name
                slug = re.sub(r"[^a-z0-9_-]+", "-", cfg.name.lower()).strip("-") or "companion"
        except Exception:
            pass
    return {
        "entity_id": "default",
        "slug": slug,
        "display_name": name,
        "aliases": ("default", "companion"),
        "suggestions_dir": resolve_suggestions_dir(suggestions_dir),
        "is_multi_entity": False,
    }


def list_house_review_entities(
    *,
    base_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    companion_cfg: Any = None,
) -> list[dict[str, str]]:
    """Return all enabled residents available as review targets (`entity_id`, `slug`, `display_name`)."""
    from companion.entities import (
        get_active_entity,
        get_entity_display_name,
        is_multi_entity_mode,
        load_entity_registry,
    )

    use_registry = False
    if base_dir is not None:
        use_registry = is_multi_entity_mode(base_dir=base_dir)
    elif suggestions_dir is None:
        use_registry = is_multi_entity_mode()
    else:
        active = get_active_entity()
        if (
            active is not None
            and Path(suggestions_dir).resolve() == (active.data_dir / "suggestions").resolve()
            and is_multi_entity_mode()
        ):
            use_registry = True

    if use_registry:
        reg = load_entity_registry(base_dir=base_dir)
        return [
            {
                "entity_id": ent.entity_id,
                "slug": ent.slug,
                "display_name": get_entity_display_name(ent),
            }
            for ent in reg.entities
            if ent.enabled
        ]

    meta = _resolve_active_resident_meta(
        companion_cfg=companion_cfg,
        suggestions_dir=suggestions_dir,
    )
    return [
        {
            "entity_id": str(meta["entity_id"]),
            "slug": str(meta["slug"]),
            "display_name": str(meta["display_name"]),
        }
    ]


def _should_scan_house_registry(
    *,
    suggestions_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> bool:
    from companion.entities import get_active_entity, is_multi_entity_mode

    if base_dir is not None:
        return is_multi_entity_mode(base_dir=base_dir)
    if suggestions_dir is None:
        return is_multi_entity_mode()
    active = get_active_entity()
    if (
        active is not None
        and Path(suggestions_dir).resolve() == (active.data_dir / "suggestions").resolve()
    ):
        return is_multi_entity_mode()
    return False


def _iter_house_suggestion_dirs(
    *,
    suggestions_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
    include_house: bool = True,
) -> list[tuple[dict[str, str], Path]]:
    """Return `(owner_meta, suggestions_dir_path)` pairs to scan without leaking into live dirs in tests."""
    from companion.entities import get_entity_display_name, load_entity_registry

    if include_house and _should_scan_house_registry(
        suggestions_dir=suggestions_dir,
        base_dir=base_dir,
    ):
        reg = load_entity_registry(base_dir=base_dir)
        out: list[tuple[dict[str, str], Path]] = []
        seen_paths: set[Path] = set()
        for ent in reg.entities:
            sdir = ent.data_dir / "suggestions"
            resolved = sdir.resolve()
            if resolved in seen_paths:
                continue
            seen_paths.add(resolved)
            out.append(
                (
                    {
                        "entity_id": ent.entity_id,
                        "slug": ent.slug,
                        "display_name": get_entity_display_name(ent),
                    },
                    sdir,
                )
            )
        return out

    sdir = resolve_suggestions_dir(suggestions_dir)
    meta = _resolve_active_resident_meta(suggestions_dir=sdir)
    return [
        (
            {
                "entity_id": str(meta["entity_id"]),
                "slug": str(meta["slug"]),
                "display_name": str(meta["display_name"]),
            },
            sdir,
        )
    ]


def _entity_identity_matches(
    *,
    viewer_meta: dict[str, Any],
    entity_id: str = "",
    slug: str = "",
) -> bool:
    v_eid = str(viewer_meta.get("entity_id") or "").strip().lower()
    v_slug = str(viewer_meta.get("slug") or "").strip().lower()
    v_aliases = {str(a).strip().lower() for a in viewer_meta.get("aliases") or () if a}
    cand_eid = str(entity_id or "").strip().lower()
    cand_slug = str(slug or "").strip().lower()
    if v_eid and cand_eid and v_eid == cand_eid:
        return True
    if cand_slug and (cand_slug == v_slug or cand_slug in v_aliases):
        return True
    if not viewer_meta.get("is_multi_entity") and cand_eid == "default":
        return True
    return False


def _resolve_review_target(
    raw_target: str,
    *,
    allow_host: bool = True,
    base_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    companion_cfg: Any = None,
) -> dict[str, str]:
    """Resolve `raw_target` to either the primary host or an enabled house entity."""
    token = str(raw_target or "").strip()
    if not token:
        raise ValueError("review target must be a non-empty resident slug/name or 'primary_host'")
    token_low = token.lower()

    primary_uname, primary_dname = _resolve_primary_host_info(companion_cfg=companion_cfg)
    host_tokens = set(_HOST_TARGET_ALIASES)
    if primary_uname:
        host_tokens.add(primary_uname.lower())
    if primary_dname:
        host_tokens.add(primary_dname.lower())

    if token_low in host_tokens:
        if not allow_host:
            raise ValueError("choose a resident entity from the dropdown to request review")
        return {
            "target_kind": "host",
            "target_entity_id": "",
            "target_slug": "primary_host",
            "target_display_name": primary_dname,
        }

    from companion.entities import (
        get_entity_display_name,
        load_entity_registry,
        resolve_entity_with_alias,
    )

    if _should_scan_house_registry(suggestions_dir=suggestions_dir, base_dir=base_dir):
        ent, _ = resolve_entity_with_alias(token, base_dir=base_dir)
        if ent is not None and ent.enabled:
            return {
                "target_kind": "entity",
                "target_entity_id": ent.entity_id,
                "target_slug": ent.slug,
                "target_display_name": get_entity_display_name(ent),
            }
        reg = load_entity_registry(base_dir=base_dir)
        for cand in reg.entities:
            if not cand.enabled:
                continue
            if cand.entity_id.lower() == token_low or cand.slug.lower() == token_low:
                return {
                    "target_kind": "entity",
                    "target_entity_id": cand.entity_id,
                    "target_slug": cand.slug,
                    "target_display_name": get_entity_display_name(cand),
                }
        available = ", ".join(e.slug for e in reg.entities if e.enabled)
        extra = " or 'primary_host'" if allow_host else ""
        raise ValueError(
            f"unknown review target {raw_target!r}; available resident(s): {available or '(none)'}{extra}"
        )

    # Single-entity mode: match active companion by slug, display name, or 'default'/'companion'
    meta = _resolve_active_resident_meta(
        companion_cfg=companion_cfg,
        suggestions_dir=suggestions_dir,
    )
    single_tokens = {
        str(meta["entity_id"]).lower(),
        str(meta["slug"]).lower(),
        str(meta["display_name"]).lower(),
        "default",
        "companion",
    }
    if token_low in single_tokens:
        return {
            "target_kind": "entity",
            "target_entity_id": str(meta["entity_id"]),
            "target_slug": str(meta["slug"]),
            "target_display_name": str(meta["display_name"]),
        }
    extra = " or 'primary_host'" if allow_host else ""
    raise ValueError(
        f"unknown review target {raw_target!r}; available resident: {meta['slug']}{extra}"
    )


def _normalize_review_note(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    note_text = str(raw.get("note") or "").strip()
    if not note_text:
        return None
    out: dict[str, Any] = {
        "note_id": str(raw.get("note_id") or f"rev_{uuid.uuid4().hex[:8]}"),
        "kind": str(raw.get("kind") or "review_note").strip(),
        "author_kind": str(raw.get("author_kind") or "entity").strip().lower(),
        "author_slug": str(raw.get("author_slug") or "").strip(),
        "author_entity_id": str(raw.get("author_entity_id") or "").strip(),
        "author_display_name": str(raw.get("author_display_name") or raw.get("author_slug") or "").strip(),
        "note": note_text,
        "created_at_utc": str(raw.get("created_at_utc") or "").strip(),
        "round_number": max(0, int(raw.get("round_number") or 0)),
        "next_review_target": str(raw.get("next_review_target") or "").strip(),
        "next_review_target_display": str(raw.get("next_review_target_display") or "").strip(),
    }
    if raw.get("web_tainted") is True:
        out["web_tainted"] = True
        raw_ts = raw.get("taint_sources")
        out["taint_sources"] = (
            [str(s).strip() for s in raw_ts if str(s).strip()]
            if isinstance(raw_ts, list)
            else []
        )
    return out


def _normalize_review_request(raw: Any) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    tkind = str(raw.get("target_kind") or "").strip().lower()
    if tkind not in ("entity", "host"):
        return None
    return {
        "target_kind": tkind,
        "target_entity_id": str(raw.get("target_entity_id") or "").strip(),
        "target_slug": str(raw.get("target_slug") or "").strip(),
        "target_display_name": str(raw.get("target_display_name") or raw.get("target_slug") or "").strip(),
        "requested_by_kind": str(raw.get("requested_by_kind") or "entity").strip().lower(),
        "requested_by_entity_id": str(raw.get("requested_by_entity_id") or "").strip(),
        "requested_by_slug": str(raw.get("requested_by_slug") or "").strip(),
        "requested_by_display_name": str(raw.get("requested_by_display_name") or raw.get("requested_by_slug") or "").strip(),
        "request_note": str(raw.get("request_note") or "").strip(),
        "requested_at_utc": str(raw.get("requested_at_utc") or "").strip(),
        "round_number": max(0, int(raw.get("round_number") or 0)),
    }


def normalize_suggestion_record(
    raw: dict[str, Any],
    *,
    owner_meta: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Return a backward-compatible copy of a suggestion record without fabricating legacy labels."""
    data = dict(raw)
    raw_cls = str(data.get("class") or "").strip().lower()
    raw_pref = str(data.get("participation_preference") or "").strip().lower()
    data["class"] = raw_cls if raw_cls in VALID_SUGGESTION_CLASSES else ""
    data["participation_preference"] = (
        raw_pref if raw_pref in VALID_PARTICIPATION_PREFS else ""
    )
    data["triage_reason"] = " ".join(str(data.get("triage_reason") or "").split()).strip()
    raw_held = data.get("preference_held")
    data["preference_held"] = raw_held if isinstance(raw_held, bool) else None
    data["outcome_note"] = str(data.get("outcome_note") or "").strip()
    raw_tainted = data.get("web_tainted")
    data["web_tainted"] = raw_tainted if isinstance(raw_tainted, bool) else None
    raw_sources = data.get("taint_sources")
    data["taint_sources"] = (
        [str(s).strip() for s in raw_sources if str(s).strip()]
        if isinstance(raw_sources, list)
        else []
    )

    # Cross-entity visibility & review metadata (safe defaults for legacy records)
    data["shared_visibility"] = bool(data.get("shared_visibility", False))
    raw_author_kind = str(data.get("author_kind") or "entity").strip().lower()
    author_kind = "host" if raw_author_kind == "host" else "entity"
    data["author_kind"] = author_kind
    if author_kind == "host":
        data["author_entity_id"] = ""
        data["author_slug"] = str(data.get("author_slug") or "primary_host").strip()
        data["author_display_name"] = str(
            data.get("author_display_name") or "Host"
        ).strip()
    else:
        fallback_eid = str((owner_meta or {}).get("entity_id") or "").strip()
        fallback_slug = str((owner_meta or {}).get("slug") or "").strip()
        fallback_disp = str((owner_meta or {}).get("display_name") or fallback_slug).strip()
        data["author_entity_id"] = str(data.get("author_entity_id") or fallback_eid).strip()
        data["author_slug"] = str(data.get("author_slug") or fallback_slug).strip()
        data["author_display_name"] = str(
            data.get("author_display_name") or fallback_disp or data["author_slug"]
        ).strip()

    raw_notes = data.get("review_notes")
    norm_notes: list[dict[str, Any]] = []
    if isinstance(raw_notes, list):
        for item in raw_notes:
            n = _normalize_review_note(item)
            if n is not None:
                norm_notes.append(n)
    data["review_notes"] = norm_notes

    req = _normalize_review_request(data.get("review_request"))
    data["review_request"] = req
    try:
        rounds_used = max(0, int(data.get("review_rounds_used") or 0))
    except (TypeError, ValueError):
        rounds_used = 0
    data["review_rounds_used"] = rounds_used
    data["max_review_rounds"] = MAX_SUGGESTION_REVIEW_ROUNDS
    paused = bool(data.get("review_paused_for_host", False))
    if req is not None and req.get("target_kind") == "host" and data.get("status") == "open":
        paused = True
    data["review_paused_for_host"] = paused
    return data


def _is_suggestion_visible_to_viewer(
    rec: dict[str, Any],
    *,
    viewer_meta: dict[str, Any],
    record_owner_path: Path | None = None,
) -> bool:
    """Return True if `viewer_meta` may view `rec` (own, shared_visibility, or invited reviewer)."""
    if record_owner_path is not None:
        v_dir = viewer_meta.get("suggestions_dir")
        if v_dir is not None and record_owner_path.parent.resolve() == Path(v_dir).resolve():
            return True
    if _entity_identity_matches(
        viewer_meta=viewer_meta,
        entity_id=str(rec.get("author_entity_id") or ""),
        slug=str(rec.get("author_slug") or ""),
    ):
        return True
    if rec.get("shared_visibility") is True:
        return True
    req = rec.get("review_request")
    if isinstance(req, dict) and req.get("target_kind") == "entity":
        if _entity_identity_matches(
            viewer_meta=viewer_meta,
            entity_id=str(req.get("target_entity_id") or ""),
            slug=str(req.get("target_slug") or ""),
        ):
            return True
    for note in rec.get("review_notes") or []:
        if isinstance(note, dict) and note.get("author_kind") == "entity":
            if _entity_identity_matches(
                viewer_meta=viewer_meta,
                entity_id=str(note.get("author_entity_id") or ""),
                slug=str(note.get("author_slug") or ""),
            ):
                return True
        if isinstance(note, dict) and note.get("next_review_target"):
            if _entity_identity_matches(
                viewer_meta=viewer_meta,
                slug=str(note.get("next_review_target") or ""),
            ):
                return True
    return False


def _is_awaiting_review_by_viewer(
    rec: dict[str, Any],
    *,
    viewer_meta: dict[str, Any],
) -> bool:
    if rec.get("status") != "open":
        return False
    if rec.get("review_paused_for_host"):
        return False
    req = rec.get("review_request")
    if not isinstance(req, dict) or req.get("target_kind") != "entity":
        return False
    return _entity_identity_matches(
        viewer_meta=viewer_meta,
        entity_id=str(req.get("target_entity_id") or ""),
        slug=str(req.get("target_slug") or ""),
    )


def _locate_suggestion_file(
    suggestion_id: str,
    *,
    suggestions_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
    include_house: bool = True,
) -> tuple[Path, dict[str, Any], dict[str, str]]:
    """Find the canonical JSON file for `suggestion_id` across the entity (and house if enabled)."""
    sid = str(suggestion_id or "").strip()
    if not _SUGGESTION_ID_RE.fullmatch(sid):
        raise ValueError(f"invalid suggestion_id: {suggestion_id!r}")

    # Check primary dir first, then house dirs
    search_dirs: list[tuple[dict[str, str], Path]] = []
    seen: set[Path] = set()
    if suggestions_dir is not None:
        p0 = Path(suggestions_dir)
        meta0 = _resolve_active_resident_meta(suggestions_dir=p0)
        search_dirs.append(
            (
                {
                    "entity_id": str(meta0["entity_id"]),
                    "slug": str(meta0["slug"]),
                    "display_name": str(meta0["display_name"]),
                },
                p0,
            )
        )
        seen.add(p0.resolve())

    for owner_meta, sdir in _iter_house_suggestion_dirs(
        suggestions_dir=suggestions_dir,
        base_dir=base_dir,
        include_house=include_house,
    ):
        r = sdir.resolve()
        if r not in seen:
            seen.add(r)
            search_dirs.append((owner_meta, sdir))

    for owner_meta, sdir in search_dirs:
        base = sdir.resolve()
        path = (base / f"{sid}.json").resolve()
        if path.parent != base or not path.is_file():
            continue
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            continue
        return path, normalize_suggestion_record(raw, owner_meta=owner_meta), owner_meta

    raise FileNotFoundError(f"suggestion not found: {suggestion_id!r}")


def file_suggestion(
    *,
    title: str,
    suggestion: str,
    rationale: str = "",
    suggestion_class: str = "improvement",
    participation_preference: str = "wants_review",
    triage_reason: str = "",
    shared_visibility: bool = False,
    request_review_from: str = "",
    request_note: str = "",
    web_tainted: bool | None = None,
    taint_sources: Sequence[str] = (),
    author_entity: Any = None,
    companion_cfg: Any = None,
    suggestions_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
    suggestion_id: str | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Create a durable `open` suggestion record on disk with triage, sharing, and optional initial review request."""
    clean_title = (title or "").strip()
    clean_suggestion = (suggestion or "").strip()
    clean_rationale = (rationale or "").strip()
    if not clean_title:
        raise ValueError("suggestion 'title' must be a non-empty string")
    if not clean_suggestion:
        raise ValueError("suggestion text must be a non-empty string")

    clean_class = str(suggestion_class or "").strip().lower()
    if clean_class not in VALID_SUGGESTION_CLASSES:
        raise ValueError(
            f"invalid suggestion class {clean_class!r}; expected one of "
            f"{sorted(VALID_SUGGESTION_CLASSES)}"
        )

    clean_pref = str(participation_preference or "").strip().lower()
    if clean_pref not in VALID_PARTICIPATION_PREFS:
        raise ValueError(
            f"invalid participation_preference {clean_pref!r}; expected one of "
            f"{sorted(VALID_PARTICIPATION_PREFS)}"
        )

    clean_triage_reason = _clean_single_line(
        triage_reason,
        max_chars=MAX_TRIAGE_REASON_CHARS,
        field_name="triage_reason",
    )
    clean_req_note = _clean_multiline(
        request_note,
        max_chars=MAX_REQUEST_NOTE_CHARS,
        field_name="request_note",
    )

    sid = suggestion_id or f"sug_{uuid.uuid4().hex[:12]}"
    if not _SUGGESTION_ID_RE.fullmatch(sid):
        raise ValueError(f"invalid suggestion_id: {sid!r}")

    author_meta = _resolve_active_resident_meta(
        entity=author_entity,
        companion_cfg=companion_cfg,
        suggestions_dir=suggestions_dir,
    )
    now_dt = _now_utc_dt(now_utc)
    ts_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    # Optional immediate review request at filing time
    initial_request: dict[str, Any] | None = None
    initial_notes: list[dict[str, Any]] = []
    rounds_used = 0
    paused_for_host = False
    clean_target = str(request_review_from or "").strip()
    if clean_target:
        resolved = _resolve_review_target(
            clean_target,
            allow_host=True,
            base_dir=base_dir,
            suggestions_dir=suggestions_dir,
            companion_cfg=companion_cfg,
        )
        if resolved["target_kind"] == "entity":
            if _entity_identity_matches(
                viewer_meta=author_meta,
                entity_id=resolved["target_entity_id"],
                slug=resolved["target_slug"],
            ):
                raise ValueError(
                    "cannot request review from yourself; choose another resident or 'primary_host'"
                )
            rounds_used = 1
        else:
            paused_for_host = True

        initial_request = {
            "target_kind": resolved["target_kind"],
            "target_entity_id": resolved["target_entity_id"],
            "target_slug": resolved["target_slug"],
            "target_display_name": resolved["target_display_name"],
            "requested_by_kind": "entity",
            "requested_by_entity_id": str(author_meta["entity_id"]),
            "requested_by_slug": str(author_meta["slug"]),
            "requested_by_display_name": str(author_meta["display_name"]),
            "request_note": clean_req_note,
            "requested_at_utc": ts_iso,
            "round_number": rounds_used,
        }
        if clean_req_note:
            note_entry: dict[str, Any] = {
                "note_id": f"rev_{uuid.uuid4().hex[:8]}",
                "kind": "review_request",
                "author_kind": "entity",
                "author_slug": str(author_meta["slug"]),
                "author_entity_id": str(author_meta["entity_id"]),
                "author_display_name": str(author_meta["display_name"]),
                "note": clean_req_note,
                "created_at_utc": ts_iso,
                "round_number": rounds_used,
                "next_review_target": resolved["target_slug"],
                "next_review_target_display": resolved["target_display_name"],
            }
            if web_tainted is True:
                note_entry["web_tainted"] = True
                note_entry["taint_sources"] = [
                    str(s).strip() for s in (taint_sources or ()) if str(s).strip()
                ]
            initial_notes.append(note_entry)

    record: dict[str, Any] = {
        "suggestion_id": sid,
        "status": "open",
        "title": clean_title,
        "suggestion": clean_suggestion,
        "rationale": clean_rationale,
        "class": clean_class,
        "participation_preference": clean_pref,
        "triage_reason": clean_triage_reason,
        "shared_visibility": bool(shared_visibility),
        "author_kind": "entity",
        "author_entity_id": str(author_meta["entity_id"]),
        "author_slug": str(author_meta["slug"]),
        "author_display_name": str(author_meta["display_name"]),
        "created_at": now_dt.timestamp(),
        "created_at_utc": ts_iso,
        "sofia_response": "",
        "responded_at": None,
        "responded_at_utc": None,
        "preference_held": None,
        "outcome_note": "",
        "review_notes": initial_notes,
        "review_request": initial_request,
        "review_rounds_used": rounds_used,
        "review_paused_for_host": paused_for_host,
    }
    clean_sources = [str(s).strip() for s in (taint_sources or ()) if str(s).strip()]
    if web_tainted is True or clean_sources:
        record["web_tainted"] = True
        record["taint_sources"] = clean_sources
    elif web_tainted is False:
        record["web_tainted"] = False
        record["taint_sources"] = []

    out_dir = (
        Path(suggestions_dir)
        if suggestions_dir is not None
        else Path(author_meta["suggestions_dir"])
    )
    with _SUGGESTION_IO_LOCK:
        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(
            out_dir / f"{sid}.json",
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        )
    return normalize_suggestion_record(record)


def create_host_suggestion(
    *,
    title: str,
    suggestion: str,
    rationale: str = "",
    suggestion_class: str = "improvement",
    shared_visibility: bool = False,
    request_review_from: str = "",
    request_note: str = "",
    author_display_name: str = "",
    suggestions_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
    companion_cfg: Any = None,
    suggestion_id: str | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Create a constructive suggestion authored by the primary human host."""
    clean_title = (title or "").strip()
    if not clean_title:
        raise ValueError("suggestion 'title' must be a non-empty string")
    clean_suggestion = (suggestion or "").strip()
    if not clean_suggestion:
        raise ValueError("suggestion text must be a non-empty string")
    clean_rationale = (rationale or "").strip()
    clean_class = str(suggestion_class or "improvement").strip().lower()
    if clean_class not in VALID_SUGGESTION_CLASSES:
        raise ValueError(
            f"invalid class {clean_class!r}; expected one of {sorted(VALID_SUGGESTION_CLASSES)}"
        )
    clean_req_note = _clean_multiline(
        request_note, max_chars=MAX_REQUEST_NOTE_CHARS, field_name="request_note"
    )

    sid = suggestion_id or f"sug_{uuid.uuid4().hex[:12]}"
    if not _SUGGESTION_ID_RE.fullmatch(sid):
        raise ValueError(f"invalid suggestion_id: {sid!r}")

    primary_uname, primary_dname = _resolve_primary_host_info(companion_cfg=companion_cfg)
    host_slug = primary_uname or "primary_host"
    host_disp = str(author_display_name or "").strip() or primary_dname or "Host"

    now_dt = _now_utc_dt(now_utc)
    ts_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    initial_request: dict[str, Any] | None = None
    initial_notes: list[dict[str, Any]] = []
    clean_target = str(request_review_from or "").strip()
    if clean_target:
        resolved = _resolve_review_target(
            clean_target,
            allow_host=False,
            base_dir=base_dir,
            suggestions_dir=suggestions_dir,
            companion_cfg=companion_cfg,
        )
        initial_request = {
            "target_kind": resolved["target_kind"],
            "target_entity_id": resolved["target_entity_id"],
            "target_slug": resolved["target_slug"],
            "target_display_name": resolved["target_display_name"],
            "requested_by_kind": "host",
            "requested_by_entity_id": "",
            "requested_by_slug": host_slug,
            "requested_by_display_name": host_disp,
            "request_note": clean_req_note,
            "requested_at_utc": ts_iso,
            "round_number": 0,
        }
        if clean_req_note:
            initial_notes.append(
                {
                    "note_id": f"rev_{uuid.uuid4().hex[:8]}",
                    "kind": "review_request",
                    "author_kind": "host",
                    "author_slug": host_slug,
                    "author_entity_id": "",
                    "author_display_name": host_disp,
                    "note": clean_req_note,
                    "created_at_utc": ts_iso,
                    "round_number": 0,
                    "next_review_target": resolved["target_slug"],
                    "next_review_target_display": resolved["target_display_name"],
                }
            )

    record: dict[str, Any] = {
        "suggestion_id": sid,
        "status": "open",
        "title": clean_title,
        "suggestion": clean_suggestion,
        "rationale": clean_rationale,
        "class": clean_class,
        "participation_preference": "",
        "triage_reason": "",
        "shared_visibility": bool(shared_visibility),
        "author_kind": "host",
        "author_entity_id": "",
        "author_slug": host_slug,
        "author_display_name": host_disp,
        "created_at": now_dt.timestamp(),
        "created_at_utc": ts_iso,
        "sofia_response": "",
        "responded_at": None,
        "responded_at_utc": None,
        "preference_held": None,
        "outcome_note": "",
        "review_notes": initial_notes,
        "review_request": initial_request,
        "review_rounds_used": 0,
        "review_paused_for_host": False,
        "web_tainted": False,
        "taint_sources": [],
    }

    out_dir = resolve_suggestions_dir(suggestions_dir)
    with _SUGGESTION_IO_LOCK:
        out_dir.mkdir(parents=True, exist_ok=True)
        _atomic_write_text(
            out_dir / f"{sid}.json",
            json.dumps(record, indent=2, ensure_ascii=False) + "\n",
        )
    return normalize_suggestion_record(record)


def list_suggestions(
    *,
    status: str | None = None,
    suggestion_class: str | None = None,
    participation_preference: str | None = None,
    scope: str | None = None,
    include_house_shared: bool = True,
    viewer_entity: Any = None,
    suggestions_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List suggestions visible to the active resident (own + house shared_visibility + invited reviews)."""
    cls_filter = str(suggestion_class or "").strip().lower() or None
    pref_filter = str(participation_preference or "").strip().lower() or None
    scope_filter = str(scope or "all").strip().lower()

    viewer_meta = _resolve_active_resident_meta(
        entity=viewer_entity,
        suggestions_dir=suggestions_dir,
    )
    if suggestions_dir is not None and viewer_entity is None:
        viewer_meta["suggestions_dir"] = Path(suggestions_dir)

    scan_dirs = _iter_house_suggestion_dirs(
        suggestions_dir=suggestions_dir,
        base_dir=base_dir,
        include_house=include_house_shared and scope_filter != "mine",
    )

    seen_ids: set[str] = set()
    items: list[dict[str, Any]] = []
    for owner_meta, base_dir_path in scan_dirs:
        if not base_dir_path.is_dir():
            continue
        for path in sorted(base_dir_path.glob("*.json")):
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(raw, dict) or not raw.get("suggestion_id"):
                continue
            sid = str(raw["suggestion_id"])
            if sid in seen_ids:
                continue
            data = normalize_suggestion_record(raw, owner_meta=owner_meta)

            # Visibility enforcement across house entities
            if not _is_suggestion_visible_to_viewer(
                data,
                viewer_meta=viewer_meta,
                record_owner_path=path,
            ):
                continue

            is_mine = (
                data.get("author_kind") != "host"
                and (
                    path.parent.resolve() == Path(viewer_meta["suggestions_dir"]).resolve()
                    or _entity_identity_matches(
                        viewer_meta=viewer_meta,
                        entity_id=str(data.get("author_entity_id") or ""),
                        slug=str(data.get("author_slug") or ""),
                    )
                )
            )
            awaiting_me = _is_awaiting_review_by_viewer(data, viewer_meta=viewer_meta)
            data["is_authored_by_viewer"] = is_mine
            data["awaiting_viewer_review"] = awaiting_me

            if scope_filter == "mine" and not is_mine:
                continue
            if scope_filter == "shared" and not data.get("shared_visibility"):
                continue
            if scope_filter == "awaiting_my_review" and not awaiting_me:
                continue
            if status is not None and data.get("status") != status:
                continue
            if cls_filter is not None and data.get("class") != cls_filter:
                continue
            if pref_filter is not None and data.get("participation_preference") != pref_filter:
                continue

            seen_ids.add(sid)
            items.append(data)

    items.sort(key=lambda d: float(d.get("created_at", 0.0)), reverse=True)
    return items


def list_pending_suggestion_reviews_for_entity(
    *,
    viewer_entity: Any = None,
    suggestions_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return open suggestions currently awaiting review from the active resident."""
    return list_suggestions(
        status="open",
        scope="awaiting_my_review",
        include_house_shared=True,
        viewer_entity=viewer_entity,
        suggestions_dir=suggestions_dir,
        base_dir=base_dir,
    )


def render_pending_suggestion_reviews_notice(
    *,
    viewer_entity: Any = None,
    suggestions_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> str:
    """Render a compact Block-3 primary-turn notice whenever suggestions await this resident's review."""
    awaiting = list_pending_suggestion_reviews_for_entity(
        viewer_entity=viewer_entity,
        suggestions_dir=suggestions_dir,
        base_dir=base_dir,
    )
    if not awaiting:
        return ""
    lines = [
        "\n\n=== PENDING SUGGESTION REVIEW REQUESTS ===",
        "One or more open suggestions have a review request directed to you. "
        "You do not alter the original suggestion text — use `review_suggestion` "
        "(`action='inspect'` to read the full suggestion and prior notes, then "
        "`action='respond'` to append your considerations and optionally pass review "
        "to another resident or `'primary_host'`, up to 5 resident back-and-forths):",
    ]
    for sug in awaiting[:5]:
        req = sug.get("review_request") or {}
        req_by = req.get("requested_by_display_name") or req.get("requested_by_slug") or "someone"
        req_note = str(req.get("request_note") or "").strip()
        note_part = f" | note: {req_note[:160]}" if req_note else ""
        vis_tag = " [shared]" if sug.get("shared_visibility") else ""
        rounds_part = f" | rounds: {sug.get('review_rounds_used', 0)}/{MAX_SUGGESTION_REVIEW_ROUNDS}"
        lines.append(
            f"- [{sug['suggestion_id']}] {sug['title']}{vis_tag} "
            f"| author: {sug.get('author_display_name') or sug.get('author_slug')} "
            f"| requested_by: {req_by}{rounds_part}{note_part}"
        )
    return "\n".join(lines)


def set_suggestion_visibility(
    suggestion_id: str,
    *,
    shared_visibility: bool,
    actor_kind: str = "entity",  # "entity" | "host"
    actor_entity: Any = None,
    companion_cfg: Any = None,
    suggestions_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Update `shared_visibility` on an open suggestion after filing (`sug_008a2ce987e8`).

    Access & safety rules:
    - Author entity or primary host only; sibling residents are hard-refused (`PermissionError`).
    - Open suggestions only (`status == "open"`).
    - `private -> shared` (`False -> True`) is always allowed for author or host.
    - `shared -> private` (`True -> False`) is allowed for host, or for the author ONLY while
      zero peer residents have already participated in `review_notes` or active `review_request`.
    - Logs every visibility transition to `companion.jsonl` (`category="suggestions"`).
    """
    if not _SUGGESTION_ID_RE.fullmatch(suggestion_id):
        raise ValueError(f"invalid suggestion_id: {suggestion_id!r}")
    if not isinstance(shared_visibility, bool):
        raise ValueError("shared_visibility must be a boolean (true or false)")
    if actor_kind not in ("entity", "host"):
        raise ValueError(f"actor_kind must be 'entity' or 'host', got {actor_kind!r}")

    now_dt = _now_utc_dt(now_utc)
    eff_logs_dir = logs_dir
    if eff_logs_dir is None and suggestions_dir is not None:
        eff_logs_dir = Path(suggestions_dir).parent / "logs"

    with _SUGGESTION_IO_LOCK:
        path, data, _owner_meta = _locate_suggestion_file(
            suggestion_id,
            suggestions_dir=suggestions_dir,
            base_dir=base_dir,
            include_house=True,
        )
        if str(data.get("status") or "open") != "open":
            raise ValueError(
                f"suggestion {suggestion_id!r} has status={data.get('status')!r}; "
                "visibility can only be changed on open suggestions"
            )

        actor_meta = _resolve_active_resident_meta(
            entity=actor_entity,
            companion_cfg=companion_cfg,
            suggestions_dir=suggestions_dir,
        )
        if actor_kind == "entity":
            own_dir = resolve_suggestions_dir(suggestions_dir).resolve()
            is_author = (
                path.parent.resolve() == own_dir
                or _entity_identity_matches(
                    viewer_meta=actor_meta,
                    entity_id=str(data.get("author_entity_id") or ""),
                    slug=str(data.get("author_slug") or ""),
                )
            )
            if not is_author:
                raise PermissionError(
                    f"only the author or the primary host may change shared_visibility on {suggestion_id!r}"
                )

        old_vis = bool(data.get("shared_visibility", False))
        new_vis = bool(shared_visibility)

        if actor_kind == "entity" and old_vis and not new_vis:
            # Check whether any peer resident has already participated or been targeted.
            peer_participated = False
            for note in data.get("review_notes") or []:
                if not isinstance(note, dict):
                    continue
                if str(note.get("author_kind") or "") == "entity":
                    if not _entity_identity_matches(
                        viewer_meta=actor_meta,
                        entity_id=str(note.get("author_entity_id") or ""),
                        slug=str(note.get("author_slug") or ""),
                    ):
                        peer_participated = True
                        break
                nxt = str(note.get("next_review_target") or "").strip().lower()
                if nxt and nxt not in ("primary_host", "host") and not _entity_identity_matches(
                    viewer_meta=actor_meta,
                    entity_id="",
                    slug=nxt,
                ):
                    peer_participated = True
                    break
            req = data.get("review_request")
            if not peer_participated and isinstance(req, dict) and str(req.get("target_kind") or "") == "entity":
                if not _entity_identity_matches(
                    viewer_meta=actor_meta,
                    entity_id=str(req.get("target_entity_id") or ""),
                    slug=str(req.get("target_slug") or ""),
                ):
                    peer_participated = True
            if peer_participated:
                raise PermissionError(
                    f"cannot revert {suggestion_id!r} from shared to private after another "
                    "resident has participated or been requested to review it"
                )

        if old_vis == new_vis:
            return {
                "ok": True,
                "status": "unchanged",
                "suggestion_id": suggestion_id,
                "title": str(data.get("title") or ""),
                "old_shared_visibility": old_vis,
                "shared_visibility": new_vis,
            }

        data["shared_visibility"] = new_vis
        persisted = {
            k: v
            for k, v in data.items()
            if k not in ("is_authored_by_viewer", "awaiting_viewer_review", "max_review_rounds")
        }
        _atomic_write_text(path, json.dumps(persisted, indent=2, ensure_ascii=False) + "\n")

    actor_label = (
        "primary_host"
        if actor_kind == "host"
        else str(actor_meta.get("slug") or actor_meta.get("display_name") or "entity")
    )
    try:
        log_companion_event(
            category="suggestions",
            level="info",
            message=(
                f"Suggestion {suggestion_id} shared_visibility changed "
                f"{old_vis} -> {new_vis} by {actor_label}"
            ),
            detail={
                "suggestion_id": suggestion_id,
                "actor_kind": actor_kind,
                "actor": actor_label,
                "old_shared_visibility": old_vis,
                "shared_visibility": new_vis,
            },
            logs_dir=eff_logs_dir,
            now_utc=now_dt,
        )
    except Exception:
        pass

    return {
        "ok": True,
        "status": "visibility_updated",
        "suggestion_id": suggestion_id,
        "title": str(persisted.get("title") or ""),
        "old_shared_visibility": old_vis,
        "shared_visibility": new_vis,
    }


def request_suggestion_review(
    suggestion_id: str,
    *,
    target: str,
    request_note: str = "",
    requester_kind: str = "host",  # "host" | "entity"
    requester_entity: Any = None,
    requester_display_name: str = "",
    companion_cfg: Any = None,
    web_tainted: bool | None = None,
    taint_sources: Sequence[str] = (),
    suggestions_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Attach a review request to an open suggestion (host -> any entity; resident -> sibling resident or primary_host)."""
    clean_req_kind = str(requester_kind or "host").strip().lower()
    if clean_req_kind not in ("host", "entity"):
        raise ValueError("requester_kind must be 'host' or 'entity'")
    clean_note = _clean_multiline(
        request_note,
        max_chars=MAX_REQUEST_NOTE_CHARS,
        field_name="request_note",
    )

    now_dt = _now_utc_dt(now_utc)
    ts_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    with _SUGGESTION_IO_LOCK:
        path, data, _owner_meta = _locate_suggestion_file(
            suggestion_id,
            suggestions_dir=suggestions_dir,
            base_dir=base_dir,
            include_house=True,
        )
        if data.get("status") != "open":
            raise ValueError(
                f"cannot request review on closed suggestion {suggestion_id!r} (status={data.get('status')!r})"
            )

        resolved = _resolve_review_target(
            target,
            allow_host=(clean_req_kind == "entity"),
            base_dir=base_dir,
            suggestions_dir=suggestions_dir,
            companion_cfg=companion_cfg,
        )

        if clean_req_kind == "entity":
            req_meta = _resolve_active_resident_meta(
                entity=requester_entity,
                companion_cfg=companion_cfg,
                suggestions_dir=suggestions_dir,
            )
            if not _is_suggestion_visible_to_viewer(
                data, viewer_meta=req_meta, record_owner_path=path
            ):
                raise PermissionError(
                    f"suggestion {suggestion_id!r} is not visible to {req_meta['slug']!r}"
                )
            if data.get("review_paused_for_host"):
                raise ValueError(
                    "suggestion is paused awaiting primary host review; "
                    "wait until the host accepts or requests further review"
                )
            if resolved["target_kind"] == "entity":
                if _entity_identity_matches(
                    viewer_meta=req_meta,
                    entity_id=resolved["target_entity_id"],
                    slug=resolved["target_slug"],
                ):
                    raise ValueError(
                        "cannot request review from yourself; choose another resident or 'primary_host'"
                    )
                if int(data.get("review_rounds_used") or 0) >= MAX_SUGGESTION_REVIEW_ROUNDS:
                    raise ValueError(
                        f"maximum of {MAX_SUGGESTION_REVIEW_ROUNDS} back-and-forth resident review rounds "
                        "reached for this suggestion; request review from 'primary_host' instead"
                    )
                data["review_rounds_used"] = int(data.get("review_rounds_used") or 0) + 1
                data["review_paused_for_host"] = False
            else:
                data["review_paused_for_host"] = True

            req_by_eid = str(req_meta["entity_id"])
            req_by_slug = str(req_meta["slug"])
            req_by_disp = requester_display_name.strip() or str(req_meta["display_name"])
        else:
            primary_uname, primary_dname = _resolve_primary_host_info(companion_cfg=companion_cfg)
            req_by_eid = ""
            req_by_slug = primary_uname
            req_by_disp = requester_display_name.strip() or primary_dname
            # Host sending a review request to an entity unpauses any prior host-pause cleanly.
            data["review_paused_for_host"] = False

        round_num = int(data.get("review_rounds_used") or 0)
        data["review_request"] = {
            "target_kind": resolved["target_kind"],
            "target_entity_id": resolved["target_entity_id"],
            "target_slug": resolved["target_slug"],
            "target_display_name": resolved["target_display_name"],
            "requested_by_kind": clean_req_kind,
            "requested_by_entity_id": req_by_eid,
            "requested_by_slug": req_by_slug,
            "requested_by_display_name": req_by_disp,
            "request_note": clean_note,
            "requested_at_utc": ts_iso,
            "round_number": round_num,
        }

        if clean_note:
            note_entry: dict[str, Any] = {
                "note_id": f"rev_{uuid.uuid4().hex[:8]}",
                "kind": "review_request",
                "author_kind": clean_req_kind,
                "author_slug": req_by_slug,
                "author_entity_id": req_by_eid,
                "author_display_name": req_by_disp,
                "note": clean_note,
                "created_at_utc": ts_iso,
                "round_number": round_num,
                "next_review_target": resolved["target_slug"],
                "next_review_target_display": resolved["target_display_name"],
            }
            if clean_req_kind == "entity" and web_tainted is True:
                note_entry["web_tainted"] = True
                note_entry["taint_sources"] = [
                    str(s).strip() for s in (taint_sources or ()) if str(s).strip()
                ]
            notes_list = list(data.get("review_notes") or [])
            notes_list.append(note_entry)
            data["review_notes"] = notes_list

        # Strip derived UI keys before persisting
        persisted = {
            k: v
            for k, v in data.items()
            if k not in ("is_authored_by_viewer", "awaiting_viewer_review", "max_review_rounds")
        }
        _atomic_write_text(
            path,
            json.dumps(persisted, indent=2, ensure_ascii=False) + "\n",
        )
    return normalize_suggestion_record(persisted)


def submit_suggestion_review_note(
    suggestion_id: str,
    *,
    note: str,
    reviewer_entity: Any = None,
    reviewer_display_name: str = "",
    request_review_from: str = "",
    request_note: str = "",
    companion_cfg: Any = None,
    web_tainted: bool | None = None,
    taint_sources: Sequence[str] = (),
    suggestions_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append a resident's review consideration note (NEVER mutating original text) and optionally hand off review."""
    clean_note = _clean_multiline(
        note,
        max_chars=MAX_REVIEW_NOTE_CHARS,
        field_name="note",
    )
    if not clean_note:
        raise ValueError("review 'note' must be a non-empty string")
    clean_req_note = _clean_multiline(
        request_note,
        max_chars=MAX_REQUEST_NOTE_CHARS,
        field_name="request_note",
    )

    reviewer_meta = _resolve_active_resident_meta(
        entity=reviewer_entity,
        companion_cfg=companion_cfg,
        suggestions_dir=suggestions_dir,
    )
    now_dt = _now_utc_dt(now_utc)
    ts_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    with _SUGGESTION_IO_LOCK:
        path, data, _owner_meta = _locate_suggestion_file(
            suggestion_id,
            suggestions_dir=suggestions_dir,
            base_dir=base_dir,
            include_house=True,
        )
        if data.get("status") != "open":
            raise ValueError(
                f"cannot review closed suggestion {suggestion_id!r} (status={data.get('status')!r})"
            )
        if not _is_suggestion_visible_to_viewer(
            data, viewer_meta=reviewer_meta, record_owner_path=path
        ):
            raise PermissionError(
                f"suggestion {suggestion_id!r} is not visible to {reviewer_meta['slug']!r}"
            )
        if data.get("review_paused_for_host"):
            raise ValueError(
                "suggestion is paused awaiting primary host review; "
                "wait until the host accepts or requests further review"
            )

        clean_next_target = str(request_review_from or "").strip()
        next_req: dict[str, Any] | None = None
        next_slug = ""
        next_disp = ""
        rounds_used = int(data.get("review_rounds_used") or 0)
        paused_for_host = False

        if clean_next_target:
            resolved = _resolve_review_target(
                clean_next_target,
                allow_host=True,
                base_dir=base_dir,
                suggestions_dir=suggestions_dir,
                companion_cfg=companion_cfg,
            )
            if resolved["target_kind"] == "entity":
                if _entity_identity_matches(
                    viewer_meta=reviewer_meta,
                    entity_id=resolved["target_entity_id"],
                    slug=resolved["target_slug"],
                ):
                    raise ValueError(
                        "cannot request review from yourself; choose another resident or 'primary_host'"
                    )
                if rounds_used >= MAX_SUGGESTION_REVIEW_ROUNDS:
                    raise ValueError(
                        f"maximum of {MAX_SUGGESTION_REVIEW_ROUNDS} back-and-forth resident review rounds "
                        "reached for this suggestion; submit your note without 'request_review_from', "
                        "or hand it to 'primary_host'"
                    )
                rounds_used += 1
            else:
                paused_for_host = True

            next_slug = resolved["target_slug"]
            next_disp = resolved["target_display_name"]
            next_req = {
                "target_kind": resolved["target_kind"],
                "target_entity_id": resolved["target_entity_id"],
                "target_slug": resolved["target_slug"],
                "target_display_name": resolved["target_display_name"],
                "requested_by_kind": "entity",
                "requested_by_entity_id": str(reviewer_meta["entity_id"]),
                "requested_by_slug": str(reviewer_meta["slug"]),
                "requested_by_display_name": reviewer_display_name.strip()
                or str(reviewer_meta["display_name"]),
                "request_note": clean_req_note,
                "requested_at_utc": ts_iso,
                "round_number": rounds_used,
            }

        note_entry: dict[str, Any] = {
            "note_id": f"rev_{uuid.uuid4().hex[:8]}",
            "kind": "review_note",
            "author_kind": "entity",
            "author_slug": str(reviewer_meta["slug"]),
            "author_entity_id": str(reviewer_meta["entity_id"]),
            "author_display_name": reviewer_display_name.strip()
            or str(reviewer_meta["display_name"]),
            "note": clean_note,
            "created_at_utc": ts_iso,
            "round_number": rounds_used,
            "next_review_target": next_slug,
            "next_review_target_display": next_disp,
        }
        if web_tainted is True:
            note_entry["web_tainted"] = True
            note_entry["taint_sources"] = [
                str(s).strip() for s in (taint_sources or ()) if str(s).strip()
            ]

        notes_list = list(data.get("review_notes") or [])
        notes_list.append(note_entry)
        data["review_notes"] = notes_list
        data["review_rounds_used"] = rounds_used
        data["review_paused_for_host"] = paused_for_host

        if next_req is not None:
            data["review_request"] = next_req
        else:
            # Clear the active review request if it was aimed at this reviewer
            cur_req = data.get("review_request")
            if (
                isinstance(cur_req, dict)
                and cur_req.get("target_kind") == "entity"
                and _entity_identity_matches(
                    viewer_meta=reviewer_meta,
                    entity_id=str(cur_req.get("target_entity_id") or ""),
                    slug=str(cur_req.get("target_slug") or ""),
                )
            ):
                data["review_request"] = None

        persisted = {
            k: v
            for k, v in data.items()
            if k not in ("is_authored_by_viewer", "awaiting_viewer_review", "max_review_rounds")
        }
        _atomic_write_text(
            path,
            json.dumps(persisted, indent=2, ensure_ascii=False) + "\n",
        )
    return {
        "suggestion": normalize_suggestion_record(persisted),
        "note": note_entry,
    }


def accept_paused_suggestion_review(
    suggestion_id: str,
    *,
    host_note: str = "",
    host_display_name: str = "",
    companion_cfg: Any = None,
    suggestions_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Primary host acknowledges/accepts a paused resident host-review request, unpausing the suggestion."""
    clean_note = _clean_multiline(
        host_note,
        max_chars=MAX_REVIEW_NOTE_CHARS,
        field_name="host_note",
    )
    primary_uname, primary_dname = _resolve_primary_host_info(companion_cfg=companion_cfg)
    disp = host_display_name.strip() or primary_dname
    now_dt = _now_utc_dt(now_utc)
    ts_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    with _SUGGESTION_IO_LOCK:
        path, data, _owner_meta = _locate_suggestion_file(
            suggestion_id,
            suggestions_dir=suggestions_dir,
            base_dir=base_dir,
            include_house=True,
        )
        if data.get("status") != "open":
            raise ValueError(
                f"suggestion {suggestion_id!r} is already {data.get('status')!r}"
            )
        data["review_paused_for_host"] = False
        cur_req = data.get("review_request")
        if isinstance(cur_req, dict) and cur_req.get("target_kind") == "host":
            data["review_request"] = None

        note_text = clean_note or f"{disp} read and accepted the review note."
        note_entry: dict[str, Any] = {
            "note_id": f"rev_{uuid.uuid4().hex[:8]}",
            "kind": "host_accepted",
            "author_kind": "host",
            "author_slug": primary_uname,
            "author_entity_id": "",
            "author_display_name": disp,
            "note": note_text,
            "created_at_utc": ts_iso,
            "round_number": int(data.get("review_rounds_used") or 0),
            "next_review_target": "",
            "next_review_target_display": "",
        }
        notes_list = list(data.get("review_notes") or [])
        notes_list.append(note_entry)
        data["review_notes"] = notes_list

        persisted = {
            k: v
            for k, v in data.items()
            if k not in ("is_authored_by_viewer", "awaiting_viewer_review", "max_review_rounds")
        }
        _atomic_write_text(
            path,
            json.dumps(persisted, indent=2, ensure_ascii=False) + "\n",
        )
    return normalize_suggestion_record(persisted)


def respond_to_suggestion(
    suggestion_id: str,
    *,
    status: str,
    response_text: str,
    preference_held: bool | None = None,
    outcome_note: str = "",
    suggestions_dir: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Record the primary host's written response and optional participation-preference outcome."""
    if not _SUGGESTION_ID_RE.fullmatch(suggestion_id):
        raise ValueError(f"invalid suggestion_id: {suggestion_id!r}")
    if status not in ("acknowledged", "implemented", "declined"):
        raise ValueError("status must be 'acknowledged', 'implemented', or 'declined'")
    clean_resp = (response_text or "").strip()
    if not clean_resp:
        raise ValueError("a written response is required to respond to a suggestion")
    if preference_held is not None and not isinstance(preference_held, bool):
        raise ValueError("preference_held must be a boolean or None")
    clean_outcome_note = _clean_single_line(
        outcome_note,
        max_chars=MAX_OUTCOME_NOTE_CHARS,
        field_name="outcome_note",
    )

    with _SUGGESTION_IO_LOCK:
        path, data, _owner_meta = _locate_suggestion_file(
            suggestion_id,
            suggestions_dir=suggestions_dir,
            base_dir=base_dir,
            include_house=True,
        )
        now_dt = dt.datetime.now(dt.timezone.utc)
        data["status"] = status
        data["sofia_response"] = clean_resp
        data["responded_at"] = time.time()
        data["responded_at_utc"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        data["review_paused_for_host"] = False
        data["review_request"] = None
        if preference_held is not None:
            data["preference_held"] = preference_held
        if clean_outcome_note:
            data["outcome_note"] = clean_outcome_note
        persisted = {
            k: v
            for k, v in data.items()
            if k not in ("is_authored_by_viewer", "awaiting_viewer_review", "max_review_rounds")
        }
        _atomic_write_text(path, json.dumps(persisted, indent=2, ensure_ascii=False) + "\n")
    return normalize_suggestion_record(persisted)


def summarize_suggestion_triage(
    *,
    suggestions_dir: str | Path | None = None,
    include_house_shared: bool = False,
    base_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compute measured `wants_review` and `preference_held` rates per suggestion class.

    Legacy records lacking `class` or `participation_preference` are counted
    honestly under `legacy_unclassified_count` and never fabricated into rates.
    """
    items = list_suggestions(
        suggestions_dir=suggestions_dir,
        include_house_shared=include_house_shared,
        base_dir=base_dir,
    )
    by_class: dict[str, dict[str, Any]] = {}
    for cls in ("defect", "improvement", "unsure"):
        by_class[cls] = {
            "total": 0,
            "open": 0,
            "resolved": 0,
            "wants_review": 0,
            "trusts_judgment": 0,
            "wants_review_rate": None,
            "preference_held_true": 0,
            "preference_held_false": 0,
            "preference_held_rate": None,
        }

    classified_total = 0
    legacy_unclassified = 0
    host_authored_count = 0
    overall_wants_review = 0
    overall_held_true = 0
    overall_held_false = 0

    for item in items:
        if item.get("author_kind") == "host":
            host_authored_count += 1
            continue
        cls = item["class"]
        pref = item["participation_preference"]
        held = item["preference_held"]
        is_open = item.get("status") == "open"

        if held is True:
            overall_held_true += 1
        elif held is False:
            overall_held_false += 1

        if cls not in by_class or pref not in VALID_PARTICIPATION_PREFS:
            legacy_unclassified += 1
            continue

        classified_total += 1
        bucket = by_class[cls]
        bucket["total"] += 1
        if is_open:
            bucket["open"] += 1
        else:
            bucket["resolved"] += 1
        if pref == "wants_review":
            bucket["wants_review"] += 1
            overall_wants_review += 1
        else:
            bucket["trusts_judgment"] += 1
        if held is True:
            bucket["preference_held_true"] += 1
        elif held is False:
            bucket["preference_held_false"] += 1

    for bucket in by_class.values():
        t = bucket["total"]
        bucket["wants_review_rate"] = round(bucket["wants_review"] / t, 4) if t > 0 else None
        h_total = bucket["preference_held_true"] + bucket["preference_held_false"]
        bucket["preference_held_rate"] = (
            round(bucket["preference_held_true"] / h_total, 4) if h_total > 0 else None
        )

    overall_h_total = overall_held_true + overall_held_false
    return {
        "total_suggestions": len(items),
        "classified_count": classified_total,
        "legacy_unclassified_count": legacy_unclassified,
        "host_authored_count": host_authored_count,
        "overall_wants_review_rate": (
            round(overall_wants_review / classified_total, 4)
            if classified_total > 0
            else None
        ),
        "overall_preference_held_rate": (
            round(overall_held_true / overall_h_total, 4)
            if overall_h_total > 0
            else None
        ),
        "by_class": by_class,
    }


FILE_SUGGESTION_TOOL_SCHEMA: dict[str, Any] = {
    "name": "file_suggestion",
    "description": (
        "Craft a constructive feature or workflow suggestion (`data/suggestions/`). "
        "Use `file_design_objection` when a rule or boundary is actively wrong/harming you, "
        "and `file_suggestion` for defects, improvements, or half-formed (`unsure`) ideas. "
        "Tag `class`, `participation_preference` (`wants_review` vs `trusts_judgment`), and "
        "a concise 1-line `triage_reason` (never a 1-to-10 numeric priority score). "
        "Set `shared_visibility=true` if every resident in the house should be able to see it, "
        "and optionally pass `request_review_from` (another resident's slug/name—never yourself—or "
        "`'primary_host'`) with `request_note` to ask for review immediately on filing."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Short summary title for the suggestion.",
            },
            "suggestion": {
                "type": "string",
                "description": "Concrete description of what you are suggesting.",
            },
            "rationale": {
                "type": "string",
                "description": "Optional brief explanation of why this would be worthwhile.",
            },
            "class": {
                "type": "string",
                "enum": ["defect", "improvement", "unsure"],
                "description": (
                    "'defect' (something lived with that is wrong), 'improvement' (something "
                    "that would be better), or 'unsure' (half-formed idea not strongly defended)."
                ),
            },
            "participation_preference": {
                "type": "string",
                "enum": ["wants_review", "trusts_judgment"],
                "description": (
                    "'wants_review' (position worth an extra review round) or "
                    "'trusts_judgment' (build and show commit without pre-landing review)."
                ),
            },
            "triage_reason": {
                "type": "string",
                "description": (
                    "Concise 1-line falsifiable triage reason (e.g. 'blocking daily workflow' "
                    "or 'cosmetic, can wait'). Strictly NO 1-to-10 priority score."
                ),
            },
            "shared_visibility": {
                "type": "boolean",
                "description": (
                    "When true, every resident in the house can see this suggestion in "
                    "`read_suggestions` and `review_suggestion` (default false)."
                ),
            },
            "request_review_from": {
                "type": "string",
                "description": (
                    "Optional resident slug/name (cannot be yourself) or 'primary_host' to "
                    "immediately request review on this suggestion. Requesting 'primary_host' "
                    "pauses resident handoffs until the host accepts or requests further review."
                ),
            },
            "request_note": {
                "type": "string",
                "description": "Optional note to the reviewer explaining what you want them to consider.",
            },
        },
        "required": ["title", "suggestion"],
    },
}


READ_SUGGESTIONS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_suggestions",
    "description": (
        "Read-only tool to inspect constructive suggestions visible to you (your own, house "
        "`shared_visibility` suggestions, and suggestions with a review request directed to you), "
        "including append-only `review_notes`, active `review_request` / pause state, host responses, "
        "outcome tracking (`preference_held`), and measured `wants_review` rates per class."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["all", "open", "acknowledged", "implemented", "declined"],
                "description": "Filter by suggestion status (default 'all').",
            },
            "class": {
                "type": "string",
                "enum": ["all", "defect", "improvement", "unsure"],
                "description": "Optional filter by suggestion class (default 'all').",
            },
            "participation_preference": {
                "type": "string",
                "enum": ["all", "wants_review", "trusts_judgment"],
                "description": "Optional filter by participation preference (default 'all').",
            },
            "scope": {
                "type": "string",
                "enum": ["all", "mine", "shared", "awaiting_my_review"],
                "description": (
                    "Filter visibility scope: 'all' (default: mine + shared + invited), "
                    "'mine' (authored by you), 'shared' (shared_visibility=true), or "
                    "'awaiting_my_review' (open suggestions currently directed to you)."
                ),
            },
        },
    },
}


REVIEW_SUGGESTION_TOOL_SCHEMA: dict[str, Any] = {
    "name": "review_suggestion",
    "description": (
        "Inspect or append a review note on an open suggestion visible to you (shared house "
        "suggestions, your own suggestions, or suggestions with a review request aimed at you). "
        "Reviewing NEVER alters the original suggestion text—it strictly appends your note to "
        "`review_notes`. Actions: `list` (see open suggestions awaiting your review and shared "
        "suggestions), `inspect` (read full text, rationale, review_notes thread, and round count), "
        "`respond` (append your consideration `note`, optionally passing `request_review_from` to "
        "another resident—never yourself—up to 5 back-and-forths, or to `'primary_host'` which "
        "pauses the suggestion until the host reads & accepts or routes it again), or "
        "`request_review` (request review on an open suggestion without appending a separate review verdict), "
        "or `set_visibility` (author-only on open suggestions: set `shared_visibility` true/false after filing; "
        "private->shared is always allowed for the author, shared->private is blocked once another resident has "
        "participated, and visibility changes are blocked on web-tainted turns)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "inspect", "respond", "request_review", "set_visibility"],
            },
            "suggestion_id": {
                "type": "string",
                "description": "Suggestion ID (e.g. 'sug_...'). Required for inspect, respond, request_review, and set_visibility.",
            },
            "shared_visibility": {
                "type": "boolean",
                "description": "Required for action='set_visibility': true to share house-wide, false to make private.",
            },
            "note": {
                "type": "string",
                "description": "Your candid review considerations to append to `review_notes` (required for action='respond').",
            },
            "request_review_from": {
                "type": "string",
                "description": (
                    "Optional next reviewer: another resident's slug/name (cannot be yourself; max 5 "
                    "resident back-and-forths per suggestion) or 'primary_host' (pauses until host acts)."
                ),
            },
            "request_note": {
                "type": "string",
                "description": "Optional note explaining what you want the next reviewer to look at.",
            },
        },
        "required": ["action"],
    },
}


def make_file_suggestion_tool_handler(
    *,
    suggestions_dir: str | Path | None = None,
    turn_taint: Any = None,
    author_entity: Any = None,
    companion_cfg: Any = None,
    base_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        if any(k in args for k in ("priority", "priority_score", "score")):
            return {
                "status": "refused",
                "error": (
                    "numeric priority scores are forbidden on suggestions; "
                    "use 'class', 'participation_preference', and a 1-line 'triage_reason' instead"
                ),
            }
        raw_cls = args.get("class")
        if raw_cls is None:
            raw_cls = args.get("suggestion_class", "improvement")
        raw_pref = args.get("participation_preference", "wants_review")
        is_tainted = bool(getattr(turn_taint, "web_tainted", False)) if turn_taint is not None else None
        t_sources = (
            list(getattr(turn_taint, "taint_sources", ()))
            if is_tainted
            else []
        )
        try:
            rec = file_suggestion(
                title=str(args.get("title", "")),
                suggestion=str(args.get("suggestion", "")),
                rationale=str(args.get("rationale", "")),
                suggestion_class=str(raw_cls),
                participation_preference=str(raw_pref),
                triage_reason=str(args.get("triage_reason", "")),
                shared_visibility=bool(args.get("shared_visibility", False)),
                request_review_from=str(args.get("request_review_from") or ""),
                request_note=str(args.get("request_note") or ""),
                web_tainted=is_tainted,
                taint_sources=t_sources,
                author_entity=author_entity,
                companion_cfg=companion_cfg,
                suggestions_dir=suggestions_dir,
                base_dir=base_dir,
                now_utc=now_fn() if now_fn is not None else None,
            )
            out: dict[str, Any] = {
                "status": "filed",
                "suggestion_id": rec["suggestion_id"],
                "title": rec["title"],
                "class": rec["class"],
                "participation_preference": rec["participation_preference"],
                "triage_reason": rec["triage_reason"],
                "shared_visibility": rec["shared_visibility"],
                "author_slug": rec["author_slug"],
                "created_at_utc": rec["created_at_utc"],
                "review_rounds_used": rec["review_rounds_used"],
                "review_paused_for_host": rec["review_paused_for_host"],
            }
            if rec.get("review_request") is not None:
                out["review_request"] = rec["review_request"]
            if rec.get("web_tainted") is True:
                out["web_tainted"] = True
                out["taint_sources"] = list(rec.get("taint_sources") or [])
            return out
        except (ValueError, PermissionError) as exc:
            return {"status": "refused", "error": str(exc)}

    return _handler


def make_read_suggestions_tool_handler(
    *,
    suggestions_dir: str | Path | None = None,
    viewer_entity: Any = None,
    base_dir: str | Path | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        status = str(args.get("status") or "all").strip().lower()
        filter_status = None if status in ("", "all") else status
        raw_cls = str(args.get("class") or args.get("suggestion_class") or "all").strip().lower()
        filter_cls = None if raw_cls in ("", "all") else raw_cls
        raw_pref = str(args.get("participation_preference") or "all").strip().lower()
        filter_pref = None if raw_pref in ("", "all") else raw_pref
        raw_scope = str(args.get("scope") or "all").strip().lower()
        items = list_suggestions(
            status=filter_status,
            suggestion_class=filter_cls,
            participation_preference=filter_pref,
            scope=raw_scope,
            include_house_shared=True,
            viewer_entity=viewer_entity,
            suggestions_dir=suggestions_dir,
            base_dir=base_dir,
        )
        return {
            "suggestions": items,
            "count": len(items),
            "awaiting_my_review_count": sum(1 for i in items if i.get("awaiting_viewer_review")),
            "triage_summary": summarize_suggestion_triage(
                suggestions_dir=suggestions_dir,
                include_house_shared=False,
                base_dir=base_dir,
            ),
        }

    return _handler


def make_review_suggestion_tool_handler(
    *,
    suggestions_dir: str | Path | None = None,
    viewer_entity: Any = None,
    companion_cfg: Any = None,
    turn_taint: Any = None,
    base_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "").strip().lower()
        sid = str(args.get("suggestion_id") or "").strip()
        is_tainted = bool(getattr(turn_taint, "web_tainted", False)) if turn_taint is not None else None
        t_sources = (
            list(getattr(turn_taint, "taint_sources", ()))
            if is_tainted
            else []
        )
        now_val = now_fn() if now_fn is not None else None

        try:
            if action == "list":
                open_items = list_suggestions(
                    status="open",
                    include_house_shared=True,
                    viewer_entity=viewer_entity,
                    suggestions_dir=suggestions_dir,
                    base_dir=base_dir,
                )
                awaiting = [s for s in open_items if s.get("awaiting_viewer_review")]
                return {
                    "status": "ok",
                    "awaiting_my_review": [
                        {
                            "suggestion_id": s["suggestion_id"],
                            "title": s["title"],
                            "author_slug": s["author_slug"],
                            "author_display_name": s["author_display_name"],
                            "shared_visibility": s["shared_visibility"],
                            "review_request": s["review_request"],
                            "review_rounds_used": s["review_rounds_used"],
                            "max_review_rounds": MAX_SUGGESTION_REVIEW_ROUNDS,
                            "review_notes_count": len(s.get("review_notes") or []),
                        }
                        for s in awaiting
                    ],
                    "visible_open_suggestions": [
                        {
                            "suggestion_id": s["suggestion_id"],
                            "title": s["title"],
                            "author_slug": s["author_slug"],
                            "author_display_name": s["author_display_name"],
                            "shared_visibility": s["shared_visibility"],
                            "awaiting_viewer_review": bool(s.get("awaiting_viewer_review")),
                            "review_paused_for_host": bool(s.get("review_paused_for_host")),
                            "review_request": s["review_request"],
                            "review_rounds_used": s["review_rounds_used"],
                            "max_review_rounds": MAX_SUGGESTION_REVIEW_ROUNDS,
                            "review_notes_count": len(s.get("review_notes") or []),
                        }
                        for s in open_items
                    ],
                    "awaiting_count": len(awaiting),
                    "count": len(open_items),
                }

            if action == "inspect":
                if not sid:
                    return {
                        "status": "refused",
                        "error": "inspect requires 'suggestion_id'",
                        "error_kind": "validation",
                    }
                viewer_meta = _resolve_active_resident_meta(
                    entity=viewer_entity,
                    companion_cfg=companion_cfg,
                    suggestions_dir=suggestions_dir,
                )
                path, data, _owner = _locate_suggestion_file(
                    sid,
                    suggestions_dir=suggestions_dir,
                    base_dir=base_dir,
                    include_house=True,
                )
                if not _is_suggestion_visible_to_viewer(
                    data, viewer_meta=viewer_meta, record_owner_path=path
                ):
                    return {
                        "status": "refused",
                        "error": f"suggestion {sid!r} is not visible to you",
                        "error_kind": "semantic_refusal",
                    }
                return {
                    "status": "ok",
                    "suggestion": data,
                    "awaiting_my_review": _is_awaiting_review_by_viewer(
                        data, viewer_meta=viewer_meta
                    ),
                }

            if action in ("respond", "comment"):
                if not sid:
                    return {
                        "status": "refused",
                        "error": "respond requires 'suggestion_id'",
                        "error_kind": "validation",
                    }
                res = submit_suggestion_review_note(
                    sid,
                    note=str(args.get("note") or ""),
                    reviewer_entity=viewer_entity,
                    request_review_from=str(args.get("request_review_from") or ""),
                    request_note=str(args.get("request_note") or ""),
                    companion_cfg=companion_cfg,
                    web_tainted=is_tainted,
                    taint_sources=t_sources,
                    suggestions_dir=suggestions_dir,
                    base_dir=base_dir,
                    now_utc=now_val,
                )
                sug = res["suggestion"]
                out: dict[str, Any] = {
                    "status": "reviewed",
                    "suggestion_id": sug["suggestion_id"],
                    "title": sug["title"],
                    "note_id": res["note"]["note_id"],
                    "review_notes_count": len(sug["review_notes"]),
                    "review_rounds_used": sug["review_rounds_used"],
                    "max_review_rounds": MAX_SUGGESTION_REVIEW_ROUNDS,
                    "review_paused_for_host": sug["review_paused_for_host"],
                    "review_request": sug["review_request"],
                }
                if res["note"].get("web_tainted") is True:
                    out["web_tainted"] = True
                    out["taint_sources"] = list(res["note"].get("taint_sources") or [])
                return out

            if action == "request_review":
                if not sid:
                    return {
                        "status": "refused",
                        "error": "request_review requires 'suggestion_id'",
                        "error_kind": "validation",
                    }
                target_str = str(args.get("request_review_from") or args.get("target") or "").strip()
                if not target_str:
                    return {
                        "status": "refused",
                        "error": "request_review requires 'request_review_from'",
                        "error_kind": "validation",
                    }
                sug = request_suggestion_review(
                    sid,
                    target=target_str,
                    request_note=str(args.get("request_note") or args.get("note") or ""),
                    requester_kind="entity",
                    requester_entity=viewer_entity,
                    companion_cfg=companion_cfg,
                    web_tainted=is_tainted,
                    taint_sources=t_sources,
                    suggestions_dir=suggestions_dir,
                    base_dir=base_dir,
                    now_utc=now_val,
                )
                return {
                    "status": "review_requested",
                    "suggestion_id": sug["suggestion_id"],
                    "title": sug["title"],
                    "review_request": sug["review_request"],
                    "review_rounds_used": sug["review_rounds_used"],
                    "max_review_rounds": MAX_SUGGESTION_REVIEW_ROUNDS,
                    "review_paused_for_host": sug["review_paused_for_host"],
                }

            if action == "set_visibility":
                if not sid:
                    return {
                        "status": "refused",
                        "error": "set_visibility requires 'suggestion_id'",
                        "error_kind": "validation",
                    }
                if "shared_visibility" not in args or not isinstance(args.get("shared_visibility"), bool):
                    return {
                        "status": "refused",
                        "error": "set_visibility requires boolean 'shared_visibility' (true or false)",
                        "error_kind": "validation",
                    }
                return set_suggestion_visibility(
                    sid,
                    shared_visibility=bool(args["shared_visibility"]),
                    actor_kind="entity",
                    actor_entity=viewer_entity,
                    companion_cfg=companion_cfg,
                    suggestions_dir=suggestions_dir,
                    base_dir=base_dir,
                    logs_dir=logs_dir,
                    now_utc=now_val,
                )

            return {
                "status": "refused",
                "error": (
                    f"unsupported review_suggestion action {action!r}; "
                    "expected 'list', 'inspect', 'respond', 'request_review', or 'set_visibility'"
                ),
                "error_kind": "validation",
            }
        except (FileNotFoundError, ValueError, PermissionError) as exc:
            return {
                "status": "refused",
                "error": str(exc),
                "error_kind": "semantic_refusal",
            }

    return _handler


def get_unseen_responded_suggestions(
    turns_con: Any,
    *,
    suggestions_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return suggestions with a written primary host response not yet marked seen in `turns.sqlite`."""
    from companion.memory.objections import (
        _load_seen_feedback_keys,
        make_feedback_response_seen_key,
    )

    seen = _load_seen_feedback_keys(turns_con)
    unseen: list[dict[str, Any]] = []
    for rec in list_suggestions(suggestions_dir=suggestions_dir, include_house_shared=False):
        if rec.get("status") == "open":
            continue
        if not str(rec.get("sofia_response") or "").strip():
            continue
        sid = str(rec.get("suggestion_id") or "").strip()
        seen_key = make_feedback_response_seen_key(
            "suggestion",
            sid,
            status=str(rec.get("status") or ""),
            responded_at_utc=rec.get("responded_at_utc"),
        )
        if seen_key in seen or sid in seen:
            continue
        enriched = dict(rec)
        enriched["seen_key"] = seen_key
        unseen.append(enriched)
    return unseen


def get_unseen_feedback_responses(
    turns_con: Any,
    *,
    objections_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Delegate to unified `turns.sqlite -> meta['feedback_responses_seen_ids']` helper."""
    from companion.memory.objections import get_unseen_feedback_responses as _get_unseen

    return _get_unseen(
        turns_con,
        objections_dir=objections_dir,
        suggestions_dir=suggestions_dir,
    )


def mark_feedback_responses_seen(
    turns_con: Any,
    keys: list[str] | tuple[str, ...] | set[str],
) -> list[str]:
    """Delegate to unified `turns.sqlite -> meta['feedback_responses_seen_ids']` marker."""
    from companion.memory.objections import mark_feedback_responses_seen as _mark_seen

    return _mark_seen(turns_con, keys)
