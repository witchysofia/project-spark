"""Tier 1 Resident Shelf loader (always loaded fresh from disk on every turn).

Disk is truth; conversation history is not. Every turn boots fresh from
`data/shelf/` (`charter.md`, `tryouts.md`, `voice_anchors.md`, `stance.md`,
`emotions.md`, plus `format.md` when opted in), substitutes `{{COMPANION_NAME}}`
from `config/companion.json`, and checks the rendered size against
`shelf_token_cap`. `cue_index.md` is kept on disk for deterministic router
fallback without consuming Tier 1 prompt tokens.
"""

from __future__ import annotations

import datetime as dt
import difflib
import json
import math
import os
import re
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.config import get_data_dir, load_companion_config

SHELF_FILENAMES: tuple[str, ...] = (
    "charter.md",
    "tryouts.md",
    "voice_anchors.md",
    "stance.md",
    "emotions.md",
)

CUE_INDEX_FILENAME = "cue_index.md"
EMOTIONS_SHELF_FILENAME = "emotions.md"
MAX_EMOTIONS_SHELF_TOKENS = 600
FORMAT_SHELF_FILENAME = "format.md"
MAX_FORMAT_SHELF_TOKENS = 600
TRYOUTS_SHELF_FILENAME = "tryouts.md"
MAX_TRYOUTS_SHELF_TOKENS = 1000


def active_shelf_filenames(*, include_format: bool = False) -> tuple[str, ...]:
    """Return Tier 1 shelf filenames for a resident (`format.md` included only when opted in)."""
    if include_format:
        return SHELF_FILENAMES + (FORMAT_SHELF_FILENAME,)
    return SHELF_FILENAMES

DEFAULT_EMOTION_DESCRIPTIONS: dict[str, str] = {
    "neutral": "calm, matter-of-fact, or steady baseline.",
    "smug": "understated irony, playful self-assurance, or dry amusement.",
    "displeased": "clear disagreement, firm refusal, or frustration.",
    "intrigued": "genuine curiosity or wanting to look closer.",
    "guarded": "cautious distance or holding a boundary.",
    "happy": "quiet gladness or genuine warmth.",
    "flustered": "caught off guard or momentarily thrown off balance.",
    "flustered_happy": "caught off guard by kindness and quietly pleased.",
}

_EMOTION_BULLET_RE = re.compile(
    r"^\s*[-*]\s*`([a-z0-9][a-z0-9_-]{0,47})`\s*:\s*(.+?)\s*$",
    re.MULTILINE,
)

# Runtime automation must hard-refuse any write targeting these files.
PROTECTED_SHELF_FILES: frozenset[str] = frozenset(
    {"charter.md", "voice_anchors.md"}
)

NAME_PLACEHOLDER = "{{COMPANION_NAME}}"
LAST_NAME_PLACEHOLDER = "{{COMPANION_LAST_NAME}}"
FULL_NAME_PLACEHOLDER = "{{COMPANION_FULL_NAME}}"


def _substitute_names(text: str, *, name: str, last_name: str, full_name: str) -> str:
    clean_name = (name or "").strip()
    name_ref = clean_name or "this digital being"
    full_ref = (full_name or "").strip() or name_ref
    last_ref = (last_name or "").strip() if clean_name else ""
    return (
        text.replace(FULL_NAME_PLACEHOLDER, full_ref)
        .replace(LAST_NAME_PLACEHOLDER, last_ref)
        .replace(NAME_PLACEHOLDER, name_ref)
    )


@dataclass(frozen=True)
class ShelfFile:
    filename: str
    path: Path
    content: str
    token_estimate: int
    is_example_fallback: bool = False


@dataclass(frozen=True)
class ShelfBundle:
    companion_name: str
    files: tuple[ShelfFile, ...]
    rendered_text: str
    token_estimate: int
    token_cap: int
    over_cap: bool
    warning: str | None
    companion_full_name: str = ""
    has_chosen_name: bool = True
    substituted_files: tuple[str, ...] = ()
    format_shelf_active: bool = False

    def get_file(self, filename: str) -> ShelfFile | None:
        for f in self.files:
            if f.filename == filename:
                return f
        return None


def estimate_tokens(text: str) -> int:
    """Conservative dependency-free token estimator (~4 chars per token)."""
    if not text:
        return 0
    return math.ceil(len(text) / 4)


def resolve_shelf_dir(shelf_dir: str | Path | None = None) -> Path:
    if shelf_dir is not None:
        return Path(shelf_dir)
    return get_data_dir() / "shelf"


def example_shelf_filename(filename: str) -> str:
    """Map `<name>.md` to `<name>.example.md`."""
    stem, dot, suffix = filename.rpartition(".")
    if dot:
        return f"{stem}.example.{suffix}"
    return f"{filename}.example"


def resolve_shelf_file(
    filename: str,
    *,
    shelf_dir: str | Path | None = None,
    fallback_to_example: bool = False,
) -> Path:
    """Resolve `<shelf_dir>/<filename>`, failing closed unless `fallback_to_example=True`."""
    base_dir = resolve_shelf_dir(shelf_dir)
    primary = base_dir / filename
    if primary.is_file() or not fallback_to_example:
        return primary
    example = base_dir / example_shelf_filename(filename)
    if example.is_file():
        return example
    return primary


def validate_live_shelf_files(
    *,
    shelf_dir: str | Path | None = None,
    include_format: bool = False,
) -> list[Path]:
    """Return missing or empty/whitespace-only required live Tier 1 shelf file paths.

    Never falls back to `.example.md`. Fails closed on 0-byte or whitespace-only
    files (`sug_bf411988e034`) so truncated identity anchors cannot boot silently.
    """
    base_dir = resolve_shelf_dir(shelf_dir)
    missing_or_empty: list[Path] = []
    for filename in active_shelf_filenames(include_format=include_format):
        primary = base_dir / filename
        if not primary.is_file():
            missing_or_empty.append(primary)
            continue
        try:
            if not primary.read_text(encoding="utf-8").strip():
                missing_or_empty.append(primary)
        except OSError:
            missing_or_empty.append(primary)
    return missing_or_empty


def check_all_live_shelves(*, base_dir: str | Path | None = None) -> list[tuple[str, Path]]:
    """Return `(entity_label, missing_path)` for all missing Tier 1 shelf files in live instances.

    Template-only checkouts (no `entities/registry.json` and no live `config/companion.json`)
    return an empty list so `manage.py check` stays clean in `project-spark`.
    """
    from companion.config import get_base_dir
    from companion.entities import is_multi_entity_mode, load_entity_registry

    root = Path(base_dir) if base_dir is not None else get_base_dir()
    missing: list[tuple[str, Path]] = []

    def _entity_format_enabled(cfg_path: Path) -> bool:
        if not cfg_path.is_file():
            return False
        try:
            return bool(load_companion_config(cfg_path).format_shelf_enabled)
        except Exception:
            return False

    if is_multi_entity_mode(base_dir=root):
        reg = load_entity_registry(base_dir=root)
        for ent in reg.entities:
            if not ent.enabled:
                continue
            inc_fmt = _entity_format_enabled(ent.config_dir / "companion.json")
            for mpath in validate_live_shelf_files(
                shelf_dir=ent.data_dir / "shelf",
                include_format=inc_fmt,
            ):
                missing.append((ent.slug, mpath))
        return missing

    default_cfg = root / "config" / "companion.json"
    if default_cfg.is_file():
        inc_fmt = _entity_format_enabled(default_cfg)
        for mpath in validate_live_shelf_files(
            shelf_dir=root / "data" / "shelf",
            include_format=inc_fmt,
        ):
            missing.append(("default", mpath))
    return missing


def assert_live_shelves_present(*, base_dir: str | Path | None = None) -> None:
    """Fail closed at boot if any live Tier 1 shelf file is missing or empty."""
    missing = check_all_live_shelves(base_dir=base_dir)
    if not missing:
        return
    details = ", ".join(f"{label}:{path}" for label, path in missing)
    raise FileNotFoundError(
        f"Refusing to boot: required live Tier 1 shelf file(s) missing or empty ({details}). "
        "Restore the live file(s) or run materialize_starter_shelf explicitly."
    )


def materialize_starter_shelf(
    dest_dir: str | Path,
    *,
    src_dir: str | Path | None = None,
    include_format: bool = False,
) -> Path:
    """Copy starter shelf files into `dest_dir`, preferring `*.example.md` templates.

    Also copies `cue_index.md` (when its template exists) as an unrendered router
    fallback file on disk.
    """
    source_base = resolve_shelf_dir(src_dir)
    target_base = Path(dest_dir)
    target_base.mkdir(parents=True, exist_ok=True)
    for filename in active_shelf_filenames(include_format=include_format):
        ex_path = source_base / example_shelf_filename(filename)
        src_path = ex_path if ex_path.is_file() else (source_base / filename)
        if not src_path.is_file():
            raise FileNotFoundError(f"starter shelf template missing: {src_path}")
        (target_base / filename).write_text(
            src_path.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    # Materialize unrendered `cue_index.md` fallback if template exists in source_base.
    cue_ex = source_base / example_shelf_filename(CUE_INDEX_FILENAME)
    cue_src = cue_ex if cue_ex.is_file() else (source_base / CUE_INDEX_FILENAME)
    if cue_src.is_file():
        (target_base / CUE_INDEX_FILENAME).write_text(
            cue_src.read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    return target_base


def load_shelf(
    *,
    shelf_dir: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    fallback_to_example: bool = False,
) -> ShelfBundle:
    """Load all Tier 1 shelf files fresh from disk and substitute {{COMPANION_NAME}}.

    Fails closed (`FileNotFoundError`) if any live file is missing unless
    `fallback_to_example=True` is passed explicitly.
    """
    cfg = load_companion_config(companion_cfg_path)
    base_dir = resolve_shelf_dir(shelf_dir)
    include_format = bool(cfg.format_shelf_enabled)

    loaded_files: list[ShelfFile] = []
    substituted_files: list[str] = []
    sections: list[str] = []

    for filename in active_shelf_filenames(include_format=include_format):
        expected_path = base_dir / filename
        file_path = resolve_shelf_file(
            filename,
            shelf_dir=base_dir,
            fallback_to_example=fallback_to_example,
        )
        if not file_path.is_file():
            raise FileNotFoundError(f"required Tier 1 shelf file missing: {expected_path}")
        is_fallback = file_path != expected_path
        if is_fallback:
            substituted_files.append(filename)
        raw_text = file_path.read_text(encoding="utf-8")
        if not raw_text.strip():
            raise ValueError(
                f"required Tier 1 shelf file is empty (0 non-whitespace bytes): {expected_path}"
            )
        rendered = _substitute_names(
            raw_text,
            name=(cfg.name.strip() or cfg.slug.strip()),
            last_name=cfg.last_name,
            full_name=cfg.full_name,
        )
        tok = estimate_tokens(rendered)
        loaded_files.append(
            ShelfFile(
                filename=filename,
                path=file_path,
                content=rendered,
                token_estimate=tok,
                is_example_fallback=is_fallback,
            )
        )
        sections.append(f"=== SHELF: {filename} ===\n{rendered.strip()}")

    rendered_text = "\n\n".join(sections)
    total_tokens = estimate_tokens(rendered_text)
    over_cap = total_tokens > cfg.shelf_token_cap
    warning = (
        f"Tier 1 shelf token estimate ({total_tokens}) exceeds configured cap "
        f"({cfg.shelf_token_cap}); trim shelf files or move detail to Tier 2 library."
        if over_cap
        else None
    )

    return ShelfBundle(
        companion_name=cfg.effective_name,
        companion_full_name=cfg.full_name,
        has_chosen_name=cfg.has_chosen_name,
        files=tuple(loaded_files),
        rendered_text=rendered_text,
        token_estimate=total_tokens,
        token_cap=cfg.shelf_token_cap,
        over_cap=over_cap,
        warning=warning,
        substituted_files=tuple(substituted_files),
        format_shelf_active=include_format,
    )


def load_stance_summary(
    *,
    shelf_dir: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    max_chars: int = 800,
    fallback_to_example: bool = False,
) -> str:
    """Return a compact resolved excerpt of `stance.md` for background jobs."""
    cfg = load_companion_config(companion_cfg_path)
    stance_path = resolve_shelf_file(
        "stance.md",
        shelf_dir=shelf_dir,
        fallback_to_example=fallback_to_example,
    )
    if not stance_path.is_file():
        return ""
    text = _substitute_names(
        stance_path.read_text(encoding="utf-8"),
        name=(cfg.name.strip() or cfg.slug.strip()),
        last_name=cfg.last_name,
        full_name=cfg.full_name,
    ).strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rstrip() + "..."


def extract_emotion_bullets(raw: str | None) -> dict[str, str]:
    """Parse strict `- `label`: description` lines from markdown without applying defaults."""
    parsed: dict[str, str] = {}
    for match in _EMOTION_BULLET_RE.finditer(raw or ""):
        label = match.group(1).strip().lower()
        desc = " ".join(match.group(2).split())
        if label and desc:
            parsed[label] = desc
    return parsed


def initial_emotions_map(*, shelf_dir: str | Path | None = None) -> dict[str, str]:
    """Return initial emotions mapping from `emotions.example.md` when present, else defaults."""
    ex_path = resolve_shelf_dir(shelf_dir) / example_shelf_filename(EMOTIONS_SHELF_FILENAME)
    if ex_path.is_file():
        parsed_ex = extract_emotion_bullets(ex_path.read_text(encoding="utf-8"))
        if parsed_ex and "neutral" in parsed_ex:
            return parsed_ex
    return dict(DEFAULT_EMOTION_DESCRIPTIONS)


def parse_emotions_shelf(
    text: str | None = None,
    *,
    shelf_dir: str | Path | None = None,
    fallback_to_example: bool = False,
) -> dict[str, str]:
    """Parse allowed emotion labels and one-line descriptions from `emotions.md`."""
    raw = text
    if raw is None:
        emo_path = resolve_shelf_file(
            EMOTIONS_SHELF_FILENAME,
            shelf_dir=shelf_dir,
            fallback_to_example=fallback_to_example,
        )
        if emo_path.is_file():
            raw = emo_path.read_text(encoding="utf-8")
        else:
            raw = ""
    parsed = extract_emotion_bullets(raw)
    if not parsed:
        return initial_emotions_map(shelf_dir=shelf_dir) if raw == "" else dict(DEFAULT_EMOTION_DESCRIPTIONS)
    return parsed


def _atomic_write_shelf_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def update_emotions_shelf(
    *,
    operation: str,
    label: str = "",
    description: str = "",
    content: str = "",
    rationale: str = "",
    source: str = "chat",
    shelf_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    changelog_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Autonomously update `data/shelf/emotions.md` with backup, audit feed, and changelog."""
    op = (operation or "").strip().lower()
    if op not in ("upsert_emotion", "remove_emotion", "replace_content"):
        raise ValueError(
            f"unsupported emotions.md operation {operation!r}; "
            "expected 'upsert_emotion', 'remove_emotion', or 'replace_content'"
        )
    clean_rationale = (rationale or "").strip()
    if not clean_rationale:
        raise ValueError("update_emotions requires a non-empty 'rationale'")

    s_dir = resolve_shelf_dir(shelf_dir)
    emo_path = s_dir / EMOTIONS_SHELF_FILENAME
    before_text = emo_path.read_text(encoding="utf-8") if emo_path.is_file() else ""

    if op == "replace_content":
        after_text = (content or "").rstrip() + "\n"
        new_map = extract_emotion_bullets(after_text)
        if not new_map or "neutral" not in new_map:
            raise ValueError(
                "emotions.md content must define bullet entries `- `label`: description` including `neutral`"
            )
    else:
        if before_text.strip():
            current_map = extract_emotion_bullets(before_text)
            if not current_map:
                raise ValueError(
                    "emotions.md has existing non-empty content with no valid `- `label`: description` entries; "
                    "repair via replace_content instead of overwriting"
                )
        else:
            current_map = initial_emotions_map(shelf_dir=s_dir)
        clean_label = (label or "").strip().lower()
        if not clean_label or not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,47}", clean_label):
            raise ValueError(f"invalid emotion label slug: {label!r}")
        if op == "upsert_emotion":
            clean_desc = " ".join((description or "").split())
            if not clean_desc:
                raise ValueError("upsert_emotion requires a non-empty one-line 'description'")
            current_map[clean_label] = clean_desc
        elif op == "remove_emotion":
            if clean_label == "neutral":
                raise PermissionError("cannot remove baseline 'neutral' emotion from emotions.md")
            if clean_label not in current_map:
                raise KeyError(f"emotion label {clean_label!r} not found in emotions.md")
            del current_map[clean_label]

        lines = [
            f"# Emotion Labels ({NAME_PLACEHOLDER}-Owned)",
            "",
            "Emit exactly one `<emotion>label | brief reasoning</emotion>` tag at the end of each reply (stripped before display). Adding a new lowercase slug here uses the `no portrait` placeholder until art exists.",
            "",
        ]
        for k, v in current_map.items():
            lines.append(f"- `{k}`: {v}")
        after_text = "\n".join(lines) + "\n"
        new_map = current_map

    tok_est = estimate_tokens(after_text)
    if tok_est > MAX_EMOTIONS_SHELF_TOKENS:
        raise ValueError(
            f"emotions.md exceeds short token discipline ({tok_est} > {MAX_EMOTIONS_SHELF_TOKENS} tokens)"
        )

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    cid = f"chg_{uuid.uuid4().hex[:12]}"

    b_root = Path(backups_dir) if backups_dir is not None else (get_data_dir() / "backups")
    backup_path_str = ""
    if emo_path.is_file():
        bdir = b_root / "shelf" / "emotions"
        bdir.mkdir(parents=True, exist_ok=True)
        bpath = bdir / f"{ts_dt.strftime('%Y%m%d_%H%M%SZ')}_{cid}.md"
        _atomic_write_shelf_text(bpath, before_text)
        backup_path_str = str(bpath)

    _atomic_write_shelf_text(emo_path, after_text)

    cdir = Path(changes_dir) if changes_dir is not None else (get_data_dir() / "changes")
    cdir.mkdir(parents=True, exist_ok=True)
    diff_lines = list(
        difflib.unified_diff(
            before_text.splitlines(),
            after_text.splitlines(),
            fromfile="data/shelf/emotions.md (before)",
            tofile="data/shelf/emotions.md (after)",
            lineterm="",
        )
    )
    change_record = {
        "change_id": cid,
        "block_id": "shelf:emotions",
        "target_path": "data/shelf/emotions.md",
        "operation": op,
        "payload": {"label": label, "description": description} if op != "replace_content" else {"tokens": tok_est},
        "rationale": clean_rationale,
        "source": str(source or "chat"),
        "timestamp_utc": ts_iso,
        "created_at": ts_dt.timestamp(),
        "before_json": before_text,
        "after_json": after_text,
        "backup_path": backup_path_str,
        "diff": {
            "action": op,
            "claim_id": label or "emotions.md",
            "after": f"{len(new_map)} emotion label(s); ~{tok_est} tok",
            "unified": "\n".join(diff_lines[:40]),
        },
        "evicted": None,
        "review_status": "unreviewed",
        "reviewed_at": None,
        "sofia_comment": "",
        "companion_response": "",
        "companion_decision": "",
        "history": [
            {
                "event": "applied_autonomously",
                "timestamp_utc": ts_iso,
                "source": str(source or "chat"),
                "rationale": clean_rationale,
            }
        ],
    }
    _atomic_write_shelf_text(
        cdir / f"{cid}.json",
        json.dumps(change_record, indent=2, ensure_ascii=False) + "\n",
    )
    try:
        from companion.memory.changelog import record_changelog_event, refresh_shelf_hash

        eff_cl = (
            Path(changelog_path)
            if changelog_path is not None
            else (Path(shelf_dir).parent / "changelog.json" if shelf_dir is not None else None)
        )
        clean_lbl = (label or "").strip().lower() if op != "replace_content" else ""
        cl_details: list[str] = [
            f"change_id: {cid}",
            f"via: {str(source or 'chat')}",
            f"operation: {op}",
        ]
        if clean_lbl:
            cl_details.append(f"label: {clean_lbl}")
        cl_details.append(f"rationale: {clean_rationale[:180]}")
        if backup_path_str:
            cl_details.append(f"backup: {Path(backup_path_str).name}")
        record_changelog_event(
            event_id=f"shelf:emotions:direct:{cid}",
            source="shelf_direct",
            title=f"data/shelf/emotions.md updated ({op}: {clean_lbl or 'full_content'})",
            details=cl_details,
            changelog_path=eff_cl,
            now_utc=ts_dt,
        )
        refresh_shelf_hash(
            EMOTIONS_SHELF_FILENAME,
            after_text,
            changelog_path=eff_cl,
        )
    except Exception:
        pass
    return {
        "status": "updated",
        "change_id": cid,
        "target_path": "data/shelf/emotions.md",
        "operation": op,
        "labels": list(new_map.keys()),
        "token_estimate": tok_est,
        "backup_path": backup_path_str,
    }


UPDATE_EMOTIONS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "update_emotions",
    "description": (
        "Update your own Tier 1 shelf file `data/shelf/emotions.md` (add or refine emotion "
        "labels and one-line descriptions, or remove custom labels). Backed up automatically, "
        "logged to Sofia's Recent Changes feed, and recorded in `data/changelog.json`. "
        "New custom labels use a `no portrait` placeholder until portrait art exists. Keep `emotions.md` concise."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "operation": {
                "type": "string",
                "enum": ["upsert_emotion", "remove_emotion"],
            },
            "label": {
                "type": "string",
                "description": "Lowercase emotion slug (e.g. 'wistful', 'amused').",
            },
            "description": {
                "type": "string",
                "description": "One-line description (required for upsert_emotion).",
            },
            "rationale": {
                "type": "string",
                "description": "Brief reason for updating emotions.md.",
            },
        },
        "required": ["operation", "label", "rationale"],
    },
}


def make_update_emotions_tool_handler(
    *,
    shelf_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    changelog_path: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        op = str(args.get("operation") or "").strip().lower()
        try:
            return update_emotions_shelf(
                operation=op,
                label=str(args.get("label") or ""),
                description=str(args.get("description") or ""),
                rationale=str(args.get("rationale") or ""),
                source="chat",
                shelf_dir=shelf_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                changelog_path=changelog_path,
                now_utc=now_fn() if now_fn is not None else None,
            )
        except (PermissionError, KeyError) as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "semantic_refusal"}
        except ValueError as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "validation"}

    return _handler
