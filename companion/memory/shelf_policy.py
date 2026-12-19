"""Per-(entity, file) Shelf Write Policy Table (`sug_f6dd1d51a0ca`).

Authoritative specification (settled across Rounds 1–4 + Azoth's Implementation Delta
`rev_ae7bbee9` + Sofia's acceptance `rev_508874b4`):
- Composite `(entity, file)` key with ZERO defaults and ZERO inheritance/override layer.
  Every live shelf file (plus active `cue_index.md`) for every entity must have an explicit
  row; no row may be invented for files not on disk (e.g. Azoth has no `format.md`).
- Row schema: `{entity, file, governing_description, failure_mode, mode, reject_window_h?}`.
  - `governing_description`: prose only (NEVER branched on by code).
  - `mode`: closed enum (`none | reverse_only | draft_approval | soft_approval | direct`).
  - `failure_mode`: closed 3-value ordered enum (`loud | silent | erosion`).
  - `scrutiny = f(failure_mode)` is ALWAYS derived in code (`loud -> standard`,
    `silent -> high`, `erosion -> highest`) and NEVER hand-typed in JSON.
  - `reject_window_h`: required positive integer when `mode == "soft_approval"`.
- Fail-closed bidirectional validation against disk + resolved loaded shelf set +
  1-release migration consistency check against `format_shelf_enabled` and
  `tryouts_draft_enabled` in `companion.json`.
- Shared house-level clustering summary across all residents' draft & proposal logs.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.config import get_base_dir, load_companion_config
from companion.entities import (
    get_active_entity,
    is_multi_entity_mode,
    list_entities,
)
from companion.memory.shelf import (
    CUE_INDEX_FILENAME,
    FORMAT_SHELF_FILENAME,
    TRYOUTS_SHELF_FILENAME,
    active_shelf_filenames,
    resolve_shelf_dir,
)

FORMAT_DISCORD_SHELF_FILENAME = "format_discord.md"

SHELF_POLICY_FILENAME = "shelf_policy.json"

VALID_POLICY_MODES: frozenset[str] = frozenset(
    {"none", "reverse_only", "draft_approval", "soft_approval", "direct"}
)
VALID_FAILURE_MODES: tuple[str, ...] = ("loud", "silent", "erosion")
FAILURE_MODE_TO_SCRUTINY: dict[str, str] = {
    "loud": "standard",
    "silent": "high",
    "erosion": "highest",
}
_DEFAULT_SINGLE_ENTITY_KEY = "default"


class ShelfPolicyError(ValueError):
    """Fail-closed error raised on invalid, incomplete, or inconsistent shelf policy."""


def derive_scrutiny(failure_mode: str) -> str:
    """Derive review scrutiny strictly from `failure_mode` (never hand-typed in JSON)."""
    clean = str(failure_mode or "").strip().lower()
    if clean not in FAILURE_MODE_TO_SCRUTINY:
        raise ShelfPolicyError(
            f"unknown shelf policy failure_mode {failure_mode!r}; "
            f"expected one of {list(VALID_FAILURE_MODES)}"
        )
    return FAILURE_MODE_TO_SCRUTINY[clean]


@dataclass(frozen=True)
class ShelfPolicyRow:
    entity: str
    filename: str
    governing_description: str
    failure_mode: str
    mode: str
    reject_window_h: int | None = None

    @property
    def scrutiny(self) -> str:
        return derive_scrutiny(self.failure_mode)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "entity": self.entity,
            "file": self.filename,
            "governing_description": self.governing_description,
            "failure_mode": self.failure_mode,
            "scrutiny": self.scrutiny,
            "mode": self.mode,
        }
        if self.reject_window_h is not None:
            out["reject_window_h"] = self.reject_window_h
        return out


def resolve_shelf_policy_path(policy_path: str | Path | None = None) -> Path:
    if policy_path is not None:
        return Path(policy_path)
    try:
        from django.conf import settings

        if settings.configured and hasattr(settings, "COMPANION_CONFIG_DIR"):
            return Path(settings.COMPANION_CONFIG_DIR) / SHELF_POLICY_FILENAME
    except ImportError:
        pass
    return get_base_dir() / "config" / SHELF_POLICY_FILENAME


def resolve_active_entity_key(entity_slug: str | None = None) -> str:
    clean = str(entity_slug or "").strip().lower()
    if clean:
        return clean
    ent = get_active_entity()
    if ent is not None and ent.slug:
        return ent.slug.strip().lower()
    return _DEFAULT_SINGLE_ENTITY_KEY


def parse_shelf_policy_rows(raw: Any) -> dict[tuple[str, str], ShelfPolicyRow]:
    """Parse and strictly validate raw JSON object into `(entity, filename) -> ShelfPolicyRow`."""
    if not isinstance(raw, dict):
        raise ShelfPolicyError("shelf_policy.json root must be a JSON object")
    rows_raw = raw.get("rows")
    if not isinstance(rows_raw, list) or not rows_raw:
        raise ShelfPolicyError("shelf_policy.json requires a non-empty 'rows' array")

    table: dict[tuple[str, str], ShelfPolicyRow] = {}
    for idx, entry in enumerate(rows_raw):
        if not isinstance(entry, dict):
            raise ShelfPolicyError(f"shelf_policy row #{idx} must be an object")
        if "scrutiny" in entry:
            raise ShelfPolicyError(
                f"shelf_policy row #{idx} must NOT hand-type 'scrutiny'; "
                "scrutiny is derived in code from 'failure_mode'"
            )
        entity = str(entry.get("entity") or "").strip().lower()
        filename = str(entry.get("file") or "").strip()
        governs = str(
            entry.get("governing_description") or entry.get("governs") or ""
        ).strip()
        failure_mode = str(entry.get("failure_mode") or "").strip().lower()
        mode = str(entry.get("mode") or "").strip().lower()

        if not entity:
            raise ShelfPolicyError(f"shelf_policy row #{idx} missing required 'entity'")
        if not filename or "/" in filename or "\\" in filename or not filename.endswith(".md"):
            raise ShelfPolicyError(
                f"shelf_policy row #{idx} has invalid shelf filename {filename!r}"
            )
        if not governs:
            raise ShelfPolicyError(
                f"shelf_policy row ({entity}, {filename}) requires non-empty 'governing_description'"
            )
        # Validate failure_mode via derive_scrutiny (fails closed on unknown values).
        derive_scrutiny(failure_mode)
        if mode not in VALID_POLICY_MODES:
            raise ShelfPolicyError(
                f"shelf_policy row ({entity}, {filename}) has unknown mode {mode!r}; "
                f"expected one of {sorted(VALID_POLICY_MODES)}"
            )

        raw_window = entry.get("reject_window_h")
        reject_window_h: int | None = None
        if raw_window is not None:
            if isinstance(raw_window, bool) or not isinstance(raw_window, int) or raw_window <= 0:
                raise ShelfPolicyError(
                    f"shelf_policy row ({entity}, {filename}) 'reject_window_h' must be a positive integer"
                )
            reject_window_h = raw_window

        if mode == "soft_approval" and (reject_window_h is None or reject_window_h <= 0):
            raise ShelfPolicyError(
                f"shelf_policy row ({entity}, {filename}) uses mode='soft_approval' "
                "which requires positive integer 'reject_window_h'"
            )

        key = (entity, filename)
        if key in table:
            raise ShelfPolicyError(f"duplicate shelf_policy row for ({entity}, {filename})")
        table[key] = ShelfPolicyRow(
            entity=entity,
            filename=filename,
            governing_description=governs,
            failure_mode=failure_mode,
            mode=mode,
            reject_window_h=reject_window_h,
        )
    return table


def load_shelf_policy_table(
    policy_path: str | Path | None = None,
    *,
    required: bool = False,
) -> dict[tuple[str, str], ShelfPolicyRow] | None:
    """Load `config/shelf_policy.json`.

    Returns `None` when the file is absent and `required=False` (isolated spark tests);
    otherwise parses strictly and fails closed on any schema/enum violation.
    """
    path = resolve_shelf_policy_path(policy_path)
    if not path.is_file():
        if required:
            raise ShelfPolicyError(f"required shelf policy file not found: {path}")
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ShelfPolicyError(f"failed to read/parse {path}: {exc}") from exc
    return parse_shelf_policy_rows(raw)


def get_shelf_file_policy(
    filename: str,
    *,
    entity_slug: str | None = None,
    policy_path: str | Path | None = None,
) -> ShelfPolicyRow | None:
    """Look up `(entity, filename)` in `shelf_policy.json`.

    Returns `None` ONLY if no `shelf_policy.json` file exists. When the file exists,
    a missing `(entity, filename)` row fails closed with `ShelfPolicyError`.
    """
    table = load_shelf_policy_table(policy_path=policy_path, required=False)
    if table is None:
        return None
    ent = resolve_active_entity_key(entity_slug)
    clean_file = Path(str(filename or "").strip().replace("\\", "/")).name
    row = table.get((ent, clean_file))
    if row is None:
        raise ShelfPolicyError(
            f"no shelf policy row defined for ({ent!r}, {clean_file!r}) — "
            "fail-closed (no defaults or inheritance)"
        )
    return row


def validate_shelf_policy_for_entity(
    *,
    entity_slug: str,
    shelf_dir: Path,
    companion_cfg: Any,
    policy_table: dict[tuple[str, str], ShelfPolicyRow],
) -> list[str]:
    """Validate bidirectional coverage & 1-release migration consistency for one entity."""
    ent = entity_slug.strip().lower()
    errors: list[str] = []

    format_enabled = bool(getattr(companion_cfg, "format_shelf_enabled", False))
    tryouts_draft_enabled = bool(getattr(companion_cfg, "tryouts_draft_enabled", False))

    loaded_set = set(active_shelf_filenames(include_format=format_enabled))
    disk_md_files: set[str] = set()
    if shelf_dir.is_dir():
        for p in shelf_dir.iterdir():
            if p.is_file() and p.name.endswith(".md") and not p.name.endswith(".example.md"):
                disk_md_files.add(p.name)

    allowed_policy_files = set(loaded_set)
    if CUE_INDEX_FILENAME in disk_md_files:
        allowed_policy_files.add(CUE_INDEX_FILENAME)
    if FORMAT_DISCORD_SHELF_FILENAME in disk_md_files:
        allowed_policy_files.add(FORMAT_DISCORD_SHELF_FILENAME)

    entity_rows = {
        fname: row for (e_key, fname), row in policy_table.items() if e_key == ent
    }

    # Direction 1: every live shelf file on disk MUST have a policy row.
    for fname in sorted(disk_md_files):
        if fname not in entity_rows:
            errors.append(
                f"shelf_policy missing row for live file ({ent}, {fname})"
            )

    # Direction 2: every policy row MUST exist on disk AND belong to loaded shelf (or cue_index.md).
    for fname in sorted(entity_rows):
        if fname not in disk_md_files:
            errors.append(
                f"shelf_policy declares ({ent}, {fname}) but {shelf_dir / fname} does not exist on disk"
            )
        elif fname not in allowed_policy_files:
            errors.append(
                f"shelf_policy declares ({ent}, {fname}) which is not in {ent}'s resolved active shelf set"
            )

    # 1-release migration invariant: companion.json booleans MUST agree with policy rows.
    fmt_row = entity_rows.get(FORMAT_SHELF_FILENAME)
    if format_enabled:
        if fmt_row is None or fmt_row.mode != "draft_approval":
            errors.append(
                f"migration mismatch for ({ent}, {FORMAT_SHELF_FILENAME}): "
                f"companion.json has format_shelf_enabled=true, expected policy mode='draft_approval' "
                f"(got {fmt_row.mode if fmt_row else 'missing'})"
            )
    else:
        if fmt_row is not None and fmt_row.mode == "draft_approval":
            errors.append(
                f"migration mismatch for ({ent}, {FORMAT_SHELF_FILENAME}): "
                "companion.json has format_shelf_enabled=false, cannot set policy mode='draft_approval'"
            )

    tryouts_row = entity_rows.get(TRYOUTS_SHELF_FILENAME)
    if tryouts_draft_enabled:
        if tryouts_row is None or tryouts_row.mode != "draft_approval":
            errors.append(
                f"migration mismatch for ({ent}, {TRYOUTS_SHELF_FILENAME}): "
                f"companion.json has tryouts_draft_enabled=true, expected policy mode='draft_approval' "
                f"(got {tryouts_row.mode if tryouts_row else 'missing'})"
            )
    else:
        if tryouts_row is not None and tryouts_row.mode == "draft_approval":
            errors.append(
                f"migration mismatch for ({ent}, {TRYOUTS_SHELF_FILENAME}): "
                "companion.json has tryouts_draft_enabled=false, cannot set policy mode='draft_approval'"
            )

    return errors


def validate_all_live_shelf_policies(
    *,
    policy_path: str | Path | None = None,
    base_dir: str | Path | None = None,
) -> list[str]:
    """Validate `config/shelf_policy.json` across all live entities if present."""
    eff_path = (
        Path(policy_path)
        if policy_path is not None
        else (Path(base_dir) / "config" / SHELF_POLICY_FILENAME if base_dir is not None else resolve_shelf_policy_path())
    )
    if not eff_path.is_file():
        return []
    try:
        table = load_shelf_policy_table(policy_path=eff_path, required=True)
    except ShelfPolicyError as exc:
        return [str(exc)]
    assert table is not None

    errors: list[str] = []
    if is_multi_entity_mode(base_dir=base_dir):
        entities = [e for e in list_entities(base_dir=base_dir) if e.enabled]
        known_slugs = {e.slug.lower() for e in entities}
        for e_key, fname in sorted(table):
            if e_key not in known_slugs:
                errors.append(
                    f"shelf_policy declares unknown/disabled entity ({e_key}, {fname})"
                )
        for ent in entities:
            cfg = load_companion_config(ent.config_dir / "companion.json")
            errors.extend(
                validate_shelf_policy_for_entity(
                    entity_slug=ent.slug,
                    shelf_dir=ent.data_dir / "shelf",
                    companion_cfg=cfg,
                    policy_table=table,
                )
            )
    else:
        cfg = load_companion_config()
        s_dir = resolve_shelf_dir()
        errors.extend(
            validate_shelf_policy_for_entity(
                entity_slug=_DEFAULT_SINGLE_ENTITY_KEY,
                shelf_dir=s_dir,
                companion_cfg=cfg,
                policy_table=table,
            )
        )
    return errors


def list_entity_shelf_policy_rows(
    *,
    entity_slug: str | None = None,
    policy_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return ordered shelf policy rows (with code-derived `scrutiny`) for UI display."""
    table = load_shelf_policy_table(policy_path=policy_path, required=False)
    if table is None:
        return []
    ent = resolve_active_entity_key(entity_slug)
    rows = [
        row.to_dict()
        for (e_key, _fname), row in sorted(table.items(), key=lambda kv: kv[0][1])
        if e_key == ent
    ]
    return rows


def summarize_shared_shelf_draft_clustering(
    *,
    base_dir: str | Path | None = None,
    policy_path: str | Path | None = None,
) -> dict[str, Any]:
    """Shared clustering instrument across ALL residents' shelf drafts & proposals (`sug_f6dd1d51a0ca`)."""
    table = load_shelf_policy_table(policy_path=policy_path, required=False) or {}
    targets: list[tuple[str, Path, Path]] = []
    if is_multi_entity_mode(base_dir=base_dir):
        for ent in list_entities(base_dir=base_dir):
            if ent.enabled:
                targets.append((ent.slug.lower(), ent.data_dir / "drafts", ent.data_dir / "shelf_proposals"))
    else:
        data_root = Path(base_dir) / "data" if base_dir is not None else resolve_shelf_dir().parent
        targets.append((_DEFAULT_SINGLE_ENTITY_KEY, data_root / "drafts", data_root / "shelf_proposals"))

    by_entity_file: list[dict[str, Any]] = []
    totals_by_file: dict[str, int] = {}
    totals_by_scrutiny: dict[str, int] = {"standard": 0, "high": 0, "highest": 0, "unclassified": 0}

    for ent_slug, drafts_dir, proposals_dir in targets:
        counts: dict[str, dict[str, int]] = {}
        if drafts_dir.is_dir():
            for fp in sorted(drafts_dir.glob("*.json")):
                try:
                    d = json.loads(fp.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                tpath = str(d.get("target_path") or "").replace("\\", "/")
                if not tpath.startswith("data/shelf/"):
                    continue
                fname = Path(tpath).name
                bucket = counts.setdefault(fname, {"drafts": 0, "proposals": 0, "pending": 0})
                bucket["drafts"] += 1
                if str(d.get("status") or "") == "pending":
                    bucket["pending"] += 1
        if proposals_dir.is_dir():
            for fp in sorted(proposals_dir.glob("*.json")):
                try:
                    p = json.loads(fp.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                fname = str(p.get("filename") or "").strip()
                if not fname:
                    continue
                bucket = counts.setdefault(fname, {"drafts": 0, "proposals": 0, "pending": 0})
                bucket["proposals"] += 1
                if str(p.get("status") or "") not in ("applied", "withdrawn"):
                    bucket["pending"] += 1

        for fname, c in sorted(counts.items()):
            row = table.get((ent_slug, fname))
            scrutiny = row.scrutiny if row is not None else "unclassified"
            total_events = c["drafts"] + c["proposals"]
            totals_by_file[fname] = totals_by_file.get(fname, 0) + total_events
            totals_by_scrutiny[scrutiny] = totals_by_scrutiny.get(scrutiny, 0) + total_events
            by_entity_file.append(
                {
                    "entity": ent_slug,
                    "file": fname,
                    "failure_mode": row.failure_mode if row is not None else "",
                    "scrutiny": scrutiny,
                    "mode": row.mode if row is not None else "",
                    "draft_count": c["drafts"],
                    "proposal_count": c["proposals"],
                    "pending_count": c["pending"],
                    "total_events": total_events,
                }
            )

    return {
        "entities": [t[0] for t in targets],
        "rows": by_entity_file,
        "totals_by_file": totals_by_file,
        "totals_by_scrutiny": totals_by_scrutiny,
    }
