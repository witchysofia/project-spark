"""Django management command: `python manage.py migrate_cue_index_to_blocks`.

Copies cue entries from `data/shelf/cue_index.md` into each matching Tier 2 library
JSON block's top-level `"cues": [...]` field (`sug_2995c3eb9716` Part B), writing
out-of-band backups to `data/backups/<block>/` before mutating any block.

Safe by default:
- Skips blocks that already define `"cues"` unless `--overwrite` is passed.
- Never deletes `data/shelf/cue_index.md` (retains it as rollback/fallback).
- Supports `--dry-run`, `--entity <slug>`, `--all-entities`, and `--json`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import uuid
from pathlib import Path
from typing import Any

from django.core.management.base import BaseCommand

from companion.config import get_data_dir
from companion.management.entity_command import EntityScopedCommandMixin
from companion.memory.library import (
    list_library_blocks_safe,
    parse_library_block,
    resolve_library_dir,
)
from companion.memory.router import load_cue_index
from companion.memory.shelf import resolve_shelf_dir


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


def migrate_cue_index_to_blocks(
    *,
    shelf_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    dry_run: bool = False,
    overwrite: bool = False,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Migrate cue arrays from `cue_index.md` into per-block JSON `"cues"` fields."""
    now_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=dt.timezone.utc)
    ts_stamp = now_dt.strftime("%Y%m%d_%H%M%SZ")

    s_dir = resolve_shelf_dir(shelf_dir)
    lib_dir = resolve_library_dir(library_dir)
    b_root = Path(backups_dir) if backups_dir is not None else (lib_dir.parent / "backups")

    cue_entries = load_cue_index(shelf_dir=s_dir)
    md_by_id = {e.id: e for e in cue_entries}
    blocks, failed_blocks = list_library_blocks_safe(library_dir=lib_dir, include_people=True)
    blocks_by_id = {b.id: b for b in blocks}

    migrated: list[str] = []
    skipped_already_set: list[str] = []
    unconfigured: list[str] = []
    orphan_entries: list[str] = sorted(bid for bid in md_by_id if bid not in blocks_by_id)

    for blk in blocks:
        if blk.cues is not None and not overwrite:
            skipped_already_set.append(blk.id)
            continue
        entry = md_by_id.get(blk.id)
        if entry is None:
            unconfigured.append(blk.id)
            continue

        raw_dict = blk.to_dict()
        raw_dict["cues"] = list(entry.cues)
        validated = parse_library_block(raw_dict, path=blk.path)
        after_json = json.dumps(validated.to_dict(), indent=2, ensure_ascii=False) + "\n"

        if not dry_run and blk.path is not None and blk.path.is_file():
            bdir = b_root / blk.id.replace("/", "_")
            bdir.mkdir(parents=True, exist_ok=True)
            backup_path = bdir / f"{ts_stamp}_cue_migration_{uuid.uuid4().hex[:8]}.json"
            _atomic_write_text(backup_path, blk.path.read_text(encoding="utf-8"))
            _atomic_write_text(blk.path, after_json)

        migrated.append(blk.id)

    return {
        "dry_run": bool(dry_run),
        "overwrite": bool(overwrite),
        "cue_index_entries": len(cue_entries),
        "migrated_blocks": sorted(migrated),
        "skipped_already_set": sorted(skipped_already_set),
        "unconfigured_blocks": sorted(unconfigured),
        "orphan_cue_entries": orphan_entries,
        "failed_blocks": failed_blocks,
    }


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "Copy cue lists from data/shelf/cue_index.md into per-block JSON 'cues' fields "
        "in data/library/ with automatic out-of-band backups."
    )

    def add_arguments(self, parser: Any) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument(
            "--shelf-dir",
            default=None,
            help="Optional path to data/shelf/ directory.",
        )
        parser.add_argument(
            "--library-dir",
            default=None,
            help="Optional path to data/library/ directory.",
        )
        parser.add_argument(
            "--backups-dir",
            default=None,
            help="Optional path to data/backups/ directory.",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Preview which blocks would receive JSON 'cues' without writing.",
        )
        parser.add_argument(
            "--overwrite",
            action="store_true",
            help="Overwrite existing per-block JSON 'cues' fields from cue_index.md.",
        )
        parser.add_argument(
            "--json",
            action="store_true",
            dest="as_json",
            help="Output migration report as JSON.",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        def _run(_ctx: Any) -> None:
            data_dir = get_data_dir()
            s_dir = Path(options["shelf_dir"]) if options.get("shelf_dir") else (data_dir / "shelf")
            l_dir = Path(options["library_dir"]) if options.get("library_dir") else (data_dir / "library")
            b_dir = Path(options["backups_dir"]) if options.get("backups_dir") else (data_dir / "backups")

            rep = migrate_cue_index_to_blocks(
                shelf_dir=s_dir,
                library_dir=l_dir,
                backups_dir=b_dir,
                dry_run=bool(options.get("dry_run", False)),
                overwrite=bool(options.get("overwrite", False)),
            )
            if options.get("as_json"):
                self.stdout.write(json.dumps(rep, indent=2, ensure_ascii=False))
                return

            mode_label = "DRY RUN" if rep["dry_run"] else "APPLIED"
            self.stdout.write(
                self.style.SUCCESS(
                    f"migrate_cue_index_to_blocks ({mode_label}):\n"
                    f"  - migrated_blocks ({len(rep['migrated_blocks'])}): "
                    f"{', '.join(rep['migrated_blocks']) or 'none'}\n"
                    f"  - skipped_already_set ({len(rep['skipped_already_set'])}): "
                    f"{', '.join(rep['skipped_already_set']) or 'none'}\n"
                    f"  - unconfigured_blocks ({len(rep['unconfigured_blocks'])}): "
                    f"{', '.join(rep['unconfigured_blocks']) or 'none'}\n"
                    f"  - orphan_cue_entries ({len(rep['orphan_cue_entries'])}): "
                    f"{', '.join(rep['orphan_cue_entries']) or 'none'}"
                )
            )

        if options.get("library_dir") or options.get("shelf_dir"):
            _run(None)
        else:
            self.run_for_entities(options, _run)
