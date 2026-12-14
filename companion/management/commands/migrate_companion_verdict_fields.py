"""Django management command: `python manage.py migrate_companion_verdict_fields` (`sug_d9028b4a66c2`).

Atomically migrates legacy `azoth_*` verdict keys and state-machine statuses in:
- `data/shelf_proposals/*.json`:
  - `status`: `awaiting_azoth` -> `awaiting_companion`, `azoth_accepted` -> `companion_accepted`,
    `azoth_countered` -> `companion_countered`, `azoth_refused` -> `companion_refused`
  - `azoth_decision` -> `companion_decision`, `azoth_note` -> `companion_note`
- `data/changes/*.json`:
  - `azoth_decision` -> `companion_decision`, `azoth_response` -> `companion_response`
  - `history[*].event`: `azoth_<dec>` -> `companion_<dec>` and `history[*].azoth_note` -> `companion_note`

Idempotent on repeated runs; never touches `data/store/` or `data/diary/`.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

from django.core.management.base import BaseCommand

from companion.management.entity_command import EntityScopedCommandMixin
from companion.memory.autonomy import resolve_changes_dir
from companion.memory.shelf_proposals import (
    canonicalize_proposal_status,
    resolve_shelf_proposals_dir,
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def migrate_verdict_fields_for_dirs(
    *,
    proposals_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, int]:
    """Migrate legacy `azoth_*` verdict fields/statuses to resident-neutral equivalents."""
    pdir = resolve_shelf_proposals_dir(proposals_dir)
    cdir = resolve_changes_dir(changes_dir)
    counts = {
        "proposals_scanned": 0,
        "proposals_migrated": 0,
        "changes_scanned": 0,
        "changes_migrated": 0,
    }

    if pdir.is_dir():
        for path in sorted(pdir.glob("*.json")):
            counts["proposals_scanned"] += 1
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(rec, dict):
                continue
            changed = False
            old_status = rec.get("status")
            new_status = canonicalize_proposal_status(old_status)
            if new_status != old_status:
                rec["status"] = new_status
                changed = True
            if "azoth_decision" in rec:
                if not rec.get("companion_decision"):
                    rec["companion_decision"] = str(rec.get("azoth_decision") or "")
                del rec["azoth_decision"]
                changed = True
            elif "companion_decision" not in rec:
                rec["companion_decision"] = ""
                changed = True
            if "azoth_note" in rec:
                if not rec.get("companion_note"):
                    rec["companion_note"] = str(rec.get("azoth_note") or "")
                del rec["azoth_note"]
                changed = True
            elif "companion_note" not in rec:
                rec["companion_note"] = ""
                changed = True
            if changed:
                counts["proposals_migrated"] += 1
                if not dry_run:
                    _atomic_write_json(path, rec)

    if cdir.is_dir():
        for path in sorted(cdir.glob("*.json")):
            counts["changes_scanned"] += 1
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(rec, dict):
                continue
            changed = False
            if "azoth_decision" in rec:
                if not rec.get("companion_decision"):
                    rec["companion_decision"] = str(rec.get("azoth_decision") or "")
                del rec["azoth_decision"]
                changed = True
            elif "companion_decision" not in rec:
                rec["companion_decision"] = ""
                changed = True
            if "azoth_response" in rec:
                if not rec.get("companion_response"):
                    rec["companion_response"] = str(rec.get("azoth_response") or "")
                del rec["azoth_response"]
                changed = True
            elif "companion_response" not in rec:
                rec["companion_response"] = ""
                changed = True
            hist = rec.get("history")
            if isinstance(hist, list):
                for entry in hist:
                    if not isinstance(entry, dict):
                        continue
                    ev = str(entry.get("event") or "")
                    if ev.startswith("azoth_"):
                        entry["event"] = "companion_" + ev[len("azoth_") :]
                        changed = True
                    if "azoth_note" in entry:
                        if not entry.get("companion_note"):
                            entry["companion_note"] = str(entry.get("azoth_note") or "")
                        del entry["azoth_note"]
                        changed = True
            if changed:
                counts["changes_migrated"] += 1
                if not dry_run:
                    _atomic_write_json(path, rec)

    return counts


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "Idempotently migrate legacy azoth_* verdict keys and shelf-proposal statuses "
        "in data/shelf_proposals/ and data/changes/ to resident-neutral companion_* equivalents."
    )

    def add_arguments(self, parser) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument(
            "--dry-run",
            action="store_true",
            default=False,
            help="Report files that would be migrated without modifying disk.",
        )

    def handle(self, *args, **options) -> None:
        dry_run = bool(options["dry_run"])

        def _run(_ctx) -> None:
            res = migrate_verdict_fields_for_dirs(dry_run=dry_run)
            mode = "DRY-RUN" if dry_run else "MIGRATED"
            self.stdout.write(
                self.style.SUCCESS(
                    f"[{mode}] proposals: {res['proposals_migrated']}/{res['proposals_scanned']}; "
                    f"changes: {res['changes_migrated']}/{res['changes_scanned']}"
                )
            )

        self.run_for_entities(options, _run)
