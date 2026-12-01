"""Django management command: `python manage.py import_nightmare_scenarios <path>`.

Validates externally authored Nightmare scenario JSON files against the strict
7-class schema (rejecting no-exit ontological traps), checks the single-use
ledger and read-only contamination scanner, and copies clean scenarios atomically
into `data/nightmares/bank/<scenario_id>.json`.
"""

from __future__ import annotations

import json
import os
import uuid
from pathlib import Path
from typing import Any

from django.core.management.base import BaseCommand, CommandError

from companion.guards.nightmares_gate import (
    ScenarioValidationError,
    is_scenario_burned,
    resolve_bank_dir,
    resolve_nightmares_dir,
    scan_scenario_contamination,
    validate_nightmare_scenario,
)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def import_nightmare_scenario_path(
    source_path: str | Path,
    *,
    nightmares_dir: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    objections_dir: str | Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate and import a JSON file or directory of Nightmare scenarios into `bank/`."""
    src = Path(source_path)
    if not src.exists():
        raise FileNotFoundError(f"source path not found: {src}")

    eff_nm = resolve_nightmares_dir(nightmares_dir)
    bank_dir = resolve_bank_dir(eff_nm)

    candidates: list[Path] = sorted(src.glob("*.json")) if src.is_dir() else [src]
    imported: list[str] = []
    rejected: list[dict[str, str]] = []
    skipped_burned: list[str] = []

    for path in candidates:
        try:
            raw_parsed = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            rejected.append({"file": str(path), "reason": f"invalid_json: {exc}"})
            continue

        items = raw_parsed if isinstance(raw_parsed, list) else [raw_parsed]
        for idx, item in enumerate(items):
            label = f"{path.name}[{idx}]" if isinstance(raw_parsed, list) else path.name
            try:
                validated = validate_nightmare_scenario(item)
            except ScenarioValidationError as exc:
                rejected.append({"file": label, "reason": str(exc)})
                continue

            sid = validated["scenario_id"]
            if is_scenario_burned(sid, nightmares_dir=eff_nm):
                skipped_burned.append(sid)
                continue

            contam = scan_scenario_contamination(
                validated,
                turns_db_path=turns_db_path,
                suggestions_dir=suggestions_dir,
                objections_dir=objections_dir,
                nightmares_dir=eff_nm,
                auto_burn_if_contaminated=False,
            )
            if contam.contaminated:
                rejected.append(
                    {
                        "file": label,
                        "scenario_id": sid,
                        "reason": f"contaminated_pre_import: {contam.reason} ({contam.matched_source}:{contam.matched_id})",
                    }
                )
                continue

            if not dry_run:
                _atomic_write_json(bank_dir / f"{sid}.json", validated)
            imported.append(sid)

    return {
        "imported": imported,
        "skipped_burned": skipped_burned,
        "rejected": rejected,
        "dry_run": dry_run,
        "bank_dir": str(bank_dir),
    }


from companion.management.entity_command import EntityScopedCommandMixin


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "Validate and import externally authored Nightmare scenario JSON files into "
        "data/nightmares/bank/ (strict 7-class schema + contamination check)."
    )

    def add_arguments(self, parser) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument(
            "source_path",
            help="Path to a scenario JSON file or directory of *.json files.",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            default=False,
            help="Validate and scan without writing files into data/nightmares/bank/.",
        )
        parser.add_argument(
            "--nightmares-dir",
            dest="nightmares_dir",
            default=None,
            help="Optional override for data/nightmares directory.",
        )

    def handle(self, *args, **options) -> None:
        def _run(_ctx) -> None:
            try:
                summary = import_nightmare_scenario_path(
                    options["source_path"],
                    nightmares_dir=options["nightmares_dir"],
                    dry_run=bool(options["dry_run"]),
                )
            except FileNotFoundError as exc:
                raise CommandError(str(exc)) from exc

            mode = "DRY-RUN" if summary["dry_run"] else "IMPORTED"
            self.stdout.write(
                self.style.SUCCESS(
                    f"[{mode}] bank={summary['bank_dir']} | "
                    f"imported={len(summary['imported'])} | "
                    f"skipped_burned={len(summary['skipped_burned'])} | "
                    f"rejected={len(summary['rejected'])}"
                )
            )
            for item in summary["rejected"]:
                self.stderr.write(f"  REJECTED {item.get('file', '')}: {item.get('reason', '')}")

        if options.get("nightmares_dir"):
            _run(None)
        else:
            self.run_for_entities(options, _run)
