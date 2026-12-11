"""Django management command: `python manage.py check_vector_consistency`.

Audits active `library_pointer`, `mistake_pointer`, and `belief_pointer` rows in
`data/db/memory_vectors.sqlite` against canonical disk Tier 2 JSON files in
`data/library/` (`2.1B`), and reports disk-vs-vector coverage gaps. Gracefully
no-ops with exit code 0 when `memory_vectors.sqlite` does not yet exist on disk.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any

from django.core.management.base import BaseCommand

from companion.config import get_data_dir
from companion.management.entity_command import EntityScopedCommandMixin
from companion.memory.pointer_audit import verify_ltm_pointer_consistency


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "Audit LTM library_pointer, mistake_pointer, and belief_pointer rows in "
        "memory_vectors.sqlite against canonical disk JSON blocks in data/library/ "
        "(graceful no-op if DB absent)."
    )

    def add_arguments(self, parser: Any) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument(
            "--vectors-db",
            default=None,
            help="Optional path to memory_vectors.sqlite (defaults to data/db/memory_vectors.sqlite).",
        )
        parser.add_argument(
            "--library-dir",
            default=None,
            help="Optional path to data/library/ directory.",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Report orphans and drifted pointers without mutating memory_vectors.sqlite.",
        )
        parser.add_argument(
            "--json",
            action="store_true",
            dest="as_json",
            help="Output the PointerConsistencyReport as JSON.",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        def _run(_ctx: Any) -> None:
            raw_db = options.get("vectors_db")
            db_path = Path(raw_db) if raw_db else (get_data_dir() / "db" / "memory_vectors.sqlite")
            library_dir = options.get("library_dir")
            dry_run = bool(options.get("dry_run", False))
            as_json = bool(options.get("as_json", False))

            if not db_path.is_file():
                report = verify_ltm_pointer_consistency(
                    None,
                    library_dir=library_dir,
                    dry_run=dry_run,
                )
            else:
                con = sqlite3.connect(str(db_path), isolation_level=None, timeout=30.0)
                try:
                    con.execute("PRAGMA busy_timeout=5000")
                    report = verify_ltm_pointer_consistency(
                        con,
                        library_dir=library_dir,
                        dry_run=dry_run,
                    )
                finally:
                    con.close()

            if as_json:
                self.stdout.write(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
                return

            if not report.vectors_db_present:
                self.stdout.write(
                    f"check_vector_consistency: no-op ({db_path} not present / uninitialized yet)."
                )
                return

            unindexed_summary = (
                ", ".join(report.unindexed_blocks) if report.unindexed_blocks else "none"
            )
            self.stdout.write(
                self.style.SUCCESS(
                    "check_vector_consistency complete:\n"
                    f"  - disk_active_claims: {report.disk_active_claims}\n"
                    f"  - checked: {report.checked_count}\n"
                    f"  - healthy: {report.healthy_count}\n"
                    f"  - missing_claims: {report.missing_claims_count}\n"
                    f"  - unindexed_blocks: {unindexed_summary}\n"
                    f"  - orphans_archived: {len(report.orphans_archived)}\n"
                    f"  - drifted_flagged: {len(report.drifted_flagged)}\n"
                    f"  - reembedded: {len(report.reembedded_ids)}"
                )
            )

        if options.get("vectors_db"):
            _run(None)
        else:
            self.run_for_entities(options, _run)
