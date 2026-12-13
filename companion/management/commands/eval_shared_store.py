"""Host-only CLI evaluation query for the Shared Resident Store (`sug_166dd1715713`)."""

from __future__ import annotations

import json

from django.core.management.base import BaseCommand

from companion.memory.shared_store import evaluate_shared_store


class Command(BaseCommand):
    help = (
        "Host-only evaluation query for the Shared Resident Store v1 "
        "(data/store/entries.sqlite): entry counts, start_at, and elapsed interval."
    )

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--json",
            action="store_true",
            dest="as_json",
            help="Emit raw JSON output.",
        )

    def handle(self, *args, **options) -> None:
        report = evaluate_shared_store()
        if options.get("as_json"):
            self.stdout.write(json.dumps(report, indent=2, ensure_ascii=False))
            return
        self.stdout.write(
            f"Shared Resident Store Evaluation\n"
            f"  enabled: {report['enabled']}\n"
            f"  enabled_since_utc: {report['enabled_since_utc']}\n"
            f"  db_exists: {report['db_exists']}\n"
            f"  total_entries: {report['total_entries']}\n"
            f"  by_author: {report['by_author']}\n"
            f"  by_lane: {report['by_lane']}\n"
            f"  azoth_by_lane: {report['azoth_by_lane']}\n"
            f"  azoth_floor_15_met: {report['azoth_floor_15_met']} ({report['azoth_entry_count']}/15)\n"
            f"  window_start_utc: {report['window_start_utc']}\n"
            f"  first_entry_utc: {report['first_entry_utc']}\n"
            f"  window_end_utc: {report['window_end_utc']}\n"
            f"  elapsed_days: {report['elapsed_days']}\n"
            f"  tainted_entries: {report['tainted_entries']}\n"
            f"  seen_ids_capture_errors: {report['seen_ids_capture_errors']}"
        )
