"""Django management command: `python manage.py sync_changelog`."""

from __future__ import annotations

from django.core.management.base import BaseCommand

from companion.guards.db import open_turns_db
from companion.management.entity_command import EntityScopedCommandMixin
from companion.memory.changelog import mark_changelog_events_seen, sync_changelog


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "Sync data/changelog.json from real Git commits, non-secret config diffs, "
        "shelf hash drift checks, and historical shelf:emotions backfill."
    )

    def add_arguments(self, parser) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument(
            "--baseline-sha",
            dest="baseline_sha",
            default=None,
            help="Optional Git commit SHA to start syncing from on initial setup.",
        )

    def handle(self, *args, **options) -> None:
        def _run(_ctx) -> None:
            res = sync_changelog(baseline_sha=options["baseline_sha"])
            backfilled_ids = list(res.get("backfilled_ids") or [])
            if backfilled_ids:
                con = open_turns_db()
                try:
                    mark_changelog_events_seen(con, backfilled_ids)
                finally:
                    con.close()
            bf_part = (
                f", backfilled={len(backfilled_ids)} (marked seen)"
                if backfilled_ids
                else ""
            )
            self.stdout.write(
                self.style.SUCCESS(
                    f"Changelog synced ({res['path']}): head={res['last_synced_sha'] or 'none'}, "
                    f"added={res['added_count']}{bf_part}, total={res['total_events']}"
                )
            )

        self.run_for_entities(options, _run)
