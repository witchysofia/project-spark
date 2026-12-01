"""Django management command: `python manage.py sync_changelog`."""

from __future__ import annotations

from django.core.management.base import BaseCommand

from companion.management.entity_command import EntityScopedCommandMixin
from companion.memory.changelog import sync_changelog


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "Sync data/changelog.json from real Git commits and non-secret config diffs "
        "(run at deploy time or after pulling/committing changes)."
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
            self.stdout.write(
                self.style.SUCCESS(
                    f"Changelog synced ({res['path']}): head={res['last_synced_sha'] or 'none'}, "
                    f"added={res['added_count']}, total={res['total_events']}"
                )
            )

        self.run_for_entities(options, _run)
