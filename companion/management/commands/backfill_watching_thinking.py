"""Django management command: `python manage.py backfill_watching_thinking`."""

from __future__ import annotations

from django.core.management.base import BaseCommand

from companion.management.entity_command import EntityScopedCommandMixin
from companion.memory.thinking_store import backfill_watching_thinking_from_logs


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "Backfill permanently pinned native thinking traces under "
        "data/thinking/watching/<entry_id>/<turn_id>.json for existing watching_log / "
        "watching_archive entries using verified companion.jsonl youtube events."
    )

    def add_arguments(self, parser) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument(
            "--dry-run",
            action="store_true",
            default=False,
            help="Inspect matched watching thinking traces without writing any files.",
        )

    def handle(self, *args, **options) -> None:
        dry_run = bool(options.get("dry_run", False))

        def _run(ctx) -> None:
            slug_label = f"[{ctx.slug}] " if ctx is not None else ""
            res = backfill_watching_thinking_from_logs(dry_run=dry_run)
            mode_tag = "DRY-RUN" if dry_run else "APPLIED"
            self.stdout.write(
                self.style.SUCCESS(
                    f"{slug_label}backfill_watching_thinking ({mode_tag}): "
                    f"entries={res['total_watching_entries']}, "
                    f"matched_entries={res['matched_entries']}, "
                    f"pinned={res['pinned_count']}, "
                    f"already_pinned={res['already_pinned_count']}, "
                    f"skipped_missing_ephemeral={res['skipped_missing_ephemeral']}"
                )
            )
            if res["unmatched_entry_ids"]:
                self.stdout.write(
                    self.style.WARNING(
                        f"{slug_label}Unmatched watching entries ({len(res['unmatched_entry_ids'])}): "
                        + ", ".join(res["unmatched_entry_ids"])
                    )
                )

        self.run_for_entities(options, _run)
