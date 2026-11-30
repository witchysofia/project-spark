"""Django management command: `python manage.py snapshot_era <label>`."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from companion.memory.eras import create_era_snapshot


class Command(BaseCommand):
    help = "Create an immutable era snapshot in data/eras/<YYYYMMDD_HHMMSS>_<label>/."

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "label",
            type=str,
            help="Short label describing this era snapshot (e.g. 'day1_baseline').",
        )
        parser.add_argument(
            "--turns-sample",
            dest="turns_sample",
            type=int,
            default=10,
            help="Number of recent completed turns to include for voice calibration.",
        )

    def handle(self, *args, **options) -> None:
        try:
            res = create_era_snapshot(
                options["label"],
                turns_sample_limit=options["turns_sample"],
            )
        except (ValueError, FileExistsError, FileNotFoundError) as exc:
            raise CommandError(str(exc)) from exc

        self.stdout.write(
            self.style.SUCCESS(
                f"Immutable era snapshot created at {res.snapshot_dir} "
                f"(shelf_files={len(res.shelf_files)}, turns_sampled={res.turn_sample_count})"
            )
        )
