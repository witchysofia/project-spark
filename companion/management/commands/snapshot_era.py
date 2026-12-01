"""Django management command: `python manage.py snapshot_era <label>`."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from companion.management.entity_command import EntityScopedCommandMixin
from companion.memory.eras import create_era_snapshot


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "Create an immutable era snapshot in data/eras/<YYYYMMDD_HHMMSS>_<label>/ "
        "(Tier 1 shelf + Tier 2 library JSON excluding diary + primary-only recent turns)."
    )

    def add_arguments(self, parser) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument(
            "label",
            nargs="?",
            default=None,
            type=str,
            help="Short label describing this era snapshot (e.g. 'day1_baseline').",
        )
        parser.add_argument(
            "--label",
            dest="label_opt",
            default=None,
            type=str,
            help="Explicit label option (alternative to positional label).",
        )
        parser.add_argument(
            "--turns-sample",
            dest="turns_sample",
            type=int,
            default=10,
            help="Number of recent completed turns to include for voice calibration.",
        )
        lib_group = parser.add_mutually_exclusive_group()
        lib_group.add_argument(
            "--include-library",
            dest="include_library",
            action="store_true",
            default=True,
            help="Copy all Tier 2 data/library/**/*.json files (default: enabled; diary always excluded).",
        )
        lib_group.add_argument(
            "--no-library",
            dest="include_library",
            action="store_false",
            help="Exclude Tier 2 data/library/ files from the snapshot.",
        )
        parser.add_argument(
            "--all-speakers",
            dest="all_speakers",
            action="store_true",
            default=False,
            help="Include non-primary speaker turns in recent_turns.json (default: primary speaker only).",
        )

    def handle(self, *args, **options) -> None:
        pos_label = options.get("label")
        opt_label = options.get("label_opt")
        if pos_label and opt_label and pos_label != opt_label:
            raise CommandError("Specify either positional <label> or --label, not two different labels.")
        effective_label = opt_label or pos_label
        if not effective_label:
            raise CommandError("A snapshot label is required (pass <label> or --label <label>).")

        def _run(_ctx) -> None:
            try:
                res = create_era_snapshot(
                    effective_label,
                    turns_sample_limit=options["turns_sample"],
                    include_library=bool(options["include_library"]),
                    primary_only_turns=not bool(options["all_speakers"]),
                )
            except (ValueError, FileExistsError, FileNotFoundError) as exc:
                raise CommandError(str(exc)) from exc

            self.stdout.write(
                self.style.SUCCESS(
                    f"Immutable era snapshot created at {res.snapshot_dir} "
                    f"(shelf_files={len(res.shelf_files)}, "
                    f"library_files={len(res.library_files)}, "
                    f"turns_sampled={res.turn_sample_count}, "
                    f"primary_only={res.primary_only_turns})"
                )
            )

        self.run_for_entities(options, _run)
