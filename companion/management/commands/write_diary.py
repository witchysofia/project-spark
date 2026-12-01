"""Django management command: `python manage.py write_diary`."""

from __future__ import annotations

import datetime as dt

from django.core.management.base import BaseCommand, CommandError

from companion.guards.chip_policy import ConfigError
from companion.management.entity_command import EntityScopedCommandMixin
from companion.memory.diary import consider_diary_entry


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "Ask the digital being to consider unrecorded cross-session turns and decide "
        "whether to write a Base64 private diary entry into data/diary/YYYY-MM-DD.json."
    )

    def add_arguments(self, parser) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument(
            "--chip",
            dest="chip_override",
            default=None,
            help="Background chip override (must be allowlisted: 'cheap' or 'local').",
        )
        parser.add_argument(
            "--tier",
            dest="explicit_tier",
            default=None,
            help="Explicit human-selected chat tier override ('cheap', 'premium', or 'local').",
        )
        parser.add_argument(
            "--date",
            dest="date_str",
            default=None,
            help="Optional ISO date YYYY-MM-DD for the diary file.",
        )

    def handle(self, *args, **options) -> None:
        entry_date = None
        if options["date_str"]:
            try:
                entry_date = dt.date.fromisoformat(options["date_str"])
            except ValueError as exc:
                raise CommandError(f"invalid --date value: {exc}") from exc

        trigger = "user_prompt" if options["explicit_tier"] else "self_tool"

        def _run(_ctx) -> None:
            try:
                res = consider_diary_entry(
                    trigger=trigger,
                    chip_override=options["chip_override"],
                    explicit_user_tier=options["explicit_tier"],
                    entry_date=entry_date,
                )
            except ConfigError as exc:
                raise CommandError(f"chip policy error: {exc}") from exc

            if res.wrote:
                self.stdout.write(
                    self.style.SUCCESS(
                        f"Digital being chose to write a private diary entry for {res.date_str} "
                        f"(turns_recorded={res.turns_recorded}, chip={res.chip_id}, model={res.model})."
                    )
                )
            elif res.reason == "declined":
                self.stdout.write(
                    f"Digital being reviewed {res.turns_considered} unrecorded turn(s) and chose to wait "
                    f"(chip={res.chip_id}, model={res.model})."
                )
            elif res.reason == "cooldown":
                self.stdout.write(
                    f"Skipped due to automated cooldown ({res.cooldown_remaining_s}s remaining)."
                )
            else:
                self.stdout.write(f"No diary entry written (reason={res.reason}).")

        self.run_for_entities(options, _run)
