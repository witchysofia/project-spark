"""Django management command: `python manage.py run_reflection`."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from companion.engine.reflection import run_self_reflection
from companion.guards.chip_policy import ConfigError
from companion.management.entity_command import EntityScopedCommandMixin


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "Run a two-phase self-reflection pass (single-context triage -> selective "
        "execution of chosen actions) using an allowlisted background chip or explicit --tier."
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

    def handle(self, *args, **options) -> None:
        trigger = "user_prompt" if options["explicit_tier"] else "self_tool"

        def _run(_ctx) -> None:
            try:
                res = run_self_reflection(
                    trigger=trigger,
                    chip_override=options["chip_override"],
                    explicit_user_tier=options["explicit_tier"],
                )
            except ConfigError as exc:
                raise CommandError(f"chip policy error: {exc}") from exc

            if res.ran and res.chosen_actions:
                actions = ", ".join(res.chosen_actions)
                self.stdout.write(
                    self.style.SUCCESS(
                        f"Self-reflection completed (turns_reviewed={res.turns_reviewed}, "
                        f"actions=[{actions}], chip={res.chip_id}, model={res.model})."
                    )
                )
            elif res.reason == "declined_all":
                self.stdout.write(
                    f"Self-reflection reviewed {res.turns_reviewed} turn(s) and chose no actions "
                    f"(chip={res.chip_id}, model={res.model})."
                )
            elif res.reason == "cooldown":
                self.stdout.write(
                    f"Skipped due to automated cooldown ({res.cooldown_remaining_s}s remaining)."
                )
            else:
                self.stdout.write(f"No self-reflection run (reason={res.reason}).")

        self.run_for_entities(options, _run)
