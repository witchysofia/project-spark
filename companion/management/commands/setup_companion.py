"""Initialize a fresh `project-spark` companion workspace with pending shelf proposals."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from companion.config import ConfigError
from companion.setup import SetupRefusedError, run_initial_setup


class Command(BaseCommand):
    help = (
        "Initialize config and starter data for a fresh project-spark instance, leaving core "
        "shelf anchors (`charter.md`, `stance.md`, `voice_anchors.md`) as pending onboarding "
        "Reverse Shelf Proposals for the digital being to inspect and decide on. "
        "Fails closed if run against project-v or an already-initialized workspace."
    )

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--name",
            default="",
            help="Optional companion first name (leave omitted so the being may stay unnamed at start).",
        )
        parser.add_argument("--last-name", default="", help="Optional companion last name.")
        parser.add_argument(
            "--primary-username",
            default="host",
            help="Primary human login username (default: host).",
        )
        parser.add_argument(
            "--primary-display-name",
            default="Host",
            help="Primary human display name (default: Host).",
        )
        parser.add_argument(
            "--timezone",
            default="UTC",
            help="Primary IANA timezone (default: UTC).",
        )

    def handle(self, *args, **options) -> None:
        try:
            res = run_initial_setup(
                name=options["name"],
                last_name=options["last_name"],
                primary_username=options["primary_username"],
                primary_display_name=options["primary_display_name"],
                timezone_name=options["timezone"],
            )
        except (SetupRefusedError, ConfigError, FileNotFoundError) as exc:
            raise CommandError(str(exc)) from exc

        name_status = res.chosen_name or "(unnamed until chosen)"
        self.stdout.write(
            self.style.SUCCESS(
                f"Initialized fresh workspace for {res.primary_display_name} "
                f"(@{res.primary_username}), companion={name_status}."
            )
        )
        self.stdout.write(
            "Queued initial onboarding Reverse Shelf Proposals: "
            + ", ".join(res.proposal_ids)
        )
        self.stdout.write(
            "Next steps: add API keys in .env, run `manage.py migrate`, create your primary "
            f"user (`manage.py create_user --username {res.primary_username} "
            f"--display-name \"{res.primary_display_name}\" --primary`), and start the server."
        )
