"""Django management command: `python manage.py create_entity <slug>`."""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from companion.entities import THEME_PRESETS, create_entity_room


class Command(BaseCommand):
    help = "Create a new isolated entity room under entities/<slug>/ and register it in entities/registry.json."

    def add_arguments(self, parser) -> None:
        parser.add_argument("slug", type=str, help="Lowercase room slug (e.g. 'second', 'azoth').")
        parser.add_argument(
            "--display-name",
            default="",
            help="Optional chosen display name (empty string leaves room unnamed until chosen).",
        )
        parser.add_argument(
            "--theme-preset",
            default="pastel_lavender",
            choices=sorted(THEME_PRESETS.keys()),
            help="Room wall color palette preset (default: pastel_lavender).",
        )
        parser.add_argument(
            "--primary-username",
            default="host",
            help="Primary host Django username (default: host).",
        )
        parser.add_argument(
            "--primary-display-name",
            default="Host",
            help="Primary host display name (default: Host).",
        )
        parser.add_argument(
            "--timezone",
            default="UTC",
            help="IANA timezone string for companion.json (default: UTC).",
        )
        parser.add_argument(
            "--subtitle",
            default="",
            help="Optional short subtitle displayed on the House Map room card.",
        )

    def handle(self, *args, **options) -> None:
        try:
            ctx = create_entity_room(
                options["slug"],
                display_name=options["display_name"],
                primary_username=options["primary_username"],
                primary_display_name=options["primary_display_name"],
                timezone_name=options["timezone"],
                theme_preset=options["theme_preset"],
                room_subtitle=options["subtitle"],
            )
        except Exception as exc:
            raise CommandError(str(exc)) from exc

        self.stdout.write(
            self.style.SUCCESS(
                f"Created room {ctx.slug!r} ({ctx.entity_id}) at {ctx.root_dir} "
                f"(URL: {ctx.url_prefix}/)"
            )
        )
