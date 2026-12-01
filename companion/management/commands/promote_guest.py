"""Django management command: `python manage.py promote_guest`."""

from __future__ import annotations

import getpass

from django.core.management.base import BaseCommand, CommandError

from companion.guest_access import (
    promote_guest_account,
    recover_interrupted_promotion,
)
from companion.management.entity_command import EntityScopedCommandMixin


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "Promote an ephemeral guest (`guest_<slug>_<4hex>`) to a permanent user account "
        "across Django, turns.sqlite (preserving immutable turn provenance), "
        "data/library/people/, and memory_vectors.sqlite via ops.sqlite."
    )

    def add_arguments(self, parser) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument(
            "old_username",
            help="Existing ephemeral guest username (e.g. guest_marina_a1b2).",
        )
        parser.add_argument(
            "new_username",
            help="Target permanent username (normalized to lowercase).",
        )
        parser.add_argument(
            "--password",
            dest="password",
            default=None,
            help="Permanent account password (min 8 chars; prompts securely if omitted).",
        )
        parser.add_argument(
            "--display-name",
            dest="display_name",
            default="",
            help="Optional updated display name for the permanent account.",
        )
        parser.add_argument(
            "--recover",
            action="store_true",
            default=False,
            help="Verify rolled-back state and clear an interrupted ops.sqlite lock before promoting.",
        )

    def handle(self, *args, **options) -> None:
        old_username = str(options["old_username"] or "").strip()
        new_username = str(options["new_username"] or "").strip()
        display_name = str(options["display_name"] or "").strip()

        password = options["password"]
        if password is None:
            pw1 = getpass.getpass(f"New permanent password for {new_username}: ")
            pw2 = getpass.getpass("Confirm password: ")
            if pw1 != pw2:
                raise CommandError("passwords do not match")
            password = pw1

        def _run(_ctx) -> None:
            if options["recover"]:
                try:
                    rec = recover_interrupted_promotion(old_username, new_username)
                except Exception as exc:
                    raise CommandError(str(exc)) from exc
                self.stdout.write(
                    self.style.WARNING(
                        f"Recovery check for {old_username!r} -> {new_username!r}: {rec['status']}"
                    )
                )

            try:
                res = promote_guest_account(
                    old_username,
                    new_username,
                    new_password=password,
                    new_display_name=display_name,
                )
            except Exception as exc:
                raise CommandError(str(exc)) from exc

            if res.get("status") == "not_replayed":
                self.stdout.write(
                    self.style.WARNING(
                        f"Promotion {old_username!r} -> {new_username!r} was already completed (not replayed)."
                    )
                )
                return

            self.stdout.write(
                self.style.SUCCESS(
                    f"Promoted @{res['old_username']} -> @{res['new_username']} "
                    f"(sessions={res['sessions_migrated']}, "
                    f"immutable_turns_preserved={res['historical_turns_preserved']}, "
                    f"card_migrated={res['person_card_migrated']}, "
                    f"vector_rows={res['vector_rows_migrated']}, "
                    f"changelog={res['changelog_event_id']})."
                )
            )

        self.run_for_entities(options, _run)
