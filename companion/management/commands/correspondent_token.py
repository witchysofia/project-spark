"""Issue, rotate, or revoke a single-secret Bearer token for a correspondent user.

Example:
    python manage.py correspondent_token mochi
    python manage.py correspondent_token mochi --revoke
"""

from __future__ import annotations

from django.contrib.auth import get_user_model
from django.core.management.base import BaseCommand, CommandError

from companion.auth import is_correspondent_user, normalize_username
from companion.correspondent_tokens import (
    issue_correspondent_token,
    revoke_correspondent_token,
)


class Command(BaseCommand):
    help = "Issue, rotate, or revoke a single-secret Bearer token for a correspondent Django user."

    def add_arguments(self, parser) -> None:
        parser.add_argument("username", help="Correspondent Django username (normalized lowercase).")
        parser.add_argument(
            "--revoke",
            action="store_true",
            help="Revoke the user's active Bearer token instead of issuing a new one.",
        )

    def handle(self, *args, **options) -> None:
        username = normalize_username(options["username"])
        if not username:
            raise CommandError("Username must be non-empty.")

        User = get_user_model()
        user = User.objects.filter(username=username).first()
        if options["revoke"]:
            existed = revoke_correspondent_token(username)
            if existed:
                self.stdout.write(
                    self.style.SUCCESS(f"Revoked correspondent Bearer token for '{username}'.")
                )
            else:
                self.stdout.write(f"No active correspondent Bearer token found for '{username}'.")
            return

        if user is None:
            raise CommandError(
                f"User '{username}' does not exist. Create it first with: "
                f"manage.py create_user {username} --correspondent"
            )
        if not is_correspondent_user(user):
            raise CommandError(
                f"User '{username}' is not an active correspondent account "
                "(must belong to the 'correspondent' group and not be primary)."
            )

        token = issue_correspondent_token(username)
        self.stdout.write(
            self.style.SUCCESS(
                f"Issued fresh single-secret Bearer token for correspondent '{username}' "
                "(any previous token for this user is now invalidated):"
            )
        )
        self.stdout.write(token)
        self.stdout.write(
            "Deliver this token directly into the correspondent's secure credential vault "
            "(do not paste into chat logs or commit to git)."
        )
