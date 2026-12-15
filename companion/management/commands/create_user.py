"""Django management command: `python manage.py create_user`."""

from __future__ import annotations

import getpass

from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.core.management.base import BaseCommand, CommandError

from companion.auth import (
    CORRESPONDENT_GROUP_NAME,
    EPHEMERAL_GUEST_GROUP,
    FAMILY_GROUP_NAME,
    TRUSTED_GROUP_NAME,
    normalize_username,
)
from companion.config import load_companion_config


class Command(BaseCommand):
    help = (
        "Create or update a Django user account in data/db/django.sqlite for "
        "the primary human (--primary) or a guest user."
    )

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "username",
            help="Login username (normalized to lowercase).",
        )
        parser.add_argument(
            "--password",
            dest="password",
            default=None,
            help="Account password (if omitted, prompts interactively without echo).",
        )
        parser.add_argument(
            "--display-name",
            dest="display_name",
            default="",
            help="Display name shown in chat bubbles and to the digital being.",
        )
        parser.add_argument(
            "--primary",
            action="store_true",
            default=False,
            help="Grant superuser/staff privileges for the primary human account.",
        )
        parser.add_argument(
            "--staff",
            action="store_true",
            default=False,
            help="Grant Django admin staff access without full superuser status.",
        )
        parser.add_argument(
            "--family",
            action="store_true",
            default=False,
            help="Assign the 'family' qualifier (access to human and all people/* blocks; cosmology stays blocked).",
        )
        parser.add_argument(
            "--trusted",
            action="store_true",
            default=False,
            help="Assign the 'trusted' qualifier (like 'family' — access to companion blocks and all people/* blocks — while human.json and cosmology.json stay blocked).",
        )
        parser.add_argument(
            "--correspondent",
            action="store_true",
            default=False,
            help=(
                "Create a pull-only external mailbox correspondent account "
                "(strictly confined to /api/correspondent/mailbox/*; zero chat/room access)."
            ),
        )

    def handle(self, *args, **options) -> None:
        username = normalize_username(options["username"])
        if not username:
            raise CommandError("username must be non-empty")

        is_primary = bool(options["primary"])
        is_family = bool(options["family"])
        is_trusted = bool(options["trusted"])
        is_correspondent = bool(options["correspondent"])
        if sum([is_primary, is_family, is_trusted, is_correspondent]) > 1:
            raise CommandError("cannot combine --primary, --family, --trusted, and --correspondent")
        if is_correspondent and bool(options["staff"]):
            raise CommandError("cannot combine --correspondent with --staff")

        password = options["password"]
        if password is None:
            pw1 = getpass.getpass(f"Password for {username}: ")
            pw2 = getpass.getpass("Confirm password: ")
            if pw1 != pw2:
                raise CommandError("passwords do not match")
            if not pw1:
                raise CommandError("password cannot be empty")
            password = pw1

        display_name = str(options["display_name"] or "").strip()
        is_staff = is_primary or bool(options["staff"])
        is_superuser = is_primary

        companion_cfg = load_companion_config()
        if is_primary and username != normalize_username(companion_cfg.primary_username):
            self.stdout.write(
                self.style.WARNING(
                    f"Note: config/companion.json primary_username is "
                    f"{companion_cfg.primary_username!r}, not {username!r}. "
                    "Update config/companion.json if you want this username to be primary."
                )
            )
        if not display_name and username == normalize_username(companion_cfg.primary_username):
            display_name = companion_cfg.primary_display_name

        User = get_user_model()
        user, created = User.objects.get_or_create(username=username)
        user.first_name = display_name
        user.is_active = True
        user.is_staff = is_staff
        user.is_superuser = is_superuser
        user.set_password(password)
        user.save()

        family_group, _ = Group.objects.get_or_create(name=FAMILY_GROUP_NAME)
        trusted_group, _ = Group.objects.get_or_create(name=TRUSTED_GROUP_NAME)
        correspondent_group, _ = Group.objects.get_or_create(name=CORRESPONDENT_GROUP_NAME)
        ephemeral_group, _ = Group.objects.get_or_create(name=EPHEMERAL_GUEST_GROUP)
        if is_family:
            user.groups.add(family_group)
        else:
            user.groups.remove(family_group)
        if is_trusted:
            user.groups.add(trusted_group)
        else:
            user.groups.remove(trusted_group)
        if is_correspondent:
            user.groups.add(correspondent_group)
            user.groups.remove(ephemeral_group)
        else:
            user.groups.remove(correspondent_group)

        action = "Created" if created else "Updated"
        if is_primary:
            role = "primary (superuser/admin)"
        elif is_correspondent:
            role = "correspondent (pull-only mailbox)"
        elif is_family:
            role = "family"
        elif is_trusted:
            role = "trusted"
        else:
            role = "guest"
        self.stdout.write(
            self.style.SUCCESS(
                f"{action} {role} user {username!r} (display_name={user.first_name or username!r})."
            )
        )
