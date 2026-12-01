"""Django management command: `python manage.py rename_entity <old_slug> <new_slug>`.

Performs a lossless entity slug/folder rename:
- Moves `entities/<old_slug>/` -> `entities/<new_slug>/` (checking for active locks first).
- Keeps immutable `entity_id` unchanged so mailbox/correspondence provenance never breaks.
- Adds `<old_slug>` to `aliases` in `entities/registry.json` so old `/e/<old_slug>/...`
  bookmarks automatically 302-redirect to `/e/<new_slug>/...`.
- Optionally updates `config/companion.json -> name` when `--display-name` is supplied.
"""

from __future__ import annotations

from django.core.management.base import BaseCommand, CommandError

from companion.entities import rename_entity_room


class Command(BaseCommand):
    help = "Losslessly rename an entity room slug/folder while preserving entity_id and adding an alias redirect."

    def add_arguments(self, parser) -> None:
        parser.add_argument("old_slug", type=str, help="Current entity slug (e.g. 'second').")
        parser.add_argument("new_slug", type=str, help="New lowercase slug (e.g. 'lyra').")
        parser.add_argument(
            "--display-name",
            dest="display_name",
            default=None,
            help="Optional new display name to write into config/companion.json -> name.",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            default=False,
            help="Preview the rename plan without mutating disk or registry.json.",
        )

    def handle(self, *args, **options) -> None:
        try:
            res = rename_entity_room(
                options["old_slug"],
                options["new_slug"],
                new_display_name=options.get("display_name"),
                dry_run=bool(options.get("dry_run", False)),
            )
        except Exception as exc:
            raise CommandError(str(exc)) from exc

        prefix = "[DRY-RUN] " if res.get("dry_run") else ""
        self.stdout.write(
            self.style.SUCCESS(
                f"{prefix}Entity {res['entity_id']}: {res['old_slug']!r} -> {res['new_slug']!r} "
                f"({res['old_folder']} -> {res['new_folder']}); aliases={res['aliases']}"
            )
        )
