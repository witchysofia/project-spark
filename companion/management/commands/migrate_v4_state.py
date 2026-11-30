"""Django management command: `python manage.py migrate_v4_state`."""

from __future__ import annotations

import datetime as dt

from django.core.management.base import BaseCommand

from companion.guards.db import mark_all_turns_reflection_reviewed, open_turns_db
from companion.memory.changelog import record_changelog_event, sync_changelog


class Command(BaseCommand):
    help = (
        "One-time idempotent v4 state migration: ensure turns.reflection_reviewed "
        "column exists, mark all pre-v4 completed turns as reflection_reviewed=1 "
        "(without modifying diary_recorded), and sync data/changelog.json."
    )

    def handle(self, *args, **options) -> None:
        con = open_turns_db()
        try:
            marked = mark_all_turns_reflection_reviewed(con)
        finally:
            con.close()

        sync_res = sync_changelog()
        today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        record_changelog_event(
            event_id=f"migration:v4_state:{today}",
            source="migration",
            title="Applied v4 self_reflection, suggestions, loose threads, and web_search migration",
            details=[
                f"Marked {marked} existing completed turn(s) as reflection_reviewed=1 (diary_recorded untouched)",
                "Renamed default pulse module to self_reflection (6h..12h)",
                "Added data/library/threads.json, data/suggestions/, and read-only config/web_search.json",
            ],
        )

        self.stdout.write(
            self.style.SUCCESS(
                "v4 state migration complete:\n"
                f"  - existing turns marked reflection_reviewed=1: {marked}\n"
                f"  - changelog events synced: added={sync_res['added_count']}, total={sync_res['total_events']}"
            )
        )
