"""Django management command: `python manage.py migrate_v3_state`."""

from __future__ import annotations

import datetime as dt

from django.core.management.base import BaseCommand

from companion.config import load_companion_config
from companion.guards.db import (
    assign_unowned_sessions,
    mark_all_turns_diary_recorded,
    open_turns_db,
)
from companion.memory.changelog import (
    load_changelog_events,
    mark_changelog_events_seen,
    record_changelog_event,
    sync_changelog,
)
from companion.memory.diary import migrate_plaintext_diary_files


class Command(BaseCommand):
    help = (
        "One-time idempotent v3 setup migration: assign existing sessions to "
        "primary_username, mark all existing completed turns as diary_recorded=1, "
        "convert legacy plaintext diary .md files to Base64 .json, and sync "
        "data/changelog.json from real deploy/Git events."
    )

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--baseline-sha",
            dest="baseline_sha",
            default=None,
            help=(
                "Optional Git commit SHA to use as the baseline before v3 changes "
                "so commits after it appear as unseen changelog events."
            ),
        )
        parser.add_argument(
            "--mark-existing-changelog-seen",
            action="store_true",
            default=False,
            help="Mark all currently synced changelog events as already seen.",
        )

    def handle(self, *args, **options) -> None:
        cfg = load_companion_config()
        primary = cfg.primary_username

        con = open_turns_db()
        try:
            sessions_assigned = assign_unowned_sessions(con, primary)
            turns_marked = mark_all_turns_diary_recorded(con)
        finally:
            con.close()

        diary_mig = migrate_plaintext_diary_files()
        sync_res = sync_changelog(baseline_sha=options["baseline_sha"])

        details = [
            f"Assigned {sessions_assigned} existing session(s) to primary user @{primary}",
            f"Marked {turns_marked} existing completed turn(s) as diary_recorded=1",
            (
                f"Migrated {diary_mig['files_migrated']} legacy plaintext diary file(s) "
                f"({diary_mig['entries_migrated']} entries) to Base64 JSON"
            ),
        ]
        today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        record_changelog_event(
            event_id=f"migration:v3_state:{today}",
            source="migration",
            title="Applied v3 auth, Base64 diary, and changelog state migration",
            details=details,
        )

        if options["mark_existing_changelog_seen"]:
            con = open_turns_db()
            try:
                all_ids = [ev.id for ev in load_changelog_events()]
                mark_changelog_events_seen(con, all_ids)
            finally:
                con.close()

        self.stdout.write(
            self.style.SUCCESS(
                "v3 state migration complete:\n"
                f"  - sessions assigned to @{primary}: {sessions_assigned}\n"
                f"  - existing turns marked diary_recorded=1: {turns_marked}\n"
                f"  - legacy diary files migrated to Base64: {diary_mig['files_migrated']} "
                f"({diary_mig['entries_migrated']} entries)\n"
                f"  - changelog events synced: added={sync_res['added_count']}, total={sync_res['total_events']}"
            )
        )
