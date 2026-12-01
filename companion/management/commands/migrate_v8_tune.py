"""Django management command: `python manage.py migrate_v8_tune`."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from django.core.management.base import BaseCommand

from companion.guards.db import get_meta, open_turns_db, set_meta
from companion.memory.changelog import record_changelog_event

_META_KEY_PAIRS: tuple[tuple[str, str], ...] = (
    ("dreamcycle_last_sig", "tune_last_sig"),
    ("dreamcycle_last_ts", "tune_last_ts"),
    ("pulse:dreamcycle:next_run_ts", "pulse:tune:next_run_ts"),
    ("pulse:dreamcycle:last_run_ts", "pulse:tune:last_run_ts"),
    ("pulse:dreamcycle:last_event_ts", "pulse:tune:last_event_ts"),
    ("pulse:dreamcycle:last_action_count", "pulse:tune:last_action_count"),
    ("pulse:dreamcycle:last_color", "pulse:tune:last_color"),
    ("pulse:dreamcycle:last_summary", "pulse:tune:last_summary"),
)


def migrate_v8_tune_state(
    *,
    turns_db_path: str | Path | None = None,
    changelog_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Idempotently copy `dreamcycle*` meta keys to `tune*` keys when absent and log migration."""
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    today = ts_dt.astimezone(dt.timezone.utc).strftime("%Y-%m-%d")

    copied: list[str] = []
    skipped_existing: list[str] = []
    skipped_missing_src: list[str] = []

    con = open_turns_db(turns_db_path)
    try:
        for old_key, new_key in _META_KEY_PAIRS:
            existing_new = get_meta(con, new_key)
            if existing_new is not None:
                skipped_existing.append(new_key)
                continue
            old_val = get_meta(con, old_key)
            if old_val is None:
                skipped_missing_src.append(old_key)
                continue
            set_meta(con, new_key, old_val)
            copied.append(f"{old_key} -> {new_key}")
    finally:
        con.close()

    ev = record_changelog_event(
        event_id=f"migration:v8_tune:{today}",
        source="migration",
        title="Applied v8 dreamcycle -> tune state rename migration (sug_5f1925f2ab6c)",
        details=[
            f"Copied {len(copied)} meta key(s) into tune namespace (legacy keys preserved non-destructively)",
            *(copied[:8] if copied else ["No legacy dreamcycle meta keys needed copying"]),
        ],
        changelog_path=changelog_path,
        now_utc=ts_dt,
    )
    return {
        "copied": copied,
        "skipped_existing": skipped_existing,
        "skipped_missing_src": skipped_missing_src,
        "changelog_event_id": ev.id,
    }


from companion.management.entity_command import EntityScopedCommandMixin


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "One-time idempotent v8 tune migration: copy dreamcycle_last_* and "
        "pulse:dreamcycle:* meta keys to tune equivalents if absent, and record "
        "a migration event in data/changelog.json."
    )

    def add_arguments(self, parser: Any) -> None:
        self.add_entity_arguments(parser)

    def handle(self, *args: Any, **options: Any) -> None:
        def _run(_ctx: Any) -> None:
            res = migrate_v8_tune_state()
            self.stdout.write(
                self.style.SUCCESS(
                    "v8 tune migration complete:\n"
                    f"  - copied meta keys: {len(res['copied'])}\n"
                    f"  - already present (skipped): {len(res['skipped_existing'])}\n"
                    f"  - changelog event: {res['changelog_event_id']}"
                )
            )

        self.run_for_entities(options, _run)
