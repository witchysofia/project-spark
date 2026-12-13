"""Django management command: `python manage.py snapshot_audit_shelf`."""

from __future__ import annotations

import json

from django.core.management.base import BaseCommand

from companion.management.entity_command import EntityScopedCommandMixin
from companion.memory.audit_store import snapshot_audit_shelf


class Command(EntityScopedCommandMixin, BaseCommand):
    help = "Create an immutable SHA-256-verified Build 1 audit snapshot for an entity."

    def add_arguments(self, parser) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument("--snapshot-id", dest="snapshot_id", default=None)
        parser.add_argument("--probe-clock-utc", dest="probe_clock_utc", default=None)
        parser.add_argument("--since-utc", dest="since_utc", default=None)
        parser.add_argument("--max-turns", dest="max_turns", type=int, default=20)
        parser.add_argument("--notes", dest="notes", default="")

    def handle(self, *args, **options) -> None:
        def _run(ctx) -> None:
            res = snapshot_audit_shelf(
                entity_id=(ctx.entity_id if ctx is not None else None),
                snapshot_id=options["snapshot_id"],
                probe_clock_utc=options["probe_clock_utc"],
                since_utc=options["since_utc"],
                max_public_floor_turns=options["max_turns"],
                notes=options["notes"],
            )
            self.stdout.write(json.dumps(res, indent=2, ensure_ascii=False))

        self.run_for_entities(options, _run)
