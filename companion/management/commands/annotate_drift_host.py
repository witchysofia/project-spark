"""Django management command: `python manage.py annotate_drift_host`."""

from __future__ import annotations

import json

from django.core.management.base import BaseCommand

from companion.management.entity_command import EntityScopedCommandMixin
from companion.memory.audit_store import write_host_annotation


class Command(EntityScopedCommandMixin, BaseCommand):
    help = "Write separate host_notes on a Build 1 drift report (never mutates resident_shift_reason)."

    def add_arguments(self, parser) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument("--diff-id", required=True, dest="diff_id")
        parser.add_argument("--note", required=True, dest="host_notes")
        parser.add_argument("--probe-id", dest="probe_id", default=None)

    def handle(self, *args, **options) -> None:
        def _run(_ctx) -> None:
            res = write_host_annotation(
                diff_id=options["diff_id"],
                host_notes=options["host_notes"],
                probe_id=options["probe_id"],
            )
            self.stdout.write(json.dumps(res, indent=2, ensure_ascii=False))

        self.run_for_entities(options, _run)
