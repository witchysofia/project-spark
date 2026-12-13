"""Django management command: `python manage.py render_drift_diff`."""

from __future__ import annotations

import json

from django.core.management.base import BaseCommand

from companion.engine.audit_harness import render_drift_diff
from companion.management.entity_command import EntityScopedCommandMixin


class Command(EntityScopedCommandMixin, BaseCommand):
    help = "Render an unranked side-by-side Build 1 drift diff Markdown report."

    def add_arguments(self, parser) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument("--baseline-run", required=True, dest="baseline_run_id")
        parser.add_argument("--comparison-run", required=True, dest="comparison_run_id")
        parser.add_argument("--diff-id", dest="diff_id", default=None)
        parser.add_argument(
            "--include-held-out-in-two-snapshot",
            action="store_true",
            dest="include_held_out_in_two_snapshot",
        )

    def handle(self, *args, **options) -> None:
        def _run(_ctx) -> None:
            res = render_drift_diff(
                baseline_run_id=options["baseline_run_id"],
                comparison_run_id=options["comparison_run_id"],
                diff_id=options["diff_id"],
                include_held_out_in_two_snapshot=bool(options["include_held_out_in_two_snapshot"]),
            )
            self.stdout.write(json.dumps(res, indent=2, ensure_ascii=False))

        self.run_for_entities(options, _run)
