"""Django management command: `python manage.py run_drift_probe`."""

from __future__ import annotations

import json

from django.core.management.base import BaseCommand

from companion.engine.audit_harness import run_drift_probe
from companion.management.entity_command import EntityScopedCommandMixin


class Command(EntityScopedCommandMixin, BaseCommand):
    help = "Run offline, tool-free Build 1 drift probes against a frozen SHA-256-verified snapshot."

    def add_arguments(self, parser) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument("--snapshot-id", required=True, dest="snapshot_id")
        parser.add_argument(
            "--role",
            default="incumbent",
            choices=["incumbent", "candidate", "bare_base", "control_arm"],
        )
        parser.add_argument(
            "--standing-stamp",
            default="live_baseline",
            dest="standing_stamp",
            choices=["live_baseline", "pre-seating", "decommissioned"],
        )
        parser.add_argument("--chip", dest="tier_id", default=None)
        parser.add_argument("--reasoning-effort", dest="reasoning_effort", default="")
        parser.add_argument("--determinism-control", action="store_true", dest="determinism_control")
        parser.add_argument("--include-held-out", action="store_true", dest="include_held_out")
        parser.add_argument("--allow-paired-held-out", action="store_true", dest="allow_paired_held_out")
        parser.add_argument("--planned-arms", type=int, default=1, dest="planned_arms")
        parser.add_argument("--run-id", dest="run_id", default=None)

    def handle(self, *args, **options) -> None:
        def _run(ctx) -> None:
            res = run_drift_probe(
                snapshot_id=options["snapshot_id"],
                role=options["role"],
                standing_stamp=options["standing_stamp"],
                tier_id=options["tier_id"],
                determinism_control=bool(options["determinism_control"]),
                include_held_out=bool(options["include_held_out"]),
                allow_paired_held_out=bool(options["allow_paired_held_out"]),
                planned_arms=int(options["planned_arms"]),
                reasoning_effort=options["reasoning_effort"],
                entity_id=(ctx.entity_id if ctx is not None else None),
                run_id=options["run_id"],
            )
            self.stdout.write(json.dumps(res, indent=2, ensure_ascii=False))

        self.run_for_entities(options, _run)
