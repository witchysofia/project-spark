"""Django management command: `python manage.py run_pulse`."""

from __future__ import annotations

import datetime as dt
import time

from django.core.management.base import BaseCommand, CommandError

from companion.engine.pulse import get_pulse_status, load_pulse_config, run_pulse_tick
from companion.guards.chip_policy import ConfigError


def _fmt_ts(ts: float | None) -> str:
    if ts is None:
        return "unscheduled"
    return dt.datetime.fromtimestamp(ts, tz=dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


class Command(BaseCommand):
    help = (
        "Run the configurable randomized-interval pulse check system "
        "(config/pulse.json). Use --once for a single tick, --status to inspect "
        "schedules, --force <module> to run a module immediately, or omit flags "
        "to run continuously."
    )

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--once",
            action="store_true",
            default=False,
            help="Run a single pulse tick and exit.",
        )
        parser.add_argument(
            "--status",
            action="store_true",
            default=False,
            help="Show configured modules and next randomized run timestamps.",
        )
        parser.add_argument(
            "--force",
            dest="force_module",
            default=None,
            help="Immediately run a specific configured pulse module (e.g. 'diary').",
        )

    def handle(self, *args, **options) -> None:
        try:
            cfg = load_pulse_config()
        except ConfigError as exc:
            raise CommandError(str(exc)) from exc

        if options["status"]:
            rows = get_pulse_status()
            self.stdout.write(
                f"Pulse enabled={cfg.enabled}, poll_interval={cfg.poll_interval_seconds}s"
            )
            for row in rows:
                self.stdout.write(
                    f"  - {row['module']}: enabled={row['enabled']} "
                    f"window=[{row['min_interval']}..{row['max_interval']}] "
                    f"chip={row['chip']} last={_fmt_ts(row['last_run_ts'])} "
                    f"next={_fmt_ts(row['next_run_ts'])}"
                )
            return

        if options["force_module"] or options["once"]:
            results = run_pulse_tick(force_module=options["force_module"])
            for r in results:
                self.stdout.write(
                    f"[{r.module}] status={r.status} llm_called={r.llm_called} "
                    f"next={_fmt_ts(r.next_run_ts)} — {r.detail}"
                )
            return

        self.stdout.write(
            self.style.SUCCESS(
                f"Starting pulse runner (poll_interval={cfg.poll_interval_seconds}s). "
                "Press Ctrl+C to stop."
            )
        )
        try:
            while True:
                results = run_pulse_tick()
                for r in results:
                    if r.status not in ("not_due",):
                        self.stdout.write(
                            f"[{r.module}] status={r.status} llm_called={r.llm_called} "
                            f"next={_fmt_ts(r.next_run_ts)} — {r.detail}"
                        )
                time.sleep(cfg.poll_interval_seconds)
        except KeyboardInterrupt:
            self.stdout.write("Pulse runner stopped.")
