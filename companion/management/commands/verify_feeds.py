"""Django management command `verify_feeds` — parse-not-status verification of curated RSS/Atom feeds."""

from __future__ import annotations

import json
from typing import Any

from django.core.management.base import BaseCommand, CommandError

from companion.management.entity_command import EntityScopedCommandMixin
from companion.tools.outward_activities import verify_curated_feeds


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "Verify all enabled curated feeds in config/curated_feeds.json using the exact "
        "runtime SSRF-checked XML parser. Fails non-zero on HTTP error, bad MIME, XML error, or 0 items."
    )

    def add_arguments(self, parser: Any) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument(
            "--config",
            dest="config_path",
            default=None,
            help="Optional path to curated_feeds.json.",
        )
        parser.add_argument(
            "--json",
            action="store_true",
            dest="as_json",
            help="Emit JSON report to stdout.",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        _ = args

        def _run(_ctx: Any) -> None:
            report = verify_curated_feeds(feeds_cfg_path=options.get("config_path"))
            if options.get("as_json"):
                self.stdout.write(json.dumps(report, indent=2, ensure_ascii=False))
            else:
                for row in report["results"]:
                    if not row["enabled"]:
                        self.stdout.write(f"[SKIP] {row['id']} (disabled)")
                    elif row["ok"]:
                        self.stdout.write(
                            self.style.SUCCESS(
                                f"[ OK ] {row['id']} — {row['item_count']} item(s) ({row['url']})"
                            )
                        )
                    else:
                        self.stdout.write(
                            self.style.ERROR(
                                f"[FAIL] {row['id']} — {row['error']} ({row['url']})"
                            )
                        )

            if not report["ok"]:
                raise CommandError(
                    f"verify_feeds failed: {report['failed_feeds']} enabled feed(s) failed parse verification."
                )

        if options.get("config_path"):
            _run(None)
        else:
            self.run_for_entities(options, _run)
