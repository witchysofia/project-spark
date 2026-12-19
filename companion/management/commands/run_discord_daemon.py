"""Run one isolated resident's standalone Discord doorway daemon.

Example:
    python manage.py run_discord_daemon --entity azoth --check
    python manage.py run_discord_daemon --entity azoth
"""

from __future__ import annotations

import json
from typing import Any

from django.core.management.base import BaseCommand, CommandError

from companion.config import get_data_dir
from companion.discord.config import load_discord_config, validate_discord_config
from companion.discord.daemon import DiscordDoorwayDaemon
from companion.entities import entity_context
from companion.management.entity_command import EntityScopedCommandMixin


class Command(EntityScopedCommandMixin, BaseCommand):
    help = "Run the standalone per-resident Discord doorway daemon (single-instance, fail-closed)."

    def add_arguments(self, parser: Any) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument(
            "--check",
            action="store_true",
            help="Validate config and token env presence (never prints secrets) and exit.",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        if options.get("all_entities"):
            raise CommandError(
                "run_discord_daemon runs ONE isolated OS process per resident; pass --entity <slug>."
            )
        targets = self.resolve_entity_targets(options)
        ctx = targets[0]
        slug = ctx.slug if ctx is not None else "default"

        with entity_context(ctx):
            cfg = load_discord_config()
            problems = validate_discord_config(cfg, require_token=False)
            if options.get("check"):
                self.stdout.write(
                    json.dumps(
                        {
                            "entity": slug,
                            "enabled": cfg.enabled,
                            "separate_outbound_surface": True,
                            "ok": not problems,
                            "problems": problems,
                        },
                        indent=2,
                    )
                )
                if problems:
                    raise CommandError("Discord doorway config check failed.")
                return

            if not cfg.enabled:
                self.stdout.write(
                    f"Discord doorway for '{slug}' is disabled (enabled=false). Refusing to connect."
                )
                return
            if problems:
                raise CommandError(
                    f"Refusing to start Discord daemon for '{slug}': " + "; ".join(problems)
                )
            data_dir = get_data_dir()
            daemon = DiscordDoorwayDaemon(
                cfg,
                data_dir=data_dir / "discord",
                shelf_dir=data_dir / "shelf",
                library_dir=data_dir / "library",
                stats_dir=data_dir / "stats",
                switches_dir=data_dir / "switches",
                logs_dir=data_dir / "logs",
                entity_ctx=ctx,
            )
            daemon.run_forever()
