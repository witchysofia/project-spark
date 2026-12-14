"""Run the ASGI server (uvicorn) with WebSocket support for Gemini Live voice calls."""

from __future__ import annotations

import os

from django.core.management.base import BaseCommand, CommandError


class Command(BaseCommand):
    help = (
        "Start the ASGI server via uvicorn so both normal HTTP/SSE chat and "
        "Gemini Live WebSocket voice calls work together."
    )

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--host",
            default="127.0.0.1",
            help="Bind address (default: 127.0.0.1).",
        )
        parser.add_argument(
            "--port",
            type=int,
            default=8000,
            help="TCP port (default: 8000).",
        )
        parser.add_argument(
            "--no-pulse",
            action="store_true",
            help="Disable background pulse autostart.",
        )

    def handle(self, *args, **options) -> None:
        try:
            import uvicorn
        except ImportError as exc:
            raise CommandError(
                "uvicorn is required for `manage.py runlive`. "
                "Install it with: pip install uvicorn websockets"
            ) from exc

        if options["no_pulse"]:
            os.environ["COMPANION_DISABLE_PULSE_THREAD"] = "1"
            os.environ.pop("COMPANION_AUTOSTART_PULSE", None)
        else:
            os.environ.setdefault("COMPANION_AUTOSTART_PULSE", "1")

        host = str(options["host"])
        port = int(options["port"])
        self.stdout.write(
            self.style.SUCCESS(
                f"Starting ASGI server (HTTP + Gemini Live WebSockets) on http://{host}:{port}/"
            )
        )
        uvicorn.run(
            "project_v.asgi:application",
            host=host,
            port=port,
            ws="websockets",
            log_level="info",
        )
