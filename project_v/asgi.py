import os

from django.conf import settings
from django.core.asgi import get_asgi_application

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "project_v.settings")

_django_http_app = get_asgi_application()

if getattr(settings, "DEBUG", False):
    from django.contrib.staticfiles.handlers import ASGIStaticFilesHandler

    _http_app = ASGIStaticFilesHandler(_django_http_app)
else:
    _http_app = _django_http_app


async def application(scope, receive, send):
    scope_type = scope.get("type")
    if scope_type == "http":
        await _http_app(scope, receive, send)
        return
    if scope_type == "websocket":
        from companion.live.asgi_ws import handle_live_websocket

        await handle_live_websocket(scope, receive, send)
        return
    if scope_type == "lifespan":
        while True:
            message = await receive()
            msg_type = message.get("type")
            if msg_type == "lifespan.startup":
                try:
                    from companion.engine.pulse import (
                        should_autostart_pulse,
                        start_pulse_background_thread,
                    )

                    if should_autostart_pulse():
                        start_pulse_background_thread()
                except Exception:
                    pass
                await send({"type": "lifespan.startup.complete"})
            elif msg_type == "lifespan.shutdown":
                try:
                    from companion.engine.pulse import stop_pulse_background_thread

                    stop_pulse_background_thread()
                except Exception:
                    pass
                await send({"type": "lifespan.shutdown.complete"})
                return
        return
    raise NotImplementedError(f"Unsupported ASGI scope type: {scope_type!r}")
