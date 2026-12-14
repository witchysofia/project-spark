"""Server-Sent Events (SSE) wire formatting and ASGI-safe streaming response.

Safely splits multiline payloads across `data:` lines per the WHATWG EventSource
specification so HTML partials containing newlines never corrupt SSE framing.

`AsyncSafeStreamingHttpResponse` overrides Django's default `StreamingHttpResponse.__aiter__`
(which buffers synchronous iterators with `sync_to_async(list)` under ASGI, breaking real-time
SSE portrait/token streaming and hanging infinite event streams under `uvicorn`).
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any

from django.http import StreamingHttpResponse


def format_sse_event(
    event: str,
    data: str,
    *,
    event_id: str | None = None,
) -> str:
    """Format a single SSE frame with safe multiline `data:` splitting."""
    lines: list[str] = []
    if event_id is not None:
        lines.append(f"id: {event_id}")
    if event:
        lines.append(f"event: {event}")

    normalized = data.replace("\r\n", "\n").replace("\r", "\n")
    data_lines = normalized.split("\n")
    for line in data_lines:
        lines.append(f"data: {line}")

    return "\n".join(lines) + "\n\n"


class AsyncSafeStreamingHttpResponse(StreamingHttpResponse):
    """StreamingHttpResponse that yields sync generators chunk-by-chunk under ASGI.

    - Under WSGI (`runserver`) and Django's sync test `Client`: behaves identically
      to `StreamingHttpResponse` via standard `__iter__`.
    - Under ASGI (`uvicorn` / `manage.py runlive`): runs the sync generator on a
      background daemon thread and forwards each chunk immediately over an
      `asyncio.Queue`, never calling `list()` and cleanly closing the generator on
      client disconnect.
    """

    async def __aiter__(self):
        if self.is_async:
            async for part in self.streaming_content:
                yield part
            return

        loop = asyncio.get_running_loop()
        q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()
        stop = threading.Event()
        raw_iter = self._iterator
        content_iter = self.streaming_content

        def _producer() -> None:
            try:
                for chunk in content_iter:
                    if stop.is_set():
                        break
                    loop.call_soon_threadsafe(q.put_nowait, ("item", chunk))
            except Exception as exc:
                loop.call_soon_threadsafe(q.put_nowait, ("error", exc))
            finally:
                try:
                    close_fn = getattr(raw_iter, "close", None)
                    if callable(close_fn):
                        close_fn()
                except Exception:
                    pass
                loop.call_soon_threadsafe(q.put_nowait, ("done", None))

        worker = threading.Thread(target=_producer, daemon=True)
        worker.start()
        try:
            while True:
                kind, payload = await q.get()
                if kind == "item":
                    yield payload
                elif kind == "error":
                    raise payload
                else:
                    break
        finally:
            stop.set()
            try:
                close_fn = getattr(raw_iter, "close", None)
                if callable(close_fn):
                    close_fn()
            except Exception:
                pass
