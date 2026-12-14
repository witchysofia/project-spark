"""Tests verifying AsyncSafeStreamingHttpResponse streams chunk-by-chunk under ASGI."""

from __future__ import annotations

import asyncio
import threading

from companion.engine.sse import AsyncSafeStreamingHttpResponse, format_sse_event


def test_async_safe_streaming_http_response_does_not_buffer_under_asgi():
    gate = threading.Event()
    received: list[bytes] = []

    def _gen():
        yield format_sse_event("portrait", '<div data-portrait-state="thinking"></div>')
        # Block until the async consumer actually receives chunk 1!
        # If Django's default sync_to_async(list) were used, this would deadlock.
        assert gate.wait(timeout=3.0), "Chunk 1 was buffered instead of streamed immediately!"
        yield format_sse_event("done", "ok")

    resp = AsyncSafeStreamingHttpResponse(_gen(), content_type="text/event-stream")

    async def _consume():
        async for chunk in resp:
            received.append(chunk)
            if len(received) == 1:
                gate.set()

    asyncio.run(_consume())
    assert len(received) == 2
    assert b"event: portrait" in received[0]
    assert b"event: done" in received[1]


def test_async_safe_streaming_http_response_still_works_synchronously_for_wsgi():
    resp = AsyncSafeStreamingHttpResponse(
        iter([format_sse_event("token", "hello"), format_sse_event("done", "ok")]),
        content_type="text/event-stream",
    )
    chunks = list(resp)
    assert len(chunks) == 2
    assert b"hello" in chunks[0]
