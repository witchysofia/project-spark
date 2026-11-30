"""Server-Sent Events (SSE) wire formatting utilities.

Safely splits multiline payloads across `data:` lines per the WHATWG EventSource
specification so HTML partials containing newlines never corrupt SSE framing.
"""

from __future__ import annotations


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
