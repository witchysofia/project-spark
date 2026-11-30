"""Epoch-pinned stepped Block 2 eviction (`A0-3`) and conservative context-window fitting.

Architectural Invariants:
- **Zero LLM Summarization (Rejection #10):** Evicted history turns are NEVER summarized
  or rewritten into synthetic recap prose. Whole turns are dropped cleanly from the front
  of Block 2; older exchanges remain verbatim on disk (`read_session_turns`, `search_archive`,
  and Phase 08a associative RAG).
- **Prefix-Cache Stability:** Instead of dropping 1 turn per exchange (sliding window,
  which busts Block 2 prefix caching on every turn), `compute_stepped_window_floor()` pins
  the Block 2 floor for `step_chunk` (`N=10`) consecutive turns and evicts one whole chunk
  of `N` turns at each step boundary.
- **Tool-Chain Atomicity:** `group_history_turns()` keeps `[user, assistant(+tool_calls),
  tool..., assistant]` intact so trimming never orphans a `tool` result from its calling
  assistant turn.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from typing import Any

BASE_HISTORY_TURN_WINDOW: int = 30
DEFAULT_STEPPED_EVICTION_CHUNK: int = 10
IMAGE_TOKEN_ESTIMATE: int = 1024
_MESSAGE_OVERHEAD_TOKENS: int = 4


def compute_stepped_window_floor(
    total_completed_turns: int,
    *,
    base_window: int = BASE_HISTORY_TURN_WINDOW,
    step_chunk: int = DEFAULT_STEPPED_EVICTION_CHUNK,
) -> int:
    """Return the epoch-pinned start index for Block 2 history.

    - For `total_completed_turns < base_window + step_chunk`, floor stays `0`.
    - Each time `total_completed_turns` crosses `base_window + k * step_chunk`,
      floor advances by `step_chunk` whole turns (`k * step_chunk`), keeping the
      window length cleanly oscillating across `[base_window, base_window + step_chunk - 1]`
      (e.g. `30..39` for `base_window=30, step_chunk=10`, dropping 10 turns at `40`, `50`, ...).
    """
    total = max(0, int(total_completed_turns))
    win = max(1, int(base_window))
    chunk = max(1, int(step_chunk))
    if total <= win:
        return 0
    steps = (total - win) // chunk
    return steps * chunk


def slice_stepped_history(
    all_completed_rows: Sequence[dict[str, Any]],
    *,
    base_window: int = BASE_HISTORY_TURN_WINDOW,
    step_chunk: int = DEFAULT_STEPPED_EVICTION_CHUNK,
) -> tuple[list[dict[str, Any]], int]:
    """Slice completed history rows using epoch-pinned stepped eviction (whole turns ONLY).

    Returns `(kept_rows, dropped_count)`. Never mutates row text or synthesizes summaries.
    """
    rows = list(all_completed_rows)
    floor = compute_stepped_window_floor(
        len(rows),
        base_window=base_window,
        step_chunk=step_chunk,
    )
    if floor <= 0:
        return rows, 0
    return rows[floor:], floor


def estimate_text_tokens(text: str) -> int:
    """Conservative dependency-free token estimator: ASCII `ceil(n/4)`, non-ASCII `1:1`."""
    if not text:
        return 0
    ascii_chars = 0
    non_ascii_chars = 0
    for ch in str(text):
        if ord(ch) < 128:
            ascii_chars += 1
        else:
            non_ascii_chars += 1
    return math.ceil(ascii_chars / 4) + non_ascii_chars


def estimate_message_tokens(msg: dict[str, Any]) -> int:
    """Estimate total tokens for a single chat/tool message (text + tool calls + `1024`/image)."""
    if not isinstance(msg, dict):
        return _MESSAGE_OVERHEAD_TOKENS

    total = _MESSAGE_OVERHEAD_TOKENS
    content = msg.get("content")
    if isinstance(content, str):
        total += estimate_text_tokens(content)
    elif isinstance(content, list):
        for part in content:
            if isinstance(part, str):
                total += estimate_text_tokens(part)
            elif isinstance(part, dict):
                ptype = str(part.get("type") or "").lower()
                if ptype in ("image", "image_url") or "inlineData" in part:
                    total += IMAGE_TOKEN_ESTIMATE
                else:
                    if isinstance(part.get("text"), str):
                        total += estimate_text_tokens(part["text"])
                    if isinstance(part.get("content"), str):
                        total += estimate_text_tokens(part["content"])

    images = msg.get("images")
    if isinstance(images, list) and images:
        valid_imgs = sum(
            1
            for item in images
            if isinstance(item, dict) and item.get("mime_type") and item.get("data_b64")
        )
        total += valid_imgs * IMAGE_TOKEN_ESTIMATE

    reasoning = msg.get("reasoning_content")
    if isinstance(reasoning, str) and reasoning:
        total += estimate_text_tokens(reasoning)

    tool_calls = msg.get("tool_calls")
    if isinstance(tool_calls, (list, tuple)) and tool_calls:
        for tc in tool_calls:
            if isinstance(tc, dict):
                total += estimate_text_tokens(str(tc.get("name") or ""))
                try:
                    args_str = json.dumps(tc.get("arguments", {}), ensure_ascii=False)
                except (TypeError, ValueError):
                    args_str = str(tc.get("arguments", ""))
                total += estimate_text_tokens(args_str)

    return total


def group_history_turns(history: Sequence[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Partition `history` into atomic turn groups so tool calls and tool results stay paired."""
    groups: list[list[dict[str, Any]]] = []
    current: list[dict[str, Any]] = []

    for msg in history:
        role = str(msg.get("role") or "").strip().lower()
        if role == "user":
            if current:
                groups.append(current)
            current = [msg]
        else:
            if not current:
                current = [msg]
            else:
                current.append(msg)

    if current:
        groups.append(current)
    return groups


def fit_history_groups(
    history: Sequence[dict[str, Any]],
    *,
    max_history_tokens: int,
) -> tuple[list[dict[str, Any]], int]:
    """Drop oldest whole turn groups until total estimated tokens `<= max_history_tokens`.

    Returns `(kept_messages, dropped_message_count)`. Never summarizes or clips message prose.
    """
    raw_list = list(history)
    if not raw_list:
        return [], 0
    budget = max(0, int(max_history_tokens))
    if budget == 0:
        return [], len(raw_list)

    groups = group_history_turns(raw_list)
    group_tokens = [sum(estimate_message_tokens(m) for m in g) for g in groups]
    total_tokens = sum(group_tokens)

    drop_groups = 0
    while drop_groups < len(groups) and total_tokens > budget:
        total_tokens -= group_tokens[drop_groups]
        drop_groups += 1

    kept_groups = groups[drop_groups:]
    kept_msgs = [m for g in kept_groups for m in g]
    dropped_msgs = len(raw_list) - len(kept_msgs)
    return kept_msgs, dropped_msgs


def shrink_history_groups_on_overflow(
    history: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], int]:
    """Emergency whole-turn trim on `ERROR_CONTEXT_EXCEEDED`: drops the oldest half of turn groups.

    Returns `(shrunk_messages, dropped_message_count)` without ever summarizing or mutating prose.
    """
    raw_list = list(history)
    if not raw_list:
        return [], 0
    groups = group_history_turns(raw_list)
    if not groups:
        return [], 0
    drop_n = max(1, len(groups) // 2)
    kept_groups = groups[drop_n:]
    kept_msgs = [m for g in kept_groups for m in g]
    dropped_msgs = len(raw_list) - len(kept_msgs)
    return kept_msgs, dropped_msgs
