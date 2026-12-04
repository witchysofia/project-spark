"""Non-blocking async session title generator (`A1-1`).

Spawns a daemon `threading.Thread` after turn 1 completes cleanly when the session
still holds an auto-generated title (`"Session N"` or the opening message snippet):
- Calls the `cheap` background chip ONLY (`max_tokens=32`, `temperature=0.2`,
  `timeout=15.0`, `tools=None`).
- Sees ONLY the opening prompt (`<= 400` chars) and an excerpt of the opening reply
  (`<= 600` chars) — ZERO shelf, ZERO diary, ZERO library/private context.
- Bounded by `WorkloadBudget("session_titles")` and `data/switches/session_titles.OFF`.
- Cleans quotes/markdown/newlines/control chars and caps at 48 chars.
- Applies race-safely via `update_session_title_if_matches` so manual renames win.
"""

from __future__ import annotations

import contextvars
import re
import threading
from pathlib import Path
from typing import Any

from companion.config import ModelsConfig, load_models_config
from companion.guards.chip_policy import resolve_background_chip
from companion.guards.db import (
    count_completed_assistant_turns,
    get_session,
    open_turns_db,
    update_session_title_if_matches,
)
from companion.guards.workload_budgets import (
    check_workload_budget,
    is_workload_switched_off,
    record_workload_usage,
)
from companion.llm.client import LLMClient
from companion.logging_store import log_companion_event

WORKLOAD_ID = "session_titles"
MAX_TITLE_CHARS = 48
MAX_USER_EXCERPT_CHARS = 400
MAX_REPLY_EXCERPT_CHARS = 600
TITLE_MAX_TOKENS = 32
TITLE_TEMPERATURE = 0.2
TITLE_TIMEOUT_SECONDS = 15.0

_DEFAULT_SESSION_TITLE_RE = re.compile(r"^Session\s+\d+$", re.IGNORECASE)
_SHADOW_TAG_RE = re.compile(r"<shadow>.*?</shadow>", re.IGNORECASE | re.DOTALL)
_EMOTION_TAG_RE = re.compile(r"<emotion>.*?</emotion>", re.IGNORECASE | re.DOTALL)
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x1f\x7f]+")
_LEADING_PREFIX_RE = re.compile(r"^(?:title\s*:\s*|#+\s*|[-*•]+\s*)", re.IGNORECASE)
_QUOTE_WRAP_CHARS = "\"'`“”‘’«»"

_TITLE_SYSTEM_PROMPT = (
    "Write a concise, natural 3 to 6 word title for this conversation exchange. "
    "Return ONLY the plain title text: no quotes, no markdown, no prefixes, no trailing period, "
    "maximum 48 characters."
)


def is_auto_session_title(title: str, opening_user_prompt: str = "") -> bool:
    """Return True if `title` is still an auto-generated default or turn-1 snippet title."""
    cleaned = (title or "").strip()
    if not cleaned:
        return True
    if _DEFAULT_SESSION_TITLE_RE.fullmatch(cleaned):
        return True
    if cleaned.startswith("[Image] "):
        return True
    prompt = (opening_user_prompt or "").strip()
    if prompt:
        first_line_snippet = prompt.splitlines()[0][:44].strip()
        if first_line_snippet and cleaned == first_line_snippet:
            return True
    return False


def _sanitize_excerpt(text: str, *, max_chars: int) -> str:
    no_tags = _EMOTION_TAG_RE.sub("", _SHADOW_TAG_RE.sub("", text or ""))
    compact = " ".join(_CONTROL_CHARS_RE.sub(" ", no_tags).split())
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


def clean_generated_title(raw: str, *, max_chars: int = MAX_TITLE_CHARS) -> str:
    """Strip quotes, markdown, tags, newlines, and control chars; cap at `max_chars` (48)."""
    if not raw:
        return ""
    text = _EMOTION_TAG_RE.sub("", _SHADOW_TAG_RE.sub("", str(raw)))
    # Take the first non-empty line only.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return ""
    candidate = _CONTROL_CHARS_RE.sub(" ", lines[0])
    # Strip markdown emphasis/code ticks and leading prefixes iteratively.
    candidate = candidate.replace("**", "").replace("__", "").replace("`", "")
    for _ in range(3):
        prev = candidate
        candidate = _LEADING_PREFIX_RE.sub("", candidate).strip()
        candidate = candidate.strip(_QUOTE_WRAP_CHARS).strip()
        if candidate == prev:
            break
    candidate = " ".join(candidate.split()).rstrip(" .,:;—–-")
    if len(candidate) > max_chars:
        trimmed = candidate[:max_chars].rstrip()
        if " " in trimmed and len(trimmed) >= 16:
            trimmed = trimmed.rsplit(" ", 1)[0].rstrip(" .,:;—–-")
        candidate = trimmed[:max_chars].rstrip(" .,:;—–-")
    # Reject empty or punctuation-only output.
    if sum(1 for ch in candidate if ch.isalnum()) < 2:
        return ""
    return candidate


def _check_session_eligible(
    session_id: str,
    initial_title: str,
    *,
    turns_db_path: str | Path | None = None,
) -> bool:
    con = open_turns_db(turns_db_path)
    try:
        sess = get_session(con, session_id)
        if sess is None:
            return False
        if str(sess.get("title") or "") != initial_title:
            return False
        return count_completed_assistant_turns(con, session_id) == 1
    finally:
        con.close()


def generate_and_apply_session_title(
    *,
    session_id: str,
    initial_title: str,
    user_prompt: str,
    assistant_reply: str,
    turns_db_path: str | Path | None = None,
    models_cfg: ModelsConfig | None = None,
    client: LLMClient | None = None,
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
) -> str | None:
    """Synchronously generate and race-safely apply a session title on the `cheap` chip.

    Returns the applied title string if updated, otherwise `None`.
    """
    if not session_id or not initial_title:
        return None
    if not is_auto_session_title(initial_title, user_prompt):
        return None
    if is_workload_switched_off(WORKLOAD_ID, switches_dir=switches_dir):
        return None
    budget_check = check_workload_budget(
        WORKLOAD_ID,
        stats_dir=stats_dir,
        switches_dir=switches_dir,
    )
    if not bool(getattr(budget_check, "allowed", True)):
        return None
    if not _check_session_eligible(session_id, initial_title, turns_db_path=turns_db_path):
        return None

    prompt_excerpt = _sanitize_excerpt(user_prompt, max_chars=MAX_USER_EXCERPT_CHARS)
    reply_excerpt = _sanitize_excerpt(assistant_reply, max_chars=MAX_REPLY_EXCERPT_CHARS)
    if not prompt_excerpt and not reply_excerpt:
        return None

    mcfg = models_cfg if models_cfg is not None else load_models_config()
    chip_id = resolve_background_chip("cheap", allow_premium=False)
    tier = mcfg.get_tier(chip_id)
    llm = client if client is not None else LLMClient(timeout=TITLE_TIMEOUT_SECONDS)

    user_msg = (
        f"Opening message:\n{prompt_excerpt or '(image only)'}\n\n"
        f"Opening reply excerpt:\n{reply_excerpt or '(empty)'}"
    )
    comp = llm.complete(
        tier,
        system_prompt=_TITLE_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_msg}],
        tools=None,
        max_tokens=TITLE_MAX_TOKENS,
        temperature=TITLE_TEMPERATURE,
    )
    try:
        from companion.memory.cache_telemetry import record_completion_cache_telemetry

        record_completion_cache_telemetry(
            comp,
            operation="session_titles",
            tier=tier,
            session_id=session_id,
            stats_dir=stats_dir,
        )
        record_workload_usage(
            WORKLOAD_ID,
            input_tokens=int(comp.prompt_tokens or 0),
            output_tokens=int(comp.completion_tokens or 0),
            cached_tokens=int(getattr(comp, "cache_read_tokens", None) or 0),
            is_retry=False,
            stats_dir=stats_dir,
            logs_dir=logs_dir,
        )
    except Exception:
        pass

    cleaned_title = clean_generated_title(comp.content, max_chars=MAX_TITLE_CHARS)
    if not cleaned_title or cleaned_title == initial_title:
        return None

    con = open_turns_db(turns_db_path)
    try:
        updated = update_session_title_if_matches(
            con,
            session_id,
            initial_title,
            cleaned_title,
        )
    finally:
        con.close()

    if updated:
        log_companion_event(
            category="session_titles",
            level="info",
            message=f"Updated session {session_id[:8]} title asynchronously",
            detail={
                "session_id": session_id,
                "new_title": cleaned_title,
                "chip_id": comp.chip_id,
                "model": comp.model,
            },
            logs_dir=logs_dir,
        )
        return cleaned_title

    log_companion_event(
        category="session_titles",
        level="info",
        message=f"Skipped async title for session {session_id[:8]}: title changed concurrently",
        detail={"session_id": session_id},
        logs_dir=logs_dir,
    )
    return None


def maybe_spawn_session_title_thread(
    *,
    session_id: str,
    initial_title: str,
    user_prompt: str,
    assistant_reply: str,
    turns_db_path: str | Path | None = None,
    models_cfg: ModelsConfig | None = None,
    client: LLMClient | None = None,
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
) -> threading.Thread | None:
    """Spawn a non-blocking daemon thread to title `session_id` if eligible after turn 1.

    Never raises into the caller (safe to invoke directly from SSE completion path).
    Returns the started `threading.Thread` if spawned, or `None` if skipped.
    """
    try:
        if not session_id or not initial_title:
            return None
        if not is_auto_session_title(initial_title, user_prompt):
            return None
        if is_workload_switched_off(WORKLOAD_ID, switches_dir=switches_dir):
            return None
        budget_check = check_workload_budget(
            WORKLOAD_ID,
            stats_dir=stats_dir,
            switches_dir=switches_dir,
        )
        if not bool(getattr(budget_check, "allowed", True)):
            return None
        if not _check_session_eligible(session_id, initial_title, turns_db_path=turns_db_path):
            return None
    except Exception as exc:
        log_companion_event(
            category="session_titles",
            level="warning",
            message=f"Session title preflight failed for {str(session_id)[:8]}: {exc}",
            detail={"session_id": str(session_id), "error": str(exc)},
            logs_dir=logs_dir,
        )
        return None

    def _worker() -> None:
        try:
            generate_and_apply_session_title(
                session_id=session_id,
                initial_title=initial_title,
                user_prompt=user_prompt,
                assistant_reply=assistant_reply,
                turns_db_path=turns_db_path,
                models_cfg=models_cfg,
                client=client,
                stats_dir=stats_dir,
                switches_dir=switches_dir,
                logs_dir=logs_dir,
            )
        except Exception as exc:
            log_companion_event(
                category="session_titles",
                level="warning",
                message=f"Async session title generation failed for {session_id[:8]}: {exc}",
                detail={"session_id": session_id, "error": str(exc)},
                logs_dir=logs_dir,
            )

    captured_ctx = contextvars.copy_context()

    thread = threading.Thread(
        target=lambda: captured_ctx.run(_worker),
        name=f"session-title-{session_id[:8]}",
        daemon=True,
    )
    thread.start()
    return thread
