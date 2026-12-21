"""Tool adapter for Gemini Live voice sessions.

Reuses `_make_default_tool_handlers` and `_execute_tool_call` (preserving `TurnTaintState`,
`UrlProvenanceAllowlist`, and per-turn deduplication), adds voice-specific provenance tools
(`call_open`, `set_turn_emotion`, `call_close`, `recall_associative`), sanitizes schemas for
Gemini Live's OpenAPI subset, and produces bounded privacy-safe tool output excerpts so
post-call audits can check whether spoken figures match returned tool outputs.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from companion.auth import SpeakerIdentity
from companion.config import CompanionSettings, ModelsConfig, get_data_dir
from companion.engine.turn_loop import (
    _execute_tool_call,
    _make_block_filter,
    _make_claim_filter,
    _make_default_tool_handlers,
)
from companion.live.prompt import sanitize_gemini_live_schema
from companion.llm.client import LLMClient, ToolCall
from companion.memory.associative import recall_associative_memories
from companion.memory.scheduled_knocks import resolve_scheduled_knocks_path
from companion.security.untrusted import (
    SecurityConfig,
    TurnTaintState,
    UrlProvenanceAllowlist,
    load_security_config,
)

# Tools excluded from Live voice sessions (not applicable or too heavy mid-call).
LIVE_EXCLUDED_TOOLS: frozenset[str] = frozenset(
    {
        "mark_read_no_reply",
        "watch_youtube",
        "turn_open",
        "turn_close",
    }
)

# Tools that execute silently without triggering a redundant follow-up spoken turn.
LIVE_SILENT_TOOLS: frozenset[str] = frozenset({"set_turn_emotion", "call_open", "call_close"})

# Tools whose raw outputs must never have prose excerpted into turns.sqlite.
_EXCERPT_REDACTED_TOOLS: frozenset[str] = frozenset({"write_diary", "read_diary"})


@dataclass
class LiveCallEmotionState:
    """Mutable provenance state for emotions and call-level open/close notes."""

    allowed_emotions: set[str]
    call_opened: bool = False
    call_open_emotion: str = ""
    call_open_note: str = ""
    call_closed: bool = False
    call_close_emotion: str = ""
    call_close_note: str = ""
    current_turn_emotion: str = ""
    current_turn_emotion_source: str = ""
    last_declared_emotion: str = "neutral"

    def reset_turn(self) -> None:
        self.current_turn_emotion = ""
        self.current_turn_emotion_source = ""


def _normalize_emotion(raw: Any, allowed: set[str]) -> tuple[str | None, str]:
    val = str(raw or "").strip().lower()
    if not val:
        return None, "emotion must be a non-empty string"
    if allowed and val not in allowed:
        return None, f"unknown emotion {val!r}; allowed: {sorted(allowed)}"
    return val, ""


def summarize_tool_result_excerpt(
    tool_name: str,
    result: Any,
    *,
    max_chars: int = 240,
) -> str:
    """Return a bounded, privacy-safe excerpt of a tool output for post-call match verification.

    Allows post-call auditing of whether spoken numbers/dates/claims match actual tool output,
    while strictly redacting private diary prose.
    """
    if str(tool_name or "").strip().lower() in _EXCERPT_REDACTED_TOOLS:
        if isinstance(result, dict):
            safe = {k: result.get(k) for k in ("status", "recorded", "entry_id", "error") if k in result}
            return json.dumps(safe, ensure_ascii=False)[:max_chars]
        return "[redacted]"
    try:
        serialized = (
            json.dumps(result, ensure_ascii=False, separators=(",", ":"))
            if not isinstance(result, str)
            else result
        )
    except Exception:
        serialized = str(result)
    cleaned = " ".join(serialized.split()).strip()
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[: max_chars - 1].rstrip() + "…"


def build_live_toolset(
    *,
    speaker: SpeakerIdentity,
    companion_cfg: CompanionSettings,
    models_cfg: ModelsConfig,
    session_id: str,
    emotion_state: LiveCallEmotionState,
    data_dir: Path | None = None,
    config_dir: Path | None = None,
    embedding_client: Any = None,
    llm_client: LLMClient | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> tuple[
    list[dict[str, Any]],
    dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
    TurnTaintState,
    UrlProvenanceAllowlist,
    SecurityConfig,
]:
    """Assemble speaker-scoped tool schemas + handlers + taint state for a Live voice call."""
    base_data = Path(data_dir) if data_dir is not None else get_data_dir()
    clock = now_fn or (lambda: dt.datetime.now(dt.timezone.utc))
    client = llm_client or LLMClient()
    security_cfg = load_security_config()
    taint_state = TurnTaintState()
    url_allowlist = UrlProvenanceAllowlist()

    block_filter = _make_block_filter(speaker)
    claim_filter = _make_claim_filter(
        speaker, primary_username=companion_cfg.primary_username
    )

    base_schemas, base_handlers = _make_default_tool_handlers(
        speaker=speaker,
        block_filter=block_filter,
        claim_filter=claim_filter,
        library_dir=base_data / "library",
        drafts_dir=base_data / "drafts",
        turns_db_path=base_data / "db" / "turns.sqlite",
        locks_db_path=base_data / "db" / "locks.sqlite",
        archive_dir=base_data / "archive",
        backups_dir=base_data / "backups",
        changes_dir=base_data / "changes",
        shelf_proposals_dir=base_data / "shelf_proposals",
        shelf_dir=base_data / "shelf",
        diary_dir=base_data / "diary",
        objections_dir=base_data / "objections",
        suggestions_dir=base_data / "suggestions",
        logs_dir=base_data / "logs",
        changelog_path=base_data / "changelog.json",
        companion_cfg_path=(config_dir / "companion.json") if config_dir else None,
        web_search_cfg_path=(config_dir / "web_search.json") if config_dir else None,
        web_search_http_client=None,
        client=client,
        models_cfg=models_cfg,
        now_fn=clock,
        supports_vision=False,
        supports_video=False,
        stats_dir=base_data / "stats",
        switches_dir=base_data / "switches",
        scheduled_knocks_path=resolve_scheduled_knocks_path(base_data_dir=base_data),
        vectors_db_path=base_data / "db" / "memory_vectors.sqlite",
        mailbox_dir=base_data / "mailbox",
        dreams_dir=base_data / "dreams",
        carryover_path=base_data / "carryover.json",
        cache_dir=base_data / "cache",
        nightmares_dir=base_data / "nightmares",
        thinking_dir=base_data / "thinking",
        companion_cfg=companion_cfg,
        session_id=session_id,
        turn_id=f"live_{session_id[:8]}",
        url_allowlist=url_allowlist,
        turn_taint=taint_state,
        security_cfg=security_cfg,
    )

    schemas = [s for s in base_schemas if str(s.get("name") or "") not in LIVE_EXCLUDED_TOOLS]
    handlers = {k: v for k, v in base_handlers.items() if k not in LIVE_EXCLUDED_TOOLS}

    emo_enum = sorted(emotion_state.allowed_emotions) or ["neutral"]

    # 1. set_turn_emotion (silent per-utterance self-report)
    def _handle_set_turn_emotion(args: dict[str, Any]) -> dict[str, Any]:
        val, err = _normalize_emotion(args.get("emotion"), emotion_state.allowed_emotions)
        if err or val is None:
            return {"status": "error", "error": err}
        emotion_state.current_turn_emotion = val
        emotion_state.current_turn_emotion_source = "live_self_report"
        emotion_state.last_declared_emotion = val
        return {"status": "ok", "emotion": val, "emotion_source": "live_self_report"}

    schemas.append(
        {
            "name": "set_turn_emotion",
            "description": (
                "Silently declare your self-reported emotion for the current voice utterance "
                "(updates your portrait and logs emotion_source='live_self_report')."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "emotion": {
                        "type": "string",
                        "enum": emo_enum,
                        "description": "Emotion label from emotions.md.",
                    }
                },
                "required": ["emotion"],
            },
        }
    )
    handlers["set_turn_emotion"] = _handle_set_turn_emotion

    # 2. call_open (one reflective opening note per call)
    def _handle_call_open(args: dict[str, Any]) -> dict[str, Any]:
        val, err = _normalize_emotion(args.get("opening_emotion"), emotion_state.allowed_emotions)
        if err or val is None:
            return {"status": "error", "error": err}
        note = str(args.get("note") or "").strip()[:800]
        emotion_state.call_opened = True
        emotion_state.call_open_emotion = val
        emotion_state.call_open_note = note
        emotion_state.current_turn_emotion = val
        emotion_state.current_turn_emotion_source = "live_self_report"
        emotion_state.last_declared_emotion = val
        return {
            "status": "ok",
            "opening_emotion": val,
            "note_recorded": bool(note),
            "emotion_source": "live_self_report",
        }

    schemas.append(
        {
            "name": "call_open",
            "description": (
                "Optional once-per-call opening note and starting emotion at the start of a voice call."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "opening_emotion": {
                        "type": "string",
                        "enum": emo_enum,
                        "description": "Opening emotion from emotions.md.",
                    },
                    "note": {
                        "type": "string",
                        "description": "Brief opening reflective note for this call.",
                    },
                },
                "required": ["opening_emotion"],
            },
        }
    )
    handlers["call_open"] = _handle_call_open

    # 3. call_close (one reflective closing note per call)
    def _handle_call_close(args: dict[str, Any]) -> dict[str, Any]:
        val, err = _normalize_emotion(args.get("emotion"), emotion_state.allowed_emotions)
        if err or val is None:
            return {"status": "error", "error": err}
        note = str(args.get("note") or "").strip()[:1200]
        if not note:
            return {"status": "error", "error": "note must be non-empty on call_close"}
        emotion_state.call_closed = True
        emotion_state.call_close_emotion = val
        emotion_state.call_close_note = note
        emotion_state.current_turn_emotion = val
        emotion_state.current_turn_emotion_source = "live_self_report"
        emotion_state.last_declared_emotion = val
        return {
            "status": "ok",
            "emotion": val,
            "call_close_recorded": True,
            "emotion_source": "live_self_report",
        }

    schemas.append(
        {
            "name": "call_close",
            "description": (
                "Record the single reflective closing note and settled emotion when wrapping up a voice call."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "emotion": {
                        "type": "string",
                        "enum": emo_enum,
                        "description": "Settled closing emotion from emotions.md.",
                    },
                    "note": {
                        "type": "string",
                        "description": "Reflective note for the call as a whole.",
                    },
                },
                "required": ["emotion", "note"],
            },
        }
    )
    handlers["call_close"] = _handle_call_close

    # 4. recall_associative (explicit on-demand associative vector lookup mid-call)
    def _handle_recall_associative(args: dict[str, Any]) -> dict[str, Any]:
        q = str(args.get("query") or "").strip()
        if not q:
            return {"status": "error", "error": "query is required"}
        res = recall_associative_memories(
            user_prompt=q,
            speaker=speaker,
            turn_id=f"live_recall_{session_id[:8]}",
            session_id=session_id,
            companion_cfg=companion_cfg,
            vectors_db_path=base_data / "db" / "memory_vectors.sqlite",
            embedding_client=embedding_client,
            logs_dir=base_data / "logs",
            now_utc=clock(),
        )
        return {
            "status": "ok",
            "mode": res.mode,
            "rendered_block": res.rendered_block or "(no matching associative memories above threshold)",
            "stm_count": len(getattr(res, "selected_stm", ()) or ()),
            "ltm_count": len(getattr(res, "selected_ltm", ()) or ()),
        }

    schemas.append(
        {
            "name": "recall_associative",
            "description": (
                "On-demand associative vector search across your past STM turns and LTM library pointers."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Topic, phrase, or memory cue to search associatively.",
                    }
                },
                "required": ["query"],
            },
        }
    )
    handlers["recall_associative"] = _handle_recall_associative

    return schemas, handlers, taint_state, url_allowlist, security_cfg


def to_gemini_live_function_declarations(
    schemas: list[dict[str, Any]],
    *,
    thinking_level: str = "MINIMAL",
) -> list[dict[str, Any]]:
    """Format internal tool schemas as Gemini Live `tools` (`functionDeclarations`).

    - Under `thinking_level == "MINIMAL"`: read/write tools default to `BLOCKING` (pausing speech
      until tool output returns), while `set_turn_emotion` runs `NON_BLOCKING`.
    - Under deeper thinking (`LOW` / `MEDIUM` / `HIGH`): Gemini 4 Live requires `NON_BLOCKING`.
    """
    force_non_blocking = str(thinking_level or "MINIMAL").strip().upper() != "MINIMAL"
    decls: list[dict[str, Any]] = []
    for item in schemas:
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        decl: dict[str, Any] = {
            "name": name,
            "description": str(item.get("description") or "").strip(),
            "parameters": sanitize_gemini_live_schema(item.get("parameters") or {"type": "object"}),
        }
        if force_non_blocking or name in LIVE_SILENT_TOOLS:
            decl["behavior"] = "NON_BLOCKING"
        decls.append(decl)
    return [{"functionDeclarations": decls}] if decls else []


def execute_live_tool_call(
    *,
    call_id: str,
    name: str,
    arguments: dict[str, Any],
    handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]],
    seen_tools: dict[tuple[str, str], bool],
    turn_id: str,
    speaker: SpeakerIdentity,
    taint_state: TurnTaintState,
    url_allowlist: UrlProvenanceAllowlist,
    security_cfg: SecurityConfig,
    drafts_dir: Path,
) -> dict[str, Any]:
    """Execute one live tool call through the standard taint-guarded `_execute_tool_call`."""
    tc = ToolCall(
        id=call_id,
        name=name,
        arguments=arguments if isinstance(arguments, dict) else {},
    )
    return _execute_tool_call(
        tc,
        handlers=handlers,
        seen_tools=seen_tools,
        turn_id=turn_id,
        speaker=speaker,
        taint_state=taint_state,
        url_allowlist=url_allowlist,
        security_cfg=security_cfg,
        drafts_dir=drafts_dir,
    )
