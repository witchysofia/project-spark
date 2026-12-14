"""Prompt assembly, Tier 1 shelf pinning, and history seeding for Gemini Live voice calls."""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from companion.auth import SpeakerIdentity
from companion.config import CompanionSettings, ModelTierConfig, get_data_dir
from companion.engine.clock import build_clock_block
from companion.engine.prompt_layout import build_block1_speaker_static
from companion.engine.turn_loop import (
    RECENT_HISTORY_LIMIT,
    STEPPED_EVICTION_CHUNK,
    _check_anchor_hashes,
    _recent_messages_from_turns,
    slice_stepped_history,
)
from companion.guards.db import list_session_turns
from companion.memory.associative import recall_associative_memories
from companion.memory.carryover import load_carryover_items, render_carryover_pad_for_prompt
from companion.memory.changelog import get_unseen_changelog_events, render_unseen_changelog_block
from companion.memory.router import (
    load_cue_index,
    match_cue_blocks,
    render_cue_matches_block,
)
from companion.memory.shelf import ShelfBundle, load_shelf, parse_emotions_shelf


def sanitize_gemini_live_schema(schema: Any) -> dict[str, Any]:
    """Convert an internal JSON Schema dict into Gemini Live's strict OpenAPI 3.0 subset."""
    if not isinstance(schema, dict):
        return {"type": "STRING"}

    if "oneOf" in schema and isinstance(schema["oneOf"], list) and schema["oneOf"]:
        # Collapse union types to the first concrete branch for Live API compatibility.
        branch = sanitize_gemini_live_schema(schema["oneOf"][0])
        if schema.get("description") and not branch.get("description"):
            branch["description"] = str(schema["description"])
        return branch

    if "anyOf" in schema and isinstance(schema["anyOf"], list) and schema["anyOf"]:
        non_null = [
            b for b in schema["anyOf"] if not (isinstance(b, dict) and b.get("type") == "null")
        ]
        branch = sanitize_gemini_live_schema(non_null[0] if non_null else schema["anyOf"][0])
        if schema.get("description") and not branch.get("description"):
            branch["description"] = str(schema["description"])
        return branch

    raw_type = schema.get("type", "object")
    if isinstance(raw_type, list):
        non_null_types = [t for t in raw_type if str(t).lower() != "null"]
        raw_type = non_null_types[0] if non_null_types else "string"

    type_map = {
        "object": "OBJECT",
        "string": "STRING",
        "integer": "INTEGER",
        "number": "NUMBER",
        "boolean": "BOOLEAN",
        "array": "ARRAY",
    }
    norm_type = type_map.get(str(raw_type).strip().lower(), "STRING")

    out: dict[str, Any] = {"type": norm_type}
    if schema.get("description"):
        out["description"] = str(schema["description"])
    if isinstance(schema.get("enum"), list) and schema["enum"]:
        out["enum"] = [str(v) for v in schema["enum"]]

    if norm_type == "OBJECT":
        raw_props = schema.get("properties")
        props: dict[str, Any] = {}
        if isinstance(raw_props, dict):
            for k, v in raw_props.items():
                props[str(k)] = sanitize_gemini_live_schema(v)
        if props:
            out["properties"] = props
        raw_req = schema.get("required")
        if isinstance(raw_req, list):
            req = [str(r) for r in raw_req if str(r) in props]
            if req:
                out["required"] = req
    elif norm_type == "ARRAY":
        items = schema.get("items")
        out["items"] = sanitize_gemini_live_schema(items) if isinstance(items, dict) else {"type": "STRING"}

    return out


def build_live_voice_protocol_block(
    *,
    allowed_emotions: list[str],
    thinking_level: str = "MINIMAL",
) -> str:
    """Instructions pinned into `systemInstruction` for Gemini Live voice calls."""
    emo_list = ", ".join(allowed_emotions) if allowed_emotions else "neutral"
    blocking_note = (
        "Read tools (load_block, search_archive, read_scaffold_span, read_session_turns, "
        "recall_associative) run BLOCKING: pause and wait for the returned tool output before "
        "stating numbers, dates, file paths, or facts from memory/disk, and ensure spoken figures "
        "actually match what the tool returned."
        if thinking_level == "MINIMAL"
        else "Tools run NON_BLOCKING under deeper thinking: wait for tool results before asserting "
        "specific numbers, dates, or file facts."
    )
    return (
        "[LIVE VOICE CALL PROTOCOL]\n"
        "- You are in a live bidirectional voice call (`gemini_live`). Speak naturally in plain "
        "conversational speech. NEVER speak markdown syntax, bullet symbols, or control tags "
        "(`<shadow>`, `<emotion>`, `<turn_open>`, `<turn_close>`).\n"
        "- Your Tier 1 shelf above is pinned in `systemInstruction` and stays intact even if "
        "long-call sliding-window compression trims older turns.\n"
        f"- Tool discipline: {blocking_note}\n"
        "- Emotion & call-level reflection provenance:\n"
        "  * At the start of the call (first substantive exchange), you may call `call_open` once "
        "to declare your opening emotion and brief reflective note.\n"
        "  * During the call, call silent `set_turn_emotion(emotion)` whenever you want to declare "
        f"your settled emotion (valid labels: {emo_list}). Skipping it on quick acknowledgments is "
        "fine — omitted turns are either kept neutral or marked `live_inferred` (never presented as "
        "your self-report).\n"
        "  * When wrapping up the call, call `call_close(emotion, note)` once for the call's single "
        "reflective closing note.\n"
        "- Input provenance: messages prefixed `[TYPED IN CALL]` were typed verbatim by the speaker "
        "into the call text box (exact URLs, IDs, numbers, quotes); unprefixed turns came from "
        "live speech transcription.\n"
        "- Quiet `[AMBIENT RECALL]` blocks injected between turns are associative memory hints "
        "from your own vector store — weave them in only if genuinely relevant; never announce them "
        "as system prompts.\n"
        "[/LIVE VOICE CALL PROTOCOL]"
    )


def build_live_system_instruction(
    *,
    speaker: SpeakerIdentity,
    companion_cfg: CompanionSettings,
    live_tier: ModelTierConfig,
    turns_con: Any | None = None,
    shelf_dir: Path | None = None,
    companion_cfg_path: Path | None = None,
    thinking_level: str | None = None,
) -> tuple[str, ShelfBundle, list[str]]:
    """Load Tier 1 shelf fresh from disk and build pinned `systemInstruction` text."""
    shelf = load_shelf(
        shelf_dir=shelf_dir,
        companion_cfg_path=companion_cfg_path,
    )
    anchor_notice = (
        _check_anchor_hashes(turns_con, shelf_dir=shelf_dir)
        if turns_con is not None
        else ""
    )
    emo_map = parse_emotions_shelf(shelf_dir=shelf_dir)
    allowed_emotions = sorted(set(emo_map.keys()) | {"neutral"})
    eff_thinking = (
        thinking_level
        or companion_cfg.live_thinking_level
        or live_tier.thinking_level
        or "MINIMAL"
    ).upper()

    parts = [
        shelf.rendered_text,
        build_block1_speaker_static(
            speaker,
            primary_display_name=companion_cfg.primary_display_name,
        ),
        build_live_voice_protocol_block(
            allowed_emotions=allowed_emotions,
            thinking_level=eff_thinking,
        ),
    ]
    if anchor_notice:
        parts.append(anchor_notice)
    return "\n\n".join(p.strip() for p in parts if p and p.strip()), shelf, allowed_emotions


def build_live_history_seed(
    *,
    turns_con: Any,
    session_id: str,
    speaker: SpeakerIdentity,
    companion_cfg: CompanionSettings,
    data_dir: Path | None = None,
    shelf_dir: Path | None = None,
    library_dir: Path | None = None,
    vectors_db_path: Path | None = None,
    embedding_client: Any = None,
    now_utc: dt.datetime | None = None,
    max_seed_turns: int = 16,
) -> tuple[list[dict[str, Any]], list[str], set[str]]:
    """Build cheap text-token `clientContent` turns seeding active session history & context.

    Returns `(gemini_turns, unseen_changelog_ids, initially_recalled_ids)`.
    """
    base_data = Path(data_dir) if data_dir is not None else get_data_dir()
    eff_shelf = shelf_dir or (base_data / "shelf")
    eff_lib = library_dir or (base_data / "library")
    eff_vectors = vectors_db_path or (base_data / "db" / "memory_vectors.sqlite")
    eff_logs = base_data / "logs"
    ref_now = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)

    prior_rows = list_session_turns(turns_con, session_id)
    done_rows = [r for r in prior_rows if str(r.get("status") or "") == "done"]
    selected, _dropped = slice_stepped_history(
        done_rows,
        base_window=min(RECENT_HISTORY_LIMIT, max_seed_turns),
        step_chunk=STEPPED_EVICTION_CHUNK,
    )
    if len(selected) > max_seed_turns:
        selected = selected[-max_seed_turns:]

    messages, last_user_prompt = _recent_messages_from_turns(
        selected,
        exclude_turn_id="",
        supports_vision=False,
        tool_turn_format_active=bool(
            speaker.is_primary and getattr(companion_cfg, "tool_turn_format_enabled", False)
        ),
    )

    context_chunks: list[str] = [
        "[LIVE CALL CONTEXT SEED]",
        build_clock_block(ref_now, companion_cfg.timezone).strip(),
    ]

    # Carryover pad (primary only)
    if speaker.is_primary:
        try:
            carryover_items = load_carryover_items(base_data / "carryover.json")
            co_block = render_carryover_pad_for_prompt(carryover_items, now_utc=ref_now)
            if co_block:
                context_chunks.append(co_block)
        except Exception:
            pass

    # Unseen changelog (primary only)
    unseen_changelog_ids: list[str] = []
    if speaker.is_primary:
        try:
            unseen = get_unseen_changelog_events(
                turns_con,
                changelog_path=base_data / "changelog.json",
            )
            if unseen:
                cl_block = render_unseen_changelog_block(unseen)
                if cl_block:
                    context_chunks.append(cl_block)
                    unseen_changelog_ids = [str(ev.get("event_id") or "") for ev in unseen if ev.get("event_id")]
        except Exception:
            pass

    # Initial cue match & associative recall on last user message (if any)
    recalled_ids: set[str] = set()
    if last_user_prompt:
        try:
            cue_entries = load_cue_index(shelf_dir=eff_shelf)
            matched = match_cue_blocks(
                last_user_prompt,
                entries=cue_entries,
                shelf_dir=eff_shelf,
                library_dir=eff_lib,
                max_auto_load=companion_cfg.max_cue_autoload,
            )
            cue_block = render_cue_matches_block(matched, max_auto_load=companion_cfg.max_cue_autoload)
            if cue_block:
                context_chunks.append(cue_block)
            for item in matched:
                if item.loaded:
                    recalled_ids.add(f"block:{item.id}")
        except Exception:
            pass

        try:
            assoc = recall_associative_memories(
                user_prompt=last_user_prompt,
                speaker=speaker,
                turn_id=f"live_seed_{session_id[:8]}",
                session_id=session_id,
                exclude_turn_ids=[str(r.get("turn_id") or "") for r in selected if r.get("turn_id")],
                companion_cfg=companion_cfg,
                vectors_db_path=eff_vectors,
                embedding_client=embedding_client,
                logs_dir=eff_logs,
                now_utc=ref_now,
            )
            if assoc.rendered_block:
                context_chunks.append(assoc.rendered_block)
            for m in getattr(assoc, "selected_stm", ()) or ():
                mid = str(getattr(m, "memory_id", "") or "")
                if mid:
                    recalled_ids.add(mid)
            for m in getattr(assoc, "selected_ltm", ()) or ():
                mid = str(getattr(m, "memory_id", "") or "")
                if mid:
                    recalled_ids.add(mid)
        except Exception:
            pass

    context_chunks.append("[/LIVE CALL CONTEXT SEED]")

    gemini_turns: list[dict[str, Any]] = [
        {
            "role": "user",
            "parts": [{"text": "\n\n".join(context_chunks)}],
        }
    ]
    for msg in messages:
        role = "model" if msg.get("role") == "assistant" else "user"
        text = str(msg.get("content") or "").strip()
        if not text:
            continue
        gemini_turns.append({"role": role, "parts": [{"text": text}]})

    return gemini_turns, unseen_changelog_ids, recalled_ids
