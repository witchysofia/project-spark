"""Core Gemini Live (`BidiGenerateContent`) WebSocket relay & session state machine.

Handles:
- Session lock (`locks.sqlite`) with periodic heartbeat and unconditional cleanup.
- `BidiGenerateContentSetup` with pinned Tier 1 shelf (`systemInstruction`),
  per-entity prebuilt voice, `inputAudioTranscription` / `outputAudioTranscription`,
  `contextWindowCompression` (`slidingWindow`), and `sessionResumption`.
- Cheap text-token session history & context seeding (`clientContent`).
- Raw binary PCM relay (16 kHz in / 24 kHz out), client silence gate (`audioStreamEnd`),
  and mid-call text box (`typed_in_call` vs `voice_transcription` provenance).
- Full tool dispatch via `_execute_tool_call` (preserving `TurnTaintState` &
  `UrlProvenanceAllowlist`), bounded result excerpts for post-call match verification,
  and explicit logging of `toolCallCancellation` (`status='cancelled'`).
- Barge-in (`interrupted`) immediate browser audio flush + lossless partial turn save.
- Strict emotion provenance (`live_self_report` vs `live_inferred`) + one `call_open` /
  `call_close` reflective pair per call (`host_ended_without_close` on abrupt hang-up).
- Modality-split `cache_telemetry.jsonl` logging + live in-call usage/spend meter.
- Background `post_turn_associative_update` + idle-only `[AMBIENT RECALL]` injection.
- Seamless reconnect on `goAway` / socket drop via `sessionResumptionUpdate.newHandle`.
- Lazy 14-day `live_voice_review_by_utc` stamping on an entity's first completed call.
"""

from __future__ import annotations

import asyncio
import base64
import datetime as dt
import json
import logging
import os
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from companion.auth import SpeakerIdentity
from companion.config import (
    CompanionSettings,
    ModelsConfig,
    ModelTierConfig,
    get_config_dir,
    get_data_dir,
    save_companion_config_updates,
)
from companion.entities import EntityContext
from companion.guards.db import (
    arm_once,
    complete_turn,
    create_turn,
    finish,
    open_locks_db,
    open_turns_db,
)
from companion.live.prompt import (
    build_live_history_seed,
    build_live_system_instruction,
)
from companion.live.tools import (
    LIVE_SILENT_TOOLS,
    LiveCallEmotionState,
    build_live_toolset,
    execute_live_tool_call,
    summarize_tool_result_excerpt,
    to_gemini_live_function_declarations,
)
from companion.llm.classifier import classify_emotion
from companion.llm.client import LLMClient
from companion.memory.associative import (
    post_turn_associative_update,
    recall_associative_memories,
)
from companion.memory.cache_telemetry import record_cache_telemetry_event
from companion.memory.changelog import mark_changelog_events_seen
from companion.memory.usage_rates import (
    compute_event_cost,
    load_brl_per_usd_rate,
    load_model_rates,
    resolve_effective_rate,
)

_logger = logging.getLogger("companion.live.session")

DEFAULT_VOICE_PLACEHOLDER_NOTE = (
    "Placeholder voice on loan (review 14 days after first live call; "
    "audition or explicitly mark waived; stays labeled on loan until auditioned)."
)


def parse_gemini_live_usage(usage_meta: dict[str, Any] | None) -> dict[str, int]:
    """Extract total and modality-split token counts from Gemini Live `usageMetadata`."""
    if not isinstance(usage_meta, dict):
        return {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "thinking_tokens": 0,
            "cache_read_tokens": 0,
            "text_input_tokens": 0,
            "audio_input_tokens": 0,
            "text_output_tokens": 0,
            "audio_output_tokens": 0,
        }

    prompt_total = max(0, int(usage_meta.get("promptTokenCount") or 0))
    resp_total = max(
        0,
        int(
            usage_meta.get("responseTokenCount")
            or usage_meta.get("candidatesTokenCount")
            or 0
        ),
    )
    thinking_total = max(0, int(usage_meta.get("thoughtsTokenCount") or 0))
    cached_total = max(0, int(usage_meta.get("cachedContentTokenCount") or 0))

    text_in = 0
    audio_in = 0
    for det in usage_meta.get("promptTokensDetails") or []:
        if not isinstance(det, dict):
            continue
        mod = str(det.get("modality") or "").strip().upper()
        cnt = max(0, int(det.get("tokenCount") or 0))
        if mod == "AUDIO":
            audio_in += cnt
        elif mod == "TEXT":
            text_in += cnt

    text_out = 0
    audio_out = 0
    for det in usage_meta.get("responseTokensDetails") or []:
        if not isinstance(det, dict):
            continue
        mod = str(det.get("modality") or "").strip().upper()
        cnt = max(0, int(det.get("tokenCount") or 0))
        if mod == "AUDIO":
            audio_out += cnt
        elif mod == "TEXT":
            text_out += cnt

    if text_in == 0 and audio_in == 0 and prompt_total > 0:
        text_in = max(0, prompt_total - cached_total)
    if text_out == 0 and audio_out == 0 and resp_total > 0:
        audio_out = resp_total

    return {
        "prompt_tokens": prompt_total,
        "completion_tokens": resp_total,
        "thinking_tokens": thinking_total,
        "cache_read_tokens": cached_total,
        "text_input_tokens": text_in,
        "audio_input_tokens": audio_in,
        "text_output_tokens": text_out,
        "audio_output_tokens": audio_out,
    }


def maybe_stamp_first_call_voice_review(
    companion_cfg: CompanionSettings,
    *,
    config_dir: Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, str] | None:
    """Stamp `live_voice_review_by_utc` = first completed call + 14 days if currently blank.

    Per Morgana's rule: never invent a review date before a real live call exists; stamp
    it automatically when the first live call finishes with at least one completed turn.
    """
    if str(companion_cfg.live_voice_review_by_utc or "").strip():
        return None
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=dt.timezone.utc)
    else:
        ts = ts.astimezone(dt.timezone.utc)
    review_by = (ts + dt.timedelta(days=14)).strftime("%Y-%m-%dT%H:%M:%SZ")
    updates: dict[str, Any] = {"live_voice_review_by_utc": review_by}
    if not str(companion_cfg.live_voice_note or "").strip():
        updates["live_voice_note"] = DEFAULT_VOICE_PLACEHOLDER_NOTE
    cfg_path = (Path(config_dir) / "companion.json") if config_dir is not None else None
    try:
        save_companion_config_updates(updates, cfg_path=cfg_path)
    except Exception:
        _logger.warning("Could not stamp live_voice_review_by_utc in companion.json", exc_info=True)
        return None
    return {k: str(v) for k, v in updates.items()}


def _build_gemini_ws_url(tier: ModelTierConfig) -> tuple[str, dict[str, str]]:
    endpoint = str(tier.endpoint or "").strip()
    api_key = tier.resolve_api_key()
    headers: dict[str, str] = {}
    if api_key:
        headers["x-goog-api-key"] = api_key
        sep = "&" if "?" in endpoint else "?"
        if "key=" not in endpoint:
            endpoint = f"{endpoint}{sep}key={api_key}"
    return endpoint, headers


def _normalize_live_model_name(model: str) -> str:
    cleaned = str(model or "").strip()
    if cleaned.startswith("models/"):
        return cleaned
    return f"models/{cleaned}"


class LiveVoiceSession:
    """Stateful bidirectional relay bridging one browser call WS to Gemini Live WS."""

    def __init__(
        self,
        *,
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
        session_id: str,
        speaker: SpeakerIdentity,
        models_cfg: ModelsConfig,
        companion_cfg: CompanionSettings,
        live_tier: ModelTierConfig,
        entity_ctx: EntityContext | None = None,
        data_dir: Path | None = None,
        config_dir: Path | None = None,
        upstream_connect: Callable[..., Any] | None = None,
        llm_client: LLMClient | None = None,
        embedding_client: Any = None,
        emotion_classifier_fn: Callable[[str, list[str]], str] | None = None,
        now_fn: Callable[[], dt.datetime] | None = None,
        rates_path: Path | None = None,
    ) -> None:
        self.receive = receive
        self.send = send
        self.session_id = session_id
        self.speaker = speaker
        self.models_cfg = models_cfg
        self.companion_cfg = companion_cfg
        self.live_tier = live_tier
        self.entity_ctx = entity_ctx
        self.data_dir = Path(data_dir) if data_dir is not None else get_data_dir()
        self.config_dir = Path(config_dir) if config_dir is not None else get_config_dir()
        self.upstream_connect = upstream_connect
        self.llm_client = llm_client or LLMClient()
        self.embedding_client = embedding_client
        self.emotion_classifier_fn = emotion_classifier_fn
        self.now_fn = now_fn or (lambda: dt.datetime.now(dt.timezone.utc))
        self.rates_path = rates_path

        self.call_id = f"call_{uuid.uuid4().hex[:10]}"
        self.call_started_mono = time.monotonic()
        self.call_started_utc = self.now_fn()

        self.thinking_level = (
            companion_cfg.live_thinking_level or live_tier.thinking_level or "MINIMAL"
        ).upper()
        self.voice_name = companion_cfg.live_voice_name or live_tier.default_voice or "Puck"

        self._lock_key = f"session:{session_id}"
        self._lock_acquired = False
        self._stop_event = asyncio.Event()
        self._upstream_ws: Any = None
        self._upstream_send_lock = asyncio.Lock()
        self._setup_complete = asyncio.Event()

        self._resumption_handle: str = ""
        self._reconnect_requested = False
        self._reconnect_count = 0

        # Interaction & turn buffering state
        self._model_speaking = False
        self._user_speaking = False
        self._current_user_transcript_parts: list[str] = []
        self._current_assistant_transcript_parts: list[str] = []
        self._current_input_modality: str = "voice_transcription"
        self._current_turn_tool_calls: list[dict[str, Any]] = []
        self._current_turn_seen_tools: dict[tuple[str, str], bool] = {}
        self._active_tool_tasks: dict[str, tuple[str, asyncio.Task[Any]]] = {}
        self._cancelled_tool_ids: set[str] = set()
        self._pending_ambient_recalls: list[str] = []
        self._injected_recall_ids: set[str] = set()
        self._unseen_changelog_ids: list[str] = []
        self._turns_completed = 0
        self._background_tasks: set[asyncio.Task[Any]] = set()

        # Usage counters
        self._latest_turn_usage: dict[str, int] = parse_gemini_live_usage(None)
        self._cumulative_usage: dict[str, int] = parse_gemini_live_usage(None)
        self._cumulative_usd: float | None = None

        # Set up during run()
        self.emotion_state: LiveCallEmotionState | None = None
        self.allowed_emotions: list[str] = ["neutral"]
        self._tool_schemas: list[dict[str, Any]] = []
        self._tool_handlers: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {}
        self._taint_state: Any = None
        self._url_allowlist: Any = None
        self._security_cfg: Any = None
        self._system_instruction: str = ""

    async def _send_browser_json(self, payload: dict[str, Any]) -> None:
        try:
            await self.send(
                {
                    "type": "websocket.send",
                    "text": json.dumps(payload, ensure_ascii=False),
                }
            )
        except Exception:
            self._stop_event.set()

    async def _send_browser_bytes(self, data: bytes) -> None:
        try:
            await self.send({"type": "websocket.send", "bytes": data})
        except Exception:
            self._stop_event.set()

    async def _send_upstream_json(self, payload: dict[str, Any]) -> None:
        ws = self._upstream_ws
        if ws is None:
            return
        raw = json.dumps(payload, ensure_ascii=False)
        async with self._upstream_send_lock:
            await ws.send(raw)

    def _acquire_session_lock_sync(self) -> bool:
        locks_con = open_locks_db(self.data_dir / "db" / "locks.sqlite")
        try:
            return arm_once(
                locks_con,
                self._lock_key,
                stale_after_s=120.0,
                owner_meta={
                    "kind": "gemini_live",
                    "call_id": self.call_id,
                    "pid": os.getpid(),
                },
                reclaim_if_dead_pid=True,
            )
        finally:
            locks_con.close()

    def _refresh_session_lock_sync(self) -> None:
        locks_con = open_locks_db(self.data_dir / "db" / "locks.sqlite")
        try:
            locks_con.execute(
                "UPDATE active_locks SET started_at = ? WHERE key = ?",
                (time.time(), self._lock_key),
            )
            locks_con.commit()
        finally:
            locks_con.close()

    def _release_session_lock_sync(self) -> None:
        locks_con = open_locks_db(self.data_dir / "db" / "locks.sqlite")
        try:
            finish(locks_con, self._lock_key)
        finally:
            locks_con.close()

    async def _lock_heartbeat_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                await asyncio.wait_for(self._stop_event.wait(), timeout=30.0)
                return
            except asyncio.TimeoutError:
                pass
            try:
                await asyncio.to_thread(self._refresh_session_lock_sync)
            except Exception:
                _logger.warning("Live call lock heartbeat failed", exc_info=True)

            # Enforce hard safety cap (`live_max_call_minutes`)
            elapsed_min = (time.monotonic() - self.call_started_mono) / 60.0
            max_min = max(1, int(self.companion_cfg.live_max_call_minutes))
            if elapsed_min >= max_min:
                await self._send_browser_json(
                    {
                        "type": "status",
                        "state": "ended",
                        "detail": f"Reached configured safety limit ({max_min} min).",
                    }
                )
                self._stop_event.set()
                return
            if max_min > 2 and (max_min - 2) <= elapsed_min < (max_min - 1.4):
                await self._send_browser_json(
                    {
                        "type": "warning",
                        "detail": f"Call approaching {max_min}-minute safety cap.",
                    }
                )

    def _build_setup_payload(self, *, resumption_handle: str = "") -> dict[str, Any]:
        gen_cfg: dict[str, Any] = {
            "responseModalities": ["AUDIO"],
            "speechConfig": {
                "voiceConfig": {
                    "prebuiltVoiceConfig": {
                        "voiceName": self.voice_name,
                    }
                }
            },
            "thinkingConfig": {
                "thinkingLevel": self.thinking_level,
            },
        }
        lang_codes = list(getattr(self.companion_cfg, "live_input_language_codes", ()) or ())
        setup: dict[str, Any] = {
            "model": _normalize_live_model_name(self.live_tier.model),
            "generationConfig": gen_cfg,
            "systemInstruction": {
                "parts": [{"text": self._system_instruction}],
            },
            "inputAudioTranscription": (
                {"languageCodes": lang_codes} if lang_codes else {}
            ),
            "outputAudioTranscription": {},
            "contextWindowCompression": {
                "triggerTokens": str(int(self.companion_cfg.live_compression_trigger_tokens)),
                "slidingWindow": {
                    "targetTokens": str(int(self.companion_cfg.live_compression_target_tokens)),
                },
            },
            "sessionResumption": (
                {"handle": resumption_handle} if resumption_handle else {}
            ),
        }
        live_tools = to_gemini_live_function_declarations(
            self._tool_schemas, thinking_level=self.thinking_level
        )
        if live_tools:
            setup["tools"] = live_tools
        return {"setup": setup}

    def _prepare_initial_state_sync(self) -> list[dict[str, Any]]:
        shelf_dir = self.data_dir / "shelf"
        cfg_path = self.config_dir / "companion.json"
        con = open_turns_db(self.data_dir / "db" / "turns.sqlite")
        try:
            sys_inst, _shelf, allowed_emotions = build_live_system_instruction(
                speaker=self.speaker,
                companion_cfg=self.companion_cfg,
                live_tier=self.live_tier,
                turns_con=con,
                shelf_dir=shelf_dir,
                companion_cfg_path=cfg_path if cfg_path.is_file() else None,
                thinking_level=self.thinking_level,
            )
            self._system_instruction = sys_inst
            self.allowed_emotions = allowed_emotions
            self.emotion_state = LiveCallEmotionState(allowed_emotions=set(allowed_emotions))

            (
                self._tool_schemas,
                self._tool_handlers,
                self._taint_state,
                self._url_allowlist,
                self._security_cfg,
            ) = build_live_toolset(
                speaker=self.speaker,
                companion_cfg=self.companion_cfg,
                models_cfg=self.models_cfg,
                session_id=self.session_id,
                emotion_state=self.emotion_state,
                data_dir=self.data_dir,
                config_dir=self.config_dir,
                embedding_client=self.embedding_client,
                llm_client=self.llm_client,
                now_fn=self.now_fn,
            )

            seed_turns, unseen_ids, recalled_ids = build_live_history_seed(
                turns_con=con,
                session_id=self.session_id,
                speaker=self.speaker,
                companion_cfg=self.companion_cfg,
                data_dir=self.data_dir,
                shelf_dir=shelf_dir,
                library_dir=self.data_dir / "library",
                vectors_db_path=self.data_dir / "db" / "memory_vectors.sqlite",
                embedding_client=self.embedding_client,
                now_utc=self.now_fn(),
            )
            self._unseen_changelog_ids = unseen_ids
            self._injected_recall_ids.update(recalled_ids)
            return seed_turns
        finally:
            con.close()

    async def _flush_pending_ambient_recalls_if_idle(self) -> None:
        if (
            self._model_speaking
            or self._user_speaking
            or self._active_tool_tasks
            or not self._pending_ambient_recalls
            or self._upstream_ws is None
        ):
            return
        blocks = list(self._pending_ambient_recalls)
        self._pending_ambient_recalls.clear()
        combined = "\n\n".join(blocks)
        await self._send_upstream_json(
            {
                "clientContent": {
                    "turns": [
                        {
                            "role": "user",
                            "parts": [{"text": f"[AMBIENT RECALL]\n{combined}\n[/AMBIENT RECALL]"}],
                        }
                    ],
                    "turnComplete": False,
                }
            }
        )
        await self._send_browser_json({"type": "ambient_recall", "count": len(blocks)})

    def _classify_inferred_emotion_sync(self, assistant_text: str) -> str:
        if self.emotion_classifier_fn is not None:
            try:
                guess = str(self.emotion_classifier_fn(assistant_text, self.allowed_emotions) or "").strip().lower()
                if guess in self.allowed_emotions:
                    return guess
            except Exception:
                pass
        if not assistant_text.strip():
            return "neutral"
        try:
            res = classify_emotion(
                assistant_text,
                allowed_emotions=self.allowed_emotions,
                client=self.llm_client,
                models_cfg=self.models_cfg,
            )
            val = str(getattr(res, "emotion", "") or "").strip().lower()
            if val in self.allowed_emotions:
                return val
        except Exception:
            pass
        return "neutral"

    def _persist_turn_and_telemetry_sync(
        self,
        *,
        user_text: str,
        assistant_text: str,
        input_modality: str,
        interrupted: bool,
        tool_calls: list[dict[str, Any]],
        usage: dict[str, int],
        call_close_status: str = "",
    ) -> dict[str, Any]:
        assert self.emotion_state is not None
        now = self.now_fn()
        turn_index = self._turns_completed

        # Determine emotion + strict provenance (`live_self_report` vs `live_inferred`)
        if self.emotion_state.current_turn_emotion:
            emotion = self.emotion_state.current_turn_emotion
            emotion_source = "live_self_report"
        else:
            emotion = self._classify_inferred_emotion_sync(assistant_text)
            emotion_source = "live_inferred"

        shadow_parts: list[str] = []
        if self.emotion_state.call_open_note and turn_index == 0:
            shadow_parts.append(f"[call_open] {self.emotion_state.call_open_note}")
        if self.emotion_state.call_close_note and self.emotion_state.call_closed:
            shadow_parts.append(f"[call_close] {self.emotion_state.call_close_note}")
        shadow_note = "\n".join(shadow_parts).strip()

        user_meta: dict[str, Any] = {
            "transport": "gemini_live",
            "call_id": self.call_id,
            "input_modality": input_modality,
        }
        assistant_meta: dict[str, Any] = {
            "transport": "gemini_live",
            "call_id": self.call_id,
            "input_modality": input_modality,
        }
        if interrupted:
            assistant_meta["interrupted"] = True
        if call_close_status:
            assistant_meta["call_close_status"] = call_close_status

        taint_sources = (
            sorted(self._taint_state.sources)
            if self._taint_state is not None and getattr(self._taint_state, "sources", None)
            else []
        )

        turns_db = self.data_dir / "db" / "turns.sqlite"
        con = open_turns_db(turns_db)
        user_turn_id = ""
        assistant_turn_id = ""
        try:
            if user_text.strip():
                u_row = create_turn(
                    con,
                    session_id=self.session_id,
                    role="user",
                    status="done",
                    content=user_text.strip(),
                    chip_id=self.live_tier.chip_id,
                    model=self.live_tier.model,
                    endpoint=self.live_tier.endpoint,
                    speaker=self.speaker.display_name,
                    initiative_meta=json.dumps(user_meta, ensure_ascii=False),
                    speaker_username_at_turn=self.speaker.username,
                    trust_tier_at_turn=self.speaker.trust_tier,
                )
                user_turn_id = str(u_row["turn_id"])

            a_pending = create_turn(
                con,
                session_id=self.session_id,
                role="assistant",
                status="pending",
                content="",
                chip_id=self.live_tier.chip_id,
                model=self.live_tier.model,
                endpoint=self.live_tier.endpoint,
                initiative_meta=json.dumps(assistant_meta, ensure_ascii=False),
                speaker_username_at_turn=self.speaker.username,
                trust_tier_at_turn=self.speaker.trust_tier,
            )
            assistant_turn_id = str(a_pending["turn_id"])

            complete_turn(
                con,
                assistant_turn_id,
                status="done",
                content=assistant_text.strip() or ("(interrupted)" if interrupted else ""),
                shadow_note=shadow_note,
                emotion=emotion,
                emotion_source=emotion_source,
                opened_emotion=self.emotion_state.call_open_emotion if turn_index == 0 else "",
                taint_sources=taint_sources,
                tool_calls=tool_calls,
                chip_id=self.live_tier.chip_id,
                model=self.live_tier.model,
                endpoint=self.live_tier.endpoint,
                prompt_tokens=usage["prompt_tokens"],
                completion_tokens=usage["completion_tokens"],
            )

            if self._unseen_changelog_ids:
                mark_changelog_events_seen(con, self._unseen_changelog_ids)
                self._unseen_changelog_ids = []
        finally:
            con.close()

        # Log modality-split telemetry to cache_telemetry.jsonl
        cache_status = (
            "reported_hit"
            if usage["cache_read_tokens"] > 0
            else (
                "reported_zero_hit"
                if usage["prompt_tokens"] > 0
                else "provider_not_reported"
            )
        )
        ev = record_cache_telemetry_event(
            turn_id=assistant_turn_id,
            session_id=self.session_id,
            session_turn_index=turn_index,
            round_index=0,
            chip_id=self.live_tier.chip_id,
            model=self.live_tier.model,
            provider=self.live_tier.provider,
            endpoint=self.live_tier.endpoint,
            prompt_tokens=usage["prompt_tokens"],
            completion_tokens=usage["completion_tokens"],
            thinking_tokens=usage["thinking_tokens"],
            cache_read_tokens=usage["cache_read_tokens"],
            uncached_input_tokens=max(0, usage["prompt_tokens"] - usage["cache_read_tokens"]),
            cache_reporting_status=cache_status,
            layout_version="live_v1",
            operation="live_voice_turn",
            text_input_tokens=usage["text_input_tokens"],
            audio_input_tokens=usage["audio_input_tokens"],
            text_output_tokens=usage["text_output_tokens"],
            audio_output_tokens=usage["audio_output_tokens"],
            call_id=self.call_id,
            call_duration_s=time.monotonic() - self.call_started_mono,
            stats_dir=self.data_dir / "stats",
            now_utc=now,
        )

        # Compute live spend if a rate entry exists in model_rates.json
        rates = load_model_rates(self.rates_path)
        active_rate = resolve_effective_rate(
            rates,
            provider=self.live_tier.provider,
            model=self.live_tier.model,
            at_utc=now,
        )
        cost = compute_event_cost(ev, active_rate)
        brl_per_usd = load_brl_per_usd_rate(self.rates_path, rate_entry=active_rate)

        self.emotion_state.reset_turn()
        self._turns_completed += 1

        return {
            "user_turn_id": user_turn_id,
            "assistant_turn_id": assistant_turn_id,
            "user_text": user_text.strip(),
            "assistant_text": assistant_text.strip(),
            "input_modality": input_modality,
            "emotion": emotion,
            "emotion_source": emotion_source,
            "interrupted": interrupted,
            "tool_calls": tool_calls,
            "shadow_note": shadow_note,
            "call_close_status": call_close_status,
            "cost": cost,
            "brl_per_usd": brl_per_usd,
        }

    def _post_turn_associative_and_ambient_sync(
        self,
        *,
        user_turn_id: str,
        assistant_turn_id: str,
        user_text: str,
        tool_calls: list[dict[str, Any]],
    ) -> str:
        """Run post-turn STM/LTP/pointer update + optional ambient recall lookup."""
        turns_db = self.data_dir / "db" / "turns.sqlite"
        vectors_db = self.data_dir / "db" / "memory_vectors.sqlite"
        now = self.now_fn()

        con = open_turns_db(turns_db)
        try:
            executed_names = sorted(
                {str(tc.get("name") or "") for tc in tool_calls if tc.get("status") == "completed"}
            )
            executed_pairs = [
                (str(tc.get("name") or ""), dict(tc.get("args") or {}))
                for tc in tool_calls
                if tc.get("status") == "completed"
            ]
            try:
                post_turn_associative_update(
                    turns_con=con,
                    session_id=self.session_id,
                    user_turn_id=user_turn_id or None,
                    assistant_turn_id=assistant_turn_id,
                    speaker=self.speaker,
                    recall_result=None,
                    executed_tool_names=executed_names,
                    executed_tool_calls=executed_pairs,
                    carryover_block="",
                    carryover_count=0,
                    matched_cues_block="",
                    cue_autoload_count=0,
                    companion_cfg=self.companion_cfg,
                    vectors_db_path=vectors_db,
                    library_dir=self.data_dir / "library",
                    shelf_dir=self.data_dir / "shelf",
                    attachments_dir=self.data_dir / "attachments",
                    stats_dir=self.data_dir / "stats",
                    switches_dir=self.data_dir / "switches",
                    logs_dir=self.data_dir / "logs",
                    embedding_client=self.embedding_client,
                    llm_client=self.llm_client,
                    models_cfg=self.models_cfg,
                    now_utc=now,
                )
            except Exception:
                _logger.warning("Live post_turn_associative_update failed non-fatally", exc_info=True)
        finally:
            con.close()

        if not self.companion_cfg.live_ambient_recall_enabled or not user_text.strip():
            return ""
        try:
            res = recall_associative_memories(
                user_prompt=user_text,
                speaker=self.speaker,
                turn_id=f"live_amb_{assistant_turn_id[:8]}",
                session_id=self.session_id,
                exclude_turn_ids=[t for t in (user_turn_id, assistant_turn_id) if t],
                companion_cfg=self.companion_cfg,
                vectors_db_path=vectors_db,
                embedding_client=self.embedding_client,
                logs_dir=self.data_dir / "logs",
                now_utc=now,
            )
            if not res.rendered_block:
                return ""
            new_ids: list[str] = []
            for item in list(getattr(res, "selected_stm", ()) or ()) + list(
                getattr(res, "selected_ltm", ()) or ()
            ):
                mid = str(getattr(item, "memory_id", "") or "")
                if mid and mid not in self._injected_recall_ids:
                    new_ids.append(mid)
            if not new_ids:
                return ""
            self._injected_recall_ids.update(new_ids)
            return res.rendered_block
        except Exception:
            _logger.warning("Live ambient recall failed non-fatally", exc_info=True)
            return ""

    async def _finalize_current_turn(
        self,
        *,
        interrupted: bool = False,
        call_close_status: str = "",
    ) -> None:
        user_text = "".join(self._current_user_transcript_parts).strip()
        assistant_text = "".join(self._current_assistant_transcript_parts).strip()
        tool_calls = list(self._current_turn_tool_calls)
        input_modality = self._current_input_modality
        usage = dict(self._latest_turn_usage)

        self._current_user_transcript_parts.clear()
        self._current_assistant_transcript_parts.clear()
        self._current_turn_tool_calls.clear()
        self._current_turn_seen_tools.clear()
        self._current_input_modality = "voice_transcription"
        self._latest_turn_usage = parse_gemini_live_usage(None)
        self._model_speaking = False

        if not assistant_text and not tool_calls and not interrupted and not call_close_status:
            # Keep user_text buffered if Gemini emitted a premature turnComplete before speaking.
            if user_text:
                self._current_user_transcript_parts = [user_text]
                self._current_input_modality = input_modality
            await self._flush_pending_ambient_recalls_if_idle()
            return

        import re as _re

        assistant_text = _re.sub(r"</?(?:emotion|shadow)[^>]*>", "", assistant_text).strip()
        persisted = await asyncio.to_thread(
            self._persist_turn_and_telemetry_sync,
            user_text=user_text,
            assistant_text=assistant_text,
            input_modality=input_modality,
            interrupted=interrupted,
            tool_calls=tool_calls,
            usage=usage,
            call_close_status=call_close_status,
        )

        # Accumulate call totals
        for k, v in usage.items():
            self._cumulative_usage[k] = self._cumulative_usage.get(k, 0) + v
        cost_info = persisted["cost"]
        if cost_info.get("priced") and cost_info.get("total_cost") is not None:
            self._cumulative_usd = (self._cumulative_usd or 0.0) + float(cost_info["total_cost"])

        await self._send_browser_json(
            {
                "type": "turn_finalized",
                "user_turn_id": persisted["user_turn_id"],
                "assistant_turn_id": persisted["assistant_turn_id"],
                "user_text": persisted["user_text"],
                "assistant_text": persisted["assistant_text"],
                "input_modality": persisted["input_modality"],
                "emotion": persisted["emotion"],
                "emotion_source": persisted["emotion_source"],
                "interrupted": persisted["interrupted"],
                "tool_calls": persisted["tool_calls"],
                "shadow_note": persisted["shadow_note"],
                "call_close_status": persisted["call_close_status"],
            }
        )
        brl_rate = persisted.get("brl_per_usd")
        est_usd = round(self._cumulative_usd, 6) if self._cumulative_usd is not None else None
        est_brl = (
            round(self._cumulative_usd * float(brl_rate), 4)
            if self._cumulative_usd is not None and brl_rate is not None
            else None
        )
        await self._send_browser_json(
            {
                "type": "usage_update",
                "turn_usage": usage,
                "call_usage": dict(self._cumulative_usage),
                "estimated_usd": est_usd,
                "estimated_brl": est_brl,
                "brl_per_usd": brl_rate,
                "duration_s": round(time.monotonic() - self.call_started_mono, 1),
            }
        )

        # Fire non-blocking post-turn associative indexing + ambient recall
        async def _bg_assoc() -> None:
            ambient_block = await asyncio.to_thread(
                self._post_turn_associative_and_ambient_sync,
                user_turn_id=persisted["user_turn_id"],
                assistant_turn_id=persisted["assistant_turn_id"],
                user_text=persisted["user_text"],
                tool_calls=persisted["tool_calls"],
            )
            if ambient_block:
                self._pending_ambient_recalls.append(ambient_block)
                await self._flush_pending_ambient_recalls_if_idle()

        task = asyncio.create_task(_bg_assoc())
        self._background_tasks.add(task)
        task.add_done_callback(self._background_tasks.discard)

        await self._flush_pending_ambient_recalls_if_idle()

    async def _handle_tool_call_message(self, tool_call_msg: dict[str, Any]) -> None:
        fn_calls = tool_call_msg.get("functionCalls") or []
        if not fn_calls:
            return
        names = [str(fc.get("name") or "") for fc in fn_calls if isinstance(fc, dict)]
        non_silent = [n for n in names if n not in LIVE_SILENT_TOOLS]
        if non_silent:
            await self._send_browser_json({"type": "tool_start", "tools": non_silent})

        responses: list[dict[str, Any]] = []
        turn_scope = f"{self.call_id}_t{self._turns_completed}"

        for fc in fn_calls:
            if not isinstance(fc, dict):
                continue
            cid = str(fc.get("id") or uuid.uuid4().hex[:8])
            name = str(fc.get("name") or "").strip()
            args = fc.get("args") if isinstance(fc.get("args"), dict) else {}

            if cid in self._cancelled_tool_ids:
                continue

            async def _run_one(
                _cid: str = cid, _name: str = name, _args: dict[str, Any] = args
            ) -> dict[str, Any]:
                return await asyncio.to_thread(
                    execute_live_tool_call,
                    call_id=_cid,
                    name=_name,
                    arguments=_args,
                    handlers=self._tool_handlers,
                    seen_tools=self._current_turn_seen_tools,
                    turn_id=turn_scope,
                    speaker=self.speaker,
                    taint_state=self._taint_state,
                    url_allowlist=self._url_allowlist,
                    security_cfg=self._security_cfg,
                    drafts_dir=self.data_dir / "drafts",
                )

            task = asyncio.create_task(_run_one())
            self._active_tool_tasks[cid] = (name, task)
            try:
                result = await task
            except asyncio.CancelledError:
                self._cancelled_tool_ids.add(cid)
                self._current_turn_tool_calls.append(
                    {
                        "call_id": cid,
                        "name": name,
                        "args": args,
                        "status": "cancelled",
                        "cancelled_at_utc": self.now_fn().strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                )
                continue
            finally:
                self._active_tool_tasks.pop(cid, None)

            if cid in self._cancelled_tool_ids:
                # Cancelled while finishing — drop toolResponse, ensure cancellation logged
                if not any(
                    item.get("call_id") == cid and item.get("status") == "cancelled"
                    for item in self._current_turn_tool_calls
                ):
                    self._current_turn_tool_calls.append(
                        {
                            "call_id": cid,
                            "name": name,
                            "args": args,
                            "status": "cancelled",
                            "cancelled_at_utc": self.now_fn().strftime("%Y-%m-%dT%H:%M:%SZ"),
                        }
                    )
                continue

            status_val = "error" if (isinstance(result, dict) and result.get("status") == "error") else "completed"
            self._current_turn_tool_calls.append(
                {
                    "call_id": cid,
                    "name": name,
                    "args": args,
                    "status": status_val,
                    "result_excerpt": summarize_tool_result_excerpt(name, result),
                    "completed_at_utc": self.now_fn().strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
            )
            resp_item: dict[str, Any] = {
                "id": cid,
                "name": name,
                "response": result if isinstance(result, dict) else {"result": result},
            }
            if name in LIVE_SILENT_TOOLS:
                resp_item["scheduling"] = "SILENT"
            responses.append(resp_item)

            if name in ("set_turn_emotion", "call_open", "call_close") and status_val == "completed":
                assert self.emotion_state is not None
                await self._send_browser_json(
                    {
                        "type": "emotion_declared",
                        "emotion": self.emotion_state.last_declared_emotion,
                        "emotion_source": "live_self_report",
                    }
                )

        if non_silent:
            await self._send_browser_json({"type": "tool_done", "tools": non_silent})

        if responses:
            await self._send_upstream_json({"toolResponse": {"functionResponses": responses}})

    async def _handle_tool_call_cancellation(self, cancel_msg: dict[str, Any]) -> None:
        ids = [str(i) for i in (cancel_msg.get("ids") or []) if i]
        if not ids:
            return
        for cid in ids:
            self._cancelled_tool_ids.add(cid)
            entry = self._active_tool_tasks.get(cid)
            if entry is not None:
                _name, task = entry
                task.cancel()
            elif not any(item.get("call_id") == cid for item in self._current_turn_tool_calls):
                self._current_turn_tool_calls.append(
                    {
                        "call_id": cid,
                        "name": "unknown",
                        "args": {},
                        "status": "cancelled",
                        "cancelled_at_utc": self.now_fn().strftime("%Y-%m-%dT%H:%M:%SZ"),
                    }
                )
        await self._send_browser_json({"type": "tool_cancelled", "ids": ids})

    async def _upstream_recv_loop(self, ws: Any) -> None:
        async for raw_msg in ws:
            if self._stop_event.is_set():
                break
            if isinstance(raw_msg, bytes):
                try:
                    data = json.loads(raw_msg.decode("utf-8"))
                except Exception:
                    continue
            else:
                try:
                    data = json.loads(raw_msg)
                except Exception:
                    continue

            if not isinstance(data, dict):
                continue

            if "setupComplete" in data:
                self._setup_complete.set()
                continue

            if "sessionResumptionUpdate" in data:
                upd = data["sessionResumptionUpdate"]
                if isinstance(upd, dict) and upd.get("newHandle"):
                    self._resumption_handle = str(upd["newHandle"])
                continue

            if "goAway" in data:
                self._reconnect_requested = True
                await self._send_browser_json(
                    {"type": "status", "state": "reconnecting", "detail": "Rotating Live session..."}
                )
                break

            if "usageMetadata" in data and isinstance(data["usageMetadata"], dict):
                self._latest_turn_usage = parse_gemini_live_usage(data["usageMetadata"])

            if "toolCallCancellation" in data and isinstance(data["toolCallCancellation"], dict):
                await self._handle_tool_call_cancellation(data["toolCallCancellation"])
                continue

            if "toolCall" in data and isinstance(data["toolCall"], dict):
                await self._handle_tool_call_message(data["toolCall"])
                continue

            sc = data.get("serverContent")
            if not isinstance(sc, dict):
                continue

            # Input transcription (user speech)
            in_tr = sc.get("inputTranscription")
            if isinstance(in_tr, dict) and in_tr.get("text"):
                chunk = str(in_tr["text"])
                self._current_user_transcript_parts.append(chunk)
                await self._send_browser_json(
                    {
                        "type": "transcript_delta",
                        "role": "user",
                        "text": "".join(self._current_user_transcript_parts),
                        "input_modality": self._current_input_modality,
                    }
                )

            # Output transcription (resident speech)
            out_tr = sc.get("outputTranscription")
            if isinstance(out_tr, dict) and out_tr.get("text"):
                chunk = str(out_tr["text"])
                self._current_assistant_transcript_parts.append(chunk)
                await self._send_browser_json(
                    {
                        "type": "transcript_delta",
                        "role": "assistant",
                        "text": "".join(self._current_assistant_transcript_parts),
                    }
                )

            # Audio output chunks (24 kHz PCM -> raw binary frame to browser)
            mt = sc.get("modelTurn")
            if isinstance(mt, dict):
                for part in mt.get("parts") or []:
                    if not isinstance(part, dict):
                        continue
                    inline = part.get("inlineData")
                    if isinstance(inline, dict) and inline.get("data"):
                        mime = str(inline.get("mimeType") or "")
                        if "audio" in mime or not mime:
                            if not self._model_speaking:
                                self._model_speaking = True
                                await self._send_browser_json({"type": "status", "state": "speaking"})
                            try:
                                pcm = base64.b64decode(inline["data"])
                            except Exception:
                                pcm = b""
                            if pcm:
                                await self._send_browser_bytes(pcm)

            # Barge-in interruption
            if sc.get("interrupted"):
                self._model_speaking = False
                await self._send_browser_json({"type": "audio_clear"})
                await self._finalize_current_turn(interrupted=True)
                await self._send_browser_json({"type": "status", "state": "listening"})
                continue

            # Turn completion check (tracks interactionStatus when thinking_level != MINIMAL)
            interaction_status = str(sc.get("interactionStatus") or "").strip().upper()
            is_done = bool(sc.get("turnComplete"))
            if self.thinking_level != "MINIMAL" and interaction_status:
                is_done = interaction_status == "IDLE"

            if is_done:
                await self._finalize_current_turn(interrupted=False)
                await self._send_browser_json({"type": "status", "state": "listening"})

    async def _browser_recv_loop(self) -> None:
        while not self._stop_event.is_set():
            msg = await self.receive()
            mtype = msg.get("type")
            if mtype == "websocket.disconnect":
                self._stop_event.set()
                return
            if mtype != "websocket.receive":
                continue

            raw_bytes = msg.get("bytes")
            if raw_bytes:
                self._user_speaking = True
                if self._upstream_ws is not None and self._setup_complete.is_set():
                    b64 = base64.b64encode(raw_bytes).decode("ascii")
                    await self._send_upstream_json(
                        {
                            "realtimeInput": {
                                "audio": {
                                    "mimeType": "audio/pcm;rate=16000",
                                    "data": b64,
                                }
                            }
                        }
                    )
                continue

            raw_text = msg.get("text")
            if not raw_text:
                continue
            try:
                ctrl = json.loads(raw_text)
            except Exception:
                continue
            if not isinstance(ctrl, dict):
                continue

            ctype = str(ctrl.get("type") or "").strip().lower()
            if ctype == "audio_stream_end":
                self._user_speaking = False
                if self._upstream_ws is not None and self._setup_complete.is_set():
                    await self._send_upstream_json({"realtimeInput": {"audioStreamEnd": True}})
                await self._flush_pending_ambient_recalls_if_idle()
            elif ctype == "text_input":
                text = str(ctrl.get("text") or "").strip()
                if text and self._upstream_ws is not None and self._setup_complete.is_set():
                    self._user_speaking = False
                    self._current_input_modality = "typed_in_call"
                    self._current_user_transcript_parts = [text]
                    await self._send_browser_json(
                        {
                            "type": "transcript_delta",
                            "role": "user",
                            "text": text,
                            "input_modality": "typed_in_call",
                        }
                    )
                    await self._send_upstream_json(
                        {
                            "clientContent": {
                                "turns": [
                                    {
                                        "role": "user",
                                        "parts": [{"text": f"[TYPED IN CALL]\n{text}"}],
                                    }
                                ],
                                "turnComplete": True,
                            }
                        }
                    )
            elif ctype == "wrap_up":
                # Optional secondary button: give resident a closing beat for `call_close`
                if self._upstream_ws is not None and self._setup_complete.is_set():
                    await self._send_upstream_json(
                        {
                            "clientContent": {
                                "turns": [
                                    {
                                        "role": "user",
                                        "parts": [
                                            {
                                                "text": (
                                                    "[CALL WRAP-UP CUE] The host is ready to end the call. "
                                                    "Say goodbye briefly and call `call_close(emotion, note)` if you wish."
                                                )
                                            }
                                        ],
                                    }
                                ],
                                "turnComplete": True,
                            }
                        }
                    )
            elif ctype == "hang_up":
                # Immediate default hang-up: never delay Sofia
                self._stop_event.set()
                return

    async def _connect_upstream(self) -> Any:
        url, headers = _build_gemini_ws_url(self.live_tier)
        if self.upstream_connect is not None:
            return self.upstream_connect(url, headers)
        import websockets

        return websockets.connect(
            url,
            additional_headers=headers,
            max_size=16 * 1024 * 1024,
            ping_interval=20,
            ping_timeout=20,
        )

    async def run(self) -> None:
        # 1. Acquire session lock
        acquired = await asyncio.to_thread(self._acquire_session_lock_sync)
        if not acquired:
            await self._send_browser_json(
                {
                    "type": "error",
                    "detail": "This session already has an active turn or call running.",
                }
            )
            await self.send({"type": "websocket.close", "code": 4409, "reason": "Session locked"})
            return
        self._lock_acquired = True

        heartbeat_task = asyncio.create_task(self._lock_heartbeat_loop())
        browser_task: asyncio.Task[Any] | None = None

        try:
            await self._send_browser_json(
                {
                    "type": "status",
                    "state": "connecting",
                    "call_id": self.call_id,
                    "voice_name": self.voice_name,
                    "voice_note": self.companion_cfg.live_voice_note,
                    "voice_review_by_utc": self.companion_cfg.live_voice_review_by_utc,
                    "silence_gate_default": self.companion_cfg.live_client_silence_gate,
                }
            )

            seed_turns = await asyncio.to_thread(self._prepare_initial_state_sync)
            browser_task = asyncio.create_task(self._browser_recv_loop())

            seeded = False
            while not self._stop_event.is_set():
                self._setup_complete.clear()
                self._reconnect_requested = False

                try:
                    cm = await self._connect_upstream()
                    async with cm as upstream_ws:
                        self._upstream_ws = upstream_ws
                        await self._send_upstream_json(
                            self._build_setup_payload(resumption_handle=self._resumption_handle)
                        )
                        recv_task = asyncio.create_task(self._upstream_recv_loop(upstream_ws))
                        try:
                            await asyncio.wait_for(self._setup_complete.wait(), timeout=20.0)
                        except asyncio.TimeoutError:
                            recv_task.cancel()
                            raise RuntimeError("Timed out waiting for Gemini Live setupComplete")

                        if not seeded and seed_turns:
                            await self._send_upstream_json(
                                {
                                    "clientContent": {
                                        "turns": seed_turns,
                                        "turnComplete": False,
                                    }
                                }
                            )
                            seeded = True

                        await self._send_browser_json({"type": "status", "state": "listening"})

                        stop_waiter = asyncio.create_task(self._stop_event.wait())
                        done, pending = await asyncio.wait(
                            {recv_task, stop_waiter},
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        for p in pending:
                            p.cancel()
                            try:
                                await p
                            except asyncio.CancelledError:
                                pass
                except Exception as exc:
                    if self._stop_event.is_set():
                        break
                    _logger.warning("Gemini Live upstream connection error: %s", exc)
                    if self._resumption_handle and self._reconnect_count < 3:
                        self._reconnect_requested = True
                    else:
                        await self._send_browser_json(
                            {"type": "error", "detail": f"Live connection failed: {exc}"}
                        )
                        break
                finally:
                    self._upstream_ws = None

                if self._reconnect_requested and not self._stop_event.is_set():
                    self._reconnect_count += 1
                    await asyncio.sleep(0.5)
                    continue
                break

            # Flush any partial turn and honestly record `host_ended_without_close` if unclosed
            assert self.emotion_state is not None
            close_status = (
                "resident_closed"
                if self.emotion_state.call_closed
                else ("host_ended_without_close" if self._turns_completed > 0 or self._current_assistant_transcript_parts else "")
            )
            if (
                self._current_user_transcript_parts
                or self._current_assistant_transcript_parts
                or self._current_turn_tool_calls
            ):
                await self._finalize_current_turn(
                    interrupted=bool(self._model_speaking),
                    call_close_status=close_status,
                )

            # Wait briefly for in-flight associative indexing tasks
            if self._background_tasks:
                await asyncio.wait(list(self._background_tasks), timeout=5.0)

            # Lazy 14-day voice review stamping after the entity's first completed live call
            review_stamped: dict[str, str] | None = None
            if self._turns_completed >= 1:
                review_stamped = await asyncio.to_thread(
                    maybe_stamp_first_call_voice_review,
                    self.companion_cfg,
                    config_dir=self.config_dir,
                    now_utc=self.now_fn(),
                )

            await self._send_browser_json(
                {
                    "type": "call_ended",
                    "call_id": self.call_id,
                    "turns_completed": self._turns_completed,
                    "call_close_status": close_status or "no_turns",
                    "voice_review_stamped": review_stamped,
                }
            )
        finally:
            self._stop_event.set()
            heartbeat_task.cancel()
            if browser_task is not None and not browser_task.done():
                browser_task.cancel()
            for task in list(self._background_tasks):
                if not task.done():
                    task.cancel()
            if self._lock_acquired:
                try:
                    # Synchronous 1ms SQLite delete so asyncio.CancelledError on abrupt WS
                    # disconnect can never abort lock cleanup and leave a stale 409 lock.
                    self._release_session_lock_sync()
                except Exception:
                    _logger.warning("Failed to release live session lock", exc_info=True)
                self._lock_acquired = False


async def run_live_voice_session(**kwargs: Any) -> None:
    """Entry point invoked by `companion.live.asgi_ws.handle_live_websocket`."""
    session = LiveVoiceSession(**kwargs)
    await session.run()
