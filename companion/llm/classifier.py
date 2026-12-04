"""Post-response emotion classifier strictly gated by `resolve_background_chip()` (§7).

Selects one settled portrait emotion from the strict allowlist:
  neutral, smug, displeased, intrigued, guarded, flustered, flustered_happy, happy

`flustered` and `flustered_happy` are instructed as rare and reserved for
moments when his composure slips (embarrassed or caught off guard, either
deflecting or secretly/openly pleased about it). Any parse error, API error, or
out-of-allowlist value fails closed to `neutral`. Config/policy violations
(e.g. requesting `"premium"` or `"default"`) raise `ConfigError` before any
model call.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from pathlib import Path

from companion.config import ModelsConfig
from companion.llm.client import LLMClient
from companion.memory.cache_telemetry import record_completion_cache_telemetry

ALLOWED_EMOTIONS: frozenset[str] = frozenset(
    {
        "neutral",
        "smug",
        "displeased",
        "intrigued",
        "guarded",
        "flustered",
        "flustered_happy",
        "happy",
    }
)

DEFAULT_EMOTION = "neutral"

def _build_classifier_system_prompt(
    companion_name: str = "Digital Being",
    *,
    emotion_descriptions: Mapping[str, str] | None = None,
) -> str:
    cname = (companion_name or "Digital Being").strip()
    if emotion_descriptions:
        cleaned_map: dict[str, str] = {}
        for raw_k, raw_v in emotion_descriptions.items():
            key = str(raw_k or "").strip().lower()
            desc = " ".join(str(raw_v or "").split()).strip()
            if key and desc:
                cleaned_map[key] = desc
        if cleaned_map:
            allowlist_str = ", ".join(cleaned_map.keys())
            rules_lines = "\n".join(f"- `{k}`: {v}" for k, v in cleaned_map.items())
            return (
                f"You classify the settled facial expression of {cname} "
                "immediately after he finishes speaking.\n"
                "Respond with EXACTLY ONE label from this allowlist and nothing else:\n"
                f"{allowlist_str}\n\n"
                "Label definitions (from emotions.md):\n"
                f"{rules_lines}\n"
                "Default to `neutral` if calm, matter-of-fact, or uncertain.\n"
                "Output only the single label."
            )
    return (
        f"You classify the settled facial expression of {cname} "
        "immediately after he finishes speaking.\n"
        "Respond with EXACTLY ONE label from this allowlist and nothing else:\n"
        "neutral, smug, displeased, intrigued, guarded, flustered, flustered_happy, happy\n\n"
        "Rules:\n"
        "- Default to `neutral` for calm, matter-of-fact, or routine replies.\n"
        "- Use `smug` for understated wit, irony, dry teasing, quiet self-satisfaction, "
        "or knowing he just won a point.\n"
        "- Use `displeased` for firm refusal, blunt pushback, or visible annoyance.\n"
        "- Use `intrigued` for sharp curiosity or a probing follow-up.\n"
        "- Use `guarded` for defensive distance, suspicion, or boundary enforcement.\n"
        "- Use `happy` for genuine, understated pleasure, quiet gladness, or being visibly "
        "pleased with how something turned out.\n"
        "- `flustered` is RARE: use it only when he is genuinely embarrassed, caught off guard, "
        "or momentarily loses his usual composure and is trying to recover or deflect.\n"
        "- `flustered_happy` is RARE: use it only when he is caught off guard or slightly "
        "embarrassed (such as by sincere praise, warmth, or affection) AND is subtly or "
        "noticeably happy about it underneath.\n"
        "Output only the single label."
    )


_CLASSIFIER_SYSTEM_PROMPT = _build_classifier_system_prompt("Digital Being")


@dataclass(frozen=True)
class ClassificationResult:
    emotion: str
    chip_id: str
    model: str
    endpoint: str
    fallback_used: bool
    raw_output: str = ""


def parse_emotion_label(
    raw_output: str,
    *,
    allowed_labels: Collection[str] | None = None,
) -> str | None:
    """Strictly parse a single emotion label against `allowed_labels` (default `ALLOWED_EMOTIONS`)."""
    if not isinstance(raw_output, str):
        return None
    cleaned = raw_output.strip()
    if not cleaned:
        return None

    allow_set = (
        {str(lbl or "").strip().lower() for lbl in allowed_labels if str(lbl or "").strip()}
        if allowed_labels is not None
        else ALLOWED_EMOTIONS
    )
    if not allow_set:
        allow_set = ALLOWED_EMOTIONS

    # Allow clean JSON {"emotion": "..."} if a local model wraps output in JSON.
    if cleaned.startswith("{") and cleaned.endswith("}"):
        try:
            obj = json.loads(cleaned)
        except ValueError:
            return None
        if isinstance(obj, dict) and isinstance(obj.get("emotion"), str):
            candidate = obj["emotion"].strip().lower()
            return candidate if candidate in allow_set else None
        return None

    # Allow exact single token (optionally wrapped in backticks or quotes).
    stripped = re.sub(r"^[`'\"\s]+|[`'\"\s.]+$", "", cleaned).lower()
    if stripped in allow_set:
        return stripped
    return None


def classify_emotion(
    user_prompt: str,
    assistant_reply: str,
    *,
    stance_summary: str,
    client: LLMClient,
    models_cfg: ModelsConfig,
    chip_override: str | None = None,
    companion_name: str = "Digital Being",
    speaker_display_name: str = "Host",
    emotion_descriptions: Mapping[str, str] | None = None,
    stats_dir: str | Path | None = None,
    session_id: str = "",
    turn_id: str = "",
    now_utc: dt.datetime | None = None,
) -> ClassificationResult:
    """Classify settled emotion using strictly an allowlisted background chip.

    Raises `ConfigError` before calling any model if the configured or
    overridden chip is not in `ALLOWED_FOR_BACKGROUND`.
    Fails closed to `neutral` on any runtime/API error or invalid label.
    """
    # Policy check happens FIRST (Pattern §7): raises ConfigError on premium/default/empty.
    tier = models_cfg.get_background_tier(
        "emotion_classifier",
        chip_override=chip_override,
    )

    cname = (companion_name or "Digital Being").strip()
    sname = (speaker_display_name or "Host").strip()
    user_message = (
        f"Stance summary:\n{stance_summary.strip() or '(none)'}\n\n"
        f"{sname}:\n{user_prompt.strip() or '(initiative / no prompt)'}\n\n"
        f"{cname}:\n{assistant_reply.strip()}\n\n"
        "Label:"
    )
    allowed_keys = list(emotion_descriptions.keys()) if emotion_descriptions else None

    try:
        result = client.complete(
            tier,
            system_prompt=_build_classifier_system_prompt(
                cname,
                emotion_descriptions=emotion_descriptions,
            ),
            messages=[{"role": "user", "content": user_message}],
            max_tokens=256,
            temperature=0.0,
        )
        record_completion_cache_telemetry(
            result,
            operation="emotion_classifier",
            tier=tier,
            session_id=session_id,
            turn_id=turn_id,
            stats_dir=stats_dir,
            now_utc=now_utc,
        )
    except Exception:
        return ClassificationResult(
            emotion=DEFAULT_EMOTION,
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            fallback_used=True,
            raw_output="",
        )

    parsed = parse_emotion_label(result.content, allowed_labels=allowed_keys)
    if parsed is None:
        return ClassificationResult(
            emotion=DEFAULT_EMOTION,
            chip_id=tier.chip_id,
            model=result.model,
            endpoint=result.endpoint,
            fallback_used=True,
            raw_output=result.content,
        )

    return ClassificationResult(
        emotion=parsed,
        chip_id=tier.chip_id,
        model=result.model,
        endpoint=result.endpoint,
        fallback_used=False,
        raw_output=result.content,
    )
