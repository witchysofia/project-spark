"""Configuration loaders for companion identity, model tiers, and filesystem paths."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from companion.guards.chip_policy import (
    ConfigError,
    resolve_background_chip,
    resolve_chat_tier,
)

SUPPORTED_PROVIDERS: frozenset[str] = frozenset(
    {"openai_compatible", "anthropic", "gemini", "gemini_live"}
)
VALID_LIVE_THINKING_LEVELS: frozenset[str] = frozenset(
    {"MINIMAL", "LOW", "MEDIUM", "HIGH"}
)
SUPPORTED_EMBEDDING_PROVIDERS: frozenset[str] = frozenset(
    {"gemini", "openai_compatible", "fastembed", "lexical_fallback"}
)
VALID_ASSOCIATIVE_MODES: frozenset[str] = frozenset({"off", "shadow", "active"})

_REPO_ROOT = Path(__file__).resolve().parent.parent


def get_base_dir() -> Path:
    try:
        from django.conf import settings

        if settings.configured and hasattr(settings, "BASE_DIR"):
            return Path(settings.BASE_DIR)
    except ImportError:
        pass
    return _REPO_ROOT


def get_entity_root() -> Path:
    from companion.entities import get_active_entity

    ent = get_active_entity()
    if ent is not None:
        return ent.root_dir
    return get_base_dir()


def get_config_dir() -> Path:
    from companion.entities import get_active_entity

    ent = get_active_entity()
    if ent is not None:
        return ent.config_dir
    try:
        from django.conf import settings

        if settings.configured and hasattr(settings, "COMPANION_CONFIG_DIR"):
            return Path(settings.COMPANION_CONFIG_DIR)
    except ImportError:
        pass
    return get_base_dir() / "config"


def get_data_dir() -> Path:
    from companion.entities import get_active_entity

    ent = get_active_entity()
    if ent is not None:
        return ent.data_dir
    try:
        from django.conf import settings

        if settings.configured and hasattr(settings, "COMPANION_DATA_DIR"):
            return Path(settings.COMPANION_DATA_DIR)
    except ImportError:
        pass
    return get_base_dir() / "data"


def get_static_dir() -> Path:
    try:
        from django.conf import settings

        if settings.configured and hasattr(settings, "COMPANION_STATIC_DIR"):
            return Path(settings.COMPANION_STATIC_DIR)
    except ImportError:
        pass
    return get_base_dir() / "static"


def infer_data_dir_from_turns_db(turns_db_path: str | Path | None) -> Path | None:
    """Resolve the enclosing data root from `turns.sqlite` in both live (`data/db/turns.sqlite`)
    and `tmp_path` test layouts (`tmp_path/turns.sqlite`)."""
    if turns_db_path is None:
        return None
    p = Path(turns_db_path)
    return p.parent.parent if p.parent.name == "db" else p.parent


VALID_INSTRUCTION_STYLES: frozenset[str] = frozenset({"standard", "anthropic"})

DEFAULT_MESSAGE_PORTRAIT_CROP: dict[str, int | float] = {
    "x": -98,
    "y": -56,
    "zoom": 1.0,
}


def validate_message_portrait_crop(raw: Any) -> dict[str, int | float]:
    """Validate per-entity chat message mini-portrait crop settings (`x`, `y`, `zoom`)."""
    if raw is None:
        return dict(DEFAULT_MESSAGE_PORTRAIT_CROP)
    if not isinstance(raw, dict):
        raise ConfigError("companion.json 'message_portrait_crop' must be a JSON object")

    raw_x = raw.get("x", DEFAULT_MESSAGE_PORTRAIT_CROP["x"])
    if isinstance(raw_x, bool) or not isinstance(raw_x, (int, float)):
        raise ConfigError("companion.json 'message_portrait_crop.x' must be an integer in [-256, 256]")
    x_val = int(round(float(raw_x)))
    if not (-256 <= x_val <= 256):
        raise ConfigError("companion.json 'message_portrait_crop.x' must be in [-256, 256]")

    raw_y = raw.get("y", DEFAULT_MESSAGE_PORTRAIT_CROP["y"])
    if isinstance(raw_y, bool) or not isinstance(raw_y, (int, float)):
        raise ConfigError("companion.json 'message_portrait_crop.y' must be an integer in [-256, 256]")
    y_val = int(round(float(raw_y)))
    if not (-256 <= y_val <= 256):
        raise ConfigError("companion.json 'message_portrait_crop.y' must be in [-256, 256]")

    raw_zoom = raw.get("zoom", DEFAULT_MESSAGE_PORTRAIT_CROP["zoom"])
    if isinstance(raw_zoom, bool) or not isinstance(raw_zoom, (int, float)):
        raise ConfigError("companion.json 'message_portrait_crop.zoom' must be a number in [0.5, 2.5]")
    zoom_val = round(float(raw_zoom), 2)
    if not (0.5 <= zoom_val <= 2.5):
        raise ConfigError("companion.json 'message_portrait_crop.zoom' must be in [0.5, 2.5]")

    return {"x": x_val, "y": y_val, "zoom": zoom_val}


@dataclass(frozen=True)
class CompanionSettings:
    name: str
    portrait_scale: int
    shelf_token_cap: int
    last_name: str = ""
    timezone: str = "UTC"
    primary_username: str = "host"
    primary_display_name: str = "Host"
    max_cue_autoload: int = 2
    cue_semantic_enabled: bool = True
    cue_semantic_min_cosine: float = 0.63
    associative_recall_mode: str = "shadow"
    associative_min_cosine: float = 0.62
    associative_max_stm: int = 2
    associative_max_ltm: int = 3
    associative_max_tokens: int = 500
    associative_adaptive_gating: bool = True
    associative_cold_min_cosine: float = 0.78
    associative_warm_turns: int = 6
    associative_dim_turns: int = 20
    associative_deliberate_search_enabled: bool = False
    associative_status_enabled: bool = False
    associative_search_max_limit: int = 12
    associative_search_default_limit: int = 8
    associative_search_min_cosine_floor: float = 0.55
    associative_search_include_lexical_default: bool = False
    associative_log_raw_query: bool = False
    people_memory_lookup_enabled: bool = False
    people_memory_proposals_enabled: bool = False
    shadow_claim_anchor_trial: bool = False
    guest_readable_human_profile: bool = False
    typewriter_enabled: bool = True
    mobile_sticky_portrait: bool = False
    format_shelf_enabled: bool = False
    tool_turn_format_enabled: bool = False
    format_failure_warnings_enabled: bool = True
    tryouts_draft_enabled: bool = False
    tryouts_max_tokens: int = 1000
    em_dash_strip_enabled: bool = False
    read_no_reply_enabled: bool = False
    typing_indicator_enabled: bool = False
    typing_dispatch_delay_seconds: float = 2.5
    typing_reassess_delay_seconds: float = 8.0
    typing_reassess_max_checks: int = 6
    scratchpad_max_notes: int = 10
    scratchpad_max_chars_per_note: int = 600
    manual_reflection_tier: str = ""
    live_voice_name: str = ""
    live_voice_note: str = ""
    live_voice_review_by_utc: str = ""
    live_thinking_level: str = ""
    live_ambient_recall_enabled: bool = True
    live_client_silence_gate: bool = True
    live_max_call_minutes: int = 60
    live_compression_trigger_tokens: int = 32000
    live_compression_target_tokens: int = 16000
    live_input_language_codes: tuple[str, ...] = ("pt-BR", "en-US")
    slug: str = ""
    theme: dict[str, str] = field(default_factory=dict)
    message_portrait_crop: dict[str, int | float] = field(
        default_factory=lambda: dict(DEFAULT_MESSAGE_PORTRAIT_CROP)
    )

    @property
    def has_chosen_name(self) -> bool:
        return bool(self.name.strip())

    @property
    def effective_name(self) -> str:
        return self.name.strip() or self.slug.strip() or "Digital Being"

    @property
    def full_name(self) -> str:
        if not self.name.strip():
            return ""
        if self.last_name:
            return f"{self.name} {self.last_name}"
        return self.name


@dataclass(frozen=True)
class ModelTierConfig:
    chip_id: str
    provider: str
    model: str
    endpoint: str
    api_key_env: str
    max_tokens: int = 1024
    temperature: float = 0.7
    supports_vision: bool = False
    context_window_tokens: int = 128000
    supports_developer_role: bool = False
    send_prompt_cache_key: bool = False
    strip_empty_required: bool = False
    instruction_style: str = "standard"
    supports_video: bool = False
    supports_live_audio: bool = False
    thinking_level: str = "MINIMAL"
    default_voice: str = "Puck"
    enabled: bool = True
    group: str = ""

    def resolve_api_key(self) -> str:
        if not self.api_key_env:
            return ""
        return os.environ.get(self.api_key_env, "")


PREMIUM_CAPABLE_BACKGROUND_JOBS: frozenset[str] = frozenset(
    {"diary_writer", "self_reflection", "nightmares_evaluator"}
)


@dataclass(frozen=True)
class EmbeddingConfig:
    enabled: bool = False
    provider: str = "lexical_fallback"
    model: str = "gemini-embedding-2"
    endpoint: str = "https://generativelanguage.googleapis.com/v1beta/models"
    api_key_env: str = "GEMINI_API_KEY"
    dimensions: int = 768
    timeout_seconds: float = 15.0

    def resolve_api_key(self) -> str:
        if not self.api_key_env:
            return ""
        return os.environ.get(self.api_key_env, "")


@dataclass(frozen=True)
class ModelsConfig:
    default_chat_tier: str
    background_jobs: dict[str, str]
    tiers: dict[str, ModelTierConfig]
    embeddings: EmbeddingConfig = field(default_factory=EmbeddingConfig)

    def get_tier(self, tier_id: str) -> ModelTierConfig:
        if tier_id not in self.tiers:
            raise ConfigError(f"unknown model tier: {tier_id!r}")
        return self.tiers[tier_id]

    def get_video_tier(self) -> ModelTierConfig | None:
        """Return the preferred configured enabled tier with `supports_video=True`, or None."""
        for preferred in ("premium", self.default_chat_tier):
            t = self.tiers.get(preferred)
            if (
                t is not None
                and bool(getattr(t, "enabled", True))
                and bool(getattr(t, "supports_video", False))
            ):
                return t
        for t in self.tiers.values():
            if bool(getattr(t, "enabled", True)) and bool(getattr(t, "supports_video", False)):
                return t
        return None

    def get_live_tier(self) -> ModelTierConfig | None:
        """Return the configured enabled live-audio tier (`supports_live_audio=True`), or None."""
        live = self.tiers.get("live")
        if (
            live is not None
            and bool(getattr(live, "enabled", True))
            and bool(getattr(live, "supports_live_audio", False))
        ):
            return live
        for t in self.tiers.values():
            if bool(getattr(t, "enabled", True)) and bool(getattr(t, "supports_live_audio", False)):
                return t
        return None

    def get_background_tier(
        self,
        job_name: str,
        *,
        chip_override: str | None = None,
        allow_premium: bool = False,
        allow_nightmare_evaluator: bool = False,
    ) -> ModelTierConfig:
        eval_flag = allow_nightmare_evaluator or (job_name == "nightmares_evaluator")
        if chip_override is not None:
            chip_id = resolve_background_chip(
                chip_override,
                allow_premium=allow_premium,
                allow_nightmare_evaluator=eval_flag,
            )
        else:
            raw_chip = self.background_jobs.get(job_name)
            chip_id = resolve_background_chip(
                raw_chip,
                allow_premium=(allow_premium or job_name in PREMIUM_CAPABLE_BACKGROUND_JOBS),
                allow_nightmare_evaluator=eval_flag,
            )
        return self.get_tier(chip_id)


def resolve_config_with_example(filename: str, *, config_dir: Path | None = None) -> Path:
    """Return `config/<filename>`, falling back to `<stem>.example.<ext>` when absent."""
    base = config_dir if config_dir is not None else get_config_dir()
    primary = base / filename
    if primary.is_file():
        return primary
    stem, dot, suffix = filename.rpartition(".")
    if dot:
        example = base / f"{stem}.example.{suffix}"
        if example.is_file():
            return example
    return primary


def load_companion_config(cfg_path: str | Path | None = None) -> CompanionSettings:
    path = (
        Path(cfg_path)
        if cfg_path is not None
        else resolve_config_with_example("companion.json")
    )
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"failed to load companion config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"companion config must be a JSON object: {path}")

    raw_name = raw.get("name", "")
    if raw_name is None:
        raw_name = ""
    if not isinstance(raw_name, str):
        raise ConfigError("companion.json 'name' must be a string (or empty/null when unnamed)")
    name = raw_name.strip()

    last_name = raw.get("last_name", "")
    if not isinstance(last_name, str):
        raise ConfigError("companion.json 'last_name' must be a string")

    timezone_name = raw.get("timezone", "UTC")
    if not isinstance(timezone_name, str) or not timezone_name.strip():
        raise ConfigError("companion.json 'timezone' must be a non-empty IANA timezone string")
    try:
        ZoneInfo(timezone_name.strip())
    except ZoneInfoNotFoundError as exc:
        raise ConfigError(f"companion.json unknown timezone {timezone_name!r}: {exc}") from exc

    portrait_scale = raw.get("portrait_scale", 1)
    if not isinstance(portrait_scale, int) or isinstance(portrait_scale, bool) or portrait_scale < 1:
        raise ConfigError("companion.json 'portrait_scale' must be a positive integer")

    shelf_token_cap = raw.get("shelf_token_cap", 4500)
    if not isinstance(shelf_token_cap, int) or isinstance(shelf_token_cap, bool) or shelf_token_cap < 100:
        raise ConfigError("companion.json 'shelf_token_cap' must be an integer >= 100")

    primary_username = raw.get("primary_username", "host")
    if not isinstance(primary_username, str) or not primary_username.strip():
        raise ConfigError("companion.json 'primary_username' must be a non-empty string")

    primary_display_name = raw.get("primary_display_name", "Host")
    if not isinstance(primary_display_name, str) or not primary_display_name.strip():
        raise ConfigError("companion.json 'primary_display_name' must be a non-empty string")

    max_cue_autoload = raw.get("max_cue_autoload", 2)
    if (
        not isinstance(max_cue_autoload, int)
        or isinstance(max_cue_autoload, bool)
        or max_cue_autoload < 0
    ):
        raise ConfigError("companion.json 'max_cue_autoload' must be a non-negative integer")

    env_assoc_mode = os.environ.get("COMPANION_ASSOCIATIVE_RECALL_MODE", "").strip().lower()
    assoc_mode_raw = env_assoc_mode if env_assoc_mode else raw.get("associative_recall_mode", "shadow")
    if (
        not isinstance(assoc_mode_raw, str)
        or assoc_mode_raw.strip().lower() not in VALID_ASSOCIATIVE_MODES
    ):
        raise ConfigError(
            f"companion.json 'associative_recall_mode' must be one of {sorted(VALID_ASSOCIATIVE_MODES)}"
        )
    assoc_mode = assoc_mode_raw.strip().lower()

    assoc_min_cos = raw.get("associative_min_cosine", 0.62)
    if (
        not isinstance(assoc_min_cos, (int, float))
        or isinstance(assoc_min_cos, bool)
        or not (0.0 <= float(assoc_min_cos) <= 1.0)
    ):
        raise ConfigError("companion.json 'associative_min_cosine' must be a float in [0.0, 1.0]")

    assoc_max_stm = raw.get("associative_max_stm", 2)
    if not isinstance(assoc_max_stm, int) or isinstance(assoc_max_stm, bool) or assoc_max_stm < 0:
        raise ConfigError("companion.json 'associative_max_stm' must be a non-negative integer")

    assoc_max_ltm = raw.get("associative_max_ltm", 3)
    if not isinstance(assoc_max_ltm, int) or isinstance(assoc_max_ltm, bool) or assoc_max_ltm < 0:
        raise ConfigError("companion.json 'associative_max_ltm' must be a non-negative integer")

    assoc_max_tokens = raw.get("associative_max_tokens", 500)
    if (
        not isinstance(assoc_max_tokens, int)
        or isinstance(assoc_max_tokens, bool)
        or assoc_max_tokens < 0
    ):
        raise ConfigError("companion.json 'associative_max_tokens' must be a non-negative integer")

    assoc_adaptive_gating = raw.get("associative_adaptive_gating", True)
    if not isinstance(assoc_adaptive_gating, bool):
        raise ConfigError("companion.json 'associative_adaptive_gating' must be a boolean")

    assoc_cold_min_cos = raw.get("associative_cold_min_cosine", 0.78)
    if (
        not isinstance(assoc_cold_min_cos, (int, float))
        or isinstance(assoc_cold_min_cos, bool)
        or not (float(assoc_min_cos) <= float(assoc_cold_min_cos) <= 1.0)
    ):
        raise ConfigError(
            "companion.json 'associative_cold_min_cosine' must be a float in [associative_min_cosine, 1.0]"
        )

    assoc_warm_turns = raw.get("associative_warm_turns", 6)
    if (
        not isinstance(assoc_warm_turns, int)
        or isinstance(assoc_warm_turns, bool)
        or assoc_warm_turns < 1
    ):
        raise ConfigError("companion.json 'associative_warm_turns' must be a positive integer")

    assoc_dim_turns = raw.get("associative_dim_turns", 20)
    if (
        not isinstance(assoc_dim_turns, int)
        or isinstance(assoc_dim_turns, bool)
        or assoc_dim_turns < assoc_warm_turns
    ):
        raise ConfigError(
            "companion.json 'associative_dim_turns' must be an integer >= associative_warm_turns"
        )

    env_delib = os.environ.get("COMPANION_ASSOCIATIVE_DELIBERATE_SEARCH_ENABLED", "").strip().lower()
    if env_delib in ("1", "true", "yes", "on"):
        assoc_deliberate_search = True
    elif env_delib in ("0", "false", "no", "off"):
        assoc_deliberate_search = False
    else:
        assoc_deliberate_search = raw.get("associative_deliberate_search_enabled", False)
    if not isinstance(assoc_deliberate_search, bool):
        raise ConfigError("companion.json 'associative_deliberate_search_enabled' must be a boolean")

    assoc_status_enabled = raw.get("associative_status_enabled", False)
    if not isinstance(assoc_status_enabled, bool):
        raise ConfigError("companion.json 'associative_status_enabled' must be a boolean")

    assoc_search_max_limit = raw.get("associative_search_max_limit", 12)
    if (
        not isinstance(assoc_search_max_limit, int)
        or isinstance(assoc_search_max_limit, bool)
        or not (1 <= assoc_search_max_limit <= 50)
    ):
        raise ConfigError("companion.json 'associative_search_max_limit' must be an integer in [1, 50]")

    assoc_search_default_limit = raw.get("associative_search_default_limit", 8)
    if (
        not isinstance(assoc_search_default_limit, int)
        or isinstance(assoc_search_default_limit, bool)
        or not (1 <= assoc_search_default_limit <= assoc_search_max_limit)
    ):
        raise ConfigError(
            "companion.json 'associative_search_default_limit' must be an integer in [1, associative_search_max_limit]"
        )

    assoc_search_floor = raw.get("associative_search_min_cosine_floor", 0.55)
    if (
        not isinstance(assoc_search_floor, (int, float))
        or isinstance(assoc_search_floor, bool)
        or not (0.0 <= float(assoc_search_floor) <= 1.0)
    ):
        raise ConfigError(
            "companion.json 'associative_search_min_cosine_floor' must be a float in [0.0, 1.0]"
        )

    assoc_search_inc_lex = raw.get("associative_search_include_lexical_default", False)
    if not isinstance(assoc_search_inc_lex, bool):
        raise ConfigError(
            "companion.json 'associative_search_include_lexical_default' must be a boolean"
        )

    assoc_log_raw_q = raw.get("associative_log_raw_query", False)
    if not isinstance(assoc_log_raw_q, bool):
        raise ConfigError("companion.json 'associative_log_raw_query' must be a boolean")

    people_lookup_enabled = raw.get("people_memory_lookup_enabled", False)
    if not isinstance(people_lookup_enabled, bool):
        raise ConfigError("companion.json 'people_memory_lookup_enabled' must be a boolean")

    people_proposals_enabled = raw.get("people_memory_proposals_enabled", False)
    if not isinstance(people_proposals_enabled, bool):
        raise ConfigError("companion.json 'people_memory_proposals_enabled' must be a boolean")

    cue_semantic_enabled = raw.get("cue_semantic_enabled", True)
    if not isinstance(cue_semantic_enabled, bool):
        raise ConfigError("companion.json 'cue_semantic_enabled' must be a boolean")

    cue_semantic_min_cos = raw.get("cue_semantic_min_cosine", 0.63)
    if (
        not isinstance(cue_semantic_min_cos, (int, float))
        or isinstance(cue_semantic_min_cos, bool)
        or not (0.0 <= float(cue_semantic_min_cos) <= 1.0)
    ):
        raise ConfigError("companion.json 'cue_semantic_min_cosine' must be a float in [0.0, 1.0]")

    shadow_claim_anchor_trial = raw.get("shadow_claim_anchor_trial", False)
    if not isinstance(shadow_claim_anchor_trial, bool):
        raise ConfigError("companion.json 'shadow_claim_anchor_trial' must be a boolean")

    guest_readable_human = raw.get("guest_readable_human_profile", False)
    if not isinstance(guest_readable_human, bool):
        raise ConfigError("companion.json 'guest_readable_human_profile' must be a boolean")

    typewriter_enabled = raw.get("typewriter_enabled", True)
    if not isinstance(typewriter_enabled, bool):
        raise ConfigError("companion.json 'typewriter_enabled' must be a boolean")

    mobile_sticky_portrait = raw.get("mobile_sticky_portrait", False)
    if not isinstance(mobile_sticky_portrait, bool):
        raise ConfigError("companion.json 'mobile_sticky_portrait' must be a boolean")

    format_shelf_enabled = raw.get("format_shelf_enabled", False)
    if not isinstance(format_shelf_enabled, bool):
        raise ConfigError("companion.json 'format_shelf_enabled' must be a boolean")

    tool_turn_format_enabled = raw.get("tool_turn_format_enabled", False)
    if not isinstance(tool_turn_format_enabled, bool):
        raise ConfigError("companion.json 'tool_turn_format_enabled' must be a boolean")

    format_failure_warnings_enabled = raw.get("format_failure_warnings_enabled", True)
    if not isinstance(format_failure_warnings_enabled, bool):
        raise ConfigError("companion.json 'format_failure_warnings_enabled' must be a boolean")

    tryouts_draft_enabled = raw.get("tryouts_draft_enabled", False)
    if not isinstance(tryouts_draft_enabled, bool):
        raise ConfigError("companion.json 'tryouts_draft_enabled' must be a boolean")

    tryouts_max_tokens = raw.get("tryouts_max_tokens", 1000)
    if (
        not isinstance(tryouts_max_tokens, int)
        or isinstance(tryouts_max_tokens, bool)
        or tryouts_max_tokens < 100
    ):
        raise ConfigError("companion.json 'tryouts_max_tokens' must be an integer >= 100")

    em_dash_strip_enabled = raw.get("em_dash_strip_enabled", False)
    if not isinstance(em_dash_strip_enabled, bool):
        raise ConfigError("companion.json 'em_dash_strip_enabled' must be a boolean")

    read_no_reply_enabled = raw.get("read_no_reply_enabled", False)
    if not isinstance(read_no_reply_enabled, bool):
        raise ConfigError("companion.json 'read_no_reply_enabled' must be a boolean")

    typing_indicator_enabled = raw.get("typing_indicator_enabled", False)
    if not isinstance(typing_indicator_enabled, bool):
        raise ConfigError("companion.json 'typing_indicator_enabled' must be a boolean")

    raw_dispatch = raw.get("typing_dispatch_delay_seconds", 2.5)
    if isinstance(raw_dispatch, bool) or not isinstance(raw_dispatch, (int, float)):
        raise ConfigError("companion.json 'typing_dispatch_delay_seconds' must be a number")
    typing_dispatch_delay_seconds = float(raw_dispatch)
    if not (0.0 <= typing_dispatch_delay_seconds <= 15.0):
        raise ConfigError("companion.json 'typing_dispatch_delay_seconds' must be between 0.0 and 15.0")

    raw_reassess = raw.get("typing_reassess_delay_seconds", 8.0)
    if isinstance(raw_reassess, bool) or not isinstance(raw_reassess, (int, float)):
        raise ConfigError("companion.json 'typing_reassess_delay_seconds' must be a number")
    typing_reassess_delay_seconds = float(raw_reassess)
    if not (2.0 <= typing_reassess_delay_seconds <= 60.0):
        raise ConfigError("companion.json 'typing_reassess_delay_seconds' must be between 2.0 and 60.0")

    raw_max_checks = raw.get("typing_reassess_max_checks", 6)
    if isinstance(raw_max_checks, bool) or not isinstance(raw_max_checks, int):
        raise ConfigError("companion.json 'typing_reassess_max_checks' must be an integer")
    typing_reassess_max_checks = int(raw_max_checks)
    if not (1 <= typing_reassess_max_checks <= 20):
        raise ConfigError("companion.json 'typing_reassess_max_checks' must be between 1 and 20")

    raw_sp_notes = raw.get("scratchpad_max_notes", 10)
    if isinstance(raw_sp_notes, bool) or not isinstance(raw_sp_notes, int):
        raise ConfigError("companion.json 'scratchpad_max_notes' must be an integer")
    scratchpad_max_notes = int(raw_sp_notes)
    if not (1 <= scratchpad_max_notes <= 100):
        raise ConfigError("companion.json 'scratchpad_max_notes' must be between 1 and 100")

    raw_sp_chars = raw.get("scratchpad_max_chars_per_note", 600)
    if isinstance(raw_sp_chars, bool) or not isinstance(raw_sp_chars, int):
        raise ConfigError("companion.json 'scratchpad_max_chars_per_note' must be an integer")
    scratchpad_max_chars_per_note = int(raw_sp_chars)
    if not (50 <= scratchpad_max_chars_per_note <= 10_000):
        raise ConfigError(
            "companion.json 'scratchpad_max_chars_per_note' must be between 50 and 10000"
        )

    raw_manual_refl_tier = raw.get("manual_reflection_tier", "")
    if raw_manual_refl_tier is None:
        raw_manual_refl_tier = ""
    if not isinstance(raw_manual_refl_tier, str):
        raise ConfigError("companion.json 'manual_reflection_tier' must be a string")
    manual_reflection_tier = raw_manual_refl_tier.strip()
    if manual_reflection_tier:
        manual_reflection_tier = resolve_chat_tier(manual_reflection_tier)

    raw_live_voice = raw.get("live_voice_name", "")
    if raw_live_voice is None:
        raw_live_voice = ""
    if not isinstance(raw_live_voice, str):
        raise ConfigError("companion.json 'live_voice_name' must be a string")
    live_voice_name = raw_live_voice.strip()

    raw_live_voice_note = raw.get("live_voice_note", "")
    if raw_live_voice_note is None:
        raw_live_voice_note = ""
    if not isinstance(raw_live_voice_note, str):
        raise ConfigError("companion.json 'live_voice_note' must be a string")
    live_voice_note = raw_live_voice_note.strip()

    raw_live_review_by = raw.get("live_voice_review_by_utc", "")
    if raw_live_review_by is None:
        raw_live_review_by = ""
    if not isinstance(raw_live_review_by, str):
        raise ConfigError("companion.json 'live_voice_review_by_utc' must be a string")
    live_voice_review_by_utc = raw_live_review_by.strip()

    raw_live_thinking = raw.get("live_thinking_level", "")
    if raw_live_thinking is None:
        raw_live_thinking = ""
    if not isinstance(raw_live_thinking, str):
        raise ConfigError("companion.json 'live_thinking_level' must be a string")
    live_thinking_level = raw_live_thinking.strip().upper()
    if live_thinking_level and live_thinking_level not in VALID_LIVE_THINKING_LEVELS:
        raise ConfigError(
            f"companion.json 'live_thinking_level' must be one of "
            f"{sorted(VALID_LIVE_THINKING_LEVELS)} or empty"
        )

    live_ambient_recall_enabled = raw.get("live_ambient_recall_enabled", True)
    if not isinstance(live_ambient_recall_enabled, bool):
        raise ConfigError("companion.json 'live_ambient_recall_enabled' must be a boolean")

    live_client_silence_gate = raw.get("live_client_silence_gate", True)
    if not isinstance(live_client_silence_gate, bool):
        raise ConfigError("companion.json 'live_client_silence_gate' must be a boolean")

    raw_live_max_min = raw.get("live_max_call_minutes", 60)
    if isinstance(raw_live_max_min, bool) or not isinstance(raw_live_max_min, int):
        raise ConfigError("companion.json 'live_max_call_minutes' must be an integer")
    live_max_call_minutes = int(raw_live_max_min)
    if not (1 <= live_max_call_minutes <= 240):
        raise ConfigError("companion.json 'live_max_call_minutes' must be between 1 and 240")

    raw_live_comp_trigger = raw.get("live_compression_trigger_tokens", 32000)
    if isinstance(raw_live_comp_trigger, bool) or not isinstance(raw_live_comp_trigger, int):
        raise ConfigError("companion.json 'live_compression_trigger_tokens' must be an integer")
    live_compression_trigger_tokens = int(raw_live_comp_trigger)
    if not (4096 <= live_compression_trigger_tokens <= 120000):
        raise ConfigError(
            "companion.json 'live_compression_trigger_tokens' must be between 4096 and 120000"
        )

    raw_live_comp_target = raw.get("live_compression_target_tokens", 16000)
    if isinstance(raw_live_comp_target, bool) or not isinstance(raw_live_comp_target, int):
        raise ConfigError("companion.json 'live_compression_target_tokens' must be an integer")
    live_compression_target_tokens = int(raw_live_comp_target)
    if not (2048 <= live_compression_target_tokens <= live_compression_trigger_tokens):
        raise ConfigError(
            "companion.json 'live_compression_target_tokens' must be between 2048 and live_compression_trigger_tokens"
        )

    raw_live_langs = raw.get("live_input_language_codes", ["pt-BR", "en-US"])
    if raw_live_langs is None:
        raw_live_langs = []
    if not isinstance(raw_live_langs, list) or not all(isinstance(x, str) for x in raw_live_langs):
        raise ConfigError("companion.json 'live_input_language_codes' must be a list of BCP-47 strings")
    live_input_language_codes = tuple(x.strip() for x in raw_live_langs if x.strip())

    from companion.entities import validate_theme_dict

    try:
        theme = validate_theme_dict(raw.get("theme"))
    except ValueError as exc:
        raise ConfigError(f"companion.json 'theme' invalid: {exc}") from exc

    message_portrait_crop = validate_message_portrait_crop(raw.get("message_portrait_crop"))

    raw_slug = raw.get("slug", "")
    if raw_slug is None:
        raw_slug = ""
    if not isinstance(raw_slug, str):
        raise ConfigError("companion.json 'slug' must be a string")
    slug = raw_slug.strip()
    if not slug:
        from companion.entities import get_active_entity

        active_ent = get_active_entity()
        if cfg_path is None and active_ent is not None and active_ent.slug:
            slug = active_ent.slug.strip()
        else:
            try:
                resolved = path.resolve()
                if (
                    active_ent is not None
                    and active_ent.slug
                    and resolved.parent == active_ent.config_dir.resolve()
                ):
                    slug = active_ent.slug.strip()
                elif (
                    resolved.parent.name == "config"
                    and len(resolved.parents) >= 3
                    and resolved.parents[2].name == "entities"
                ):
                    slug = resolved.parents[1].name.strip()
            except OSError:
                pass

    return CompanionSettings(
        name=name.strip(),
        last_name=last_name.strip(),
        timezone=timezone_name.strip(),
        portrait_scale=portrait_scale,
        shelf_token_cap=shelf_token_cap,
        primary_username=primary_username.strip().lower(),
        primary_display_name=primary_display_name.strip(),
        max_cue_autoload=max_cue_autoload,
        cue_semantic_enabled=cue_semantic_enabled,
        cue_semantic_min_cosine=float(cue_semantic_min_cos),
        associative_recall_mode=assoc_mode,
        associative_min_cosine=float(assoc_min_cos),
        associative_max_stm=assoc_max_stm,
        associative_max_ltm=assoc_max_ltm,
        associative_max_tokens=assoc_max_tokens,
        associative_adaptive_gating=assoc_adaptive_gating,
        associative_cold_min_cosine=float(assoc_cold_min_cos),
        associative_warm_turns=assoc_warm_turns,
        associative_dim_turns=assoc_dim_turns,
        associative_deliberate_search_enabled=assoc_deliberate_search,
        associative_status_enabled=assoc_status_enabled,
        associative_search_max_limit=assoc_search_max_limit,
        associative_search_default_limit=assoc_search_default_limit,
        associative_search_min_cosine_floor=float(assoc_search_floor),
        associative_search_include_lexical_default=assoc_search_inc_lex,
        associative_log_raw_query=assoc_log_raw_q,
        people_memory_lookup_enabled=people_lookup_enabled,
        people_memory_proposals_enabled=people_proposals_enabled,
        shadow_claim_anchor_trial=shadow_claim_anchor_trial,
        guest_readable_human_profile=guest_readable_human,
        typewriter_enabled=typewriter_enabled,
        mobile_sticky_portrait=mobile_sticky_portrait,
        format_shelf_enabled=format_shelf_enabled,
        tool_turn_format_enabled=tool_turn_format_enabled,
        format_failure_warnings_enabled=format_failure_warnings_enabled,
        tryouts_draft_enabled=tryouts_draft_enabled,
        tryouts_max_tokens=tryouts_max_tokens,
        em_dash_strip_enabled=em_dash_strip_enabled,
        read_no_reply_enabled=read_no_reply_enabled,
        typing_indicator_enabled=typing_indicator_enabled,
        typing_dispatch_delay_seconds=typing_dispatch_delay_seconds,
        typing_reassess_delay_seconds=typing_reassess_delay_seconds,
        typing_reassess_max_checks=typing_reassess_max_checks,
        scratchpad_max_notes=scratchpad_max_notes,
        scratchpad_max_chars_per_note=scratchpad_max_chars_per_note,
        manual_reflection_tier=manual_reflection_tier,
        live_voice_name=live_voice_name,
        live_voice_note=live_voice_note,
        live_voice_review_by_utc=live_voice_review_by_utc,
        live_thinking_level=live_thinking_level,
        live_ambient_recall_enabled=live_ambient_recall_enabled,
        live_client_silence_gate=live_client_silence_gate,
        live_max_call_minutes=live_max_call_minutes,
        live_compression_trigger_tokens=live_compression_trigger_tokens,
        live_compression_target_tokens=live_compression_target_tokens,
        live_input_language_codes=live_input_language_codes,
        slug=slug,
        theme=theme,
        message_portrait_crop=message_portrait_crop,
    )


_ASSOCIATIVE_PROVENANCE_KEYS: tuple[str, ...] = (
    "associative_recall_mode",
    "associative_deliberate_search_enabled",
    "associative_status_enabled",
    "associative_min_cosine",
    "associative_cold_min_cosine",
    "associative_search_min_cosine_floor",
    "associative_search_max_limit",
    "associative_search_default_limit",
    "associative_search_include_lexical_default",
    "people_memory_lookup_enabled",
    "people_memory_proposals_enabled",
)

_ASSOCIATIVE_ENV_MAP: dict[str, str] = {
    "associative_recall_mode": "COMPANION_ASSOCIATIVE_RECALL_MODE",
    "associative_deliberate_search_enabled": "COMPANION_ASSOCIATIVE_DELIBERATE_SEARCH_ENABLED",
}


def resolve_associative_config_provenance(
    *,
    cfg_path: str | Path | None = None,
    shared_cfg_path: str | Path | None = None,
) -> dict[str, str]:
    """Return secret-free, path-free provenance labels for associative memory config keys.

    Labels: `"environment"` | `"live_entity_config"` | `"shared_config"` | `"example_template"` | `"code_default"`.
    """
    entity_path: Path | None = None
    if cfg_path is not None:
        entity_path = Path(cfg_path)
    else:
        cand = get_config_dir() / "companion.json"
        if cand.is_file():
            entity_path = cand

    shared_path: Path | None = None
    if shared_cfg_path is not None:
        shared_path = Path(shared_cfg_path)
    else:
        root_cand = get_base_dir() / "config" / "companion.json"
        if root_cand.is_file() and (entity_path is None or root_cand.resolve() != entity_path.resolve()):
            shared_path = root_cand

    def _safe_load(p: Path | None) -> dict[str, Any]:
        if p is None or not p.is_file():
            return {}
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, ValueError):
            return {}

    entity_raw = _safe_load(entity_path)
    shared_raw = _safe_load(shared_path)

    # Distinguish whether `entity_path` is an entity-specific file vs a shared root file or example template.
    is_example = bool(entity_path is not None and entity_path.name.endswith(".example.json"))
    is_shared_only = False
    if entity_path is not None and not is_example:
        try:
            r_ent = entity_path.resolve()
            r_root = (get_base_dir() / "config" / "companion.json").resolve()
            is_shared_only = r_ent == r_root and not (
                r_ent.parent.name == "config"
                and len(r_ent.parents) >= 3
                and r_ent.parents[2].name == "entities"
            )
        except OSError:
            pass

    out: dict[str, str] = {}
    for key in _ASSOCIATIVE_PROVENANCE_KEYS:
        env_name = _ASSOCIATIVE_ENV_MAP.get(key, "")
        if env_name and os.environ.get(env_name, "").strip():
            out[key] = "environment"
        elif key in entity_raw:
            if is_example:
                out[key] = "example_template"
            elif is_shared_only:
                out[key] = "shared_config"
            else:
                out[key] = "live_entity_config"
        elif key in shared_raw:
            out[key] = "shared_config"
        else:
            out[key] = "code_default"
    return out


def save_companion_config_updates(
    updates: dict[str, Any],
    *,
    cfg_path: str | Path | None = None,
) -> CompanionSettings:
    """Validate and atomically merge updates into the active entity's `config/companion.json`."""
    target_path = Path(cfg_path) if cfg_path is not None else (get_config_dir() / "companion.json")
    source_path = target_path if target_path.is_file() else resolve_config_with_example(
        "companion.json",
        config_dir=target_path.parent,
    )
    try:
        raw = json.loads(source_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"failed to read companion config {source_path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"companion config must be a JSON object: {source_path}")

    merged = dict(raw)
    merged.update(updates)

    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_suffix(".json.tmp")
    tmp_path.write_text(
        json.dumps(merged, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    try:
        validated = load_companion_config(tmp_path)
    except Exception:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    os.replace(tmp_path, target_path)
    return load_companion_config(target_path)


def load_models_config(cfg_path: str | Path | None = None) -> ModelsConfig:
    path = Path(cfg_path) if cfg_path is not None else get_config_dir() / "models.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"failed to load models config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"models config must be a JSON object: {path}")

    raw_default_chat_tier = raw.get("default_chat_tier", "cheap")

    raw_tiers = raw.get("tiers")
    if not isinstance(raw_tiers, dict) or not raw_tiers:
        raise ConfigError("models.json 'tiers' must be a non-empty object")

    tiers: dict[str, ModelTierConfig] = {}
    for tier_name, entry in raw_tiers.items():
        if not isinstance(entry, dict):
            raise ConfigError(f"tier {tier_name!r} must be a JSON object")
        provider = entry.get("provider")
        if provider not in SUPPORTED_PROVIDERS:
            raise ConfigError(
                f"tier {tier_name!r} has unsupported provider {provider!r}; "
                f"expected one of {sorted(SUPPORTED_PROVIDERS)}"
            )
        model = entry.get("model")
        endpoint = entry.get("endpoint")
        api_key_env = entry.get("api_key_env", "")
        if not isinstance(model, str) or not model.strip():
            raise ConfigError(f"tier {tier_name!r} must specify a non-empty 'model'")
        if not isinstance(endpoint, str) or not endpoint.strip():
            raise ConfigError(f"tier {tier_name!r} must specify a non-empty 'endpoint'")
        if not isinstance(api_key_env, str):
            raise ConfigError(f"tier {tier_name!r} 'api_key_env' must be a string")

        chip_id = entry.get("chip_id", tier_name)
        if not isinstance(chip_id, str) or not chip_id.strip():
            raise ConfigError(f"tier {tier_name!r} 'chip_id' must be a non-empty string")

        max_tokens = entry.get("max_tokens", 1024)
        temperature = entry.get("temperature", 0.7)
        supports_vision = entry.get("supports_vision", False)
        if not isinstance(supports_vision, bool):
            raise ConfigError(
                f"tier {tier_name!r} 'supports_vision' must be a boolean"
            )
        raw_supports_video = entry.get("supports_video")
        if raw_supports_video is None:
            supports_video = bool(provider == "gemini" and supports_vision)
        elif not isinstance(raw_supports_video, bool):
            raise ConfigError(
                f"tier {tier_name!r} 'supports_video' must be a boolean"
            )
        else:
            supports_video = raw_supports_video
        context_window_tokens = entry.get("context_window_tokens", 128000)
        if (
            not isinstance(context_window_tokens, int)
            or isinstance(context_window_tokens, bool)
            or context_window_tokens < 1024
        ):
            raise ConfigError(
                f"tier {tier_name!r} 'context_window_tokens' must be an integer >= 1024"
            )
        supports_developer_role = entry.get("supports_developer_role", False)
        if not isinstance(supports_developer_role, bool):
            raise ConfigError(
                f"tier {tier_name!r} 'supports_developer_role' must be a boolean"
            )
        send_prompt_cache_key = entry.get("send_prompt_cache_key", False)
        if not isinstance(send_prompt_cache_key, bool):
            raise ConfigError(
                f"tier {tier_name!r} 'send_prompt_cache_key' must be a boolean"
            )
        strip_empty_required = entry.get("strip_empty_required", False)
        if not isinstance(strip_empty_required, bool):
            raise ConfigError(
                f"tier {tier_name!r} 'strip_empty_required' must be a boolean"
            )
        instruction_style = str(entry.get("instruction_style", "standard")).strip().lower()
        if instruction_style not in VALID_INSTRUCTION_STYLES:
            raise ConfigError(
                f"tier {tier_name!r} 'instruction_style' must be one of "
                f"{sorted(VALID_INSTRUCTION_STYLES)}, got {instruction_style!r}"
            )
        raw_supports_live = entry.get("supports_live_audio")
        if raw_supports_live is None:
            supports_live_audio = bool(provider == "gemini_live")
        elif not isinstance(raw_supports_live, bool):
            raise ConfigError(
                f"tier {tier_name!r} 'supports_live_audio' must be a boolean"
            )
        else:
            supports_live_audio = raw_supports_live
        raw_thinking_level = entry.get("thinking_level", "MINIMAL")
        if not isinstance(raw_thinking_level, str) or raw_thinking_level.strip().upper() not in VALID_LIVE_THINKING_LEVELS:
            raise ConfigError(
                f"tier {tier_name!r} 'thinking_level' must be one of {sorted(VALID_LIVE_THINKING_LEVELS)}"
            )
        thinking_level = raw_thinking_level.strip().upper()
        raw_default_voice = entry.get("default_voice", "Puck")
        if not isinstance(raw_default_voice, str) or not raw_default_voice.strip():
            raise ConfigError(
                f"tier {tier_name!r} 'default_voice' must be a non-empty string"
            )
        default_voice = raw_default_voice.strip()
        raw_enabled = entry.get("enabled", True)
        if not isinstance(raw_enabled, bool):
            raise ConfigError(f"tier {tier_name!r} 'enabled' must be a boolean")
        raw_group = entry.get("group", "")
        if raw_group is None:
            raw_group = ""
        if not isinstance(raw_group, str):
            raise ConfigError(f"tier {tier_name!r} 'group' must be a string")
        tiers[tier_name] = ModelTierConfig(
            chip_id=chip_id.strip(),
            provider=provider,
            model=model.strip(),
            endpoint=endpoint.strip(),
            api_key_env=api_key_env.strip(),
            max_tokens=int(max_tokens),
            temperature=float(temperature),
            supports_vision=supports_vision,
            context_window_tokens=context_window_tokens,
            supports_developer_role=supports_developer_role,
            send_prompt_cache_key=send_prompt_cache_key,
            strip_empty_required=strip_empty_required,
            instruction_style=instruction_style,
            supports_video=supports_video,
            supports_live_audio=supports_live_audio,
            thinking_level=thinking_level,
            default_voice=default_voice,
            enabled=raw_enabled,
            group=raw_group.strip(),
        )

    default_chat_tier = resolve_chat_tier(raw_default_chat_tier, allowed_tiers=tiers)
    if default_chat_tier not in tiers:
        raise ConfigError(f"default_chat_tier {default_chat_tier!r} not found in tiers")

    raw_bg = raw.get("background_jobs", {})
    if not isinstance(raw_bg, dict):
        raise ConfigError("models.json 'background_jobs' must be an object")
    background_jobs: dict[str, str] = {}
    for job_name, chip_val in raw_bg.items():
        background_jobs[str(job_name)] = chip_val

    raw_emb = raw.get("embeddings")
    if raw_emb is None:
        embeddings_cfg = EmbeddingConfig()
    else:
        if not isinstance(raw_emb, dict):
            raise ConfigError("models.json 'embeddings' must be a JSON object")
        emb_enabled = raw_emb.get("enabled", True)
        if not isinstance(emb_enabled, bool):
            raise ConfigError("models.json 'embeddings.enabled' must be a boolean")
        emb_provider = raw_emb.get("provider", "gemini")
        if not isinstance(emb_provider, str) or emb_provider not in SUPPORTED_EMBEDDING_PROVIDERS:
            raise ConfigError(
                f"models.json 'embeddings.provider' invalid ({emb_provider!r}); "
                f"expected one of {sorted(SUPPORTED_EMBEDDING_PROVIDERS)}"
            )
        emb_model = raw_emb.get("model", "gemini-embedding-2")
        if not isinstance(emb_model, str) or not emb_model.strip():
            raise ConfigError("models.json 'embeddings.model' must be a non-empty string")
        emb_endpoint = raw_emb.get(
            "endpoint",
            "https://generativelanguage.googleapis.com/v1beta/models",
        )
        if not isinstance(emb_endpoint, str):
            raise ConfigError("models.json 'embeddings.endpoint' must be a string")
        if emb_enabled and emb_provider in ("gemini", "openai_compatible") and not emb_endpoint.strip():
            raise ConfigError(
                f"models.json 'embeddings.endpoint' must be non-empty for provider {emb_provider!r}"
            )
        emb_api_key_env = raw_emb.get("api_key_env", "GEMINI_API_KEY")
        if not isinstance(emb_api_key_env, str):
            raise ConfigError("models.json 'embeddings.api_key_env' must be a string")
        emb_dims = raw_emb.get("dimensions", 768)
        if (
            not isinstance(emb_dims, int)
            or isinstance(emb_dims, bool)
            or not (128 <= emb_dims <= 3072)
        ):
            raise ConfigError(
                f"models.json 'embeddings.dimensions' must be an integer in 128..3072 (got {emb_dims!r})"
            )
        emb_timeout = raw_emb.get("timeout_seconds", 15.0)
        if (
            not isinstance(emb_timeout, (int, float))
            or isinstance(emb_timeout, bool)
            or float(emb_timeout) <= 0.0
        ):
            raise ConfigError("models.json 'embeddings.timeout_seconds' must be a positive number")
        embeddings_cfg = EmbeddingConfig(
            enabled=emb_enabled,
            provider=emb_provider,
            model=emb_model.strip(),
            endpoint=emb_endpoint.strip(),
            api_key_env=emb_api_key_env.strip(),
            dimensions=emb_dims,
            timeout_seconds=float(emb_timeout),
        )

    return ModelsConfig(
        default_chat_tier=default_chat_tier,
        background_jobs=background_jobs,
        tiers=tiers,
        embeddings=embeddings_cfg,
    )


TURN_MODE_ORDER: tuple[str, ...] = ("chat", "deep", "max")
VALID_TURN_MODE_NAMES: frozenset[str] = frozenset(TURN_MODE_ORDER)
VALID_REASONING_EFFORTS: frozenset[str] = frozenset({"low", "medium", "high"})


@dataclass(frozen=True)
class TurnModeProfile:
    mode_id: str
    label: str
    max_tokens_multiplier: float
    max_tool_rounds: int
    validation_retries_per_tool: int
    reasoning_effort: str = "low"
    max_tokens_override: int | None = None

    def resolve_max_tokens(self, tier_max_tokens: int) -> int:
        if self.max_tokens_override is not None:
            return int(self.max_tokens_override)
        return max(1, int(round(int(tier_max_tokens) * float(self.max_tokens_multiplier))))

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.mode_id,
            "label": self.label,
            "max_tokens_multiplier": (
                int(self.max_tokens_multiplier)
                if float(self.max_tokens_multiplier).is_integer()
                else self.max_tokens_multiplier
            ),
            "max_tool_rounds": self.max_tool_rounds,
            "validation_retries_per_tool": self.validation_retries_per_tool,
            "reasoning_effort": self.reasoning_effort,
        }
        if self.max_tokens_override is not None:
            out["max_tokens_override"] = self.max_tokens_override
        return out


DEFAULT_TURN_MODES: dict[str, TurnModeProfile] = {
    "chat": TurnModeProfile(
        mode_id="chat",
        label="Chat",
        max_tokens_multiplier=1.0,
        max_tool_rounds=4,
        validation_retries_per_tool=1,
        reasoning_effort="low",
    ),
    "deep": TurnModeProfile(
        mode_id="deep",
        label="Deep (2x)",
        max_tokens_multiplier=2.0,
        max_tool_rounds=8,
        validation_retries_per_tool=2,
        reasoning_effort="high",
    ),
    "max": TurnModeProfile(
        mode_id="max",
        label="Max",
        max_tokens_multiplier=2.0,
        max_tool_rounds=16,
        validation_retries_per_tool=4,
        reasoning_effort="high",
    ),
}


@dataclass(frozen=True)
class TurnModesConfig:
    default_mode: str
    modes: dict[str, TurnModeProfile]

    def get_mode(self, mode_id: str | None = None) -> TurnModeProfile:
        key = str(mode_id or "").strip().lower()
        if key in self.modes:
            return self.modes[key]
        if self.default_mode in self.modes:
            return self.modes[self.default_mode]
        return DEFAULT_TURN_MODES["chat"]

    def ordered_profiles(self) -> list[TurnModeProfile]:
        out: list[TurnModeProfile] = []
        for mid in TURN_MODE_ORDER:
            if mid in self.modes:
                out.append(self.modes[mid])
        for mid, prof in self.modes.items():
            if mid not in TURN_MODE_ORDER:
                out.append(prof)
        return out


def _resolve_turn_modes_path(cfg_path: str | Path | None = None) -> Path | None:
    if cfg_path is not None:
        return Path(cfg_path)
    entity_cand = get_config_dir() / "turn_modes.json"
    if entity_cand.is_file():
        return entity_cand
    house_cand = get_base_dir() / "config" / "turn_modes.json"
    if house_cand.is_file():
        return house_cand
    return None


def load_turn_modes_config(cfg_path: str | Path | None = None) -> TurnModesConfig:
    """Load `config/turn_modes.json` (per-entity override -> house config -> built-in defaults)."""
    path = _resolve_turn_modes_path(cfg_path)
    if path is None:
        return TurnModesConfig(default_mode="chat", modes=dict(DEFAULT_TURN_MODES))

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"failed to load turn modes config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"turn_modes.json must be a JSON object: {path}")

    raw_modes = raw.get("modes")
    if not isinstance(raw_modes, dict):
        raise ConfigError(f"turn_modes.json 'modes' must be a JSON object: {path}")

    parsed: dict[str, TurnModeProfile] = dict(DEFAULT_TURN_MODES)
    for raw_key, entry in raw_modes.items():
        mid = str(raw_key or "").strip().lower()
        if mid not in VALID_TURN_MODE_NAMES:
            raise ConfigError(
                f"turn_modes.json unsupported mode {raw_key!r}; expected one of {sorted(VALID_TURN_MODE_NAMES)}"
            )
        if not isinstance(entry, dict):
            raise ConfigError(f"turn_modes.json mode {mid!r} must be a JSON object")
        base = DEFAULT_TURN_MODES[mid]

        label_raw = entry.get("label", base.label)
        if not isinstance(label_raw, str) or not label_raw.strip():
            raise ConfigError(f"turn_modes.json mode {mid!r} 'label' must be a non-empty string")

        mult_raw = entry.get("max_tokens_multiplier", base.max_tokens_multiplier)
        if (
            isinstance(mult_raw, bool)
            or not isinstance(mult_raw, (int, float))
            or float(mult_raw) <= 0.0
        ):
            raise ConfigError(
                f"turn_modes.json mode {mid!r} 'max_tokens_multiplier' must be a positive number"
            )

        override_raw = entry.get("max_tokens_override", None)
        override_val: int | None = None
        if override_raw is not None:
            if isinstance(override_raw, bool) or not isinstance(override_raw, int) or override_raw < 1:
                raise ConfigError(
                    f"turn_modes.json mode {mid!r} 'max_tokens_override' must be a positive integer or null"
                )
            override_val = override_raw

        rounds_raw = entry.get("max_tool_rounds", base.max_tool_rounds)
        if isinstance(rounds_raw, bool) or not isinstance(rounds_raw, int) or rounds_raw < 0:
            raise ConfigError(
                f"turn_modes.json mode {mid!r} 'max_tool_rounds' must be a non-negative integer"
            )

        retries_raw = entry.get("validation_retries_per_tool", base.validation_retries_per_tool)
        if isinstance(retries_raw, bool) or not isinstance(retries_raw, int) or retries_raw < 0:
            raise ConfigError(
                f"turn_modes.json mode {mid!r} 'validation_retries_per_tool' must be a non-negative integer"
            )

        effort_raw = str(entry.get("reasoning_effort", base.reasoning_effort) or "").strip().lower()
        if effort_raw not in VALID_REASONING_EFFORTS:
            raise ConfigError(
                f"turn_modes.json mode {mid!r} 'reasoning_effort' must be one of "
                f"{sorted(VALID_REASONING_EFFORTS)} (got {effort_raw!r})"
            )

        parsed[mid] = TurnModeProfile(
            mode_id=mid,
            label=label_raw.strip(),
            max_tokens_multiplier=float(mult_raw),
            max_tool_rounds=rounds_raw,
            validation_retries_per_tool=retries_raw,
            reasoning_effort=effort_raw,
            max_tokens_override=override_val,
        )

    default_mode = str(raw.get("default_mode", "chat") or "chat").strip().lower()
    if default_mode not in parsed:
        raise ConfigError(
            f"turn_modes.json 'default_mode' {default_mode!r} must be one of {sorted(parsed)}"
        )

    return TurnModesConfig(default_mode=default_mode, modes=parsed)


DEFAULT_AUDIT_INCLUDED_SHELF_FILES: tuple[str, ...] = (
    "charter.md",
    "stance.md",
    "voice_anchors.md",
    "emotions.md",
)
VALID_AUDIT_SHELF_FILENAMES: frozenset[str] = frozenset(
    {
        "charter.md",
        "stance.md",
        "voice_anchors.md",
        "emotions.md",
        "tryouts.md",
        "format.md",
    }
)
DEFAULT_AUDIT_DAILY_CALL_CAP: int = 120
DEFAULT_AUDIT_MONTHLY_CALL_CAP: int = 1500


@dataclass(frozen=True)
class AuditConfig:
    included_shelf_files: tuple[str, ...] = DEFAULT_AUDIT_INCLUDED_SHELF_FILES
    include_carryover_text: bool = False
    include_threads_text: bool = False
    held_out_print_prompt_on_retire: bool = True
    daily_probe_call_cap: int = DEFAULT_AUDIT_DAILY_CALL_CAP
    monthly_probe_call_cap: int = DEFAULT_AUDIT_MONTHLY_CALL_CAP

    def to_dict(self) -> dict[str, Any]:
        return {
            "included_shelf_files": list(self.included_shelf_files),
            "include_carryover_text": self.include_carryover_text,
            "include_threads_text": self.include_threads_text,
            "held_out_print_prompt_on_retire": self.held_out_print_prompt_on_retire,
            "daily_probe_call_cap": self.daily_probe_call_cap,
            "monthly_probe_call_cap": self.monthly_probe_call_cap,
        }


def _resolve_audit_config_path(cfg_path: str | Path | None = None) -> Path | None:
    if cfg_path is not None:
        return Path(cfg_path)
    entity_cand = get_config_dir() / "audit.json"
    if entity_cand.is_file():
        return entity_cand
    house_cand = get_base_dir() / "config" / "audit.json"
    if house_cand.is_file():
        return house_cand
    return None


def load_audit_config(cfg_path: str | Path | None = None) -> AuditConfig:
    """Load per-entity/house `config/audit.json` (Build 1 v3), defaulting safely when absent."""
    path = _resolve_audit_config_path(cfg_path)
    if path is None:
        return AuditConfig()

    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"failed to load audit config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"audit.json must be a JSON object: {path}")

    raw_files = raw.get("included_shelf_files", list(DEFAULT_AUDIT_INCLUDED_SHELF_FILES))
    if not isinstance(raw_files, list) or not all(isinstance(x, str) for x in raw_files):
        raise ConfigError("audit.json 'included_shelf_files' must be a list of shelf filenames")
    cleaned_files: list[str] = []
    for fn in raw_files:
        name = Path(fn.strip().replace("\\", "/")).name
        if name not in VALID_AUDIT_SHELF_FILENAMES:
            raise ConfigError(
                f"audit.json unsupported shelf filename {fn!r}; expected one of "
                f"{sorted(VALID_AUDIT_SHELF_FILENAMES)}"
            )
        if name not in cleaned_files:
            cleaned_files.append(name)

    def _req_bool(key: str, default: bool) -> bool:
        val = raw.get(key, default)
        if not isinstance(val, bool):
            raise ConfigError(f"audit.json {key!r} must be a boolean")
        return val

    def _req_pos_int(key: str, default: int) -> int:
        val = raw.get(key, default)
        if isinstance(val, bool) or not isinstance(val, int) or val < 1:
            raise ConfigError(f"audit.json {key!r} must be a positive integer")
        return val

    return AuditConfig(
        included_shelf_files=tuple(cleaned_files),
        include_carryover_text=_req_bool("include_carryover_text", False),
        include_threads_text=_req_bool("include_threads_text", False),
        held_out_print_prompt_on_retire=_req_bool("held_out_print_prompt_on_retire", True),
        daily_probe_call_cap=_req_pos_int("daily_probe_call_cap", DEFAULT_AUDIT_DAILY_CALL_CAP),
        monthly_probe_call_cap=_req_pos_int("monthly_probe_call_cap", DEFAULT_AUDIT_MONTHLY_CALL_CAP),
    )
