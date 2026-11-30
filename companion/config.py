"""Configuration loaders for companion identity, model tiers, and filesystem paths."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from companion.guards.chip_policy import (
    ConfigError,
    resolve_background_chip,
    resolve_chat_tier,
)

SUPPORTED_PROVIDERS: frozenset[str] = frozenset(
    {"openai_compatible", "anthropic", "gemini"}
)

_REPO_ROOT = Path(__file__).resolve().parent.parent


def get_base_dir() -> Path:
    try:
        from django.conf import settings

        if settings.configured and hasattr(settings, "BASE_DIR"):
            return Path(settings.BASE_DIR)
    except ImportError:
        pass
    return _REPO_ROOT


def get_config_dir() -> Path:
    try:
        from django.conf import settings

        if settings.configured and hasattr(settings, "COMPANION_CONFIG_DIR"):
            return Path(settings.COMPANION_CONFIG_DIR)
    except ImportError:
        pass
    return get_base_dir() / "config"


def get_data_dir() -> Path:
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

    @property
    def has_chosen_name(self) -> bool:
        return bool(self.name.strip())

    @property
    def effective_name(self) -> str:
        return self.name.strip() or "Digital Being"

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

    def resolve_api_key(self) -> str:
        if not self.api_key_env:
            return ""
        return os.environ.get(self.api_key_env, "")


PREMIUM_CAPABLE_BACKGROUND_JOBS: frozenset[str] = frozenset(
    {"diary_writer", "self_reflection"}
)


@dataclass(frozen=True)
class ModelsConfig:
    default_chat_tier: str
    background_jobs: dict[str, str]
    tiers: dict[str, ModelTierConfig]

    def get_tier(self, tier_id: str) -> ModelTierConfig:
        if tier_id not in self.tiers:
            raise ConfigError(f"unknown model tier: {tier_id!r}")
        return self.tiers[tier_id]

    def get_background_tier(
        self,
        job_name: str,
        *,
        chip_override: str | None = None,
        allow_premium: bool = False,
    ) -> ModelTierConfig:
        if chip_override is not None:
            chip_id = resolve_background_chip(chip_override, allow_premium=allow_premium)
        else:
            raw_chip = self.background_jobs.get(job_name)
            chip_id = resolve_background_chip(
                raw_chip,
                allow_premium=(allow_premium or job_name in PREMIUM_CAPABLE_BACKGROUND_JOBS),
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

    return CompanionSettings(
        name=name.strip(),
        last_name=last_name.strip(),
        timezone=timezone_name.strip(),
        portrait_scale=portrait_scale,
        shelf_token_cap=shelf_token_cap,
        primary_username=primary_username.strip().lower(),
        primary_display_name=primary_display_name.strip(),
        max_cue_autoload=max_cue_autoload,
    )


def load_models_config(cfg_path: str | Path | None = None) -> ModelsConfig:
    path = Path(cfg_path) if cfg_path is not None else get_config_dir() / "models.json"
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"failed to load models config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"models config must be a JSON object: {path}")

    default_chat_tier = resolve_chat_tier(raw.get("default_chat_tier", "cheap"))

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
        )

    if default_chat_tier not in tiers:
        raise ConfigError(f"default_chat_tier {default_chat_tier!r} not found in tiers")

    raw_bg = raw.get("background_jobs", {})
    if not isinstance(raw_bg, dict):
        raise ConfigError("models.json 'background_jobs' must be an object")
    background_jobs: dict[str, str] = {}
    for job_name, chip_val in raw_bg.items():
        background_jobs[str(job_name)] = chip_val

    return ModelsConfig(
        default_chat_tier=default_chat_tier,
        background_jobs=background_jobs,
        tiers=tiers,
    )
