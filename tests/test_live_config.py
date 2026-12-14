"""Unit tests for Gemini Live (`live`) tier config, policy isolation, and per-entity voice settings."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from companion.auth import SpeakerIdentity, allowed_tiers_for_speaker, can_speaker_use_live_voice
from companion.config import load_companion_config, load_models_config
from companion.guards.chip_policy import (
    ConfigError,
    resolve_background_chip,
    resolve_chat_tier,
    resolve_live_tier,
)


def _write_models(tmp_path: Path, *, include_live: bool = True) -> Path:
    tiers = {
        "cheap": {
            "chip_id": "cheap",
            "provider": "openai_compatible",
            "model": "deepseek-flash",
            "endpoint": "https://api.deepseek.com/chat/completions",
            "api_key_env": "DEEPSEEK_API_KEY",
        },
        "premium": {
            "chip_id": "premium",
            "provider": "gemini",
            "model": "gemini-3.8-flash",
            "endpoint": "https://generativelanguage.googleapis.com/v1beta/models",
            "api_key_env": "GEMINI_API_KEY",
            "supports_vision": True,
        },
    }
    if include_live:
        tiers["live"] = {
            "chip_id": "live",
            "provider": "gemini_live",
            "model": "gemini-4-live",
            "endpoint": "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
            "api_key_env": "GEMINI_API_KEY",
            "supports_live_audio": True,
            "context_window_tokens": 131072,
            "thinking_level": "MINIMAL",
            "default_voice": "Puck",
        }
    p = tmp_path / "models.json"
    p.write_text(
        json.dumps(
            {
                "default_chat_tier": "cheap",
                "background_jobs": {"emotion_classifier": "cheap"},
                "tiers": tiers,
            }
        ),
        encoding="utf-8",
    )
    return p


def test_live_tier_loads_and_stays_isolated_from_text_and_background(tmp_path: Path):
    cfg = load_models_config(_write_models(tmp_path, include_live=True))
    live = cfg.get_live_tier()
    assert live is not None
    assert live.provider == "gemini_live"
    assert live.model == "gemini-4-live"
    assert live.supports_live_audio is True
    assert live.thinking_level == "MINIMAL"
    assert live.default_voice == "Puck"

    # Background and HTTP chat policies strictly reject 'live'
    with pytest.raises(ConfigError):
        resolve_background_chip("live", allow_premium=True)
    with pytest.raises(ConfigError):
        resolve_chat_tier("live")
    assert resolve_live_tier("live") == "live"
    with pytest.raises(ConfigError):
        resolve_live_tier("cheap")


def test_live_tier_primary_only_and_excluded_from_text_dropdown(tmp_path: Path):
    cfg = load_models_config(_write_models(tmp_path, include_live=True))
    primary = SpeakerIdentity(
        username="sofia",
        display_name="Sofia",
        is_primary=True,
        is_authenticated=True,
        trust_tier="primary_human",
    )
    guest = SpeakerIdentity(
        username="guest_1",
        display_name="Guest",
        is_primary=False,
        is_authenticated=True,
        trust_tier="ephemeral_guest",
    )

    assert "live" not in allowed_tiers_for_speaker(primary, cfg)
    assert "live" not in allowed_tiers_for_speaker(guest, cfg)
    assert can_speaker_use_live_voice(primary, cfg) is True
    assert can_speaker_use_live_voice(guest, cfg) is False

    cfg_no_live = load_models_config(_write_models(tmp_path, include_live=False))
    assert can_speaker_use_live_voice(primary, cfg_no_live) is False


def test_companion_live_voice_settings_validation(tmp_path: Path):
    p = tmp_path / "companion.json"
    p.write_text(
        json.dumps(
            {
                "name": "Morgana",
                "portrait_scale": 1,
                "shelf_token_cap": 6000,
                "live_voice_name": "Kore",
                "live_voice_note": "placeholder on loan",
                "live_voice_review_by_utc": "",
                "live_thinking_level": "low",
                "live_ambient_recall_enabled": True,
                "live_client_silence_gate": True,
                "live_max_call_minutes": 45,
                "live_compression_trigger_tokens": 32000,
                "live_compression_target_tokens": 16000,
            }
        ),
        encoding="utf-8",
    )
    cfg = load_companion_config(p)
    assert cfg.live_voice_name == "Kore"
    assert cfg.live_voice_note == "placeholder on loan"
    assert cfg.live_voice_review_by_utc == ""
    assert cfg.live_thinking_level == "LOW"
    assert cfg.live_max_call_minutes == 45

    # Invalid thinking level rejected
    bad = tmp_path / "bad_companion.json"
    bad.write_text(
        json.dumps(
            {
                "name": "Morgana",
                "portrait_scale": 1,
                "shelf_token_cap": 6000,
                "live_thinking_level": "EXTREME",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_companion_config(bad)


def test_disabled_live_tier_hides_live_call_without_deleting_config(tmp_path: Path):
    p = tmp_path / "models.json"
    p.write_text(
        json.dumps(
            {
                "default_chat_tier": "cheap",
                "background_jobs": {"emotion_classifier": "cheap"},
                "tiers": {
                    "cheap": {
                        "chip_id": "cheap",
                        "provider": "openai_compatible",
                        "model": "deepseek-flash",
                        "endpoint": "https://api.deepseek.com/chat/completions",
                    },
                    "live": {
                        "chip_id": "live",
                        "provider": "gemini_live",
                        "model": "gemini-4-live",
                        "endpoint": "wss://generativelanguage.googleapis.com/ws/google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent",
                        "supports_live_audio": True,
                        "enabled": False,
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = load_models_config(p)
    assert "live" in cfg.tiers
    assert cfg.tiers["live"].enabled is False
    assert cfg.get_live_tier() is None

    primary = SpeakerIdentity(
        username="sofia",
        display_name="Sofia",
        is_primary=True,
        is_authenticated=True,
        trust_tier="primary_human",
    )
    assert can_speaker_use_live_voice(primary, cfg) is False


def test_custom_free_group_tiers_supported_and_primary_only(tmp_path: Path):
    p = tmp_path / "models.json"
    p.write_text(
        json.dumps(
            {
                "default_chat_tier": "cheap",
                "background_jobs": {"emotion_classifier": "cheap"},
                "tiers": {
                    "cheap": {
                        "chip_id": "cheap",
                        "provider": "openai_compatible",
                        "model": "deepseek-flash",
                        "endpoint": "https://api.deepseek.com/chat/completions",
                    },
                    "free": {
                        "chip_id": "free",
                        "group": "free",
                        "provider": "openai_compatible",
                        "model": "openrouter/free",
                        "endpoint": "https://openrouter.ai/api/v1/chat/completions",
                        "api_key_env": "OPENROUTER_API_KEY",
                    },
                    "free-glm": {
                        "chip_id": "free-glm",
                        "group": "free",
                        "provider": "openai_compatible",
                        "model": "z-ai/glm-5.3:free",
                        "endpoint": "https://openrouter.ai/api/v1/chat/completions",
                        "api_key_env": "OPENROUTER_API_KEY",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = load_models_config(p)
    assert cfg.tiers["free-glm"].group == "free"
    assert resolve_chat_tier("free", allowed_tiers=cfg.tiers) == "free"
    assert resolve_chat_tier("free-glm", allowed_tiers=cfg.tiers) == "free-glm"

    primary = SpeakerIdentity(
        username="sofia",
        display_name="Sofia",
        is_primary=True,
        is_authenticated=True,
        trust_tier="primary_human",
    )
    guest = SpeakerIdentity(
        username="guest",
        display_name="Guest",
        is_primary=False,
        is_authenticated=True,
        trust_tier="ephemeral_guest",
    )
    assert "free-glm" in allowed_tiers_for_speaker(primary, cfg)
    assert "free-glm" not in allowed_tiers_for_speaker(guest, cfg)
    with pytest.raises(ConfigError):
        resolve_background_chip("free-glm", allow_premium=True)
