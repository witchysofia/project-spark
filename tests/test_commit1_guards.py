"""Tests for Commit 1: bootstrap config loaders, fail-closed kill switch, and chip policy."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from django.conf import settings

from companion.config import (
    ModelsConfig,
    get_config_dir,
    load_companion_config,
    load_models_config,
)
from companion.guards.chip_policy import (
    ALLOWED_FOR_BACKGROUND,
    ConfigError,
    resolve_background_chip,
    resolve_chat_tier,
)
from companion.guards.killswitch import OutboundOff, outbound_enabled, require_outbound


class TestKillSwitch:
    def test_missing_file_fails_closed(self, tmp_path: Path) -> None:
        missing = tmp_path / "does_not_exist.json"
        assert outbound_enabled(missing) is False
        with pytest.raises(OutboundOff):
            require_outbound(missing)

    def test_corrupt_json_fails_closed(self, tmp_path: Path) -> None:
        corrupt = tmp_path / "outbound.json"
        corrupt.write_text("{not valid json", encoding="utf-8")
        assert outbound_enabled(corrupt) is False
        with pytest.raises(OutboundOff):
            require_outbound(corrupt)

    def test_non_object_json_fails_closed(self, tmp_path: Path) -> None:
        arr = tmp_path / "outbound.json"
        arr.write_text("true", encoding="utf-8")
        assert outbound_enabled(arr) is False

    @pytest.mark.parametrize(
        "raw_value",
        ["false", "true", "True", 1, 0, None, [], {}],
    )
    def test_non_boolean_truthy_values_fail_closed(
        self, tmp_path: Path, raw_value: object
    ) -> None:
        cfg = tmp_path / "outbound.json"
        cfg.write_text(json.dumps({"enabled": raw_value}), encoding="utf-8")
        assert outbound_enabled(cfg) is False
        with pytest.raises(OutboundOff):
            require_outbound(cfg)

    def test_boolean_false_fails_closed(self, tmp_path: Path) -> None:
        cfg = tmp_path / "outbound.json"
        cfg.write_text(json.dumps({"enabled": False}), encoding="utf-8")
        assert outbound_enabled(cfg) is False
        with pytest.raises(OutboundOff):
            require_outbound(cfg)

    def test_boolean_true_passes(self, tmp_path: Path) -> None:
        cfg = tmp_path / "outbound.json"
        cfg.write_text(json.dumps({"enabled": True}), encoding="utf-8")
        assert outbound_enabled(cfg) is True
        require_outbound(cfg)  # must not raise

    def test_repo_default_outbound_config_is_disabled(self) -> None:
        default_path = Path(settings.COMPANION_CONFIG_DIR) / "outbound.json"
        assert default_path.is_file()
        assert outbound_enabled(default_path) is False


class TestChipPolicy:
    @pytest.mark.parametrize("bad_value", [None, "", "   ", "default", "premium", "gpt-4", 123])
    def test_resolve_background_chip_rejects_disallowed_values(
        self, bad_value: object
    ) -> None:
        with pytest.raises(ConfigError):
            resolve_background_chip(bad_value)

    @pytest.mark.parametrize("good_value", sorted(ALLOWED_FOR_BACKGROUND))
    def test_resolve_background_chip_accepts_allowlisted_ids(
        self, good_value: str
    ) -> None:
        assert resolve_background_chip(good_value) == good_value

    def test_resolve_background_chip_explicit_premium_opt_in(self) -> None:
        assert resolve_background_chip("premium", allow_premium=True) == "premium"
        assert resolve_background_chip("cheap", allow_premium=True) == "cheap"
        for bad in (None, "", "   ", "default", "gpt-4", 123):
            with pytest.raises(ConfigError):
                resolve_background_chip(bad, allow_premium=True)

    def test_resolve_chat_tier_validates_known_tiers(self) -> None:
        assert resolve_chat_tier("cheap") == "cheap"
        assert resolve_chat_tier("premium") == "premium"
        assert resolve_chat_tier("local") == "local"
        assert resolve_chat_tier("local-unbound") == "local-unbound"
        with pytest.raises(ConfigError):
            resolve_chat_tier("default")


class TestConfigLoaders:
    def test_companion_config_loads_defaults(self) -> None:
        cfg = load_companion_config()
        assert bool(cfg.name)
        assert isinstance(cfg.last_name, str)
        assert bool(cfg.full_name)
        assert bool(cfg.primary_username)
        assert cfg.portrait_scale >= 1
        assert cfg.shelf_token_cap >= 100

        example_cfg = load_companion_config(get_config_dir() / "companion.example.json")
        assert example_cfg.name == ""
        assert example_cfg.has_chosen_name is False
        assert example_cfg.effective_name == "Digital Being"
        assert example_cfg.full_name == ""
        assert example_cfg.primary_username == "host"
        assert example_cfg.timezone == "UTC"

    def test_models_config_loads_tiers_and_enforces_background_policy(self) -> None:
        models = load_models_config()
        assert set(models.tiers.keys()) == {
            "cheap",
            "premium",
            "local",
            "local-unbound",
            "live",
        }
        assert models.tiers["live"].provider == "gemini_live"
        assert models.tiers["live"].supports_live_audio is True
        assert models.tiers["local-unbound"].model == "gemma4-e4b-heretic-32k"
        assert models.tiers["local-unbound"].max_tokens == 4096
        assert models.tiers["local-unbound"].supports_vision is False
        assert models.get_background_tier("emotion_classifier").chip_id in ALLOWED_FOR_BACKGROUND
        assert (
            models.get_background_tier("diary_writer").chip_id
            in ALLOWED_FOR_BACKGROUND | {"premium"}
        )
        assert (
            models.get_background_tier("self_reflection").chip_id
            in ALLOWED_FOR_BACKGROUND | {"premium"}
        )

        # Even in config/models.json, emotion_classifier NEVER accepts premium.
        bad_models = ModelsConfig(
            default_chat_tier=models.default_chat_tier,
            background_jobs={**models.background_jobs, "emotion_classifier": "premium"},
            tiers=models.tiers,
        )
        with pytest.raises(ConfigError):
            bad_models.get_background_tier("emotion_classifier")

        with pytest.raises(ConfigError):
            models.get_background_tier("emotion_classifier", chip_override="premium")
        with pytest.raises(ConfigError):
            models.get_background_tier("emotion_classifier", chip_override="default")
        assert (
            models.get_background_tier(
                "self_reflection", chip_override="premium", allow_premium=True
            ).chip_id
            == "premium"
        )
        with pytest.raises(ConfigError):
            models.get_background_tier(
                "self_reflection", chip_override="default", allow_premium=True
            )

    def test_django_db_is_isolated_to_django_sqlite(self) -> None:
        db_name = Path(settings.DATABASES["default"]["NAME"])
        assert db_name.name == "django.sqlite"
        assert db_name.parent.name == "db"
