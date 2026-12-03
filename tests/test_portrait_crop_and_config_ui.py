"""Tests for per-entity chat message portrait crop config and primary-only browser config editor."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model
from django.test import Client, override_settings

from companion.config import (
    DEFAULT_MESSAGE_PORTRAIT_CROP,
    ConfigError,
    load_companion_config,
    save_companion_config_updates,
    validate_message_portrait_crop,
)
from companion.memory.shelf import materialize_starter_shelf
from companion.views import _theme_context


def test_message_portrait_crop_validation_and_atomic_save(tmp_path: Path) -> None:
    assert validate_message_portrait_crop(None) == DEFAULT_MESSAGE_PORTRAIT_CROP
    assert validate_message_portrait_crop({"x": -62, "y": -44, "zoom": 1.15}) == {
        "x": -62,
        "y": -44,
        "zoom": 1.15,
    }
    with pytest.raises(ConfigError):
        validate_message_portrait_crop({"x": 400, "y": -56, "zoom": 1.0})
    with pytest.raises(ConfigError):
        validate_message_portrait_crop({"x": -98, "y": -56, "zoom": 0.2})

    cfg_path = tmp_path / "companion.json"
    cfg_path.write_text(
        json.dumps(
            {
                "name": "",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
                "timezone": "America/Sao_Paulo",
                "portrait_scale": 1,
                "shelf_token_cap": 5000,
                "theme": {"preset": "pastel_lavender"},
            }
        ),
        encoding="utf-8",
    )

    saved = save_companion_config_updates(
        {
            "message_portrait_crop": {"x": -64, "y": -48, "zoom": 1.1},
            "shelf_token_cap": 6000,
        },
        cfg_path=cfg_path,
    )
    assert saved.message_portrait_crop == {"x": -64, "y": -48, "zoom": 1.1}
    assert saved.shelf_token_cap == 6000
    assert json.loads(cfg_path.read_text(encoding="utf-8"))["theme"] == {"preset": "pastel_lavender"}

    # Invalid update leaves disk file intact
    with pytest.raises(ConfigError):
        save_companion_config_updates(
            {"message_portrait_crop": {"x": -999, "y": 0, "zoom": 1.0}},
            cfg_path=cfg_path,
        )
    reloaded = load_companion_config(cfg_path)
    assert reloaded.message_portrait_crop == {"x": -64, "y": -48, "zoom": 1.1}

    # _theme_context emits per-entity CSS custom properties
    tctx = _theme_context(reloaded)
    assert tctx["entity_theme_css_vars"]["--msg-portrait-x"] == "-64px"
    assert tctx["entity_theme_css_vars"]["--msg-portrait-y"] == "-48px"
    assert tctx["entity_theme_css_vars"]["--msg-portrait-zoom"] == "1.1"


def test_room_config_drawer_and_save_endpoint_primary_only_and_live_preview(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    materialize_starter_shelf(data_dir / "shelf")

    (cfg_dir / "companion.json").write_text(
        json.dumps(
            {
                "name": "Azoth",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
                "timezone": "America/Sao_Paulo",
                "portrait_scale": 1,
                "shelf_token_cap": 5000,
                "max_cue_autoload": 2,
                "associative_recall_mode": "shadow",
                "message_portrait_crop": {"x": -98, "y": -56, "zoom": 1.0},
            }
        ),
        encoding="utf-8",
    )

    User = get_user_model()
    User.objects.filter(username__in=["sofia", "guest_crop_test"]).delete()
    User.objects.create_user(username="sofia", password="pw-primary", is_staff=True)
    User.objects.create_user(username="guest_crop_test", password="pw-guest", is_staff=False)

    with override_settings(COMPANION_CONFIG_DIR=cfg_dir, COMPANION_DATA_DIR=data_dir):
        # Guest MUST receive 403 on both GET drawer and POST save!
        g_client = Client()
        assert g_client.login(username="guest_crop_test", password="pw-guest") is True
        assert g_client.get("/drawers/config/").status_code == 403
        assert g_client.post("/config/companion/save/", {"crop_x": "-50"}).status_code == 403

        # Primary user can open drawer with preview and save new crop + config
        p_client = Client()
        assert p_client.login(username="sofia", password="pw-primary") is True
        get_resp = p_client.get("/drawers/config/")
        assert get_resp.status_code == 200
        html = get_resp.content.decode("utf-8")
        assert "Chat Message Portrait Alignment" in html
        assert "crop-live-mini-frame" in html
        assert "crop-viewfinder-box" in html

        post_resp = p_client.post(
            "/config/companion/save/",
            {
                "crop_x": "-72",
                "crop_y": "-42",
                "crop_zoom": "1.15",
                "portrait_scale": "1",
                "timezone": "America/Sao_Paulo",
                "shelf_token_cap": "6000",
                "max_cue_autoload": "2",
                "associative_recall_mode": "shadow",
                "associative_min_cosine": "0.62",
                "associative_cold_min_cosine": "0.78",
                "associative_max_stm": "2",
                "associative_max_ltm": "3",
                "associative_max_tokens": "500",
                "associative_warm_turns": "6",
                "associative_dim_turns": "20",
                "associative_adaptive_gating": "on",
            },
        )
        assert post_resp.status_code == 200
        post_html = post_resp.content.decode("utf-8")
        assert "Saved config/companion.json" in post_html
        assert "x=-72px, y=-42px, zoom=1.15x" in post_html

        updated = load_companion_config(cfg_dir / "companion.json")
        assert updated.message_portrait_crop == {"x": -72, "y": -42, "zoom": 1.15}
        assert updated.shelf_token_cap == 6000
        assert updated.associative_adaptive_gating is True
        assert updated.shadow_claim_anchor_trial is False
