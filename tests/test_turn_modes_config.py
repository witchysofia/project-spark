"""Tests for config-driven chat / deep / max turn mode profiles (`config/turn_modes.json`)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
from django.conf import settings
from django.contrib.auth import get_user_model
from django.test import Client

from companion.config import ConfigError, load_models_config, load_turn_modes_config
from companion.engine.turn_loop import resolve_turn_mode, run_turn
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import StreamChunk
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf


def test_default_turn_modes_config_chat_deep_and_max_limits() -> None:
    cfg = load_turn_modes_config()
    assert cfg.default_mode == "chat"
    assert resolve_turn_mode("chat") == "chat"
    assert resolve_turn_mode("deep") == "deep"
    assert resolve_turn_mode("max") == "max"
    assert resolve_turn_mode("MAX") == "max"
    assert resolve_turn_mode("unknown") == "chat"

    chat = cfg.get_mode("chat")
    deep = cfg.get_mode("deep")
    max_m = cfg.get_mode("max")

    assert chat.max_tokens_multiplier == 1.0
    assert chat.max_tool_rounds == 4
    assert chat.validation_retries_per_tool == 1
    assert chat.reasoning_effort == "low"

    assert deep.max_tokens_multiplier == 2.0
    assert deep.max_tool_rounds == 8
    assert deep.validation_retries_per_tool == 2
    assert deep.reasoning_effort == "high"

    # `max` keeps the exact same token limit as `deep` while doubling tool rounds & retries
    assert max_m.max_tokens_multiplier == deep.max_tokens_multiplier == 2.0
    assert max_m.resolve_max_tokens(4096) == deep.resolve_max_tokens(4096) == 8192
    assert max_m.max_tool_rounds == deep.max_tool_rounds * 2 == 16
    assert max_m.validation_retries_per_tool == deep.validation_retries_per_tool * 2 == 4
    assert max_m.reasoning_effort == "high"


def test_custom_turn_modes_json_overrides_and_validation(tmp_path: Path) -> None:
    cfg_file = tmp_path / "turn_modes.json"
    cfg_file.write_text(
        json.dumps(
            {
                "default_mode": "deep",
                "modes": {
                    "chat": {
                        "label": "Quick",
                        "max_tokens_multiplier": 1,
                        "max_tool_rounds": 3,
                        "validation_retries_per_tool": 1,
                        "reasoning_effort": "low",
                    },
                    "deep": {
                        "label": "Deep Custom",
                        "max_tokens_multiplier": 2,
                        "max_tool_rounds": 10,
                        "validation_retries_per_tool": 3,
                        "reasoning_effort": "medium",
                    },
                    "max": {
                        "label": "Max Custom",
                        "max_tokens_override": 6000,
                        "max_tool_rounds": 20,
                        "validation_retries_per_tool": 5,
                        "reasoning_effort": "high",
                    },
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = load_turn_modes_config(cfg_file)
    assert cfg.default_mode == "deep"
    assert cfg.get_mode("chat").max_tool_rounds == 3
    assert cfg.get_mode("deep").reasoning_effort == "medium"
    assert cfg.get_mode("max").resolve_max_tokens(4096) == 6000
    assert cfg.get_mode("max").max_tool_rounds == 20
    assert cfg.get_mode("max").validation_retries_per_tool == 5

    # Invalid reasoning_effort raises ConfigError
    bad_file = tmp_path / "bad_turn_modes.json"
    bad_file.write_text(
        json.dumps({"modes": {"max": {"reasoning_effort": "ludicrous"}}}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError):
        load_turn_modes_config(bad_file)


def test_run_turn_honors_max_mode_from_turn_modes_config(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    lib_dir = materialize_starter_library(data_dir / "library")
    turns_db = data_dir / "db" / "turns.sqlite"
    locks_db = data_dir / "db" / "locks.sqlite"
    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps(
            {
                "name": "Azoth",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
            }
        ),
        encoding="utf-8",
    )
    now = dt.datetime(2026, 12, 13, 12, 0, tzinfo=dt.timezone.utc)
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Max Mode Test", owner_username="sofia")
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="Check max mode.",
            started_at=now.timestamp(),
            finished_at=now.timestamp(),
        )
        pending = create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="pending",
            started_at=now.timestamp() + 0.01,
        )
    finally:
        con.close()

    custom_modes_path = tmp_path / "turn_modes.json"
    custom_modes_path.write_text(
        json.dumps(
            {
                "default_mode": "chat",
                "modes": {
                    "max": {
                        "label": "Max",
                        "max_tokens_multiplier": 2,
                        "max_tool_rounds": 18,
                        "validation_retries_per_tool": 4,
                        "reasoning_effort": "high",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    custom_modes = load_turn_modes_config(custom_modes_path)
    models_cfg = load_models_config()
    cheap_base_tokens = models_cfg.get_tier("cheap").max_tokens

    captured: dict[str, Any] = {}

    class _CaptureLLM:
        def stream_chat(
            self,
            _tier: Any,
            *,
            system_prompt: str,
            messages: list[dict[str, Any]],
            max_tokens: int | None = None,
            reasoning_effort: str | None = None,
            **_kw: Any,
        ):
            captured["max_tokens"] = max_tokens
            captured["reasoning_effort"] = reasoning_effort
            captured["last_user"] = messages[-1]["content"]
            yield StreamChunk(
                "text",
                "<shadow>Max mode check.</shadow>\nopened: neutral\nAll good.\n<emotion>neutral | steady</emotion>",
            )
            yield StreamChunk(
                "done",
                tool_calls=(),
                model="deepseek-chat",
                endpoint="x",
                prompt_tokens=40,
                completion_tokens=20,
            )

    events = list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pending["turn_id"],
            tier_id="cheap",
            turn_mode="max",
            turn_modes_cfg=custom_modes,
            models_cfg=models_cfg,
            client=_CaptureLLM(),
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            companion_cfg_path=comp_cfg,
            stats_dir=data_dir / "stats",
            logs_dir=data_dir / "logs",
            now_fn=lambda: now,
        )
    )
    assert captured["max_tokens"] == cheap_base_tokens * 2
    assert captured["reasoning_effort"] == "high"
    assert "turn_mode: max (max_tokens=" in captured["last_user"]
    assert "max_tool_rounds=18" in captured["last_user"]
    done_ev = [ev for ev in events if ev.event == "done"][-1]
    assert done_ev.data["turn_mode"] == "max"
    assert done_ev.data["max_tokens"] == cheap_base_tokens * 2


def test_chat_page_renders_config_driven_chat_deep_max_toggle(
    tmp_path: Path, monkeypatch: Any
) -> None:
    data_dir = tmp_path / "data"
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    materialize_starter_shelf(data_dir / "shelf")
    materialize_starter_library(data_dir / "library")
    (cfg_dir / "companion.json").write_text(
        json.dumps(
            {
                "name": "Azoth",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "sofia_mode_test",
                "primary_display_name": "Sofia",
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "models.json").write_text(
        (Path(settings.BASE_DIR) / "config" / "models.json").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    (cfg_dir / "turn_modes.json").write_text(
        json.dumps(
            {
                "default_mode": "chat",
                "modes": {
                    "chat": {
                        "label": "Chat",
                        "max_tokens_multiplier": 1,
                        "max_tool_rounds": 4,
                        "validation_retries_per_tool": 1,
                        "reasoning_effort": "low",
                    },
                    "deep": {
                        "label": "Deep (2x)",
                        "max_tokens_multiplier": 2,
                        "max_tool_rounds": 8,
                        "validation_retries_per_tool": 2,
                        "reasoning_effort": "high",
                    },
                    "max": {
                        "label": "Max",
                        "max_tokens_multiplier": 2,
                        "max_tool_rounds": 16,
                        "validation_retries_per_tool": 4,
                        "reasoning_effort": "high",
                    },
                },
            }
        ),
        encoding="utf-8",
    )

    monkeypatch.setattr(settings, "COMPANION_DATA_DIR", data_dir)
    monkeypatch.setattr(settings, "COMPANION_CONFIG_DIR", cfg_dir)
    monkeypatch.setattr("companion.config.get_base_dir", lambda: tmp_path)
    monkeypatch.setattr(
        "companion.entities._repo_base_dir",
        lambda bd=None: Path(bd) if bd is not None else tmp_path,
    )

    User = get_user_model()
    sofia, _ = User.objects.get_or_create(
        username="sofia_mode_test", defaults={"is_superuser": True, "is_staff": True}
    )
    sofia.is_superuser = True
    sofia.is_staff = True
    sofia.save()
    try:
        client = Client()
        client.force_login(sofia)
        resp = client.get("/", follow=True)
        assert resp.status_code == 200
        html = resp.content.decode("utf-8")
        assert '<select' in html and 'id="mode-select"' in html
        assert 'data-mode="chat"' in html
        assert 'data-mode="deep"' in html
        assert 'data-mode="max"' in html
        assert 'data-tool-rounds="16"' in html
        assert 'data-retries="4"' in html
    finally:
        User.objects.filter(username="sofia_mode_test").delete()
