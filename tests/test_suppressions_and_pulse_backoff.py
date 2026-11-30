"""Tests for Track A A5: locks.sqlite operational suppressions & pulse rate-limit backoff."""

from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.pulse import (
    PULSE_BUSY_LOCK_PREFIXES,
    PULSE_MODULE_REGISTRY,
    register_pulse_module,
    run_pulse_tick,
)
from companion.guards.db import (
    arm_once,
    clear_suppression_lease,
    finish,
    get_active_suppression,
    list_active_suppressions,
    open_locks_db,
    set_suppression_lease,
)


class TestOperationalSuppressionsTable:
    def test_upgrades_legacy_two_table_locks_db_cleanly(self, tmp_path: Path) -> None:
        locks_path = tmp_path / "locks.sqlite"
        raw = sqlite3.connect(str(locks_path))
        raw.execute("CREATE TABLE active_locks (key TEXT PRIMARY KEY, started_at REAL NOT NULL)")
        raw.execute(
            "CREATE TABLE lock_recoveries (id INTEGER PRIMARY KEY, key TEXT NOT NULL, "
            "stale_for REAL NOT NULL, recovered_at REAL NOT NULL)"
        )
        raw.commit()
        raw.close()

        con = open_locks_db(locks_path)
        try:
            lease = set_suppression_lease(
                con,
                "provider:cheap",
                duration_s=300.0,
                reason="http_429_rate_limit",
                source_layer="pulse_backoff",
                mode="backoff",
                now=1000.0,
            )
            assert lease["target_channel"] == "provider:cheap"
            assert lease["expires_at"] == pytest.approx(1300.0)

            active = get_active_suppression(con, "provider:cheap", now=1100.0)
            assert active is not None
            assert active["remaining_s"] == pytest.approx(200.0)
            assert len(list_active_suppressions(con, now=1100.0)) == 1

            # Expired leases auto-clear and return None.
            assert get_active_suppression(con, "provider:cheap", now=1300.0) is None
            assert list_active_suppressions(con, now=1300.0) == []
        finally:
            con.close()

    def test_validation_and_manual_clear(self, tmp_path: Path) -> None:
        con = open_locks_db(tmp_path / "locks.sqlite")
        try:
            with pytest.raises(ValueError, match="duration_s"):
                set_suppression_lease(
                    con,
                    "provider:cheap",
                    duration_s=0.0,
                    reason="bad",
                    source_layer="test",
                    now=1000.0,
                )
            with pytest.raises(ValueError, match="mode"):
                set_suppression_lease(
                    con,
                    "provider:cheap",
                    duration_s=60.0,
                    reason="bad",
                    source_layer="test",
                    mode="emotion_inhibit",
                    now=1000.0,
                )
            set_suppression_lease(
                con,
                "pulse:idle_thoughts",
                duration_s=120.0,
                reason="manual_pause",
                source_layer="ops",
                mode="inhibit",
                now=1000.0,
            )
            assert clear_suppression_lease(con, "pulse:idle_thoughts") is True
            assert clear_suppression_lease(con, "pulse:idle_thoughts") is False
            assert get_active_suppression(con, "pulse:idle_thoughts", now=1010.0) is None
        finally:
            con.close()


class TestPulseBackoffAndYieldPrefixes:
    def _write_pulse_cfg(self, path: Path, module_name: str, chip: str = "cheap") -> Path:
        path.write_text(
            json.dumps(
                {
                    "enabled": True,
                    "poll_interval_seconds": 60,
                    "modules": {
                        module_name: {
                            "enabled": True,
                            "min_interval": "1m",
                            "max_interval": "1m",
                            "chip": chip,
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        return path

    def _models_cfg(self) -> ModelsConfig:
        tier = ModelTierConfig(
            chip_id="cheap",
            provider="openai_compatible",
            model="deepseek-flash",
            endpoint="https://api.deepseek.com/chat/completions",
            api_key_env="",
        )
        return ModelsConfig(default_chat_tier="cheap", tiers={"cheap": tier}, background_jobs={})

    def test_pulse_yields_on_broadened_active_lock_prefixes(self, tmp_path: Path) -> None:
        assert {"session:", "diary:", "reflection:", "dream:", "permanence:", "browser:"}.issubset(
            set(PULSE_BUSY_LOCK_PREFIXES)
        )
        mod_name = "_test_a5_yield_mod"
        called = {"n": 0}

        def _handler(**_kwargs: Any) -> tuple[str, str, bool]:
            called["n"] += 1
            return "executed", "ok", True

        PULSE_MODULE_REGISTRY[mod_name] = _handler
        try:
            pulse_cfg = self._write_pulse_cfg(tmp_path / "pulse.json", mod_name)
            turns_db = tmp_path / "turns.sqlite"
            locks_db = tmp_path / "locks.sqlite"
            t0 = dt.datetime(2026, 11, 26, 12, 0, tzinfo=dt.timezone.utc)
            # First tick schedules it
            run_pulse_tick(
                pulse_cfg_path=pulse_cfg,
                models_cfg=self._models_cfg(),
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                now_fn=lambda: t0,
            )

            # Hold a permanence:run lock -> pulse must yield cleanly without calling handler
            lcon = open_locks_db(locks_db)
            try:
                assert arm_once(lcon, "permanence:run", now=t0.timestamp() + 120.0)
            finally:
                lcon.close()

            t1 = t0 + dt.timedelta(minutes=2)
            res = run_pulse_tick(
                pulse_cfg_path=pulse_cfg,
                models_cfg=self._models_cfg(),
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                now_fn=lambda: t1,
            )
            assert len(res) == 1
            assert res[0].status == "yielded_busy"
            assert called["n"] == 0

            # Release lock -> executes cleanly
            lcon = open_locks_db(locks_db)
            try:
                finish(lcon, "permanence:run")
            finally:
                lcon.close()
        finally:
            PULSE_MODULE_REGISTRY.pop(mod_name, None)

    def test_pulse_sets_provider_429_backoff_lease_and_skips_until_expiry(
        self, tmp_path: Path
    ) -> None:
        mod_name = "_test_a5_429_mod"
        calls = {"n": 0}

        def _flaky_handler(**_kwargs: Any) -> tuple[str, str, bool]:
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("OpenAI-compatible endpoint returned HTTP 429: rate limit exceeded")
            return "executed", "recovered", True

        register_pulse_module(mod_name, _flaky_handler)
        try:
            pulse_cfg = self._write_pulse_cfg(tmp_path / "pulse.json", mod_name, chip="cheap")
            turns_db = tmp_path / "turns.sqlite"
            locks_db = tmp_path / "locks.sqlite"
            t0 = dt.datetime(2026, 11, 26, 12, 0, tzinfo=dt.timezone.utc)

            # Schedule initial window
            run_pulse_tick(
                pulse_cfg_path=pulse_cfg,
                models_cfg=self._models_cfg(),
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                now_fn=lambda: t0,
            )

            # Tick 1 at t0 + 2m: hits HTTP 429 -> arms 300s provider:cheap backoff lease
            t1 = t0 + dt.timedelta(minutes=2)
            r1 = run_pulse_tick(
                pulse_cfg_path=pulse_cfg,
                models_cfg=self._models_cfg(),
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                now_fn=lambda: t1,
            )
            assert r1[0].status == "error"
            assert calls["n"] == 1

            lcon = open_locks_db(locks_db)
            try:
                lease = get_active_suppression(lcon, "provider:cheap", now=t1.timestamp() + 10.0)
                assert lease is not None
                assert lease["reason"] == "http_429_rate_limit"
                assert lease["source_layer"] == "pulse_backoff"
                assert lease["expires_at"] == pytest.approx(t1.timestamp() + 300.0)
            finally:
                lcon.close()

            # Tick 2 at t1 + 90s (even if module were due, lease suppresses it with 0 LLM calls!)
            # Force next_run_ts to earlier to prove suppression lease itself blocks execution.
            from companion.guards.db import open_turns_db, set_meta

            tcon = open_turns_db(turns_db)
            try:
                set_meta(tcon, f"pulse:{mod_name}:next_run_ts", str(t1.timestamp() + 60.0))
            finally:
                tcon.close()

            t2 = t1 + dt.timedelta(seconds=90)
            r2 = run_pulse_tick(
                pulse_cfg_path=pulse_cfg,
                models_cfg=self._models_cfg(),
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                now_fn=lambda: t2,
            )
            assert r2[0].status == "suppressed_backoff"
            assert r2[0].llm_called is False
            assert calls["n"] == 1

            # Tick 3 at t1 + 310s (after lease expires) -> recovers and runs!
            t3 = t1 + dt.timedelta(seconds=310)
            r3 = run_pulse_tick(
                pulse_cfg_path=pulse_cfg,
                models_cfg=self._models_cfg(),
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                now_fn=lambda: t3,
            )
            assert r3[0].status == "executed"
            assert calls["n"] == 2
        finally:
            PULSE_MODULE_REGISTRY.pop(mod_name, None)
