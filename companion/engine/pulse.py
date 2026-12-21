"""Configurable randomized-interval autonomous pulse check engine.

Schedules autonomous background modules (starting with `diary`) across a
per-module `[min_interval, max_interval]` window configured in `config/pulse.json`
using human-readable durations such as `"6h"` / `"12h"` or `"25m"` / `"4h45m"`.

Design & Priority Guarantees:
- **Zero wasted calls:** Each module runs a cheap local preflight check first.
  For `diary`, if `count_unrecorded_turns() == 0`, the pulse rolls the next
  randomized window and makes ZERO LLM calls.
- **Lower priority than active chat & human triggers:** Before executing any
  module, checks `locks.sqlite` for any active `session:*` turn lock or
  `diary:consider` lock and yields with a short backoff (`PULSE_YIELD_BACKOFF_S`).
- **Explicit background chip policy:** Every pulse module enforces
  `resolve_background_chip()` BEFORE any model call. By default background paths
  permit only `cheap` / `local`; `"premium"` is accepted only when explicitly
  configured in `config/pulse.json` for opted-in deliberate modules
  (`PREMIUM_CAPABLE_PULSE_MODULES`), while `reach_out` remains cheap/local only.
- **Persistent randomized schedule:** Stores `pulse:<module>:next_run_ts` and
  `pulse:<module>:last_run_ts` inside `turns.sqlite -> meta` so schedules survive
  restarts without altering the 3-table `turns.sqlite` schema guard.
- **Honest seam:** `config/pulse.json` is tracked in `data/changelog.json` so
  Azoth knows the timer window Sofia sets, while his own decisions remain his.
"""

from __future__ import annotations

import datetime as dt
from enum import Enum
import inspect
import json
import logging
import os
import random
import re
import sys
import threading
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.config import (
    ModelsConfig,
    get_config_dir,
    infer_data_dir_from_turns_db,
    load_models_config,
)
from companion.guards.chip_policy import ConfigError, resolve_background_chip
from companion.guards.db import (
    count_unrecorded_turns,
    count_unreflected_turns,
    get_active_suppression,
    get_meta,
    has_active_lock_prefix,
    open_locks_db,
    open_turns_db,
    set_meta,
    set_suppression_lease,
)
from companion.guards.workload_budgets import (
    WORKLOAD_BUDGETS,
    check_workload_budget,
    is_workload_switched_off,
)
from companion.llm.client import LLMClient, LLMError
from companion.llm.errors import (
    ERROR_QUOTA_EXCEEDED,
    ERROR_RATE_LIMITED,
    ERROR_SERVER_ERROR,
    ERROR_TIMEOUT,
)
from companion.logging_store import log_companion_event
from companion.memory.diary import consider_diary_entry
from companion.memory.stats import record_decision_event
from companion.engine.tune import run_tune
from companion.engine.idle_thoughts import run_idle_thoughts
from companion.engine.raw_model_logs import (
    RAW_MODEL_LOG_RETENTION_DAYS,
    prune_raw_model_logs,
)
from companion.engine.reachout import (
    get_unanswered_reachout_count,
    load_reachout_config,
    roll_next_reachout_ts,
    run_reachout_knock,
)
from companion.engine.reflection import run_self_reflection
from companion.engine.wake_contract import (
    check_scheduler_budget_and_cooldown,
    clear_due_but_not_fired,
    close_wake_receipt,
    evaluate_recheck_condition,
    evaluate_wake_stop_condition,
    get_wake_contract,
    list_wake_receipts,
    load_scheduler_state,
    open_pending_wake_receipt,
    record_due_but_not_fired,
    record_preflight_skip,
    render_wake_provenance_context,
)
from companion.memory.scheduled_knocks import (
    expire_overdue_scheduled_knocks,
    get_due_scheduled_knock,
    resolve_scheduled_knocks_path,
    summarize_pending_scheduled_knocks_metadata,
)


class PulseExitReason(str, Enum):
    """Typed pulse loop exit reasons — never derived by substring-matching prose `detail`."""

    FIRED = "fired"
    EMPTY = "empty"
    NOT_DUE = "not_due"
    DELIBERATE_PAUSE = "deliberate_pause"
    BUSY_LOCK = "busy_lock"
    COOLDOWN = "cooldown"
    BUDGET = "budget"
    SWITCHED_OFF = "switched_off"
    NO_ELIGIBLE_KNOCK_MATERIAL = "no_eligible_knock_material"
    EMPTY_SCHEDULED_QUEUE = "empty_scheduled_queue"
    CONTRACT_DENIED = "contract_denied"
    SILENCE_CHOSEN = "silence_chosen"
    UNMAPPED_REASON = "unmapped_reason"
    ERROR = "error"


# Single canonical truth for whether each typed exit reason carries a `due_but_not_fired` row.
# Every table (`_STATUS_TO_TYPED_EXIT`, `_run_reach_out_pulse_module`, `scheduled_reachout_handled`,
# `_resolve_typed_pulse_exit_reason`) reads from this one dict — zero divergence on COOLDOWN or any reason.
_CANONICAL_HAS_DUE_ROW: dict[PulseExitReason, bool] = {
    PulseExitReason.FIRED: False,
    PulseExitReason.EMPTY: False,
    PulseExitReason.NOT_DUE: False,
    PulseExitReason.DELIBERATE_PAUSE: False,
    PulseExitReason.BUSY_LOCK: True,
    PulseExitReason.COOLDOWN: True,
    PulseExitReason.BUDGET: True,
    PulseExitReason.SWITCHED_OFF: True,
    PulseExitReason.NO_ELIGIBLE_KNOCK_MATERIAL: False,
    PulseExitReason.EMPTY_SCHEDULED_QUEUE: False,
    PulseExitReason.CONTRACT_DENIED: False,
    PulseExitReason.SILENCE_CHOSEN: False,
    PulseExitReason.UNMAPPED_REASON: False,
    PulseExitReason.ERROR: False,
}
assert set(_CANONICAL_HAS_DUE_ROW.keys()) == set(PulseExitReason), (
    f"_CANONICAL_HAS_DUE_ROW coverage drift: missing="
    f"{sorted(r.value for r in set(PulseExitReason) - set(_CANONICAL_HAS_DUE_ROW.keys()))}"
)


_REACHOUT_REASON_TO_EXIT: dict[str, PulseExitReason] = {
    "switched_off": PulseExitReason.SWITCHED_OFF,
    "budget_exhausted": PulseExitReason.BUDGET,
    "deferred_active_conversation": PulseExitReason.COOLDOWN,
    "cooldown": PulseExitReason.COOLDOWN,
    "paused_host_idle": PulseExitReason.DELIBERATE_PAUSE,
    "paused_presence_override": PulseExitReason.DELIBERATE_PAUSE,
    "disabled": PulseExitReason.DELIBERATE_PAUSE,
    "empty_scheduled_queue": PulseExitReason.EMPTY_SCHEDULED_QUEUE,
    "no_material": PulseExitReason.NO_ELIGIBLE_KNOCK_MATERIAL,
    "skipped_unchanged": PulseExitReason.NO_ELIGIBLE_KNOCK_MATERIAL,
    "busy": PulseExitReason.BUSY_LOCK,
    "refused_invalid_grounds": PulseExitReason.CONTRACT_DENIED,
    "refused_invalid_citation": PulseExitReason.CONTRACT_DENIED,
    "contract_denied": PulseExitReason.CONTRACT_DENIED,
    "silence": PulseExitReason.SILENCE_CHOSEN,
}

_STATUS_TO_TYPED_EXIT: dict[str, tuple[PulseExitReason, bool, bool]] = {
    # status -> (exit_reason, canonical has_due_row, is_due)
    "disabled": (
        PulseExitReason.DELIBERATE_PAUSE,
        _CANONICAL_HAS_DUE_ROW[PulseExitReason.DELIBERATE_PAUSE],
        False,
    ),
    "yielded_busy": (
        PulseExitReason.BUSY_LOCK,
        _CANONICAL_HAS_DUE_ROW[PulseExitReason.BUSY_LOCK],
        True,
    ),
    "suppressed_backoff": (
        PulseExitReason.COOLDOWN,
        _CANONICAL_HAS_DUE_ROW[PulseExitReason.COOLDOWN],
        True,
    ),
    "budget_exhausted": (
        PulseExitReason.BUDGET,
        _CANONICAL_HAS_DUE_ROW[PulseExitReason.BUDGET],
        True,
    ),
    "switched_off": (
        PulseExitReason.SWITCHED_OFF,
        _CANONICAL_HAS_DUE_ROW[PulseExitReason.SWITCHED_OFF],
        True,
    ),
    "too_soon": (
        PulseExitReason.NOT_DUE,
        _CANONICAL_HAS_DUE_ROW[PulseExitReason.NOT_DUE],
        True,
    ),
    "waiting_for_quiet_window": (
        PulseExitReason.NOT_DUE,
        _CANONICAL_HAS_DUE_ROW[PulseExitReason.NOT_DUE],
        True,
    ),
    "outside_active_hours": (
        PulseExitReason.NOT_DUE,
        _CANONICAL_HAS_DUE_ROW[PulseExitReason.NOT_DUE],
        True,
    ),
    "paused_host_idle": (
        PulseExitReason.DELIBERATE_PAUSE,
        _CANONICAL_HAS_DUE_ROW[PulseExitReason.DELIBERATE_PAUSE],
        True,
    ),
    "paused_presence_override": (
        PulseExitReason.DELIBERATE_PAUSE,
        _CANONICAL_HAS_DUE_ROW[PulseExitReason.DELIBERATE_PAUSE],
        True,
    ),
    "deferred_active_conversation": (
        PulseExitReason.COOLDOWN,
        _CANONICAL_HAS_DUE_ROW[PulseExitReason.COOLDOWN],
        True,
    ),
    "error": (
        PulseExitReason.ERROR,
        _CANONICAL_HAS_DUE_ROW[PulseExitReason.ERROR],
        True,
    ),
}


def _build_workload_budget_attribution(budget_chk: Any) -> dict[str, Any]:
    """Build complete metadata-only workload token budget attribution (used/cap/remaining/window)."""
    return {
        "budget_source": "workload_token_budget",
        "workload_id": str(budget_chk.workload_id),
        "window": "daily_and_monthly_utc",
        "daily_input_used": int(budget_chk.daily_input_used),
        "daily_input_cap": int(budget_chk.daily_input_cap),
        "daily_input_remaining": max(
            0, int(budget_chk.daily_input_cap) - int(budget_chk.daily_input_used)
        ),
        "daily_output_used": int(budget_chk.daily_output_used),
        "daily_output_cap": int(budget_chk.daily_output_cap),
        "daily_output_remaining": max(
            0, int(budget_chk.daily_output_cap) - int(budget_chk.daily_output_used)
        ),
        "monthly_input_used": int(budget_chk.monthly_input_used),
        "monthly_input_cap": int(budget_chk.monthly_input_cap),
        "monthly_output_used": int(budget_chk.monthly_output_used),
        "monthly_output_cap": int(budget_chk.monthly_output_cap),
    }


def _evaluate_pending_recheck_for_loop(
    name: str,
    *,
    prior_due_row: dict[str, Any] | None,
    any_busy: bool,
    active_lease: dict[str, Any] | None,
    pulse_stats_dir: str | Path | None,
    pulse_switches_dir: str | Path | None,
    pulse_logs_dir: str | Path | None,
    now_dt: dt.datetime,
) -> dict[str, Any] | None:
    """Evaluate a loop's pending recheck_condition using live scheduler/budget/switch signals."""
    if not isinstance(prior_due_row, dict) or not prior_due_row.get("recheck_condition"):
        return None
    prior_rc = str(prior_due_row.get("recheck_condition") or "")
    sched_cd_rem: int | None = None
    live_budget_allowed: bool | None = None
    live_switch_present: bool | None = None
    recheck_wl_id = _PULSE_MODULE_TO_WORKLOAD.get(name, name)
    if prior_rc == "scheduler_cooldown_expired":
        c_obj = get_wake_contract(name)
        if c_obj is not None:
            sc = check_scheduler_budget_and_cooldown(
                c_obj, stats_dir=pulse_stats_dir, now_utc=now_dt
            )
            sched_cd_rem = int(sc.get("cooldown_remaining_s", 0))
    elif prior_rc == "budget_window_reset":
        prior_bsrc = str(
            (prior_due_row.get("budget_attribution") or {}).get("budget_source") or ""
        )
        if prior_bsrc == "scheduler_per_window_wake_cap":
            c_obj = get_wake_contract(name)
            if c_obj is not None:
                sc = check_scheduler_budget_and_cooldown(
                    c_obj, stats_dir=pulse_stats_dir, now_utc=now_dt
                )
                live_budget_allowed = bool(
                    sc.get("allowed") or sc.get("skip_reason") != "budget"
                )
        elif recheck_wl_id in WORKLOAD_BUDGETS:
            wb_live = check_workload_budget(
                recheck_wl_id,
                stats_dir=pulse_stats_dir,
                switches_dir=pulse_switches_dir,
                now_utc=now_dt,
            )
            live_budget_allowed = bool(wb_live.allowed)
    elif prior_rc == "switch_file_removed":
        live_switch_present = bool(
            is_workload_switched_off(recheck_wl_id, switches_dir=pulse_switches_dir)
        )
    rec = evaluate_recheck_condition(
        prior_rc,
        locks_clear=(not any_busy),
        suppression_lease_active=(active_lease is not None),
        scheduler_cooldown_remaining_s=sched_cd_rem,
        budget_allowed=live_budget_allowed,
        switch_present=live_switch_present,
    )
    if rec.get("satisfied") is True:
        try:
            clear_due_but_not_fired(
                name,
                stats_dir=pulse_stats_dir,
                logs_dir=pulse_logs_dir,
                now_utc=now_dt,
            )
        except Exception:
            pass
    return rec


def _resolve_typed_pulse_exit_reason(
    *,
    module_name: str,
    status: str,
    llm_called: bool,
    outcome_meta: dict[str, Any] | None = None,
) -> tuple[PulseExitReason, bool, bool]:
    """Classify a dispatched pulse module outcome strictly from typed fields (never prose `detail`).

    Returns `(exit_reason, has_due_row, is_due)`.
    """
    if status == "error":
        return PulseExitReason.ERROR, False, True
    if llm_called:
        return PulseExitReason.FIRED, False, True

    meta = outcome_meta if isinstance(outcome_meta, dict) else {}
    raw_typed = meta.get("exit_reason")
    if isinstance(raw_typed, PulseExitReason):
        typed_reason: PulseExitReason | None = raw_typed
    elif isinstance(raw_typed, str) and raw_typed:
        try:
            typed_reason = PulseExitReason(raw_typed)
        except ValueError:
            typed_reason = None
    else:
        typed_reason = None

    if typed_reason is not None:
        canonical_row = _CANONICAL_HAS_DUE_ROW[typed_reason]
        has_row = bool(meta["has_due_row"]) if "has_due_row" in meta else canonical_row
        is_due = bool(meta["is_due"]) if "is_due" in meta else (status != "disabled")
        return typed_reason, has_row, is_due

    if status in _STATUS_TO_TYPED_EXIT:
        return _STATUS_TO_TYPED_EXIT[status]
    if status == "skipped_empty":
        if module_name == "reach_out":
            return PulseExitReason.NO_ELIGIBLE_KNOCK_MATERIAL, False, True
        return PulseExitReason.EMPTY, False, True
    if status == "executed":
        if module_name == "reach_out":
            return PulseExitReason.UNMAPPED_REASON, False, True
        return PulseExitReason.SILENCE_CHOSEN, False, True
    return PulseExitReason.ERROR, False, True

_DURATION_TOKEN_RE = re.compile(r"(\d+)\s*([dhms])", re.IGNORECASE)
_LLM_CATEGORY_TAG_RE = re.compile(r"\[llm_category=([a-z0-9_]+)\]", re.IGNORECASE)
_UNIT_SECONDS: dict[str, int] = {
    "d": 86400,
    "h": 3600,
    "m": 60,
    "s": 1,
}

PULSE_YIELD_BACKOFF_SECONDS: float = 120.0
PULSE_BUSY_LOCK_PREFIXES: tuple[str, ...] = (
    "session:",
    "diary:",
    "reflection:",
    "dream:",
    "dreamcycle:",
    "tune:",
    "idle_thoughts:",
    "reach_out:",
    "nightmares:",
    "permanence:",
    "mailbox:",
    "browser:",
    "discord:",
)
PULSE_RATE_LIMIT_BACKOFF_SECONDS: float = 300.0
PULSE_TRANSIENT_ERROR_BACKOFF_SECONDS: float = 120.0
PREMIUM_CAPABLE_PULSE_MODULES: frozenset[str] = frozenset(
    {"self_reflection", "idle_thoughts", "tune", "dreamcycle", "diary", "dream"}
)

_PULSE_MODULE_TO_WORKLOAD: dict[str, str] = {
    "tune": "tune",
    "dreamcycle": "tune",
    "mailbox_spontaneous": "mailbox",
}


def _filter_supported_kwargs(fn: Callable[..., Any], kwargs: dict[str, Any]) -> dict[str, Any]:
    """Return `kwargs` filtered to parameters accepted by `fn` (preserves cross-track compatibility)."""
    sig = inspect.signature(fn)
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()):
        return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def _format_pulse_exception_detail(exc: BaseException) -> str:
    """Attach structured `[llm_category=...]` tag when a module wrapper catches `LLMError`."""
    cat = getattr(exc, "category", None)
    if cat and isinstance(cat, str):
        return f"error: [llm_category={cat}] {str(exc)[:120]}"
    return f"error: {str(exc)[:120]}"


def _backoff_for_llm_category(category: str) -> tuple[float, str] | None:
    clean = (category or "").strip().lower()
    if clean == ERROR_RATE_LIMITED:
        return PULSE_RATE_LIMIT_BACKOFF_SECONDS, "http_429_rate_limit"
    if clean == ERROR_QUOTA_EXCEEDED:
        return PULSE_RATE_LIMIT_BACKOFF_SECONDS, "quota_exceeded"
    if clean in (ERROR_SERVER_ERROR, ERROR_TIMEOUT):
        return PULSE_TRANSIENT_ERROR_BACKOFF_SECONDS, "upstream_transient_error"
    return None


def _classify_pulse_error_backoff(
    detail: str,
    *,
    exc: BaseException | None = None,
) -> tuple[float, str] | None:
    """Detect operational rate-limit / quota / transient errors via structured `LLMError.category`."""
    if exc is not None:
        exc_cat = getattr(exc, "category", None)
        if isinstance(exc_cat, str) and exc_cat:
            mapped = _backoff_for_llm_category(exc_cat)
            if mapped is not None:
                return mapped

    tag_match = _LLM_CATEGORY_TAG_RE.search(detail or "")
    if tag_match:
        mapped = _backoff_for_llm_category(tag_match.group(1))
        if mapped is not None:
            return mapped

    low = (detail or "").lower()
    if any(tok in low for tok in ("http 429", "429", "rate limit", "too many requests")):
        return PULSE_RATE_LIMIT_BACKOFF_SECONDS, "http_429_rate_limit"
    if "quota" in low:
        return PULSE_RATE_LIMIT_BACKOFF_SECONDS, "quota_exceeded"
    if any(
        tok in low
        for tok in ("http 502", "http 503", "http 504", "http 529", "overloaded", "timed out", "timeout")
    ):
        return PULSE_TRANSIENT_ERROR_BACKOFF_SECONDS, "upstream_transient_error"
    return None


@dataclass(frozen=True)
class PulseModuleConfig:
    name: str
    enabled: bool
    min_interval: str
    max_interval: str
    min_seconds: int
    max_seconds: int
    chip: str
    description: str = ""
    quiet_idle_minutes: int = 30
    quiet_night_start_hour: int = 2
    quiet_night_end_hour: int = 8
    active_start_hour: int | None = 9
    active_end_hour: int | None = 23
    show_unopened_count_on_wake: bool = True
    skip_when_no_unopened: bool = True
    skip_when_unopened_present: bool = False


class PulseModulesDict(dict[str, PulseModuleConfig]):
    """Dict of configured pulse modules supporting legacy `['dreamcycle']` subscript fallback."""

    def __missing__(self, key: str) -> PulseModuleConfig:
        if key == "dreamcycle" and "tune" in self:
            return self["tune"]
        if key == "tune" and "dreamcycle" in self:
            return self["dreamcycle"]
        raise KeyError(key)


@dataclass(frozen=True)
class PulseConfig:
    enabled: bool
    poll_interval_seconds: int
    modules: PulseModulesDict


@dataclass(frozen=True)
class PulseRunResult:
    module: str
    status: str  # "disabled" | "scheduled" | "not_due" | "yielded_busy" | "skipped_empty" | "executed" | "error" | "unknown_module"
    detail: str
    next_run_ts: float | None
    llm_called: bool = False
    exit_reason: str = ""


def parse_duration_seconds(raw: str) -> int:
    """Parse human-friendly durations like `'6h'`, `'25m'`, `'4h45m'`, `'1d2h30m'`."""
    if not isinstance(raw, str) or not raw.strip():
        raise ConfigError(f"duration must be a non-empty string, got {raw!r}")
    compact = re.sub(r"\s+", "", raw.strip())
    pos = 0
    total = 0
    for match in _DURATION_TOKEN_RE.finditer(compact):
        if match.start() != pos:
            raise ConfigError(f"invalid duration format: {raw!r}")
        amount = int(match.group(1))
        unit = match.group(2).lower()
        total += amount * _UNIT_SECONDS[unit]
        pos = match.end()
    if pos != len(compact) or total <= 0:
        raise ConfigError(f"invalid or non-positive duration: {raw!r}")
    return total


def resolve_pulse_config_path(cfg_path: str | Path | None = None) -> Path:
    if cfg_path is not None:
        return Path(cfg_path)
    return get_config_dir() / "pulse.json"


def load_pulse_config(cfg_path: str | Path | None = None) -> PulseConfig:
    path = resolve_pulse_config_path(cfg_path)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"failed to load pulse config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"pulse config must be a JSON object: {path}")

    enabled = bool(raw.get("enabled", False))
    poll_s = int(raw.get("poll_interval_seconds", 60))
    if poll_s < 5:
        raise ConfigError("pulse.json 'poll_interval_seconds' must be >= 5")

    raw_modules = raw.get("modules", {})
    if not isinstance(raw_modules, dict):
        raise ConfigError("pulse.json 'modules' must be an object")

    modules: PulseModulesDict = PulseModulesDict()
    for name, entry in raw_modules.items():
        if not isinstance(entry, dict):
            raise ConfigError(f"pulse module {name!r} must be a JSON object")
        min_raw = str(entry.get("min_interval") or "").strip()
        max_raw = str(entry.get("max_interval") or "").strip()
        min_s = parse_duration_seconds(min_raw)
        max_s = parse_duration_seconds(max_raw)
        if min_s > max_s:
            raise ConfigError(
                f"pulse module {name!r} min_interval ({min_raw!r}) > max_interval ({max_raw!r})"
            )
        chip = resolve_background_chip(
            entry.get("chip", "cheap"),
            allow_premium=(str(name) in PREMIUM_CAPABLE_PULSE_MODULES),
        )
        is_mailbox_mod = str(name) in ("mailbox", "mailbox_spontaneous")
        is_spontaneous_mb = str(name) == "mailbox_spontaneous"
        raw_act_start = entry.get("active_start_hour", None if is_mailbox_mod else 9)
        raw_act_end = entry.get("active_end_hour", None if is_mailbox_mod else 23)
        modules[str(name)] = PulseModuleConfig(
            name=str(name),
            enabled=bool(entry.get("enabled", True)),
            min_interval=min_raw,
            max_interval=max_raw,
            min_seconds=min_s,
            max_seconds=max_s,
            chip=chip,
            description=str(entry.get("description") or "").strip(),
            quiet_idle_minutes=max(1, int(entry.get("quiet_idle_minutes", 30))),
            quiet_night_start_hour=int(entry.get("quiet_night_start_hour", 2)) % 24,
            quiet_night_end_hour=int(entry.get("quiet_night_end_hour", 8)) % 24,
            active_start_hour=(int(raw_act_start) % 24) if raw_act_start is not None else None,
            active_end_hour=(int(raw_act_end) % 24) if raw_act_end is not None else None,
            show_unopened_count_on_wake=bool(entry.get("show_unopened_count_on_wake", True)),
            skip_when_no_unopened=bool(entry.get("skip_when_no_unopened", not is_spontaneous_mb)),
            skip_when_unopened_present=bool(entry.get("skip_when_unopened_present", is_spontaneous_mb)),
        )

    return PulseConfig(
        enabled=enabled,
        poll_interval_seconds=poll_s,
        modules=modules,
    )


def _meta_next_key(module_name: str) -> str:
    return f"pulse:{module_name}:next_run_ts"


def _meta_last_key(module_name: str) -> str:
    return f"pulse:{module_name}:last_run_ts"


def _meta_last_event_ts_key(module_name: str) -> str:
    return f"pulse:{module_name}:last_event_ts"


def _meta_last_action_count_key(module_name: str) -> str:
    return f"pulse:{module_name}:last_action_count"


def _meta_last_color_key(module_name: str) -> str:
    return f"pulse:{module_name}:last_color"


def _meta_last_summary_key(module_name: str) -> str:
    return f"pulse:{module_name}:last_summary"


_FAILED_REFLECTION_OUTCOME_STATUSES: frozenset[str] = frozenset(
    {"skipped_invalid_json", "refused", "error", "parse_error"}
)


def _record_pulse_outcome_meta(
    turns_db_path: str | Path | None,
    module_name: str,
    *,
    event_ts: float,
    action_count: int,
    color: str,
    summary: str,
) -> None:
    """Persist last pulse outcome metadata atomically into `turns.sqlite -> meta`."""
    meta_con = open_turns_db(turns_db_path)
    try:
        set_meta(meta_con, _meta_last_event_ts_key(module_name), str(event_ts))
        set_meta(meta_con, _meta_last_action_count_key(module_name), str(int(action_count)))
        set_meta(meta_con, _meta_last_color_key(module_name), str(color))
        set_meta(meta_con, _meta_last_summary_key(module_name), str(summary))
    finally:
        meta_con.close()


def pulse_attention_color(action_count: int) -> str:
    """Map pulse decision count to Sofia's 3-color attention state.

    - 0 actions (decided not to do anything): 'red'
    - 1..5 actions (decided to do at least one thing): 'green'
    - 6+ actions: 'blue'
    """
    if action_count <= 0:
        return "red"
    if action_count >= 6:
        return "blue"
    return "green"


def _roll_next_run_ts(
    now_epoch: float,
    mod_cfg: PulseModuleConfig,
    rng: random.Random,
) -> float:
    if mod_cfg.min_seconds == mod_cfg.max_seconds:
        delta = float(mod_cfg.min_seconds)
    else:
        delta = rng.uniform(float(mod_cfg.min_seconds), float(mod_cfg.max_seconds))
    return now_epoch + delta


# ---------------------------------------------------------------------------
# Built-in & extensible pulse module registry
# ---------------------------------------------------------------------------

PulseModuleHandler = Callable[..., tuple[str, str, bool]]
PULSE_MODULE_REGISTRY: dict[str, PulseModuleHandler] = {}


def register_pulse_module(name: str, handler: PulseModuleHandler) -> None:
    """Register a pulse module handler returning `(status, detail, llm_called)`."""
    PULSE_MODULE_REGISTRY[name] = handler


def _run_diary_pulse_module(
    *,
    mod_cfg: PulseModuleConfig,
    client: LLMClient | None,
    models_cfg: ModelsConfig | None,
    turns_db_path: str | Path | None,
    locks_db_path: str | Path | None,
    shelf_dir: str | Path | None,
    diary_dir: str | Path | None,
    companion_cfg_path: str | Path | None,
    now_fn: Callable[[], dt.datetime],
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    **_extra: Any,
) -> tuple[str, str, bool]:
    # Cheap preflight BEFORE any model call: if 0 unrecorded turns, skip completely!
    con = open_turns_db(turns_db_path)
    try:
        unrecorded = count_unrecorded_turns(con)
    finally:
        con.close()

    if unrecorded == 0:
        return "skipped_empty", "0 unrecorded messages; no decision needed", False

    diary_kwargs = _filter_supported_kwargs(
        consider_diary_entry,
        {
            "trigger": "pulse",
            "chip_override": mod_cfg.chip,
            "allow_premium_background": (mod_cfg.chip == "premium"),
            "client": client,
            "models_cfg": models_cfg,
            "turns_db_path": turns_db_path,
            "locks_db_path": locks_db_path,
            "shelf_dir": shelf_dir,
            "library_dir": library_dir,
            "archive_dir": archive_dir,
            "diary_dir": diary_dir,
            "stats_dir": stats_dir,
            "logs_dir": logs_dir,
            "switches_dir": switches_dir,
            "companion_cfg_path": companion_cfg_path,
            "now_fn": now_fn,
        },
    )
    res = consider_diary_entry(**diary_kwargs)
    if res.reason in ("switched_off", "budget_exhausted"):
        return res.reason, f"diary {res.reason}", False
    if res.reason == "no_unrecorded_turns":
        return "skipped_empty", "0 unrecorded messages", False
    if res.reason == "busy":
        return "yielded_busy", "diary lock busy", False
    if res.reason == "cooldown":
        return "executed", f"cooldown ({res.cooldown_remaining_s}s remaining)", False
    if res.reason == "parse_error":
        return (
            "executed",
            f"diary parse error after checking {res.turns_considered} turns; turns kept unrecorded (chip={res.chip_id})",
            True,
        )
    if res.wrote:
        return (
            "executed",
            f"wrote diary entry for {res.date_str} ({res.turns_recorded} turns recorded, chip={res.chip_id})",
            True,
        )
    return (
        "executed",
        f"being declined after checking {res.turns_considered} turns (chip={res.chip_id})",
        True,
    )


register_pulse_module("diary", _run_diary_pulse_module)


def _run_self_reflection_pulse_module(
    *,
    mod_cfg: PulseModuleConfig,
    client: LLMClient | None,
    models_cfg: ModelsConfig | None,
    turns_db_path: str | Path | None,
    locks_db_path: str | Path | None,
    shelf_dir: str | Path | None,
    diary_dir: str | Path | None,
    companion_cfg_path: str | Path | None,
    now_fn: Callable[[], dt.datetime],
    library_dir: str | Path | None = None,
    drafts_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    objections_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    pulse_cfg_path: str | Path | None = None,
    wake_source: str = "pulse_timer",
    is_forced: bool = False,
    tick_id: str = "",
    due_at_utc: dt.datetime | None = None,
    outcome_meta: dict[str, Any] | None = None,
    **_extra: Any,
) -> tuple[str, str, bool]:
    # Stage 3 v1 cron loop wired end-to-end through PulseWakeContract:
    # 1. Mechanical preflight + stop condition evaluated BEFORE any wake or LLM call.
    # 2. Scheduler-owned budget/cooldown gate checked BEFORE opening pending receipt.
    # 3. Phase 1 pending wake receipt written & verified BEFORE calling resident turn.
    # 4. Wake provenance injected into resident prompt context (no new tool required).
    # 5. Phase 2 receipt closed & verified with typed outcome (`fired`, `silent_by_choice`,
    #    `deferred_budget`, `deferred_condition`, `error`).
    contract = get_wake_contract("self_reflection")
    assert contract is not None
    now_utc = now_fn()

    con = open_turns_db(turns_db_path)
    try:
        unreflected = count_unreflected_turns(con)
        unrecorded_diary = count_unrecorded_turns(con)
    finally:
        con.close()

    from companion.memory.autonomy import list_autonomous_changes
    from companion.memory.promotion import list_drafts

    base_data_dir = infer_data_dir_from_turns_db(turns_db_path)
    eff_changes = (
        Path(changes_dir)
        if changes_dir is not None
        else (base_data_dir / "changes" if base_data_dir is not None else None)
    )
    eff_stats = (
        Path(stats_dir)
        if stats_dir is not None
        else (base_data_dir / "stats" if base_data_dir is not None else None)
    )
    denied_count = len(list_drafts(drafts_dir=drafts_dir, status="denied_justified"))
    flagged_count = len(list_autonomous_changes(changes_dir=eff_changes, awaiting_companion_only=True))
    has_work = not (
        unreflected == 0 and unrecorded_diary == 0 and denied_count == 0 and flagged_count == 0
    )

    stop_eval = evaluate_wake_stop_condition(
        contract,
        due=True,
        has_work=has_work,
    )
    if not stop_eval.may_wake:
        try:
            record_preflight_skip(
                "self_reflection",
                reason=str(stop_eval.skip_reason or "empty"),
                stats_dir=eff_stats,
                logs_dir=logs_dir,
                now_utc=now_utc,
            )
            clear_due_but_not_fired(
                "self_reflection",
                stats_dir=eff_stats,
                logs_dir=logs_dir,
                now_utc=now_utc,
            )
        except Exception:
            pass
        record_decision_event(
            kind="self_reflection",
            trigger="pulse",
            chip_id=mod_cfg.chip,
            model="",
            offered_actions=[],
            chosen_actions=[],
            reason="skipped_empty",
            skip_reason="preflight: 0 unreflected turns, 0 unrecorded diary turns, 0 denied drafts, 0 flagged changes",
            llm_calls=0,
            turns_considered=0,
            stats_dir=eff_stats,
            now_utc=now_utc,
        )
        return "skipped_empty", "0 unreflected, 0 unrecorded diary, 0 denied/flagged reviews", False

    if not is_forced:
        sched_chk = check_scheduler_budget_and_cooldown(
            contract,
            stats_dir=eff_stats,
            now_utc=now_utc,
        )
        if not sched_chk["allowed"]:
            s_reason = str(sched_chk.get("skip_reason") or "budget")
            recheck_cond = (
                "scheduler_cooldown_expired"
                if s_reason == "cooldown"
                else "budget_window_reset"
            )
            budget_attr = (
                {
                    "budget_source": "scheduler_per_window_wake_cap",
                    "workload_id": contract.budget_workload_id,
                    "window_seconds": int(contract.window_seconds),
                    "cap": int(sched_chk.get("window_cap", contract.per_window_wake_cap)),
                    "used": int(sched_chk.get("window_used", 0)),
                    "remaining": int(sched_chk.get("window_remaining", 0)),
                }
                if s_reason == "budget"
                else None
            )
            try:
                record_preflight_skip(
                    "self_reflection",
                    reason=s_reason,
                    budget_attribution=budget_attr,
                    stats_dir=eff_stats,
                    logs_dir=logs_dir,
                    now_utc=now_utc,
                )
                record_due_but_not_fired(
                    "self_reflection",
                    reason=s_reason,
                    due_at_utc=due_at_utc,
                    recheck_condition=recheck_cond,
                    budget_attribution=budget_attr,
                    stats_dir=eff_stats,
                    logs_dir=logs_dir,
                    now_utc=now_utc,
                )
            except Exception:
                pass
            if s_reason == "cooldown":
                return (
                    "suppressed_backoff",
                    f"scheduler cooldown active ({sched_chk.get('cooldown_remaining_s', 0)}s remaining)",
                    False,
                )
            return (
                "budget_exhausted",
                f"scheduler window wake cap reached ({sched_chk.get('window_used', 0)}/{sched_chk.get('window_cap', 0)})",
                False,
            )

    eff_tick_id = tick_id or f"pulse_{now_utc.strftime('%Y%m%dT%H%M%SZ')}_self_reflection"
    pending_wake = open_pending_wake_receipt(
        contract,
        source=wake_source,
        reason="cron_due_with_unreflected_work",
        tick_id=eff_tick_id,
        what_changed_or_due={
            "unreflected_turns": unreflected,
            "unrecorded_diary": unrecorded_diary,
            "denied_drafts": denied_count,
            "flagged_changes": flagged_count,
        },
        source_file_path=pulse_cfg_path,
        stats_dir=eff_stats,
        logs_dir=logs_dir,
        now_utc=now_utc,
    )
    wake_id = str(pending_wake["wake_id"])
    try:
        due_snapshot = list_wake_receipts(stats_dir=eff_stats, now_utc=now_utc).get(
            "due_but_not_fired", []
        )
    except Exception:
        due_snapshot = []
    wake_prov_line = render_wake_provenance_context(
        pending_wake,
        due_but_not_fired=due_snapshot,
    )

    def _safe_close_wake(
        *,
        outcome: str,
        llm_calls: int = 0,
        error_code: str = "",
        recheck_condition: str = "",
    ) -> None:
        try:
            close_wake_receipt(
                wake_id,
                outcome=outcome,
                llm_calls=llm_calls,
                error_code=error_code,
                recheck_condition=recheck_condition,
                stats_dir=eff_stats,
                logs_dir=logs_dir,
                now_utc=now_fn(),
            )
        except Exception:
            pass

    try:
        refl_kwargs = _filter_supported_kwargs(
            run_self_reflection,
            {
                "trigger": "pulse",
                "chip_override": mod_cfg.chip,
                "allow_premium_background": (mod_cfg.chip == "premium"),
                "client": client,
                "models_cfg": models_cfg,
                "turns_db_path": turns_db_path,
                "locks_db_path": locks_db_path,
                "shelf_dir": shelf_dir,
                "library_dir": library_dir,
                "drafts_dir": drafts_dir,
                "archive_dir": archive_dir,
                "backups_dir": backups_dir,
                "changes_dir": eff_changes,
                "diary_dir": diary_dir,
                "objections_dir": objections_dir,
                "suggestions_dir": suggestions_dir,
                "stats_dir": eff_stats,
                "logs_dir": logs_dir,
                "switches_dir": switches_dir,
                "companion_cfg_path": companion_cfg_path,
                "wake_provenance_line": wake_prov_line,
                "now_fn": now_fn,
            },
        )
        res = run_self_reflection(**refl_kwargs)
    except Exception as exc:
        err_summary = _format_pulse_exception_detail(exc)
        _safe_close_wake(outcome="error", llm_calls=0, error_code=type(exc).__name__)
        _record_pulse_outcome_meta(
            turns_db_path,
            "self_reflection",
            event_ts=now_fn().timestamp(),
            action_count=0,
            color="red",
            summary=err_summary[:120],
        )
        return "error", err_summary, True

    res_calls = int(getattr(res, "llm_calls", 0) or 0)
    if res.reason in ("switched_off", "budget_exhausted"):
        is_sw = res.reason == "switched_off"
        rc_cond = "switch_file_removed" if is_sw else "budget_window_reset"
        if is_sw:
            b_attr = None
        else:
            b_attr = _build_workload_budget_attribution(
                check_workload_budget(
                    "self_reflection",
                    stats_dir=eff_stats,
                    switches_dir=switches_dir,
                    now_utc=now_fn(),
                )
            )
        if isinstance(outcome_meta, dict):
            outcome_meta["exit_reason"] = (
                PulseExitReason.SWITCHED_OFF.value if is_sw else PulseExitReason.BUDGET.value
            )
            outcome_meta["has_due_row"] = True
        _safe_close_wake(
            outcome="deferred_budget",
            llm_calls=res_calls,
            error_code=res.reason,
            recheck_condition=rc_cond,
        )
        try:
            record_due_but_not_fired(
                "self_reflection",
                reason="switched_off" if is_sw else "budget",
                due_at_utc=due_at_utc,
                recheck_condition=rc_cond,
                budget_attribution=b_attr,
                stats_dir=eff_stats,
                logs_dir=logs_dir,
                now_utc=now_fn(),
            )
        except Exception:
            pass
        return res.reason, f"self_reflection {res.reason}", False

    if res.reason == "nothing_new":
        if isinstance(outcome_meta, dict):
            outcome_meta["exit_reason"] = PulseExitReason.EMPTY.value
            outcome_meta["has_due_row"] = False
        _safe_close_wake(outcome="silent_by_choice", llm_calls=res_calls)
        return "skipped_empty", "no new messages", False
    if res.reason == "busy":
        if isinstance(outcome_meta, dict):
            outcome_meta["exit_reason"] = PulseExitReason.BUSY_LOCK.value
            outcome_meta["has_due_row"] = True
        _safe_close_wake(
            outcome="deferred_condition",
            llm_calls=res_calls,
            recheck_condition="locks_clear",
        )
        try:
            record_due_but_not_fired(
                "self_reflection",
                reason="busy_lock",
                due_at_utc=due_at_utc,
                recheck_condition="locks_clear",
                stats_dir=eff_stats,
                logs_dir=logs_dir,
                now_utc=now_fn(),
            )
        except Exception:
            pass
        return "yielded_busy", "reflection lock busy", False
    if res.reason == "cooldown":
        if isinstance(outcome_meta, dict):
            outcome_meta["exit_reason"] = PulseExitReason.COOLDOWN.value
            outcome_meta["has_due_row"] = True
        _safe_close_wake(
            outcome="deferred_condition",
            llm_calls=res_calls,
            recheck_condition="scheduler_cooldown_expired",
        )
        try:
            record_due_but_not_fired(
                "self_reflection",
                reason="cooldown",
                due_at_utc=due_at_utc,
                recheck_condition="scheduler_cooldown_expired",
                stats_dir=eff_stats,
                logs_dir=logs_dir,
                now_utc=now_fn(),
            )
        except Exception:
            pass
        return "executed", f"cooldown ({res.cooldown_remaining_s}s remaining)", False
    if res.reason == "triage_parse_error":
        _safe_close_wake(
            outcome="error",
            llm_calls=max(1, res_calls),
            error_code="triage_parse_error",
        )
        err_summary = f"triage parse error; turns kept unreflected (chip={res.chip_id})"
        _record_pulse_outcome_meta(
            turns_db_path,
            "self_reflection",
            event_ts=now_fn().timestamp(),
            action_count=0,
            color="red",
            summary=f"error: {err_summary[:112]}",
        )
        return "error", err_summary, True

    if res.action_outcomes:
        succeeded_actions = [
            str(o.get("action") or "")
            for o in res.action_outcomes
            if str(o.get("status") or "").strip().lower() not in _FAILED_REFLECTION_OUTCOME_STATUSES
        ]
        failed_actions = [
            str(o.get("action") or "")
            for o in res.action_outcomes
            if str(o.get("status") or "").strip().lower() in _FAILED_REFLECTION_OUTCOME_STATUSES
        ]
        action_count = len(succeeded_actions)
    else:
        succeeded_actions = list(res.chosen_actions)
        failed_actions = []
        action_count = len(succeeded_actions)

    event_ts = now_fn().timestamp()
    if res.chosen_actions and action_count == 0 and failed_actions:
        _safe_close_wake(
            outcome="error",
            llm_calls=max(1, res_calls),
            error_code="all_actions_failed",
        )
        err_summary = f"error: all chosen action(s) failed [{', '.join(failed_actions)}]"
        _record_pulse_outcome_meta(
            turns_db_path,
            "self_reflection",
            event_ts=event_ts,
            action_count=0,
            color="red",
            summary=err_summary[:120],
        )
        return (
            "error",
            f"triaged {res.turns_reviewed} turn(s); {err_summary} (chip={res.chip_id})",
            True,
        )

    color = pulse_attention_color(action_count)
    summary = (
        "chose no actions"
        if action_count == 0
        else f"{action_count} action(s): {', '.join(succeeded_actions)}"
    )
    _record_pulse_outcome_meta(
        turns_db_path,
        "self_reflection",
        event_ts=event_ts,
        action_count=action_count,
        color=color,
        summary=summary,
    )

    if not res.chosen_actions:
        _safe_close_wake(outcome="silent_by_choice", llm_calls=max(1, res_calls))
        return (
            "executed",
            f"triaged {res.turns_reviewed} turn(s); chose no actions (chip={res.chip_id})",
            True,
        )
    _safe_close_wake(outcome="fired", llm_calls=max(1, res_calls))
    actions_str = ", ".join(succeeded_actions)
    return (
        "executed",
        f"triaged {res.turns_reviewed} turn(s); executed [{actions_str}] (chip={res.chip_id})",
        True,
    )


register_pulse_module("self_reflection", _run_self_reflection_pulse_module)


def _run_tune_pulse_module(
    *,
    mod_cfg: PulseModuleConfig,
    client: LLMClient | None,
    models_cfg: ModelsConfig | None,
    turns_db_path: str | Path | None,
    locks_db_path: str | Path | None,
    shelf_dir: str | Path | None,
    diary_dir: str | Path | None,
    companion_cfg_path: str | Path | None,
    now_fn: Callable[[], dt.datetime],
    library_dir: str | Path | None = None,
    drafts_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    objections_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    **_extra: Any,
) -> tuple[str, str, bool]:
    meta_mod = mod_cfg.name if mod_cfg.name in ("tune", "dreamcycle") else "tune"
    try:
        res = run_tune(
            trigger="pulse",
            chip_override=mod_cfg.chip,
            allow_premium_background=(mod_cfg.chip == "premium"),
            client=client,
            models_cfg=models_cfg,
            turns_db_path=turns_db_path,
            locks_db_path=locks_db_path,
            shelf_dir=shelf_dir,
            library_dir=library_dir,
            drafts_dir=drafts_dir,
            archive_dir=archive_dir,
            backups_dir=backups_dir,
            changes_dir=changes_dir,
            diary_dir=diary_dir,
            objections_dir=objections_dir,
            suggestions_dir=suggestions_dir,
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            switches_dir=switches_dir,
            companion_cfg_path=companion_cfg_path,
            now_fn=now_fn,
        )
    except Exception as exc:
        err_summary = _format_pulse_exception_detail(exc)
        _record_pulse_outcome_meta(
            turns_db_path,
            meta_mod,
            event_ts=now_fn().timestamp(),
            action_count=0,
            color="red",
            summary=err_summary[:120],
        )
        return "error", err_summary, True

    if res.reason in ("switched_off", "budget_exhausted"):
        return res.reason, res.skip_reason or f"tune {res.reason}", False
    if res.reason == "nothing_aged":
        return "skipped_empty", res.skip_reason or "no aged shelf material", False
    if res.reason == "busy":
        return "yielded_busy", "tune lock busy", False
    if res.reason == "error":
        err_summary = f"error: {(res.skip_reason or 'tune failed')[:120]}"
        _record_pulse_outcome_meta(
            turns_db_path,
            meta_mod,
            event_ts=now_fn().timestamp(),
            action_count=0,
            color="red",
            summary=err_summary,
        )
        return "error", err_summary, res.llm_calls > 0

    op_count = len(res.operations_drafted)
    color = pulse_attention_color(op_count)
    event_ts = now_fn().timestamp()
    summary = (
        f"SILENCE ({res.llm_calls} call): {res.skip_reason}"
        if op_count == 0
        else f"{op_count} hygiene operation(s)"
    )
    _record_pulse_outcome_meta(
        turns_db_path,
        meta_mod,
        event_ts=event_ts,
        action_count=op_count,
        color=color,
        summary=summary,
    )

    return "executed", summary, res.llm_calls > 0


_run_dreamcycle_pulse_module = _run_tune_pulse_module
register_pulse_module("tune", _run_tune_pulse_module)
register_pulse_module("dreamcycle", _run_tune_pulse_module)


def _run_idle_thoughts_pulse_module(
    *,
    mod_cfg: PulseModuleConfig,
    client: LLMClient | None,
    models_cfg: ModelsConfig | None,
    turns_db_path: str | Path | None,
    locks_db_path: str | Path | None,
    shelf_dir: str | Path | None,
    diary_dir: str | Path | None,
    companion_cfg_path: str | Path | None,
    now_fn: Callable[[], dt.datetime],
    library_dir: str | Path | None = None,
    drafts_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    **_extra: Any,
) -> tuple[str, str, bool]:
    try:
        idle_kwargs = _filter_supported_kwargs(
            run_idle_thoughts,
            {
                "trigger": "pulse",
                "chip_override": mod_cfg.chip,
                "allow_premium_background": (mod_cfg.chip == "premium"),
                "client": client,
                "models_cfg": models_cfg,
                "turns_db_path": turns_db_path,
                "locks_db_path": locks_db_path,
                "shelf_dir": shelf_dir,
                "library_dir": library_dir,
                "drafts_dir": drafts_dir,
                "archive_dir": archive_dir,
                "backups_dir": backups_dir,
                "changes_dir": changes_dir,
                "diary_dir": diary_dir,
                "stats_dir": stats_dir,
                "logs_dir": logs_dir,
                "switches_dir": switches_dir,
                "companion_cfg_path": companion_cfg_path,
                "now_fn": now_fn,
            },
        )
        res = run_idle_thoughts(**idle_kwargs)
    except Exception as exc:
        err_summary = _format_pulse_exception_detail(exc)
        _record_pulse_outcome_meta(
            turns_db_path,
            "idle_thoughts",
            event_ts=now_fn().timestamp(),
            action_count=0,
            color="red",
            summary=err_summary[:120],
        )
        return "error", err_summary, True

    if res.reason in ("switched_off", "budget_exhausted"):
        return res.reason, res.skip_reason or f"idle_thoughts {res.reason}", False
    if res.reason == "nothing_open":
        return "skipped_empty", res.skip_reason or "0 open threads and 0 carryover items", False
    if res.reason == "busy":
        return "yielded_busy", "idle_thoughts lock busy", False
    if res.reason == "error" or res.destination == "none":
        err_summary = f"error: {(res.skip_reason or 'idle_thoughts apply failed')[:120]}"
        _record_pulse_outcome_meta(
            turns_db_path,
            "idle_thoughts",
            event_ts=now_fn().timestamp(),
            action_count=0,
            color="red",
            summary=err_summary,
        )
        return "error", err_summary, res.llm_calls > 0

    acted = 0 if res.destination == "silence" else 1
    color = pulse_attention_color(acted)
    event_ts = now_fn().timestamp()
    summary = (
        f"SILENCE ({res.llm_calls} call): {res.skip_reason}"
        if acted == 0
        else f"idle thought -> {res.destination}"
    )
    _record_pulse_outcome_meta(
        turns_db_path,
        "idle_thoughts",
        event_ts=event_ts,
        action_count=acted,
        color=color,
        summary=summary,
    )

    return "executed", summary, res.llm_calls > 0


register_pulse_module("idle_thoughts", _run_idle_thoughts_pulse_module)


def _run_reach_out_pulse_module(
    *,
    mod_cfg: PulseModuleConfig,
    client: LLMClient | None,
    models_cfg: ModelsConfig | None,
    turns_db_path: str | Path | None,
    locks_db_path: str | Path | None,
    shelf_dir: str | Path | None,
    diary_dir: str | Path | None,
    companion_cfg_path: str | Path | None,
    now_fn: Callable[[], dt.datetime],
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    reachout_cfg_path: str | Path | None = None,
    idle_seconds_fn: Callable[[], float | None] | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    knocks_path: str | Path | None = None,
    outcome_meta: dict[str, Any] | None = None,
    **_extra: Any,
) -> tuple[str, str, bool]:
    try:
        ro_kwargs = _filter_supported_kwargs(
            run_reachout_knock,
            {
                "trigger": "pulse",
                "chip_override": mod_cfg.chip,
                "client": client,
                "models_cfg": models_cfg,
                "reachout_cfg_path": reachout_cfg_path,
                "turns_db_path": turns_db_path,
                "locks_db_path": locks_db_path,
                "shelf_dir": shelf_dir,
                "library_dir": library_dir,
                "archive_dir": archive_dir,
                "backups_dir": backups_dir,
                "changes_dir": changes_dir,
                "diary_dir": diary_dir,
                "stats_dir": stats_dir,
                "logs_dir": logs_dir,
                "switches_dir": switches_dir,
                "knocks_path": knocks_path,
                "companion_cfg_path": companion_cfg_path,
                "now_fn": now_fn,
                "idle_seconds_fn": idle_seconds_fn,
            },
        )
        res = run_reachout_knock(**ro_kwargs)
    except Exception as exc:
        err_summary = _format_pulse_exception_detail(exc)
        if isinstance(outcome_meta, dict):
            outcome_meta["exit_reason"] = PulseExitReason.ERROR.value
            outcome_meta["has_due_row"] = False
        _record_pulse_outcome_meta(
            turns_db_path,
            "reach_out",
            event_ts=now_fn().timestamp(),
            action_count=0,
            color="red",
            summary=err_summary[:120],
        )
        return "error", err_summary, True

    typed_exit = _REACHOUT_REASON_TO_EXIT.get(str(res.reason or ""))
    if isinstance(outcome_meta, dict):
        if typed_exit is not None:
            outcome_meta["exit_reason"] = typed_exit.value
            outcome_meta["has_due_row"] = _CANONICAL_HAS_DUE_ROW[typed_exit]
            outcome_meta["is_due"] = res.reason != "disabled"
        elif res.reason != "reached_out" and res.llm_calls == 0:
            # Unmapped non-LLM reach_out reason MUST surface typed UNMAPPED_REASON, never silent NO_ELIGIBLE_KNOCK_MATERIAL!
            outcome_meta["exit_reason"] = PulseExitReason.UNMAPPED_REASON.value
            outcome_meta["has_due_row"] = _CANONICAL_HAS_DUE_ROW[PulseExitReason.UNMAPPED_REASON]
            outcome_meta["unmapped_reason"] = str(res.reason or "")
            outcome_meta["is_due"] = True

    if res.reason in ("switched_off", "budget_exhausted"):
        if res.reason == "budget_exhausted" and isinstance(outcome_meta, dict):
            outcome_meta["budget_attribution"] = _build_workload_budget_attribution(
                check_workload_budget(
                    "reach_out",
                    stats_dir=stats_dir,
                    switches_dir=switches_dir,
                    now_utc=now_fn(),
                )
            )
        return res.reason, res.skip_reason or f"reach_out {res.reason}", False
    if res.reason == "deferred_active_conversation":
        try:
            record_due_but_not_fired(
                "reach_out",
                reason="cooldown",
                recheck_condition="active_conversation_gap_30m",
                stats_dir=stats_dir,
                logs_dir=logs_dir,
                now_utc=now_fn(),
            )
        except Exception:
            pass
        return "deferred_active_conversation", res.skip_reason or "active conversation guard", False
    if res.reason in ("paused_host_idle", "paused_presence_override"):
        return res.reason, res.skip_reason or "host paused reach-out", False
    if res.reason == "disabled":
        return "disabled", res.skip_reason or "reachout disabled", False
    if res.reason in ("no_material", "skipped_unchanged", "empty_scheduled_queue"):
        return "skipped_empty", res.skip_reason or "no material for reach-out", False
    if res.reason == "busy":
        return "yielded_busy", "reach_out lock busy", False

    acted = 1 if res.reason == "reached_out" else 0
    color = pulse_attention_color(acted)
    event_ts = now_fn().timestamp()
    if acted:
        summary = f"reached out ({res.grounds_type}) in session {(res.session_id or '')[:8]}"
    elif res.reason in ("refused_invalid_grounds", "refused_invalid_citation", "contract_denied"):
        summary = f"refused: {res.error[:120]}"
    else:
        summary = f"SILENCE ({res.llm_calls} call): {res.skip_reason}"
    _record_pulse_outcome_meta(
        turns_db_path,
        "reach_out",
        event_ts=event_ts,
        action_count=acted,
        color=color,
        summary=summary,
    )

    return "executed", summary, res.llm_calls > 0


register_pulse_module("reach_out", _run_reach_out_pulse_module)


def _run_dream_pulse_module(
    *,
    mod_cfg: PulseModuleConfig,
    client: LLMClient | None,
    models_cfg: ModelsConfig | None,
    turns_db_path: str | Path | None,
    locks_db_path: str | Path | None,
    shelf_dir: str | Path | None,
    diary_dir: str | Path | None,
    companion_cfg_path: str | Path | None,
    now_fn: Callable[[], dt.datetime],
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    idle_seconds_fn: Callable[[], float | None] | None = None,
    **_extra: Any,
) -> tuple[str, str, bool]:
    _ = diary_dir
    # Lazy import preserves strict parallel import independence between tracks 09a and 09b.
    from companion.engine.dream import run_biological_sleep

    dream_kwargs = _filter_supported_kwargs(
        run_biological_sleep,
        {
            "trigger": "pulse",
            "chip_override": mod_cfg.chip,
            "allow_premium_background": (mod_cfg.chip == "premium"),
            "min_interval_hours": float(mod_cfg.min_seconds) / 3600.0,
            "max_interval_hours": float(mod_cfg.max_seconds) / 3600.0,
            "idle_threshold_seconds": float(mod_cfg.quiet_idle_minutes) * 60.0,
            "night_start_hour": mod_cfg.quiet_night_start_hour,
            "night_end_hour": mod_cfg.quiet_night_end_hour,
            "client": client,
            "models_cfg": models_cfg,
            "turns_db_path": turns_db_path,
            "locks_db_path": locks_db_path,
            "shelf_dir": shelf_dir,
            "library_dir": library_dir,
            "archive_dir": archive_dir,
            "stats_dir": stats_dir,
            "logs_dir": logs_dir,
            "switches_dir": switches_dir,
            "companion_cfg_path": companion_cfg_path,
            "now_fn": now_fn,
            "idle_seconds_fn": idle_seconds_fn,
        },
    )
    res = run_biological_sleep(**dream_kwargs)
    if res.reason in ("too_soon", "waiting_for_quiet_window"):
        return res.reason, f"sleep preflight: {res.reason}", False
    if res.reason == "busy":
        return "yielded_busy", "dream lock busy", False

    rem_cnt = len(res.rem.candidates_written) if res.rem is not None else 0
    nrem_prom = res.nrem.ltm_promoted if res.nrem is not None else 0
    action_count = rem_cnt + nrem_prom
    summary = f"NREM +{nrem_prom} LTM; REM +{rem_cnt} candidate(s)"
    _record_pulse_outcome_meta(
        turns_db_path,
        "dream",
        event_ts=now_fn().timestamp(),
        action_count=action_count,
        color=pulse_attention_color(action_count),
        summary=summary,
    )
    return "executed", summary, res.llm_calls > 0


register_pulse_module("dream", _run_dream_pulse_module)


def _run_permanence_pulse_module(
    *,
    mod_cfg: PulseModuleConfig,
    client: LLMClient | None,
    models_cfg: ModelsConfig | None,
    turns_db_path: str | Path | None,
    locks_db_path: str | Path | None,
    shelf_dir: str | Path | None,
    diary_dir: str | Path | None,
    companion_cfg_path: str | Path | None,
    now_fn: Callable[[], dt.datetime],
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    **_extra: Any,
) -> tuple[str, str, bool]:
    from companion.engine.permanence import run_permanence_cycle

    res = run_permanence_cycle(
        trigger="pulse",
        chip_override=mod_cfg.chip,
        active_start_hour=mod_cfg.active_start_hour,
        active_end_hour=mod_cfg.active_end_hour,
        client=client,
        models_cfg=models_cfg,
        turns_db_path=turns_db_path,
        locks_db_path=locks_db_path,
        shelf_dir=shelf_dir,
        library_dir=library_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        diary_dir=diary_dir,
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        switches_dir=switches_dir,
        companion_cfg_path=companion_cfg_path,
        now_fn=now_fn,
    )
    if res.reason == "outside_active_hours":
        return "outside_active_hours", res.skip_reason, False
    if res.reason.startswith("budget_halted"):
        return "skipped_empty", res.skip_reason, False
    if res.reason == "busy":
        return "yielded_busy", "permanence lock busy", False

    acted = len(res.recorded_ids)
    summary = (
        (
            f"SILENCE ({res.llm_calls} call): {res.skip_reason}"
            if res.skip_reason
            else f"SILENCE ({res.llm_calls} call)"
        )
        if acted == 0
        else f"permanence ({res.activity_chosen}): +{acted} ledger entry(s)"
    )
    _record_pulse_outcome_meta(
        turns_db_path,
        "permanence",
        event_ts=now_fn().timestamp(),
        action_count=acted,
        color=pulse_attention_color(acted),
        summary=summary,
    )
    return "executed", summary, res.llm_calls > 0


register_pulse_module("permanence", _run_permanence_pulse_module)


def _run_mailbox_pulse_module(
    *,
    mod_cfg: PulseModuleConfig,
    client: LLMClient | None,
    models_cfg: ModelsConfig | None,
    turns_db_path: str | Path | None,
    locks_db_path: str | Path | None,
    shelf_dir: str | Path | None,
    diary_dir: str | Path | None = None,
    companion_cfg_path: str | Path | None,
    now_fn: Callable[[], dt.datetime],
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    mailbox_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    **_extra: Any,
) -> tuple[str, str, bool]:
    from companion.engine.mailbox_loop import run_mailbox_cycle

    eff_mailbox_dir = mailbox_dir
    if eff_mailbox_dir is None and library_dir is not None:
        eff_mailbox_dir = Path(library_dir).parent / "mailbox"
    elif eff_mailbox_dir is None and shelf_dir is not None:
        eff_mailbox_dir = Path(shelf_dir).parent / "mailbox"

    res = run_mailbox_cycle(
        trigger="pulse_spontaneous" if mod_cfg.name == "mailbox_spontaneous" else "pulse",
        chip_override=mod_cfg.chip,
        active_start_hour=mod_cfg.active_start_hour,
        active_end_hour=mod_cfg.active_end_hour,
        show_unopened_count_on_wake=mod_cfg.show_unopened_count_on_wake,
        skip_when_no_unopened=mod_cfg.skip_when_no_unopened,
        skip_when_unopened_present=mod_cfg.skip_when_unopened_present,
        client=client,
        models_cfg=models_cfg,
        turns_db_path=turns_db_path,
        locks_db_path=locks_db_path,
        shelf_dir=shelf_dir,
        library_dir=library_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        diary_dir=diary_dir,
        mailbox_dir=eff_mailbox_dir,
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        switches_dir=switches_dir,
        companion_cfg_path=companion_cfg_path,
        now_fn=now_fn,
    )
    if res.reason == "outside_active_hours":
        return "outside_active_hours", "outside active hours", False
    if res.reason in ("switched_off", "budget_halted"):
        return "skipped_empty", f"{mod_cfg.name} {res.reason}", False
    if res.reason == "busy":
        return "yielded_busy", "mailbox lock busy", False
    if res.reason == "deferred_pending_reply":
        return "skipped_empty", f"{mod_cfg.name}: deferred (unopened letter waiting for reply loop, 0 calls)", False
    if res.reason == "skipped_empty":
        return "skipped_empty", f"{mod_cfg.name}: 0 unopened (0 calls)", False

    acted = 0 if res.actions_taken == ("no_op",) else len(res.actions_taken)
    summary = f"{mod_cfg.name}: {','.join(res.actions_taken)} ({res.llm_calls} call)"
    _record_pulse_outcome_meta(
        turns_db_path,
        mod_cfg.name,
        event_ts=now_fn().timestamp(),
        action_count=acted,
        color=pulse_attention_color(acted),
        summary=summary,
    )
    return "executed", summary, res.llm_calls > 0


register_pulse_module("mailbox", _run_mailbox_pulse_module)
register_pulse_module("mailbox_spontaneous", _run_mailbox_pulse_module)


def run_pulse_tick(
    *,
    force_module: str | None = None,
    pulse_cfg_path: str | Path | None = None,
    reachout_cfg_path: str | Path | None = None,
    client: LLMClient | None = None,
    models_cfg: ModelsConfig | None = None,
    turns_db_path: str | Path | None = None,
    locks_db_path: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    drafts_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    diary_dir: str | Path | None = None,
    objections_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
    idle_seconds_fn: Callable[[], float | None] | None = None,
    rng: random.Random | None = None,
    knocks_path: str | Path | None = None,
) -> list[PulseRunResult]:
    """Evaluate all configured pulse modules once and execute any that are due."""
    cfg = load_pulse_config(pulse_cfg_path)
    clock_fn = now_fn if now_fn is not None else (lambda: dt.datetime.now(dt.timezone.utc))
    now_dt = clock_fn()
    now_epoch = now_dt.timestamp()
    rand = rng if rng is not None else random.Random()

    if not cfg.enabled and force_module is None:
        return [
            PulseRunResult(
                module=name,
                status="disabled",
                detail="pulse.json enabled=false",
                next_run_ts=None,
                llm_called=False,
            )
            for name in cfg.modules
        ]

    base_data_dir = infer_data_dir_from_turns_db(turns_db_path)
    pulse_logs_dir = (
        Path(logs_dir)
        if logs_dir is not None
        else (base_data_dir / "logs" if base_data_dir is not None else None)
    )
    pulse_stats_dir = (
        Path(stats_dir)
        if stats_dir is not None
        else (base_data_dir / "stats" if base_data_dir is not None else None)
    )
    pulse_switches_dir = (
        Path(switches_dir)
        if switches_dir is not None
        else (base_data_dir / "switches" if base_data_dir is not None else None)
    )
    try:
        prune_raw_model_logs(
            logs_dir=pulse_logs_dir,
            retention_days=RAW_MODEL_LOG_RETENTION_DAYS,
            now_utc=now_dt,
        )
    except Exception:
        pass

    target_names = [force_module] if force_module is not None else list(cfg.modules.keys())
    results: list[PulseRunResult] = []

    # Canonical scheduled_knocks.json path matching runtime inventory builder & load_scheduled_knocks.
    effective_knocks_path: Path = resolve_scheduled_knocks_path(
        knocks_path,
        base_data_dir=base_data_dir,
    )

    # Snapshot cumulative denied-tick counters BEFORE this tick (including scheduled reach_out!)
    # so per-loop reconciliation and tick deltas always account for every evaluated loop.
    try:
        _pre_state = load_scheduler_state(pulse_stats_dir)
    except Exception:
        _pre_state = {}
    skips_before: dict[str, int] = {
        str(k): int(v or 0) for k, v in (_pre_state.get("preflight_skips") or {}).items()
    }
    by_loop_before: dict[str, dict[str, int]] = {
        str(lk): {str(rk): int(rv or 0) for rk, rv in (lv or {}).items()}
        for lk, lv in (_pre_state.get("preflight_skips_by_loop") or {}).items()
    }
    existing_due_before: dict[str, dict[str, Any]] = {
        str(lk): dict(lv)
        for lk, lv in (_pre_state.get("due_but_not_fired") or {}).items()
        if isinstance(lv, dict)
    }
    tick_per_loop: dict[str, dict[str, Any]] = {}

    scheduled_reachout_handled = False
    reachout_mod_cfg = cfg.modules.get("reach_out")
    if (
        reachout_mod_cfg is not None
        and (reachout_mod_cfg.enabled or force_module == "reach_out")
        and (force_module is None or force_module == "reach_out")
    ):
        try:
            ro_cfg_tick = load_reachout_config(reachout_cfg_path)
        except Exception:
            ro_cfg_tick = None
        if ro_cfg_tick is not None and ro_cfg_tick.enabled and ro_cfg_tick.scheduled_knocks_enabled:
            expire_overdue_scheduled_knocks(
                knocks_path=effective_knocks_path,
                stats_dir=pulse_stats_dir,
                overdue_grace_seconds=ro_cfg_tick.scheduled_overdue_expiry_seconds,
                now_utc=now_dt,
            )
            due_knock = get_due_scheduled_knock(
                knocks_path=effective_knocks_path,
                overdue_grace_seconds=ro_cfg_tick.scheduled_overdue_expiry_seconds,
                now_utc=now_dt,
            )
            if due_knock is not None:
                scheduled_reachout_handled = True
                knock_due_ts = float(due_knock.get("scheduled_for_ts") or now_epoch)
                knock_due_dt = dt.datetime.fromtimestamp(
                    min(knock_due_ts, now_epoch), tz=dt.timezone.utc
                )
                locks_con = open_locks_db(locks_db_path)
                try:
                    any_busy = any(
                        has_active_lock_prefix(locks_con, pfx, now=now_epoch)
                        for pfx in PULSE_BUSY_LOCK_PREFIXES
                    )
                    active_lease = None
                    if not any_busy:
                        active_lease = get_active_suppression(
                            locks_con, f"provider:{reachout_mod_cfg.chip}", now=now_epoch
                        ) or get_active_suppression(locks_con, "pulse:reach_out", now=now_epoch)
                finally:
                    locks_con.close()

                ro_recheck_eval = _evaluate_pending_recheck_for_loop(
                    "reach_out",
                    prior_due_row=existing_due_before.get("reach_out"),
                    any_busy=any_busy,
                    active_lease=active_lease,
                    pulse_stats_dir=pulse_stats_dir,
                    pulse_switches_dir=pulse_switches_dir,
                    pulse_logs_dir=pulse_logs_dir,
                    now_dt=now_dt,
                )

                if any_busy:
                    try:
                        record_preflight_skip(
                            "reach_out",
                            reason="busy_lock",
                            stats_dir=pulse_stats_dir,
                            logs_dir=pulse_logs_dir,
                            now_utc=now_dt,
                        )
                        record_due_but_not_fired(
                            "reach_out",
                            reason="busy_lock",
                            due_at_utc=knock_due_dt,
                            recheck_condition="locks_clear",
                            stats_dir=pulse_stats_dir,
                            logs_dir=pulse_logs_dir,
                            now_utc=now_dt,
                        )
                    except Exception:
                        pass
                    tick_per_loop["reach_out"] = {
                        "status": "yielded_busy",
                        "due": True,
                        "fired": False,
                        "exit_reason": PulseExitReason.BUSY_LOCK.value,
                        "has_due_row": True,
                        "scheduled_knock_path": True,
                        **({"recheck_evaluation": ro_recheck_eval} if ro_recheck_eval else {}),
                    }
                    results.append(
                        PulseRunResult(
                            module="reach_out",
                            status="yielded_busy",
                            detail=f"scheduled knock {due_knock['knock_id']} yielded to active lock",
                            next_run_ts=now_epoch + PULSE_YIELD_BACKOFF_SECONDS,
                            llm_called=False,
                            exit_reason=PulseExitReason.BUSY_LOCK.value,
                        )
                    )
                elif active_lease is not None:
                    try:
                        record_preflight_skip(
                            "reach_out",
                            reason="cooldown",
                            stats_dir=pulse_stats_dir,
                            logs_dir=pulse_logs_dir,
                            now_utc=now_dt,
                        )
                        record_due_but_not_fired(
                            "reach_out",
                            reason="cooldown",
                            due_at_utc=knock_due_dt,
                            recheck_condition="suppression_lease_expired",
                            stats_dir=pulse_stats_dir,
                            logs_dir=pulse_logs_dir,
                            now_utc=now_dt,
                        )
                    except Exception:
                        pass
                    tick_per_loop["reach_out"] = {
                        "status": "suppressed_backoff",
                        "due": True,
                        "fired": False,
                        "exit_reason": PulseExitReason.COOLDOWN.value,
                        "has_due_row": True,
                        "scheduled_knock_path": True,
                        **({"recheck_evaluation": ro_recheck_eval} if ro_recheck_eval else {}),
                    }
                    results.append(
                        PulseRunResult(
                            module="reach_out",
                            status="suppressed_backoff",
                            detail=(
                                f"scheduled knock {due_knock['knock_id']} suppressed by "
                                f"{active_lease['target_channel']} ({active_lease['reason']})"
                            ),
                            next_run_ts=float(active_lease["expires_at"]),
                            llm_called=False,
                            exit_reason=PulseExitReason.COOLDOWN.value,
                        )
                    )
                else:
                    s_res = run_reachout_knock(
                        trigger="scheduled",
                        chip_override=reachout_mod_cfg.chip,
                        client=client,
                        models_cfg=models_cfg if models_cfg is not None else load_models_config(),
                        reachout_cfg_path=reachout_cfg_path,
                        turns_db_path=turns_db_path,
                        locks_db_path=locks_db_path,
                        shelf_dir=shelf_dir,
                        library_dir=library_dir,
                        archive_dir=archive_dir,
                        backups_dir=backups_dir,
                        changes_dir=changes_dir,
                        diary_dir=diary_dir,
                        stats_dir=pulse_stats_dir,
                        logs_dir=pulse_logs_dir,
                        switches_dir=pulse_switches_dir,
                        companion_cfg_path=companion_cfg_path,
                        now_fn=clock_fn,
                        idle_seconds_fn=idle_seconds_fn,
                        scheduled_knock=due_knock,
                        knocks_path=effective_knocks_path,
                    )
                    if s_res.reason == "deferred_active_conversation":
                        try:
                            record_preflight_skip(
                                "reach_out",
                                reason="cooldown",
                                stats_dir=pulse_stats_dir,
                                logs_dir=pulse_logs_dir,
                                now_utc=now_dt,
                            )
                            record_due_but_not_fired(
                                "reach_out",
                                reason="cooldown",
                                due_at_utc=knock_due_dt,
                                recheck_condition="active_conversation_gap_30m",
                                stats_dir=pulse_stats_dir,
                                logs_dir=pulse_logs_dir,
                                now_utc=now_dt,
                            )
                        except Exception:
                            pass
                        tick_per_loop["reach_out"] = {
                            "status": "deferred_active_conversation",
                            "due": True,
                            "fired": False,
                            "exit_reason": PulseExitReason.COOLDOWN.value,
                            "has_due_row": _CANONICAL_HAS_DUE_ROW[PulseExitReason.COOLDOWN],
                            "scheduled_knock_path": True,
                            **({"recheck_evaluation": ro_recheck_eval} if ro_recheck_eval else {}),
                        }
                        results.append(
                            PulseRunResult(
                                module="reach_out",
                                status="deferred_active_conversation",
                                detail=s_res.skip_reason or "deferred for 30m active chat gap",
                                next_run_ts=None,
                                llm_called=False,
                                exit_reason=PulseExitReason.COOLDOWN.value,
                            )
                        )
                    elif s_res.reason in ("paused_host_idle", "paused_presence_override"):
                        try:
                            record_preflight_skip(
                                "reach_out",
                                reason="deliberate_pause",
                                stats_dir=pulse_stats_dir,
                                logs_dir=pulse_logs_dir,
                                now_utc=now_dt,
                            )
                        except Exception:
                            pass
                        tick_per_loop["reach_out"] = {
                            "status": s_res.reason,
                            "due": True,
                            "fired": False,
                            "exit_reason": PulseExitReason.DELIBERATE_PAUSE.value,
                            "has_due_row": False,
                            "scheduled_knock_path": True,
                            **({"recheck_evaluation": ro_recheck_eval} if ro_recheck_eval else {}),
                        }
                        results.append(
                            PulseRunResult(
                                module="reach_out",
                                status=s_res.reason,
                                detail=s_res.skip_reason,
                                next_run_ts=now_epoch + 900.0,
                                llm_called=False,
                                exit_reason=PulseExitReason.DELIBERATE_PAUSE.value,
                            )
                        )
                    elif s_res.reason in ("switched_off", "budget_exhausted", "disabled"):
                        s_is_dis = s_res.reason == "disabled"
                        s_is_sw = s_res.reason == "switched_off"
                        s_exit_enum = _REACHOUT_REASON_TO_EXIT[s_res.reason]
                        s_exit = s_exit_enum.value
                        s_battr = (
                            _build_workload_budget_attribution(
                                check_workload_budget(
                                    "reach_out",
                                    stats_dir=pulse_stats_dir,
                                    switches_dir=pulse_switches_dir,
                                    now_utc=now_dt,
                                )
                            )
                            if s_res.reason == "budget_exhausted"
                            else None
                        )
                        try:
                            record_preflight_skip(
                                "reach_out",
                                reason=s_exit,
                                budget_attribution=s_battr,
                                stats_dir=pulse_stats_dir,
                                logs_dir=pulse_logs_dir,
                                now_utc=now_dt,
                            )
                            if not s_is_dis:
                                record_due_but_not_fired(
                                    "reach_out",
                                    reason=s_exit,
                                    due_at_utc=knock_due_dt,
                                    recheck_condition=(
                                        "switch_file_removed" if s_is_sw else "budget_window_reset"
                                    ),
                                    budget_attribution=s_battr,
                                    stats_dir=pulse_stats_dir,
                                    logs_dir=pulse_logs_dir,
                                    now_utc=now_dt,
                                )
                        except Exception:
                            pass
                        tick_per_loop["reach_out"] = {
                            "status": s_res.reason,
                            "due": not s_is_dis,
                            "fired": False,
                            "exit_reason": s_exit,
                            "has_due_row": not s_is_dis,
                            "scheduled_knock_path": True,
                            **(
                                {
                                    "budget_source": "workload_token_budget",
                                    "budget_attribution": s_battr,
                                }
                                if s_battr is not None
                                else {}
                            ),
                            **({"recheck_evaluation": ro_recheck_eval} if ro_recheck_eval else {}),
                        }
                        results.append(
                            PulseRunResult(
                                module="reach_out",
                                status=s_res.reason,
                                detail=s_res.skip_reason or f"reach_out {s_res.reason}",
                                next_run_ts=None,
                                llm_called=False,
                                exit_reason=s_exit,
                            )
                        )
                    elif s_res.reason == "busy":
                        try:
                            record_preflight_skip(
                                "reach_out",
                                reason="busy_lock",
                                stats_dir=pulse_stats_dir,
                                logs_dir=pulse_logs_dir,
                                now_utc=now_dt,
                            )
                            record_due_but_not_fired(
                                "reach_out",
                                reason="busy_lock",
                                due_at_utc=knock_due_dt,
                                recheck_condition="locks_clear",
                                stats_dir=pulse_stats_dir,
                                logs_dir=pulse_logs_dir,
                                now_utc=now_dt,
                            )
                        except Exception:
                            pass
                        tick_per_loop["reach_out"] = {
                            "status": "yielded_busy",
                            "due": True,
                            "fired": False,
                            "exit_reason": PulseExitReason.BUSY_LOCK.value,
                            "has_due_row": True,
                            "scheduled_knock_path": True,
                            **({"recheck_evaluation": ro_recheck_eval} if ro_recheck_eval else {}),
                        }
                        results.append(
                            PulseRunResult(
                                module="reach_out",
                                status="yielded_busy",
                                detail=f"scheduled knock {due_knock['knock_id']} yielded to lock",
                                next_run_ts=now_epoch + PULSE_YIELD_BACKOFF_SECONDS,
                                llm_called=False,
                                exit_reason=PulseExitReason.BUSY_LOCK.value,
                            )
                        )
                    else:
                        # Scheduled knock actually ran -> re-roll randomized pulse:reach_out:next_run_ts!
                        tcon = open_turns_db(turns_db_path)
                        try:
                            unanswered = get_unanswered_reachout_count(tcon)
                            new_next_ts, _lbl = roll_next_reachout_ts(
                                now_epoch,
                                cfg=ro_cfg_tick,
                                unanswered_count=unanswered,
                                rng=rand,
                            )
                            set_meta(tcon, _meta_last_key("reach_out"), str(now_epoch))
                            set_meta(tcon, _meta_next_key("reach_out"), str(new_next_ts))
                        finally:
                            tcon.close()
                        acted = 1 if s_res.reason == "reached_out" else 0
                        summary = (
                            f"scheduled knock {due_knock['knock_id']}: reached out ({s_res.grounds_type})"
                            if acted
                            else f"scheduled knock {due_knock['knock_id']}: {s_res.reason}"
                        )
                        _record_pulse_outcome_meta(
                            turns_db_path,
                            "reach_out",
                            event_ts=now_epoch,
                            action_count=acted,
                            color=pulse_attention_color(acted),
                            summary=summary[:120],
                        )
                        s_fired = s_res.llm_calls > 0
                        s_typed = (
                            PulseExitReason.FIRED
                            if s_fired
                            else _REACHOUT_REASON_TO_EXIT.get(
                                str(s_res.reason or ""),
                                PulseExitReason.UNMAPPED_REASON,
                            )
                        )
                        if not s_fired and s_typed == PulseExitReason.UNMAPPED_REASON:
                            try:
                                record_preflight_skip(
                                    "reach_out",
                                    reason=PulseExitReason.UNMAPPED_REASON.value,
                                    stats_dir=pulse_stats_dir,
                                    logs_dir=pulse_logs_dir,
                                    now_utc=now_dt,
                                )
                            except Exception:
                                pass
                        tick_per_loop["reach_out"] = {
                            "status": "executed",
                            "due": True,
                            "fired": s_fired,
                            "exit_reason": s_typed.value,
                            "has_due_row": _CANONICAL_HAS_DUE_ROW[s_typed],
                            "scheduled_knock_path": True,
                            **(
                                {"unmapped_reason": str(s_res.reason or "")}
                                if s_typed == PulseExitReason.UNMAPPED_REASON
                                else {}
                            ),
                            **({"recheck_evaluation": ro_recheck_eval} if ro_recheck_eval else {}),
                        }
                        results.append(
                            PulseRunResult(
                                module="reach_out",
                                status="executed",
                                detail=summary,
                                next_run_ts=new_next_ts,
                                llm_called=s_fired,
                                exit_reason=s_typed.value,
                            )
                        )

    for name in target_names:
        if name == "reach_out" and scheduled_reachout_handled:
            continue
        mod_cfg = cfg.modules.get(name)
        if mod_cfg is None:
            tick_per_loop[name] = {
                "status": "unknown_module",
                "due": False,
                "fired": False,
                "exit_reason": "error",
                "has_due_row": False,
            }
            results.append(
                PulseRunResult(
                    module=name,
                    status="unknown_module",
                    detail=f"module {name!r} not configured in pulse.json",
                    next_run_ts=None,
                )
            )
            continue
        if not mod_cfg.enabled and force_module is None:
            try:
                record_preflight_skip(
                    name,
                    reason="deliberate_pause",
                    stats_dir=pulse_stats_dir,
                    logs_dir=pulse_logs_dir,
                    now_utc=now_dt,
                )
            except Exception:
                pass
            tick_per_loop[name] = {
                "status": "disabled",
                "due": False,
                "fired": False,
                "exit_reason": "deliberate_pause",
                "has_due_row": False,
            }
            results.append(
                PulseRunResult(
                    module=name,
                    status="disabled",
                    detail="module disabled",
                    next_run_ts=None,
                )
            )
            continue

        handler = PULSE_MODULE_REGISTRY.get(name)
        if handler is None:
            tick_per_loop[name] = {
                "status": "unknown_module",
                "due": False,
                "fired": False,
                "exit_reason": "error",
                "has_due_row": False,
            }
            results.append(
                PulseRunResult(
                    module=name,
                    status="unknown_module",
                    detail=f"no handler registered for module {name!r}",
                    next_run_ts=None,
                )
            )
            continue

        turns_con = open_turns_db(turns_db_path)
        try:
            raw_next = get_meta(turns_con, _meta_next_key(name))
            next_ts = float(raw_next) if raw_next is not None else None
            if next_ts is None and force_module is None:
                # First boot: schedule randomly inside [min_interval, max_interval].
                rolled = _roll_next_run_ts(now_epoch, mod_cfg, rand)
                set_meta(turns_con, _meta_next_key(name), str(rolled))
                try:
                    record_preflight_skip(
                        name,
                        reason="not_due",
                        stats_dir=pulse_stats_dir,
                        logs_dir=pulse_logs_dir,
                        now_utc=now_dt,
                    )
                except Exception:
                    pass
                tick_per_loop[name] = {
                    "status": "scheduled",
                    "due": False,
                    "fired": False,
                    "exit_reason": "not_due",
                    "has_due_row": False,
                }
                results.append(
                    PulseRunResult(
                        module=name,
                        status="scheduled",
                        detail=f"initial randomized window [{mod_cfg.min_interval}, {mod_cfg.max_interval}]",
                        next_run_ts=rolled,
                    )
                )
                continue
        finally:
            turns_con.close()

        if force_module is None and next_ts is not None and now_epoch < next_ts:
            try:
                record_preflight_skip(
                    name,
                    reason="not_due",
                    stats_dir=pulse_stats_dir,
                    logs_dir=pulse_logs_dir,
                    now_utc=now_dt,
                )
            except Exception:
                pass
            tick_per_loop[name] = {
                "status": "not_due",
                "due": False,
                "fired": False,
                "exit_reason": "not_due",
                "has_due_row": False,
            }
            results.append(
                PulseRunResult(
                    module=name,
                    status="not_due",
                    detail=f"{int(round(next_ts - now_epoch))}s until next check",
                    next_run_ts=next_ts,
                )
            )
            continue

        due_at_dt = (
            dt.datetime.fromtimestamp(next_ts, tz=dt.timezone.utc)
            if (next_ts is not None and next_ts <= now_epoch)
            else now_dt
        )

        # Pulse is lower priority than active human chat turns or active background/browser locks.
        locks_con = open_locks_db(locks_db_path)
        try:
            any_busy = any(
                has_active_lock_prefix(locks_con, pfx, now=now_epoch)
                for pfx in PULSE_BUSY_LOCK_PREFIXES
            )
            active_lease = None
            if not any_busy and force_module is None:
                active_lease = get_active_suppression(
                    locks_con, f"provider:{mod_cfg.chip}", now=now_epoch
                ) or get_active_suppression(locks_con, f"pulse:{name}", now=now_epoch)
        finally:
            locks_con.close()

        # Explicitly evaluate pending recheck conditions (busy, cooldown, budget, switch)
        # on scheduler tick using live signals so every MACHINE_EVALUABLE condition is truly evaluated.
        recheck_eval_record = _evaluate_pending_recheck_for_loop(
            name,
            prior_due_row=existing_due_before.get(name),
            any_busy=any_busy,
            active_lease=active_lease,
            pulse_stats_dir=pulse_stats_dir,
            pulse_switches_dir=pulse_switches_dir,
            pulse_logs_dir=pulse_logs_dir,
            now_dt=now_dt,
        )

        if any_busy:
            backoff_ts = now_epoch + PULSE_YIELD_BACKOFF_SECONDS
            turns_con = open_turns_db(turns_db_path)
            try:
                set_meta(turns_con, _meta_next_key(name), str(backoff_ts))
            finally:
                turns_con.close()
            try:
                record_preflight_skip(
                    name,
                    reason="busy_lock",
                    stats_dir=pulse_stats_dir,
                    logs_dir=pulse_logs_dir,
                    now_utc=now_dt,
                )
                record_due_but_not_fired(
                    name,
                    reason="busy_lock",
                    due_at_utc=due_at_dt,
                    recheck_condition="locks_clear",
                    stats_dir=pulse_stats_dir,
                    logs_dir=pulse_logs_dir,
                    now_utc=now_dt,
                )
            except Exception:
                pass
            tick_per_loop[name] = {
                "status": "yielded_busy",
                "due": True,
                "fired": False,
                "exit_reason": "busy_lock",
                "has_due_row": True,
                **({"recheck_evaluation": recheck_eval_record} if recheck_eval_record else {}),
            }
            results.append(
                PulseRunResult(
                    module=name,
                    status="yielded_busy",
                    detail="yielded to active chat turn or human-triggered check",
                    next_run_ts=backoff_ts,
                )
            )
            continue

        if active_lease is not None:
            lease_until = float(active_lease["expires_at"])
            turns_con = open_turns_db(turns_db_path)
            try:
                set_meta(turns_con, _meta_next_key(name), str(lease_until))
            finally:
                turns_con.close()
            try:
                record_preflight_skip(
                    name,
                    reason="cooldown",
                    stats_dir=pulse_stats_dir,
                    logs_dir=pulse_logs_dir,
                    now_utc=now_dt,
                )
                record_due_but_not_fired(
                    name,
                    reason="cooldown",
                    due_at_utc=due_at_dt,
                    recheck_condition="suppression_lease_expired",
                    stats_dir=pulse_stats_dir,
                    logs_dir=pulse_logs_dir,
                    now_utc=now_dt,
                )
            except Exception:
                pass
            tick_per_loop[name] = {
                "status": "suppressed_backoff",
                "due": True,
                "fired": False,
                "exit_reason": "cooldown",
                "has_due_row": True,
                **({"recheck_evaluation": recheck_eval_record} if recheck_eval_record else {}),
            }
            results.append(
                PulseRunResult(
                    module=name,
                    status="suppressed_backoff",
                    detail=(
                        f"operational suppression active on {active_lease['target_channel']} "
                        f"({active_lease['reason']}; {int(round(active_lease['remaining_s']))}s remaining)"
                    ),
                    next_run_ts=lease_until,
                    llm_called=False,
                )
            )
            continue

        # Phase 02d/03d: pre-flight WorkloadBudget & .OFF kill-switch gate BEFORE calling module.
        workload_id = _PULSE_MODULE_TO_WORKLOAD.get(name, name)
        if workload_id in WORKLOAD_BUDGETS:
            budget_chk = check_workload_budget(
                workload_id,
                stats_dir=pulse_stats_dir,
                switches_dir=pulse_switches_dir,
                now_utc=now_dt,
            )
            if not budget_chk.allowed:
                skip_r = "switched_off" if budget_chk.switched_off else "budget"
                rc_cond = "switch_file_removed" if budget_chk.switched_off else "budget_window_reset"
                budget_attr = (
                    None
                    if budget_chk.switched_off
                    else _build_workload_budget_attribution(budget_chk)
                )
                try:
                    record_preflight_skip(
                        name,
                        reason=skip_r,
                        budget_attribution=budget_attr,
                        stats_dir=pulse_stats_dir,
                        logs_dir=pulse_logs_dir,
                        now_utc=now_dt,
                    )
                    record_due_but_not_fired(
                        name,
                        reason=skip_r,
                        due_at_utc=due_at_dt,
                        recheck_condition=rc_cond,
                        budget_attribution=budget_attr,
                        stats_dir=pulse_stats_dir,
                        logs_dir=pulse_logs_dir,
                        now_utc=now_dt,
                    )
                except Exception:
                    pass
                tick_per_loop[name] = {
                    "status": "switched_off" if budget_chk.switched_off else "budget_exhausted",
                    "due": True,
                    "fired": False,
                    "exit_reason": skip_r,
                    "has_due_row": True,
                    **(
                        {
                            "budget_source": "workload_token_budget",
                            "budget_attribution": budget_attr,
                        }
                        if budget_attr is not None
                        else {}
                    ),
                    **({"recheck_evaluation": recheck_eval_record} if recheck_eval_record else {}),
                }
                results.append(
                    PulseRunResult(
                        module=name,
                        status="switched_off" if budget_chk.switched_off else "budget_exhausted",
                        detail=budget_chk.reason,
                        next_run_ts=None,
                        llm_called=False,
                    )
                )
                continue

        # Unified handler_kwargs dispatch for ALL pulse modules (including `diary` and plugins).
        handler_outcome_meta: dict[str, Any] = {}
        handler_kwargs: dict[str, Any] = {
            "mod_cfg": mod_cfg,
            "client": client,
            "models_cfg": models_cfg if models_cfg is not None else load_models_config(),
            "turns_db_path": turns_db_path,
            "locks_db_path": locks_db_path,
            "shelf_dir": shelf_dir,
            "library_dir": library_dir,
            "drafts_dir": drafts_dir,
            "archive_dir": archive_dir,
            "backups_dir": backups_dir,
            "changes_dir": changes_dir,
            "diary_dir": diary_dir,
            "objections_dir": objections_dir,
            "suggestions_dir": suggestions_dir,
            "stats_dir": pulse_stats_dir,
            "logs_dir": pulse_logs_dir,
            "switches_dir": pulse_switches_dir,
            "reachout_cfg_path": reachout_cfg_path,
            "knocks_path": effective_knocks_path,
            "idle_seconds_fn": idle_seconds_fn,
            "companion_cfg_path": companion_cfg_path,
            "pulse_cfg_path": pulse_cfg_path,
            "wake_source": "manual_host_trigger" if force_module is not None else "pulse_timer",
            "is_forced": force_module is not None,
            "tick_id": f"pulse_{now_dt.strftime('%Y%m%dT%H%M%SZ')}_{name}",
            "due_at_utc": due_at_dt,
            "outcome_meta": handler_outcome_meta,
            "now_fn": clock_fn,
        }
        caught_exc: BaseException | None = None
        caught_tb: str = ""
        try:
            status, detail, llm_called = handler(**handler_kwargs)
        except Exception as exc:
            caught_exc = exc
            caught_tb = traceback.format_exc()[-2000:]
            status = "error"
            detail = _format_pulse_exception_detail(exc)
            llm_called = True
            if name in ("self_reflection", "tune", "dreamcycle", "idle_thoughts", "reach_out", "dream", "permanence", "mailbox", "mailbox_spontaneous"):
                try:
                    _record_pulse_outcome_meta(
                        turns_db_path,
                        name,
                        event_ts=now_epoch,
                        action_count=0,
                        color="red",
                        summary=detail[:120],
                    )
                except Exception:
                    pass

        # Operational backoff lease on structured LLMError categories / upstream errors (A5/02c).
        backoff_floor_ts: float | None = None
        if status == "error":
            backoff_hit = _classify_pulse_error_backoff(detail, exc=caught_exc)
            if backoff_hit is not None:
                backoff_s, backoff_reason = backoff_hit
                lcon = open_locks_db(locks_db_path)
                try:
                    lease = set_suppression_lease(
                        lcon,
                        f"provider:{mod_cfg.chip}",
                        duration_s=backoff_s,
                        reason=backoff_reason,
                        source_layer="pulse_backoff",
                        mode="backoff",
                        now=now_epoch,
                    )
                    backoff_floor_ts = float(lease["expires_at"])
                finally:
                    lcon.close()

        # Roll next randomized schedule window cleanly (with soft escalation for reach_out!).
        turns_con = open_turns_db(turns_db_path)
        try:
            if name == "reach_out":
                if status in ("paused_host_idle", "paused_presence_override", "deferred_active_conversation"):
                    # Gently re-check in 15m without advancing last_run_ts or burning calls.
                    new_next_ts = now_epoch + 900.0
                    set_meta(turns_con, _meta_next_key(name), str(new_next_ts))
                else:
                    ro_cfg = load_reachout_config(reachout_cfg_path)
                    unanswered = get_unanswered_reachout_count(turns_con)
                    new_next_ts, _window_lbl = roll_next_reachout_ts(
                        now_epoch,
                        cfg=ro_cfg,
                        unanswered_count=unanswered,
                        rng=rand,
                    )
                    if backoff_floor_ts is not None:
                        new_next_ts = max(new_next_ts, backoff_floor_ts)
                    set_meta(turns_con, _meta_last_key(name), str(now_epoch))
                    set_meta(turns_con, _meta_next_key(name), str(new_next_ts))
            elif name == "dream" and status in ("too_soon", "waiting_for_quiet_window"):
                # Gently re-check in 30m without advancing last_run_ts or burning calls.
                new_next_ts = now_epoch + 1800.0
                set_meta(turns_con, _meta_next_key(name), str(new_next_ts))
            elif name in ("permanence", "mailbox", "mailbox_spontaneous") and status == "outside_active_hours":
                new_next_ts = now_epoch + 1800.0
                set_meta(turns_con, _meta_next_key(name), str(new_next_ts))
            else:
                new_next_ts = _roll_next_run_ts(now_epoch, mod_cfg, rand)
                if backoff_floor_ts is not None:
                    new_next_ts = max(new_next_ts, backoff_floor_ts)
                set_meta(turns_con, _meta_last_key(name), str(now_epoch))
                set_meta(turns_con, _meta_next_key(name), str(new_next_ts))
        finally:
            turns_con.close()

        # Record exact typed per-loop reconciliation outcome (ZERO substring matching on prose `detail`!).
        _exit_enum, _has_row, _is_due = _resolve_typed_pulse_exit_reason(
            module_name=name,
            status=status,
            llm_called=llm_called,
            outcome_meta=handler_outcome_meta,
        )
        _exit_reason = _exit_enum.value
        if status == "disabled" or (name == "reach_out" and not llm_called):
            try:
                record_preflight_skip(
                    name,
                    reason=_exit_reason,
                    budget_attribution=handler_outcome_meta.get("budget_attribution"),
                    stats_dir=pulse_stats_dir,
                    logs_dir=pulse_logs_dir,
                    now_utc=now_dt,
                )
            except Exception:
                pass
        results.append(
            PulseRunResult(
                module=name,
                status=status,
                detail=detail,
                next_run_ts=new_next_ts,
                llm_called=llm_called,
                exit_reason=_exit_reason,
            )
        )
        log_detail: dict[str, Any] = {
            "module": name,
            "status": status,
            "exit_reason": _exit_reason,
            "llm_called": llm_called,
        }
        if caught_tb:
            log_detail["traceback"] = caught_tb
        log_companion_event(
            category="pulse",
            level="error" if status == "error" else "info",
            message=f"Pulse module {name!r} -> {status}: {detail}",
            detail=log_detail,
            logs_dir=pulse_logs_dir,
            now_utc=now_dt,
        )
        tick_per_loop[name] = {
            "status": status,
            "due": _is_due,
            "fired": bool(llm_called),
            "exit_reason": _exit_reason,
            "has_due_row": _has_row,
            **(
                {
                    "budget_source": str(
                        handler_outcome_meta["budget_attribution"].get("budget_source") or ""
                    ),
                    "budget_attribution": handler_outcome_meta["budget_attribution"],
                }
                if isinstance(handler_outcome_meta.get("budget_attribution"), dict)
                else {}
            ),
            **(
                {"unmapped_reason": str(handler_outcome_meta["unmapped_reason"])}
                if handler_outcome_meta.get("unmapped_reason")
                else {}
            ),
            **({"recheck_evaluation": recheck_eval_record} if recheck_eval_record else {}),
        }

    # Stage 3 preflight summary log: per-loop split, denied-tick deltas & cumulative counts
    # clearly labelled as `denied_ticks`, budget sources per loop, canonical metadata-only
    # scheduled-knock overdue counts, and exact due reconciliation (zero payloads/secrets/knock prose).
    try:
        wk_snap = list_wake_receipts(stats_dir=pulse_stats_dir, limit=1, now_utc=now_dt)
        knocks_meta = summarize_pending_scheduled_knocks_metadata(
            knocks_path=effective_knocks_path, now_utc=now_dt
        )
        if "reach_out" in tick_per_loop:
            tick_per_loop["reach_out"]["scheduled_knocks_metadata"] = knocks_meta

        due_row_loops = {
            str(r.get("loop_id") or "")
            for r in (wk_snap.get("due_but_not_fired") or [])
            if isinstance(r, dict)
        }
        budget_by_loop = dict(wk_snap.get("last_budget_attribution_by_loop") or {})
        for lname, linfo in tick_per_loop.items():
            if lname in due_row_loops:
                linfo["has_due_row"] = True
            if linfo.get("exit_reason") == "budget" and "budget_attribution" not in linfo:
                b_rec = budget_by_loop.get(lname)
                if isinstance(b_rec, dict):
                    linfo["budget_source"] = str(b_rec.get("budget_source") or "")
                    linfo["budget_attribution"] = b_rec

        due_modules = [
            r.module
            for r in results
            if r.status not in ("disabled", "not_due", "scheduled", "unknown_module")
        ]
        fired_modules = [r.module for r in results if r.llm_called]
        due_blocked_with_row = [
            m
            for m in due_modules
            if m not in fired_modules and bool((tick_per_loop.get(m) or {}).get("has_due_row"))
        ]
        due_non_row_exits_by_loop = {
            m: str(
                (tick_per_loop.get(m) or {}).get("exit_reason")
                or ("no_eligible_knock_material" if m == "reach_out" else "empty")
            )
            for m in due_modules
            if m not in fired_modules and m not in due_blocked_with_row
        }

        skips_after = dict(wk_snap.get("denied_ticks_cumulative") or {})
        skips_delta = {
            k: max(0, int(v or 0) - int(skips_before.get(k, 0)))
            for k, v in skips_after.items()
            if int(v or 0) - int(skips_before.get(k, 0)) > 0
        }
        by_loop_after = dict(wk_snap.get("denied_ticks_by_loop_cumulative") or {})
        by_loop_delta: dict[str, dict[str, int]] = {}
        for lk, lv in by_loop_after.items():
            prev_l = by_loop_before.get(lk, {})
            d_map = {
                rk: max(0, int(rv or 0) - int(prev_l.get(rk, 0)))
                for rk, rv in (lv or {}).items()
                if int(rv or 0) - int(prev_l.get(rk, 0)) > 0
            }
            if d_map:
                by_loop_delta[lk] = d_map

        fired_rate = round(len(fired_modules) / len(due_modules), 4) if due_modules else 0.0
        reconciles = len(due_modules) == (
            len(fired_modules) + len(due_blocked_with_row) + len(due_non_row_exits_by_loop)
        )
        preflight_detail: dict[str, Any] = {
            "counting_unit": "denied_ticks",
            "due_modules": due_modules,
            "fired_modules": fired_modules,
            "fired_rate": fired_rate,
            "due_but_not_fired_count": wk_snap["due_but_not_fired_count"],
            "overdue_count": wk_snap["overdue_count"],
            "pending_wake_count": wk_snap["pending_count"],
            "per_loop": tick_per_loop,
            "reconciliation": {
                "evaluated_count": len(results),
                "due_count": len(due_modules),
                "fired_count": len(fired_modules),
                "due_blocked_with_row_count": len(due_blocked_with_row),
                "due_non_row_exit_count": len(due_non_row_exits_by_loop),
                "due_non_row_exits_by_loop": due_non_row_exits_by_loop,
                "reconciles": reconciles,
            },
            "denied_ticks_delta": skips_delta,
            "denied_ticks_by_loop_delta": by_loop_delta,
            "denied_ticks_cumulative": skips_after,
            "denied_ticks_by_loop_cumulative": by_loop_after,
            "preflight_skips_delta": skips_delta,
            "preflight_skips_by_loop_delta": by_loop_delta,
            "preflight_skips_cumulative": skips_after,
            "preflight_skips_by_loop_cumulative": by_loop_after,
        }
        if "reach_out" in tick_per_loop or knocks_meta["pending_count"] > 0:
            preflight_detail["scheduled_knocks_metadata"] = knocks_meta

        log_companion_event(
            category="pulse_preflight",
            level="info",
            message=(
                f"Pulse preflight (denied_ticks): due={len(due_modules)} fired={len(fired_modules)} "
                f"due_not_fired={wk_snap['due_but_not_fired_count']} "
                f"overdue={wk_snap['overdue_count']} non_row_exits={len(due_non_row_exits_by_loop)}"
            ),
            detail=preflight_detail,
            logs_dir=pulse_logs_dir,
            now_utc=now_dt,
        )
    except Exception:
        pass

    return results


def get_pulse_status(
    *,
    pulse_cfg_path: str | Path | None = None,
    turns_db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return human-readable schedule status for every configured pulse module."""
    cfg = load_pulse_config(pulse_cfg_path)
    turns_con = open_turns_db(turns_db_path)
    try:
        rows: list[dict[str, Any]] = []
        for name, mod in cfg.modules.items():
            raw_last = get_meta(turns_con, _meta_last_key(name))
            raw_next = get_meta(turns_con, _meta_next_key(name))
            raw_ev_ts = get_meta(turns_con, _meta_last_event_ts_key(name))
            raw_act_cnt = get_meta(turns_con, _meta_last_action_count_key(name))
            raw_color = get_meta(turns_con, _meta_last_color_key(name))
            raw_summary = get_meta(turns_con, _meta_last_summary_key(name))
            rows.append(
                {
                    "module": name,
                    "enabled": cfg.enabled and mod.enabled,
                    "min_interval": mod.min_interval,
                    "max_interval": mod.max_interval,
                    "chip": mod.chip,
                    "last_run_ts": float(raw_last) if raw_last else None,
                    "next_run_ts": float(raw_next) if raw_next else None,
                    "last_event_ts": float(raw_ev_ts) if raw_ev_ts else None,
                    "last_action_count": int(raw_act_cnt) if raw_act_cnt is not None else None,
                    "last_color": raw_color or "",
                    "last_summary": raw_summary or "",
                }
            )
        return rows
    finally:
        turns_con.close()


# ---------------------------------------------------------------------------
# In-process background daemon thread for `manage.py runserver`
# ---------------------------------------------------------------------------

_logger = logging.getLogger("companion.pulse")
_PULSE_THREAD_LOCK = threading.Lock()
_PULSE_THREAD: threading.Thread | None = None
_PULSE_THREADS: dict[str, threading.Thread] = {}
_PULSE_STOP_EVENT = threading.Event()


def should_autostart_pulse(
    argv: list[str] | None = None,
    env: dict[str, str] | None = None,
) -> bool:
    """Return True only inside `manage.py runserver`'s actual serving process.

    Prevents running during `pytest`, `migrate`, `check`, `run_pulse`, etc., and
    avoids spawning a duplicate thread in Django's outer autoreloader watcher.
    """
    args = list(sys.argv) if argv is None else list(argv)
    environ = os.environ if env is None else env

    if str(environ.get("COMPANION_DISABLE_PULSE_THREAD", "")).strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return False
    if str(environ.get("COMPANION_AUTOSTART_PULSE", "")).strip().lower() in (
        "1",
        "true",
        "yes",
    ):
        return True
    if "runserver" not in args:
        return False
    if "--noreload" in args:
        return True
    return str(environ.get("RUN_MAIN", "")).strip().lower() == "true"


def _pulse_daemon_loop(
    stop_event: threading.Event,
    entity_ctx: Any | None = None,
) -> None:
    from companion.entities import entity_context

    while not stop_event.is_set():
        poll_s = 60
        try:
            with entity_context(entity_ctx):
                cfg = load_pulse_config()
                poll_s = max(5, int(cfg.poll_interval_seconds))
                if cfg.enabled:
                    run_pulse_tick()
        except Exception:
            label = getattr(entity_ctx, "slug", "default")
            _logger.exception("Pulse tick failed for entity=%s; continuing background loop.", label)
        stop_event.wait(timeout=poll_s)


def start_pulse_background_thread() -> bool:
    """Start background daemon pulse thread(s): one per enabled entity in multi-entity mode,
    or a single legacy `companion-pulse` thread in single-entity mode."""
    global _PULSE_THREAD
    from companion.entities import is_multi_entity_mode, list_entities

    with _PULSE_THREAD_LOCK:
        _PULSE_STOP_EVENT.clear()
        if is_multi_entity_mode():
            started_any = False
            for ent in list_entities(enabled_only=True):
                existing = _PULSE_THREADS.get(ent.entity_id)
                if existing is not None and existing.is_alive():
                    continue
                t = threading.Thread(
                    target=_pulse_daemon_loop,
                    args=(_PULSE_STOP_EVENT, ent),
                    name=f"companion-pulse:{ent.entity_id}",
                    daemon=True,
                )
                t.start()
                _PULSE_THREADS[ent.entity_id] = t
                started_any = True
            return started_any

        if _PULSE_THREAD is not None and _PULSE_THREAD.is_alive():
            return False
        thread = threading.Thread(
            target=_pulse_daemon_loop,
            args=(_PULSE_STOP_EVENT, None),
            name="companion-pulse",
            daemon=True,
        )
        thread.start()
        _PULSE_THREAD = thread
        return True


def stop_pulse_background_threads(timeout: float = 2.0) -> None:
    """Signal all running background pulse threads to stop (primarily for tests & shutdown)."""
    global _PULSE_THREAD
    with _PULSE_THREAD_LOCK:
        _PULSE_STOP_EVENT.set()
        threads = list(_PULSE_THREADS.values())
        if _PULSE_THREAD is not None:
            threads.append(_PULSE_THREAD)
        _PULSE_THREADS.clear()
        _PULSE_THREAD = None
    for t in threads:
        if t.is_alive():
            t.join(timeout=timeout)

