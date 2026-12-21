"""Stage 3 v1 Background-Loop Economy: PulseWakeContract, Wake Receipts, Scheduler Counters & Pause Digest.

Design Invariants (Azoth, Morgana & Sofia Stage 3 v1 Rulings):
- **Explicit allowlist of wake-permitted loops:** Only loops listed in
  `DEFAULT_WAKE_ALLOWED_LOOPS` (or an explicit caller allowlist) may wake a resident.
  Never "everything except ...".
- **Four wake shapes with distinct mechanical stop rules:**
  - `cron`: calendar/schedule due window + concrete preflight work signal.
  - `hook`: event delivery + dedupe key (already-seen dedupe key skips with reason `dedupe`).
  - `task`: subagent/browser/reading terminal state + hard item/step budget + provenance report.
  - `proactive_lookback`: read count cap + **hard refusal** to schedule a wake from inside a wake.
- **Two-phase crash-safe wake receipts (`data/stats/wake_receipts/<wake_id>.json`):**
  1. Scheduler writes & verifies `status="pending"` BEFORE waking the resident (capturing
     `wake_id`, `source`, `reason`, `stop_condition`, `provenance`, `budget`, `expires_at_utc`,
     `measured_clock_utc`).
  2. Woken turn closes & verifies `status="closed"` with typed outcome (`spoke`, `fired`,
     `silent_by_choice`, `deferred_budget`, `deferred_moving_facts`, `deferred_condition`, `error`).
  3. Pending (including crashed/expired) wakes AND `due_but_not_fired` (with `overdue` flag)
     are surfaced in the default `list_wake_receipts()` listing and injected into woken prompt
     context — zero new resident-facing tools required.
- **Scheduler-owned budget/cap counters & rebuild cap = 1:**
  - Per-wake, per-window, and per-loop counters live in `data/stats/wake_scheduler_state.json`.
  - Rebuild cap is `1` per wake; a second moving-facts trigger or failed rebuild produces the
    distinct typed outcome `deferred_moving_facts` (naming `moved_field`, `old_ref`, `new_ref`,
    and `recheck_condition`) — never a retry loop.
  - `silent_by_choice` is a recorded first-class outcome that advances cooldown cleanly.
- **Pause-threshold digest (default OFF):**
  - Counts/bounds only, silent when all counts are zero, threshold is suppression count OR 12h
    (whichever comes first), silenceable itself, writes `emitted=False` with counts when
    threshold is not crossed, and NEVER digests deliberate operator or resident pauses.
- **Metadata-only hygiene:** ZERO payload text, diary prose, letter bodies, or secrets in
  wake receipts, scheduler state, preflight logs, or pause digest telemetry.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import threading
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.guards.write_verifier import (
    _atomic_write_bytes_direct,
    format_verification_failure_message,
    record_typed_write_failure,
    restore_backup_and_verify,
    snapshot_file_sha256_readonly,
    verify_written_file,
)
from companion.logging_store import log_companion_event
from companion.memory.stats import resolve_stats_dir

WAKE_RECEIPT_SCHEMA_VERSION = 1
WAKE_CONTRACT_VERSION = "3.1"

WAKE_RECEIPTS_SUBDIR = "wake_receipts"
WAKE_SCHEDULER_STATE_FILENAME = "wake_scheduler_state.json"
PAUSE_DIGEST_TELEMETRY_FILENAME = "pause_digest_telemetry.jsonl"

VALID_WAKE_SHAPES: frozenset[str] = frozenset(
    {"cron", "hook", "task", "proactive_lookback"}
)

VALID_WAKE_OUTCOMES: frozenset[str] = frozenset(
    {
        "spoke",
        "fired",
        "silent_by_choice",
        "deferred_budget",
        "deferred_moving_facts",
        "deferred_condition",
        "error",
    }
)

VALID_SKIP_REASONS: frozenset[str] = frozenset(
    {
        "not_due",
        "budget",
        "silence_chosen",
        "error",
        "cooldown",
        "deliberate_pause",
        "busy_lock",
        "switched_off",
        "legacy_pre_split_paused",  # compatibility bucket for pre-split historical "paused" counts only
        "dedupe",
        "empty",
        "not_allowed",
        "no_eligible_knock_material",
        "empty_scheduled_queue",
        "contract_denied",
        "unmapped_reason",
    }
)

VALID_BUDGET_SOURCES: frozenset[str] = frozenset(
    {
        "workload_token_budget",
        "scheduler_per_window_wake_cap",
    }
)

# Recheck conditions that the scheduler tick actually evaluates mechanically.
# Any other condition string is labelled `declared_seam_not_evaluated` (never overclaimed).
MACHINE_EVALUABLE_RECHECK_CONDITIONS: frozenset[str] = frozenset(
    {
        "locks_clear",
        "suppression_lease_expired",
        "scheduler_cooldown_expired",
        "budget_window_reset",
        "switch_file_removed",
    }
)

# Explicit allowlist of background loops permitted to wake a resident by default.
# Never "everything except ..."!
DEFAULT_WAKE_ALLOWED_LOOPS: frozenset[str] = frozenset(
    {
        "self_reflection",
        "idle_thoughts",
        "tune",
        "reach_out",
        "dream",
        "permanence",
        "mailbox",
        "mailbox_spontaneous",
        "diary",
    }
)

DEFAULT_PAUSE_DIGEST_THRESHOLD_SECONDS: int = 12 * 3600  # 12h
DEFAULT_PAUSE_DIGEST_SUPPRESSION_COUNT: int = 5
DEFAULT_WAKE_EXPIRY_SECONDS: int = 1800  # 30m
DEFAULT_MAX_REBUILDS_PER_WAKE: int = 1
DEFAULT_MAX_DEFERS_PER_LOOP: int = 6
DEFAULT_OVERDUE_GRACE_SECONDS: int = 300  # 5m past due_at -> overdue=True

_WAKE_ID_RE = re.compile(r"^wk_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{6}$")
_SAFE_TOKEN_RE = re.compile(r"[^a-zA-Z0-9_.:/=+-]+")
_STATE_LOCK = threading.Lock()
_DIGEST_LOCK = threading.Lock()


def _now_dt(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def _iso(ts: dt.datetime) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_token(raw: str, *, max_len: int = 80) -> str:
    return _SAFE_TOKEN_RE.sub("_", str(raw or "").strip()).strip("_")[:max_len]


def _sanitize_meta_map(raw: dict[str, Any] | None) -> dict[str, int | float | bool | str]:
    """Allow ONLY scalar counts, booleans, and short safe tokens/hashes — never prose."""
    if not isinstance(raw, dict):
        return {}
    out: dict[str, int | float | bool | str] = {}
    for k in sorted(raw.keys()):
        ck = _clean_token(str(k), max_len=48)
        if not ck:
            continue
        v = raw[k]
        if isinstance(v, bool):
            out[ck] = v
        elif isinstance(v, (int, float)):
            out[ck] = v
        elif isinstance(v, str):
            out[ck] = _clean_token(v, max_len=64)
    return out


@dataclass(frozen=True)
class PulseWakeContract:
    """Declarative wake contract for one background loop/hook."""

    loop_id: str
    wake_shape: str  # cron | hook | task | proactive_lookback
    cost_class: str  # zero_llm_mechanical | cheap_only | cheap_default_premium_eligible
    requires_resident_judgment: bool
    stop_condition: str
    budget_workload_id: str
    per_wake_llm_cap: int = 8
    per_window_wake_cap: int = 12
    window_seconds: int = 86400
    max_rebuilds_per_wake: int = DEFAULT_MAX_REBUILDS_PER_WAKE
    max_defers: int = DEFAULT_MAX_DEFERS_PER_LOOP
    defer_ttl_seconds: int = 21600  # 6h
    silence_cooldown_seconds: int = 3600  # 1h minimum silence cooldown floor
    silence_valid: bool = True
    max_items_or_reads: int = 20
    forbid_self_wake: bool = False
    contract_version: str = WAKE_CONTRACT_VERSION

    def __post_init__(self) -> None:
        if self.wake_shape not in VALID_WAKE_SHAPES:
            raise ValueError(f"invalid wake_shape {self.wake_shape!r}")
        if self.max_rebuilds_per_wake > 1:
            raise ValueError("max_rebuilds_per_wake cannot exceed 1 per Stage 3 ruling")
        if self.wake_shape == "proactive_lookback" and not self.forbid_self_wake:
            object.__setattr__(self, "forbid_self_wake", True)

    def to_dict(self) -> dict[str, Any]:
        return {
            "loop_id": self.loop_id,
            "wake_shape": self.wake_shape,
            "cost_class": self.cost_class,
            "requires_resident_judgment": bool(self.requires_resident_judgment),
            "stop_condition": self.stop_condition,
            "budget_workload_id": self.budget_workload_id,
            "per_wake_llm_cap": int(self.per_wake_llm_cap),
            "per_window_wake_cap": int(self.per_window_wake_cap),
            "window_seconds": int(self.window_seconds),
            "max_rebuilds_per_wake": int(self.max_rebuilds_per_wake),
            "max_defers": int(self.max_defers),
            "defer_ttl_seconds": int(self.defer_ttl_seconds),
            "silence_cooldown_seconds": int(self.silence_cooldown_seconds),
            "silence_valid": bool(self.silence_valid),
            "max_items_or_reads": int(self.max_items_or_reads),
            "forbid_self_wake": bool(self.forbid_self_wake),
            "contract_version": self.contract_version,
        }


# Declarative contracts for all registered pulse loops.
# Stage 3 v1 wires `self_reflection` (cron) end-to-end through this contract;
# other loops carry declarative contracts ready for subsequent stage wiring.
PULSE_WAKE_CONTRACTS: dict[str, PulseWakeContract] = {
    "self_reflection": PulseWakeContract(
        loop_id="self_reflection",
        wake_shape="cron",
        cost_class="cheap_default_premium_eligible",
        requires_resident_judgment=True,
        stop_condition="preflight_work_gt_0; max_actions=6; or silent_by_choice",
        budget_workload_id="self_reflection",
        per_wake_llm_cap=8,
        per_window_wake_cap=8,
        window_seconds=86400,
        max_rebuilds_per_wake=1,
        silence_cooldown_seconds=3600,
        silence_valid=True,
    ),
    "idle_thoughts": PulseWakeContract(
        loop_id="idle_thoughts",
        wake_shape="cron",
        cost_class="cheap_default_premium_eligible",
        requires_resident_judgment=True,
        stop_condition="carryover_or_threads_non_empty; single_thought_or_silence",
        budget_workload_id="idle_thoughts",
        per_wake_llm_cap=3,
        per_window_wake_cap=8,
        window_seconds=86400,
        max_rebuilds_per_wake=1,
        silence_valid=True,
    ),
    "tune": PulseWakeContract(
        loop_id="tune",
        wake_shape="cron",
        cost_class="cheap_default_premium_eligible",
        requires_resident_judgment=True,
        stop_condition="aged_library_changed_or_due; single_pass_or_silence",
        budget_workload_id="tune",
        per_wake_llm_cap=4,
        per_window_wake_cap=4,
        window_seconds=86400,
        max_rebuilds_per_wake=1,
        silence_valid=True,
    ),
    "reach_out": PulseWakeContract(
        loop_id="reach_out",
        wake_shape="proactive_lookback",
        cost_class="cheap_only",
        requires_resident_judgment=True,
        stop_condition="host_idle_ok_and_read_cap_ok; max_1_knock_or_silence; rebuild_cap=1; no_self_wake",
        budget_workload_id="reach_out",
        per_wake_llm_cap=2,
        per_window_wake_cap=12,
        window_seconds=86400,
        max_rebuilds_per_wake=1,
        max_items_or_reads=10,
        forbid_self_wake=True,
        silence_valid=True,
    ),
    "dream": PulseWakeContract(
        loop_id="dream",
        wake_shape="cron",
        cost_class="cheap_only",
        requires_resident_judgment=False,
        stop_condition="quiet_night_window_and_unconsolidated_stm; max_clusters_per_run",
        budget_workload_id="dream_nrem",
        per_wake_llm_cap=12,
        per_window_wake_cap=2,
        window_seconds=86400,
        max_rebuilds_per_wake=1,
        silence_valid=True,
    ),
    "permanence": PulseWakeContract(
        loop_id="permanence",
        wake_shape="task",
        cost_class="cheap_default_premium_eligible",
        requires_resident_judgment=True,
        stop_condition="terminal_state_reached_or_item_budget_exhausted_with_provenance_report",
        budget_workload_id="permanence",
        per_wake_llm_cap=10,
        per_window_wake_cap=4,
        window_seconds=86400,
        max_rebuilds_per_wake=1,
        max_items_or_reads=6,
        silence_valid=True,
    ),
    "mailbox": PulseWakeContract(
        loop_id="mailbox",
        wake_shape="cron",
        cost_class="cheap_default_premium_eligible",
        requires_resident_judgment=True,
        stop_condition="unopened_letters_gt_0; max_1_open_per_wake_or_silence",
        budget_workload_id="mailbox",
        per_wake_llm_cap=4,
        per_window_wake_cap=8,
        window_seconds=86400,
        max_rebuilds_per_wake=1,
        silence_valid=True,
    ),
    "mailbox_spontaneous": PulseWakeContract(
        loop_id="mailbox_spontaneous",
        wake_shape="proactive_lookback",
        cost_class="cheap_default_premium_eligible",
        requires_resident_judgment=True,
        stop_condition="no_unopened_waiting; single_letter_or_silence; rebuild_cap=1; no_self_wake",
        budget_workload_id="mailbox",
        per_wake_llm_cap=3,
        per_window_wake_cap=2,
        window_seconds=86400,
        max_rebuilds_per_wake=1,
        max_items_or_reads=6,
        forbid_self_wake=True,
        silence_valid=True,
    ),
    "diary": PulseWakeContract(
        loop_id="diary",
        wake_shape="cron",
        cost_class="cheap_default_premium_eligible",
        requires_resident_judgment=True,
        stop_condition="unrecorded_turns_gt_0; single_entry_or_silence",
        budget_workload_id="diary",
        per_wake_llm_cap=3,
        per_window_wake_cap=4,
        window_seconds=86400,
        max_rebuilds_per_wake=1,
        silence_valid=True,
    ),
}


def get_wake_contract(loop_id: str) -> PulseWakeContract | None:
    return PULSE_WAKE_CONTRACTS.get(str(loop_id or "").strip())


def assert_loop_allowed_to_wake(
    loop_id: str,
    *,
    allowed_loops: frozenset[str] | set[str] | Sequence[str] | None = None,
) -> tuple[bool, str]:
    """Enforce explicit allowlist of loops permitted to wake a resident (never 'everything except')."""
    clean_id = str(loop_id or "").strip()
    eff_allow = (
        frozenset(str(x).strip() for x in allowed_loops if str(x).strip())
        if allowed_loops is not None
        else DEFAULT_WAKE_ALLOWED_LOOPS
    )
    if not clean_id or clean_id not in eff_allow:
        return False, "not_in_wake_allowlist"
    return True, "allowed"


def assert_can_schedule_wake_from_inside_wake(
    active_contract: PulseWakeContract | str,
    *,
    target_loop_id: str,
) -> None:
    """Hard refusal: `proactive_lookback` wakes CANNOT schedule any wake from inside a wake."""
    if isinstance(active_contract, str):
        c = get_wake_contract(active_contract)
        shape = c.wake_shape if c is not None else active_contract
        forbid = c.forbid_self_wake if c is not None else (shape == "proactive_lookback")
    else:
        shape = active_contract.wake_shape
        forbid = active_contract.forbid_self_wake or shape == "proactive_lookback"
    if forbid or shape == "proactive_lookback":
        raise PermissionError(
            f"proactive_lookback_cannot_schedule_wake_from_inside_wake: "
            f"active_shape={shape!r} attempted to schedule {target_loop_id!r}"
        )


@dataclass(frozen=True)
class StopConditionEvaluation:
    may_wake: bool
    skip_reason: str  # "" if may_wake else one of VALID_SKIP_REASONS
    detail: str
    machine_evaluated: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "may_wake": bool(self.may_wake),
            "skip_reason": self.skip_reason,
            "detail": self.detail,
            "machine_evaluated": bool(self.machine_evaluated),
        }


def evaluate_wake_stop_condition(
    contract: PulseWakeContract,
    *,
    now_utc: dt.datetime | None = None,
    # Common
    allowed_loops: frozenset[str] | set[str] | Sequence[str] | None = None,
    paused_deliberately: bool = False,
    # Cron
    due: bool = True,
    has_work: bool = True,
    # Hook
    event_delivered: bool = True,
    dedupe_key: str = "",
    seen_dedupe_keys: frozenset[str] | set[str] = frozenset(),
    # Task
    terminal_state_reached: bool = False,
    items_processed: int = 0,
    provenance_report_ready: bool = True,
    # Proactive lookback
    reads_used: int = 0,
    inside_active_wake: bool = False,
) -> StopConditionEvaluation:
    """Shape-specific mechanical stop-condition check run BEFORE waking the resident."""
    ok_allow, allow_reason = assert_loop_allowed_to_wake(
        contract.loop_id, allowed_loops=allowed_loops
    )
    if not ok_allow:
        return StopConditionEvaluation(False, "not_allowed", allow_reason)
    if paused_deliberately:
        return StopConditionEvaluation(False, "deliberate_pause", "deliberate_pause_active")

    if contract.wake_shape == "cron":
        if not due:
            return StopConditionEvaluation(False, "not_due", "cron_window_not_due")
        if not has_work:
            return StopConditionEvaluation(False, "empty", "cron_preflight_zero_work")
        return StopConditionEvaluation(True, "", "cron_due_with_work")

    if contract.wake_shape == "hook":
        if not event_delivered:
            return StopConditionEvaluation(False, "empty", "hook_no_event_delivered")
        dk = str(dedupe_key or "").strip()
        if not dk:
            return StopConditionEvaluation(False, "error", "hook_missing_dedupe_key")
        if dk in seen_dedupe_keys:
            return StopConditionEvaluation(False, "dedupe", f"hook_dedupe_already_processed:{dk[:32]}")
        return StopConditionEvaluation(True, "", "hook_event_ready")

    if contract.wake_shape == "task":
        if terminal_state_reached:
            return StopConditionEvaluation(False, "empty", "task_terminal_state_reached")
        if items_processed >= int(contract.max_items_or_reads):
            return StopConditionEvaluation(False, "budget", "task_item_budget_exhausted")
        if not provenance_report_ready:
            return StopConditionEvaluation(False, "error", "task_missing_provenance_report")
        return StopConditionEvaluation(True, "", "task_budget_and_provenance_ok")

    if contract.wake_shape == "proactive_lookback":
        if inside_active_wake:
            raise PermissionError(
                f"proactive_lookback_cannot_schedule_wake_from_inside_wake: loop={contract.loop_id!r}"
            )
        if reads_used >= int(contract.max_items_or_reads):
            return StopConditionEvaluation(False, "budget", "lookback_read_cap_reached")
        if not due:
            return StopConditionEvaluation(False, "not_due", "lookback_not_due")
        return StopConditionEvaluation(True, "", "proactive_lookback_ready")

    return StopConditionEvaluation(False, "error", f"unsupported_shape:{contract.wake_shape}")


# ---------------------------------------------------------------------------
# Scheduler State & Verified Persistence (Budgets, Skips, Due-But-Not-Fired)
# ---------------------------------------------------------------------------


def _wake_receipts_dir(stats_dir: str | Path | None = None) -> Path:
    return resolve_stats_dir(stats_dir) / WAKE_RECEIPTS_SUBDIR


def _scheduler_state_path(stats_dir: str | Path | None = None) -> Path:
    return resolve_stats_dir(stats_dir) / WAKE_SCHEDULER_STATE_FILENAME


def classify_recheck_condition(recheck_condition: str) -> str:
    """Return 'machine_evaluable' only if scheduler tick actually evaluates this condition,
    else 'declared_seam_not_evaluated'."""
    rc = _clean_token(recheck_condition, max_len=96)
    if rc in MACHINE_EVALUABLE_RECHECK_CONDITIONS:
        return "machine_evaluable"
    return "declared_seam_not_evaluated"


def evaluate_recheck_condition(
    recheck_condition: str,
    *,
    locks_clear: bool | None = None,
    suppression_lease_active: bool | None = None,
    scheduler_cooldown_remaining_s: int | float | None = None,
    budget_allowed: bool | None = None,
    switch_present: bool | None = None,
) -> dict[str, Any]:
    """Evaluate a recheck condition mechanically where supported, or label honestly as
    `declared_seam_not_evaluated`."""
    rc = _clean_token(recheck_condition, max_len=96)
    mode = classify_recheck_condition(rc)
    if mode != "machine_evaluable":
        return {
            "recheck_condition": rc,
            "recheck_evaluation_mode": "declared_seam_not_evaluated",
            "machine_evaluable": False,
            "evaluated": False,
            "satisfied": None,
            "detail": "declared_seam_not_evaluated",
        }

    if rc == "locks_clear" and locks_clear is not None:
        sat = bool(locks_clear)
        return {
            "recheck_condition": rc,
            "recheck_evaluation_mode": "machine_evaluable",
            "machine_evaluable": True,
            "evaluated": True,
            "satisfied": sat,
            "detail": "locks_clear" if sat else "busy_lock_still_active",
        }
    if rc == "suppression_lease_expired" and suppression_lease_active is not None:
        sat = not bool(suppression_lease_active)
        return {
            "recheck_condition": rc,
            "recheck_evaluation_mode": "machine_evaluable",
            "machine_evaluable": True,
            "evaluated": True,
            "satisfied": sat,
            "detail": "suppression_lease_expired" if sat else "suppression_lease_still_active",
        }
    if rc == "scheduler_cooldown_expired" and scheduler_cooldown_remaining_s is not None:
        sat = float(scheduler_cooldown_remaining_s) <= 0.0
        return {
            "recheck_condition": rc,
            "recheck_evaluation_mode": "machine_evaluable",
            "machine_evaluable": True,
            "evaluated": True,
            "satisfied": sat,
            "detail": (
                "scheduler_cooldown_expired"
                if sat
                else f"scheduler_cooldown_remaining_s={int(round(float(scheduler_cooldown_remaining_s)))}"
            ),
        }
    if rc == "budget_window_reset" and budget_allowed is not None:
        sat = bool(budget_allowed)
        return {
            "recheck_condition": rc,
            "recheck_evaluation_mode": "machine_evaluable",
            "machine_evaluable": True,
            "evaluated": True,
            "satisfied": sat,
            "detail": "budget_allowed" if sat else "budget_still_exhausted",
        }
    if rc == "switch_file_removed" and switch_present is not None:
        sat = not bool(switch_present)
        return {
            "recheck_condition": rc,
            "recheck_evaluation_mode": "machine_evaluable",
            "machine_evaluable": True,
            "evaluated": True,
            "satisfied": sat,
            "detail": "switch_file_removed" if sat else "switch_file_still_present",
        }

    return {
        "recheck_condition": rc,
        "recheck_evaluation_mode": "declared_seam_not_evaluated",
        "machine_evaluable": False,
        "evaluated": False,
        "satisfied": None,
        "detail": "missing_live_signal_for_recheck",
    }


def _sanitize_budget_attribution(
    budget_attribution: Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if not isinstance(budget_attribution, Mapping) or not budget_attribution:
        return None
    out: dict[str, Any] = {}
    src = str(budget_attribution.get("budget_source") or "").strip()
    if src in VALID_BUDGET_SOURCES:
        out["budget_source"] = src
    else:
        out["budget_source"] = _clean_token(src, max_len=48) or "unknown"
    for k, v in budget_attribution.items():
        if k == "budget_source":
            continue
        ck = _clean_token(str(k), max_len=48)
        if not ck:
            continue
        if isinstance(v, bool):
            out[ck] = v
        elif isinstance(v, (int, float)):
            out[ck] = v
        elif isinstance(v, str):
            out[ck] = _clean_token(v, max_len=64)
    return out


def _normalize_skip_reason(reason: str) -> str:
    """Normalize skip reason, routing legacy pre-split 'paused' into 'legacy_pre_split_paused'."""
    raw = str(reason or "").strip()
    if raw == "paused":
        return "legacy_pre_split_paused"
    if raw in VALID_SKIP_REASONS:
        return raw
    return "error"


def _default_scheduler_state() -> dict[str, Any]:
    return {
        "schema_version": WAKE_RECEIPT_SCHEMA_VERSION,
        "counting_unit": "denied_ticks",
        "loops": {},
        "due_but_not_fired": {},
        "preflight_skips": {k: 0 for k in sorted(VALID_SKIP_REASONS)},
        "preflight_skips_by_loop": {},
        "last_budget_attribution_by_loop": {},
        "seen_dedupe_keys": [],
        "updated_at_utc": "",
    }


def load_scheduler_state(stats_dir: str | Path | None = None) -> dict[str, Any]:
    path = _scheduler_state_path(stats_dir)
    if not path.is_file():
        return _default_scheduler_state()
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return _default_scheduler_state()
        base = _default_scheduler_state()
        base["loops"] = dict(data.get("loops") or {})
        base["due_but_not_fired"] = dict(data.get("due_but_not_fired") or {})
        skips = dict(base["preflight_skips"])
        for k, v in (data.get("preflight_skips") or {}).items():
            norm_k = "legacy_pre_split_paused" if k == "paused" else k
            if norm_k in VALID_SKIP_REASONS:
                skips[norm_k] = int(skips.get(norm_k, 0)) + int(v or 0)
        base["preflight_skips"] = skips
        raw_by_loop = data.get("preflight_skips_by_loop") or {}
        norm_by_loop: dict[str, dict[str, int]] = {}
        for lk, lv in raw_by_loop.items():
            if not isinstance(lv, dict):
                continue
            loop_map: dict[str, int] = {}
            for rk, rv in lv.items():
                norm_rk = "legacy_pre_split_paused" if rk == "paused" else rk
                if norm_rk in VALID_SKIP_REASONS:
                    loop_map[norm_rk] = int(loop_map.get(norm_rk, 0)) + int(rv or 0)
            norm_by_loop[str(lk)] = loop_map
        base["preflight_skips_by_loop"] = norm_by_loop
        base["last_budget_attribution_by_loop"] = dict(
            data.get("last_budget_attribution_by_loop") or {}
        )
        base["seen_dedupe_keys"] = list(data.get("seen_dedupe_keys") or [])[-500:]
        base["updated_at_utc"] = str(data.get("updated_at_utc") or "")
        return base
    except (OSError, ValueError):
        return _default_scheduler_state()


def _write_verified_json(
    path: Path,
    obj: dict[str, Any],
    *,
    operation: str,
    target_label: str,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    ts_dt = _now_dt(now_utc)
    payload_bytes = (
        json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    before_sha = snapshot_file_sha256_readonly(path)
    before_bytes: bytes | None = None
    if path.is_file():
        try:
            before_bytes = path.read_bytes()
        except OSError:
            before_bytes = None
    _atomic_write_bytes_direct(path, payload_bytes)
    verification = verify_written_file(
        path,
        payload_bytes,
        target_label=target_label,
        before_sha256=before_sha,
        require_valid_json=True,
        now_utc=ts_dt,
    )
    if not verification.verified:
        rb = restore_backup_and_verify(
            target_path=path,
            backup_bytes=before_bytes,
            target_label=target_label,
            require_valid_json=True,
            now_utc=ts_dt,
        )
        record_typed_write_failure(
            engine="wake_contract",
            operation=operation,
            target_label=target_label,
            failure_class=verification.verdict,
            error_code=verification.error_code,
            expected_sha256=verification.expected_sha256,
            observed_sha256=verification.observed_sha256,
            rollback_receipt=rb,
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
        raise RuntimeError(format_verification_failure_message(verification, rb))
    return verification.to_dict()


def _save_scheduler_state(
    state: dict[str, Any],
    *,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> None:
    ts_dt = _now_dt(now_utc)
    state["updated_at_utc"] = _iso(ts_dt)
    path = _scheduler_state_path(stats_dir)
    path.parent.mkdir(parents=True, exist_ok=True)
    _write_verified_json(
        path,
        state,
        operation="save_scheduler_state",
        target_label=f"data/stats/{WAKE_SCHEDULER_STATE_FILENAME}",
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        now_utc=ts_dt,
    )


def record_preflight_skip(
    loop_id: str,
    *,
    reason: str,
    budget_attribution: Mapping[str, Any] | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Increment cumulative denied-tick counters broken down by typed reason & loop."""
    clean_reason = _normalize_skip_reason(reason)
    clean_loop = _clean_token(loop_id, max_len=64) or "unknown"
    clean_budget = _sanitize_budget_attribution(budget_attribution)
    with _STATE_LOCK:
        st = load_scheduler_state(stats_dir)
        st["preflight_skips"][clean_reason] = int(st["preflight_skips"].get(clean_reason, 0)) + 1
        by_loop = st["preflight_skips_by_loop"].setdefault(clean_loop, {})
        by_loop[clean_reason] = int(by_loop.get(clean_reason, 0)) + 1
        if clean_budget is not None:
            st["last_budget_attribution_by_loop"][clean_loop] = clean_budget
        _save_scheduler_state(st, stats_dir=stats_dir, logs_dir=logs_dir, now_utc=now_utc)
        return dict(st["preflight_skips"])


def _recompute_due_row_overdue(
    row: Mapping[str, Any],
    *,
    now_utc: dt.datetime,
) -> dict[str, Any]:
    """Recompute `overdue_seconds` and `overdue` live from immutable `first_due_at_utc`."""
    out = dict(row)
    grace_s = max(0, int(out.get("overdue_grace_seconds", DEFAULT_OVERDUE_GRACE_SECONDS)))
    raw_first = str(out.get("first_due_at_utc") or "")
    first_dt: dt.datetime | None = None
    if raw_first:
        try:
            first_dt = dt.datetime.fromisoformat(raw_first.replace("Z", "+00:00"))
        except ValueError:
            first_dt = None
    if first_dt is not None:
        overdue_s = max(0, int((now_utc - first_dt).total_seconds()))
        out["overdue_seconds"] = overdue_s
        out["overdue"] = bool(overdue_s >= grace_s)
    out["overdue_grace_seconds"] = grace_s
    if "recheck_evaluation_mode" not in out:
        out["recheck_evaluation_mode"] = classify_recheck_condition(
            str(out.get("recheck_condition") or "")
        )
    return out


def record_due_but_not_fired(
    loop_id: str,
    *,
    reason: str,
    due_at_utc: dt.datetime | None = None,
    recheck_condition: str = "",
    overdue_grace_seconds: int = DEFAULT_OVERDUE_GRACE_SECONDS,
    budget_attribution: Mapping[str, Any] | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Record a loop that was due but could not fire, preserving original `first_due_at_utc`
    across repeat misses so overdue is never masked by timestamp refresh."""
    ts_dt = _now_dt(now_utc)
    clean_loop = _clean_token(loop_id, max_len=64) or "unknown"
    clean_reason = reason if reason in VALID_SKIP_REASONS else _clean_token(reason, max_len=48) or "error"
    clean_rc = _clean_token(recheck_condition, max_len=96)
    clean_budget = _sanitize_budget_attribution(budget_attribution)
    grace_s = max(0, int(overdue_grace_seconds))
    with _STATE_LOCK:
        st = load_scheduler_state(stats_dir)
        existing = st["due_but_not_fired"].get(clean_loop)
        existing_first_dt: dt.datetime | None = None
        if isinstance(existing, dict) and existing.get("first_due_at_utc"):
            try:
                raw_iso = str(existing["first_due_at_utc"])
                existing_first_dt = dt.datetime.fromisoformat(raw_iso.replace("Z", "+00:00"))
            except ValueError:
                existing_first_dt = None

        # Never push `first_due_at_utc` forward on repeat misses; always anchor at the earliest due timestamp.
        if existing_first_dt is not None and due_at_utc is not None:
            cand_dt = _now_dt(due_at_utc)
            first_due_dt = min(existing_first_dt, cand_dt)
        elif existing_first_dt is not None:
            first_due_dt = existing_first_dt
        elif due_at_utc is not None:
            first_due_dt = _now_dt(due_at_utc)
        else:
            first_due_dt = ts_dt

        overdue_s = max(0, int((ts_dt - first_due_dt).total_seconds()))
        is_overdue = overdue_s >= grace_s
        eff_budget = clean_budget if clean_budget is not None else (existing or {}).get("budget_attribution")
        entry: dict[str, Any] = {
            "loop_id": clean_loop,
            "first_due_at_utc": _iso(first_due_dt),
            "last_checked_utc": _iso(ts_dt),
            "overdue_grace_seconds": grace_s,
            "overdue_seconds": overdue_s,
            "overdue": bool(is_overdue),
            "reason": clean_reason,
            "recheck_condition": clean_rc,
            "recheck_evaluation_mode": classify_recheck_condition(clean_rc),
            "occurrences": int((existing or {}).get("occurrences", 0)) + 1,
        }
        if eff_budget is not None:
            entry["budget_attribution"] = eff_budget
            st["last_budget_attribution_by_loop"][clean_loop] = eff_budget
        st["due_but_not_fired"][clean_loop] = entry
        _save_scheduler_state(st, stats_dir=stats_dir, logs_dir=logs_dir, now_utc=ts_dt)
        return entry


def clear_due_but_not_fired(
    loop_id: str,
    *,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> None:
    clean_loop = _clean_token(loop_id, max_len=64)
    if not clean_loop:
        return
    with _STATE_LOCK:
        st = load_scheduler_state(stats_dir)
        if clean_loop in st["due_but_not_fired"]:
            st["due_but_not_fired"].pop(clean_loop, None)
            _save_scheduler_state(st, stats_dir=stats_dir, logs_dir=logs_dir, now_utc=now_utc)


def check_scheduler_budget_and_cooldown(
    contract: PulseWakeContract,
    *,
    stats_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Evaluate scheduler-owned per-window & cooldown counters before opening a wake."""
    ts_dt = _now_dt(now_utc)
    now_epoch = ts_dt.timestamp()
    st = load_scheduler_state(stats_dir)
    lrec = dict(st["loops"].get(contract.loop_id) or {})
    cutoff = now_epoch - float(contract.window_seconds)
    recent_ts = [float(x) for x in (lrec.get("window_wake_epochs") or []) if float(x) >= cutoff]
    used = len(recent_ts)
    cap = int(contract.per_window_wake_cap)
    remaining = max(0, cap - used)

    cooldown_until = float(lrec.get("cooldown_until_epoch") or 0.0)
    if cooldown_until > now_epoch:
        return {
            "allowed": False,
            "skip_reason": "cooldown",
            "cooldown_remaining_s": int(round(cooldown_until - now_epoch)),
            "window_used": used,
            "window_cap": cap,
            "window_remaining": remaining,
        }
    if used >= cap:
        return {
            "allowed": False,
            "skip_reason": "budget",
            "cooldown_remaining_s": 0,
            "window_used": used,
            "window_cap": cap,
            "window_remaining": 0,
        }
    return {
        "allowed": True,
        "skip_reason": "",
        "cooldown_remaining_s": 0,
        "window_used": used,
        "window_cap": cap,
        "window_remaining": remaining,
    }


# ---------------------------------------------------------------------------
# Two-Phase Wake Receipts (Pending Before Wake -> Closed By Woken Turn)
# ---------------------------------------------------------------------------


def _wake_receipt_path(wake_id: str, stats_dir: str | Path | None = None) -> Path:
    wid = str(wake_id or "").strip()
    if not _WAKE_ID_RE.fullmatch(wid):
        raise ValueError(f"invalid wake_id: {wid!r}")
    base = _wake_receipts_dir(stats_dir).resolve()
    target = (base / f"{wid}.json").resolve()
    if target.parent != base:
        raise PermissionError(f"path traversal refused: {wid!r}")
    return target


def open_pending_wake_receipt(
    contract: PulseWakeContract,
    *,
    source: str,
    reason: str,
    tick_id: str,
    what_changed_or_due: dict[str, Any],
    source_file_path: str | Path | None = None,
    allowed_loops: frozenset[str] | set[str] | Sequence[str] | None = None,
    dedupe_key: str = "",
    expiry_seconds: int = DEFAULT_WAKE_EXPIRY_SECONDS,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Phase 1 (BEFORE waking resident): write & independently verify a `pending` wake receipt."""
    ok_allow, allow_reason = assert_loop_allowed_to_wake(
        contract.loop_id, allowed_loops=allowed_loops
    )
    if not ok_allow:
        raise PermissionError(f"loop_not_in_wake_allowlist: {contract.loop_id!r} ({allow_reason})")

    ts_dt = _now_dt(now_utc)
    ts_iso = _iso(ts_dt)
    exp_dt = ts_dt + dt.timedelta(seconds=max(60, int(expiry_seconds)))
    wid = f"wk_{ts_dt.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"

    src_hash = (
        snapshot_file_sha256_readonly(source_file_path) or ""
        if source_file_path is not None
        else hashlib.sha256(
            json.dumps(contract.to_dict(), sort_keys=True).encode("utf-8")
        ).hexdigest()
    )

    budget_snap = check_scheduler_budget_and_cooldown(contract, stats_dir=stats_dir, now_utc=ts_dt)

    receipt: dict[str, Any] = {
        "schema_version": WAKE_RECEIPT_SCHEMA_VERSION,
        "wake_id": wid,
        "status": "pending",
        "loop_id": contract.loop_id,
        "wake_shape": contract.wake_shape,
        "source": _clean_token(source, max_len=64) or "pulse_timer",
        "reason": _clean_token(reason, max_len=96) or "due",
        "stop_condition": contract.stop_condition,
        "provenance": {
            "loop_id": contract.loop_id,
            "tick_id": _clean_token(tick_id, max_len=80),
            "contract_version": contract.contract_version,
            "source_file_sha256": src_hash,
            "what_changed_or_due": _sanitize_meta_map(what_changed_or_due),
            **({"dedupe_key": _clean_token(dedupe_key, max_len=64)} if dedupe_key else {}),
        },
        "budget": {
            "workload_id": contract.budget_workload_id,
            "per_wake_llm_cap": int(contract.per_wake_llm_cap),
            "per_window_wake_cap": int(contract.per_window_wake_cap),
            "window_seconds": int(contract.window_seconds),
            "window_used_before": int(budget_snap["window_used"]),
            "window_remaining_before": int(budget_snap["window_remaining"]),
            "max_rebuilds_per_wake": int(contract.max_rebuilds_per_wake),
        },
        "silence_valid": bool(contract.silence_valid),
        "rebuild_count": 0,
        "outcome": "",
        "defer": None,
        "moving_facts": None,
        "llm_calls": 0,
        "error_code": "",
        "measured_clock_utc": ts_iso,
        "expires_at_utc": _iso(exp_dt),
        "closed_at_utc": "",
    }

    rdir = _wake_receipts_dir(stats_dir)
    rdir.mkdir(parents=True, exist_ok=True)
    rpath = _wake_receipt_path(wid, stats_dir)
    _write_verified_json(
        rpath,
        receipt,
        operation="open_pending_wake_receipt",
        target_label=f"data/stats/{WAKE_RECEIPTS_SUBDIR}/{wid}.json",
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        now_utc=ts_dt,
    )

    # Record window usage & optional hook dedupe key in scheduler state.
    with _STATE_LOCK:
        st = load_scheduler_state(stats_dir)
        lrec = st["loops"].setdefault(contract.loop_id, {})
        cutoff = ts_dt.timestamp() - float(contract.window_seconds)
        epochs = [float(x) for x in (lrec.get("window_wake_epochs") or []) if float(x) >= cutoff]
        epochs.append(ts_dt.timestamp())
        lrec["window_wake_epochs"] = epochs
        lrec["total_wakes"] = int(lrec.get("total_wakes", 0)) + 1
        lrec["last_wake_id"] = wid
        if dedupe_key:
            dk = _clean_token(dedupe_key, max_len=64)
            if dk and dk not in st["seen_dedupe_keys"]:
                st["seen_dedupe_keys"].append(dk)
                st["seen_dedupe_keys"] = st["seen_dedupe_keys"][-500:]
        st["due_but_not_fired"].pop(contract.loop_id, None)
        _save_scheduler_state(st, stats_dir=stats_dir, logs_dir=logs_dir, now_utc=ts_dt)

    return receipt


def attempt_wake_rebuild(
    wake_id: str,
    *,
    moved_field: str,
    old_ref: str,
    new_ref: str,
    recheck_condition: str,
    rebuild_failed: bool = False,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Enforce hard rebuild cap = 1 per wake; cap exhaustion or failed rebuild -> `deferred_moving_facts`."""
    ts_dt = _now_dt(now_utc)
    rpath = _wake_receipt_path(wake_id, stats_dir)
    if not rpath.is_file():
        raise FileNotFoundError(f"wake receipt {wake_id!r} not found")
    rec = json.loads(rpath.read_text(encoding="utf-8"))
    if rec.get("status") != "pending":
        raise ValueError(f"cannot rebuild closed wake {wake_id!r}")

    cur_rebuilds = int(rec.get("rebuild_count") or 0)
    max_rebuilds = min(1, int((rec.get("budget") or {}).get("max_rebuilds_per_wake", 1)))
    clean_field = _clean_token(moved_field, max_len=64) or "unknown_field"
    clean_old = _clean_token(old_ref, max_len=64)
    clean_new = _clean_token(new_ref, max_len=64)
    clean_recheck = _clean_token(recheck_condition, max_len=96) or "recheck_next_window"

    if rebuild_failed or cur_rebuilds >= max_rebuilds:
        closed = close_wake_receipt(
            wake_id,
            outcome="deferred_moving_facts",
            moved_field=clean_field,
            old_ref=clean_old,
            new_ref=clean_new,
            recheck_condition=clean_recheck,
            error_code="rebuild_failed" if rebuild_failed else "rebuild_cap_1_exhausted",
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
        return {
            "allowed": False,
            "outcome": "deferred_moving_facts",
            "rebuild_count": int(closed["rebuild_count"]),
            "max_rebuilds_per_wake": max_rebuilds,
            "receipt": closed,
        }

    rec["rebuild_count"] = cur_rebuilds + 1
    rec["moving_facts"] = {
        "moved_field": clean_field,
        "old_ref": clean_old,
        "new_ref": clean_new,
        "recheck_condition": clean_recheck,
    }
    _write_verified_json(
        rpath,
        rec,
        operation="attempt_wake_rebuild",
        target_label=f"data/stats/{WAKE_RECEIPTS_SUBDIR}/{wake_id}.json",
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        now_utc=ts_dt,
    )
    return {
        "allowed": True,
        "outcome": "rebuild_permitted_once",
        "rebuild_count": rec["rebuild_count"],
        "max_rebuilds_per_wake": max_rebuilds,
        "receipt": rec,
    }


def close_wake_receipt(
    wake_id: str,
    *,
    outcome: str,
    llm_calls: int = 0,
    error_code: str = "",
    recheck_condition: str = "",
    moved_field: str = "",
    old_ref: str = "",
    new_ref: str = "",
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Phase 2 (when woken turn finishes): close & verify receipt and update scheduler cooldown/defer."""
    clean_outcome = str(outcome or "").strip()
    if clean_outcome not in VALID_WAKE_OUTCOMES:
        raise ValueError(
            f"invalid wake outcome {clean_outcome!r}; expected one of {sorted(VALID_WAKE_OUTCOMES)}"
        )

    ts_dt = _now_dt(now_utc)
    ts_iso = _iso(ts_dt)
    rpath = _wake_receipt_path(wake_id, stats_dir)
    if not rpath.is_file():
        raise FileNotFoundError(f"wake receipt {wake_id!r} not found")
    rec = json.loads(rpath.read_text(encoding="utf-8"))
    if rec.get("status") != "pending":
        raise ValueError(f"wake receipt {wake_id!r} is already {rec.get('status')!r}")

    loop_id = str(rec.get("loop_id") or "")
    contract = get_wake_contract(loop_id)

    if clean_outcome == "deferred_moving_facts":
        mf = _clean_token(moved_field, max_len=64)
        rc = _clean_token(recheck_condition, max_len=96)
        if not mf or not rc:
            raise ValueError(
                "deferred_moving_facts requires non-empty moved_field and recheck_condition"
            )
        rec["moving_facts"] = {
            "moved_field": mf,
            "old_ref": _clean_token(old_ref, max_len=64),
            "new_ref": _clean_token(new_ref, max_len=64),
            "recheck_condition": rc,
        }

    is_defer = clean_outcome in ("deferred_budget", "deferred_moving_facts", "deferred_condition")
    defer_obj: dict[str, Any] | None = None
    with _STATE_LOCK:
        st = load_scheduler_state(stats_dir)
        lrec = st["loops"].setdefault(loop_id, {})
        if clean_outcome == "silent_by_choice":
            # Silence is a recorded complete outcome and advances cooldown!
            cd_s = int(contract.silence_cooldown_seconds) if contract is not None else 3600
            lrec["cooldown_until_epoch"] = ts_dt.timestamp() + float(cd_s)
            lrec["consecutive_defers"] = 0
            st["preflight_skips"]["silence_chosen"] = (
                int(st["preflight_skips"].get("silence_chosen", 0)) + 1
            )
        elif is_defer:
            max_defers = int(contract.max_defers) if contract is not None else DEFAULT_MAX_DEFERS_PER_LOOP
            ttl_s = int(contract.defer_ttl_seconds) if contract is not None else 21600
            cur_defers = int(lrec.get("consecutive_defers", 0)) + 1
            lrec["consecutive_defers"] = cur_defers
            defer_exp = ts_dt + dt.timedelta(seconds=ttl_s)
            clean_rc = _clean_token(recheck_condition, max_len=96) or f"recheck_after:{clean_outcome}"
            defer_obj = {
                "recheck_condition": clean_rc,
                "recheck_evaluation_mode": classify_recheck_condition(clean_rc),
                "defer_count": cur_defers,
                "max_defers": max_defers,
                "defer_cap_reached": cur_defers >= max_defers,
                "expires_at_utc": _iso(defer_exp),
            }
            lrec["active_defer"] = defer_obj
        else:
            lrec["consecutive_defers"] = 0
            lrec.pop("active_defer", None)
        lrec["last_outcome"] = clean_outcome
        lrec["last_closed_utc"] = ts_iso
        _save_scheduler_state(st, stats_dir=stats_dir, logs_dir=logs_dir, now_utc=ts_dt)

    rec["status"] = "closed"
    rec["outcome"] = clean_outcome
    rec["llm_calls"] = max(0, int(llm_calls))
    rec["error_code"] = _clean_token(error_code, max_len=96)
    rec["defer"] = defer_obj
    rec["closed_at_utc"] = ts_iso

    _write_verified_json(
        rpath,
        rec,
        operation="close_wake_receipt",
        target_label=f"data/stats/{WAKE_RECEIPTS_SUBDIR}/{wake_id}.json",
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        now_utc=ts_dt,
    )
    try:
        log_companion_event(
            category="wake_contract",
            level="error" if clean_outcome == "error" else "info",
            message=f"Wake {wake_id} ({loop_id}/{rec.get('wake_shape')}) -> {clean_outcome}",
            detail={
                "wake_id": wake_id,
                "loop_id": loop_id,
                "wake_shape": rec.get("wake_shape"),
                "outcome": clean_outcome,
                "llm_calls": rec["llm_calls"],
                "rebuild_count": rec["rebuild_count"],
                "error_code": rec["error_code"],
            },
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
    except Exception:
        pass
    return rec


def list_wake_receipts(
    *,
    stats_dir: str | Path | None = None,
    include_pending: bool = True,
    limit: int = 50,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Unified read-only listing of wake receipts, pending/expired wakes, due_but_not_fired, and skips.

    Metadata only: zero payload text, zero diary/letter prose, zero secrets.
    """
    ts_dt = _now_dt(now_utc)
    rdir = _wake_receipts_dir(stats_dir)
    st = load_scheduler_state(stats_dir)

    closed_items: list[dict[str, Any]] = []
    pending_items: list[dict[str, Any]] = []
    pending_ids: list[str] = []
    expired_pending_ids: list[str] = []

    if rdir.is_dir():
        for path in sorted(rdir.glob("wk_*.json")):
            try:
                rec = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(rec, dict):
                continue
            wid = str(rec.get("wake_id") or path.stem)
            if rec.get("status") == "pending":
                pending_ids.append(wid)
                exp_raw = str(rec.get("expires_at_utc") or "")
                is_exp = False
                if exp_raw:
                    try:
                        exp_dt = dt.datetime.fromisoformat(exp_raw.replace("Z", "+00:00"))
                        is_exp = ts_dt > exp_dt
                    except ValueError:
                        is_exp = False
                if is_exp:
                    expired_pending_ids.append(wid)
                pending_items.append({**rec, "expired": is_exp})
            else:
                closed_items.append(rec)

    closed_items.sort(key=lambda r: (str(r.get("measured_clock_utc") or ""), str(r.get("wake_id") or "")), reverse=True)
    pending_items.sort(key=lambda r: (str(r.get("measured_clock_utc") or ""), str(r.get("wake_id") or "")), reverse=True)

    due_rows = sorted(
        (_recompute_due_row_overdue(r, now_utc=ts_dt) for r in st["due_but_not_fired"].values()),
        key=lambda x: str(x.get("loop_id") or ""),
    )
    overdue_count = sum(1 for r in due_rows if bool(r.get("overdue")))

    visible_receipts = (pending_items + closed_items) if include_pending else closed_items
    return {
        "schema_version": WAKE_RECEIPT_SCHEMA_VERSION,
        "counting_unit": "denied_ticks",
        "receipts": visible_receipts[: max(1, int(limit))],
        "pending_count": len(pending_ids),
        "pending_wake_ids": sorted(pending_ids),
        "expired_pending_ids": sorted(expired_pending_ids),
        "due_but_not_fired": due_rows,
        "due_but_not_fired_count": len(due_rows),
        "overdue_count": overdue_count,
        "denied_ticks_cumulative": dict(st["preflight_skips"]),
        "denied_ticks_by_loop_cumulative": dict(st["preflight_skips_by_loop"]),
        "preflight_skips": dict(st["preflight_skips"]),
        "preflight_skips_cumulative": dict(st["preflight_skips"]),
        "preflight_skips_by_loop": dict(st["preflight_skips_by_loop"]),
        "preflight_skips_by_loop_cumulative": dict(st["preflight_skips_by_loop"]),
        "last_budget_attribution_by_loop": dict(st.get("last_budget_attribution_by_loop") or {}),
        "read_only": True,
    }


def render_wake_provenance_context(
    receipt: dict[str, Any],
    *,
    due_but_not_fired: Sequence[dict[str, Any]] | None = None,
) -> str:
    """Render compact metadata-only wake provenance block for injection into woken turn context.

    Zero new resident-facing tools required; carries reason, source, stop condition,
    budget remaining, silence validity, and due-but-not-fired / overdue figures when relevant.
    """
    b = dict(receipt.get("budget") or {})
    prov = dict(receipt.get("provenance") or {})
    what = prov.get("what_changed_or_due") or {}
    what_str = ",".join(f"{k}={what[k]}" for k in sorted(what.keys())) if isinstance(what, dict) and what else "none"
    due_list = list(due_but_not_fired or ())
    overdue_n = sum(1 for d in due_list if bool(d.get("overdue")))
    due_part = (
        f' due_but_not_fired="{len(due_list)}" overdue="{overdue_n}"'
        if due_list
        else ""
    )
    return (
        f'<wake_provenance wake_id="{receipt.get("wake_id", "")}" '
        f'loop="{receipt.get("loop_id", "")}" '
        f'shape="{receipt.get("wake_shape", "")}" '
        f'source="{receipt.get("source", "")}" '
        f'reason="{receipt.get("reason", "")}" '
        f'stop_condition="{receipt.get("stop_condition", "")}" '
        f'budget_remaining="{b.get("window_remaining_before", 0)}/{b.get("per_window_wake_cap", 0)}" '
        f'per_wake_llm_cap="{b.get("per_wake_llm_cap", 0)}" '
        f'rebuild_cap="{b.get("max_rebuilds_per_wake", 1)}" '
        f'silence_valid="{"true" if receipt.get("silence_valid", True) else "false"}" '
        f'measured_clock_utc="{receipt.get("measured_clock_utc", "")}" '
        f'what_due="{what_str}"{due_part} />'
    )


def render_due_but_not_fired_home_line(
    *,
    stats_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> str:
    """Render 1 metadata-only line for home turn context ONLY when due-but-not-fired/overdue exists."""
    ts_dt = _now_dt(now_utc)
    st = load_scheduler_state(stats_dir)
    due_rows = sorted(
        (_recompute_due_row_overdue(r, now_utc=ts_dt) for r in st["due_but_not_fired"].values()),
        key=lambda x: str(x.get("loop_id") or ""),
    )
    if not due_rows:
        return ""
    overdue_rows = [r for r in due_rows if bool(r.get("overdue"))]
    summary = ",".join(
        f"{r.get('loop_id')}:{r.get('reason')}{'(overdue)' if r.get('overdue') else ''}"
        for r in due_rows[:8]
    )
    return (
        f'<background_due_not_fired count="{len(due_rows)}" '
        f'overdue="{len(overdue_rows)}" loops="{summary}" />'
    )


# ---------------------------------------------------------------------------
# Pause-Threshold Digest (Default OFF, Counts/Bounds Only, Never Deliberate Pause)
# ---------------------------------------------------------------------------


def evaluate_pause_digest(
    *,
    enabled: bool = False,
    deliberate_pause: bool = False,
    pause_kind: str = "",
    silenced_by_choice: bool = False,
    elapsed_pause_seconds: float = 0.0,
    suppressed_count: int = 0,
    counts: dict[str, int] | None = None,
    pause_threshold_seconds: int = DEFAULT_PAUSE_DIGEST_THRESHOLD_SECONDS,
    suppression_threshold: int = DEFAULT_PAUSE_DIGEST_SUPPRESSION_COUNT,
    stats_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Evaluate the deterministic pause-threshold digest (strictly default OFF, counts/bounds only).

    Rules:
    - Disabled (`enabled=False`) -> `emitted=False`, `reason="disabled"`.
    - Deliberate operator or resident pause (`deliberate_pause=True` or
      `pause_kind in ("deliberate_pause", "switched_off")`) -> NEVER digested
      (`emitted=False`, `reason="deliberate_pause_not_digested"`).
      Transient `busy_lock` / operational suppression is distinct and eligible when enabled.
    - Digest itself is silenceable (`silenced_by_choice=True` -> `emitted=False`, `reason="silenced_by_choice"`).
    - All counts == 0 -> silent (`emitted=False`, `reason="all_counts_zero"`, `rendered=""`).
    - Threshold: `suppressed_count >= suppression_threshold` OR `elapsed_pause_seconds >= pause_threshold_seconds`
      (whichever comes first, default 5 suppressions or 12h).
    - Threshold NOT crossed -> writes telemetry record with `emitted=False` and exact counts.
    """
    ts_dt = _now_dt(now_utc)
    clean_pause_kind = _clean_token(pause_kind, max_len=32)
    is_deliberate = bool(deliberate_pause) or clean_pause_kind in (
        "deliberate_pause",
        "switched_off",
    )
    clean_counts: dict[str, int] = {}
    for k, v in (counts or {}).items():
        ck = _clean_token(str(k), max_len=48)
        if ck:
            clean_counts[ck] = max(0, int(v or 0))
    total_counts = sum(clean_counts.values())
    elapsed_s = max(0, int(round(float(elapsed_pause_seconds or 0.0))))
    sup_n = max(0, int(suppressed_count or 0))
    t_sec = max(60, int(pause_threshold_seconds))
    t_sup = max(1, int(suppression_threshold))

    emitted = False
    rendered = ""
    reason = ""
    trigger_met_by = ""

    if not enabled:
        reason = "disabled"
    elif is_deliberate:
        reason = "deliberate_pause_not_digested"
    elif silenced_by_choice:
        reason = "silenced_by_choice"
    elif total_counts == 0:
        reason = "all_counts_zero"
    else:
        hit_sup = sup_n >= t_sup
        hit_time = elapsed_s >= t_sec
        if not (hit_sup or hit_time):
            reason = "threshold_not_crossed"
        else:
            emitted = True
            trigger_met_by = (
                "both"
                if (hit_sup and hit_time)
                else ("suppression_count" if hit_sup else "pause_duration")
            )
            reason = f"threshold_crossed:{trigger_met_by}"
            attrs = [
                f'elapsed_s="{elapsed_s}"',
                f'suppressed="{sup_n}"',
                f'trigger="{trigger_met_by}"',
                *([f'pause_kind="{clean_pause_kind}"'] if clean_pause_kind else []),
                *[f'{k}="{clean_counts[k]}"' for k in sorted(clean_counts.keys()) if clean_counts[k] > 0],
            ]
            rendered = f"<pause_digest {' '.join(attrs)} />"

    telemetry_rec: dict[str, Any] = {
        "timestamp_utc": _iso(ts_dt),
        "enabled": bool(enabled),
        "deliberate_pause": bool(is_deliberate),
        "pause_kind": clean_pause_kind or ("deliberate_pause" if is_deliberate else ""),
        "silenced_by_choice": bool(silenced_by_choice),
        "emitted": bool(emitted),
        "reason": reason,
        "trigger_met_by": trigger_met_by,
        "elapsed_pause_seconds": elapsed_s,
        "pause_threshold_seconds": t_sec,
        "suppressed_count": sup_n,
        "suppression_threshold": t_sup,
        "counts": clean_counts,
        "total_counts": total_counts,
    }
    if enabled:
        try:
            sdir = resolve_stats_dir(stats_dir)
            sdir.mkdir(parents=True, exist_ok=True)
            tpath = sdir / PAUSE_DIGEST_TELEMETRY_FILENAME
            line = json.dumps(telemetry_rec, sort_keys=True, ensure_ascii=False) + "\n"
            with _DIGEST_LOCK:
                with tpath.open("a", encoding="utf-8") as fh:
                    fh.write(line)
        except OSError:
            pass

    return {**telemetry_rec, "rendered": rendered}
