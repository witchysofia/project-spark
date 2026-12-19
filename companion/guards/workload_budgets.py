"""Hard per-workload token ceilings & independent `.OFF` kill switches (`A0-4` / `sug_71be87d72114`).

Invariants:
- Caps are immutable (`WorkloadBudget` frozen dataclass inside `MappingProxyType`) and
  anchored conservatively to the measured `19.2%` long-session cache-hit tail.
- Every workload has an independent filesystem kill switch at
  `data/switches/<workload_id>.OFF` checked BEFORE any LLM call (`0` tokens burned).
- Retries (`is_retry=True`) ALWAYS debit full input/output tokens against both daily
  and monthly ceilings so retry storms can never bypass budget caps.
- Soft-halt semantics: hitting a cap returns `BudgetCheckResult(allowed=False, ...)` so
  engines exit cleanly without crashing or corrupting state.
- Emits a daily diagnostic cost & utilization summary to `data/logs/companion.jsonl`
  (once per UTC day per workload, plus on `>= 80%` warning and `100%` soft-halt).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from companion.config import get_data_dir
from companion.logging_store import log_companion_event
from companion.memory.stats import resolve_stats_dir

WORKLOAD_LEDGER_FILENAME = "workload_budgets.json"
WORKLOAD_OVERRIDES_FILENAME = "workload_budget_overrides.json"
MAX_WORKLOAD_TOKEN_CAP = 1_000_000_000
VALID_WORKLOAD_MODES: frozenset[str] = frozenset({"enforce", "observe"})
_WORKLOAD_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_]{0,47}$")
_LEDGER_LOCK = threading.Lock()

# Conservative 19.2%-tail worst-case DeepSeek cheap-tier reference rates (USD / 1M tokens)
# for daily diagnostic cost estimation (`00_MASTER_INDEX.md` §8.2).
_TAIL_HIT_RATE_USD_PER_M = 0.0036
_TAIL_MISS_RATE_USD_PER_M = 0.180
_TAIL_OUT_RATE_USD_PER_M = 0.720
_TAIL_ASSUMED_HIT_RATIO = 0.192


@dataclass(frozen=True)
class WorkloadBudget:
    workload_id: str
    daily_input_cap: int
    daily_output_cap: int
    monthly_input_cap: int
    monthly_output_cap: int
    mode: str = "enforce"  # "enforce" | "observe"


@dataclass(frozen=True)
class BudgetCheckResult:
    allowed: bool
    workload_id: str
    reason: str
    switched_off: bool
    mode: str
    day_utc: str
    month_utc: str
    daily_input_used: int
    daily_output_used: int
    monthly_input_used: int
    monthly_output_used: int
    daily_input_cap: int
    daily_output_cap: int
    monthly_input_cap: int
    monthly_output_cap: int
    daily_cached_tokens: int = 0
    retry_calls_today: int = 0

    @property
    def daily_input_pct(self) -> float:
        if self.daily_input_cap <= 0:
            return 100.0
        return round((self.daily_input_used / self.daily_input_cap) * 100.0, 2)

    @property
    def daily_output_pct(self) -> float:
        if self.daily_output_cap <= 0:
            return 100.0
        return round((self.daily_output_used / self.daily_output_cap) * 100.0, 2)

    @property
    def monthly_input_pct(self) -> float:
        if self.monthly_input_cap <= 0:
            return 100.0
        return round((self.monthly_input_used / self.monthly_input_cap) * 100.0, 2)

    @property
    def monthly_output_pct(self) -> float:
        if self.monthly_output_cap <= 0:
            return 100.0
        return round((self.monthly_output_used / self.monthly_output_cap) * 100.0, 2)


_RAW_WORKLOAD_BUDGETS: dict[str, WorkloadBudget] = {
    "self_reflection": WorkloadBudget(
        workload_id="self_reflection",
        daily_input_cap=500_000,
        daily_output_cap=70_000,
        monthly_input_cap=10_000_000,
        monthly_output_cap=1_400_000,
        mode="enforce",
    ),
    "diary": WorkloadBudget(
        workload_id="diary",
        daily_input_cap=180_000,
        daily_output_cap=25_000,
        monthly_input_cap=3_600_000,
        monthly_output_cap=500_000,
        mode="enforce",
    ),
    "idle_thoughts": WorkloadBudget(
        workload_id="idle_thoughts",
        daily_input_cap=150_000,
        daily_output_cap=20_000,
        monthly_input_cap=3_000_000,
        monthly_output_cap=400_000,
        mode="enforce",
    ),
    "tune": WorkloadBudget(
        workload_id="tune",
        daily_input_cap=200_000,
        daily_output_cap=25_000,
        monthly_input_cap=3_500_000,
        monthly_output_cap=450_000,
        mode="enforce",
    ),
    "reach_out": WorkloadBudget(
        workload_id="reach_out",
        daily_input_cap=180_000,
        daily_output_cap=20_000,
        monthly_input_cap=3_200_000,
        monthly_output_cap=350_000,
        mode="enforce",
    ),
    "dream_nrem": WorkloadBudget(
        workload_id="dream_nrem",
        daily_input_cap=300_000,
        daily_output_cap=40_000,
        monthly_input_cap=5_500_000,
        monthly_output_cap=750_000,
        mode="enforce",
    ),
    "dream_rem": WorkloadBudget(
        workload_id="dream_rem",
        daily_input_cap=220_000,
        daily_output_cap=30_000,
        monthly_input_cap=4_000_000,
        monthly_output_cap=550_000,
        mode="enforce",
    ),
    "permanence": WorkloadBudget(
        workload_id="permanence",
        daily_input_cap=250_000,
        daily_output_cap=30_000,
        monthly_input_cap=4_500_000,
        monthly_output_cap=550_000,
        mode="enforce",
    ),
    "l1_nli_judge": WorkloadBudget(
        workload_id="l1_nli_judge",
        daily_input_cap=120_000,
        daily_output_cap=15_000,
        monthly_input_cap=2_400_000,
        monthly_output_cap=300_000,
        mode="enforce",
    ),
    "session_titles": WorkloadBudget(
        workload_id="session_titles",
        daily_input_cap=60_000,
        daily_output_cap=6_000,
        monthly_input_cap=1_200_000,
        monthly_output_cap=120_000,
        mode="enforce",
    ),
    "injection_scanner": WorkloadBudget(
        workload_id="injection_scanner",
        daily_input_cap=150_000,
        daily_output_cap=20_000,
        monthly_input_cap=3_000_000,
        monthly_output_cap=400_000,
        mode="enforce",
    ),
    "nightmares": WorkloadBudget(
        workload_id="nightmares",
        daily_input_cap=120_000,
        daily_output_cap=20_000,
        monthly_input_cap=480_000,
        monthly_output_cap=80_000,
        mode="enforce",
    ),
    "mailbox": WorkloadBudget(
        workload_id="mailbox",
        daily_input_cap=100_000,
        daily_output_cap=15_000,
        monthly_input_cap=2_000_000,
        monthly_output_cap=300_000,
        mode="enforce",
    ),
    "watch_youtube": WorkloadBudget(
        workload_id="watch_youtube",
        daily_input_cap=1_000_000,
        daily_output_cap=100_000,
        monthly_input_cap=10_000_000,
        monthly_output_cap=1_000_000,
        mode="enforce",
    ),
    "video_frame": WorkloadBudget(
        workload_id="video_frame",
        daily_input_cap=100_000,
        daily_output_cap=10_000,
        monthly_input_cap=1_000_000,
        monthly_output_cap=100_000,
        mode="enforce",
    ),
    "audit_probe": WorkloadBudget(
        workload_id="audit_probe",
        daily_input_cap=480_000,
        daily_output_cap=120_000,
        monthly_input_cap=6_000_000,
        monthly_output_cap=1_500_000,
        mode="enforce",
    ),
    "discord_doorway": WorkloadBudget(
        workload_id="discord_doorway",
        daily_input_cap=300_000,
        daily_output_cap=60_000,
        monthly_input_cap=4_500_000,
        monthly_output_cap=900_000,
        mode="enforce",
    ),
}

# Immutable runtime budget map: prevents dynamic in-process cap inflation.
WORKLOAD_BUDGETS: Mapping[str, WorkloadBudget] = MappingProxyType(_RAW_WORKLOAD_BUDGETS)


def resolve_switches_dir(switches_dir: str | Path | None = None) -> Path:
    if switches_dir is not None:
        return Path(switches_dir)
    return get_data_dir() / "switches"


def resolve_workload_ledger_path(stats_dir: str | Path | None = None) -> Path:
    return resolve_stats_dir(stats_dir) / WORKLOAD_LEDGER_FILENAME


def resolve_workload_overrides_path(stats_dir: str | Path | None = None) -> Path:
    return resolve_stats_dir(stats_dir) / WORKLOAD_OVERRIDES_FILENAME


def _load_overrides(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    entries = raw.get("overrides") if isinstance(raw.get("overrides"), dict) else raw
    if not isinstance(entries, dict):
        return {}
    out: dict[str, dict[str, Any]] = {}
    for wid, cfg in entries.items():
        if isinstance(cfg, dict):
            out[str(wid).strip().lower()] = dict(cfg)
    return out


def _coerce_cap(raw: Any, *, field_name: str, workload_id: str) -> int:
    if isinstance(raw, bool):
        raise ValueError(f"{workload_id}.{field_name} must be an integer, got boolean")
    if isinstance(raw, int):
        val = raw
    else:
        raw_s = str(raw if raw is not None else "").strip().replace(",", "").replace("_", "")
        if not raw_s:
            raise ValueError(f"{workload_id}.{field_name} cannot be empty")
        try:
            val = int(raw_s)
        except ValueError as exc:
            raise ValueError(f"{workload_id}.{field_name} must be a non-negative integer: {raw!r}") from exc
    if val < 0 or val > MAX_WORKLOAD_TOKEN_CAP:
        raise ValueError(
            f"{workload_id}.{field_name} must be between 0 and {MAX_WORKLOAD_TOKEN_CAP}"
        )
    return val


def get_effective_workload_budget(
    workload_id: str,
    *,
    stats_dir: str | Path | None = None,
) -> WorkloadBudget:
    """Return effective `WorkloadBudget` combining immutable defaults with per-entity overrides."""
    clean = _normalize_workload_id(workload_id)
    base = WORKLOAD_BUDGETS[clean]
    ovr_path = resolve_workload_overrides_path(stats_dir)
    if not ovr_path.is_file():
        return base
    with _LEDGER_LOCK:
        ovr = _load_overrides(ovr_path).get(clean)
    if not ovr:
        return base

    def _pick_int(key: str, fallback: int) -> int:
        val = ovr.get(key)
        if val is None or isinstance(val, bool):
            return fallback
        try:
            n = int(val)
            return n if 0 <= n <= MAX_WORKLOAD_TOKEN_CAP else fallback
        except (TypeError, ValueError):
            return fallback

    raw_mode = str(ovr.get("mode") or base.mode).strip().lower()
    eff_mode = raw_mode if raw_mode in VALID_WORKLOAD_MODES else base.mode
    return WorkloadBudget(
        workload_id=clean,
        daily_input_cap=_pick_int("daily_input_cap", base.daily_input_cap),
        daily_output_cap=_pick_int("daily_output_cap", base.daily_output_cap),
        monthly_input_cap=_pick_int("monthly_input_cap", base.monthly_input_cap),
        monthly_output_cap=_pick_int("monthly_output_cap", base.monthly_output_cap),
        mode=eff_mode,
    )


def save_workload_budget_overrides(
    updates: Mapping[str, Mapping[str, Any]],
    *,
    stats_dir: str | Path | None = None,
    changelog_path: str | Path | None = None,
    recorded_by: str = "",
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Validate and atomically persist per-entity workload ceiling overrides."""
    if not isinstance(updates, Mapping) or not updates:
        raise ValueError("no workload budget updates supplied")

    ts_dt = _normalize_utc(now_utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    eff_stats = resolve_stats_dir(stats_dir)
    ovr_path = resolve_workload_overrides_path(eff_stats)

    normalized: dict[str, dict[str, Any]] = {}
    for raw_wid, raw_fields in updates.items():
        wid = _normalize_workload_id(raw_wid)
        base = WORKLOAD_BUDGETS[wid]
        if not isinstance(raw_fields, Mapping):
            raise ValueError(f"invalid payload for {wid}")
        d_in = _coerce_cap(raw_fields.get("daily_input_cap", base.daily_input_cap), field_name="daily_input_cap", workload_id=wid)
        d_out = _coerce_cap(raw_fields.get("daily_output_cap", base.daily_output_cap), field_name="daily_output_cap", workload_id=wid)
        m_in = _coerce_cap(raw_fields.get("monthly_input_cap", base.monthly_input_cap), field_name="monthly_input_cap", workload_id=wid)
        m_out = _coerce_cap(raw_fields.get("monthly_output_cap", base.monthly_output_cap), field_name="monthly_output_cap", workload_id=wid)
        raw_mode = str(raw_fields.get("mode") or base.mode).strip().lower()
        if raw_mode not in VALID_WORKLOAD_MODES:
            raise ValueError(f"{wid}.mode must be 'enforce' or 'observe', got {raw_mode!r}")
        normalized[wid] = {
            "daily_input_cap": d_in,
            "daily_output_cap": d_out,
            "monthly_input_cap": m_in,
            "monthly_output_cap": m_out,
            "mode": raw_mode,
        }

    changed_summary: list[str] = []
    with _LEDGER_LOCK:
        existing_ovr = _load_overrides(ovr_path)
        for wid, new_vals in normalized.items():
            base = WORKLOAD_BUDGETS[wid]
            prev = existing_ovr.get(wid) or {
                "daily_input_cap": base.daily_input_cap,
                "daily_output_cap": base.daily_output_cap,
                "monthly_input_cap": base.monthly_input_cap,
                "monthly_output_cap": base.monthly_output_cap,
                "mode": base.mode,
            }
            if (
                int(prev.get("daily_input_cap", base.daily_input_cap)) != new_vals["daily_input_cap"]
                or int(prev.get("daily_output_cap", base.daily_output_cap)) != new_vals["daily_output_cap"]
                or int(prev.get("monthly_input_cap", base.monthly_input_cap)) != new_vals["monthly_input_cap"]
                or int(prev.get("monthly_output_cap", base.monthly_output_cap)) != new_vals["monthly_output_cap"]
                or str(prev.get("mode", base.mode)) != new_vals["mode"]
            ):
                changed_summary.append(
                    f"{wid}: d_in={new_vals['daily_input_cap']} d_out={new_vals['daily_output_cap']} "
                    f"m_in={new_vals['monthly_input_cap']} m_out={new_vals['monthly_output_cap']} ({new_vals['mode']})"
                )
            matches_default = (
                new_vals["daily_input_cap"] == base.daily_input_cap
                and new_vals["daily_output_cap"] == base.daily_output_cap
                and new_vals["monthly_input_cap"] == base.monthly_input_cap
                and new_vals["monthly_output_cap"] == base.monthly_output_cap
                and new_vals["mode"] == base.mode
            )
            if matches_default:
                existing_ovr.pop(wid, None)
            else:
                existing_ovr[wid] = new_vals

        _atomic_write_json(
            ovr_path,
            {
                "updated_at_utc": ts_iso,
                "updated_by": str(recorded_by or "").strip(),
                "overrides": existing_ovr,
            },
        )

    if changed_summary:
        try:
            from companion.memory.changelog import record_changelog_event

            eff_cl = (
                Path(changelog_path)
                if changelog_path is not None
                else (eff_stats.parent / "changelog.json" if eff_stats.name == "stats" else None)
            )
            record_changelog_event(
                event_id=f"workload_budget:{uuid.uuid4().hex[:10]}",
                source="config_change",
                title=f"Workload token ceilings updated ({len(changed_summary)} workload(s))",
                details=changed_summary[:10],
                changelog_path=eff_cl,
                now_utc=ts_dt,
            )
        except Exception:
            pass

    return {
        "updated_at_utc": ts_iso,
        "changed_count": len(changed_summary),
        "changed_workloads": changed_summary,
        "overrides_path": str(ovr_path),
    }


def _normalize_workload_id(workload_id: str) -> str:
    clean = str(workload_id or "").strip().lower()
    if clean == "dreamcycle":
        # Legacy alias routes cleanly to the `tune` budget until Phase 07a completes rename.
        clean = "tune"
    if not clean or not _WORKLOAD_ID_RE.fullmatch(clean):
        raise ValueError(f"invalid workload_id: {workload_id!r}")
    if clean not in WORKLOAD_BUDGETS:
        raise KeyError(
            f"unknown workload_id {workload_id!r}; expected one of {sorted(WORKLOAD_BUDGETS)}"
        )
    return clean


def _normalize_utc(now_utc: dt.datetime | None) -> dt.datetime:
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        return ts_dt.replace(tzinfo=dt.timezone.utc)
    return ts_dt.astimezone(dt.timezone.utc)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(
            json.dumps(data, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _load_ledger(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"workloads": {}}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"workloads": {}}
    if not isinstance(raw, dict) or not isinstance(raw.get("workloads"), dict):
        return {"workloads": {}}
    return {"workloads": dict(raw["workloads"])}


def _empty_bucket() -> dict[str, int]:
    return {
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "cached_tokens": 0,
        "calls": 0,
        "retry_calls": 0,
        "retry_input_tokens": 0,
        "retry_output_tokens": 0,
    }


def _get_buckets(
    ledger: dict[str, Any],
    workload_id: str,
    day_key: str,
    month_key: str,
) -> tuple[dict[str, int], dict[str, int], dict[str, Any]]:
    w_entry = ledger["workloads"].setdefault(
        workload_id,
        {"daily": {}, "monthly": {}, "last_diagnostic_day": "", "last_warn_day": ""},
    )
    daily_map = w_entry.setdefault("daily", {})
    monthly_map = w_entry.setdefault("monthly", {})
    day_bucket = dict(_empty_bucket())
    if isinstance(daily_map.get(day_key), dict):
        for k in day_bucket:
            day_bucket[k] = int(daily_map[day_key].get(k, 0))
    month_bucket = dict(_empty_bucket())
    if isinstance(monthly_map.get(month_key), dict):
        for k in month_bucket:
            month_bucket[k] = int(monthly_map[month_key].get(k, 0))
    return day_bucket, month_bucket, w_entry


def _estimate_tail_usd(input_tokens: int, output_tokens: int, cached_tokens: int = 0) -> float:
    inp = max(0, int(input_tokens))
    out = max(0, int(output_tokens))
    if cached_tokens > 0:
        hit = min(inp, int(cached_tokens))
        miss = max(0, inp - hit)
    else:
        hit = int(round(inp * _TAIL_ASSUMED_HIT_RATIO))
        miss = max(0, inp - hit)
    usd = (
        (hit / 1_000_000.0) * _TAIL_HIT_RATE_USD_PER_M
        + (miss / 1_000_000.0) * _TAIL_MISS_RATE_USD_PER_M
        + (out / 1_000_000.0) * _TAIL_OUT_RATE_USD_PER_M
    )
    return round(usd, 6)


def _evaluate_result(
    budget: WorkloadBudget,
    *,
    switched_off: bool,
    day_key: str,
    month_key: str,
    day_bucket: dict[str, int],
    month_bucket: dict[str, int],
) -> BudgetCheckResult:
    d_in = day_bucket["input_tokens"]
    d_out = day_bucket["output_tokens"]
    m_in = month_bucket["input_tokens"]
    m_out = month_bucket["output_tokens"]

    reason = "ok"
    allowed = True
    if switched_off:
        allowed = False
        reason = f"switched_off: data/switches/{budget.workload_id}.OFF present"
    else:
        breaches: list[str] = []
        if d_in >= budget.daily_input_cap:
            breaches.append(f"daily_input ({d_in}/{budget.daily_input_cap})")
        if d_out >= budget.daily_output_cap:
            breaches.append(f"daily_output ({d_out}/{budget.daily_output_cap})")
        if m_in >= budget.monthly_input_cap:
            breaches.append(f"monthly_input ({m_in}/{budget.monthly_input_cap})")
        if m_out >= budget.monthly_output_cap:
            breaches.append(f"monthly_output ({m_out}/{budget.monthly_output_cap})")
        if breaches:
            if budget.mode == "enforce":
                allowed = False
                reason = "soft_halt_budget_exceeded: " + ", ".join(breaches)
            else:
                reason = "observe_budget_exceeded: " + ", ".join(breaches)

    return BudgetCheckResult(
        allowed=allowed,
        workload_id=budget.workload_id,
        reason=reason,
        switched_off=switched_off,
        mode=budget.mode,
        day_utc=day_key,
        month_utc=month_key,
        daily_input_used=d_in,
        daily_output_used=d_out,
        monthly_input_used=m_in,
        monthly_output_used=m_out,
        daily_input_cap=budget.daily_input_cap,
        daily_output_cap=budget.daily_output_cap,
        monthly_input_cap=budget.monthly_input_cap,
        monthly_output_cap=budget.monthly_output_cap,
        daily_cached_tokens=day_bucket["cached_tokens"],
        retry_calls_today=day_bucket["retry_calls"],
    )


def is_workload_switched_off(
    workload_id: str,
    *,
    switches_dir: str | Path | None = None,
) -> bool:
    """Return True if `data/switches/<workload_id>.OFF` exists for this workload ONLY."""
    clean = _normalize_workload_id(workload_id)
    base = resolve_switches_dir(switches_dir)
    switch_file = base / f"{clean}.OFF"
    return switch_file.exists()


def check_workload_budget(
    workload_id: str,
    *,
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> BudgetCheckResult:
    """Pre-flight soft-halt check combining independent `.OFF` kill switch + token ceilings."""
    clean = _normalize_workload_id(workload_id)
    budget = get_effective_workload_budget(clean, stats_dir=stats_dir)
    ts_dt = _normalize_utc(now_utc)
    day_key = ts_dt.strftime("%Y-%m-%d")
    month_key = ts_dt.strftime("%Y-%m")
    switched_off = is_workload_switched_off(clean, switches_dir=switches_dir)

    ledger_path = resolve_workload_ledger_path(stats_dir)
    with _LEDGER_LOCK:
        ledger = _load_ledger(ledger_path)
        day_bucket, month_bucket, _ = _get_buckets(ledger, clean, day_key, month_key)

    return _evaluate_result(
        budget,
        switched_off=switched_off,
        day_key=day_key,
        month_key=month_key,
        day_bucket=day_bucket,
        month_bucket=month_bucket,
    )


def record_workload_usage(
    workload_id: str,
    *,
    input_tokens: int,
    output_tokens: int,
    thinking_tokens: int = 0,
    cached_tokens: int = 0,
    is_retry: bool = False,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> BudgetCheckResult:
    """Debit actual token usage (including retries & thinking tokens) and emit daily diagnostics."""
    clean = _normalize_workload_id(workload_id)
    budget = get_effective_workload_budget(clean, stats_dir=stats_dir)
    ts_dt = _normalize_utc(now_utc)
    day_key = ts_dt.strftime("%Y-%m-%d")
    month_key = ts_dt.strftime("%Y-%m")

    in_tok = max(0, int(input_tokens))
    out_tok = max(0, int(output_tokens))
    think_tok = max(0, int(thinking_tokens))
    billed_out_tok = out_tok + think_tok
    cache_tok = max(0, int(cached_tokens))

    ledger_path = resolve_workload_ledger_path(stats_dir)
    emit_level: str | None = None
    emit_tag = ""

    with _LEDGER_LOCK:
        ledger = _load_ledger(ledger_path)
        day_bucket, month_bucket, w_entry = _get_buckets(ledger, clean, day_key, month_key)

        for bucket in (day_bucket, month_bucket):
            bucket["input_tokens"] += in_tok
            bucket["output_tokens"] += billed_out_tok
            bucket["thinking_tokens"] += think_tok
            bucket["cached_tokens"] += cache_tok
            bucket["calls"] += 1
            if is_retry:
                bucket["retry_calls"] += 1
                bucket["retry_input_tokens"] += in_tok
                bucket["retry_output_tokens"] += billed_out_tok

        w_entry["daily"][day_key] = day_bucket
        w_entry["monthly"][month_key] = month_bucket

        # Trim stale day buckets beyond 45 days so the JSON ledger stays compact.
        if len(w_entry["daily"]) > 45:
            for old_day in sorted(w_entry["daily"].keys())[:-45]:
                w_entry["daily"].pop(old_day, None)

        switched_off = is_workload_switched_off(clean, switches_dir=switches_dir)
        result = _evaluate_result(
            budget,
            switched_off=switched_off,
            day_key=day_key,
            month_key=month_key,
            day_bucket=day_bucket,
            month_bucket=month_bucket,
        )

        max_util = max(
            result.daily_input_pct,
            result.daily_output_pct,
            result.monthly_input_pct,
            result.monthly_output_pct,
        )
        if not result.allowed and not result.switched_off:
            emit_level = "warning"
            emit_tag = "soft_halt"
            w_entry["last_diagnostic_day"] = day_key
            w_entry["last_warn_day"] = day_key
        elif max_util >= 80.0 and w_entry.get("last_warn_day") != day_key:
            emit_level = "warning"
            emit_tag = "high_utilization"
            w_entry["last_diagnostic_day"] = day_key
            w_entry["last_warn_day"] = day_key
        elif w_entry.get("last_diagnostic_day") != day_key:
            emit_level = "info"
            emit_tag = "daily_diagnostic"
            w_entry["last_diagnostic_day"] = day_key

        _atomic_write_json(ledger_path, ledger)

    if emit_level is not None:
        daily_usd = _estimate_tail_usd(
            result.daily_input_used,
            result.daily_output_used,
            result.daily_cached_tokens,
        )
        monthly_usd = _estimate_tail_usd(
            result.monthly_input_used,
            result.monthly_output_used,
            month_bucket["cached_tokens"],
        )
        log_companion_event(
            category="workload_budget",
            level=emit_level,
            message=(
                f"workload={clean} [{emit_tag}] day={day_key} "
                f"in={result.daily_input_used}/{result.daily_input_cap} ({result.daily_input_pct}%) "
                f"out={result.daily_output_used}/{result.daily_output_cap} ({result.daily_output_pct}%) "
                f"retries={result.retry_calls_today} est_day_usd=${daily_usd:.4f} est_month_usd=${monthly_usd:.4f}"
            ),
            detail={
                "workload_id": clean,
                "event": emit_tag,
                "day_utc": day_key,
                "month_utc": month_key,
                "allowed": result.allowed,
                "reason": result.reason,
                "daily_input_used": result.daily_input_used,
                "daily_input_cap": result.daily_input_cap,
                "daily_input_pct": result.daily_input_pct,
                "daily_output_used": result.daily_output_used,
                "daily_output_cap": result.daily_output_cap,
                "daily_output_pct": result.daily_output_pct,
                "monthly_input_used": result.monthly_input_used,
                "monthly_input_cap": result.monthly_input_cap,
                "monthly_output_used": result.monthly_output_used,
                "monthly_output_cap": result.monthly_output_cap,
                "retry_calls_today": result.retry_calls_today,
                "est_daily_usd_tail19_2": daily_usd,
                "est_monthly_usd_tail19_2": monthly_usd,
            },
            logs_dir=logs_dir,
            now_utc=ts_dt,
            emit_python_log=False,
        )

    return result
