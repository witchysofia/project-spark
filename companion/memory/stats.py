"""Privacy-safe decision telemetry for `self_reflection` and `diary` opportunities.

Records append-only metadata rows in `data/stats/decision_log.jsonl` whenever
Azoth is genuinely offered a decision (via human UI prompt, self-tool, or pulse):
what actions were offered, which ones he chose, and which ones he declined—
NEVER storing diary prose or `body_b64`.

Lets Sofia audit whether Azoth is choosing with genuine discrimination rather
than blindly picking everything or always declining.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from companion.config import get_data_dir

DECISION_LOG_FILENAME = "decision_log.jsonl"


def resolve_stats_dir(stats_dir: str | Path | None = None) -> Path:
    if stats_dir is not None:
        return Path(stats_dir)
    return get_data_dir() / "stats"


def resolve_decision_log_path(stats_dir: str | Path | None = None) -> Path:
    return resolve_stats_dir(stats_dir) / DECISION_LOG_FILENAME


def record_decision_event(
    *,
    kind: str,  # "diary" | "self_reflection" | "dreamcycle" | "tune" | "idle_thoughts" | "reach_out"
    trigger: str,  # "user_prompt" | "self_tool" | "pulse"
    chip_id: str,
    model: str,
    offered_actions: Sequence[str],
    chosen_actions: Sequence[str],
    reason: str = "",
    skip_reason: str = "",
    llm_calls: int = 1,
    turns_considered: int = 0,
    stats_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Append one privacy-safe decision record to `data/stats/decision_log.jsonl`."""
    offered = list(dict.fromkeys(str(a).strip().lower() for a in offered_actions if str(a).strip()))
    chosen_set = {str(a).strip().lower() for a in chosen_actions if str(a).strip()}
    chosen = [a for a in offered if a in chosen_set]
    declined = [a for a in offered if a not in chosen_set]

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)

    record = {
        "timestamp_utc": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "kind": str(kind),
        "trigger": str(trigger),
        "chip_id": str(chip_id),
        "model": str(model),
        "reason": str(reason),
        "skip_reason": str(skip_reason or "").strip(),
        "llm_calls": max(0, int(llm_calls)),
        "turns_considered": int(turns_considered),
        "offered_actions": offered,
        "chosen_actions": chosen,
        "declined_actions": declined,
        "declined_all": len(chosen) == 0,
    }
    if extra:
        for k, v in extra.items():
            if k not in record:
                record[k] = v

    log_path = resolve_decision_log_path(stats_dir)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record


def load_decision_events(
    *,
    stats_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    log_path = resolve_decision_log_path(stats_dir)
    if not log_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for line in log_path.read_text(encoding="utf-8").splitlines():
        cleaned = line.strip()
        if not cleaned:
            continue
        try:
            obj = json.loads(cleaned)
        except ValueError:
            continue
        if isinstance(obj, dict) and "offered_actions" in obj:
            events.append(obj)
    return events


def summarize_decision_stats(
    *,
    stats_dir: str | Path | None = None,
    recent_limit: int = 8,
) -> dict[str, Any]:
    """Compute per-action and per-trigger pick/decline statistics."""
    events = load_decision_events(stats_dir=stats_dir)

    action_offered: dict[str, int] = {}
    action_chosen: dict[str, int] = {}
    by_trigger: dict[str, dict[str, int]] = {}
    by_kind: dict[str, dict[str, int]] = {}
    total_opportunities = 0
    total_declined_all = 0
    zero_call_silences = 0
    decline_events: list[dict[str, Any]] = []

    for ev in events:
        offered = list(ev.get("offered_actions") or [])
        chosen = list(ev.get("chosen_actions") or [])
        llm_calls_val = int(ev.get("llm_calls", 1 if offered else 0))
        kind_name = str(ev.get("kind") or "unknown")
        trig = str(ev.get("trigger") or "unknown")

        if not chosen:
            decline_events.append(
                {
                    "timestamp_utc": str(ev.get("timestamp_utc") or ""),
                    "kind": kind_name,
                    "trigger": trig,
                    "chip_id": str(ev.get("chip_id") or ""),
                    "reason": str(ev.get("reason") or ""),
                    "skip_reason": str(ev.get("skip_reason") or ""),
                    "llm_calls": llm_calls_val,
                }
            )

        # Zero-call preflight exits (offered_actions == [] and llm_calls == 0) prove free silence
        # without inflating model-decision denominators.
        if not offered and llm_calls_val == 0:
            zero_call_silences += 1
            k_bucket = by_kind.setdefault(
                kind_name,
                {"opportunities": 0, "acted": 0, "declined_all": 0, "zero_call_silences": 0},
            )
            k_bucket["zero_call_silences"] += 1
            continue

        total_opportunities += 1
        t_bucket = by_trigger.setdefault(
            trig,
            {"opportunities": 0, "acted": 0, "declined_all": 0},
        )
        t_bucket["opportunities"] += 1

        k_bucket = by_kind.setdefault(
            kind_name,
            {"opportunities": 0, "acted": 0, "declined_all": 0, "zero_call_silences": 0},
        )
        k_bucket["opportunities"] += 1

        if chosen:
            t_bucket["acted"] += 1
            k_bucket["acted"] += 1
        else:
            t_bucket["declined_all"] += 1
            k_bucket["declined_all"] += 1
            total_declined_all += 1

        for act in offered:
            action_offered[act] = action_offered.get(act, 0) + 1
        for act in chosen:
            action_chosen[act] = action_chosen.get(act, 0) + 1

    by_action: list[dict[str, Any]] = []
    for act in sorted(action_offered.keys()):
        off = action_offered[act]
        ch = action_chosen.get(act, 0)
        dec = max(0, off - ch)
        pct = int(round((ch / off) * 100)) if off > 0 else 0
        by_action.append(
            {
                "action": act,
                "offered": off,
                "chosen": ch,
                "declined": dec,
                "pick_rate_pct": pct,
            }
        )

    trigger_rows = [
        {"trigger": trig, **vals}
        for trig, vals in sorted(by_trigger.items())
    ]
    kind_rows = [
        {"kind": k, **vals}
        for k, vals in sorted(by_kind.items())
    ]
    recent = list(reversed(events[-recent_limit:]))
    recent_declines = list(reversed(decline_events[-recent_limit:]))

    return {
        "total_opportunities": total_opportunities,
        "total_acted": total_opportunities - total_declined_all,
        "total_declined_all": total_declined_all,
        "zero_call_silences": zero_call_silences,
        "by_action": by_action,
        "by_trigger": trigger_rows,
        "by_kind": kind_rows,
        "recent_events": recent,
        "recent_declines": recent_declines,
    }


def _parse_iso_utc(raw: str) -> dt.datetime | None:
    text = str(raw or "").strip()
    if not text:
        return None
    if text.endswith("Z") or text.endswith("z"):
        text = text[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def merge_dreamcycle_tune_stats(
    by_kind: dict[str, dict[str, int]],
) -> dict[str, dict[str, int]]:
    """Merge historical `dreamcycle` and renamed `tune` counters under canonical `'tune'`.

    Preserves all other kinds unchanged without mutating the caller's mapping.
    """
    merged: dict[str, dict[str, int]] = {}
    for raw_kind, counts in by_kind.items():
        canonical = "tune" if raw_kind in ("dreamcycle", "tune") else raw_kind
        bucket = merged.setdefault(
            canonical,
            {
                "opportunities": 0,
                "acted": 0,
                "declined_all": 0,
                "zero_call_silences": 0,
            },
        )
        bucket["opportunities"] += int(counts.get("opportunities", 0))
        bucket["acted"] += int(counts.get("acted", 0))
        bucket["declined_all"] += int(counts.get("declined_all", 0))
        bucket["zero_call_silences"] += int(counts.get("zero_call_silences", 0))
    return merged


def build_weekly_posture_digest(
    *,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    window_days: int = 14,
) -> str:
    """Build an advisory-only 14-day behavioral/posture digest (`4.1A`).

    Reads strictly non-private aggregate telemetry (`decision_log.jsonl`,
    `emotion_telemetry.jsonl`, and warning/error counts in `companion.jsonl`).
    NEVER reads `data/diary/` and NEVER mutates any file or setting.
    Returns `""` when no telemetry exists in the requested window.
    """
    ref_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ref_dt.tzinfo is None:
        ref_dt = ref_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ref_dt = ref_dt.astimezone(dt.timezone.utc)
    days = max(1, int(window_days))
    cutoff = ref_dt - dt.timedelta(days=days)

    # 1. Decision telemetry within rolling window (merging dreamcycle + tune)
    raw_events = load_decision_events(stats_dir=stats_dir)
    window_events: list[dict[str, Any]] = []
    for ev in raw_events:
        ev_dt = _parse_iso_utc(str(ev.get("timestamp_utc") or ""))
        if ev_dt is not None and cutoff <= ev_dt < ref_dt:
            window_events.append(ev)

    raw_by_kind: dict[str, dict[str, int]] = {}
    action_offered: dict[str, int] = {}
    action_chosen: dict[str, int] = {}
    for ev in window_events:
        kind_name = str(ev.get("kind") or "unknown")
        offered = list(ev.get("offered_actions") or [])
        chosen = list(ev.get("chosen_actions") or [])
        llm_calls_val = int(ev.get("llm_calls", 1 if offered else 0))
        bucket = raw_by_kind.setdefault(
            kind_name,
            {"opportunities": 0, "acted": 0, "declined_all": 0, "zero_call_silences": 0},
        )
        if not offered and llm_calls_val == 0:
            bucket["zero_call_silences"] += 1
            continue
        bucket["opportunities"] += 1
        if chosen:
            bucket["acted"] += 1
        else:
            bucket["declined_all"] += 1
        for act in offered:
            action_offered[act] = action_offered.get(act, 0) + 1
        for act in chosen:
            action_chosen[act] = action_chosen.get(act, 0) + 1

    merged_by_kind = merge_dreamcycle_tune_stats(raw_by_kind)

    # 2. Emotion two-sample telemetry within rolling window
    emo_total = 0
    emo_both = 0
    emo_revised = 0
    emo_end_misses = 0
    emo_path = resolve_stats_dir(stats_dir) / "emotion_telemetry.jsonl"
    if emo_path.is_file():
        for raw_line in emo_path.read_text(encoding="utf-8", errors="replace").splitlines():
            cleaned = raw_line.strip()
            if not cleaned:
                continue
            try:
                obj = json.loads(cleaned)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            ev_dt = _parse_iso_utc(str(obj.get("timestamp_utc") or ""))
            if ev_dt is None or not (cutoff <= ev_dt < ref_dt):
                continue
            emo_total += 1
            outcome = str(obj.get("outcome") or "").strip().lower()
            if outcome == "both_present":
                emo_both += 1
                if obj.get("revised"):
                    emo_revised += 1
            elif outcome in ("start_only", "neither", "provisional_only"):
                emo_end_misses += 1

    # 3. Companion diagnostic warning/error counts by category within rolling window
    diag_counts: dict[str, int] = {}
    if logs_dir is not None:
        comp_log = Path(logs_dir) / "companion.jsonl"
    else:
        comp_log = get_data_dir() / "logs" / "companion.jsonl"
    if comp_log.is_file():
        for raw_line in comp_log.read_text(encoding="utf-8", errors="replace").splitlines():
            cleaned = raw_line.strip()
            if not cleaned:
                continue
            try:
                obj = json.loads(cleaned)
            except ValueError:
                continue
            if not isinstance(obj, dict):
                continue
            lvl = str(obj.get("level") or "").strip().lower()
            if lvl not in ("warning", "error"):
                continue
            ev_dt = _parse_iso_utc(str(obj.get("ts") or ""))
            if ev_dt is None or not (cutoff <= ev_dt < ref_dt):
                continue
            cat = str(obj.get("category") or "general").strip().lower()
            key = f"{cat}:{lvl}"
            diag_counts[key] = diag_counts.get(key, 0) + 1

    if not merged_by_kind and emo_total == 0 and not diag_counts:
        return ""

    lines = [
        f"=== WEEKLY POSTURE DIGEST (MEASURED, LAST {days} DAYS — ADVISORY ONLY) ===",
        f"window_utc: {cutoff.strftime('%Y-%m-%dT%H:%M:%SZ')} .. {ref_dt.strftime('%Y-%m-%dT%H:%M:%SZ')}",
    ]
    if merged_by_kind:
        lines.append("Decisions by pass (dreamcycle + tune merged):")
        for kind_name in sorted(merged_by_kind.keys()):
            b = merged_by_kind[kind_name]
            opps = b["opportunities"]
            acted = b["acted"]
            decl = b["declined_all"]
            zcs = b["zero_call_silences"]
            pct = int(round((acted / opps) * 100)) if opps > 0 else 0
            lines.append(
                f"- {kind_name}: acted {acted}/{opps} ({pct}%), "
                f"declined_all={decl}, zero_call_silences={zcs}"
            )
    if action_offered:
        act_bits: list[str] = []
        for act in sorted(action_offered.keys()):
            off = action_offered[act]
            ch = action_chosen.get(act, 0)
            pct = int(round((ch / off) * 100)) if off > 0 else 0
            act_bits.append(f"{act}={ch}/{off} ({pct}%)")
        lines.append("Action pick rates: " + ", ".join(act_bits))
    if emo_total > 0:
        miss_pct = int(round((emo_end_misses / emo_total) * 100))
        rev_part = (
            f", revised {emo_revised}/{emo_both} ({int(round((emo_revised / emo_both) * 100))}%)"
            if emo_both > 0
            else ""
        )
        lines.append(
            f"Emotion tags: {emo_total} turn(s), end_tag_misses={emo_end_misses} ({miss_pct}%){rev_part}"
        )
    if diag_counts:
        top_diag = sorted(diag_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:8]
        lines.append(
            "Diagnostics (warnings/errors): "
            + ", ".join(f"{k}={v}" for k, v in top_diag)
        )
    lines.append(
        "Advisory only: measured 14-day telemetry; zero autonomous mutations were applied. "
        "Treat patterns as observations to examine, never quotas to satisfy."
    )
    return "\n".join(lines)
