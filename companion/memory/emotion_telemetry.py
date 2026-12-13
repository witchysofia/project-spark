"""Two-sample emotion tagging telemetry, display formatting, and reminder gate (`sug_df92ee21d973`).

Instrument Design & Naming:
- Post-shadow `opened: <slug>` is the **start tag**.
- Closing `<emotion>label | brief reasoning</emotion>` is the **end tag**.
- Both are real samples of the same exchange; neither overrides the other's
  record, and neither is optional.

Recorded Architectural Refusal (`sug_df92ee21d973` Part 5):
- **"Make the end tag optional" is explicitly DECLINED.** If writing the end
  tag is officially discretionary, it gets written when something shifted and
  skipped when nothing did. That is non-random omission: it inflates the
  disagreement/revision rate and deflates the agreement rate because agreeing
  cases feel redundant to write. A second sample cannot be optional and still
  support comparison.

Display Rules (`format_emotion_display`):
- Both present and identical -> show one emotion (`"intrigued"`).
- Exactly one present -> show that one, with no visual marker implying anything
  is missing (`"intrigued"`).
- Both present and different -> show end tag with start tag in brackets
  (`"wistful (started intrigued)"`).

Evidence-Gated Reminder Retirement (`evaluate_format_reminder_gate`):
- Measures the end-tag miss rate (`start_only` + `neither`) over a trailing
  window of `FORMAT_REMINDER_WINDOW_TURNS = 50` turns.
- Retires `=== FORMAT REMINDER ===` when trailing end-tag miss rate falls
  strictly below `10%` (`< 0.10`) across a full 50-turn window.
- Reinstates automatically if the trailing 50-turn rate rises strictly above
  `25%` (`> 0.25`).

Never stores reply prose or private diary text — only labels, outcome codes,
source mix, revision flags, error codes, and turn metadata.
"""

from __future__ import annotations

import datetime as dt
import json
import threading
from pathlib import Path
from typing import Any

from companion.memory.shelf import parse_emotions_shelf
from companion.memory.stats import resolve_stats_dir

EMOTION_TELEMETRY_FILENAME = "emotion_telemetry.jsonl"
FORMAT_REMINDER_META_KEY = "emotion_format_reminder_gate"
FORMAT_REMINDER_WINDOW_TURNS = 50
FORMAT_REMINDER_RETIRE_BELOW = 0.10
FORMAT_REMINDER_REINSTATE_ABOVE = 0.25

VALID_EMOTION_OUTCOMES: frozenset[str] = frozenset(
    {
        "both_present",
        "end_only",
        "start_only",
        "neither",
    }
)

_EMOTION_TELEMETRY_LOCK = threading.Lock()


def resolve_emotion_telemetry_path(stats_dir: str | Path | None = None) -> Path:
    return resolve_stats_dir(stats_dir) / EMOTION_TELEMETRY_FILENAME


def format_emotion_display(
    emotion: str,
    *,
    opened_emotion: str = "",
    emotion_source: str = "",
) -> str:
    """Format emotion label for Sofia's UI per `sug_df92ee21d973` Part 2.

    - Both present and identical -> single emotion (`"intrigued"`).
    - Exactly one present -> that emotion, zero missing-tag markers (`"intrigued"`).
    - Both present and different -> `"<end> (started <start>)"`, e.g.
      `"wistful (started intrigued)"`.
    """
    settled = str(emotion or "").strip() or "neutral"
    start = str(opened_emotion or "").strip()
    source = str(emotion_source or "").strip().lower()
    if source == "inline" and start and start.lower() != settled.lower():
        return f"{settled} (started {start})"
    return settled


def _normalize_outcome(ev: dict[str, Any]) -> str:
    """Normalize both current start/end outcomes and legacy hybrid outcomes."""
    raw = str(ev.get("outcome") or "").strip().lower()
    if raw in VALID_EMOTION_OUTCOMES:
        return raw
    if raw == "terminal_present":
        start_lbl = str(ev.get("start_emotion") or ev.get("opened_emotion") or "").strip()
        return "both_present" if start_lbl else "end_only"
    if raw == "provisional_only":
        return "start_only"
    return "neither"


def _normalize_source(ev: dict[str, Any]) -> str:
    raw = str(ev.get("emotion_source") or "").strip().lower()
    if raw == "provisional":
        return "start_only"
    if raw in ("inline", "start_only", "fallback"):
        return raw
    outcome = _normalize_outcome(ev)
    if outcome in ("both_present", "end_only"):
        return "inline"
    if outcome == "start_only":
        return "start_only"
    return "fallback"


def _is_end_tag_miss(ev: dict[str, Any]) -> bool:
    return _normalize_outcome(ev) in ("start_only", "neither")


def infer_emotion_salience_adjustment(
    *,
    emotion_source: str,
    settled_emotion: str,
) -> float:
    """Return the uniform interim salience adjustment (+0.10 inline non-neutral, else 0.0)."""
    from companion.memory.associative import INLINE_NON_NEUTRAL_EMOTION_BONUS

    src = str(emotion_source or "").strip().lower()
    emo = str(settled_emotion or "").strip().lower()
    if src in ("inline", "tool_close") and emo and emo != "neutral":
        return float(INLINE_NON_NEUTRAL_EMOTION_BONUS)
    return 0.0


def record_emotion_telemetry_event(
    *,
    turn_id: str,
    session_id: str,
    chip_id: str,
    model: str,
    turn_mode: str,
    tool_rounds: int,
    completion_tokens: int,
    outcome: str,
    settled_emotion: str,
    emotion_source: str,
    end_emotion: str = "",
    end_error: str = "",
    start_emotion: str = "",
    start_raw: str = "",
    start_error: str = "",
    revised: bool = False,
    applied_adjustment: float | None = None,
    stats_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append one two-sample emotion record to `emotion_telemetry.jsonl`."""
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)

    clean_outcome = str(outcome or "neither").strip().lower()
    if clean_outcome not in VALID_EMOTION_OUTCOMES:
        clean_outcome = _normalize_outcome({"outcome": clean_outcome, "start_emotion": start_emotion})

    eff_adj = (
        round(float(applied_adjustment), 4)
        if applied_adjustment is not None
        else infer_emotion_salience_adjustment(
            emotion_source=emotion_source,
            settled_emotion=settled_emotion,
        )
    )

    record: dict[str, Any] = {
        "timestamp_utc": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "turn_id": str(turn_id),
        "session_id": str(session_id),
        "chip_id": str(chip_id),
        "model": str(model),
        "turn_mode": str(turn_mode),
        "tool_rounds": max(0, int(tool_rounds or 0)),
        "completion_tokens": max(0, int(completion_tokens or 0)),
        "outcome": clean_outcome,
        "settled_emotion": str(settled_emotion or ""),
        "emotion_source": str(emotion_source or ""),
        "end_emotion": str(end_emotion or ""),
        "end_error": str(end_error or ""),
        "start_emotion": str(start_emotion or ""),
        "start_raw": str(start_raw or ""),
        "start_error": str(start_error or ""),
        "revised": bool(revised),
        "applied_adjustment": eff_adj,
    }

    log_path = resolve_emotion_telemetry_path(stats_dir)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _EMOTION_TELEMETRY_LOCK:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
    return record


def load_emotion_telemetry_events(
    *,
    stats_dir: str | Path | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    log_path = resolve_emotion_telemetry_path(stats_dir)
    if not log_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for raw in log_path.read_text(encoding="utf-8").splitlines():
        cleaned = raw.strip()
        if not cleaned:
            continue
        try:
            obj = json.loads(cleaned)
        except ValueError:
            continue
        if isinstance(obj, dict) and "outcome" in obj:
            events.append(obj)
    if limit is not None and limit > 0:
        return events[-int(limit) :]
    return events


def evaluate_format_reminder_gate(
    *,
    prev_retired: bool = False,
    stats_dir: str | Path | None = None,
    window_size: int = FORMAT_REMINDER_WINDOW_TURNS,
    retire_below: float = FORMAT_REMINDER_RETIRE_BELOW,
    reinstate_above: float = FORMAT_REMINDER_REINSTATE_ABOVE,
) -> dict[str, Any]:
    """Evaluate evidence-gated retirement / reinstatement of `=== FORMAT REMINDER ===`.

    Hysteresis rule (`sug_df92ee21d973` Part 4):
    - Requires a full trailing window of `window_size` (50) turns before retiring
      or reinstating.
    - Retires when trailing end-tag miss rate < `retire_below` (10%).
    - Reinstates when trailing end-tag miss rate > `reinstate_above` (25%).
    - Holds prior state inside the `[10%, 25%]` hysteresis band.
    """
    eff_window = max(1, int(window_size))
    window = load_emotion_telemetry_events(stats_dir=stats_dir, limit=eff_window)
    n = len(window)
    misses = sum(1 for ev in window if _is_end_tag_miss(ev))
    rate = round(misses / n, 4) if n > 0 else None

    retired = bool(prev_retired)
    transition = "none"
    if n >= eff_window and rate is not None:
        exact_rate = misses / n
        if not prev_retired and exact_rate < retire_below:
            retired = True
            transition = "retired"
        elif prev_retired and exact_rate > reinstate_above:
            retired = False
            transition = "reinstated"

    return {
        "retired": retired,
        "transition": transition,
        "window_size": eff_window,
        "trailing_turns": n,
        "trailing_end_misses": misses,
        "trailing_end_miss_rate": rate,
        "retire_below": retire_below,
        "reinstate_above": reinstate_above,
    }


def _resolve_known_emotion_labels(
    *,
    shelf_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
) -> set[str] | None:
    """Resolve the entity's known `emotions.md` labels without leaking live data in tests."""
    target_shelf: str | Path | None = shelf_dir
    if target_shelf is None and stats_dir is not None:
        candidate = Path(stats_dir).parent / "shelf"
        if (candidate / "emotions.md").is_file():
            target_shelf = candidate
        else:
            return None
    try:
        parsed = parse_emotions_shelf(shelf_dir=target_shelf)
    except Exception:
        return None
    if not parsed:
        return None
    return {str(k).strip().lower() for k in parsed.keys() if str(k).strip()}


def summarize_emotion_telemetry(
    *,
    stats_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    window_size: int = FORMAT_REMINDER_WINDOW_TURNS,
) -> dict[str, Any]:
    """Summarize outcome counts, source mix, miss rate, revision rate, and per-label distributions.

    Never collapses a mixed series into one unattributed rate: always returns
    explicit `source_mix`, `by_outcome`, `by_settled_label`, `by_inline_label`,
    `unknown_inline_labels`, `unknown_inline_label_count`, `end_tag_miss_rate`,
    trailing window stats, and `revision_rate_among_both_present`.
    """
    events = load_emotion_telemetry_events(stats_dir=stats_dir)
    by_outcome = {
        "both_present": 0,
        "end_only": 0,
        "start_only": 0,
        "neither": 0,
    }
    source_mix = {
        "inline": 0,
        "start_only": 0,
        "fallback": 0,
    }
    revised_count = 0
    start_present_count = 0
    end_present_count = 0
    end_errors: dict[str, int] = {}
    by_settled_raw: dict[str, int] = {}
    by_inline_raw: dict[str, int] = {}
    zero_adjustment_end_miss_count = 0
    forfeited_non_neutral_start_only_count = 0

    for ev in events:
        outcome = _normalize_outcome(ev)
        by_outcome[outcome] += 1
        src = _normalize_source(ev)
        source_mix[src] = source_mix.get(src, 0) + 1
        settled = str(ev.get("settled_emotion") or "").strip().lower()
        start_emo = str(ev.get("start_emotion") or ev.get("opened_emotion") or "").strip().lower()
        raw_adj = ev.get("applied_adjustment")
        if raw_adj is not None:
            try:
                eff_adj = float(raw_adj)
            except (TypeError, ValueError):
                eff_adj = infer_emotion_salience_adjustment(emotion_source=src, settled_emotion=settled)
        else:
            eff_adj = infer_emotion_salience_adjustment(emotion_source=src, settled_emotion=settled)
        if outcome in ("start_only", "neither") and eff_adj == 0.0:
            zero_adjustment_end_miss_count += 1
        if outcome == "start_only" and start_emo and start_emo != "neutral" and eff_adj == 0.0:
            forfeited_non_neutral_start_only_count += 1
        if settled:
            by_settled_raw[settled] = by_settled_raw.get(settled, 0) + 1
            if src == "inline":
                by_inline_raw[settled] = by_inline_raw.get(settled, 0) + 1
        if ev.get("revised"):
            revised_count += 1
        if start_emo:
            start_present_count += 1
        if outcome in ("both_present", "end_only"):
            end_present_count += 1
        eerr = str(ev.get("end_error") or ev.get("terminal_error") or "").strip()
        if eerr:
            end_errors[eerr] = end_errors.get(eerr, 0) + 1

    by_settled_label = dict(
        sorted(by_settled_raw.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    by_inline_label = dict(
        sorted(by_inline_raw.items(), key=lambda kv: (-kv[1], kv[0]))
    )
    known_labels = _resolve_known_emotion_labels(
        shelf_dir=shelf_dir,
        stats_dir=stats_dir,
    )
    unknown_inline_labels: dict[str, int] = {}
    if known_labels is not None:
        unknown_inline_labels = {
            lbl: cnt
            for lbl, cnt in by_inline_label.items()
            if lbl != "neutral" and lbl not in known_labels
        }
    unknown_inline_label_count = sum(unknown_inline_labels.values())

    total = len(events)
    end_misses = by_outcome["start_only"] + by_outcome["neither"]
    both_n = by_outcome["both_present"]

    trailing = events[-max(1, int(window_size)) :]
    trailing_n = len(trailing)
    trailing_misses = sum(1 for ev in trailing if _is_end_tag_miss(ev))

    return {
        "total_turns": total,
        "by_outcome": by_outcome,
        "source_mix": source_mix,
        "by_settled_label": by_settled_label,
        "by_inline_label": by_inline_label,
        "unknown_inline_labels": unknown_inline_labels,
        "unknown_inline_label_count": unknown_inline_label_count,
        "start_present_count": start_present_count,
        "end_present_count": end_present_count,
        "revised_count": revised_count,
        "end_errors": end_errors,
        "end_tag_miss_rate": round(end_misses / total, 4) if total else None,
        "both_present_rate": round(both_n / total, 4) if total else None,
        "start_only_rate": round(by_outcome["start_only"] / total, 4) if total else None,
        "neither_rate": round(by_outcome["neither"] / total, 4) if total else None,
        "revision_rate_among_both_present": (
            round(revised_count / both_n, 4) if both_n else None
        ),
        "trailing_window_size": max(1, int(window_size)),
        "trailing_turns": trailing_n,
        "trailing_end_misses": trailing_misses,
        "trailing_end_miss_rate": (
            round(trailing_misses / trailing_n, 4) if trailing_n else None
        ),
        "zero_adjustment_end_miss_count": zero_adjustment_end_miss_count,
        "forfeited_non_neutral_start_only_count": forfeited_non_neutral_start_only_count,
    }
