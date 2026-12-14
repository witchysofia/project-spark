"""Structured telemetry and runtime-inventory reporting for format failures, retries, and fallbacks (`sug_3adfb8c5b2fb`).

Records every parser rescue (`shadow_auto_closed`), pre-send assertion failure,
re-emit attempt, and fallback (fenced raw error fallback or emotion classifier fallback)
into `stats/format_failures.jsonl`.

Note on interpretation:
A nonzero fallback or format-failure count is diagnostic evidence of incomplete tag
discipline or missing parser coverage — never evidence of healthy steady-state operation.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import threading
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from companion.memory.stats import resolve_stats_dir

FORMAT_FAILURES_FILENAME = "format_failures.jsonl"
DEFAULT_RECENT_WINDOW = 20
DEFAULT_MAX_AGE_HOURS = 72
FORMAT_PROTOCOL_CUTOFF_DATE = "2026-12-13"
FORMAT_PROTOCOL_CUTOFF_UTC = dt.datetime(2026, 12, 13, 0, 0, 0, tzinfo=dt.timezone.utc)
FORMAT_PROTOCOL_TOOL = "tool_v1"
FORMAT_PROTOCOL_LEGACY = "legacy_tags"

_TOOL_V1_ONLY_REASONS: frozenset[str] = frozenset(
    {
        "turn_unclosed",
        "literal_control_markup",
        "typed_closing_block",
    }
)
_LEGACY_INLINE_ONLY_REASONS: frozenset[str] = frozenset(
    {
        "missing_emotion_tag",
        "malformed_emotion_tag",
        "missing_shadow_close",
        "start_tag_reclassified_as_body",
        "missing_opened_tag",
        "invalid_opened_tag",
        "shadow_auto_closed",
        "emotion_fallback",
        "emotion_start_only",
    }
)

_CONTROL_OPEN_OR_CLOSE_TAG_RE = re.compile(
    r"^\s*(?P<tok></?(?:turn_open|turn_close|shadow|emotion)\b[^>]*>|<(?:turn_open|turn_close)[\"']?\s*>)",
    re.IGNORECASE,
)
_BARE_OPENED_LINE_RE = re.compile(r"^\s*opened\s*:\s*[a-z0-9_-]+\s*$", re.IGNORECASE)
_CLOSING_FIELD_LINE_RE = re.compile(
    r"^\s*(?P<field>closing_label|closing_reason|note_reflective)\s*(?::|=)",
    re.IGNORECASE,
)
_OPENING_FIELD_LINE_RE = re.compile(
    r"^\s*(?P<field>opening_label|opening_reason|note_prospective)\s*(?::|=)",
    re.IGNORECASE,
)
_TRAILING_CONTROL_CLOSE_TAG_RE = re.compile(
    r"</(?:turn_close|turn_open|shadow|emotion)\s*>\s*$",
    re.IGNORECASE,
)
_FENCE_TOGGLE_RE = re.compile(r"^\s*(?:```|~~~)")

_FORMAT_FAILURE_LOCK = threading.Lock()


def _normalize_control_token_label(raw_tok: str) -> str:
    s = str(raw_tok or "").strip().lower()
    if s.startswith("</"):
        inner = re.sub(r"[^a-z0-9_]", "", s[2:].split()[0] if s[2:].split() else "")
        return f"</{inner}>" if inner else s
    if s.startswith("<"):
        inner = re.sub(r"[^a-z0-9_]", "", s[1:].split()[0] if s[1:].split() else "")
        return f"<{inner}>" if inner else s
    return s


def detect_literal_control_markup(visible_reply: str) -> dict[str, Any]:
    """Scan visible prose for hand-typed control tokens or typed closing blocks (`sug_16b7ac7c4ead`, `sug_87744c21af49`).

    Ignores fenced code blocks and mid-sentence prose mentions (e.g. `` `<turn_close>` ``).
    Returns normalized token names and 1-based line indices only — NEVER includes reply prose.
    """
    text = str(visible_reply or "")
    if not text.strip():
        return {
            "detected": False,
            "has_typed_closing_block": False,
            "matched_tokens": [],
            "line_indices": [],
            "span_line_indices": [],
        }

    lines = text.splitlines()
    in_fence = False
    open_block_tag: str | None = None
    matched_tokens: list[str] = []
    line_indices: list[int] = []
    span_indices: set[int] = set()
    has_typed_closing_block = False

    def _record_line(idx1: int, tok: str, *, is_closing: bool = False) -> None:
        nonlocal has_typed_closing_block
        if tok and tok not in matched_tokens:
            matched_tokens.append(tok)
        if idx1 not in line_indices:
            line_indices.append(idx1)
        span_indices.add(idx1)
        if is_closing:
            has_typed_closing_block = True

    closing_field_lines: list[tuple[int, str]] = []

    for idx0, raw_line in enumerate(lines):
        idx1 = idx0 + 1
        stripped = raw_line.strip()

        if _FENCE_TOGGLE_RE.match(raw_line):
            in_fence = not in_fence
            open_block_tag = None
            continue
        if in_fence:
            continue

        m_tag = _CONTROL_OPEN_OR_CLOSE_TAG_RE.match(raw_line)
        if m_tag:
            tok_norm = _normalize_control_token_label(m_tag.group("tok"))
            is_close_tok = "turn_close" in tok_norm
            _record_line(idx1, tok_norm, is_closing=is_close_tok)
            if tok_norm in ("<turn_close>", "<turn_open>") and not _TRAILING_CONTROL_CLOSE_TAG_RE.search(stripped):
                open_block_tag = tok_norm.strip("<>")
            elif tok_norm in ("</turn_close>", "</turn_open>"):
                open_block_tag = None
            continue

        if _BARE_OPENED_LINE_RE.match(raw_line):
            _record_line(idx1, "opened:")
            continue

        m_cf = _CLOSING_FIELD_LINE_RE.match(raw_line)
        if m_cf:
            field_tok = f"{m_cf.group('field').lower()}:"
            closing_field_lines.append((idx1, field_tok))
            if open_block_tag == "turn_close" or _TRAILING_CONTROL_CLOSE_TAG_RE.search(stripped):
                _record_line(idx1, field_tok, is_closing=True)
                if _TRAILING_CONTROL_CLOSE_TAG_RE.search(stripped):
                    _record_line(idx1, "</turn_close>", is_closing=True)
                    open_block_tag = None
            continue

        m_of = _OPENING_FIELD_LINE_RE.match(raw_line)
        if m_of and (open_block_tag == "turn_open" or _TRAILING_CONTROL_CLOSE_TAG_RE.search(stripped)):
            field_tok = f"{m_of.group('field').lower()}:"
            _record_line(idx1, field_tok)
            if _TRAILING_CONTROL_CLOSE_TAG_RE.search(stripped):
                open_block_tag = None
            continue

        if open_block_tag is not None:
            if not stripped:
                # Blank line breaks an unclosed pseudo-block so normal prose isn't swallowed.
                open_block_tag = None
            elif _TRAILING_CONTROL_CLOSE_TAG_RE.search(stripped):
                span_indices.add(idx1)
                _record_line(
                    idx1,
                    f"</{open_block_tag}>",
                    is_closing=(open_block_tag == "turn_close"),
                )
                open_block_tag = None
            else:
                # Continuation line inside an explicit `<turn_close>` / `<turn_open>` block.
                span_indices.add(idx1)

    # Detect a bare trailing run of >= 2 `closing_label:` / `closing_reason:` / `note_reflective:` lines
    # even when the model omitted `<turn_close>` / `</turn_close>` tags.
    if len(closing_field_lines) >= 2:
        last_nonempty_idx = 0
        for i in range(len(lines), 0, -1):
            if lines[i - 1].strip():
                last_nonempty_idx = i
                break
        trailing_run: list[tuple[int, str]] = []
        expected = last_nonempty_idx
        for ln_no, ftok in reversed(closing_field_lines):
            if ln_no == expected or (trailing_run and ln_no == trailing_run[-1][0] - 1):
                trailing_run.append((ln_no, ftok))
                expected = ln_no - 1
            elif not trailing_run and ln_no in span_indices:
                trailing_run.append((ln_no, ftok))
                expected = ln_no - 1
        if len(trailing_run) >= 2:
            for ln_no, ftok in reversed(trailing_run):
                _record_line(ln_no, ftok, is_closing=True)

    line_indices.sort()
    sorted_span = sorted(span_indices)
    return {
        "detected": bool(line_indices),
        "has_typed_closing_block": bool(has_typed_closing_block),
        "matched_tokens": matched_tokens,
        "line_indices": line_indices,
        "span_line_indices": sorted_span,
    }


def strip_literal_control_markup_for_display(visible_reply: str) -> tuple[str, dict[str, Any]]:
    """Strip detected literal control markup / typed closing blocks for display or history rehydration.

    Never mutates `turns.sqlite` (which remains verbatim). If stripping would remove every
    non-whitespace character, returns the original text unchanged to avoid rendering an empty bubble.
    """
    text = str(visible_reply or "")
    det = detect_literal_control_markup(text)
    if not det["detected"]:
        return text, det
    drop_set = set(det["span_line_indices"])
    kept = [ln for idx1, ln in enumerate(text.splitlines(), 1) if idx1 not in drop_set]
    cleaned = "\n".join(kept).strip()
    if not cleaned:
        return text, det
    return cleaned, det


def infer_format_protocol_era(ev: Mapping[str, Any]) -> str:
    """Classify a `format_failures.jsonl` record as `'tool_v1'` or `'legacy_tags'`."""
    explicit = str(ev.get("format_protocol") or "").strip().lower()
    if explicit in (FORMAT_PROTOCOL_TOOL, FORMAT_PROTOCOL_LEGACY):
        return explicit
    reason = str(ev.get("primary_reason") or "").strip().lower()
    assertions = {str(a).strip().lower() for a in (ev.get("failed_assertions") or []) if str(a).strip()}
    all_reasons = assertions | ({reason} if reason else set())
    if all_reasons & _TOOL_V1_ONLY_REASONS:
        return FORMAT_PROTOCOL_TOOL
    if all_reasons & _LEGACY_INLINE_ONLY_REASONS:
        return FORMAT_PROTOCOL_LEGACY
    ev_dt = _parse_iso_utc(ev.get("timestamp_utc"))
    if ev_dt is not None and ev_dt < FORMAT_PROTOCOL_CUTOFF_UTC:
        return FORMAT_PROTOCOL_LEGACY
    return FORMAT_PROTOCOL_TOOL if ev_dt is not None else FORMAT_PROTOCOL_LEGACY


def resolve_format_failures_path(stats_dir: str | Path | None = None) -> Path:
    return resolve_stats_dir(stats_dir) / FORMAT_FAILURES_FILENAME


def record_format_failure_event(
    *,
    turn_id: str,
    session_id: str,
    chip_id: str,
    model: str,
    failed_assertions: Sequence[str],
    primary_reason: str,
    reemit_attempted: bool,
    reemit_succeeded: bool,
    fallback_used: bool,
    rescued_by_parser: bool = False,
    discarded_draft_chars: int = 0,
    raw_output_chars: int = 0,
    opened_line_reclassified_chars: int = 0,
    status_after: str = "done",
    format_protocol: str | None = None,
    matched_tokens: Sequence[str] | None = None,
    line_indices: Sequence[int] | None = None,
    stats_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append one structured format failure / retry / fallback record to `format_failures.jsonl`."""
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)

    clean_assertions = [str(a).strip() for a in failed_assertions if str(a).strip()]
    clean_reason = str(primary_reason or (clean_assertions[0] if clean_assertions else "unknown")).strip()
    clean_proto = str(format_protocol or "").strip().lower()
    if clean_proto not in (FORMAT_PROTOCOL_TOOL, FORMAT_PROTOCOL_LEGACY):
        clean_proto = infer_format_protocol_era(
            {
                "primary_reason": clean_reason,
                "failed_assertions": clean_assertions,
                "timestamp_utc": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )

    record: dict[str, Any] = {
        "timestamp_utc": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "turn_id": str(turn_id),
        "session_id": str(session_id),
        "chip_id": str(chip_id),
        "model": str(model),
        "format_protocol": clean_proto,
        "failed_assertions": clean_assertions,
        "primary_reason": clean_reason,
        "reemit_attempted": bool(reemit_attempted),
        "reemit_succeeded": bool(reemit_succeeded),
        "fallback_used": bool(fallback_used),
        "rescued_by_parser": bool(rescued_by_parser),
        "discarded_draft_chars": max(0, int(discarded_draft_chars or 0)),
        "raw_output_chars": max(0, int(raw_output_chars or 0)),
        "opened_line_reclassified_chars": max(0, int(opened_line_reclassified_chars or 0)),
        "status_after": str(status_after or "done"),
        "diagnostic_note": (
            "logged format events include rescued/re-emitted turns; "
            "nonzero fallback_used count signals an unrecovered failure"
        ),
    }
    if matched_tokens:
        clean_toks = [str(t).strip() for t in matched_tokens if str(t).strip()]
        if clean_toks:
            record["matched_tokens"] = clean_toks
    if line_indices:
        clean_lines = [int(i) for i in line_indices if int(i) > 0]
        if clean_lines:
            record["line_indices"] = clean_lines

    log_path = resolve_format_failures_path(stats_dir)
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _FORMAT_FAILURE_LOCK:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("a", encoding="utf-8") as fh:
            fh.write(line)
    return record


def load_format_failure_events(
    *,
    stats_dir: str | Path | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    log_path = resolve_format_failures_path(stats_dir)
    if not log_path.is_file():
        return []
    events: list[dict[str, Any]] = []
    for raw in log_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line:
            continue
        try:
            item = json.loads(line)
        except ValueError:
            continue
        if isinstance(item, dict):
            events.append(item)
    if limit is not None and limit > 0:
        return events[-int(limit) :]
    return events


def _parse_iso_utc(raw_ts: Any) -> dt.datetime | None:
    s = str(raw_ts or "").strip()
    if not s:
        return None
    if s.endswith("Z"):
        s = s[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(s)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def summarize_recent_format_failures(
    *,
    stats_dir: str | Path | None = None,
    window: int = DEFAULT_RECENT_WINDOW,
    max_age_hours: int = DEFAULT_MAX_AGE_HOURS,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Summarize recent format failures / rescues / fallbacks for Runtime Inventory."""
    ref_now = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=dt.timezone.utc)
    else:
        ref_now = ref_now.astimezone(dt.timezone.utc)

    cutoff = ref_now - dt.timedelta(hours=max(1, int(max_age_hours)))
    all_events = load_format_failure_events(stats_dir=stats_dir, limit=max(1, int(window)))
    recent: list[dict[str, Any]] = []
    for ev in all_events:
        ev_dt = _parse_iso_utc(ev.get("timestamp_utc"))
        if ev_dt is None or ev_dt >= cutoff:
            recent.append(ev)

    if not recent:
        return {
            "recent_count": 0,
            "logged_count": 0,
            "fallback_count": 0,
            "rescued_count": 0,
            "reemit_count": 0,
            "last_turn_id": "",
            "last_reason": "",
            "last_timestamp_utc": "",
            "inventory_line": "format_failures_recent: 0 (logged=0; fallbacks=0; rescued=0)",
        }

    fallback_count = sum(1 for ev in recent if ev.get("fallback_used"))
    rescued_count = sum(1 for ev in recent if ev.get("rescued_by_parser"))
    reemit_count = sum(1 for ev in recent if ev.get("reemit_attempted"))
    last = recent[-1]
    last_turn = str(last.get("turn_id") or "")
    last_reason = str(last.get("primary_reason") or "format_error")
    last_assertions = [
        str(a).strip() for a in (last.get("failed_assertions") or []) if str(a).strip()
    ]
    extra_assertions = [a for a in last_assertions if a != last_reason]
    extra_marker = f" (+{len(extra_assertions)})" if extra_assertions else ""
    short_turn = last_turn[:8] if last_turn else "unknown"
    line = (
        f"format_failures_recent: {len(recent)} "
        f"(last {short_turn}, {last_reason}{extra_marker}; "
        f"logged={len(recent)}; fallbacks={fallback_count}; rescued={rescued_count})"
    )
    by_era_recent = {FORMAT_PROTOCOL_TOOL: 0, FORMAT_PROTOCOL_LEGACY: 0}
    for ev in recent:
        era = infer_format_protocol_era(ev)
        by_era_recent[era] = by_era_recent.get(era, 0) + 1
    return {
        "recent_count": len(recent),
        "logged_count": len(recent),
        "fallback_count": fallback_count,
        "rescued_count": rescued_count,
        "reemit_count": reemit_count,
        "by_era": by_era_recent,
        "last_turn_id": last_turn,
        "last_reason": last_reason,
        "last_protocol_era": infer_format_protocol_era(last),
        "last_timestamp_utc": str(last.get("timestamp_utc") or ""),
        "inventory_line": line,
    }


def find_format_failure_for_turn(
    turn_id: str,
    *,
    format_protocol: str | None = None,
    stats_dir: str | Path | None = None,
    lookback: int = 50,
) -> dict[str, Any] | None:
    """Return a concise in-band notice dict if `turn_id` logged a format failure, else None."""
    target = str(turn_id or "").strip()
    if not target:
        return None
    recent = load_format_failure_events(stats_dir=stats_dir, limit=max(1, int(lookback)))
    match: dict[str, Any] | None = None
    for ev in reversed(recent):
        if str(ev.get("turn_id") or "").strip() == target:
            match = ev
            break
    if match is None:
        return None

    ts_utc = str(match.get("timestamp_utc") or "")
    reason = str(match.get("primary_reason") or "format_error").strip()
    assertions = [str(a) for a in (match.get("failed_assertions") or []) if str(a).strip()]
    rescued = bool(match.get("rescued_by_parser", False))
    fallback = bool(match.get("fallback_used", False))
    reemit_tried = bool(match.get("reemit_attempted", False))
    reemit_ok = bool(match.get("reemit_succeeded", False))
    event_era = infer_format_protocol_era(match)
    active_proto = str(format_protocol or "").strip().lower()
    if active_proto not in (FORMAT_PROTOCOL_TOOL, FORMAT_PROTOCOL_LEGACY):
        active_proto = event_era
    assert_str = ",".join(assertions) if assertions else reason
    notice_line = (
        f"prev_turn_format_notice: your last reply ({target[:8]} at {ts_utc or 'unknown'}) "
        f"recorded {reason} (protocol={event_era}; assertions={assert_str}; "
        f"rescued_by_parser={'true' if rescued else 'false'}; "
        f"fallback_used={'true' if fallback else 'false'}; "
        f"reemit_attempted={'true' if reemit_tried else 'false'}; entity-scoped)"
    )
    assertion_set = set(assertions) | {reason}
    action_hints: list[str] = []
    if active_proto == FORMAT_PROTOCOL_TOOL:
        if "literal_control_markup" in assertion_set or "typed_closing_block" in assertion_set:
            action_hints.append(
                "do not type control markup or closing fields in visible text; put your emotion and note only in the `turn_close` tool call"
            )
        if "turn_unclosed" in assertion_set:
            action_hints.append(
                "call `turn_close` alone at the end of your reply to record your closing emotion and reflective note"
            )
        if not action_hints:
            action_hints.append(
                "record your emotion and note via `turn_open` and `turn_close` tool calls and keep visible text free of control markup"
            )
    else:
        if "missing_emotion_tag" in assertion_set or "malformed_emotion_tag" in assertion_set:
            action_hints.append(
                "close this turn with `<emotion>label | brief reason</emotion>` on the final line"
            )
        if "missing_shadow_close" in assertion_set or "start_tag_reclassified_as_body" in assertion_set:
            action_hints.append(
                "close `</shadow>` BEFORE `opened: <slug>` and put `opened: <slug>` on its own line"
            )
        if "missing_opened_tag" in assertion_set or "invalid_opened_tag" in assertion_set:
            action_hints.append("emit `opened: <allowed_slug>` on its own line right after `</shadow>`")
        if not action_hints:
            action_hints.append(
                f"satisfy all turn-format assertions cleanly on this turn (prior issue: {assert_str})"
            )
    instruction_line = (
        f"Previous turn ({target[:8]} at {ts_utc or 'unknown'}) missed format ({assert_str}): "
        + "; ".join(action_hints)
        + "."
    )
    return {
        "turn_id": target,
        "timestamp_utc": ts_utc,
        "format_protocol": active_proto,
        "event_protocol_era": event_era,
        "primary_reason": reason,
        "failed_assertions": assertions,
        "rescued_by_parser": rescued,
        "fallback_used": fallback,
        "reemit_attempted": reemit_tried,
        "reemit_succeeded": reemit_ok,
        "notice_line": notice_line,
        "instruction_line": instruction_line,
    }


def summarize_format_failures_for_tool(
    *,
    stats_dir: str | Path | None = None,
    recent_limit: int = 10,
    max_age_hours: int = DEFAULT_MAX_AGE_HOURS,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Summarize entity-scoped `format_failures.jsonl` for `read_telemetry_summary(stream='format')`."""
    all_events = load_format_failure_events(stats_dir=stats_dir)
    ref_now = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ref_now.tzinfo is None:
        ref_now = ref_now.replace(tzinfo=dt.timezone.utc)
    else:
        ref_now = ref_now.astimezone(dt.timezone.utc)
    cutoff = ref_now - dt.timedelta(hours=max(1, int(max_age_hours)))

    by_reason: dict[str, int] = {}
    by_assertion: dict[str, int] = {}
    by_era: dict[str, dict[str, Any]] = {
        FORMAT_PROTOCOL_TOOL: {
            "total_events": 0,
            "recent_72h_count": 0,
            "fallback_count": 0,
            "rescued_by_parser_count": 0,
            "by_primary_reason": {},
        },
        FORMAT_PROTOCOL_LEGACY: {
            "total_events": 0,
            "recent_72h_count": 0,
            "fallback_count": 0,
            "rescued_by_parser_count": 0,
            "by_primary_reason": {},
        },
    }
    recent_72h = 0
    fallback_total = 0
    rescued_total = 0
    reemit_attempted_total = 0
    for ev in all_events:
        era = infer_format_protocol_era(ev)
        era_bucket = by_era[era]
        reason = str(ev.get("primary_reason") or "unknown")
        by_reason[reason] = by_reason.get(reason, 0) + 1
        era_bucket["total_events"] += 1
        era_reasons = era_bucket["by_primary_reason"]
        era_reasons[reason] = era_reasons.get(reason, 0) + 1
        seen_in_ev: set[str] = set()
        for a in ev.get("failed_assertions") or []:
            clean_a = str(a).strip()
            if clean_a and clean_a not in seen_in_ev:
                seen_in_ev.add(clean_a)
                by_assertion[clean_a] = by_assertion.get(clean_a, 0) + 1
        if ev.get("fallback_used"):
            fallback_total += 1
            era_bucket["fallback_count"] += 1
        if ev.get("rescued_by_parser"):
            rescued_total += 1
            era_bucket["rescued_by_parser_count"] += 1
        if ev.get("reemit_attempted"):
            reemit_attempted_total += 1
        ev_dt = _parse_iso_utc(ev.get("timestamp_utc"))
        if ev_dt is None or ev_dt >= cutoff:
            recent_72h += 1
            era_bucket["recent_72h_count"] += 1

    limit = max(1, min(50, int(recent_limit or 10)))
    recent_rows: list[dict[str, Any]] = []
    for ev in all_events[-limit:]:
        era = infer_format_protocol_era(ev)
        row: dict[str, Any] = {
            "timestamp_utc": str(ev.get("timestamp_utc") or ""),
            "turn_id": str(ev.get("turn_id") or ""),
            "session_id": str(ev.get("session_id") or ""),
            "chip_id": str(ev.get("chip_id") or ""),
            "model": str(ev.get("model") or ""),
            "format_protocol": era,
            "is_legacy_era": era == FORMAT_PROTOCOL_LEGACY,
            "primary_reason": str(ev.get("primary_reason") or ""),
            "failed_assertions": list(ev.get("failed_assertions") or []),
            "rescued_by_parser": bool(ev.get("rescued_by_parser", False)),
            "fallback_used": bool(ev.get("fallback_used", False)),
            "reemit_attempted": bool(ev.get("reemit_attempted", False)),
            "reemit_succeeded": bool(ev.get("reemit_succeeded", False)),
            "opened_line_reclassified_chars": max(0, int(ev.get("opened_line_reclassified_chars") or 0)),
            "status_after": str(ev.get("status_after") or "done"),
        }
        if ev.get("matched_tokens"):
            row["matched_tokens"] = list(ev.get("matched_tokens") or [])
        if ev.get("line_indices"):
            row["line_indices"] = list(ev.get("line_indices") or [])
        recent_rows.append(row)
    return {
        "ok": True,
        "evidence": "MEASURED",
        "stream": "format",
        "entity_scoped": True,
        "cutoff_date": FORMAT_PROTOCOL_CUTOFF_DATE,
        "summary": {
            "total_events": len(all_events),
            "recent_72h_count": recent_72h,
            "fallback_count": fallback_total,
            "rescued_by_parser_count": rescued_total,
            "reemit_attempted_count": reemit_attempted_total,
            "by_primary_reason": by_reason,
            "by_assertion": by_assertion,
            "by_era": by_era,
        },
        "recent": recent_rows,
        "recent_returned": len(recent_rows),
    }
