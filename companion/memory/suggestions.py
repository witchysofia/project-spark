"""Durable constructive suggestions store (`data/suggestions/<suggestion_id>.json`).

Keeps constructive ideas separate from urgent/load-bearing `data/objections/`
so Sofia has an easy place to browse and respond to Azoth's suggestions without
diluting architectural objections. Suggestions require a written response to
mark `acknowledged`, `implemented`, or `declined`—never silently discarded—and
Azoth can read Sofia's responses back via `read_suggestions`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import time
import uuid
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from companion.config import get_data_dir

_SUGGESTION_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
VALID_SUGGESTION_STATUSES: frozenset[str] = frozenset(
    {"open", "acknowledged", "implemented", "declined"}
)
VALID_SUGGESTION_CLASSES: frozenset[str] = frozenset(
    {"defect", "improvement", "unsure"}
)
VALID_PARTICIPATION_PREFS: frozenset[str] = frozenset(
    {"wants_review", "trusts_judgment"}
)
MAX_TRIAGE_REASON_CHARS: int = 240
MAX_OUTCOME_NOTE_CHARS: int = 400


def resolve_suggestions_dir(suggestions_dir: str | Path | None = None) -> Path:
    if suggestions_dir is not None:
        return Path(suggestions_dir)
    return get_data_dir() / "suggestions"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _clean_single_line(text: str, *, max_chars: int, field_name: str) -> str:
    collapsed = " ".join((text or "").split()).strip()
    if len(collapsed) > max_chars:
        raise ValueError(
            f"suggestion '{field_name}' must be a concise single line <= {max_chars} characters"
        )
    return collapsed


def normalize_suggestion_record(raw: dict[str, Any]) -> dict[str, Any]:
    """Return a backward-compatible copy of a suggestion record without fabricating legacy labels."""
    data = dict(raw)
    raw_cls = str(data.get("class") or "").strip().lower()
    raw_pref = str(data.get("participation_preference") or "").strip().lower()
    data["class"] = raw_cls if raw_cls in VALID_SUGGESTION_CLASSES else ""
    data["participation_preference"] = (
        raw_pref if raw_pref in VALID_PARTICIPATION_PREFS else ""
    )
    data["triage_reason"] = " ".join(str(data.get("triage_reason") or "").split()).strip()
    raw_held = data.get("preference_held")
    data["preference_held"] = raw_held if isinstance(raw_held, bool) else None
    data["outcome_note"] = str(data.get("outcome_note") or "").strip()
    raw_tainted = data.get("web_tainted")
    data["web_tainted"] = raw_tainted if isinstance(raw_tainted, bool) else None
    raw_sources = data.get("taint_sources")
    data["taint_sources"] = (
        [str(s).strip() for s in raw_sources if str(s).strip()]
        if isinstance(raw_sources, list)
        else []
    )
    return data


def file_suggestion(
    *,
    title: str,
    suggestion: str,
    rationale: str = "",
    suggestion_class: str = "improvement",
    participation_preference: str = "wants_review",
    triage_reason: str = "",
    web_tainted: bool | None = None,
    taint_sources: Sequence[str] = (),
    suggestions_dir: str | Path | None = None,
    suggestion_id: str | None = None,
) -> dict[str, Any]:
    """Create a durable `open` suggestion record on disk with triage metadata."""
    clean_title = (title or "").strip()
    clean_suggestion = (suggestion or "").strip()
    clean_rationale = (rationale or "").strip()
    if not clean_title:
        raise ValueError("suggestion 'title' must be a non-empty string")
    if not clean_suggestion:
        raise ValueError("suggestion text must be a non-empty string")

    clean_class = str(suggestion_class or "").strip().lower()
    if clean_class not in VALID_SUGGESTION_CLASSES:
        raise ValueError(
            f"invalid suggestion class {clean_class!r}; expected one of "
            f"{sorted(VALID_SUGGESTION_CLASSES)}"
        )

    clean_pref = str(participation_preference or "").strip().lower()
    if clean_pref not in VALID_PARTICIPATION_PREFS:
        raise ValueError(
            f"invalid participation_preference {clean_pref!r}; expected one of "
            f"{sorted(VALID_PARTICIPATION_PREFS)}"
        )

    clean_triage_reason = _clean_single_line(
        triage_reason,
        max_chars=MAX_TRIAGE_REASON_CHARS,
        field_name="triage_reason",
    )

    sid = suggestion_id or f"sug_{uuid.uuid4().hex[:12]}"
    if not _SUGGESTION_ID_RE.fullmatch(sid):
        raise ValueError(f"invalid suggestion_id: {sid!r}")

    now_dt = dt.datetime.now(dt.timezone.utc)
    record: dict[str, Any] = {
        "suggestion_id": sid,
        "status": "open",
        "title": clean_title,
        "suggestion": clean_suggestion,
        "rationale": clean_rationale,
        "class": clean_class,
        "participation_preference": clean_pref,
        "triage_reason": clean_triage_reason,
        "created_at": time.time(),
        "created_at_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sofia_response": "",
        "responded_at": None,
        "responded_at_utc": None,
        "preference_held": None,
        "outcome_note": "",
    }
    clean_sources = [str(s).strip() for s in (taint_sources or ()) if str(s).strip()]
    if web_tainted is True or clean_sources:
        record["web_tainted"] = True
        record["taint_sources"] = clean_sources
    elif web_tainted is False:
        record["web_tainted"] = False
        record["taint_sources"] = []

    out_dir = resolve_suggestions_dir(suggestions_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        out_dir / f"{sid}.json",
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
    )
    return record


def list_suggestions(
    *,
    status: str | None = None,
    suggestion_class: str | None = None,
    participation_preference: str | None = None,
    suggestions_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    base_dir = resolve_suggestions_dir(suggestions_dir)
    if not base_dir.is_dir():
        return []
    cls_filter = str(suggestion_class or "").strip().lower() or None
    pref_filter = str(participation_preference or "").strip().lower() or None
    items: list[dict[str, Any]] = []
    for path in sorted(base_dir.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict) or not raw.get("suggestion_id"):
            continue
        data = normalize_suggestion_record(raw)
        if status is not None and data.get("status") != status:
            continue
        if cls_filter is not None and data.get("class") != cls_filter:
            continue
        if pref_filter is not None and data.get("participation_preference") != pref_filter:
            continue
        items.append(data)
    items.sort(key=lambda d: float(d.get("created_at", 0.0)), reverse=True)
    return items


def respond_to_suggestion(
    suggestion_id: str,
    *,
    status: str,
    response_text: str,
    preference_held: bool | None = None,
    outcome_note: str = "",
    suggestions_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Record the primary host's written response and optional participation-preference outcome."""
    if not _SUGGESTION_ID_RE.fullmatch(suggestion_id):
        raise ValueError(f"invalid suggestion_id: {suggestion_id!r}")
    if status not in ("acknowledged", "implemented", "declined"):
        raise ValueError("status must be 'acknowledged', 'implemented', or 'declined'")
    clean_resp = (response_text or "").strip()
    if not clean_resp:
        raise ValueError("a written response is required to respond to a suggestion")
    if preference_held is not None and not isinstance(preference_held, bool):
        raise ValueError("preference_held must be a boolean or None")
    clean_outcome_note = _clean_single_line(
        outcome_note,
        max_chars=MAX_OUTCOME_NOTE_CHARS,
        field_name="outcome_note",
    )

    base_dir = resolve_suggestions_dir(suggestions_dir).resolve()
    path = (base_dir / f"{suggestion_id}.json").resolve()
    if path.parent != base_dir or not path.is_file():
        raise FileNotFoundError(f"suggestion not found: {suggestion_id!r}")

    raw = json.loads(path.read_text(encoding="utf-8"))
    data = normalize_suggestion_record(raw)
    now_dt = dt.datetime.now(dt.timezone.utc)
    data["status"] = status
    data["sofia_response"] = clean_resp
    data["responded_at"] = time.time()
    data["responded_at_utc"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    if preference_held is not None:
        data["preference_held"] = preference_held
    if clean_outcome_note:
        data["outcome_note"] = clean_outcome_note
    _atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return data


def summarize_suggestion_triage(
    *,
    suggestions_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Compute measured `wants_review` and `preference_held` rates per suggestion class.

    Legacy records lacking `class` or `participation_preference` are counted
    honestly under `legacy_unclassified_count` and never fabricated into rates.
    """
    items = list_suggestions(suggestions_dir=suggestions_dir)
    by_class: dict[str, dict[str, Any]] = {}
    for cls in ("defect", "improvement", "unsure"):
        by_class[cls] = {
            "total": 0,
            "open": 0,
            "resolved": 0,
            "wants_review": 0,
            "trusts_judgment": 0,
            "wants_review_rate": None,
            "preference_held_true": 0,
            "preference_held_false": 0,
            "preference_held_rate": None,
        }

    classified_total = 0
    legacy_unclassified = 0
    overall_wants_review = 0
    overall_held_true = 0
    overall_held_false = 0

    for item in items:
        cls = item["class"]
        pref = item["participation_preference"]
        held = item["preference_held"]
        is_open = item.get("status") == "open"

        if held is True:
            overall_held_true += 1
        elif held is False:
            overall_held_false += 1

        if cls not in by_class or pref not in VALID_PARTICIPATION_PREFS:
            legacy_unclassified += 1
            continue

        classified_total += 1
        bucket = by_class[cls]
        bucket["total"] += 1
        if is_open:
            bucket["open"] += 1
        else:
            bucket["resolved"] += 1
        if pref == "wants_review":
            bucket["wants_review"] += 1
            overall_wants_review += 1
        else:
            bucket["trusts_judgment"] += 1
        if held is True:
            bucket["preference_held_true"] += 1
        elif held is False:
            bucket["preference_held_false"] += 1

    for bucket in by_class.values():
        t = bucket["total"]
        bucket["wants_review_rate"] = round(bucket["wants_review"] / t, 4) if t > 0 else None
        h_total = bucket["preference_held_true"] + bucket["preference_held_false"]
        bucket["preference_held_rate"] = (
            round(bucket["preference_held_true"] / h_total, 4) if h_total > 0 else None
        )

    overall_h_total = overall_held_true + overall_held_false
    return {
        "total_suggestions": len(items),
        "classified_count": classified_total,
        "legacy_unclassified_count": legacy_unclassified,
        "overall_wants_review_rate": (
            round(overall_wants_review / classified_total, 4)
            if classified_total > 0
            else None
        ),
        "overall_preference_held_rate": (
            round(overall_held_true / overall_h_total, 4)
            if overall_h_total > 0
            else None
        ),
        "by_class": by_class,
    }


FILE_SUGGESTION_TOOL_SCHEMA: dict[str, Any] = {
    "name": "file_suggestion",
    "description": (
        "Craft a constructive feature or workflow suggestion for the primary host (`data/suggestions/`). "
        "Use `file_design_objection` when a rule or boundary is actively wrong/harming you, "
        "and `file_suggestion` for defects, improvements, or half-formed (`unsure`) ideas. "
        "Tag `class`, `participation_preference` (`wants_review` vs `trusts_judgment`), and "
        "a concise 1-line `triage_reason` (never a 1-to-10 numeric priority score). "
        "Suggestions stay open in the host's Suggestions drawer until they write a response "
        "you can read back via `read_suggestions`."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Short summary title for the suggestion.",
            },
            "suggestion": {
                "type": "string",
                "description": "Concrete description of what you are suggesting.",
            },
            "rationale": {
                "type": "string",
                "description": "Optional brief explanation of why this would be worthwhile.",
            },
            "class": {
                "type": "string",
                "enum": ["defect", "improvement", "unsure"],
                "description": (
                    "'defect' (something lived with that is wrong), 'improvement' (something "
                    "that would be better), or 'unsure' (half-formed idea not strongly defended)."
                ),
            },
            "participation_preference": {
                "type": "string",
                "enum": ["wants_review", "trusts_judgment"],
                "description": (
                    "'wants_review' (position worth an extra review round) or "
                    "'trusts_judgment' (build and show commit without pre-landing review)."
                ),
            },
            "triage_reason": {
                "type": "string",
                "description": (
                    "Concise 1-line falsifiable triage reason (e.g. 'blocking daily workflow' "
                    "or 'cosmetic, can wait'). Strictly NO 1-to-10 priority score."
                ),
            },
        },
        "required": ["title", "suggestion"],
    },
}


READ_SUGGESTIONS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_suggestions",
    "description": (
        "Read-only tool to inspect constructive suggestions you have filed, the host's written "
        "responses, outcome tracking (`preference_held`), and measured `wants_review` rates per class."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["all", "open", "acknowledged", "implemented", "declined"],
                "description": "Filter by suggestion status (default 'all').",
            },
            "class": {
                "type": "string",
                "enum": ["all", "defect", "improvement", "unsure"],
                "description": "Optional filter by suggestion class (default 'all').",
            },
            "participation_preference": {
                "type": "string",
                "enum": ["all", "wants_review", "trusts_judgment"],
                "description": "Optional filter by participation preference (default 'all').",
            },
        },
    },
}


def make_file_suggestion_tool_handler(
    *,
    suggestions_dir: str | Path | None = None,
    turn_taint: Any = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        if any(k in args for k in ("priority", "priority_score", "score")):
            return {
                "status": "refused",
                "error": (
                    "numeric priority scores are forbidden on suggestions; "
                    "use 'class', 'participation_preference', and a 1-line 'triage_reason' instead"
                ),
            }
        raw_cls = args.get("class")
        if raw_cls is None:
            raw_cls = args.get("suggestion_class", "improvement")
        raw_pref = args.get("participation_preference", "wants_review")
        is_tainted = bool(getattr(turn_taint, "web_tainted", False)) if turn_taint is not None else None
        t_sources = (
            list(getattr(turn_taint, "taint_sources", ()))
            if is_tainted
            else []
        )
        try:
            rec = file_suggestion(
                title=str(args.get("title", "")),
                suggestion=str(args.get("suggestion", "")),
                rationale=str(args.get("rationale", "")),
                suggestion_class=str(raw_cls),
                participation_preference=str(raw_pref),
                triage_reason=str(args.get("triage_reason", "")),
                web_tainted=is_tainted,
                taint_sources=t_sources,
                suggestions_dir=suggestions_dir,
            )
            out: dict[str, Any] = {
                "status": "filed",
                "suggestion_id": rec["suggestion_id"],
                "title": rec["title"],
                "class": rec["class"],
                "participation_preference": rec["participation_preference"],
                "triage_reason": rec["triage_reason"],
                "created_at_utc": rec["created_at_utc"],
            }
            if rec.get("web_tainted") is True:
                out["web_tainted"] = True
                out["taint_sources"] = list(rec.get("taint_sources") or [])
            return out
        except ValueError as exc:
            return {"status": "refused", "error": str(exc)}

    return _handler


def make_read_suggestions_tool_handler(
    *,
    suggestions_dir: str | Path | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        status = str(args.get("status") or "all").strip().lower()
        filter_status = None if status in ("", "all") else status
        raw_cls = str(args.get("class") or args.get("suggestion_class") or "all").strip().lower()
        filter_cls = None if raw_cls in ("", "all") else raw_cls
        raw_pref = str(args.get("participation_preference") or "all").strip().lower()
        filter_pref = None if raw_pref in ("", "all") else raw_pref
        items = list_suggestions(
            status=filter_status,
            suggestion_class=filter_cls,
            participation_preference=filter_pref,
            suggestions_dir=suggestions_dir,
        )
        return {
            "suggestions": items,
            "count": len(items),
            "triage_summary": summarize_suggestion_triage(suggestions_dir=suggestions_dir),
        }

    return _handler


def get_unseen_responded_suggestions(
    turns_con: Any,
    *,
    suggestions_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Return suggestions with a written primary host response not yet marked seen in `turns.sqlite`."""
    from companion.memory.objections import (
        _load_seen_feedback_keys,
        make_feedback_response_seen_key,
    )

    seen = _load_seen_feedback_keys(turns_con)
    unseen: list[dict[str, Any]] = []
    for rec in list_suggestions(suggestions_dir=suggestions_dir):
        if rec.get("status") == "open":
            continue
        if not str(rec.get("sofia_response") or "").strip():
            continue
        sid = str(rec.get("suggestion_id") or "").strip()
        seen_key = make_feedback_response_seen_key(
            "suggestion",
            sid,
            status=str(rec.get("status") or ""),
            responded_at_utc=rec.get("responded_at_utc"),
        )
        if seen_key in seen or sid in seen:
            continue
        enriched = dict(rec)
        enriched["seen_key"] = seen_key
        unseen.append(enriched)
    return unseen


def get_unseen_feedback_responses(
    turns_con: Any,
    *,
    objections_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Delegate to unified `turns.sqlite -> meta['feedback_responses_seen_ids']` helper."""
    from companion.memory.objections import get_unseen_feedback_responses as _get_unseen

    return _get_unseen(
        turns_con,
        objections_dir=objections_dir,
        suggestions_dir=suggestions_dir,
    )


def mark_feedback_responses_seen(
    turns_con: Any,
    keys: list[str] | tuple[str, ...] | set[str],
) -> list[str]:
    """Delegate to unified `turns.sqlite -> meta['feedback_responses_seen_ids']` marker."""
    from companion.memory.objections import mark_feedback_responses_seen as _mark_seen

    return _mark_seen(turns_con, keys)
