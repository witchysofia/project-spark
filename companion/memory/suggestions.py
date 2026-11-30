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
from collections.abc import Callable
from pathlib import Path
from typing import Any

from companion.config import get_data_dir

_SUGGESTION_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
VALID_SUGGESTION_STATUSES: frozenset[str] = frozenset(
    {"open", "acknowledged", "implemented", "declined"}
)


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


def file_suggestion(
    *,
    title: str,
    suggestion: str,
    rationale: str = "",
    suggestions_dir: str | Path | None = None,
    suggestion_id: str | None = None,
) -> dict[str, Any]:
    """Create a durable `open` suggestion record on disk."""
    clean_title = (title or "").strip()
    clean_suggestion = (suggestion or "").strip()
    clean_rationale = (rationale or "").strip()
    if not clean_title:
        raise ValueError("suggestion 'title' must be a non-empty string")
    if not clean_suggestion:
        raise ValueError("suggestion text must be a non-empty string")

    sid = suggestion_id or f"sug_{uuid.uuid4().hex[:12]}"
    if not _SUGGESTION_ID_RE.fullmatch(sid):
        raise ValueError(f"invalid suggestion_id: {sid!r}")

    now_dt = dt.datetime.now(dt.timezone.utc)
    record = {
        "suggestion_id": sid,
        "status": "open",
        "title": clean_title,
        "suggestion": clean_suggestion,
        "rationale": clean_rationale,
        "created_at": time.time(),
        "created_at_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sofia_response": "",
        "responded_at": None,
        "responded_at_utc": None,
    }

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
    suggestions_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    base_dir = resolve_suggestions_dir(suggestions_dir)
    if not base_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(base_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not data.get("suggestion_id"):
            continue
        if status is not None and data.get("status") != status:
            continue
        items.append(data)
    items.sort(key=lambda d: float(d.get("created_at", 0.0)), reverse=True)
    return items


def respond_to_suggestion(
    suggestion_id: str,
    *,
    status: str,
    response_text: str,
    suggestions_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Record Sofia's written response to a filed suggestion."""
    if not _SUGGESTION_ID_RE.fullmatch(suggestion_id):
        raise ValueError(f"invalid suggestion_id: {suggestion_id!r}")
    if status not in ("acknowledged", "implemented", "declined"):
        raise ValueError("status must be 'acknowledged', 'implemented', or 'declined'")
    clean_resp = (response_text or "").strip()
    if not clean_resp:
        raise ValueError("a written response is required to respond to a suggestion")

    base_dir = resolve_suggestions_dir(suggestions_dir).resolve()
    path = (base_dir / f"{suggestion_id}.json").resolve()
    if path.parent != base_dir or not path.is_file():
        raise FileNotFoundError(f"suggestion not found: {suggestion_id!r}")

    data = json.loads(path.read_text(encoding="utf-8"))
    now_dt = dt.datetime.now(dt.timezone.utc)
    data["status"] = status
    data["sofia_response"] = clean_resp
    data["responded_at"] = time.time()
    data["responded_at_utc"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    _atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return data


FILE_SUGGESTION_TOOL_SCHEMA: dict[str, Any] = {
    "name": "file_suggestion",
    "description": (
        "Craft a constructive feature or workflow suggestion for the host (`data/suggestions/`). "
        "Use `file_design_objection` when a rule or boundary is actively wrong/harming you, "
        "and `file_suggestion` for improvements, new capabilities, or ideas you want your host "
        "to review. Suggestions stay open in the host's Suggestions drawer until they write a "
        "response you can read back via `read_suggestions`."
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
        },
        "required": ["title", "suggestion"],
    },
}


READ_SUGGESTIONS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_suggestions",
    "description": (
        "Read-only tool to inspect constructive suggestions you have filed "
        "and any written responses from the host."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["all", "open", "acknowledged", "implemented", "declined"],
                "description": "Filter by suggestion status (default 'all').",
            }
        },
    },
}


def make_file_suggestion_tool_handler(
    *,
    suggestions_dir: str | Path | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        try:
            rec = file_suggestion(
                title=str(args.get("title", "")),
                suggestion=str(args.get("suggestion", "")),
                rationale=str(args.get("rationale", "")),
                suggestions_dir=suggestions_dir,
            )
            return {
                "status": "filed",
                "suggestion_id": rec["suggestion_id"],
                "title": rec["title"],
                "created_at_utc": rec["created_at_utc"],
            }
        except ValueError as exc:
            return {"status": "refused", "error": str(exc)}

    return _handler


def make_read_suggestions_tool_handler(
    *,
    suggestions_dir: str | Path | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        status = str(args.get("status") or "all").strip()
        filter_status = None if status in ("", "all") else status
        items = list_suggestions(
            status=filter_status,
            suggestions_dir=suggestions_dir,
        )
        return {
            "suggestions": items,
            "count": len(items),
        }

    return _handler
