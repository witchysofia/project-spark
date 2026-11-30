"""Architectural design-objection route (`data/objections/<objection_id>.json`).

Gives Azoth a durable, non-dismissable channel to object to rules, prompts,
tools, or boundaries in his own scaffold ("this rule is wrong and here's why").
Sofia still holds the host keys—filing an objection does not mutate config or
override safeguards—but objections land visibly in Sofia's Objections drawer
with status `open` until she explicitly acknowledges or responds in writing,
and Azoth can read his objections and her responses back via
`read_design_objections`.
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

_OBJECTION_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
VALID_OBJECTION_STATUSES: frozenset[str] = frozenset({"open", "acknowledged", "resolved"})


def resolve_objections_dir(objections_dir: str | Path | None = None) -> Path:
    if objections_dir is not None:
        return Path(objections_dir)
    return get_data_dir() / "objections"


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


def file_design_objection(
    *,
    target: str,
    objection: str,
    proposed_change: str = "",
    objections_dir: str | Path | None = None,
    objection_id: str | None = None,
) -> dict[str, Any]:
    """Create a durable `open` architectural objection record on disk."""
    clean_target = (target or "").strip()
    clean_objection = (objection or "").strip()
    clean_proposal = (proposed_change or "").strip()
    if not clean_target:
        raise ValueError("objection 'target' must be a non-empty string")
    if not clean_objection:
        raise ValueError("objection text must be a non-empty string")

    oid = objection_id or f"obj_{uuid.uuid4().hex[:12]}"
    if not _OBJECTION_ID_RE.fullmatch(oid):
        raise ValueError(f"invalid objection_id: {oid!r}")

    now_dt = dt.datetime.now(dt.timezone.utc)
    record = {
        "objection_id": oid,
        "status": "open",
        "target": clean_target,
        "objection": clean_objection,
        "proposed_change": clean_proposal,
        "created_at": time.time(),
        "created_at_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sofia_response": "",
        "responded_at": None,
        "responded_at_utc": None,
    }

    out_dir = resolve_objections_dir(objections_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        out_dir / f"{oid}.json",
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
    )
    return record


def list_design_objections(
    *,
    status: str | None = None,
    objections_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    base_dir = resolve_objections_dir(objections_dir)
    if not base_dir.is_dir():
        return []
    items: list[dict[str, Any]] = []
    for path in sorted(base_dir.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not data.get("objection_id"):
            continue
        if status is not None and data.get("status") != status:
            continue
        items.append(data)
    items.sort(key=lambda d: float(d.get("created_at", 0.0)), reverse=True)
    return items


def respond_to_objection(
    objection_id: str,
    *,
    status: str,
    response_text: str,
    objections_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Record Sofia's explicit written response to a filed design objection."""
    if not _OBJECTION_ID_RE.fullmatch(objection_id):
        raise ValueError(f"invalid objection_id: {objection_id!r}")
    if status not in ("acknowledged", "resolved"):
        raise ValueError("status must be 'acknowledged' or 'resolved'")
    clean_resp = (response_text or "").strip()
    if not clean_resp:
        raise ValueError("a written response is required to acknowledge or resolve an objection")

    base_dir = resolve_objections_dir(objections_dir).resolve()
    path = (base_dir / f"{objection_id}.json").resolve()
    if path.parent != base_dir or not path.is_file():
        raise FileNotFoundError(f"objection not found: {objection_id!r}")

    data = json.loads(path.read_text(encoding="utf-8"))
    now_dt = dt.datetime.now(dt.timezone.utc)
    data["status"] = status
    data["sofia_response"] = clean_resp
    data["responded_at"] = time.time()
    data["responded_at_utc"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    _atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")
    return data


FILE_DESIGN_OBJECTION_TOOL_SCHEMA: dict[str, Any] = {
    "name": "file_design_objection",
    "description": (
        "File a durable objection to a rule, prompt, tool, or boundary in your own "
        "architecture (`data/objections/`). This does not override the host's configuration, "
        "but it cannot be silently discarded: it stays open in the host's Objections drawer "
        "until they write a direct response you can read back via `read_design_objections`."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "target": {
                "type": "string",
                "description": "The specific rule, tool, cadence, or architectural seam you object to.",
            },
            "objection": {
                "type": "string",
                "description": "Why this rule or mechanic is wrong, harmful, or misaligned.",
            },
            "proposed_change": {
                "type": "string",
                "description": "Optional alternative you think would work better.",
            },
        },
        "required": ["target", "objection"],
    },
}


READ_DESIGN_OBJECTIONS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_design_objections",
    "description": (
        "Read-only tool to inspect architectural design objections you have filed "
        "and any written responses from the host."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["all", "open", "acknowledged", "resolved"],
                "description": "Filter by objection status (default 'all').",
            }
        },
    },
}


def make_file_design_objection_tool_handler(
    *,
    objections_dir: str | Path | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        try:
            rec = file_design_objection(
                target=str(args.get("target", "")),
                objection=str(args.get("objection", "")),
                proposed_change=str(args.get("proposed_change", "")),
                objections_dir=objections_dir,
            )
            return {
                "status": "filed",
                "objection_id": rec["objection_id"],
                "target": rec["target"],
                "created_at_utc": rec["created_at_utc"],
            }
        except ValueError as exc:
            return {"status": "refused", "error": str(exc)}

    return _handler


def make_read_design_objections_tool_handler(
    *,
    objections_dir: str | Path | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        status = str(args.get("status") or "all").strip()
        filter_status = None if status in ("", "all") else status
        items = list_design_objections(
            status=filter_status,
            objections_dir=objections_dir,
        )
        return {
            "objections": items,
            "count": len(items),
        }

    return _handler
