"""Structured companion diagnostics log (`data/logs/companion.jsonl`),
secret-redacting server log filter (`data/logs/server.log`), and the read-only
`read_logs` tool for primary-user turns.

Security & Privacy Guarantees:
- Strictly read-only inspection via `read_logs` (primary-user turns only; never
  exposed to guests).
- Automatic secret redaction (API keys, Bearer tokens, auth headers, passwords)
  applied BOTH before writing and on read (defense-in-depth).
- Never logs diary entry prose or `body_b64`.
- Automatic size-based rotation so log files stay bounded on disk.
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import os
import re
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from companion.config import get_data_dir

COMPANION_LOG_FILENAME = "companion.jsonl"
SERVER_LOG_FILENAME = "server.log"

MAX_COMPANION_LOG_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_LOG_ROTATIONS = 3
DEFAULT_READ_LIMIT = 30
MAX_READ_LIMIT = 100
DEFAULT_MAX_CHARS = 12_000

_LOG_WRITE_LOCK = threading.Lock()

# Secret scrubbing patterns (applied on write and on read).
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{12,})\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(AIza[0-9A-Za-z_-]{20,})\b"), "[REDACTED_GEMINI_KEY]"),
    (re.compile(r"(?i)(Bearer\s+)[A-Za-z0-9._~+/-]{12,}"), r"\1[REDACTED_TOKEN]"),
    (re.compile(r"([?&]k=)([^&\s'\",;}{]+)"), r"\1[REDACTED]"),
    (
        re.compile(
            r"(?i)((?:x-goog-api-key|authorization|api[_-]?key|secret[_-]?key|password|token)\s*[:=]\s*['\"]?)([^\s'\",;}{]{6,})"
        ),
        r"\1[REDACTED]",
    ),
)

_FORBIDDEN_DETAIL_KEYS: frozenset[str] = frozenset({"body_b64", "diary_prose", "diary_body"})


def resolve_logs_dir(logs_dir: str | Path | None = None) -> Path:
    if logs_dir is not None:
        return Path(logs_dir)
    return get_data_dir() / "logs"


def redact_secrets(text: str) -> str:
    """Scrub API keys, bearer tokens, and credentials from any log string."""
    if not text:
        return ""
    cleaned = str(text)
    for pattern, repl in _SECRET_PATTERNS:
        cleaned = pattern.sub(repl, cleaned)
    return cleaned


def _sanitize_value(value: Any, *, depth: int = 0) -> Any:
    if depth > 4:
        return redact_secrets(str(value))[:400]
    if isinstance(value, str):
        redacted = redact_secrets(value)
        return redacted[:1200] + ("..." if len(redacted) > 1200 else "")
    if isinstance(value, dict):
        out: dict[str, Any] = {}
        for k, v in value.items():
            key = str(k)
            if key.lower() in _FORBIDDEN_DETAIL_KEYS:
                continue
            out[key] = _sanitize_value(v, depth=depth + 1)
        return out
    if isinstance(value, (list, tuple)):
        return [_sanitize_value(x, depth=depth + 1) for x in value[:30]]
    if isinstance(value, (int, float, bool)) or value is None:
        return value
    return redact_secrets(str(value))[:400]


class RedactingFilter(logging.Filter):
    """Python logging filter that scrubs secrets from log messages & args."""

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            rendered = record.getMessage()
            record.msg = redact_secrets(rendered)
            record.args = ()
        except Exception:
            record.msg = redact_secrets(str(record.msg))
            record.args = ()
        return True


def _rotate_if_needed(path: Path) -> None:
    try:
        if not path.is_file() or path.stat().st_size < MAX_COMPANION_LOG_BYTES:
            return
        for idx in range(MAX_LOG_ROTATIONS, 0, -1):
            src = path if idx == 1 else path.with_name(f"{path.name}.{idx - 1}")
            dst = path.with_name(f"{path.name}.{idx}")
            if src.is_file():
                os.replace(src, dst)
    except OSError:
        pass


def log_companion_event(
    *,
    category: str,
    message: str,
    level: str = "info",
    detail: dict[str, Any] | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    emit_python_log: bool = True,
) -> dict[str, Any]:
    """Append a structured, secret-redacted diagnostic event to `data/logs/companion.jsonl`."""
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)

    clean_level = str(level or "info").strip().lower()
    if clean_level not in ("debug", "info", "warning", "error"):
        clean_level = "info"

    record: dict[str, Any] = {
        "ts": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "level": clean_level,
        "category": str(category or "general").strip().lower(),
        "message": redact_secrets(str(message or "")).strip()[:800],
    }
    if detail:
        record["detail"] = _sanitize_value(detail)

    target_dir = resolve_logs_dir(logs_dir)
    target_path = target_dir / COMPANION_LOG_FILENAME
    line = json.dumps(record, ensure_ascii=False) + "\n"

    with _LOG_WRITE_LOCK:
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            _rotate_if_needed(target_path)
            with target_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:
            pass

    if emit_python_log:
        py_logger = logging.getLogger(f"companion.{record['category']}")
        log_fn = getattr(py_logger, clean_level, py_logger.info)
        try:
            if detail:
                log_fn(
                    "%s | %s",
                    record["message"],
                    json.dumps(record.get("detail", {}), ensure_ascii=False)[:600],
                )
            else:
                log_fn("%s", record["message"])
        except Exception:
            pass

    return record


def _read_tail_lines(path: Path, max_lines: int) -> list[str]:
    if not path.is_file():
        return []
    try:
        raw = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return []
    lines = raw.splitlines()
    if max_lines > 0 and len(lines) > max_lines:
        return lines[-max_lines:]
    return lines


def read_logs(
    *,
    source: str = "companion",
    level: str = "all",
    category: str = "",
    limit: int = DEFAULT_READ_LIMIT,
    max_chars: int = DEFAULT_MAX_CHARS,
    logs_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Read recent companion diagnostic events and/or Django server log lines (read-only)."""
    clean_source = str(source or "companion").strip().lower()
    if clean_source not in ("companion", "server", "all"):
        clean_source = "companion"
    clean_level = str(level or "all").strip().lower()
    if clean_level not in ("all", "debug", "info", "warning", "error"):
        clean_level = "all"
    clean_cat = str(category or "").strip().lower()
    eff_limit = max(1, min(int(limit or DEFAULT_READ_LIMIT), MAX_READ_LIMIT))
    char_cap = max(500, min(int(max_chars or DEFAULT_MAX_CHARS), 24_000))

    base_dir = resolve_logs_dir(logs_dir)
    out: dict[str, Any] = {
        "ok": True,
        "evidence": "MEASURED",
        "source": clean_source,
        "level_filter": clean_level,
        "category_filter": clean_cat,
    }

    if clean_source in ("companion", "all"):
        comp_path = base_dir / COMPANION_LOG_FILENAME
        raw_lines = _read_tail_lines(comp_path, max_lines=500)
        events: list[dict[str, Any]] = []
        for raw_ln in raw_lines:
            raw_ln = raw_ln.strip()
            if not raw_ln:
                continue
            try:
                ev = json.loads(raw_ln)
            except ValueError:
                continue
            if not isinstance(ev, dict):
                continue
            if clean_level != "all" and str(ev.get("level", "")).lower() != clean_level:
                continue
            if clean_cat:
                hay = f"{ev.get('category', '')} {ev.get('message', '')} {json.dumps(ev.get('detail', ''), ensure_ascii=False)}".lower()
                if clean_cat not in hay:
                    continue
            events.append(_sanitize_value(ev))
        selected = events[-eff_limit:]
        # Enforce total char budget from newest backwards.
        trimmed: list[dict[str, Any]] = []
        used = 0
        for ev in reversed(selected):
            sz = len(json.dumps(ev, ensure_ascii=False))
            if trimmed and used + sz > char_cap:
                break
            trimmed.append(ev)
            used += sz
        trimmed.reverse()
        out["companion_events"] = trimmed
        out["companion_count"] = len(trimmed)

    if clean_source in ("server", "all"):
        srv_path = base_dir / SERVER_LOG_FILENAME
        raw_srv = _read_tail_lines(srv_path, max_lines=500)
        filtered: list[str] = []
        for ln in raw_srv:
            redacted = redact_secrets(ln)
            low = redacted.lower()
            if clean_level != "all" and clean_level not in low:
                continue
            if clean_cat and clean_cat not in low:
                continue
            filtered.append(redacted)
        selected_srv = filtered[-eff_limit:]
        trimmed_srv: list[str] = []
        used_srv = 0
        for ln in reversed(selected_srv):
            if trimmed_srv and used_srv + len(ln) + 1 > char_cap:
                break
            trimmed_srv.append(ln)
            used_srv += len(ln) + 1
        trimmed_srv.reverse()
        out["server_lines"] = trimmed_srv
        out["server_count"] = len(trimmed_srv)

    return out


READ_LOGS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_logs",
    "description": (
        "Read-only diagnostics tool (primary user sessions only). Inspect recent "
        "entries from your own structured diagnostic log (`source='companion'`: "
        "self-reflection outcomes, invalid JSON / schema errors, tool failures, "
        "turn errors, pulse runs) and/or the Django server log (`source='server'`), "
        "or both (`source='all'`). Secrets are automatically redacted and diary "
        "prose is never logged."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "enum": ["companion", "server", "all"],
                "description": "Which log stream to read (default 'companion').",
            },
            "level": {
                "type": "string",
                "enum": ["all", "error", "warning", "info"],
                "description": "Optional severity filter (default 'all').",
            },
            "category": {
                "type": "string",
                "description": (
                    "Optional substring filter (e.g. 'reflection', 'mistakes', "
                    "'turn', 'tool', 'pulse')."
                ),
            },
            "limit": {
                "type": "integer",
                "description": "Max recent entries/lines to return (1-100, default 30).",
            },
        },
    },
}


def make_read_logs_tool_handler(
    *,
    logs_dir: str | Path | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        raw_limit = args.get("limit")
        parsed_limit = DEFAULT_READ_LIMIT
        if raw_limit is not None:
            try:
                parsed_limit = int(raw_limit)
            except (TypeError, ValueError):
                parsed_limit = DEFAULT_READ_LIMIT
        return read_logs(
            source=str(args.get("source") or "companion"),
            level=str(args.get("level") or "all"),
            category=str(args.get("category") or ""),
            limit=parsed_limit,
            logs_dir=logs_dir,
        )

    return _handler
