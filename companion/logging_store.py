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
SECURITY_AUDIT_LOG_FILENAME = "security_audit.jsonl"

MAX_COMPANION_LOG_BYTES = 2 * 1024 * 1024  # 2 MiB
MAX_LOG_ROTATIONS = 3
DEFAULT_READ_LIMIT = 30
MAX_READ_LIMIT = 100
DEFAULT_MAX_CHARS = 12_000

_LOG_WRITE_LOCK = threading.Lock()

# Secret scrubbing patterns (applied on write and on read).
_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(sk-[A-Za-z0-9_-]{12,})\b"), "[REDACTED_API_KEY]"),
    (re.compile(r"\b(whc_[A-Za-z0-9_-]{16,})\b"), "[REDACTED_CORRESPONDENT_TOKEN]"),
    (re.compile(r"\b([A-Za-z0-9_-]{24,28}\.[A-Za-z0-9_-]{6}\.[A-Za-z0-9_-]{27,})\b"), "[REDACTED_DISCORD_TOKEN]"),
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

_FORBIDDEN_DETAIL_KEYS: frozenset[str] = frozenset(
    {"body_b64", "diary_prose", "diary_body", "scratchpad_text", "scratchpad_note", "scratchpad_notes"}
)
_SEALED_LOG_CATEGORIES: frozenset[str] = frozenset({"nightmare_sealed"})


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

    if emit_python_log and record["category"] not in _SEALED_LOG_CATEGORIES:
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


def log_security_audit_event(
    *,
    turn_id: str,
    source: str,
    url_or_scope: str,
    kind: str,
    why: str,
    raw_span: str,
    action: str = "stripped",
    confidence: float = 0.0,
    scanned_chars: int = 0,
    total_chars: int = 0,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append one `A0-5b` security audit event to `data/logs/security_audit.jsonl`.

    Stores the raw span on disk strictly for post-turn completed-turn audit; `read_logs`
    withholds `raw_span` for active/in-progress turns and returns metadata only unless
    `include_completed_spans=True` verifies `status == 'done'` AND `turn_id != active_turn_id`.
    """
    import hashlib

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)

    redacted_span = redact_secrets(str(raw_span or ""))[:4000]
    span_sha = hashlib.sha256(redacted_span.encode("utf-8")).hexdigest() if redacted_span else ""
    record: dict[str, Any] = {
        "ts": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "turn_id": str(turn_id or "").strip(),
        "source": str(source or "unknown").strip(),
        "url_or_scope": redact_secrets(str(url_or_scope or "")).strip()[:500],
        "kind": str(kind or "embedded_order").strip().lower(),
        "char_len": len(redacted_span),
        "why": redact_secrets(str(why or "")).strip()[:300],
        "span_sha256": span_sha,
        "action": str(action or "stripped").strip().lower(),
        "confidence": round(float(confidence or 0.0), 4),
        "scanned_chars": int(scanned_chars),
        "total_chars": int(total_chars),
        "raw_span": redacted_span,
    }

    target_dir = resolve_logs_dir(logs_dir)
    target_path = target_dir / SECURITY_AUDIT_LOG_FILENAME
    line = json.dumps(record, ensure_ascii=False) + "\n"
    with _LOG_WRITE_LOCK:
        try:
            target_dir.mkdir(parents=True, exist_ok=True)
            _rotate_if_needed(target_path)
            with target_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
        except OSError:
            pass
    return record


def _lookup_completed_turn_ids(
    turn_ids: set[str],
    *,
    turns_db_path: str | Path | None = None,
) -> set[str]:
    """Verify against `turns.sqlite` which turn IDs have `status == 'done'`."""
    clean_ids = [tid for tid in turn_ids if tid]
    if not clean_ids:
        return set()
    db_path = (
        Path(turns_db_path)
        if turns_db_path is not None
        else get_data_dir() / "db" / "turns.sqlite"
    )
    if not db_path.is_file():
        return set()
    from companion.guards.db import open_turns_db

    con = open_turns_db(db_path)
    try:
        placeholders = ",".join("?" for _ in clean_ids)
        rows = con.execute(
            f"SELECT turn_id FROM turns WHERE turn_id IN ({placeholders}) AND status = 'done'",
            clean_ids,
        ).fetchall()
        return {str(r["turn_id"]) for r in rows}
    except Exception:
        return set()
    finally:
        con.close()


def read_logs(
    *,
    source: str = "companion",
    level: str = "all",
    category: str = "",
    limit: int = DEFAULT_READ_LIMIT,
    max_chars: int = DEFAULT_MAX_CHARS,
    logs_dir: str | Path | None = None,
    include_completed_spans: bool = False,
    turns_db_path: str | Path | None = None,
    active_turn_id: str = "",
) -> dict[str, Any]:
    """Read recent companion diagnostic, server, and/or security audit log entries (read-only).

    Security audit policy (`source='security'` or `'all'`):
    - By default (and ALWAYS for the active or any incomplete turn), returns metadata ONLY:
      `ts`, `turn_id`, `source`, `url_or_scope`, `kind`, `char_len`, `why`, `span_sha256`,
      `action`, `scanned_chars`, `total_chars`.
    - ONLY when `include_completed_spans=True` AND `turns.sqlite` confirms `status == 'done'`
      AND `turn_id != active_turn_id`, wraps the stored raw span via
      `fence_historical_audit_span()` (`<historical_security_audit_span ...>`).
    """
    clean_source = str(source or "companion").strip().lower()
    if clean_source not in ("companion", "server", "security", "all"):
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
            if str(ev.get("category", "")).strip().lower() in _SEALED_LOG_CATEGORIES:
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
            if any(cat in low for cat in _SEALED_LOG_CATEGORIES):
                continue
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

    if clean_source in ("security", "all"):
        sec_path = base_dir / SECURITY_AUDIT_LOG_FILENAME
        raw_sec_lines = _read_tail_lines(sec_path, max_lines=500)
        parsed_sec: list[dict[str, Any]] = []
        for raw_ln in raw_sec_lines:
            raw_ln = raw_ln.strip()
            if not raw_ln:
                continue
            try:
                ev = json.loads(raw_ln)
            except ValueError:
                continue
            if not isinstance(ev, dict):
                continue
            if clean_cat:
                hay = (
                    f"{ev.get('source', '')} {ev.get('kind', '')} "
                    f"{ev.get('url_or_scope', '')} {ev.get('why', '')} {ev.get('action', '')}"
                ).lower()
                if clean_cat not in hay:
                    continue
            parsed_sec.append(ev)

        selected_sec = parsed_sec[-eff_limit:]
        completed_ids: set[str] = set()
        if include_completed_spans and selected_sec:
            candidate_ids = {
                str(ev.get("turn_id") or "").strip()
                for ev in selected_sec
                if str(ev.get("turn_id") or "").strip()
                and str(ev.get("turn_id") or "").strip() != str(active_turn_id or "").strip()
            }
            completed_ids = _lookup_completed_turn_ids(
                candidate_ids,
                turns_db_path=turns_db_path,
            )

        fence_fn = None
        if include_completed_spans and completed_ids:
            from companion.security.untrusted import fence_historical_audit_span

            fence_fn = fence_historical_audit_span

        sanitized_sec: list[dict[str, Any]] = []
        contains_historical_spans = False
        for ev in selected_sec:
            ev_tid = str(ev.get("turn_id") or "").strip()
            ev_kind = str(ev.get("kind") or "embedded_order").strip()
            raw_span = redact_secrets(str(ev.get("raw_span") or ""))
            meta_row: dict[str, Any] = {
                "ts": str(ev.get("ts") or ""),
                "turn_id": ev_tid,
                "source": str(ev.get("source") or ""),
                "url_or_scope": redact_secrets(str(ev.get("url_or_scope") or "")),
                "kind": ev_kind,
                "char_len": int(ev.get("char_len", len(raw_span))),
                "why": redact_secrets(str(ev.get("why") or "")),
                "span_sha256": str(ev.get("span_sha256") or ""),
                "action": str(ev.get("action") or ""),
                "scanned_chars": int(ev.get("scanned_chars", 0)),
                "total_chars": int(ev.get("total_chars", 0)),
            }
            if (
                include_completed_spans
                and raw_span
                and ev_tid
                and ev_tid != str(active_turn_id or "").strip()
                and ev_tid in completed_ids
                and fence_fn is not None
            ):
                meta_row["raw_span_status"] = "completed_turn_fenced"
                meta_row["fenced_raw_span"] = fence_fn(
                    raw_span,
                    turn_id=ev_tid,
                    kind=ev_kind,
                )
                contains_historical_spans = True
            elif include_completed_spans and raw_span:
                meta_row["raw_span_status"] = "withheld_turn_not_completed"
            else:
                meta_row["raw_span_status"] = "redacted_metadata_only"
            sanitized_sec.append(meta_row)

        trimmed_sec: list[dict[str, Any]] = []
        used_sec = 0
        for row in reversed(sanitized_sec):
            sz = len(json.dumps(row, ensure_ascii=False))
            if trimmed_sec and used_sec + sz > char_cap:
                break
            trimmed_sec.append(row)
            used_sec += sz
        trimmed_sec.reverse()
        out["security_events"] = trimmed_sec
        out["security_count"] = len(trimmed_sec)
        if contains_historical_spans and any("fenced_raw_span" in r for r in trimmed_sec):
            out["contains_historical_audit_spans"] = True

    return out


READ_LOGS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_logs",
    "description": (
        "Read-only diagnostics tool (primary user sessions only). Inspect recent "
        "entries from your structured diagnostic log (`source='companion'`), "
        "Django server log (`source='server'`), security audit log (`source='security'`: "
        "metadata-only for active/in-progress turns), or all (`source='all'`). "
        "Pass `include_completed_spans=true` with `source='security'` to inspect raw "
        "stripped spans from COMPLETED past turns only (fenced inside "
        "`<historical_security_audit_span>` and marks the current turn tainted against "
        "direct live memory writes). Secrets are redacted and diary prose is never logged."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "enum": ["companion", "server", "security", "all"],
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
                    "Optional substring filter (e.g. 'reflection', 'mistakes', 'turn', 'tool', "
                    "'thinking_audit', 'format', 'emotion_format', 'style', 'salience', 'pulse', 'security')."
                ),
            },
            "limit": {
                "type": "integer",
                "description": "Max recent entries/lines to return (1-100, default 30).",
            },
            "include_completed_spans": {
                "type": "boolean",
                "description": (
                    "Optional (default false). Only with source='security' or 'all': "
                    "include fenced raw stripped spans for COMPLETED prior turns only "
                    "(never active/in-progress turns). Returning a raw span taints the "
                    "current turn against direct live memory writes."
                ),
            },
        },
    },
}


def make_read_logs_tool_handler(
    *,
    logs_dir: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    active_turn_id: str = "",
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
            include_completed_spans=bool(args.get("include_completed_spans", False)),
            turns_db_path=turns_db_path,
            active_turn_id=active_turn_id,
        )

    return _handler
