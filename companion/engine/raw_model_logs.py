"""Temp-file-then-promote raw model output capture (`data/logs/raw_model_logs/`).

Guarantees:
1. Before any reflection, pulse, or inline-emotion fallback apply step runs, the
   raw model output is written to `raw_model_logs/tmp/<tick_id>.json`.
2. On apply success, the temp file is deleted cleanly (zero noise on healthy runs).
3. On apply failure (or emotion tag fallback), the temp file is promoted to
   `raw_model_logs/<tick_id>.json` and retained for `RAW_MODEL_LOG_RETENTION_DAYS`
   (default 5 days) before automatic pruning.
4. `log_apply_failure_with_raw()` writes an `ERROR` diagnostic log entry carrying
   BOTH `tick_id` and `raw_log_path` so there is no second grep needed.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import uuid
from pathlib import Path
from typing import Any

from companion.logging_store import log_companion_event, redact_secrets, resolve_logs_dir

RAW_MODEL_LOGS_DIRNAME = "raw_model_logs"
RAW_MODEL_LOG_RETENTION_DAYS = 5
_SAFE_TICK_RE = re.compile(r"[^a-zA-Z0-9._-]+")
_FORBIDDEN_RAW_META_KEYS: frozenset[str] = frozenset({"body_b64", "diary_prose", "diary_body"})
_TERMINAL_PUNCT_RE = re.compile(r'[.!?"\'\)\]…]$')


def check_stored_text_integrity(fields: dict[str, str]) -> list[str]:
    """Flag stored free-text fields that end in trailing '...' or lack terminal punctuation."""
    warnings: list[str] = []
    for name, raw in fields.items():
        text = " ".join(str(raw or "").strip().split())
        if not text:
            continue
        if text.endswith("..."):
            warnings.append(f"{name} ends with trailing ellipsis '...'")
            continue
        cleaned = text.rstrip("`*_ \t\r\n")
        if cleaned and not _TERMINAL_PUNCT_RE.search(cleaned):
            warnings.append(
                f"{name} ends without terminal punctuation (tail={cleaned[-32:]!r})"
            )
    return warnings


def resolve_raw_model_logs_dir(logs_dir: str | Path | None = None) -> Path:
    return resolve_logs_dir(logs_dir) / RAW_MODEL_LOGS_DIRNAME


def make_tick_id(prefix: str, now_utc: dt.datetime | None = None) -> str:
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    clean_prefix = _SAFE_TICK_RE.sub("_", (prefix or "tick").strip()).strip("._-") or "tick"
    return f"{clean_prefix}_{ts_dt.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"


def _sanitize_meta(meta: dict[str, Any] | None) -> dict[str, Any]:
    if not isinstance(meta, dict):
        return {}
    out: dict[str, Any] = {}
    for k, v in meta.items():
        ks = str(k)
        if ks.lower() in _FORBIDDEN_RAW_META_KEYS:
            continue
        if isinstance(v, str):
            out[ks] = redact_secrets(v)
        elif isinstance(v, (int, float, bool)) or v is None:
            out[ks] = v
        elif isinstance(v, dict):
            out[ks] = _sanitize_meta(v)
        elif isinstance(v, (list, tuple)):
            out[ks] = [
                redact_secrets(str(item)) if isinstance(item, str) else item
                for item in list(v)[:50]
            ]
        else:
            out[ks] = redact_secrets(str(v))
    return out


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.part"
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def stage_raw_model_output(
    tick_id: str,
    *,
    raw_output: str,
    source: str,
    chip_id: str = "",
    model: str = "",
    meta: dict[str, Any] | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> Path:
    """Stage raw model output in `raw_model_logs/tmp/<tick_id>.json` before apply."""
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)

    safe_tid = _SAFE_TICK_RE.sub("_", (tick_id or "tick").strip()).strip("._-") or "tick"
    tmp_dir = resolve_raw_model_logs_dir(logs_dir) / "tmp"
    staged_path = tmp_dir / f"{safe_tid}.json"
    record = {
        "tick_id": safe_tid,
        "source": str(source or "unknown"),
        "staged_at_utc": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "chip_id": str(chip_id or ""),
        "model": str(model or ""),
        "raw_output": redact_secrets(str(raw_output or "")),
        "meta": _sanitize_meta(meta),
    }
    _atomic_write_json(staged_path, record)
    return staged_path


def discard_staged_raw_output(staged_path: Path | None) -> None:
    """Remove temp raw output file cleanly after apply succeeds."""
    if staged_path is None:
        return
    try:
        staged_path.unlink(missing_ok=True)
    except OSError:
        pass


def prune_raw_model_logs(
    *,
    logs_dir: str | Path | None = None,
    retention_days: int = RAW_MODEL_LOG_RETENTION_DAYS,
    now_utc: dt.datetime | None = None,
) -> int:
    """Delete retained raw model logs (and stale tmp files) older than `retention_days`."""
    base_dir = resolve_raw_model_logs_dir(logs_dir)
    if not base_dir.is_dir():
        return 0
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)

    cutoff_epoch = ts_dt.timestamp() - max(1, int(retention_days)) * 86400.0
    removed = 0
    for directory in (base_dir, base_dir / "tmp"):
        if not directory.is_dir():
            continue
        for item in directory.glob("*.json"):
            try:
                if item.stat().st_mtime < cutoff_epoch:
                    item.unlink(missing_ok=True)
                    removed += 1
            except OSError:
                continue
    return removed


def promote_failed_raw_output(
    staged_path: Path | None,
    *,
    tick_id: str,
    error: str,
    raw_output: str = "",
    source: str = "",
    chip_id: str = "",
    model: str = "",
    meta: dict[str, Any] | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    retention_days: int = RAW_MODEL_LOG_RETENTION_DAYS,
) -> Path:
    """Promote `tmp/<tick_id>.json` -> `raw_model_logs/<tick_id>.json` and prune old logs."""
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)

    safe_tid = _SAFE_TICK_RE.sub("_", (tick_id or "tick").strip()).strip("._-") or "tick"
    base_dir = resolve_raw_model_logs_dir(logs_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    final_path = base_dir / f"{safe_tid}.json"

    record: dict[str, Any] | None = None
    if staged_path is not None and staged_path.is_file():
        try:
            loaded = json.loads(staged_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                record = loaded
        except (OSError, ValueError):
            record = None

    if record is None:
        record = {
            "tick_id": safe_tid,
            "source": str(source or "unknown"),
            "staged_at_utc": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "chip_id": str(chip_id or ""),
            "model": str(model or ""),
            "raw_output": redact_secrets(str(raw_output or "")),
            "meta": _sanitize_meta(meta),
        }
    elif meta:
        merged_meta = dict(record.get("meta") or {})
        merged_meta.update(_sanitize_meta(meta))
        record["meta"] = merged_meta

    record["error"] = redact_secrets(str(error or ""))
    record["promoted_at_utc"] = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    _atomic_write_json(final_path, record)
    if staged_path is not None and staged_path != final_path:
        discard_staged_raw_output(staged_path)

    prune_raw_model_logs(
        logs_dir=logs_dir,
        retention_days=retention_days,
        now_utc=ts_dt,
    )
    return final_path


def retain_pulse_raw_output(
    staged_path: Path | None,
    *,
    tick_id: str,
    status: str = "ok",
    raw_output: str = "",
    source: str = "",
    chip_id: str = "",
    model: str = "",
    finish_reason: str | None = None,
    warnings: list[str] | tuple[str, ...] = (),
    meta: dict[str, Any] | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    retention_days: int = RAW_MODEL_LOG_RETENTION_DAYS,
) -> Path:
    """Retain a non-diary pulse raw output under `raw_model_logs/<tick_id>.json` for 5 days
    and actively prune expired logs."""
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)

    safe_tid = _SAFE_TICK_RE.sub("_", (tick_id or "tick").strip()).strip("._-") or "tick"
    base_dir = resolve_raw_model_logs_dir(logs_dir)
    base_dir.mkdir(parents=True, exist_ok=True)
    final_path = base_dir / f"{safe_tid}.json"

    record: dict[str, Any] | None = None
    if staged_path is not None and staged_path.is_file():
        try:
            loaded = json.loads(staged_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                record = loaded
        except (OSError, ValueError):
            record = None

    if record is None:
        record = {
            "tick_id": safe_tid,
            "source": str(source or "unknown"),
            "staged_at_utc": ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "chip_id": str(chip_id or ""),
            "model": str(model or ""),
            "raw_output": redact_secrets(str(raw_output or "")),
            "meta": _sanitize_meta(meta),
        }
    elif meta:
        merged_meta = dict(record.get("meta") or {})
        merged_meta.update(_sanitize_meta(meta))
        record["meta"] = merged_meta

    record["status"] = str(status or "ok")
    if finish_reason is not None:
        record["finish_reason"] = str(finish_reason)
    if warnings:
        record["warnings"] = [redact_secrets(str(w)) for w in warnings]
    record["retained_at_utc"] = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    _atomic_write_json(final_path, record)
    if staged_path is not None and staged_path != final_path:
        discard_staged_raw_output(staged_path)

    prune_raw_model_logs(
        logs_dir=logs_dir,
        retention_days=retention_days,
        now_utc=ts_dt,
    )
    return final_path


def log_pulse_warning_with_raw(
    *,
    staged_path: Path | None,
    tick_id: str,
    category: str,
    message: str,
    warnings: list[str] | tuple[str, ...],
    raw_output: str = "",
    source: str = "",
    chip_id: str = "",
    model: str = "",
    finish_reason: str | None = None,
    meta: dict[str, Any] | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> Path:
    """Retain pulse raw output and emit a WARNING log carrying tick_id, warnings, and raw_log_path."""
    retained = retain_pulse_raw_output(
        staged_path,
        tick_id=tick_id,
        status="warning",
        raw_output=raw_output,
        source=source,
        chip_id=chip_id,
        model=model,
        finish_reason=finish_reason,
        warnings=warnings,
        meta=meta,
        logs_dir=logs_dir,
        now_utc=now_utc,
    )
    warn_list = [str(w) for w in warnings]
    detail: dict[str, Any] = {
        "tick_id": tick_id,
        "source": source or category,
        "warnings": warn_list,
        "raw_log_path": str(retained),
    }
    if finish_reason is not None:
        detail["finish_reason"] = str(finish_reason)
    log_companion_event(
        category=category,
        level="warning",
        message=f"[{tick_id}] {message} | warnings={'; '.join(warn_list)} | raw_log={retained}",
        detail=detail,
        logs_dir=logs_dir,
        now_utc=now_utc,
    )
    return retained


def log_apply_failure_with_raw(
    *,
    staged_path: Path | None,
    tick_id: str,
    category: str,
    message: str,
    error: str,
    raw_output: str = "",
    source: str = "",
    chip_id: str = "",
    model: str = "",
    finish_reason: str | None = None,
    meta: dict[str, Any] | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> Path:
    """Promote failed raw output and emit an ERROR log carrying tick_id + raw_log_path."""
    merged_meta = dict(meta or {})
    if finish_reason is not None:
        merged_meta["finish_reason"] = str(finish_reason)
    retained = promote_failed_raw_output(
        staged_path,
        tick_id=tick_id,
        error=error,
        raw_output=raw_output,
        source=source,
        chip_id=chip_id,
        model=model,
        meta=merged_meta or None,
        logs_dir=logs_dir,
        now_utc=now_utc,
    )
    detail: dict[str, Any] = {
        "tick_id": tick_id,
        "source": source or category,
        "error": str(error)[:400],
        "raw_log_path": str(retained),
    }
    if finish_reason is not None:
        detail["finish_reason"] = str(finish_reason)
    log_companion_event(
        category=category,
        level="error",
        message=f"[{tick_id}] {message} | raw_log={retained}",
        detail=detail,
        logs_dir=logs_dir,
        now_utc=now_utc,
    )
    return retained
