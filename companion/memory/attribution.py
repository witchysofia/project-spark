"""Immutable background-artifact attribution headers (`sug_e215416ddbd4` Pillar 3).

Every background-generated artifact (associative STM/LTM rows, NREM/REM sleep
syntheses, waking endorsement queues, reading ledger entries, and Nightmare
sandbox reports) carries a standardized producer header so background output
never masquerades as waking conversational memory.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

ATTRIBUTION_SCHEMA_VERSION = "1.0"


def _format_utc(now_utc: dt.datetime | None) -> str:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=dt.timezone.utc)
    else:
        ts = ts.astimezone(dt.timezone.utc)
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _normalize_utc_window(
    utc_window: str | tuple[str, str] | dict[str, Any] | None,
) -> dict[str, str] | str | None:
    if utc_window is None:
        return None
    if isinstance(utc_window, str):
        cleaned = utc_window.strip()
        return cleaned or None
    if isinstance(utc_window, tuple) and len(utc_window) == 2:
        return {
            "start_utc": str(utc_window[0]).strip(),
            "end_utc": str(utc_window[1]).strip(),
        }
    if isinstance(utc_window, dict):
        return {
            "start_utc": str(utc_window.get("start_utc") or "").strip(),
            "end_utc": str(utc_window.get("end_utc") or "").strip(),
        }
    raise ValueError(f"unsupported utc_window type: {type(utc_window).__name__}")


def build_artifact_header(
    *,
    producer_pass: str,
    chip_id: str,
    model: str,
    endpoint: str,
    temperature: float | None,
    audience: str,
    purpose: str,
    utc_window: str | tuple[str, str] | dict[str, Any] | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Build an immutable-shape JSON-serializable attribution header for a background artifact."""
    clean_pass = str(producer_pass or "").strip()
    clean_chip = str(chip_id or "").strip()
    clean_model = str(model or "").strip()
    clean_audience = str(audience or "").strip()
    clean_purpose = str(purpose or "").strip()
    if not clean_pass:
        raise ValueError("build_artifact_header requires non-empty 'producer_pass'")
    if not clean_chip:
        raise ValueError("build_artifact_header requires non-empty 'chip_id'")
    if not clean_model:
        raise ValueError("build_artifact_header requires non-empty 'model'")
    if not clean_audience:
        raise ValueError("build_artifact_header requires non-empty 'audience'")
    if not clean_purpose:
        raise ValueError("build_artifact_header requires non-empty 'purpose'")

    temp_val = round(float(temperature), 4) if temperature is not None else None
    header: dict[str, Any] = {
        "schema_version": ATTRIBUTION_SCHEMA_VERSION,
        "producer_pass": clean_pass,
        "chip_id": clean_chip,
        "model": clean_model,
        "endpoint": str(endpoint or "").strip(),
        "temperature": temp_val,
        "audience": clean_audience,
        "purpose": clean_purpose,
        "generated_at_utc": _format_utc(now_utc),
    }
    norm_win = _normalize_utc_window(utc_window)
    if norm_win is not None:
        header["utc_window"] = norm_win
    return header


def render_artifact_header_lines(header: dict[str, Any]) -> str:
    """Render a compact, plain-text attribution header block for text/markdown artifacts."""
    lines = [
        "--- ARTIFACT ATTRIBUTION ---",
        f"producer_pass: {header.get('producer_pass', '')}",
        f"chip_model: {header.get('chip_id', '')} / {header.get('model', '')} (temp={header.get('temperature')})",
        f"audience: {header.get('audience', '')} | purpose: {header.get('purpose', '')}",
        f"generated_at_utc: {header.get('generated_at_utc', '')}",
    ]
    if header.get("utc_window"):
        lines.append(f"utc_window: {header['utc_window']}")
    lines.append("----------------------------")
    return "\n".join(lines)
