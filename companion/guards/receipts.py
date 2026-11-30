"""Content-hashed producer receipts for attachment safety (fixed Pattern §8).

Producers record the resolved path, SHA-256 digest, byte size, and completion
timestamp of artefacts they just generated. Verification re-hashes the file on
disk so an overwrite at the same path within `max_age_s` is rejected.
"""

from __future__ import annotations

import hashlib
import hmac
import time
from pathlib import Path
from typing import Any

MAX_BYTES: int = 8 * 1024 * 1024


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def record_receipt(
    path: str | Path,
    receipts: dict[str, dict[str, Any]],
    *,
    producer: str = "renderer",
    finished_at: float | None = None,
) -> dict[str, Any]:
    """Record a content-hashed producer receipt for a newly created file."""
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)

    size_bytes = resolved.stat().st_size
    if size_bytes > MAX_BYTES:
        raise ValueError(f"refusing receipt: {size_bytes} bytes over {MAX_BYTES}")

    receipt = {
        "path": str(resolved),
        "sha256": _sha256_file(resolved),
        "size_bytes": size_bytes,
        "finished_at": time.time() if finished_at is None else float(finished_at),
        "producer": producer,
    }
    receipts[str(resolved)] = receipt
    return receipt


def assert_just_produced(
    path: str | Path,
    receipts: dict[str, dict[str, Any]],
    *,
    max_age_s: float = 300.0,
    now: float | None = None,
    max_bytes: int = MAX_BYTES,
) -> Path:
    """Verify `path` matches a fresh, unmodified producer receipt.

    Checks existence, receipt ownership, freshness (`max_age_s`), size limit,
    byte-size equality, and current SHA-256 content hash equality.
    """
    resolved = Path(path).resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)

    rec = receipts.get(str(resolved))
    if rec is None:
        raise PermissionError("refusing: this path was not produced by a known renderer")

    current_time = time.time() if now is None else float(now)
    if current_time - float(rec["finished_at"]) > max_age_s:
        raise PermissionError("refusing: artefact is stale")

    actual_size = resolved.stat().st_size
    if actual_size > max_bytes:
        raise ValueError(f"refusing: {actual_size} bytes over {max_bytes}")

    expected_size = rec.get("size_bytes")
    if expected_size is not None and actual_size != int(expected_size):
        raise PermissionError(
            "refusing: artefact byte size changed after producer receipt was recorded"
        )

    expected_hash = rec.get("sha256")
    if not isinstance(expected_hash, str) or not expected_hash:
        raise PermissionError("refusing: producer receipt is missing content hash")

    actual_hash = _sha256_file(resolved)
    if not hmac.compare_digest(actual_hash, expected_hash):
        raise PermissionError(
            "refusing: artefact content hash mismatch (file modified after receipt)"
        )

    return resolved
