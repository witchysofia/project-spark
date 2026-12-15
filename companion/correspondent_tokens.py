"""Hashed per-correspondent Bearer token store (`data/correspondent_tokens.json`).

Allows external pull-only correspondents to authenticate with a single high-entropy
secret (`Authorization: Bearer whc_<...>`) — compatible with single-secret credential
vaults — while keeping `COMPANION_PUBLIC_KNOCK_KEY` active on every non-correspondent
route.

Security invariants:
- Plaintext tokens are returned ONCE at issuance/rotation and NEVER persisted on disk.
- Only SHA-256 digests (`token_sha256`) are written to `data/correspondent_tokens.json`,
  verified via constant-time `hmac.compare_digest`.
- Issuing a new token for a username atomically replaces any prior token (instant rotation).
- Tokens are still bound to the Django user account: disabling/deleting the user or
  removing them from the `correspondent` group immediately blocks access.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import os
import secrets
import uuid
from pathlib import Path
from typing import Any

from companion.auth import normalize_username
from companion.config import get_base_dir, get_data_dir
from companion.entities import is_multi_entity_mode

CORRESPONDENT_TOKEN_PREFIX = "whc_"
TOKENS_FILENAME = "correspondent_tokens.json"


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resolve_tokens_path(data_dir: str | Path | None = None) -> Path:
    if data_dir is not None:
        return Path(data_dir) / TOKENS_FILENAME
    if is_multi_entity_mode():
        return get_base_dir() / "data" / TOKENS_FILENAME
    return get_data_dir() / TOKENS_FILENAME


def _hash_token(raw_token: str) -> str:
    return hashlib.sha256(raw_token.encode("utf-8")).hexdigest()


def _load_store(path: Path) -> dict[str, dict[str, Any]]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    tokens = raw.get("tokens") if isinstance(raw, dict) else None
    if not isinstance(tokens, dict):
        return {}
    cleaned: dict[str, dict[str, Any]] = {}
    for uname, meta in tokens.items():
        norm = normalize_username(str(uname or ""))
        if not norm or not isinstance(meta, dict):
            continue
        digest = str(meta.get("token_sha256") or "").strip().lower()
        if len(digest) == 64:
            cleaned[norm] = {
                "token_sha256": digest,
                "created_at_utc": str(meta.get("created_at_utc") or ""),
            }
    return cleaned


def _save_store(path: Path, tokens: dict[str, dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema_version": 1,
        "updated_at_utc": _now_iso(),
        "tokens": tokens,
    }
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def issue_correspondent_token(
    username: str,
    *,
    data_dir: str | Path | None = None,
) -> str:
    """Mint (or rotate) a single-secret Bearer token for `username`. Returns plaintext once."""
    norm = normalize_username(username)
    if not norm:
        raise ValueError("username must be non-empty")
    raw_token = f"{CORRESPONDENT_TOKEN_PREFIX}{secrets.token_urlsafe(32)}"
    path = resolve_tokens_path(data_dir)
    tokens = _load_store(path)
    tokens[norm] = {
        "token_sha256": _hash_token(raw_token),
        "created_at_utc": _now_iso(),
    }
    _save_store(path, tokens)
    return raw_token


def revoke_correspondent_token(
    username: str,
    *,
    data_dir: str | Path | None = None,
) -> bool:
    """Revoke any active Bearer token for `username`. Returns True if one existed."""
    norm = normalize_username(username)
    if not norm:
        return False
    path = resolve_tokens_path(data_dir)
    tokens = _load_store(path)
    if norm not in tokens:
        return False
    del tokens[norm]
    _save_store(path, tokens)
    return True


def verify_correspondent_bearer_token(
    raw_token: str,
    *,
    data_dir: str | Path | None = None,
) -> str | None:
    """Verify a Bearer token in constant time and return the bound normalized username (or None)."""
    token = (raw_token or "").strip()
    if not token or not token.startswith(CORRESPONDENT_TOKEN_PREFIX) or len(token) < 24:
        return None
    candidate_digest = _hash_token(token)
    path = resolve_tokens_path(data_dir)
    tokens = _load_store(path)
    matched_username: str | None = None
    for uname, meta in tokens.items():
        stored_digest = str(meta.get("token_sha256") or "")
        if stored_digest and hmac.compare_digest(candidate_digest, stored_digest):
            matched_username = uname
    return matched_username
