"""Request-scoped action deduplication keyed on effective action (Pattern §3).

Honest limit: `action_key()` hashes the explicit action name, target, payload,
and (optionally) the bytes of a script file. It cannot inspect external inputs
that a script reads at runtime (environment variables, imported modules, data
files, or working directory). It is a replay guard, not a correctness proof.
Never treat "not replayed" as "verified".
"""

from __future__ import annotations

import hashlib
from pathlib import Path


def action_key(
    action: str,
    target: str | None = "",
    payload: str | None = "",
    script_path: str | Path | None = None,
) -> str:
    """Compute a deterministic SHA-256 key for an effective action.

    Uses null-byte (`\\x00`) separators so ('ab', 'c') cannot collide with
    ('a', 'bc'). When `script_path` is provided, the raw bytes of the script
    are hashed into the key so editing the script produces a new key.
    """
    h = hashlib.sha256()
    for part in (action, str(target or ""), str(payload or "")):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    if script_path is not None:
        h.update(b"\x00")
        script_bytes = Path(script_path).read_bytes()
        h.update(hashlib.sha256(script_bytes).digest())
    return h.hexdigest()


def claim_once(
    seen: dict[tuple[str, str], bool],
    key: str,
    scope: str = "request",
) -> bool:
    """Claim `(scope, key)` once inside the provided `seen` dictionary.

    Returns True on the first claim and False on any subsequent claim within
    the same scope. Always scope `seen` to a single turn/request, never forever.
    """
    scoped = (scope, key)
    if scoped in seen:
        return False
    seen[scoped] = True
    return True
