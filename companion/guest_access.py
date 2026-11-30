"""Ephemeral guest passcode access, proxy-safe rate limiting, Unicode confusable
display-name hardening, and `ops.sqlite`-journaled 4-store guest promotion.

Security Invariants:
- `GUEST_ALLOWED_BLOCKS_BASE`: strict LATENT-H4 allowlist shared with `turn_loop.py`.
- Passcode is NEVER stored in plaintext; `data/guest_access.json` stores only a
  salted Django password hash (`make_password` / `check_password`).
- Proxy-agnostic client IP extraction (`resolve_client_ip`): honors
  `X-Forwarded-For` ONLY when `REMOTE_ADDR` matches `settings.TRUSTED_PROXY_IPS`,
  and always walks from the **rightmost** untrusted hop so an attacker cannot
  spoof their IP by prepending fake leftmost headers.
- Dual lockout: `5` failures per IP per 15 minutes -> HTTP `429`; `20` global
  failures across all IPs per 15 minutes -> temporary guest-tab pause + primary
  host security log/UI alert.
- Display-name collision defense: `NFKC` -> `.casefold()` -> homoglyph/confusable
  skeleton + mixed-script check rejects Cyrillic/Greek/fullwidth/leetspeak spoofs
  of reserved names (`host`, `companion`, `admin`, `root`, `system`, `guest`,
  `external`, `shared`, existing accounts).
- Crash-safe 4-store promotion (`promote_guest_account`): executes inside
  `ops.sqlite -> run_operation()`, captures pre-migration snapshots, migrates
  Django `User` + `turns.sqlite -> sessions.owner_username` (NEVER overwriting
  immutable `turns.speaker_username_at_turn` / `turns.trust_tier_at_turn`) +
  `data/library/people/<old>.json` (with backup & `data/changes/` record) +
  `memory_vectors.sqlite` (when present), verifies all 4 stores or runs full
  compensating rollback, and logs a factual migration event to `data/changelog.json`.
"""

from __future__ import annotations

import datetime as dt
import ipaddress
import json
import os
import re
import secrets
import sqlite3
import threading
import time
import unicodedata
import uuid
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.auth.hashers import check_password, make_password
from django.contrib.auth.models import Group
from django.contrib.sessions.models import Session
from django.db import transaction
from django.http import HttpRequest

from companion.auth import EPHEMERAL_GUEST_GROUP, normalize_username
from companion.config import CompanionSettings, get_data_dir, load_companion_config
from companion.guards.db import (
    open_ops_db,
    open_turns_db,
    reassign_sessions_owner,
    run_operation,
)
from companion.logging_store import log_companion_event
from companion.memory.autonomy import (
    _write_backup,
    build_autonomous_change_record,
    resolve_changes_dir,
)
from companion.memory.changelog import record_changelog_event
from companion.memory.library import (
    is_valid_person_username,
    load_library_block,
    parse_library_block,
    resolve_library_dir,
)
from companion.memory.people import CARD_VISIBILITY_NOTICE

# Hard LATENT-H4 Tier 2 allowlist base for non-primary speakers (+ own people/<username>).
GUEST_ALLOWED_BLOCKS_BASE: frozenset[str] = frozenset(
    {"origin", "project", "interests", "beliefs", "reading_log"}
)

# Dual brute-force rate-limit parameters.
IP_MAX_FAILURES: int = 5
GLOBAL_MAX_FAILURES: int = 20
LOCKOUT_WINDOW_SECONDS: int = 15 * 60
GLOBAL_PAUSE_SECONDS: int = 15 * 60

# Reserved names and stems forbidden for ephemeral guest chosen names.
RESERVED_GUEST_NAMES: frozenset[str] = frozenset(
    {
        "host",
        "companion",
        "admin",
        "administrator",
        "root",
        "system",
        "guest",
        "external",
        "shared",
        "owner",
        "primary",
        "moderator",
        "support",
        "staff",
        "superuser",
        "assistant",
    }
)

# Homoglyph / confusable folding table (Cyrillic, Greek, Latin lookalikes, & leetspeak digits).
_CONFUSABLE_MAP: dict[str, str] = {
    # Cyrillic lowercase & uppercase lookalikes
    "\u0430": "a",  # а
    "\u0410": "a",  # А
    "\u0432": "b",  # в
    "\u0412": "b",  # В
    "\u0441": "c",  # с
    "\u0421": "c",  # С
    "\u0435": "e",  # е
    "\u0415": "e",  # Е
    "\u0451": "e",  # ё
    "\u0401": "e",  # Ё
    "\u043d": "h",  # н
    "\u041d": "h",  # Н
    "\u0456": "i",  # і
    "\u0406": "i",  # І
    "\u0457": "i",  # ї
    "\u0407": "i",  # Ї
    "\u0458": "j",  # ј
    "\u0408": "j",  # Ј
    "\u043a": "k",  # к
    "\u041a": "k",  # К
    "\u043c": "m",  # м
    "\u041c": "m",  # М
    "\u043e": "o",  # о
    "\u041e": "o",  # О
    "\u0440": "p",  # р
    "\u0420": "p",  # Р
    "\u0455": "s",  # ѕ
    "\u0405": "s",  # Ѕ
    "\u0442": "t",  # т
    "\u0422": "t",  # Т
    "\u0443": "y",  # у
    "\u0423": "y",  # У
    "\u0445": "x",  # х
    "\u0425": "x",  # Х
    "\u04bb": "h",  # һ
    "\u0501": "d",  # ԁ
    "\u051b": "q",  # ԛ
    "\u051d": "w",  # ԝ
    # Greek lowercase & uppercase lookalikes
    "\u03b1": "a",  # α
    "\u0391": "a",  # Α
    "\u03b2": "b",  # β
    "\u0392": "b",  # Β
    "\u03b5": "e",  # ε
    "\u0395": "e",  # Ε
    "\u03b6": "z",  # ζ
    "\u0396": "z",  # Ζ
    "\u03b7": "n",  # η
    "\u0397": "h",  # Η
    "\u03b9": "i",  # ι
    "\u0399": "i",  # Ι
    "\u03ba": "k",  # κ
    "\u039a": "k",  # Κ
    "\u03bc": "m",  # μ
    "\u039c": "m",  # Μ
    "\u03bd": "v",  # ν
    "\u039d": "n",  # Ν
    "\u03bf": "o",  # ο
    "\u039f": "o",  # Ο
    "\u03c1": "p",  # ρ
    "\u03a1": "p",  # Ρ
    "\u03c2": "s",  # ς
    "\u03c3": "s",  # σ
    "\u03c4": "t",  # τ
    "\u03a4": "t",  # Τ
    "\u03c5": "u",  # υ
    "\u03a5": "y",  # Υ
    "\u03c6": "f",  # φ
    "\u03c7": "x",  # χ
    "\u03a7": "x",  # Χ
    # Common Latin/extended & leetspeak lookalikes
    "\u0131": "i",  # ı (dotless i)
    "\u017f": "s",  # ſ (long s)
    "\u00df": "ss",  # ß
    "0": "o",
    "1": "i",
    "3": "e",
    "4": "a",
    "5": "s",
    "7": "t",
    "$": "s",
    "@": "a",
}

_PASSCODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
_SLUG_RE = re.compile(r"[^a-z0-9]+")
_STATE_LOCK = threading.Lock()


class GuestNameRejectedError(ValueError):
    """Raised when a chosen guest display name fails Unicode/collision hardening."""


@dataclass(frozen=True)
class PasscodeCheckResult:
    allowed: bool
    status_code: int
    reason: str
    message: str
    client_ip: str = ""
    retry_after_seconds: int = 0


def resolve_guest_access_path(config_path: str | Path | None = None) -> Path:
    if config_path is not None:
        return Path(config_path)
    return get_data_dir() / "guest_access.json"


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    _atomic_write_text(
        path,
        json.dumps(data, indent=2, ensure_ascii=False) + "\n",
    )


def _default_guest_state() -> dict[str, Any]:
    return {
        "enabled": False,
        "passcode_hash": "",
        "rotated_at_utc": "",
        "guest_tab_paused_until": 0.0,
        "guest_tab_pause_reason": "",
        "last_alert_utc": "",
        "ip_failures": {},
        "global_failures": [],
    }


def load_guest_access_state(config_path: str | Path | None = None) -> dict[str, Any]:
    path = resolve_guest_access_path(config_path)
    if not path.is_file():
        return _default_guest_state()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return _default_guest_state()
    if not isinstance(raw, dict):
        return _default_guest_state()
    state = _default_guest_state()
    state.update(
        {
            "enabled": bool(raw.get("enabled", False)),
            "passcode_hash": str(raw.get("passcode_hash") or ""),
            "rotated_at_utc": str(raw.get("rotated_at_utc") or ""),
            "guest_tab_paused_until": float(raw.get("guest_tab_paused_until") or 0.0),
            "guest_tab_pause_reason": str(raw.get("guest_tab_pause_reason") or ""),
            "last_alert_utc": str(raw.get("last_alert_utc") or ""),
            "ip_failures": dict(raw.get("ip_failures") or {})
            if isinstance(raw.get("ip_failures"), dict)
            else {},
            "global_failures": list(raw.get("global_failures") or [])
            if isinstance(raw.get("global_failures"), list)
            else [],
        }
    )
    return state


def get_guest_access_public_status(
    *,
    config_path: str | Path | None = None,
    now_epoch: float | None = None,
) -> dict[str, bool]:
    state = load_guest_access_state(config_path)
    now_ts = time.time() if now_epoch is None else float(now_epoch)
    enabled = bool(state["enabled"]) and bool(state["passcode_hash"])
    paused = float(state.get("guest_tab_paused_until") or 0.0) > now_ts
    return {"enabled": enabled, "paused": paused}


def _utc_now(now_utc: dt.datetime | None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def set_guest_passcode(
    raw_passcode: str,
    *,
    enabled: bool = True,
    config_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    cleaned = str(raw_passcode or "").strip()
    if len(cleaned) < 8:
        raise ValueError("guest passcode must be at least 8 characters long")
    now_dt = _utc_now(now_utc)
    path = resolve_guest_access_path(config_path)
    with _STATE_LOCK:
        state = load_guest_access_state(path)
        state["enabled"] = bool(enabled)
        state["passcode_hash"] = make_password(cleaned)
        state["rotated_at_utc"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        state["guest_tab_paused_until"] = 0.0
        state["guest_tab_pause_reason"] = ""
        state["ip_failures"] = {}
        state["global_failures"] = []
        _atomic_write_json(path, state)
    return state


def rotate_guest_passcode(
    *,
    custom_passcode: str | None = None,
    config_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> tuple[str, dict[str, Any]]:
    if custom_passcode is not None and custom_passcode.strip():
        plaintext = custom_passcode.strip()
    else:
        groups = [
            "".join(secrets.choice(_PASSCODE_ALPHABET) for _ in range(4))
            for _ in range(4)
        ]
        plaintext = "-".join(groups)
    state = set_guest_passcode(
        plaintext,
        enabled=True,
        config_path=config_path,
        now_utc=now_utc,
    )
    return plaintext, state


def disable_guest_passcode(
    *,
    config_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    _ = now_utc
    path = resolve_guest_access_path(config_path)
    with _STATE_LOCK:
        state = load_guest_access_state(path)
        state["enabled"] = False
        _atomic_write_json(path, state)
    return state


def resume_guest_tab(
    *,
    config_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    _ = now_utc
    path = resolve_guest_access_path(config_path)
    with _STATE_LOCK:
        state = load_guest_access_state(path)
        state["guest_tab_paused_until"] = 0.0
        state["guest_tab_pause_reason"] = ""
        state["global_failures"] = []
        _atomic_write_json(path, state)
    return state


# ---------------------------------------------------------------------------
# Proxy-agnostic client IP resolution & dual brute-force rate limiting
# ---------------------------------------------------------------------------


def _parse_ip(raw: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address | None:
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    if cleaned.startswith("[") and "]" in cleaned:
        cleaned = cleaned[1 : cleaned.index("]")]
    elif cleaned.count(":") == 1 and "." in cleaned:
        # IPv4 with port `1.2.3.4:54321`
        cleaned = cleaned.split(":", 1)[0]
    try:
        return ipaddress.ip_address(cleaned)
    except ValueError:
        return None


def _is_trusted_proxy(
    ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address,
    trusted_specs: Iterable[str],
) -> bool:
    for raw_spec in trusted_specs:
        spec = str(raw_spec or "").strip()
        if not spec:
            continue
        try:
            net = ipaddress.ip_network(spec, strict=False)
            if ip_obj.version == net.version and ip_obj in net:
                return True
        except ValueError:
            continue
    return False


def resolve_client_ip(
    request: HttpRequest,
    *,
    trusted_proxy_ips: Iterable[str] | None = None,
) -> str:
    """Resolve client IP safely behind reverse proxies using rightmost untrusted hop.

    - If `REMOTE_ADDR` is NOT in `TRUSTED_PROXY_IPS`, ignore `X-Forwarded-For`
      completely and return `REMOTE_ADDR`.
    - If `REMOTE_ADDR` IS trusted, parse `X-Forwarded-For` from **right to left**
      and return the first hop that is NOT itself a trusted proxy. This prevents
      clients from bypassing per-IP rate limits by prepending spoofed leftmost IPs.
    """
    trusted = (
        tuple(trusted_proxy_ips)
        if trusted_proxy_ips is not None
        else tuple(getattr(settings, "TRUSTED_PROXY_IPS", ("127.0.0.1", "::1")))
    )
    remote_raw = str(request.META.get("REMOTE_ADDR") or "").strip()
    remote_ip = _parse_ip(remote_raw)
    if remote_ip is None:
        return remote_raw or "unknown"

    if not _is_trusted_proxy(remote_ip, trusted):
        return str(remote_ip)

    xff_raw = str(request.META.get("HTTP_X_FORWARDED_FOR") or "").strip()
    if not xff_raw:
        return str(remote_ip)

    hops = [part.strip() for part in xff_raw.split(",") if part.strip()]
    for hop in reversed(hops):
        hop_ip = _parse_ip(hop)
        if hop_ip is None:
            continue
        if not _is_trusted_proxy(hop_ip, trusted):
            return str(hop_ip)

    return str(remote_ip)


def _prune_window(timestamps: Iterable[Any], *, cutoff: float) -> list[float]:
    kept: list[float] = []
    for item in timestamps:
        try:
            val = float(item)
        except (TypeError, ValueError):
            continue
        if val >= cutoff:
            kept.append(val)
    return kept


def verify_guest_passcode(
    raw_passcode: str,
    *,
    client_ip: str,
    config_path: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> PasscodeCheckResult:
    """Verify guest passcode with dual lockout (`5`/IP/15m and `20` global/15m)."""
    now_dt = _utc_now(now_utc)
    now_ts = now_dt.timestamp()
    cutoff = now_ts - LOCKOUT_WINDOW_SECONDS
    ip_key = (client_ip or "unknown").strip() or "unknown"
    path = resolve_guest_access_path(config_path)

    with _STATE_LOCK:
        state = load_guest_access_state(path)
        if not state["enabled"] or not state["passcode_hash"]:
            return PasscodeCheckResult(
                allowed=False,
                status_code=403,
                reason="disabled",
                message="Guest passcode access is currently disabled.",
                client_ip=ip_key,
            )

        # Prune stale failure timestamps across IP buckets and global window.
        pruned_ips: dict[str, list[float]] = {}
        for k, raw_list in state["ip_failures"].items():
            if isinstance(raw_list, list):
                kept = _prune_window(raw_list, cutoff=cutoff)
                if kept:
                    pruned_ips[str(k)] = kept
        global_list = _prune_window(state["global_failures"], cutoff=cutoff)
        state["ip_failures"] = pruned_ips
        state["global_failures"] = global_list

        # 1. Check active global pause BEFORE verifying passcode.
        paused_until = float(state.get("guest_tab_paused_until") or 0.0)
        if paused_until > now_ts:
            retry_s = max(1, int(round(paused_until - now_ts)))
            _atomic_write_json(path, state)
            return PasscodeCheckResult(
                allowed=False,
                status_code=429,
                reason="global_lockout",
                message="Guest access is temporarily paused due to repeated failed attempts.",
                client_ip=ip_key,
                retry_after_seconds=retry_s,
            )

        # 2. Check per-IP ceiling BEFORE verifying passcode.
        ip_list = list(pruned_ips.get(ip_key, []))
        if len(ip_list) >= IP_MAX_FAILURES:
            oldest = min(ip_list)
            retry_s = max(1, int(round((oldest + LOCKOUT_WINDOW_SECONDS) - now_ts)))
            _atomic_write_json(path, state)
            return PasscodeCheckResult(
                allowed=False,
                status_code=429,
                reason="ip_lockout",
                message="Too many failed guest passcode attempts from this address. Please wait 15 minutes.",
                client_ip=ip_key,
                retry_after_seconds=retry_s,
            )

        # 3. Timing-safe salted Django password hash verification.
        candidate = str(raw_passcode or "").strip()
        if candidate and check_password(candidate, state["passcode_hash"]):
            pruned_ips.pop(ip_key, None)
            state["ip_failures"] = pruned_ips
            _atomic_write_json(path, state)
            return PasscodeCheckResult(
                allowed=True,
                status_code=200,
                reason="ok",
                message="Passcode accepted.",
                client_ip=ip_key,
            )

        # 4. Record failure and enforce dual lockout thresholds.
        ip_list.append(now_ts)
        pruned_ips[ip_key] = ip_list
        global_list.append(now_ts)
        state["ip_failures"] = pruned_ips
        state["global_failures"] = global_list

        if len(global_list) >= GLOBAL_MAX_FAILURES:
            state["guest_tab_paused_until"] = now_ts + GLOBAL_PAUSE_SECONDS
            state["guest_tab_pause_reason"] = (
                f"Global failure ceiling ({GLOBAL_MAX_FAILURES} failures in 15m) reached."
            )
            state["last_alert_utc"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            _atomic_write_json(path, state)
            log_companion_event(
                category="security",
                level="warning",
                message=(
                    f"Guest passcode login paused for {GLOBAL_PAUSE_SECONDS // 60}m after "
                    f"{len(global_list)} global failed attempts across {len(pruned_ips)} IP(s)."
                ),
                detail={
                    "event": "guest_passcode_global_lockout",
                    "global_failures_15m": len(global_list),
                    "distinct_ips": len(pruned_ips),
                    "trigger_ip": ip_key,
                    "paused_until_utc": _utc_now(
                        dt.datetime.fromtimestamp(
                            state["guest_tab_paused_until"], tz=dt.timezone.utc
                        )
                    ).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
                logs_dir=logs_dir,
                now_utc=now_dt,
            )
            return PasscodeCheckResult(
                allowed=False,
                status_code=429,
                reason="global_lockout",
                message="Guest access is temporarily paused due to repeated failed attempts.",
                client_ip=ip_key,
                retry_after_seconds=GLOBAL_PAUSE_SECONDS,
            )

        _atomic_write_json(path, state)
        if len(ip_list) >= IP_MAX_FAILURES:
            return PasscodeCheckResult(
                allowed=False,
                status_code=429,
                reason="ip_lockout",
                message="Too many failed guest passcode attempts from this address. Please wait 15 minutes.",
                client_ip=ip_key,
                retry_after_seconds=LOCKOUT_WINDOW_SECONDS,
            )

        return PasscodeCheckResult(
            allowed=False,
            status_code=403,
            reason="invalid_passcode",
            message="Invalid guest passcode.",
            client_ip=ip_key,
        )


# ---------------------------------------------------------------------------
# Unicode-hardened display-name check & ephemeral username minting
# ---------------------------------------------------------------------------


def _script_bucket(ch: str) -> str | None:
    if not ch.isalpha():
        return None
    name = unicodedata.name(ch, "")
    if "LATIN" in name:
        return "LATIN"
    if "CYRILLIC" in name:
        return "CYRILLIC"
    if "GREEK" in name:
        return "GREEK"
    if "ARABIC" in name:
        return "ARABIC"
    if "HEBREW" in name:
        return "HEBREW"
    if "CJK" in name or "HIRAGANA" in name or "KATAKANA" in name or "HANGUL" in name:
        return "EAST_ASIAN"
    return "OTHER"


def confusable_skeleton(text: str) -> str:
    """Fold NFKC + diacritics + homoglyphs + leetspeak into a collision-check skeleton."""
    nfkc = unicodedata.normalize("NFKC", str(text or ""))
    # Decompose diacritics and drop combining marks (`Mn`).
    nfd = unicodedata.normalize("NFD", nfkc)
    stripped = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    folded_chars: list[str] = []
    for ch in stripped.casefold():
        mapped = _CONFUSABLE_MAP.get(ch, ch)
        for mch in mapped:
            if mch.isalnum():
                folded_chars.append(mch)
    return "".join(folded_chars)


def normalize_and_check_guest_name(
    chosen_name: str,
    *,
    existing_usernames: Iterable[str] = (),
    existing_display_names: Iterable[str] = (),
    companion_cfg: CompanionSettings | None = None,
) -> str:
    """Validate an ephemeral guest's chosen display name against Unicode & collision spoofs."""
    raw = str(chosen_name or "")
    for ch in raw:
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Cc", "Cs", "Co", "Cn"):
            raise GuestNameRejectedError(
                "Display name contains forbidden invisible or control characters."
            )

    normalized = " ".join(unicodedata.normalize("NFKC", raw).split()).strip()
    if len(normalized) < 2 or len(normalized) > 32:
        raise GuestNameRejectedError("Display name must be between 2 and 32 characters.")

    # Reject mixed-script spoofing (e.g. Latin + Cyrillic or Latin + Greek).
    scripts = {b for ch in normalized if (b := _script_bucket(ch)) is not None}
    if len(scripts) > 1 and (
        {"LATIN", "CYRILLIC"} <= scripts
        or {"LATIN", "GREEK"} <= scripts
        or {"CYRILLIC", "GREEK"} <= scripts
    ):
        raise GuestNameRejectedError(
            "Display name mixes conflicting scripts (homoglyph spoofing is not permitted)."
        )

    folded = normalized.casefold()
    skeleton = confusable_skeleton(normalized)
    if len(skeleton) < 2:
        raise GuestNameRejectedError("Display name must contain at least 2 letters or digits.")

    cfg = companion_cfg if companion_cfg is not None else load_companion_config()
    blocked_raw: list[str] = list(RESERVED_GUEST_NAMES)
    blocked_raw.extend(
        [
            cfg.name,
            cfg.primary_username,
            cfg.primary_display_name,
        ]
    )
    if cfg.last_name:
        blocked_raw.append(cfg.last_name)
        blocked_raw.append(f"{cfg.name} {cfg.last_name}")
    blocked_raw.extend(str(u) for u in existing_usernames if u)
    blocked_raw.extend(str(d) for d in existing_display_names if d)

    blocked_folded: set[str] = set()
    blocked_skeletons: set[str] = set()
    for item in blocked_raw:
        item_norm = " ".join(unicodedata.normalize("NFKC", str(item)).split()).strip()
        if not item_norm:
            continue
        blocked_folded.add(item_norm.casefold())
        sk = confusable_skeleton(item_norm)
        if sk:
            blocked_skeletons.add(sk)

    if folded in blocked_folded or skeleton in blocked_skeletons:
        raise GuestNameRejectedError(
            "That name is reserved or too similar to an existing account. Please choose another name."
        )

    return normalized


def mint_ephemeral_guest_username(
    display_name: str,
    *,
    existing_usernames: Iterable[str] = (),
) -> str:
    """Mint a unique `guest_<slug>_<4hex>` username."""
    ascii_folded = (
        unicodedata.normalize("NFKD", unicodedata.normalize("NFKC", display_name))
        .encode("ascii", "ignore")
        .decode("ascii")
        .lower()
    )
    slug = _SLUG_RE.sub("", ascii_folded)[:16] or "visitor"
    existing_set = {normalize_username(u) for u in existing_usernames if u}
    for _ in range(64):
        candidate = f"guest_{slug}_{secrets.token_hex(2)}"
        if candidate not in existing_set and is_valid_person_username(candidate):
            return candidate
    raise RuntimeError("failed to mint unique ephemeral guest username")


def create_ephemeral_guest_user(
    display_name: str,
    *,
    existing_usernames: Iterable[str] = (),
) -> Any:
    """Create a Django User inside the `ephemeral_guest` group with an unusable password."""
    User = get_user_model()
    all_existing = set(existing_usernames) | set(
        User.objects.values_list("username", flat=True)
    )
    username = mint_ephemeral_guest_username(display_name, existing_usernames=all_existing)
    with transaction.atomic():
        group, _ = Group.objects.get_or_create(name=EPHEMERAL_GUEST_GROUP)
        user = User(
            username=username,
            first_name=display_name[:150],
            is_active=True,
            is_staff=False,
            is_superuser=False,
        )
        user.set_unusable_password()
        user.save()
        user.groups.add(group)
    return user


# ---------------------------------------------------------------------------
# Ephemeral guest listing & immediate revocation
# ---------------------------------------------------------------------------


def _invalidate_user_sessions(user_pk: Any) -> int:
    """Delete all active Django sessions belonging to `user_pk`."""
    target_uid = str(user_pk)
    removed = 0
    for sess in Session.objects.all():
        try:
            decoded = sess.get_decoded()
        except Exception:
            continue
        if str(decoded.get("_auth_user_id") or "") == target_uid:
            sess.delete()
            removed += 1
    return removed


def revoke_ephemeral_guest(username: str) -> dict[str, Any]:
    """Deactivate an ephemeral guest user and immediately invalidate their sessions."""
    cleaned = normalize_username(username)
    User = get_user_model()
    try:
        user = User.objects.get(username=cleaned)
    except User.DoesNotExist as exc:
        raise KeyError(f"user not found: {cleaned!r}") from exc
    if not user.groups.filter(name=EPHEMERAL_GUEST_GROUP).exists():
        raise PermissionError(f"user {cleaned!r} is not in the {EPHEMERAL_GUEST_GROUP!r} group")
    user.is_active = False
    user.set_unusable_password()
    user.save(update_fields=["is_active", "password"])
    invalidated = _invalidate_user_sessions(user.pk)
    return {
        "status": "revoked",
        "username": cleaned,
        "sessions_invalidated": invalidated,
    }


def list_ephemeral_guests(
    *,
    turns_db_path: str | Path | None = None,
    library_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List ephemeral guest accounts with session counts and person-card status."""
    User = get_user_model()
    users = list(
        User.objects.filter(groups__name=EPHEMERAL_GUEST_GROUP)
        .distinct()
        .order_by("-date_joined")
    )
    if not users:
        return []

    sess_counts: dict[str, int] = {}
    turn_counts: dict[str, int] = {}
    con = open_turns_db(turns_db_path)
    try:
        for row in con.execute(
            "SELECT owner_username, COUNT(*) AS cnt FROM sessions GROUP BY owner_username"
        ).fetchall():
            sess_counts[str(row["owner_username"])] = int(row["cnt"])
        for row in con.execute(
            "SELECT s.owner_username, COUNT(t.turn_id) AS cnt "
            "FROM sessions s JOIN turns t ON t.session_id = s.session_id "
            "WHERE t.status = 'done' GROUP BY s.owner_username"
        ).fetchall():
            turn_counts[str(row["owner_username"])] = int(row["cnt"])
    finally:
        con.close()

    lib_dir = resolve_library_dir(library_dir)
    out: list[dict[str, Any]] = []
    for u in users:
        uname = normalize_username(u.username)
        card_file = lib_dir / "people" / f"{uname}.json"
        out.append(
            {
                "username": uname,
                "display_name": (u.get_full_name() or u.first_name or uname),
                "is_active": bool(u.is_active),
                "date_joined_utc": u.date_joined.astimezone(dt.timezone.utc).strftime(
                    "%Y-%m-%d %H:%M UTC"
                )
                if getattr(u, "date_joined", None)
                else "",
                "session_count": sess_counts.get(uname, 0),
                "turn_count": turn_counts.get(uname, 0),
                "has_person_card": card_file.is_file(),
            }
        )
    return out


# ---------------------------------------------------------------------------
# Crash-safe 4-store journaled promotion (`ops.sqlite -> run_operation`)
# ---------------------------------------------------------------------------


def _resolve_vectors_db_path(
    vectors_db_path: str | Path | None,
    *,
    turns_db_path: str | Path | None,
) -> Path:
    if vectors_db_path is not None:
        return Path(vectors_db_path)
    if turns_db_path is not None:
        return Path(turns_db_path).parent / "memory_vectors.sqlite"
    return get_data_dir() / "db" / "memory_vectors.sqlite"


def _snapshot_vector_owner_rows(
    vectors_path: Path,
    owner_scope: str,
) -> dict[str, list[Any]]:
    if not vectors_path.is_file():
        return {}
    con = sqlite3.connect(str(vectors_path), isolation_level=None)
    con.row_factory = sqlite3.Row
    try:
        tables = {
            str(r["name"])
            for r in con.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        snap: dict[str, list[Any]] = {}
        for tbl, pk_col in (("stm_memories", "stm_id"), ("ltm_memories", "ltm_id")):
            if tbl not in tables:
                continue
            cols = {
                str(r["name"])
                for r in con.execute(f"PRAGMA table_info({tbl})").fetchall()
            }
            if "owner_scope" not in cols or pk_col not in cols:
                continue
            rows = con.execute(
                f"SELECT {pk_col} FROM {tbl} WHERE owner_scope = ?",
                (owner_scope,),
            ).fetchall()
            snap[tbl] = [r[pk_col] for r in rows]
        return snap
    finally:
        con.close()


def _rewrite_vector_owner_rows(
    vectors_path: Path,
    *,
    snapshot: dict[str, list[Any]],
    target_owner: str,
) -> int:
    if not vectors_path.is_file() or not snapshot:
        return 0
    total = 0
    con = sqlite3.connect(str(vectors_path), isolation_level=None)
    try:
        con.execute("BEGIN IMMEDIATE")
        for tbl, pk_col in (("stm_memories", "stm_id"), ("ltm_memories", "ltm_id")):
            ids = snapshot.get(tbl) or []
            if not ids:
                continue
            placeholders = ",".join("?" for _ in ids)
            cur = con.execute(
                f"UPDATE {tbl} SET owner_scope = ? WHERE {pk_col} IN ({placeholders})",
                [target_owner, *ids],
            )
            total += int(cur.rowcount)
        con.execute("COMMIT")
    except Exception:
        if con.in_transaction:
            con.execute("ROLLBACK")
        raise
    finally:
        con.close()
    return total


def _count_vector_owner_rows(vectors_path: Path, owner_scope: str) -> int:
    snap = _snapshot_vector_owner_rows(vectors_path, owner_scope)
    return sum(len(v) for v in snap.values())


def recover_interrupted_promotion(
    old_username: str,
    new_username: str,
    *,
    turns_db_path: str | Path | None = None,
    ops_db_path: str | Path | None = None,
    library_dir: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Inspect and clear an interrupted `'running'` promotion op after verifying clean rollback."""
    old_u = normalize_username(old_username)
    new_u = normalize_username(new_username)
    op_key = f"guest:promote:{old_u}->{new_u}"

    User = get_user_model()
    old_exists = User.objects.filter(username=old_u).exists()
    new_exists = User.objects.filter(username=new_u).exists()
    if not old_exists or new_exists:
        raise RuntimeError(
            f"cannot safely reset {op_key!r}: Django user state is inconsistent "
            f"(old_exists={old_exists}, new_exists={new_exists}); inspect manually"
        )

    turns_con = open_turns_db(turns_db_path)
    try:
        new_sess_cnt = int(
            turns_con.execute(
                "SELECT COUNT(*) AS c FROM sessions WHERE owner_username = ?",
                (new_u,),
            ).fetchone()["c"]
        )
    finally:
        turns_con.close()
    if new_sess_cnt > 0:
        raise RuntimeError(
            f"cannot safely reset {op_key!r}: turns.sqlite still has {new_sess_cnt} session(s) "
            f"owned by {new_u!r}"
        )

    lib_dir = resolve_library_dir(library_dir)
    if (lib_dir / "people" / f"{new_u}.json").is_file():
        raise RuntimeError(
            f"cannot safely reset {op_key!r}: people/{new_u}.json still exists on disk"
        )

    v_path = _resolve_vectors_db_path(vectors_db_path, turns_db_path=turns_db_path)
    if v_path.is_file() and _count_vector_owner_rows(v_path, new_u) > 0:
        raise RuntimeError(
            f"cannot safely reset {op_key!r}: memory_vectors.sqlite still has rows for {new_u!r}"
        )

    ops_con = open_ops_db(ops_db_path)
    try:
        ops_con.execute("BEGIN IMMEDIATE")
        row = ops_con.execute(
            "SELECT state, detail FROM operations WHERE key = ?",
            (op_key,),
        ).fetchone()
        if row is None or row["state"] != "running":
            ops_con.execute("ROLLBACK")
            return {"status": "nothing_to_recover", "op_key": op_key}
        now_ts = time.time()
        archive_key = f"{op_key}:rolled_back:{int(now_ts)}_{uuid.uuid4().hex[:6]}"
        ops_con.execute(
            "INSERT INTO operations(key, state, detail, updated_at) VALUES (?, 'rolled_back', ?, ?)",
            (archive_key, str(row["detail"] or ""), now_ts),
        )
        ops_con.execute(
            "DELETE FROM operations WHERE key = ? AND state = 'running'",
            (op_key,),
        )
        ops_con.execute("COMMIT")
        return {
            "status": "recovered",
            "op_key": op_key,
            "archived_key": archive_key,
        }
    except Exception:
        if ops_con.in_transaction:
            ops_con.execute("ROLLBACK")
        raise
    finally:
        ops_con.close()


def promote_guest_account(
    old_username: str,
    new_username: str,
    *,
    new_password: str,
    new_display_name: str = "",
    turns_db_path: str | Path | None = None,
    ops_db_path: str | Path | None = None,
    library_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    changelog_path: str | Path | None = None,
    companion_cfg: CompanionSettings | None = None,
    now_utc: dt.datetime | None = None,
    _fault_hook: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Crash-safe, `ops.sqlite`-journaled 4-store promotion of an ephemeral guest to `permanent_user`.

    Guarantees:
    - Runs strictly inside `ops.sqlite -> run_operation(key=f"guest:promote:{old}->{new}")`.
    - Captures pre-migration snapshots across all 4 stores (Django `User`,
      `turns.sqlite`, `data/library/people/`, and `memory_vectors.sqlite` when present).
    - Updates `sessions.owner_username` ONLY — **NEVER** modifies immutable
      `turns.speaker_username_at_turn` or `turns.trust_tier_at_turn`.
    - On any mid-flight error, executes compensating rollback across every mutated
      store before re-raising so `ops.sqlite` flags `'running'` for audit.
    - Records an auditable migration event in `data/changelog.json` on completion.
    """
    old_u = normalize_username(old_username)
    new_u = normalize_username(new_username)
    cfg = companion_cfg if companion_cfg is not None else load_companion_config()

    if not old_u or not new_u:
        raise ValueError("old_username and new_username must be non-empty")
    if old_u == new_u:
        raise ValueError("new_username must differ from the ephemeral guest username")
    if not is_valid_person_username(new_u):
        raise ValueError(f"invalid permanent username {new_u!r}")
    if new_u in RESERVED_GUEST_NAMES or new_u == normalize_username(cfg.primary_username):
        raise ValueError(f"username {new_u!r} is reserved")
    if not new_password or len(new_password) < 8:
        raise ValueError("new_password must be at least 8 characters long")

    User = get_user_model()
    try:
        user = User.objects.get(username=old_u)
    except User.DoesNotExist as exc:
        raise KeyError(f"ephemeral guest user not found: {old_u!r}") from exc
    if not user.groups.filter(name=EPHEMERAL_GUEST_GROUP).exists():
        raise PermissionError(
            f"user {old_u!r} is not an ephemeral guest (missing {EPHEMERAL_GUEST_GROUP!r} group)"
        )
    if User.objects.filter(username=new_u).exists():
        raise ValueError(f"target username {new_u!r} already exists")

    lib_dir = resolve_library_dir(library_dir)
    people_dir = lib_dir / "people"
    old_card_path = people_dir / f"{old_u}.json"
    new_card_path = people_dir / f"{new_u}.json"
    if new_card_path.is_file():
        raise ValueError(
            f"target person card people/{new_u}.json already exists; resolve collision before promoting"
        )

    now_dt = _utc_now(now_utc)
    now_iso = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    today_iso = now_dt.date().isoformat()
    v_path = _resolve_vectors_db_path(vectors_db_path, turns_db_path=turns_db_path)

    op_key = f"guest:promote:{old_u}->{new_u}"
    ops_con = open_ops_db(ops_db_path)
    try:
        def _execute() -> dict[str, Any]:
            # --- Phase 1: Capture pre-migration snapshots across all 4 stores ---
            u_snap = {
                "pk": user.pk,
                "username": user.username,
                "first_name": user.first_name,
                "password": user.password,
                "is_active": user.is_active,
                "groups": list(user.groups.values_list("name", flat=True)),
            }

            turns_con = open_turns_db(turns_db_path)
            try:
                sess_rows = turns_con.execute(
                    "SELECT session_id FROM sessions WHERE owner_username = ?",
                    (old_u,),
                ).fetchall()
                session_ids = [str(r["session_id"]) for r in sess_rows]
                turn_prov_before: dict[str, tuple[str, str]] = {}
                if session_ids:
                    placeholders = ",".join("?" for _ in session_ids)
                    for trow in turns_con.execute(
                        f"SELECT turn_id, speaker_username_at_turn, trust_tier_at_turn "
                        f"FROM turns WHERE session_id IN ({placeholders})",
                        session_ids,
                    ).fetchall():
                        turn_prov_before[str(trow["turn_id"])] = (
                            str(trow["speaker_username_at_turn"]),
                            str(trow["trust_tier_at_turn"]),
                        )
            finally:
                turns_con.close()

            old_card_raw: str | None = (
                old_card_path.read_text(encoding="utf-8")
                if old_card_path.is_file()
                else None
            )
            vector_snap = _snapshot_vector_owner_rows(v_path, old_u)

            mutated_django = False
            mutated_turns = False
            mutated_card = False
            mutated_vectors = False
            change_file_written: Path | None = None
            backup_path_val: str | None = None
            change_id = f"chg_{uuid.uuid4().hex[:12]}"

            try:
                # --- Step 1: Upgrade Django User ---
                with transaction.atomic():
                    fresh_user = User.objects.select_for_update().get(pk=u_snap["pk"])
                    fresh_user.username = new_u
                    if new_display_name.strip():
                        fresh_user.first_name = new_display_name.strip()[:150]
                    fresh_user.is_active = True
                    fresh_user.set_password(new_password)
                    fresh_user.save()
                    eph_group = Group.objects.filter(name=EPHEMERAL_GUEST_GROUP).first()
                    if eph_group is not None:
                        fresh_user.groups.remove(eph_group)
                _invalidate_user_sessions(u_snap["pk"])
                mutated_django = True
                if _fault_hook is not None:
                    _fault_hook("after_django_user")

                # --- Step 2: Re-scope turns.sqlite sessions ONLY (turns immutable!) ---
                turns_con = open_turns_db(turns_db_path)
                try:
                    moved_sessions = reassign_sessions_owner(
                        turns_con,
                        old_owner=old_u,
                        new_owner=new_u,
                        session_ids=session_ids,
                    )
                finally:
                    turns_con.close()
                mutated_turns = True
                if _fault_hook is not None:
                    _fault_hook("after_turns_db")

                # --- Step 3: Migrate people/<old_u>.json -> people/<new_u>.json ---
                card_migrated = False
                if old_card_raw is not None:
                    backup_file = _write_backup(
                        block_id=f"people/{old_u}",
                        change_id=change_id,
                        original_content=old_card_raw,
                        backups_dir=backups_dir,
                        now_utc=now_dt,
                    )
                    backup_path_val = str(backup_file)

                    parsed_old = parse_library_block(json.loads(old_card_raw))
                    card_dict = parsed_old.to_dict()
                    card_dict["id"] = f"people/{new_u}"
                    vis_notice = CARD_VISIBILITY_NOTICE.format(username=new_u)
                    label = (
                        new_display_name.strip()
                        or str(u_snap["first_name"] or "").strip()
                        or new_u
                    )
                    card_dict["summary"] = (
                        f"{cfg.effective_name}'s own notes about {label} (@{new_u}; promoted from "
                        f"ephemeral @{old_u} on {today_iso}). {vis_notice}"
                    )
                    validated_new = parse_library_block(card_dict)
                    after_json = (
                        json.dumps(validated_new.to_dict(), indent=2, ensure_ascii=False)
                        + "\n"
                    )

                    _atomic_write_text(new_card_path, after_json)
                    old_card_path.unlink(missing_ok=True)
                    mutated_card = True
                    card_migrated = True

                    change_rec = build_autonomous_change_record(
                        change_id=change_id,
                        block_id=f"people/{new_u}",
                        target_path=f"data/library/people/{new_u}.json",
                        operation="promote_person_card",
                        payload={"old_username": old_u, "new_username": new_u},
                        rationale=f"Promoted ephemeral guest @{old_u} to permanent user @{new_u}",
                        source="guest_promotion",
                        before_json=old_card_raw,
                        after_json=after_json,
                        backup_path=backup_path_val,
                        diff={
                            "action": "migrated",
                            "before": f"people/{old_u}",
                            "after": f"people/{new_u}",
                        },
                        now_utc=now_dt,
                    )
                    cdir = resolve_changes_dir(changes_dir)
                    cdir.mkdir(parents=True, exist_ok=True)
                    change_file_written = cdir / f"{change_id}.json"
                    _atomic_write_json(change_file_written, change_rec)

                if _fault_hook is not None:
                    _fault_hook("after_person_card")

                # --- Step 4: Re-scope memory_vectors.sqlite if present ---
                vectors_migrated = 0
                if vector_snap:
                    vectors_migrated = _rewrite_vector_owner_rows(
                        v_path,
                        snapshot=vector_snap,
                        target_owner=new_u,
                    )
                    mutated_vectors = True
                if _fault_hook is not None:
                    _fault_hook("after_vectors_db")

                # --- Step 5: Post-migration verification across all 4 stores ---
                verified_user = User.objects.get(username=new_u)
                if verified_user.groups.filter(name=EPHEMERAL_GUEST_GROUP).exists():
                    raise RuntimeError(
                        "verification failed: promoted user still in ephemeral_guest group"
                    )
                if User.objects.filter(username=old_u).exists():
                    raise RuntimeError(
                        "verification failed: old ephemeral username still exists"
                    )

                turns_con = open_turns_db(turns_db_path)
                try:
                    rem_old = int(
                        turns_con.execute(
                            "SELECT COUNT(*) AS c FROM sessions WHERE owner_username = ?",
                            (old_u,),
                        ).fetchone()["c"]
                    )
                    if rem_old != 0:
                        raise RuntimeError(
                            "verification failed: sessions still owned by old_username"
                        )
                    if session_ids:
                        placeholders = ",".join("?" for _ in session_ids)
                        for trow in turns_con.execute(
                            f"SELECT turn_id, speaker_username_at_turn, trust_tier_at_turn "
                            f"FROM turns WHERE session_id IN ({placeholders})",
                            session_ids,
                        ).fetchall():
                            tid = str(trow["turn_id"])
                            expected = turn_prov_before.get(tid)
                            actual = (
                                str(trow["speaker_username_at_turn"]),
                                str(trow["trust_tier_at_turn"]),
                            )
                            if expected is not None and actual != expected:
                                raise RuntimeError(
                                    f"verification failed: immutable turn provenance mutated on {tid}"
                                )
                finally:
                    turns_con.close()

                if card_migrated:
                    if load_library_block(f"people/{new_u}", library_dir=lib_dir) is None:
                        raise RuntimeError(
                            "verification failed: migrated person card unreadable"
                        )
                    if old_card_path.is_file():
                        raise RuntimeError(
                            "verification failed: old person card still on disk"
                        )

                if vector_snap and _count_vector_owner_rows(v_path, old_u) != 0:
                    raise RuntimeError(
                        "verification failed: memory_vectors.sqlite still has old owner rows"
                    )

                if _fault_hook is not None:
                    _fault_hook("after_verify")

            except Exception:
                # --- Compensating Rollback (reverse order) ---
                if mutated_vectors:
                    try:
                        _rewrite_vector_owner_rows(
                            v_path,
                            snapshot=vector_snap,
                            target_owner=old_u,
                        )
                    except Exception:
                        pass
                if mutated_card:
                    try:
                        if old_card_raw is not None:
                            _atomic_write_text(old_card_path, old_card_raw)
                        new_card_path.unlink(missing_ok=True)
                        if change_file_written is not None:
                            change_file_written.unlink(missing_ok=True)
                    except Exception:
                        pass
                if mutated_turns and session_ids:
                    try:
                        turns_con = open_turns_db(turns_db_path)
                        try:
                            reassign_sessions_owner(
                                turns_con,
                                old_owner=new_u,
                                new_owner=old_u,
                                session_ids=session_ids,
                            )
                        finally:
                            turns_con.close()
                    except Exception:
                        pass
                if mutated_django:
                    try:
                        with transaction.atomic():
                            restored = User.objects.select_for_update().get(pk=u_snap["pk"])
                            restored.username = u_snap["username"]
                            restored.first_name = u_snap["first_name"]
                            restored.password = u_snap["password"]
                            restored.is_active = u_snap["is_active"]
                            restored.save()
                            for gname in u_snap["groups"]:
                                grp, _ = Group.objects.get_or_create(name=gname)
                                restored.groups.add(grp)
                    except Exception:
                        pass
                raise

            # --- Record factual migration event in data/changelog.json ---
            ev_id = f"migration:promote_guest:{old_u}->{new_u}:{now_dt.strftime('%Y%m%d%H%M%S')}"
            record_changelog_event(
                event_id=ev_id,
                source="migration",
                title=f"Promoted ephemeral guest @{old_u} to permanent user @{new_u}",
                details=(
                    f"sessions_migrated={len(moved_sessions)}",
                    f"historical_turns_preserved={len(turn_prov_before)}",
                    f"person_card_migrated={card_migrated}",
                    f"vector_rows_migrated={vectors_migrated}",
                    f"promoted_at_utc={now_iso}",
                ),
                changelog_path=changelog_path,
                now_utc=now_dt,
            )

            return {
                "status": "promoted",
                "old_username": old_u,
                "new_username": new_u,
                "sessions_migrated": len(moved_sessions),
                "historical_turns_preserved": len(turn_prov_before),
                "person_card_migrated": card_migrated,
                "backup_path": backup_path_val,
                "change_id": change_id if card_migrated else None,
                "vector_rows_migrated": vectors_migrated,
                "changelog_event_id": ev_id,
            }

        return run_operation(
            ops_con,
            op_key,
            _execute,
            detail=f"{old_u}->{new_u}",
        )
    finally:
        ops_con.close()
