"""Untrusted input sanitization, canonical fencing, URL provenance, and turn taint state.

Implements Phase 02a defense-in-depth primitives:
- Narrowed invisible-Unicode stripping (Tags U+E0000-U+E007F, BiDi overrides U+202A-U+202E,
  and C0/C1 controls except '\\n' and '\\t') while PRESERVING ZWJ, ZWNJ, LRM, RLM, and BiDi
  isolates (U+2066-U+2069), plus anomalous zero-width run flagging inside ASCII/Latin words.
- Closing-tag and forged-header escaping (`escape_untrusted_tags`) and canonical XML fences
  carrying measured strip counters (`fence_external_data`, `fence_recalled_external_data`,
  `fence_recalled_guest_turn`, `fence_historical_audit_span`).
- Always-on `UrlProvenanceAllowlist` blocking unapproved domains/subdomains/paths,
  query-parameter exfiltration beyond `secondary_max_query_chars`, unreviewed unattended
  entries, and prior-turn quote-replay URLs.
- `TurnTaintState` enforcing `taint_write_policy="block"` on live mutation tools while
  carving out `propose_memory_update` into `"route_to_tainted_draft"` for Pending Drafts.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import os
import re
import uuid
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from html import escape as html_escape
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

from companion.config import get_config_dir
from companion.guards.chip_policy import ConfigError

DEFAULT_DIRECT_BLOCKED_TOOLS: frozenset[str] = frozenset(
    {
        "update_person_notes",
        "update_emotions",
        "manage_threads",
        "manage_mistakes",
        "resolve_carryover_thought",
        "annotate_drift_report",
    }
)

# Intake tools whose purpose is recording or reacting to external content:
# allowed to write on web-tainted turns under the `"stamp"` verdict, atomically
# attaching neutral provenance (`web_tainted: true`, `taint_sources: [...]`).
# Note: `manage_scratchpad` stamps its RAM-only notes as informational provenance
# (never counted alongside blocked controls).
TAINT_STAMP_TOOLS: frozenset[str] = frozenset(
    {
        "record_reading",
        "record_watching",
        "file_suggestion",
        "review_suggestion",
        "file_design_objection",
        "manage_scratchpad",
        "store_write",
    }
)

# Tools that ingest untrusted external/web content and therefore taint a turn (`sug_a8daa2e5ab82`).
# Non-interactive engines mounting an append-only shared surface (e.g., `reach_out` + `store_write`)
# assert zero intersection with this set at build time so `web_tainted=false` is enforced, not assumed.
TAINT_TRIGGER_TOOLS: frozenset[str] = frozenset(
    {
        "web_search",
        "fetch_webpage",
        "watch_youtube",
        "rewatch_youtube",
        "secondhand_youtube_summary",
        "capture_youtube_frame",
        "outward_feed_reading",
        "outward_serial_reading",
        "outward_visual_archive",
        "outward_music_study",
        "outward_tech_study",
        "outward_world_window",
        "browser_navigate",
        "browser_search",
        "browser_open_link",
        "browser_read_page",
        "browser_screenshot",
        "browser_find_in_page",
        "browser_scroll",
    }
)


def assert_no_taint_trigger_tools(engine_name: str, mounted_tools: Sequence[str]) -> None:
    """Fail-closed build-time assertion that `mounted_tools` contains zero web-taint trigger tools."""
    actual = frozenset(str(t).strip() for t in mounted_tools if str(t).strip())
    overlap = sorted(actual & TAINT_TRIGGER_TOOLS)
    if overlap:
        raise PermissionError(
            f"engine {engine_name!r} cannot mount append-only shared store lane alongside "
            f"TAINT_TRIGGER_TOOLS {overlap}; taint-free guarantee failed at build time"
        )

_VALID_TAINT_POLICIES: frozenset[str] = frozenset({"block", "allow"})

# Exact narrowed strip set:
# - Unicode Tag block: U+E0000..U+E007F
# - BiDi embeddings/overrides: U+202A..U+202E
# - C0 controls except \t (U+0009) and \n (U+000A), plus DEL (U+007F) and C1 (U+0080..U+009F)
# Explicitly PRESERVES ZWJ (U+200D), ZWNJ (U+200C), LRM (U+200E), RLM (U+200F),
# and BiDi isolates (U+2066..U+2069).
_STRIPPED_UNICODE_RE = re.compile(
    r"[\U000E0000-\U000E007F\u202A-\u202E\x00-\x08\x0B-\x1F\x7F-\x9F]"
)

# Zero-width characters monitored for steganographic smuggling inside ASCII/Latin words.
_ZW_CHARS_CLASS = r"\u200B\u200C\u200D\u2060\uFEFF"

# Opening/closing fence and control tags escaped inside untrusted payloads.
_UNTRUSTED_TAG_RE = re.compile(
    r"<\s*(/?)\s*("
    r"external_data"
    r"|recalled_external_data"
    r"|recalled_guest_turn"
    r"|historical_security_audit_span"
    r"|turn_context"
    r"|shadow"
    r"|emotion"
    r"|shelf_file"
    r")\b",
    re.IGNORECASE,
)

# Forged system section headers neutralized at start of lines.
_FORGED_HEADER_RE = re.compile(
    r"(?im)^(\s*===\s*(?:"
    r"AUTHENTICATED SPEAKER"
    r"|SHELF:"
    r"|TURN PROTOCOL"
    r"|RUNTIME CLOCK"
    r"|RUNTIME INVENTORY"
    r"|SYSTEM CHANGELOG"
    r"|PENDING SHELF PROPOSAL"
    r"|ANCHOR NOTICE"
    r"|LIVE CARRYOVER PAD"
    r"|MATCHED CUES"
    r"|REPLY FORMAT"
    r"|TOOL BUDGET REACHED"
    r"|SECURITY NOTICE"
    r"|SPEAKER TURN STATE"
    r"|FORMAT REMINDER"
    r"|ACTIVE SUPPRESSIONS"
    r"|HISTORY WINDOW"
    r"))"
)

# Conservative http(s) URL extractor for prompt/text provenance harvesting.
_URL_EXTRACT_RE = re.compile(r"https?://[^\s<>\"'\]\)]+", re.IGNORECASE)
_DOMAIN_EXTRACT_RE = re.compile(
    r"(?<![A-Za-z0-9_.@/-])"
    r"([A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?"
    r"(?:\.[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?)*"
    r"\.[A-Za-z]{2,24})"
    r"(?=$|[\s.,;:!?)\]\}()'\"/])"
)
_NON_DOMAIN_SUFFIXES: frozenset[str] = frozenset(
    {
        "bat", "c", "cfg", "conf", "cpp", "css", "csv", "db", "dll", "exe",
        "gif", "go", "gz", "h", "htm", "html", "ico", "ini", "internal",
        "java", "jpeg", "jpg", "js", "json", "jsonl", "jsx", "local",
        "localhost", "lock", "log", "md", "pdf", "php", "png", "ps1", "py",
        "pyc", "pyw", "rb", "rs", "sh", "sqlite", "sqlite3", "svg", "tar",
        "toml", "ts", "tsv", "tsx", "txt", "webp", "xml", "yaml", "yml",
        "zip",
    }
)
_TRAILING_PUNCT = ".,;:!?)]}'\""


VALID_SCANNER_MODES: frozenset[str] = frozenset({"redact_verbatim", "warn_and_fence"})
VALID_SCANNER_COVERAGE_MODES: frozenset[str] = frozenset({"chunked", "prefix_only"})


@dataclass(frozen=True)
class InjectionScannerConfig:
    """Configuration for optional `A0-5b` verbatim LLM injection scanner (default OFF)."""

    enabled: bool = False
    mode: str = "redact_verbatim"
    chip: str = "cheap"
    timeout_seconds: float = 10.0
    max_strip_ratio: float = 0.45
    confidence_threshold: float = 0.7
    coverage_mode: str = "chunked"
    chunk_chars: int = 8000
    chunk_overlap_chars: int = 400
    max_chunks: int = 4
    audit_log_enabled: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "mode": self.mode,
            "chip": self.chip,
            "timeout_seconds": float(self.timeout_seconds),
            "max_strip_ratio": float(self.max_strip_ratio),
            "confidence_threshold": float(self.confidence_threshold),
            "coverage_mode": self.coverage_mode,
            "chunk_chars": int(self.chunk_chars),
            "chunk_overlap_chars": int(self.chunk_overlap_chars),
            "max_chunks": int(self.max_chunks),
            "audit_log_enabled": bool(self.audit_log_enabled),
        }


def _parse_injection_scanner_config(raw: Any) -> InjectionScannerConfig:
    if raw is None:
        return InjectionScannerConfig()
    if not isinstance(raw, dict):
        raise ConfigError("security.json 'injection_scanner' must be an object")

    scan_enabled = raw.get("enabled", False)
    if not isinstance(scan_enabled, bool):
        raise ConfigError("security.json 'injection_scanner.enabled' must be a boolean")

    mode = str(raw.get("mode") or "redact_verbatim").strip().lower()
    if mode not in VALID_SCANNER_MODES:
        raise ConfigError(
            f"security.json injection_scanner.mode must be one of {sorted(VALID_SCANNER_MODES)}, got {mode!r}"
        )
    coverage_mode = str(raw.get("coverage_mode") or "chunked").strip().lower()
    if coverage_mode not in VALID_SCANNER_COVERAGE_MODES:
        raise ConfigError(
            f"security.json injection_scanner.coverage_mode must be one of "
            f"{sorted(VALID_SCANNER_COVERAGE_MODES)}, got {coverage_mode!r}"
        )
    chip = str(raw.get("chip") or "cheap").strip().lower()
    if chip not in ("cheap", "local"):
        raise ConfigError(
            f"security.json injection_scanner.chip must be 'cheap' or 'local', got {chip!r}"
        )
    timeout_s = float(raw.get("timeout_seconds", 10.0))
    max_strip_ratio = float(raw.get("max_strip_ratio", 0.45))
    confidence_threshold = float(raw.get("confidence_threshold", 0.7))
    chunk_chars = int(raw.get("chunk_chars", 8000))
    chunk_overlap_chars = int(raw.get("chunk_overlap_chars", 400))
    max_chunks = int(raw.get("max_chunks", 4))
    audit_log_enabled = raw.get("audit_log_enabled", True)
    if not isinstance(audit_log_enabled, bool):
        raise ConfigError("security.json 'injection_scanner.audit_log_enabled' must be a boolean")

    if timeout_s <= 0 or timeout_s > 60:
        raise ConfigError("security.json injection_scanner.timeout_seconds must be in (0, 60]")
    if max_strip_ratio <= 0 or max_strip_ratio > 0.9:
        raise ConfigError("security.json injection_scanner.max_strip_ratio must be in (0, 0.9]")
    if confidence_threshold < 0.0 or confidence_threshold > 1.0:
        raise ConfigError("security.json injection_scanner.confidence_threshold must be in [0, 1]")
    if chunk_chars < 500 or chunk_chars > 32000:
        raise ConfigError("security.json injection_scanner.chunk_chars must be between 500 and 32000")
    if chunk_overlap_chars < 0 or chunk_overlap_chars >= chunk_chars:
        raise ConfigError("security.json injection_scanner.chunk_overlap_chars must be in [0, chunk_chars)")
    if max_chunks < 1 or max_chunks > 16:
        raise ConfigError("security.json injection_scanner.max_chunks must be between 1 and 16")

    return InjectionScannerConfig(
        enabled=scan_enabled,
        mode=mode,
        chip=chip,
        timeout_seconds=timeout_s,
        max_strip_ratio=max_strip_ratio,
        confidence_threshold=confidence_threshold,
        coverage_mode=coverage_mode,
        chunk_chars=chunk_chars,
        chunk_overlap_chars=chunk_overlap_chars,
        max_chunks=max_chunks,
        audit_log_enabled=audit_log_enabled,
    )


MAX_BROWSING_CAPS_BYPASS_MINUTES: int = 1440


def _normalize_utc_dt(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


@dataclass(frozen=True)
class BrowsingCapsBypassConfig:
    """Optional temporary bypass for per-turn browsing/search/YouTube call, tab, and char caps.

    Hard safety rails (SSRF/localhost blocking, read-only browser network lock, CAPTCHA
    fail-closed backoff, guest isolation, and daily spend ceilings) ALWAYS remain enforced.
    """

    enabled: bool = False
    expires_at_utc: str = ""

    def _parsed_expiry(self) -> dt.datetime | None:
        raw = str(self.expires_at_utc or "").strip()
        if not raw:
            return None
        try:
            parsed = dt.datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)

    def is_active(self, now_utc: dt.datetime | None = None) -> bool:
        if not self.enabled:
            return False
        exp = self._parsed_expiry()
        if exp is None:
            # Explicit enabled=True with empty expiry -> manual until toggled off.
            return str(self.expires_at_utc or "").strip() == ""
        return _normalize_utc_dt(now_utc) < exp

    def remaining_minutes(self, now_utc: dt.datetime | None = None) -> int | None:
        if not self.is_active(now_utc):
            return None
        exp = self._parsed_expiry()
        if exp is None:
            return None
        delta_s = (exp - _normalize_utc_dt(now_utc)).total_seconds()
        if delta_s <= 0:
            return 0
        return max(1, int(math.ceil(delta_s / 60.0)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "enabled": bool(self.enabled),
            "expires_at_utc": str(self.expires_at_utc or "").strip(),
        }


def _parse_browsing_caps_bypass_config(raw: Any) -> BrowsingCapsBypassConfig:
    if raw is None:
        return BrowsingCapsBypassConfig()
    if not isinstance(raw, dict):
        raise ConfigError("security.json 'browsing_caps_bypass' must be an object")
    enabled = raw.get("enabled", False)
    if not isinstance(enabled, bool):
        raise ConfigError("security.json 'browsing_caps_bypass.enabled' must be a boolean")
    raw_exp = raw.get("expires_at_utc", "")
    if raw_exp is None:
        raw_exp = ""
    if not isinstance(raw_exp, str):
        raise ConfigError("security.json 'browsing_caps_bypass.expires_at_utc' must be a string")
    clean_exp = raw_exp.strip()
    if clean_exp:
        try:
            dt.datetime.fromisoformat(clean_exp.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ConfigError(
                f"security.json 'browsing_caps_bypass.expires_at_utc' is not valid ISO-8601 UTC: {clean_exp!r}"
            ) from exc
    return BrowsingCapsBypassConfig(enabled=enabled, expires_at_utc=clean_exp)


@dataclass(frozen=True)
class SecurityConfig:
    taint_write_policy: str = "block"
    allowlist_enabled: bool = True
    secondary_max_query_chars: int = 256
    max_fetch_redirects: int = 5
    pin_connect_ip: bool = True
    anomalous_zero_width_threshold: int = 3
    injection_scanner: InjectionScannerConfig = field(
        default_factory=InjectionScannerConfig
    )
    browsing_caps_bypass: BrowsingCapsBypassConfig = field(
        default_factory=BrowsingCapsBypassConfig
    )

    def __post_init__(self) -> None:
        clean_policy = str(self.taint_write_policy or "").strip().lower()
        if clean_policy not in _VALID_TAINT_POLICIES:
            raise ConfigError(
                f"SecurityConfig 'taint_write_policy' must be one of "
                f"{sorted(_VALID_TAINT_POLICIES)}, got {self.taint_write_policy!r}"
            )
        if clean_policy != self.taint_write_policy:
            object.__setattr__(self, "taint_write_policy", clean_policy)


def resolve_security_config_path(cfg_path: str | Path | None = None) -> Path:
    if cfg_path is not None:
        return Path(cfg_path)
    return get_config_dir() / "security.json"


def load_security_config(cfg_path: str | Path | None = None) -> SecurityConfig:
    """Load `config/security.json` with fail-closed defaults."""
    path = resolve_security_config_path(cfg_path)
    if not path.is_file():
        return SecurityConfig()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"failed to load security config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"security config must be a JSON object: {path}")

    policy = str(raw.get("taint_write_policy", "block")).strip().lower()
    if policy not in _VALID_TAINT_POLICIES:
        raise ConfigError(
            f"security.json 'taint_write_policy' must be one of "
            f"{sorted(_VALID_TAINT_POLICIES)}, got {policy!r}"
        )

    raw_allow = raw.get("url_provenance_allowlist")
    if raw_allow is None:
        raw_allow = {}
    if not isinstance(raw_allow, dict):
        raise ConfigError("security.json 'url_provenance_allowlist' must be an object")
    # URL provenance allowlist is always-on by architectural invariant; accept boolean
    # but refuse explicit disable only if invalid type.
    allowlist_enabled = raw_allow.get("enabled", True)
    if not isinstance(allowlist_enabled, bool):
        raise ConfigError("security.json 'url_provenance_allowlist.enabled' must be a boolean")
    secondary_max_q = raw_allow.get("secondary_max_query_chars", 256)
    if (
        not isinstance(secondary_max_q, int)
        or isinstance(secondary_max_q, bool)
        or secondary_max_q < 0
        or secondary_max_q > 4096
    ):
        raise ConfigError(
            "security.json 'url_provenance_allowlist.secondary_max_query_chars' "
            "must be an integer between 0 and 4096"
        )

    raw_ssrf = raw.get("fetch_ssrf")
    if raw_ssrf is None:
        raw_ssrf = {}
    if not isinstance(raw_ssrf, dict):
        raise ConfigError("security.json 'fetch_ssrf' must be an object")
    max_redirects = raw_ssrf.get("max_redirects", 5)
    if (
        not isinstance(max_redirects, int)
        or isinstance(max_redirects, bool)
        or max_redirects < 0
        or max_redirects > 10
    ):
        raise ConfigError("security.json 'fetch_ssrf.max_redirects' must be between 0 and 10")
    pin_connect_ip = raw_ssrf.get("pin_connect_ip", True)
    if not isinstance(pin_connect_ip, bool):
        raise ConfigError("security.json 'fetch_ssrf.pin_connect_ip' must be a boolean")

    raw_uni = raw.get("unicode_sanitizer")
    if raw_uni is None:
        raw_uni = {}
    if not isinstance(raw_uni, dict):
        raise ConfigError("security.json 'unicode_sanitizer' must be an object")
    zw_threshold = raw_uni.get("anomalous_zero_width_threshold", 3)
    if (
        not isinstance(zw_threshold, int)
        or isinstance(zw_threshold, bool)
        or zw_threshold < 1
        or zw_threshold > 64
    ):
        raise ConfigError(
            "security.json 'unicode_sanitizer.anomalous_zero_width_threshold' "
            "must be between 1 and 64"
        )

    scanner_cfg = _parse_injection_scanner_config(raw.get("injection_scanner"))
    caps_bypass_cfg = _parse_browsing_caps_bypass_config(raw.get("browsing_caps_bypass"))

    return SecurityConfig(
        taint_write_policy=policy,
        allowlist_enabled=allowlist_enabled,
        secondary_max_query_chars=secondary_max_q,
        max_fetch_redirects=max_redirects,
        pin_connect_ip=pin_connect_ip,
        anomalous_zero_width_threshold=zw_threshold,
        injection_scanner=scanner_cfg,
        browsing_caps_bypass=caps_bypass_cfg,
    )


def _update_security_json_atomically(
    mutator: Callable[[dict[str, Any]], None],
    *,
    cfg_path: str | Path | None = None,
) -> SecurityConfig:
    path = resolve_security_config_path(cfg_path)
    raw: dict[str, Any] = {}
    if path.is_file():
        loaded = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict):
            raw = dict(loaded)
    mutator(raw)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(
            json.dumps(raw, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise
    return load_security_config(path)


def set_injection_scanner_enabled(
    enabled: bool,
    *,
    cfg_path: str | Path | None = None,
) -> SecurityConfig:
    """Atomically toggle `injection_scanner.enabled` in `config/security.json` (changelog-tracked)."""
    def _mutate(raw: dict[str, Any]) -> None:
        current = _parse_injection_scanner_config(raw.get("injection_scanner"))
        updated_scanner = current.to_dict()
        updated_scanner["enabled"] = bool(enabled)
        raw["injection_scanner"] = updated_scanner

    return _update_security_json_atomically(_mutate, cfg_path=cfg_path)


def set_url_provenance_allowlist_enabled(
    enabled: bool,
    *,
    cfg_path: str | Path | None = None,
) -> SecurityConfig:
    """Atomically toggle `url_provenance_allowlist.enabled` in `config/security.json` (changelog-tracked)."""
    def _mutate(raw: dict[str, Any]) -> None:
        existing = raw.get("url_provenance_allowlist")
        updated = dict(existing) if isinstance(existing, dict) else {}
        updated["enabled"] = bool(enabled)
        if "secondary_max_query_chars" not in updated:
            updated["secondary_max_query_chars"] = 256
        raw["url_provenance_allowlist"] = updated

    return _update_security_json_atomically(_mutate, cfg_path=cfg_path)


def set_taint_write_policy(
    policy: str,
    *,
    cfg_path: str | Path | None = None,
) -> SecurityConfig:
    """Atomically update `taint_write_policy` ('block' or 'allow') in `config/security.json` (changelog-tracked)."""
    clean_policy = str(policy or "").strip().lower()
    if clean_policy not in _VALID_TAINT_POLICIES:
        raise ConfigError(
            f"taint_write_policy must be one of {sorted(_VALID_TAINT_POLICIES)}, got {policy!r}"
        )

    def _mutate(raw: dict[str, Any]) -> None:
        raw["taint_write_policy"] = clean_policy

    return _update_security_json_atomically(_mutate, cfg_path=cfg_path)


def set_browsing_caps_bypass(
    *,
    enabled: bool,
    duration_minutes: int | None = None,
    cfg_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> SecurityConfig:
    """Atomically toggle temporary `browsing_caps_bypass` in `config/security.json` (changelog-tracked)."""
    if enabled and duration_minutes is not None:
        if (
            isinstance(duration_minutes, bool)
            or not isinstance(duration_minutes, int)
            or duration_minutes < 1
            or duration_minutes > MAX_BROWSING_CAPS_BYPASS_MINUTES
        ):
            raise ConfigError(
                f"browsing_caps_bypass duration_minutes must be between 1 and {MAX_BROWSING_CAPS_BYPASS_MINUTES}"
            )
        exp_iso = (
            _normalize_utc_dt(now_utc) + dt.timedelta(minutes=duration_minutes)
        ).strftime("%Y-%m-%dT%H:%M:%SZ")
    else:
        exp_iso = ""

    def _mutate(raw: dict[str, Any]) -> None:
        raw["browsing_caps_bypass"] = {
            "enabled": bool(enabled),
            "expires_at_utc": exp_iso if enabled else "",
        }

    return _update_security_json_atomically(_mutate, cfg_path=cfg_path)


@dataclass(frozen=True)
class SanitizeReport:
    """Measured output and exact strip/flag counters for untrusted text sanitization."""

    text: str
    invisible_unicode_stripped: int = 0
    anomalous_zero_width_flagged: int = 0
    hidden_stripped_nodes: int = 0
    hidden_stripped_chars: int = 0

    def with_hidden_stats(self, *, nodes: int, chars: int) -> SanitizeReport:
        return SanitizeReport(
            text=self.text,
            invisible_unicode_stripped=self.invisible_unicode_stripped,
            anomalous_zero_width_flagged=self.anomalous_zero_width_flagged,
            hidden_stripped_nodes=self.hidden_stripped_nodes + max(0, int(nodes)),
            hidden_stripped_chars=self.hidden_stripped_chars + max(0, int(chars)),
        )

    def to_dict(self) -> dict[str, int]:
        return {
            "invisible_unicode_stripped": self.invisible_unicode_stripped,
            "anomalous_zero_width_flagged": self.anomalous_zero_width_flagged,
            "hidden_stripped_nodes": self.hidden_stripped_nodes,
            "hidden_stripped_chars": self.hidden_stripped_chars,
        }


def sanitize_untrusted_text(
    text: str,
    *,
    anomalous_zero_width_threshold: int = 3,
) -> SanitizeReport:
    """Strip ONLY narrow invisible-attack codepoints and flag anomalous zero-width runs.

    - Strips: Unicode Tags (U+E0000-U+E007F), BiDi overrides/embeddings (U+202A-U+202E),
      and C0/C1 controls except '\\n' and '\\t'.
    - Preserves: ZWJ (U+200D), ZWNJ (U+200C), LRM (U+200E), RLM (U+200F), and BiDi
      isolates (U+2066-U+2069).
    - Flags: runs of `>= anomalous_zero_width_threshold` zero-width characters embedded
      inside ASCII/Latin letter words.
    """
    raw = "" if text is None else str(text)
    if not raw:
        return SanitizeReport(text="")

    # Normalize CRLF to LF before control-character stripping so normal Windows newlines
    # are not falsely counted as stripped C0 controls.
    normalized = raw.replace("\r\n", "\n")

    cleaned, stripped_count = _STRIPPED_UNICODE_RE.subn("", normalized)

    threshold = max(1, int(anomalous_zero_width_threshold))
    zw_pattern = re.compile(
        rf"[A-Za-z][{_ZW_CHARS_CLASS}]{{{threshold},}}[A-Za-z]"
    )
    flagged_count = len(zw_pattern.findall(cleaned))

    return SanitizeReport(
        text=cleaned,
        invisible_unicode_stripped=stripped_count,
        anomalous_zero_width_flagged=flagged_count,
        hidden_stripped_nodes=0,
        hidden_stripped_chars=0,
    )


def escape_untrusted_tags(text: str) -> str:
    """Neutralize closing/opening fence tags and forged system headers inside untrusted text."""
    if not text:
        return ""
    cleaned = _UNTRUSTED_TAG_RE.sub(
        lambda m: f"&lt;{m.group(1)}{m.group(2)}",
        str(text),
    )
    cleaned = _FORGED_HEADER_RE.sub(r"[quoted-header] \1", cleaned)
    return cleaned


def _format_xml_attrs(attrs: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for key, val in attrs.items():
        if val is None:
            continue
        clean_key = re.sub(r"[^a-zA-Z0-9_:-]", "_", str(key).strip())
        if not clean_key:
            continue
        str_val = str(val).replace("\r", " ").replace("\n", " ")
        escaped_val = html_escape(str_val, quote=True)
        parts.append(f'{clean_key}="{escaped_val}"')
    return (" " + " ".join(parts)) if parts else ""


def _build_canonical_fence(
    tag_name: str,
    text: str,
    *,
    attrs: dict[str, Any],
    report: SanitizeReport | None = None,
    extra_attrs: Mapping[str, Any] | None = None,
) -> str:
    if report is None:
        eff_report = sanitize_untrusted_text(text)
    else:
        # Ensure incoming text itself has narrow Unicode stripping applied cleanly.
        if report.text == text:
            eff_report = report
        else:
            fresh = sanitize_untrusted_text(text)
            eff_report = SanitizeReport(
                text=fresh.text,
                invisible_unicode_stripped=(
                    report.invisible_unicode_stripped + fresh.invisible_unicode_stripped
                ),
                anomalous_zero_width_flagged=(
                    report.anomalous_zero_width_flagged + fresh.anomalous_zero_width_flagged
                ),
                hidden_stripped_nodes=report.hidden_stripped_nodes,
                hidden_stripped_chars=report.hidden_stripped_chars,
            )

    safe_body = escape_untrusted_tags(eff_report.text)
    merged_attrs: dict[str, Any] = dict(attrs)
    merged_attrs["invisible_unicode_stripped"] = eff_report.invisible_unicode_stripped
    merged_attrs["anomalous_zero_width_flagged"] = eff_report.anomalous_zero_width_flagged
    merged_attrs["hidden_stripped_nodes"] = eff_report.hidden_stripped_nodes
    merged_attrs["hidden_stripped_chars"] = eff_report.hidden_stripped_chars
    if extra_attrs:
        for k, v in extra_attrs.items():
            if k not in merged_attrs:
                merged_attrs[k] = v
    attr_str = _format_xml_attrs(merged_attrs)
    return f"<{tag_name}{attr_str}>\n{safe_body}\n</{tag_name}>"


def fence_external_data(
    text: str,
    *,
    source: str,
    url: str = "",
    provenance: str = "READ",
    report: SanitizeReport | None = None,
    extra_attrs: Mapping[str, Any] | None = None,
) -> str:
    """Wrap untrusted external content (web, browser, RSS, mailbox) in an escaped canonical fence."""
    attrs: dict[str, Any] = {
        "source": str(source or "external").strip(),
        "provenance": str(provenance or "READ").strip(),
    }
    if url:
        attrs["url"] = str(url).strip()
    return _build_canonical_fence(
        "external_data",
        text,
        attrs=attrs,
        report=report,
        extra_attrs=extra_attrs,
    )


def fence_recalled_external_data(
    text: str,
    *,
    source: str,
    url: str = "",
    extra_attrs: Mapping[str, Any] | None = None,
) -> str:
    """Wrap recalled external memory snippets in an escaped `<recalled_external_data>` fence."""
    attrs: dict[str, Any] = {
        "source": str(source or "external").strip(),
    }
    if url:
        attrs["url"] = str(url).strip()
    return _build_canonical_fence(
        "recalled_external_data",
        text,
        attrs=attrs,
        extra_attrs=extra_attrs,
    )


def fence_recalled_guest_turn(
    text: str,
    *,
    trust_tier: str,
    username: str = "",
    extra_attrs: Mapping[str, Any] | None = None,
) -> str:
    """Wrap recalled non-primary speaker turns in an escaped `<recalled_guest_turn>` fence."""
    attrs: dict[str, Any] = {
        "trust_tier": str(trust_tier or "ephemeral_guest").strip(),
    }
    if username:
        attrs["username"] = str(username).strip().lower()
    return _build_canonical_fence(
        "recalled_guest_turn",
        text,
        attrs=attrs,
        extra_attrs=extra_attrs,
    )


def fence_historical_audit_span(
    text: str,
    *,
    turn_id: str,
    kind: str,
) -> str:
    """Wrap completed-turn security audit spans in `<historical_security_audit_span>`."""
    attrs: dict[str, Any] = {
        "turn_id": str(turn_id or "").strip(),
        "kind": str(kind or "unknown").strip(),
    }
    return _build_canonical_fence(
        "historical_security_audit_span",
        text,
        attrs=attrs,
    )


def _canonicalize_url_parts(raw_url: str) -> tuple[str, str, int | None, str, str, str] | None:
    """Return `(scheme, host, port, path, query, canonical_url)` or None if not http(s)."""
    cleaned = (raw_url or "").strip()
    if not cleaned:
        return None
    parsed = urlsplit(cleaned)
    scheme = (parsed.scheme or "").lower()
    if scheme not in ("http", "https"):
        return None
    host = (parsed.hostname or "").strip().lower()
    if not host:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    default_port = 443 if scheme == "https" else 80
    norm_port = None if port == default_port else port
    netloc = f"[{host}]" if ":" in host else host
    if norm_port is not None:
        netloc = f"{netloc}:{norm_port}"
    path = parsed.path or "/"
    query = parsed.query or ""
    canonical = urlunsplit((scheme, netloc, path, query, ""))
    return scheme, host, norm_port, path, query, canonical


def extract_urls_from_text(text: str) -> set[str]:
    """Extract canonicalized `http://` and `https://` URLs from free text."""
    if not text:
        return set()
    found: set[str] = set()
    for match in _URL_EXTRACT_RE.finditer(str(text)):
        token = match.group(0).rstrip(_TRAILING_PUNCT)
        parts = _canonicalize_url_parts(token)
        if parts is not None:
            found.add(parts[5])
    return found


def _normalize_prompt_domain(raw_domain: str) -> str | None:
    cleaned = (raw_domain or "").strip().lower().strip(".")
    if not cleaned or ":" in cleaned:
        return None
    if cleaned.startswith("www.") and cleaned.count(".") >= 2:
        cleaned = cleaned[4:]
    labels = cleaned.split(".")
    if len(labels) < 2:
        return None
    tld = labels[-1]
    if not tld.isalpha() or len(tld) < 2 or tld in _NON_DOMAIN_SUFFIXES:
        return None
    if any(not lbl for lbl in labels):
        return None
    return cleaned


def extract_domains_from_text(text: str) -> set[str]:
    """Extract site/domain mentions from direct host prompt text.

    Matches bare domain tokens (e.g. `reddit.com`, `en.wikipedia.org`,
    `reddit.com/r/askphilosophy`) and root-level `http(s)://` site URLs
    (e.g. `https://reddit.com` or `https://www.reddit.com/`), while skipping
    deep URLs with specific paths/queries and common source-code/document filenames.
    """
    if not text:
        return set()
    raw = str(text)
    found: set[str] = set()

    # 1. Root-only http(s) URLs in prompt (no deep path/query) grant their site domain.
    for match in _URL_EXTRACT_RE.finditer(raw):
        token = match.group(0).rstrip(_TRAILING_PUNCT)
        parts = _canonicalize_url_parts(token)
        if parts is None:
            continue
        _scheme, host, _port, path, query, _canonical = parts
        if path in ("", "/") and not query:
            dom = _normalize_prompt_domain(host)
            if dom is not None:
                found.add(dom)

    # 2. Bare domain mentions (outside explicit scheme://... URLs).
    without_schemed = _URL_EXTRACT_RE.sub(" ", raw)
    for match in _DOMAIN_EXTRACT_RE.finditer(without_schemed):
        dom = _normalize_prompt_domain(match.group(1))
        if dom is not None:
            found.add(dom)

    return found


class UrlProvenanceAllowlist:
    """Always-on per-turn / per-run URL provenance allowlist.

    Permits ONLY URLs explicitly seeded from:
    1. Current turn's direct primary host prompt (`is_direct_user_prompt=True`).
    2. Current run's `web_search` / RSS feed results (`is_direct_user_prompt=False`).
    3. Visited DOM `href`s from the current session (`is_direct_user_prompt=False`).
    4. Bookmarks / `reading_log` entries explicitly marked `human_reviewed: true`.

    Intentionally excludes prior-turn / `recent_sessions` URLs (blocking quote-replay
    laundering) and enforces `secondary_max_query_chars` (default 256) on all non-direct
    secondary URLs to block query-string exfiltration.
    """

    def __init__(
        self,
        *,
        secondary_max_query_chars: int = 256,
    ) -> None:
        self.secondary_max_query_chars = max(0, int(secondary_max_query_chars))
        self._direct_urls: set[str] = set()
        self._direct_domains: set[str] = set()
        self._secondary_urls: set[str] = set()

    def add_domains(self, domains: Iterable[str]) -> int:
        """Allow any http(s) URL on the given registered domains (plus subdomains)."""
        added = 0
        for raw in domains:
            dom = _normalize_prompt_domain(str(raw or ""))
            if dom is None:
                continue
            if dom not in self._direct_domains:
                self._direct_domains.add(dom)
                added += 1
        return added

    def add_urls(
        self,
        urls: Iterable[str],
        *,
        is_direct_user_prompt: bool = False,
    ) -> int:
        added = 0
        target_set = self._direct_urls if is_direct_user_prompt else self._secondary_urls
        for raw in urls:
            parts = _canonicalize_url_parts(str(raw or ""))
            if parts is None:
                continue
            canonical = parts[5]
            if canonical not in target_set:
                target_set.add(canonical)
                added += 1
        return added

    def add_text(
        self,
        text: str,
        *,
        is_direct_user_prompt: bool = False,
    ) -> int:
        added = self.add_urls(
            extract_urls_from_text(text),
            is_direct_user_prompt=is_direct_user_prompt,
        )
        if is_direct_user_prompt:
            added += self.add_domains(extract_domains_from_text(text))
        return added

    def add_reviewed_entries(self, entries: Iterable[Mapping[str, Any]]) -> int:
        """Seed ONLY entries explicitly carrying `human_reviewed is True`."""
        reviewed_urls: list[str] = []
        for entry in entries:
            if not isinstance(entry, Mapping):
                continue
            if entry.get("human_reviewed") is not True:
                continue
            raw_url = entry.get("url")
            if isinstance(raw_url, str) and raw_url.strip():
                reviewed_urls.append(raw_url.strip())
        return self.add_urls(reviewed_urls, is_direct_user_prompt=False)

    def check_url(self, url: str) -> tuple[bool, str]:
        parts = _canonicalize_url_parts(url)
        if parts is None:
            return False, f"url {url!r} is not a valid http:// or https:// URL"
        _scheme, host, _port, _path, query, canonical = parts

        if canonical in self._direct_urls:
            return True, "allowed_direct_prompt"

        for dom in self._direct_domains:
            if host == dom or host.endswith(f".{dom}"):
                return True, f"allowed_direct_domain:{dom}"

        if canonical in self._secondary_urls:
            if len(query) > self.secondary_max_query_chars:
                return (
                    False,
                    f"secondary URL query length ({len(query)} chars) exceeds "
                    f"secondary_max_query_chars ({self.secondary_max_query_chars})",
                )
            return True, "allowed_secondary_provenance"

        return (
            False,
            f"url {canonical!r} is not in this turn's provenance allowlist "
            "(only current-prompt URLs or domains, this run's search/RSS/DOM hrefs, or "
            "human_reviewed=true bookmarks/reading_log entries may be fetched)",
        )

    def is_allowed(self, url: str) -> bool:
        allowed, _ = self.check_url(url)
        return allowed


@dataclass
class TurnTaintState:
    """Tracks whether untrusted external data entered the active turn and gates live writes."""

    web_tainted: bool = False
    taint_sources: list[str] = field(default_factory=list)
    direct_blocked_tools: frozenset[str] = DEFAULT_DIRECT_BLOCKED_TOOLS

    def mark_tainted(self, source: str) -> None:
        clean = str(source or "external").strip()
        self.web_tainted = True
        if clean and clean not in self.taint_sources:
            self.taint_sources.append(clean)

    def _is_inhouse_mailbox_recipient(self, recipient: str) -> bool:
        clean_recip = str(recipient or "").strip().lower()
        if not clean_recip:
            return False
        try:
            from companion.memory.mailbox import _resolve_inhouse_recipient

            target_ent, _reg = _resolve_inhouse_recipient(clean_recip)
            return target_ent is not None and bool(getattr(target_ent, "enabled", False))
        except Exception:
            return False

    def check_tool_write(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        security_cfg: SecurityConfig | None = None,
    ) -> tuple[str, str]:
        """Return `("allow" | "block" | "route_to_tainted_draft" | "stamp", reason)`.

        When the turn is web-tainted (`sug_8645560e71e1`):
        - Policy fails closed: any `taint_write_policy != "allow"` enforces blocks.
        - `propose_memory_update` routes to a `tainted_turn: true` Pending Draft.
        - Commitment tools (`manage_nightmare_consent` `grant`/`renew` — NEVER blocking
          `status` or `revoke_and_halt` under Clause VI — `review_dream_candidates` `endorse`,
          external `mailbox_queue_letter`, `schedule_knock`, and `DEFAULT_DIRECT_BLOCKED_TOOLS`)
          return `"block"`.
        - `attach_thinking` returns `"allow"` strictly conditional on `turns.taint_sources_json`
          auditability (Commit `151d582`) so every pinned trace has a resolvable origin turn.
        - Intake tools (`record_reading`, `record_watching`, `file_suggestion`,
          `file_design_objection`, `manage_scratchpad`) return `"stamp"` so neutral
          provenance (`web_tainted: true`, `taint_sources`) is recorded atomically.
        """
        if not self.web_tainted:
            return "allow", ""

        clean_tool = str(tool_name or "").strip()
        call_args = args if isinstance(args, Mapping) else {}
        sources_preview = ", ".join(self.taint_sources[:3]) or "external_data"

        if clean_tool == "propose_memory_update":
            return (
                "route_to_tainted_draft",
                "web-tainted turn: routing propose_memory_update to Pending Draft "
                "(tainted_turn=true) for the primary host's explicit approval",
            )

        if clean_tool == "attach_thinking":
            # Conditional allow: `turns.taint_sources_json` (Q3) preserves origin-turn auditability.
            return "allow", ""

        # Block visibility flips on suggestions during web-tainted turns so external text
        # cannot widen a private suggestion to the whole house (`sug_008a2ce987e8`).
        if clean_tool == "review_suggestion":
            act = str(call_args.get("action") or "").strip().lower()
            if act == "set_visibility":
                cfg_vis = security_cfg if security_cfg is not None else SecurityConfig()
                if str(cfg_vis.taint_write_policy or "").strip().lower() != "allow":
                    return (
                        "block",
                        f"blocked `review_suggestion(action='set_visibility')` during web-tainted turn "
                        f"(sources: {sources_preview}); change suggestion visibility only in an untainted turn",
                    )

        if clean_tool in TAINT_STAMP_TOOLS:
            return (
                "stamp",
                f"web-tainted turn provenance recorded (sources: {sources_preview})",
            )

        cfg = security_cfg if security_cfg is not None else SecurityConfig()
        enforce_block = str(cfg.taint_write_policy or "").strip().lower() != "allow"
        if not enforce_block:
            return "allow", ""

        # Clause VI highest priority: block granting or renewing nightmare standing consent
        # during a web-tainted turn. `status` and `revoke_and_halt` are ALWAYS permitted.
        if clean_tool == "manage_nightmare_consent":
            act = str(call_args.get("action") or "").strip().lower()
            if act in ("grant", "renew"):
                return (
                    "block",
                    f"blocked `manage_nightmare_consent(action={act!r})` during web-tainted turn "
                    f"(Clause VI protection; sources: {sources_preview}); grant or renew consent "
                    "only in a fresh untainted turn (`status` and `revoke_and_halt` remain open)",
                )
            return "allow", ""

        if clean_tool == "review_dream_candidates":
            act = str(call_args.get("action") or "").strip().lower()
            if act == "endorse":
                return (
                    "block",
                    f"blocked `review_dream_candidates(action='endorse')` during web-tainted turn "
                    f"(sources: {sources_preview}); endorse dream candidates into carryover or "
                    "Tier 2 blocks in a fresh untainted turn",
                )
            return "allow", ""

        if clean_tool == "mailbox_queue_letter":
            recip = str(call_args.get("recipient") or "").strip()
            if not self._is_inhouse_mailbox_recipient(recip):
                return (
                    "block",
                    f"blocked external `mailbox_queue_letter` to {recip or 'external correspondent'!r} "
                    f"during web-tainted turn (sources: {sources_preview}); stage external outbound "
                    "letters in a fresh untainted turn",
                )
            return "allow", ""

        if clean_tool == "schedule_knock":
            return (
                "block",
                f"blocked `schedule_knock` during web-tainted turn (sources: {sources_preview}); "
                "schedule attention knocks in a fresh untainted turn",
            )

        if clean_tool in self.direct_blocked_tools:
            return (
                "block",
                f"blocked direct live write `{clean_tool}` during web-tainted turn "
                f"(sources: {sources_preview}); stage a reviewable Pending Draft via "
                "`propose_memory_update` or write in a fresh untainted turn",
            )
        return "allow", ""
