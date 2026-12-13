"""Persistent Headed Browser Session Manager & 14 Compact Read-Only Browser Tools.

Security, Honesty, & Architecture Invariants:
- Hard fail-closed config (`config/browser.json`, default `enabled: false`, `channel: "msedge"`,
  `headless: false`, `max_open_tabs: 12`, `allow_guests: false`).
- Single dedicated lazy `BrowserWorkerThread` (`queue.Queue` + `Future` + `atexit`) so
  Playwright's sync API always runs on its owning thread.
- Strict read-only observer: `context.route("**/*", ...)` aborts `POST/PUT/PATCH/DELETE` on
  `document|xhr|fetch`, `accept_downloads=False`, and validates every URL via
  `validate_public_http_url` with a `60s` positive DNS cache (negative results NEVER cached).
- Honest Clause V challenge/paywall detection (ZERO CAPTCHA bypass): sets a `30m`
  `browser_domain:<host>` operational lease in `locks.sqlite -> suppressions` and stops.
- Computed-style hidden DOM filter (`display:none`, `visibility:hidden`, `opacity:0`,
  `fontSize:0px`, `aria-hidden="true"`) merged with `A0-5a` `sanitize_untrusted_text`
  counters and escaped `<external_data source="browser" ...>` fencing.
- Bookmarks (`data/browser_bookmarks.json`) record V9 taint fields `origin` + `human_reviewed`.
- Full `FakeBrowserBackend` for 100% deterministic offline CI testing.
"""

from __future__ import annotations

import atexit
import base64
import concurrent.futures
import datetime as dt
import json
import os
import queue
import re
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import quote_plus, urlparse

from companion.config import get_base_dir, get_config_dir
from companion.guards.chip_policy import ConfigError
from companion.guards.db import (
    arm_once,
    finish,
    get_active_lock_info,
    get_active_suppression,
    is_pid_alive,
    open_locks_db,
    set_suppression_lease,
)
from companion.security.untrusted import (
    SanitizeReport,
    fence_external_data,
    sanitize_untrusted_text,
)
from companion.tools.web_search import validate_public_http_url

BLOCKED_MUTATING_METHODS: frozenset[str] = frozenset({"POST", "PUT", "PATCH", "DELETE"})
BLOCKED_MUTATING_RESOURCE_TYPES: frozenset[str] = frozenset({"document", "xhr", "fetch"})
MAX_FIND_EXCERPTS: int = 10
MAX_FIND_MATCH_OFFSETS: int = 200
BYPASS_MAX_OPEN_TABS: int = 32
BYPASS_MAX_PAGE_CHARS: int = 36_000


def _find_text_matches(
    text: str,
    query: str,
    *,
    max_excerpts: int = MAX_FIND_EXCERPTS,
    max_offsets: int = MAX_FIND_MATCH_OFFSETS,
) -> dict[str, Any]:
    """Find case-insensitive literal matches returning exact `start`/`end` indices in `text`."""
    q = (query or "").strip()
    if not q:
        return {
            "query": "",
            "total_matches": 0,
            "match_offsets": [],
            "offsets_truncated": False,
            "raw_hits": [],
        }
    total_matches = 0
    match_offsets: list[int] = []
    raw_hits: list[dict[str, Any]] = []
    pattern = re.compile(re.escape(q), re.IGNORECASE)
    for m in pattern.finditer(text):
        start = m.start()
        end = m.end()
        total_matches += 1
        if len(match_offsets) < max_offsets:
            match_offsets.append(start)
        if len(raw_hits) < max_excerpts:
            snip = text[max(0, start - 60) : min(len(text), end + 60)].strip()
            raw_hits.append({"start": start, "end": end, "excerpt": snip})
    return {
        "query": q,
        "total_matches": total_matches,
        "match_offsets": match_offsets,
        "offsets_truncated": total_matches > len(match_offsets),
        "raw_hits": raw_hits,
    }

_CHALLENGE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "cloudflare_turnstile",
        re.compile(r"(?:just a moment\.\.\.|cf-turnstile|challenges\.cloudflare\.com)", re.I),
    ),
    (
        "human_verification",
        re.compile(
            r"(?:verify you are human|are you a robot|unusual traffic from your computer)",
            re.I,
        ),
    ),
    (
        "captcha",
        re.compile(r"(?:recaptcha|hcaptcha|g-recaptcha|captcha-challenge)", re.I),
    ),
    (
        "paywall",
        re.compile(
            r"(?:subscribe to continue reading|already a subscriber\? sign in|members-only story|create a free account to keep reading)",
            re.I,
        ),
    ),
)

# Executed inside Playwright page.evaluate() to drop CSS/ARIA hidden DOM nodes and count them.
_PLAYWRIGHT_VISIBLE_TEXT_JS = """
() => {
  let hiddenNodes = 0;
  let hiddenChars = 0;
  const skipTags = new Set(['SCRIPT', 'STYLE', 'NOSCRIPT', 'SVG', 'IFRAME', 'TEMPLATE']);
  function isHidden(el) {
    if (!el || el.nodeType !== 1) return false;
    if (el.getAttribute('aria-hidden') === 'true' || el.hasAttribute('hidden')) return true;
    const cs = window.getComputedStyle(el);
    if (!cs) return false;
    if (cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') === 0) return true;
    if (cs.fontSize === '0px') return true;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0 && rect.height === 0 && cs.overflow === 'hidden') return true;
    return false;
  }
  const chunks = [];
  function walk(node) {
    if (!node) return;
    if (node.nodeType === 3) {
      const t = (node.nodeValue || '').trim();
      if (t) chunks.push(t);
      return;
    }
    if (node.nodeType !== 1) return;
    if (skipTags.has(node.tagName)) return;
    if (isHidden(node)) {
      hiddenNodes += 1;
      hiddenChars += (node.innerText || node.textContent || '').trim().length;
      return;
    }
    for (const child of node.childNodes) walk(child);
  }
  walk(document.body || document.documentElement);
  const links = Array.from(document.querySelectorAll('a[href]')).slice(0, 60).map((a, idx) => ({
    index: idx + 1,
    text: (a.innerText || a.textContent || '').trim().slice(0, 120),
    href: a.href || ''
  })).filter(x => x.href.startsWith('http://') || x.href.startsWith('https://'));
  return {
    title: document.title || '',
    url: window.location.href || '',
    text: chunks.join('\\n'),
    hidden_stripped_nodes: hiddenNodes,
    hidden_stripped_chars: hiddenChars,
    links: links
  };
}
"""


@dataclass(frozen=True)
class BrowserConfig:
    enabled: bool = False
    channel: str = "msedge"
    headless: bool = False
    profile_dir: str = "data/browser_profile"
    state_path: str = "data/browser_state.json"
    bookmarks_path: str = "data/browser_bookmarks.json"
    max_open_tabs: int = 12
    default_search_url: str = "https://html.duckduckgo.com/html/?q={query}"
    navigation_timeout_ms: int = 20000
    max_page_chars: int = 12000
    challenge_backoff_minutes: int = 30
    dns_cache_ttl_seconds: int = 60
    allow_guests: bool = False
    idle_close_minutes: int = 30
    restore_tabs_on_start: bool = True
    reduce_automation_fingerprint: bool = True


def resolve_browser_config_path(cfg_path: str | Path | None = None) -> Path:
    if cfg_path is not None:
        return Path(cfg_path)
    return get_config_dir() / "browser.json"


def load_browser_config(cfg_path: str | Path | None = None) -> BrowserConfig:
    path = resolve_browser_config_path(cfg_path)
    if not path.is_file():
        return BrowserConfig(enabled=False)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"failed to load browser config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"browser config must be a JSON object: {path}")

    max_tabs = int(raw.get("max_open_tabs", 12))
    if max_tabs < 1 or max_tabs > 30:
        raise ConfigError("browser.json 'max_open_tabs' must be between 1 and 30")
    backoff_min = int(raw.get("challenge_backoff_minutes", 30))
    if backoff_min < 1:
        raise ConfigError("browser.json 'challenge_backoff_minutes' must be >= 1")
    return BrowserConfig(
        enabled=bool(raw.get("enabled", False)),
        channel=str(raw.get("channel") or "msedge").strip(),
        headless=bool(raw.get("headless", False)),
        profile_dir=str(raw.get("profile_dir") or "data/browser_profile"),
        state_path=str(raw.get("state_path") or "data/browser_state.json"),
        bookmarks_path=str(raw.get("bookmarks_path") or "data/browser_bookmarks.json"),
        max_open_tabs=max_tabs,
        default_search_url=str(
            raw.get("default_search_url") or "https://html.duckduckgo.com/html/?q={query}"
        ),
        navigation_timeout_ms=max(1000, int(raw.get("navigation_timeout_ms", 20000))),
        max_page_chars=max(500, int(raw.get("max_page_chars", 12000))),
        challenge_backoff_minutes=backoff_min,
        dns_cache_ttl_seconds=max(5, int(raw.get("dns_cache_ttl_seconds", 60))),
        allow_guests=bool(raw.get("allow_guests", False)),
        idle_close_minutes=max(0, int(raw.get("idle_close_minutes", 30))),
        restore_tabs_on_start=bool(raw.get("restore_tabs_on_start", True)),
        reduce_automation_fingerprint=bool(raw.get("reduce_automation_fingerprint", True)),
    )


def _resolve_repo_relative(rel_or_abs: str | Path) -> Path:
    p = Path(rel_or_abs)
    if p.is_absolute():
        return p
    from companion.config import get_data_dir, get_entity_root

    norm = p.as_posix().lstrip("./")
    if norm == "data":
        return get_data_dir()
    if norm.startswith("data/"):
        return get_data_dir() / Path(norm[len("data/") :])
    return get_entity_root() / p


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


class _PublicDnsCache:
    """60s positive-only SSRF validation cache (failures are NEVER cached)."""

    def __init__(self, *, ttl_s: float = 60.0, resolve_dns: bool = True) -> None:
        self._ttl_s = float(ttl_s)
        self._resolve_dns = bool(resolve_dns)
        self._lock = threading.Lock()
        self._cache: dict[str, float] = {}

    def validate(self, url: str, *, now: float | None = None) -> str:
        ts = time.monotonic() if now is None else float(now)
        parsed = urlparse((url or "").strip())
        if parsed.scheme not in ("http", "https"):
            raise ValueError(f"only http:// and https:// URLs are permitted (got {parsed.scheme!r})")
        host = (parsed.hostname or "").strip().lower()
        if not host:
            raise ValueError("url missing hostname")
        with self._lock:
            expiry = self._cache.get(host, 0.0)
            if expiry > ts:
                # Re-run non-DNS static validation (scheme/IP literal/localhost) cheaply
                return validate_public_http_url(url, resolve_dns=False)
        cleaned = validate_public_http_url(url, resolve_dns=self._resolve_dns)
        with self._lock:
            self._cache[host] = ts + self._ttl_s
        return cleaned


def detect_challenge_or_paywall(
    *,
    url: str,
    status_code: int,
    title: str,
    text: str,
) -> str | None:
    """Honest Clause V detection of CAPTCHAs, anti-bot challenges, or hard paywalls."""
    sample = f"{title}\n{text[:3000]}"
    for kind, pattern in _CHALLENGE_PATTERNS:
        if pattern.search(sample):
            return kind
    if int(status_code or 0) in (401, 402, 403) and (
        "cloudflare" in sample.lower()
        or "access denied" in sample.lower()
        or "subscribe" in sample.lower()
    ):
        return f"http_{status_code}_gate"
    _ = url
    return None


class BrowserBackend(Protocol):
    """Protocol implemented by `PlaywrightBrowserBackend` and CI `FakeBrowserBackend`."""

    @property
    def is_running(self) -> bool: ...

    def start(self) -> None: ...
    def stop(self) -> None: ...
    def list_tabs(self) -> list[dict[str, Any]]: ...
    def new_tab(self, url: str = "", *, origin: str = "navigate") -> dict[str, Any]: ...
    def switch_tab(self, tab_id: str) -> dict[str, Any]: ...
    def close_tab(self, tab_id: str) -> dict[str, Any]: ...
    def navigate(self, url: str, *, origin: str = "navigate") -> dict[str, Any]: ...
    def read_page(self) -> dict[str, Any]: ...
    def scroll(self, direction: str = "down", amount: int = 800) -> dict[str, Any]: ...
    def find_in_page(self, query: str) -> dict[str, Any]: ...
    def screenshot_png(self) -> bytes: ...
    def history(self, limit: int = 20) -> list[dict[str, Any]]: ...


@dataclass
class _FakeTab:
    tab_id: str
    url: str = "about:blank"
    title: str = "New Tab"
    text: str = ""
    status_code: int = 200
    hidden_stripped_nodes: int = 0
    hidden_stripped_chars: int = 0
    links: list[dict[str, Any]] = field(default_factory=list)
    scroll_y: int = 0


class FakeBrowserBackend:
    """100% deterministic in-memory BrowserBackend for CI (zero real browser or network)."""

    def __init__(
        self,
        *,
        pages: dict[str, dict[str, Any]] | None = None,
        max_open_tabs: int = 12,
    ) -> None:
        self._pages: dict[str, dict[str, Any]] = dict(pages or {})
        self._max_open_tabs = int(max_open_tabs)
        self._running = False
        self._tabs: dict[str, _FakeTab] = {}
        self._active_tab_id: str = ""
        self._history: list[dict[str, Any]] = []
        self._tab_seq = 0
        self.blocked_requests: list[tuple[str, str, str]] = []

    @property
    def is_running(self) -> bool:
        return self._running

    def register_page(self, url: str, page_spec: dict[str, Any]) -> None:
        self._pages[url] = dict(page_spec)

    def simulate_route_check(self, method: str, resource_type: str, url: str) -> bool:
        """Mirror Playwright's `context.route` read-only guard for deterministic unit testing."""
        if (
            method.upper() in BLOCKED_MUTATING_METHODS
            and resource_type.lower() in BLOCKED_MUTATING_RESOURCE_TYPES
        ):
            self.blocked_requests.append((method.upper(), resource_type.lower(), url))
            return False
        return True

    def start(self) -> None:
        self._running = True
        if not self._tabs:
            self.new_tab("")

    def stop(self) -> None:
        self._running = False
        self._tabs.clear()
        self._active_tab_id = ""

    def _ensure_running(self) -> None:
        if not self._running:
            self.start()

    def _active_tab(self) -> _FakeTab:
        self._ensure_running()
        if self._active_tab_id not in self._tabs:
            self.new_tab("")
        return self._tabs[self._active_tab_id]

    def list_tabs(self) -> list[dict[str, Any]]:
        return [
            {
                "tab_id": t.tab_id,
                "url": t.url,
                "title": t.title,
                "active": t.tab_id == self._active_tab_id,
            }
            for t in self._tabs.values()
        ]

    def new_tab(
        self,
        url: str = "",
        *,
        max_open_tabs_override: int | None = None,
        origin: str = "navigate",
    ) -> dict[str, Any]:
        if not self._running:
            self._running = True
        tab_cap = int(max_open_tabs_override) if max_open_tabs_override is not None else self._max_open_tabs
        if len(self._tabs) >= tab_cap:
            raise ValueError(f"max_open_tabs ({tab_cap}) reached; close a tab first")
        self._tab_seq += 1
        tid = f"tab_{self._tab_seq}"
        self._tabs[tid] = _FakeTab(tab_id=tid)
        self._active_tab_id = tid
        if url:
            return self.navigate(url, origin=origin)
        return {"tab_id": tid, "url": "about:blank", "title": "New Tab", "status_code": 200}

    def switch_tab(self, tab_id: str) -> dict[str, Any]:
        if tab_id not in self._tabs:
            raise KeyError(f"tab not found: {tab_id!r}")
        self._active_tab_id = tab_id
        t = self._tabs[tab_id]
        return {"tab_id": t.tab_id, "url": t.url, "title": t.title}

    def close_tab(self, tab_id: str) -> dict[str, Any]:
        if tab_id not in self._tabs:
            raise KeyError(f"tab not found: {tab_id!r}")
        del self._tabs[tab_id]
        if self._active_tab_id == tab_id:
            self._active_tab_id = next(iter(self._tabs.keys()), "")
        return {"closed_tab_id": tab_id, "remaining_tabs": len(self._tabs)}

    def navigate(self, url: str, *, origin: str = "navigate") -> dict[str, Any]:
        tab = self._active_tab()
        spec = self._pages.get(url) or {
            "title": f"Page {url}",
            "text": f"Default fake page content for {url}.",
            "status_code": 200,
            "links": [],
            "hidden_stripped_nodes": 0,
            "hidden_stripped_chars": 0,
        }
        tab.url = str(spec.get("final_url") or url)
        tab.title = str(spec.get("title") or "")
        tab.text = str(spec.get("text") or "")
        tab.status_code = int(spec.get("status_code", 200))
        tab.hidden_stripped_nodes = int(spec.get("hidden_stripped_nodes", 0))
        tab.hidden_stripped_chars = int(spec.get("hidden_stripped_chars", 0))
        tab.links = list(spec.get("links") or [])
        tab.scroll_y = 0
        now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        eff_origin = "restore" if str(origin or "").strip().lower() == "restore" else "navigate"
        self._history.append(
            {
                "url": tab.url,
                "title": tab.title,
                "origin": eff_origin,
                "visited_at_utc": None if eff_origin == "restore" else now_iso,
                "restored_at_utc": now_iso if eff_origin == "restore" else None,
            }
        )
        return {
            "tab_id": tab.tab_id,
            "url": tab.url,
            "title": tab.title,
            "status_code": tab.status_code,
        }

    def read_page(self) -> dict[str, Any]:
        tab = self._active_tab()
        return {
            "tab_id": tab.tab_id,
            "url": tab.url,
            "title": tab.title,
            "status_code": tab.status_code,
            "text": tab.text,
            "hidden_stripped_nodes": tab.hidden_stripped_nodes,
            "hidden_stripped_chars": tab.hidden_stripped_chars,
            "links": list(tab.links),
        }

    def scroll(self, direction: str = "down", amount: int = 800) -> dict[str, Any]:
        tab = self._active_tab()
        delta = abs(int(amount))
        if (direction or "down").strip().lower() == "up":
            tab.scroll_y = max(0, tab.scroll_y - delta)
        else:
            tab.scroll_y += delta
        return {"tab_id": tab.tab_id, "scroll_y": tab.scroll_y, "direction": direction}

    def find_in_page(self, query: str) -> dict[str, Any]:
        tab = self._active_tab()
        found = _find_text_matches(tab.text, query)
        return {
            "query": found["query"],
            "matches": len(found["raw_hits"]),
            "total_matches": found["total_matches"],
            "match_offsets": found["match_offsets"],
            "offsets_truncated": found["offsets_truncated"],
            "hits": found["raw_hits"],
            "excerpts": [h["excerpt"] for h in found["raw_hits"]],
        }

    def screenshot_png(self) -> bytes:
        # Minimal valid 1x1 transparent PNG bytes for CI tests
        return base64.b64decode(
            "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
        )

    def history(self, limit: int = 20) -> list[dict[str, Any]]:
        return list(self._history[-max(1, int(limit)) :])


def _build_playwright_launch_kwargs(cfg: BrowserConfig, profile_path: Path) -> dict[str, Any]:
    """Build Playwright `launch_persistent_context` options from `BrowserConfig`."""
    launch_kwargs: dict[str, Any] = {
        "user_data_dir": str(profile_path),
        "headless": cfg.headless,
        "accept_downloads": False,
    }
    if cfg.channel:
        launch_kwargs["channel"] = cfg.channel
    if not cfg.headless:
        launch_kwargs["no_viewport"] = True
    if cfg.reduce_automation_fingerprint:
        launch_kwargs["ignore_default_args"] = ["--enable-automation"]
        launch_kwargs["args"] = ["--disable-blink-features=AutomationControlled"]
    return launch_kwargs


class PlaywrightBrowserBackend:
    """Real Playwright persistent headed browser backend (runs strictly inside `BrowserWorkerThread`)."""

    def __init__(self, cfg: BrowserConfig, dns_cache: _PublicDnsCache) -> None:
        self._cfg = cfg
        self._dns_cache = dns_cache
        self._pw: Any = None
        self._context: Any = None
        self._tabs: dict[str, Any] = {}
        self._tab_seq = 0
        self._active_tab_id: str = ""
        self._history: list[dict[str, Any]] = []
        self._last_status: dict[str, int] = {}

    @property
    def is_running(self) -> bool:
        if self._context is None:
            return False
        browser = getattr(self._context, "browser", None)
        if browser is not None:
            try:
                if not browser.is_connected():
                    self.stop()
                    return False
            except Exception:
                self.stop()
                return False
        return True

    def _route_guard(self, route: Any) -> None:
        req = route.request
        method = str(req.method or "GET").upper()
        rtype = str(req.resource_type or "").lower()
        url = str(req.url or "")
        if method in BLOCKED_MUTATING_METHODS and rtype in BLOCKED_MUTATING_RESOURCE_TYPES:
            route.abort("blockedbyclient")
            return
        if url.startswith("http://") or url.startswith("https://"):
            try:
                self._dns_cache.validate(url)
            except (ValueError, PermissionError):
                route.abort("blockedbyclient")
                return
        route.continue_()

    def start(self) -> None:
        if self._context is not None:
            return
        from playwright.sync_api import sync_playwright

        profile_path = _resolve_repo_relative(self._cfg.profile_dir)
        profile_path.mkdir(parents=True, exist_ok=True)
        self._pw = sync_playwright().start()
        launch_kwargs = _build_playwright_launch_kwargs(self._cfg, profile_path)
        self._context = self._pw.chromium.launch_persistent_context(**launch_kwargs)
        self._context.route("**/*", self._route_guard)
        self._tabs.clear()
        for page in list(self._context.pages):
            self._tab_seq += 1
            tid = f"tab_{self._tab_seq}"
            self._tabs[tid] = page
            self._active_tab_id = tid
        if not self._tabs:
            self.new_tab("")

    def stop(self) -> None:
        if self._context is not None:
            try:
                self._context.close()
            except Exception:
                pass
            self._context = None
        if self._pw is not None:
            try:
                self._pw.stop()
            except Exception:
                pass
            self._pw = None
        self._tabs.clear()
        self._active_tab_id = ""

    def _active_page(self) -> Any:
        if not self.is_running:
            self.start()
        if self._active_tab_id not in self._tabs or self._tabs[self._active_tab_id].is_closed():
            self.new_tab("")
        return self._tabs[self._active_tab_id]

    def list_tabs(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for tid, page in list(self._tabs.items()):
            if page.is_closed():
                del self._tabs[tid]
                continue
            out.append(
                {
                    "tab_id": tid,
                    "url": str(page.url or ""),
                    "title": str(page.title() or ""),
                    "active": tid == self._active_tab_id,
                }
            )
        return out

    def new_tab(
        self,
        url: str = "",
        *,
        max_open_tabs_override: int | None = None,
        origin: str = "navigate",
    ) -> dict[str, Any]:
        if not self.is_running:
            self.start()
        tab_cap = int(max_open_tabs_override) if max_open_tabs_override is not None else self._cfg.max_open_tabs
        if len(self._tabs) >= tab_cap:
            raise ValueError(f"max_open_tabs ({tab_cap}) reached; close a tab first")
        page = self._context.new_page()
        self._tab_seq += 1
        tid = f"tab_{self._tab_seq}"
        self._tabs[tid] = page
        self._active_tab_id = tid
        if url:
            return self.navigate(url, origin=origin)
        return {"tab_id": tid, "url": str(page.url or "about:blank"), "title": "", "status_code": 200}

    def switch_tab(self, tab_id: str) -> dict[str, Any]:
        if tab_id not in self._tabs or self._tabs[tab_id].is_closed():
            raise KeyError(f"tab not found: {tab_id!r}")
        self._active_tab_id = tab_id
        page = self._tabs[tab_id]
        page.bring_to_front()
        return {"tab_id": tab_id, "url": str(page.url or ""), "title": str(page.title() or "")}

    def close_tab(self, tab_id: str) -> dict[str, Any]:
        if tab_id not in self._tabs:
            raise KeyError(f"tab not found: {tab_id!r}")
        page = self._tabs.pop(tab_id)
        if not page.is_closed():
            page.close()
        if self._active_tab_id == tab_id:
            self._active_tab_id = next(iter(self._tabs.keys()), "")
        return {"closed_tab_id": tab_id, "remaining_tabs": len(self._tabs)}

    def navigate(self, url: str, *, origin: str = "navigate") -> dict[str, Any]:
        page = self._active_page()
        resp = page.goto(url, wait_until="domcontentloaded", timeout=self._cfg.navigation_timeout_ms)
        status = int(resp.status) if resp is not None else 200
        self._last_status[self._active_tab_id] = status
        final_url = str(page.url or url)
        title = str(page.title() or "")
        now_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        eff_origin = "restore" if str(origin or "").strip().lower() == "restore" else "navigate"
        self._history.append(
            {
                "url": final_url,
                "title": title,
                "origin": eff_origin,
                "visited_at_utc": None if eff_origin == "restore" else now_iso,
                "restored_at_utc": now_iso if eff_origin == "restore" else None,
            }
        )
        return {"tab_id": self._active_tab_id, "url": final_url, "title": title, "status_code": status}

    def read_page(self) -> dict[str, Any]:
        page = self._active_page()
        data = page.evaluate(_PLAYWRIGHT_VISIBLE_TEXT_JS)
        return {
            "tab_id": self._active_tab_id,
            "url": str(data.get("url") or page.url or ""),
            "title": str(data.get("title") or ""),
            "status_code": int(self._last_status.get(self._active_tab_id, 200)),
            "text": str(data.get("text") or ""),
            "hidden_stripped_nodes": int(data.get("hidden_stripped_nodes") or 0),
            "hidden_stripped_chars": int(data.get("hidden_stripped_chars") or 0),
            "links": list(data.get("links") or []),
        }

    def scroll(self, direction: str = "down", amount: int = 800) -> dict[str, Any]:
        page = self._active_page()
        delta = abs(int(amount))
        if (direction or "down").strip().lower() == "up":
            delta = -delta
        new_y = page.evaluate(f"() => {{ window.scrollBy(0, {delta}); return Math.round(window.scrollY); }}")
        return {"tab_id": self._active_tab_id, "scroll_y": int(new_y or 0), "direction": direction}

    def find_in_page(self, query: str) -> dict[str, Any]:
        page_data = self.read_page()
        found = _find_text_matches(str(page_data.get("text") or ""), query)
        return {
            "query": found["query"],
            "matches": len(found["raw_hits"]),
            "total_matches": found["total_matches"],
            "match_offsets": found["match_offsets"],
            "offsets_truncated": found["offsets_truncated"],
            "hits": found["raw_hits"],
            "excerpts": [h["excerpt"] for h in found["raw_hits"]],
        }

    def screenshot_png(self) -> bytes:
        page = self._active_page()
        return bytes(page.screenshot(type="png"))

    def history(self, limit: int = 20) -> list[dict[str, Any]]:
        return list(self._history[-max(1, int(limit)) :])


class BrowserWorkerThread:
    """Lazy daemon thread serializing all browser backend operations via `queue.Queue` + `Future`."""

    def __init__(self, backend_factory: Callable[[], BrowserBackend]) -> None:
        self._backend_factory = backend_factory
        self._backend: BrowserBackend | None = None
        self._queue: queue.Queue[
            tuple[Callable[[BrowserBackend], Any] | None, concurrent.futures.Future[Any] | None]
        ] = queue.Queue()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._closed = False

    @property
    def has_live_thread(self) -> bool:
        with self._lock:
            return (
                not self._closed
                and self._thread is not None
                and self._thread.is_alive()
            )

    def _ensure_started(self) -> None:
        with self._lock:
            if self._closed:
                raise RuntimeError("BrowserWorkerThread is closed")
            if self._thread is not None and self._thread.is_alive():
                return
            self._thread = threading.Thread(
                target=self._run_loop,
                name="companion-browser-worker",
                daemon=True,
            )
            self._thread.start()

    def _run_loop(self) -> None:
        try:
            self._backend = self._backend_factory()
            while True:
                fn, fut = self._queue.get()
                if fn is None:
                    if fut is not None and not fut.done():
                        fut.set_result(None)
                    break
                try:
                    result = fn(self._backend)
                    if fut is not None and not fut.done():
                        fut.set_result(result)
                except Exception as exc:
                    if fut is not None and not fut.done():
                        fut.set_exception(exc)
        finally:
            if self._backend is not None:
                try:
                    self._backend.stop()
                except Exception:
                    pass
                self._backend = None

    def submit(self, fn: Callable[[BrowserBackend], Any], *, timeout: float = 30.0) -> Any:
        self._ensure_started()
        fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
        self._queue.put((fn, fut))
        return fut.result(timeout=timeout)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            t = self._thread
        if t is not None and t.is_alive():
            fut: concurrent.futures.Future[Any] = concurrent.futures.Future()
            self._queue.put((None, fut))
            try:
                fut.result(timeout=5.0)
            except Exception:
                pass
            t.join(timeout=2.0)


def _current_entity_identity() -> tuple[str, str]:
    """Return `(entity_slug, display_name)` for the active entity context (or single-entity default)."""
    try:
        from companion.entities import get_active_entity

        ctx = get_active_entity()
        if ctx is not None:
            return (ctx.slug.strip() or "default"), (ctx.display_name.strip() or ctx.slug.strip() or "Companion")
    except Exception:
        pass
    try:
        from companion.config import load_companion_config

        cfg = load_companion_config()
        return (cfg.slug.strip() or "default"), (cfg.effective_name.strip() or "Companion")
    except Exception:
        return "default", "Companion"


def _extract_http_tabs(tabs: list[dict[str, Any]], *, max_tabs: int = 12) -> list[dict[str, str]]:
    """Keep only valid public http(s) tab entries suitable for `saved_tabs` persistence."""
    out: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for t in tabs:
        if not isinstance(t, dict):
            continue
        url = str(t.get("url") or "").strip()
        if not (url.startswith("http://") or url.startswith("https://")):
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        out.append({"url": url, "title": str(t.get("title") or "").strip()[:160]})
        if len(out) >= max_tabs:
            break
    return out


def _active_tab_title(tabs: list[dict[str, Any]]) -> str:
    for t in tabs:
        if isinstance(t, dict) and t.get("active"):
            return str(t.get("title") or "").strip()[:160]
    if tabs and isinstance(tabs[0], dict):
        return str(tabs[0].get("title") or "").strip()[:160]
    return ""


def _read_state_file_raw(state_path: Path) -> dict[str, Any]:
    if not state_path.is_file():
        return {}
    try:
        raw = json.loads(state_path.read_text(encoding="utf-8"))
        return raw if isinstance(raw, dict) else {}
    except (OSError, ValueError):
        return {}


def _is_path_inside_base(path: Path) -> bool:
    try:
        path.resolve().relative_to(get_base_dir().resolve())
        return True
    except ValueError:
        return False


def _resolve_browser_lock_key(self_entity_slug: str) -> tuple[bool, str]:
    """Return `(should_lock, lock_key)` for headed browser serialization/concurrency."""
    from companion.entities import is_multi_entity_mode, load_entity_registry

    if not is_multi_entity_mode():
        return False, "house:browser_window"
    try:
        serialize = bool(load_entity_registry().serialize_headed_browser)
    except Exception:
        serialize = True
    if serialize:
        return True, "house:browser_window"
    clean_slug = (self_entity_slug or "default").strip() or "default"
    return True, f"browser_window:{clean_slug}"


def _inspect_house_browser_lock(
    *,
    self_entity_slug: str,
    lock_path: Path | None = None,
    lock_key: str | None = None,
) -> dict[str, Any]:
    """Read active headed-browser lock owner metadata and liveness without modifying state."""
    if lock_key is not None:
        eff_key = lock_key
    else:
        _should_lock, eff_key = _resolve_browser_lock_key(self_entity_slug)
    lpath = lock_path if lock_path is not None else (get_base_dir() / "data" / "house_locks.sqlite")
    if not lpath.is_file():
        return {"held": False, "lock_key": eff_key}
    try:
        con = open_locks_db(lpath)
        try:
            info = get_active_lock_info(con, eff_key)
        finally:
            con.close()
    except Exception:
        return {"held": False, "lock_key": eff_key}
    if info is None:
        return {"held": False, "lock_key": eff_key}
    meta = info.get("owner_meta") or {}
    held_by = str(meta.get("entity_slug") or "").strip()
    held_by_name = str(meta.get("display_name") or held_by or "unknown").strip()
    holder_pid = info.get("pid")
    pid_alive = info.get("pid_alive")
    return {
        "held": True,
        "lock_key": eff_key,
        "held_by": held_by or "unknown",
        "held_by_name": held_by_name,
        "held_by_self": bool(held_by and held_by == self_entity_slug),
        "held_since_utc": str(info.get("started_at_utc") or ""),
        "age_s": round(float(info.get("age_s") or 0.0), 1),
        "holder_pid": holder_pid,
        "holder_pid_alive": pid_alive,
        "manager_id": str(meta.get("manager_id") or ""),
        "source": str(meta.get("source") or ""),
    }


_LIVE_MANAGERS_LOCK = threading.RLock()
_LIVE_BROWSER_MANAGERS: dict[str, BrowserSessionManager] = {}


def _sweep_idle_live_managers(*, exclude_slug: str = "") -> list[str]:
    """Close any registered in-process browser manager idle past `idle_close_minutes`."""
    to_close: list[tuple[str, BrowserSessionManager]] = []
    now_mono = time.monotonic()
    with _LIVE_MANAGERS_LOCK:
        for slug, mgr in list(_LIVE_BROWSER_MANAGERS.items()):
            if slug == exclude_slug:
                continue
            idle_min = int(getattr(mgr.cfg, "idle_close_minutes", 30) or 0)
            if idle_min <= 0:
                continue
            if (now_mono - mgr._last_activity_monotonic) >= float(idle_min) * 60.0:
                to_close.append((slug, mgr))
    closed_slugs: list[str] = []
    for slug, mgr in to_close:
        try:
            if mgr.is_live_running():
                mgr.session_control(action="stop", clear_tabs=False)
            else:
                mgr._release_house_browser_lock()
        except Exception:
            try:
                mgr.close()
            except Exception:
                pass
        closed_slugs.append(slug)
    return closed_slugs


class BrowserSessionManager:
    """High-level read-only browser session controller with SSRF, leases, fencing, and bookmarks."""

    def __init__(
        self,
        *,
        cfg: BrowserConfig | None = None,
        cfg_path: str | Path | None = None,
        backend: BrowserBackend | None = None,
        locks_db_path: str | Path | None = None,
        state_path: str | Path | None = None,
        bookmarks_path: str | Path | None = None,
        resolve_dns: bool | None = None,
        entity_slug: str | None = None,
        entity_display_name: str | None = None,
        source: str = "waking_chat",
        cache_dir: str | Path | None = None,
        library_dir: str | Path | None = None,
    ) -> None:
        self.cfg = cfg if cfg is not None else load_browser_config(cfg_path)
        self._locks_db_path = locks_db_path
        self._state_path = (
            Path(state_path)
            if state_path is not None
            else _resolve_repo_relative(self.cfg.state_path)
        )
        self._bookmarks_path = (
            Path(bookmarks_path)
            if bookmarks_path is not None
            else _resolve_repo_relative(self.cfg.bookmarks_path)
        )
        effective_resolve_dns = (backend is None) if resolve_dns is None else bool(resolve_dns)
        self._dns_cache = _PublicDnsCache(
            ttl_s=float(self.cfg.dns_cache_ttl_seconds),
            resolve_dns=effective_resolve_dns,
        )
        self._worker = BrowserWorkerThread(
            (lambda: backend)
            if backend is not None
            else (lambda: PlaywrightBrowserBackend(self.cfg, self._dns_cache))
        )
        cur_slug, cur_name = _current_entity_identity()
        self._entity_slug = (entity_slug or cur_slug).strip() or "default"
        self._entity_display_name = (entity_display_name or cur_name).strip() or self._entity_slug
        self._source = (source or "waking_chat").strip()
        self._manager_id = f"bmgr_{uuid.uuid4().hex[:12]}"
        self._last_activity_monotonic = time.monotonic()
        self._holds_house_browser_lock = False
        self._active_lock_key: str | None = None
        self._house_locks_db_path: Path | None = None
        self._active_turn_id = "standalone"
        self._active_session_id = ""
        self._cache_dir: Path | None = Path(cache_dir) if cache_dir is not None else None
        self._library_dir: Path | None = Path(library_dir) if library_dir is not None else None
        self._current_turn_loaded_tabs: set[str] = set()
        self._restored_tab_urls: dict[str, str] = {}
        self._bypass_caps: bool = False

    @property
    def effective_max_open_tabs(self) -> int:
        if self._bypass_caps:
            return max(self.cfg.max_open_tabs, BYPASS_MAX_OPEN_TABS)
        return self.cfg.max_open_tabs

    @property
    def effective_max_page_chars(self) -> int:
        if self._bypass_caps:
            return max(self.cfg.max_page_chars, BYPASS_MAX_PAGE_CHARS)
        return self.cfg.max_page_chars

    def _touch(self) -> None:
        self._last_activity_monotonic = time.monotonic()

    def begin_turn(
        self,
        turn_id: str,
        *,
        session_id: str = "",
        cache_dir: str | Path | None = None,
        library_dir: str | Path | None = None,
        bypass_caps: bool = False,
    ) -> None:
        """Start a fresh turn scope so pre-existing open tabs no longer seed links."""
        clean = str(turn_id or "").strip() or "standalone"
        if clean != self._active_turn_id:
            self._active_turn_id = clean
            self._current_turn_loaded_tabs.clear()
        self._bypass_caps = bool(bypass_caps)
        if session_id:
            self._active_session_id = str(session_id)
        if cache_dir is not None:
            self._cache_dir = Path(cache_dir)
        if library_dir is not None:
            self._library_dir = Path(library_dir)

    def _record_current_turn_tab(self, tab_id: str) -> None:
        clean_id = str(tab_id or "").strip()
        if clean_id:
            self._current_turn_loaded_tabs.add(clean_id)
            self._restored_tab_urls.pop(clean_id, None)

    def _classify_tab_provenance(self, tab_id: str, url: str) -> str:
        clean_id = str(tab_id or "").strip()
        clean_url = str(url or "").strip()
        if not clean_url or clean_url == "about:blank":
            return "current_turn"
        if clean_id and clean_id in self._current_turn_loaded_tabs:
            return "current_turn"
        if clean_id and clean_id in self._restored_tab_urls:
            return "restored_tab"
        return "prior_turn_tab"

    def _should_acquire_browser_lock(self) -> tuple[bool, str]:
        if self.cfg.headless:
            return False, ""
        return _resolve_browser_lock_key(self._entity_slug)

    def _build_busy_payload(self, lock_info: dict[str, Any]) -> dict[str, Any]:
        held_by = str(lock_info.get("held_by") or "unknown")
        held_by_name = str(lock_info.get("held_by_name") or held_by)
        held_by_self = bool(lock_info.get("held_by_self", False))
        held_since = str(lock_info.get("held_since_utc") or "")
        holder_pid = lock_info.get("holder_pid")
        since_clause = f" (since {held_since})" if held_since else ""
        if held_by_self:
            pid_clause = f" pid={holder_pid}" if holder_pid else ""
            err_msg = (
                f"Your own headed browser session{pid_clause}{since_clause} is still open in "
                "another process; close that window before launching a new one."
            )
        elif held_by and held_by != "unknown":
            err_msg = (
                f"Resident '{held_by_name}' ({held_by}) currently has the headed browser window "
                f"open{since_clause}; try again after their browsing session closes."
            )
        else:
            err_msg = (
                f"Another house resident currently has the headed browser window open{since_clause}; "
                "try again after their browsing session closes."
            )
        return {
            "ok": False,
            "status": "house_browser_busy",
            "held_by": held_by,
            "held_by_name": held_by_name,
            "held_by_self": held_by_self,
            "held_since_utc": held_since,
            "holder_pid": holder_pid,
            "holder_pid_alive": lock_info.get("holder_pid_alive"),
            "error": err_msg,
        }

    def _resolve_house_locks_db_path(self) -> Path:
        if self._locks_db_path is not None:
            return Path(self._locks_db_path)
        if not _is_path_inside_base(self._state_path):
            return self._state_path.parent / "house_locks.sqlite"
        return get_base_dir() / "data" / "house_locks.sqlite"

    def _acquire_house_browser_lock(self) -> tuple[bool, dict[str, Any] | None]:
        should_lock, lock_key = self._should_acquire_browser_lock()
        if self._holds_house_browser_lock and self._active_lock_key == lock_key:
            return True, None
        if not should_lock:
            return True, None
        _sweep_idle_live_managers(exclude_slug=self._entity_slug)
        lock_path = self._resolve_house_locks_db_path()
        owner_meta = {
            "entity_slug": self._entity_slug,
            "display_name": self._entity_display_name,
            "pid": os.getpid(),
            "manager_id": self._manager_id,
            "source": self._source,
            "started_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        con = open_locks_db(lock_path)
        try:
            acquired = arm_once(
                con,
                lock_key,
                stale_after_s=1800.0,
                owner_meta=owner_meta,
                reclaim_if_dead_pid=True,
            )
        finally:
            con.close()
        if acquired:
            self._holds_house_browser_lock = True
            self._active_lock_key = lock_key
            self._house_locks_db_path = lock_path
            return True, None
        lock_info = _inspect_house_browser_lock(
            self_entity_slug=self._entity_slug,
            lock_path=lock_path,
            lock_key=lock_key,
        )
        return False, self._build_busy_payload(lock_info)

    def _release_house_browser_lock(self) -> None:
        if not self._holds_house_browser_lock:
            return
        lock_path = self._house_locks_db_path or self._resolve_house_locks_db_path()
        lock_key = self._active_lock_key or "house:browser_window"
        try:
            con = open_locks_db(lock_path)
            try:
                finish(con, lock_key, expected_manager_id=self._manager_id)
            finally:
                con.close()
        except Exception:
            pass
        finally:
            self._holds_house_browser_lock = False
            self._active_lock_key = None

    def is_live_running(self) -> bool:
        """Check whether this manager's worker & browser backend are actually alive."""
        if not self._worker.has_live_thread:
            return False
        try:
            running = bool(self._worker.submit(lambda b: b.is_running))
        except Exception:
            running = False
        if not running and self._holds_house_browser_lock:
            # Host closed the OS window manually: reconcile state & release house lock cleanly.
            saved = self._read_saved_tabs()
            self._persist_state([], session_open=False, saved_tabs=saved)
            self._release_house_browser_lock()
        return running

    def _read_saved_tabs(self) -> list[dict[str, str]]:
        raw = _read_state_file_raw(self._state_path)
        raw_saved = raw.get("saved_tabs")
        if isinstance(raw_saved, list):
            return _extract_http_tabs(raw_saved, max_tabs=self.cfg.max_open_tabs)
        return []

    def _restore_saved_tabs_if_any(self) -> int:
        if not self.cfg.restore_tabs_on_start:
            return 0
        saved = self._read_saved_tabs()
        if not saved:
            return 0
        current_tabs = self._worker.submit(lambda b: b.list_tabs())
        existing_http = _extract_http_tabs(current_tabs, max_tabs=self.cfg.max_open_tabs)
        if existing_http:
            return 0
        restored = 0
        for idx, item in enumerate(saved[: self.cfg.max_open_tabs]):
            url = item["url"]
            try:
                clean_url, _host, lease = self._validate_and_check_lease(url)
                if lease is not None:
                    continue
                if idx == 0 and current_tabs:
                    r = self._worker.submit(lambda b, u=clean_url: b.navigate(u, origin="restore"))
                else:
                    r = self._worker.submit(lambda b, u=clean_url: b.new_tab(u, origin="restore"))
                if isinstance(r, dict) and r.get("tab_id"):
                    tid = str(r["tab_id"]).strip()
                    self._restored_tab_urls[tid] = str(r.get("url") or clean_url)
                    self._current_turn_loaded_tabs.discard(tid)
                restored += 1
            except Exception:
                continue
        return restored

    def _ensure_started_with_lease(self, *, restore_tabs: bool = True) -> dict[str, Any] | None:
        """Acquire browser lease and start backend before ANY auto-starting browser tool."""
        self._require_enabled()
        self._touch()
        should_lock, lock_key = self._should_acquire_browser_lock()
        if self.is_live_running():
            if should_lock and (not self._holds_house_browser_lock or self._active_lock_key != lock_key):
                acquired, busy = self._acquire_house_browser_lock()
                if not acquired:
                    return busy
            return None
        acquired, busy = self._acquire_house_browser_lock()
        if not acquired:
            return busy
        try:
            self._worker.submit(lambda b: b.start())
            if restore_tabs:
                self._restore_saved_tabs_if_any()
            tabs = self._worker.submit(lambda b: b.list_tabs())
            self._persist_state(tabs, session_open=True)
        except Exception:
            self._release_house_browser_lock()
            raise
        return None

    def close(self) -> None:
        try:
            if self._worker.has_live_thread:
                try:
                    if bool(self._worker.submit(lambda b: b.is_running)):
                        tabs = self._worker.submit(lambda b: b.list_tabs())
                        saved = _extract_http_tabs(tabs, max_tabs=self.cfg.max_open_tabs) or self._read_saved_tabs()
                        self._persist_state([], session_open=False, saved_tabs=saved)
                except Exception:
                    pass
            self._worker.close()
        finally:
            self._current_turn_loaded_tabs.clear()
            self._restored_tab_urls.clear()
            self._release_house_browser_lock()

    def _require_enabled(self) -> None:
        if not self.cfg.enabled:
            raise PermissionError("browser_session is disabled in config/browser.json")

    def _persist_state(
        self,
        tabs: list[dict[str, Any]],
        *,
        session_open: bool,
        saved_tabs: list[dict[str, str]] | None = None,
    ) -> None:
        if saved_tabs is not None:
            eff_saved = _extract_http_tabs(saved_tabs, max_tabs=self.cfg.max_open_tabs)
        elif session_open:
            cur_http = _extract_http_tabs(tabs, max_tabs=self.cfg.max_open_tabs)
            eff_saved = cur_http if cur_http else self._read_saved_tabs()
        else:
            eff_saved = self._read_saved_tabs()
        _atomic_write_json(
            self._state_path,
            {
                "session_open": session_open,
                "is_open": session_open,
                "tab_count": len(tabs),
                "active_title": _active_tab_title(tabs) if session_open else "",
                "tabs": tabs,
                "saved_tabs": eff_saved,
                "saved_tab_count": len(eff_saved),
                "updated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            },
        )

    def _check_domain_suppression(self, host: str) -> dict[str, Any] | None:
        lcon = open_locks_db(self._locks_db_path)
        try:
            return get_active_suppression(lcon, f"browser_domain:{host}")
        finally:
            lcon.close()

    def _set_domain_challenge_lease(self, host: str, kind: str) -> dict[str, Any]:
        lcon = open_locks_db(self._locks_db_path)
        try:
            return set_suppression_lease(
                lcon,
                f"browser_domain:{host}",
                duration_s=float(self.cfg.challenge_backoff_minutes) * 60.0,
                reason=f"honest_challenge_or_paywall:{kind}",
                source_layer="browser_session",
                mode="backoff",
            )
        finally:
            lcon.close()

    def _validate_and_check_lease(self, url: str) -> tuple[str, str, dict[str, Any] | None]:
        clean_url = self._dns_cache.validate(url)
        host = (urlparse(clean_url).hostname or "").strip().lower()
        lease = self._check_domain_suppression(host)
        return clean_url, host, lease

    def _fence_page_snapshot(
        self,
        snap: dict[str, Any],
        *,
        tab_provenance: str | None = None,
        offset: int = 0,
        limit: int | None = None,
    ) -> dict[str, Any]:
        if isinstance(offset, bool):
            raise ValueError("offset must be a non-negative integer")
        try:
            offset_int = int(offset)
        except (TypeError, ValueError) as exc:
            raise ValueError("offset must be a non-negative integer") from exc
        if offset_int < 0:
            raise ValueError("offset must be >= 0")

        if limit is not None:
            if isinstance(limit, bool):
                raise ValueError("limit must be a positive integer")
            try:
                req_limit = int(limit)
            except (TypeError, ValueError) as exc:
                raise ValueError("limit must be a positive integer") from exc
            if req_limit <= 0:
                raise ValueError("limit must be a positive integer")
            eff_limit = min(req_limit, self.effective_max_page_chars)
        else:
            eff_limit = self.effective_max_page_chars

        tab_id = str(snap.get("tab_id") or "")
        url = str(snap.get("url") or "")
        prov = tab_provenance or self._classify_tab_provenance(tab_id, url)
        is_prior_or_restored = prov in ("prior_turn_tab", "restored_tab")
        host = (urlparse(url).hostname or "").strip().lower()
        status_code = int(snap.get("status_code", 200))
        title = str(snap.get("title") or "")
        raw_text = str(snap.get("text") or "")

        challenge_kind = detect_challenge_or_paywall(
            url=url,
            status_code=status_code,
            title=title,
            text=raw_text,
        )
        if challenge_kind is not None:
            if host:
                self._set_domain_challenge_lease(host, challenge_kind)
            return {
                "ok": False,
                "status": "challenge_or_paywall_detected",
                "challenge_kind": challenge_kind,
                "domain": host,
                "backoff_minutes": self.cfg.challenge_backoff_minutes,
                "url": url,
                "title": title,
                "error": (
                    f"Stopped honestly at {challenge_kind} on {host or url} "
                    f"(never bypassing anti-bot/paywall gates; domain paused for "
                    f"{self.cfg.challenge_backoff_minutes}m)."
                ),
            }

        san = sanitize_untrusted_text(raw_text)
        merged_report = SanitizeReport(
            text=san.text,
            invisible_unicode_stripped=san.invisible_unicode_stripped,
            anomalous_zero_width_flagged=san.anomalous_zero_width_flagged,
            hidden_stripped_nodes=san.hidden_stripped_nodes + int(snap.get("hidden_stripped_nodes") or 0),
            hidden_stripped_chars=san.hidden_stripped_chars + int(snap.get("hidden_stripped_chars") or 0),
        )
        # Window over sanitized text BEFORE fence_external_data so fences are never clipped and
        # total_chars / next_offset stay in the exact same coordinate space as find_in_page.
        san_text = merged_report.text
        total_chars = len(san_text)
        end_offset = min(total_chars, offset_int + eff_limit)
        has_more = end_offset < total_chars
        body_slice = san_text[offset_int:end_offset] if offset_int < total_chars else ""
        truncated = has_more
        excerpt = body_slice + ("\n...[truncated]" if has_more else "")

        # Harness-authored page receipt capture (`sug_4bc69e5e7263` + `sug_91f6ee979e53`):
        # persist the full sanitized text once per (canonical_url, sha256) and accumulate
        # exact `[offset, end]` windows actually handed to the model.
        receipt_meta: dict[str, Any] | None = None
        try:
            from companion.memory.reading_log import mark_reading_receipts_evicted
            from companion.memory.source_receipts import STORE_PAGE, capture_receipt

            eff_cache = self._cache_dir if self._cache_dir is not None else (self._state_path.parent / "cache")
            eff_lib = self._library_dir
            receipt_meta = capture_receipt(
                store_kind=STORE_PAGE,
                url=url,
                full_text=san_text,
                title=title,
                tool="browser_read_page",
                read_window=(offset_int, end_offset) if end_offset > offset_int else None,
                sanitizer_counts={
                    "hidden_stripped_nodes": merged_report.hidden_stripped_nodes,
                    "hidden_stripped_chars": merged_report.hidden_stripped_chars,
                    "invisible_unicode_stripped": merged_report.invisible_unicode_stripped,
                },
                session_id=self._active_session_id,
                turn_id=self._active_turn_id,
                cache_dir=eff_cache,
                on_evict=(
                    (lambda evs: mark_reading_receipts_evicted(evs, library_dir=eff_lib))
                    if eff_lib is not None
                    else None
                ),
            )
        except Exception:
            receipt_meta = None

        links = list(snap.get("links") or [])[:40]
        links_seeded = 0 if is_prior_or_restored else len(links)
        extra_attrs = (
            {"tab_provenance": prov, "links_seeded": "0"}
            if is_prior_or_restored
            else None
        )
        fenced = fence_external_data(
            excerpt,
            source="browser",
            url=url,
            provenance="READ",
            report=merged_report,
            extra_attrs=extra_attrs,
        )
        out_payload: dict[str, Any] = {
            "ok": True,
            "tab_id": tab_id,
            "url": url,
            "title": title,
            "status_code": status_code,
            "evidence": "READ",
            "tab_provenance": prov,
            "links_seeded": links_seeded,
            "truncated": truncated,
            "total_chars": total_chars,
            "offset_used": offset_int,
            "limit_used": eff_limit,
            "returned_chars": len(body_slice),
            "has_more": has_more,
            "next_offset": end_offset if has_more else None,
            "hidden_stripped_nodes": merged_report.hidden_stripped_nodes,
            "hidden_stripped_chars": merged_report.hidden_stripped_chars,
            "content": fenced,
            "links": links,
        }
        if receipt_meta is not None:
            out_payload["receipt_id"] = str(receipt_meta.get("receipt_id") or "")
            out_payload["content_sha256"] = str(receipt_meta.get("sha256") or "")
            out_payload["stored_chars"] = int(receipt_meta.get("stored_chars") or 0)
            out_payload["read_ranges"] = list(receipt_meta.get("read_ranges") or [])
        return out_payload

    # --- 14 Compact Browser Operations ---

    def session_control(self, action: str = "status", *, clear_tabs: bool = False) -> dict[str, Any]:
        act = (action or "status").strip().lower()
        if act == "status":
            running = self.is_live_running()
            tabs = self._worker.submit(lambda b: b.list_tabs()) if running else []
            saved = self._read_saved_tabs()
            lock_info = _inspect_house_browser_lock(
                self_entity_slug=self._entity_slug,
                lock_path=self._resolve_house_locks_db_path(),
            )
            raw_state = _read_state_file_raw(self._state_path)
            state_says_open = bool(raw_state.get("session_open", False))
            state_stale = bool(state_says_open and not running and not (lock_info.get("held") and lock_info.get("held_by_self") and lock_info.get("holder_pid_alive")))
            return {
                "ok": True,
                "enabled": self.cfg.enabled,
                "running": running,
                "session_open": running,
                "is_open": running,
                "tab_count": len(tabs),
                "active_title": _active_tab_title(tabs) if running else "",
                "saved_tab_count": len(saved),
                "max_open_tabs": self.cfg.max_open_tabs,
                "channel": self.cfg.channel,
                "headless": self.cfg.headless,
                "liveness_source": "live_manager",
                "state_file_says_open": state_says_open,
                "state_file_stale": state_stale,
                "house_lock": lock_info,
            }
        if act == "start":
            busy = self._ensure_started_with_lease(restore_tabs=True)
            if busy is not None:
                return busy
            tabs = self._worker.submit(lambda b: b.list_tabs())
            return {"ok": True, "status": "started", "tabs": tabs, "tab_count": len(tabs)}
        if act == "stop":
            saved_before: list[dict[str, str]] = []
            if not clear_tabs:
                if self.is_live_running():
                    try:
                        live_tabs = self._worker.submit(lambda b: b.list_tabs())
                        saved_before = _extract_http_tabs(live_tabs, max_tabs=self.cfg.max_open_tabs)
                    except Exception:
                        saved_before = self._read_saved_tabs()
                else:
                    saved_before = self._read_saved_tabs()
            try:
                if self._worker.has_live_thread:
                    self._worker.submit(lambda b: b.stop())
                self._persist_state(
                    [],
                    session_open=False,
                    saved_tabs=[] if clear_tabs else saved_before,
                )
            finally:
                self._current_turn_loaded_tabs.clear()
                self._restored_tab_urls.clear()
                self._release_house_browser_lock()
            return {
                "ok": True,
                "status": "stopped",
                "tabs": [],
                "saved_tab_count": 0 if clear_tabs else len(saved_before),
            }
        return {"ok": False, "error": f"invalid action {action!r}; expected 'status', 'start', or 'stop'"}

    def list_tabs(self) -> dict[str, Any]:
        self._require_enabled()
        self._touch()
        if not self.is_live_running():
            saved = self._read_saved_tabs()
            return {
                "ok": True,
                "running": False,
                "tabs": [],
                "count": 0,
                "saved_tab_count": len(saved),
                "saved_tabs": saved,
                "max_open_tabs": self.cfg.max_open_tabs,
            }
        tabs = self._worker.submit(lambda b: b.list_tabs())
        self._persist_state(tabs, session_open=True)
        return {
            "ok": True,
            "running": True,
            "tabs": tabs,
            "count": len(tabs),
            "max_open_tabs": self.cfg.max_open_tabs,
        }

    def new_tab(self, url: str = "") -> dict[str, Any]:
        self._require_enabled()
        clean_url = ""
        if (url or "").strip():
            clean_url, host, lease = self._validate_and_check_lease(url)
            if lease is not None:
                return {
                    "ok": False,
                    "status": "domain_suppressed",
                    "domain": host,
                    "remaining_s": round(float(lease.get("remaining_s", 0.0)), 1),
                    "error": f"Domain {host!r} is paused ({lease.get('reason')}).",
                }
        busy = self._ensure_started_with_lease(restore_tabs=True)
        if busy is not None:
            return busy
        eff_max_tabs = self.effective_max_open_tabs
        res = self._worker.submit(
            lambda b: (
                b.new_tab(clean_url, max_open_tabs_override=eff_max_tabs)
                if self._bypass_caps
                else b.new_tab(clean_url)
            )
        )
        if clean_url and isinstance(res, dict) and res.get("tab_id"):
            self._record_current_turn_tab(str(res["tab_id"]))
        tabs = self._worker.submit(lambda b: b.list_tabs())
        self._persist_state(tabs, session_open=True)
        return {"ok": True, **res}

    def switch_tab(self, tab_id: str) -> dict[str, Any]:
        self._require_enabled()
        self._touch()
        if not self.is_live_running():
            return {"ok": False, "error": "browser session is not currently running"}
        res = self._worker.submit(lambda b: b.switch_tab(tab_id))
        tabs = self._worker.submit(lambda b: b.list_tabs())
        self._persist_state(tabs, session_open=True)
        return {"ok": True, **res}

    def close_tab(self, tab_id: str) -> dict[str, Any]:
        self._require_enabled()
        self._touch()
        if not self.is_live_running():
            return {"ok": False, "error": "browser session is not currently running"}
        res = self._worker.submit(lambda b: b.close_tab(tab_id))
        self._current_turn_loaded_tabs.discard(str(tab_id or "").strip())
        self._restored_tab_urls.pop(str(tab_id or "").strip(), None)
        tabs = self._worker.submit(lambda b: b.list_tabs())
        self._persist_state(
            tabs,
            session_open=bool(tabs),
            saved_tabs=_extract_http_tabs(tabs, max_tabs=self.cfg.max_open_tabs),
        )
        return {"ok": True, **res}

    def navigate(self, url: str) -> dict[str, Any]:
        self._require_enabled()
        clean_url, host, lease = self._validate_and_check_lease(url)
        if lease is not None:
            return {
                "ok": False,
                "status": "domain_suppressed",
                "domain": host,
                "remaining_s": round(float(lease.get("remaining_s", 0.0)), 1),
                "error": f"Domain {host!r} is paused ({lease.get('reason')}).",
            }
        was_running = self.is_live_running()
        busy = self._ensure_started_with_lease(restore_tabs=True)
        if busy is not None:
            return busy
        # If saved tabs were just restored on a cold start, open the requested URL in a new tab
        # (when headroom allows) so we don't clobber the first restored tab.
        if not was_running:
            cur_tabs = self._worker.submit(lambda b: b.list_tabs())
            if _extract_http_tabs(cur_tabs, max_tabs=self.cfg.max_open_tabs) and len(cur_tabs) < self.cfg.max_open_tabs:
                nav = self._worker.submit(lambda b: b.new_tab(clean_url))
            else:
                nav = self._worker.submit(lambda b: b.navigate(clean_url))
        else:
            nav = self._worker.submit(lambda b: b.navigate(clean_url))
        snap = self._worker.submit(lambda b: b.read_page())
        nav_tab_id = str((nav.get("tab_id") if isinstance(nav, dict) else "") or snap.get("tab_id") or "")
        if nav_tab_id:
            self._record_current_turn_tab(nav_tab_id)
        tabs = self._worker.submit(lambda b: b.list_tabs())
        self._persist_state(tabs, session_open=True)
        fenced_check = self._fence_page_snapshot(snap, tab_provenance="current_turn")
        if not fenced_check.get("ok"):
            return fenced_check
        return {"ok": True, **nav}

    def search(self, query: str) -> dict[str, Any]:
        self._require_enabled()
        q = (query or "").strip()
        if not q:
            return {"ok": False, "error": "search query must be non-empty"}
        search_url = self.cfg.default_search_url.replace("{query}", quote_plus(q))
        nav = self.navigate(search_url)
        if not nav.get("ok"):
            return nav
        return self.read_page()

    def open_link(
        self,
        *,
        index: int | None = None,
        url: str = "",
        url_checker: Callable[[str], tuple[bool, str]] | None = None,
    ) -> dict[str, Any]:
        self._require_enabled()
        target_url = (url or "").strip()
        if not target_url and index is not None:
            busy = self._ensure_started_with_lease(restore_tabs=True)
            if busy is not None:
                return busy
            snap = self._worker.submit(lambda b: b.read_page())
            links = list(snap.get("links") or [])
            idx = int(index)
            match = next((lk for lk in links if int(lk.get("index", -1)) == idx), None)
            if match is None:
                return {"ok": False, "error": f"link index {idx} not found on current page"}
            target_url = str(match.get("href") or "")
            prov = self._classify_tab_provenance(
                str(snap.get("tab_id") or ""), str(snap.get("url") or "")
            )
            if prov != "current_turn" and url_checker is not None and target_url:
                ok_url, url_reason = url_checker(target_url)
                if not ok_url:
                    return {
                        "ok": False,
                        "status": "refused",
                        "error_kind": "semantic_refusal",
                        "tab_provenance": prov,
                        "url": target_url,
                        "error": f"url provenance blocked: {url_reason}",
                    }
        if not target_url:
            return {"ok": False, "error": "open_link requires either a valid link index or url"}
        return self.navigate(target_url)

    def history(self, limit: int = 20) -> dict[str, Any]:
        self._require_enabled()
        self._touch()
        if not self._worker.has_live_thread:
            return {
                "ok": True,
                "history": [],
                "count": 0,
                "visited_count": 0,
                "restored_count": 0,
            }
        items = self._worker.submit(lambda b: b.history(limit=limit))
        restored_n = sum(1 for it in items if str(it.get("origin") or "") == "restore")
        visited_n = len(items) - restored_n
        return {
            "ok": True,
            "history": items,
            "count": len(items),
            "visited_count": visited_n,
            "restored_count": restored_n,
        }

    def read_page(
        self,
        *,
        offset: int = 0,
        limit: int | None = None,
    ) -> dict[str, Any]:
        busy = self._ensure_started_with_lease(restore_tabs=True)
        if busy is not None:
            return busy
        snap = self._worker.submit(lambda b: b.read_page())
        return self._fence_page_snapshot(snap, offset=offset, limit=limit)

    def scroll(self, direction: str = "down", amount: int = 800) -> dict[str, Any]:
        busy = self._ensure_started_with_lease(restore_tabs=True)
        if busy is not None:
            return busy
        res = self._worker.submit(lambda b: b.scroll(direction=direction, amount=amount))
        return {"ok": True, **res}

    def find_in_page(self, query: str) -> dict[str, Any]:
        busy = self._ensure_started_with_lease(restore_tabs=True)
        if busy is not None:
            return busy
        snap = self._worker.submit(lambda b: b.read_page())
        # Single full-text sanitize BEFORE searching so start/end/match_offsets match read_page().
        san_text = sanitize_untrusted_text(str(snap.get("text") or "")).text
        found = _find_text_matches(san_text, query)
        fenced_hits: list[dict[str, Any]] = []
        for h in found["raw_hits"]:
            fenced_ex = fence_external_data(
                h["excerpt"],
                source="browser_find",
                provenance="READ",
            )
            fenced_hits.append(
                {
                    "start": int(h["start"]),
                    "end": int(h["end"]),
                    "excerpt": fenced_ex,
                }
            )
        return {
            "ok": True,
            "query": found["query"],
            "matches": len(fenced_hits),
            "total_matches": found["total_matches"],
            "total_chars": len(san_text),
            "match_offsets": found["match_offsets"],
            "offsets_truncated": found["offsets_truncated"],
            "hits": fenced_hits,
            "excerpts": [h["excerpt"] for h in fenced_hits],
        }

    def screenshot(self) -> dict[str, Any]:
        busy = self._ensure_started_with_lease(restore_tabs=True)
        if busy is not None:
            return busy
        png_bytes = self._worker.submit(lambda b: b.screenshot_png())
        return {
            "ok": True,
            "mime_type": "image/png",
            "byte_len": len(png_bytes),
            "data_b64": base64.b64encode(png_bytes).decode("ascii"),
        }

    def bookmark(
        self,
        *,
        action: str = "list",
        url: str = "",
        title: str = "",
        note: str = "",
        origin: str = "waking_chat",
        human_reviewed: bool = False,
    ) -> dict[str, Any]:
        """Manage `data/browser_bookmarks.json` with V9 taint fields (`origin`, `human_reviewed`)."""
        items: list[dict[str, Any]] = []
        if self._bookmarks_path.is_file():
            try:
                raw = json.loads(self._bookmarks_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict) and isinstance(raw.get("bookmarks"), list):
                    items = list(raw["bookmarks"])
            except (OSError, ValueError):
                items = []

        act = (action or "list").strip().lower()
        if act == "list":
            return {"ok": True, "bookmarks": items, "count": len(items)}
        if act == "add":
            clean_url = self._dns_cache.validate(url)
            clean_title = (title or clean_url).strip()
            clean_origin = (origin or "waking_chat").strip().lower()
            rec = {
                "bookmark_id": f"bm_{uuid.uuid4().hex[:10]}",
                "url": clean_url,
                "title": clean_title,
                "note": (note or "").strip(),
                "origin": clean_origin,
                "human_reviewed": bool(human_reviewed),
                "created_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            items.append(rec)
            _atomic_write_json(self._bookmarks_path, {"bookmarks": items})
            return {"ok": True, "status": "bookmarked", "bookmark": rec}
        if act == "remove":
            target = (url or "").strip()
            before = len(items)
            items = [b for b in items if b.get("url") != target and b.get("bookmark_id") != target]
            _atomic_write_json(self._bookmarks_path, {"bookmarks": items})
            return {"ok": True, "removed": before - len(items), "count": len(items)}
        return {"ok": False, "error": f"invalid bookmark action {action!r}; expected 'list', 'add', or 'remove'"}


def get_live_browser_manager(
    *,
    cfg: BrowserConfig | None = None,
    cfg_path: str | Path | None = None,
    backend: BrowserBackend | None = None,
    locks_db_path: str | Path | None = None,
    state_path: str | Path | None = None,
    bookmarks_path: str | Path | None = None,
    resolve_dns: bool | None = None,
    entity_slug: str | None = None,
    entity_display_name: str | None = None,
    source: str = "waking_chat",
) -> BrowserSessionManager:
    """Return the persistent process-wide `BrowserSessionManager` for the active resident."""
    cur_slug, cur_name = _current_entity_identity()
    key = (entity_slug or cur_slug).strip() or "default"
    display = (entity_display_name or cur_name).strip() or key
    _sweep_idle_live_managers(exclude_slug=key)
    with _LIVE_MANAGERS_LOCK:
        existing = _LIVE_BROWSER_MANAGERS.get(key)
        if existing is not None and not existing._worker._closed:
            if cfg is not None:
                existing.cfg = cfg
            elif cfg_path is not None:
                existing.cfg = load_browser_config(cfg_path)
            existing._touch()
            return existing
        mgr = BrowserSessionManager(
            cfg=cfg,
            cfg_path=cfg_path,
            backend=backend,
            locks_db_path=locks_db_path,
            state_path=state_path,
            bookmarks_path=bookmarks_path,
            resolve_dns=resolve_dns,
            entity_slug=key,
            entity_display_name=display,
            source=source,
        )
        _LIVE_BROWSER_MANAGERS[key] = mgr
        return mgr


def peek_live_browser_manager(entity_slug: str | None = None) -> BrowserSessionManager | None:
    """Inspect a resident's live `BrowserSessionManager` without creating or starting one."""
    cur_slug, _ = _current_entity_identity()
    key = (entity_slug or cur_slug).strip() or "default"
    with _LIVE_MANAGERS_LOCK:
        mgr = _LIVE_BROWSER_MANAGERS.get(key)
        if mgr is not None and mgr._worker._closed:
            _LIVE_BROWSER_MANAGERS.pop(key, None)
            return None
        return mgr


def close_live_browser_manager(
    entity_slug: str | None = None,
    *,
    clear_tabs: bool = False,
) -> dict[str, Any]:
    """Stop and remove the resident's live browser manager and release any owned house lock."""
    cur_slug, _ = _current_entity_identity()
    key = (entity_slug or cur_slug).strip() or "default"
    with _LIVE_MANAGERS_LOCK:
        mgr = _LIVE_BROWSER_MANAGERS.pop(key, None)

    result: dict[str, Any] = {"ok": True, "status": "stopped", "tabs": [], "saved_tab_count": 0}
    if mgr is not None:
        try:
            result = mgr.session_control(action="stop", clear_tabs=clear_tabs)
        finally:
            mgr.close()
    else:
        # Even without an in-process manager, reconcile stale state file & dead/own lock cleanly.
        cfg = load_browser_config()
        st_path = _resolve_repo_relative(cfg.state_path)
        raw_st = _read_state_file_raw(st_path)
        saved = [] if clear_tabs else _extract_http_tabs(raw_st.get("saved_tabs") or raw_st.get("tabs") or [], max_tabs=cfg.max_open_tabs)
        if st_path.is_file() or clear_tabs:
            _atomic_write_json(
                st_path,
                {
                    "session_open": False,
                    "is_open": False,
                    "tab_count": 0,
                    "active_title": "",
                    "tabs": [],
                    "saved_tabs": saved,
                    "saved_tab_count": len(saved),
                    "updated_at_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
            )
        result["saved_tab_count"] = len(saved)

    # Release browser window lock if still held by this entity (dead PID or same PID).
    lock_path = get_base_dir() / "data" / "house_locks.sqlite"
    if lock_path.is_file():
        for info in (
            _inspect_house_browser_lock(self_entity_slug=key, lock_path=lock_path),
            _inspect_house_browser_lock(self_entity_slug=key, lock_path=lock_path, lock_key="house:browser_window"),
        ):
            if info.get("held") and info.get("held_by_self") and (
                info.get("holder_pid") == os.getpid() or info.get("holder_pid_alive") is False
            ):
                try:
                    con = open_locks_db(lock_path)
                    try:
                        finish(con, str(info.get("lock_key") or "house:browser_window"))
                    finally:
                        con.close()
                except Exception:
                    pass
    return result


def close_all_live_browser_managers() -> None:
    """Cleanly stop all registered live browser managers on process shutdown."""
    with _LIVE_MANAGERS_LOCK:
        items = list(_LIVE_BROWSER_MANAGERS.items())
        _LIVE_BROWSER_MANAGERS.clear()
    for _slug, mgr in items:
        try:
            mgr.close()
        except Exception:
            pass


atexit.register(close_all_live_browser_managers)


def read_browser_status_summary(
    *,
    cfg_path: str | Path | None = None,
    state_path: str | Path | None = None,
    bookmarks_path: str | Path | None = None,
    entity_slug: str | None = None,
) -> dict[str, Any]:
    """Return an honest, privacy-safe status summary checking live manager, house lock, and state file."""
    cfg = load_browser_config(cfg_path)
    st_path = Path(state_path) if state_path is not None else _resolve_repo_relative(cfg.state_path)
    bm_path = (
        Path(bookmarks_path)
        if bookmarks_path is not None
        else _resolve_repo_relative(cfg.bookmarks_path)
    )
    cur_slug, _ = _current_entity_identity()
    eff_slug = (entity_slug or cur_slug).strip() or "default"

    raw_st = _read_state_file_raw(st_path)
    state_says_open = bool(raw_st.get("session_open", False))
    saved_tabs = _extract_http_tabs(raw_st.get("saved_tabs") or [], max_tabs=cfg.max_open_tabs)
    lock_path = (
        (st_path.parent / "house_locks.sqlite")
        if (state_path is not None and not _is_path_inside_base(st_path))
        else None
    )
    lock_info = _inspect_house_browser_lock(self_entity_slug=eff_slug, lock_path=lock_path)

    live_mgr = peek_live_browser_manager(eff_slug)
    # Only consult live_mgr if it points at the same state file (respects isolated tmp_path tests).
    if live_mgr is not None and state_path is not None and live_mgr._state_path.resolve() != st_path.resolve():
        live_mgr = None

    liveness_source = "state_file_only"
    active_title = str(raw_st.get("active_title") or "").strip()[:160]
    if live_mgr is not None:
        running = live_mgr.is_live_running()
        tabs = live_mgr._worker.submit(lambda b: b.list_tabs()) if running else []
        session_open = running
        tab_count = len(tabs)
        active_title = _active_tab_title(tabs) if running else ""
        liveness_source = "live_manager"
        state_stale = bool(state_says_open and not running)
    elif lock_info.get("held") and lock_info.get("held_by_self") and lock_info.get("holder_pid_alive"):
        session_open = True
        tab_count = int(raw_st.get("tab_count", 0)) if state_says_open else 0
        liveness_source = "house_lock_pid"
        state_stale = not state_says_open
    else:
        # No live in-process manager and no live self-owned house lock.
        if state_says_open and state_path is None:
            session_open = False
            tab_count = 0
            active_title = ""
            state_stale = True
            liveness_source = "house_lock_pid" if lock_info.get("held") else "reconciled_closed"
        else:
            session_open = state_says_open
            tab_count = int(raw_st.get("tab_count", 0)) if state_says_open else 0
            state_stale = False

    bookmark_count = 0
    if bm_path.is_file():
        try:
            bm = json.loads(bm_path.read_text(encoding="utf-8"))
            bookmark_count = len(bm.get("bookmarks") or [])
        except (OSError, ValueError):
            pass

    return {
        "enabled": cfg.enabled,
        "channel": cfg.channel,
        "headless": cfg.headless,
        "running": session_open,
        "session_open": session_open,
        "is_open": session_open,
        "tab_count": tab_count,
        "saved_tab_count": len(saved_tabs),
        "active_title": active_title,
        "max_open_tabs": cfg.max_open_tabs,
        "bookmark_count": bookmark_count,
        "liveness_source": liveness_source,
        "state_file_says_open": state_says_open,
        "state_file_stale": state_stale,
        "house_lock": lock_info,
    }


BROWSER_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {"name": "browser_list_tabs", "description": "List open read-only browser tabs.", "parameters": {"type": "object", "properties": {}}},
    {"name": "browser_new_tab", "description": "Open a new read-only browser tab (max 12).", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}}},
    {"name": "browser_switch_tab", "description": "Switch active browser tab by tab_id.", "parameters": {"type": "object", "properties": {"tab_id": {"type": "string"}}, "required": ["tab_id"]}},
    {"name": "browser_close_tab", "description": "Close an open browser tab by tab_id.", "parameters": {"type": "object", "properties": {"tab_id": {"type": "string"}}, "required": ["tab_id"]}},
    {"name": "browser_navigate", "description": "Navigate active read-only tab to a public http(s) URL.", "parameters": {"type": "object", "properties": {"url": {"type": "string"}}, "required": ["url"]}},
    {"name": "browser_search", "description": "Search the web in the active read-only browser tab.", "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]}},
    {"name": "browser_open_link", "description": "Open a link from the current page by numeric index or public URL.", "parameters": {"type": "object", "properties": {"index": {"type": "integer"}, "url": {"type": "string"}}}},
    {"name": "browser_history", "description": "List recent visited URLs in this browser session.", "parameters": {"type": "object", "properties": {"limit": {"type": "integer"}}}},
    {
        "name": "browser_read_page",
        "description": (
            "Read visible fenced text and links from the active tab (hidden DOM stripped, READ provenance). "
            "Supports optional `offset` and `limit` windowing over the sanitized page text (`total_chars`, "
            "`offset_used`, `has_more`, `next_offset`) to read long documents past the per-call cap."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "offset": {
                    "type": "integer",
                    "description": "0-based starting character offset in sanitized page text (default 0).",
                },
                "limit": {
                    "type": "integer",
                    "description": "Maximum characters to return (clamped to max_page_chars).",
                },
            },
        },
    },
    {"name": "browser_scroll", "description": "Scroll the active tab up or down.", "parameters": {"type": "object", "properties": {"direction": {"type": "string", "enum": ["down", "up"]}, "amount": {"type": "integer"}}}},
    {
        "name": "browser_find_in_page",
        "description": (
            "Find text matches across the full sanitized page text in the active browser tab. "
            "Returns up to 10 fenced `excerpts` / `hits` (`start`, `end`, `excerpt`), plus `total_matches`, "
            "`total_chars`, and up to 200 integer `match_offsets` directly usable with `browser_read_page(offset=...)`."
        ),
        "parameters": {"type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"]},
    },
    {"name": "browser_screenshot", "description": "Capture a PNG screenshot of the active browser viewport.", "parameters": {"type": "object", "properties": {}}},
    {
        "name": "browser_bookmark",
        "description": "List, add, or remove bookmarks in data/browser_bookmarks.json (tracked with origin & human_reviewed).",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["list", "add", "remove"]},
                "url": {"type": "string"},
                "title": {"type": "string"},
                "note": {"type": "string"},
            },
        },
    },
    {
        "name": "browser_session_control",
        "description": "Check status, start, or stop the persistent headed browser session (preserves open tabs on stop unless clear_tabs=true).",
        "parameters": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["status", "start", "stop"]},
                "clear_tabs": {"type": "boolean"},
            },
        },
    },
]


def make_browser_tool_handlers(
    manager: BrowserSessionManager,
    *,
    is_primary: bool = True,
    origin: str = "waking_chat",
    url_checker: Callable[[str], tuple[bool, str]] | None = None,
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Bind all 14 compact browser tool handlers (hard-refusing non-primary guest sessions)."""
    if not is_primary:
        raise PermissionError("Headed browser tools are strictly forbidden on guest sessions.")

    def _safe(fn: Callable[[dict[str, Any]], dict[str, Any]]) -> Callable[[dict[str, Any]], dict[str, Any]]:
        def _wrapped(args: dict[str, Any]) -> dict[str, Any]:
            try:
                return fn(args)
            except (PermissionError, ValueError, KeyError, RuntimeError) as exc:
                return {"ok": False, "error": str(exc)}
            except Exception as exc:
                err_text = str(exc)
                lower_err = err_text.lower()
                try:
                    from companion.ops.logs import log_companion_event

                    log_companion_event(
                        category="browser",
                        level="warning",
                        message=f"Browser tool error ({type(exc).__name__}): {err_text[:300]}",
                        details={"error_type": type(exc).__name__},
                    )
                except Exception:
                    pass
                if (
                    "opening in existing browser session" in lower_err
                    or "profile is already in use" in lower_err
                ):
                    return {
                        "ok": False,
                        "status": "browser_profile_in_use",
                        "error_type": type(exc).__name__,
                        "error": (
                            "The browser profile is already in use by an existing Chromium/Edge process. "
                            "Close the open browser window (or call browser_session_control('stop') / UI Close Browser) and retry."
                        ),
                        "detail": err_text[:300],
                    }
                return {
                    "ok": False,
                    "status": "browser_error",
                    "error_type": type(exc).__name__,
                    "error": err_text[:400] or type(exc).__name__,
                }

        return _wrapped

    def _parse_opt_int(raw_val: Any, *, default: int | None, name: str) -> Any:
        if raw_val is None:
            return default
        if isinstance(raw_val, bool):
            raise ValueError(f"{name} must be an integer")
        try:
            return int(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{name} must be an integer") from exc

    return {
        "browser_list_tabs": _safe(lambda _a: manager.list_tabs()),
        "browser_new_tab": _safe(lambda a: manager.new_tab(str(a.get("url") or ""))),
        "browser_switch_tab": _safe(lambda a: manager.switch_tab(str(a.get("tab_id") or ""))),
        "browser_close_tab": _safe(lambda a: manager.close_tab(str(a.get("tab_id") or ""))),
        "browser_navigate": _safe(lambda a: manager.navigate(str(a.get("url") or ""))),
        "browser_search": _safe(lambda a: manager.search(str(a.get("query") or ""))),
        "browser_open_link": _safe(
            lambda a: manager.open_link(
                index=int(a["index"]) if a.get("index") is not None else None,
                url=str(a.get("url") or ""),
                url_checker=url_checker,
            )
        ),
        "browser_history": _safe(lambda a: manager.history(limit=int(a.get("limit", 20)))),
        "browser_read_page": _safe(
            lambda a: manager.read_page(
                offset=_parse_opt_int(a.get("offset"), default=0, name="offset"),
                limit=_parse_opt_int(a.get("limit"), default=None, name="limit"),
            )
        ),
        "browser_scroll": _safe(
            lambda a: manager.scroll(
                direction=str(a.get("direction") or "down"),
                amount=int(a.get("amount", 800)),
            )
        ),
        "browser_find_in_page": _safe(lambda a: manager.find_in_page(str(a.get("query") or ""))),
        "browser_screenshot": _safe(lambda _a: manager.screenshot()),
        "browser_bookmark": _safe(
            lambda a: manager.bookmark(
                action=str(a.get("action") or "list"),
                url=str(a.get("url") or ""),
                title=str(a.get("title") or ""),
                note=str(a.get("note") or ""),
                origin=origin,
                human_reviewed=False,
            )
        ),
        "browser_session_control": _safe(
            lambda a: manager.session_control(
                action=str(a.get("action") or "status"),
                clear_tabs=bool(a.get("clear_tabs", False)),
            )
        ),
    }
