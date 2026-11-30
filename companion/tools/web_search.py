"""Read-only web search (`web_search`) & webpage reader (`fetch_webpage`).

Strictly read-only information lookup configured via `config/web_search.json`—
completely separate from fail-closed outbound messaging (`config/outbound.json`).
- `web_search`: DuckDuckGo HTML search returning `READ`-tagged titles, URLs, and snippets.
- `fetch_webpage`: SSRF-protected read-only page fetch that blocks localhost,
  loopback, private, link-local, and non-HTTP(S) URLs, strips scripts/styles,
  and returns size-capped plain text tagged with `READ` provenance.
"""

from __future__ import annotations

import datetime as dt
import html
import ipaddress
import json
import socket
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

import httpx

from companion.config import get_config_dir
from companion.guards.chip_policy import ConfigError

SUPPORTED_SEARCH_PROVIDERS: frozenset[str] = frozenset({"duckduckgo_html"})
DDG_HTML_ENDPOINT = "https://html.duckduckgo.com/html/"
_MAX_FETCH_BYTES = 512_000


@dataclass(frozen=True)
class WebSearchConfig:
    enabled: bool = True
    provider: str = "duckduckgo_html"
    max_results: int = 5
    timeout_seconds: float = 10.0
    max_calls_per_turn: int = 2
    fetch_enabled: bool = True
    max_fetch_calls_per_turn: int = 2
    max_fetch_chars: int = 6000
    allow_guests: bool = False


def resolve_web_search_config_path(cfg_path: str | Path | None = None) -> Path:
    if cfg_path is not None:
        return Path(cfg_path)
    from companion.config import resolve_config_with_example

    return resolve_config_with_example("web_search.json")


def load_web_search_config(cfg_path: str | Path | None = None) -> WebSearchConfig:
    path = resolve_web_search_config_path(cfg_path)
    if not path.is_file():
        return WebSearchConfig(enabled=False, fetch_enabled=False)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ConfigError(f"failed to load web_search config {path}: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError(f"web_search config must be a JSON object: {path}")

    provider = str(raw.get("provider") or "duckduckgo_html").strip()
    if provider not in SUPPORTED_SEARCH_PROVIDERS:
        raise ConfigError(
            f"unsupported web_search provider {provider!r}; "
            f"expected one of {sorted(SUPPORTED_SEARCH_PROVIDERS)}"
        )

    max_results = int(raw.get("max_results", 5))
    timeout_s = float(raw.get("timeout_seconds", 10.0))
    max_calls = int(raw.get("max_calls_per_turn", 2))
    max_fetch_calls = int(raw.get("max_fetch_calls_per_turn", 2))
    max_fetch_chars = int(raw.get("max_fetch_chars", 6000))
    if max_results < 1 or max_results > 15:
        raise ConfigError("web_search.json 'max_results' must be between 1 and 15")
    if timeout_s <= 0:
        raise ConfigError("web_search.json 'timeout_seconds' must be positive")
    if max_calls < 1 or max_calls > 10:
        raise ConfigError("web_search.json 'max_calls_per_turn' must be between 1 and 10")
    if max_fetch_calls < 1 or max_fetch_calls > 10:
        raise ConfigError("web_search.json 'max_fetch_calls_per_turn' must be between 1 and 10")
    if max_fetch_chars < 500 or max_fetch_chars > 30000:
        raise ConfigError("web_search.json 'max_fetch_chars' must be between 500 and 30000")

    return WebSearchConfig(
        enabled=bool(raw.get("enabled", False)),
        provider=provider,
        max_results=max_results,
        timeout_seconds=timeout_s,
        max_calls_per_turn=max_calls,
        fetch_enabled=bool(raw.get("fetch_enabled", True)),
        max_fetch_calls_per_turn=max_fetch_calls,
        max_fetch_chars=max_fetch_chars,
        allow_guests=bool(raw.get("allow_guests", False)),
    )


def _unwrap_ddg_url(href: str) -> str:
    """Extract clean target URL from DuckDuckGo redirect links (`//duckduckgo.com/l/?uddg=...`)."""
    cleaned = html.unescape((href or "").strip())
    if not cleaned:
        return ""
    if cleaned.startswith("//"):
        cleaned = "https:" + cleaned
    parsed = urlparse(cleaned)
    if "duckduckgo.com" in parsed.netloc and parsed.path.startswith("/l/"):
        qs = parse_qs(parsed.query)
        uddg = qs.get("uddg")
        if uddg and uddg[0]:
            return unquote(uddg[0])
    return cleaned


class _DDGHtmlParser(HTMLParser):
    """Minimal stdlib parser for DuckDuckGo HTML search result cards."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.results: list[dict[str, str]] = []
        self._in_title_link = False
        self._in_snippet = False
        self._current_href = ""
        self._title_parts: list[str] = []
        self._snippet_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = {k.lower(): (v or "") for k, v in attrs}
        classes = set(attr_map.get("class", "").split())
        if tag == "a" and "result__a" in classes:
            self._in_title_link = True
            self._current_href = _unwrap_ddg_url(attr_map.get("href", ""))
            self._title_parts = []
        elif "result__snippet" in classes:
            self._in_snippet = True
            self._snippet_parts = []

    def handle_endtag(self, tag: str) -> None:
        if tag == "a" and self._in_title_link:
            self._in_title_link = False
            title = " ".join("".join(self._title_parts).split())
            if title and self._current_href:
                self.results.append(
                    {"title": title, "url": self._current_href, "snippet": ""}
                )
            self._current_href = ""
            self._title_parts = []
        elif self._in_snippet and tag in ("a", "div", "span", "td", "p"):
            self._in_snippet = False
            snippet = " ".join("".join(self._snippet_parts).split())
            if snippet and self.results and not self.results[-1]["snippet"]:
                self.results[-1]["snippet"] = snippet
            self._snippet_parts = []

    def handle_data(self, data: str) -> None:
        if self._in_title_link:
            self._title_parts.append(data)
        elif self._in_snippet:
            self._snippet_parts.append(data)


def parse_duckduckgo_html(raw_html: str, *, limit: int = 5) -> list[dict[str, str]]:
    parser = _DDGHtmlParser()
    parser.feed(raw_html or "")
    parser.close()
    return parser.results[: max(1, int(limit))]


def run_web_search(
    query: str,
    *,
    cfg: WebSearchConfig | None = None,
    cfg_path: str | Path | None = None,
    http_client: httpx.Client | None = None,
    max_results: int | None = None,
) -> dict[str, Any]:
    """Execute a strictly read-only web search and return `READ`-tagged snippets."""
    cleaned_query = (query or "").strip()
    measured_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    if not cleaned_query:
        return {
            "ok": False,
            "query": "",
            "error": "search query must be non-empty",
            "measured_at_utc": measured_at,
            "results": [],
        }

    effective_cfg = cfg if cfg is not None else load_web_search_config(cfg_path)
    if not effective_cfg.enabled:
        return {
            "ok": False,
            "query": cleaned_query,
            "error": "web_search is disabled in config/web_search.json",
            "measured_at_utc": measured_at,
            "results": [],
        }

    limit = max(1, min(effective_cfg.max_results, int(max_results or effective_cfg.max_results)))
    headers = {
        "User-Agent": "ProjectV-Being/1.0 (read-only search)",
        "Accept": "text/html,application/xhtml+xml",
    }

    should_close = http_client is None
    client = (
        http_client
        if http_client is not None
        else httpx.Client(timeout=effective_cfg.timeout_seconds, follow_redirects=True)
    )
    try:
        resp = client.get(
            DDG_HTML_ENDPOINT,
            params={"q": cleaned_query},
            headers=headers,
        )
        if resp.status_code >= 400:
            return {
                "ok": False,
                "query": cleaned_query,
                "provider": effective_cfg.provider,
                "error": f"search provider returned HTTP {resp.status_code}",
                "measured_at_utc": measured_at,
                "results": [],
            }
        raw_results = parse_duckduckgo_html(resp.text, limit=limit)
    except httpx.HTTPError as exc:
        return {
            "ok": False,
            "query": cleaned_query,
            "provider": effective_cfg.provider,
            "error": f"web search request failed: {exc}",
            "measured_at_utc": measured_at,
            "results": [],
        }
    finally:
        if should_close:
            client.close()

    tagged = [
        {
            "title": item["title"],
            "url": item["url"],
            "snippet": item["snippet"],
            "evidence": "READ",
        }
        for item in raw_results
    ]
    return {
        "ok": True,
        "query": cleaned_query,
        "provider": effective_cfg.provider,
        "evidence": "READ",
        "measured_at_utc": measured_at,
        "count": len(tagged),
        "results": tagged,
    }


# ---------------------------------------------------------------------------
# SSRF-safe read-only webpage fetcher (`fetch_webpage`)
# ---------------------------------------------------------------------------


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def validate_public_http_url(url: str, *, resolve_dns: bool = True) -> str:
    """Validate that `url` is a public `http://` or `https://` URL (anti-SSRF)."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("url must be non-empty")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"only http:// and https:// URLs are permitted (got {parsed.scheme!r})")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("url missing hostname")
    if host in ("localhost", "localhost.localdomain") or host.endswith(".local") or host.endswith(".internal"):
        raise PermissionError(f"refusing local/internal hostname: {host!r}")

    # Direct IP literal check
    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_disallowed_ip(ip_literal):
            raise PermissionError(f"refusing private/loopback IP address: {host!r}")
        return cleaned

    if resolve_dns:
        try:
            infos = socket.getaddrinfo(host, parsed.port or (443 if parsed.scheme == "https" else 80))
        except OSError as exc:
            raise ValueError(f"could not resolve host {host!r}: {exc}") from exc
        if not infos:
            raise ValueError(f"host {host!r} resolved to no addresses")
        for info in infos:
            addr = info[4][0]
            try:
                ip_obj = ipaddress.ip_address(addr)
            except ValueError:
                continue
            if _is_disallowed_ip(ip_obj):
                raise PermissionError(
                    f"refusing hostname {host!r} resolving to private/loopback IP {addr!r}"
                )
    return cleaned


class _PageTextExtractor(HTMLParser):
    """Extract clean title and readable plain text from HTML, stripping scripts/styles."""

    _SKIP_TAGS: frozenset[str] = frozenset(
        {"script", "style", "noscript", "svg", "iframe", "template"}
    )
    _BLOCK_TAGS: frozenset[str] = frozenset(
        {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "h5", "h6", "li", "br", "tr"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._in_title = False
        self._title_parts: list[str] = []
        self._text_parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if t == "title":
            self._in_title = True
        elif t in self._BLOCK_TAGS:
            self._text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if t == "title":
            self._in_title = False
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._in_title:
            self._title_parts.append(data)
        else:
            self._text_parts.append(data)

    @property
    def title(self) -> str:
        return " ".join("".join(self._title_parts).split())

    @property
    def text(self) -> str:
        raw = "".join(self._text_parts)
        lines = [" ".join(ln.split()) for ln in raw.splitlines()]
        compact = "\n".join(ln for ln in lines if ln)
        return compact


def extract_readable_text(raw_body: str, *, content_type: str = "text/html") -> tuple[str, str]:
    ctype = (content_type or "").lower()
    if "html" in ctype or "<html" in (raw_body or "").lower()[:500]:
        parser = _PageTextExtractor()
        parser.feed(raw_body or "")
        parser.close()
        return parser.title, parser.text
    return "", (raw_body or "").strip()


def fetch_webpage(
    url: str,
    *,
    cfg: WebSearchConfig | None = None,
    cfg_path: str | Path | None = None,
    http_client: httpx.Client | None = None,
    max_chars: int | None = None,
) -> dict[str, Any]:
    """Read-only SSRF-protected fetch of a single public webpage (`READ` provenance)."""
    measured_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    effective_cfg = cfg if cfg is not None else load_web_search_config(cfg_path)
    if not effective_cfg.enabled or not effective_cfg.fetch_enabled:
        return {
            "ok": False,
            "url": (url or "").strip(),
            "error": "fetch_webpage is disabled in config/web_search.json",
            "measured_at_utc": measured_at,
        }

    # Skip live DNS lookup only when an explicit mock http_client is injected in tests.
    try:
        clean_url = validate_public_http_url(url, resolve_dns=(http_client is None))
    except (ValueError, PermissionError) as exc:
        return {
            "ok": False,
            "url": (url or "").strip(),
            "error": str(exc),
            "measured_at_utc": measured_at,
        }

    char_cap = max(500, min(effective_cfg.max_fetch_chars, int(max_chars or effective_cfg.max_fetch_chars)))
    headers = {
        "User-Agent": "ProjectV-Being/1.0 (read-only reader)",
        "Accept": "text/html,text/plain,application/json;q=0.8",
    }

    should_close = http_client is None
    client = (
        http_client
        if http_client is not None
        else httpx.Client(timeout=effective_cfg.timeout_seconds, follow_redirects=True)
    )
    try:
        resp = client.get(clean_url, headers=headers)
        final_url = str(resp.url)
        # Re-validate final URL after redirects against SSRF!
        validate_public_http_url(final_url, resolve_dns=(http_client is None))
        if resp.status_code >= 400:
            return {
                "ok": False,
                "url": clean_url,
                "final_url": final_url,
                "error": f"page returned HTTP {resp.status_code}",
                "measured_at_utc": measured_at,
            }
        ctype = str(resp.headers.get("content-type") or "")
        if ctype and not any(
            ok_type in ctype.lower()
            for ok_type in ("text/", "application/json", "application/xhtml", "application/xml")
        ):
            return {
                "ok": False,
                "url": clean_url,
                "final_url": final_url,
                "error": f"unsupported non-text content-type: {ctype}",
                "measured_at_utc": measured_at,
            }
        raw_bytes = resp.content[:_MAX_FETCH_BYTES]
        raw_text = raw_bytes.decode(resp.encoding or "utf-8", errors="replace")
    except (httpx.HTTPError, ValueError, PermissionError) as exc:
        return {
            "ok": False,
            "url": clean_url,
            "error": f"webpage fetch failed: {exc}",
            "measured_at_utc": measured_at,
        }
    finally:
        if should_close:
            client.close()

    title, text = extract_readable_text(raw_text, content_type=ctype)
    truncated = len(text) > char_cap
    excerpt = text[:char_cap].rstrip() + ("\n...[truncated]" if truncated else "")
    return {
        "ok": True,
        "url": clean_url,
        "final_url": final_url,
        "title": title,
        "content": excerpt,
        "truncated": truncated,
        "evidence": "READ",
        "measured_at_utc": measured_at,
    }


WEB_SEARCH_TOOL_SCHEMA: dict[str, Any] = {
    "name": "web_search",
    "description": (
        "Read-only web search tool for looking up current facts, documentation, "
        "or topics beyond your stored knowledge. Returns titles, URLs, and snippets "
        "tagged with READ provenance. Pair with `fetch_webpage` if you need to read "
        "inside a specific result page. Never sends external messages."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Concise search query.",
            },
            "max_results": {
                "type": "integer",
                "description": "Maximum results to return (default 5).",
            },
        },
        "required": ["query"],
    },
}


FETCH_WEBPAGE_TOOL_SCHEMA: dict[str, Any] = {
    "name": "fetch_webpage",
    "description": (
        "Read-only tool to open and read the plain-text contents of a public http/https "
        "URL (for example, a result URL returned by `web_search`). Blocks localhost and "
        "private/internal network addresses, caps page length, and tags output as READ."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "Public http:// or https:// URL to read.",
            },
            "max_chars": {
                "type": "integer",
                "description": "Optional character cap for extracted text (default 6000).",
            },
        },
        "required": ["url"],
    },
}


def make_web_search_tool_handler(
    *,
    cfg: WebSearchConfig | None = None,
    cfg_path: str | Path | None = None,
    http_client: httpx.Client | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    effective_cfg = cfg if cfg is not None else load_web_search_config(cfg_path)
    calls_used = {"count": 0}

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        if calls_used["count"] >= effective_cfg.max_calls_per_turn:
            return {
                "ok": False,
                "error": (
                    f"per-turn web_search limit ({effective_cfg.max_calls_per_turn}) reached; "
                    "answer from what you already retrieved or say what you could not verify"
                ),
                "results": [],
            }
        calls_used["count"] += 1
        raw_max = args.get("max_results")
        parsed_max: int | None = None
        if raw_max is not None:
            try:
                parsed_max = int(raw_max)
            except (TypeError, ValueError):
                parsed_max = None
        return run_web_search(
            str(args.get("query", "")),
            cfg=effective_cfg,
            http_client=http_client,
            max_results=parsed_max,
        )

    return _handler


def make_fetch_webpage_tool_handler(
    *,
    cfg: WebSearchConfig | None = None,
    cfg_path: str | Path | None = None,
    http_client: httpx.Client | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    effective_cfg = cfg if cfg is not None else load_web_search_config(cfg_path)
    calls_used = {"count": 0}

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        if calls_used["count"] >= effective_cfg.max_fetch_calls_per_turn:
            return {
                "ok": False,
                "error": (
                    f"per-turn fetch_webpage limit ({effective_cfg.max_fetch_calls_per_turn}) reached; "
                    "work from what you already read"
                ),
            }
        calls_used["count"] += 1
        raw_chars = args.get("max_chars")
        parsed_chars: int | None = None
        if raw_chars is not None:
            try:
                parsed_chars = int(raw_chars)
            except (TypeError, ValueError):
                parsed_chars = None
        return fetch_webpage(
            str(args.get("url", "")),
            cfg=effective_cfg,
            http_client=http_client,
            max_chars=parsed_chars,
        )

    return _handler
