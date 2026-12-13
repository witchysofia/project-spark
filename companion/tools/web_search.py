"""Read-only web search (`web_search`) & webpage reader (`fetch_webpage`).

Strictly read-only information lookup configured via `config/web_search.json`—
completely separate from fail-closed outbound messaging (`config/outbound.json`).
- `web_search`: Pluggable search (`duckduckgo_html`, `searxng`, `brave`) returning
  `READ`-tagged titles, URLs, and A0-5a-fenced snippets.
- `fetch_webpage`: SSRF-protected read-only page fetch that blocks localhost,
  loopback, private, link-local, and non-HTTP(S) URLs, strips scripts/styles,
  supports text/JSON/HTML/XHTML and RSS/Atom XML feeds, and returns size-capped
  text tagged with `READ` provenance.
"""

from __future__ import annotations

import datetime as dt
import html
import ipaddress
import json
import os
import re
import socket
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urljoin, urlparse

import httpcore
import httpx
from httpcore._backends.sync import SyncBackend, SyncStream
from httpcore._exceptions import ConnectError, ConnectTimeout, ExceptionMapping, map_exceptions

from companion.config import get_config_dir
from companion.guards.chip_policy import ConfigError
from companion.security.untrusted import (
    SanitizeReport,
    SecurityConfig,
    UrlProvenanceAllowlist,
    escape_untrusted_tags,
    fence_external_data,
    load_security_config,
    sanitize_untrusted_text,
)

SUPPORTED_SEARCH_PROVIDERS: frozenset[str] = frozenset(
    {"duckduckgo_html", "searxng", "brave"}
)
DDG_HTML_ENDPOINT = "https://html.duckduckgo.com/html/"
DEFAULT_BRAVE_SEARCH_ENDPOINT = "https://api.search.brave.com/res/v1/web/search"
DEFAULT_BRAVE_API_KEY_ENV = "BRAVE_SEARCH_API_KEY"
_MAX_FETCH_BYTES = 1_500_000
_ARXIV_ABS_PATH_RE = re.compile(r"^/abs/([A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?)/?$")


def _extract_arxiv_abs_id(url: str) -> str | None:
    try:
        parsed = urlparse((url or "").strip())
    except Exception:
        return None
    host = (parsed.hostname or "").lower()
    if host not in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}:
        return None
    m = _ARXIV_ABS_PATH_RE.match(parsed.path or "")
    return m.group(1).strip("/") if m else None
_ENV_VAR_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")
ALLOWED_FETCH_CONTENT_TYPES: tuple[str, ...] = (
    "text/",
    "application/json",
    "application/xhtml",
    "application/xml",
    "application/rss+xml",
    "application/atom+xml",
    "text/xml",
    "text/rss+xml",
)
_XML_FEED_MEDIA_RE = re.compile(r"^(?:application|text)/[a-z0-9.+-]+\+xml$")
_REDIRECT_STATUS_CODES: frozenset[int] = frozenset({301, 302, 303, 307, 308})
_HTML_VOID_TAGS: frozenset[str] = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)
_HIDDEN_STYLE_RE = re.compile(
    r"(?:^|;)\s*(?:"
    r"display\s*:\s*none"
    r"|visibility\s*:\s*hidden"
    r"|opacity\s*:\s*0(?:\.0+)?(?:\s*!important)?"
    r"|font-size\s*:\s*0(?:\.0+)?(?:px|em|rem|pt|%|vh|vw)?(?:\s*!important)?"
    r")\s*(?:;|$)",
    re.IGNORECASE,
)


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
    allow_permanent_users: bool = False
    searxng_base_url: str = ""
    brave_api_key_env: str = DEFAULT_BRAVE_API_KEY_ENV
    brave_endpoint: str = DEFAULT_BRAVE_SEARCH_ENDPOINT


def resolve_web_search_config_path(cfg_path: str | Path | None = None) -> Path:
    if cfg_path is not None:
        return Path(cfg_path)
    from companion.config import resolve_config_with_example

    return resolve_config_with_example("web_search.json")


def _validate_searxng_base_url(raw_url: str) -> str:
    """Validate explicit admin-configured `searxng_base_url` (loopback permitted ONLY here)."""
    cleaned = (raw_url or "").strip().rstrip("/")
    if not cleaned:
        raise ConfigError(
            "web_search.json requires non-empty 'searxng_base_url' when provider='searxng'"
        )
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ConfigError(
            f"web_search.json 'searxng_base_url' must use http:// or https:// (got {parsed.scheme!r})"
        )
    if not parsed.hostname:
        raise ConfigError("web_search.json 'searxng_base_url' is missing a hostname")
    if parsed.username or parsed.password:
        raise ConfigError(
            "web_search.json 'searxng_base_url' must not embed credentials in the URL"
        )
    return cleaned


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

    provider = str(raw.get("provider") or "duckduckgo_html").strip().lower()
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

    searxng_base_url = str(raw.get("searxng_base_url") or "").strip().rstrip("/")
    if provider == "searxng" or searxng_base_url:
        searxng_base_url = _validate_searxng_base_url(searxng_base_url)

    brave_api_key_env = str(
        raw.get("brave_api_key_env") or DEFAULT_BRAVE_API_KEY_ENV
    ).strip()
    if brave_api_key_env and not _ENV_VAR_NAME_RE.fullmatch(brave_api_key_env):
        raise ConfigError(
            "web_search.json 'brave_api_key_env' must be an environment variable name "
            "(e.g. 'BRAVE_SEARCH_API_KEY'), never a raw API key"
        )

    brave_endpoint = str(
        raw.get("brave_endpoint") or DEFAULT_BRAVE_SEARCH_ENDPOINT
    ).strip()
    parsed_brave = urlparse(brave_endpoint)
    if parsed_brave.scheme not in ("http", "https") or not parsed_brave.hostname:
        raise ConfigError("web_search.json 'brave_endpoint' must be a valid http(s) URL")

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
        allow_permanent_users=bool(raw.get("allow_permanent_users", False)),
        searxng_base_url=searxng_base_url,
        brave_api_key_env=brave_api_key_env or DEFAULT_BRAVE_API_KEY_ENV,
        brave_endpoint=brave_endpoint,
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


def _is_http_url(url: str) -> bool:
    parsed = urlparse((url or "").strip())
    return parsed.scheme in ("http", "https") and bool(parsed.hostname)


def _search_duckduckgo_html(
    client: httpx.Client,
    query: str,
    *,
    limit: int,
) -> tuple[list[dict[str, Any]], str]:
    headers = {
        "User-Agent": "Companion-Being/1.0 (read-only search)",
        "Accept": "text/html,application/xhtml+xml",
    }
    resp = client.get(DDG_HTML_ENDPOINT, params={"q": query}, headers=headers)
    if resp.status_code >= 400:
        return [], f"search provider returned HTTP {resp.status_code}"
    return parse_duckduckgo_html(resp.text, limit=limit), ""


def _search_searxng(
    client: httpx.Client,
    query: str,
    *,
    base_url: str,
    limit: int,
) -> tuple[list[dict[str, Any]], str]:
    """Query an admin-configured SearXNG JSON instance (loopback allowed ONLY for configured base_url)."""
    validated_base = _validate_searxng_base_url(base_url)
    endpoint = f"{validated_base}/search"
    headers = {
        "User-Agent": "Companion-Being/1.0 (read-only search)",
        "Accept": "application/json",
    }
    resp = client.get(
        endpoint,
        params={"q": query, "format": "json"},
        headers=headers,
    )
    if resp.status_code >= 400:
        return [], f"searxng search provider returned HTTP {resp.status_code}"
    try:
        payload = resp.json()
    except ValueError as exc:
        return [], f"searxng returned invalid JSON: {exc}"
    if not isinstance(payload, dict):
        return [], "searxng response must be a JSON object"
    raw_items = payload.get("results")
    if not isinstance(raw_items, list):
        return [], ""

    out: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        title = " ".join(str(item.get("title") or "").split())
        snippet = " ".join(str(item.get("content") or item.get("snippet") or "").split())
        if not title or not _is_http_url(url):
            continue
        row: dict[str, Any] = {
            "title": title[:300],
            "url": url,
            "snippet": snippet[:1200],
        }
        pub_date = str(item.get("publishedDate") or "").strip()
        if pub_date:
            row["page_age"] = pub_date[:64]
        out.append(row)
        if len(out) >= limit:
            break
    return out, ""


def _search_brave(
    client: httpx.Client,
    query: str,
    *,
    endpoint: str,
    api_key_env: str,
    limit: int,
) -> tuple[list[dict[str, Any]], str]:
    """Query Brave Web Search API using `X-Subscription-Token` from environment."""
    api_key = os.environ.get(api_key_env, "").strip()
    if not api_key:
        return (
            [],
            f"brave search API key missing in environment variable {api_key_env!r}",
        )
    headers = {
        "User-Agent": "Companion-Being/1.0 (read-only search)",
        "Accept": "application/json",
        "X-Subscription-Token": api_key,
    }
    try:
        resp = client.get(
            endpoint,
            params={"q": query, "count": limit, "extra_snippets": "true"},
            headers=headers,
        )
    except httpx.HTTPError as exc:
        safe_err = str(exc).replace(api_key, "[REDACTED]")
        return [], f"brave search request failed: {safe_err}"

    if resp.status_code >= 400:
        return [], f"brave search provider returned HTTP {resp.status_code}"
    try:
        payload = resp.json()
    except ValueError as exc:
        return [], f"brave returned invalid JSON: {exc}"
    if not isinstance(payload, dict):
        return [], "brave response must be a JSON object"
    web_obj = payload.get("web")
    raw_items = web_obj.get("results") if isinstance(web_obj, dict) else []
    if not isinstance(raw_items, list):
        return [], ""

    out: list[dict[str, Any]] = []
    for item in raw_items:
        if not isinstance(item, dict):
            continue
        url = str(item.get("url") or "").strip()
        title = " ".join(str(item.get("title") or "").split())
        snippet = " ".join(str(item.get("description") or "").split())
        if not title or not _is_http_url(url):
            continue
        row: dict[str, Any] = {
            "title": title[:300],
            "url": url,
            "snippet": snippet[:1200],
        }
        raw_extra = item.get("extra_snippets")
        if isinstance(raw_extra, list):
            cleaned_extra = [
                " ".join(str(x).split())[:600]
                for x in raw_extra[:3]
                if isinstance(x, str) and x.strip()
            ]
            if cleaned_extra:
                row["extra_snippets"] = cleaned_extra
        page_age = str(item.get("page_age") or item.get("age") or "").strip()
        if page_age:
            row["page_age"] = page_age[:64]
        out.append(row)
        if len(out) >= limit:
            break
    return out, ""


def _fence_search_result_item(
    item: dict[str, Any],
    *,
    anomalous_zero_width_threshold: int,
) -> tuple[dict[str, Any], int, int, str]:
    """Apply `A0-5a` sanitization & canonical `<external_data>` fencing across all providers."""
    url = str(item.get("url") or "").strip()
    title_rep = sanitize_untrusted_text(
        str(item.get("title") or ""),
        anomalous_zero_width_threshold=anomalous_zero_width_threshold,
    )
    snip_rep = sanitize_untrusted_text(
        str(item.get("snippet") or ""),
        anomalous_zero_width_threshold=anomalous_zero_width_threshold,
    )
    uni_stripped = title_rep.invisible_unicode_stripped + snip_rep.invisible_unicode_stripped
    zw_flagged = title_rep.anomalous_zero_width_flagged + snip_rep.anomalous_zero_width_flagged

    safe_title = escape_untrusted_tags(title_rep.text)
    safe_snippet = escape_untrusted_tags(snip_rep.text)
    fenced_snippet = fence_external_data(
        snip_rep.text,
        source="web_search",
        url=url,
        provenance="READ",
        report=snip_rep,
    )
    out: dict[str, Any] = {
        "title": safe_title,
        "url": url,
        "snippet": safe_snippet,
        "fenced_snippet": fenced_snippet,
        "evidence": "READ",
    }
    raw_extra = item.get("extra_snippets")
    if isinstance(raw_extra, list) and raw_extra:
        fenced_extras: list[str] = []
        for extra in raw_extra:
            extra_rep = sanitize_untrusted_text(
                str(extra),
                anomalous_zero_width_threshold=anomalous_zero_width_threshold,
            )
            uni_stripped += extra_rep.invisible_unicode_stripped
            zw_flagged += extra_rep.anomalous_zero_width_flagged
            fenced_extras.append(
                fence_external_data(
                    extra_rep.text,
                    source="web_search",
                    url=url,
                    provenance="READ",
                    report=extra_rep,
                )
            )
        out["extra_snippets"] = fenced_extras
    if item.get("page_age"):
        age_rep = sanitize_untrusted_text(
            str(item["page_age"]),
            anomalous_zero_width_threshold=anomalous_zero_width_threshold,
        )
        uni_stripped += age_rep.invisible_unicode_stripped
        zw_flagged += age_rep.anomalous_zero_width_flagged
        out["page_age"] = escape_untrusted_tags(age_rep.text)

    summary_line = f"- {safe_title} ({url}): {safe_snippet}"
    return out, uni_stripped, zw_flagged, summary_line


def run_web_search(
    query: str,
    *,
    cfg: WebSearchConfig | None = None,
    cfg_path: str | Path | None = None,
    http_client: httpx.Client | None = None,
    max_results: int | None = None,
) -> dict[str, Any]:
    """Execute a strictly read-only web search and return `A0-5a`-fenced `READ` snippets."""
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
    should_close = http_client is None
    client = (
        http_client
        if http_client is not None
        else httpx.Client(timeout=effective_cfg.timeout_seconds, follow_redirects=True)
    )
    try:
        if effective_cfg.provider == "duckduckgo_html":
            raw_results, err = _search_duckduckgo_html(client, cleaned_query, limit=limit)
        elif effective_cfg.provider == "searxng":
            raw_results, err = _search_searxng(
                client,
                cleaned_query,
                base_url=effective_cfg.searxng_base_url,
                limit=limit,
            )
        elif effective_cfg.provider == "brave":
            raw_results, err = _search_brave(
                client,
                cleaned_query,
                endpoint=effective_cfg.brave_endpoint,
                api_key_env=effective_cfg.brave_api_key_env,
                limit=limit,
            )
        else:
            raw_results, err = [], f"unsupported search provider {effective_cfg.provider!r}"

        if err:
            return {
                "ok": False,
                "query": cleaned_query,
                "provider": effective_cfg.provider,
                "error": err,
                "measured_at_utc": measured_at,
                "results": [],
            }
    except (httpx.HTTPError, ConfigError) as exc:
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

    sec_cfg = load_security_config()
    total_uni_stripped = 0
    total_zw_flagged = 0
    tagged: list[dict[str, Any]] = []
    fenced_lines: list[str] = []

    for item in raw_results:
        fenced_item, uni_s, zw_f, summary_line = _fence_search_result_item(
            item,
            anomalous_zero_width_threshold=sec_cfg.anomalous_zero_width_threshold,
        )
        total_uni_stripped += uni_s
        total_zw_flagged += zw_f
        tagged.append(fenced_item)
        fenced_lines.append(summary_line)

    combined_report = SanitizeReport(
        text="\n".join(fenced_lines),
        invisible_unicode_stripped=total_uni_stripped,
        anomalous_zero_width_flagged=total_zw_flagged,
    )
    return {
        "ok": True,
        "query": cleaned_query,
        "provider": effective_cfg.provider,
        "evidence": "READ",
        "measured_at_utc": measured_at,
        "count": len(tagged),
        "results": tagged,
        "fenced_results": fence_external_data(
            combined_report.text,
            source="web_search",
            provenance="READ",
            report=combined_report,
        ),
        "sanitize_report": combined_report.to_dict(),
    }


# ---------------------------------------------------------------------------
# SSRF-safe read-only webpage fetcher (`fetch_webpage`)
# ---------------------------------------------------------------------------


def _is_disallowed_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        return _is_disallowed_ip(ip_obj.ipv4_mapped)
    return (
        ip_obj.is_private
        or ip_obj.is_loopback
        or ip_obj.is_link_local
        or ip_obj.is_multicast
        or ip_obj.is_reserved
        or ip_obj.is_unspecified
    )


def resolve_and_validate_public_ips(
    host: str,
    port: int,
    *,
    dns_resolver: Callable[[str, int], list[Any]] | None = None,
) -> list[str]:
    """Resolve `host` and verify EVERY returned address is a public routable IP."""
    clean_host = (host or "").strip().lower()
    if not clean_host:
        raise ValueError("url missing hostname")
    if (
        clean_host in ("localhost", "localhost.localdomain")
        or clean_host.endswith(".local")
        or clean_host.endswith(".internal")
    ):
        raise PermissionError(f"refusing local/internal hostname: {clean_host!r}")

    try:
        ip_literal = ipaddress.ip_address(clean_host)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_disallowed_ip(ip_literal):
            raise PermissionError(f"refusing private/loopback IP address: {clean_host!r}")
        return [str(ip_literal)]

    resolver = dns_resolver if dns_resolver is not None else socket.getaddrinfo
    try:
        infos = resolver(clean_host, port)
    except OSError as exc:
        raise ValueError(f"could not resolve host {clean_host!r}: {exc}") from exc
    if not infos:
        raise ValueError(f"host {clean_host!r} resolved to no addresses")

    validated_ips: list[str] = []
    for info in infos:
        addr = info[4][0] if isinstance(info, (tuple, list)) and len(info) >= 5 else str(info)
        try:
            ip_obj = ipaddress.ip_address(addr)
        except ValueError:
            continue
        if _is_disallowed_ip(ip_obj):
            raise PermissionError(
                f"refusing hostname {clean_host!r} resolving to private/loopback IP {addr!r}"
            )
        ip_str = str(ip_obj)
        if ip_str not in validated_ips:
            validated_ips.append(ip_str)

    if not validated_ips:
        raise ValueError(f"host {clean_host!r} resolved to no usable IP addresses")
    return validated_ips


def validate_public_http_url(
    url: str,
    *,
    resolve_dns: bool = True,
    dns_resolver: Callable[[str, int], list[Any]] | None = None,
) -> str:
    """Validate that `url` is a public `http://` or `https://` URL (anti-SSRF)."""
    cleaned = (url or "").strip()
    if not cleaned:
        raise ValueError("url must be non-empty")
    parsed = urlparse(cleaned)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(
            f"only http:// and https:// URLs are permitted (got {parsed.scheme!r})"
        )
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("url missing hostname")
    if (
        host in ("localhost", "localhost.localdomain")
        or host.endswith(".local")
        or host.endswith(".internal")
    ):
        raise PermissionError(f"refusing local/internal hostname: {host!r}")

    try:
        ip_literal = ipaddress.ip_address(host)
    except ValueError:
        ip_literal = None

    if ip_literal is not None:
        if _is_disallowed_ip(ip_literal):
            raise PermissionError(f"refusing private/loopback IP address: {host!r}")
        return cleaned

    if resolve_dns:
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        resolve_and_validate_public_ips(host, port, dns_resolver=dns_resolver)
    return cleaned


class _PinnedSSRFBackend(SyncBackend):
    """Custom `httpcore` network backend pinning and re-validating peer IP at connect time.

    Closes DNS-rebinding TOCTOU between URL pre-validation and socket connect while
    preserving `httpcore`'s original `server_hostname` for TLS SNI and certificate
    hostname verification.
    """

    def __init__(
        self,
        *,
        dns_resolver: Callable[[str, int], list[Any]] | None = None,
        connect_fn: Callable[..., socket.socket] | None = None,
    ) -> None:
        self._dns_resolver = dns_resolver
        self._connect_fn = connect_fn if connect_fn is not None else socket.create_connection

    def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.NetworkStream:
        # Resolve and validate public IP(s) RIGHT at TCP connect time — never trusting
        # a stale pre-check DNS answer and blocking any rebind to private/loopback space.
        validated_ips = resolve_and_validate_public_ips(
            host,
            port,
            dns_resolver=self._dns_resolver,
        )
        source_address = None if local_address is None else (local_address, 0)
        exc_map: ExceptionMapping = {
            socket.timeout: ConnectTimeout,
            OSError: ConnectError,
        }
        last_exc: Exception | None = None
        for pinned_ip in validated_ips:
            try:
                with map_exceptions(exc_map):
                    sock = self._connect_fn(
                        (pinned_ip, port),
                        timeout,
                        source_address=source_address,
                    )
                # Post-connect peer IP verification (defense-in-depth).
                try:
                    peer_ip_raw = sock.getpeername()[0]
                    peer_ip = ipaddress.ip_address(peer_ip_raw)
                    if _is_disallowed_ip(peer_ip):
                        sock.close()
                        raise PermissionError(
                            f"refusing connected peer IP {peer_ip_raw!r} for host {host!r}"
                        )
                    with map_exceptions(exc_map):
                        for option in socket_options or ():
                            sock.setsockopt(*option)
                        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                except PermissionError:
                    raise
                except OSError as exc:
                    sock.close()
                    last_exc = ConnectError(str(exc))
                    continue
                return SyncStream(sock)
            except PermissionError:
                raise
            except (ConnectError, ConnectTimeout) as exc:
                last_exc = exc
                continue
        if last_exc is not None:
            raise last_exc
        raise ConnectError(f"failed to connect to any validated public IP for {host!r}")


class _SSRFSafeTransport(httpx.HTTPTransport):
    """`httpx.HTTPTransport` backed by `_PinnedSSRFBackend` with TLS verification intact."""

    def __init__(
        self,
        *,
        dns_resolver: Callable[[str, int], list[Any]] | None = None,
        connect_fn: Callable[..., socket.socket] | None = None,
        verify: bool = True,
    ) -> None:
        super().__init__(verify=verify, retries=0)
        ssl_ctx = httpx.create_ssl_context(verify=verify)
        self._pool = httpcore.ConnectionPool(
            ssl_context=ssl_ctx,
            max_connections=10,
            max_keepalive_connections=0,
            http1=True,
            http2=False,
            retries=0,
            network_backend=_PinnedSSRFBackend(
                dns_resolver=dns_resolver,
                connect_fn=connect_fn,
            ),
        )


def _is_hidden_html_attrs(attrs: list[tuple[str, str | None]]) -> bool:
    for raw_k, raw_v in attrs:
        k = (raw_k or "").strip().lower()
        v = (raw_v or "").strip()
        if k == "hidden":
            return True
        if k == "aria-hidden" and v.lower() == "true":
            return True
        if k == "style" and v and _HIDDEN_STYLE_RE.search(v):
            return True
    return False


class _PageTextExtractor(HTMLParser):
    """Extract clean title and readable plain text from HTML.

    Strips scripts/styles AND best-effort inline hidden elements (`hidden`,
    `aria-hidden="true"`, `display:none`, `visibility:hidden`, `opacity:0`,
    `font-size:0`), recording exact `(hidden_stripped_nodes, hidden_stripped_chars)`.
    """

    _SKIP_TAGS: frozenset[str] = frozenset(
        {"script", "style", "noscript", "svg", "iframe", "template"}
    )
    _BLOCK_TAGS: frozenset[str] = frozenset(
        {"p", "div", "section", "article", "h1", "h2", "h3", "h4", "h5", "h6", "li", "br", "tr"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._hidden_tag_stack: list[str] = []
        self._in_title = False
        self._title_parts: list[str] = []
        self._text_parts: list[str] = []
        self.hidden_stripped_nodes: int = 0
        self.hidden_stripped_chars: int = 0

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
            return
        if self._skip_depth > 0:
            return
        if self._hidden_tag_stack:
            if t not in _HTML_VOID_TAGS:
                self._hidden_tag_stack.append(t)
            return
        if _is_hidden_html_attrs(attrs):
            self.hidden_stripped_nodes += 1
            if t not in _HTML_VOID_TAGS:
                self._hidden_tag_stack.append(t)
            return
        if t == "title":
            self._in_title = True
        elif t in self._BLOCK_TAGS:
            self._text_parts.append("\n")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if self._skip_depth > 0 or self._hidden_tag_stack:
            return
        if _is_hidden_html_attrs(attrs):
            self.hidden_stripped_nodes += 1
            return
        if t in self._BLOCK_TAGS:
            self._text_parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
            return
        if self._hidden_tag_stack:
            # Pop matching tag (or unwind cleanly on malformed nesting).
            if t in self._hidden_tag_stack:
                while self._hidden_tag_stack:
                    popped = self._hidden_tag_stack.pop()
                    if popped == t:
                        break
            return
        if t == "title":
            self._in_title = False
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._text_parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth > 0:
            return
        if self._hidden_tag_stack:
            stripped_len = len(data.strip())
            if stripped_len > 0:
                self.hidden_stripped_chars += stripped_len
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


def _is_allowed_fetch_content_type(content_type: str) -> bool:
    """Allow text, JSON, HTML/XHTML, and RSS/Atom/XML feed MIME types; block binary payloads."""
    raw = (content_type or "").strip().lower()
    if not raw:
        return True
    media_type = raw.split(";", 1)[0].strip()
    if any(ok_type in media_type for ok_type in ALLOWED_FETCH_CONTENT_TYPES):
        return True
    return bool(_XML_FEED_MEDIA_RE.fullmatch(media_type))


def _is_xml_feed_content_type(content_type: str) -> bool:
    media_type = (content_type or "").split(";", 1)[0].strip().lower()
    if not media_type or "xhtml" in media_type or "html" in media_type:
        return False
    return media_type in (
        "application/rss+xml",
        "application/atom+xml",
        "application/xml",
        "text/xml",
        "text/rss+xml",
    ) or bool(_XML_FEED_MEDIA_RE.fullmatch(media_type))


def extract_readable_text_with_stats(
    raw_body: str,
    *,
    content_type: str = "text/html",
) -> tuple[str, str, int, int]:
    """Return `(title, readable_text, hidden_stripped_nodes, hidden_stripped_chars)`."""
    ctype = (content_type or "").lower()
    if _is_xml_feed_content_type(ctype):
        # Preserve RSS/Atom XML structure intact for feed inspection (still A0-5a fenced).
        return "", (raw_body or "").strip(), 0, 0
    if "html" in ctype or "<html" in (raw_body or "").lower()[:500]:
        parser = _PageTextExtractor()
        parser.feed(raw_body or "")
        parser.close()
        return (
            parser.title,
            parser.text,
            parser.hidden_stripped_nodes,
            parser.hidden_stripped_chars,
        )
    return "", (raw_body or "").strip(), 0, 0


def extract_readable_text(raw_body: str, *, content_type: str = "text/html") -> tuple[str, str]:
    title, text, _, _ = extract_readable_text_with_stats(raw_body, content_type=content_type)
    return title, text


def fetch_webpage(
    url: str,
    *,
    cfg: WebSearchConfig | None = None,
    cfg_path: str | Path | None = None,
    http_client: httpx.Client | None = None,
    max_chars: int | None = None,
    offset: int = 0,
    prefer_full_text: bool = True,
    allowlist: UrlProvenanceAllowlist | None = None,
    security_cfg: SecurityConfig | None = None,
    dns_resolver: Callable[[str, int], list[Any]] | None = None,
    connect_fn: Callable[..., socket.socket] | None = None,
    cache_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    session_id: str = "",
    turn_id: str = "",
) -> dict[str, Any]:
    """Read-only SSRF-protected fetch of a single public webpage (`READ` provenance).

    Enforces:
    - Optional always-on `UrlProvenanceAllowlist` check before connect.
    - Manual hop-by-hop redirect walking (`follow_redirects=False`, up to `max_redirects=5`),
      calling `validate_public_http_url()` BEFORE every GET so `302 -> http://127.0.0.1`
      never opens a socket.
    - Connect-time IP pinning (`_SSRFSafeTransport` + `_PinnedSSRFBackend`) closing
      DNS-rebinding TOCTOU while keeping TLS SNI & cert verification intact.
    - Inline hidden-HTML + narrowed invisible-Unicode stripping with exact counters inside
      canonical `<external_data ...>` fencing.
    """
    measured_at = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    effective_cfg = cfg if cfg is not None else load_web_search_config(cfg_path)
    sec_cfg = security_cfg if security_cfg is not None else load_security_config()
    if not effective_cfg.enabled or not effective_cfg.fetch_enabled:
        return {
            "ok": False,
            "url": (url or "").strip(),
            "error": "fetch_webpage is disabled in config/web_search.json",
            "measured_at_utc": measured_at,
        }

    # Skip live DNS lookup only when an explicit mock http_client is injected without a custom resolver.
    should_resolve_dns = (http_client is None) or (dns_resolver is not None)
    try:
        clean_url = validate_public_http_url(
            url,
            resolve_dns=should_resolve_dns,
            dns_resolver=dns_resolver,
        )
    except (ValueError, PermissionError) as exc:
        return {
            "ok": False,
            "url": (url or "").strip(),
            "error": str(exc),
            "measured_at_utc": measured_at,
        }

    if allowlist is not None:
        ok_prov, prov_reason = allowlist.check_url(clean_url)
        if not ok_prov:
            return {
                "ok": False,
                "url": clean_url,
                "error": f"url provenance blocked: {prov_reason}",
                "measured_at_utc": measured_at,
            }

    char_cap = max(
        500,
        min(effective_cfg.max_fetch_chars, int(max_chars or effective_cfg.max_fetch_chars)),
    )
    headers = {
        "User-Agent": "Companion-Being/1.0 (read-only reader)",
        "Accept": (
            "text/html,text/plain,application/json;q=0.9,"
            "application/rss+xml;q=0.8,application/atom+xml;q=0.8,"
            "application/xml;q=0.7,text/xml;q=0.7"
        ),
    }

    max_redirects = max(0, int(sec_cfg.max_fetch_redirects))
    should_close = http_client is None
    if http_client is not None:
        client = http_client
    else:
        transport = (
            _SSRFSafeTransport(dns_resolver=dns_resolver, connect_fn=connect_fn)
            if sec_cfg.pin_connect_ip
            else httpx.HTTPTransport(retries=0)
        )
        client = httpx.Client(
            timeout=effective_cfg.timeout_seconds,
            follow_redirects=False,
            transport=transport,
        )

    def _fetch_single_url(target_url: str) -> tuple[bool, str, str, str, str]:
        """Fetch one validated URL with hop-by-hop SSRF validation.
        Returns `(ok, final_url, content_type, raw_text, error_msg)`.
        """
        cur = target_url
        fin = target_url
        r: httpx.Response | None = None
        for hop in range(max_redirects + 1):
            r = client.get(cur, headers=headers, follow_redirects=False)
            fin = str(r.url)
            if r.status_code in _REDIRECT_STATUS_CODES:
                loc = str(r.headers.get("location") or "").strip()
                if not loc:
                    return False, fin, "", "", f"redirect HTTP {r.status_code} missing Location header"
                if hop >= max_redirects:
                    return False, fin, "", "", f"too many redirects (exceeded max {max_redirects})"
                next_u = urljoin(cur, loc)
                cur = validate_public_http_url(
                    next_u,
                    resolve_dns=should_resolve_dns,
                    dns_resolver=dns_resolver,
                )
                continue
            break
        assert r is not None
        validate_public_http_url(
            fin,
            resolve_dns=should_resolve_dns,
            dns_resolver=dns_resolver,
        )
        if r.status_code >= 400:
            return False, fin, "", "", f"page returned HTTP {r.status_code}"
        ct = str(r.headers.get("content-type") or "")
        if ct and not _is_allowed_fetch_content_type(ct):
            return False, fin, ct, "", f"unsupported non-text content-type: {ct}"
        raw_b = r.content[:_MAX_FETCH_BYTES]
        raw_t = raw_b.decode(r.encoding or "utf-8", errors="replace")
        return True, fin, ct, raw_t, ""

    arxiv_abs_id = _extract_arxiv_abs_id(clean_url) if prefer_full_text else None
    full_text_source: str | None = None
    final_url = clean_url
    ctype = ""
    raw_text = ""
    try:
        if arxiv_abs_id:
            candidates = [
                (f"https://arxiv.org/html/{arxiv_abs_id}", "arxiv_html"),
                (f"https://ar5iv.labs.arxiv.org/html/{arxiv_abs_id}", "ar5iv_html"),
            ]
            upgraded = False
            for cand_url, cand_source in candidates:
                try:
                    valid_cand = validate_public_http_url(
                        cand_url,
                        resolve_dns=should_resolve_dns,
                        dns_resolver=dns_resolver,
                    )
                    ok_c, fin_c, ct_c, raw_c, _err_c = _fetch_single_url(valid_cand)
                except (httpx.HTTPError, ValueError, PermissionError):
                    ok_c = False
                    fin_c, ct_c, raw_c = cand_url, "", ""
                if ok_c and raw_c:
                    _t_probe, _txt_probe, _hn, _hc = extract_readable_text_with_stats(
                        raw_c, content_type=ct_c
                    )
                    if len(_txt_probe.strip()) >= 200:
                        final_url, ctype, raw_text = fin_c, ct_c, raw_c
                        full_text_source = cand_source
                        upgraded = True
                        break
            if not upgraded:
                ok_f, final_url, ctype, raw_text, err_f = _fetch_single_url(clean_url)
                if not ok_f:
                    return {
                        "ok": False,
                        "url": clean_url,
                        "final_url": final_url,
                        "error": err_f,
                        "measured_at_utc": measured_at,
                    }
                full_text_source = "abstract_only"
        else:
            ok_f, final_url, ctype, raw_text, err_f = _fetch_single_url(clean_url)
            if not ok_f:
                return {
                    "ok": False,
                    "url": clean_url,
                    "final_url": final_url,
                    "error": err_f,
                    "measured_at_utc": measured_at,
                }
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

    title, text, hidden_nodes, hidden_chars = extract_readable_text_with_stats(
        raw_text,
        content_type=ctype,
    )
    title_rep = sanitize_untrusted_text(
        title,
        anomalous_zero_width_threshold=sec_cfg.anomalous_zero_width_threshold,
    )
    body_rep = sanitize_untrusted_text(
        text,
        anomalous_zero_width_threshold=sec_cfg.anomalous_zero_width_threshold,
    ).with_hidden_stats(nodes=hidden_nodes, chars=hidden_chars)

    full_san_text = body_rep.text
    total_chars = len(full_san_text)
    clamped_offset = min(max(0, int(offset or 0)), total_chars)
    returned_end = min(total_chars, clamped_offset + char_cap)
    returned_chars = max(0, returned_end - clamped_offset)
    has_more = returned_end < total_chars
    truncated = has_more
    next_offset: int | None = returned_end if has_more else None
    slice_text = full_san_text[clamped_offset:returned_end]
    excerpt = slice_text.rstrip() + (
        f"\n...[truncated; call fetch_webpage with offset={returned_end} to continue]"
        if has_more
        else ""
    )
    final_report = SanitizeReport(
        text=excerpt,
        invisible_unicode_stripped=(
            title_rep.invisible_unicode_stripped + body_rep.invisible_unicode_stripped
        ),
        anomalous_zero_width_flagged=(
            title_rep.anomalous_zero_width_flagged + body_rep.anomalous_zero_width_flagged
        ),
        hidden_stripped_nodes=body_rep.hidden_stripped_nodes,
        hidden_stripped_chars=body_rep.hidden_stripped_chars,
    )
    receipt_meta: dict[str, Any] | None = None
    if cache_dir is not None:
        try:
            from companion.memory.reading_log import mark_reading_receipts_evicted
            from companion.memory.source_receipts import STORE_PAGE, capture_receipt

            receipt_meta = capture_receipt(
                store_kind=STORE_PAGE,
                url=final_url,
                full_text=full_san_text,
                title=title_rep.text,
                tool="fetch_webpage",
                read_window=(clamped_offset, returned_end) if returned_chars > 0 else None,
                sanitizer_counts={
                    "hidden_stripped_nodes": final_report.hidden_stripped_nodes,
                    "hidden_stripped_chars": final_report.hidden_stripped_chars,
                    "invisible_unicode_stripped": final_report.invisible_unicode_stripped,
                },
                session_id=session_id,
                turn_id=turn_id,
                cache_dir=cache_dir,
                on_evict=(
                    (lambda evs: mark_reading_receipts_evicted(evs, library_dir=library_dir))
                    if library_dir is not None
                    else None
                ),
            )
        except Exception:
            receipt_meta = None
    fenced_content = fence_external_data(
        excerpt,
        source="fetch_webpage",
        url=final_url,
        provenance="READ",
        report=final_report,
    )
    out_res: dict[str, Any] = {
        "ok": True,
        "url": clean_url,
        "final_url": final_url,
        "title": escape_untrusted_tags(title_rep.text),
        "content": fenced_content,
        "truncated": truncated,
        "offset": clamped_offset,
        "next_offset": next_offset,
        "has_more": has_more,
        "total_chars": total_chars,
        "returned_chars": returned_chars,
        "evidence": "READ",
        "measured_at_utc": measured_at,
        "sanitize_report": final_report.to_dict(),
    }
    if full_text_source is not None:
        out_res["full_text_source"] = full_text_source
    if receipt_meta is not None:
        out_res["receipt_id"] = str(receipt_meta.get("receipt_id") or "")
        out_res["content_sha256"] = str(receipt_meta.get("sha256") or "")
        out_res["stored_chars"] = int(receipt_meta.get("stored_chars") or 0)
        out_res["read_ranges"] = list(receipt_meta.get("read_ranges") or [])
    return out_res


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
        "URL (for example, a result URL returned by `web_search` or `outward_tech_study`). "
        "Supports `offset` pagination for long articles/papers and automatically upgrades "
        "`arxiv.org/abs/<id>` URLs to full HTML (`/html/<id>` or ar5iv) when available. "
        "Blocks localhost and private/internal network addresses and tags output as READ."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "url": {
                "type": "string",
                "description": "Public http:// or https:// URL to read.",
            },
            "offset": {
                "type": "integer",
                "description": "Optional character offset into the extracted text for continuing long reads (default 0).",
            },
            "max_chars": {
                "type": "integer",
                "description": "Optional character cap for extracted text slice (default 6000).",
            },
        },
        "required": ["url"],
    },
}


BYPASS_MAX_FETCH_CHARS: int = 24_000


def make_web_search_tool_handler(
    *,
    cfg: WebSearchConfig | None = None,
    cfg_path: str | Path | None = None,
    http_client: httpx.Client | None = None,
    bypass_caps: bool = False,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    effective_cfg = cfg if cfg is not None else load_web_search_config(cfg_path)
    calls_used = {"count": 0}

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        if not bypass_caps and calls_used["count"] >= effective_cfg.max_calls_per_turn:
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
    allowlist: UrlProvenanceAllowlist | None = None,
    security_cfg: SecurityConfig | None = None,
    cache_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    session_id: str = "",
    turn_id: str = "",
    bypass_caps: bool = False,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    base_cfg = cfg if cfg is not None else load_web_search_config(cfg_path)
    effective_cfg = (
        WebSearchConfig(
            enabled=base_cfg.enabled,
            provider=base_cfg.provider,
            max_results=base_cfg.max_results,
            timeout_seconds=base_cfg.timeout_seconds,
            max_calls_per_turn=base_cfg.max_calls_per_turn,
            fetch_enabled=base_cfg.fetch_enabled,
            max_fetch_calls_per_turn=base_cfg.max_fetch_calls_per_turn,
            max_fetch_chars=max(base_cfg.max_fetch_chars, BYPASS_MAX_FETCH_CHARS),
            allow_guests=base_cfg.allow_guests,
            allow_permanent_users=base_cfg.allow_permanent_users,
            searxng_base_url=base_cfg.searxng_base_url,
            brave_api_key_env=base_cfg.brave_api_key_env,
        )
        if bypass_caps
        else base_cfg
    )
    calls_used = {"count": 0}

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        if not bypass_caps and calls_used["count"] >= effective_cfg.max_fetch_calls_per_turn:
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
        raw_offset = args.get("offset")
        parsed_offset = 0
        if raw_offset is not None:
            try:
                parsed_offset = max(0, int(raw_offset))
            except (TypeError, ValueError):
                parsed_offset = 0
        return fetch_webpage(
            str(args.get("url", "")),
            cfg=effective_cfg,
            http_client=http_client,
            max_chars=parsed_chars,
            offset=parsed_offset,
            allowlist=allowlist,
            security_cfg=security_cfg,
            cache_dir=cache_dir,
            library_dir=library_dir,
            session_id=session_id,
            turn_id=turn_id,
        )

    return _handler
