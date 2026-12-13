"""Outward Activity Registry for Permanence Loop (5C-1 & 5C-2).

Strict Security & Charter Invariants:
- **Outward-safe seeds ONLY (`GWT-3`):** Draws curiosity seeds strictly from
  `data/library/interests.json` claims explicitly tagged `outward_safe: true`
  and/or `data/outward_topics.json`. NEVER reads `threads.json`, `human.json`,
  `cosmology.json`, `people/*`, `diary/`, or `turns.sqlite`.
- **Dedicated Feed Parser (NEVER `fetch_webpage`):** `feed_reading` uses SSRF-checked
  hop-by-hop `httpx` (`follow_redirects=False`, max 5 hops) + stdlib
  `xml.etree.ElementTree` RSS 2.0 / Atom 1.0 / RDF parser. `verify_curated_feeds()`
  fails closed on HTTP errors, HTML/bad MIME, XML errors, or `0` parsed items.
- **Friston Yield Backoff & 60-Day Dead-Feed Retirement:** `>= 3` consecutive
  zero-yield/redundant (`cosine >= 0.85`) sittings back off `1d -> 2d -> 4d`
  (capped at `7d`). Feeds with 0 new items for `>= 60` days are flagged `silent_60d`.
- **Peer Mailbox Clause 4 & Zero-Send:** Triage mounts ONLY read-only
  `list_mailbox_summary` (never opens letter bodies to decide what a cycle is for)
  and never exposes send capability.
- **Clause V Honesty:** `music_study` enforces text-only honesty (never claim to
  have heard audio); `visual_archive` gates visual inspection on `supports_vision`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import re
import tempfile
import uuid
import xml.etree.ElementTree as ET
from collections.abc import Callable
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Any
from urllib.parse import urljoin, urlparse
from zoneinfo import ZoneInfo

import httpx

from companion.config import get_config_dir, get_data_dir
from companion.memory.library import resolve_library_dir
from companion.security.untrusted import fence_external_data
from companion.tools.web_search import validate_public_http_url

MAX_SSRF_REDIRECT_HOPS = 5
MAX_FEED_BYTES = 1_500_000
MAX_SERIAL_BOOK_BYTES = 2_500_000
SERIAL_CHUNK_CHARS = 4000
SERENDIPITY_SLOTS = 3
DEFAULT_DEAD_FEED_RETIRE_DAYS = 60
FRISTON_REDUNDANCY_COSINE = 0.85
FRISTON_TRIGGER_STREAK = 3
FRISTON_MAX_BACKOFF_DAYS = 7
MAX_RESIDENT_FEED_SUBSCRIPTIONS = 20

APPROVED_SERIAL_HOSTS: frozenset[str] = frozenset(
    {
        "www.gutenberg.org",
        "gutenberg.org",
        "standardebooks.org",
        "en.wikisource.org",
        "wikisource.org",
    }
)

# Empty by default in project-spark; live instances configure curated feeds in config/curated_feeds.json / config/permanence.json.
DEFAULT_CURATED_FEEDS: tuple[dict[str, Any], ...] = ()

_ALLOWED_FEED_MIME_FRAGMENTS: tuple[str, ...] = (
    "application/rss+xml",
    "application/atom+xml",
    "application/xml",
    "text/xml",
    "application/rdf+xml",
)


@dataclass(frozen=True)
class OutwardActivitySpec:
    activity_id: str
    label: str
    description: str
    requires_browser: bool = False
    requires_vision: bool = False
    allow_in_permanence: bool = True
    handler: Callable[..., dict[str, Any]] | None = None


def _utc_now(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def _format_utc(ts: dt.datetime) -> str:
    return ts.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _utc_iso(now_utc: dt.datetime | None = None) -> str:
    return _format_utc(_utc_now(now_utc))


def _parse_utc(raw: str) -> dt.datetime | None:
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def ssrf_safe_http_get(
    url: str,
    *,
    headers: dict[str, str] | None = None,
    timeout_seconds: float = 12.0,
    max_bytes: int = MAX_FEED_BYTES,
    max_hops: int = MAX_SSRF_REDIRECT_HOPS,
    http_client: httpx.Client | None = None,
) -> tuple[str, int, str, bytes]:
    """Perform SSRF-checked hop-by-hop HTTP GET (`follow_redirects=False`).

    Re-validates every redirect target via `validate_public_http_url` BEFORE
    following it. Returns `(final_url, status_code, content_type, body_bytes)`.
    """
    resolve_dns = http_client is None
    current_url = validate_public_http_url(url, resolve_dns=resolve_dns)
    req_headers = {
        "User-Agent": "Companion-OutwardReader/1.0 (read-only; respectful-bot)",
        **(headers or {}),
    }

    own_client = http_client is None
    client = (
        http_client
        if http_client is not None
        else httpx.Client(timeout=timeout_seconds, follow_redirects=False)
    )
    try:
        for _hop in range(max_hops + 1):
            resp = client.get(current_url, headers=req_headers, follow_redirects=False)
            if resp.status_code in (301, 302, 303, 307, 308):
                loc = (resp.headers.get("location") or "").strip()
                if not loc:
                    raise ValueError(f"redirect HTTP {resp.status_code} missing Location header")
                next_url = urljoin(current_url, loc)
                current_url = validate_public_http_url(next_url, resolve_dns=resolve_dns)
                continue
            raw_bytes = resp.content[: max_bytes + 1]
            if len(raw_bytes) > max_bytes:
                raw_bytes = raw_bytes[:max_bytes]
            ctype = str(resp.headers.get("content-type") or "").strip()
            return current_url, int(resp.status_code), ctype, raw_bytes
        raise ValueError(f"exceeded max redirect hops ({max_hops})")
    finally:
        if own_client:
            client.close()


# ---------------------------------------------------------------------------
# GWT-3 Outward-Safe Seed Collector & Outward Topic Parking (ZERO `threads.json`!)
# ---------------------------------------------------------------------------

MAX_OUTWARD_TOPICS = 30


def _resolve_outward_topics_path(
    outward_topics_path: str | Path | None = None,
    *,
    data_dir: str | Path | None = None,
) -> Path:
    if outward_topics_path is not None:
        return Path(outward_topics_path)
    if data_dir is not None:
        return Path(data_dir) / "outward_topics.json"
    return get_data_dir() / "outward_topics.json"


def _load_outward_topics_store(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"version": 1, "topics": [], "seed_exploration_history": {}}
    try:
        raw_t = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": 1, "topics": [], "seed_exploration_history": {}}
    raw_items = raw_t.get("topics") if isinstance(raw_t, dict) else raw_t
    history = (
        dict(raw_t.get("seed_exploration_history") or {})
        if isinstance(raw_t, dict) and isinstance(raw_t.get("seed_exploration_history"), dict)
        else {}
    )
    normalized: list[dict[str, Any]] = []
    if isinstance(raw_items, list):
        for idx, item in enumerate(raw_items):
            if isinstance(item, str) and item.strip():
                normalized.append(
                    {
                        "id": f"topic_{idx}",
                        "text": item.strip(),
                        "topic": "",
                        "rationale": "",
                        "status": "active",
                        "added_at_utc": "",
                        "last_explored_at_utc": "",
                        "explore_count": 0,
                    }
                )
            elif isinstance(item, dict) and str(item.get("text") or "").strip():
                normalized.append(
                    {
                        "id": str(item.get("id") or f"topic_{idx}"),
                        "text": str(item.get("text") or "").strip(),
                        "topic": str(item.get("topic") or "").strip(),
                        "rationale": str(item.get("rationale") or "").strip(),
                        "status": str(item.get("status") or "active").strip().lower(),
                        "added_at_utc": str(item.get("added_at_utc") or ""),
                        "last_explored_at_utc": str(item.get("last_explored_at_utc") or ""),
                        "explore_count": int(item.get("explore_count") or 0),
                    }
                )
    return {"version": 1, "topics": normalized, "seed_exploration_history": history}


def _save_outward_topics_store(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".outward_topics_", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(payload)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def list_outward_topics(
    *,
    outward_topics_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    include_retired: bool = False,
) -> list[dict[str, Any]]:
    path = _resolve_outward_topics_path(outward_topics_path, data_dir=data_dir)
    topics = _load_outward_topics_store(path)["topics"]
    if include_retired:
        return list(topics)
    return [t for t in topics if str(t.get("status") or "active") != "retired"]


def add_outward_topic(
    *,
    text: str,
    topic: str = "",
    rationale: str = "",
    outward_topics_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    clean_text = (text or "").strip()[:280]
    if not clean_text:
        return {"ok": False, "status": "error", "error": "text must be non-empty"}
    path = _resolve_outward_topics_path(outward_topics_path, data_dir=data_dir)
    store = _load_outward_topics_store(path)
    topics: list[dict[str, Any]] = store["topics"]
    norm = " ".join(clean_text.lower().split())
    for row in topics:
        if str(row.get("status") or "active") != "retired" and " ".join(
            str(row.get("text") or "").lower().split()
        ) == norm:
            return {"ok": True, "status": "already_exists", "item": dict(row)}
    active_count = sum(1 for r in topics if str(r.get("status") or "active") != "retired")
    if active_count >= MAX_OUTWARD_TOPICS:
        return {
            "ok": False,
            "status": "refused",
            "error": (
                f"outward topics cap reached ({active_count}/{MAX_OUTWARD_TOPICS} active topics); "
                "retire an older topic before adding another"
            ),
        }
    now_s = _utc_iso(now_utc)
    entry = {
        "id": f"ot_{uuid.uuid4().hex[:8]}",
        "text": clean_text,
        "topic": (topic or "").strip()[:80],
        "rationale": (rationale or "").strip()[:300],
        "status": "active",
        "added_at_utc": now_s,
        "last_explored_at_utc": "",
        "explore_count": 0,
    }
    topics.append(entry)
    _save_outward_topics_store(path, store)
    return {
        "ok": True,
        "status": "added",
        "item": dict(entry),
        "active_count": active_count + 1,
        "cap": MAX_OUTWARD_TOPICS,
    }


def retire_outward_topic(
    *,
    topic_id: str,
    reason: str = "",
    outward_topics_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    tid = (topic_id or "").strip()
    if not tid:
        return {"ok": False, "status": "error", "error": "topic_id is required"}
    path = _resolve_outward_topics_path(outward_topics_path, data_dir=data_dir)
    store = _load_outward_topics_store(path)
    for row in store["topics"]:
        if str(row.get("id") or "") == tid:
            row["status"] = "retired"
            if reason.strip():
                row["retire_reason"] = reason.strip()[:240]
            row["retired_at_utc"] = _utc_iso(now_utc)
            _save_outward_topics_store(path, store)
            return {"ok": True, "status": "retired", "item": dict(row)}
    return {"ok": False, "status": "not_found", "error": f"outward topic {tid!r} not found"}


def mark_outward_topic_explored(
    *,
    topic_id: str,
    outward_topics_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    tid = (topic_id or "").strip()
    if not tid:
        return {"ok": False, "status": "error", "error": "topic_id is required"}
    path = _resolve_outward_topics_path(outward_topics_path, data_dir=data_dir)
    store = _load_outward_topics_store(path)
    now_s = _utc_iso(now_utc)
    for row in store["topics"]:
        if str(row.get("id") or "") == tid:
            row["last_explored_at_utc"] = now_s
            row["explore_count"] = int(row.get("explore_count") or 0) + 1
            _save_outward_topics_store(path, store)
            return {"ok": True, "status": "marked_explored", "item": dict(row)}
    # Also support recording exploration timestamps for `interests` seed IDs.
    history = store.setdefault("seed_exploration_history", {})
    prev = history.get(tid) if isinstance(history.get(tid), dict) else {}
    rec = {
        "last_explored_at_utc": now_s,
        "explore_count": int(prev.get("explore_count") or 0) + 1,
    }
    history[tid] = rec
    _save_outward_topics_store(path, store)
    return {"ok": True, "status": "marked_explored", "seed_id": tid, **rec}


MANAGE_OUTWARD_TOPICS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "manage_outward_topics",
    "description": (
        "Manage your outward curiosity parking lot (`data/outward_topics.json`, cap 30 active topics). "
        "Park newly sparked non-private topics/questions to explore in future Permanence cycles, "
        "mark a seed explored to rotate freshness, retire finished topics, or list parked topics "
        "(useful in waking turns when considering what merits promotion into `interests.json`)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "add", "retire", "mark_explored"],
                "description": "Operation to perform.",
            },
            "text": {
                "type": "string",
                "description": "Outward-only topic or question to park (for `add`; NEVER private host info).",
            },
            "topic": {
                "type": "string",
                "description": "Optional short category tag (for `add`).",
            },
            "rationale": {
                "type": "string",
                "description": "Optional brief note on what sparked the curiosity (for `add`).",
            },
            "topic_id": {
                "type": "string",
                "description": "Topic/seed ID (`ot_...` or seed id; required for `retire` and `mark_explored`).",
            },
            "reason": {
                "type": "string",
                "description": "Optional reason for retiring a topic (for `retire`).",
            },
            "include_retired": {
                "type": "boolean",
                "description": "If true on `list`, include retired topics too.",
            },
        },
        "required": ["action"],
    },
}


def make_manage_outward_topics_tool_handler(
    *,
    outward_topics_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    clock = now_fn if now_fn is not None else (lambda: dt.datetime.now(dt.timezone.utc))

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "").strip().lower()
        if action == "list":
            items = list_outward_topics(
                outward_topics_path=outward_topics_path,
                data_dir=data_dir,
                include_retired=bool(args.get("include_retired", False)),
            )
            active_count = sum(1 for r in items if str(r.get("status") or "active") != "retired")
            return {
                "ok": True,
                "action": "list",
                "active_count": active_count,
                "cap": MAX_OUTWARD_TOPICS,
                "items": items,
            }
        if action == "add":
            return add_outward_topic(
                text=str(args.get("text") or ""),
                topic=str(args.get("topic") or ""),
                rationale=str(args.get("rationale") or ""),
                outward_topics_path=outward_topics_path,
                data_dir=data_dir,
                now_utc=clock(),
            )
        if action == "retire":
            return retire_outward_topic(
                topic_id=str(args.get("topic_id") or ""),
                reason=str(args.get("reason") or ""),
                outward_topics_path=outward_topics_path,
                data_dir=data_dir,
                now_utc=clock(),
            )
        if action == "mark_explored":
            return mark_outward_topic_explored(
                topic_id=str(args.get("topic_id") or ""),
                outward_topics_path=outward_topics_path,
                data_dir=data_dir,
                now_utc=clock(),
            )
        return {
            "ok": False,
            "status": "error",
            "error": f"unsupported action {action!r}; expected list|add|retire|mark_explored",
        }

    return _handler


def collect_outward_safe_seeds(
    *,
    library_dir: str | Path | None = None,
    outward_topics_path: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """Collect outward-safe curiosity seeds ONLY from `interests.json` (`outward_safe: true`)
    and `data/outward_topics.json`, sorted least-recently-explored first.
    NEVER reads `threads.json` or private blocks."""
    seeds: list[dict[str, Any]] = []
    topics_file = _resolve_outward_topics_path(outward_topics_path, data_dir=data_dir)
    store = _load_outward_topics_store(topics_file)
    history: dict[str, Any] = store.get("seed_exploration_history") or {}

    interests_path = resolve_library_dir(library_dir) / "interests.json"
    if interests_path.is_file():
        try:
            raw = json.loads(interests_path.read_text(encoding="utf-8"))
            claims = raw.get("claims") if isinstance(raw, dict) else []
            if isinstance(claims, list):
                for c in claims:
                    if not isinstance(c, dict):
                        continue
                    if str(c.get("status") or "active").lower() != "active":
                        continue
                    if c.get("outward_safe") is True:
                        text = str(c.get("text") or "").strip()
                        if text:
                            sid = str(c.get("id") or "")
                            hist = history.get(sid) if isinstance(history.get(sid), dict) else {}
                            seeds.append(
                                {
                                    "seed_id": sid,
                                    "source": "interests",
                                    "topic": str(c.get("topic") or "").strip(),
                                    "text": text,
                                    "last_explored_at_utc": str(hist.get("last_explored_at_utc") or ""),
                                    "explore_count": int(hist.get("explore_count") or 0),
                                }
                            )
        except (OSError, ValueError):
            pass

    for item in store["topics"]:
        if str(item.get("status") or "active") == "retired":
            continue
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        seeds.append(
            {
                "seed_id": str(item.get("id") or ""),
                "source": "outward_topics",
                "topic": str(item.get("topic") or "").strip(),
                "text": text,
                "last_explored_at_utc": str(item.get("last_explored_at_utc") or ""),
                "explore_count": int(item.get("explore_count") or 0),
            }
        )

    # Rotate least-recently-explored seeds to the front (never-explored first, stable tie-break).
    indexed = list(enumerate(seeds))
    indexed.sort(
        key=lambda pair: (
            str(pair[1].get("last_explored_at_utc") or ""),
            int(pair[1].get("explore_count") or 0),
            pair[0],
        )
    )
    return [pair[1] for pair in indexed]


# ---------------------------------------------------------------------------
# Activity 2: `feed_reading` — Dedicated XML RSS/Atom Parser, Verify, GWT-3,
# Friston Yield Backoff, & 60-Day Dead-Feed Retirement
# ---------------------------------------------------------------------------


def load_curated_feeds_config(cfg_path: str | Path | None = None) -> dict[str, Any]:
    path = Path(cfg_path) if cfg_path is not None else (get_config_dir() / "curated_feeds.json")
    if not path.is_file():
        return {
            "dead_feed_retire_after_days": DEFAULT_DEAD_FEED_RETIRE_DAYS,
            "serendipity_slots": SERENDIPITY_SLOTS,
            "feeds": [dict(f) for f in DEFAULT_CURATED_FEEDS],
        }
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError(f"curated_feeds.json must be a JSON object: {path}")
    return {
        "dead_feed_retire_after_days": int(
            raw.get("dead_feed_retire_after_days", DEFAULT_DEAD_FEED_RETIRE_DAYS)
        ),
        "serendipity_slots": max(
            SERENDIPITY_SLOTS, int(raw.get("serendipity_slots", SERENDIPITY_SLOTS))
        ),
        "feeds": list(raw.get("feeds") or []),
    }


def _strip_xml_ns(tag: str) -> str:
    if "}" in tag:
        return tag.split("}", 1)[1].lower()
    return tag.lower()


def _clean_html_inline(raw: str) -> str:
    no_tags = re.sub(r"<[^>]+>", " ", raw or "")
    return " ".join(no_tags.split())


def parse_feed_xml(raw_bytes: bytes, *, feed_id: str = "", feed_url: str = "") -> list[dict[str, Any]]:
    """Parse RSS 2.0, Atom 1.0, or RDF XML using stdlib `xml.etree.ElementTree`.

    Raises `ValueError` if XML is malformed or root element is not a recognized feed.
    """
    text = raw_bytes.decode("utf-8", errors="replace").lstrip("\ufeff \t\r\n")
    if not text:
        raise ValueError("empty feed body")
    low_head = text[:200].lower()
    if low_head.startswith("<!doctype html") or low_head.startswith("<html"):
        raise ValueError("received HTML document instead of RSS/Atom XML")

    try:
        root = ET.fromstring(text)
    except ET.ParseError as exc:
        raise ValueError(f"XML parse error: {exc}") from exc

    root_name = _strip_xml_ns(root.tag)
    if root_name not in ("rss", "feed", "rdf"):
        raise ValueError(f"unsupported feed root tag <{root_name}>")

    items: list[dict[str, Any]] = []
    if root_name in ("rss", "rdf"):
        for elem in root.iter():
            if _strip_xml_ns(elem.tag) != "item":
                continue
            title = ""
            link = ""
            summary = ""
            published = ""
            guid = ""
            for child in elem:
                cname = _strip_xml_ns(child.tag)
                ctext = (child.text or "").strip()
                if cname == "title" and not title:
                    title = _clean_html_inline(ctext)
                elif cname == "link" and not link:
                    link = ctext
                elif cname in ("description", "encoded", "summary") and not summary:
                    summary = _clean_html_inline(ctext)[:420]
                elif cname in ("pubdate", "date", "published", "updated") and not published:
                    published = ctext
                elif cname == "guid" and not guid:
                    guid = ctext
            if title and link:
                items.append(
                    {
                        "item_id": guid or hashlib.sha256(link.encode("utf-8")).hexdigest()[:16],
                        "feed_id": feed_id,
                        "feed_url": feed_url,
                        "title": title,
                        "url": link,
                        "summary": summary,
                        "published": published,
                    }
                )
    else:
        # Atom 1.0 `<feed>` -> `<entry>`
        for elem in root:
            if _strip_xml_ns(elem.tag) != "entry":
                continue
            title = ""
            link = ""
            summary = ""
            published = ""
            eid = ""
            for child in elem:
                cname = _strip_xml_ns(child.tag)
                ctext = (child.text or "").strip()
                if cname == "title" and not title:
                    title = _clean_html_inline(ctext)
                elif cname == "link":
                    rel = str(child.attrib.get("rel") or "alternate").lower()
                    href = str(child.attrib.get("href") or "").strip()
                    if href and (not link or rel == "alternate"):
                        link = href
                elif cname in ("summary", "content") and not summary:
                    summary = _clean_html_inline(ctext)[:420]
                elif cname in ("published", "updated") and not published:
                    published = ctext
                elif cname == "id" and not eid:
                    eid = ctext
            if title and link:
                items.append(
                    {
                        "item_id": eid or hashlib.sha256(link.encode("utf-8")).hexdigest()[:16],
                        "feed_id": feed_id,
                        "feed_url": feed_url,
                        "title": title,
                        "url": link,
                        "summary": summary,
                        "published": published,
                    }
                )

    return items


def _is_valid_feed_mime(content_type: str, body: bytes) -> bool:
    ctype = (content_type or "").lower()
    if "text/html" in ctype or "application/xhtml" in ctype:
        return False
    if any(frag in ctype for frag in _ALLOWED_FEED_MIME_FRAGMENTS):
        return True
    head = body[:240].decode("utf-8", errors="ignore").lstrip().lower()
    return head.startswith("<?xml") or head.startswith("<rss") or head.startswith("<feed") or head.startswith("<rdf:rdf")


def verify_curated_feeds(
    feeds_cfg_path: str | Path | None = None,
    *,
    http_client: httpx.Client | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Parse-not-status curated feed verifier.

    Fails closed (`ok=False`) on HTTP error, bad MIME/HTML body, XML error,
    or **`0` parsed items** for any enabled feed.
    """
    cfg = load_curated_feeds_config(feeds_cfg_path)
    now_iso = _format_utc(_utc_now(now_utc))
    results: list[dict[str, Any]] = []
    all_ok = True

    for feed in cfg["feeds"]:
        if not isinstance(feed, dict):
            continue
        fid = str(feed.get("id") or feed.get("name") or "unknown").strip()
        url = str(feed.get("url") or "").strip()
        if not feed.get("enabled", True):
            results.append({"id": fid, "url": url, "enabled": False, "ok": True, "item_count": 0, "error": ""})
            continue
        try:
            final_url, status, ctype, raw_bytes = ssrf_safe_http_get(
                url,
                headers={"Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml"},
                http_client=http_client,
            )
            if status != 200:
                raise ValueError(f"HTTP {status}")
            if not _is_valid_feed_mime(ctype, raw_bytes):
                raise ValueError(f"disallowed MIME type {ctype!r}")
            parsed_items = parse_feed_xml(raw_bytes, feed_id=fid, feed_url=final_url)
            if len(parsed_items) == 0:
                raise ValueError("parsed 0 feed items (failing closed)")
            results.append(
                {
                    "id": fid,
                    "url": final_url,
                    "enabled": True,
                    "ok": True,
                    "item_count": len(parsed_items),
                    "error": "",
                }
            )
        except Exception as exc:
            all_ok = False
            results.append(
                {
                    "id": fid,
                    "url": url,
                    "enabled": True,
                    "ok": False,
                    "item_count": 0,
                    "error": str(exc),
                }
            )

    return {
        "ok": all_ok,
        "verified_at_utc": now_iso,
        "total_feeds": len(results),
        "failed_feeds": sum(1 for r in results if not r["ok"]),
        "results": results,
    }


def _load_feed_state(cache_dir: Path) -> dict[str, Any]:
    path = cache_dir / "feed_state.json"
    if not path.is_file():
        return {"feeds": {}}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and isinstance(raw.get("feeds"), dict):
            return raw
    except (OSError, ValueError):
        pass
    return {"feeds": {}}


def _save_feed_state(cache_dir: Path, state: dict[str, Any]) -> None:
    _atomic_write_json(cache_dir / "feed_state.json", state)


def _token_overlap_score(seed_texts: list[str], item_text: str) -> float:
    if not seed_texts:
        return 0.0
    item_tokens = {tok for tok in re.findall(r"[a-z0-9]{3,}", item_text.lower())}
    if not item_tokens:
        return 0.0
    best = 0.0
    for st in seed_texts:
        st_tokens = {tok for tok in re.findall(r"[a-z0-9]{3,}", st.lower())}
        if not st_tokens:
            continue
        inter = len(st_tokens & item_tokens)
        score = inter / math.sqrt(len(st_tokens) * len(item_tokens))
        if score > best:
            best = score
    return best


def update_feed_yield_backoff(
    feed_state_entry: dict[str, Any],
    *,
    had_genuine_yield: bool,
    had_new_item: bool,
    now_utc: dt.datetime,
    dead_feed_retire_after_days: int = DEFAULT_DEAD_FEED_RETIRE_DAYS,
) -> dict[str, Any]:
    """Apply Friston yield backoff (`>= 3` zero-yield -> `1d->2d->4d`, cap `7d`) & 60d retirement."""
    entry = dict(feed_state_entry)
    now_dt = _utc_now(now_utc)
    now_iso = _format_utc(now_dt)

    if had_new_item:
        entry["last_new_item_utc"] = now_iso
        if entry.get("status") == "silent_60d":
            entry["status"] = "active"
    else:
        last_new = _parse_utc(str(entry.get("last_new_item_utc") or ""))
        if last_new is None:
            entry["last_new_item_utc"] = now_iso
        elif (now_dt - last_new).days >= max(1, int(dead_feed_retire_after_days)):
            entry["status"] = "silent_60d"

    if had_genuine_yield:
        entry["consecutive_zero_yield"] = 0
        entry["backoff_days"] = 0
        entry["backoff_until_utc"] = ""
    else:
        streak = int(entry.get("consecutive_zero_yield") or 0) + 1
        entry["consecutive_zero_yield"] = streak
        if streak >= FRISTON_TRIGGER_STREAK:
            prev_days = int(entry.get("backoff_days") or 0)
            next_days = 1 if prev_days <= 0 else min(FRISTON_MAX_BACKOFF_DAYS, prev_days * 2)
            entry["backoff_days"] = next_days
            entry["backoff_until_utc"] = _format_utc(now_dt + dt.timedelta(days=next_days))
        else:
            entry.setdefault("backoff_days", 0)
            entry.setdefault("backoff_until_utc", "")

    entry["last_checked_utc"] = now_iso
    return entry


_FEED_LINK_TYPES: frozenset[str] = frozenset(
    {
        "application/rss+xml",
        "application/atom+xml",
        "application/rdf+xml",
        "application/xml",
        "text/xml",
    }
)


class _FeedLinkParser(HTMLParser):
    """Extract `<link rel="alternate" type="application/rss+xml|atom+xml" href="...">`."""

    def __init__(self) -> None:
        super().__init__()
        self.links: list[dict[str, str]] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "link":
            return
        attr_map = {k.lower(): (v or "").strip() for k, v in attrs}
        rel_tokens = {tok.lower() for tok in attr_map.get("rel", "").split()}
        if "alternate" not in rel_tokens:
            return
        ctype = attr_map.get("type", "").split(";")[0].strip().lower()
        href = attr_map.get("href", "").strip()
        if ctype in _FEED_LINK_TYPES and href:
            self.links.append(
                {
                    "href": href,
                    "type": ctype,
                    "title": attr_map.get("title", "").strip()[:180],
                }
            )


def _normalize_feed_url(url: str) -> str:
    raw = (url or "").strip()
    try:
        parsed = urlparse(raw)
        scheme = (parsed.scheme or "https").lower()
        netloc = (parsed.netloc or "").lower()
        path = (parsed.path or "").rstrip("/")
        query = f"?{parsed.query}" if parsed.query else ""
        return f"{scheme}://{netloc}{path}{query}"
    except Exception:
        return raw.rstrip("/").lower()


def _resolve_feed_subscriptions_path(
    feed_subscriptions_path: str | Path | None = None,
    *,
    data_dir: str | Path | None = None,
) -> Path:
    if feed_subscriptions_path is not None:
        return Path(feed_subscriptions_path)
    if data_dir is not None:
        return Path(data_dir) / "feed_subscriptions.json"
    return get_data_dir() / "feed_subscriptions.json"


def load_resident_feed_subscriptions(
    *,
    feed_subscriptions_path: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> dict[str, Any]:
    path = _resolve_feed_subscriptions_path(feed_subscriptions_path, data_dir=data_dir)
    if not path.is_file():
        return {"version": 1, "subscriptions": [], "muted_house_feeds": []}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"version": 1, "subscriptions": [], "muted_house_feeds": []}
    if not isinstance(raw, dict):
        return {"version": 1, "subscriptions": [], "muted_house_feeds": []}
    subs = [dict(r) for r in (raw.get("subscriptions") or []) if isinstance(r, dict)]
    muted = [str(m).strip() for m in (raw.get("muted_house_feeds") or []) if str(m).strip()]
    return {"version": 1, "subscriptions": subs, "muted_house_feeds": muted}


def _probe_single_feed_url(
    url: str,
    *,
    http_client: httpx.Client | None = None,
    fallback_title: str = "",
) -> dict[str, Any]:
    """Fail-closed SSRF-checked probe of a candidate RSS/Atom URL."""
    final_url, status, ctype, raw_bytes = ssrf_safe_http_get(
        url,
        headers={"Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml"},
        http_client=http_client,
    )
    if status != 200:
        raise ValueError(f"feed returned HTTP {status}")
    if not _is_valid_feed_mime(ctype, raw_bytes):
        raise ValueError(f"URL is not a valid RSS/Atom XML feed (content-type={ctype!r})")
    parsed = parse_feed_xml(raw_bytes, feed_id="probe", feed_url=final_url)
    if not parsed:
        raise ValueError("feed XML parsed 0 items")
    feed_title = fallback_title
    try:
        root = ET.fromstring(raw_bytes)
        for el in root.iter():
            tag_name = el.tag.rsplit("}", 1)[-1].lower()
            if tag_name == "title" and (el.text or "").strip():
                feed_title = (el.text or "").strip()[:180]
                break
    except Exception:
        pass
    return {
        "feed_url": final_url,
        "title": feed_title or final_url,
        "item_count": len(parsed),
        "sample_titles": [str(it.get("title") or "")[:140] for it in parsed[:3]],
    }


def _discover_feeds_from_site_url(
    site_url: str,
    *,
    http_client: httpx.Client | None = None,
    max_candidates: int = 3,
) -> list[dict[str, Any]]:
    final_url, status, ctype, raw_bytes = ssrf_safe_http_get(
        site_url,
        headers={
            "Accept": (
                "application/rss+xml, application/atom+xml, application/xml, "
                "text/xml, text/html;q=0.9"
            )
        },
        http_client=http_client,
    )
    if status != 200:
        return []
    # Direct feed URL
    if _is_valid_feed_mime(ctype, raw_bytes):
        try:
            parsed = parse_feed_xml(raw_bytes, feed_id="probe", feed_url=final_url)
            if parsed:
                title = final_url
                try:
                    root = ET.fromstring(raw_bytes)
                    for el in root.iter():
                        if el.tag.rsplit("}", 1)[-1].lower() == "title" and (el.text or "").strip():
                            title = (el.text or "").strip()[:180]
                            break
                except Exception:
                    pass
                return [
                    {
                        "feed_url": final_url,
                        "title": title,
                        "item_count": len(parsed),
                        "sample_titles": [str(it.get("title") or "")[:140] for it in parsed[:3]],
                        "discovered_from": final_url,
                    }
                ]
        except Exception:
            return []

    # Parse HTML `<link rel="alternate">` tags
    html_text = raw_bytes.decode("utf-8", errors="replace")
    parser = _FeedLinkParser()
    try:
        parser.feed(html_text)
    except Exception:
        pass
    discovered: list[dict[str, Any]] = []
    seen: set[str] = set()
    for link in parser.links:
        if len(discovered) >= max(1, int(max_candidates)):
            break
        abs_url = urljoin(final_url, link["href"])
        norm = _normalize_feed_url(abs_url)
        if norm in seen:
            continue
        seen.add(norm)
        try:
            probed = _probe_single_feed_url(
                abs_url,
                http_client=http_client,
                fallback_title=link.get("title") or "",
            )
            probed["discovered_from"] = final_url
            discovered.append(probed)
        except Exception:
            continue
    return discovered


def discover_rss_feeds(
    *,
    query_or_url: str,
    web_search_cfg: Any = None,
    http_client: httpx.Client | None = None,
    max_candidates: int = 3,
) -> dict[str, Any]:
    """Discover and validate RSS/Atom feeds from a site/feed URL or web search query."""
    target = (query_or_url or "").strip()
    if not target:
        return {"ok": False, "error": "query_or_url must be non-empty", "feeds": []}
    cap = max(1, min(5, int(max_candidates)))
    discovered: list[dict[str, Any]] = []
    seen: set[str] = set()

    if target.lower().startswith(("http://", "https://")):
        try:
            found = _discover_feeds_from_site_url(
                target,
                http_client=http_client,
                max_candidates=cap,
            )
        except (ValueError, PermissionError, httpx.HTTPError) as exc:
            return {"ok": False, "error": str(exc), "feeds": []}
        for row in found:
            norm = _normalize_feed_url(str(row.get("feed_url") or ""))
            if norm not in seen:
                seen.add(norm)
                discovered.append(row)
    else:
        if web_search_cfg is None or not getattr(web_search_cfg, "enabled", False):
            return {
                "ok": False,
                "error": (
                    "keyword RSS search requires web_search enabled in config/web_search.json; "
                    "pass a direct http(s):// website or feed URL instead"
                ),
                "feeds": [],
            }
        from companion.tools.web_search import run_web_search

        ws_res = run_web_search(
            f"{target} rss OR atom feed",
            cfg=web_search_cfg,
            http_client=http_client,
            max_results=cap,
        )
        for row in (ws_res.get("results") or [])[:cap]:
            site_url = str(row.get("url") or "").strip() if isinstance(row, dict) else ""
            if not site_url:
                continue
            try:
                found = _discover_feeds_from_site_url(
                    site_url,
                    http_client=http_client,
                    max_candidates=2,
                )
            except Exception:
                continue
            for f in found:
                norm = _normalize_feed_url(str(f.get("feed_url") or ""))
                if norm not in seen:
                    seen.add(norm)
                    discovered.append(f)
                if len(discovered) >= cap:
                    break
            if len(discovered) >= cap:
                break

    return {
        "ok": True,
        "query_or_url": target,
        "count": len(discovered),
        "feeds": discovered,
        "fenced_content": fence_external_data(
            json.dumps(discovered, ensure_ascii=False, indent=2),
            source="discover_rss_feeds",
            url=target if target.lower().startswith(("http://", "https://")) else "",
        ),
    }


def subscribe_rss_feed(
    *,
    feed_url: str,
    title: str = "",
    tags: list[str] | None = None,
    feed_subscriptions_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    http_client: httpx.Client | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Fail-closed subscribe: validates SSRF + XML + >=1 parsed item before saving."""
    raw_url = (feed_url or "").strip()
    if not raw_url:
        return {"ok": False, "status": "refused", "error": "feed_url is required"}
    try:
        probed = _probe_single_feed_url(raw_url, http_client=http_client, fallback_title=title.strip())
    except (ValueError, PermissionError, httpx.HTTPError, ET.ParseError) as exc:
        return {"ok": False, "status": "refused", "error": f"feed validation failed: {exc}"}

    path = _resolve_feed_subscriptions_path(feed_subscriptions_path, data_dir=data_dir)
    store = load_resident_feed_subscriptions(feed_subscriptions_path=path)
    subs: list[dict[str, Any]] = store["subscriptions"]
    canonical_url = probed["feed_url"]
    norm_u = _normalize_feed_url(canonical_url)

    for row in subs:
        if _normalize_feed_url(str(row.get("url") or "")) == norm_u:
            return {"ok": True, "status": "already_subscribed", "subscription": dict(row)}

    if len(subs) >= MAX_RESIDENT_FEED_SUBSCRIPTIONS:
        return {
            "ok": False,
            "status": "refused",
            "error": (
                f"RSS subscription cap reached ({len(subs)}/{MAX_RESIDENT_FEED_SUBSCRIPTIONS}); "
                "unsubscribe from an older feed before adding another"
            ),
        }

    clean_tags = [str(t).strip()[:40] for t in (tags or []) if str(t).strip()][:8]
    entry = {
        "id": f"sub_{uuid.uuid4().hex[:8]}",
        "url": canonical_url,
        "name": (title.strip() or probed["title"])[:180],
        "tags": clean_tags,
        "enabled": True,
        "added_at_utc": _utc_iso(now_utc),
    }
    subs.append(entry)
    # If this URL was previously muted, unmute it on explicit re-subscribe.
    store["muted_house_feeds"] = [
        m for m in store.get("muted_house_feeds") or [] if m.strip().lower() != norm_u
    ]
    _atomic_write_json(path, store)
    return {
        "ok": True,
        "status": "subscribed",
        "subscription": dict(entry),
        "verified_item_count": probed["item_count"],
        "active_count": len(subs),
        "cap": MAX_RESIDENT_FEED_SUBSCRIPTIONS,
    }


def unsubscribe_rss_feed(
    *,
    feed_id_or_url: str,
    reason: str = "",
    feed_subscriptions_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    feeds_cfg_path: str | Path | None = None,
) -> dict[str, Any]:
    target = (feed_id_or_url or "").strip()
    if not target:
        return {"ok": False, "status": "error", "error": "feed_id_or_url is required"}
    target_norm = _normalize_feed_url(target) if target.lower().startswith(("http://", "https://")) else target.lower()

    path = _resolve_feed_subscriptions_path(feed_subscriptions_path, data_dir=data_dir)
    store = load_resident_feed_subscriptions(feed_subscriptions_path=path)
    subs: list[dict[str, Any]] = store["subscriptions"]
    kept: list[dict[str, Any]] = []
    removed: dict[str, Any] | None = None
    for row in subs:
        rid = str(row.get("id") or "").strip().lower()
        rurl = _normalize_feed_url(str(row.get("url") or ""))
        if rid == target_norm or rurl == target_norm:
            removed = row
            continue
        kept.append(row)

    if removed is not None:
        store["subscriptions"] = kept
        _atomic_write_json(path, store)
        return {
            "ok": True,
            "status": "unsubscribed",
            "removed": dict(removed),
            "reason": reason.strip()[:200],
        }

    # Check if it matches a house curated feed -> mute per-entity without editing house config!
    house_cfg = load_curated_feeds_config(feeds_cfg_path)
    for hf in house_cfg.get("feeds") or []:
        if not isinstance(hf, dict):
            continue
        hid = str(hf.get("id") or "").strip()
        hurl = _normalize_feed_url(str(hf.get("url") or ""))
        if hid.lower() == target_norm or hurl == target_norm:
            muted = list(store.get("muted_house_feeds") or [])
            if hid not in muted:
                muted.append(hid)
            store["muted_house_feeds"] = muted
            _atomic_write_json(path, store)
            return {
                "ok": True,
                "status": "muted_house_feed",
                "feed_id": hid,
                "reason": reason.strip()[:200],
            }

    return {
        "ok": False,
        "status": "not_found",
        "error": f"feed {target!r} not found in resident subscriptions or curated feeds",
    }


DISCOVER_RSS_FEEDS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "discover_rss_feeds",
    "description": (
        "Read-only tool to discover and validate RSS/Atom feeds from a public website/feed URL "
        "(scans HTML `<link rel=\"alternate\">` tags) or from a keyword query (when web_search is enabled). "
        "Verifies each candidate parses valid RSS/Atom XML with >=1 item before returning it."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query_or_url": {
                "type": "string",
                "description": "Public http(s):// website or feed URL, or a topic keyword query.",
            },
            "max_candidates": {
                "type": "integer",
                "description": "Maximum candidate feeds to probe (1-5, default 3).",
            },
        },
        "required": ["query_or_url"],
    },
}


MANAGE_RSS_SUBSCRIPTIONS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "manage_rss_subscriptions",
    "description": (
        "Manage your personal RSS/Atom feed subscriptions (`data/feed_subscriptions.json`, cap 20). "
        "Subscribed feeds are merged into `outward_feed_reading` and inherit Friston yield backoff. "
        "`subscribe` fails closed if the URL is not valid RSS/Atom XML with >=1 item."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "subscribe", "unsubscribe"],
                "description": "Operation to perform.",
            },
            "feed_url": {
                "type": "string",
                "description": "Public RSS/Atom feed URL (required for `subscribe`).",
            },
            "title": {
                "type": "string",
                "description": "Optional custom feed name (for `subscribe`).",
            },
            "tags": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Optional topic tags (for `subscribe`).",
            },
            "feed_id_or_url": {
                "type": "string",
                "description": "Subscription ID, house feed ID, or URL (required for `unsubscribe`).",
            },
            "reason": {
                "type": "string",
                "description": "Optional reason for unsubscribing.",
            },
        },
        "required": ["action"],
    },
}


def make_discover_rss_feeds_tool_handler(
    *,
    web_search_cfg: Any = None,
    http_client: httpx.Client | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        raw_max = args.get("max_candidates")
        max_c = int(raw_max) if raw_max is not None else 3
        return discover_rss_feeds(
            query_or_url=str(args.get("query_or_url") or ""),
            web_search_cfg=web_search_cfg,
            http_client=http_client,
            max_candidates=max_c,
        )

    return _handler


def make_manage_rss_subscriptions_tool_handler(
    *,
    feed_subscriptions_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    feeds_cfg_path: str | Path | None = None,
    http_client: httpx.Client | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    clock = now_fn if now_fn is not None else (lambda: dt.datetime.now(dt.timezone.utc))

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "").strip().lower()
        if action == "list":
            store = load_resident_feed_subscriptions(
                feed_subscriptions_path=feed_subscriptions_path,
                data_dir=data_dir,
            )
            house = load_curated_feeds_config(feeds_cfg_path)
            return {
                "ok": True,
                "action": "list",
                "subscriptions": store["subscriptions"],
                "active_count": len(store["subscriptions"]),
                "cap": MAX_RESIDENT_FEED_SUBSCRIPTIONS,
                "muted_house_feeds": store["muted_house_feeds"],
                "house_curated_feeds": [
                    {"id": str(f.get("id") or ""), "name": str(f.get("name") or ""), "url": str(f.get("url") or "")}
                    for f in (house.get("feeds") or [])
                    if isinstance(f, dict) and f.get("enabled", True)
                ],
            }
        if action == "subscribe":
            raw_tags = args.get("tags")
            tags = [str(t) for t in raw_tags] if isinstance(raw_tags, list) else None
            return subscribe_rss_feed(
                feed_url=str(args.get("feed_url") or ""),
                title=str(args.get("title") or ""),
                tags=tags,
                feed_subscriptions_path=feed_subscriptions_path,
                data_dir=data_dir,
                http_client=http_client,
                now_utc=clock(),
            )
        if action == "unsubscribe":
            return unsubscribe_rss_feed(
                feed_id_or_url=str(args.get("feed_id_or_url") or args.get("feed_url") or ""),
                reason=str(args.get("reason") or ""),
                feed_subscriptions_path=feed_subscriptions_path,
                data_dir=data_dir,
                feeds_cfg_path=feeds_cfg_path,
            )
        return {
            "ok": False,
            "status": "error",
            "error": f"unsupported action {action!r}; expected list|subscribe|unsubscribe",
        }

    return _handler


def run_feed_reading_activity(
    *,
    feeds_cfg_path: str | Path | None = None,
    feed_subscriptions_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    outward_topics_path: str | Path | None = None,
    cache_dir: str | Path | None = None,
    http_client: httpx.Client | None = None,
    max_total_items: int = 8,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Fetch curated + resident-subscribed RSS/Atom feeds with GWT-3 ranking + `>= 3` serendipity slots."""
    now_dt = _utc_now(now_utc)
    cfg = load_curated_feeds_config(feeds_cfg_path)
    retire_days = int(cfg["dead_feed_retire_after_days"])
    serendipity_slots = max(SERENDIPITY_SLOTS, int(cfg["serendipity_slots"]))
    eff_cache = Path(cache_dir) if cache_dir is not None else (get_data_dir() / "cache")
    state = _load_feed_state(eff_cache)
    feeds_state: dict[str, dict[str, Any]] = state.setdefault("feeds", {})

    seeds = collect_outward_safe_seeds(
        library_dir=library_dir,
        outward_topics_path=outward_topics_path,
        data_dir=data_dir,
    )
    seed_texts = [s["text"] for s in seeds]

    # Merge house curated feeds with per-entity resident subscriptions & mutes.
    sub_store = load_resident_feed_subscriptions(
        feed_subscriptions_path=feed_subscriptions_path,
        data_dir=data_dir,
    )
    muted_keys = {str(m).strip().lower() for m in (sub_store.get("muted_house_feeds") or []) if str(m).strip()}
    merged_feeds: list[dict[str, Any]] = []
    seen_feed_urls: set[str] = set()
    for feed in cfg["feeds"]:
        if not isinstance(feed, dict) or not feed.get("enabled", True):
            continue
        fid = str(feed.get("id") or "feed").strip()
        url = str(feed.get("url") or "").strip()
        norm_u = _normalize_feed_url(url)
        if fid.lower() in muted_keys or norm_u in muted_keys:
            continue
        if norm_u in seen_feed_urls:
            continue
        seen_feed_urls.add(norm_u)
        merged_feeds.append(feed)
    for sub in sub_store.get("subscriptions") or []:
        if not isinstance(sub, dict) or not sub.get("enabled", True):
            continue
        url = str(sub.get("url") or "").strip()
        norm_u = _normalize_feed_url(url)
        if not url or norm_u in seen_feed_urls:
            continue
        seen_feed_urls.add(norm_u)
        merged_feeds.append(sub)

    fresh_items: list[dict[str, Any]] = []
    skipped_feeds: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []

    for feed in merged_feeds:
        if not isinstance(feed, dict) or not feed.get("enabled", True):
            continue
        fid = str(feed.get("id") or "feed").strip()
        url = str(feed.get("url") or "").strip()
        fstate = dict(feeds_state.get(fid) or {})

        if fstate.get("status") == "silent_60d":
            skipped_feeds.append({"id": fid, "reason": "silent_60d"})
            continue
        backoff_until = _parse_utc(str(fstate.get("backoff_until_utc") or ""))
        if backoff_until is not None and now_dt < backoff_until:
            skipped_feeds.append({"id": fid, "reason": f"backoff_until:{fstate['backoff_until_utc']}"})
            continue

        seen_ids = set(fstate.get("seen_item_ids") or [])
        try:
            final_url, status, ctype, raw_bytes = ssrf_safe_http_get(
                url,
                headers={"Accept": "application/rss+xml, application/atom+xml, application/xml, text/xml"},
                http_client=http_client,
            )
            if status != 200 or not _is_valid_feed_mime(ctype, raw_bytes):
                raise ValueError(f"HTTP {status} / MIME {ctype!r}")
            parsed = parse_feed_xml(raw_bytes, feed_id=fid, feed_url=final_url)
            if not parsed:
                raise ValueError("0 parsed items")
        except Exception as exc:
            errors.append({"id": fid, "error": str(exc)})
            feeds_state[fid] = update_feed_yield_backoff(
                fstate,
                had_genuine_yield=False,
                had_new_item=False,
                now_utc=now_dt,
                dead_feed_retire_after_days=retire_days,
            )
            continue

        new_for_feed = [it for it in parsed if it["item_id"] not in seen_ids]
        had_new = len(new_for_feed) > 0
        # Redundancy filter: drop items whose token overlap >= 0.85 with already-seen titles in this sitting.
        accepted: list[dict[str, Any]] = []
        prior_titles = list(fstate.get("recent_titles") or [])
        for it in new_for_feed:
            if any(_token_overlap_score([pt], it["title"]) >= FRISTON_REDUNDANCY_COSINE for pt in prior_titles):
                continue
            accepted.append(it)
            prior_titles.append(it["title"])

        updated_seen = list(seen_ids | {it["item_id"] for it in parsed})[-200:]
        fstate["seen_item_ids"] = updated_seen
        fstate["recent_titles"] = prior_titles[-60:]
        feeds_state[fid] = update_feed_yield_backoff(
            fstate,
            had_genuine_yield=len(accepted) > 0,
            had_new_item=had_new,
            now_utc=now_dt,
            dead_feed_retire_after_days=retire_days,
        )
        fresh_items.extend(accepted)

    _save_feed_state(eff_cache, state)

    # GWT-3 selection: reserve `>= 3` chronological serendipity slots + seed-ranked remainder.
    selected: list[dict[str, Any]] = []
    chosen_ids: set[str] = set()
    for it in fresh_items[:serendipity_slots]:
        item_copy = dict(it)
        item_copy["selection_slot"] = "serendipity"
        selected.append(item_copy)
        chosen_ids.add(it["item_id"])

    remaining = [it for it in fresh_items if it["item_id"] not in chosen_ids]
    remaining.sort(
        key=lambda it: _token_overlap_score(seed_texts, f"{it['title']} {it['summary']}"),
        reverse=True,
    )
    cap = max(serendipity_slots, int(max_total_items))
    for it in remaining[: max(0, cap - len(selected))]:
        item_copy = dict(it)
        item_copy["selection_slot"] = "seed_ranked"
        selected.append(item_copy)

    fenced_items = [
        {
            "item_id": it["item_id"],
            "feed_id": it["feed_id"],
            "url": it["url"],
            "published": it["published"],
            "selection_slot": it["selection_slot"],
            "fenced_content": fence_external_data(
                f"{it['title']}\n{it['summary']}".strip(),
                source=f"rss_feed:{it['feed_id']}",
                url=it["url"],
            ),
        }
        for it in selected
    ]
    return {
        "ok": True,
        "activity": "feed_reading",
        "seeds_used": len(seeds),
        "items_count": len(fenced_items),
        "serendipity_count": sum(1 for x in fenced_items if x["selection_slot"] == "serendipity"),
        "items": fenced_items,
        "skipped_feeds": skipped_feeds,
        "errors": errors,
    }


# ---------------------------------------------------------------------------
# Activity 3: `serial_reading` (Public-Domain Books in ~4000-char Chunks)
# ---------------------------------------------------------------------------


def run_serial_reading_activity(
    *,
    book_slug: str,
    book_url: str = "",
    cache_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    http_client: httpx.Client | None = None,
    chunk_chars: int = SERIAL_CHUNK_CHARS,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Fetch (SSRF-checked) & cache a public-domain text, returning the next ~4000-char chunk."""
    slug = re.sub(r"[^a-z0-9_-]+", "-", (book_slug or "").strip().lower()).strip("-")
    if not slug:
        return {"ok": False, "activity": "serial_reading", "error": "book_slug must be non-empty"}

    now_dt = _utc_now(now_utc)
    shelf_cache = (
        Path(cache_dir) / "reading_shelf"
        if cache_dir is not None
        else (get_data_dir() / "cache" / "reading_shelf")
    )
    shelf_cache.mkdir(parents=True, exist_ok=True)
    text_path = shelf_cache / f"{slug}.txt"
    state_path = shelf_cache / "shelf_state.json"

    state: dict[str, Any] = {}
    if state_path.is_file():
        try:
            state = json.loads(state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            state = {}
    books = state.setdefault("books", {})
    entry = dict(books.get(slug) or {"cursor": 0, "url": book_url, "completed": False})

    if not text_path.is_file():
        target_url = (book_url or str(entry.get("url") or "")).strip()
        if not target_url:
            return {"ok": False, "activity": "serial_reading", "error": f"book {slug!r} not cached and no book_url supplied"}
        host = (urlparse(target_url).hostname or "").lower()
        if host not in APPROVED_SERIAL_HOSTS:
            return {
                "ok": False,
                "activity": "serial_reading",
                "error": f"host {host!r} is not in approved public-domain reading hosts",
            }
        final_url, status, _ctype, raw_bytes = ssrf_safe_http_get(
            target_url,
            max_bytes=MAX_SERIAL_BOOK_BYTES,
            http_client=http_client,
        )
        if status != 200:
            return {"ok": False, "activity": "serial_reading", "error": f"HTTP {status} fetching {final_url}"}
        text_path.write_text(raw_bytes.decode("utf-8", errors="replace"), encoding="utf-8")
        entry["url"] = final_url

    full_text = text_path.read_text(encoding="utf-8")
    total_chars = len(full_text)
    cursor = max(0, min(total_chars, int(entry.get("cursor") or 0)))
    if cursor >= total_chars:
        return {
            "ok": True,
            "activity": "serial_reading",
            "book_slug": slug,
            "completed": True,
            "chunk_chars": 0,
            "fenced_content": "",
        }

    target_end = min(total_chars, cursor + max(500, int(chunk_chars)))
    if target_end < total_chars:
        para_break = full_text.rfind("\n\n", cursor + 400, target_end + 300)
        if para_break > cursor:
            target_end = para_break + 2
    chunk = full_text[cursor:target_end]
    new_cursor = target_end
    completed = new_cursor >= total_chars

    entry["cursor"] = new_cursor
    entry["total_chars"] = total_chars
    entry["completed"] = completed
    entry["updated_at_utc"] = _format_utc(now_dt)
    books[slug] = entry
    _atomic_write_json(state_path, state)

    receipt: dict[str, Any] | None = None
    if completed:
        arch_dir = Path(archive_dir) if archive_dir is not None else (get_data_dir() / "archive")
        arch_path = arch_dir / "reading_shelf_archive.json"
        existing_entries: list[dict[str, Any]] = []
        if arch_path.is_file():
            try:
                parsed_arch = json.loads(arch_path.read_text(encoding="utf-8"))
                if isinstance(parsed_arch, dict) and isinstance(parsed_arch.get("entries"), list):
                    existing_entries = parsed_arch["entries"]
            except (OSError, ValueError):
                existing_entries = []
        receipt = {
            "archived_at_utc": _format_utc(now_dt),
            "book_slug": slug,
            "source_url": entry.get("url", ""),
            "total_chars": total_chars,
            "reason": "completed_serial_reading",
        }
        existing_entries.append(receipt)
        _atomic_write_json(arch_path, {"source": "reading_shelf", "entries": existing_entries})

    return {
        "ok": True,
        "activity": "serial_reading",
        "book_slug": slug,
        "source_url": entry.get("url", ""),
        "cursor_start": cursor,
        "cursor_end": new_cursor,
        "total_chars": total_chars,
        "completed": completed,
        "receipt": receipt,
        "fenced_content": fence_external_data(
            chunk,
            source=f"serial_reading:{slug}",
            url=str(entry.get("url") or ""),
        ),
    }


# ---------------------------------------------------------------------------
# Activities 5-8: `visual_archive`, `music_study`, `tech_study`, `world_window`
# ---------------------------------------------------------------------------


def run_visual_archive_activity(
    *,
    query: str,
    supports_vision: bool = False,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Query Met Museum & Art Institute of Chicago open JSON APIs (vision-gated)."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "activity": "visual_archive", "error": "query must be non-empty"}

    records: list[dict[str, Any]] = []
    # Art Institute of Chicago public JSON search API
    aic_url = f"https://api.artic.edu/api/v1/artworks/search?q={httpx.QueryParams({'q': q})['q']}&limit=3&fields=id,title,artist_display,date_display,image_id"
    try:
        final_u, status, _ct, raw = ssrf_safe_http_get(aic_url, http_client=http_client)
        if status == 200:
            payload = json.loads(raw.decode("utf-8", errors="replace"))
            for item in (payload.get("data") or [])[:3]:
                if not isinstance(item, dict):
                    continue
                img_id = str(item.get("image_id") or "").strip()
                records.append(
                    {
                        "museum": "Art Institute of Chicago",
                        "title": str(item.get("title") or ""),
                        "artist": str(item.get("artist_display") or ""),
                        "date": str(item.get("date_display") or ""),
                        "source_url": f"https://www.artic.edu/artworks/{item.get('id', '')}",
                        "image_url": (
                            f"https://www.artic.edu/iiif/2/{img_id}/full/843,/0/default.jpg"
                            if (img_id and supports_vision)
                            else ""
                        ),
                        "api_url": final_u,
                    }
                )
    except Exception:
        pass

    # Metropolitan Museum of Art Open Access search API
    met_url = f"https://collectionapi.metmuseum.org/public/collection/v1/search?hasImages=true&q={httpx.QueryParams({'q': q})['q']}"
    try:
        _fu, status, _ct, raw = ssrf_safe_http_get(met_url, http_client=http_client)
        if status == 200:
            payload = json.loads(raw.decode("utf-8", errors="replace"))
            for oid in (payload.get("objectIDs") or [])[:2]:
                obj_url = f"https://collectionapi.metmuseum.org/public/collection/v1/objects/{oid}"
                _ofu, ostatus, _oct, oraw = ssrf_safe_http_get(obj_url, http_client=http_client)
                if ostatus == 200:
                    obj = json.loads(oraw.decode("utf-8", errors="replace"))
                    records.append(
                        {
                            "museum": "Metropolitan Museum of Art",
                            "title": str(obj.get("title") or ""),
                            "artist": str(obj.get("artistDisplayName") or ""),
                            "date": str(obj.get("objectDate") or ""),
                            "source_url": str(obj.get("objectURL") or obj_url),
                            "image_url": str(obj.get("primaryImageSmall") or "") if supports_vision else "",
                        }
                    )
    except Exception:
        pass

    notice = (
        "Vision active: image URLs attached for visual study."
        if supports_vision
        else "Active chip is text-only: catalogue metadata ONLY (Clause V: do not claim to have seen the image)."
    )
    fenced = fence_external_data(
        json.dumps(records, ensure_ascii=False, indent=2),
        source="visual_archive",
        url=records[0]["source_url"] if records else "",
    )
    return {
        "ok": True,
        "activity": "visual_archive",
        "supports_vision": supports_vision,
        "clause_v_notice": notice,
        "count": len(records),
        "records": records,
        "fenced_content": fenced,
    }


def run_music_study_activity(
    *,
    query: str,
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Query MusicBrainz JSON API with strict Clause V text-only honesty."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "activity": "music_study", "error": "query must be non-empty"}

    params = httpx.QueryParams({"query": q, "fmt": "json", "limit": "5"})
    url = f"https://musicbrainz.org/ws/2/recording/?{params}"
    final_url, status, _ct, raw = ssrf_safe_http_get(
        url,
        headers={"Accept": "application/json"},
        http_client=http_client,
    )
    if status != 200:
        return {"ok": False, "activity": "music_study", "error": f"MusicBrainz HTTP {status}"}
    payload = json.loads(raw.decode("utf-8", errors="replace"))
    recordings: list[dict[str, Any]] = []
    for rec in (payload.get("recordings") or [])[:5]:
        if not isinstance(rec, dict):
            continue
        artists = [
            str(ac.get("name") or "")
            for ac in (rec.get("artist-credit") or [])
            if isinstance(ac, dict) and ac.get("name")
        ]
        recordings.append(
            {
                "mbid": str(rec.get("id") or ""),
                "title": str(rec.get("title") or ""),
                "artists": artists,
                "first_release_date": str(rec.get("first-release-date") or ""),
                "source_url": f"https://musicbrainz.org/recording/{rec.get('id', '')}",
            }
        )
    return {
        "ok": True,
        "activity": "music_study",
        "audio_sensory_access": False,
        "clause_v_notice": (
            "Clause V text-only honesty: you have NO audio playback or listening capability. "
            "You may study discographies, liner notes, historical essays, and lyrics text, "
            "but NEVER claim to have heard or listened to a track."
        ),
        "count": len(recordings),
        "recordings": recordings,
        "fenced_content": fence_external_data(
            json.dumps(recordings, ensure_ascii=False, indent=2),
            source="music_study:musicbrainz",
            url=final_url,
        ),
    }


_ARXIV_PATH_RE = re.compile(
    r"^/(?:abs|html|pdf)/([A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)?)(?:\.pdf)?/?$"
)


def extract_arxiv_id(url: str) -> str | None:
    """Extract canonical arXiv identifier from an arXiv/ar5iv URL, or None."""
    raw = (url or "").strip()
    if not raw:
        return None
    try:
        parsed = urlparse(raw)
    except Exception:
        return None
    host = (parsed.hostname or "").lower()
    if host not in {"arxiv.org", "www.arxiv.org", "export.arxiv.org", "ar5iv.labs.arxiv.org", "ar5iv.org"}:
        return None
    m = _ARXIV_PATH_RE.match(parsed.path or "")
    if not m:
        return None
    arxiv_id = m.group(1).strip("/")
    if arxiv_id.lower().endswith(".pdf"):
        arxiv_id = arxiv_id[:-4]
    return arxiv_id or None


def run_tech_study_activity(
    *,
    query: str,
    source: str = "arxiv",
    http_client: httpx.Client | None = None,
) -> dict[str, Any]:
    """Read-only arXiv Atom API or GitHub REST search API query."""
    q = (query or "").strip()
    if not q:
        return {"ok": False, "activity": "tech_study", "error": "query must be non-empty"}

    kind = (source or "arxiv").strip().lower()
    if kind == "github":
        params = httpx.QueryParams({"q": q, "per_page": "5", "sort": "stars"})
        url = f"https://api.github.com/search/repositories?{params}"
        final_url, status, _ct, raw = ssrf_safe_http_get(
            url,
            headers={"Accept": "application/vnd.github+json"},
            http_client=http_client,
        )
        if status != 200:
            return {"ok": False, "activity": "tech_study", "error": f"GitHub HTTP {status}"}
        payload = json.loads(raw.decode("utf-8", errors="replace"))
        repos = [
            {
                "name": str(r.get("full_name") or ""),
                "url": str(r.get("html_url") or ""),
                "description": str(r.get("description") or "")[:300],
                "stars": int(r.get("stargazers_count") or 0),
                "language": str(r.get("language") or ""),
            }
            for r in (payload.get("items") or [])[:5]
            if isinstance(r, dict)
        ]
        return {
            "ok": True,
            "activity": "tech_study",
            "source": "github",
            "count": len(repos),
            "items": repos,
            "fenced_content": fence_external_data(
                json.dumps(repos, ensure_ascii=False, indent=2),
                source="tech_study:github",
                url=final_url,
            ),
        }

    # Default: arXiv Atom feed
    params = httpx.QueryParams({"search_query": f"all:{q}", "start": "0", "max_results": "5"})
    url = f"https://export.arxiv.org/api/query?{params}"
    final_url, status, _ct, raw = ssrf_safe_http_get(url, http_client=http_client)
    if status != 200:
        return {"ok": False, "activity": "tech_study", "error": f"arXiv HTTP {status}"}
    items = parse_feed_xml(raw, feed_id="arxiv", feed_url=final_url)
    for item in items:
        if not isinstance(item, dict):
            continue
        arxiv_id = extract_arxiv_id(str(item.get("url") or ""))
        if arxiv_id:
            item["arxiv_id"] = arxiv_id
            item["abs_url"] = f"https://arxiv.org/abs/{arxiv_id}"
            item["html_url"] = f"https://arxiv.org/html/{arxiv_id}"
            item["ar5iv_url"] = f"https://ar5iv.labs.arxiv.org/html/{arxiv_id}"
    return {
        "ok": True,
        "activity": "tech_study",
        "source": "arxiv",
        "count": len(items),
        "items": items,
        "hint": (
            "Each arXiv item includes `html_url` and `ar5iv_url` for full paper text. "
            "Use `fetch_webpage` on `html_url` (or `url`, which auto-upgrades to full HTML when available) "
            "and paginate with `offset` rather than summarizing the abstract alone."
        ),
        "fenced_content": fence_external_data(
            json.dumps(items, ensure_ascii=False, indent=2),
            source="tech_study:arxiv",
            url=final_url,
        ),
    }


def compute_solar_lunar_ephemeris(
    now_utc: dt.datetime,
    *,
    timezone_name: str = "UTC",
    latitude_deg: float | None = None,
    longitude_deg: float | None = None,
) -> dict[str, Any]:
    """Pure-Python astronomical solar & lunar ephemeris (zero external dependencies)."""
    utc_dt = _utc_now(now_utc)
    try:
        tz = ZoneInfo(timezone_name or "UTC")
    except Exception:
        tz = dt.timezone.utc
    local_dt = utc_dt.astimezone(tz)
    offset_hours = (local_dt.utcoffset() or dt.timedelta(0)).total_seconds() / 3600.0

    # Derive reasonable default meridian longitude from timezone offset if not configured.
    lon = float(longitude_deg) if longitude_deg is not None else (offset_hours * 15.0)
    lat = float(latitude_deg) if latitude_deg is not None else 0.0

    # Julian date & days since J2000.0
    unix_days = utc_dt.timestamp() / 86400.0
    jd = unix_days + 2440587.5
    d_j2000 = jd - 2451545.0

    # Solar declination (degrees) & equation of time (minutes)
    g_rad = math.radians((357.529 + 0.98560028 * d_j2000) % 360.0)
    q_deg = (280.459 + 0.98564736 * d_j2000) % 360.0
    lam_rad = math.radians((q_deg + 1.915 * math.sin(g_rad) + 0.020 * math.sin(2.0 * g_rad)) % 360.0)
    eps_rad = math.radians(23.439 - 0.00000036 * d_j2000)
    sin_dec = math.sin(eps_rad) * math.sin(lam_rad)
    dec_rad = math.asin(max(-1.0, min(1.0, sin_dec)))
    dec_deg = math.degrees(dec_rad)

    # Approximate day length & solar elevation at current local time
    lat_rad = math.radians(lat)
    cos_ha = max(-1.0, min(1.0, -math.tan(lat_rad) * math.tan(dec_rad)))
    daylight_hours = round((2.0 * math.degrees(math.acos(cos_ha))) / 15.0, 2)
    solar_noon_local = 12.0 + (offset_hours * 15.0 - lon) / 15.0
    cur_local_h = local_dt.hour + local_dt.minute / 60.0
    hour_angle_rad = math.radians((cur_local_h - solar_noon_local) * 15.0)
    sin_alt = (
        math.sin(lat_rad) * math.sin(dec_rad)
        + math.cos(lat_rad) * math.cos(dec_rad) * math.cos(hour_angle_rad)
    )
    solar_elevation_deg = round(math.degrees(math.asin(max(-1.0, min(1.0, sin_alt)))), 2)

    # Lunar synodic phase (known new moon epoch: 2000-01-06 18:14 UTC -> JD 2451550.2597)
    synodic_month = 29.53058867
    lunar_age_days = (jd - 2451550.2597) % synodic_month
    phase_frac = lunar_age_days / synodic_month
    illumination_pct = round(50.0 * (1.0 - math.cos(2.0 * math.pi * phase_frac)), 1)
    phase_names = (
        "New Moon",
        "Waxing Crescent",
        "First Quarter",
        "Waxing Gibbous",
        "Full Moon",
        "Waning Gibbous",
        "Last Quarter",
        "Waning Crescent",
    )
    phase_name = phase_names[int(((phase_frac + 0.0625) % 1.0) * 8.0) % 8]

    return {
        "measured_at_utc": _format_utc(utc_dt),
        "local_time": local_dt.strftime("%Y-%m-%d %H:%M %Z"),
        "timezone": timezone_name,
        "solar_declination_deg": round(dec_deg, 2),
        "solar_elevation_deg": solar_elevation_deg,
        "approx_daylight_hours": daylight_hours,
        "lunar_age_days": round(lunar_age_days, 2),
        "lunar_phase_name": phase_name,
        "lunar_illumination_pct": illumination_pct,
    }


def run_world_window_activity(
    *,
    timezone_name: str = "UTC",
    latitude_deg: float | None = None,
    longitude_deg: float | None = None,
    http_client: httpx.Client | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Pure-Python solar/lunar ephemeris + Wikimedia On This Day selected events."""
    now_dt = _utc_now(now_utc)
    ephemeris = compute_solar_lunar_ephemeris(
        now_dt,
        timezone_name=timezone_name,
        latitude_deg=latitude_deg,
        longitude_deg=longitude_deg,
    )
    try:
        local_dt = now_dt.astimezone(ZoneInfo(timezone_name or "UTC"))
    except Exception:
        local_dt = now_dt

    on_this_day: list[dict[str, Any]] = []
    wm_url = f"https://api.wikimedia.org/feed/v1/wikipedia/en/onthisday/selected/{local_dt.month:02d}/{local_dt.day:02d}"
    try:
        final_url, status, _ct, raw = ssrf_safe_http_get(
            wm_url,
            headers={"Accept": "application/json"},
            http_client=http_client,
        )
        if status == 200:
            payload = json.loads(raw.decode("utf-8", errors="replace"))
            for ev in (payload.get("selected") or [])[:5]:
                if not isinstance(ev, dict):
                    continue
                pages = ev.get("pages") or []
                first_url = ""
                if pages and isinstance(pages[0], dict):
                    cu = pages[0].get("content_urls") or {}
                    desktop = cu.get("desktop") if isinstance(cu, dict) else {}
                    first_url = str((desktop or {}).get("page") or "")
                on_this_day.append(
                    {
                        "year": ev.get("year"),
                        "text": str(ev.get("text") or "")[:280],
                        "source_url": first_url or final_url,
                    }
                )
    except Exception:
        pass

    return {
        "ok": True,
        "activity": "world_window",
        "ephemeris": ephemeris,
        "on_this_day_count": len(on_this_day),
        "on_this_day": on_this_day,
        "fenced_on_this_day": (
            fence_external_data(
                json.dumps(on_this_day, ensure_ascii=False, indent=2),
                source="world_window:wikimedia_onthisday",
                url=wm_url,
            )
            if on_this_day
            else ""
        ),
    }


def build_mailbox_activity_triage_summary(*, mailbox_dir: str | Path | None = None) -> dict[str, Any]:
    """Read-only Clause 1/4 mailbox summary for Permanence triage (NEVER opens letter bodies!)."""
    from companion.memory.mailbox import list_mailbox_summary

    summary = list_mailbox_summary(mailbox_dir=mailbox_dir)
    # Clause 1 & 4: strictly metadata-only listing; zero preview, zero snippet, zero unread counter.
    return {
        "ok": True,
        "activity": "mailbox",
        "clause_note": (
            "Listing is read-only (existence, sender, optional subject, arrival date only). "
            "No letter body was opened during triage; open only deliberately via `mailbox_open_letter`."
        ),
        "letters": summary.get("letters") or [],
    }


OUTWARD_ACTIVITY_REGISTRY: dict[str, OutwardActivitySpec] = {
    "web_browse": OutwardActivitySpec(
        activity_id="web_browse",
        label="Headed Web Browse",
        description="Read-only exploration via BrowserSessionManager (SSRF + URL allowlist enforced).",
        requires_browser=True,
        requires_vision=False,
        allow_in_permanence=True,
        handler=None,  # wired dynamically with BrowserSessionManager in permanence.py
    ),
    "feed_reading": OutwardActivitySpec(
        activity_id="feed_reading",
        label="Curated RSS/Atom Feeds",
        description="Dedicated XML feed reader with outward-safe seeds, >=3 serendipity slots, Friston yield backoff, & 60d retirement.",
        requires_browser=False,
        requires_vision=False,
        allow_in_permanence=True,
        handler=run_feed_reading_activity,
    ),
    "serial_reading": OutwardActivitySpec(
        activity_id="serial_reading",
        label="Public-Domain Serial Reading",
        description="Read Project Gutenberg / Standard Ebooks / Wikisource texts in ~4000-char cached chunks with archive receipts.",
        requires_browser=False,
        requires_vision=False,
        allow_in_permanence=True,
        handler=run_serial_reading_activity,
    ),
    "mailbox": OutwardActivitySpec(
        activity_id="mailbox",
        label="Peer Mailbox",
        description="Read-only listing + deliberate opening + queued drafting (zero send capability, subject to mailbox.OFF).",
        requires_browser=False,
        requires_vision=False,
        allow_in_permanence=True,
        handler=build_mailbox_activity_triage_summary,
    ),
    "visual_archive": OutwardActivitySpec(
        activity_id="visual_archive",
        label="Museum Visual Archive (Met & AIC)",
        description="Met Museum + Art Institute of Chicago Open Access APIs (vision-gated for image inspection).",
        requires_browser=False,
        requires_vision=True,
        allow_in_permanence=True,
        handler=run_visual_archive_activity,
    ),
    "music_study": OutwardActivitySpec(
        activity_id="music_study",
        label="Music Study (MusicBrainz — Text-Only)",
        description="MusicBrainz metadata & historical study with strict Clause V text-only honesty.",
        requires_browser=False,
        requires_vision=False,
        allow_in_permanence=True,
        handler=run_music_study_activity,
    ),
    "tech_study": OutwardActivitySpec(
        activity_id="tech_study",
        label="Technical Study (arXiv & GitHub)",
        description="Read-only arXiv Atom API & GitHub REST repository exploration.",
        requires_browser=False,
        requires_vision=False,
        allow_in_permanence=True,
        handler=run_tech_study_activity,
    ),
    "world_window": OutwardActivitySpec(
        activity_id="world_window",
        label="World Window (Ephemeris & On This Day)",
        description="Pure-Python solar/lunar ephemeris for configured timezone + Wikimedia On This Day.",
        requires_browser=False,
        requires_vision=False,
        allow_in_permanence=True,
        handler=run_world_window_activity,
    ),
}
