"""Tests for Permanence P4: SSRF-safe RSS discovery & per-entity feed subscriptions."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import httpx

from companion.memory.library import materialize_starter_library
from companion.tools.outward_activities import (
    MAX_RESIDENT_FEED_SUBSCRIPTIONS,
    discover_rss_feeds,
    make_manage_rss_subscriptions_tool_handler,
    run_feed_reading_activity,
    subscribe_rss_feed,
    unsubscribe_rss_feed,
)


def _mock_client(handler_fn: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler_fn), follow_redirects=False)


_GOOD_RSS = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    "<rss version='2.0'><channel><title>Alchemical Notes</title>"
    "<item><title>Post One</title><link>https://blog.example.org/1</link><description>Body 1</description></item>"
    "<item><title>Post Two</title><link>https://blog.example.org/2</link><description>Body 2</description></item>"
    "</channel></rss>"
)
_EMPTY_RSS = '<?xml version="1.0"?><rss version="2.0"><channel><title>Empty</title></channel></rss>'
_HTML_WITH_LINK = (
    "<!DOCTYPE html><html><head>"
    '<link rel="alternate" type="application/rss+xml" title="Alchemical RSS" href="/rss.xml">'
    "</head><body>Welcome</body></html>"
)
_HTML_NO_FEED = "<!DOCTYPE html><html><body>No feed here.</body></html>"


def test_discover_rss_feeds_html_alternate_and_ssrf_block() -> None:
    def _transport(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        if u == "https://blog.example.org/":
            return httpx.Response(200, text=_HTML_WITH_LINK, headers={"content-type": "text/html"})
        if u == "https://blog.example.org/rss.xml":
            return httpx.Response(200, text=_GOOD_RSS, headers={"content-type": "application/rss+xml"})
        return httpx.Response(404, text="missing", headers={"content-type": "text/html"})

    with _mock_client(_transport) as client:
        res = discover_rss_feeds(query_or_url="https://blog.example.org/", http_client=client)
        assert res["ok"] is True
        assert res["count"] == 1
        assert res["feeds"][0]["feed_url"] == "https://blog.example.org/rss.xml"
        assert res["feeds"][0]["item_count"] == 2
        assert res["feeds"][0]["title"] == "Alchemical Notes"

        blocked = discover_rss_feeds(query_or_url="http://127.0.0.1/feed.xml", http_client=client)
        assert blocked["ok"] is False


def test_subscribe_fail_closed_cap_merge_and_house_mute(tmp_path: Path) -> None:
    sub_path = tmp_path / "feed_subscriptions.json"
    house_cfg = tmp_path / "curated_feeds.json"
    house_cfg.write_text(
        json.dumps(
            {
                "dead_feed_retire_after_days": 60,
                "feeds": [
                    {
                        "id": "house_one",
                        "name": "House One",
                        "url": "https://house.example.org/feed.xml",
                        "enabled": True,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    def _transport(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        if u.endswith("/html-only"):
            return httpx.Response(200, text=_HTML_NO_FEED, headers={"content-type": "text/html"})
        if u.endswith("/empty.xml"):
            return httpx.Response(200, text=_EMPTY_RSS, headers={"content-type": "application/rss+xml"})
        if u.endswith("/feed.xml") or "/sub-" in u:
            return httpx.Response(200, text=_GOOD_RSS, headers={"content-type": "application/rss+xml"})
        return httpx.Response(404, text="nope", headers={"content-type": "text/html"})

    now = dt.datetime(2026, 12, 13, 14, 0, tzinfo=dt.timezone.utc)
    with _mock_client(_transport) as client:
        # Fail-closed on HTML, 0-item XML, and private IP
        bad_html = subscribe_rss_feed(
            feed_url="https://blog.example.org/html-only",
            feed_subscriptions_path=sub_path,
            http_client=client,
            now_utc=now,
        )
        assert bad_html["ok"] is False and bad_html["status"] == "refused"

        bad_empty = subscribe_rss_feed(
            feed_url="https://blog.example.org/empty.xml",
            feed_subscriptions_path=sub_path,
            http_client=client,
            now_utc=now,
        )
        assert bad_empty["ok"] is False and bad_empty["status"] == "refused"

        bad_ip = subscribe_rss_feed(
            feed_url="http://10.0.0.5/rss.xml",
            feed_subscriptions_path=sub_path,
            http_client=client,
            now_utc=now,
        )
        assert bad_ip["ok"] is False and bad_ip["status"] == "refused"

        # Valid subscribe succeeds and merges into run_feed_reading_activity
        ok_sub = subscribe_rss_feed(
            feed_url="https://blog.example.org/sub-alpha.xml",
            title="Alpha Blog",
            tags=["alchemy"],
            feed_subscriptions_path=sub_path,
            http_client=client,
            now_utc=now,
        )
        assert ok_sub["ok"] is True and ok_sub["status"] == "subscribed"
        sub_id = ok_sub["subscription"]["id"]

        # Mute the house feed per-entity (without editing house curated_feeds.json!)
        muted = unsubscribe_rss_feed(
            feed_id_or_url="house_one",
            reason="Too noisy",
            feed_subscriptions_path=sub_path,
            feeds_cfg_path=house_cfg,
        )
        assert muted["ok"] is True and muted["status"] == "muted_house_feed"

        lib = materialize_starter_library(tmp_path / "library")
        reading = run_feed_reading_activity(
            feeds_cfg_path=house_cfg,
            feed_subscriptions_path=sub_path,
            library_dir=lib,
            cache_dir=tmp_path / "cache",
            http_client=client,
            now_utc=now,
        )
        assert reading["ok"] is True
        feed_ids_seen = {it["feed_id"] for it in reading["items"]}
        assert sub_id in feed_ids_seen
        assert "house_one" not in feed_ids_seen

        # Tool handler unsubscribe removes resident subscription cleanly
        handler = make_manage_rss_subscriptions_tool_handler(
            feed_subscriptions_path=sub_path,
            feeds_cfg_path=house_cfg,
            http_client=client,
            now_fn=lambda: now,
        )
        unsub = handler({"action": "unsubscribe", "feed_id_or_url": sub_id})
        assert unsub["ok"] is True and unsub["status"] == "unsubscribed"

        # Cap enforcement (20)
        for i in range(MAX_RESIDENT_FEED_SUBSCRIPTIONS):
            r = subscribe_rss_feed(
                feed_url=f"https://blog.example.org/sub-{i}.xml",
                feed_subscriptions_path=sub_path,
                http_client=client,
                now_utc=now,
            )
            assert r["ok"] is True
        over = subscribe_rss_feed(
            feed_url="https://blog.example.org/sub-overflow.xml",
            feed_subscriptions_path=sub_path,
            http_client=client,
            now_utc=now,
        )
        assert over["ok"] is False and over["status"] == "refused"
