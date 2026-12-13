"""Tests for Permanence P1: arXiv full-text HTML upgrade, paginated fetch_webpage, and 7 tool rounds."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import httpx

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.permanence import MAX_PERMANENCE_TOOL_ROUNDS, run_permanence_cycle
from companion.llm.client import CompletionResult, ToolCall
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.security.untrusted import UrlProvenanceAllowlist
from companion.tools.outward_activities import extract_arxiv_id, run_tech_study_activity
from companion.tools.web_search import WebSearchConfig, fetch_webpage


def _mock_client(handler_fn: Any) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler_fn), follow_redirects=False)


def _ws_cfg() -> WebSearchConfig:
    return WebSearchConfig(
        enabled=True,
        provider="duckduckgo_html",
        max_results=5,
        timeout_seconds=5.0,
        max_calls_per_turn=3,
        fetch_enabled=True,
        max_fetch_calls_per_turn=4,
        max_fetch_chars=1200,
        allow_guests=False,
        allow_permanent_users=True,
    )


def test_extract_arxiv_id_and_tech_study_attaches_fulltext_urls() -> None:
    assert extract_arxiv_id("http://arxiv.org/abs/2501.01234v2") == "2501.01234v2"
    assert extract_arxiv_id("https://arxiv.org/pdf/hep-th/9901001.pdf") == "hep-th/9901001"
    assert extract_arxiv_id("https://example.org/abs/1234") is None

    atom_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom">'
        "<entry>"
        "<id>http://arxiv.org/abs/2501.01234v1</id>"
        "<title>Mechanistic Memory Routing</title>"
        "<summary>Abstract about routing.</summary>"
        '<link href="http://arxiv.org/abs/2501.01234v1" rel="alternate" type="text/html"/>'
        "</entry></feed>"
    )
    with _mock_client(
        lambda _req: httpx.Response(200, text=atom_xml, headers={"content-type": "application/atom+xml"})
    ) as client:
        res = run_tech_study_activity(query="memory routing", source="arxiv", http_client=client)

    assert res["ok"] is True
    assert len(res["items"]) == 1
    item = res["items"][0]
    assert item["arxiv_id"] == "2501.01234v1"
    assert item["abs_url"] == "https://arxiv.org/abs/2501.01234v1"
    assert item["html_url"] == "https://arxiv.org/html/2501.01234v1"
    assert item["ar5iv_url"] == "https://ar5iv.labs.arxiv.org/html/2501.01234v1"


def test_fetch_webpage_arxiv_html_upgrade_fallback_and_offset_pagination(tmp_path: Path) -> None:
    long_body = ("Section 1: " + ("attention head routing dynamics " * 40) + "\n\n") * 3
    html_doc = f"<html><head><title>Paper Full Text</title></head><body><article>{long_body}</article></body></html>"
    abs_doc = "<html><head><title>Abstract Page</title></head><body><p>Short abstract only.</p></body></html>"

    # Case 1: /abs/ upgrades to /html/ and paginates with offset
    def _transport_html(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        if u == "https://arxiv.org/html/2501.01234v1":
            return httpx.Response(200, text=html_doc, headers={"content-type": "text/html"})
        return httpx.Response(404, text="not found", headers={"content-type": "text/html"})

    allowlist = UrlProvenanceAllowlist()
    allowlist.add_urls(["https://arxiv.org/abs/2501.01234v1"])
    with _mock_client(_transport_html) as client:
        p1 = fetch_webpage(
            "https://arxiv.org/abs/2501.01234v1",
            cfg=_ws_cfg(),
            http_client=client,
            max_chars=600,
            offset=0,
            allowlist=allowlist,
            cache_dir=tmp_path / "cache",
        )
        assert p1["ok"] is True
        assert p1["full_text_source"] == "arxiv_html"
        assert p1["final_url"] == "https://arxiv.org/html/2501.01234v1"
        assert p1["offset"] == 0
        assert p1["has_more"] is True
        assert p1["next_offset"] == 600
        assert p1["returned_chars"] == 600

        p2 = fetch_webpage(
            "https://arxiv.org/abs/2501.01234v1",
            cfg=_ws_cfg(),
            http_client=client,
            max_chars=600,
            offset=p1["next_offset"],
            allowlist=allowlist,
            cache_dir=tmp_path / "cache",
        )
        assert p2["ok"] is True
        assert p2["offset"] == 600
        assert p2["returned_chars"] > 0

    # Case 2: /html/ 404s -> falls back to ar5iv_html
    def _transport_ar5iv(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        if u == "https://ar5iv.labs.arxiv.org/html/2501.01234v1":
            return httpx.Response(200, text=html_doc, headers={"content-type": "text/html"})
        return httpx.Response(404, text="missing", headers={"content-type": "text/html"})

    with _mock_client(_transport_ar5iv) as client:
        pa = fetch_webpage(
            "https://arxiv.org/abs/2501.01234v1",
            cfg=_ws_cfg(),
            http_client=client,
            allowlist=allowlist,
        )
        assert pa["ok"] is True
        assert pa["full_text_source"] == "ar5iv_html"
        assert pa["final_url"] == "https://ar5iv.labs.arxiv.org/html/2501.01234v1"

    # Case 3: both HTML sources 404 -> falls back cleanly to abstract_only
    def _transport_abs_only(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        if u == "https://arxiv.org/abs/2501.01234v1":
            return httpx.Response(200, text=abs_doc, headers={"content-type": "text/html"})
        return httpx.Response(404, text="missing", headers={"content-type": "text/html"})

    with _mock_client(_transport_abs_only) as client:
        pb = fetch_webpage(
            "https://arxiv.org/abs/2501.01234v1",
            cfg=_ws_cfg(),
            http_client=client,
            allowlist=allowlist,
        )
        assert pb["ok"] is True
        assert pb["full_text_source"] == "abstract_only"
        assert pb["final_url"] == "https://arxiv.org/abs/2501.01234v1"


def test_permanence_mounts_fetch_webpage_and_reads_arxiv_fulltext(tmp_path: Path) -> None:
    assert MAX_PERMANENCE_TOOL_ROUNDS == 7
    shelf = materialize_starter_shelf(tmp_path / "shelf")
    lib = materialize_starter_library(tmp_path / "library")
    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps(
            {
                "name": "Companion",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "host",
                "primary_display_name": "Host",
            }
        ),
        encoding="utf-8",
    )
    ws_cfg_path = tmp_path / "web_search.json"
    ws_cfg_path.write_text(
        json.dumps({"enabled": True, "provider": "duckduckgo_html", "fetch_enabled": True}),
        encoding="utf-8",
    )
    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="test-cheap",
        endpoint="http://localhost:1",
        api_key_env="",
        max_tokens=1024,
        temperature=0.5,
    )
    models_cfg = ModelsConfig(
        default_chat_tier="cheap",
        background_jobs={"self_reflection": "cheap"},
        tiers={"cheap": tier},
    )

    atom_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>'
        '<feed xmlns="http://www.w3.org/2005/Atom">'
        "<entry>"
        "<id>http://arxiv.org/abs/2502.99999v1</id>"
        "<title>Deep Paper</title>"
        "<summary>Brief abstract.</summary>"
        '<link href="http://arxiv.org/abs/2502.99999v1" rel="alternate" type="text/html"/>'
        "</entry></feed>"
    )
    full_html = (
        "<html><head><title>Deep Paper</title></head><body><main>"
        + ("Full experimental methodology and empirical findings. " * 25)
        + "</main></body></html>"
    )

    def _transport(req: httpx.Request) -> httpx.Response:
        u = str(req.url)
        if "export.arxiv.org" in u:
            return httpx.Response(200, text=atom_xml, headers={"content-type": "application/atom+xml"})
        if u == "https://arxiv.org/html/2502.99999v1":
            return httpx.Response(200, text=full_html, headers={"content-type": "text/html"})
        return httpx.Response(404, text="nope", headers={"content-type": "text/html"})

    mounted_names: list[set[str]] = []
    tool_outputs: list[dict[str, Any]] = []

    class _LLM:
        def __init__(self) -> None:
            self.step = 0

        def complete(
            self, _tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None
        ) -> CompletionResult:
            self.step += 1
            if tools:
                mounted_names.append({t["name"] for t in tools})
            for m in messages:
                if m.get("role") == "tool" and m.get("name") == "fetch_webpage":
                    tool_outputs.append(json.loads(m["content"]))
            if self.step == 1:
                return CompletionResult(
                    content="",
                    tool_calls=(
                        ToolCall(id="t1", name="outward_tech_study", arguments={"query": "deep paper", "source": "arxiv"}),
                    ),
                    chip_id="cheap",
                    model="test-cheap",
                    endpoint="http://localhost:1",
                    prompt_tokens=10,
                    completion_tokens=10,
                    finish_reason="tool_calls",
                )
            if self.step == 2:
                return CompletionResult(
                    content="",
                    tool_calls=(
                        ToolCall(id="t2", name="fetch_webpage", arguments={"url": "https://arxiv.org/html/2502.99999v1"}),
                    ),
                    chip_id="cheap",
                    model="test-cheap",
                    endpoint="http://localhost:1",
                    prompt_tokens=10,
                    completion_tokens=10,
                    finish_reason="tool_calls",
                )
            return CompletionResult(
                content='{"decision": "silence", "activity": "tech_study", "skip_reason": "Read full HTML."}',
                tool_calls=(),
                chip_id="cheap",
                model="test-cheap",
                endpoint="http://localhost:1",
                prompt_tokens=10,
                completion_tokens=10,
                finish_reason="stop",
            )

    with _mock_client(_transport) as client:
        res = run_permanence_cycle(
            trigger="pulse",
            client=_LLM(),
            models_cfg=models_cfg,
            turns_db_path=tmp_path / "db" / "turns.sqlite",
            locks_db_path=tmp_path / "db" / "locks.sqlite",
            shelf_dir=shelf,
            library_dir=lib,
            web_search_cfg_path=ws_cfg_path,
            http_client=client,
            stats_dir=tmp_path / "stats",
            switches_dir=tmp_path / "switches",
            logs_dir=tmp_path / "logs",
            companion_cfg_path=comp_cfg,
            now_fn=lambda: dt.datetime(2026, 12, 12, 14, 0, tzinfo=dt.timezone.utc),
        )

    assert res.ran is True
    assert "fetch_webpage" in mounted_names[0]
    assert len(tool_outputs) >= 1
    assert tool_outputs[-1]["ok"] is True
    assert "Full experimental methodology" in tool_outputs[-1]["content"]
