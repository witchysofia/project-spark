"""Isolated tests for Phase 03a: turn_loop taint guard, URL allowlist, A0-3 eviction, A0-1 parity, & A5 fixes."""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.turn_loop import run_turn
from companion.guards.db import (
    create_session,
    create_turn,
    open_locks_db,
    open_turns_db,
    set_suppression_lease,
)
from companion.llm.client import CompletionResult, LLMClient, LLMError, StreamChunk, ToolCall
from companion.llm.errors import ERROR_CONTEXT_EXCEEDED
from companion.memory.library import load_library_block, materialize_starter_library
from companion.memory.promotion import (
    PROPOSE_MEMORY_UPDATE_TOOL_SCHEMA,
    list_drafts,
    make_propose_memory_tool_handler,
)
from companion.memory.shelf import materialize_starter_shelf, parse_emotions_shelf


class _ScriptedParityClient(LLMClient):
    """Records parity kwargs (`history_cache_index`, `prompt_cache_key`, `cache_system`) and replays rounds."""

    def __init__(self, rounds: list[list[StreamChunk] | Exception]) -> None:
        super().__init__()
        self._rounds = list(rounds)
        self.calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        prompt_cache_key: str | None = None,
        history_cache_index: int | None = None,
        cache_system: bool = False,
    ) -> Iterator[StreamChunk]:
        self.calls.append(
            {
                "system_prompt": system_prompt,
                "messages": [dict(m) for m in messages],
                "tools": list(tools) if tools is not None else None,
                "tool_choice": tool_choice,
                "prompt_cache_key": prompt_cache_key,
                "history_cache_index": history_cache_index,
                "cache_system": cache_system,
            }
        )
        nxt = self._rounds.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        yield from nxt

    def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
        return CompletionResult(
            content="neutral",
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=10,
            completion_tokens=2,
        )


def _setup_workspace(tmp_path: Path) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    materialize_starter_shelf(data_dir / "shelf")
    materialize_starter_library(data_dir / "library")
    for sub in (
        "db",
        "drafts",
        "diary",
        "archive",
        "backups",
        "changes",
        "logs",
        "stats",
        "shelf_proposals",
        "objections",
        "suggestions",
    ):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    ws_cfg = tmp_path / "web_search.json"
    ws_cfg.write_text(
        json.dumps(
            {
                "enabled": True,
                "provider": "duckduckgo_html",
                "max_results": 5,
                "timeout_seconds": 5.0,
                "max_calls_per_turn": 2,
                "fetch_enabled": True,
                "max_fetch_calls_per_turn": 5,
                "max_fetch_chars": 6000,
                "allow_guests": False,
            }
        ),
        encoding="utf-8",
    )
    sec_cfg = tmp_path / "security.json"
    sec_cfg.write_text(
        json.dumps(
            {
                "taint_write_policy": "block",
                "url_provenance_allowlist": {"enabled": True, "secondary_max_query_chars": 256},
                "fetch_ssrf": {"max_redirects": 5, "pin_connect_ip": False},
                "unicode_sanitizer": {"anomalous_zero_width_threshold": 3},
                "injection_scanner": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )
    return {
        "data_dir": data_dir,
        "turns_db": data_dir / "db" / "turns.sqlite",
        "locks_db": data_dir / "db" / "locks.sqlite",
        "shelf_dir": data_dir / "shelf",
        "library_dir": data_dir / "library",
        "drafts_dir": data_dir / "drafts",
        "archive_dir": data_dir / "archive",
        "backups_dir": data_dir / "backups",
        "changes_dir": data_dir / "changes",
        "shelf_proposals_dir": data_dir / "shelf_proposals",
        "diary_dir": data_dir / "diary",
        "objections_dir": data_dir / "objections",
        "suggestions_dir": data_dir / "suggestions",
        "logs_dir": data_dir / "logs",
        "stats_dir": data_dir / "stats",
        "changelog_path": data_dir / "changelog.json",
        "web_search_cfg": ws_cfg,
        "security_cfg": sec_cfg,
    }


def _models_cfg(
    *,
    provider: str = "openai_compatible",
    context_window_tokens: int = 128_000,
    send_prompt_cache_key: bool = True,
    instruction_style: str = "standard",
) -> ModelsConfig:
    tier = ModelTierConfig(
        chip_id="cheap",
        provider=provider,
        model="claude-test" if provider == "anthropic" else "deepseek-flash",
        endpoint="https://api.example.test/v1",
        api_key_env="",
        max_tokens=1024,
        context_window_tokens=context_window_tokens,
        send_prompt_cache_key=send_prompt_cache_key,
        instruction_style=instruction_style,
    )
    return ModelsConfig(default_chat_tier="cheap", tiers={"cheap": tier}, background_jobs={})


def _mock_ddg_and_page_http() -> httpx.Client:
    ddg_html = (
        '<div class="result">'
        '<a class="result__a" href="https://example.org/article">Example Article</a>'
        '<a class="result__snippet">Useful public notes about sqlite WAL mode.</a>'
        "</div>"
    )
    page_html = "<html><head><title>Example Article</title></head><body><p>Public content.</p></body></html>"

    def _handler(request: httpx.Request) -> httpx.Response:
        if "duckduckgo.com" in str(request.url):
            return httpx.Response(200, text=ddg_html, headers={"content-type": "text/html"})
        return httpx.Response(200, text=page_html, headers={"content-type": "text/html"})

    return httpx.Client(transport=httpx.MockTransport(_handler))


def test_taint_write_guard_blocks_live_mutations_but_allows_propose_memory_update_to_draft(
    tmp_path: Path,
) -> None:
    """Web-tainted turns hard-block direct live writes while carving out `propose_memory_update`."""
    ws = _setup_workspace(tmp_path)
    con = open_turns_db(ws["turns_db"])
    sess = create_session(con, title="Taint Guard Test", owner_username="host")
    create_turn(
        con,
        session_id=sess["session_id"],
        role="user",
        content="Search for sqlite WAL details and test memory tools.",
        started_at=100.0,
        finished_at=100.0,
    )
    pending = create_turn(
        con,
        session_id=sess["session_id"],
        role="assistant",
        status="pending",
        started_at=101.0,
    )
    con.close()

    before_emotions = parse_emotions_shelf(shelf_dir=ws["shelf_dir"])
    client = _ScriptedParityClient(
        [
            # Round 0: web_search taints the turn and adds https://example.org/article to allowlist.
            [StreamChunk("done", tool_calls=(ToolCall("tc1", "web_search", {"query": "sqlite wal"}),))],
            # Round 1: attempt 3 direct live mutations + 1 read-only list + 1 carved-out propose_memory_update.
            [
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall(
                            "tc2",
                            "update_person_notes",
                            {
                                "operation": "add_claim",
                                "payload": {
                                    "claim": {
                                        "id": "injected-note",
                                        "text": "Injected claim targeting people/host",
                                        "evidence": "READ",
                                    }
                                },
                            },
                        ),
                        ToolCall(
                            "tc3",
                            "update_emotions",
                            {
                                "operation": "upsert_emotion",
                                "label": "hijacked",
                                "description": "Should be blocked",
                                "rationale": "tainted attempt",
                            },
                        ),
                        ToolCall(
                            "tc4",
                            "manage_threads",
                            {
                                "action": "open_thread",
                                "thread_id": "injected-thread",
                                "text": "Should be blocked",
                            },
                        ),
                        ToolCall("tc5", "manage_threads", {"action": "list"}),
                        ToolCall(
                            "tc6",
                            "propose_memory_update",
                            {
                                "target": "data/library/human.json",
                                "operation": "upsert_claim",
                                "payload": {
                                    "claim": {
                                        "id": "web-checked-note",
                                        "text": "Candidate note from web-assisted turn.",
                                        "evidence": "READ",
                                    }
                                },
                                "rationale": "Staged behind the primary host's UI approval click.",
                            },
                        ),
                    ),
                )
            ],
            # Round 2: final reply.
            [
                StreamChunk(
                    "text",
                    "<shadow>Direct writes blocked; staged draft instead.</shadow>"
                    "opened: neutral\nStaged a draft for your review.<emotion>neutral | steady</emotion>",
                ),
                StreamChunk("done", prompt_tokens=200, completion_tokens=30),
            ],
        ]
    )

    extra_handlers = {
        "propose_memory_update": make_propose_memory_tool_handler(
            drafts_dir=ws["drafts_dir"],
            library_dir=ws["library_dir"],
            shelf_dir=ws["shelf_dir"],
        )
    }
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pending["turn_id"],
            tier_id="cheap",
            client=client,
            models_cfg=_models_cfg(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            shelf_proposals_dir=ws["shelf_proposals_dir"],
            diary_dir=ws["diary_dir"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
            logs_dir=ws["logs_dir"],
            stats_dir=ws["stats_dir"],
            changelog_path=ws["changelog_path"],
            web_search_cfg_path=ws["web_search_cfg"],
            web_search_http_client=_mock_ddg_and_page_http(),
            security_cfg_path=ws["security_cfg"],
            extra_tool_schemas=[PROPOSE_MEMORY_UPDATE_TOOL_SCHEMA],
            extra_tool_handlers=extra_handlers,
        )
    )

    # Inspect exact tool results delivered back in Round 2 messages.
    tool_results_by_id = {
        m["tool_call_id"]: json.loads(m["content"])
        for m in client.calls[2]["messages"]
        if m.get("role") == "tool"
    }
    assert tool_results_by_id["tc2"]["status"] == "refused"
    assert tool_results_by_id["tc2"]["error_kind"] == "semantic_refusal"
    assert tool_results_by_id["tc2"]["tainted_turn"] is True
    assert tool_results_by_id["tc3"]["status"] == "refused"
    assert tool_results_by_id["tc4"]["status"] == "refused"
    # Read-only thread list still allowed.
    assert tool_results_by_id["tc5"]["status"] != "refused"
    # Carved-out propose_memory_update staged a tainted draft.
    assert tool_results_by_id["tc6"]["status"] == "drafted"
    assert tool_results_by_id["tc6"]["tainted_turn"] is True
    assert "https://example.org/article" in tool_results_by_id["tc6"]["source_urls"]

    # Zero live mutations occurred on disk.
    assert load_library_block("people/host", library_dir=ws["library_dir"]) is None
    assert parse_emotions_shelf(shelf_dir=ws["shelf_dir"]) == before_emotions
    threads_blk = load_library_block("threads", library_dir=ws["library_dir"])
    assert threads_blk is None or all(c.id != "injected-thread" for c in threads_blk.claims)

    # Persisted draft file on disk carries tainted_turn=True + source_urls.
    drafts = list_drafts(drafts_dir=ws["drafts_dir"], status="pending")
    assert len(drafts) == 1
    assert drafts[0]["tainted_turn"] is True
    assert "https://example.org/article" in drafts[0]["source_urls"]


def test_url_provenance_allowlist_blocks_prior_turn_and_unreviewed_but_allows_current_reviewed_and_search(
    tmp_path: Path,
) -> None:
    """Prior-turn & unreviewed URLs are refused; current prompt, reviewed bookmarks, and same-turn search URLs pass."""
    ws = _setup_workspace(tmp_path)
    (ws["data_dir"] / "bookmarks.json").write_text(
        json.dumps(
            {
                "entries": [
                    {"url": "https://reviewed.example.org/doc", "human_reviewed": True},
                    {"url": "https://unreviewed.example.org/doc", "human_reviewed": False},
                ]
            }
        ),
        encoding="utf-8",
    )

    con = open_turns_db(ws["turns_db"])
    sess = create_session(con, title="URL Allowlist Test", owner_username="host")
    # Prior turn containing a URL that MUST NOT be seeded into the current turn's allowlist!
    create_turn(
        con,
        session_id=sess["session_id"],
        role="user",
        content="Earlier turn mentioned https://prior-turn.example.org/old",
        started_at=10.0,
        finished_at=10.0,
    )
    create_turn(
        con,
        session_id=sess["session_id"],
        role="assistant",
        content="Noted.",
        started_at=11.0,
        finished_at=11.0,
    )
    # Current turn containing one fresh direct URL.
    create_turn(
        con,
        session_id=sess["session_id"],
        role="user",
        content="Please check https://current.example.org/now and search.",
        started_at=20.0,
        finished_at=20.0,
    )
    pending = create_turn(
        con,
        session_id=sess["session_id"],
        role="assistant",
        status="pending",
        started_at=21.0,
    )
    con.close()

    client = _ScriptedParityClient(
        [
            [
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall("f_prior", "fetch_webpage", {"url": "https://prior-turn.example.org/old"}),
                        ToolCall("f_unrev", "fetch_webpage", {"url": "https://unreviewed.example.org/doc"}),
                        ToolCall("f_curr", "fetch_webpage", {"url": "https://current.example.org/now"}),
                        ToolCall("f_rev", "fetch_webpage", {"url": "https://reviewed.example.org/doc"}),
                        ToolCall("s1", "web_search", {"query": "sqlite"}),
                    ),
                )
            ],
            [
                StreamChunk(
                    "done",
                    tool_calls=(
                        ToolCall("f_search", "fetch_webpage", {"url": "https://example.org/article"}),
                    ),
                )
            ],
            [
                StreamChunk(
                    "text",
                    "<shadow>Checked allowlist.</shadow>opened: neutral\nDone.<emotion>neutral | ok</emotion>",
                ),
                StreamChunk("done"),
            ],
        ]
    )

    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pending["turn_id"],
            tier_id="cheap",
            client=client,
            models_cfg=_models_cfg(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            shelf_proposals_dir=ws["shelf_proposals_dir"],
            diary_dir=ws["diary_dir"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
            logs_dir=ws["logs_dir"],
            stats_dir=ws["stats_dir"],
            changelog_path=ws["changelog_path"],
            web_search_cfg_path=ws["web_search_cfg"],
            web_search_http_client=_mock_ddg_and_page_http(),
            security_cfg_path=ws["security_cfg"],
        )
    )

    res_map = {
        m["tool_call_id"]: json.loads(m["content"])
        for m in client.calls[2]["messages"]
        if m.get("role") == "tool"
    }
    assert res_map["f_prior"]["status"] == "refused"
    assert res_map["f_unrev"]["status"] == "refused"
    assert res_map["f_curr"]["ok"] is True
    assert res_map["f_rev"]["ok"] is True
    assert res_map["f_search"]["ok"] is True


def test_stepped_eviction_parity_passthrough_and_round0_overflow_shrink_retry(
    tmp_path: Path,
) -> None:
    """Verifies A0-3 stepped eviction (no summarization), A0-1 parity kwargs + block replay, and 1-shot overflow retry."""
    ws = _setup_workspace(tmp_path)
    con = open_turns_db(ws["turns_db"])
    sess = create_session(con, title="Long Session Eviction", owner_username="host")
    # Insert 36 completed prior messages (18 user/assistant exchanges -> floor stays 0 under 30..39 window).
    for i in range(18):
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            content=f"User msg {i}",
            started_at=float(i * 2 + 1),
            finished_at=float(i * 2 + 1),
        )
        create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            content=f"Assistant msg {i}",
            shadow_note=f"Note {i}",
            emotion="neutral",
            emotion_source="inline",
            opened_emotion="neutral",
            started_at=float(i * 2 + 2),
            finished_at=float(i * 2 + 2),
        )
    # Incoming user message (37th done row -> prior_done_rows has 36 rows -> floor=0, all 36 kept!).
    create_turn(
        con,
        session_id=sess["session_id"],
        role="user",
        content="Incoming turn 19.",
        started_at=1000.0,
        finished_at=1000.0,
    )
    pending = create_turn(
        con,
        session_id=sess["session_id"],
        role="assistant",
        status="pending",
        started_at=1001.0,
    )
    con.close()

    anthropic_blocks = (
        {"type": "thinking", "thinking": "Checking block.", "signature": "sig_abc"},
        {"type": "tool_use", "id": "tu_1", "name": "load_block", "input": {"block_id": "interests"}},
    )
    client = _ScriptedParityClient(
        [
            # First round-0 attempt triggers ERROR_CONTEXT_EXCEEDED -> 1-shot whole-turn shrink!
            LLMError("prompt is too long", category=ERROR_CONTEXT_EXCEEDED, status_code=400),
            # Retry round-0 succeeds with signed Anthropic thinking + tool_use block.
            [
                StreamChunk(
                    "done",
                    tool_calls=(ToolCall("tu_1", "load_block", {"block_id": "interests"}),),
                    raw_assistant_blocks=anthropic_blocks,
                )
            ],
            # Round-1 finishes cleanly.
            [
                StreamChunk(
                    "text",
                    "<shadow>Recovered after shrink.</shadow>opened: neutral\nAll set.<emotion>neutral | calm</emotion>",
                ),
                StreamChunk("done", prompt_tokens=300, completion_tokens=20),
            ],
        ]
    )

    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pending["turn_id"],
            tier_id="cheap",
            client=client,
            models_cfg=_models_cfg(
                provider="anthropic",
                send_prompt_cache_key=True,
                instruction_style="anthropic",
            ),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            drafts_dir=ws["drafts_dir"],
            archive_dir=ws["archive_dir"],
            backups_dir=ws["backups_dir"],
            changes_dir=ws["changes_dir"],
            shelf_proposals_dir=ws["shelf_proposals_dir"],
            diary_dir=ws["diary_dir"],
            objections_dir=ws["objections_dir"],
            suggestions_dir=ws["suggestions_dir"],
            logs_dir=ws["logs_dir"],
            stats_dir=ws["stats_dir"],
            changelog_path=ws["changelog_path"],
            security_cfg_path=ws["security_cfg"],
        )
    )

    assert len(client.calls) == 3
    # Before overflow shrink: all 36 prior messages kept (stepped window 30..39) + 1 incoming = 37.
    assert len(client.calls[0]["messages"]) == 37
    assert client.calls[0]["history_cache_index"] == 35
    assert client.calls[0]["cache_system"] is True
    assert client.calls[0]["prompt_cache_key"] == f"project-spark:{sess['session_id']}"
    assert "<shelf_file name=" in client.calls[0]["system_prompt"]

    # After 1-shot shrink: dropped oldest half of whole turn groups (18 messages dropped -> 18 + 1 = 19).
    assert len(client.calls[1]["messages"]) == 19
    assert client.calls[1]["history_cache_index"] == 17
    assert client.calls[1]["messages"][0]["content"] == "User msg 9"

    # Round-1 replays raw_assistant_blocks verbatim onto the assistant tool message!
    replayed_asst = [
        m for m in client.calls[2]["messages"] if m.get("role") == "assistant" and m.get("raw_assistant_blocks")
    ]
    assert len(replayed_asst) == 1
    assert replayed_asst[0]["raw_assistant_blocks"] == list(anthropic_blocks)


def test_a5_infer_data_dir_and_active_suppressions_in_block3_inventory(tmp_path: Path) -> None:
    """`data/db/turns.sqlite` resolves sibling dirs under `data/`, and Block 3 shows active suppressions (0 when empty)."""
    ws = _setup_workspace(tmp_path)
    t_now = dt.datetime(2026, 11, 28, 12, 0, 0, tzinfo=dt.timezone.utc)

    con = open_turns_db(ws["turns_db"])
    sess = create_session(con, title="A5 Inventory Test", owner_username="host")
    create_turn(con, session_id=sess["session_id"], role="user", content="Ping 1", started_at=10.0, finished_at=10.0)
    t1 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending", started_at=11.0)
    con.close()

    # Pass ONLY turns_db_path & locks_db_path (leaving stats_dir/logs_dir=None) to prove infer_data_dir_from_turns_db!
    c1 = _ScriptedParityClient(
        [
            [
                StreamChunk("text", "<shadow>Ok.</shadow>opened: neutral\nPong 1.<emotion>neutral | ok</emotion>"),
                StreamChunk("done", prompt_tokens=100, completion_tokens=10),
            ]
        ]
    )
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=t1["turn_id"],
            tier_id="cheap",
            client=c1,
            models_cfg=_models_cfg(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            security_cfg_path=ws["security_cfg"],
            now_fn=lambda: t_now,
        )
    )
    # Must write telemetry under data/stats/ (NOT data/db/stats/) and emit 0 suppression lines when empty.
    assert (ws["data_dir"] / "stats" / "cache_telemetry.jsonl").is_file()
    assert not (ws["data_dir"] / "db" / "stats").exists()
    assert "active_suppressions:" not in c1.calls[0]["messages"][-1]["content"]

    # Arm an active operational suppression lease -> must appear as 1 line in Block 3 [RUNTIME INVENTORY].
    lcon = open_locks_db(ws["locks_db"])
    set_suppression_lease(
        lcon,
        "provider:cheap",
        duration_s=300.0,
        reason="http_429_rate_limit",
        source_layer="pulse_backoff",
        mode="backoff",
        now=t_now.timestamp(),
    )
    lcon.close()

    con = open_turns_db(ws["turns_db"])
    create_turn(con, session_id=sess["session_id"], role="user", content="Ping 2", started_at=20.0, finished_at=20.0)
    t2 = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending", started_at=21.0)
    con.close()

    c2 = _ScriptedParityClient(
        [
            [
                StreamChunk("text", "<shadow>Ok.</shadow>opened: neutral\nPong 2.<emotion>neutral | ok</emotion>"),
                StreamChunk("done", prompt_tokens=120, completion_tokens=10),
            ]
        ]
    )
    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=t2["turn_id"],
            tier_id="cheap",
            client=c2,
            models_cfg=_models_cfg(),
            turns_db_path=ws["turns_db"],
            locks_db_path=ws["locks_db"],
            shelf_dir=ws["shelf_dir"],
            library_dir=ws["library_dir"],
            security_cfg_path=ws["security_cfg"],
            now_fn=lambda: t_now + dt.timedelta(seconds=30),
        )
    )
    block3_msg = c2.calls[0]["messages"][-1]["content"]
    assert "active_suppressions: provider:cheap(backoff,http_429_rate_limit,270s)" in block3_msg
