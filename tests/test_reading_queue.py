"""Tests for Permanence P2: Persistent Read-Later Queue & multi-cycle cursor continuation."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.permanence import run_permanence_cycle
from companion.llm.client import CompletionResult, ToolCall
from companion.memory.library import materialize_starter_library
from companion.memory.reading_queue import (
    MAX_READING_QUEUE_ITEMS,
    enqueue_reading_item,
    list_active_reading_queue,
    make_manage_reading_queue_tool_handler,
    mark_reading_queue_done,
    remove_reading_queue_item,
    update_reading_cursor,
)
from companion.memory.shelf import materialize_starter_shelf
from companion.security.untrusted import UrlProvenanceAllowlist


def test_reading_queue_crud_dedupe_ssrf_and_cap(tmp_path: Path) -> None:
    qpath = tmp_path / "reading_queue.json"
    now = dt.datetime(2026, 12, 13, 12, 0, tzinfo=dt.timezone.utc)

    # SSRF refusal on loopback/private IP
    with pytest.raises((ValueError, PermissionError)):
        enqueue_reading_item(
            url="http://127.0.0.1:8000/secret",
            title="Bad",
            reading_queue_path=qpath,
            now_utc=now,
        )

    # Enqueue + dedupe by normalized URL
    r1 = enqueue_reading_item(
        url="https://arxiv.org/html/2501.00001v1/",
        title="Paper One",
        note="Read section 2 later",
        reading_queue_path=qpath,
        now_utc=now,
    )
    assert r1["ok"] is True and r1["status"] == "enqueued"
    iid = r1["item"]["item_id"]

    dup = enqueue_reading_item(
        url="https://ARXIV.ORG/html/2501.00001v1",
        note="Updated note",
        reading_queue_path=qpath,
        now_utc=now,
    )
    assert dup["ok"] is True and dup["status"] == "already_queued"
    assert dup["item"]["item_id"] == iid
    assert dup["item"]["note"] == "Updated note"

    # Cursor continuation updates status to in_progress
    u = update_reading_cursor(
        item_id=iid,
        cursor_offset=6000,
        total_chars=18500,
        reading_queue_path=qpath,
        now_utc=now + dt.timedelta(hours=1),
    )
    assert u["ok"] is True
    assert u["item"]["status"] == "in_progress"
    assert u["item"]["cursor_offset"] == 6000
    assert u["item"]["total_chars"] == 18500

    # Mark done + remove
    d = mark_reading_queue_done(item_id=iid, reading_queue_path=qpath, now_utc=now)
    assert d["ok"] is True and d["item"]["status"] == "done"
    assert list_active_reading_queue(reading_queue_path=qpath) == []

    # Fill to cap (25), 26th refused
    ids: list[str] = []
    for idx in range(MAX_READING_QUEUE_ITEMS):
        res = enqueue_reading_item(
            url=f"https://example.org/paper-{idx}",
            title=f"Paper {idx}",
            reading_queue_path=qpath,
            now_utc=now,
        )
        assert res["ok"] is True
        ids.append(res["item"]["item_id"])

    over = enqueue_reading_item(
        url="https://example.org/paper-overflow",
        title="Too Many",
        reading_queue_path=qpath,
        now_utc=now,
    )
    assert over["ok"] is False and over["status"] == "refused"

    # Removing one opens a slot again
    rem = remove_reading_queue_item(item_id=ids[0], reading_queue_path=qpath)
    assert rem["ok"] is True
    after = enqueue_reading_item(
        url="https://example.org/paper-overflow",
        title="Now Fits",
        reading_queue_path=qpath,
        now_utc=now,
    )
    assert after["ok"] is True


def test_reading_queue_tool_handler_seeds_allowlist_and_surfaces_in_permanence(tmp_path: Path) -> None:
    allowlist = UrlProvenanceAllowlist()
    handler = make_manage_reading_queue_tool_handler(
        data_dir=tmp_path,
        url_allowlist=allowlist,
    )
    enq = handler(
        {
            "action": "enqueue",
            "url": "https://example.org/long-essay",
            "title": "Long Essay",
            "cursor_offset": 4000,
            "total_chars": 12000,
        }
    )
    assert enq["ok"] is True
    assert allowlist.check_url("https://example.org/long-essay")[0] is True

    # Now verify Permanence surfaces the queue block and allows cursor updates across cycles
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

    seen_prompts: list[str] = []
    iid = enq["item"]["item_id"]

    class _LLM:
        def __init__(self) -> None:
            self.step = 0

        def complete(
            self, _tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None
        ) -> CompletionResult:
            self.step += 1
            if self.step == 1:
                seen_prompts.append(messages[0]["content"])
                return CompletionResult(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="q1",
                            name="manage_reading_queue",
                            arguments={
                                "action": "update_cursor",
                                "item_id": iid,
                                "cursor_offset": 8500,
                                "total_chars": 12000,
                            },
                        ),
                    ),
                    chip_id="cheap",
                    model="test-cheap",
                    endpoint="http://localhost:1",
                    prompt_tokens=10,
                    completion_tokens=10,
                    finish_reason="tool_calls",
                )
            return CompletionResult(
                content='{"decision": "silence", "activity": "web_browse", "skip_reason": "Saved cursor."}',
                tool_calls=(),
                chip_id="cheap",
                model="test-cheap",
                endpoint="http://localhost:1",
                prompt_tokens=10,
                completion_tokens=10,
                finish_reason="stop",
            )

    res = run_permanence_cycle(
        trigger="pulse",
        client=_LLM(),
        models_cfg=models_cfg,
        turns_db_path=tmp_path / "db" / "turns.sqlite",
        locks_db_path=tmp_path / "db" / "locks.sqlite",
        shelf_dir=shelf,
        library_dir=lib,
        reading_queue_path=tmp_path / "reading_queue.json",
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
        logs_dir=tmp_path / "logs",
        companion_cfg_path=comp_cfg,
        now_fn=lambda: dt.datetime(2026, 12, 13, 14, 0, tzinfo=dt.timezone.utc),
    )
    assert res.ran is True
    assert "READING QUEUE" in seen_prompts[0]
    assert "offset=4000/12000" in seen_prompts[0]
    updated = list_active_reading_queue(reading_queue_path=tmp_path / "reading_queue.json")
    assert updated[0]["cursor_offset"] == 8500
