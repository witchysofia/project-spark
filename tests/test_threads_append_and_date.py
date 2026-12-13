"""Regression tests for `sug_545cb1fa50ac`: `append_thread` + preserve `date` on `touch_thread`."""

from __future__ import annotations

import datetime as dt
from pathlib import Path

import pytest

from companion.auth import SpeakerIdentity
from companion.engine.tool_ergonomics import annotate_tool_result
from companion.guards.engine_policy import validate_write_sink_payload
from companion.memory.library import load_library_block, materialize_starter_library
from companion.memory.promotion import MAX_ACTIVE_THREADS
from companion.memory.threads import (
    MANAGE_THREADS_TOOL_SCHEMA,
    append_thread,
    make_manage_threads_tool_handler,
    open_thread,
    touch_thread,
)


def _setup_dirs(tmp_path: Path) -> dict[str, Path]:
    lib_dir = materialize_starter_library(tmp_path / "library")
    return {
        "library_dir": lib_dir,
        "archive_dir": tmp_path / "archive",
        "backups_dir": tmp_path / "backups",
        "changes_dir": tmp_path / "changes",
    }


def test_append_thread_concatenates_preserves_date_and_returns_audit_receipt(tmp_path: Path) -> None:
    dirs = _setup_dirs(tmp_path)
    open_dt = dt.datetime(2026, 12, 1, 14, 0, tzinfo=dt.timezone.utc)
    open_thread(
        thread_id="living-room-design",
        text="First paragraph of the design.",
        user="sofia",
        evidence="MEASURED",
        date="2026-12-01",
        source_refs=["session:s1/turn:t1"],
        now_utc=open_dt,
        **dirs,
    )

    later_dt = dt.datetime(2026, 12, 13, 1, 30, tzinfo=dt.timezone.utc)
    receipt = append_thread(
        thread_id="living-room-design",
        text="Second paragraph added later.",
        source_refs=["session:s2/turn:t9"],
        now_utc=later_dt,
        **dirs,
    )

    assert receipt["appended"] is True
    assert receipt["thread_id"] == "living-room-design"
    assert receipt["previous_date"] == "2026-12-01"
    assert receipt["date"] == "2026-12-01"
    assert receipt["previous_text_length"] == len("First paragraph of the design.")
    expected_text = "First paragraph of the design.\n\nSecond paragraph added later."
    assert receipt["text_length"] == len(expected_text)

    blk = load_library_block("threads", library_dir=dirs["library_dir"])
    assert blk is not None
    claim = next(c for c in blk.claims if c.id == "living-room-design")
    assert claim.text == expected_text
    assert claim.date == "2026-12-01"
    assert claim.evidence == "MEASURED"
    assert claim.user == "sofia"
    assert list(claim.source_refs) == ["session:s1/turn:t1", "session:s2/turn:t9"]


def test_append_thread_survives_active_thread_cap(tmp_path: Path) -> None:
    dirs = _setup_dirs(tmp_path)
    base_dt = dt.datetime(2026, 12, 1, 12, 0, tzinfo=dt.timezone.utc)
    for idx in range(MAX_ACTIVE_THREADS):
        open_thread(
            thread_id=f"thr-{idx:02d}",
            text=f"Thread body #{idx}",
            user="sofia",
            date="2026-12-01",
            now_utc=base_dt,
            **dirs,
        )

    receipt = append_thread(
        thread_id="thr-00",
        text="Appended while at 15/15 cap.",
        now_utc=dt.datetime(2026, 12, 13, 2, 0, tzinfo=dt.timezone.utc),
        **dirs,
    )
    assert receipt["appended"] is True
    assert receipt["previous_date"] == "2026-12-01"
    assert receipt["date"] == "2026-12-01"

    blk = load_library_block("threads", library_dir=dirs["library_dir"])
    assert blk is not None
    assert len([c for c in blk.claims if c.status == "active"]) == MAX_ACTIVE_THREADS
    c0 = next(c for c in blk.claims if c.id == "thr-00")
    assert c0.text == "Thread body #0\n\nAppended while at 15/15 cap."


def test_touch_thread_preserves_existing_date_when_omitted_and_allows_explicit_override(tmp_path: Path) -> None:
    dirs = _setup_dirs(tmp_path)
    open_thread(
        thread_id="long-thread",
        text="Original text.",
        user="sofia",
        date="2026-11-20",
        now_utc=dt.datetime(2026, 11, 20, 10, 0, tzinfo=dt.timezone.utc),
        **dirs,
    )

    r1 = touch_thread(
        thread_id="long-thread",
        text="Refined text without date arg.",
        now_utc=dt.datetime(2026, 12, 13, 10, 0, tzinfo=dt.timezone.utc),
        **dirs,
    )
    assert r1["previous_date"] == "2026-11-20"
    assert r1["date"] == "2026-11-20"

    blk = load_library_block("threads", library_dir=dirs["library_dir"])
    assert blk is not None
    assert next(c for c in blk.claims if c.id == "long-thread").date == "2026-11-20"

    r2 = touch_thread(
        thread_id="long-thread",
        text="Explicitly re-dated text.",
        date="2026-12-13",
        now_utc=dt.datetime(2026, 12, 13, 11, 0, tzinfo=dt.timezone.utc),
        **dirs,
    )
    assert r2["previous_date"] == "2026-11-20"
    assert r2["date"] == "2026-12-13"


def test_manage_threads_tool_handler_append_schema_ergonomics_and_guest_guard(tmp_path: Path) -> None:
    dirs = _setup_dirs(tmp_path)
    assert "append_thread" in MANAGE_THREADS_TOOL_SCHEMA["parameters"]["properties"]["action"]["enum"]

    primary = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)
    guest = SpeakerIdentity(username="guest1", display_name="Guest", is_primary=False)

    primary_handler = make_manage_threads_tool_handler(speaker=primary, **dirs)
    guest_handler = make_manage_threads_tool_handler(speaker=guest, **dirs)

    primary_handler(
        {
            "action": "open_thread",
            "thread_id": "sofia-only",
            "text": "Initial primary note.",
            "user": "sofia",
        }
    )

    denied = guest_handler(
        {
            "action": "append_thread",
            "thread_id": "sofia-only",
            "text": "Guest trying to append.",
        }
    )
    assert denied["status"] == "refused"
    assert denied["error_kind"] == "semantic_refusal"

    res = primary_handler(
        {
            "action": "append_thread",
            "thread_id": "sofia-only",
            "text": "Appended note via tool.",
        }
    )
    enriched = annotate_tool_result("manage_threads", {"action": "append_thread"}, res)
    assert enriched["outcome_state"] == "SUCCEEDED AND WROTE"
    assert "appended to thread sofia-only" in enriched["result_line"]
    assert "prev_date=" in enriched["result_line"]
    assert "len=" in enriched["result_line"]


def test_engine_policy_accepts_append_thread_sink_payload() -> None:
    ok, err = validate_write_sink_payload(
        "idle_thoughts_inward",
        "threads",
        {"operation": "append_thread", "payload": {"thread_id": "thr-1", "text": "More detail."}},
    )
    assert ok is True
    assert err == ""

    bad_ok, bad_err = validate_write_sink_payload(
        "idle_thoughts_inward",
        "threads",
        {"operation": "append_thread", "payload": {"thread_id": "thr-1", "text": ""}},
    )
    assert bad_ok is False
    assert "non-empty 'text'" in bad_err
