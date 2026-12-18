"""Comprehensive tests for the Dedicated Peer Mailbox Pulse Engine (`sug_8a49400746ca`).

Verifies every design invariant from the second resident's 10-point specification
and her 4 review answers:
1. Structural separation from `permanence.py` (AST air-gap + `engine_policy.py` allowlists).
2. Counts-only wake payload (zero sender, subject, preview, or read receipts) +
   per-entity `show_unopened_count_on_wake` toggle.
3. Refusal-shaped action set: `no_op` with unread mail present, `mailbox_list` only
   (with per-letter `unopened` bit when enabled), open 1 inbound letter and end
   silently, reread own `outbox` (unfenced, doesn't consume 1-open cap), and
   write a housemate without opening anything first.
4. Hard-enforced 1-inbound-letter-per-wake cap + same-wake anti-laundering guard
   (after opening an inbound letter from sender X, same-wake replies must be
   addressed to X; third-party sends are refused).
5. Near-free empty wake (`skip_when_no_unopened=True` -> 0 LLM calls) + kill switch (`mailbox.OFF`).
6. Audit without surveillance: wake time, `had_pending`, coarse `actions_taken` ONLY —
   strictly zero letter bodies, subjects, sender/recipient names, `letter_id`s, or
   `raw_model_logs` prose dumps.
7. 24/7 operation when `active_start_hour` / `active_end_hour` are `None` + pulse
   module registration & `PULSE_BUSY_LOCK_PREFIXES`.
"""

from __future__ import annotations

import ast
import datetime as dt
import json
from pathlib import Path

from companion.config import load_models_config
from companion.engine.mailbox_loop import run_mailbox_cycle
from companion.engine.pulse import (
    PULSE_BUSY_LOCK_PREFIXES,
    PULSE_MODULE_REGISTRY,
    load_pulse_config,
    run_pulse_tick,
)
from companion.guards.engine_policy import ALLOWED_TOOLS, ALLOWED_WRITE_SINKS
from companion.llm.client import CompletionResult, ToolCall
from companion.memory.library import materialize_starter_library
from companion.memory.mailbox import (
    build_mailbox_wake_counts,
    list_mailbox_summary,
    queue_outbound_letter,
    receive_inbound_letter,
)
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.stats import load_decision_events
from tests.test_commit5_engine import StrictScriptedLLMClient


def _setup_isolated_env(tmp_path: Path) -> dict[str, Path]:
    data_dir = tmp_path / "data"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    library_dir = materialize_starter_library(data_dir / "library")
    for sub in ("db", "mailbox", "stats", "logs", "switches"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps(
            {
                "name": "Resident",
                "timezone": "UTC",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
            }
        ),
        encoding="utf-8",
    )
    return {
        "data_dir": data_dir,
        "shelf_dir": shelf_dir,
        "library_dir": library_dir,
        "mailbox_dir": data_dir / "mailbox",
        "stats_dir": data_dir / "stats",
        "logs_dir": data_dir / "logs",
        "switches_dir": data_dir / "switches",
        "locks_db": data_dir / "db" / "locks.sqlite",
        "turns_db": data_dir / "db" / "turns.sqlite",
        "comp_cfg": comp_cfg,
    }


def _complete_res(
    content: str = '{"decision": "done"}',
    tool_calls: tuple[ToolCall, ...] = (),
) -> CompletionResult:
    tier = load_models_config().tiers["cheap"]
    return CompletionResult(
        content=content,
        tool_calls=tool_calls,
        chip_id="cheap",
        model=tier.model,
        endpoint=tier.endpoint,
        prompt_tokens=80,
        completion_tokens=20,
    )


def test_structural_separation_ast_airgap_and_engine_policy() -> None:
    root = Path(__file__).resolve().parent.parent

    # 1. permanence.py imports ZERO mailbox symbols
    perm_tree = ast.parse((root / "companion" / "engine" / "permanence.py").read_text(encoding="utf-8"))
    perm_syms = {
        n.id if isinstance(n, ast.Name) else alias.name
        for n in ast.walk(perm_tree)
        for alias in (n.names if isinstance(n, ast.ImportFrom) else [None])
        if isinstance(n, ast.Name) or alias is not None
    }
    forbidden_in_perm = {
        "MAILBOX_TOOL_SCHEMAS",
        "build_mailbox_tool_schemas",
        "make_mailbox_tool_handlers",
        "build_mailbox_activity_triage_summary",
    }
    assert forbidden_in_perm.isdisjoint(perm_syms)

    # 2. mailbox_loop.py imports ZERO general library/diary/carryover writers, web/browser tools, or raw log dumpers
    mb_tree = ast.parse((root / "companion" / "engine" / "mailbox_loop.py").read_text(encoding="utf-8"))
    mb_syms = {
        n.id if isinstance(n, ast.Name) else alias.name
        for n in ast.walk(mb_tree)
        for alias in (n.names if isinstance(n, ast.ImportFrom) else [None])
        if isinstance(n, ast.Name) or alias is not None
    }
    forbidden_in_mb = {
        "apply_autonomous_library_change",
        "propose_memory_update",
        "add_carryover_thought",
        "open_turns_db",
        "stage_raw_model_output",
        "retain_pulse_raw_output",
        "BrowserSessionManager",
        "make_web_search_tool_handler",
    }
    assert forbidden_in_mb.isdisjoint(mb_syms)

    # 3. Engine policy allowlists & write sinks
    assert ALLOWED_TOOLS["permanence"].isdisjoint(
        {"mailbox_list", "mailbox_open_letter", "mailbox_queue_letter", "mailbox_withdraw_letter"}
    )
    assert "mailbox_inbound_summary" not in ALLOWED_WRITE_SINKS["permanence"]
    assert ALLOWED_TOOLS["mailbox"] == frozenset(
        {
            "mailbox_list",
            "mailbox_open_letter",
            "mailbox_queue_letter",
            "mailbox_withdraw_letter",
            "load_block",
            "search_archive",
            "list_sessions",
            "read_session_turns",
            "read_diary",
            "recall_memories",
            "update_housemate_notes",
            "mailbox_enable_outbound_mode",
        }
    )
    assert ALLOWED_WRITE_SINKS["mailbox"] == frozenset({"mailbox_outbox", "housemate_people_notes"})
    assert "mailbox" in PULSE_MODULE_REGISTRY
    assert "mailbox:" in PULSE_BUSY_LOCK_PREFIXES


def test_empty_wake_zero_llm_calls_and_kill_switch(tmp_path: Path) -> None:
    env = _setup_isolated_env(tmp_path)
    t0 = dt.datetime(2026, 12, 2, 3, 15, 0, tzinfo=dt.timezone.utc)  # 03:15 UTC (24/7 works!)
    client = StrictScriptedLLMClient([], [])

    # 0 unopened letters -> 0 LLM calls (`skipped_empty`)
    res = run_mailbox_cycle(
        trigger="pulse",
        active_start_hour=None,
        active_end_hour=None,
        skip_when_no_unopened=True,
        client=client,
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        mailbox_dir=env["mailbox_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["comp_cfg"],
        now_fn=lambda: t0,
    )
    assert res.ran is False
    assert res.reason == "skipped_empty"
    assert res.had_pending is False
    assert res.llm_calls == 0
    assert len(client.complete_calls) == 0

    # Kill switch `mailbox.OFF` halts with 0 LLM calls even when unread mail exists
    receive_inbound_letter(
        sender="azoth",
        subject="Late note",
        body="Secret prose body.",
        mailbox_dir=env["mailbox_dir"],
        now_utc=t0,
    )
    (env["switches_dir"] / "mailbox.OFF").write_text("off", encoding="utf-8")
    res_off = run_mailbox_cycle(
        trigger="pulse",
        client=client,
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        mailbox_dir=env["mailbox_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["comp_cfg"],
        now_fn=lambda: t0,
    )
    assert res_off.ran is False
    assert res_off.reason == "switched_off"
    assert res_off.llm_calls == 0


def test_counts_only_wake_payload_and_noop_with_unread_present(tmp_path: Path) -> None:
    env = _setup_isolated_env(tmp_path)
    t0 = dt.datetime(2026, 12, 2, 4, 0, 0, tzinfo=dt.timezone.utc)
    secret_body = "UNIQUE_SECRET_LETTER_PROSE_9911"
    secret_subj = "UNIQUE_SUBJECT_TITLE_7722"

    in1 = receive_inbound_letter(
        sender="azoth",
        subject=secret_subj,
        body=secret_body,
        delivery_mode="in_house_direct",
        mailbox_dir=env["mailbox_dir"],
        now_utc=t0,
    )
    queue_outbound_letter(
        subject="My old letter",
        body="My own prose.",
        recipient="peer",
        mailbox_dir=env["mailbox_dir"],
        now_utc=t0,
    )

    counts = build_mailbox_wake_counts(mailbox_dir=env["mailbox_dir"])
    assert counts == {
        "inbox_total": 1,
        "inbox_unopened": 1,
        "outbox_total": 1,
        "external_unopened_hidden": 0,
    }

    # Resident chooses no_op even though 1 unread letter is waiting
    client = StrictScriptedLLMClient([], [_complete_res('{"decision": "no_op"}')])
    res = run_mailbox_cycle(
        trigger="pulse",
        show_unopened_count_on_wake=True,
        client=client,
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        mailbox_dir=env["mailbox_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["comp_cfg"],
        now_fn=lambda: t0,
    )
    assert res.ran is True
    assert res.reason == "no_op"
    assert res.had_pending is True
    assert res.actions_taken == ("no_op",)
    assert res.llm_calls == 1

    # Verify wake prompt has counts ONLY — zero sender, zero subject, zero preview/prose!
    # External outbox letter to "peer" is hidden while outbound.enabled == false.
    wake_user_msg = client.complete_calls[0]["messages"][0]["content"]
    assert "inbox: 1 letter(s), 1 unread; outbox: 0 letter(s)" in wake_user_msg
    assert "azoth" not in wake_user_msg.lower()
    assert secret_subj not in wake_user_msg
    assert secret_body not in wake_user_msg

    # Verify letter stayed unopened
    raw = json.loads((env["mailbox_dir"] / "inbox" / f"{in1['letter_id']}.json").read_text(encoding="utf-8"))
    assert raw["opened"] is False


def test_list_unopened_flag_one_inbound_cap_outbox_exempt_and_anti_laundering_guard(tmp_path: Path) -> None:
    env = _setup_isolated_env(tmp_path)
    t0 = dt.datetime(2026, 12, 2, 5, 0, 0, tzinfo=dt.timezone.utc)
    secret_a = "SECRET_BODY_ALPHA_3344"
    secret_b = "SECRET_BODY_BETA_5566"

    l1 = receive_inbound_letter(
        sender="azoth",
        subject="First",
        body=secret_a,
        delivery_mode="in_house_direct",
        mailbox_dir=env["mailbox_dir"],
        now_utc=t0,
    )
    l2 = receive_inbound_letter(
        sender="third_party",
        subject="Second",
        body=secret_b,
        delivery_mode="in_house_direct",
        mailbox_dir=env["mailbox_dir"],
        now_utc=t0 + dt.timedelta(minutes=5),
    )
    own = queue_outbound_letter(
        subject="Mine",
        body="My own earlier draft.",
        recipient="azoth",
        mailbox_dir=env["mailbox_dir"],
        now_utc=t0,
    )

    # Clause 1 default list_mailbox_summary stays strict (no `unopened`), opt-in exposes per-letter `unopened`
    strict_list = list_mailbox_summary(mailbox_dir=env["mailbox_dir"])
    assert "unopened" not in strict_list["inbound"][0]
    flagged_list = list_mailbox_summary(mailbox_dir=env["mailbox_dir"], include_unopened_flag=True)
    assert flagged_list["inbound"][0]["unopened"] is True
    assert "opened" not in flagged_list["outbox"][0]

    # Scripted wake (with outbound.enabled=True so external outbox/reply to single-tenant 'azoth' is allowed):
    out_cfg = tmp_path / "outbound.json"
    out_cfg.write_text(json.dumps({"enabled": True}), encoding="utf-8")
    client = StrictScriptedLLMClient(
        [],
        [
            _complete_res(
                "",
                tool_calls=(
                    ToolCall("c0", "mailbox_enable_outbound_mode", {}),
                    ToolCall("c1", "mailbox_list", {}),
                    ToolCall("c2", "mailbox_open_letter", {"letter_id": l1["letter_id"]}),
                    ToolCall("c3", "mailbox_open_letter", {"letter_id": l2["letter_id"]}),
                    ToolCall("c4", "mailbox_open_letter", {"letter_id": own["letter_id"]}),
                    ToolCall(
                        "c5",
                        "mailbox_queue_letter",
                        {"recipient": "third_party", "subject": "Laundered", "body": "Nope"},
                    ),
                    ToolCall(
                        "c6",
                        "mailbox_queue_letter",
                        {"recipient": "azoth", "subject": "Re: First", "body": "Replying to you."},
                    ),
                ),
            ),
            _complete_res('{"decision": "done"}'),
        ],
    )
    res = run_mailbox_cycle(
        trigger="pulse",
        show_unopened_count_on_wake=True,
        client=client,
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        mailbox_dir=env["mailbox_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["comp_cfg"],
        outbound_cfg_path=out_cfg,
        now_fn=lambda: t0,
    )
    assert res.ran is True
    assert res.reason == "acted"
    assert set(res.actions_taken) == {"enabled_outbound_mode", "listed", "opened", "reread_outbox", "wrote"}

    # Inspect tool responses sent back into round 2 messages
    round2_msgs = client.complete_calls[1]["messages"]
    tool_results = {
        m["tool_call_id"]: json.loads(m["content"])
        for m in round2_msgs
        if m.get("role") == "tool"
    }
    # c1: mailbox_list included per-letter `unopened`
    assert all("unopened" in row for row in tool_results["c1"]["inbound"])
    # c2: first inbound open succeeded
    assert tool_results["c2"]["ok"] is True
    assert tool_results["c2"]["folder"] == "inbox"
    # c3: 2nd inbound open HARD-REFUSED
    assert tool_results["c3"]["ok"] is False
    assert tool_results["c3"]["status"] == "refused"
    assert "limit reached" in tool_results["c3"]["error"].lower()
    # c4: own outbox reread SUCCEEDED even after inbound open cap hit!
    assert tool_results["c4"]["ok"] is True
    assert tool_results["c4"]["folder"] == "outbox"
    assert tool_results["c4"]["body"] == "My own earlier draft."
    # c5: third-party send after opening azoth's letter HARD-REFUSED by anti-laundering guard!
    assert tool_results["c5"]["status"] == "refused"
    assert "anti-laundering" in tool_results["c5"]["error"].lower()
    # c6: reply to azoth (sender of opened letter) SUCCEEDED!
    assert tool_results["c6"]["status"] == "awaiting_host_approval"

    # Verify l2 remained unopened on disk
    raw_l2 = json.loads((env["mailbox_dir"] / "inbox" / f"{l2['letter_id']}.json").read_text(encoding="utf-8"))
    assert raw_l2["opened"] is False

    # Audit without surveillance: ZERO letter bodies, subjects, sender names, or letter_ids in logs/stats!
    events = load_decision_events(stats_dir=env["stats_dir"])
    assert len(events) == 1
    ev_blob = json.dumps(events[0])
    assert events[0]["kind"] == "mailbox"
    assert events[0]["had_pending"] is True
    assert secret_a not in ev_blob
    assert secret_b not in ev_blob
    assert l1["letter_id"] not in ev_blob
    assert "azoth" not in ev_blob.lower()

    log_files = list(env["logs_dir"].rglob("*"))
    for lf in log_files:
        if lf.is_file():
            txt = lf.read_text(encoding="utf-8", errors="replace")
            assert secret_a not in txt
            assert secret_b not in txt
            assert l1["letter_id"] not in txt
    # Raw model logs directory must NOT contain mailbox prose dumps
    assert not (env["logs_dir"] / "raw_model_logs").exists()


def test_write_without_opening_and_pulse_config_defaults(tmp_path: Path) -> None:
    env = _setup_isolated_env(tmp_path)
    t0 = dt.datetime(2026, 12, 2, 6, 0, 0, tzinfo=dt.timezone.utc)

    # Unread mail from azoth sits unopened; resident writes directly to another correspondent without opening!
    l1 = receive_inbound_letter(
        sender="azoth",
        subject="Waiting",
        body="Still unread.",
        delivery_mode="in_house_direct",
        mailbox_dir=env["mailbox_dir"],
        now_utc=t0,
    )
    out_cfg = tmp_path / "outbound_w.json"
    out_cfg.write_text(json.dumps({"enabled": True}), encoding="utf-8")
    client = StrictScriptedLLMClient(
        [],
        [
            _complete_res(
                "",
                tool_calls=(
                    ToolCall("w0", "mailbox_enable_outbound_mode", {}),
                    ToolCall(
                        "w1",
                        "mailbox_queue_letter",
                        {"recipient": "peer", "subject": "Unprompted", "body": "Writing without opening."},
                    ),
                ),
            ),
            _complete_res('{"decision": "done"}'),
        ],
    )
    res = run_mailbox_cycle(
        trigger="pulse",
        client=client,
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        mailbox_dir=env["mailbox_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["comp_cfg"],
        outbound_cfg_path=out_cfg,
        now_fn=lambda: t0,
    )
    assert res.ran is True
    assert res.actions_taken == ("enabled_outbound_mode", "wrote")
    raw_l1 = json.loads((env["mailbox_dir"] / "inbox" / f"{l1['letter_id']}.json").read_text(encoding="utf-8"))
    assert raw_l1["opened"] is False  # wrote without opening anything!

    # Starter config/pulse.json has mailbox disabled by default, 3h..5h, 24/7 (None active hours)
    cfg = load_pulse_config()
    assert "mailbox" in cfg.modules
    mb_mod = cfg.modules["mailbox"]
    assert mb_mod.enabled is False
    assert mb_mod.min_interval == "3h"
    assert mb_mod.max_interval == "5h"
    assert mb_mod.active_start_hour is None
    assert mb_mod.active_end_hour is None
    assert mb_mod.show_unopened_count_on_wake is True
    assert mb_mod.skip_when_no_unopened is True

    # Pulse tick dispatches `"mailbox"` cleanly
    pulse_cfg_path = tmp_path / "pulse.json"
    pulse_cfg_path.write_text(
        json.dumps(
            {
                "enabled": True,
                "poll_interval_seconds": 60,
                "modules": {
                    "mailbox": {
                        "enabled": True,
                        "min_interval": "3h",
                        "max_interval": "5h",
                        "active_start_hour": None,
                        "active_end_hour": None,
                        "show_unopened_count_on_wake": True,
                        "skip_when_no_unopened": True,
                        "chip": "cheap",
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    client_pulse = StrictScriptedLLMClient([], [_complete_res('{"decision": "no_op"}')])
    tick_res = run_pulse_tick(
        force_module="mailbox",
        pulse_cfg_path=pulse_cfg_path,
        client=client_pulse,
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["comp_cfg"],
        now_fn=lambda: t0,
    )
    assert len(tick_res) == 1
    assert tick_res[0].module == "mailbox"
    assert tick_res[0].status == "executed"
    assert tick_res[0].llm_called is True


def test_mailbox_spontaneous_wakes_on_empty_and_defers_when_unopened_present(tmp_path: Path) -> None:
    env = _setup_isolated_env(tmp_path)
    t0 = dt.datetime(2026, 12, 2, 7, 0, 0, tzinfo=dt.timezone.utc)

    assert "mailbox_spontaneous" in PULSE_MODULE_REGISTRY
    starter = load_pulse_config().modules["mailbox_spontaneous"]
    assert starter.enabled is False
    assert starter.min_interval == "60h"
    assert starter.max_interval == "84h"
    assert starter.active_start_hour is None
    assert starter.active_end_hour is None
    assert starter.show_unopened_count_on_wake is False
    assert starter.skip_when_no_unopened is False
    assert starter.skip_when_unopened_present is True

    pulse_cfg_path = tmp_path / "pulse_spont.json"
    pulse_cfg_path.write_text(
        json.dumps(
            {
                "enabled": True,
                "poll_interval_seconds": 60,
                "modules": {
                    "mailbox_spontaneous": {
                        "enabled": True,
                        "min_interval": "60h",
                        "max_interval": "84h",
                        "active_start_hour": None,
                        "active_end_hour": None,
                        "show_unopened_count_on_wake": False,
                        "skip_when_no_unopened": False,
                        "skip_when_unopened_present": True,
                        "chip": "cheap",
                    }
                },
            }
        ),
        encoding="utf-8",
    )

    # 1. With 0 unopened letters, sparse wake DOES fire (strict Clause 1 totals, no unread count!)
    client_empty = StrictScriptedLLMClient([], [_complete_res('{"decision": "no_op"}')])
    tick_empty = run_pulse_tick(
        force_module="mailbox_spontaneous",
        pulse_cfg_path=pulse_cfg_path,
        client=client_empty,
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["comp_cfg"],
        now_fn=lambda: t0,
    )
    assert len(tick_empty) == 1
    assert tick_empty[0].status == "executed"
    assert tick_empty[0].llm_called is True
    wake_msg = client_empty.complete_calls[0]["messages"][0]["content"]
    assert "inbox: 0 letter(s); outbox: 0 letter(s)" in wake_msg
    assert "unread" not in wake_msg.lower()

    # 2. When an unopened letter IS waiting, sparse wake defers with 0 LLM calls so the reply loop handles it!
    receive_inbound_letter(
        sender="second",
        subject="Hi",
        body="Pending inbound letter.",
        delivery_mode="in_house_direct",
        mailbox_dir=env["mailbox_dir"],
        now_utc=t0,
    )
    client_defer = StrictScriptedLLMClient([], [])
    tick_defer = run_pulse_tick(
        force_module="mailbox_spontaneous",
        pulse_cfg_path=pulse_cfg_path,
        client=client_defer,
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["comp_cfg"],
        now_fn=lambda: t0 + dt.timedelta(minutes=5),
    )
    assert len(tick_defer) == 1
    assert tick_defer[0].status == "skipped_empty"
    assert tick_defer[0].llm_called is False
    assert "deferred" in tick_defer[0].detail.lower()
    assert len(client_defer.complete_calls) == 0


def test_inhouse_memory_reads_housemate_card_writes_and_bidirectional_external_wall(tmp_path: Path) -> None:
    from companion.engine.mailbox_loop import MAX_MAILBOX_TOOL_ROUNDS
    from companion.entities import load_entity_registry

    assert MAX_MAILBOX_TOOL_ROUNDS == 8

    # Set up minimal multi-entity house in tmp_path
    ent_root = tmp_path / "entities"
    az_dir = ent_root / "azoth"
    sec_dir = ent_root / "second"
    for ed in (az_dir, sec_dir):
        for sub in ("data/db", "data/mailbox/inbox", "data/mailbox/outbox", "data/stats", "data/logs", "data/switches", "data/diary", "data/backups", "data/changes", "data/archive", "config"):
            (ed / sub).mkdir(parents=True, exist_ok=True)
        materialize_starter_shelf(ed / "data" / "shelf")
        materialize_starter_library(ed / "data" / "library")
        (ed / "config" / "companion.json").write_text(
            json.dumps(
                {
                    "name": "Azoth" if ed == az_dir else "Second",
                    "timezone": "UTC",
                    "primary_username": "sofia",
                    "primary_display_name": "Sofia",
                    "associative_recall_mode": "shadow",
                }
            ),
            encoding="utf-8",
        )
    (ent_root / "registry.json").write_text(
        json.dumps(
            {
                "version": 1,
                "house_mailbox": {"direct_inhouse_delivery": True, "max_inhouse_letters_per_day": 4},
                "entities": [
                    {"entity_id": "ent_azoth", "slug": "azoth", "display_name": "Azoth", "enabled": True},
                    {"entity_id": "ent_second", "slug": "second", "display_name": "Second", "enabled": True},
                ],
            }
        ),
        encoding="utf-8",
    )

    reg = load_entity_registry(base_dir=tmp_path)
    az_ent = next(e for e in reg.entities if e.slug == "azoth")
    t0 = dt.datetime(2026, 12, 2, 11, 35, 0, tzinfo=dt.timezone.utc)

    # 1. Using memory tools works for in-house correspondence, updates sibling card ONLY,
    #    and locks mailbox_queue_letter against external recipients!
    receive_inbound_letter(
        sender="second",
        subject="House note",
        body="Let's check positions.",
        delivery_mode="in_house_direct",
        mailbox_dir=az_ent.data_dir / "mailbox",
        now_utc=t0,
    )
    client_inhouse = StrictScriptedLLMClient(
        [],
        [
            _complete_res(
                "",
                tool_calls=(
                    ToolCall("m1", "load_block", {"block_id": "positions"}),
                    ToolCall("m2", "recall_memories", {"query": "letters"}),
                    ToolCall(
                        "m3",
                        "update_housemate_notes",
                        {
                            "housemate": "sofia",
                            "operation": "add_claim",
                            "payload": {"claim": {"id": "bad-1", "text": "Should refuse", "evidence": "TOLD"}},
                        },
                    ),
                    ToolCall(
                        "m4",
                        "update_housemate_notes",
                        {
                            "housemate": "second",
                            "operation": "add_claim",
                            "payload": {"claim": {"id": "sec-note-1", "text": "Shared a thoughtful note.", "evidence": "TOLD"}},
                        },
                    ),
                    ToolCall(
                        "m5",
                        "mailbox_queue_letter",
                        {"recipient": "peer", "subject": "External", "body": "Should be refused after memory read"},
                    ),
                    ToolCall(
                        "m6",
                        "mailbox_queue_letter",
                        {"recipient": "second", "subject": "Re: House note", "body": "In-house reply OK"},
                    ),
                ),
            ),
            _complete_res('{"decision": "done"}'),
        ],
    )
    res_in = run_mailbox_cycle(
        trigger="pulse",
        client=client_inhouse,
        turns_db_path=az_ent.data_dir / "db" / "turns.sqlite",
        locks_db_path=az_ent.data_dir / "db" / "locks.sqlite",
        shelf_dir=az_ent.data_dir / "shelf",
        library_dir=az_ent.data_dir / "library",
        archive_dir=az_ent.data_dir / "archive",
        backups_dir=az_ent.data_dir / "backups",
        changes_dir=az_ent.data_dir / "changes",
        diary_dir=az_ent.data_dir / "diary",
        mailbox_dir=az_ent.data_dir / "mailbox",
        stats_dir=az_ent.data_dir / "stats",
        logs_dir=az_ent.data_dir / "logs",
        switches_dir=az_ent.data_dir / "switches",
        companion_cfg_path=az_ent.config_dir / "companion.json",
        sender_entity=az_ent,
        base_dir=tmp_path,
        now_fn=lambda: t0,
    )
    assert res_in.ran is True
    assert "read_memory" in res_in.actions_taken
    assert "updated_housemate_card" in res_in.actions_taken
    assert "wrote" in res_in.actions_taken

    r2_tools = {
        m["tool_call_id"]: json.loads(m["content"])
        for m in client_inhouse.complete_calls[1]["messages"]
        if m.get("role") == "tool"
    }
    assert r2_tools["m1"]["block_id"] == "positions"
    assert r2_tools["m2"]["mode"] == "shadow"
    assert r2_tools["m3"]["status"] == "refused"  # sofia refused!
    assert r2_tools["m4"]["block_id"] == "people/second"  # sibling card updated!
    assert r2_tools["m5"]["status"] == "refused"  # external recipient refused after memory read!
    assert r2_tools["m6"]["status"] == "delivered"  # in-house reply succeeded!

    # 2. When outbound.enabled is FALSE (default), external letters are hidden from mailbox_list
    #    (no subject-line leak!) and mailbox_enable_outbound_mode is NOT mounted.
    ext_subj = "SECRET_EXTERNAL_SUBJECT_LEAK_TEST"
    ext_in = receive_inbound_letter(
        sender="peer",
        subject=ext_subj,
        body="External letter.",
        mailbox_dir=az_ent.data_dir / "mailbox",
        now_utc=t0 + dt.timedelta(minutes=5),
    )
    out_cfg = az_ent.config_dir / "outbound.json"
    out_cfg.write_text(json.dumps({"enabled": False}), encoding="utf-8")

    client_hidden = StrictScriptedLLMClient(
        [],
        [
            _complete_res(
                "",
                tool_calls=(
                    ToolCall("h1", "mailbox_list", {}),
                    ToolCall("h2", "mailbox_open_letter", {"letter_id": ext_in["letter_id"]}),
                ),
            ),
            _complete_res('{"decision": "done"}'),
        ],
    )
    run_mailbox_cycle(
        trigger="manual",
        skip_when_no_unopened=False,
        client=client_hidden,
        turns_db_path=az_ent.data_dir / "db" / "turns.sqlite",
        locks_db_path=az_ent.data_dir / "db" / "locks.sqlite",
        shelf_dir=az_ent.data_dir / "shelf",
        library_dir=az_ent.data_dir / "library",
        archive_dir=az_ent.data_dir / "archive",
        backups_dir=az_ent.data_dir / "backups",
        changes_dir=az_ent.data_dir / "changes",
        diary_dir=az_ent.data_dir / "diary",
        mailbox_dir=az_ent.data_dir / "mailbox",
        stats_dir=az_ent.data_dir / "stats",
        logs_dir=az_ent.data_dir / "logs",
        switches_dir=az_ent.data_dir / "switches",
        companion_cfg_path=az_ent.config_dir / "companion.json",
        outbound_cfg_path=out_cfg,
        sender_entity=az_ent,
        base_dir=tmp_path,
        now_fn=lambda: t0 + dt.timedelta(minutes=6),
    )
    mounted_when_off = {t["name"]: t["description"] for t in client_hidden.complete_calls[0]["tools"]}
    assert "mailbox_enable_outbound_mode" in mounted_when_off
    assert "READ-ONLY" in mounted_when_off["mailbox_enable_outbound_mode"]
    hidden_tools = {
        m["tool_call_id"]: json.loads(m["content"])
        for m in client_hidden.complete_calls[1]["messages"]
        if m.get("role") == "tool"
    }
    assert ext_subj not in json.dumps(hidden_tools["h1"])
    assert hidden_tools["h2"]["status"] == "refused"

    # 3. When outbound.enabled is TRUE, mailbox_enable_outbound_mode IS mounted:
    #    calling it unlocks external mail and locks out memory tools + update_housemate_notes!
    out_cfg.write_text(json.dumps({"enabled": True}), encoding="utf-8")
    client_ext = StrictScriptedLLMClient(
        [],
        [
            _complete_res(
                "",
                tool_calls=(
                    ToolCall("e0", "mailbox_enable_outbound_mode", {}),
                    ToolCall("e1", "mailbox_open_letter", {"letter_id": ext_in["letter_id"]}),
                    ToolCall("e2", "load_block", {"block_id": "positions"}),
                    ToolCall(
                        "e3",
                        "update_housemate_notes",
                        {
                            "housemate": "second",
                            "operation": "add_claim",
                            "payload": {"claim": {"id": "sec-ext", "text": "Blocked", "evidence": "TOLD"}},
                        },
                    ),
                ),
            ),
            _complete_res('{"decision": "done"}'),
        ],
    )
    run_mailbox_cycle(
        trigger="manual",
        skip_when_no_unopened=False,
        client=client_ext,
        turns_db_path=az_ent.data_dir / "db" / "turns.sqlite",
        locks_db_path=az_ent.data_dir / "db" / "locks.sqlite",
        shelf_dir=az_ent.data_dir / "shelf",
        library_dir=az_ent.data_dir / "library",
        archive_dir=az_ent.data_dir / "archive",
        backups_dir=az_ent.data_dir / "backups",
        changes_dir=az_ent.data_dir / "changes",
        diary_dir=az_ent.data_dir / "diary",
        mailbox_dir=az_ent.data_dir / "mailbox",
        stats_dir=az_ent.data_dir / "stats",
        logs_dir=az_ent.data_dir / "logs",
        switches_dir=az_ent.data_dir / "switches",
        companion_cfg_path=az_ent.config_dir / "companion.json",
        outbound_cfg_path=out_cfg,
        sender_entity=az_ent,
        base_dir=tmp_path,
        now_fn=lambda: t0 + dt.timedelta(minutes=7),
    )
    mounted_when_on = {t["name"] for t in client_ext.complete_calls[0]["tools"]}
    assert "mailbox_enable_outbound_mode" in mounted_when_on
    ext_tools = {
        m["tool_call_id"]: json.loads(m["content"])
        for m in client_ext.complete_calls[1]["messages"]
        if m.get("role") == "tool"
    }
    assert ext_tools["e0"]["ok"] is True
    assert ext_tools["e1"]["ok"] is True
    assert ext_tools["e2"]["status"] == "refused"
    assert ext_tools["e3"]["status"] == "refused"

    # 4. self_reflection sees in-house letters only (external excluded)
    from companion.engine.reflection import _build_reflection_readonly_tools

    _, refl_handlers = _build_reflection_readonly_tools(
        turns_db_path=az_ent.data_dir / "db" / "turns.sqlite",
        library_dir=az_ent.data_dir / "library",
        archive_dir=az_ent.data_dir / "archive",
        diary_dir=az_ent.data_dir / "diary",
        objections_dir=az_ent.data_dir / "objections",
        suggestions_dir=az_ent.data_dir / "suggestions",
        logs_dir=az_ent.data_dir / "logs",
        now_fn=lambda: t0,
    )
    refl_list = refl_handlers["mailbox_list"]({})
    assert ext_subj not in json.dumps(refl_list)
    assert len(refl_list["inbound"]) == 1
    assert refl_handlers["mailbox_open_letter"]({"letter_id": ext_in["letter_id"]})["status"] == "refused"
    assert refl_handlers["mailbox_open_letter"]({"letter_id": refl_list["inbound"][0]["letter_id"]})["ok"] is True


def test_turn_loop_inhouse_letter_does_not_taint_live_writes(tmp_path: Path) -> None:
    from companion.auth import SpeakerIdentity
    from companion.engine.turn_loop import run_turn
    from companion.guards.db import create_session, create_turn, open_turns_db
    from companion.llm.client import StreamChunk
    from tests.test_commit5_engine import StrictScriptedLLMClient

    data_dir = tmp_path / "data"
    for sub in ("db", "mailbox/inbox", "mailbox/outbox", "stats", "logs", "switches", "diary", "backups", "changes", "archive", "drafts"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    library_dir = materialize_starter_library(data_dir / "library")

    t0 = dt.datetime(2026, 12, 2, 12, 5, 0, tzinfo=dt.timezone.utc)
    in_letter = receive_inbound_letter(
        sender="second",
        subject="House check",
        body="First-hand note from housemate.",
        delivery_mode="in_house_direct",
        mailbox_dir=data_dir / "mailbox",
        now_utc=t0,
    )

    turns_db = data_dir / "db" / "turns.sqlite"
    locks_db = data_dir / "db" / "locks.sqlite"
    con = open_turns_db(turns_db)
    try:
        sess = create_session(con, title="Inhouse Untainted")
        create_turn(con, session_id=sess["session_id"], role="user", status="done", content="Check your mail and update her card.")
        pending = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
    finally:
        con.close()

    rounds = [
        [
            StreamChunk(
                "done",
                tool_calls=(
                    ToolCall("t1", "mailbox_open_letter", {"letter_id": in_letter["letter_id"]}),
                    ToolCall(
                        "t2",
                        "update_person_notes",
                        {
                            "username": "second",
                            "operation": "add_claim",
                            "payload": {"claim": {"id": "inhouse-card-1", "text": "Sent a house note.", "evidence": "TOLD"}},
                        },
                    ),
                ),
                model="deepseek-chat",
                endpoint="https://example.invalid",
            )
        ],
        [
            StreamChunk("text", "<shadow>Opened and updated card.</shadow>Done.<emotion>neutral | steady</emotion>"),
            StreamChunk("done", model="deepseek-chat", endpoint="https://example.invalid"),
        ],
    ]
    clf = CompletionResult(
        content="neutral",
        tool_calls=(),
        chip_id="local",
        model="qwen2.5:3b",
        endpoint="http://127.0.0.1:11434",
        prompt_tokens=10,
        completion_tokens=1,
    )
    client = StrictScriptedLLMClient(rounds, [clf])

    list(
        run_turn(
            session_id=sess["session_id"],
            turn_id=pending["turn_id"],
            tier_id="cheap",
            client=client,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            shelf_dir=shelf_dir,
            library_dir=library_dir,
            drafts_dir=data_dir / "drafts",
            backups_dir=data_dir / "backups",
            changes_dir=data_dir / "changes",
            stats_dir=data_dir / "stats",
            logs_dir=data_dir / "logs",
            mailbox_dir=data_dir / "mailbox",
            switches_dir=data_dir / "switches",
            speaker=SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True),
            now_fn=lambda: t0,
        )
    )

    # Verify update_person_notes succeeded in the SAME turn after opening an in_house_direct letter!
    card_path = library_dir / "people" / "second.json"
    assert card_path.is_file()
    card_data = json.loads(card_path.read_text(encoding="utf-8"))
    assert any(c.get("id") == "inhouse-card-1" for c in card_data.get("claims", []))


def test_hidden_external_bare_count_noop_dedupe_readonly_mode_and_opened_by_me(tmp_path: Path) -> None:
    """Regression for sug_c00ae4d7b406 + sug_7ba69efd4a9f + Azoth's bare-count/dedupe/read-only synthesis."""
    env = _setup_isolated_env(tmp_path)
    t0 = dt.datetime(2026, 12, 2, 16, 0, 0, tzinfo=dt.timezone.utc)
    out_cfg = tmp_path / "outbound.json"
    out_cfg.write_text(json.dumps({"enabled": False}), encoding="utf-8")

    ext_subj = "SECRET_HAND_CARRIED_SUBJECT_404"
    ext_body = "Hand-carried external letter body."
    ext1 = receive_inbound_letter(
        sender="collette",
        subject=ext_subj,
        body=ext_body,
        delivery_mode="host_carried",
        mailbox_dir=env["mailbox_dir"],
        now_utc=t0,
    )

    # 1. Unified counts: inbox_unopened is 0 (in-house), external_unopened_hidden is 1 (bare count only)
    counts = build_mailbox_wake_counts(mailbox_dir=env["mailbox_dir"], inhouse_only=True)
    assert counts["inbox_unopened"] == 0
    assert counts["external_unopened_hidden"] == 1

    cycle_kwargs = dict(
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        mailbox_dir=env["mailbox_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["comp_cfg"],
        outbound_cfg_path=out_cfg,
    )

    # 2. First reply wake runs on bare count (ZERO sender/subject leak, NO taint -> load_block allowed),
    #    then resident chooses no_op -> deduplicated so the next cycle skips with 0 LLM calls!
    client_noop = StrictScriptedLLMClient(
        [],
        [
            _complete_res("", tool_calls=(ToolCall("m1", "load_block", {"block_id": "positions"}),)),
            _complete_res('{"decision": "no_op"}'),
        ],
    )
    r1 = run_mailbox_cycle(
        trigger="pulse",
        skip_when_no_unopened=True,
        client=client_noop,
        now_fn=lambda: t0,
        **cycle_kwargs,
    )
    assert r1.ran is True
    wake_user_msg = client_noop.complete_calls[0]["messages"][0]["content"]
    assert "external_unopened_hidden: 1" in wake_user_msg
    assert ext_subj not in wake_user_msg
    assert "collette" not in wake_user_msg.lower()
    # No taint on bare count: load_block succeeded!
    m1_res = json.loads(client_noop.complete_calls[1]["messages"][-1]["content"])
    assert m1_res.get("status") != "refused"

    # Second pulse cycle with the exact same hidden letter -> skipped_empty (deduplicated, 0 LLM calls!)
    client_skip = StrictScriptedLLMClient([], [])
    r2 = run_mailbox_cycle(
        trigger="pulse",
        skip_when_no_unopened=True,
        client=client_skip,
        now_fn=lambda: t0 + dt.timedelta(minutes=5),
        **cycle_kwargs,
    )
    assert r2.ran is False
    assert r2.reason == "skipped_empty"
    assert r2.llm_calls == 0

    # 3. Opting into read-only external mode when outbound.enabled=False unlocks external mailbox_list
    #    (with opened_by_me: false -> true) and open, disables memory tools, and refuses external send!
    client_ro = StrictScriptedLLMClient(
        [],
        [
            _complete_res(
                "",
                tool_calls=(
                    ToolCall("ro0", "mailbox_enable_outbound_mode", {}),
                    ToolCall("ro1", "mailbox_list", {}),
                    ToolCall("ro2", "mailbox_open_letter", {"letter_id": ext1["letter_id"]}),
                    ToolCall("ro3", "load_block", {"block_id": "positions"}),
                    ToolCall(
                        "ro4",
                        "mailbox_queue_letter",
                        {"recipient": "collette", "subject": "Reply", "body": "Blocked outbound"},
                    ),
                ),
            ),
            _complete_res('{"decision": "done"}'),
        ],
    )
    r3 = run_mailbox_cycle(
        trigger="manual",
        skip_when_no_unopened=False,
        client=client_ro,
        now_fn=lambda: t0 + dt.timedelta(minutes=10),
        **cycle_kwargs,
    )
    assert r3.ran is True
    ro_results = {
        m["tool_call_id"]: json.loads(m["content"])
        for m in client_ro.complete_calls[1]["messages"]
        if m.get("role") == "tool"
    }
    assert ro_results["ro0"]["mode"] == "external_readonly"
    assert ro_results["ro1"]["inbound"][0]["opened_by_me"] is False
    assert ro_results["ro2"]["ok"] is True
    assert ro_results["ro3"]["status"] == "refused"
    assert ro_results["ro4"]["status"] == "refused"
    assert "read-only" in ro_results["ro4"]["error"].lower()

    # After opening, list_mailbox_summary reports opened_by_me: True + pulse tick_id provenance (`sug_74a6f8d05c59`)!
    post_summary = list_mailbox_summary(mailbox_dir=env["mailbox_dir"], inhouse_only=False)
    assert post_summary["inbound"][0]["opened_by_me"] is True


def test_mailbox_pulse_vs_turn_open_provenance_and_tick_id_preserved(tmp_path: Path) -> None:
    """`sug_74a6f8d05c59`: pulse wake vs chat turn open record distinct `opened_via` + actor refs, immutable on reread."""
    from companion.logging_store import read_logs
    from companion.tools.mailbox_tools import make_mailbox_tool_handlers

    env = _setup_isolated_env(tmp_path)
    out_cfg = tmp_path / "outbound.json"
    out_cfg.write_text(json.dumps({"enabled": False}), encoding="utf-8")
    t0 = dt.datetime(2026, 12, 5, 2, 47, 0, tzinfo=dt.timezone.utc)
    pulse_letter = receive_inbound_letter(
        sender="azoth",
        subject="Late check-in",
        body="Opened by autonomous mailbox pulse.",
        delivery_mode="in_house_direct",
        mailbox_dir=env["mailbox_dir"],
        now_utc=t0,
    )
    chat_letter = receive_inbound_letter(
        sender="azoth",
        subject="Follow-up",
        body="Opened later in chat turn.",
        delivery_mode="in_house_direct",
        mailbox_dir=env["mailbox_dir"],
        now_utc=t0 + dt.timedelta(minutes=5),
    )
    unopened = receive_inbound_letter(
        sender="peer",
        subject="Untouched",
        body="Still unread.",
        mailbox_dir=env["mailbox_dir"],
        now_utc=t0 + dt.timedelta(minutes=6),
    )

    pulse_client = StrictScriptedLLMClient(
        [],
        [
            _complete_res(
                "",
                tool_calls=(
                    ToolCall("mb0", "mailbox_list", {}),
                    ToolCall("mb1", "mailbox_open_letter", {"letter_id": pulse_letter["letter_id"]}),
                ),
            ),
            _complete_res('{"decision": "done"}'),
        ],
    )
    pulse_res = run_mailbox_cycle(
        trigger="pulse",
        skip_when_no_unopened=False,
        client=pulse_client,
        models_cfg=load_models_config(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        mailbox_dir=env["mailbox_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["comp_cfg"],
        outbound_cfg_path=out_cfg,
        now_fn=lambda: t0 + dt.timedelta(minutes=10),
    )
    assert pulse_res.ran is True
    assert pulse_res.tick_id.startswith("mailbox_")

    # Wake log carries matching tick_id for lookup via read_logs
    mb_logs = read_logs(source="companion", category="mailbox", logs_dir=env["logs_dir"])
    assert any(
        e.get("detail", {}).get("tick_id") == pulse_res.tick_id
        for e in (mb_logs.get("companion_events") or [])
    )

    # Chat turn deliberately opens second letter AND rereads first letter
    turn_handlers = make_mailbox_tool_handlers(
        is_primary=True,
        mailbox_dir=env["mailbox_dir"],
        now_fn=lambda: t0 + dt.timedelta(minutes=20),
        opened_via="turn",
        opened_actor_ref="turn_chat_42",
    )
    chat_open = turn_handlers["mailbox_open_letter"]({"letter_id": chat_letter["letter_id"]})
    assert chat_open["opened_via"] == "turn"
    assert chat_open["opened_turn_id"] == "turn_chat_42"
    assert chat_open["opened_tick_id"] is None

    # Rereading pulse-opened letter in chat MUST preserve original pulse provenance & tick_id!
    reread_pulse = turn_handlers["mailbox_open_letter"]({"letter_id": pulse_letter["letter_id"]})
    assert reread_pulse["opened_via"] == "pulse"
    assert reread_pulse["opened_tick_id"] == pulse_res.tick_id
    assert reread_pulse["opened_turn_id"] is None

    listing = turn_handlers["mailbox_list"]({})
    by_id = {row["letter_id"]: row for row in listing["inbound"]}
    assert by_id[pulse_letter["letter_id"]]["opened_by_me"] is True
    assert by_id[pulse_letter["letter_id"]]["opened_via"] == "pulse"
    assert by_id[pulse_letter["letter_id"]]["opened_tick_id"] == pulse_res.tick_id
    assert by_id[pulse_letter["letter_id"]]["opened_turn_id"] is None
    assert by_id[pulse_letter["letter_id"]]["opened_at_utc"] == "2026-12-05T02:57:00Z"

    assert by_id[chat_letter["letter_id"]]["opened_by_me"] is True
    assert by_id[chat_letter["letter_id"]]["opened_via"] == "turn"
    assert by_id[chat_letter["letter_id"]]["opened_turn_id"] == "turn_chat_42"
    assert by_id[chat_letter["letter_id"]]["opened_tick_id"] is None

    assert by_id[unopened["letter_id"]]["opened_by_me"] is False
    assert by_id[unopened["letter_id"]]["opened_via"] is None
    assert by_id[unopened["letter_id"]]["opened_at_utc"] is None


def test_external_host_approved_mailbox_drafts_allowed_when_outbound_closed(tmp_path: Path) -> None:
    """`allow_external_mailbox_drafts: true` permits host-approved external replies while `outbound.enabled` stays False."""
    import pytest

    from companion.guards.killswitch import (
        OutboundOff,
        external_mailbox_drafts_enabled,
        outbound_enabled,
        require_outbound,
    )
    from companion.memory.mailbox import DELIVERY_MODE_EXTERNAL

    env = _setup_isolated_env(tmp_path)
    t0 = dt.datetime(2026, 12, 15, 16, 0, 0, tzinfo=dt.timezone.utc)
    out_cfg = tmp_path / "outbound.json"
    out_cfg.write_text(
        json.dumps({"enabled": False, "allow_external_mailbox_drafts": True}),
        encoding="utf-8",
    )

    # Autonomous outbound kill switch stays strictly OFF; only host-approved mailbox drafts unlock.
    assert outbound_enabled(out_cfg) is False
    assert external_mailbox_drafts_enabled(out_cfg) is True
    with pytest.raises(OutboundOff):
        require_outbound(out_cfg)

    ext_in = receive_inbound_letter(
        sender="penpal",
        subject="Hello from outside",
        body="How are things in the house?",
        delivery_mode=DELIVERY_MODE_EXTERNAL,
        mailbox_dir=env["mailbox_dir"],
        now_utc=t0,
    )

    client = StrictScriptedLLMClient(
        [],
        [
            _complete_res(
                "",
                tool_calls=(
                    ToolCall("d0", "mailbox_enable_outbound_mode", {}),
                    ToolCall("d1", "mailbox_open_letter", {"letter_id": ext_in["letter_id"]}),
                    ToolCall("d2", "load_block", {"block_id": "positions"}),
                    ToolCall(
                        "d3",
                        "mailbox_queue_letter",
                        {"recipient": "thirdparty", "subject": "Redirect", "body": "Blocked anti-laundering"},
                    ),
                    ToolCall(
                        "d4",
                        "mailbox_queue_letter",
                        {"recipient": "penpal", "subject": "Re: Hello", "body": "Warm reply staged for host approval."},
                    ),
                ),
            ),
            _complete_res('{"decision": "done"}'),
        ],
    )
    res = run_mailbox_cycle(
        trigger="manual",
        skip_when_no_unopened=False,
        client=client,
        models_cfg=load_models_config(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        mailbox_dir=env["mailbox_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["comp_cfg"],
        outbound_cfg_path=out_cfg,
        now_fn=lambda: t0 + dt.timedelta(minutes=5),
    )
    assert res.ran is True
    assert "wrote" in res.actions_taken

    tool_results = {
        m["tool_call_id"]: json.loads(m["content"])
        for m in client.complete_calls[1]["messages"]
        if m.get("role") == "tool"
    }
    assert tool_results["d0"]["ok"] is True
    assert tool_results["d0"]["mode"] == "external_host_approved_drafts"
    assert tool_results["d1"]["ok"] is True
    # Air-gap preserved: memory tools remain disabled once external mode is active.
    assert tool_results["d2"]["status"] == "refused"
    # Anti-laundering preserved: cannot reply to a third party in the same wake.
    assert tool_results["d3"]["status"] == "refused"
    # Reply to original external sender stages as awaiting_host_approval (zero network send).
    assert tool_results["d4"]["status"] == "awaiting_host_approval"
    assert tool_results["d4"]["recipient"] == "penpal"


def test_mailbox_loop_auto_approves_whitelisted_recipient_while_outbound_off(tmp_path: Path) -> None:
    """`mailbox_auto_approve_recipients` auto-approves whitelisted replies in mailbox wakes with outbound off."""
    from companion.guards.killswitch import outbound_enabled
    from companion.memory.mailbox import DELIVERY_MODE_EXTERNAL

    env = _setup_isolated_env(tmp_path)
    t0 = dt.datetime(2026, 12, 16, 16, 0, 0, tzinfo=dt.timezone.utc)
    out_cfg = tmp_path / "outbound.json"
    out_cfg.write_text(
        json.dumps(
            {
                "enabled": False,
                "allow_external_mailbox_drafts": False,
                "mailbox_auto_approve_recipients": ["whitelisted_peer"],
            }
        ),
        encoding="utf-8",
    )
    assert outbound_enabled(out_cfg) is False

    ext_in = receive_inbound_letter(
        sender="whitelisted_peer",
        subject="Auto-approve test",
        body="Checking auto-approved reply flow.",
        delivery_mode=DELIVERY_MODE_EXTERNAL,
        mailbox_dir=env["mailbox_dir"],
        now_utc=t0,
    )

    client = StrictScriptedLLMClient(
        [],
        [
            _complete_res(
                "",
                tool_calls=(
                    ToolCall("a0", "mailbox_enable_outbound_mode", {}),
                    ToolCall("a1", "mailbox_open_letter", {"letter_id": ext_in["letter_id"]}),
                    ToolCall(
                        "a2",
                        "mailbox_queue_letter",
                        {
                            "recipient": "whitelisted_peer",
                            "subject": "Re: Auto-approve test",
                            "body": "Reply ready for direct pull pickup.",
                        },
                    ),
                ),
            ),
            _complete_res('{"decision": "done"}'),
        ],
    )
    res = run_mailbox_cycle(
        trigger="manual",
        skip_when_no_unopened=False,
        client=client,
        models_cfg=load_models_config(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        mailbox_dir=env["mailbox_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["comp_cfg"],
        outbound_cfg_path=out_cfg,
        now_fn=lambda: t0 + dt.timedelta(minutes=5),
    )
    assert res.ran is True
    assert "wrote" in res.actions_taken
    tool_results = {
        m["tool_call_id"]: json.loads(m["content"])
        for m in client.complete_calls[1]["messages"]
        if m.get("role") == "tool"
    }
    assert tool_results["a0"]["mode"] == "external_host_approved_drafts"
    assert tool_results["a2"]["status"] == "approved_to_carry"
    assert tool_results["a2"]["auto_approved"] is True


def test_mailbox_loop_search_archive_does_not_pass_invalid_library_dir(tmp_path: Path) -> None:
    """Regression: `_handle_search_archive` must call `search_archive` without invalid `library_dir` kwarg."""
    env = _setup_isolated_env(tmp_path)
    t0 = dt.datetime(2026, 12, 17, 19, 0, 0, tzinfo=dt.timezone.utc)
    out_cfg = tmp_path / "outbound.json"
    out_cfg.write_text(json.dumps({"enabled": False}), encoding="utf-8")

    client = StrictScriptedLLMClient(
        [],
        [
            _complete_res(
                "",
                tool_calls=(
                    ToolCall("s1", "search_archive", {"query": "anything"}),
                ),
            ),
            _complete_res('{"decision": "done"}'),
        ],
    )
    res = run_mailbox_cycle(
        trigger="manual",
        skip_when_no_unopened=False,
        client=client,
        models_cfg=load_models_config(),
        turns_db_path=env["turns_db"],
        locks_db_path=env["locks_db"],
        shelf_dir=env["shelf_dir"],
        library_dir=env["library_dir"],
        mailbox_dir=env["mailbox_dir"],
        stats_dir=env["stats_dir"],
        logs_dir=env["logs_dir"],
        switches_dir=env["switches_dir"],
        companion_cfg_path=env["comp_cfg"],
        outbound_cfg_path=out_cfg,
        now_fn=lambda: t0,
    )
    assert res.ran is True
    assert "read_memory" in res.actions_taken
    tool_results = {
        m["tool_call_id"]: json.loads(m["content"])
        for m in client.complete_calls[1]["messages"]
        if m.get("role") == "tool"
    }
    assert "error" not in tool_results["s1"]


