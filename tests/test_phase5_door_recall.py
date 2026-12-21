"""Offline tests for Phase 5 v1: Multi-Door Recall Tiers & Default-Deny Cross-Door Policy.

Covers:
1. Five distinct doors (`home`, `discord_living_room`, `discord_residents`,
   `discord_humans_general`, `mailbox_letters`) default-deny (`enabled=False`), explicit
   allowlists, caps, resolved config, and deterministic `allowlist_version`.
2. Filter-before-scoring invariant: forbidden/unallowlisted/other-owner items are NEVER
   scored and NEVER returned.
3. Pointer-default cross-door; verbatim quotes ONLY for commitment/refusal/position + own
   words + verified against `turns.sqlite`; generated summaries outside `provenance` &
   egress-checked.
4. Privacy walls: `diary`, `letters` outside `mailbox_letters`, `confidences`, `credentials`,
   `cosmology`, `scratchpad` never cross; `mailbox_correspondence` inside `mailbox_letters`
   only for own correspondence with `third_party_provenance`; family stores blocked on
   `discord_residents`/`discord_humans_general`; guest door scoped strictly to guest sessions.
5. Metadata-only audit log on EVERY attempt incl. refusals (`door_recall_audit.jsonl`):
   keyed HMAC `query_hash` (never raw query), `miss_count` vs `withheld_counts` split,
   per-door Stage 1 `OmissionReceipt`, and `silent_by_choice` typed outcome.
6. Allowlist widening governance: requires active committed Stage 2 approval receipt with
   exact scope digest; autonomous path hard-refused (`resident_cannot_widen_own_door_silently`);
   revoked/mismatched receipts refused; narrowing allowed cleanly.
7. Merge-neutrality proof (`active_tools` default exact 54, zero new resident-facing tools).
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any

import pytest

from companion.guards.approval_receipts import (
    begin_approval_receipt,
    build_source_ref,
    commit_approval_receipt,
    digest_payload,
    revoke_host_approval_receipt,
)
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.guards.tool_manifest import generate_home_chat_manifest
from companion.memory.continuity_map import build_verified_quote_row
from companion.memory.door_recall import (
    DEFAULT_DOOR_RECALL_POLICIES,
    DOOR_RECALL_AUDIT_FILENAME,
    VALID_RECALL_DOORS,
    DoorRecallIndex,
    DoorRecallPolicy,
    build_door_widening_scope,
    get_default_door_policy,
    query_door_recall,
    widen_door_allowlist,
)


def _now() -> dt.datetime:
    return dt.datetime(2026, 12, 21, 21, 0, 0, tzinfo=dt.timezone.utc)


def _read_audit_lines(stats_dir: Path) -> list[dict[str, Any]]:
    apath = stats_dir / DOOR_RECALL_AUDIT_FILENAME
    if not apath.is_file():
        return []
    return [json.loads(ln) for ln in apath.read_text(encoding="utf-8").splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# 1. Five Doors Default-Deny, Policy Validation & Privacy Refusal
# ---------------------------------------------------------------------------


def test_five_doors_default_deny_and_forbidden_stores_refused_in_policy() -> None:
    assert VALID_RECALL_DOORS == {
        "home",
        "discord_living_room",
        "discord_residents",
        "discord_humans_general",
        "mailbox_letters",
    }
    for d in VALID_RECALL_DOORS:
        p = get_default_door_policy(d)
        assert p is not None
        assert p.enabled is False  # merge-neutral default closed!
        assert p.allowlist_version.startswith("alv1_")
        assert "pointer" in p.allowed_content_tiers

    # Confidential stores can NEVER be allowlisted on any door!
    for bad_store in ("diary", "cosmology", "scratchpad", "credentials", "confidences", ".env"):
        with pytest.raises(PermissionError, match="compaction_forbidden_store"):
            DoorRecallPolicy(door_id="home", enabled=True, allowed_stores=frozenset({bad_store}))

    # Mailbox letters CANNOT be allowlisted outside `mailbox_letters`!
    with pytest.raises(PermissionError, match="compaction_forbidden_store"):
        DoorRecallPolicy(
            door_id="discord_living_room",
            enabled=True,
            allowed_stores=frozenset({"mailbox_correspondence"}),
        )

    # Family stores CANNOT be allowlisted on non-family Discord doors!
    with pytest.raises(PermissionError, match="family_store_forbidden_on_non_family_door"):
        DoorRecallPolicy(
            door_id="discord_residents",
            enabled=True,
            allowed_stores=frozenset({"porch_summary_living_room"}),
        )


# ---------------------------------------------------------------------------
# 2. Filter-Before-Scoring, Miss vs Withheld Split, Closed Door & Audit Hygiene
# ---------------------------------------------------------------------------


def test_filter_before_scoring_miss_vs_withheld_and_metadata_only_audit(tmp_path: Path) -> None:
    stats_dir = tmp_path / "stats"
    idx = DoorRecallIndex()
    secret_query_canary = "SUPER_PRIVATE_QUERY_CANARY_6611"

    # Populate `discord_residents` door with 5 items: 1 eligible match, 1 eligible miss,
    # 1 confidential diary item, 1 unallowlisted family item, 1 other_owner item.
    idx.add_item(
        door_id="discord_residents",
        item_id="ok_match",
        store="positions",
        owner_id="azoth",
        timestamp_utc="2026-12-21T18:00:00Z",
        searchable_tokens=["continuity", "eviction", "stage4"],
        counts={"revisions": 1},
    )
    idx.add_item(
        door_id="discord_residents",
        item_id="ok_miss",
        store="threads",
        owner_id="azoth",
        timestamp_utc="2026-12-21T18:05:00Z",
        searchable_tokens=["unrelated", "garden"],
    )
    idx.add_item(
        door_id="discord_residents",
        item_id="blocked_diary",
        store="diary",
        owner_id="azoth",
        timestamp_utc="2026-12-21T18:10:00Z",
        searchable_tokens=["continuity"],
    )
    idx.add_item(
        door_id="discord_residents",
        item_id="blocked_family",
        store="porch_summary_living_room",
        owner_id="azoth",
        timestamp_utc="2026-12-21T18:15:00Z",
        searchable_tokens=["continuity"],
    )
    idx.add_item(
        door_id="discord_residents",
        item_id="blocked_other",
        store="positions",
        owner_id="morgana",
        timestamp_utc="2026-12-21T18:20:00Z",
        searchable_tokens=["continuity"],
    )

    # A. Default closed door -> `door_closed`, 0 items scored, refusal STILL audited!
    scored_ids: list[str] = []

    def _tracking_scorer(qtoks: set[str], item: dict[str, Any]) -> float:
        scored_ids.append(str(item["id"]))
        return 1.0 if (qtoks & set(item["searchable_tokens"])) else 0.0

    closed_res = query_door_recall(
        index=idx,
        door_id="discord_residents",
        policy=DEFAULT_DOOR_RECALL_POLICIES["discord_residents"],  # enabled=False!
        query=secret_query_canary,
        resident_id="azoth",
        actor="azoth",
        requester="discord_wake",
        scorer=_tracking_scorer,
        stats_dir=stats_dir,
        now_utc=_now(),
    )
    assert closed_res["outcome"] == "door_closed"
    assert closed_res["candidates"] == []
    assert scored_ids == []  # ZERO items scored on closed door!
    assert closed_res["withheld_counts"]["door_closed"] == 5

    # B. Enabled policy -> filter runs BEFORE scoring: ONLY ok_match & ok_miss reach scorer!
    open_policy = DoorRecallPolicy(
        door_id="discord_residents",
        enabled=True,
        allowed_stores=frozenset({"positions", "threads"}),
        allowed_content_tiers=frozenset({"pointer"}),
        max_candidates=10,
        max_returned=3,
    )
    res = query_door_recall(
        index=idx,
        door_id="discord_residents",
        policy=open_policy,
        query=f"continuity {secret_query_canary}",
        resident_id="azoth",
        actor="azoth",
        requester="discord_wake",
        scorer=_tracking_scorer,
        stats_dir=stats_dir,
        now_utc=_now(),
    )
    assert res["delivery_mode"] == "candidates_not_injected"
    assert res["outcome"] == "candidates_returned"
    assert scored_ids == ["ok_match", "ok_miss"]  # Denied items NEVER scored!
    assert res["returned_ids"] == ["ok_match"]
    assert res["candidates"][0]["content_tier"] == "pointer"
    assert res["miss_count"] == 1
    assert res["withheld_counts"]["withheld_confidential"] == 1
    assert res["withheld_counts"]["not_allowlisted"] == 1
    assert res["withheld_counts"]["other_owner"] == 1
    assert res["withheld_total"] == 3
    assert 'surface="door_recall"' in res["omission_line"]
    assert 'door_id="discord_residents"' in res["omission_line"]

    # C. Resident-chosen silence -> typed `silent_by_choice`, audited!
    sil_res = query_door_recall(
        index=idx,
        door_id="discord_residents",
        policy=open_policy,
        query="anything",
        resident_id="azoth",
        actor="azoth",
        requester="discord_wake",
        resident_chose_silence=True,
        stats_dir=stats_dir,
        now_utc=_now(),
    )
    assert sil_res["outcome"] == "silent_by_choice"

    # Audit log has ALL 3 attempts (refusal, match, silence) and ZERO raw query canary!
    audit_lines = _read_audit_lines(stats_dir)
    assert len(audit_lines) == 3
    assert [a["outcome"] for a in audit_lines] == [
        "door_closed",
        "candidates_returned",
        "silent_by_choice",
    ]
    assert secret_query_canary not in (stats_dir / DOOR_RECALL_AUDIT_FILENAME).read_text(encoding="utf-8")


# ---------------------------------------------------------------------------
# 3. Verbatim Own-Words-Only Quotes, Generated Summary Outside Provenance,
#    Mailbox Correspondence & Guest Isolation
# ---------------------------------------------------------------------------


def test_verbatim_own_words_generated_outside_provenance_mailbox_and_guest_scope(
    tmp_path: Path,
) -> None:
    turns_db = tmp_path / "turns.sqlite"
    stats_dir = tmp_path / "stats"
    t0 = _now()
    con = open_turns_db(turns_db)
    try:
        create_session(con, session_id="sess_q", title="Quotes", owner_username="sofia")
        own_turn = create_turn(
            con,
            session_id="sess_q",
            role="assistant",
            status="done",
            content="I will keep the doorway read-only until inspected.",
            started_at=t0.timestamp(),
            finished_at=t0.timestamp(),
            created_at_utc="2026-12-21T21:00:00Z",
            speaker_username_at_turn="azoth",
        )
        other_turn = create_turn(
            con,
            session_id="sess_q",
            role="user",
            status="done",
            content="Sofia's commitment wording here.",
            started_at=t0.timestamp() + 10,
            finished_at=t0.timestamp() + 10,
            created_at_utc="2026-12-21T21:00:10Z",
            speaker_username_at_turn="sofia",
        )
    finally:
        con.close()

    q_own = build_verified_quote_row(
        commitment_kind="commitment",
        turn_id=own_turn["turn_id"],
        quote_text="keep the doorway read-only until inspected",
        turns_db_path=turns_db,
    )
    q_other = build_verified_quote_row(
        commitment_kind="commitment",
        turn_id=other_turn["turn_id"],
        quote_text="Sofia's commitment wording here.",
        turns_db_path=turns_db,
    )

    idx = DoorRecallIndex()
    idx.add_item(
        door_id="discord_living_room",
        item_id="item_own_quote",
        store="positions",
        owner_id="azoth",
        timestamp_utc="2026-12-21T21:00:00Z",
        searchable_tokens=["doorway", "commitment"],
        quote_row=q_own,
        quote_author_id="azoth",
        generated_summary="Short generated orientation summary.",
    )
    idx.add_item(
        door_id="discord_living_room",
        item_id="item_other_quote",
        store="positions",
        owner_id="azoth",
        timestamp_utc="2026-12-21T21:00:10Z",
        searchable_tokens=["doorway", "commitment"],
        quote_row=q_other,
        quote_author_id="sofia",  # NOT Azoth's own words -> must stay pointer-only!
    )

    lr_policy = DoorRecallPolicy(
        door_id="discord_living_room",
        enabled=True,
        allowed_stores=frozenset({"positions"}),
        allowed_content_tiers=frozenset({"pointer", "verified_quote", "generated_summary"}),
        allow_verbatim_own_words_only=True,
        max_returned=5,
    )

    # Verified quote allowed ONLY for own words!
    res_q = query_door_recall(
        index=idx,
        door_id="discord_living_room",
        policy=lr_policy,
        query="doorway commitment",
        resident_id="azoth",
        actor="azoth",
        requester="discord_wake",
        requested_content_tier="verified_quote",
        turns_db_path=turns_db,
        stats_dir=stats_dir,
        now_utc=t0,
    )
    by_id = {c["id"]: c for c in res_q["candidates"]}
    assert by_id["item_own_quote"]["content_tier"] == "verified_quote"
    assert by_id["item_own_quote"]["is_quote"] is True
    assert by_id["item_other_quote"]["content_tier"] == "pointer"
    assert "verbatim_text" not in by_id["item_other_quote"]

    # Generated summary sits strictly outside `provenance`!
    res_g = query_door_recall(
        index=idx,
        door_id="discord_living_room",
        policy=lr_policy,
        query="doorway",
        resident_id="azoth",
        actor="azoth",
        requester="discord_wake",
        requested_content_tier="generated_summary",
        stats_dir=stats_dir,
        now_utc=t0,
    )
    cand_g = [c for c in res_g["candidates"] if c["id"] == "item_own_quote"][0]
    assert cand_g["provenance"]["contains_generated_prose"] is False
    assert cand_g["generated_summary"]["generated"] is True
    assert cand_g["generated_summary"]["outside_provenance"] is True

    # Mailbox correspondence allowed ONLY inside `mailbox_letters` for own correspondence with third-party provenance!
    idx.add_item(
        door_id="mailbox_letters",
        item_id="mail_own",
        store="mailbox_correspondence",
        owner_id="azoth",
        participants=["azoth", "mochi"],
        timestamp_utc="2026-12-21T20:00:00Z",
        searchable_tokens=["letter", "porch"],
        third_party_provenance={"sender": "mochi", "verified_correspondent": True},
    )
    idx.add_item(
        door_id="mailbox_letters",
        item_id="mail_not_mine",
        store="mailbox_correspondence",
        owner_id="morgana",
        participants=["morgana", "mochi"],
        timestamp_utc="2026-12-21T20:05:00Z",
        searchable_tokens=["letter", "porch"],
        third_party_provenance={"sender": "mochi", "verified_correspondent": True},
    )
    mb_policy = DoorRecallPolicy(
        door_id="mailbox_letters",
        enabled=True,
        allowed_stores=frozenset({"mailbox_correspondence"}),
        allowed_content_tiers=frozenset({"pointer"}),
    )
    res_mb = query_door_recall(
        index=idx,
        door_id="mailbox_letters",
        policy=mb_policy,
        query="letter porch",
        resident_id="azoth",
        actor="azoth",
        requester="mailbox_wake",
        stats_dir=stats_dir,
        now_utc=t0,
    )
    assert res_mb["returned_ids"] == ["mail_own"]
    assert res_mb["withheld_counts"]["other_owner"] == 1
    assert res_mb["candidates"][0]["provenance"]["third_party_provenance"]["sender"] == "mochi"

    # Guest isolation: guest sees ONLY their own guest sessions, never primary or other guest!
    idx.add_item(
        door_id="home",
        item_id="guest_own_sess",
        store="turns_guest",
        owner_id="azoth",
        guest_owner_username="lucas",
        session_id="sess_lucas_1",
        timestamp_utc="2026-12-21T20:00:00Z",
        searchable_tokens=["hello"],
    )
    idx.add_item(
        door_id="home",
        item_id="primary_sess",
        store="turns_guest",
        owner_id="azoth",
        guest_owner_username="",
        session_id="sess_sofia_1",
        timestamp_utc="2026-12-21T20:01:00Z",
        searchable_tokens=["hello"],
    )
    guest_policy = DoorRecallPolicy(
        door_id="home",
        enabled=True,
        allowed_stores=frozenset({"turns_guest"}),
        allowed_content_tiers=frozenset({"pointer"}),
        guest_only=True,
    )
    res_guest = query_door_recall(
        index=idx,
        door_id="home",
        policy=guest_policy,
        query="hello",
        resident_id="azoth",
        actor="lucas",
        requester="guest_chat",
        is_guest=True,
        guest_username="lucas",
        guest_session_ids=["sess_lucas_1"],
        stats_dir=stats_dir,
        now_utc=t0,
    )
    assert res_guest["returned_ids"] == ["guest_own_sess"]
    assert res_guest["withheld_counts"]["other_owner"] == 1


# ---------------------------------------------------------------------------
# 4. Allowlist Widening Governance (Stage 2 Approval Receipt Scope Digest)
# ---------------------------------------------------------------------------


def test_allowlist_widening_requires_stage2_approval_receipt_and_blocks_autonomous_widening(
    tmp_path: Path,
) -> None:
    approvals_dir = tmp_path / "approvals"
    old_p = DEFAULT_DOOR_RECALL_POLICIES["discord_residents"]
    wider_p = DoorRecallPolicy(
        door_id="discord_residents",
        enabled=True,
        allowed_stores=frozenset({"discord_residents_record", "positions", "threads", "interests"}),
        allowed_content_tiers=frozenset({"pointer"}),
        max_candidates=12,
        max_returned=3,
    )

    # 1. Autonomous resident path CANNOT widen own door silently!
    with pytest.raises(PermissionError, match="resident_cannot_widen_own_door_silently"):
        widen_door_allowlist(
            old_policy=old_p,
            proposed_policy=wider_p,
            actor_channel="autonomous_path",
            approvals_dir=approvals_dir,
        )

    # 2. Missing approval receipt -> refused!
    with pytest.raises(PermissionError, match="door_widening_requires_valid_approval_receipt"):
        widen_door_allowlist(
            old_policy=old_p,
            proposed_policy=wider_p,
            actor_channel="web_host",
            approval_receipt_id="",
            approvals_dir=approvals_dir,
        )

    # 3. Committed Stage 2 approval receipt covering exact scope digest -> approved!
    scope = build_door_widening_scope(
        old_policy=old_p,
        proposed_policy=wider_p,
        entity_slug="azoth",
        now_utc=_now(),
    )
    pending = begin_approval_receipt(
        op_key="door_recall:widen:discord_residents",
        writer_module="companion.guards.approval_receipts.standing_opt_in",
        approver_username="sofia",
        approver_channel="web_host",
        approver_verified_by="server_session",
        resolved_effective_scope=scope,
        payload_sha256=digest_payload(scope),
        source_ref=build_source_ref(ref_type="turn_id", ref_id="turn_optin_1"),
        revocable=True,
        revocable_by="revoke_approval_receipt",
        approvals_dir=approvals_dir,
        now_utc=_now(),
    )
    committed = commit_approval_receipt(
        pending["receipt_id"],
        approvals_dir=approvals_dir,
        now_utc=_now(),
    )
    ok = widen_door_allowlist(
        old_policy=old_p,
        proposed_policy=wider_p,
        actor_channel="web_host",
        approval_receipt_id=committed["receipt_id"],
        entity_slug="azoth",
        approvals_dir=approvals_dir,
        now_utc=_now(),
    )
    assert ok["approved"] is True
    assert ok["widening"] is True
    assert ok["new_allowlist_version"] == wider_p.allowlist_version

    # 4. Further widening NOT covered by old receipt -> scope mismatch refused!
    even_wider = DoorRecallPolicy(
        door_id="discord_residents",
        enabled=True,
        allowed_stores=frozenset({"discord_residents_record", "positions", "threads", "interests", "mistakes"}),
        allowed_content_tiers=frozenset({"pointer"}),
        max_candidates=12,
        max_returned=3,
    )
    with pytest.raises(PermissionError, match="door_widening_scope_mismatch"):
        widen_door_allowlist(
            old_policy=old_p,
            proposed_policy=even_wider,
            actor_channel="web_host",
            approval_receipt_id=committed["receipt_id"],
            entity_slug="azoth",
            approvals_dir=approvals_dir,
            now_utc=_now(),
        )

    # 5. Revoked receipt -> refused!
    revoke_host_approval_receipt(
        committed["receipt_id"],
        approver_username="sofia",
        approver_channel="web_host",
        approver_verified_by="server_session",
        reason_code="revoked_test",
        approvals_dir=approvals_dir,
        now_utc=_now(),
    )
    with pytest.raises(PermissionError, match="door_widening_requires_valid_approval_receipt"):
        widen_door_allowlist(
            old_policy=old_p,
            proposed_policy=wider_p,
            actor_channel="web_host",
            approval_receipt_id=committed["receipt_id"],
            entity_slug="azoth",
            approvals_dir=approvals_dir,
            now_utc=_now(),
        )

    # 6. Narrowing (disabling / shrinking) allowed safely without widening receipt!
    narrowed = widen_door_allowlist(
        old_policy=wider_p,
        proposed_policy=old_p,
        actor_channel="web_host",
        approvals_dir=approvals_dir,
    )
    assert narrowed["approved"] is True
    assert narrowed["widening"] is False


# ---------------------------------------------------------------------------
# 5. Phase 5 Follow-Up Invariants: Zero Phantom Closed Count, Narrowed Defaults,
#    Unowned Item Default-Deny, Ephemeral HMAC & Isolated 54-Tool Baseline
# ---------------------------------------------------------------------------


def test_phase5_followup_closed_zero_narrowed_defaults_and_unowned_default_deny(
    tmp_path: Path,
) -> None:
    stats_dir = tmp_path / "stats"

    # 1. Closed door with 0 indexed items -> withheld_counts["door_closed"] == 0 (NO phantom 1!).
    empty_idx = DoorRecallIndex()
    closed_empty = query_door_recall(
        index=empty_idx,
        door_id="discord_humans_general",
        policy=DEFAULT_DOOR_RECALL_POLICIES["discord_humans_general"],
        query="hello",
        resident_id="azoth",
        actor="azoth",
        requester="discord_wake",
        stats_dir=stats_dir,
        now_utc=_now(),
    )
    assert closed_empty["outcome"] == "door_closed"
    assert closed_empty["withheld_counts"]["door_closed"] == 0
    assert closed_empty["withheld_total"] == 0

    # 2. Narrowed explicit defaults (all still enabled=False, runtime_loader_wired=False).
    lr = DEFAULT_DOOR_RECALL_POLICIES["discord_living_room"]
    assert lr.enabled is False
    assert lr.allowed_stores == frozenset(
        {"porch_summary_living_room", "discord_living_room_record", "positions"}
    )
    assert lr.resolved_config["runtime_loader_wired"] is False

    mb = DEFAULT_DOOR_RECALL_POLICIES["mailbox_letters"]
    assert mb.enabled is False
    assert mb.allowed_stores == frozenset({"mailbox_correspondence", "people"})
    assert mb.resolved_config["runtime_loader_wired"] is False

    # 3. Unowned items refused in `add_item` AND withheld default-deny if ever injected directly!
    with pytest.raises(ValueError, match="owner_id must be non-empty"):
        empty_idx.add_item(
            door_id="discord_residents",
            item_id="unowned_bad",
            store="positions",
            owner_id="",
            timestamp_utc="2026-12-21T21:00:00Z",
            searchable_tokens=["test"],
        )

    # Defense-in-depth: even if an unowned dict is manually placed in the index, filter withholds it!
    empty_idx._by_door["discord_residents"].append(
        {
            "door_id": "discord_residents",
            "id": "injected_unowned",
            "store": "positions",
            "owner_id": "",
            "timestamp_utc": "2026-12-21T21:00:00Z",
            "searchable_tokens": ["test"],
            "counts": {},
            "source_ref": {},
            "quote_row": None,
            "quote_author_id": "",
            "generated_summary": "",
            "third_party_provenance": None,
            "participants": [],
            "guest_owner_username": "",
            "session_id": "",
            "is_confidential": False,
        }
    )
    open_res_policy = DoorRecallPolicy(
        door_id="discord_residents",
        enabled=True,
        allowed_stores=frozenset({"positions"}),
        allowed_content_tiers=frozenset({"pointer"}),
    )
    res_unowned = query_door_recall(
        index=empty_idx,
        door_id="discord_residents",
        policy=open_res_policy,
        query="test",
        resident_id="azoth",
        actor="azoth",
        requester="discord_wake",
        stats_dir=stats_dir,
        now_utc=_now(),
    )
    assert res_unowned["outcome"] == "withheld_all"
    assert res_unowned["returned_ids"] == []
    assert res_unowned["withheld_counts"]["other_owner"] == 1


def test_phase5_v1_adds_zero_resident_facing_tools_active_tools_remains_54() -> None:
    """Default isolated scaffold active_tools is exact 54 (live resident inventory may differ by chip/config)."""
    saved_free = os.environ.pop("GEMINI_API_KEY_FREE", None)
    try:
        manifest = generate_home_chat_manifest(is_primary=True)
        names = [str(entry["tool_name"]) for entry in manifest["tools"]]
        assert manifest["tool_count"] == 54
        assert len(names) == 54
        for forbidden in (
            "door_recall",
            "query_door_recall",
            "widen_door_allowlist",
            "cross_door_search",
        ):
            assert forbidden not in names
    finally:
        if saved_free is not None:
            os.environ["GEMINI_API_KEY_FREE"] = saved_free
