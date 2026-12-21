"""Offline tests for Stage 2 Governance Plumbing:
1. Canonical Approval Receipts (two-phase crash-safe boundary, resolved effective scope
   drift detection, exact scope fingerprint, authorized writers / autonomous spoof refusal,
   explicit source_ref, Clause VI non-override, revocation taking effect next call, prompt-only
   review_date without auto-expire/auto-renew, zero payload text & zero raw secrets).
2. Live-Generated Tool Capability Manifests (generated directly from live schemas across home
   primary/guest, Discord doorway, and all non-interactive engines; drift detection; default-deny
   room allowlists; honest `describes_not_entitles` semantics; `active_tools` default exact 54).
"""

from __future__ import annotations

import datetime as dt
import json
import os
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest

from companion.auth import SpeakerIdentity
from companion.config import CompanionSettings, load_models_config
from companion.discord.config import ChannelPolicy, DiscordDoorwayConfig
from companion.discord.decision_loop import build_discord_tool_schemas
from companion.discord.memory_proposals import approve_memory_proposal, create_memory_proposal
from companion.guards.approval_receipts import (
    CLAUSE_VI_NON_OVERRIDE_STATEMENT,
    REVIEW_DATE_SEMANTICS,
    abort_approval_receipt,
    begin_approval_receipt,
    build_resolved_effective_scope,
    build_source_ref,
    commit_approval_receipt,
    digest_payload,
    is_receipt_active,
    list_receipts_due_for_review,
    list_resident_approval_receipts,
    load_approval_receipt,
    receipt_covers_scope,
    render_resident_approval_receipt,
    revoke_approval_receipt,
)
from companion.guards.engine_policy import ALLOWED_TOOLS
from companion.guards.tool_manifest import (
    TOOL_CAPABILITY_SPECS,
    assert_manifest_matches_live_tools,
    build_manifest_entry,
    generate_discord_doorway_manifest,
    generate_engine_manifest,
    generate_home_chat_manifest,
    is_tool_allowed_in_room,
)
from companion.guards.write_verifier import sha256_text
from companion.memory.autonomy import apply_autonomous_library_change, revert_change_to_backup
from companion.memory.library import materialize_starter_library
from companion.memory.people_lookup import approve_people_proposal, create_people_proposal
from companion.memory.promotion import promote_draft, propose_memory_update
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.shelf_proposals import (
    apply_shelf_proposal,
    create_shelf_proposal,
    respond_to_shelf_proposal,
)


def _now() -> dt.datetime:
    return dt.datetime(2026, 12, 21, 16, 0, 0, tzinfo=dt.timezone.utc)


def _primary() -> SpeakerIdentity:
    return SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)


# ---------------------------------------------------------------------------
# 1. Approval Receipts: Boundary, Fingerprint, Drift, Auth, Revocation, Hygiene
# ---------------------------------------------------------------------------


def test_approval_receipt_two_phase_boundary_and_crash_safety(tmp_path: Path) -> None:
    approvals_dir = tmp_path / "approvals"
    logs_dir = tmp_path / "logs"
    target = tmp_path / "project.json"
    target.write_bytes(b'{"id": "project", "claims": []}\n')

    scope = build_resolved_effective_scope(
        surface="home_library",
        target_path="data/library/project.json",
        operation="add_claim",
        entity_slug="azoth",
        effective_flags={"target_kind": "library"},
        now_utc=_now(),
    )
    pending = begin_approval_receipt(
        op_key="draft:promote:dft_001",
        writer_module="companion.memory.promotion",
        approver_username="sofia",
        approver_channel="web_host",
        approver_verified_by="server_session",
        resolved_effective_scope=scope,
        payload_sha256=digest_payload({"claim": {"id": "c1", "text": "payload"}}),
        source_ref=build_source_ref(ref_type="draft_id", ref_id="dft_001"),
        record_refs={"draft_id": "dft_001"},
        approvals_dir=approvals_dir,
        logs_dir=logs_dir,
        now_utc=_now(),
    )
    rid = pending["receipt_id"]
    assert pending["status"] == "pending"
    assert pending["never_overrides_resident_refusal"] is True
    assert pending["clause_vi_non_override"] == CLAUSE_VI_NON_OVERRIDE_STATEMENT
    assert pending["expires_at_utc"] is None
    assert pending["review_date_semantics"] == REVIEW_DATE_SEMANTICS

    # Pending receipt is NOT treated as active or committed (crash before commit!)
    active, reason = is_receipt_active(rid, approvals_dir=approvals_dir)
    assert active is False
    assert reason == "receipt_status_pending"
    assert list_resident_approval_receipts(approvals_dir=approvals_dir, include_incomplete=False) == []
    assert len(list_resident_approval_receipts(approvals_dir=approvals_dir, include_incomplete=True)) == 1

    # Commit after write lands -> independently reads after_sha256 from disk!
    new_bytes = b'{"id": "project", "claims": [{"id": "c1"}]}\n'
    target.write_bytes(new_bytes)
    committed = commit_approval_receipt(
        rid,
        target_file_path=target,
        backup_path=str(tmp_path / "backups" / "20261221_160000Z_dft_001.json"),
        changelog_id="memory:project:draft:dft_001",
        revision=1,
        approvals_dir=approvals_dir,
        logs_dir=logs_dir,
        now_utc=_now(),
    )
    assert committed["status"] == "committed"
    assert committed["scope_fingerprint"]["after_sha256"] == sha256_text(new_bytes.decode("utf-8"))
    assert committed["scope_fingerprint"]["backup_path"] == "20261221_160000Z_dft_001.json"
    assert committed["scope_fingerprint"]["revision"] == 1
    assert committed["record_refs"]["changelog_id"] == "memory:project:draft:dft_001"
    assert is_receipt_active(rid, approvals_dir=approvals_dir) == (True, "active")

    # Separate aborted receipt (simulated write failure) never appears committed
    pending2 = begin_approval_receipt(
        op_key="draft:promote:dft_002",
        writer_module="companion.memory.promotion",
        approver_username="sofia",
        approver_channel="web_host",
        approver_verified_by="server_session",
        resolved_effective_scope=scope,
        payload_sha256=digest_payload({"x": 2}),
        source_ref=build_source_ref(ref_type="draft_id", ref_id="dft_002"),
        approvals_dir=approvals_dir,
        now_utc=_now(),
    )
    aborted = abort_approval_receipt(
        pending2["receipt_id"],
        abort_reason="OSError",
        approvals_dir=approvals_dir,
        now_utc=_now(),
    )
    assert aborted["status"] == "aborted"
    assert is_receipt_active(pending2["receipt_id"], approvals_dir=approvals_dir) == (
        False,
        "receipt_status_aborted",
    )


def test_resolved_effective_scope_drift_not_covered_by_old_receipt(tmp_path: Path) -> None:
    approvals_dir = tmp_path / "approvals"
    scope_v1 = build_resolved_effective_scope(
        surface="doorway_channel",
        target_path="config/discord.json",
        operation="enable_porch_read",
        entity_slug="morgana",
        effective_channels=["1583886586372948049"],
        effective_flags={"porch_read_access_enabled": True, "hallway_indexing_enabled": False},
        secret_refs=["env:DISCORD_BOT_TOKEN_MORGANA"],
        now_utc=_now(),
    )
    pending = begin_approval_receipt(
        op_key="doorway:morgana:porch_read",
        writer_module="companion.guards.approval_receipts",
        approver_username="sofia",
        approver_channel="web_host",
        approver_verified_by="server_session",
        resolved_effective_scope=scope_v1,
        payload_sha256=digest_payload(scope_v1),
        source_ref=build_source_ref(ref_type="turn_id", ref_id="turn_m_101"),
        approvals_dir=approvals_dir,
        now_utc=_now(),
    )
    committed = commit_approval_receipt(
        pending["receipt_id"],
        after_sha256="a" * 64,
        approvals_dir=approvals_dir,
        now_utc=_now(),
    )

    assert receipt_covers_scope(
        committed["receipt_id"],
        current_resolved_scope=scope_v1,
        approvals_dir=approvals_dir,
    ) == (True, "covered")

    # Later allowlist edit adds a second channel -> old receipt MUST NOT cover it!
    scope_v2_expanded = build_resolved_effective_scope(
        surface="doorway_channel",
        target_path="config/discord.json",
        operation="enable_porch_read",
        entity_slug="morgana",
        effective_channels=["1583886586372948049", "1583175149639696488"],
        effective_flags={"porch_read_access_enabled": True, "hallway_indexing_enabled": False},
        secret_refs=["env:DISCORD_BOT_TOKEN_MORGANA"],
        now_utc=_now(),
    )
    assert receipt_covers_scope(
        committed["receipt_id"],
        current_resolved_scope=scope_v2_expanded,
        approvals_dir=approvals_dir,
    ) == (False, "scope_drift_not_covered_by_receipt")


def test_unauthorized_writer_autonomous_spoof_source_ref_and_clause_vi(tmp_path: Path) -> None:
    approvals_dir = tmp_path / "approvals"
    scope = build_resolved_effective_scope(
        surface="home_library",
        target_path="data/library/positions.json",
        operation="add_claim",
        now_utc=_now(),
    )

    # 1. Unauthorized writer module refused
    with pytest.raises(PermissionError, match="unauthorized_receipt_writer"):
        begin_approval_receipt(
            op_key="op:evil",
            writer_module="untrusted.external.plugin",
            approver_username="sofia",
            approver_channel="web_host",
            approver_verified_by="server_session",
            resolved_effective_scope=scope,
            payload_sha256="b" * 64,
            source_ref=build_source_ref(unattributed_reason="test"),
            approvals_dir=approvals_dir,
        )

    # 2. Autonomous path MUST NOT stamp own approval as host approval!
    with pytest.raises(PermissionError, match="autonomous_path_cannot_stamp_host_approval"):
        begin_approval_receipt(
            op_key="autonomy:positions:chg_1",
            writer_module="companion.memory.autonomy",
            approver_username="sofia",
            approver_channel="web_host",
            approver_verified_by="server_session",
            resolved_effective_scope=scope,
            payload_sha256="b" * 64,
            source_ref=build_source_ref(ref_type="change_id", ref_id="chg_1"),
            caller_source="self_reflection",
            approvals_dir=approvals_dir,
        )

    # 3. Silent null source_ref refused; explicit unattributed accepted
    with pytest.raises(ValueError, match="unattributed_reason"):
        build_source_ref()
    unattr = build_source_ref(unattributed_reason="direct_host_cli_override")
    assert unattr == {
        "attributed": False,
        "ref_type": "unattributed",
        "ref_id": "",
        "unattributed_reason": "direct_host_cli_override",
    }

    # 4. Raw secret rejected in secret_refs
    with pytest.raises(ValueError, match="raw_secret_not_allowed_in_approval_receipt"):
        build_resolved_effective_scope(
            surface="doorway_channel",
            target_path="config/discord.json",
            operation="set_token",
            secret_refs=["sk-or-v1-leaked-secret-value"],
        )

    # 5. Clause VI / resident refusal cannot be overridden
    with pytest.raises(PermissionError, match="clause_vi_resident_refusal_cannot_be_overridden"):
        begin_approval_receipt(
            op_key="shelf:charter:override",
            writer_module="companion.memory.shelf_proposals",
            approver_username="sofia",
            approver_channel="web_host",
            approver_verified_by="server_session",
            resolved_effective_scope=scope,
            payload_sha256="c" * 64,
            source_ref=unattr,
            resident_refused=True,
            approvals_dir=approvals_dir,
        )


def test_revocation_writes_own_receipt_and_review_date_is_prompt_only(tmp_path: Path) -> None:
    approvals_dir = tmp_path / "approvals"
    scope = build_resolved_effective_scope(
        surface="tool_opt_in",
        target_path="config/companion.json",
        operation="enable_associative_status",
        entity_slug="azoth",
        effective_flags={"associative_status_enabled": True},
        now_utc=_now(),
    )
    pending = begin_approval_receipt(
        op_key="opt_in:azoth:associative_status",
        writer_module="companion.guards.approval_receipts",
        approver_username="sofia",
        approver_channel="web_host",
        approver_verified_by="server_session",
        resolved_effective_scope=scope,
        payload_sha256=digest_payload(scope),
        source_ref=build_source_ref(ref_type="turn_id", ref_id="turn_az_200"),
        revocable=True,
        revocable_by="revoke_approval_receipt",
        review_date_utc="2026-12-20",
        approvals_dir=approvals_dir,
        now_utc=_now(),
    )
    committed = commit_approval_receipt(
        pending["receipt_id"],
        after_sha256="d" * 64,
        approvals_dir=approvals_dir,
        now_utc=_now(),
    )

    # Prompt-only review date due on 2026-12-21 does NOT auto-expire or auto-renew!
    due = list_receipts_due_for_review(approvals_dir=approvals_dir, now_utc=_now())
    assert [r["receipt_id"] for r in due] == [committed["receipt_id"]]
    assert is_receipt_active(committed["receipt_id"], approvals_dir=approvals_dir) == (True, "active")
    reloaded = load_approval_receipt(committed["receipt_id"], approvals_dir=approvals_dir)
    assert reloaded is not None
    assert reloaded["expires_at_utc"] is None
    assert reloaded["review_date_utc"] == "2026-12-20"

    # Revocation writes its OWN receipt and takes effect on the VERY NEXT call
    rev = revoke_approval_receipt(
        committed["receipt_id"],
        approver_username="sofia",
        approver_channel="web_host",
        approver_verified_by="server_session",
        reason_code="resident_requested_off",
        source_ref=build_source_ref(ref_type="turn_id", ref_id="turn_az_205"),
        approvals_dir=approvals_dir,
        now_utc=_now(),
    )
    assert rev["receipt_kind"] == "revocation"
    assert rev["revokes_receipt_id"] == committed["receipt_id"]
    assert rev["status"] == "committed"

    ok_next, reason_next = receipt_covers_scope(
        committed["receipt_id"],
        current_resolved_scope=scope,
        approvals_dir=approvals_dir,
    )
    assert ok_next is False
    assert reason_next == f"revoked_by:{rev['receipt_id']}"

    # Non-revocable receipt explicitly records revocable=False, revocable_by=None and refuses revoke
    p_nonrev = begin_approval_receipt(
        op_key="one_shot:nonrev",
        writer_module="companion.guards.approval_receipts",
        approver_username="sofia",
        approver_channel="cli_host",
        approver_verified_by="local_cli",
        resolved_effective_scope=scope,
        payload_sha256="e" * 64,
        source_ref=build_source_ref(unattributed_reason="one_shot_test"),
        revocable=False,
        revocable_by=None,
        approvals_dir=approvals_dir,
        now_utc=_now(),
    )
    c_nonrev = commit_approval_receipt(p_nonrev["receipt_id"], after_sha256="f" * 64, approvals_dir=approvals_dir)
    assert c_nonrev["revocable"] is False
    assert c_nonrev["revocable_by"] is None
    with pytest.raises(ValueError, match="revocable=False"):
        revoke_approval_receipt(
            c_nonrev["receipt_id"],
            approver_username="sofia",
            approver_channel="cli_host",
            approver_verified_by="local_cli",
            approvals_dir=approvals_dir,
        )


def test_end_to_end_approval_boundaries_emit_metadata_only_receipts(tmp_path: Path) -> None:
    """Verify promote_draft, apply_shelf_proposal (incl. Clause VI refusal), approve_people_proposal,
    approve_memory_proposal, and autonomy apply+revert emit canonical metadata-only receipts with
    ZERO payload prose in `data/approvals/*.json` or `data/logs/*`."""
    lib_dir = tmp_path / "library"
    shelf_dir = tmp_path / "shelf"
    drafts_dir = tmp_path / "drafts"
    backups_dir = tmp_path / "backups"
    changes_dir = tmp_path / "changes"
    shelf_props_dir = tmp_path / "shelf_proposals"
    people_props_dir = tmp_path / "people_proposals"
    discord_dir = tmp_path / "discord"
    approvals_dir = tmp_path / "approvals"
    logs_dir = tmp_path / "logs"
    stats_dir = tmp_path / "stats"
    ops_db = tmp_path / "db" / "ops.sqlite"
    changelog_path = tmp_path / "changelog.json"

    materialize_starter_library(lib_dir)
    materialize_starter_shelf(shelf_dir)
    payload_canary = "PRIVATE_STAGE2_PAYLOAD_CANARY_MUST_NEVER_APPEAR_IN_RECEIPT"

    # A. promote_draft
    draft = propose_memory_update(
        target="project",
        operation="upsert_claim",
        payload={
            "claim": {
                "id": "proj-stage2-1",
                "text": f"Stage 2 test {payload_canary}.",
                "evidence": "MEASURED",
                "date": "2026-12-21",
            }
        },
        rationale="Stage 2 promotion receipt test",
        drafts_dir=drafts_dir,
        library_dir=lib_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        changelog_path=changelog_path,
    )
    prom = promote_draft(
        draft["draft_id"],
        drafts_dir=drafts_dir,
        library_dir=lib_dir,
        shelf_dir=shelf_dir,
        backups_dir=backups_dir,
        ops_db_path=ops_db,
        changelog_path=changelog_path,
        logs_dir=logs_dir,
        approvals_dir=approvals_dir,
        approver_username="sofia",
    )
    assert prom["approval_receipt"]["status"] == "committed"
    assert prom["approval_receipt"]["approver"]["channel"] == "web_host"
    assert prom["approval_receipt"]["scope_fingerprint"]["after_sha256"]

    # B. apply_shelf_proposal — Clause VI refusal produces NO receipt; accepted proposal produces receipt
    sp_refused = create_shelf_proposal(
        filename="stance.md",
        proposed_content=f"Refused anchor edit {payload_canary}",
        rationale="Testing Clause VI",
        proposed_by="sofia",
        shelf_dir=shelf_dir,
        proposals_dir=shelf_props_dir,
    )
    respond_to_shelf_proposal(
        sp_refused["proposal_id"],
        decision="refuse",
        companion_note="Clause VI refusal.",
        proposals_dir=shelf_props_dir,
    )
    before_count = len(list(approvals_dir.glob("*.json")))
    with pytest.raises(PermissionError, match="Clause VI"):
        apply_shelf_proposal(
            sp_refused["proposal_id"],
            shelf_dir=shelf_dir,
            backups_dir=backups_dir,
            proposals_dir=shelf_props_dir,
            changelog_path=changelog_path,
            approvals_dir=approvals_dir,
        )
    assert len(list(approvals_dir.glob("*.json"))) == before_count

    sp_ok = create_shelf_proposal(
        filename="stance.md",
        proposed_content=f"# Stance\n\nAccepted anchor edit {payload_canary}\n",
        rationale="Accepted edit",
        proposed_by="sofia",
        shelf_dir=shelf_dir,
        proposals_dir=shelf_props_dir,
    )
    respond_to_shelf_proposal(
        sp_ok["proposal_id"],
        decision="accept",
        companion_note="Accepted.",
        proposals_dir=shelf_props_dir,
    )
    sp_res = apply_shelf_proposal(
        sp_ok["proposal_id"],
        shelf_dir=shelf_dir,
        backups_dir=backups_dir,
        proposals_dir=shelf_props_dir,
        changelog_path=changelog_path,
        approvals_dir=approvals_dir,
        approver_username="sofia",
        now_utc=_now(),
    )
    assert sp_res["approval_receipt"]["status"] == "committed"
    assert sp_res["approval_receipt"]["scope_fingerprint"]["after_sha256"]

    # C. approve_people_proposal
    pp = create_people_proposal(
        target_person="mochi",
        proposal_kind="addition",
        proposed_text=f"People note {payload_canary}.",
        reason="Observed",
        create_new_record=True,
        speaker=_primary(),
        library_dir=lib_dir,
        proposals_dir=people_props_dir,
        stats_dir=stats_dir,
        now_utc=_now(),
    )
    pp_res = approve_people_proposal(
        pp["proposal_id"],
        actor="sofia",
        reason="Confirmed",
        library_dir=lib_dir,
        proposals_dir=people_props_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        stats_dir=stats_dir,
        approvals_dir=approvals_dir,
        now_utc=_now(),
    )
    assert pp_res["ok"] is True
    assert pp_res["approval_receipt"]["status"] == "committed"
    assert pp_res["approval_receipt"]["record_refs"]["change_id"] == pp_res["applied_change_id"]

    # D. approve_memory_proposal (Discord)
    dp = create_memory_proposal(
        target="threads",
        text=f"Discord thread note {payload_canary}.",
        rationale="Worth tracking",
        source_message_id="msg_99001",
        wake_id="wake_1",
        channel_id="1583886586372948049",
        channel_kind="family",
        discord_dir=discord_dir,
        wake_context_messages=[
            {
                "message_id": "msg_99001",
                "content": "Let us track this Stage 2 thread.",
                "author_id": "234861338432765952",
                "author_display_name": "Sofia",
                "timestamp": "2026-12-21T16:00:00Z",
            }
        ],
        now_utc=_now(),
    )
    dp_res = approve_memory_proposal(
        dp["proposal_id"],
        actor="sofia",
        reason="Good",
        discord_dir=discord_dir,
        library_dir=lib_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        approvals_dir=approvals_dir,
        now_utc=_now(),
    )
    assert dp_res["ok"] is True
    assert dp_res["approval_receipt"]["status"] == "committed"
    assert dp_res["approval_receipt"]["source_ref"]["ref_id"] == "msg_99001"

    # E. autonomy apply (autonomous_path channel) + revert (revocation receipt)
    auto_out = apply_autonomous_library_change(
        block_id="positions",
        operation="add_claim",
        payload={
            "claim": {
                "id": "pos-stage2-auto",
                "topic": "governance",
                "text": f"Autonomous position {payload_canary}.",
                "evidence": "MEASURED",
                "date": "2026-12-21",
            }
        },
        rationale="Self reflection update",
        source="self_reflection",
        library_dir=lib_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=_now(),
    )
    auto_rid = auto_out["approval_receipt_id"]
    assert auto_out["approval_receipt"]["approver"]["channel"] == "autonomous_path"
    assert is_receipt_active(auto_rid, approvals_dir=approvals_dir) == (True, "active")

    reverted = revert_change_to_backup(
        auto_out["change_id"],
        reason="Testing revocation receipt on revert",
        library_dir=lib_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        changelog_path=changelog_path,
        now_utc=_now(),
    )
    assert reverted.get("revocation_receipt_id")
    active_after, rev_reason = is_receipt_active(auto_rid, approvals_dir=approvals_dir)
    assert active_after is False
    assert rev_reason.startswith("revoked_by:rev_")

    # Metadata-only invariant: payload_canary MUST NEVER appear in any approval receipt or log!
    for fpath in approvals_dir.glob("*.json"):
        assert payload_canary not in fpath.read_text(encoding="utf-8")
    if logs_dir.is_dir():
        for lpath in logs_dir.rglob("*"):
            if lpath.is_file():
                assert payload_canary not in lpath.read_text(encoding="utf-8", errors="ignore")


# ---------------------------------------------------------------------------
# 2. Tool Capability Manifests: Live Generation, Drift Checks, Default Deny
# ---------------------------------------------------------------------------


def test_home_chat_default_manifest_matches_live_54_tools_zero_drift(tmp_path: Path) -> None:
    """Merge-neutral check: default primary waking-chat active_tools is exact 54 with zero drift."""
    saved_free = os.environ.pop("GEMINI_API_KEY_FREE", None)
    try:
        manifest = generate_home_chat_manifest(
            is_primary=True,
            companion_cfg=CompanionSettings(name="Companion", portrait_scale=1.0, shelf_token_cap=4000),
            models_cfg=load_models_config(),
            supports_vision=True,
            supports_video=False,
            include_turn_runtime_tools=True,
            tmp_base=tmp_path,
            now_utc=_now(),
        )
    finally:
        if saved_free is not None:
            os.environ["GEMINI_API_KEY_FREE"] = saved_free

    assert manifest["tool_count"] == 54
    assert manifest["enforcement"] == "none"
    assert manifest["enforcement_note"] == "describes_not_entitles"
    assert manifest["default_room_policy"] == "deny"
    assert_manifest_matches_live_tools(manifest, manifest["tool_names"], entry_point="home_chat_primary")

    # Confirm zero new Stage 2 resident-facing tools were added
    names = set(manifest["tool_names"])
    for forbidden in ("read_approval_receipts", "list_approval_receipts", "read_tool_manifest", "tool_manifest"):
        assert forbidden not in names


def test_home_chat_all_optins_guest_discord_and_all_engines_zero_drift(tmp_path: Path) -> None:
    # 1. Home primary with all opt-in memory/people/video/tool_turn_format flags on
    cfg_all = CompanionSettings(
        name="Companion",
        portrait_scale=1.0,
        shelf_token_cap=4000,
        associative_status_enabled=True,
        associative_deliberate_search_enabled=True,
        people_memory_lookup_enabled=True,
        people_memory_proposals_enabled=True,
        tool_turn_format_enabled=True,
    )
    m_primary_all = generate_home_chat_manifest(
        is_primary=True,
        companion_cfg=cfg_all,
        models_cfg=load_models_config(),
        supports_vision=True,
        supports_video=True,
        tmp_base=tmp_path / "p_all",
        now_utc=_now(),
    )
    assert_manifest_matches_live_tools(m_primary_all, m_primary_all["tool_names"])

    # 2. Home guest
    m_guest = generate_home_chat_manifest(
        is_primary=False,
        companion_cfg=cfg_all,
        models_cfg=load_models_config(),
        supports_vision=True,
        supports_video=False,
        tmp_base=tmp_path / "guest",
        now_utc=_now(),
    )
    assert_manifest_matches_live_tools(m_guest, m_guest["tool_names"])
    assert "read_diary" not in set(m_guest["tool_names"])

    # 3. Discord doorway (active family room + listen-only room)
    family_cid = "1583886586372948049"
    humans_cid = "1583175151992963292"
    dcfg = DiscordDoorwayConfig(
        enabled=True,
        allow_edit_own=True,
        channel_policies={
            family_cid: ChannelPolicy(
                channel_id=family_cid,
                kind="family",
                author_mode="allowlist",
                author_allowlist_ids=("234861338432765952",),
                listen_only=False,
                summary_enabled=True,
                read_access_enabled=True,
                reaction_visibility_enabled=True,
                name_wake_enabled=True,
                attachment_vision_enabled=True,
                youtube_watch_enabled=True,
                associative_status_enabled=True,
                associative_search_enabled=True,
                people_lookup_enabled=True,
                people_proposals_enabled=True,
            ),
            humans_cid: ChannelPolicy(
                channel_id=humans_cid,
                kind="humans",
                author_mode="role",
                author_role_ids=("1583175123719032863",),
                listen_only=True,
            ),
        },
    )
    live_fam = [
        str(s["name"])
        for s in build_discord_tool_schemas(dcfg, channel_id=family_cid, include_read_tools=True, companion_cfg=cfg_all)
    ]
    m_fam = generate_discord_doorway_manifest(
        dcfg, channel_id=family_cid, include_read_tools=True, companion_cfg=cfg_all, now_utc=_now()
    )
    assert m_fam["enforcement"] == "policy"
    assert_manifest_matches_live_tools(m_fam, live_fam)

    live_hum = [
        str(s["name"])
        for s in build_discord_tool_schemas(dcfg, channel_id=humans_cid, include_read_tools=True, companion_cfg=cfg_all)
    ]
    m_hum = generate_discord_doorway_manifest(
        dcfg, channel_id=humans_cid, include_read_tools=True, companion_cfg=cfg_all, now_utc=_now()
    )
    assert_manifest_matches_live_tools(m_hum, live_hum)
    assert "discord_speak" not in set(m_hum["tool_names"])

    # 4. ALL non-interactive engines in ALLOWED_TOOLS
    for eng_name, expected_tools in ALLOWED_TOOLS.items():
        m_eng = generate_engine_manifest(eng_name, now_utc=_now())
        assert m_eng["enforcement"] == "policy"
        assert_manifest_matches_live_tools(m_eng, sorted(expected_tools), entry_point=f"engine:{eng_name}")


def test_manifest_drift_check_default_deny_and_secret_hygiene() -> None:
    # 1. Unregistered tool fails loudly
    with pytest.raises(KeyError, match="unregistered_tool_in_manifest"):
        build_manifest_entry("totally_unknown_tool", entry_point="home_chat_primary")

    # 2. Drift assertion catches missing or extra tool
    m = generate_engine_manifest("diary", now_utc=_now())
    with pytest.raises(AssertionError, match="Tool manifest drift"):
        assert_manifest_matches_live_tools(m, ["load_block", "read_diary", "search_archive", "extra_tool"])

    # 3. Default deny: empty allowed_rooms AND empty allowed_room_kinds NEVER means "all rooms"
    entry_no_rooms = build_manifest_entry(
        "discord_speak",
        entry_point="discord_doorway:none",
        enforcement="policy",
        allowed_rooms=[],
        allowed_room_kinds=[],
    )
    assert is_tool_allowed_in_room(entry_no_rooms, room_id="1583886586372948049", room_kind="family") == (
        False,
        "default_deny_no_rooms_listed",
    )

    entry_one_room = build_manifest_entry(
        "discord_speak",
        entry_point="discord_doorway:1583886586372948049",
        enforcement="policy",
        allowed_rooms=["1583886586372948049"],
        allowed_room_kinds=[],
    )
    assert is_tool_allowed_in_room(entry_one_room, room_id="1583886586372948049") == (True, "allowed_by_room_id")
    assert is_tool_allowed_in_room(entry_one_room, room_id="9999999999999999999") == (
        False,
        "default_deny_room_not_listed",
    )

    # 4. Every tool capability spec uses secret references only (never values)
    for tname, spec in TOOL_CAPABILITY_SPECS.items():
        ent = build_manifest_entry(tname, entry_point="audit_check", enforcement="none")
        assert ent["secret_handling"]["exposes_secret_values"] is False
        for sref in ent["secret_handling"]["secret_refs"]:
            assert sref.startswith(("env:", "vault:", "keyring:"))
