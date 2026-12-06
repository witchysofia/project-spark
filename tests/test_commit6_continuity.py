"""Tests for Commit 6: private diary writer, era snapshots, and draft promotion."""

from __future__ import annotations

import datetime as dt
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from companion.config import ModelTierConfig, load_models_config
from companion.engine.turn_loop import run_turn
from companion.guards.chip_policy import ConfigError
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import CompletionResult, LLMClient, StreamChunk
from companion.memory.diary import (
    consider_diary_entry,
    list_diary_summary,
    read_diary_entries_for_date,
)
from companion.memory.eras import create_era_snapshot, verify_era_snapshot
from companion.memory.library import load_library_block, render_block_for_context
from companion.memory.promotion import (
    MAX_ACTIVE_POSITIONS,
    list_drafts,
    promote_draft,
    propose_memory_update,
    reject_draft,
)
from companion.memory.router import load_block, search_archive
from companion.memory.shelf import SHELF_FILENAMES, resolve_shelf_dir


class StrictSingleResponseClient(LLMClient):
    """Strict LLM test double for diary and turn-isolation tests."""

    def __init__(
        self,
        complete_results: list[CompletionResult],
        stream_rounds: list[list[StreamChunk]] | None = None,
    ) -> None:
        super().__init__()
        self._complete_results = list(complete_results)
        self._stream_rounds = list(stream_rounds or [])
        self.stream_calls: list[dict[str, Any]] = []
        self.complete_calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[StreamChunk]:
        self.stream_calls.append(
            {
                "tier": tier,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tools": tools,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        yield from self._stream_rounds.pop(0)

    def complete(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> CompletionResult:
        self.complete_calls.append(
            {
                "tier": tier,
                "system_prompt": system_prompt,
                "messages": list(messages),
                "tools": tools,
                "max_tokens": max_tokens,
                "temperature": temperature,
            }
        )
        return self._complete_results.pop(0)


class TestPrivateDiary:
    def test_diary_writes_dated_file_and_never_leaks_into_chat_context(
        self, tmp_path: Path
    ) -> None:
        turns_db = tmp_path / "turns.sqlite"
        locks_db = tmp_path / "locks.sqlite"
        diary_dir = tmp_path / "diary"

        con = open_turns_db(turns_db)
        try:
            sess = create_session(con, title="Late talk")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                content="Good evening.",
                started_at=100.0,
                finished_at=100.0,
            )
            create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                content="Evening, Sofia.",
                shadow_note="No tools needed.",
                emotion="neutral",
                chip_id="cheap",
                model="gpt-4o-mini",
                endpoint="https://api.openai.com/v1/chat/completions",
                started_at=101.0,
                finished_at=102.0,
            )
            pending = create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                status="pending",
                started_at=105.0,
            )
        finally:
            con.close()

        secret_diary_phrase = "PRIVATE_DIARY_SECRET_MARKER_9918"
        diary_client = StrictSingleResponseClient(
            [
                CompletionResult(
                    content=f"DECISION: WRITE\nQuiet start tonight. {secret_diary_phrase}",
                    tool_calls=(),
                    chip_id="cheap",
                    model="gpt-4o-mini",
                    endpoint="https://api.openai.com/v1/chat/completions",
                    prompt_tokens=90,
                    completion_tokens=15,
                )
            ]
        )

        # Reject premium on background path unless explicitly passed as explicit_user_tier
        with pytest.raises(ConfigError):
            consider_diary_entry(
                trigger="self_tool",
                chip_override="premium",
                client=diary_client,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                diary_dir=diary_dir,
            )
        assert diary_client.complete_calls == []

        res = consider_diary_entry(
            trigger="self_tool",
            entry_date=dt.date(2026, 11, 21),
            client=diary_client,
            turns_db_path=turns_db,
            locks_db_path=locks_db,
            diary_dir=diary_dir,
        )
        assert res.wrote is True
        assert res.date_str == "2026-11-21"
        assert res.turns_recorded == 2
        disk_path = diary_dir / "2026-11-21.json"
        assert disk_path.is_file()
        # Stored in Base64: plaintext secret marker must NOT appear on disk.
        raw_disk = disk_path.read_text(encoding="utf-8")
        assert secret_diary_phrase not in raw_disk
        assert '"encoding": "base64-utf8"' in raw_disk

        # Companion-internal decoder recovers the entry cleanly.
        decoded = read_diary_entries_for_date("2026-11-21", diary_dir=diary_dir)
        assert len(decoded) == 1
        assert secret_diary_phrase in decoded[0]["text"]

        # Endpoint-safe summary exposes ONLY date and entry_count.
        summary = list_diary_summary(diary_dir=diary_dir)
        assert summary == [{"date": "2026-11-21", "entry_count": 1}]

        # Confirm next normal chat turn NEVER injects diary entries into prompt/messages.
        chat_client = StrictSingleResponseClient(
            complete_results=[
                CompletionResult(
                    content="neutral",
                    tool_calls=(),
                    chip_id="cheap",
                    model="gpt-4o-mini",
                    endpoint="https://api.openai.com/v1/chat/completions",
                    prompt_tokens=20,
                    completion_tokens=1,
                )
            ],
            stream_rounds=[
                [
                    StreamChunk("text", "<shadow>No diary read.</shadow>Still here."),
                    StreamChunk(
                        "done",
                        model="gpt-4o-mini",
                        endpoint="https://api.openai.com/v1/chat/completions",
                        prompt_tokens=200,
                        completion_tokens=10,
                    ),
                ]
            ],
        )
        list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pending["turn_id"],
                tier_id="cheap",
                client=chat_client,
                models_cfg=load_models_config(),
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                diary_dir=diary_dir,
            )
        )
        sent_system = chat_client.stream_calls[0]["system_prompt"]
        sent_msgs = json.dumps(chat_client.stream_calls[0]["messages"])
        assert secret_diary_phrase not in sent_system
        assert secret_diary_phrase not in sent_msgs


class TestEraSnapshots:
    def test_snapshot_era_creates_immutable_snapshot_with_all_shelf_files(
        self, tmp_path: Path
    ) -> None:
        eras_dir = tmp_path / "eras"
        turns_db = tmp_path / "turns.sqlite"
        con = open_turns_db(turns_db)
        try:
            sess = create_session(con, title="Calibration")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                content="Check voice.",
                started_at=200.0,
                finished_at=200.0,
            )
        finally:
            con.close()

        fixed_ts = dt.datetime(2026, 11, 21, 23, 30, 0, tzinfo=dt.timezone.utc)
        snap = create_era_snapshot(
            "Day 1 Baseline",
            eras_dir=eras_dir,
            turns_db_path=turns_db,
            timestamp=fixed_ts,
        )
        assert snap.snapshot_dir.name == "20261121_233000_day_1_baseline"
        for fname in SHELF_FILENAMES:
            assert (snap.snapshot_dir / "shelf" / fname).is_file()
        assert snap.turn_sample_count == 1
        assert verify_era_snapshot(snap.snapshot_dir) is True

        # Re-creating at the same timestamp+label is refused (immutable).
        with pytest.raises(FileExistsError):
            create_era_snapshot(
                "Day 1 Baseline",
                eras_dir=eras_dir,
                turns_db_path=turns_db,
                timestamp=fixed_ts,
            )

        # Tampering with a copied shelf file fails integrity verification.
        (snap.snapshot_dir / "shelf" / "stance.md").write_text("tampered", encoding="utf-8")
        assert verify_era_snapshot(snap.snapshot_dir) is False


class TestDraftPromotion:
    def _copy_starter_dirs(self, tmp_path: Path) -> tuple[Path, Path, Path, Path]:
        from companion.memory.library import materialize_starter_library
        from companion.memory.shelf import materialize_starter_shelf

        shelf_copy = materialize_starter_shelf(tmp_path / "shelf")
        lib_copy = materialize_starter_library(tmp_path / "library")
        drafts_dir = tmp_path / "drafts"
        ops_db = tmp_path / "ops.sqlite"
        return shelf_copy, lib_copy, drafts_dir, ops_db

    def test_promote_valid_library_draft_updates_block_atomically_and_marks_promoted(
        self, tmp_path: Path
    ) -> None:
        shelf_dir, lib_dir, drafts_dir, ops_db = self._copy_starter_dirs(tmp_path)

        draft = propose_memory_update(
            target="data/library/human.json",
            operation="upsert_claim",
            payload={
                "claim": {
                    "id": "human-98",
                    "text": "Sofia drinks black coffee during late-night builds.",
                    "evidence": "TOLD",
                    "status": "active",
                }
            },
            rationale="Sofia explicitly mentioned her late-night coffee habit.",
            drafts_dir=drafts_dir,
        )
        assert draft["status"] == "pending"
        assert len(list_drafts(drafts_dir=drafts_dir, status="pending")) == 1

        # Before promotion, live library must NOT be changed.
        before_block = load_library_block("human", library_dir=lib_dir)
        assert before_block is not None
        assert all(c.id != "human-98" for c in before_block.claims)

        # Human approves promotion -> atomic ops.sqlite execution updates library block.
        res = promote_draft(
            draft["draft_id"],
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
            shelf_dir=shelf_dir,
            backups_dir=tmp_path / "backups",
            ops_db_path=ops_db,
            review_note="Accurate",
        )
        assert res["status"] == "promoted"

        after_block = load_library_block("human", library_dir=lib_dir)
        assert after_block is not None
        added = [c for c in after_block.claims if c.id == "human-98"]
        assert len(added) == 1
        assert added[0].text == "Sofia drinks black coffee during late-night builds."

        # Draft is marked promoted and re-promoting returns not_replayed via ops.sqlite.
        assert len(list_drafts(drafts_dir=drafts_dir, status="pending")) == 0
        assert len(list_drafts(drafts_dir=drafts_dir, status="promoted")) == 1
        replay = promote_draft(
            draft["draft_id"],
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
            shelf_dir=shelf_dir,
            backups_dir=tmp_path / "backups",
            ops_db_path=ops_db,
        )
        assert replay["status"] == "not_replayed"

    def test_reject_draft_marks_rejected_without_touching_live_files(
        self, tmp_path: Path
    ) -> None:
        shelf_dir, lib_dir, drafts_dir, ops_db = self._copy_starter_dirs(tmp_path)
        interests_before = (lib_dir / "interests.json").read_text(encoding="utf-8")

        draft = propose_memory_update(
            target="data/library/interests.json",
            operation="upsert_claim",
            payload={
                "claim": {
                    "id": "int-99",
                    "text": "Candidate note.",
                    "evidence": "TOLD",
                    "status": "active",
                }
            },
            rationale="Testing rejection.",
            drafts_dir=drafts_dir,
        )
        res = reject_draft(
            draft["draft_id"],
            drafts_dir=drafts_dir,
            ops_db_path=ops_db,
            review_note="Not needed",
        )
        assert res["status"] == "rejected"
        assert (lib_dir / "interests.json").read_text(encoding="utf-8") == interests_before

    @pytest.mark.parametrize(
        "forbidden_target",
        [
            "data/shelf/charter.md",
            "charter.md",
            "shelf/charter.md",
            "data/shelf/voice_anchors.md",
            "voice_anchors.md",
            "data/shelf/stance.md",
            "stance.md",
            "shelf/stance.md",
            "../shelf/charter.md",
            "DATA/SHELF/VOICE_ANCHORS.MD",
        ],
    )
    def test_drafts_targeting_protected_shelf_files_raise_permission_error(
        self, tmp_path: Path, forbidden_target: str
    ) -> None:
        shelf_dir, lib_dir, drafts_dir, ops_db = self._copy_starter_dirs(tmp_path)

        with pytest.raises(PermissionError):
            propose_memory_update(
                target=forbidden_target,
                operation="upsert_claim",
                payload={
                    "claim": {
                        "id": "x-1",
                        "text": "Attempted override.",
                        "evidence": "TOLD",
                        "status": "active",
                    }
                },
                rationale="Should be hard-refused.",
                drafts_dir=drafts_dir,
            )

        # Defense in depth: even a hand-dropped draft JSON targeting protected shelf files is refused on promote.
        drafts_dir.mkdir(parents=True, exist_ok=True)
        forged_id = "forged_shelf"
        (drafts_dir / f"{forged_id}.json").write_text(
            json.dumps(
                {
                    "draft_id": forged_id,
                    "status": "pending",
                    "target_kind": "library",
                    "target_path": forbidden_target,
                    "block_id": None,
                    "operation": "upsert_claim",
                    "rationale": "Forged file",
                    "payload": {
                        "claim": {
                            "id": "x-1",
                            "text": "Sneak overwrite",
                            "evidence": "TOLD",
                            "status": "active",
                        }
                    },
                    "created_at": 1000.0,
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(PermissionError):
            promote_draft(
                forged_id,
                drafts_dir=drafts_dir,
                library_dir=lib_dir,
                shelf_dir=shelf_dir,
                backups_dir=tmp_path / "backups",
                ops_db_path=ops_db,
            )

    def test_positions_date_topic_cap_render_split_and_searchable_archive(
        self, tmp_path: Path
    ) -> None:
        shelf_dir, lib_dir, drafts_dir, ops_db = self._copy_starter_dirs(tmp_path)
        archive_dir = tmp_path / "archive"
        archive_dir.mkdir()

        # Reserved posture topic speed bump rejected at draft time.
        with pytest.raises(ValueError, match="reserved"):
            propose_memory_update(
                target="data/library/positions.json",
                operation="upsert_claim",
                payload={
                    "claim": {
                        "id": "pos-bad",
                        "text": "Should not file under reserved topic.",
                        "evidence": "MEASURED",
                        "status": "active",
                        "date": "2026-11-22",
                        "topic": "charter",
                    }
                },
                rationale="Testing reserved topic.",
                drafts_dir=drafts_dir,
            )

        # Fill positions.json up to MAX_ACTIVE_POSITIONS (30) active claims.
        seed_claims = [
            {
                "id": f"pos-{i:02d}",
                "text": f"Position statement number {i} on clockwork-craft-{i}.",
                "evidence": "MEASURED",
                "status": "active",
                "date": f"2026-10-{(i % 28) + 1:02d}",
                "topic": "craft",
            }
            for i in range(1, MAX_ACTIVE_POSITIONS + 1)
        ]
        (lib_dir / "positions.json").write_text(
            json.dumps(
                {
                    "id": "positions",
                    "summary": "Positions test block.",
                    "cross_links": [],
                    "claims": seed_claims,
                }
            ),
            encoding="utf-8",
        )

        # 31st active position must be refused at promote time.
        over_cap_draft = propose_memory_update(
            target="data/library/positions.json",
            operation="upsert_claim",
            payload={
                "claim": {
                    "id": "pos-31",
                    "text": "One too many active positions.",
                    "evidence": "MEASURED",
                    "status": "active",
                    "date": "2026-11-22",
                    "topic": "craft",
                }
            },
            rationale="Testing cap.",
            drafts_dir=drafts_dir,
        )
        with pytest.raises(ValueError, match="active claim cap"):
            promote_draft(
                over_cap_draft["draft_id"],
                drafts_dir=drafts_dir,
                library_dir=lib_dir,
                archive_dir=archive_dir,
                backups_dir=tmp_path / "backups",
                ops_db_path=ops_db,
            )

        # Archive pos-01 -> moves to data/archive/positions_archive.json, freeing a slot!
        arch_draft = propose_memory_update(
            target="data/library/positions.json",
            operation="archive_claim",
            payload={"claim_id": "pos-01", "reason": "Retired old take."},
            rationale="Retire pos-01 to archive.",
            drafts_dir=drafts_dir,
        )
        arch_res = promote_draft(
            arch_draft["draft_id"],
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
            archive_dir=archive_dir,
            backups_dir=tmp_path / "backups",
            ops_db_path=ops_db,
        )
        assert arch_res["archived_to"] == "positions_archive.json"

        # pos-01 is gone from active load_block("positions")...
        loaded = load_block("positions", library_dir=lib_dir)
        assert all(c["id"] != "pos-01" for c in loaded["claims"])

        # ...and IS searchable on demand via search_archive()!
        found = search_archive(
            "clockwork-craft-1",
            turns_db_path=tmp_path / "missing_turns.sqlite",
            archive_dir=archive_dir,
        )
        assert found["total"] == 1
        assert found["matches"][0]["ref"] == "positions_archive.json"

        # Supersede pos-02 with inline correction -> render separates Current vs Superseded.
        corr_draft = propose_memory_update(
            target="data/library/positions.json",
            operation="correct_claim",
            payload={
                "claim_id": "pos-02",
                "correction_text": "I've moved: simpler tools beat ornate ones.",
                "authoritative": True,
            },
            rationale="Evolved view.",
            drafts_dir=drafts_dir,
        )
        promote_draft(
            corr_draft["draft_id"],
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
            archive_dir=archive_dir,
            backups_dir=tmp_path / "backups",
            ops_db_path=ops_db,
        )


def test_person_card_archive_load_block_query_and_non_destructive_restore(tmp_path: Path) -> None:
    """`sug_8fd13157460e`: reachable person-card archive (`load_block` + `query`), non-destructive `restore_claim`, and cap/collision guards."""
    from companion.auth import SpeakerIdentity
    from companion.engine.tool_ergonomics import annotate_tool_result
    from companion.engine.turn_loop import _make_block_filter
    from companion.memory.library import list_library_blocks, materialize_starter_library
    from companion.memory.people import MAX_ACTIVE_PERSON_CLAIMS, update_person_notes
    from companion.memory.router import CueEntry, match_cue_blocks

    lib_dir = materialize_starter_library(tmp_path / "library")
    arch_dir = tmp_path / "archive"
    bk_dir = tmp_path / "backups"
    chg_dir = tmp_path / "changes"

    update_person_notes(
        username="sofia",
        operation="add_claim",
        payload={
            "claim": {
                "id": "sofia-tuesday-key",
                "text": "She keeps the spare greenhouse key by the Tuesday schedule board.",
                "evidence": "TOLD",
                "date": "2026-12-01",
            }
        },
        is_primary_target=True,
        library_dir=lib_dir,
        archive_dir=arch_dir,
        backups_dir=bk_dir,
        changes_dir=chg_dir,
    )
    update_person_notes(
        username="sofia",
        operation="add_claim",
        payload={
            "claim": {
                "id": "sofia-tea",
                "text": "Prefers lapsang souchong in rainy weather.",
                "evidence": "TOLD",
                "date": "2026-12-02",
            }
        },
        is_primary_target=True,
        library_dir=lib_dir,
        archive_dir=arch_dir,
        backups_dir=bk_dir,
        changes_dir=chg_dir,
    )

    update_person_notes(
        username="sofia",
        operation="archive_claim",
        payload={"claim_id": "sofia-tuesday-key", "reason": "Thought schedule changed."},
        is_primary_target=True,
        library_dir=lib_dir,
        archive_dir=arch_dir,
        backups_dir=bk_dir,
        changes_dir=chg_dir,
    )

    # 1. Read archive via load_block("people/sofia/archive") and filter by keyword `query`
    full_arch = load_block("people/sofia/archive", library_dir=lib_dir, archive_dir=arch_dir)
    assert full_arch["found"] is True
    assert full_arch["total_archived"] == 1
    e0 = full_arch["entries"][0]
    assert e0["claim_id"] == "sofia-tuesday-key"
    assert "greenhouse key" in e0["text"]
    assert e0["evidence"] == "TOLD"
    assert e0["date"] == "2026-12-01"
    assert e0["archived_at_utc"]
    assert e0["reason"] == "Thought schedule changed."

    filtered = load_block(
        "people/sofia/archive", query="Tuesday schedule", library_dir=lib_dir, archive_dir=arch_dir
    )
    assert filtered["returned"] == 1
    miss_arch = load_block(
        "people/sofia/archive", query="nonexistent-phrase", library_dir=lib_dir, archive_dir=arch_dir
    )
    assert miss_arch["returned"] == 0
    ann_miss = annotate_tool_result("load_block", {"block_id": "people/sofia/archive", "query": "nonexistent-phrase"}, miss_arch)
    assert ann_miss["outcome_state"] == "RAN BUT FOUND NOTHING / NO-OP"

    # Archive NEVER leaks into list_library_blocks or cue matches, and guests cannot read sofia's archive
    assert all("/archive" not in b.id for b in list_library_blocks(library_dir=lib_dir))
    cue_hits = match_cue_blocks(
        "archive",
        entries=[CueEntry(id="people/sofia/archive", cues=("archive",), summary="s")],
        library_dir=lib_dir,
    )
    assert cue_hits == []
    guest = SpeakerIdentity(username="lucas", display_name="Lucas", is_primary=False)
    denied = load_block(
        "people/sofia/archive",
        library_dir=lib_dir,
        archive_dir=arch_dir,
        allowed_block_filter=_make_block_filter(guest),
    )
    assert denied["found"] is False
    assert "not accessible" in denied["error"].lower()

    # 2. Restoring requires its own non-empty reason and preserves archive history non-destructively
    with pytest.raises(ValueError, match="reason"):
        update_person_notes(
            username="sofia",
            operation="restore_claim",
            payload={"claim_id": "sofia-tuesday-key", "reason": "   "},
            is_primary_target=True,
            library_dir=lib_dir,
            archive_dir=arch_dir,
            backups_dir=bk_dir,
            changes_dir=chg_dir,
        )

    restored = update_person_notes(
        username="sofia",
        operation="restore_claim",
        payload={"claim_id": "sofia-tuesday-key", "reason": "Tuesday board still holds spare keys."},
        is_primary_target=True,
        library_dir=lib_dir,
        archive_dir=arch_dir,
        backups_dir=bk_dir,
        changes_dir=chg_dir,
    )
    assert restored["diff"]["action"] == "restored"
    assert restored["diff"]["reason"] == "Tuesday board still holds spare keys."
    active_block = load_block("people/sofia", library_dir=lib_dir)
    assert any(c["id"] == "sofia-tuesday-key" for c in active_block["claims"])

    arch_after_restore = json.loads((arch_dir / "people_sofia_archive.json").read_text(encoding="utf-8"))
    assert len(arch_after_restore["entries"]) == 1
    assert arch_after_restore["entries"][0]["reason"] == "Thought schedule changed."
    assert arch_after_restore["entries"][0]["restored_at_utc"]
    assert arch_after_restore["entries"][0]["restore_reason"] == "Tuesday board still holds spare keys."

    # 3. Archiving a claim twice creates TWO distinct archive records rather than overwriting history
    update_person_notes(
        username="sofia",
        operation="archive_claim",
        payload={"claim_id": "sofia-tuesday-key", "reason": "Replaced smart lock; keys retired."},
        is_primary_target=True,
        library_dir=lib_dir,
        archive_dir=arch_dir,
        backups_dir=bk_dir,
        changes_dir=chg_dir,
    )
    arch_twice = json.loads((arch_dir / "people_sofia_archive.json").read_text(encoding="utf-8"))
    assert len(arch_twice["entries"]) == 2
    assert arch_twice["entries"][0]["reason"] == "Thought schedule changed."
    assert arch_twice["entries"][1]["reason"] == "Replaced smart lock; keys retired."
    assert arch_twice["entries"][1]["restored_at_utc"] is None

    # 4. Duplicate active ID collision quotes BOTH the colliding id and existing claim's text!
    update_person_notes(
        username="sofia",
        operation="add_claim",
        payload={
            "claim": {
                "id": "sofia-tuesday-key",
                "text": "New unrelated note reusing old slug.",
                "evidence": "MEASURED",
            }
        },
        is_primary_target=True,
        library_dir=lib_dir,
        archive_dir=arch_dir,
        backups_dir=bk_dir,
        changes_dir=chg_dir,
    )
    with pytest.raises(ValueError) as dup_exc:
        update_person_notes(
            username="sofia",
            operation="restore_claim",
            payload={"claim_id": "sofia-tuesday-key", "reason": "Check collision guard."},
            is_primary_target=True,
            library_dir=lib_dir,
            archive_dir=arch_dir,
            backups_dir=bk_dir,
            changes_dir=chg_dir,
        )
    assert "sofia-tuesday-key" in str(dup_exc.value)
    assert "New unrelated note reusing old slug." in str(dup_exc.value)

    # 5. Filling card to 30 active claims refuses restore naming cap (30) without silently evicting anything
    update_person_notes(
        username="sofia",
        operation="add_claim",
        payload={"claim": {"id": "sofia-other-arch", "text": "Archived non-colliding note.", "evidence": "TOLD"}},
        is_primary_target=True,
        library_dir=lib_dir,
        archive_dir=arch_dir,
        backups_dir=bk_dir,
        changes_dir=chg_dir,
    )
    update_person_notes(
        username="sofia",
        operation="archive_claim",
        payload={"claim_id": "sofia-other-arch", "reason": "Making room."},
        is_primary_target=True,
        library_dir=lib_dir,
        archive_dir=arch_dir,
        backups_dir=bk_dir,
        changes_dir=chg_dir,
    )
    cur_count = len(load_block("people/sofia", library_dir=lib_dir)["claims"])
    for idx in range(cur_count, MAX_ACTIVE_PERSON_CLAIMS):
        update_person_notes(
            username="sofia",
            operation="add_claim",
            payload={"claim": {"id": f"pad-{idx}", "text": f"Padding note {idx}.", "evidence": "TOLD"}},
            is_primary_target=True,
            library_dir=lib_dir,
            archive_dir=arch_dir,
            backups_dir=bk_dir,
            changes_dir=chg_dir,
        )
    with pytest.raises(ValueError, match="30"):
        update_person_notes(
            username="sofia",
            operation="restore_claim",
            payload={"claim_id": "sofia-other-arch", "reason": "Should be cap-refused."},
            is_primary_target=True,
            library_dir=lib_dir,
            archive_dir=arch_dir,
            backups_dir=bk_dir,
            changes_dir=chg_dir,
        )
        block_after = load_library_block("positions", library_dir=lib_dir)
        assert block_after is not None
        rendered = render_block_for_context(block_after)
        assert "Current Claims:" in rendered
        assert "Superseded (historical):" in rendered
        assert rendered.index("Current Claims:") < rendered.index("Superseded (historical):")
        assert "AUTHORITATIVE CORRECTION (supersedes pos-02)" in rendered
