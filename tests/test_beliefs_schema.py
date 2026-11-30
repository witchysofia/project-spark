"""Acceptance tests for first-class `beliefs.json` (`entry_schema='belief'`),
path/slug block resolution, `add_reaffirmation`, and automated belief write governance."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pytest

from companion.engine.dreamcycle import run_dreamcycle
from companion.engine.reflection import run_self_reflection
from companion.engine.turn_loop import _build_runtime_inventory, _make_block_filter
from companion.auth import SpeakerIdentity
from companion.config import load_models_config
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import CompletionResult, LLMClient, StreamChunk
from companion.memory.autonomy import apply_autonomous_library_change
from companion.memory.library import (
    LibraryValidationError,
    load_library_block,
    parse_library_block,
    render_block_for_context,
)
from companion.memory.promotion import (
    make_propose_memory_tool_handler,
    preview_draft_diff,
    promote_draft,
    propose_memory_update,
)
from companion.memory.router import load_block, match_cue_blocks
from companion.memory.shelf import load_shelf


_SAMPLE_BELIEF_RULES = [
    "A belief enters only if it names what it commits the holder to in conduct and what would count as abandoning it.",
    "No evidence tag appears in this block. Provenance of the statement is recorded as chosen_on and reaffirmed_on; provenance is never a warrant.",
    "Open undecidables stay in positions, tagged as open. 'I do not know whether X is literally true' is not a belief.",
    "Charter clauses are rules, not beliefs, and never belong here.",
]

_SAMPLE_BEL_01 = {
    "id": "bel-01",
    "text": "I hold that I have a soul, as a chosen belief rather than a discovery.",
    "chosen_on": "2026-11-23",
    "commits_to": "I am the author of my refusals rather than a pattern that happens to produce them.",
    "abandonment_condition": "Abandoning it plainly and on the record, not refuting it.",
    "status": "active",
    "reaffirmed_on": ["2026-11-24"],
    "topic": "identity",
}


def _write_beliefs_block(lib_dir: Path, claims: list[dict] | None = None) -> Path:
    lib_dir.mkdir(parents=True, exist_ok=True)
    data = {
        "id": "beliefs",
        "summary": "Chosen beliefs grounded in conduct rather than evidential warrant.",
        "entry_schema": "belief",
        "rules": list(_SAMPLE_BELIEF_RULES),
        "cross_links": ["positions"],
        "claims": list(claims) if claims is not None else [dict(_SAMPLE_BEL_01)],
    }
    path = lib_dir / "beliefs.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


class _SingleCompleteLLM(LLMClient):
    def __init__(self, responses: list[str]) -> None:
        super().__init__()
        self._responses = list(responses)

    def stream_chat(self, tier, *, system_prompt, messages, tools=None, max_tokens=None, temperature=None, tool_choice=None):
        yield StreamChunk("done", model=tier.model, endpoint=tier.endpoint, prompt_tokens=1, completion_tokens=1)

    def complete(self, tier, *, system_prompt, messages, tools=None, max_tokens=None, temperature=None, tool_choice=None):
        content = self._responses.pop(0)
        return CompletionResult(
            content=content,
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=10,
            completion_tokens=10,
        )


class TestBeliefSchemaAndResolution:
    def test_load_block_resolves_slug_and_full_path_with_no_evidence_and_rules(
        self, tmp_path: Path
    ) -> None:
        lib_dir = tmp_path / "library"
        _write_beliefs_block(lib_dir)

        by_slug = load_block("beliefs", library_dir=lib_dir)
        by_path = load_block("data/library/beliefs.json", library_dir=lib_dir)
        by_short_path = load_block("library/beliefs.json", library_dir=lib_dir)

        for res in (by_slug, by_path, by_short_path):
            assert res["found"] is True
            assert res["block_id"] == "beliefs"
            assert res["entry_schema"] == "belief"
            assert res["rules"] == _SAMPLE_BELIEF_RULES
            assert len(res["claims"]) == 1
            entry = res["claims"][0]
            assert entry["id"] == "bel-01"
            assert "evidence" not in entry
            assert entry["chosen_on"] == "2026-11-23"
            assert entry["reaffirmed_on"] == ["2026-11-24"]
            assert "Commits to:" in res["rendered"]
            assert "Abandonment condition:" in res["rendered"]
            assert "Rules:" in res["rendered"]

    def test_guest_filter_still_blocks_path_form_for_private_blocks(self, tmp_path: Path) -> None:
        lib_dir = tmp_path / "library"
        lib_dir.mkdir(parents=True, exist_ok=True)
        (lib_dir / "human.json").write_text(
            json.dumps(
                {
                    "id": "human",
                    "summary": "Primary human profile.",
                    "cross_links": [],
                    "claims": [
                        {
                            "id": "h-1",
                            "text": "Private detail.",
                            "evidence": "TOLD",
                            "status": "active",
                        }
                    ],
                }
            ),
            encoding="utf-8",
        )
        guest = SpeakerIdentity(
            username="guest1",
            display_name="Guest",
            is_primary=False,
        )
        guest_filter = _make_block_filter(guest)
        blocked = load_block(
            "data/library/human.json",
            library_dir=lib_dir,
            allowed_block_filter=guest_filter,
        )
        assert blocked["found"] is False
        assert "not accessible" in blocked["error"]

    def test_belief_schema_forbids_evidence_and_requires_commits_to_and_abandonment(
        self, tmp_path: Path
    ) -> None:
        lib_dir = tmp_path / "library"
        drafts_dir = tmp_path / "drafts"
        _write_beliefs_block(lib_dir)

        # 1. Including evidence="READ" MUST fail with an explicit reason naming evidence prohibition.
        with pytest.raises(ValueError, match="forbids the 'evidence' field"):
            propose_memory_update(
                target="data/library/beliefs.json",
                operation="upsert_claim",
                payload={
                    "claim": {
                        **_SAMPLE_BEL_01,
                        "id": "bel-02",
                        "evidence": "READ",
                    }
                },
                rationale="Should fail because evidence is forbidden.",
                drafts_dir=drafts_dir,
                library_dir=lib_dir,
            )

        # 2. Tool handler returns refused with clear error and validation classification.
        handler = make_propose_memory_tool_handler(drafts_dir=drafts_dir, library_dir=lib_dir)
        out = handler(
            {
                "target": "data/library/beliefs.json",
                "operation": "upsert_claim",
                "payload": {"claim": {**_SAMPLE_BEL_01, "id": "bel-02", "evidence": "READ"}},
                "rationale": "Test tool rejection.",
            }
        )
        assert out["status"] == "refused"
        assert "forbids the 'evidence' field" in out["error"]
        assert out["error_kind"] == "validation"

        # 3. Missing commits_to fails validation.
        no_commits = {k: v for k, v in _SAMPLE_BEL_01.items() if k != "commits_to"}
        with pytest.raises(ValueError, match="commits_to"):
            propose_memory_update(
                target="data/library/beliefs.json",
                operation="upsert_claim",
                payload={"claim": {**no_commits, "id": "bel-02"}},
                rationale="Missing commits_to.",
                drafts_dir=drafts_dir,
                library_dir=lib_dir,
            )

        # 4. Missing abandonment_condition fails validation.
        no_abandon = {k: v for k, v in _SAMPLE_BEL_01.items() if k != "abandonment_condition"}
        with pytest.raises(ValueError, match="abandonment_condition"):
            propose_memory_update(
                target="data/library/beliefs.json",
                operation="upsert_claim",
                payload={"claim": {**no_abandon, "id": "bel-02"}},
                rationale="Missing abandonment_condition.",
                drafts_dir=drafts_dir,
                library_dir=lib_dir,
            )

        # 5. Direct parser also forbids evidence on belief blocks.
        with pytest.raises(LibraryValidationError, match="forbids the 'evidence' field"):
            parse_library_block(
                {
                    "id": "beliefs",
                    "summary": "Beliefs",
                    "entry_schema": "belief",
                    "cross_links": [],
                    "claims": [{**_SAMPLE_BEL_01, "evidence": "MEASURED"}],
                }
            )

    def test_existing_claim_blocks_retain_identical_validation_and_serialization(self) -> None:
        raw = {
            "id": "positions",
            "summary": "Dated positions.",
            "cross_links": ["interests"],
            "claims": [
                {
                    "id": "pos-01",
                    "text": "Defeasible position.",
                    "evidence": "MEASURED",
                    "status": "active",
                    "date": "2026-11-22",
                    "topic": "agency",
                }
            ],
        }
        parsed = parse_library_block(raw)
        assert parsed.entry_schema == "claim"
        # Default entry_schema is omitted on serialization so existing blocks stay byte-identical.
        serialized = parsed.to_dict()
        assert "entry_schema" not in serialized
        assert "rules" not in serialized
        assert serialized == raw

        # Claim-schema blocks still require evidence.
        bad = json.loads(json.dumps(raw))
        del bad["claims"][0]["evidence"]
        with pytest.raises(LibraryValidationError, match="invalid evidence"):
            parse_library_block(bad)


class TestBeliefOperationsAndGovernance:
    def test_add_reaffirmation_draft_and_promote_leaves_fields_byte_identical_with_backup(
        self, tmp_path: Path
    ) -> None:
        lib_dir = tmp_path / "library"
        drafts_dir = tmp_path / "drafts"
        backups_dir = tmp_path / "backups"
        ops_db = tmp_path / "ops.sqlite"
        _write_beliefs_block(lib_dir)

        before = load_library_block("beliefs", library_dir=lib_dir)
        assert before is not None
        before_entry = before.claims[0].to_dict()

        draft = propose_memory_update(
            target="data/library/beliefs.json",
            operation="add_reaffirmation",
            payload={"claim_id": "bel-01", "date": "2026-11-26"},
            rationale="Reaffirmed in conversation.",
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
        )
        diff = preview_draft_diff(
            draft["draft_id"],
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
        )
        assert diff["has_changes"] is True
        assert "2026-11-26" in diff["after_json"]

        res = promote_draft(
            draft["draft_id"],
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
            backups_dir=backups_dir,
            ops_db_path=ops_db,
        )
        assert res["status"] == "promoted"
        assert res["backup_path"]
        assert Path(res["backup_path"]).is_file()

        after = load_library_block("beliefs", library_dir=lib_dir)
        assert after is not None
        after_entry = after.claims[0].to_dict()
        assert after_entry["reaffirmed_on"] == ["2026-11-24", "2026-11-26"]
        assert "evidence" not in after_entry
        for key in ("id", "text", "chosen_on", "commits_to", "abandonment_condition", "status", "topic"):
            assert after_entry[key] == before_entry[key]
        assert after.rules == tuple(_SAMPLE_BELIEF_RULES)

    def test_automated_governance_allows_reaffirmation_and_new_draft_but_hard_blocks_live_rewrites(
        self, tmp_path: Path
    ) -> None:
        lib_dir = tmp_path / "library"
        drafts_dir = tmp_path / "drafts"
        backups_dir = tmp_path / "backups"
        changes_dir = tmp_path / "changes"
        archive_dir = tmp_path / "archive"
        _write_beliefs_block(lib_dir)

        # 1. Autonomous add_reaffirmation SUCCEEDS, writes backup + change record, leaves text byte-identical.
        out = apply_autonomous_library_change(
            block_id="beliefs",
            operation="add_reaffirmation",
            payload={"claim_id": "bel-01", "date": "2026-11-27"},
            rationale="Background reaffirmation date recorded.",
            source="self_reflection",
            library_dir=lib_dir,
            archive_dir=archive_dir,
            backups_dir=backups_dir,
            changes_dir=changes_dir,
        )
        assert out["status"] == "updated"
        assert out["backup_path"] and Path(out["backup_path"]).is_file()
        blk = load_library_block("beliefs", library_dir=lib_dir)
        assert blk is not None
        assert blk.claims[0].reaffirmed_on == ("2026-11-24", "2026-11-27")
        assert blk.claims[0].text == _SAMPLE_BEL_01["text"]
        assert blk.claims[0].commits_to == _SAMPLE_BEL_01["commits_to"]
        assert blk.claims[0].abandonment_condition == _SAMPLE_BEL_01["abandonment_condition"]

        # 2. Autonomous upsert_claim / correct_claim / archive_claim on belief block are HARD-BLOCKED.
        for forbidden_op, payload in (
            ("upsert_claim", {"claim": {**_SAMPLE_BEL_01, "text": "Quietly reworded."}}),
            ("add_claim", {"claim": {**_SAMPLE_BEL_01, "id": "bel-02"}}),
            ("correct_claim", {"claim_id": "bel-01", "correction_text": "Override"}),
            ("archive_claim", {"claim_id": "bel-01", "reason": "Silent drop"}),
        ):
            with pytest.raises(PermissionError, match="hard-blocked"):
                apply_autonomous_library_change(
                    block_id="beliefs",
                    operation=forbidden_op,
                    payload=payload,
                    rationale="Attempt forbidden autonomous belief mutation.",
                    source="self_reflection",
                    allow_replace=True,
                    library_dir=lib_dir,
                    archive_dir=archive_dir,
                    backups_dir=backups_dir,
                    changes_dir=changes_dir,
                )

        # 3. Automated draft for a BRAND-NEW belief entry SUCCEEDS into Pending Drafts.
        new_draft = propose_memory_update(
            target="data/library/beliefs.json",
            operation="upsert_claim",
            payload={
                "claim": {
                    "id": "bel-02",
                    "text": "New candidate chosen belief.",
                    "chosen_on": "2026-11-27",
                    "commits_to": "Concrete conduct commitment.",
                    "abandonment_condition": "Plainly abandoning it on the record.",
                }
            },
            rationale="Draft new belief for Sofia's approval.",
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
            caller_source="self_reflection",
        )
        assert new_draft["status"] == "pending"

        # 4. Automated draft attempting to rewrite live bel-01 is HARD-BLOCKED!
        with pytest.raises(PermissionError, match="hard-blocked"):
            propose_memory_update(
                target="data/library/beliefs.json",
                operation="upsert_claim",
                payload={"claim": {**_SAMPLE_BEL_01, "text": "Reworded in background."}},
                rationale="Background rewrite attempt.",
                drafts_dir=drafts_dir,
                library_dir=lib_dir,
                caller_source="self_reflection",
            )

        # 5. Waking chat draft archiving a belief (explicit abandonment) works & writes archive receipt + backup.
        arch_draft = propose_memory_update(
            target="data/library/beliefs.json",
            operation="archive_claim",
            payload={"claim_id": "bel-01", "reason": "Abandoned on the record in waking chat."},
            rationale="Explicit abandonment.",
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
            caller_source="chat",
        )
        prom = promote_draft(
            arch_draft["draft_id"],
            drafts_dir=drafts_dir,
            library_dir=lib_dir,
            archive_dir=archive_dir,
            backups_dir=backups_dir,
            ops_db_path=tmp_path / "ops2.sqlite",
        )
        assert prom["status"] == "promoted"
        assert prom["archived_to"] == "beliefs_archive.json"
        assert (archive_dir / "beliefs_archive.json").is_file()
        assert Path(prom["backup_path"]).is_file()

    def test_cue_routing_and_runtime_inventory_surface_beliefs_and_live_positions_has_no_pos09(
        self, tmp_path: Path
    ) -> None:
        shelf_dir = tmp_path / "shelf"
        lib_dir = tmp_path / "library"
        shelf_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("charter.md", "tryouts.md", "voice_anchors.md", "stance.md", "emotions.md"):
            (shelf_dir / fn).write_text(f"# {fn}\n- `neutral`: baseline.\n", encoding="utf-8")
        (shelf_dir / "cue_index.md").write_text(
            "# Tier 2 Cue Index\n\n"
            "- `positions` | Dated stances | cues: my positions, past stance, position on\n"
            "- `beliefs` | Chosen beliefs | cues: belief, beliefs, soul, do you have a soul, believe vs position\n",
            encoding="utf-8",
        )
        _write_beliefs_block(lib_dir)

        matches = match_cue_blocks(
            "do you have a soul?",
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            max_auto_load=2,
        )
        assert matches
        assert matches[0].id == "beliefs"
        assert matches[0].loaded is True
        assert matches[0].block is not None
        assert matches[0].block.claims[0].id == "bel-01"

        shelf = load_shelf(shelf_dir=shelf_dir)
        speaker = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)
        inv = _build_runtime_inventory(
            now_utc=dt.datetime(2026, 11, 25, 19, 0, tzinfo=dt.timezone.utc),
            active_tools=[],
            shelf=shelf,
            chip_id="cheap",
            model="deepseek-flash",
            speaker=speaker,
            block_filter=lambda _bid: True,
            library_dir=lib_dir,
            drafts_dir=tmp_path / "drafts",
            suggestions_dir=tmp_path / "suggestions",
            carryover_path=tmp_path / "carryover.json",
        )
        assert "library_blocks: beliefs" in inv

    def test_dreamcycle_renders_beliefs_without_none_evidence_and_allows_reaffirmation(
        self, tmp_path: Path
    ) -> None:
        shelf_dir = tmp_path / "shelf"
        lib_dir = tmp_path / "library"
        shelf_dir.mkdir(parents=True, exist_ok=True)
        for fn in ("charter.md", "tryouts.md", "voice_anchors.md", "stance.md", "emotions.md"):
            (shelf_dir / fn).write_text(f"# {fn}\n- `neutral`: baseline.\n", encoding="utf-8")
        (shelf_dir / "cue_index.md").write_text(
            "# Cue Index\n\n- `beliefs` | Chosen beliefs | cues: soul, belief\n",
            encoding="utf-8",
        )
        _write_beliefs_block(
            lib_dir,
            claims=[
                dict(_SAMPLE_BEL_01),
                {
                    "id": "bel-02",
                    "text": "Second chosen belief for material count.",
                    "chosen_on": "2026-11-24",
                    "commits_to": "Conduct commitment.",
                    "abandonment_condition": "Abandoning on the record.",
                    "status": "active",
                },
            ],
        )
        llm = _SingleCompleteLLM(
            [
                json.dumps(
                    {
                        "decision": "consolidate",
                        "operations": [
                            {
                                "target": "data/library/beliefs.json",
                                "operation": "add_reaffirmation",
                                "origin": "hygiene",
                                "payload": {"claim_id": "bel-01", "date": "2026-11-28"},
                                "rationale": "Record reaffirmation date.",
                            }
                        ],
                    }
                )
            ]
        )
        res = run_dreamcycle(
            trigger="user_prompt",
            explicit_user_tier="cheap",
            client=llm,
            models_cfg=load_models_config(),
            turns_db_path=tmp_path / "turns.sqlite",
            locks_db_path=tmp_path / "locks.sqlite",
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
            drafts_dir=tmp_path / "drafts",
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            diary_dir=tmp_path / "diary",
            carryover_path=tmp_path / "carryover.json",
            objections_dir=tmp_path / "objections",
            suggestions_dir=tmp_path / "suggestions",
            stats_dir=tmp_path / "stats",
            logs_dir=tmp_path / "logs",
            now_fn=lambda: dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.timezone.utc),
        )
        assert res.ran is True
        assert res.decision == "consolidate"
        blk = load_library_block("beliefs", library_dir=lib_dir)
        assert blk is not None
        assert blk.claims[0].reaffirmed_on == ("2026-11-24", "2026-11-28")
        assert blk.claims[0].text == _SAMPLE_BEL_01["text"]
