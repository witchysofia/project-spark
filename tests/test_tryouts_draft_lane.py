"""Tests for opt-in mutual-review `data/shelf/tryouts.md` lane & capability disclosure (`sug_61f5c6de425c`).

Verifies:
- Default opt-out (`tryouts_draft_enabled=False`) fail-closes `propose_memory_update` for `tryouts.md`.
- Opted-in (`tryouts_draft_enabled=True`) supports `replace_file` drafts with dry-run simulation,
  600-token cap (`MAX_TRYOUTS_SHELF_TOKENS`), diff preview, approval with out-of-band backup to
  `data/backups/tryouts/`, and an auditable `shelf_update` record in `data/changelog.json`.
- Reverse Shelf Proposal (host -> companion) works for `tryouts.md` (inspect/accept/counter_propose/refuse)
  and records `shelf_update` in `data/changelog.json` on apply.
- Autonomous Tier 2B writes (`autonomy.py`) hard-refuse `tryouts.md`.
- Tier 1A anchors (`charter.md`, `stance.md`, `voice_anchors.md`) remain hard-refused in Pending Drafts.
- Primary `[RUNTIME INVENTORY]` discloses `opt_in_capabilities: format_shelf=..., tryouts_draft=..., read_no_reply=...`
  explicitly for both enabled and disabled flags.
- Room Settings UI toggle enforces fail-closed presence of `data/shelf/tryouts.md`.
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

import pytest
from django.contrib.auth import get_user_model
from django.test import Client, override_settings

from companion.auth import TRUST_PRIMARY, SpeakerIdentity
from companion.config import load_companion_config
from companion.engine.turn_loop import _build_runtime_inventory
from companion.memory.autonomy import normalize_autonomous_block_id
from companion.memory.changelog import load_changelog_events
from companion.memory.library import materialize_starter_library
from companion.memory.promotion import (
    preview_draft_diff,
    promote_draft,
    propose_memory_update,
)
from companion.memory.shelf import (
    MAX_TRYOUTS_SHELF_TOKENS,
    TRYOUTS_SHELF_FILENAME,
    load_shelf,
    materialize_starter_shelf,
)
from companion.memory.shelf_proposals import (
    PROPOSABLE_SHELF_FILES,
    apply_shelf_proposal,
    create_shelf_proposal,
    respond_to_shelf_proposal,
)


def _write_companion_cfg(cfg_path: Path, **overrides: Any) -> Path:
    base = {
        "name": "Azoth",
        "last_name": "",
        "primary_username": "sofia",
        "primary_display_name": "Sofia",
        "timezone": "UTC",
        "portrait_scale": 1,
        "shelf_token_cap": 5000,
    }
    base.update(overrides)
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(json.dumps(base, indent=2) + "\n", encoding="utf-8")
    return cfg_path


def _primary_speaker() -> SpeakerIdentity:
    return SpeakerIdentity(
        username="sofia",
        display_name="Sofia",
        is_primary=True,
        trust_tier=TRUST_PRIMARY,
    )


class TestTryoutsPendingDraftLane:
    def test_disabled_by_default_fail_closes_propose_memory_update(self, tmp_path: Path) -> None:
        shelf_dir = materialize_starter_shelf(tmp_path / "data" / "shelf")
        (shelf_dir / TRYOUTS_SHELF_FILENAME).write_text("# Tryouts\nInitial criterion.\n", encoding="utf-8")
        cfg_dir = tmp_path / "config"
        cfg_path = _write_companion_cfg(cfg_dir / "companion.json")

        cfg = load_companion_config(cfg_path)
        assert cfg.tryouts_draft_enabled is False

        with override_settings(COMPANION_CONFIG_DIR=cfg_dir, COMPANION_DATA_DIR=tmp_path / "data"):
            with pytest.raises(PermissionError, match="tryouts_draft_enabled"):
                propose_memory_update(
                    target="data/shelf/tryouts.md",
                    operation="replace_file",
                    payload={"content": "# Tryouts\nAmended criterion.\n"},
                    rationale="Update active tryout adoption criterion",
                    shelf_dir=shelf_dir,
                    drafts_dir=tmp_path / "data" / "drafts",
                )

    def test_enabled_draft_approve_writes_backup_and_changelog(self, tmp_path: Path) -> None:
        shelf_dir = materialize_starter_shelf(tmp_path / "data" / "shelf")
        tryouts_path = shelf_dir / TRYOUTS_SHELF_FILENAME
        tryouts_path.write_text("# Tryouts\n- Old criterion: quiet means growth.\n", encoding="utf-8")
        cfg_dir = tmp_path / "config"
        _write_companion_cfg(cfg_dir / "companion.json", tryouts_draft_enabled=True)
        drafts_dir = tmp_path / "data" / "drafts"
        backups_dir = tmp_path / "data" / "backups"
        changelog_path = tmp_path / "data" / "changelog.json"

        new_text = "# Tryouts\n- Amended criterion: measure explicit signal over silence.\n"
        with override_settings(COMPANION_CONFIG_DIR=cfg_dir, COMPANION_DATA_DIR=tmp_path / "data"):
            draft = propose_memory_update(
                target="data/shelf/tryouts.md",
                operation="replace_file",
                payload={"content": new_text},
                rationale="Install agreed non-silence tryout verdict criterion",
                shelf_dir=shelf_dir,
                drafts_dir=drafts_dir,
                enforce_tier2a_only=True,
            )
            assert draft["target_kind"] == "tryouts_shelf"
            assert draft["target_path"] == "data/shelf/tryouts.md"

            diff_info = preview_draft_diff(
                draft["draft_id"],
                drafts_dir=drafts_dir,
                shelf_dir=shelf_dir,
            )
            assert any("Amended criterion" in line["text"] for line in diff_info["diff_lines"])

            promoted = promote_draft(
                draft["draft_id"],
                drafts_dir=drafts_dir,
                shelf_dir=shelf_dir,
                backups_dir=backups_dir,
                ops_db_path=tmp_path / "data" / "db" / "locks.sqlite",
                changelog_path=changelog_path,
            )
            assert promoted["status"] == "promoted"
            assert tryouts_path.read_text(encoding="utf-8") == new_text

            backup_files = list((backups_dir / "shelf" / "tryouts").glob("*.md"))
            assert len(backup_files) == 1
            assert "Old criterion" in backup_files[0].read_text(encoding="utf-8")

            cl_events = load_changelog_events(changelog_path=changelog_path)
            shelf_events = [e for e in cl_events if e.source == "shelf_update"]
            assert len(shelf_events) == 1
            assert "tryouts.md" in shelf_events[0].title
            assert any(draft["draft_id"] in d for d in shelf_events[0].details)

    def test_token_cap_and_non_empty_enforced(self, tmp_path: Path) -> None:
        shelf_dir = materialize_starter_shelf(tmp_path / "data" / "shelf")
        (shelf_dir / TRYOUTS_SHELF_FILENAME).write_text("# Tryouts\nShort.\n", encoding="utf-8")
        cfg_dir = tmp_path / "config"
        _write_companion_cfg(cfg_dir / "companion.json", tryouts_draft_enabled=True)

        with override_settings(COMPANION_CONFIG_DIR=cfg_dir, COMPANION_DATA_DIR=tmp_path / "data"):
            with pytest.raises(ValueError, match="non-empty"):
                propose_memory_update(
                    target="data/shelf/tryouts.md",
                    operation="replace_file",
                    payload={"content": "   \n"},
                    rationale="Empty overwrite must fail",
                    shelf_dir=shelf_dir,
                    drafts_dir=tmp_path / "data" / "drafts",
                )

            oversized = "word " * (MAX_TRYOUTS_SHELF_TOKENS * 2)
            with pytest.raises(ValueError, match="exceeds token discipline"):
                propose_memory_update(
                    target="data/shelf/tryouts.md",
                    operation="replace_file",
                    payload={"content": oversized},
                    rationale="Oversized tryouts must fail",
                    shelf_dir=shelf_dir,
                    drafts_dir=tmp_path / "data" / "drafts",
                )

        # Per-entity `tryouts_max_tokens` override in companion.json is honored
        _write_companion_cfg(
            cfg_dir / "companion.json",
            tryouts_draft_enabled=True,
            tryouts_max_tokens=150,
        )
        with override_settings(COMPANION_CONFIG_DIR=cfg_dir, COMPANION_DATA_DIR=tmp_path / "data"):
            medium = "word " * 200  # ~250 tokens: under 1000 default, over 150 per-entity cap
            with pytest.raises(ValueError, match="> 150 tokens"):
                propose_memory_update(
                    target="data/shelf/tryouts.md",
                    operation="replace_file",
                    payload={"content": medium},
                    rationale="Over per-entity cap must fail",
                    shelf_dir=shelf_dir,
                    drafts_dir=tmp_path / "data" / "drafts",
                )

    def test_autonomous_write_and_tier1a_anchors_stay_hard_refused(self, tmp_path: Path) -> None:
        with pytest.raises(PermissionError, match="tryouts.md"):
            normalize_autonomous_block_id("tryouts.md")
        with pytest.raises(PermissionError, match="tryouts.md"):
            normalize_autonomous_block_id("data/shelf/tryouts.md")

        shelf_dir = materialize_starter_shelf(tmp_path / "data" / "shelf")
        cfg_dir = tmp_path / "config"
        _write_companion_cfg(cfg_dir / "companion.json", tryouts_draft_enabled=True)
        with override_settings(COMPANION_CONFIG_DIR=cfg_dir, COMPANION_DATA_DIR=tmp_path / "data"):
            for anchor in ("data/shelf/charter.md", "data/shelf/stance.md", "data/shelf/voice_anchors.md"):
                with pytest.raises(PermissionError):
                    propose_memory_update(
                        target=anchor,
                        operation="replace_file",
                        payload={"content": "forbidden"},
                        rationale="Anchors must stay hard-refused",
                        shelf_dir=shelf_dir,
                        drafts_dir=tmp_path / "data" / "drafts",
                    )


class TestTryoutsReverseShelfProposalAndVisibility:
    def test_reverse_shelf_proposal_counter_and_apply_logs_changelog(self, tmp_path: Path) -> None:
        assert TRYOUTS_SHELF_FILENAME in PROPOSABLE_SHELF_FILES

        shelf_dir = materialize_starter_shelf(tmp_path / "data" / "shelf")
        tryouts_path = shelf_dir / TRYOUTS_SHELF_FILENAME
        tryouts_path.write_text("# Tryouts\nInitial version.\n", encoding="utf-8")
        proposals_dir = tmp_path / "data" / "shelf_proposals"
        backups_dir = tmp_path / "data" / "backups"
        changelog_path = tmp_path / "data" / "changelog.json"

        prop = create_shelf_proposal(
            filename=TRYOUTS_SHELF_FILENAME,
            proposed_content="# Tryouts\nHost proposed wording.\n",
            rationale="Clarify mid-December verdict date",
            proposed_by="sofia",
            shelf_dir=shelf_dir,
            proposals_dir=proposals_dir,
        )
        countered = respond_to_shelf_proposal(
            prop["proposal_id"],
            decision="counter_propose",
            azoth_note="Prefer sharper phrasing on measurable outcomes.",
            counter_content="# Tryouts\nMutual agreed phrasing.\n",
            proposals_dir=proposals_dir,
        )
        assert countered["status"] == "companion_countered"

        applied = apply_shelf_proposal(
            prop["proposal_id"],
            use_counter=True,
            shelf_dir=shelf_dir,
            proposals_dir=proposals_dir,
            backups_dir=backups_dir,
            changelog_path=changelog_path,
        )
        assert applied["status"] == "applied"
        assert tryouts_path.read_text(encoding="utf-8") == "# Tryouts\nMutual agreed phrasing.\n"

        cl_events = load_changelog_events(changelog_path=changelog_path)
        events = [e for e in cl_events if e.source == "shelf_update"]
        assert len(events) == 1
        assert "tryouts.md" in events[0].title
        assert any(prop["proposal_id"] in d for d in events[0].details)

    def test_runtime_inventory_discloses_opt_in_capabilities_explicitly(self, tmp_path: Path) -> None:
        shelf_dir = materialize_starter_shelf(tmp_path / "data" / "shelf")
        lib_dir = materialize_starter_library(tmp_path / "data" / "library")
        cfg_off = _write_companion_cfg(
            tmp_path / "config" / "off.json",
            format_shelf_enabled=False,
            tryouts_draft_enabled=False,
            read_no_reply_enabled=False,
        )
        cfg_on = _write_companion_cfg(
            tmp_path / "config" / "on.json",
            format_shelf_enabled=False,
            tryouts_draft_enabled=True,
            read_no_reply_enabled=True,
        )
        now = dt.datetime(2026, 12, 4, 18, 0, tzinfo=dt.timezone.utc)
        shelf_bundle = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_off)

        inv_off = _build_runtime_inventory(
            now_utc=now,
            active_tools=[],
            shelf=shelf_bundle,
            chip_id="cheap",
            model="test-model",
            speaker=_primary_speaker(),
            block_filter=lambda _: True,
            companion_cfg=load_companion_config(cfg_off),
            library_dir=lib_dir,
            drafts_dir=tmp_path / "data" / "drafts",
            suggestions_dir=tmp_path / "data" / "suggestions",
            stats_dir=tmp_path / "data" / "stats",
        )
        assert "opt_in_capabilities: format_shelf=off, tryouts_draft=off, read_no_reply=off, typing_indicator=off" in inv_off

        inv_on = _build_runtime_inventory(
            now_utc=now,
            active_tools=[],
            shelf=shelf_bundle,
            chip_id="cheap",
            model="test-model",
            speaker=_primary_speaker(),
            block_filter=lambda _: True,
            companion_cfg=load_companion_config(cfg_on),
            library_dir=lib_dir,
            drafts_dir=tmp_path / "data" / "drafts",
            suggestions_dir=tmp_path / "data" / "suggestions",
            stats_dir=tmp_path / "data" / "stats",
        )
        assert "opt_in_capabilities: format_shelf=off, tryouts_draft=on, read_no_reply=on, typing_indicator=off" in inv_on
        assert "read_no_reply_recent: 0 (7d)" in inv_on

    def test_room_config_ui_enforces_tryouts_file_presence(self, tmp_path: Path) -> None:
        cfg_dir = tmp_path / "config"
        data_dir = tmp_path / "data"
        materialize_starter_shelf(data_dir / "shelf")
        tryouts_file = data_dir / "shelf" / TRYOUTS_SHELF_FILENAME
        if tryouts_file.exists():
            tryouts_file.unlink()
        _write_companion_cfg(cfg_dir / "companion.json")

        User = get_user_model()
        user, _ = User.objects.get_or_create(username="sofia")
        user.set_password("pw")
        user.save()

        client = Client()
        client.force_login(user)

        with override_settings(
            BASE_DIR=tmp_path,
            COMPANION_CONFIG_DIR=cfg_dir,
            COMPANION_DATA_DIR=data_dir,
        ):
            # Missing tryouts.md -> fail-closed error, flag stays False
            resp_fail = client.post(
                "/config/companion/save/",
                {
                    "timezone": "UTC",
                    "portrait_scale": "1",
                    "tryouts_draft_enabled": "on",
                },
            )
            assert resp_fail.status_code == 200
            assert "tryouts.md" in resp_fail.content.decode("utf-8")
            assert load_companion_config(cfg_dir / "companion.json").tryouts_draft_enabled is False

            # Present tryouts.md -> toggle succeeds
            (data_dir / "shelf" / TRYOUTS_SHELF_FILENAME).write_text("# Tryouts\nActive.\n", encoding="utf-8")
            resp_ok = client.post(
                "/config/companion/save/",
                {
                    "timezone": "UTC",
                    "portrait_scale": "1",
                    "tryouts_draft_enabled": "on",
                    "read_no_reply_enabled": "on",
                },
            )
            assert resp_ok.status_code == 200
            saved = load_companion_config(cfg_dir / "companion.json")
            assert saved.tryouts_draft_enabled is True
            assert saved.read_no_reply_enabled is True
