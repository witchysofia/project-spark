"""Tests for opt-in always-on `data/shelf/format.md` (`sug_e01f9b2687c5` / `sug_f2da31a74d1a`).

Verifies:
- Default opt-out (`format_shelf_enabled=False`) leaves non-opted-in entities (e.g. Azoth)
  100% untouched in shelf validation, shelf loading, and Block 1 prompt text.
- Opted-in (`format_shelf_enabled=True`) enforces fail-closed presence of `data/shelf/format.md`,
  loads it always-on, strips duplicated format prose from `TURN PROTOCOL` / `REPLY FORMAT`,
  and includes `format.md` in era snapshots.
- Mutual-review editing: Reverse Shelf Proposals (host -> companion) and Pending Drafts
  `replace_file` (companion -> host) both work with backups, while autonomous writes are
  hard-refused.
- Stream parser hardening: backtick-quoted `` `</shadow>` `` inside `<shadow>` never
  prematurely closes the shadow note, even across chunk boundaries.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import pytest
from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.sessions.models import Session
from django.test import Client, override_settings

from companion import views as companion_views
from companion.auth import TRUST_PRIMARY, SpeakerIdentity
from companion.config import load_companion_config
from companion.engine.prompt_layout import assemble_turn_prompt
from companion.engine.stream_parser import ShadowStreamParser
from companion.memory.autonomy import normalize_autonomous_block_id
from companion.memory.eras import create_era_snapshot, verify_era_snapshot
from companion.memory.promotion import (
    preview_draft_diff,
    promote_draft,
    propose_memory_update,
)
from companion.memory.shelf import (
    FORMAT_SHELF_FILENAME,
    MAX_FORMAT_SHELF_TOKENS,
    check_all_live_shelves,
    load_shelf,
    materialize_starter_shelf,
    validate_live_shelf_files,
)
from companion.memory.shelf_proposals import (
    apply_shelf_proposal,
    create_shelf_proposal,
    respond_to_shelf_proposal,
)


def _write_companion_cfg(cfg_path: Path, **overrides: Any) -> Path:
    base = {
        "name": "TestBeing",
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


class TestOptInShelfAndFailClosed:
    def test_default_disabled_leaves_shelf_and_prompt_unchanged(self, tmp_path: Path) -> None:
        shelf_dir = materialize_starter_shelf(tmp_path / "data" / "shelf", include_format=False)
        cfg_path = _write_companion_cfg(tmp_path / "config" / "companion.json")

        cfg = load_companion_config(cfg_path)
        assert cfg.format_shelf_enabled is False
        assert validate_live_shelf_files(shelf_dir=shelf_dir, include_format=False) == []

        bundle = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path)
        assert bundle.format_shelf_active is False
        assert bundle.get_file(FORMAT_SHELF_FILENAME) is None

        assembled = assemble_turn_prompt(
            shelf_text=bundle.rendered_text,
            speaker=_primary_speaker(),
            allowed_emotion_labels=["neutral", "intrigued"],
            tool_names=["load_block"],
            messages=[{"role": "user", "content": "Hi"}],
            prior_completed_turns=1,
            person_notes_exists=True,
            clock_block="CLOCK",
            carryover_block="",
            shelf_proposals_notice="",
            anchor_notice="",
            changelog_block="",
            matched_cues_block="",
            inventory_block="",
            shadow_claim_anchor_trial=False,
            format_shelf_active=bundle.format_shelf_active,
        )
        assert "Begin every reply with a brief 1 to 3 sentence `<shadow>...</shadow>`" in assembled.system_prompt
        assert "<shadow>1-2 sentences: blocks/tools checked and your stance</shadow>" in assembled.system_prompt
        assert "follow `data/shelf/format.md` verbatim" not in assembled.system_prompt

    def test_opted_in_loads_format_md_and_deduplicates_prompt(self, tmp_path: Path) -> None:
        shelf_dir = materialize_starter_shelf(tmp_path / "data" / "shelf", include_format=True)
        cfg_path = _write_companion_cfg(
            tmp_path / "config" / "companion.json",
            format_shelf_enabled=True,
            shadow_claim_anchor_trial=True,
        )

        bundle = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path)
        assert bundle.format_shelf_active is True
        fmt_file = bundle.get_file(FORMAT_SHELF_FILENAME)
        assert fmt_file is not None
        assert "=== SHELF: format.md ===" in bundle.rendered_text
        assert "# Turn Format" in fmt_file.content
        assert "turn_open" in fmt_file.content

        assembled = assemble_turn_prompt(
            shelf_text=bundle.rendered_text,
            speaker=_primary_speaker(),
            allowed_emotion_labels=["neutral", "intrigued"],
            tool_names=["load_block"],
            messages=[{"role": "user", "content": "Hi"}],
            prior_completed_turns=1,
            person_notes_exists=True,
            clock_block="CLOCK",
            carryover_block="",
            shelf_proposals_notice="",
            anchor_notice="",
            changelog_block="",
            matched_cues_block="",
            inventory_block="",
            has_untagged_history=True,
            shadow_claim_anchor_trial=True,
            format_shelf_active=bundle.format_shelf_active,
        )
        proto_text = dict(assembled.block1_parts)["block1_turn_protocol"]
        reply_fmt_text = dict(assembled.block1_parts)["block1_reply_format"]

        # Duplicated prose & claim-anchor bullet stripped from TURN PROTOCOL and REPLY FORMAT
        assert "follow `data/shelf/format.md` verbatim" in proto_text
        assert "Begin every reply with a brief 1 to 3 sentence" not in proto_text
        assert "Claim-anchored shadow trial" not in proto_text
        assert "[AUTHENTICATED SPEAKER]" in proto_text
        assert "<turn_context>" in proto_text

        assert "follow `data/shelf/format.md` verbatim" in reply_fmt_text
        assert "Allowed emotion labels from `emotions.md`: neutral, intrigued" in reply_fmt_text
        assert "<shadow>1-2 sentences:" not in reply_fmt_text

        # Block 3 drift reminder also points to format.md
        assert "follow `data/shelf/format.md` here" in assembled.turn_context_block

    def test_multi_entity_fail_closed_checks_only_opted_in_resident(self, tmp_path: Path) -> None:
        # House with two residents: azoth (opted out), second (opted in)
        reg_dir = tmp_path / "entities"
        reg_dir.mkdir(parents=True, exist_ok=True)
        (reg_dir / "registry.json").write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "house_name": "Test House",
                    "entities": [
                        {
                            "entity_id": "ent_azoth",
                            "slug": "azoth",
                            "display_name": "Azoth",
                            "enabled": True,
                        },
                        {
                            "entity_id": "ent_second",
                            "slug": "second",
                            "display_name": "Second",
                            "enabled": True,
                        },
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        materialize_starter_shelf(reg_dir / "azoth" / "data" / "shelf", include_format=False)
        _write_companion_cfg(
            reg_dir / "azoth" / "config" / "companion.json",
            name="Azoth",
            format_shelf_enabled=False,
        )
        materialize_starter_shelf(reg_dir / "second" / "data" / "shelf", include_format=False)
        _write_companion_cfg(
            reg_dir / "second" / "config" / "companion.json",
            name="",
            format_shelf_enabled=True,
        )

        # Missing second's format.md fails closed ONLY for second, not azoth
        missing = check_all_live_shelves(base_dir=tmp_path)
        assert len(missing) == 1
        assert missing[0][0] == "second"
        assert missing[0][1].name == "format.md"

        # Once second's format.md exists, check passes even with azoth having no format.md
        materialize_starter_shelf(reg_dir / "second" / "data" / "shelf", include_format=True)
        assert check_all_live_shelves(base_dir=tmp_path) == []

    def test_era_snapshot_includes_format_md_when_opted_in(self, tmp_path: Path) -> None:
        shelf_dir = materialize_starter_shelf(tmp_path / "data" / "shelf", include_format=True)
        cfg_path = _write_companion_cfg(
            tmp_path / "config" / "companion.json",
            format_shelf_enabled=True,
        )
        res = create_era_snapshot(
            label="with-format",
            shelf_dir=shelf_dir,
            eras_dir=tmp_path / "data" / "eras",
            turns_db_path=tmp_path / "data" / "db" / "turns.sqlite",
            companion_cfg_path=cfg_path,
            include_library=False,
        )
        assert FORMAT_SHELF_FILENAME in res.shelf_files
        assert (res.snapshot_dir / "shelf" / FORMAT_SHELF_FILENAME).is_file()
        assert verify_era_snapshot(res.snapshot_dir) is True


class TestMutualReviewFormatEditing:
    def test_reverse_shelf_proposal_for_format_md_creates_backup_and_applies(
        self, tmp_path: Path
    ) -> None:
        shelf_dir = materialize_starter_shelf(tmp_path / "data" / "shelf", include_format=True)
        proposals_dir = tmp_path / "data" / "shelf_proposals"
        backups_dir = tmp_path / "data" / "backups"

        prop = create_shelf_proposal(
            filename="format.md",
            proposed_content="# Turn Format\n\nUpdated rule.\n",
            rationale="Clarify format example",
            proposed_by="Sofia",
            shelf_dir=shelf_dir,
            proposals_dir=proposals_dir,
        )
        assert prop["filename"] == "format.md"
        assert prop["target_path"] == "data/shelf/format.md"

        respond_to_shelf_proposal(
            prop["proposal_id"],
            decision="accept",
            azoth_note="Looks clear.",
            proposals_dir=proposals_dir,
        )
        applied = apply_shelf_proposal(
            prop["proposal_id"],
            shelf_dir=shelf_dir,
            proposals_dir=proposals_dir,
            backups_dir=backups_dir,
        )
        assert applied["status"] == "applied"
        assert "Updated rule." in (shelf_dir / "format.md").read_text(encoding="utf-8")
        assert applied["backup_path"] and Path(applied["backup_path"]).is_file()

    def test_pending_draft_replace_file_for_format_md_requires_opt_in_and_backs_up(
        self, tmp_path: Path
    ) -> None:
        shelf_dir = materialize_starter_shelf(tmp_path / "data" / "shelf", include_format=True)
        drafts_dir = tmp_path / "data" / "drafts"
        backups_dir = tmp_path / "data" / "backups"
        cfg_dir = tmp_path / "config"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(Path(settings.COMPANION_CONFIG_DIR) / "models.json", cfg_dir / "models.json")

        # Opted-out entity cannot file Pending Draft against format.md
        _write_companion_cfg(cfg_dir / "companion.json", format_shelf_enabled=False)
        with override_settings(COMPANION_CONFIG_DIR=cfg_dir, COMPANION_DATA_DIR=tmp_path / "data"):
            with pytest.raises(PermissionError, match="format_shelf_enabled=false"):
                propose_memory_update(
                    target="data/shelf/format.md",
                    operation="replace_file",
                    payload={"content": "# Turn Format\n\nNew content.\n"},
                    rationale="Test blocked when disabled",
                    drafts_dir=drafts_dir,
                    shelf_dir=shelf_dir,
                )

        # Opted-in entity can draft, diff, and host-approve with backup
        _write_companion_cfg(cfg_dir / "companion.json", format_shelf_enabled=True)
        with override_settings(COMPANION_CONFIG_DIR=cfg_dir, COMPANION_DATA_DIR=tmp_path / "data"):
            # Empty content rejected
            with pytest.raises(ValueError, match="non-empty"):
                propose_memory_update(
                    target="data/shelf/format.md",
                    operation="replace_file",
                    payload={"content": "   "},
                    rationale="Empty",
                    drafts_dir=drafts_dir,
                    shelf_dir=shelf_dir,
                )
            # Over-cap content rejected
            with pytest.raises(ValueError, match="exceeds token discipline"):
                propose_memory_update(
                    target="data/shelf/format.md",
                    operation="replace_file",
                    payload={"content": "word " * (MAX_FORMAT_SHELF_TOKENS * 2)},
                    rationale="Too big",
                    drafts_dir=drafts_dir,
                    shelf_dir=shelf_dir,
                )

            draft = propose_memory_update(
                target="data/shelf/format.md",
                operation="replace_file",
                payload={"content": "# Turn Format\n\nTighter example.\n"},
                rationale="Clarify claim-check line",
                drafts_dir=drafts_dir,
                shelf_dir=shelf_dir,
                enforce_tier2a_only=True,
            )
            diff = preview_draft_diff(
                draft["draft_id"],
                drafts_dir=drafts_dir,
                shelf_dir=shelf_dir,
            )
            assert any("Tighter example." in line["text"] for line in diff["diff_lines"])

            approved = promote_draft(
                draft["draft_id"],
                drafts_dir=drafts_dir,
                shelf_dir=shelf_dir,
                backups_dir=backups_dir,
                ops_db_path=tmp_path / "data" / "db" / "locks.sqlite",
            )
            assert approved["status"] == "promoted"
            assert "Tighter example." in (shelf_dir / "format.md").read_text(encoding="utf-8")
            assert approved["backup_path"] and Path(approved["backup_path"]).is_file()

    def test_autonomous_write_hard_refuses_format_md(self) -> None:
        for target in ("format.md", "shelf/format.md", "data/shelf/format.md", "shelf:format"):
            with pytest.raises(PermissionError):
                normalize_autonomous_block_id(target)

    def test_room_config_ui_refuses_enabling_format_shelf_without_live_file(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data_dir = tmp_path / "data"
        materialize_starter_shelf(data_dir / "shelf", include_format=False)
        shutil.copytree(
            Path(settings.COMPANION_DATA_DIR) / "library",
            data_dir / "library",
            ignore=shutil.ignore_patterns("people"),
        )
        for sub in ("db", "drafts", "diary", "changes", "stats", "logs", "backups", "shelf_proposals"):
            (data_dir / sub).mkdir(parents=True, exist_ok=True)
        cfg_dir = tmp_path / "config"
        shutil.copytree(Path(settings.COMPANION_CONFIG_DIR), cfg_dir)
        _write_companion_cfg(cfg_dir / "companion.json", format_shelf_enabled=False)

        User = get_user_model()
        Session.objects.all().delete()
        User.objects.all().delete()
        User.objects.create_superuser(username="sofia", email="", password="pw", first_name="Sofia")
        monkeypatch.setattr(companion_views, "is_multi_entity_mode", lambda: False)

        try:
            with override_settings(COMPANION_DATA_DIR=data_dir, COMPANION_CONFIG_DIR=cfg_dir):
                client = Client()
                assert client.login(username="sofia", password="pw") is True

                payload = {
                    "crop_x": "-98",
                    "crop_y": "-56",
                    "crop_zoom": "1.0",
                    "portrait_scale": "1",
                    "timezone": "UTC",
                    "shelf_token_cap": "5000",
                    "max_cue_autoload": "2",
                    "associative_recall_mode": "shadow",
                    "associative_min_cosine": "0.62",
                    "associative_cold_min_cosine": "0.78",
                    "associative_max_stm": "2",
                    "associative_max_ltm": "3",
                    "associative_max_tokens": "500",
                    "associative_warm_turns": "6",
                    "associative_dim_turns": "20",
                    "format_shelf_enabled": "on",
                }
                # Fails closed when data/shelf/format.md is missing
                resp = client.post("/config/companion/save/", payload)
                assert resp.status_code == 200
                assert "Cannot enable format_shelf_enabled" in resp.content.decode("utf-8")
                assert load_companion_config().format_shelf_enabled is False

                # Shelf drawer hides format.md from proposable files while disabled
                shelf_resp = client.get("/drawers/shelf/")
                assert shelf_resp.status_code == 200
                assert 'value="format.md"' not in shelf_resp.content.decode("utf-8")

                # Once format.md exists, enabling succeeds and Shelf Inspector exposes it
                materialize_starter_shelf(
                    data_dir / "shelf",
                    src_dir=Path(__file__).resolve().parent.parent / "data" / "shelf",
                    include_format=True,
                )
                resp2 = client.post("/config/companion/save/", payload)
                assert resp2.status_code == 200
                assert "Saved config/companion.json" in resp2.content.decode("utf-8")
                assert load_companion_config().format_shelf_enabled is True

                shelf_resp2 = client.get("/drawers/shelf/")
                assert shelf_resp2.status_code == 200
                assert 'value="format.md"' in shelf_resp2.content.decode("utf-8")
        finally:
            Session.objects.all().delete()
            User.objects.all().delete()


class TestShadowParserBacktickGuard:
    def test_backtick_quoted_closing_shadow_tag_does_not_leak_note(self) -> None:
        raw = (
            "<shadow>Earlier I put the claim line after `</shadow>` by mistake.\n"
            'claim: "broke format twice" | record: read_session_turns | checked: yes — confirmed</shadow>\n'
            "opened: neutral\n"
            "Visible reply stays clean.\n"
            "<emotion>satisfied | format held cleanly</emotion>"
        )

        # Whole-chunk feed
        p1 = ShadowStreamParser()
        p1.feed(raw)
        p1.finish()
        assert "`</shadow>`" in p1.shadow_note
        assert "checked: yes" in p1.shadow_note
        assert p1.opened_emotion_raw == "neutral"
        assert p1.visible_text == "Visible reply stays clean."
        assert p1.emotion_tags_raw == ["satisfied | format held cleanly"]

        # Character-by-character streaming (splits directly after `</shadow> before closing `)
        p2 = ShadowStreamParser()
        for ch in raw:
            p2.feed(ch)
        p2.finish()
        assert p2.shadow_note == p1.shadow_note
        assert p2.opened_emotion_raw == "neutral"
        assert p2.visible_text == "Visible reply stays clean."
        assert p2.emotion_tags_raw == ["satisfied | format held cleanly"]

    def test_real_closing_shadow_tag_preceded_by_backtick_at_eof_still_closes(self) -> None:
        raw = "<shadow>Checked `foo`</shadow>"
        p = ShadowStreamParser()
        p.feed(raw)
        events = p.finish()
        assert p.shadow_emitted is True
        assert p.shadow_note == "Checked `foo`"
        assert any(ev.kind == "shadow" for ev in events)
