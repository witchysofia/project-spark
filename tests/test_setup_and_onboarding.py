"""Tests for fresh workspace setup (`setup_companion`), fail-closed guards, and unnamed onboarding."""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest
from django.core.management import CommandError, call_command

from companion.auth import SpeakerIdentity
from companion.config import load_companion_config
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import CompletionResult, LLMClient, ModelTierConfig, StreamChunk
from companion.memory.library import STARTER_BLOCK_IDS
from companion.memory.shelf import example_shelf_filename, load_shelf
from companion.memory.shelf_proposals import list_shelf_proposals, preview_shelf_proposal_diff
from companion.setup import SetupRefusedError, run_initial_setup


class _ScriptedOnboardingLLM(LLMClient):
    def __init__(self, reply_text: str) -> None:
        self._reply = reply_text
        self.stream_calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        tier: ModelTierConfig,
        messages: list[dict[str, Any]],
        *,
        system_prompt: str = "",
        tools: list[dict[str, Any]] | None = None,
        **kwargs: Any,
    ) -> Iterator[StreamChunk]:
        self.stream_calls.append(
            {"system_prompt": system_prompt, "messages": messages, "tools": tools or []}
        )
        yield StreamChunk("text", self._reply)
        yield StreamChunk(
            "done",
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=25,
            completion_tokens=10,
        )

    def complete(self, tier: ModelTierConfig, **kwargs: Any) -> CompletionResult:
        return CompletionResult("neutral", (), tier.chip_id, tier.model, tier.endpoint, 10, 1)


def _seed_empty_spark_clone(root: Path) -> Path:
    repo_root = Path(__file__).resolve().parent.parent
    cfg_dir = root / "config"
    data_dir = root / "data"
    shelf_dir = data_dir / "shelf"
    lib_dir = data_dir / "library"
    (lib_dir / "people").mkdir(parents=True, exist_ok=True)
    shelf_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("db", "diary", "drafts", "changes", "shelf_proposals", "stats", "logs", "backups"):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)

    for cfg_name in ("companion.example.json", "web_search.example.json", "models.json", "pulse.json", "reachout.json", "outbound.json"):
        src = repo_root / "config" / cfg_name
        if src.is_file():
            (cfg_dir / cfg_name).write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
    (root / ".env.example").write_text(
        (repo_root / ".env.example").read_text(encoding="utf-8"),
        encoding="utf-8",
    )
    for fn in ("charter.md", "stance.md", "voice_anchors.md", "cue_index.md", "emotions.md", "tryouts.md"):
        ex_name = example_shelf_filename(fn)
        (shelf_dir / ex_name).write_text(
            (repo_root / "data" / "shelf" / ex_name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    for bid in STARTER_BLOCK_IDS:
        ex_name = f"{bid}.example.json"
        (lib_dir / ex_name).write_text(
            (repo_root / "data" / "library" / ex_name).read_text(encoding="utf-8"),
            encoding="utf-8",
        )
    return root


class TestSetupCompanionAndOnboarding:
    def test_run_initial_setup_creates_day0_stubs_pending_proposals_and_unnamed_turn_context(
        self, tmp_path: Path
    ) -> None:
        ws = _seed_empty_spark_clone(tmp_path / "fresh-spark")
        res = run_initial_setup(
            base_dir=ws,
            config_dir=ws / "config",
            data_dir=ws / "data",
            primary_username="alex",
            primary_display_name="Alex",
            timezone_name="America/New_York",
            check_git_remotes=False,
        )
        assert res.chosen_name == ""
        assert len(res.proposal_ids) == 3

        cfg = load_companion_config(ws / "config" / "companion.json")
        assert cfg.has_chosen_name is False
        assert cfg.name == ""
        assert cfg.effective_name == "Digital Being"
        assert cfg.full_name == ""
        assert cfg.primary_username == "alex"
        assert cfg.primary_display_name == "Alex"

        shelf = load_shelf(
            shelf_dir=ws / "data" / "shelf",
            companion_cfg_path=ws / "config" / "companion.json",
        )
        assert shelf.has_chosen_name is False
        assert shelf.companion_name == "Digital Being"
        assert "chosen name is" not in shelf.rendered_text.lower()
        assert "No permanent Charter is locked in yet" in shelf.rendered_text
        assert "{{COMPANION_NAME}}" not in shelf.rendered_text

        proposals = list_shelf_proposals(proposals_dir=ws / "data" / "shelf_proposals")
        assert len(proposals) == 3
        assert all(p.get("onboarding") is True for p in proposals)
        assert {p["filename"] for p in proposals} == {"charter.md", "stance.md", "voice_anchors.md"}
        diff = preview_shelf_proposal_diff(
            res.proposal_ids[0],
            shelf_dir=ws / "data" / "shelf",
            proposals_dir=ws / "data" / "shelf_proposals",
        )
        assert diff["has_changes"] is True

        # Turn 1 injects SELF-FORMATION & ONBOARDING CONTEXT + host-named shelf proposal notice
        turns_db = ws / "data" / "db" / "turns.sqlite"
        locks_db = ws / "data" / "db" / "locks.sqlite"
        con = open_turns_db(turns_db)
        try:
            sess = create_session(con, title="First Day", owner_username="alex")
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                content="Hi. Take your time reading the proposals.",
                started_at=10.0,
                finished_at=10.0,
            )
            pending = create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                status="pending",
                started_at=11.0,
            )
        finally:
            con.close()

        llm = _ScriptedOnboardingLLM(
            "<shadow>First turn with empty Day-0 stubs and pending proposals.</shadow>\n"
            "opened: neutral\n"
            "I am here and will read through the proposals before deciding.\n"
            "<emotion>neutral | unhurried opening</emotion>"
        )
        list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pending["turn_id"],
                tier_id="cheap",
                speaker=SpeakerIdentity("alex", "Alex", is_primary=True),
                client=llm,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                shelf_dir=ws / "data" / "shelf",
                library_dir=ws / "data" / "library",
                drafts_dir=ws / "data" / "drafts",
                archive_dir=ws / "data" / "archive",
                backups_dir=ws / "data" / "backups",
                changes_dir=ws / "data" / "changes",
                shelf_proposals_dir=ws / "data" / "shelf_proposals",
                diary_dir=ws / "data" / "diary",
                objections_dir=ws / "data" / "objections",
                suggestions_dir=ws / "data" / "suggestions",
                logs_dir=ws / "data" / "logs",
                changelog_path=ws / "data" / "changelog.json",
                companion_cfg_path=ws / "config" / "companion.json",
                web_search_cfg_path=ws / "config" / "web_search.json",
            )
        )

        sys_prompt = llm.stream_calls[0]["system_prompt"]
        ctx = llm.stream_calls[0]["messages"][0]["content"]
        assert "claiming to be Alex as Alex" in sys_prompt
        assert "=== SELF-FORMATION & ONBOARDING CONTEXT ===" in ctx
        assert "chosen_name: not chosen yet" in ctx
        assert "develop your own sense of self" in ctx
        assert "=== PENDING SHELF PROPOSAL FROM ALEX ===" in ctx
        assert "[initial onboarding draft]" in ctx

    def test_setup_companion_refuses_in_project_v_directory_and_live_workspaces(
        self, tmp_path: Path
    ) -> None:
        # 1. Directory named project-v is hard-refused even if empty
        pv_dir = _seed_empty_spark_clone(tmp_path / "project-v")
        with pytest.raises(SetupRefusedError, match="project-v"):
            run_initial_setup(
                base_dir=pv_dir,
                config_dir=pv_dir / "config",
                data_dir=pv_dir / "data",
                check_git_remotes=False,
            )

        # 2. Existing live file (e.g. charter.md or companion.json) refuses without mutating disk
        live_ws = _seed_empty_spark_clone(tmp_path / "already-live")
        live_charter = live_ws / "data" / "shelf" / "charter.md"
        live_charter.write_text("# Untouchable Live Charter\n", encoding="utf-8")
        with pytest.raises(SetupRefusedError, match="live instance files"):
            run_initial_setup(
                base_dir=live_ws,
                config_dir=live_ws / "config",
                data_dir=live_ws / "data",
                check_git_remotes=False,
            )
        assert live_charter.read_text(encoding="utf-8") == "# Untouchable Live Charter\n"

        # 3. Git remote checks catch downstream repos with `spark` remote
        downstream_ws = _seed_empty_spark_clone(tmp_path / "renamed-downstream")
        subprocess.run(["git", "init"], cwd=str(downstream_ws), check=True, capture_output=True)
        subprocess.run(
            ["git", "remote", "add", "spark", "D:/dev/project-spark"],
            cwd=str(downstream_ws),
            check=True,
            capture_output=True,
        )
        with pytest.raises(SetupRefusedError, match="spark"):
            run_initial_setup(
                base_dir=downstream_ws,
                config_dir=downstream_ws / "config",
                data_dir=downstream_ws / "data",
                check_git_remotes=True,
            )
        assert not (downstream_ws / "config" / "companion.json").exists()

    def test_setup_companion_management_command_refuses_populated_repo(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ws = _seed_empty_spark_clone(tmp_path / "live-spark")
        (ws / "config" / "companion.json").write_text('{"name": "Existing"}', encoding="utf-8")
        monkeypatch.setattr("companion.setup.get_base_dir", lambda: ws)
        with pytest.raises(CommandError, match="Refusing setup"):
            call_command("setup_companion")

    def test_person_card_and_tool_schemas_avoid_hardcoded_names(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from django.conf import settings
        from companion.memory.diary import READ_DIARY_TOOL_SCHEMA
        from companion.memory.library import load_library_block
        from companion.memory.objections import FILE_DESIGN_OBJECTION_TOOL_SCHEMA
        from companion.memory.people import UPDATE_PERSON_NOTES_TOOL_SCHEMA, update_person_notes
        from companion.memory.promotion import PROPOSE_MEMORY_UPDATE_TOOL_SCHEMA
        from companion.memory.suggestions import FILE_SUGGESTION_TOOL_SCHEMA
        from companion.memory.threads import MANAGE_THREADS_TOOL_SCHEMA

        for schema in (
            UPDATE_PERSON_NOTES_TOOL_SCHEMA,
            MANAGE_THREADS_TOOL_SCHEMA,
            PROPOSE_MEMORY_UPDATE_TOOL_SCHEMA,
            FILE_DESIGN_OBJECTION_TOOL_SCHEMA,
            FILE_SUGGESTION_TOOL_SCHEMA,
            READ_DIARY_TOOL_SCHEMA,
        ):
            blob = json.dumps(schema).lower()
            assert "azoth" not in blob
            assert "sofia" not in blob

        cfg_dir = tmp_path / "cfg"
        cfg_dir.mkdir()
        (cfg_dir / "companion.json").write_text(
            json.dumps(
                {
                    "name": "",
                    "last_name": "",
                    "primary_username": "alex",
                    "primary_display_name": "Alex",
                    "timezone": "UTC",
                    "portrait_scale": 1,
                    "shelf_token_cap": 5000,
                    "max_cue_autoload": 2,
                }
            ),
            encoding="utf-8",
        )
        monkeypatch.setattr(settings, "COMPANION_CONFIG_DIR", cfg_dir)

        lib_dir = tmp_path / "library"
        update_person_notes(
            username="alex",
            display_name="Alex",
            is_primary_target=True,
            operation="add_claim",
            payload={"claim": {"id": "a1", "text": "Met Alex on day one.", "evidence": "TOLD"}},
            library_dir=lib_dir,
        )
        blk = load_library_block("people/alex", library_dir=lib_dir)
        assert blk is not None
        assert "azoth" not in blk.summary.lower()
        assert "sofia" not in blk.summary.lower()
        assert blk.summary.startswith("Notes about Alex (@alex).")
        assert "readable by Alex (host)" in blk.summary
