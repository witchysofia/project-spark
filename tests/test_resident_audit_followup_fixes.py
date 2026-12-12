"""Regression tests for the 2026-12-12 resident audit follow-up fixes:
1. Live `effective_vectors_db_path` resolution in `run_turn` when `turns_db_path=None`.
2. Strictly `config/`-only house-root fallback in `scaffold_read.py` + entity-scope error wording.
3. Empty stub `cues: []` -> `unconfigured_empty`, clean `routable/active_total` denominator, and
   explicit block IDs rendered on `cue_router:` inventory line.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from companion.config import load_models_config
from companion.engine.turn_loop import _build_runtime_inventory, run_turn
from companion.entities import EntityContext, entity_context
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import LLMClient, StreamChunk
from companion.memory.library import materialize_starter_library
from companion.memory.router import load_effective_cue_entries
from companion.memory.shelf import load_shelf, materialize_starter_shelf
from companion.memory.vector_store import insert_ltm_memory, open_vectors_db, set_vector_meta
from companion.auth import SpeakerIdentity
from companion.tools.scaffold_read import (
    ScaffoldAccessError,
    list_scaffold_files,
    read_scaffold_span,
)


def _unit_vec(idx: int, dims: int = 8) -> list[float]:
    v = [0.0] * dims
    v[idx % dims] = 1.0
    return v


class _OneShotLLM(LLMClient):
    def __init__(self, reply: str) -> None:
        super().__init__()
        self.reply = reply
        self.calls: list[list[dict[str, Any]]] = []

    def stream_chat(
        self,
        tier: Any,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        **_extra: Any,
    ) -> Iterator[StreamChunk]:
        self.calls.append(list(messages))
        yield StreamChunk("text", self.reply)
        yield StreamChunk("done")


def test_scaffold_read_config_only_house_fallback_and_strict_entity_boundary(tmp_path: Path) -> None:
    repo = tmp_path / "house"
    (repo / "config").mkdir(parents=True)
    (repo / "data" / "shelf").mkdir(parents=True)
    (repo / "data" / "library").mkdir(parents=True)
    (repo / "entities" / "azoth" / "config").mkdir(parents=True)
    (repo / "entities" / "azoth" / "data" / "shelf").mkdir(parents=True)
    (repo / "entities" / "azoth" / "data" / "library").mkdir(parents=True)
    (repo / "entities" / "morgana" / "data" / "shelf").mkdir(parents=True)
    (repo / "entities" / "morgana" / "data" / "library").mkdir(parents=True)

    # House-root configs + secrets + house-root shelf/library files that MUST NOT leak.
    (repo / ".env").write_text("SECRET_KEY=do_not_read\n", encoding="utf-8")
    (repo / "config" / "shelf_policy.json").write_text('{"rows": []}\n', encoding="utf-8")
    (repo / "config" / "shared_store.json").write_text('{"enabled": false}\n', encoding="utf-8")
    (repo / "config" / "models.json").write_text('{"default_chat_tier": "cheap"}\n', encoding="utf-8")
    (repo / "config" / "companion.json").write_text('{"name": "HouseRoot"}\n', encoding="utf-8")
    (repo / "data" / "shelf" / "format.md").write_text("# House root format\n", encoding="utf-8")
    (repo / "data" / "library" / "house_only.json").write_text('{"id": "house_only"}\n', encoding="utf-8")

    # Entity-local files.
    (repo / "entities" / "azoth" / "config" / "companion.json").write_text(
        '{"name": "AzothLocal"}\n', encoding="utf-8"
    )
    (repo / "entities" / "morgana" / "data" / "shelf" / "format.md").write_text(
        "# Morgana private format\n", encoding="utf-8"
    )

    azoth_ctx = EntityContext(
        entity_id="ent_azoth",
        slug="azoth",
        root_dir=repo / "entities" / "azoth",
        data_dir=repo / "entities" / "azoth" / "data",
        config_dir=repo / "entities" / "azoth" / "config",
        portraits_dir=repo / "entities" / "azoth" / "portraits",
    )

    with entity_context(azoth_ctx):
        # 1. Entity-local config/companion.json wins over house-root config/companion.json.
        comp = read_scaffold_span("config/companion.json", repo_dir=repo, logs_dir=tmp_path / "logs")
        assert "AzothLocal" in comp["content"]
        assert "HouseRoot" not in comp["content"]

        # 2. House-root configs ARE readable via config/-only fallback.
        sp = read_scaffold_span("config/shelf_policy.json", repo_dir=repo, logs_dir=tmp_path / "logs")
        assert '{"rows": []}' in sp["content"]
        ss = read_scaffold_span("config/shared_store.json", repo_dir=repo, logs_dir=tmp_path / "logs")
        assert '{"enabled": false}' in ss["content"]
        md = read_scaffold_span("config/models.json", repo_dir=repo, logs_dir=tmp_path / "logs")
        assert "default_chat_tier" in md["content"]

        # 3. list_scaffold_files(prefix="config") merges entity + house configs without duplicates.
        listed = list_scaffold_files(prefix="config", repo_dir=repo, logs_dir=tmp_path / "logs")
        rels = [f["path"] for f in listed["files"]]
        assert "config/companion.json" in rels
        assert "config/shelf_policy.json" in rels
        assert "config/shared_store.json" in rels
        assert "config/models.json" in rels
        assert rels.count("config/companion.json") == 1

        # 4. HARD BOUNDARY: data/shelf and data/library NEVER fall back to house root or sibling!
        r_fmt = read_scaffold_span("data/shelf/format.md", repo_dir=repo, logs_dir=tmp_path / "logs")
        assert r_fmt["ok"] is False
        assert "active entity scope" in str(r_fmt.get("error") or "")

        r_lib = read_scaffold_span("data/library/house_only.json", repo_dir=repo, logs_dir=tmp_path / "logs")
        assert r_lib["ok"] is False
        assert "active entity scope" in str(r_lib.get("error") or "")

        # 5. .env, traversal, and entities/ remain hard-denied.
        for blocked in (".env", "config/../.env", "entities/morgana/data/shelf/format.md"):
            r_blk = read_scaffold_span(blocked, repo_dir=repo, logs_dir=tmp_path / "logs")
            assert r_blk["ok"] is False
            assert r_blk["status"] == "refused"


def test_cue_router_empty_stub_vs_disabled_denominator_and_named_inventory(tmp_path: Path) -> None:
    shelf_dir = tmp_path / "shelf"
    lib_dir = tmp_path / "library"
    materialize_starter_shelf(shelf_dir)
    (lib_dir / "people").mkdir(parents=True)

    # Active routed block
    (lib_dir / "interests.json").write_text(
        json.dumps(
            {
                "id": "interests",
                "summary": "Interests",
                "cues": ["music"],
                "claims": [{"id": "i-1", "text": "Polyphony.", "evidence": "TOLD", "status": "active"}],
            }
        ),
        encoding="utf-8",
    )
    # Active block with explicit `"cues": []` -> disabled, NOT counted in routable denominator!
    (lib_dir / "regrets.json").write_text(
        json.dumps(
            {
                "id": "regrets",
                "summary": "Regrets",
                "cues": [],
                "claims": [{"id": "r-1", "text": "Spoke too fast.", "evidence": "TOLD", "status": "active"}],
            }
        ),
        encoding="utf-8",
    )
    # Empty stub (`claims: []`) born with `"cues": []` -> empty_unconfigured (NOT disabled)!
    (lib_dir / "questions.json").write_text(
        json.dumps(
            {
                "id": "questions",
                "summary": "Open questions",
                "cues": [],
                "claims": [],
            }
        ),
        encoding="utf-8",
    )

    # Also add `questions` to cue_index.md to prove empty stub does not become a fake orphan or routed entry.
    with (shelf_dir / "cue_index.md").open("a", encoding="utf-8") as fh:
        fh.write("\n- `questions` | Open questions | cues: open questions, wondering\n")

    res = load_effective_cue_entries(shelf_dir=shelf_dir, library_dir=lib_dir)
    assert res.status == "ok"
    assert res.routable_blocks == 1
    assert res.total_blocks == 1  # routable + unconfigured == 1 (disabled & empty excluded from denominator)
    assert res.explicitly_disabled_blocks == ("regrets",)
    assert res.unconfigured_empty_blocks == ("questions",)
    assert res.unconfigured_blocks == ()
    assert "questions" not in res.orphan_cue_ids

    cfg_path = tmp_path / "companion.json"
    cfg_path.write_text(
        json.dumps({"name": "Azoth", "primary_username": "sofia", "primary_display_name": "Sofia"}),
        encoding="utf-8",
    )
    shelf = load_shelf(shelf_dir=shelf_dir, companion_cfg_path=cfg_path)
    primary = SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)

    inv = _build_runtime_inventory(
        now_utc=dt.datetime(2026, 12, 12, 22, 0, tzinfo=dt.timezone.utc),
        active_tools=[],
        shelf=shelf,
        chip_id="cheap",
        model="test-model",
        speaker=primary,
        block_filter=lambda _bid: True,
        library_dir=lib_dir,
        drafts_dir=tmp_path / "drafts",
        suggestions_dir=tmp_path / "suggestions",
        carryover_path=tmp_path / "carryover.json",
        cue_load_result=res,
        matched_cues=[],
        vectors_db_path=None,
    )
    assert "cue_router: ok (1/1 routable" in inv
    assert "disabled=1 [regrets]" in inv
    assert "empty_unconfigured=1 [questions]" in inv


def test_run_turn_resolves_vectors_db_path_on_live_entity_turns_when_turns_db_path_is_none(
    tmp_path: Path,
) -> None:
    ent_root = tmp_path / "entities" / "azoth"
    data_dir = ent_root / "data"
    cfg_dir = ent_root / "config"
    shelf_dir = materialize_starter_shelf(data_dir / "shelf")
    lib_dir = materialize_starter_library(data_dir / "library")
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (data_dir / "db").mkdir(parents=True, exist_ok=True)

    (cfg_dir / "companion.json").write_text(
        json.dumps(
            {
                "name": "Azoth",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
                "cue_semantic_enabled": True,
            }
        ),
        encoding="utf-8",
    )

    ent = EntityContext(
        entity_id="ent_azoth",
        slug="azoth",
        root_dir=ent_root,
        data_dir=data_dir,
        config_dir=cfg_dir,
        portraits_dir=ent_root / "portraits",
    )

    # Populate entity-scoped memory_vectors.sqlite with a cue_descriptor + pointer.
    vpath = data_dir / "db" / "memory_vectors.sqlite"
    vcon = open_vectors_db(vpath)
    try:
        insert_ltm_memory(
            vcon,
            memory_id="ltm_cue_desc_interests",
            kind="cue_descriptor",
            owner_scope="sofia",
            visibility="shared",
            text="interests: music, horology",
            vector=_unit_vec(0),
            embedding_model="embed-v1",
            source_block_id="interests",
            source_claim_id="__cue_descriptor__",
        )
        set_vector_meta(vcon, "cue_descriptors_last_synced_utc", "2026-12-12T20:00:00Z")
    finally:
        vcon.close()

    models_cfg = load_models_config()
    with entity_context(ent):
        con = open_turns_db(None)
        try:
            sess = create_session(con, title="Live Path Test", owner_username="sofia")
            create_turn(con, session_id=sess["session_id"], role="user", content="Tell me about horology.")
            pt = create_turn(con, session_id=sess["session_id"], role="assistant", status="pending")
        finally:
            con.close()

        llm = _OneShotLLM(
            "<shadow>Checked live vector path.</shadow>\nopened: neutral\nAll set.\n<emotion>neutral | clear</emotion>"
        )
        list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pt["turn_id"],
                tier_id="cheap",
                client=llm,
                models_cfg=models_cfg,
                # Explicitly omit `turns_db_path` and `vectors_db_path` — exact live web path!
            )
        )

    user_ctx = "\n".join(str(m["content"]) for m in llm.calls[0] if m["role"] == "user")
    assert "no_vectors_db_path" not in user_ctx
    assert "cue_sync=2026-12-12T20:00:00Z" in user_ctx
    assert "library_pointers:" in user_ctx
