"""Offline unit & integration tests for associative_memory_status & search_associative_memory.

Covers Mochi SPEC §5, §6, §7, §8, §11, §12, §13 + Collette hardening review:
- Live per-entity config provenance (never confuses repo default for live mode) & changelog revision visibility
- Status in off / shadow (withheld_in_shadow) / active / empty / pending / stale / mixed-models / mismatch / disabled
- Deliberate semantic search without exact lexical phrase overlap
- Short-circuit before embedding API (zero wasted calls) + in-memory TTL query-embedding cache
- Post-wall SQL visibility enforcement, guest non-leak (no visibility_filtered_all side channel), cross-resident isolation, zero diary leaks
- Strict read-only DB handle (`PRAGMA query_only = ON` negative UPDATE test) & zero LTP/recall_count mutations
- Keyed HMAC query hash in audit log (no raw query by default)
- Canonical dedupe preserving corrections + concurrent hybrid lexical arm (RRF, exact-phrase tier, told never upgraded to read, honest partial_semantic_failed)
- Home turn_loop tool mounting under config gates
"""

from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
from pathlib import Path
from typing import Any

import pytest

from companion.auth import SpeakerIdentity
from companion.config import CompanionSettings, EmbeddingConfig, ModelTierConfig, ModelsConfig
from companion.engine.turn_loop import _make_default_tool_handlers
from companion.memory.associative_search import (
    ASSOCIATIVE_SEARCH_AUDIT_FILENAME,
    clear_query_embedding_cache,
    get_associative_memory_status,
    search_associative_memory,
)
from companion.memory.embeddings import EmbedInput, EmbedVector, EmbeddingClient, EmbeddingError
from companion.memory.router import search_archive
from companion.memory.vector_store import (
    insert_ltm_memory,
    insert_stm_memory,
    open_vectors_db,
    open_vectors_db_query_only,
)


def _unit(vals: list[float]) -> list[float]:
    n = math.sqrt(sum(v * v for v in vals))
    return [v / n for v in vals] if n > 0 else vals


class _StubEmbeddingClient:
    """Deterministic offline embedding stub mapping substrings to fixed 4-d unit vectors."""

    def __init__(
        self,
        mapping: dict[str, list[float]],
        *,
        model: str = "test-embed-4d",
        fail_with: Exception | None = None,
    ) -> None:
        self.mapping = {k.lower(): _unit(v) for k, v in mapping.items()}
        self.model = model
        self.fail_with = fail_with
        self.calls: list[str] = []
        self.cfg = EmbeddingConfig(
            enabled=True,
            provider="gemini",
            model=model,
            dimensions=4,
            api_key_env="GEMINI_API_KEY",
        )

    def embed(self, item: EmbedInput | str, *, task_type: str = "RETRIEVAL_QUERY") -> EmbedVector:
        text = item.combined_text() if isinstance(item, EmbedInput) else str(item or "")
        self.calls.append(text)
        if self.fail_with is not None:
            raise self.fail_with
        low = text.lower()
        for key, vec in self.mapping.items():
            if key in low:
                return EmbedVector(
                    values=tuple(vec),
                    dimensions=len(vec),
                    model=self.model,
                    provider="gemini",
                    is_fallback=False,
                )
        return EmbedVector(
            values=tuple(_unit([0.0, 0.0, 0.0, 1.0])),
            dimensions=4,
            model=self.model,
            provider="gemini",
            is_fallback=False,
        )


def _make_comp_cfg(**kwargs: Any) -> CompanionSettings:
    defaults: dict[str, Any] = {
        "name": "Azoth",
        "portrait_scale": 100,
        "shelf_token_cap": 1500,
    }
    defaults.update(kwargs)
    return CompanionSettings(**defaults)


def _make_models_cfg(*, enabled: bool = True, model: str = "test-embed-4d", dims: int = 4) -> ModelsConfig:
    tier = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="test-model",
        endpoint="http://127.0.0.1:9",
        api_key_env="TEST_API_KEY",
        max_tokens=1024,
        temperature=0.2,
    )
    return ModelsConfig(
        default_chat_tier="cheap",
        background_jobs={},
        tiers={"cheap": tier},
        embeddings=EmbeddingConfig(
            enabled=enabled,
            provider="gemini",
            model=model,
            dimensions=dims,
            api_key_env="GEMINI_API_KEY",
        ),
    )


def _make_turns_db(path: Path, rows: list[tuple[str, str, str, str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(str(path))
    con.execute(
        "CREATE TABLE IF NOT EXISTS sessions ("
        "session_id TEXT PRIMARY KEY, owner_username TEXT, created_at REAL)"
    )
    con.execute(
        "CREATE TABLE IF NOT EXISTS turns ("
        "turn_id TEXT PRIMARY KEY, session_id TEXT, speaker TEXT, role TEXT, "
        "content TEXT, shadow_note TEXT DEFAULT '', status TEXT, started_at REAL, ended_at REAL)"
    )
    seen_sids: set[str] = set()
    for tid, sid, spk, content, started_at in rows:
        if sid not in seen_sids:
            con.execute(
                "INSERT OR IGNORE INTO sessions(session_id, owner_username, created_at) VALUES (?, ?, ?)",
                (sid, spk, started_at),
            )
            seen_sids.add(sid)
        con.execute(
            "INSERT INTO turns(turn_id, session_id, speaker, role, content, status, started_at, ended_at) "
            "VALUES (?, ?, ?, 'user', ?, 'done', ?, ?)",
            (tid, sid, spk, content, started_at, started_at + 1.0),
        )
    con.commit()
    con.close()


def _primary() -> SpeakerIdentity:
    return SpeakerIdentity(username="sofia", display_name="Sofia", is_primary=True)


def _guest(name: str = "sasha") -> SpeakerIdentity:
    return SpeakerIdentity(username=name, display_name=name.title(), is_primary=False)


# ---------------------------------------------------------------------------
# 1. Status provenance, recall modes, shadow side-channel prevention, & health
# ---------------------------------------------------------------------------


def test_status_reads_live_entity_config_provenance_and_changelog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_query_embedding_cache()
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-embed-key")
    monkeypatch.delenv("COMPANION_ASSOCIATIVE_RECALL_MODE", raising=False)
    monkeypatch.delenv("COMPANION_ASSOCIATIVE_DELIBERATE_SEARCH_ENABLED", raising=False)

    entity_cfg = tmp_path / "entities" / "azoth" / "config" / "companion.json"
    shared_cfg = tmp_path / "config" / "companion.json"
    entity_cfg.parent.mkdir(parents=True, exist_ok=True)
    shared_cfg.parent.mkdir(parents=True, exist_ok=True)
    shared_cfg.write_text(json.dumps({"associative_recall_mode": "shadow"}), encoding="utf-8")
    entity_cfg.write_text(
        json.dumps(
            {
                "name": "Azoth",
                "associative_recall_mode": "active",
                "associative_deliberate_search_enabled": True,
            }
        ),
        encoding="utf-8",
    )

    changelog = tmp_path / "data" / "changelog.json"
    changelog.parent.mkdir(parents=True, exist_ok=True)
    changelog.write_text(
        json.dumps(
            {
                "last_synced_sha": "abcdef1234567890",
                "events": [
                    {
                        "source": "config_change",
                        "timestamp_utc": "2026-12-18T12:00:00Z",
                        "details": ["companion.json: associative_recall_mode shadow -> active"],
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    vdb = tmp_path / "data" / "db" / "memory_vectors.sqlite"
    con = open_vectors_db(vdb)
    insert_stm_memory(
        con,
        owner_scope="sofia",
        text="A memorable quiet twilight conversation about starlight and patience.",
        vector=_unit([1.0, 0.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        turn_id="t1",
        session_id="s1",
        visibility="private",
        created_at=dt.datetime(2026, 12, 20, 10, 0, tzinfo=dt.timezone.utc).timestamp(),
    )
    con.close()

    st = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg_path=entity_cfg,
        shared_cfg_path=shared_cfg,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb,
        turns_db_path=tmp_path / "data" / "db" / "turns.sqlite",
        changelog_path=changelog,
        stats_dir=tmp_path / "data" / "stats",
        logs_dir=tmp_path / "data" / "logs",
        now_utc=dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone.utc),
    )

    assert st["effective_recall_mode"] == "active"
    assert st["config_provenance"]["associative_recall_mode"] == "live_entity_config"
    assert st["config_provenance"]["associative_deliberate_search_enabled"] == "live_entity_config"
    assert st["config_revision"] == "abcdef123456"
    assert st["last_mode_change_ts"] == "2026-12-18T12:00:00Z"
    assert "shadow -> active" in st["last_mode_change_reason"]
    assert st["index"]["stm_count"] == 1
    assert st["notes"]["read_only"] is True
    assert st["notes"]["diary_indexed"] is False
    assert st["notes"]["hallway_indexing"] is False

    # Env override beats live entity config and reports provenance honestly.
    monkeypatch.setenv("COMPANION_ASSOCIATIVE_RECALL_MODE", "off")
    st_env = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg_path=entity_cfg,
        shared_cfg_path=shared_cfg,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb,
        stats_dir=tmp_path / "data" / "stats",
        logs_dir=tmp_path / "data" / "logs",
    )
    assert st_env["effective_recall_mode"] == "off"
    assert st_env["config_provenance"]["associative_recall_mode"] == "environment"
    assert st_env["reason"] == "recall_off"


def test_status_shadow_mode_withholds_per_turn_counts_and_guest_isolation(tmp_path: Path) -> None:
    clear_query_embedding_cache()
    stats_dir = tmp_path / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    # Write a workspace_utilization entry that MUST NOT leak in shadow mode or to guests!
    (stats_dir / "workspace_utilization.jsonl").write_text(
        json.dumps(
            {
                "timestamp_utc": "2026-12-20T11:00:00Z",
                "recall_mode": "shadow",
                "channels": {
                    "associative_stm": {"count": 4, "clipped": 12},
                    "associative_ltm": {"count": 3, "clipped": 9},
                    "mistake_watch": {"count": 1, "clipped": 2},
                },
            }
        )
        + "\n",
        encoding="utf-8",
    )
    vdb = tmp_path / "vectors.sqlite"
    con = open_vectors_db(vdb)
    insert_stm_memory(
        con,
        owner_scope="sofia",
        text="SUPER_PRIVATE_PRIMARY_MEMORY_SENTINEL",
        vector=_unit([1.0, 0.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        visibility="private",
    )
    con.close()

    shadow_cfg = _make_comp_cfg(associative_recall_mode="shadow")
    st_shadow = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg=shadow_cfg,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb,
        stats_dir=stats_dir,
        logs_dir=tmp_path / "logs",
    )
    assert st_shadow["effective_recall_mode"] == "shadow"
    assert st_shadow["pre_turn_injection_withheld"] is True
    assert st_shadow["last_pre_turn_recall"]["withheld_in_shadow"] is True
    assert st_shadow["last_pre_turn_recall"]["summary"] == "withheld_in_shadow"
    assert "stm_injected" not in st_shadow["last_pre_turn_recall"]

    # Active mode for primary shows metadata counts (never content); guest sees ZERO primary counts!
    active_cfg = _make_comp_cfg(associative_recall_mode="active")
    st_primary = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg=active_cfg,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb,
        stats_dir=stats_dir,
        logs_dir=tmp_path / "logs",
    )
    assert st_primary["last_pre_turn_recall"]["stm_injected"] == 4
    assert "SUPER_PRIVATE_PRIMARY_MEMORY_SENTINEL" not in json.dumps(st_primary)

    st_guest = get_associative_memory_status(
        speaker=_guest("sasha"),
        companion_cfg=active_cfg,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb,
        stats_dir=stats_dir,
        logs_dir=tmp_path / "logs",
    )
    assert st_guest["index"]["stm_count"] == 0
    assert st_guest["index"]["eligible_visible_count"] == 0
    assert st_guest["last_pre_turn_recall"] is None
    assert "SUPER_PRIVATE_PRIMARY_MEMORY_SENTINEL" not in json.dumps(st_guest)


def test_status_empty_pending_mixed_models_unlabeled_and_disabled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    clear_query_embedding_cache()
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-embed-key")
    cfg = _make_comp_cfg(associative_recall_mode="active")
    now = dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone.utc)

    # 1. Empty index with zero turns -> empty_index
    vdb_empty = tmp_path / "empty.sqlite"
    open_vectors_db(vdb_empty).close()
    st_empty = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg=cfg,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb_empty,
        turns_db_path=tmp_path / "no_turns.sqlite",
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
        now_utc=now,
    )
    assert st_empty["reason"] == "empty_index"
    assert st_empty["index"]["empty"] is True

    # 2. Turns DB with 1 short (<25 char) turn and 1 eligible (>=25 char) turn -> pending = 1 (short excluded!)
    tdb = tmp_path / "turns.sqlite"
    _make_turns_db(
        tdb,
        [
            ("t_short", "s1", "sofia", "ok hi", now.timestamp() - 60),
            ("t_long", "s1", "sofia", "This is a substantive conversation turn worth indexing.", now.timestamp() - 30),
        ],
    )
    st_pend = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg=cfg,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb_empty,
        turns_db_path=tdb,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
        now_utc=now,
    )
    assert st_pend["reason"] == "indexing_pending"
    assert st_pend["index"]["pending_turns_count"] == 1

    # 3. Mixed models -> index_mixed_models
    vdb_mixed = tmp_path / "mixed.sqlite"
    con = open_vectors_db(vdb_mixed)
    insert_stm_memory(
        con,
        owner_scope="sofia",
        text="Row embedded with model A.",
        vector=_unit([1.0, 0.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        visibility="private",
    )
    insert_stm_memory(
        con,
        owner_scope="sofia",
        text="Row embedded with model B.",
        vector=_unit([0.0, 1.0, 0.0, 0.0]),
        embedding_model="other-embed-4d",
        visibility="private",
    )
    con.close()
    st_mix = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg=cfg,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb_mixed,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
        now_utc=now,
    )
    assert st_mix["reason"] == "index_mixed_models"

    # 4. Unlabeled empty-model NREM rows with matching dim (like Morgana's live DB) do NOT trigger mismatch!
    vdb_unlabeled = tmp_path / "unlabeled.sqlite"
    con = open_vectors_db(vdb_unlabeled)
    insert_ltm_memory(
        con,
        owner_scope="sofia",
        text="Consolidated NREM memory with matching dim and blank model string.",
        vector=_unit([1.0, 0.0, 0.0, 0.0]),
        embedding_model="",
        kind="episodic",
        visibility="private",
    )
    con.close()
    st_unl = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg=cfg,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb_unlabeled,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
        now_utc=now,
    )
    assert st_unl["reason"] == "ok"
    assert st_unl["index"]["unlabeled_model_rows"] == 1

    # 5. Embeddings disabled -> embeddings_disabled
    st_dis = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg=cfg,
        models_cfg=_make_models_cfg(enabled=False),
        vectors_db_path=vdb_unlabeled,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
        now_utc=now,
    )
    assert st_dis["reason"] == "embeddings_disabled"

    # 6. Missing API key -> embeddings_unavailable honestly reported
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    st_unavail = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg=cfg,
        models_cfg=_make_models_cfg(enabled=True),
        vectors_db_path=vdb_unlabeled,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
        now_utc=now,
    )
    assert st_unavail["reason"] == "embeddings_unavailable"
    assert st_unavail["embeddings"]["api_key_configured"] is False


# ---------------------------------------------------------------------------
# 2. Deliberate semantic search, short-circuit, read-only DB, privacy, & hybrid
# ---------------------------------------------------------------------------


def test_deliberate_search_semantic_without_exact_phrase_and_strict_read_only(tmp_path: Path) -> None:
    clear_query_embedding_cache()
    now = dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone.utc)
    vdb = tmp_path / "vectors.sqlite"
    con = open_vectors_db(vdb)
    stm = insert_stm_memory(
        con,
        owner_scope="sofia",
        text="Silent twilight contemplation beside the rain-streaked glass.",
        vector=_unit([0.95, 0.31, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        turn_id="turn_sem_1",
        session_id="sess_1",
        visibility="private",
        evidence="READ",
        salience=0.65,
        stability_days=5.0,
        created_at=now.timestamp() - 3600,
    )
    insert_stm_memory(
        con,
        owner_scope="sofia",
        text="Grocery receipt for sourdough bread and olive oil.",
        vector=_unit([0.0, 0.0, 1.0, 0.0]),
        embedding_model="test-embed-4d",
        turn_id="turn_unrel",
        session_id="sess_1",
        visibility="private",
        created_at=now.timestamp() - 3600,
    )
    con.close()

    # Negative write test on open_vectors_db_query_only (Collette #3): UPDATE MUST fail!
    ro_con = open_vectors_db_query_only(vdb)
    try:
        with pytest.raises(sqlite3.OperationalError):
            ro_con.execute("UPDATE stm_memories SET recall_count = 99 WHERE id = ?", (stm["id"],))
    finally:
        ro_con.close()

    stub = _StubEmbeddingClient({"quiet dusk": [1.0, 0.25, 0.0, 0.0]})
    cfg = _make_comp_cfg(
        associative_recall_mode="active",
        associative_deliberate_search_enabled=True,
        associative_min_cosine=0.60,
        associative_search_min_cosine_floor=0.55,
    )
    res = search_associative_memory(
        query="quiet dusk",
        speaker=_primary(),
        companion_cfg=cfg,
        models_cfg=_make_models_cfg(),
        embedding_client=stub,
        vectors_db_path=vdb,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
        now_utc=now,
    )

    assert res["ok"] is True
    assert res["status"]["reason"] == "results_found"
    assert res["status"]["read_only"] is True
    assert len(res["results"]) == 1
    hit = res["results"][0]
    assert hit["turn_id"] == "turn_sem_1"
    assert hit["match_arm"] == "semantic"
    assert hit["cosine"] > 0.9
    assert hit["bio_score"] > 0.0
    assert hit["provenance"] == "read"
    assert len(stub.calls) == 1

    # Verify ZERO mutation to recall_count / last_recalled_at / salience / stability_days!
    chk = sqlite3.connect(str(vdb))
    chk.row_factory = sqlite3.Row
    row = chk.execute("SELECT recall_count, last_recalled_at, salience, stability_days FROM stm_memories WHERE id = ?", (stm["id"],)).fetchone()
    chk.close()
    assert int(row["recall_count"] or 0) == 0
    assert row["last_recalled_at"] in (None, 0, 0.0)
    assert math.isclose(float(row["salience"]), 0.65, rel_tol=1e-6)
    assert math.isclose(float(row["stability_days"]), 5.0, rel_tol=1e-6)

    # Audit log uses HMAC (never raw query or excerpts by default).
    audit_path = tmp_path / "stats" / ASSOCIATIVE_SEARCH_AUDIT_FILENAME
    audit_text = audit_path.read_text(encoding="utf-8")
    assert "quiet dusk" not in audit_text
    assert "twilight contemplation" not in audit_text
    rec = json.loads(audit_text.splitlines()[-1])
    assert len(rec["query_hmac"]) == 16
    assert rec["returned_count"] == 1


def test_short_circuit_before_embedding_api_and_floor_and_near_miss(tmp_path: Path) -> None:
    clear_query_embedding_cache()
    vdb_empty = tmp_path / "empty.sqlite"
    open_vectors_db(vdb_empty).close()
    stub = _StubEmbeddingClient({"alpha": [1.0, 0.0, 0.0, 0.0]})

    # Disabled deliberate search -> 0 embed calls
    res_dis = search_associative_memory(
        query="alpha query",
        speaker=_primary(),
        companion_cfg=_make_comp_cfg(associative_recall_mode="shadow", associative_deliberate_search_enabled=False),
        models_cfg=_make_models_cfg(),
        embedding_client=stub,
        vectors_db_path=vdb_empty,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
    )
    assert res_dis["status"]["reason"] == "deliberate_search_disabled"
    assert len(stub.calls) == 0

    # Recall off -> recall_off, 0 embed calls
    res_off = search_associative_memory(
        query="alpha query",
        speaker=_primary(),
        companion_cfg=_make_comp_cfg(associative_recall_mode="off", associative_deliberate_search_enabled=False),
        models_cfg=_make_models_cfg(),
        embedding_client=stub,
        vectors_db_path=vdb_empty,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
    )
    assert res_off["status"]["reason"] == "recall_off"
    assert len(stub.calls) == 0

    enabled_cfg = _make_comp_cfg(
        associative_recall_mode="shadow",
        associative_deliberate_search_enabled=True,
        associative_min_cosine=0.65,
        associative_search_min_cosine_floor=0.55,
    )
    # Empty query, too short, invalid scope, empty index -> ALL 0 embed calls!
    assert search_associative_memory(query="   ", speaker=_primary(), companion_cfg=enabled_cfg, models_cfg=_make_models_cfg(), embedding_client=stub, vectors_db_path=vdb_empty, stats_dir=tmp_path / "stats", logs_dir=tmp_path / "logs")["status"]["reason"] == "query_empty"
    assert search_associative_memory(query="a", speaker=_primary(), companion_cfg=enabled_cfg, models_cfg=_make_models_cfg(), embedding_client=stub, vectors_db_path=vdb_empty, stats_dir=tmp_path / "stats", logs_dir=tmp_path / "logs")["status"]["reason"] == "query_too_short"
    assert search_associative_memory(query="alpha query", scopes=["diary"], speaker=_primary(), companion_cfg=enabled_cfg, models_cfg=_make_models_cfg(), embedding_client=stub, vectors_db_path=vdb_empty, stats_dir=tmp_path / "stats", logs_dir=tmp_path / "logs")["status"]["reason"] == "invalid_scope"
    assert search_associative_memory(query="alpha query", speaker=_primary(), companion_cfg=enabled_cfg, models_cfg=_make_models_cfg(), embedding_client=stub, vectors_db_path=vdb_empty, stats_dir=tmp_path / "stats", logs_dir=tmp_path / "logs")["status"]["reason"] == "empty_index"
    assert len(stub.calls) == 0

    # Near-miss vs orthogonal + floor enforcement + shadow mode does NOT flip to active!
    vdb = tmp_path / "near.sqlite"
    con = open_vectors_db(vdb)
    # cos([1,0,0,0], [0.5, 0.866, 0, 0]) = 0.50 -> below floor 0.55 even if caller asks min_cosine=0.10!
    insert_stm_memory(
        con,
        owner_scope="sofia",
        text="Slightly related note that sits just under the similarity threshold.",
        vector=_unit([0.50, 0.866, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        visibility="private",
    )
    con.close()

    res_nm = search_associative_memory(
        query="alpha query",
        min_cosine=0.10,  # MUST be clamped to 0.55!
        speaker=_primary(),
        companion_cfg=enabled_cfg,
        models_cfg=_make_models_cfg(),
        embedding_client=stub,
        vectors_db_path=vdb,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
    )
    assert res_nm["status"]["effective_min_cosine"] == 0.55
    assert res_nm["status"]["reason"] == "below_cosine_threshold"
    assert res_nm["status"]["effective_recall_mode"] == "shadow"
    assert res_nm["status"]["pre_turn_injection_withheld"] is True
    assert res_nm["results"] == []

    # Orthogonal query -> no_relevant_memory
    res_none = search_associative_memory(
        query="completely unrelated zebra",
        speaker=_primary(),
        companion_cfg=enabled_cfg,
        models_cfg=_make_models_cfg(),
        embedding_client=stub,
        vectors_db_path=vdb,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
    )
    assert res_none["status"]["reason"] == "no_relevant_memory"


def test_visibility_wall_guest_cross_resident_and_diary_exclusion(tmp_path: Path) -> None:
    clear_query_embedding_cache()
    azoth_db = tmp_path / "azoth_vectors.sqlite"
    morgana_db = tmp_path / "morgana_vectors.sqlite"

    con_a = open_vectors_db(azoth_db)
    insert_stm_memory(
        con_a,
        owner_scope="sofia",
        text="AZOTH_PRIMARY_SECRET_SENTINEL",
        vector=_unit([1.0, 0.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        visibility="private",
    )
    insert_ltm_memory(
        con_a,
        owner_scope="sofia",
        text="DIARY_SENTINEL_MUST_NEVER_SURFACE",
        vector=_unit([1.0, 0.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        source_kind="diary_entry",
        source_block_id="diary",
        visibility="private",
    )
    insert_stm_memory(
        con_a,
        owner_scope="sasha",
        text="SASHA_OWN_VISIBLE_TURN",
        vector=_unit([0.0, 1.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        visibility="private",
    )
    con_a.close()

    con_m = open_vectors_db(morgana_db)
    insert_stm_memory(
        con_m,
        owner_scope="sofia",
        text="MORGANA_PRIVATE_RECORD_ONLY",
        vector=_unit([1.0, 0.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        visibility="private",
    )
    con_m.close()

    stub = _StubEmbeddingClient({"primary": [1.0, 0.0, 0.0, 0.0], "sasha": [0.0, 1.0, 0.0, 0.0]})
    cfg = _make_comp_cfg(associative_recall_mode="active", associative_deliberate_search_enabled=True)

    # Primary on Azoth sees Azoth primary, NEVER diary sentinel, NEVER Morgana!
    res_p = search_associative_memory(
        query="primary secret",
        speaker=_primary(),
        companion_cfg=cfg,
        models_cfg=_make_models_cfg(),
        embedding_client=stub,
        vectors_db_path=azoth_db,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
    )
    excerpts_p = [r["excerpt"] for r in res_p["results"]]
    assert "AZOTH_PRIMARY_SECRET_SENTINEL" in excerpts_p
    assert "DIARY_SENTINEL_MUST_NEVER_SURFACE" not in excerpts_p
    assert "MORGANA_PRIVATE_RECORD_ONLY" not in excerpts_p

    # Guest Sasha searching for primary secret sees ZERO primary hits and gets no_relevant_memory (never visibility_filtered_all!).
    res_g = search_associative_memory(
        query="primary secret",
        speaker=_guest("sasha"),
        companion_cfg=cfg,
        models_cfg=_make_models_cfg(),
        embedding_client=stub,
        vectors_db_path=azoth_db,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
    )
    assert res_g["results"] == []
    assert res_g["status"]["reason"] == "no_relevant_memory"
    assert "AZOTH_PRIMARY_SECRET_SENTINEL" not in json.dumps(res_g)

    # Guest Sasha searching own memory finds Sasha's own turn cleanly.
    res_g_own = search_associative_memory(
        query="sasha conversation",
        speaker=_guest("sasha"),
        companion_cfg=cfg,
        models_cfg=_make_models_cfg(),
        embedding_client=stub,
        vectors_db_path=azoth_db,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
    )
    assert [r["excerpt"] for r in res_g_own["results"]] == ["SASHA_OWN_VISIBLE_TURN"]


def test_canonical_dedupe_preserves_corrections_and_hybrid_arm_and_partial_degrade(tmp_path: Path) -> None:
    clear_query_embedding_cache()
    now = dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone.utc)
    vdb = tmp_path / "vectors.sqlite"
    tdb = tmp_path / "turns.sqlite"

    _make_turns_db(
        tdb,
        [
            ("turn_overlap", "s1", "sofia", "lantern harbor shared exact phrase memory", now.timestamp() - 500),
            ("turn_lex_only", "s1", "sofia", "exact lantern harbor ledger entry not yet embedded", now.timestamp() - 400),
        ],
    )

    con = open_vectors_db(vdb)
    # Overlap row marked TOLD -> hybrid merge MUST NOT upgrade it to READ!
    insert_stm_memory(
        con,
        owner_scope="sofia",
        text="lantern harbor shared exact phrase memory",
        vector=_unit([1.0, 0.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        turn_id="turn_overlap",
        session_id="s1",
        visibility="private",
        evidence="TOLD",
        created_at=now.timestamp() - 500,
    )
    # Semantic-only row (no lexical match for "lantern harbor")
    insert_stm_memory(
        con,
        owner_scope="sofia",
        text="beacon pier quiet dockside reflection",
        vector=_unit([0.96, 0.28, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        turn_id="turn_sem_only",
        session_id="s1",
        visibility="private",
        evidence="READ",
        created_at=now.timestamp() - 300,
    )
    # Two distinct LTM claims with identical vectors (old wrong claim + newer correction): BOTH must survive!
    insert_ltm_memory(
        con,
        owner_scope="sofia",
        text="Original claim before correction about lantern harbor.",
        vector=_unit([1.0, 0.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        source_block_id="positions",
        source_claim_id="pos_old",
        visibility="private",
        created_at=now.timestamp() - 1000,
    )
    insert_ltm_memory(
        con,
        owner_scope="sofia",
        text="Correction superseding earlier claim about lantern harbor.",
        vector=_unit([1.0, 0.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        source_block_id="positions",
        source_claim_id="pos_new",
        visibility="private",
        created_at=now.timestamp() - 200,
    )
    con.close()

    stub = _StubEmbeddingClient({"lantern harbor": [1.0, 0.0, 0.0, 0.0]})
    cfg = _make_comp_cfg(associative_recall_mode="active", associative_deliberate_search_enabled=True)

    res = search_associative_memory(
        query="lantern harbor",
        include_lexical_archive=True,
        limit=10,
        speaker=_primary(),
        companion_cfg=cfg,
        models_cfg=_make_models_cfg(),
        embedding_client=stub,
        vectors_db_path=vdb,
        turns_db_path=tdb,
        archive_dir=tmp_path / "archive",
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
        now_utc=now,
    )
    assert res["ok"] is True
    by_tid = {r["turn_id"]: r for r in res["results"] if r.get("turn_id")}
    by_cid = {r["claim_id"]: r for r in res["results"] if r.get("claim_id")}

    # Overlap deduplicated into one `hybrid` item AND retains `told` provenance (never upgraded to `read`!).
    assert by_tid["turn_overlap"]["match_arm"] == "hybrid"
    assert by_tid["turn_overlap"]["provenance"] == "told"
    assert by_tid["turn_overlap"]["lexical_match_type"] == "exact_phrase"
    assert by_tid["turn_lex_only"]["match_arm"] == "lexical"
    assert by_tid["turn_sem_only"]["match_arm"] == "semantic"
    # Both distinct LTM claims preserved (zero near-dupe clustering swallow!).
    assert "pos_old" in by_cid and "pos_new" in by_cid

    # Embeddings failure with lexical arm -> honest partial_semantic_failed!
    failing_stub = _StubEmbeddingClient({}, fail_with=EmbeddingError("upstream 503"))
    res_part = search_associative_memory(
        query="lantern harbor",
        include_lexical_archive=True,
        speaker=_primary(),
        companion_cfg=cfg,
        models_cfg=_make_models_cfg(),
        embedding_client=failing_stub,
        vectors_db_path=vdb,
        turns_db_path=tdb,
        archive_dir=tmp_path / "archive",
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
        now_utc=now,
    )
    assert res_part["ok"] is True
    assert res_part["status"]["state"] == "partial"
    assert res_part["status"]["reason"] == "partial_semantic_failed"
    assert all(r["match_arm"] == "lexical" for r in res_part["results"])

    # Existing search_archive contract stays strictly lexical and unaffected!
    raw_lex = search_archive("lantern harbor", turns_db_path=tdb, archive_dir=tmp_path / "archive", now_utc=now)
    assert raw_lex["exact_phrase_matches"] >= 2


def test_home_turn_loop_mounts_memory_tools_strictly_by_config_gates(tmp_path: Path) -> None:
    def _build(cfg: CompanionSettings, speaker: SpeakerIdentity) -> set[str]:
        schemas, handlers = _make_default_tool_handlers(
            speaker=speaker,
            block_filter=lambda _b: True,
            library_dir=tmp_path / "library",
            drafts_dir=tmp_path / "drafts",
            turns_db_path=tmp_path / "turns.sqlite",
            locks_db_path=tmp_path / "locks.sqlite",
            archive_dir=tmp_path / "archive",
            backups_dir=tmp_path / "backups",
            changes_dir=tmp_path / "changes",
            shelf_proposals_dir=tmp_path / "shelf_props",
            shelf_dir=tmp_path / "shelf",
            diary_dir=tmp_path / "diary",
            objections_dir=tmp_path / "objections",
            suggestions_dir=tmp_path / "suggestions",
            logs_dir=tmp_path / "logs",
            changelog_path=tmp_path / "changelog.json",
            companion_cfg_path=None,
            web_search_cfg_path=None,
            web_search_http_client=None,
            client=None,  # type: ignore[arg-type]
            models_cfg=_make_models_cfg(),
            now_fn=lambda: dt.datetime(2026, 12, 20, 12, 0, tzinfo=dt.timezone.utc),
            vectors_db_path=tmp_path / "vectors.sqlite",
            companion_cfg=cfg,
        )
        assert set(s["name"] for s in schemas) == set(handlers.keys())
        return set(handlers.keys())

    # Strict merge-neutral defaults: ALL 4 home flags default False; ZERO new tools mount on merge!
    from companion.config import load_companion_config
    from companion.discord.config import DiscordDoorwayConfig

    ex_cfg = load_companion_config(Path("config/companion.example.json"))
    assert ex_cfg.associative_status_enabled is False
    assert ex_cfg.associative_deliberate_search_enabled is False
    assert ex_cfg.people_memory_lookup_enabled is False
    assert ex_cfg.people_memory_proposals_enabled is False

    default_primary = _build(_make_comp_cfg(), _primary())
    for tool_name in (
        "associative_memory_status",
        "search_associative_memory",
        "lookup_people_memory",
        "propose_people_memory",
        "list_people_proposals",
        "audit_people_proposal",
    ):
        assert tool_name not in default_primary

    default_guest = _build(_make_comp_cfg(), _guest("sasha"))
    for tool_name in (
        "associative_memory_status",
        "search_associative_memory",
        "lookup_people_memory",
        "propose_people_memory",
        "list_people_proposals",
        "audit_people_proposal",
    ):
        assert tool_name not in default_guest

    # Paired home opt-in mounts status + deliberate search + lookup + proposals + primary-only audit,
    # while Discord doorway flags & hallway indexing remain strictly False!
    paired_cfg = _make_comp_cfg(
        associative_status_enabled=True,
        associative_deliberate_search_enabled=True,
        people_memory_lookup_enabled=True,
        people_memory_proposals_enabled=True,
    )
    opted_primary = _build(paired_cfg, _primary())
    for tool_name in (
        "associative_memory_status",
        "search_associative_memory",
        "lookup_people_memory",
        "propose_people_memory",
        "list_people_proposals",
        "audit_people_proposal",
    ):
        assert tool_name in opted_primary

    opted_guest = _build(paired_cfg, _guest("sasha"))
    assert "associative_memory_status" in opted_guest
    assert "search_associative_memory" in opted_guest
    assert "lookup_people_memory" in opted_guest
    assert "propose_people_memory" in opted_guest
    assert "audit_people_proposal" not in opted_guest

    disc_default = DiscordDoorwayConfig()
    assert disc_default.associative_status_enabled is False
    assert disc_default.associative_search_enabled is False
    assert disc_default.people_lookup_enabled is False
    assert disc_default.people_proposals_enabled is False
    assert disc_default.hallway_indexing_enabled is False


def test_in_memory_ttl_query_embedding_cache_reuses_vector_across_scope_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_query_embedding_cache()
    vdb = tmp_path / "vectors.sqlite"
    con = open_vectors_db(vdb)
    insert_stm_memory(
        con,
        owner_scope="sofia",
        text="Quiet rain tapping on the attic dormer glass.",
        vector=_unit([1.0, 0.0, 0.0, 0.0]),
        embedding_model="test-embed-4d",
        visibility="private",
    )
    con.close()

    call_count = 0

    def _fake_embed(self: Any, inp: Any, *, task_type: str = "RETRIEVAL_QUERY") -> EmbedVector:
        nonlocal call_count
        call_count += 1
        return EmbedVector(
            values=tuple(_unit([1.0, 0.0, 0.0, 0.0])),
            dimensions=4,
            model="test-embed-4d",
            provider="gemini",
            is_fallback=False,
        )

    monkeypatch.setattr(EmbeddingClient, "embed", _fake_embed)
    cfg = _make_comp_cfg(associative_recall_mode="active", associative_deliberate_search_enabled=True)

    r1 = search_associative_memory(
        query="rain on the attic window",
        scopes=["stm"],
        limit=4,
        speaker=_primary(),
        companion_cfg=cfg,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
    )
    assert r1["ok"] is True
    assert r1["status"]["embed_cache_hit"] is False
    assert call_count == 1

    # Changing scopes/limit on repeat query hits the 90s in-memory cache -> ZERO extra embed calls!
    r2 = search_associative_memory(
        query="  RAIN on the attic window ",
        scopes=["stm", "ltm"],
        limit=8,
        speaker=_primary(),
        companion_cfg=cfg,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
    )
    assert r2["ok"] is True
    assert r2["status"]["embed_cache_hit"] is True
    assert call_count == 1


def test_status_reports_nrem_consolidation_state_plainly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    clear_query_embedding_cache()
    monkeypatch.setenv("GEMINI_API_KEY", "test-fake-embed-key")
    vdb = tmp_path / "vectors.sqlite"
    open_vectors_db(vdb).close()
    cfg = _make_comp_cfg(associative_recall_mode="active")

    # 1. Dream module disabled in pulse.json -> 0 runs plainly reported as expected_disabled_in_pulse_config.
    pulse_off = tmp_path / "pulse_off.json"
    pulse_off.write_text(json.dumps({"modules": {"dream": {"enabled": False}}}), encoding="utf-8")
    st_off = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg=cfg,
        pulse_cfg_path=pulse_off,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
    )
    assert st_off["nrem_consolidation"]["state"] == "disabled_in_pulse"
    assert st_off["nrem_consolidation"]["reason"] == "expected_disabled_in_pulse_config"
    assert st_off["nrem_consolidation"]["pulse_dream_enabled"] is False
    assert st_off["nrem_consolidation"]["runs_completed"] == 0

    # 2. Dream module enabled with 0 runs -> plainly reported as enabled_not_yet_run.
    pulse_on = tmp_path / "pulse_on.json"
    pulse_on.write_text(json.dumps({"modules": {"dream": {"enabled": True}}}), encoding="utf-8")
    st_on = get_associative_memory_status(
        speaker=_primary(),
        companion_cfg=cfg,
        pulse_cfg_path=pulse_on,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
    )
    assert st_on["nrem_consolidation"]["state"] == "enabled_not_yet_run"
    assert st_on["nrem_consolidation"]["pulse_dream_enabled"] is True

    # 3. Guest speaker receives None (no internal pulse/consolidation leak).
    st_guest = get_associative_memory_status(
        speaker=_guest("sasha"),
        companion_cfg=cfg,
        pulse_cfg_path=pulse_off,
        models_cfg=_make_models_cfg(),
        vectors_db_path=vdb,
        stats_dir=tmp_path / "stats",
        logs_dir=tmp_path / "logs",
    )
    assert st_guest["nrem_consolidation"] is None


