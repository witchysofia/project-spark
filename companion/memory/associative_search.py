"""Deliberate read-only semantic/associative memory search and independent status surface.

Architecture & Safety Invariants (Mochi SPEC + Collette hardening review):
- **Strictly read-only at DB handle:** opens `memory_vectors.sqlite` via `open_vectors_db_query_only`
  (`PRAGMA query_only = ON`, WAL-safe on Windows) and `turns.sqlite` with `PRAGMA query_only = ON`.
  Zero writes, zero LTP/retention/recall_count/salience mutations, zero indexing, zero mode flips.
- **Trusted runtime identity only:** `speaker`, entity scope, and visibility walls come strictly
  from runtime context — never from tool arguments.
- **Post-wall counts only (zero side-channel leaks):** SQL visibility wall runs BEFORE every count,
  timestamp, and reason code (`eligible_candidate_count`). Non-primary callers NEVER see
  `visibility_filtered_all` from hidden primary rows or global index counts; in `shadow` mode,
  `last_pre_turn_recall` returns `"withheld_in_shadow"` rather than leaking per-turn counts.
- **Short-circuit before embedding API:** checks enablement -> query bounds -> scopes -> post-wall
  index health -> model/dimension compatibility BEFORE calling the remote embedding endpoint.
- **In-memory TTL query-embedding cache (90s, boot-scoped HMAC-SHA256 key, per-resident, zero disk)**
  + **concurrent lexical arm** + **embedding failure circuit breaker** + **zero I/O under locks**.
- **Incomparable-scale hybrid ranking:** Reciprocal Rank Fusion (RRF) with reserved exact-phrase
  tier; returns `cosine`, `bio_score`, `final_score`, and `lexical_match_type` separately; never
  upgrades `told` -> `read` on hybrid merge; never collapses distinct records by cosine clustering.
- **Model-aware floors & mixed-model detection (`index_mixed_models`):** detects mixed indexed
  `(model, dim)` rows across the visible index while tracking unlabeled empty-model rows separately.
- **Config change visibility:** surfaces `config_revision`, `last_mode_change_ts`, and
  `last_mode_change_reason` from `data/changelog.json` directly in status.
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import hashlib
import hmac
import json
import os
import sqlite3
import threading
import time
import unicodedata
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from companion.auth import SpeakerIdentity
from companion.config import (
    CompanionSettings,
    EmbeddingConfig,
    ModelsConfig,
    get_data_dir,
    load_companion_config,
    load_models_config,
    resolve_associative_config_provenance,
)
from companion.engine.clock import compute_record_age
from companion.guards.db import format_epoch_utc
from companion.logging_store import log_companion_event, resolve_logs_dir
from companion.memory.associative import (
    DEFAULT_COLD_MIN_COSINE,
    DEFAULT_LTM_STABILITY_DAYS,
    DEFAULT_MAX_LTM_RECALL,
    DEFAULT_MAX_MISTAKE_WATCH,
    DEFAULT_MAX_STM_RECALL,
    DEFAULT_STM_STABILITY_DAYS,
    MIN_INDEX_TEXT_CHARS,
    MIN_RECALL_COSINE,
    PRIVATE_LIBRARY_BLOCKS,
    WORKSPACE_UTILIZATION_FILENAME,
    compute_bio_score,
    resolve_recall_mode,
)
from companion.memory.embeddings import (
    LEXICAL_FALLBACK_MODEL,
    EmbedInput,
    EmbeddingClient,
    EmbeddingError,
)
from companion.memory.router import search_archive
from companion.memory.stats import resolve_stats_dir
from companion.memory.vector_store import (
    cosine_similarity_unit,
    open_vectors_db_query_only,
    query_visible_ltm,
    query_visible_stm,
    resolve_vectors_db_path,
    unpack_f32_vector,
)

ASSOCIATIVE_SEARCH_AUDIT_FILENAME = "associative_search_audit.jsonl"
_AUDIT_LOCK = threading.Lock()

# Boot-scoped ephemeral HMAC key (never persisted) prevents rainbow/dictionary reversal of short queries.
_BOOT_QUERY_HMAC_KEY: bytes = os.urandom(32)

# Per-resident in-memory TTL query-embedding cache (never persisted, never shared across residents).
_EMBED_CACHE_LOCK = threading.Lock()
_EMBED_CACHE_TTL_SECONDS: float = 90.0
_EMBED_CACHE_MAX_ENTRIES: int = 128
_EMBED_CACHE: dict[tuple[str, str, int, str], tuple[float, list[float], str]] = {}

# Lightweight per-provider failure circuit breaker so outages degrade cleanly without stalling turns.
_BREAKER_LOCK = threading.Lock()
_BREAKER_FAILURE_THRESHOLD: int = 3
_BREAKER_COOLDOWN_SECONDS: float = 30.0
_BREAKER_STATE: dict[str, dict[str, Any]] = {}

VALID_SEARCH_SCOPES: frozenset[str] = frozenset({"stm", "ltm", "mistakes"})
DEFAULT_SEARCH_SCOPES: tuple[str, ...] = ("stm", "ltm", "mistakes")

ASSOCIATIVE_REASON_CODES: frozenset[str] = frozenset(
    {
        "ok",
        "results_found",
        "no_relevant_memory",
        "below_threshold",
        "below_cosine_threshold",
        "below_adaptive_gate",
        "recall_off",
        "shadow_mode",
        "embeddings_disabled",
        "embeddings_unavailable",
        "embedding_model_mismatch",
        "index_mixed_models",
        "empty_index",
        "index_stale",
        "indexing_pending",
        "visibility_filtered_all",
        "scope_empty",
        "scope_filtered",
        "invalid_scope",
        "query_empty",
        "query_too_short",
        "query_too_long",
        "deliberate_search_disabled",
        "partial_semantic_failed",
        "error",
    }
)

# Model-keyed default cosine floors (`(model, dims)` -> floor); falls back to config floor.
MODEL_COSINE_FLOORS: dict[tuple[str, int], float] = {
    ("gemini-embedding-2", 768): 0.55,
    (LEXICAL_FALLBACK_MODEL, 256): 0.15,
}

_FORBIDDEN_BLOCK_PREFIXES: tuple[str, ...] = (
    "diary",
    "mailbox",
    "letter",
    "scratchpad",
    "credentials",
)

MAX_QUERY_CHARS: int = 1000
_NEAR_MISS_MIN_COSINE: float = 0.35
_NEAR_MISS_BAND: float = 0.22
_STALE_INDEX_SECONDS: float = 7.0 * 86400.0
_NREM_STM_RETENTION_DAYS: int = 14
_NREM_STALE_RUN_SECONDS: float = 72.0 * 3600.0  # > 2x max 36h sleep interval
_MAX_EXCERPT_CHARS: int = 360
_MAX_TOTAL_EXCERPT_CHARS: int = 4200
_RRF_K: float = 60.0


def clear_query_embedding_cache() -> None:
    """Clear the in-memory query embedding cache and circuit breaker (for tests/shutdown)."""
    with _EMBED_CACHE_LOCK:
        _EMBED_CACHE.clear()
    with _BREAKER_LOCK:
        _BREAKER_STATE.clear()


def _keyed_query_hmac(query: str) -> str:
    normalized = unicodedata.normalize("NFC", str(query or "")).strip().casefold()
    return hmac.new(_BOOT_QUERY_HMAC_KEY, normalized.encode("utf-8"), hashlib.sha256).hexdigest()[:16]


def _now_dt(now_utc: dt.datetime | None = None) -> dt.datetime:
    val = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if val.tzinfo is None:
        return val.replace(tzinfo=dt.timezone.utc)
    return val.astimezone(dt.timezone.utc)


def _fmt_ts(epoch: float | None) -> str:
    if epoch is None or epoch <= 0:
        return ""
    return format_epoch_utc(float(epoch))


def _decode_vec(blob: Any) -> tuple[float, ...] | None:
    if not blob:
        return None
    if isinstance(blob, (bytes, bytearray, memoryview)):
        try:
            return unpack_f32_vector(bytes(blob))
        except Exception:
            return None
    return None


def _is_forbidden_row(row: dict[str, Any], *, speaker: SpeakerIdentity) -> bool:
    """Defense-in-depth filter ensuring zero diary/letter/scratchpad or cross-scope leaks."""
    src_kind = str(row.get("source_kind") or "").strip().lower()
    kind = str(row.get("kind") or "").strip().lower()
    blk = str(row.get("source_block_id") or row.get("block_id") or "").strip().lower()
    for bad in _FORBIDDEN_BLOCK_PREFIXES:
        if bad in src_kind or bad in kind or blk == bad or blk.startswith(bad + "/"):
            return True
    if not speaker.is_primary:
        if blk in PRIVATE_LIBRARY_BLOCKS:
            return True
        if blk.startswith("people/") and blk != f"people/{speaker.username.strip().lower()}":
            return True
    return False


def _is_mistake_ltm_row(row: dict[str, Any]) -> bool:
    blk = str(row.get("source_block_id") or row.get("block_id") or "").strip().lower()
    kind = str(row.get("kind") or "").strip().lower()
    return blk == "mistakes" or kind in ("mistake_pointer", "mistake_watch")


def _extract_embedding_log_health(logs_dir: str | Path | None) -> dict[str, str]:
    """Read last embedding success / failure class timestamps from `companion.jsonl` (metadata only)."""
    out = {"last_success_utc": "", "last_failure_class": "", "last_failure_utc": ""}
    ldir = resolve_logs_dir(logs_dir)
    clog = ldir / "companion.jsonl"
    if not clog.is_file():
        return out
    try:
        lines = clog.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return out
    for raw_line in reversed(lines[-500:]):
        if out["last_success_utc"] and out["last_failure_utc"]:
            break
        cleaned = raw_line.strip()
        if not cleaned:
            continue
        try:
            ev = json.loads(cleaned)
        except ValueError:
            continue
        if not isinstance(ev, dict):
            continue
        cat = str(ev.get("category") or "").lower()
        msg = str(ev.get("message") or "").lower()
        if "embed" not in cat and "embed" not in msg:
            continue
        lvl = str(ev.get("level") or "").lower()
        ts = str(ev.get("timestamp_utc") or "")
        detail = ev.get("detail") if isinstance(ev.get("detail"), dict) else {}
        if lvl in ("error", "warning"):
            if not out["last_failure_utc"]:
                out["last_failure_utc"] = ts
                out["last_failure_class"] = str(
                    detail.get("error_type") or detail.get("error_class") or lvl
                )[:64]
        else:
            if not out["last_success_utc"]:
                out["last_success_utc"] = ts
    return out


def _read_mode_change_visibility(
    *,
    changelog_path: str | Path | None = None,
    stats_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Surface `config_revision`, `last_mode_change_ts`, and `last_mode_change_reason` directly in status."""
    out = {
        "config_revision": "",
        "last_mode_change_ts": "",
        "last_mode_change_reason": "",
    }
    if changelog_path is not None:
        cpath = Path(changelog_path)
    elif stats_dir is not None and Path(stats_dir).name == "stats":
        cpath = Path(stats_dir).parent / "changelog.json"
    else:
        cpath = get_data_dir() / "changelog.json"
    if not cpath.is_file():
        return out
    try:
        raw = json.loads(cpath.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return out
    if not isinstance(raw, dict):
        return out
    out["config_revision"] = str(raw.get("last_synced_sha") or "")[:12]
    events = raw.get("events") if isinstance(raw.get("events"), list) else []
    for ev in reversed(events):
        if not isinstance(ev, dict):
            continue
        if str(ev.get("source") or "") != "config_change":
            continue
        details = ev.get("details") if isinstance(ev.get("details"), list) else []
        matched = [str(d) for d in details if "associative_recall_mode" in str(d)]
        if matched:
            out["last_mode_change_ts"] = str(ev.get("timestamp_utc") or "")
            out["last_mode_change_reason"] = "; ".join(matched)[:240]
            break
    return out


def _read_last_pre_turn_recall_summary(
    *,
    stats_dir: str | Path | None,
    recall_mode: str,
    speaker: SpeakerIdentity,
) -> dict[str, Any] | None:
    """Metadata-only summary of latest pre-turn recall.

    - Non-primary callers NEVER receive pre-turn recall summaries (prevents inference).
    - In `shadow` mode, returns `{"mode": "shadow", "summary": "withheld_in_shadow", "withheld_in_shadow": True}`
      so per-turn withheld counts do not act as a side channel on sensitive turns.
    """
    if not speaker.is_primary:
        return None
    if recall_mode == "shadow":
        return {
            "mode": "shadow",
            "summary": "withheld_in_shadow",
            "withheld_in_shadow": True,
        }
    if recall_mode == "off":
        return {
            "mode": "off",
            "summary": "recall_off",
            "withheld_in_shadow": False,
        }
    sdir = resolve_stats_dir(stats_dir)
    wu_path = sdir / WORKSPACE_UTILIZATION_FILENAME
    if not wu_path.is_file():
        return None
    wu: dict[str, Any] | None = None
    try:
        for line in reversed(wu_path.read_text(encoding="utf-8", errors="replace").splitlines()):
            cleaned = line.strip()
            if not cleaned:
                continue
            obj = json.loads(cleaned)
            if isinstance(obj, dict):
                wu = obj
                break
    except (OSError, ValueError):
        return None
    if wu is None:
        return None
    ch = wu.get("channels") if isinstance(wu.get("channels"), dict) else {}
    stm_c = ch.get("associative_stm") if isinstance(ch.get("associative_stm"), dict) else {}
    ltm_c = ch.get("associative_ltm") if isinstance(ch.get("associative_ltm"), dict) else {}
    mis_c = ch.get("mistake_watch") if isinstance(ch.get("mistake_watch"), dict) else {}
    stm_inj = int(stm_c.get("count") or 0)
    stm_clip = int(stm_c.get("clipped") or 0)
    ltm_inj = int(ltm_c.get("count") or 0)
    ltm_clip = int(ltm_c.get("clipped") or 0)
    mis_inj = int(mis_c.get("count") or 0)
    mis_clip = int(mis_c.get("clipped") or 0)
    return {
        "source": "workspace_utilization",
        "timestamp_utc": str(wu.get("timestamp_utc") or ""),
        "mode": str(wu.get("recall_mode") or recall_mode),
        "stm_eligible_candidates": stm_inj + stm_clip,
        "stm_injected": stm_inj,
        "stm_clipped": stm_clip,
        "ltm_eligible_candidates": ltm_inj + ltm_clip,
        "ltm_injected": ltm_inj,
        "ltm_clipped": ltm_clip,
        "mistake_eligible_candidates": mis_inj + mis_clip,
        "mistake_injected": mis_inj,
        "mistake_clipped": mis_clip,
        "withheld_in_shadow": False,
    }


def _count_pending_turns_readonly(
    *,
    turns_db_path: str | Path | None,
    vectors_con: sqlite3.Connection | None,
) -> tuple[int, int, float | None, int]:
    """Count indexable done turns missing from `stm_memories`, separating NREM-pruned history.

    Returns `(pending_in_window, pruned_or_consolidated_count, latest_indexable_ts, stm_pruned_total)`.

    Strictly excludes non-indexable sources (`read_no_reply`, short `<25 char` turns, and
    off-DB Discord/hallway turns). When NREM consolidation has deterministically pruned STM
    rows older than `_NREM_STM_RETENTION_DAYS` (14d), pre-cutoff turns are counted under
    `pruned_or_consolidated_count` rather than `pending_in_window` so pruned history is
    never misrepresented as unexplained missing or never-indexed memory.
    """
    tpath = (
        Path(turns_db_path)
        if turns_db_path is not None
        else get_data_dir() / "db" / "turns.sqlite"
    )
    stm_pruned_total = 0
    prune_cutoff_epoch: float | None = None
    indexed_tids: set[str] = set()
    if vectors_con is not None:
        try:
            indexed_tids = {
                str(r[0])
                for r in vectors_con.execute(
                    "SELECT DISTINCT COALESCE(NULLIF(source_turn_id, ''), turn_id) FROM stm_memories"
                ).fetchall()
                if r[0]
            }
        except Exception:
            indexed_tids = set()
        try:
            nrem_rows = vectors_con.execute(
                "SELECT finished_at, started_at, detail_json "
                "FROM consolidation_runs WHERE stage = 'nrem' AND status = 'completed'"
            ).fetchall()
            latest_nrem_epoch: float | None = None
            for fin_ts, st_ts, det_json in nrem_rows:
                ref_ts = float(fin_ts or st_ts or 0.0)
                if ref_ts > 0 and (latest_nrem_epoch is None or ref_ts > latest_nrem_epoch):
                    latest_nrem_epoch = ref_ts
                try:
                    det = json.loads(det_json or "{}")
                    if isinstance(det, dict):
                        stm_pruned_total += max(0, int(det.get("stm_pruned") or 0))
                except ValueError:
                    pass
            if latest_nrem_epoch is not None and (stm_pruned_total > 0 or len(nrem_rows) > 0):
                prune_cutoff_epoch = latest_nrem_epoch - (_NREM_STM_RETENTION_DAYS * 86400.0)
        except Exception:
            pass

    if not tpath.is_file():
        return 0, 0, None, stm_pruned_total
    tcon = None
    try:
        tcon = sqlite3.connect(str(tpath), isolation_level=None, timeout=10.0)
        tcon.execute("PRAGMA busy_timeout=5000")
        tcon.execute("PRAGMA query_only=ON")
        rows = tcon.execute(
            "SELECT turn_id, started_at, LENGTH(COALESCE(content, '')) "
            "FROM turns WHERE status = 'done'"
        ).fetchall()
    except Exception:
        return 0, 0, None, stm_pruned_total
    finally:
        if tcon is not None:
            tcon.close()

    if not rows:
        return 0, 0, None, stm_pruned_total

    pending_in_window = 0
    pruned_or_consolidated = 0
    latest_indexable_ts: float | None = None
    for tid, ts_val, length in rows:
        if int(length or 0) < MIN_INDEX_TEXT_CHARS:
            continue
        f_ts: float | None = None
        if ts_val is not None:
            f_ts = float(ts_val)
            if latest_indexable_ts is None or f_ts > latest_indexable_ts:
                latest_indexable_ts = f_ts
        if str(tid) not in indexed_tids:
            if (
                prune_cutoff_epoch is not None
                and f_ts is not None
                and f_ts < prune_cutoff_epoch
            ):
                pruned_or_consolidated += 1
            else:
                pending_in_window += 1
    return pending_in_window, pruned_or_consolidated, latest_indexable_ts, stm_pruned_total


def _resolve_embedding_config(
    *,
    models_cfg: ModelsConfig | None = None,
    embedding_client: EmbeddingClient | None = None,
) -> EmbeddingConfig:
    if embedding_client is not None:
        cli_cfg = getattr(embedding_client, "cfg", None) or getattr(embedding_client, "config", None)
        if isinstance(cli_cfg, EmbeddingConfig):
            return cli_cfg
    if models_cfg is not None:
        return models_cfg.embeddings
    try:
        return load_models_config().embeddings
    except Exception:
        return EmbeddingConfig()


def _resolve_effective_cosine_floor(
    cfg: CompanionSettings, emb_cfg: EmbeddingConfig
) -> float:
    """Resolve model-aware cosine floor keyed by `(embedding_model, dimensions)` with config fallback."""
    cfg_floor = float(getattr(cfg, "associative_search_min_cosine_floor", 0.55))
    model_key = (str(emb_cfg.model or "").strip(), int(emb_cfg.dimensions or 0))
    if model_key in MODEL_COSINE_FLOORS:
        # Respect an explicit tighter config floor while allowing known fallback models to function.
        if model_key[0] == LEXICAL_FALLBACK_MODEL:
            return min(cfg_floor, MODEL_COSINE_FLOORS[model_key])
        return max(cfg_floor, MODEL_COSINE_FLOORS[model_key])
    return cfg_floor


def _inspect_visible_index_readonly(
    *,
    speaker: SpeakerIdentity,
    emb_cfg: EmbeddingConfig,
    vectors_db_path: str | Path | None,
    turns_db_path: str | Path | None,
    allowed_evidences: Sequence[str] | None = None,
    collect_rows: bool = False,
) -> dict[str, Any]:
    """Single shared read-only index scanner used by BOTH `associative_memory_status` and `search_associative_memory`."""
    vpath = resolve_vectors_db_path(vectors_db_path)
    stm_rows: list[dict[str, Any]] = []
    ltm_rows: list[dict[str, Any]] = []
    mistake_rows: list[dict[str, Any]] = []
    stm_count = 0
    ltm_count = 0
    mistakes_count = 0
    lib_ptr_count = 0
    unlabeled_model_rows = 0
    last_indexed_epoch: float | None = None
    distinct_model_dims: set[tuple[str, int]] = set()
    indexed_dims: set[int] = set()
    pending_turns = 0
    pruned_or_consolidated_turns = 0
    stm_pruned_total = 0
    latest_turn_ts: float | None = None
    index_error = ""
    evidence_filtered_all = False
    db_present = vpath.is_file()

    vcon: sqlite3.Connection | None = None
    if db_present:
        try:
            vcon = open_vectors_db_query_only(vpath)
            vis_stm = [
                r
                for r in query_visible_stm(
                    vcon,
                    viewer_username=speaker.username,
                    is_primary=speaker.is_primary,
                    evidences=allowed_evidences,
                )
                if not _is_forbidden_row(r, speaker=speaker)
            ]
            vis_ltm = [
                r
                for r in query_visible_ltm(
                    vcon,
                    viewer_username=speaker.username,
                    is_primary=speaker.is_primary,
                    evidences=allowed_evidences,
                    status="active",
                )
                if not _is_forbidden_row(r, speaker=speaker)
            ]

            if not vis_stm and not vis_ltm and allowed_evidences is not None and speaker.is_primary:
                p_stm = query_visible_stm(vcon, viewer_username=speaker.username, is_primary=True)
                p_ltm = query_visible_ltm(vcon, viewer_username=speaker.username, is_primary=True, status="active")
                if p_stm or p_ltm:
                    evidence_filtered_all = True

            stm_count = len(vis_stm)
            for r in vis_stm:
                ts_v = float(r.get("created_at") or 0.0)
                if ts_v > 0 and (last_indexed_epoch is None or ts_v > last_indexed_epoch):
                    last_indexed_epoch = ts_v
                rm = str(r.get("embedding_model") or "").strip()
                rd = int(r.get("embedding_dim") or 0)
                if rd > 0:
                    indexed_dims.add(rd)
                if rm:
                    distinct_model_dims.add((rm, rd))
                else:
                    unlabeled_model_rows += 1
            for r in vis_ltm:
                ts_v = float(r.get("updated_at") or r.get("created_at") or 0.0)
                if ts_v > 0 and (last_indexed_epoch is None or ts_v > last_indexed_epoch):
                    last_indexed_epoch = ts_v
                rm = str(r.get("embedding_model") or "").strip()
                rd = int(r.get("embedding_dim") or 0)
                if rd > 0:
                    indexed_dims.add(rd)
                if rm:
                    distinct_model_dims.add((rm, rd))
                else:
                    unlabeled_model_rows += 1
                if _is_mistake_ltm_row(r):
                    mistakes_count += 1
                    if collect_rows:
                        mistake_rows.append(r)
                else:
                    ltm_count += 1
                    if collect_rows:
                        ltm_rows.append(r)
                if str(r.get("source_kind") or "").lower() in ("library", "library_pointer"):
                    lib_ptr_count += 1
            if collect_rows:
                stm_rows = vis_stm

            if speaker.is_primary:
                (
                    pending_turns,
                    pruned_or_consolidated_turns,
                    latest_turn_ts,
                    stm_pruned_total,
                ) = _count_pending_turns_readonly(
                    turns_db_path=turns_db_path, vectors_con=vcon
                )
        except Exception as exc:
            index_error = type(exc).__name__
        finally:
            if vcon is not None:
                vcon.close()
    elif speaker.is_primary:
        (
            pending_turns,
            pruned_or_consolidated_turns,
            latest_turn_ts,
            stm_pruned_total,
        ) = _count_pending_turns_readonly(
            turns_db_path=turns_db_path, vectors_con=None
        )

    total_visible = stm_count + ltm_count + mistakes_count
    mixed_models = len(distinct_model_dims) > 1
    mismatch_details: dict[str, Any] = {}
    model_mismatch = False
    if total_visible > 0:
        bad_dims = sorted(d for d in indexed_dims if d != int(emb_cfg.dimensions))
        bad_models = sorted(
            m for (m, _d) in distinct_model_dims if m and emb_cfg.model and m != emb_cfg.model
        )
        if mixed_models:
            mismatch_details = {
                "configured_model": emb_cfg.model,
                "configured_dimensions": int(emb_cfg.dimensions),
                "indexed_model_dims": [f"{m}:{d}" for (m, d) in sorted(distinct_model_dims)],
            }
        elif bad_dims or bad_models:
            model_mismatch = True
            mismatch_details = {
                "configured_model": emb_cfg.model,
                "configured_dimensions": int(emb_cfg.dimensions),
                "indexed_models": sorted({m for (m, _d) in distinct_model_dims}),
                "indexed_dimensions": sorted(indexed_dims),
            }

    stale = False
    if total_visible > 0 and latest_turn_ts is not None and last_indexed_epoch is not None:
        if (latest_turn_ts - last_indexed_epoch) > _STALE_INDEX_SECONDS and pending_turns > 0:
            stale = True

    if index_error:
        idx_state = "error"
    elif not db_present or total_visible == 0:
        idx_state = "pending" if (speaker.is_primary and pending_turns > 0) else "empty"
    elif mixed_models:
        idx_state = "mixed_models"
    elif stale:
        idx_state = "stale"
    elif pending_turns > 0:
        idx_state = "pending"
    else:
        idx_state = "ok"

    return {
        "db_present": db_present,
        "index_state": idx_state,
        "index_error": index_error,
        "stm_count": stm_count,
        "ltm_count": ltm_count,
        "mistakes_count": mistakes_count,
        "library_pointers_count": lib_ptr_count,
        "total_visible": total_visible,
        "unlabeled_model_rows": unlabeled_model_rows,
        "last_indexed_epoch": last_indexed_epoch,
        "pending_turns": pending_turns,
        "pruned_or_consolidated_turns": pruned_or_consolidated_turns,
        "stm_pruned_total": stm_pruned_total,
        "stale": stale,
        "mixed_models": mixed_models,
        "model_mismatch": model_mismatch,
        "mismatch_details": mismatch_details,
        "evidence_filtered_all": evidence_filtered_all,
        "stm_rows": stm_rows,
        "ltm_rows": ltm_rows,
        "mistake_rows": mistake_rows,
    }


def _append_search_audit(
    record: dict[str, Any],
    *,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> None:
    sdir = resolve_stats_dir(stats_dir)
    path = sdir / ASSOCIATIVE_SEARCH_AUDIT_FILENAME
    line = json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
    try:
        with _AUDIT_LOCK:
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)
    except OSError:
        pass
    try:
        log_companion_event(
            category="memory",
            level="info",
            message=(
                f"{record.get('tool', 'associative_search')} -> "
                f"{record.get('state')}:{record.get('reason')} "
                f"(returned={record.get('returned_count', 0)}, eligible={record.get('eligible_candidate_count', 0)})"
            ),
            detail=record,
            logs_dir=logs_dir,
            now_utc=now_utc,
        )
    except Exception:
        pass


def _inspect_nrem_consolidation_readonly(
    *,
    speaker: SpeakerIdentity,
    companion_cfg_path: str | Path | None = None,
    pulse_cfg_path: str | Path | None = None,
    switches_dir: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any] | None:
    """Plainly report NREM consolidation state without requiring inference from raw zeros.

    Distinguishes:
    - `disabled_in_pulse`: dream pulse module is disabled in config; 0 runs is expected (not a stoppage)
    - `enabled_not_yet_run`: dream pulse enabled, awaiting first quiet window (0 runs, 0 failures)
    - `failing`: dream pulse enabled, latest run failed or runs failed with 0 completions
    - `stale`: dream pulse enabled, completed runs exist but latest run exceeds 72h (>2x max sleep interval)
    - `active`: dream pulse enabled with recent successful runs

    Also reports `exercised_paths` honestly so promotion-only runs NEVER imply supersede/link are proven.
    Strictly read-only (`PRAGMA query_only = ON`); returns `None` for non-primary speakers.
    """
    if not speaker.is_primary:
        return None

    now_dt = _now_dt(now_utc)
    now_epoch = now_dt.timestamp()

    dream_enabled: bool | None = None
    pulse_source = "unknown"
    candidates: list[tuple[str, Path]] = []
    if pulse_cfg_path is not None:
        candidates.append(("live_entity_config", Path(pulse_cfg_path)))
    elif companion_cfg_path is not None:
        candidates.append(("live_entity_config", Path(companion_cfg_path).parent / "pulse.json"))
    else:
        from companion.config import get_base_dir, get_config_dir

        candidates.append(("live_entity_config", get_config_dir() / "pulse.json"))
        candidates.append(("shared_config", get_base_dir() / "config" / "pulse.json"))
        candidates.append(("example_template", get_base_dir() / "config" / "pulse.example.json"))

    for src_label, cand_path in candidates:
        if not cand_path.is_file():
            continue
        try:
            raw_p = json.loads(cand_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        mods = raw_p.get("modules") if isinstance(raw_p, dict) else None
        dream_mod = mods.get("dream") if isinstance(mods, dict) else None
        if isinstance(dream_mod, dict) and "enabled" in dream_mod:
            dream_enabled = bool(dream_mod.get("enabled"))
            pulse_source = src_label
            break

    stage2_rem_switched_off: bool | None = None
    try:
        from companion.guards.workload_budgets import is_workload_switched_off

        stage2_rem_switched_off = bool(
            is_workload_switched_off("dream_rem", switches_dir=switches_dir)
        )
    except Exception:
        stage2_rem_switched_off = None

    runs_completed = 0
    runs_failed = 0
    last_run_utc = ""
    last_run_epoch: float | None = None
    latest_run_status = ""
    total_ltm_created = 0
    total_ltm_superseded = 0
    total_links_upserted = 0
    total_stm_pruned = 0

    vpath = resolve_vectors_db_path(vectors_db_path)
    if vpath.is_file():
        con = None
        try:
            con = open_vectors_db_query_only(vpath)
            rows = con.execute(
                "SELECT status, ltm_created, ltm_superseded, links_upserted, "
                "COALESCE(finished_at, started_at, 0), "
                "COALESCE(finished_at_utc, started_at_utc, ''), detail_json "
                "FROM consolidation_runs WHERE stage = 'nrem' "
                "ORDER BY COALESCE(finished_at, started_at, 0) DESC"
            ).fetchall()
            for idx, (st_val, ltm_c, ltm_s, lnk_u, ts_ep, ts_iso, det_json) in enumerate(rows):
                s_low = str(st_val or "").strip().lower()
                if idx == 0:
                    latest_run_status = s_low
                    if float(ts_ep or 0.0) > 0:
                        last_run_epoch = float(ts_ep)
                    last_run_utc = str(ts_iso or "")
                if s_low == "completed":
                    runs_completed += 1
                    total_ltm_created += max(0, int(ltm_c or 0))
                    total_ltm_superseded += max(0, int(ltm_s or 0))
                    total_links_upserted += max(0, int(lnk_u or 0))
                    try:
                        det = json.loads(det_json or "{}")
                        if isinstance(det, dict):
                            total_stm_pruned += max(0, int(det.get("stm_pruned") or 0))
                    except ValueError:
                        pass
                elif s_low in ("failed", "error"):
                    runs_failed += 1
        except Exception:
            pass
        finally:
            if con is not None:
                con.close()

    if dream_enabled is False:
        state = "disabled_in_pulse"
        reason = "expected_disabled_in_pulse_config"
        summary = (
            "Dream pulse module is disabled in config; 0 NREM runs is expected "
            "and does not indicate a stoppage or broken memory."
        )
    elif latest_run_status in ("failed", "error") or (runs_failed > 0 and runs_completed == 0):
        state = "failing"
        reason = "recent_run_failed"
        summary = "Dream pulse is enabled, but the latest NREM consolidation run failed."
    elif runs_completed > 0:
        if last_run_epoch is not None and (now_epoch - last_run_epoch) > _NREM_STALE_RUN_SECONDS:
            state = "stale"
            reason = "enabled_runs_stale"
            summary = "Dream pulse is enabled and has prior NREM runs, but no recent run within 72h."
        else:
            state = "active"
            reason = "running_normally"
            summary = "Dream pulse is enabled with recent completed NREM consolidation runs."
    elif dream_enabled is True:
        state = "enabled_not_yet_run"
        reason = "enabled_awaiting_first_quiet_window"
        summary = "Dream pulse is enabled and awaiting its first quiet-window NREM run."
    else:
        state = "unknown"
        reason = "pulse_config_unavailable"
        summary = "Pulse configuration could not be read; NREM enablement state is unknown."

    return {
        "state": state,
        "reason": reason,
        "summary": summary,
        "pulse_dream_enabled": dream_enabled,
        "pulse_config_provenance": pulse_source,
        "stage2_rem_switched_off": stage2_rem_switched_off,
        "runs_completed": runs_completed,
        "runs_failed": runs_failed,
        "last_run_utc": last_run_utc,
        "totals": {
            "ltm_created": total_ltm_created,
            "ltm_superseded": total_ltm_superseded,
            "links_upserted": total_links_upserted,
            "stm_pruned": total_stm_pruned,
        },
        "exercised_paths": {
            "promotion": total_ltm_created > 0,
            "supersede": total_ltm_superseded > 0,
            "link": total_links_upserted > 0,
            "supersede_and_link_status": (
                "exercised"
                if (total_ltm_superseded > 0 or total_links_upserted > 0)
                else "unexercised_not_proven"
            ),
        },
    }


def inspect_nrem_supersedes(
    *,
    speaker: SpeakerIdentity,
    vectors_db_path: str | Path | None = None,
    limit: int = 20,
) -> dict[str, Any]:
    """Read-only side-by-side inspection of superseded LTM records (`PRAGMA query_only = ON`).

    Always preserves and shows BOTH `old_record` and `new_record` side by side with
    provenance, timestamps, reason, and write state — NEVER hides, deletes, or rewrites
    the superseded record. Primary-only.
    """
    if not speaker.is_primary:
        return {
            "ok": False,
            "error_code": "primary_only",
            "read_only": True,
            "count": 0,
            "supersedes": [],
        }

    vpath = resolve_vectors_db_path(vectors_db_path)
    if not vpath.is_file():
        return {"ok": True, "read_only": True, "count": 0, "supersedes": []}

    cap = max(1, min(100, int(limit or 20)))
    con = None
    pairs: list[dict[str, Any]] = []
    try:
        con = open_vectors_db_query_only(vpath)
        old_rows = con.execute(
            "SELECT id, ltm_id, owner_scope, visibility, kind, text, status, superseded_by, "
            "created_at_utc, updated_at, producer_json, metadata_json "
            "FROM ltm_memories "
            "WHERE status = 'superseded' AND superseded_by IS NOT NULL AND superseded_by != '' "
            "ORDER BY updated_at DESC LIMIT ?",
            (cap,),
        ).fetchall()

        for old_r in old_rows:
            old_id = str(old_r["id"] or old_r["ltm_id"] or "")
            new_id = str(old_r["superseded_by"] or "")
            new_r = con.execute(
                "SELECT id, ltm_id, owner_scope, visibility, kind, text, status, "
                "created_at_utc, updated_at, producer_json, metadata_json "
                "FROM ltm_memories WHERE id = ? OR ltm_id = ? LIMIT 1",
                (new_id, new_id),
            ).fetchone()
            link_r = con.execute(
                "SELECT link_type, weight, created_by, created_at_utc "
                "FROM ltm_links "
                "WHERE (src_id = ? OR src_ltm_id = ?) AND (dst_id = ? OR dst_ltm_id = ?) "
                "AND link_type = 'supersedes' LIMIT 1",
                (new_id, new_id, old_id, old_id),
            ).fetchone()

            def _safe_json(raw: Any) -> dict[str, Any]:
                try:
                    parsed = json.loads(str(raw or "{}"))
                    return parsed if isinstance(parsed, dict) else {}
                except ValueError:
                    return {}

            old_prod = _safe_json(old_r["producer_json"])
            new_meta = _safe_json(new_r["metadata_json"]) if new_r is not None else {}
            new_prod = _safe_json(new_r["producer_json"]) if new_r is not None else {}
            reason = str(new_meta.get("reason") or "")

            pairs.append(
                {
                    "old_record": {
                        "ltm_id": old_id,
                        "status": str(old_r["status"] or "superseded"),
                        "kind": str(old_r["kind"] or ""),
                        "owner_scope": str(old_r["owner_scope"] or ""),
                        "visibility": str(old_r["visibility"] or ""),
                        "text": str(old_r["text"] or ""),
                        "created_at_utc": str(old_r["created_at_utc"] or ""),
                        "superseded_at_utc": _fmt_ts(float(old_r["updated_at"] or 0.0)),
                        "provenance": old_prod,
                    },
                    "new_record": (
                        {
                            "ltm_id": str(new_r["id"] or new_r["ltm_id"] or ""),
                            "status": str(new_r["status"] or "active"),
                            "kind": str(new_r["kind"] or ""),
                            "owner_scope": str(new_r["owner_scope"] or ""),
                            "visibility": str(new_r["visibility"] or ""),
                            "text": str(new_r["text"] or ""),
                            "created_at_utc": str(new_r["created_at_utc"] or ""),
                            "provenance": new_prod,
                        }
                        if new_r is not None
                        else {"ltm_id": new_id, "status": "missing"}
                    ),
                    "reason": reason,
                    "link": (
                        {
                            "link_type": str(link_r["link_type"]),
                            "weight": float(link_r["weight"] or 1.0),
                            "created_by": str(link_r["created_by"] or ""),
                            "created_at_utc": str(link_r["created_at_utc"] or ""),
                        }
                        if link_r is not None
                        else None
                    ),
                    "write_state": (
                        "superseded_linked_side_by_side"
                        if link_r is not None
                        else "superseded_unlinked_side_by_side"
                    ),
                }
            )
    finally:
        if con is not None:
            con.close()

    return {
        "ok": True,
        "read_only": True,
        "count": len(pairs),
        "supersedes": pairs,
    }


def get_associative_memory_status(
    *,
    speaker: SpeakerIdentity,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
    shared_cfg_path: str | Path | None = None,
    pulse_cfg_path: str | Path | None = None,
    switches_dir: str | Path | None = None,
    models_cfg: ModelsConfig | None = None,
    embedding_client: EmbeddingClient | None = None,
    vectors_db_path: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    changelog_path: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    surface: str = "home",
    log_audit: bool = True,
) -> dict[str, Any]:
    """Independent, strictly read-only status read for recall mode, embeddings, and index health."""
    t0 = time.perf_counter()
    now_dt = _now_dt(now_utc)
    cfg = (
        companion_cfg
        if companion_cfg is not None
        else load_companion_config(companion_cfg_path)
    )
    mode = resolve_recall_mode(cfg)
    delib_enabled = bool(getattr(cfg, "associative_deliberate_search_enabled", False))
    status_enabled = bool(getattr(cfg, "associative_status_enabled", False))
    provenance = resolve_associative_config_provenance(
        cfg_path=companion_cfg_path,
        shared_cfg_path=shared_cfg_path,
    )
    mode_change_vis = _read_mode_change_visibility(
        changelog_path=changelog_path, stats_dir=stats_dir
    )

    emb_cfg = _resolve_embedding_config(models_cfg=models_cfg, embedding_client=embedding_client)
    emb_log = _extract_embedding_log_health(logs_dir)
    needs_key = emb_cfg.provider in ("gemini", "openai_compatible")
    key_present = bool(emb_cfg.resolve_api_key()) if needs_key else True
    if not emb_cfg.enabled:
        emb_state = "disabled"
    elif needs_key and not key_present and embedding_client is None:
        emb_state = "unavailable"
    else:
        emb_state = "ok"

    scan = _inspect_visible_index_readonly(
        speaker=speaker,
        emb_cfg=emb_cfg,
        vectors_db_path=vectors_db_path,
        turns_db_path=turns_db_path,
        collect_rows=False,
    )
    if emb_state == "ok":
        if scan["mixed_models"]:
            emb_state = "mixed_models"
        elif scan["model_mismatch"]:
            emb_state = "model_mismatch"

    total_visible = scan["total_visible"]
    pending_turns = scan["pending_turns"]
    idx_state = scan["index_state"]

    if scan["index_error"]:
        overall_state, reason = "error", "error"
    elif mode == "off" and not delib_enabled:
        overall_state, reason = "disabled", "recall_off"
    elif emb_state == "disabled":
        overall_state, reason = "degraded", "embeddings_disabled"
    elif emb_state == "unavailable":
        overall_state, reason = "degraded", "embeddings_unavailable"
    elif scan["mixed_models"]:
        overall_state, reason = "degraded", "index_mixed_models"
    elif scan["model_mismatch"]:
        overall_state, reason = "degraded", "embedding_model_mismatch"
    elif total_visible == 0 and speaker.is_primary and pending_turns > 0:
        overall_state, reason = "degraded", "indexing_pending"
    elif total_visible == 0:
        overall_state, reason = "degraded", "empty_index"
    elif scan["stale"]:
        overall_state, reason = "degraded", "index_stale"
    elif mode == "shadow":
        overall_state, reason = "ok", "shadow_mode"
    elif mode == "off":
        overall_state, reason = "ok", "recall_off"
    else:
        overall_state, reason = "ok", "ok"

    eff_floor = _resolve_effective_cosine_floor(cfg, emb_cfg)
    last_pre_turn = _read_last_pre_turn_recall_summary(
        stats_dir=stats_dir, recall_mode=mode, speaker=speaker
    )
    nrem_status = _inspect_nrem_consolidation_readonly(
        speaker=speaker,
        companion_cfg_path=companion_cfg_path,
        pulse_cfg_path=pulse_cfg_path,
        switches_dir=switches_dir,
        vectors_db_path=vectors_db_path,
        now_utc=now_dt,
    )
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

    result: dict[str, Any] = {
        "ok": overall_state != "error",
        "state": overall_state,
        "reason": reason,
        "effective_recall_mode": mode,
        "pre_turn_injection_active": mode == "active",
        "pre_turn_injection_withheld": mode == "shadow",
        "deliberate_search_enabled": delib_enabled,
        "status_enabled": status_enabled,
        "config_provenance": provenance,
        "config_revision": mode_change_vis["config_revision"],
        "last_mode_change_ts": mode_change_vis["last_mode_change_ts"],
        "last_mode_change_reason": mode_change_vis["last_mode_change_reason"],
        "embeddings": {
            "state": emb_state,
            "enabled": bool(emb_cfg.enabled),
            "provider": str(emb_cfg.provider),
            "model": str(emb_cfg.model),
            "dimensions": int(emb_cfg.dimensions),
            "api_key_configured": bool(key_present),
            "last_success_utc": emb_log["last_success_utc"],
            "last_failure_class": emb_log["last_failure_class"],
            "last_failure_utc": emb_log["last_failure_utc"],
            **({"mismatch_details": scan["mismatch_details"]} if scan["mismatch_details"] else {}),
        },
        "index": {
            "state": idx_state,
            "scope_visibility": "primary_own_entity" if speaker.is_primary else "speaker_visible_only",
            "stm_count": scan["stm_count"],
            "ltm_count": scan["ltm_count"],
            "mistakes_count": scan["mistakes_count"],
            "library_pointers_count": scan["library_pointers_count"],
            "eligible_visible_count": total_visible,
            "unlabeled_model_rows": scan["unlabeled_model_rows"],
            "last_indexed_utc": _fmt_ts(scan["last_indexed_epoch"]),
            "pending_turns_count": pending_turns if speaker.is_primary else 0,
            "pruned_or_consolidated_turns_count": (
                scan["pruned_or_consolidated_turns"] if speaker.is_primary else 0
            ),
            "stm_pruned_total": scan["stm_pruned_total"] if speaker.is_primary else 0,
            "stm_retention_window_days": _NREM_STM_RETENTION_DAYS,
            "stm_coverage_note": (
                "older_stm_pruned_after_consolidation"
                if (
                    speaker.is_primary
                    and scan["pruned_or_consolidated_turns"] > 0
                    and (scan["stm_pruned_total"] > 0 or (nrem_status or {}).get("runs_completed", 0) > 0)
                )
                else "within_retention_window"
            ),
            "failed_count": 0,
            "stale": scan["stale"] if speaker.is_primary else False,
            "empty": total_visible == 0,
            **({"error_class": scan["index_error"]} if scan["index_error"] else {}),
        },
        "thresholds": {
            "min_cosine": float(getattr(cfg, "associative_min_cosine", MIN_RECALL_COSINE)),
            "cold_min_cosine": float(
                getattr(cfg, "associative_cold_min_cosine", DEFAULT_COLD_MIN_COSINE)
            ),
            "min_cosine_floor": round(eff_floor, 4),
            "max_stm": int(getattr(cfg, "associative_max_stm", DEFAULT_MAX_STM_RECALL)),
            "max_ltm": int(getattr(cfg, "associative_max_ltm", DEFAULT_MAX_LTM_RECALL)),
            "max_mistakes": int(
                getattr(cfg, "associative_max_mistakes", DEFAULT_MAX_MISTAKE_WATCH)
            ),
            "max_tokens": int(getattr(cfg, "associative_max_tokens", 500)),
            "search_default_limit": int(getattr(cfg, "associative_search_default_limit", 8)),
            "search_max_limit": int(getattr(cfg, "associative_search_max_limit", 12)),
            "adaptive_gating": bool(getattr(cfg, "associative_adaptive_gating", True)),
        },
        "last_pre_turn_recall": last_pre_turn,
        "nrem_consolidation": nrem_status,
        "notes": {
            "read_only": True,
            "diary_indexed": False,
            "hallway_indexing": False,
        },
    }

    if log_audit:
        _append_search_audit(
            {
                "timestamp_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "tool": "associative_memory_status",
                "surface": surface,
                "entity": str(getattr(cfg, "slug", "") or ""),
                "speaker_class": "primary" if speaker.is_primary else "guest",
                "latency_ms": latency_ms,
                "state": overall_state,
                "reason": reason,
                "effective_recall_mode": mode,
                "deliberate_search_enabled": delib_enabled,
                "embeddings_state": emb_state,
                "index_state": idx_state,
                "returned_count": 0,
                "eligible_candidate_count": total_visible,
                **({"error_class": scan["index_error"]} if scan["index_error"] else {}),
            },
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            now_utc=now_dt,
        )
    return result


def _canonical_dedupe_key(item: dict[str, Any]) -> str:
    blk = str(item.get("block_id") or "").strip().lower()
    cid = str(item.get("claim_id") or "").strip()
    tid = str(item.get("turn_id") or "").strip()
    if blk and cid:
        return f"claim:{blk}:{cid}"
    if tid:
        return f"turn:{tid}"
    return f"id:{item.get('source_id') or ''}"


def _source_priority(source_kind: str) -> int:
    sk = str(source_kind or "").lower()
    if sk in ("library_pointer", "mistake_pointer", "belief_pointer", "library"):
        return 3
    if sk in ("turn", "turn_pair", "episodic", "semantic"):
        return 2
    if sk == "cue_descriptor":
        return 1
    return 2


def _strict_provenance_merge(a: str, b: str) -> str:
    """Never upgrade `told` or `external` to `read` during hybrid merge."""
    low_a = str(a or "").strip().lower()
    low_b = str(b or "").strip().lower()
    for weaker in ("told", "external", "proposed"):
        if low_a == weaker or low_b == weaker:
            return weaker
    return low_a or low_b or "read"


def _embed_query_cached_with_breaker(
    *,
    query: str,
    entity_key: str,
    emb_cfg: EmbeddingConfig,
    embedding_client: EmbeddingClient | None,
    now_mono: float,
) -> tuple[list[float], str, int, bool, str, str]:
    """Return `(vec, model, dim, cache_hit, err_reason, err_class)` outside any global lock."""
    q_hmac = _keyed_query_hmac(query)
    cache_key = (entity_key, str(emb_cfg.model or ""), int(emb_cfg.dimensions or 0), q_hmac)

    # Check in-memory TTL cache first (only when using the default client or matching model/dim).
    if embedding_client is None:
        with _EMBED_CACHE_LOCK:
            hit = _EMBED_CACHE.get(cache_key)
            if hit is not None:
                exp_ts, cached_vec, cached_model = hit
                if now_mono < exp_ts:
                    return list(cached_vec), cached_model, len(cached_vec), True, "", ""
                _EMBED_CACHE.pop(cache_key, None)

    provider_key = f"{emb_cfg.provider}:{emb_cfg.model}"
    if embedding_client is None:
        with _BREAKER_LOCK:
            b = _BREAKER_STATE.get(provider_key)
            if b is not None and now_mono < float(b.get("open_until") or 0.0):
                return [], str(emb_cfg.model or ""), int(emb_cfg.dimensions or 0), False, "embeddings_unavailable", "circuit_breaker_open"

    allow_fb = emb_cfg.provider == "lexical_fallback"
    client = (
        embedding_client
        if embedding_client is not None
        else EmbeddingClient(cfg=emb_cfg, allow_fallback=allow_fb)
    )
    try:
        vec_res = client.embed(
            EmbedInput.from_text(query, task_type="RETRIEVAL_QUERY"),
            task_type="RETRIEVAL_QUERY",
        )
        if vec_res.is_fallback and not allow_fb:
            return [], str(emb_cfg.model or ""), int(emb_cfg.dimensions or 0), False, "embeddings_unavailable", str(vec_res.fallback_reason or "fallback_refused")
        vec = list(vec_res.values)
        model_out = str(vec_res.model or emb_cfg.model or "")
        if embedding_client is None:
            with _BREAKER_LOCK:
                _BREAKER_STATE.pop(provider_key, None)
            with _EMBED_CACHE_LOCK:
                if len(_EMBED_CACHE) >= _EMBED_CACHE_MAX_ENTRIES:
                    oldest_k = min(_EMBED_CACHE.items(), key=lambda kv: kv[1][0])[0]
                    _EMBED_CACHE.pop(oldest_k, None)
                _EMBED_CACHE[cache_key] = (now_mono + _EMBED_CACHE_TTL_SECONDS, vec, model_out)
        return vec, model_out, len(vec), False, "", ""
    except (EmbeddingError, Exception) as exc:
        if embedding_client is None:
            with _BREAKER_LOCK:
                b = _BREAKER_STATE.setdefault(provider_key, {"failures": 0, "open_until": 0.0})
                b["failures"] = int(b.get("failures") or 0) + 1
                if b["failures"] >= _BREAKER_FAILURE_THRESHOLD:
                    b["open_until"] = now_mono + _BREAKER_COOLDOWN_SECONDS
        return [], str(emb_cfg.model or ""), int(emb_cfg.dimensions or 0), False, "embeddings_unavailable", type(exc).__name__


def search_associative_memory(
    *,
    query: str,
    speaker: SpeakerIdentity,
    scopes: Sequence[str] | None = None,
    limit: int | None = None,
    min_cosine: float | None = None,
    include_lexical_archive: bool | None = None,
    allowed_evidences: Sequence[str] | None = None,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
    shared_cfg_path: str | Path | None = None,
    models_cfg: ModelsConfig | None = None,
    embedding_client: EmbeddingClient | None = None,
    vectors_db_path: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    surface: str = "home",
) -> dict[str, Any]:
    """Resident-directed, strictly read-only semantic/associative search with optional parallel hybrid lexical arm."""
    t0 = time.perf_counter()
    now_dt = _now_dt(now_utc)
    now_epoch = now_dt.timestamp()
    cfg = (
        companion_cfg
        if companion_cfg is not None
        else load_companion_config(companion_cfg_path)
    )
    mode = resolve_recall_mode(cfg)
    delib_enabled = bool(getattr(cfg, "associative_deliberate_search_enabled", False))
    max_limit = max(1, int(getattr(cfg, "associative_search_max_limit", 12)))
    def_limit = max(1, min(max_limit, int(getattr(cfg, "associative_search_default_limit", 8))))
    eff_limit = max(1, min(max_limit, int(limit))) if limit is not None else def_limit

    emb_cfg = _resolve_embedding_config(models_cfg=models_cfg, embedding_client=embedding_client)
    floor_cos = _resolve_effective_cosine_floor(cfg, emb_cfg)
    cfg_min_cos = float(getattr(cfg, "associative_min_cosine", MIN_RECALL_COSINE))
    if min_cosine is not None:
        eff_min_cos = max(floor_cos, min(1.0, float(min_cosine)))
    else:
        eff_min_cos = max(floor_cos, cfg_min_cos)

    use_lexical = (
        bool(include_lexical_archive)
        if include_lexical_archive is not None
        else bool(getattr(cfg, "associative_search_include_lexical_default", False))
    )

    raw_q = str(query or "")
    cleaned_q = raw_q.strip()
    q_hmac = _keyed_query_hmac(cleaned_q) if cleaned_q else ""
    entity_key = str(getattr(cfg, "slug", "") or "default")

    def _finish(
        *,
        state: str,
        reason: str,
        emb_status: str,
        idx_status: str,
        searched_scopes: list[str],
        eligible_candidate_count: int,
        results: list[dict[str, Any]],
        extra_status: dict[str, Any] | None = None,
        arms: dict[str, Any] | None = None,
        error_class: str = "",
    ) -> dict[str, Any]:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        status_env: dict[str, Any] = {
            "state": state,
            "reason": reason,
            "effective_recall_mode": mode,
            "pre_turn_injection_active": mode == "active",
            "pre_turn_injection_withheld": mode == "shadow",
            "deliberate_search_enabled": delib_enabled,
            "embeddings": emb_status,
            "index": idx_status,
            "searched_scopes": searched_scopes,
            "eligible_candidate_count": eligible_candidate_count,
            "returned_count": len(results),
            "effective_min_cosine": round(eff_min_cos, 4),
            "min_cosine_floor": round(floor_cos, 4),
            "limit_applied": eff_limit,
            "read_only": True,
        }
        if mode == "shadow":
            status_env["shadow_notice"] = (
                "Pre-turn injection is withheld in shadow mode; deliberate search does not switch mode to active."
            )
        if extra_status:
            status_env.update(extra_status)

        audit_rec: dict[str, Any] = {
            "timestamp_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tool": "search_associative_memory",
            "surface": surface,
            "entity": entity_key,
            "speaker_class": "primary" if speaker.is_primary else "guest",
            "latency_ms": latency_ms,
            "state": state,
            "reason": reason,
            "effective_recall_mode": mode,
            "deliberate_search_enabled": delib_enabled,
            "embeddings_state": emb_status,
            "index_state": idx_status,
            "query_len": len(cleaned_q),
            "query_hmac": q_hmac,
            "scopes_searched": searched_scopes,
            "eligible_candidate_count": eligible_candidate_count,
            "returned_count": len(results),
            "include_lexical_archive": use_lexical,
            "result_refs": [
                {
                    "source_id": str(r.get("source_id") or ""),
                    "match_arm": str(r.get("match_arm") or ""),
                    "scope": str(r.get("scope") or ""),
                    "cosine": r.get("cosine"),
                    "bio_score": r.get("bio_score"),
                    "final_score": r.get("final_score"),
                }
                for r in results
            ],
        }
        if bool(getattr(cfg, "associative_log_raw_query", False)) and cleaned_q:
            audit_rec["query"] = cleaned_q[:300]
        if error_class:
            audit_rec["error_class"] = error_class
        _append_search_audit(
            audit_rec, stats_dir=stats_dir, logs_dir=logs_dir, now_utc=now_dt
        )
        out: dict[str, Any] = {
            "ok": state in ("ok", "partial"),
            "status": status_env,
            "results": results,
        }
        if arms is not None:
            out["arms"] = arms
        return out

    # Short-circuit #1: enablement / recall_off BEFORE any I/O or embedding call!
    if not delib_enabled:
        return _finish(
            state="disabled",
            reason="recall_off" if mode == "off" else "deliberate_search_disabled",
            emb_status="not_checked",
            idx_status="not_checked",
            searched_scopes=[],
            eligible_candidate_count=0,
            results=[],
        )

    # Short-circuit #2: query validation (`query_empty`, `query_too_short`, `query_too_long`).
    if not cleaned_q:
        return _finish(
            state="error",
            reason="query_empty",
            emb_status="not_checked",
            idx_status="not_checked",
            searched_scopes=[],
            eligible_candidate_count=0,
            results=[],
        )
    if len(cleaned_q) < 2:
        return _finish(
            state="error",
            reason="query_too_short",
            emb_status="not_checked",
            idx_status="not_checked",
            searched_scopes=[],
            eligible_candidate_count=0,
            results=[],
        )
    if len(cleaned_q) > MAX_QUERY_CHARS:
        return _finish(
            state="error",
            reason="query_too_long",
            emb_status="not_checked",
            idx_status="not_checked",
            searched_scopes=[],
            eligible_candidate_count=0,
            results=[],
            extra_status={"max_query_chars": MAX_QUERY_CHARS},
        )

    # Short-circuit #3: strict scope validation (never silently widen).
    rejected_scopes: list[str] = []
    if scopes is None:
        eff_scopes = list(DEFAULT_SEARCH_SCOPES)
        if not speaker.is_primary and "mistakes" in eff_scopes:
            eff_scopes.remove("mistakes")
    else:
        eff_scopes = []
        for raw_s in scopes:
            s = str(raw_s or "").strip().lower()
            if s not in VALID_SEARCH_SCOPES or (not speaker.is_primary and s == "mistakes"):
                rejected_scopes.append(s)
                continue
            if s not in eff_scopes:
                eff_scopes.append(s)
        if not eff_scopes:
            return _finish(
                state="error",
                reason="invalid_scope",
                emb_status="not_checked",
                idx_status="not_checked",
                searched_scopes=[],
                eligible_candidate_count=0,
                results=[],
                extra_status={"rejected_scopes": rejected_scopes},
            )

    extra_meta: dict[str, Any] = {}
    if rejected_scopes:
        extra_meta["scope_filtered"] = True
        extra_meta["rejected_scopes"] = rejected_scopes

    # Short-circuit #4: post-wall index inspection BEFORE calling the remote embedding API!
    scan = _inspect_visible_index_readonly(
        speaker=speaker,
        emb_cfg=emb_cfg,
        vectors_db_path=vectors_db_path,
        turns_db_path=turns_db_path,
        allowed_evidences=allowed_evidences,
        collect_rows=True,
    )

    scoped_candidates: list[tuple[str, dict[str, Any]]] = []
    if "stm" in eff_scopes:
        scoped_candidates.extend(("stm", r) for r in scan["stm_rows"])
    if "ltm" in eff_scopes:
        scoped_candidates.extend(("ltm", r) for r in scan["ltm_rows"])
    if "mistakes" in eff_scopes:
        scoped_candidates.extend(("mistakes", r) for r in scan["mistake_rows"])

    def _run_lexical_arm() -> tuple[list[dict[str, Any]], dict[str, Any]]:
        if not use_lexical:
            return [], {"enabled": False, "state": "skipped", "returned_count": 0}
        try:
            lex_raw = search_archive(
                cleaned_q,
                limit=eff_limit,
                turns_db_path=turns_db_path,
                archive_dir=archive_dir,
                owner_username=None if speaker.is_primary else speaker.username,
                include_archive_files=speaker.is_primary,
                now_utc=now_dt,
            )
            out_lex: list[dict[str, Any]] = []
            for m in lex_raw.get("matches") or []:
                ts_iso = str(m.get("timestamp_utc") or "")
                age_pair = compute_record_age(ts_iso, now_utc=now_dt) if ts_iso else None
                out_lex.append(
                    {
                        "match_arm": "lexical",
                        "scope": "archive" if m.get("source") == "archive" else "stm",
                        "source_id": str(m.get("turn_id") or m.get("ref") or ""),
                        "turn_id": str(m.get("turn_id") or ""),
                        "session_id": str(m.get("session_id") or ""),
                        "source_kind": str(m.get("source") or "turns"),
                        "block_id": "",
                        "claim_id": "",
                        "speaker": str(m.get("speaker") or ""),
                        "timestamp_utc": ts_iso,
                        "age": age_pair[0] if age_pair else str(m.get("age") or ""),
                        "excerpt": str(m.get("excerpt") or "")[:_MAX_EXCERPT_CHARS],
                        "cosine": None,
                        "bio_score": None,
                        "final_score": None,
                        "lexical_match_type": str(m.get("match_type") or "token_fallback"),
                        "provenance": "read",
                        "visibility": "primary" if speaker.is_primary else "guest",
                    }
                )
            return out_lex, {
                "enabled": True,
                "state": "ok",
                "search_status": str(lex_raw.get("search_status") or "ok"),
                "returned_count": len(out_lex),
                "exact_phrase_matches": int(lex_raw.get("exact_phrase_matches") or 0),
                "token_fallback_matches": int(lex_raw.get("token_fallback_matches") or 0),
            }
        except Exception as exc:
            return [], {"enabled": True, "state": "error", "error_class": type(exc).__name__, "returned_count": 0}

    def _finish_sem_short_circuit(
        *,
        sem_reason: str,
        emb_status: str,
        idx_status: str,
        err_cls: str = "",
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        lex_res, lex_info = _run_lexical_arm()
        merged_extra = dict(extra_meta)
        if extra:
            merged_extra.update(extra)
        arms_info = {
            "semantic": {"state": "error", "reason": sem_reason, "returned_count": 0},
            "lexical": lex_info,
        }
        if use_lexical and lex_res:
            ranked: list[dict[str, Any]] = []
            for rank_i, item in enumerate(lex_res[:eff_limit], start=1):
                c = dict(item)
                c["rank"] = rank_i
                c["final_score"] = round(1.0 / (_RRF_K + rank_i), 5)
                c["score_note"] = "lexical_only (semantic arm unavailable)"
                ranked.append(c)
            merged_extra["semantic_failure_reason"] = sem_reason
            merged_extra["partial_notice"] = (
                f"Semantic arm failed ({sem_reason}); returned results are lexical only."
            )
            return _finish(
                state="partial",
                reason="partial_semantic_failed",
                emb_status=emb_status,
                idx_status=idx_status,
                searched_scopes=eff_scopes,
                eligible_candidate_count=len(lex_res),
                results=ranked,
                extra_status=merged_extra,
                arms=arms_info,
                error_class=err_cls,
            )
        return _finish(
            state="degraded" if sem_reason not in ("no_relevant_memory", "scope_empty") else "ok",
            reason=sem_reason,
            emb_status=emb_status,
            idx_status=idx_status,
            searched_scopes=eff_scopes,
            eligible_candidate_count=0,
            results=[],
            extra_status=merged_extra,
            arms=arms_info if use_lexical else None,
            error_class=err_cls,
        )

    if scan["index_error"]:
        return _finish_sem_short_circuit(
            sem_reason="error",
            emb_status="not_checked",
            idx_status="error",
            err_cls=scan["index_error"],
        )

    # Zero visible candidates in requested scopes -> short-circuit BEFORE calling embeddings API!
    if not scoped_candidates:
        if not speaker.is_primary:
            # Collapse to `no_relevant_memory` for non-primary callers (zero hidden-memory leak!).
            return _finish_sem_short_circuit(
                sem_reason="no_relevant_memory",
                emb_status="not_checked",
                idx_status=scan["index_state"],
            )
        if scan["evidence_filtered_all"]:
            return _finish_sem_short_circuit(
                sem_reason="visibility_filtered_all",
                emb_status="not_checked",
                idx_status="ok",
            )
        if scan["total_visible"] == 0:
            reason_empty = "indexing_pending" if scan["pending_turns"] > 0 else "empty_index"
            return _finish_sem_short_circuit(
                sem_reason=reason_empty,
                emb_status="not_checked",
                idx_status=scan["index_state"],
            )
        return _finish_sem_short_circuit(
            sem_reason="scope_empty",
            emb_status="not_checked",
            idx_status="ok",
        )

    # Mixed-model or model/dimension mismatch short-circuit BEFORE calling embeddings API!
    if scan["mixed_models"]:
        return _finish_sem_short_circuit(
            sem_reason="index_mixed_models",
            emb_status="mixed_models",
            idx_status="mixed_models",
            extra={"mismatch_details": scan["mismatch_details"]},
        )
    if scan["model_mismatch"]:
        return _finish_sem_short_circuit(
            sem_reason="embedding_model_mismatch",
            emb_status="model_mismatch",
            idx_status="ok",
            extra={"mismatch_details": scan["mismatch_details"]},
        )

    # Disabled embeddings check BEFORE calling embeddings API!
    if not emb_cfg.enabled and embedding_client is None:
        return _finish_sem_short_circuit(
            sem_reason="embeddings_disabled",
            emb_status="disabled",
            idx_status=scan["index_state"],
        )

    # 5. Execute query embedding + optional lexical archive search CONCURRENTLY (outside all locks)!
    now_mono = time.monotonic()
    if use_lexical:
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            lex_fut = pool.submit(_run_lexical_arm)
            query_vec, query_model, query_dim, embed_cache_hit, emb_err_reason, emb_err_cls = (
                _embed_query_cached_with_breaker(
                    query=cleaned_q,
                    entity_key=entity_key,
                    emb_cfg=emb_cfg,
                    embedding_client=embedding_client,
                    now_mono=now_mono,
                )
            )
            lexical_arm_results, lexical_arm_info = lex_fut.result()
    else:
        query_vec, query_model, query_dim, embed_cache_hit, emb_err_reason, emb_err_cls = (
            _embed_query_cached_with_breaker(
                query=cleaned_q,
                entity_key=entity_key,
                emb_cfg=emb_cfg,
                embedding_client=embedding_client,
                now_mono=now_mono,
            )
        )
        lexical_arm_results, lexical_arm_info = [], {"enabled": False, "state": "skipped", "returned_count": 0}

    if emb_err_reason:
        if use_lexical and lexical_arm_results:
            ranked = []
            for rank_i, item in enumerate(lexical_arm_results[:eff_limit], start=1):
                c = dict(item)
                c["rank"] = rank_i
                c["final_score"] = round(1.0 / (_RRF_K + rank_i), 5)
                c["score_note"] = "lexical_only (semantic arm unavailable)"
                ranked.append(c)
            return _finish(
                state="partial",
                reason="partial_semantic_failed",
                emb_status="unavailable",
                idx_status=scan["index_state"],
                searched_scopes=eff_scopes,
                eligible_candidate_count=len(lexical_arm_results),
                results=ranked,
                extra_status={
                    **extra_meta,
                    "semantic_failure_reason": emb_err_reason,
                    "partial_notice": f"Semantic arm failed ({emb_err_reason}); returned results are lexical only.",
                },
                arms={
                    "semantic": {"state": "error", "reason": emb_err_reason, "returned_count": 0},
                    "lexical": lexical_arm_info,
                },
                error_class=emb_err_cls,
            )
        return _finish(
            state="degraded",
            reason=emb_err_reason,
            emb_status="unavailable",
            idx_status=scan["index_state"],
            searched_scopes=eff_scopes,
            eligible_candidate_count=0,
            results=[],
            extra_status=extra_meta,
            arms=(
                {
                    "semantic": {"state": "error", "reason": emb_err_reason, "returned_count": 0},
                    "lexical": lexical_arm_info,
                }
                if use_lexical
                else None
            ),
            error_class=emb_err_cls,
        )

    # 6. Exact unit-normalized float32 scoring across visible candidates (ZERO writes!).
    scored_passing: list[dict[str, Any]] = []
    trimmed_excerpt_ids: set[str] = set()
    compatible_count = 0
    dim_mismatch_count = 0
    model_mismatch_count = 0
    max_cosine_seen = -1.0
    below_cosine_count = 0

    for scope_name, row in scoped_candidates:
        rvec = _decode_vec(row.get("vector") or row.get("embedding"))
        rmodel = str(row.get("embedding_model") or "").strip()
        rdim = int(row.get("embedding_dim") or (len(rvec) if rvec else 0))
        if not rvec or rdim != query_dim:
            dim_mismatch_count += 1
            continue
        if (
            rmodel
            and query_model
            and rmodel != query_model
            and not (rmodel == LEXICAL_FALLBACK_MODEL and query_model == LEXICAL_FALLBACK_MODEL)
        ):
            model_mismatch_count += 1
            continue
        compatible_count += 1
        cos = float(cosine_similarity_unit(query_vec, rvec))
        if cos > max_cosine_seen:
            max_cosine_seen = cos
        if cos < eff_min_cos:
            below_cosine_count += 1
            continue

        created_at = float(row.get("updated_at") or row.get("created_at") or now_epoch)
        age_days = max(0.0, (now_epoch - created_at) / 86400.0)
        salience = float(row.get("salience") or 0.50)
        src_kind = str(row.get("source_kind") or ("turn" if scope_name == "stm" else "library")).lower()
        ev_raw = str(row.get("evidence") or "").strip().upper()
        blk_id = str(row.get("source_block_id") or row.get("block_id") or "").strip()
        clm_id = str(row.get("source_claim_id") or row.get("claim_id") or "").strip()
        turn_id = str(row.get("source_turn_id") or row.get("turn_id") or "").strip()

        if scope_name == "mistakes":
            wbucket = "ltm_mistake"
            stab = float(row.get("stability_days") or DEFAULT_LTM_STABILITY_DAYS)
        elif scope_name == "ltm":
            wbucket = "external" if src_kind == "external" else "ltm_personal_shared"
            stab = float(row.get("stability_days") or DEFAULT_LTM_STABILITY_DAYS)
        else:
            wbucket = "external" if src_kind == "external" else "stm_personal"
            stab = float(row.get("stability_days") or DEFAULT_STM_STABILITY_DAYS)

        bio = float(
            compute_bio_score(
                cosine=cos,
                weight_bucket=wbucket,
                age_days=age_days,
                stability_days=stab,
                salience=salience,
                source_kind=src_kind,
                evidence=ev_raw,
                distinct_session_hits=int(row.get("distinct_session_hits") or 1),
                block_id=blk_id,
            )
        )
        ts_iso = str(row.get("created_at_utc") or _fmt_ts(created_at))
        age_pair = compute_record_age(ts_iso, now_utc=now_dt) if ts_iso else None
        raw_text = str(row.get("text") or row.get("summary") or "").strip()
        vis_val = str(row.get("visibility") or "private")
        prov_label = ev_raw.lower() if ev_raw in ("READ", "TOLD", "MEASURED") else (
            "external" if src_kind == "external" else "read"
        )
        src_id_str = str(row.get("id") or turn_id or clm_id)
        if len(raw_text) > _MAX_EXCERPT_CHARS:
            trimmed_excerpt_ids.add(src_id_str)
        scored_passing.append(
            {
                "match_arm": "semantic",
                "scope": scope_name,
                "source_id": src_id_str,
                "source_kind": str(row.get("kind") or src_kind),
                "block_id": blk_id,
                "claim_id": clm_id,
                "turn_id": turn_id,
                "session_id": str(row.get("source_session_id") or row.get("session_id") or ""),
                "speaker": str(row.get("owner_scope") or ""),
                "timestamp_utc": ts_iso,
                "age": age_pair[0] if age_pair else "",
                "excerpt": raw_text[:_MAX_EXCERPT_CHARS],
                "cosine": round(cos, 4),
                "bio_score": round(bio, 4),
                "final_score": round(bio, 4),
                "lexical_match_type": None,
                "provenance": prov_label,
                "visibility": vis_val,
                "score_note": "similarity_and_bio_score_not_certainty",
            }
        )

    if compatible_count == 0 and (dim_mismatch_count > 0 or model_mismatch_count > 0):
        return _finish_sem_short_circuit(
            sem_reason="embedding_model_mismatch",
            emb_status="model_mismatch",
            idx_status="ok",
        )

    # 7. Canonical dedupe ONLY (prefer canonical source > cue_descriptor, then newest timestamp_utc).
    #    NEVER collapses distinct records via high-cosine clustering (preserves corrections!).
    deduped_sem: dict[str, dict[str, Any]] = {}
    for item in scored_passing:
        key = _canonical_dedupe_key(item)
        prev = deduped_sem.get(key)
        if prev is None:
            deduped_sem[key] = item
        else:
            p_new = (_source_priority(item["source_kind"]), str(item["timestamp_utc"]), float(item["bio_score"] or 0.0))
            p_old = (_source_priority(prev["source_kind"]), str(prev["timestamp_utc"]), float(prev["bio_score"] or 0.0))
            if p_new > p_old:
                deduped_sem[key] = item

    sem_list = sorted(
        deduped_sem.values(),
        key=lambda d: (-float(d["bio_score"] or 0.0), -float(d["cosine"] or 0.0), str(d["source_id"])),
    )

    # 8. Incomparable-scale hybrid fusion: RRF + reserved exact-phrase tier (never upgrades told -> read!).
    if use_lexical:
        rrf_scores: dict[str, float] = {}
        by_key: dict[str, dict[str, Any]] = {}
        for s_rank, s_item in enumerate(sem_list, start=1):
            k = _canonical_dedupe_key(s_item)
            by_key[k] = dict(s_item)
            rrf_scores[k] = rrf_scores.get(k, 0.0) + (1.0 / (_RRF_K + s_rank))

        for l_rank, lex in enumerate(lexical_arm_results, start=1):
            k = _canonical_dedupe_key(lex)
            rrf_scores[k] = rrf_scores.get(k, 0.0) + (1.0 / (_RRF_K + l_rank))
            if k in by_key:
                merged = by_key[k]
                merged["match_arm"] = "hybrid"
                merged["lexical_match_type"] = lex.get("lexical_match_type", "token_fallback")
                merged["provenance"] = _strict_provenance_merge(
                    merged.get("provenance", "read"), lex.get("provenance", "read")
                )
            else:
                by_key[k] = dict(lex)

        for k, item in by_key.items():
            item["final_score"] = round(rrf_scores.get(k, 0.0), 5)

        def _hybrid_sort_key(d: dict[str, Any]) -> tuple[int, float, float]:
            # Reserved tier: hybrid exact-phrase (2), lexical exact-phrase (1), everything else (0) by RRF.
            is_exact = d.get("lexical_match_type") == "exact_phrase"
            tier_rank = (2 if d.get("match_arm") == "hybrid" else 1) if is_exact else 0
            return (tier_rank, float(d.get("final_score") or 0.0), float(d.get("bio_score") or 0.0))

        combined = sorted(by_key.values(), key=_hybrid_sort_key, reverse=True)
    else:
        combined = sem_list

    # 9. Apply limit & total excerpt character budget (preserving full status & provenance headroom).
    final_results: list[dict[str, Any]] = []
    used_chars = 0
    for item in combined[:eff_limit]:
        ex = str(item.get("excerpt") or "")
        if final_results and (used_chars + len(ex)) > _MAX_TOTAL_EXCERPT_CHARS:
            break
        used_chars += len(ex)
        out_item = dict(item)
        out_item["rank"] = len(final_results) + 1
        final_results.append(out_item)

    from companion.memory.omission import OmissionReceipt, render_omission_line

    omitted_by_limit = max(0, len(combined) - eff_limit)
    omitted_by_char_budget = max(0, min(len(combined), eff_limit) - len(final_results))
    excerpts_trimmed_count = sum(
        1 for it in final_results if str(it.get("source_id") or "") in trimmed_excerpt_ids
    )
    om_reasons: list[str] = []
    if omitted_by_limit > 0:
        om_reasons.append("result_limit")
    if omitted_by_char_budget > 0:
        om_reasons.append("total_excerpt_char_budget")
    if excerpts_trimmed_count > 0:
        om_reasons.append("per_excerpt_char_cap")
    search_omission = OmissionReceipt(
        surface="associative_search",
        items_total=len(combined),
        items_kept=len(final_results),
        items_omitted=omitted_by_limit + omitted_by_char_budget,
        fields_trimmed_count=excerpts_trimmed_count,
        budget_chars=_MAX_TOTAL_EXCERPT_CHARS,
        used_chars=used_chars,
        max_items_bound=eff_limit,
        per_field_char_bound=_MAX_EXCERPT_CHARS,
        trimmed_reasons=tuple(om_reasons),
        provenance_preserved=True,
        bounds={
            "omitted_by_limit": omitted_by_limit,
            "omitted_by_char_budget": omitted_by_char_budget,
        },
    )
    search_omission_line = render_omission_line(search_omission)

    if final_results:
        final_state = "ok"
        final_reason = "results_found"
    else:
        near_miss_floor = max(_NEAR_MISS_MIN_COSINE, eff_min_cos - _NEAR_MISS_BAND)
        if below_cosine_count > 0 and max_cosine_seen >= near_miss_floor:
            final_state = "ok"
            final_reason = "below_cosine_threshold"
        else:
            final_state = "ok"
            final_reason = "no_relevant_memory"

    arms_summary = (
        {
            "semantic": {
                "state": "ok",
                "eligible_candidate_count": compatible_count,
                "returned_count": sum(1 for r in final_results if r["match_arm"] in ("semantic", "hybrid")),
                "below_cosine_count": below_cosine_count,
                "embed_cache_hit": embed_cache_hit,
            },
            "lexical": lexical_arm_info,
        }
        if use_lexical
        else None
    )

    return _finish(
        state=final_state,
        reason=final_reason,
        emb_status="ok",
        idx_status=scan["index_state"],
        searched_scopes=eff_scopes,
        eligible_candidate_count=compatible_count,
        results=final_results,
        extra_status={
            **extra_meta,
            "below_cosine_count": below_cosine_count,
            "total_eligible_matches": len(combined),
            "omission": search_omission.to_dict(),
            **({"omission_line": search_omission_line} if search_omission_line else {}),
            "embed_cache_hit": embed_cache_hit,
        },
        arms=arms_summary,
    )


# ---------------------------------------------------------------------------
# Tool Schemas & Factories (Home Waking Chat)
# ---------------------------------------------------------------------------

ASSOCIATIVE_MEMORY_STATUS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "associative_memory_status",
    "description": (
        "Read-only status check of your own associative/semantic memory system. "
        "Readable on any quiet turn (even when recall is off/shadow, embeddings are down, "
        "or the index is empty). Reports effective recall mode (`off`/`shadow`/`active`), "
        "config provenance, config_revision & last mode change, embeddings health, "
        "visible index counts/freshness, thresholds, and metadata-only last pre-turn recall "
        "summary (withheld in shadow mode). Zero content, zero diary/secrets."
    ),
    "parameters": {
        "type": "object",
        "properties": {},
    },
}

SEARCH_ASSOCIATIVE_MEMORY_TOOL_SCHEMA: dict[str, Any] = {
    "name": "search_associative_memory",
    "description": (
        "Deliberate, read-only semantic/associative memory search where YOU choose the query "
        "by meaning (unlike `search_archive`, which is lexical phrase search). Searches your own "
        "visible STM turns, LTM pointers, and mistakes behind the SQL visibility wall without "
        "mutating LTP, retention, or recall mode. Set `include_lexical_archive=true` for hybrid "
        "semantic + exact-phrase lexical search (RRF + exact-phrase tier). Returns provenance, "
        "match_arm, separate cosine/bio_score/final_score, and enumerated empty-result reasons."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Natural-language semantic query describing the meaning you want to find.",
            },
            "scopes": {
                "type": "array",
                "items": {"type": "string", "enum": ["stm", "ltm", "mistakes"]},
                "description": "Optional subset of scopes to search (defaults to all visible scopes).",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum results to return (clamped by config max_limit).",
            },
            "min_cosine": {
                "type": "number",
                "description": "Optional minimum cosine threshold (cannot drop below model/config floor).",
            },
            "include_lexical_archive": {
                "type": "boolean",
                "description": "If true, runs lexical archive search concurrently and merges overlaps as `hybrid`.",
            },
        },
        "required": ["query"],
    },
}


def make_associative_status_tool_handler(
    *,
    speaker: SpeakerIdentity,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
    models_cfg: ModelsConfig | None = None,
    embedding_client: EmbeddingClient | None = None,
    vectors_db_path: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    changelog_path: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handle(_args: dict[str, Any]) -> dict[str, Any]:
        return get_associative_memory_status(
            speaker=speaker,
            companion_cfg=companion_cfg,
            companion_cfg_path=companion_cfg_path,
            models_cfg=models_cfg,
            embedding_client=embedding_client,
            vectors_db_path=vectors_db_path,
            turns_db_path=turns_db_path,
            changelog_path=changelog_path,
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            now_utc=now_fn() if now_fn is not None else None,
            surface="home",
        )

    return _handle


def make_search_associative_memory_tool_handler(
    *,
    speaker: SpeakerIdentity,
    companion_cfg: CompanionSettings | None = None,
    companion_cfg_path: str | Path | None = None,
    models_cfg: ModelsConfig | None = None,
    embedding_client: EmbeddingClient | None = None,
    vectors_db_path: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handle(args: dict[str, Any]) -> dict[str, Any]:
        return search_associative_memory(
            query=str(args.get("query") or ""),
            speaker=speaker,
            scopes=args.get("scopes"),
            limit=args.get("limit"),
            min_cosine=args.get("min_cosine"),
            include_lexical_archive=args.get("include_lexical_archive"),
            companion_cfg=companion_cfg,
            companion_cfg_path=companion_cfg_path,
            models_cfg=models_cfg,
            embedding_client=embedding_client,
            vectors_db_path=vectors_db_path,
            turns_db_path=turns_db_path,
            archive_dir=archive_dir,
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            now_utc=now_fn() if now_fn is not None else None,
            surface="home",
        )

    return _handle
