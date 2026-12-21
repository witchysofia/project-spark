"""Stage 4 v1 — Compaction-as-Map & Continuity Repair (`companion/memory/continuity_map.py`).

Descriptive Boundary & Production Wiring Status:
    A continuity map or eviction receipt is strictly a **navigational pointer layer** over
    intact primary records (`turns.sqlite`, allowed Tier 2 files, Stage 1–3 receipts). It
    NEVER replaces the underlying record, NEVER fabricates or guesses dropped topics, and
    NEVER paraphrases commitments/refusals/positions.

    - **Live production callers (`companion/engine/turn_loop.py`):**
      `record_eviction_receipt`, `list_eviction_receipts`,
      `resolve_eviction_receipt_with_corrections`, `should_deliver_eviction_receipt`,
      `render_eviction_map_line`, `record_eviction_delivery`, `record_compaction_telemetry`.
    - **Descriptive / library-and-test-only primitives (awaiting future resident opt-in wiring):**
      `build_pointer_row`, `build_verified_quote_row`, `verify_quote_row_against_store`,
      `build_continuity_map`, `verify_continuity_map_quotes`, `render_continuity_map_generated_notes`,
      `append_continuity_correction`, `revert_continuity_correction`, `acknowledge_eviction_receipt`.
      No resident-facing tool is mounted by default (`active_tools` remains exact 54).

Design Invariants (Azoth, Morgana & Sofia Stage 4 v1 Rulings):
- **Pointer-only default rows:** Default map rows carry only deterministic IDs, source refs
  (`turn`, `file`, `receipt`, `thread`, `position`, `claim`), timestamps, kinds, and counts.
- **Verbatim quotes ONLY where wording is content:** `build_verified_quote_row(...)` permits
  verbatim text ONLY for `commitment | refusal | position`, verifies exact substring match
  against the stored turn in `turns.sqlite` at write time (recording `quote_sha256` and
  `source_turn_sha256`), marks `is_quote=True`, and refuses paraphrases loudly.
- **Generated prose outside provenance:** Deterministic map structure lives strictly in
  IDs/counts/hashes (`provenance`). Any generated prose MUST sit in top-level
  `generated_notes` explicitly labelled `generated: True, outside_provenance: True`.
- **Durable archived eviction receipts (`data/stats/continuity_maps/evict_*.json`):**
  Written atomically with pre-write hash + Stage 1 post-write SHA-256 verification and
  verified rollback on failure. Derived ages, spans, live-registry recovery tools, and
  `source_gone` sentinel (after TTL or missing source) are recomputed on read.
  `topics_status` is explicitly `"unknown"` (never empty/null) unless pre-existing metadata
  tags already existed at eviction time.
- **Block 3 delivery + machine telemetry (`compaction_telemetry.jsonl`):**
  Emits `<eviction_map ... />` ONLY when compaction/eviction occurred (zero tokens otherwise)
  and logs `compaction:none` vs `compaction:delivered` vs `compaction:render_failed` so
  nothing-to-compact is never indistinguishable from a render failure.
- **Append-only corrections & verified revert:**
  Corrections (`corr_*.json`) never mutate original receipts; `contested` flag is rendered
  side-by-side; `"unknown"` may be overwritten ONLY by a verified answer; revert enforces
  owner authority (`resident` owns resident record; `primary_human` owns Sofia's own words)
  with Stage 1 verified restore.
- **Hard privacy code-path exclusion:**
  This module CANNOT open or reference `diary`, `letters`/`mailbox`, `confidences`,
  `credentials`, `cosmology`, `scratchpad`, `.env`, `secrets`, or `tokens` in map rows,
  summarizer inputs, or prompt egress.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import threading
import uuid
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from companion.guards.db import get_session, get_turn, open_turns_db
from companion.guards.write_verifier import (
    _atomic_write_bytes_direct,
    format_verification_failure_message,
    record_typed_write_failure,
    restore_backup_and_verify,
    snapshot_file_sha256_readonly,
    verify_written_file,
)
from companion.logging_store import log_companion_event
from companion.memory.stats import resolve_stats_dir

CONTINUITY_MAP_SCHEMA_VERSION = 1
CONTINUITY_MAPS_SUBDIR = "continuity_maps"
COMPACTION_TELEMETRY_FILENAME = "compaction_telemetry.jsonl"

DEFAULT_EVICTION_SOURCE_TTL_SECONDS: int = 30 * 86400  # 30 days
DEFAULT_MAX_UNACKED_DELIVERIES: int = 3  # Bounded Block 3 deliveries before stopping repeat

# Reuses Stage 1 omission vocabulary (`companion/engine/turn_loop.py::build_home_turn_omission_receipt`)
# plus explicit `unattributed` when neither stepped nor fit count is provided (never guesses).
VALID_EVICTION_REASONS: frozenset[str] = frozenset(
    {
        "stepped_history_window",
        "context_window_fit",
        "stepped_history_window+context_window_fit",
        "unattributed",
    }
)

VALID_POINTER_SOURCE_KINDS: frozenset[str] = frozenset(
    {
        "turn",
        "file",
        "receipt",
        "thread",
        "position",
        "claim",
    }
)

VALID_QUOTE_COMMITMENT_KINDS: frozenset[str] = frozenset(
    {
        "commitment",
        "refusal",
        "position",
    }
)

VALID_TOPICS_STATUSES: frozenset[str] = frozenset(
    {
        "unknown",
        "metadata_present",
        "verified_by_correction",
    }
)

VALID_CORRECTION_KINDS: frozenset[str] = frozenset(
    {
        "contest",
        "clarify",
        "verify_unknown",
        "revert",
    }
)

VALID_RECORD_OWNERS: frozenset[str] = frozenset(
    {
        "resident",
        "primary_human",
    }
)

VALID_COMPACTION_TELEMETRY_STATUSES: frozenset[str] = frozenset(
    {
        "compaction:none",
        "compaction:delivered",
        "compaction:render_failed",
    }
)

# Candidate recovery tools for evicted turns — ONLY advertised if present in live tool registry
# AND source is currently resolvable (never advertised when source_status == "source_gone").
CANDIDATE_EVICTION_RECOVERY_TOOLS: tuple[str, ...] = (
    "read_session_turns",
    "search_archive",
)

# Hard privacy exclusion: stores/paths that compaction routines MUST NEVER open, read,
# summarize, reference in map inputs, or emit in prompt egress.
FORBIDDEN_COMPACTION_STORE_TOKENS: frozenset[str] = frozenset(
    {
        "diary",
        "letters",
        "mailbox",
        "confidences",
        "confidence",
        "credentials",
        "credential",
        "cosmology",
        "scratchpad",
        ".env",
        "secrets",
        "secret",
        "tokens",
        "api_key",
        "password",
    }
)

_FORBIDDEN_PATH_RE = re.compile(
    r"(^|[/\\._:\-\"'=\s<>])("
    + "|".join(re.escape(tok) for tok in sorted(FORBIDDEN_COMPACTION_STORE_TOKENS))
    + r")($|[/\\._:\-\"'=\s<>])",
    re.IGNORECASE,
)
_RECEIPT_ID_RE = re.compile(r"^(evict|map|corr|revcorr)_[0-9]{8}T[0-9]{6}Z_[0-9a-f]{6}$")
_SAFE_TOKEN_RE = re.compile(r"[^a-zA-Z0-9_.:@T/+-]+")

_MAP_LOCK = threading.Lock()
_TELEMETRY_LOCK = threading.Lock()
_LAST_TELEMETRY_FAILURE: dict[str, Any] | None = None


def get_last_compaction_telemetry_error() -> dict[str, Any] | None:
    """Return the most recent compaction telemetry append failure (never silently swallowed)."""
    with _TELEMETRY_LOCK:
        return dict(_LAST_TELEMETRY_FAILURE) if _LAST_TELEMETRY_FAILURE is not None else None


def clear_last_compaction_telemetry_error() -> None:
    global _LAST_TELEMETRY_FAILURE
    with _TELEMETRY_LOCK:
        _LAST_TELEMETRY_FAILURE = None


def _now_dt(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def _iso(ts: dt.datetime) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_iso(raw: str) -> dt.datetime | None:
    txt = str(raw or "").strip()
    if not txt:
        return None
    try:
        parsed = dt.datetime.fromisoformat(txt.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=dt.timezone.utc)
        return parsed.astimezone(dt.timezone.utc)
    except ValueError:
        return None


def _clean_token(value: str, *, max_len: int = 64) -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", str(value or "").strip()).strip("_")
    return cleaned[:max_len]


def _sha256_bytes(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _continuity_maps_dir(stats_dir: str | Path | None = None) -> Path:
    return resolve_stats_dir(stats_dir) / CONTINUITY_MAPS_SUBDIR


def _safe_artifact_path(artifact_id: str, stats_dir: str | Path | None = None) -> Path:
    aid = str(artifact_id or "").strip()
    if not _RECEIPT_ID_RE.fullmatch(aid):
        raise ValueError(f"invalid continuity artifact_id: {aid!r}")
    base = _continuity_maps_dir(stats_dir).resolve()
    target = (base / f"{aid}.json").resolve()
    if target.parent != base:
        raise PermissionError(f"path traversal refused: {aid!r}")
    return target


# ---------------------------------------------------------------------------
# Hard Privacy Code-Path Exclusion (Input, Storage & Egress Guard)
# ---------------------------------------------------------------------------


def assert_compaction_source_allowed(source_label: str | Path) -> str:
    """Hard-refuse any forbidden private store (`diary`, `letters`/`mailbox`, `confidences`,
    `credentials`, `cosmology`, `scratchpad`, `.env`, `secrets`, `tokens`)."""
    raw = str(source_label or "").strip()
    if not raw:
        return ""
    if _FORBIDDEN_PATH_RE.search(raw):
        raise PermissionError(f"compaction_forbidden_store: {raw!r}")
    return raw


def sanitize_compaction_inputs(
    records: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], list[str]]:
    """Filter/reject forbidden store items BEFORE any compaction or map builder sees them.

    Returns `(allowed_records, excluded_store_labels)` and NEVER copies forbidden store bodies.
    """
    allowed: list[dict[str, Any]] = []
    excluded: list[str] = []
    for item in records:
        if not isinstance(item, Mapping):
            continue
        candidates = (
            str(item.get("source_path") or ""),
            str(item.get("store") or ""),
            str(item.get("block_name") or ""),
            str(item.get("source_kind") or ""),
        )
        blocked_hit = ""
        for cand in candidates:
            if cand and _FORBIDDEN_PATH_RE.search(cand):
                blocked_hit = _clean_token(cand, max_len=64)
                break
        if blocked_hit:
            excluded.append(blocked_hit)
            continue
        allowed.append(dict(item))
    return allowed, excluded


def assert_egress_safe(rendered_text: str) -> str:
    """Verify rendered prompt egress contains no forbidden store references or raw secret prefixes."""
    txt = str(rendered_text or "")
    for secret_prefix in ("sk-or-v1-", "AIzaSy", "AQ.Ab8RN", "Bearer "):
        if secret_prefix in txt:
            raise PermissionError("compaction_egress_secret_refused")
    if _FORBIDDEN_PATH_RE.search(txt):
        raise PermissionError("compaction_egress_forbidden_store_refused")
    return txt


# ---------------------------------------------------------------------------
# Stage 1 Verified Persistence Helper (Pre-Write Hash + Post-Write Verify + Rollback)
# ---------------------------------------------------------------------------


def _write_verified_continuity_json(
    path: Path,
    obj: dict[str, Any],
    *,
    operation: str,
    target_label: str,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Write JSON atomically with pre-write hash, Stage 1 independent SHA-256 verification,
    and verified backup rollback on mismatch."""
    ts_dt = _now_dt(now_utc)
    path.parent.mkdir(parents=True, exist_ok=True)
    before_sha = snapshot_file_sha256_readonly(path) or ""
    before_bytes: bytes | None = None
    if path.is_file():
        try:
            before_bytes = path.read_bytes()
        except OSError:
            before_bytes = None

    envelope = dict(obj)
    envelope["pre_write_sha256"] = before_sha
    payload_bytes = (
        json.dumps(envelope, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")

    _atomic_write_bytes_direct(path, payload_bytes)
    verification = verify_written_file(
        path,
        payload_bytes,
        target_label=target_label,
        before_sha256=before_sha or None,
        require_valid_json=True,
        now_utc=ts_dt,
    )
    if not verification.verified:
        rb = restore_backup_and_verify(
            target_path=path,
            backup_bytes=before_bytes,
            target_label=target_label,
            require_valid_json=True,
            now_utc=ts_dt,
        )
        record_typed_write_failure(
            engine="continuity_map",
            operation=operation,
            target_label=target_label,
            failure_class=verification.verdict,
            error_code=verification.error_code,
            expected_sha256=verification.expected_sha256,
            observed_sha256=verification.observed_sha256,
            rollback_receipt=rb,
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
        raise RuntimeError(format_verification_failure_message(verification, rb))

    return {
        "pre_write_sha256": before_sha,
        "post_write_sha256": verification.observed_sha256,
        "verification": verification.to_dict(),
    }


# ---------------------------------------------------------------------------
# Deterministic Pointer Rows & Verified Verbatim Quote Rows
# ---------------------------------------------------------------------------


def _sanitize_ref_map(raw: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for k, v in raw.items():
        ck = _clean_token(str(k), max_len=48)
        if not ck or v is None:
            continue
        if isinstance(v, bool):
            out[ck] = v
        elif isinstance(v, (int, float)):
            out[ck] = v
        elif isinstance(v, str):
            assert_compaction_source_allowed(v)
            out[ck] = _clean_token(v, max_len=128)
    return out


def _sanitize_counts_map(raw: Mapping[str, Any] | None) -> dict[str, int]:
    if not isinstance(raw, Mapping):
        return {}
    out: dict[str, int] = {}
    for k, v in raw.items():
        ck = _clean_token(str(k), max_len=48)
        if ck and v is not None:
            out[ck] = max(0, int(v))
    return out


def build_pointer_row(
    *,
    source_kind: str,
    source_ref: Mapping[str, Any],
    timestamp_utc: str | dt.datetime,
    counts: Mapping[str, int] | None = None,
    row_id: str = "",
) -> dict[str, Any]:
    """Build a pointer-only default continuity map row (IDs, refs, time, kind, counts — zero prose)."""
    sk = str(source_kind or "").strip()
    if sk not in VALID_POINTER_SOURCE_KINDS:
        raise ValueError(
            f"invalid source_kind {sk!r}; expected one of {sorted(VALID_POINTER_SOURCE_KINDS)}"
        )
    if not isinstance(source_ref, Mapping) or not source_ref:
        raise ValueError("source_ref must be a non-empty mapping of primary identifiers")
    clean_ref = _sanitize_ref_map(source_ref)
    if not clean_ref:
        raise ValueError("source_ref contained no valid identifiers after sanitization")
    ts_iso = _iso(_now_dt(timestamp_utc)) if isinstance(timestamp_utc, dt.datetime) else str(timestamp_utc).strip()
    clean_counts = _sanitize_counts_map(counts)
    rid = _clean_token(row_id, max_len=64) if row_id else f"ptr_{_sha256_text(json.dumps({'k': sk, 'r': clean_ref, 't': ts_iso}, sort_keys=True))[:12]}"
    return {
        "row_id": rid,
        "row_kind": "pointer",
        "is_quote": False,
        "source_kind": sk,
        "source_ref": clean_ref,
        "timestamp_utc": ts_iso,
        "counts": clean_counts,
        "provenance": {
            "deterministic": True,
            "source_kind": sk,
            "source_ref": clean_ref,
            "ref_sha256": _sha256_text(json.dumps(clean_ref, sort_keys=True)),
        },
    }


def build_verified_quote_row(
    *,
    commitment_kind: str,
    turn_id: str,
    quote_text: str,
    turns_db_path: str | Path | None = None,
    turns_con: Any = None,
    row_id: str = "",
) -> dict[str, Any]:
    """Build a verbatim quote row ONLY for commitments/refusals/positions where wording IS content.

    Hard invariants:
    - Verifies `turn_id` exists as a completed (`status='done'`) turn in `turns.sqlite`.
    - Verifies `quote_text` is an EXACT substring of the stored turn's content at write time.
    - Computes `quote_sha256` and `source_turn_sha256`.
    - Never paraphrases; refuses loudly if `quote_text` does not match verbatim.
    """
    ck = str(commitment_kind or "").strip()
    if ck not in VALID_QUOTE_COMMITMENT_KINDS:
        raise ValueError(
            f"verbatim quote allowed only for {sorted(VALID_QUOTE_COMMITMENT_KINDS)}, got {ck!r}"
        )
    tid = str(turn_id or "").strip()
    if not tid:
        raise ValueError("turn_id is required for a verified quote row")
    qtext = str(quote_text or "")
    if not qtext.strip():
        raise ValueError("quote_text must be non-empty")

    own_con = turns_con is None
    con = open_turns_db(turns_db_path) if own_con else turns_con
    try:
        row = get_turn(con, tid)
    finally:
        if own_con:
            con.close()

    if row is None or str(row.get("status") or "") != "done":
        raise ValueError(f"stored completed turn {tid!r} not found in turns.sqlite")

    stored_content = str(row.get("content") or "")
    if qtext not in stored_content:
        raise ValueError(
            f"quote_not_verbatim_substring_of_stored_turn: turn_id={tid!r} (never paraphrase)"
        )

    q_sha = _sha256_text(qtext)
    t_sha = _sha256_text(stored_content)
    ts_iso = str(row.get("created_at_utc") or "")
    sess_id = str(row.get("session_id") or "")
    role = str(row.get("role") or "")
    rid = _clean_token(row_id, max_len=64) if row_id else f"qte_{q_sha[:12]}"

    return {
        "row_id": rid,
        "row_kind": "quote",
        "is_quote": True,
        "quote_verified_at_write": True,
        "never_paraphrase": True,
        "commitment_kind": ck,
        "source_kind": "turn",
        "source_ref": {
            "turn_id": tid,
            "session_id": sess_id,
            "role": role,
        },
        "verbatim_text": qtext,
        "timestamp_utc": ts_iso,
        "counts": {"quote_chars": len(qtext), "turn_chars": len(stored_content)},
        "provenance": {
            "deterministic": True,
            "turn_id": tid,
            "session_id": sess_id,
            "quote_sha256": q_sha,
            "source_turn_sha256": t_sha,
            "verified_substring": True,
        },
    }


def verify_quote_row_against_store(
    row: Mapping[str, Any],
    *,
    turns_db_path: str | Path | None = None,
    turns_con: Any = None,
) -> dict[str, Any]:
    """Re-verify a quote row's verbatim substring & SHA-256 hashes against stored `turns.sqlite`.

    Descriptive/library primitive (called by `build_continuity_map` / `verify_continuity_map_quotes`
    when a turns DB/connection is supplied). Refuses silently stale, edited, or missing turns.
    """
    if str(row.get("row_kind") or "") != "quote" or not row.get("is_quote"):
        raise ValueError("verify_quote_row_against_store requires a quote row")
    prov = row.get("provenance") if isinstance(row.get("provenance"), Mapping) else {}
    sref = row.get("source_ref") if isinstance(row.get("source_ref"), Mapping) else {}
    tid = str(prov.get("turn_id") or sref.get("turn_id") or "").strip()
    qtext = str(row.get("verbatim_text") or "")
    expected_q_sha = str(prov.get("quote_sha256") or "").strip()
    expected_t_sha = str(prov.get("source_turn_sha256") or "").strip()
    if not tid or not qtext or not expected_q_sha or not expected_t_sha:
        raise ValueError("quote_recheck_failed: missing required turn_id/verbatim_text/hash fields")

    own_con = turns_con is None
    con = open_turns_db(turns_db_path) if own_con else turns_con
    try:
        stored = get_turn(con, tid)
    finally:
        if own_con:
            con.close()

    if stored is None or str(stored.get("status") or "") != "done":
        raise ValueError(f"quote_recheck_failed: stored completed turn {tid!r} missing")
    stored_content = str(stored.get("content") or "")
    obs_q_sha = _sha256_text(qtext)
    obs_t_sha = _sha256_text(stored_content)
    if obs_q_sha != expected_q_sha:
        raise ValueError(f"quote_recheck_failed: quote_sha256 mismatch for turn {tid!r}")
    if obs_t_sha != expected_t_sha:
        raise ValueError(f"quote_recheck_failed: source_turn_sha256 mismatch for turn {tid!r}")
    if qtext not in stored_content:
        raise ValueError(f"quote_recheck_failed: quote no longer substring of turn {tid!r}")

    return {
        "verified": True,
        "turn_id": tid,
        "quote_sha256": obs_q_sha,
        "source_turn_sha256": obs_t_sha,
    }


def build_continuity_map(
    *,
    session_id: str,
    rows: Sequence[Mapping[str, Any]],
    generated_prose: str = "",
    turns_db_path: str | Path | None = None,
    turns_con: Any = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Assemble a deterministic continuity map from verified pointer/quote rows.

    Descriptive/library primitive (no resident-facing tool mounted yet).
    - `provenance` contains strictly deterministic IDs, counts, and hashes (ZERO generated prose).
    - Optional `generated_prose` is egress-checked via `assert_egress_safe(...)` and placed
      strictly outside `provenance` in `generated_notes`.
    - When `turns_db_path` or `turns_con` is provided, EVERY quote row is rechecked against
      stored `turns.sqlite` substring + source SHA-256 before surfacing verbatim.
    """
    ts_dt = _now_dt(now_utc)
    clean_rows: list[dict[str, Any]] = []
    pointer_count = 0
    quote_count = 0
    has_store_for_recheck = turns_db_path is not None or turns_con is not None
    rechecked_quotes = 0
    for r in rows:
        rd = dict(r)
        rk = str(rd.get("row_kind") or "")
        if rk == "pointer":
            pointer_count += 1
        elif rk == "quote":
            if not rd.get("quote_verified_at_write"):
                raise ValueError("unverified quote row refused in continuity map")
            if has_store_for_recheck:
                verify_quote_row_against_store(
                    rd, turns_db_path=turns_db_path, turns_con=turns_con
                )
                rechecked_quotes += 1
            quote_count += 1
        else:
            raise ValueError(f"unsupported continuity map row_kind: {rk!r}")
        # Validate no forbidden store leaked into source_ref.
        sref = rd.get("source_ref")
        if isinstance(sref, Mapping):
            for v in sref.values():
                if isinstance(v, str):
                    assert_compaction_source_allowed(v)
        clean_rows.append(rd)

    clean_gen = str(generated_prose or "").strip()
    if clean_gen:
        assert_egress_safe(clean_gen)

    row_ids = [str(r["row_id"]) for r in clean_rows]
    rows_digest = _sha256_text(json.dumps(clean_rows, sort_keys=True, ensure_ascii=False))
    if quote_count == 0:
        recheck_status = "no_quotes"
    elif has_store_for_recheck:
        recheck_status = "verified_against_store"
    else:
        recheck_status = "not_run_no_turns_db"

    out: dict[str, Any] = {
        "schema_version": CONTINUITY_MAP_SCHEMA_VERSION,
        "map_role": "pointer_layer_over_intact_record",
        "session_id": _clean_token(session_id, max_len=64),
        "built_at_utc": _iso(ts_dt),
        "counts": {
            "total_rows": len(clean_rows),
            "pointer_rows": pointer_count,
            "verified_quote_rows": quote_count,
            "rechecked_quote_rows": rechecked_quotes,
        },
        "quote_recheck_at_build": recheck_status,
        "provenance": {
            "deterministic": True,
            "row_ids": row_ids,
            "rows_sha256": rows_digest,
            "contains_generated_prose": False,
        },
        "rows": clean_rows,
        "generated_notes": (
            {
                "generated": True,
                "outside_provenance": True,
                "egress_checked": True,
                "text": clean_gen,
            }
            if clean_gen
            else None
        ),
    }
    return out


def verify_continuity_map_quotes(
    cmap: Mapping[str, Any],
    *,
    turns_db_path: str | Path | None = None,
    turns_con: Any = None,
) -> dict[str, Any]:
    """Read-time recheck of every quote row in a continuity map against stored `turns.sqlite`."""
    rows = cmap.get("rows") if isinstance(cmap.get("rows"), Sequence) else ()
    checked = 0
    for r in rows:
        if isinstance(r, Mapping) and str(r.get("row_kind") or "") == "quote":
            verify_quote_row_against_store(
                r, turns_db_path=turns_db_path, turns_con=turns_con
            )
            checked += 1
    return {"verified": True, "quotes_verified": checked}


def render_continuity_map_generated_notes(cmap: Mapping[str, Any]) -> str:
    """Egress-check and render optional generated_notes outside provenance, or '' if absent."""
    gn = cmap.get("generated_notes")
    if not isinstance(gn, Mapping):
        return ""
    txt = str(gn.get("text") or "").strip()
    if not txt:
        return ""
    safe_txt = assert_egress_safe(txt)
    return f'<generated_map_notes generated="true" outside_provenance="true">{safe_txt}</generated_map_notes>'


# ---------------------------------------------------------------------------
# Durable Archived Eviction Receipts (Stage 1 Verified + Recomputed On Read)
# ---------------------------------------------------------------------------


def _resolve_eviction_reason(*, stepped_count: int, fit_count: int) -> str:
    if stepped_count > 0 and fit_count > 0:
        return "stepped_history_window+context_window_fit"
    if stepped_count > 0:
        return "stepped_history_window"
    if fit_count > 0:
        return "context_window_fit"
    return "unattributed"


def _intersect_live_recovery_tools(
    live_tool_names: Sequence[str] | frozenset[str] | set[str] | None,
    *,
    source_resolvable: bool,
) -> list[str]:
    if not source_resolvable:
        return []
    if live_tool_names is None:
        return []
    live_set = {str(t).strip() for t in live_tool_names if str(t).strip()}
    return [t for t in CANDIDATE_EVICTION_RECOVERY_TOOLS if t in live_set]


def _check_source_resolvable(
    *,
    session_id: str,
    first_dropped_turn_id: str,
    last_dropped_turn_id: str,
    recorded_dt: dt.datetime,
    now_dt: dt.datetime,
    ttl_seconds: int,
    turns_db_path: str | Path | None = None,
    turns_con: Any = None,
) -> tuple[bool, str]:
    """Check whether evicted source turns remain resolvable (TTL + optional turns.sqlite check)."""
    age_s = max(0, int((now_dt - recorded_dt).total_seconds()))
    if ttl_seconds >= 0 and age_s > int(ttl_seconds):
        return False, "source_gone"

    if turns_db_path is None and turns_con is None:
        return True, "resolvable"

    own_con = turns_con is None
    con = open_turns_db(turns_db_path) if own_con else turns_con
    try:
        if session_id and get_session(con, session_id) is None:
            return False, "source_gone"
        for tid in (first_dropped_turn_id, last_dropped_turn_id):
            if tid and get_turn(con, tid) is None:
                return False, "source_gone"
        return True, "resolvable"
    finally:
        if own_con:
            con.close()


def record_eviction_receipt(
    *,
    session_id: str,
    dropped_rows: Sequence[Mapping[str, Any]],
    stepped_evicted_count: int = 0,
    dropped_by_fit: int = 0,
    live_tool_names: Sequence[str] | frozenset[str] | set[str] | None = None,
    existing_metadata_topics: Sequence[str] | None = None,
    ttl_seconds: int = DEFAULT_EVICTION_SOURCE_TTL_SECONDS,
    turns_db_path: str | Path | None = None,
    turns_con: Any = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Write & independently verify a durable archived eviction receipt (`evict_*.json`).

    Strictly metadata-only: ZERO dropped message text, ZERO guessed topics!
    """
    ts_dt = _now_dt(now_utc)
    ts_iso = _iso(ts_dt)
    clean_sess = _clean_token(session_id, max_len=64)
    if not clean_sess:
        raise ValueError("session_id is required for eviction receipt")
    rows_list = [dict(r) for r in dropped_rows if isinstance(r, Mapping)]
    dropped_n = len(rows_list)
    if dropped_n <= 0:
        raise ValueError("record_eviction_receipt requires at least 1 dropped row")

    user_n = sum(1 for r in rows_list if str(r.get("role") or "").strip().lower() == "user")
    asst_n = sum(1 for r in rows_list if str(r.get("role") or "").strip().lower() == "assistant")
    any_user = user_n > 0

    first_tid = _clean_token(str(rows_list[0].get("turn_id") or ""), max_len=64)
    last_tid = _clean_token(str(rows_list[-1].get("turn_id") or ""), max_len=64)
    utc_start = str(rows_list[0].get("created_at_utc") or "").strip()
    utc_end = str(rows_list[-1].get("created_at_utc") or "").strip()

    ev_reason = _resolve_eviction_reason(
        stepped_count=max(0, int(stepped_evicted_count)),
        fit_count=max(0, int(dropped_by_fit)),
    )

    # Explicit topics_status: NEVER empty or null; topics populated ONLY if pre-existing metadata existed!
    clean_topics: list[str] = []
    if existing_metadata_topics:
        for t in existing_metadata_topics:
            raw_t = str(t or "").strip()
            if not raw_t:
                continue
            assert_compaction_source_allowed(raw_t)
            tok = _clean_token(raw_t, max_len=48)
            if tok and tok not in clean_topics:
                clean_topics.append(tok)
    if clean_topics:
        topics_status = "metadata_present"
    else:
        topics_status = "unknown"

    src_ok, src_status = _check_source_resolvable(
        session_id=clean_sess,
        first_dropped_turn_id=first_tid,
        last_dropped_turn_id=last_tid,
        recorded_dt=ts_dt,
        now_dt=ts_dt,
        ttl_seconds=ttl_seconds,
        turns_db_path=turns_db_path,
        turns_con=turns_con,
    )
    rec_tools = _intersect_live_recovery_tools(live_tool_names, source_resolvable=src_ok)

    rid = f"evict_{ts_dt.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    receipt: dict[str, Any] = {
        "schema_version": CONTINUITY_MAP_SCHEMA_VERSION,
        "receipt_id": rid,
        "receipt_kind": "eviction_receipt",
        "durable_archived": True,
        "session_id": clean_sess,
        "dropped_turns": dropped_n,
        "dropped_user_turns": user_n,
        "dropped_assistant_turns": asst_n,
        "any_user_turn_dropped": any_user,
        "eviction_reason": ev_reason,
        "first_dropped_turn_id": first_tid,
        "last_dropped_turn_id": last_tid,
        "dropped_utc_start": utc_start,
        "dropped_utc_end": utc_end,
        "topics_status": topics_status,
        "topics": clean_topics,
        "recovery_tools": rec_tools,
        "source_status": src_status,
        "ttl_seconds": int(ttl_seconds),
        "delivered_in_turn_ids": [],
        "acknowledged": False,
        "acknowledged_at_utc": "",
        "recorded_at_utc": ts_iso,
        "record_owner": "resident",
    }

    rpath = _safe_artifact_path(rid, stats_dir)
    with _MAP_LOCK:
        vinfo = _write_verified_continuity_json(
            rpath,
            receipt,
            operation="record_eviction_receipt",
            target_label=f"data/stats/{CONTINUITY_MAPS_SUBDIR}/{rid}.json",
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
    receipt["pre_write_sha256"] = vinfo["pre_write_sha256"]
    receipt["post_write_sha256"] = vinfo["post_write_sha256"]
    receipt["verification"] = vinfo["verification"]
    return _recompute_eviction_derived(
        receipt,
        now_utc=ts_dt,
        live_tool_names=live_tool_names,
        turns_db_path=turns_db_path,
        turns_con=turns_con,
    )


def _recompute_eviction_derived(
    receipt: Mapping[str, Any],
    *,
    now_utc: dt.datetime | None = None,
    live_tool_names: Sequence[str] | frozenset[str] | set[str] | None = None,
    turns_db_path: str | Path | None = None,
    turns_con: Any = None,
) -> dict[str, Any]:
    """Recompute derived ages, spans, source_gone TTL sentinel, and live recovery tools on read."""
    ts_dt = _now_dt(now_utc)
    out = dict(receipt)
    rec_dt = _parse_iso(str(out.get("recorded_at_utc") or "")) or ts_dt
    age_s = max(0, int((ts_dt - rec_dt).total_seconds()))
    start_dt = _parse_iso(str(out.get("dropped_utc_start") or ""))
    end_dt = _parse_iso(str(out.get("dropped_utc_end") or ""))
    span_s = max(0, int((end_dt - start_dt).total_seconds())) if (start_dt and end_dt) else 0

    ttl_s = int(out.get("ttl_seconds", DEFAULT_EVICTION_SOURCE_TTL_SECONDS))
    src_ok, src_status = _check_source_resolvable(
        session_id=str(out.get("session_id") or ""),
        first_dropped_turn_id=str(out.get("first_dropped_turn_id") or ""),
        last_dropped_turn_id=str(out.get("last_dropped_turn_id") or ""),
        recorded_dt=rec_dt,
        now_dt=ts_dt,
        ttl_seconds=ttl_s,
        turns_db_path=turns_db_path,
        turns_con=turns_con,
    )

    out["age_seconds"] = age_s
    out["span_seconds"] = span_s
    out["source_status"] = src_status
    if not src_ok:
        out["recovery_tools"] = []
    elif live_tool_names is not None:
        out["recovery_tools"] = _intersect_live_recovery_tools(
            live_tool_names, source_resolvable=True
        )
    # Never allow empty/null topics_status on read!
    if not str(out.get("topics_status") or "").strip():
        out["topics_status"] = "unknown"
    return out


def read_eviction_receipt(
    receipt_id: str,
    *,
    stats_dir: str | Path | None = None,
    live_tool_names: Sequence[str] | frozenset[str] | set[str] | None = None,
    turns_db_path: str | Path | None = None,
    turns_con: Any = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any] | None:
    rpath = _safe_artifact_path(receipt_id, stats_dir)
    if not rpath.is_file():
        return None
    raw = json.loads(rpath.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    return _recompute_eviction_derived(
        raw,
        now_utc=now_utc,
        live_tool_names=live_tool_names,
        turns_db_path=turns_db_path,
        turns_con=turns_con,
    )


def list_eviction_receipts(
    *,
    session_id: str | None = None,
    unacknowledged_only: bool = False,
    stats_dir: str | Path | None = None,
    live_tool_names: Sequence[str] | frozenset[str] | set[str] | None = None,
    turns_db_path: str | Path | None = None,
    turns_con: Any = None,
    now_utc: dt.datetime | None = None,
) -> list[dict[str, Any]]:
    mdir = _continuity_maps_dir(stats_dir)
    if not mdir.is_dir():
        return []
    ts_dt = _now_dt(now_utc)
    want_sess = _clean_token(session_id, max_len=64) if session_id else ""
    items: list[dict[str, Any]] = []
    for path in sorted(mdir.glob("evict_*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(raw, dict):
            continue
        if want_sess and str(raw.get("session_id") or "") != want_sess:
            continue
        if unacknowledged_only and bool(raw.get("acknowledged")):
            continue
        items.append(
            _recompute_eviction_derived(
                raw,
                now_utc=ts_dt,
                live_tool_names=live_tool_names,
                turns_db_path=turns_db_path,
                turns_con=turns_con,
            )
        )
    items.sort(key=lambda r: (str(r.get("recorded_at_utc") or ""), str(r.get("receipt_id") or "")))
    return items


def record_eviction_delivery(
    receipt_id: str,
    *,
    turn_id: str,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Record delivery of an eviction receipt in a specific turn_id (Stage 1 verified)."""
    ts_dt = _now_dt(now_utc)
    tid = _clean_token(turn_id, max_len=64)
    if not tid:
        raise ValueError("turn_id is required to record eviction delivery")
    rpath = _safe_artifact_path(receipt_id, stats_dir)
    with _MAP_LOCK:
        if not rpath.is_file():
            raise FileNotFoundError(f"eviction receipt {receipt_id!r} not found")
        rec = json.loads(rpath.read_text(encoding="utf-8"))
        delivered = list(rec.get("delivered_in_turn_ids") or [])
        if tid not in delivered:
            delivered.append(tid)
        rec["delivered_in_turn_ids"] = delivered[-20:]
        _write_verified_continuity_json(
            rpath,
            rec,
            operation="record_eviction_delivery",
            target_label=f"data/stats/{CONTINUITY_MAPS_SUBDIR}/{receipt_id}.json",
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
    return _recompute_eviction_derived(rec, now_utc=ts_dt)


def acknowledge_eviction_receipt(
    receipt_id: str,
    *,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Mark an eviction receipt acknowledged so it stops re-injecting in future session turns."""
    ts_dt = _now_dt(now_utc)
    rpath = _safe_artifact_path(receipt_id, stats_dir)
    with _MAP_LOCK:
        if not rpath.is_file():
            raise FileNotFoundError(f"eviction receipt {receipt_id!r} not found")
        rec = json.loads(rpath.read_text(encoding="utf-8"))
        rec["acknowledged"] = True
        rec["acknowledged_at_utc"] = _iso(ts_dt)
        _write_verified_continuity_json(
            rpath,
            rec,
            operation="acknowledge_eviction_receipt",
            target_label=f"data/stats/{CONTINUITY_MAPS_SUBDIR}/{receipt_id}.json",
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
    return _recompute_eviction_derived(rec, now_utc=ts_dt)


# ---------------------------------------------------------------------------
# Append-Only Corrections, Side-by-Side Contested Flags & Verified Revert
# ---------------------------------------------------------------------------


def append_continuity_correction(
    *,
    target_receipt_id: str,
    correction_kind: str,
    actor_role: str,
    record_owner: str = "resident",
    note_code: str = "",
    verified_topics: Sequence[str] | None = None,
    verified_source_turn_id: str = "",
    verified_source_path: str = "",
    verified_source_sha256: str = "",
    turns_db_path: str | Path | None = None,
    turns_con: Any = None,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Write an append-only continuity correction referencing an original receipt.

    - NEVER mutates the original eviction receipt.
    - `correction_kind="contest"` attaches a side-by-side `contested` flag on read.
    - `correction_kind="verify_unknown"` overwrites `topics_status="unknown"` ONLY when backed
      by a verified stored turn (`turns.sqlite`) or verified non-forbidden file SHA-256.
    """
    ts_dt = _now_dt(now_utc)
    ts_iso = _iso(ts_dt)
    ck = str(correction_kind or "").strip()
    if ck not in VALID_CORRECTION_KINDS or ck == "revert":
        raise ValueError(
            f"invalid correction_kind {ck!r}; use contest|clarify|verify_unknown (use revert_continuity_correction for revert)"
        )
    role = str(actor_role or "").strip()
    if role not in VALID_RECORD_OWNERS:
        raise ValueError(f"invalid actor_role {role!r}; expected resident|primary_human")
    owner = str(record_owner or "").strip()
    if owner not in VALID_RECORD_OWNERS:
        raise ValueError(f"invalid record_owner {owner!r}; expected resident|primary_human")

    target_path = _safe_artifact_path(target_receipt_id, stats_dir)
    if not target_path.is_file():
        raise FileNotFoundError(f"target receipt {target_receipt_id!r} not found")
    target_sha = snapshot_file_sha256_readonly(target_path) or ""

    verified_evidence: dict[str, Any] | None = None
    clean_vtopics: list[str] = []
    if ck == "verify_unknown":
        if not verified_topics:
            raise ValueError("unknown_overwrite_requires_verified_answer: missing verified_topics")
        for t in verified_topics:
            raw_t = str(t or "").strip()
            if raw_t:
                assert_compaction_source_allowed(raw_t)
                tok = _clean_token(raw_t, max_len=48)
                if tok and tok not in clean_vtopics:
                    clean_vtopics.append(tok)
        if not clean_vtopics:
            raise ValueError("unknown_overwrite_requires_verified_answer: empty sanitized topics")

        if verified_source_turn_id:
            own_con = turns_con is None
            con = open_turns_db(turns_db_path) if own_con else turns_con
            try:
                trow = get_turn(con, verified_source_turn_id)
            finally:
                if own_con:
                    con.close()
            if trow is None or str(trow.get("status") or "") != "done":
                raise ValueError(
                    f"unknown_overwrite_requires_verified_answer: turn_id {verified_source_turn_id!r} not found"
                )
            verified_evidence = {
                "verification_kind": "stored_turn",
                "turn_id": str(trow["turn_id"]),
                "turn_sha256": _sha256_text(str(trow.get("content") or "")),
            }
        elif verified_source_path and verified_source_sha256:
            assert_compaction_source_allowed(verified_source_path)
            actual_sha = snapshot_file_sha256_readonly(Path(verified_source_path))
            if not actual_sha or actual_sha != str(verified_source_sha256).strip().lower():
                raise ValueError(
                    "unknown_overwrite_requires_verified_answer: file sha256 mismatch"
                )
            verified_evidence = {
                "verification_kind": "verified_file_sha256",
                "source_path": _clean_token(str(verified_source_path), max_len=128),
                "sha256": actual_sha,
            }
        else:
            raise ValueError(
                "unknown_overwrite_requires_verified_answer: provide verified_source_turn_id or verified_source_path+sha256"
            )

    cid = f"corr_{ts_dt.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    corr: dict[str, Any] = {
        "schema_version": CONTINUITY_MAP_SCHEMA_VERSION,
        "correction_id": cid,
        "correction_kind": ck,
        "target_receipt_id": target_receipt_id,
        "target_receipt_sha256": target_sha,
        "actor_role": role,
        "record_owner": owner,
        "note_code": _clean_token(note_code, max_len=64),
        "verified_topics": clean_vtopics,
        "verified_evidence": verified_evidence,
        "created_at_utc": ts_iso,
    }
    cpath = _safe_artifact_path(cid, stats_dir)
    with _MAP_LOCK:
        vinfo = _write_verified_continuity_json(
            cpath,
            corr,
            operation="append_continuity_correction",
            target_label=f"data/stats/{CONTINUITY_MAPS_SUBDIR}/{cid}.json",
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
    corr["pre_write_sha256"] = vinfo["pre_write_sha256"]
    corr["post_write_sha256"] = vinfo["post_write_sha256"]
    corr["verification"] = vinfo["verification"]
    return corr


def revert_continuity_correction(
    correction_id: str,
    *,
    actor_role: str,
    reason_code: str = "",
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Revert a continuity correction with strict owner-authority enforcement & Stage 1 verification.

    Authority:
    - `actor_role == "resident"` may revert ONLY corrections where `record_owner == "resident"`.
    - `actor_role == "primary_human"` (Sofia) may revert ONLY corrections where
      `record_owner == "primary_human"` (her own words).
    """
    ts_dt = _now_dt(now_utc)
    ts_iso = _iso(ts_dt)
    role = str(actor_role or "").strip()
    if role not in VALID_RECORD_OWNERS:
        raise ValueError(f"invalid actor_role {role!r}; expected resident|primary_human")

    cpath = _safe_artifact_path(correction_id, stats_dir)
    if not cpath.is_file():
        raise FileNotFoundError(f"correction {correction_id!r} not found")
    orig_corr = json.loads(cpath.read_text(encoding="utf-8"))
    owner = str(orig_corr.get("record_owner") or "resident")
    if role != owner:
        raise PermissionError(
            f"revert_authority_refused: actor_role={role!r} cannot revert record_owner={owner!r}"
        )

    # Verify original target receipt integrity AND compare current SHA-256 to stored
    # `target_receipt_sha256` from the correction record; refuse mismatch loudly!
    target_id = str(orig_corr.get("target_receipt_id") or "")
    expected_target_sha = str(orig_corr.get("target_receipt_sha256") or "").strip()
    target_path = _safe_artifact_path(target_id, stats_dir)
    if not target_path.is_file():
        raise FileNotFoundError(f"target receipt {target_id!r} missing on disk")
    target_bytes = target_path.read_bytes()
    restore_check = verify_written_file(
        target_path,
        target_bytes,
        target_label=f"data/stats/{CONTINUITY_MAPS_SUBDIR}/{target_id}.json",
        require_valid_json=True,
        now_utc=ts_dt,
    )
    if not restore_check.verified:
        raise RuntimeError(f"target_receipt_integrity_failed: {restore_check.verdict}")
    if not expected_target_sha or restore_check.observed_sha256 != expected_target_sha:
        raise RuntimeError(
            f"revert_target_sha256_mismatch: expected={expected_target_sha!r} "
            f"observed={restore_check.observed_sha256!r}"
        )

    rid = f"revcorr_{ts_dt.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    rev_rec: dict[str, Any] = {
        "schema_version": CONTINUITY_MAP_SCHEMA_VERSION,
        "correction_id": rid,
        "correction_kind": "revert",
        "reverts_correction_id": correction_id,
        "target_receipt_id": target_id,
        "actor_role": role,
        "record_owner": owner,
        "reason_code": _clean_token(reason_code, max_len=64) or "owner_revert",
        "restored_target_sha256": restore_check.observed_sha256,
        "restore_verification": restore_check.to_dict(),
        "created_at_utc": ts_iso,
    }
    rpath = _safe_artifact_path(rid, stats_dir)
    with _MAP_LOCK:
        vinfo = _write_verified_continuity_json(
            rpath,
            rev_rec,
            operation="revert_continuity_correction",
            target_label=f"data/stats/{CONTINUITY_MAPS_SUBDIR}/{rid}.json",
            stats_dir=stats_dir,
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
    rev_rec["pre_write_sha256"] = vinfo["pre_write_sha256"]
    rev_rec["post_write_sha256"] = vinfo["post_write_sha256"]
    rev_rec["verification"] = vinfo["verification"]
    return rev_rec


def read_continuity_corrections(
    *,
    target_receipt_id: str | None = None,
    stats_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Read all append-only corrections & reverts, separating active vs reverted cleanly."""
    mdir = _continuity_maps_dir(stats_dir)
    if not mdir.is_dir():
        return {
            "active_corrections": [],
            "reverted_corrections": [],
            "revert_receipts": [],
            "contested": False,
        }

    reverts: list[dict[str, Any]] = []
    reverted_ids: set[str] = set()
    for path in sorted(mdir.glob("revcorr_*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            continue
        if target_receipt_id and str(rec.get("target_receipt_id") or "") != target_receipt_id:
            continue
        reverts.append(rec)
        rcid = str(rec.get("reverts_correction_id") or "")
        if rcid:
            reverted_ids.add(rcid)

    active: list[dict[str, Any]] = []
    reverted_list: list[dict[str, Any]] = []
    for path in sorted(mdir.glob("corr_*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            continue
        if target_receipt_id and str(rec.get("target_receipt_id") or "") != target_receipt_id:
            continue
        cid = str(rec.get("correction_id") or "")
        if cid in reverted_ids:
            reverted_list.append({**rec, "reverted": True})
        else:
            active.append({**rec, "reverted": False})

    contested = any(str(c.get("correction_kind") or "") == "contest" for c in active)
    return {
        "active_corrections": active,
        "reverted_corrections": reverted_list,
        "revert_receipts": reverts,
        "contested": contested,
    }


def resolve_eviction_receipt_with_corrections(
    receipt_id: str,
    *,
    stats_dir: str | Path | None = None,
    live_tool_names: Sequence[str] | frozenset[str] | set[str] | None = None,
    turns_db_path: str | Path | None = None,
    turns_con: Any = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any] | None:
    """Resolve an intact eviction receipt side-by-side with active/reverted corrections."""
    base = read_eviction_receipt(
        receipt_id,
        stats_dir=stats_dir,
        live_tool_names=live_tool_names,
        turns_db_path=turns_db_path,
        turns_con=turns_con,
        now_utc=now_utc,
    )
    if base is None:
        return None
    corrs = read_continuity_corrections(target_receipt_id=receipt_id, stats_dir=stats_dir)
    resolved = dict(base)
    resolved["original_topics_status"] = base["topics_status"]
    resolved["original_topics"] = list(base.get("topics") or [])
    resolved["contested"] = bool(corrs["contested"])
    resolved["active_corrections"] = corrs["active_corrections"]
    resolved["reverted_corrections"] = corrs["reverted_corrections"]
    resolved["revert_receipts"] = corrs["revert_receipts"]

    # Apply latest active `verify_unknown` ONLY if its verified_evidence is present.
    verified_overrides = [
        c
        for c in corrs["active_corrections"]
        if c.get("correction_kind") == "verify_unknown"
        and isinstance(c.get("verified_evidence"), dict)
        and c.get("verified_topics")
    ]
    if verified_overrides:
        latest = verified_overrides[-1]
        resolved["topics_status"] = "verified_by_correction"
        resolved["topics"] = list(latest["verified_topics"])
        resolved["topics_verified_by_correction_id"] = str(latest["correction_id"])
    return resolved


# ---------------------------------------------------------------------------
# Block 3 Metadata Line Rendering & Machine Telemetry (`compaction:none` vs failure)
# ---------------------------------------------------------------------------


def should_deliver_eviction_receipt(
    receipt: Mapping[str, Any] | None,
    *,
    max_unacked_deliveries: int = DEFAULT_MAX_UNACKED_DELIVERIES,
    fresh_eviction_this_turn: bool = False,
) -> tuple[bool, str]:
    """Decide whether an eviction receipt should render in Block 3 so unacknowledged receipts
    do not repeat forever while fresh evictions and explicit acknowledgements work cleanly."""
    if not isinstance(receipt, Mapping) or int(receipt.get("dropped_turns") or 0) <= 0:
        return False, "no_dropped_turns"
    if bool(receipt.get("acknowledged")):
        return False, "acknowledged"
    delivered_n = len(list(receipt.get("delivered_in_turn_ids") or []))
    cap = max(1, int(max_unacked_deliveries))
    if fresh_eviction_this_turn:
        return True, "fresh_eviction"
    if delivered_n >= cap:
        return False, "delivery_cap_reached"
    return True, "unacknowledged_within_delivery_cap"


def render_eviction_map_line(
    receipt: Mapping[str, Any] | None,
    *,
    contested: bool = False,
) -> str:
    """Render compact Block 3 metadata-only `<eviction_map ... />` line, or '' when no compaction occurred.

    Zero tokens when no compaction occurred; zero dropped prose; zero forbidden store references.
    """
    if not isinstance(receipt, Mapping) or int(receipt.get("dropped_turns") or 0) <= 0:
        return ""
    topics_status = str(receipt.get("topics_status") or "unknown").strip() or "unknown"
    src_status = str(receipt.get("source_status") or "resolvable").strip()
    rec_tools = list(receipt.get("recovery_tools") or []) if src_status == "resolvable" else []
    tools_str = ",".join(rec_tools) if rec_tools else "none"
    attrs = [
        f'receipt_id="{_clean_token(str(receipt.get("receipt_id") or ""), max_len=64)}"',
        f'session_id="{_clean_token(str(receipt.get("session_id") or ""), max_len=64)}"',
        f'dropped_turns="{int(receipt.get("dropped_turns") or 0)}"',
        f'user_dropped="{int(receipt.get("dropped_user_turns") or 0)}"',
        f'assistant_dropped="{int(receipt.get("dropped_assistant_turns") or 0)}"',
        f'any_user_turn_dropped="{"true" if receipt.get("any_user_turn_dropped") else "false"}"',
        f'eviction_reason="{_clean_token(str(receipt.get("eviction_reason") or "unattributed"), max_len=64)}"',
        f'first_turn_id="{_clean_token(str(receipt.get("first_dropped_turn_id") or ""), max_len=64)}"',
        f'last_turn_id="{_clean_token(str(receipt.get("last_dropped_turn_id") or ""), max_len=64)}"',
        f'utc_start="{_clean_token(str(receipt.get("dropped_utc_start") or ""), max_len=40)}"',
        f'utc_end="{_clean_token(str(receipt.get("dropped_utc_end") or ""), max_len=40)}"',
        f'topics_status="{_clean_token(topics_status, max_len=32)}"',
        f'source_status="{_clean_token(src_status, max_len=24)}"',
        f'recovery_tools="{tools_str}"',
    ]
    if topics_status != "unknown" and receipt.get("topics"):
        t_clean = ",".join(_clean_token(str(x), max_len=32) for x in receipt["topics"][:8] if x)
        if t_clean:
            attrs.append(f'topics="{t_clean}"')
    if contested or receipt.get("contested"):
        attrs.append('contested="true"')
    line = f"<eviction_map {' '.join(attrs)} />"
    return assert_egress_safe(line)


def record_compaction_telemetry(
    *,
    status: str,
    session_id: str,
    turn_id: str,
    receipt_ids: Sequence[str] = (),
    dropped_turns: int = 0,
    error_code: str = "",
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append metadata-only compaction delivery telemetry distinguishing `compaction:none`,
    `compaction:delivered`, and `compaction:render_failed`.

    Append failures are NEVER silently swallowed: they set `telemetry_written=False`,
    `telemetry_error_code`, update `get_last_compaction_telemetry_error()`, and log a typed error.
    """
    global _LAST_TELEMETRY_FAILURE
    st = str(status or "").strip()
    if st not in VALID_COMPACTION_TELEMETRY_STATUSES:
        raise ValueError(
            f"invalid compaction telemetry status {st!r}; expected {sorted(VALID_COMPACTION_TELEMETRY_STATUSES)}"
        )
    ts_dt = _now_dt(now_utc)
    rec: dict[str, Any] = {
        "timestamp_utc": _iso(ts_dt),
        "status": st,
        "session_id": _clean_token(session_id, max_len=64),
        "turn_id": _clean_token(turn_id, max_len=64),
        "receipt_ids": [_clean_token(str(x), max_len=64) for x in receipt_ids if x],
        "dropped_turns": max(0, int(dropped_turns or 0)),
        "error_code": _clean_token(error_code, max_len=64),
        "telemetry_written": True,
        "telemetry_error_code": "",
    }
    try:
        sdir = resolve_stats_dir(stats_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        tpath = sdir / COMPACTION_TELEMETRY_FILENAME
        line = json.dumps(rec, sort_keys=True, ensure_ascii=False) + "\n"
        with _TELEMETRY_LOCK:
            with tpath.open("a", encoding="utf-8") as fh:
                fh.write(line)
    except OSError as exc:
        err_code = f"telemetry_append_failed:{type(exc).__name__}"
        rec["telemetry_written"] = False
        rec["telemetry_error_code"] = err_code
        with _TELEMETRY_LOCK:
            _LAST_TELEMETRY_FAILURE = {
                "timestamp_utc": rec["timestamp_utc"],
                "session_id": rec["session_id"],
                "turn_id": rec["turn_id"],
                "status": st,
                "telemetry_error_code": err_code,
            }
        try:
            log_companion_event(
                category="continuity_map",
                level="error",
                message=f"[{rec['turn_id']}] Compaction telemetry append failed ({err_code})",
                detail=rec,
                logs_dir=logs_dir,
                now_utc=ts_dt,
            )
        except Exception:
            pass
    if st == "compaction:render_failed":
        try:
            log_companion_event(
                category="continuity_map",
                level="error",
                message=f"[{rec['turn_id']}] Compaction eviction map render failed ({rec['error_code']})",
                detail=rec,
                logs_dir=logs_dir,
                now_utc=ts_dt,
            )
        except Exception:
            pass
    return rec
