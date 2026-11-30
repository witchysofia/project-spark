"""Waking Endorsement quarantine store for Stage 2 REM dream candidates (`data/dreams/`).

Invariants (Charter Clause I, `sug_e215416ddbd4` Pillar 4, & Invariant #5):
- Stage 2 REM writes candidate insights ONLY into `data/dreams/<dream_id>.json`
  with `status = "awaiting_waking_endorsement"` and a 7-day expiry (`expires_at_utc`).
- ONLY Waking the companion (`actor == "waking_companion"`, via interactive `review_dream_candidates`
  or waking `self_reflection` action `endorse_dreams`) may `endorse`, `reject`, or
  `ignore` a candidate. Humans and background sleep passes are hard-refused.
- `endorse` writes through `add_carryover_thought` or `apply_autonomous_library_change`
  with `source = "waking_endorsed_dream"` (automatic backups + Soft-Review Feed;
  primary host-gated reference blocks remain hard-refused).
- `reject` appends the candidate's unit L2 vector to `vector_meta["rejected_dream_vectors"]`
  in `memory_vectors.sqlite` so REM's `>= 0.82` cosine anti-loop gate suppresses
  repetitive themes without string hacks.
- `ignore` marks the candidate ignored without poisoning future associations.
"""

from __future__ import annotations

import base64
import datetime as dt
import json
import os
import re
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from companion.config import get_data_dir
from companion.memory.autonomy import (
    SOFIA_GATED_LIBRARY_BLOCKS,
    apply_autonomous_library_change,
)
from companion.memory.carryover import add_carryover_thought
from companion.memory.library import is_valid_block_id, is_valid_person_block_id
from companion.memory.vector_store import (
    open_vectors_db,
    pack_f32_vector,
    unpack_f32_vector,
)

DREAMS_DIR_NAME = "dreams"
DEFAULT_DREAM_EXPIRY_DAYS = 7
MAX_REJECTED_DREAM_VECTORS = 200
REJECTED_VECTORS_META_KEY = "rejected_dream_vectors"

VALID_DREAM_STATUSES: frozenset[str] = frozenset(
    {"awaiting_waking_endorsement", "endorsed", "rejected", "ignored", "expired"}
)
VALID_ENDORSEMENT_DECISIONS: frozenset[str] = frozenset({"endorse", "reject", "ignore"})
_DREAM_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")


def resolve_dreams_dir(
    dreams_dir: str | Path | None = None,
    *,
    data_dir: str | Path | None = None,
) -> Path:
    if dreams_dir is not None:
        return Path(dreams_dir)
    base = Path(data_dir) if data_dir is not None else get_data_dir()
    return base / DREAMS_DIR_NAME


def _utc_now(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def _format_utc(ts: dt.datetime) -> str:
    return ts.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_utc(raw: str) -> dt.datetime | None:
    cleaned = (raw or "").strip()
    if not cleaned:
        return None
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    try:
        parsed = dt.datetime.fromisoformat(cleaned)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=dt.timezone.utc)
    return parsed.astimezone(dt.timezone.utc)


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def encode_vector_b64(vec: list[float] | tuple[float, ...]) -> str:
    if not vec:
        return ""
    return base64.b64encode(pack_f32_vector(vec)).decode("ascii")


def decode_vector_b64(raw_b64: str) -> list[float]:
    cleaned = (raw_b64 or "").strip()
    if not cleaned:
        return []
    try:
        blob = base64.b64decode(cleaned.encode("ascii"))
        return list(unpack_f32_vector(blob))
    except Exception:
        return []


def _dream_file_path(dream_id: str, dreams_dir: str | Path | None = None) -> Path:
    did = (dream_id or "").strip().lower()
    if not did or not _DREAM_ID_RE.fullmatch(did):
        raise ValueError(f"invalid dream_id {dream_id!r}")
    return resolve_dreams_dir(dreams_dir) / f"{did}.json"


def save_quarantined_dream_candidate(
    *,
    title: str,
    synthesis: str,
    suggested_destination: str = "carryover",
    rationale: str = "",
    supporting_ltm_ids: list[str] | tuple[str, ...] = (),
    supporting_turn_ids: list[str] | tuple[str, ...] = (),
    artifact_header: dict[str, Any] | None = None,
    embedding: list[float] | tuple[float, ...] = (),
    dream_id: str | None = None,
    expiry_days: int = DEFAULT_DREAM_EXPIRY_DAYS,
    dreams_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Atomically persist a Stage 2 REM candidate in quarantine (`data/dreams/`)."""
    clean_title = " ".join((title or "").strip().split())[:160]
    clean_synth = (synthesis or "").strip()
    if not clean_title or not clean_synth:
        raise ValueError("dream candidate requires non-empty 'title' and 'synthesis'")

    ts_dt = _utc_now(now_utc)
    exp_dt = ts_dt + dt.timedelta(days=max(1, int(expiry_days)))
    did = (dream_id or "").strip().lower() or f"drm_{ts_dt.strftime('%Y%m%d')}_{uuid.uuid4().hex[:8]}"
    path = _dream_file_path(did, dreams_dir=dreams_dir)

    record: dict[str, Any] = {
        "dream_id": did,
        "status": "awaiting_waking_endorsement",
        "created_at_utc": _format_utc(ts_dt),
        "expires_at_utc": _format_utc(exp_dt),
        "title": clean_title,
        "synthesis": clean_synth,
        "suggested_destination": (suggested_destination or "carryover").strip().lower(),
        "rationale": (rationale or "").strip(),
        "supporting_ltm_ids": [str(x).strip() for x in supporting_ltm_ids if str(x).strip()],
        "supporting_turn_ids": [str(x).strip() for x in supporting_turn_ids if str(x).strip()],
        "artifact_header": dict(artifact_header or {}),
        "embedding_b64": encode_vector_b64(list(embedding)) if embedding else "",
        "resolution": {},
    }
    _atomic_write_json(path, record)
    return record


def load_rejected_dream_vectors(
    *,
    vectors_db_path: str | Path | None = None,
) -> list[list[float]]:
    """Load persisted unit vectors of waking-rejected dream candidates from `vector_meta`."""
    try:
        con = open_vectors_db(vectors_db_path)
    except Exception:
        return []
    try:
        row = con.execute(
            "SELECT value FROM vector_meta WHERE key = ?",
            (REJECTED_VECTORS_META_KEY,),
        ).fetchone()
        if row is None or not row["value"]:
            return []
        parsed = json.loads(str(row["value"]))
        if not isinstance(parsed, list):
            return []
        out: list[list[float]] = []
        for item in parsed:
            if isinstance(item, dict) and item.get("vector_b64"):
                vec = decode_vector_b64(str(item["vector_b64"]))
                if vec:
                    out.append(vec)
            elif isinstance(item, list) and item:
                out.append([float(x) for x in item])
        return out
    except Exception:
        return []
    finally:
        con.close()


def _append_rejected_dream_vector(
    *,
    dream_id: str,
    vector_b64: str,
    rejected_at_utc: str,
    vectors_db_path: str | Path | None = None,
) -> bool:
    if not vector_b64:
        return False
    con = open_vectors_db(vectors_db_path)
    try:
        con.execute("BEGIN IMMEDIATE")
        try:
            row = con.execute(
                "SELECT value FROM vector_meta WHERE key = ?",
                (REJECTED_VECTORS_META_KEY,),
            ).fetchone()
            existing: list[dict[str, Any]] = []
            if row is not None and row["value"]:
                try:
                    parsed = json.loads(str(row["value"]))
                    if isinstance(parsed, list):
                        existing = [x for x in parsed if isinstance(x, dict)]
                except ValueError:
                    existing = []
            existing.append(
                {
                    "dream_id": dream_id,
                    "rejected_at_utc": rejected_at_utc,
                    "vector_b64": vector_b64,
                }
            )
            trimmed = existing[-MAX_REJECTED_DREAM_VECTORS:]
            con.execute(
                "INSERT INTO vector_meta(key, value) VALUES (?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (REJECTED_VECTORS_META_KEY, json.dumps(trimmed, ensure_ascii=False)),
            )
            con.execute("COMMIT")
            return True
        except Exception:
            if con.in_transaction:
                con.execute("ROLLBACK")
            raise
    finally:
        con.close()


def _public_dream_view(rec: dict[str, Any], *, include_embedding: bool = False) -> dict[str, Any]:
    out = dict(rec)
    if not include_embedding:
        out.pop("embedding_b64", None)
    return out


def list_dream_candidates(
    *,
    status: str | None = "awaiting_waking_endorsement",
    expire_older_than_days: int = DEFAULT_DREAM_EXPIRY_DAYS,
    dreams_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
    limit: int = 30,
    include_embedding: bool = False,
) -> list[dict[str, Any]]:
    """List quarantined dream candidates, auto-expiring stale awaiting entries."""
    root = resolve_dreams_dir(dreams_dir)
    if not root.is_dir():
        return []

    now_dt = _utc_now(now_utc)
    max_age = dt.timedelta(days=max(1, int(expire_older_than_days)))
    results: list[dict[str, Any]] = []

    for path in sorted(root.glob("*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict) or not rec.get("dream_id"):
            continue

        cur_status = str(rec.get("status") or "").strip().lower()
        if cur_status == "awaiting_waking_endorsement":
            exp_dt = _parse_utc(str(rec.get("expires_at_utc") or ""))
            created_dt = _parse_utc(str(rec.get("created_at_utc") or ""))
            expired = False
            if exp_dt is not None and now_dt >= exp_dt:
                expired = True
            elif created_dt is not None and (now_dt - created_dt) >= max_age:
                expired = True
            if expired:
                rec["status"] = "expired"
                rec["resolution"] = {
                    "decision": "expired",
                    "resolved_at_utc": _format_utc(now_dt),
                    "reason": f"expired after {expire_older_than_days} day(s) without waking endorsement",
                }
                try:
                    _atomic_write_json(path, rec)
                except OSError:
                    pass
                cur_status = "expired"

        if status is not None and status != "all" and cur_status != status:
            continue
        results.append(_public_dream_view(rec, include_embedding=include_embedding))

    results.sort(key=lambda r: str(r.get("created_at_utc") or ""), reverse=True)
    return results[: max(1, int(limit))]


def endorse_dream_candidate(
    dream_id: str,
    *,
    decision: str,
    destination: str = "",
    edited_text: str = "",
    note: str = "",
    actor: str = "waking_companion",
    dreams_dir: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    library_dir: str | Path | None = None,
    carryover_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    evict_carryover_id: str | None = None,
    evict_reason: str = "",
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Resolve a quarantined REM dream candidate strictly as the waking companion.

    - `actor` MUST equal `"waking_companion"`. Human UI endpoints and background sleep
      engines are hard-refused (`PermissionError`).
    - `decision == "endorse"` promotes into `carryover` or a companion-owned Tier 2
      library block with `source = "waking_endorsed_dream"`.
    - `decision == "reject"` persists the candidate vector into
      `vector_meta["rejected_dream_vectors"]` for anti-loop suppression.
    - `decision == "ignore"` retires the candidate cleanly without negative vector memory.
    """
    if (actor or "").strip() != "waking_companion":
        raise PermissionError(
            "only the waking companion (actor='waking_companion') may endorse, reject, or ignore dream candidates; "
            "humans and background sleep passes cannot endorse dreams"
        )

    clean_decision = (decision or "").strip().lower()
    if clean_decision not in VALID_ENDORSEMENT_DECISIONS:
        raise ValueError(
            f"invalid dream endorsement decision {decision!r}; "
            f"expected one of {sorted(VALID_ENDORSEMENT_DECISIONS)}"
        )

    path = _dream_file_path(dream_id, dreams_dir=dreams_dir)
    if not path.is_file():
        raise FileNotFoundError(f"dream candidate not found: {dream_id!r}")

    rec = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rec, dict):
        raise ValueError(f"corrupt dream candidate file: {dream_id!r}")

    cur_status = str(rec.get("status") or "").strip().lower()
    if cur_status != "awaiting_waking_endorsement":
        raise PermissionError(
            f"dream candidate {dream_id!r} cannot be responded to (current status={cur_status!r})"
        )

    now_dt = _utc_now(now_utc)
    now_iso = _format_utc(now_dt)
    today_iso = now_dt.date().isoformat()
    clean_note = (note or "").strip()

    if clean_decision == "ignore":
        rec["status"] = "ignored"
        rec["resolution"] = {
            "decision": "ignore",
            "actor": "waking_companion",
            "resolved_at_utc": now_iso,
            "note": clean_note,
        }
        _atomic_write_json(path, rec)
        return {
            "status": "ignored",
            "dream_id": rec["dream_id"],
            "note": clean_note,
        }

    if clean_decision == "reject":
        stored_vec = _append_rejected_dream_vector(
            dream_id=str(rec["dream_id"]),
            vector_b64=str(rec.get("embedding_b64") or ""),
            rejected_at_utc=now_iso,
            vectors_db_path=vectors_db_path,
        )
        rec["status"] = "rejected"
        rec["resolution"] = {
            "decision": "reject",
            "actor": "waking_companion",
            "resolved_at_utc": now_iso,
            "note": clean_note,
            "vector_recorded": stored_vec,
        }
        _atomic_write_json(path, rec)
        return {
            "status": "rejected",
            "dream_id": rec["dream_id"],
            "vector_recorded": stored_vec,
            "note": clean_note,
        }

    # decision == "endorse"
    target_dest = (destination or str(rec.get("suggested_destination") or "carryover")).strip().lower()
    if target_dest in ("", "none"):
        target_dest = "carryover"
    final_text = (edited_text or "").strip() or str(rec.get("synthesis") or "").strip()
    if not final_text:
        raise ValueError("endorsed dream text must be non-empty")

    written_ref: dict[str, Any]
    if target_dest == "carryover":
        pad_text = final_text if len(final_text) <= 580 else (final_text[:577].rstrip() + "...")
        pad_out = add_carryover_thought(
            pad_text,
            source_thread_id=f"dream:{rec['dream_id']}",
            evict_id=evict_carryover_id,
            evict_reason=evict_reason,
            carryover_path=carryover_path,
            archive_dir=archive_dir,
            now_utc=now_dt,
        )
        written_ref = {
            "destination": "carryover",
            "thought_id": pad_out["thought_id"],
            "source": "waking_endorsed_dream",
        }
    else:
        if (
            target_dest in SOFIA_GATED_LIBRARY_BLOCKS
            or is_valid_person_block_id(target_dest)
            or not is_valid_block_id(target_dest)
        ):
            raise PermissionError(
                f"waking dream endorsement cannot write directly to {target_dest!r}; "
                "use 'carryover' or a companion-owned Tier 2 library block (e.g. 'threads', 'interests', 'positions', 'questions')"
            )
        claim_slug = f"drm-{rec['dream_id'][-8:]}"
        claim_obj: dict[str, Any] = {
            "id": claim_slug,
            "text": final_text,
            "evidence": "MEASURED",
            "date": today_iso,
            "status": "active",
            "source_refs": [f"dream:{rec['dream_id']}"],
        }
        if target_dest == "positions":
            claim_obj["topic"] = f"dream-{rec['dream_id'][-6:]}"
        applied = apply_autonomous_library_change(
            block_id=target_dest,
            operation="upsert_claim",
            payload={"claim": claim_obj},
            rationale=clean_note or f"Waking endorsement of REM dream candidate {rec['dream_id']}.",
            source="waking_endorsed_dream",
            library_dir=library_dir,
            archive_dir=archive_dir,
            backups_dir=backups_dir,
            changes_dir=changes_dir,
            now_utc=now_dt,
        )
        written_ref = {
            "destination": target_dest,
            "change_id": applied["change_id"],
            "target_path": applied["target_path"],
            "claim_id": claim_slug,
            "source": "waking_endorsed_dream",
        }

    rec["status"] = "endorsed"
    rec["resolution"] = {
        "decision": "endorse",
        "actor": "waking_companion",
        "resolved_at_utc": now_iso,
        "note": clean_note,
        "written_ref": written_ref,
    }
    _atomic_write_json(path, rec)
    return {
        "status": "endorsed",
        "dream_id": rec["dream_id"],
        "written_ref": written_ref,
        "note": clean_note,
    }


REVIEW_DREAM_CANDIDATES_TOOL_SCHEMA: dict[str, Any] = {
    "name": "review_dream_candidates",
    "description": (
        "Waking-companion-only tool to list quarantined Stage 2 REM dream candidates in `data/dreams/` "
        "or decide to `endorse`, `reject`, or `ignore` a specific candidate. Only the waking companion may "
        "endorse dreams into Carryover Pad or companion-owned Tier 2 library blocks (`source='waking_endorsed_dream'`)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "endorse", "reject", "ignore"],
                "description": "Whether to list pending candidates or resolve one candidate.",
            },
            "dream_id": {
                "type": "string",
                "description": "Candidate dream_id (required for endorse, reject, or ignore).",
            },
            "destination": {
                "type": "string",
                "description": "Target for `endorse`: 'carryover' or a companion-owned Tier 2 block slug (e.g. 'threads', 'questions', 'interests', 'positions').",
            },
            "edited_text": {
                "type": "string",
                "description": "Optional waking rewrite of the dream synthesis before storing.",
            },
            "note": {
                "type": "string",
                "description": "Brief waking rationale for endorsing, rejecting, or ignoring.",
            },
            "evict_carryover_id": {
                "type": "string",
                "description": "Optional carryover thought_id to evict if endorsing into a full 3/3 Carryover Pad.",
            },
            "evict_reason": {
                "type": "string",
                "description": "Required reason when `evict_carryover_id` is supplied.",
            },
        },
        "required": ["action"],
    },
}


def make_review_dream_candidates_tool_handler(
    *,
    dreams_dir: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    library_dir: str | Path | None = None,
    carryover_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "list").strip().lower()
        now_dt = now_fn() if now_fn is not None else None
        if action == "list":
            items = list_dream_candidates(
                status="awaiting_waking_endorsement",
                dreams_dir=dreams_dir,
                now_utc=now_dt,
            )
            return {
                "status": "ok",
                "count": len(items),
                "candidates": items,
            }
        if action not in VALID_ENDORSEMENT_DECISIONS:
            return {
                "status": "error",
                "error": f"invalid action {action!r}; expected 'list', 'endorse', 'reject', or 'ignore'",
            }
        did = str(args.get("dream_id") or "").strip()
        if not did:
            return {"status": "error", "error": f"action {action!r} requires 'dream_id'"}
        try:
            return endorse_dream_candidate(
                did,
                decision=action,
                destination=str(args.get("destination") or ""),
                edited_text=str(args.get("edited_text") or ""),
                note=str(args.get("note") or ""),
                actor="waking_companion",
                dreams_dir=dreams_dir,
                vectors_db_path=vectors_db_path,
                library_dir=library_dir,
                carryover_path=carryover_path,
                archive_dir=archive_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                evict_carryover_id=str(args.get("evict_carryover_id") or "").strip() or None,
                evict_reason=str(args.get("evict_reason") or ""),
                now_utc=now_dt,
            )
        except (FileNotFoundError, PermissionError, ValueError, KeyError) as exc:
            return {"status": "refused", "error": str(exc)}

    return _handler
