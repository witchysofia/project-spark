"""Read-only people-memory lookup and pending addition/correction proposal queue.

Architecture & Safety Invariants (Mochi SPEC §9 + Collette hardening review):
- **Strictly read-only lookup (`lookup_people_memory`):** reads ONLY the current resident's
  own `data/library/people/*.json` cards. Never writes, creates cards, or indexes into
  `memory_vectors.sqlite`. Never exposes `human.json`, `cosmology.json`, diary, letters,
  scratchpad, or another resident's records.
- **Unicode NFC + casefold + `@`-strip + alias/first-name matching:** distinguishes
  `found`, `thin_record`, `not_found`, and `ambiguous` (two people sharing a first name
  are NEVER silently collapsed).
- **Strict provenance honesty:** never labels `TOLD` / porch material as `read`. Distinguishes
  `read` (`READ`/`MEASURED`), `told` (`TOLD`), and `proposed_pending_review` (pending proposals).
  Annotates existing claims with `correction_state: "pending_correction"` when an active
  pending correction proposal already targets that claim.
- **Pending-only proposals (`data/people_proposals/pprop_<id>.json`):** supports `addition`
  (existing card or explicit `create_new_record=True`) and `correction` (`target_claim_id` +
  non-empty `reason` required). Tracks `base_record_hash` (detects `stale_base` conflicts at
  approval), enforces `(resident, target, kind, claim_id, normalized_text)` dedupe
  (`duplicate_pending`), rate limits (`rate_limited`), and states
  `pending` | `accepted` | `rejected` | `superseded`.
- **Audit discipline:** approval writes non-destructively via `update_person_notes` (automatic
  backup + Soft Review change record) without auto-indexing into `memory_vectors.sqlite`.
  Rejection requires a visible `rejection_reason` and never writes to the library.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import threading
import unicodedata
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from companion.auth import SpeakerIdentity, normalize_username
from companion.config import get_data_dir
from companion.memory.library import (
    is_valid_person_username,
    load_library_block,
    resolve_library_dir,
)
from companion.memory.people import resolve_people_dir, update_person_notes
from companion.memory.stats import resolve_stats_dir

PEOPLE_PROPOSALS_SUBDIR = "people_proposals"
PEOPLE_AUDIT_FILENAME = "people_memory_audit.jsonl"
_PROPOSAL_ID_RE = re.compile(r"^pprop_[a-f0-9]{12}$")
_SUMMARY_DISPLAY_RE = re.compile(
    r"(?:notes\s+about|about)\s+([^(@\n]{1,80}?)\s*\(\s*@([a-z0-9][a-z0-9_.-]{0,47})\s*\)",
    re.IGNORECASE,
)
_DISCORD_MENTION_RE = re.compile(r"^<@!?(\d+)>$")

VALID_PROPOSAL_KINDS: frozenset[str] = frozenset({"addition", "correction"})
VALID_PROPOSAL_STATES: frozenset[str] = frozenset({"pending", "accepted", "rejected", "superseded"})
FORBIDDEN_TARGET_NAMES: frozenset[str] = frozenset(
    {
        "human",
        "cosmology",
        "origin",
        "project",
        "diary",
        "fears",
        "charter",
        "stance",
        "voice_anchors",
        "cue_index",
        "format",
        "scratchpad",
        "mailbox",
        "letters",
    }
)

MAX_PROPOSED_TEXT_CHARS: int = 800
MAX_REASON_CHARS: int = 500
MAX_OPEN_PENDING_PEOPLE_PROPOSALS: int = 20
MAX_PEOPLE_PROPOSALS_PER_HOUR: int = 10

_AUDIT_LOCK = threading.Lock()


def _now_dt(now_utc: dt.datetime | None = None) -> dt.datetime:
    val = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if val.tzinfo is None:
        return val.replace(tzinfo=dt.timezone.utc)
    return val.astimezone(dt.timezone.utc)


def _norm_text(raw: str) -> str:
    return unicodedata.normalize("NFC", str(raw or "")).strip().casefold()


def _normalize_query(raw: str) -> str:
    cleaned = unicodedata.normalize("NFC", str(raw or "")).strip()
    m = _DISCORD_MENTION_RE.match(cleaned)
    if m:
        return m.group(1)
    while cleaned.startswith("@"):
        cleaned = cleaned[1:].strip()
    return cleaned.casefold()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def resolve_people_proposals_dir(
    proposals_dir: str | Path | None = None,
    *,
    library_dir: str | Path | None = None,
) -> Path:
    if proposals_dir is not None:
        return Path(proposals_dir)
    if library_dir is not None and Path(library_dir).name == "library":
        return Path(library_dir).parent / PEOPLE_PROPOSALS_SUBDIR
    return get_data_dir() / PEOPLE_PROPOSALS_SUBDIR


def _append_people_audit(
    record: dict[str, Any],
    *,
    stats_dir: str | Path | None = None,
) -> None:
    try:
        sdir = resolve_stats_dir(stats_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        path = sdir / PEOPLE_AUDIT_FILENAME
        line = json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n"
        with _AUDIT_LOCK:
            with path.open("a", encoding="utf-8") as fh:
                fh.write(line)
    except OSError:
        pass


def _compute_record_hash(
    slug: str,
    *,
    library_dir: str | Path | None = None,
    target_claim_id: str = "",
) -> str:
    """Compute a deterministic SHA-256 prefix over the current target card (and claim, if given)."""
    block = load_library_block(f"people/{slug}", library_dir=library_dir)
    if block is None:
        return "new_record"
    payload: dict[str, Any] = {
        "block_id": block.id,
        "claims": [c.to_dict() for c in block.claims],
    }
    if target_claim_id:
        for c in block.claims:
            if c.id == target_claim_id:
                payload = {"block_id": block.id, "target_claim": c.to_dict()}
                break
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _extract_card_identities(slug: str, raw_dict: dict[str, Any]) -> tuple[str, set[str], set[str]]:
    """Return `(display_hint, exact_keys, token_keys)` for Unicode NFC + casefold matching."""
    norm_slug = _norm_text(slug)
    exact: set[str] = {norm_slug}
    tokens: set[str] = set()

    folded_slug = re.sub(r"[._-]+", " ", norm_slug).strip()
    if folded_slug:
        exact.add(folded_slug)
        for tok in folded_slug.split():
            if len(tok) >= 2:
                tokens.add(tok)

    summary = str(raw_dict.get("summary") or "").strip()
    display_hint = slug
    m = _SUMMARY_DISPLAY_RE.search(summary)
    if m:
        disp = unicodedata.normalize("NFC", m.group(1)).strip()
        if disp:
            display_hint = disp
            norm_disp = disp.casefold()
            exact.add(norm_disp)
            for tok in re.split(r"[\s._-]+", norm_disp):
                if len(tok) >= 2:
                    tokens.add(tok)

    for field_name in ("aliases", "handles", "nicknames"):
        vals = raw_dict.get(field_name)
        if isinstance(vals, list):
            for v in vals:
                nv = _normalize_query(str(v or ""))
                if nv:
                    exact.add(nv)
                    for tok in re.split(r"[\s._-]+", nv):
                        if len(tok) >= 2:
                            tokens.add(tok)

    for id_field in ("discord_user_id", "discord_id", "display_name", "username"):
        val = str(raw_dict.get(id_field) or "").strip()
        if val:
            nv = _normalize_query(val)
            if nv:
                exact.add(nv)
                if id_field == "display_name":
                    display_hint = unicodedata.normalize("NFC", val).strip()
                    for tok in re.split(r"[\s._-]+", nv):
                        if len(tok) >= 2:
                            tokens.add(tok)

    return display_hint, exact, tokens


def _load_all_proposals_raw(
    *,
    proposals_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    pdir = resolve_people_proposals_dir(proposals_dir, library_dir=library_dir)
    if not pdir.is_dir():
        return []
    rows: list[dict[str, Any]] = []
    for fpath in sorted(pdir.glob("pprop_*.json")):
        try:
            obj = json.loads(fpath.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(obj, dict) and obj.get("proposal_id"):
            rows.append(obj)
    rows.sort(key=lambda r: float(r.get("created_at") or 0.0), reverse=True)
    return rows


def _sanitize_target_person_slug(raw: str) -> tuple[str, str]:
    """Validate and normalize a target person slug, refusing path traversal and non-people targets.

    Returns `(slug, error_code)`.
    """
    txt = unicodedata.normalize("NFC", str(raw or "")).strip()
    if not txt:
        return "", "invalid_target_person"
    if ".." in txt or "/" in txt or "\\" in txt:
        # Allow explicit `people/<slug>` prefix ONLY if clean.
        cleaned = txt.replace("\\", "/")
        if cleaned.lower().startswith("people/") and cleaned.count("/") == 1 and ".." not in cleaned:
            txt = cleaned.split("/", 1)[1]
        else:
            return "", "forbidden_target"
    while txt.startswith("@"):
        txt = txt[1:].strip()
    slug = normalize_username(txt)
    if not slug:
        return "", "invalid_target_person"
    if slug in FORBIDDEN_TARGET_NAMES:
        return "", "forbidden_target"
    if not is_valid_person_username(slug):
        return "", "invalid_target_person"
    return slug, ""


def _claim_provenance_label(evidence: str | None) -> str:
    ev = str(evidence or "").strip().upper()
    if ev in ("READ", "MEASURED"):
        return "read"
    return "told"


def lookup_people_memory(
    query: str,
    *,
    speaker: SpeakerIdentity,
    library_dir: str | Path | None = None,
    proposals_dir: str | Path | None = None,
    enabled: bool = True,
    resident_slug: str = "",
    surface: str = "home",
    stats_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Read-only lookup across the current resident's visible `data/library/people/*.json` cards.

    Statuses:
    - `disabled`: people_memory_lookup_enabled is false
    - `error`: empty query
    - `found`: matched 1 card with >= 1 claims
    - `thin_record`: matched 1 card with 0 claims
    - `ambiguous`: matched 2+ visible cards (never silently collapsed)
    - `not_found`: no visible card matched
    """
    now_dt = _now_dt(now_utc)
    if not enabled:
        return {
            "ok": False,
            "status": "disabled",
            "reason": "people_memory_lookup_disabled",
            "read_only": True,
            "record": None,
            "pending_proposals": [],
            "recent_rejected_proposals": [],
        }

    norm_q = _normalize_query(query)
    if not norm_q:
        return {
            "ok": False,
            "status": "error",
            "reason": "query_empty",
            "read_only": True,
            "record": None,
            "pending_proposals": [],
            "recent_rejected_proposals": [],
        }

    people_dir = resolve_people_dir(library_dir)
    candidates: list[tuple[int, str, str, Any, dict[str, Any]]] = []
    # Match priority: 1 = exact slug, 2 = exact alias/display/handle, 3 = token/first-name match.

    if people_dir.is_dir():
        if speaker.is_primary:
            json_files = sorted(people_dir.glob("*.json"))
        else:
            # Strict guest isolation: only speaker's own people/<username>.json is visible!
            own_file = people_dir / f"{normalize_username(speaker.username)}.json"
            json_files = [own_file] if own_file.is_file() else []

        for fpath in json_files:
            slug = fpath.stem.strip().lower()
            if not is_valid_person_username(slug):
                continue
            if slug in FORBIDDEN_TARGET_NAMES:
                continue
            try:
                raw_dict = json.loads(fpath.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(raw_dict, dict):
                continue
            block = load_library_block(f"people/{slug}", library_dir=library_dir)
            if block is None:
                continue
            display_hint, exact_keys, token_keys = _extract_card_identities(slug, raw_dict)
            if norm_q == _norm_text(slug):
                candidates.append((1, slug, display_hint, block, raw_dict))
            elif norm_q in exact_keys:
                candidates.append((2, slug, display_hint, block, raw_dict))
            elif norm_q in token_keys:
                candidates.append((3, slug, display_hint, block, raw_dict))

    if candidates:
        best_tier = min(c[0] for c in candidates)
        best = [c for c in candidates if c[0] == best_tier]
    else:
        best = []

    all_proposals = _load_all_proposals_raw(proposals_dir=proposals_dir, library_dir=library_dir)
    if not speaker.is_primary:
        own_bid = f"people/{normalize_username(speaker.username)}"
        all_proposals = [p for p in all_proposals if str(p.get("target_block_id") or "") == own_bid]

    if len(best) > 1:
        amb_list = [
            {
                "slug": slug,
                "block_id": f"people/{slug}",
                "display_hint": disp,
                "claim_count": len(blk.claims),
            }
            for _tier, slug, disp, blk, _raw in best
        ]
        _append_people_audit(
            {
                "timestamp_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "event": "people_lookup",
                "surface": surface,
                "entity": resident_slug,
                "speaker_class": "primary" if speaker.is_primary else "guest",
                "status": "ambiguous",
                "match_count": len(amb_list),
            },
            stats_dir=stats_dir,
        )
        return {
            "ok": True,
            "status": "ambiguous",
            "reason": "multiple_people_matched",
            "read_only": True,
            "ambiguous_candidates": amb_list,
            "record": None,
            "pending_proposals": [],
            "recent_rejected_proposals": [],
            "note": (
                "Multiple people records matched this query; they were NOT collapsed. "
                "Refine with a fuller name, handle, or exact slug."
            ),
        }

    if not best:
        # Check if any pending create_new_record proposal matches this exact slug/query.
        norm_slug_guess = normalize_username(norm_q)
        matching_pending = [
            {
                "proposal_id": p["proposal_id"],
                "proposal_kind": p.get("proposal_kind"),
                "target_person": p.get("target_person"),
                "proposed_text": p.get("proposed_text"),
                "status": "pending",
                "provenance_label": "proposed_pending_review",
                "provenance": p.get("provenance") or {},
                "created_at_utc": p.get("created_at_utc") or "",
            }
            for p in all_proposals
            if p.get("status") == "pending"
            and _norm_text(str(p.get("target_person") or "")) in (norm_q, norm_slug_guess)
        ]
        _append_people_audit(
            {
                "timestamp_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "event": "people_lookup",
                "surface": surface,
                "entity": resident_slug,
                "speaker_class": "primary" if speaker.is_primary else "guest",
                "status": "not_found",
                "pending_proposals_count": len(matching_pending),
            },
            stats_dir=stats_dir,
        )
        return {
            "ok": True,
            "status": "not_found",
            "reason": "no_matching_person_record",
            "read_only": True,
            "record": None,
            "pending_proposals": matching_pending,
            "recent_rejected_proposals": [],
            "note": (
                "No resident people record matched this query. Do not fill gaps from memory "
                "or guess; you may file a pending addition proposal if appropriate."
            ),
        }

    _tier, slug, display_hint, block, _raw_dict = best[0]
    block_id = f"people/{slug}"

    target_proposals = [
        p for p in all_proposals if str(p.get("target_block_id") or "") == block_id
    ]
    pending_props = [p for p in target_proposals if p.get("status") == "pending"]
    rejected_props = [p for p in target_proposals if p.get("status") == "rejected"][:5]

    pending_corr_by_claim: dict[str, list[str]] = {}
    for p in pending_props:
        if p.get("proposal_kind") == "correction":
            cid = str(p.get("target_claim_id") or "").strip()
            if cid:
                pending_corr_by_claim.setdefault(cid, []).append(str(p["proposal_id"]))

    claims_out: list[dict[str, Any]] = []
    for c in block.claims:
        pcorr_ids = pending_corr_by_claim.get(c.id, [])
        if pcorr_ids:
            corr_state = "pending_correction"
        elif c.status == "corrected":
            corr_state = "corrected"
        else:
            corr_state = "active"
        c_item: dict[str, Any] = {
            "claim_id": c.id,
            "text": c.text,
            "date": c.date or "",
            "evidence": c.evidence or "TOLD",
            "record_source": "resident_people_card",
            "provenance_label": _claim_provenance_label(c.evidence),
            "status": c.status,
            "correction_state": corr_state,
        }
        if pcorr_ids:
            c_item["pending_correction_ids"] = pcorr_ids
        if c.correction is not None:
            c_item["correction"] = c.correction.to_dict()
        if c.provenance:
            c_item["provenance"] = dict(c.provenance)
        claims_out.append(c_item)

    status_label = "thin_record" if len(claims_out) == 0 else "found"
    base_hash = _compute_record_hash(slug, library_dir=library_dir)

    pending_out = [
        {
            "proposal_id": p["proposal_id"],
            "proposal_kind": p.get("proposal_kind"),
            "target_claim_id": p.get("target_claim_id") or "",
            "proposed_text": p.get("proposed_text") or "",
            "reason": p.get("reason") or "",
            "status": "pending",
            "provenance_label": "proposed_pending_review",
            "evidence": p.get("evidence") or "TOLD",
            "provenance": p.get("provenance") or {},
            "created_at_utc": p.get("created_at_utc") or "",
        }
        for p in pending_props
    ]
    rejected_out = [
        {
            "proposal_id": p["proposal_id"],
            "proposal_kind": p.get("proposal_kind"),
            "target_claim_id": p.get("target_claim_id") or "",
            "proposed_text": p.get("proposed_text") or "",
            "status": "rejected",
            "rejection_reason": p.get("rejection_reason") or "",
            "audited_at_utc": p.get("audited_at_utc") or "",
            "audit_actor": p.get("audit_actor") or "",
        }
        for p in rejected_props
    ]

    _append_people_audit(
        {
            "timestamp_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "event": "people_lookup",
            "surface": surface,
            "entity": resident_slug,
            "speaker_class": "primary" if speaker.is_primary else "guest",
            "status": status_label,
            "target_block_id": block_id,
            "claim_count": len(claims_out),
            "pending_proposals_count": len(pending_out),
        },
        stats_dir=stats_dir,
    )

    return {
        "ok": True,
        "status": status_label,
        "reason": "record_empty_claims" if status_label == "thin_record" else "record_found",
        "read_only": True,
        "record": {
            "slug": slug,
            "block_id": block_id,
            "display_hint": display_hint,
            "summary": block.summary,
            "record_source": "resident_people_card",
            "base_record_hash": base_hash,
            "claim_count": len(claims_out),
            "is_thin": len(claims_out) <= 1,
            "claims": claims_out,
        },
        "pending_proposals": pending_out,
        "recent_rejected_proposals": rejected_out,
    }


def create_people_proposal(
    *,
    target_person: str,
    proposal_kind: str,
    proposed_text: str,
    reason: str = "",
    target_claim_id: str = "",
    create_new_record: bool = False,
    provenance: dict[str, Any] | None = None,
    speaker: SpeakerIdentity | None = None,
    resident_slug: str = "",
    surface: str = "home",
    enabled: bool = True,
    library_dir: str | Path | None = None,
    proposals_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Create a strictly PENDING addition or correction proposal for a resident's people record.

    NEVER writes directly to `data/library/people/*.json` and NEVER indexes into vectors.
    """
    now_dt = _now_dt(now_utc)
    if not enabled:
        return {"ok": False, "error_code": "people_proposals_disabled", "error": "People-memory proposals are disabled."}

    kind = str(proposal_kind or "").strip().lower()
    if kind not in VALID_PROPOSAL_KINDS:
        return {
            "ok": False,
            "error_code": "invalid_proposal_kind",
            "error": f"proposal_kind must be one of {sorted(VALID_PROPOSAL_KINDS)}",
        }

    slug, slug_err = _sanitize_target_person_slug(target_person)
    if slug_err:
        return {
            "ok": False,
            "error_code": slug_err,
            "error": f"Invalid or forbidden target_person {target_person!r}. Only people/<slug> cards may be targeted.",
        }

    if speaker is not None and not speaker.is_primary:
        if slug != normalize_username(speaker.username):
            return {
                "ok": False,
                "error_code": "guest_scope_refused",
                "error": "Guest sessions may only propose people-memory updates for their own card.",
            }

    clean_text = unicodedata.normalize("NFC", str(proposed_text or "")).strip()
    if not clean_text:
        return {"ok": False, "error_code": "proposed_text_empty", "error": "proposed_text must be non-empty."}
    if len(clean_text) > MAX_PROPOSED_TEXT_CHARS:
        return {
            "ok": False,
            "error_code": "proposed_text_too_long",
            "error": f"proposed_text exceeds {MAX_PROPOSED_TEXT_CHARS} characters.",
        }

    clean_reason = unicodedata.normalize("NFC", str(reason or "")).strip()[:MAX_REASON_CHARS]
    clean_claim_id = str(target_claim_id or "").strip()
    block_id = f"people/{slug}"
    existing_block = load_library_block(block_id, library_dir=library_dir)
    original_claim_text = ""

    if kind == "correction":
        if existing_block is None:
            return {
                "ok": False,
                "error_code": "target_record_not_found",
                "error": f"Cannot correct {block_id!r}: record does not exist.",
            }
        if not clean_claim_id:
            return {
                "ok": False,
                "error_code": "target_claim_id_required",
                "error": "correction proposals require target_claim_id.",
            }
        if not clean_reason:
            return {
                "ok": False,
                "error_code": "reason_required",
                "error": "correction proposals require a non-empty reason.",
            }
        matched_claim = next((c for c in existing_block.claims if c.id == clean_claim_id), None)
        if matched_claim is None:
            return {
                "ok": False,
                "error_code": "target_claim_not_found",
                "error": f"Claim {clean_claim_id!r} not found in {block_id!r}.",
            }
        original_claim_text = matched_claim.text
    else:
        if existing_block is None and not create_new_record:
            return {
                "ok": False,
                "error_code": "target_record_not_found_set_create_new_record",
                "error": (
                    f"Record {block_id!r} does not exist yet. Pass create_new_record=true "
                    "explicitly to propose creating a new person record."
                ),
            }

    # Check dedupe & rate limits against existing proposals.
    existing_all = _load_all_proposals_raw(proposals_dir=proposals_dir, library_dir=library_dir)
    pending_all = [p for p in existing_all if p.get("status") == "pending"]

    norm_dedupe_key = (
        str(resident_slug or "").strip().lower(),
        block_id,
        kind,
        clean_claim_id,
        _norm_text(clean_text),
    )
    for p in pending_all:
        p_key = (
            str(p.get("resident_slug") or "").strip().lower(),
            str(p.get("target_block_id") or ""),
            str(p.get("proposal_kind") or ""),
            str(p.get("target_claim_id") or ""),
            _norm_text(str(p.get("proposed_text") or "")),
        )
        if p_key == norm_dedupe_key:
            return {
                "ok": False,
                "error_code": "duplicate_pending",
                "error": "An identical pending proposal already exists.",
                "existing_proposal_id": p["proposal_id"],
            }

    if len(pending_all) >= MAX_OPEN_PENDING_PEOPLE_PROPOSALS:
        return {
            "ok": False,
            "error_code": "rate_limited",
            "error": f"Maximum open pending people proposals ({MAX_OPEN_PENDING_PEOPLE_PROPOSALS}) reached.",
        }

    hour_cutoff = now_dt.timestamp() - 3600.0
    recent_hour = sum(1 for p in existing_all if float(p.get("created_at") or 0.0) >= hour_cutoff)
    if recent_hour >= MAX_PEOPLE_PROPOSALS_PER_HOUR:
        return {
            "ok": False,
            "error_code": "rate_limited",
            "error": f"Hourly people proposal rate limit ({MAX_PEOPLE_PROPOSALS_PER_HOUR}/hr) reached.",
        }

    raw_prov = dict(provenance) if isinstance(provenance, dict) else {}
    src_kind = str(raw_prov.get("source_kind") or ("discord_porch" if surface == "discord" else "told_conversation")).strip().lower()
    # Hard provenance rule: porch/Discord/told conversation NEVER becomes READ!
    if surface == "discord" or src_kind in ("discord_porch", "told_conversation", "external", "discord"):
        evidence = "TOLD"
        prov_label = "told"
    elif src_kind in ("read_record", "read"):
        evidence = "READ"
        prov_label = "read"
    else:
        evidence = "TOLD"
        prov_label = "told"

    clean_prov: dict[str, Any] = {
        "source_kind": src_kind,
        "surface": surface,
        "room_id": str(raw_prov.get("room_id") or ""),
        "message_id": str(raw_prov.get("message_id") or ""),
        "wake_id": str(raw_prov.get("wake_id") or ""),
        "told_by": str(raw_prov.get("told_by") or ""),
        "timestamp_utc": str(raw_prov.get("timestamp_utc") or now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")),
    }

    base_hash = _compute_record_hash(
        slug,
        library_dir=library_dir,
        target_claim_id=clean_claim_id if kind == "correction" else "",
    )
    prop_id = f"pprop_{uuid.uuid4().hex[:12]}"
    text_hash = hashlib.sha256(clean_text.encode("utf-8")).hexdigest()[:16]
    record: dict[str, Any] = {
        "proposal_id": prop_id,
        "resident_slug": str(resident_slug or "").strip().lower(),
        "target_person": slug,
        "target_block_id": block_id,
        "proposal_kind": kind,
        "create_new_record": bool(create_new_record and existing_block is None),
        "target_claim_id": clean_claim_id,
        "original_claim_text": original_claim_text,
        "proposed_text": clean_text,
        "proposed_text_sha256_prefix": text_hash,
        "reason": clean_reason,
        "evidence": evidence,
        "provenance_label": prov_label,
        "provenance": clean_prov,
        "base_record_hash": base_hash,
        "status": "pending",
        "hallway_indexed": False,
        "created_at": now_dt.timestamp(),
        "created_at_utc": now_dt.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "audit_actor": "",
        "audited_at_utc": "",
        "audit_reason": "",
        "rejection_reason": "",
        "applied_change_id": "",
        "applied_claim_id": "",
    }

    pdir = resolve_people_proposals_dir(proposals_dir, library_dir=library_dir)
    _atomic_write_json(pdir / f"{prop_id}.json", record)

    _append_people_audit(
        {
            "timestamp_utc": record["created_at_utc"],
            "event": "people_proposal_created",
            "proposal_id": prop_id,
            "surface": surface,
            "entity": record["resident_slug"],
            "target_block_id": block_id,
            "proposal_kind": kind,
            "target_claim_id": clean_claim_id,
            "evidence": evidence,
            "base_record_hash": base_hash,
            "proposed_text_sha256_prefix": text_hash,
            "status": "pending",
        },
        stats_dir=stats_dir,
    )

    return {
        "ok": True,
        "proposal_id": prop_id,
        "status": "pending",
        "target_block_id": block_id,
        "proposal_kind": kind,
        "target_claim_id": clean_claim_id,
        "evidence": evidence,
        "provenance_label": "proposed_pending_review",
        "base_record_hash": base_hash,
        "hallway_indexed": False,
        "note": (
            "Saved as PENDING review only. No people record was written and nothing was indexed."
        ),
    }


def list_people_proposals(
    *,
    speaker: SpeakerIdentity | None = None,
    status: str = "",
    target_person: str = "",
    proposal_kind: str = "",
    limit: int = 20,
    library_dir: str | Path | None = None,
    proposals_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    rows = _load_all_proposals_raw(proposals_dir=proposals_dir, library_dir=library_dir)
    if speaker is not None and not speaker.is_primary:
        own_bid = f"people/{normalize_username(speaker.username)}"
        rows = [r for r in rows if str(r.get("target_block_id") or "") == own_bid]
    clean_status = str(status or "").strip().lower()
    if clean_status:
        rows = [r for r in rows if str(r.get("status") or "").lower() == clean_status]
    clean_kind = str(proposal_kind or "").strip().lower()
    if clean_kind:
        rows = [r for r in rows if str(r.get("proposal_kind") or "").lower() == clean_kind]
    if target_person:
        slug, err = _sanitize_target_person_slug(target_person)
        if not err:
            rows = [r for r in rows if str(r.get("target_person") or "") == slug]
        else:
            rows = []
    cap = max(1, min(100, int(limit or 20)))
    return rows[:cap]


def _load_proposal_by_id(
    proposal_id: str,
    *,
    proposals_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
) -> tuple[Path | None, dict[str, Any] | None]:
    pid = str(proposal_id or "").strip()
    if not _PROPOSAL_ID_RE.match(pid):
        return None, None
    pdir = resolve_people_proposals_dir(proposals_dir, library_dir=library_dir).resolve()
    fpath = (pdir / f"{pid}.json").resolve()
    if fpath.parent != pdir or not fpath.is_file():
        return None, None
    try:
        obj = json.loads(fpath.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None, None
    if not isinstance(obj, dict):
        return None, None
    return fpath, obj


def supersede_people_proposal(
    proposal_id: str,
    *,
    actor: str,
    reason: str = "superseded",
    superseded_by: str = "",
    library_dir: str | Path | None = None,
    proposals_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    now_dt = _now_dt(now_utc)
    fpath, rec = _load_proposal_by_id(proposal_id, proposals_dir=proposals_dir, library_dir=library_dir)
    if fpath is None or rec is None:
        return {"ok": False, "error_code": "proposal_not_found", "error": f"Proposal {proposal_id!r} not found."}
    if rec.get("status") != "pending":
        return {
            "ok": False,
            "error_code": "proposal_not_pending",
            "error": f"Proposal {proposal_id!r} is already {rec.get('status')!r}.",
        }
    rec["status"] = "superseded"
    rec["audit_actor"] = str(actor or "host").strip()
    rec["audited_at_utc"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    rec["audit_reason"] = str(reason or "superseded").strip()[:MAX_REASON_CHARS]
    if superseded_by:
        rec["superseded_by"] = str(superseded_by).strip()
    _atomic_write_json(fpath, rec)
    _append_people_audit(
        {
            "timestamp_utc": rec["audited_at_utc"],
            "event": "people_proposal_superseded",
            "proposal_id": proposal_id,
            "target_block_id": rec.get("target_block_id") or "",
            "actor": rec["audit_actor"],
        },
        stats_dir=stats_dir,
    )
    return {"ok": True, "proposal_id": proposal_id, "status": "superseded"}


def reject_people_proposal(
    proposal_id: str,
    *,
    actor: str,
    reason: str,
    library_dir: str | Path | None = None,
    proposals_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Reject a pending people proposal. Requires a visible reason and NEVER writes to library."""
    now_dt = _now_dt(now_utc)
    clean_reason = unicodedata.normalize("NFC", str(reason or "")).strip()[:MAX_REASON_CHARS]
    if not clean_reason:
        return {
            "ok": False,
            "error_code": "rejection_reason_required",
            "error": "Rejecting a people proposal requires a non-empty rejection_reason visible to the resident.",
        }
    fpath, rec = _load_proposal_by_id(proposal_id, proposals_dir=proposals_dir, library_dir=library_dir)
    if fpath is None or rec is None:
        return {"ok": False, "error_code": "proposal_not_found", "error": f"Proposal {proposal_id!r} not found."}
    if rec.get("status") != "pending":
        return {
            "ok": False,
            "error_code": "proposal_not_pending",
            "error": f"Proposal {proposal_id!r} is already {rec.get('status')!r}.",
        }
    rec["status"] = "rejected"
    rec["audit_actor"] = str(actor or "host").strip()
    rec["audited_at_utc"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    rec["audit_reason"] = clean_reason
    rec["rejection_reason"] = clean_reason
    _atomic_write_json(fpath, rec)
    _append_people_audit(
        {
            "timestamp_utc": rec["audited_at_utc"],
            "event": "people_proposal_rejected",
            "proposal_id": proposal_id,
            "target_block_id": rec.get("target_block_id") or "",
            "actor": rec["audit_actor"],
        },
        stats_dir=stats_dir,
    )
    return {
        "ok": True,
        "proposal_id": proposal_id,
        "status": "rejected",
        "rejection_reason": clean_reason,
    }


def approve_people_proposal(
    proposal_id: str,
    *,
    actor: str,
    reason: str = "",
    edited_text: str | None = None,
    force_on_stale_base: bool = False,
    library_dir: str | Path | None = None,
    proposals_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    approvals_dir: str | Path | None = None,
    approver_channel: str | None = None,
    approver_verified_by: str | None = None,
    source_ref: dict[str, Any] | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Approve a pending people proposal, applying non-destructively via `update_person_notes`.

    Checks `base_record_hash` against the live card/claim first; refuses with `error_code='stale_base'`
    if the record changed since proposal creation unless `force_on_stale_base=True`.
    NEVER indexes into `memory_vectors.sqlite` (hallway indexing stays off).
    """
    now_dt = _now_dt(now_utc)
    fpath, rec = _load_proposal_by_id(proposal_id, proposals_dir=proposals_dir, library_dir=library_dir)
    if fpath is None or rec is None:
        return {"ok": False, "error_code": "proposal_not_found", "error": f"Proposal {proposal_id!r} not found."}
    if rec.get("status") != "pending":
        return {
            "ok": False,
            "error_code": "proposal_not_pending",
            "error": f"Proposal {proposal_id!r} is already {rec.get('status')!r}.",
        }

    slug = str(rec.get("target_person") or "")
    kind = str(rec.get("proposal_kind") or "")
    target_claim_id = str(rec.get("target_claim_id") or "")
    expected_hash = str(rec.get("base_record_hash") or "")
    current_hash = _compute_record_hash(
        slug,
        library_dir=library_dir,
        target_claim_id=target_claim_id if kind == "correction" else "",
    )
    if expected_hash and current_hash != expected_hash and not force_on_stale_base:
        return {
            "ok": False,
            "error_code": "stale_base",
            "error": (
                f"Target record {rec.get('target_block_id')!r} changed since proposal creation "
                f"(expected hash {expected_hash}, current {current_hash}). Inspect updated record "
                "or pass force_on_stale_base=true."
            ),
            "expected_base_record_hash": expected_hash,
            "current_base_record_hash": current_hash,
        }

    final_text = (
        unicodedata.normalize("NFC", str(edited_text)).strip()
        if edited_text is not None and str(edited_text).strip()
        else str(rec.get("proposed_text") or "").strip()
    )
    if not final_text:
        return {"ok": False, "error_code": "proposed_text_empty", "error": "Final text cannot be empty."}

    prov_stamp = dict(rec.get("provenance") or {})
    prov_stamp["proposal_id"] = proposal_id
    prov_stamp["approved_by"] = str(actor or "host").strip()
    prov_stamp["approved_at_utc"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    if reason:
        prov_stamp["audit_reason"] = str(reason).strip()[:MAX_REASON_CHARS]

    evidence = str(rec.get("evidence") or "TOLD").upper()
    if evidence not in ("TOLD", "READ", "MEASURED"):
        evidence = "TOLD"

    from companion.guards.approval_receipts import (
        abort_approval_receipt,
        begin_approval_receipt,
        build_resolved_effective_scope,
        build_source_ref,
        commit_approval_receipt,
        digest_payload,
        infer_sibling_approvals_dir,
        render_resident_approval_receipt,
    )

    eff_approvals = (
        Path(approvals_dir)
        if approvals_dir is not None
        else infer_sibling_approvals_dir(library_dir, proposals_dir, stats_dir)
    )
    target_block_path = f"data/library/people/{slug}.json"
    eff_source_ref = (
        source_ref
        if isinstance(source_ref, dict)
        else build_source_ref(ref_type="proposal_id", ref_id=proposal_id)
    )
    resolved_scope = build_resolved_effective_scope(
        surface="people_card",
        target_path=target_block_path,
        operation="correct_claim" if kind == "correction" else "add_claim",
        effective_flags={"hallway_indexed": False, "proposal_kind": kind},
        now_utc=now_dt,
    )
    eff_approver_chan = str(approver_channel or "cli_host").strip()
    eff_approver_user = str(actor or "").strip()
    if not eff_approver_user:
        if eff_approver_chan == "web_host":
            raise PermissionError("web_host approval requires an explicit server-verified actor username")
        eff_approver_user = "unspecified_direct_caller"
    eff_verified_by = str(
        approver_verified_by
        or ("django_session_auth" if eff_approver_chan == "web_host" else "direct_python_call")
    ).strip()
    pending_receipt = begin_approval_receipt(
        op_key=f"people_proposal:approve:{proposal_id}",
        writer_module="companion.memory.people_lookup",
        approver_username=eff_approver_user,
        approver_channel=eff_approver_chan,
        approver_verified_by=eff_verified_by,
        resolved_effective_scope=resolved_scope,
        payload_sha256=digest_payload(final_text),
        source_ref=eff_source_ref,
        record_refs={"proposal_id": proposal_id},
        revocable=True,
        revocable_by="revert_change_to_backup",
        approvals_dir=eff_approvals,
        now_utc=now_dt,
    )
    receipt_id = str(pending_receipt["receipt_id"])

    try:
        if kind == "correction":
            applied = update_person_notes(
                username=slug,
                operation="correct_claim",
                payload={
                    "claim_id": target_claim_id,
                    "correction_text": final_text,
                    "authoritative": True,
                },
                source="people_proposal_audit",
                library_dir=library_dir,
                archive_dir=archive_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
            )
            applied_claim_id = target_claim_id
        else:
            new_cid = f"p_{proposal_id.split('_', 1)[1]}"
            applied = update_person_notes(
                username=slug,
                operation="add_claim",
                payload={
                    "claim": {
                        "id": new_cid,
                        "text": final_text,
                        "evidence": evidence,
                        "date": now_dt.date().isoformat(),
                        "provenance": prov_stamp,
                    }
                },
                source="people_proposal_audit",
                library_dir=library_dir,
                archive_dir=archive_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
            )
            applied_claim_id = new_cid
    except RuntimeError as exc:
        msg = str(exc)
        try:
            abort_approval_receipt(
                receipt_id,
                abort_reason=msg[:120],
                approvals_dir=eff_approvals,
                now_utc=now_dt,
            )
        except Exception:
            pass
        if msg.startswith("post_write_verification_and_rollback_failed:"):
            return {
                "ok": False,
                "error_code": "post_write_verification_and_rollback_failed",
                "error": msg,
            }
        if msg.startswith("post_write_verification_failed:"):
            return {
                "ok": False,
                "error_code": "post_write_verification_failed",
                "error": msg,
            }
        raise
    except (PermissionError, ValueError, KeyError) as exc:
        try:
            abort_approval_receipt(
                receipt_id,
                abort_reason=type(exc).__name__,
                approvals_dir=eff_approvals,
                now_utc=now_dt,
            )
        except Exception:
            pass
        return {"ok": False, "error_code": "apply_failed", "error": str(exc)}

    verification_receipt = (
        dict(applied["verification_receipt"])
        if isinstance(applied.get("verification_receipt"), dict)
        else None
    )
    committed_receipt = commit_approval_receipt(
        receipt_id,
        after_sha256=str((verification_receipt or {}).get("observed_sha256") or ""),
        backup_path=str(applied.get("backup_path") or ""),
        change_id=str(applied.get("change_id") or ""),
        proposal_id=proposal_id,
        revision=int(applied.get("claim_count") or 0),
        approvals_dir=eff_approvals,
        now_utc=now_dt,
    )
    rec["status"] = "accepted"
    rec["audit_actor"] = str(actor or "host").strip()
    rec["audited_at_utc"] = now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    rec["audit_reason"] = str(reason or "").strip()[:MAX_REASON_CHARS]
    if edited_text is not None and str(edited_text).strip():
        rec["edited_text"] = final_text
    rec["applied_change_id"] = str(applied.get("change_id") or "")
    rec["applied_claim_id"] = applied_claim_id
    rec["approval_receipt_id"] = committed_receipt["receipt_id"]
    if verification_receipt is not None:
        rec["verification_receipt"] = verification_receipt
    _atomic_write_json(fpath, rec)

    _append_people_audit(
        {
            "timestamp_utc": rec["audited_at_utc"],
            "event": "people_proposal_accepted",
            "proposal_id": proposal_id,
            "target_block_id": rec.get("target_block_id") or "",
            "proposal_kind": kind,
            "applied_change_id": rec["applied_change_id"],
            "applied_claim_id": applied_claim_id,
            "approval_receipt_id": committed_receipt["receipt_id"],
            "actor": rec["audit_actor"],
            "hallway_indexed": False,
            **(
                {
                    "verification_verdict": verification_receipt.get("verdict", ""),
                    "verification_verified": bool(verification_receipt.get("verified", False)),
                }
                if verification_receipt is not None
                else {}
            ),
        },
        stats_dir=stats_dir,
    )

    out_acc: dict[str, Any] = {
        "ok": True,
        "proposal_id": proposal_id,
        "status": "accepted",
        "target_block_id": rec.get("target_block_id") or "",
        "applied_change_id": rec["applied_change_id"],
        "applied_claim_id": applied_claim_id,
        "approval_receipt_id": committed_receipt["receipt_id"],
        "approval_receipt": render_resident_approval_receipt(committed_receipt),
        "hallway_indexed": False,
    }
    if verification_receipt is not None:
        out_acc["verification_receipt"] = verification_receipt
    return out_acc


# ---------------------------------------------------------------------------
# Tool Schemas & Factories (Home Waking Chat)
# ---------------------------------------------------------------------------

LOOKUP_PEOPLE_MEMORY_TOOL_SCHEMA: dict[str, Any] = {
    "name": "lookup_people_memory",
    "description": (
        "Strictly read-only lookup over your own `data/library/people/*.json` cards by name, "
        "handle, `@handle`, alias, or slug (Unicode NFC + casefold). Returns `found`, "
        "`thin_record`, `not_found`, or `ambiguous` (never silently collapses two people). "
        "Labels every claim honestly as `read` vs `told`, marks active pending corrections with "
        "`correction_state='pending_correction'`, and includes pending & recently rejected "
        "proposals. Never writes, never indexes, never reads diary/human/cosmology/other residents."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "Person name, @handle, alias, or slug to look up.",
            }
        },
        "required": ["query"],
    },
}

PROPOSE_PEOPLE_MEMORY_TOOL_SCHEMA: dict[str, Any] = {
    "name": "propose_people_memory",
    "description": (
        "Create a PENDING addition or correction proposal for one of your `people/<slug>` cards "
        "(NEVER writes directly to the library and NEVER indexes into memory vectors). "
        "Corrections require `target_claim_id` and non-empty `reason`. Additions for a person "
        "without a card yet require `create_new_record=true`. Captures `base_record_hash` for "
        "stale-base conflict checks and provenance (`TOLD` for porch/told information)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "target_person": {
                "type": "string",
                "description": "Lowercase person slug or handle (e.g. 'mochi', 'sasha'). Never 'human' or 'diary'.",
            },
            "proposal_kind": {
                "type": "string",
                "enum": ["addition", "correction"],
            },
            "proposed_text": {
                "type": "string",
                "description": "Concise proposed observation or correction text.",
            },
            "reason": {
                "type": "string",
                "description": "Why this addition/correction is proposed (REQUIRED for corrections).",
            },
            "target_claim_id": {
                "type": "string",
                "description": "Existing claim_id to supersede (REQUIRED when proposal_kind='correction').",
            },
            "create_new_record": {
                "type": "boolean",
                "description": "Set true explicitly when proposing a brand-new people/<slug> card.",
            },
            "told_by": {
                "type": "string",
                "description": "Optional speaker/source who shared this information.",
            },
            "source_kind": {
                "type": "string",
                "enum": ["told_conversation", "discord_porch", "read_record"],
                "description": "Source provenance class (defaults to 'told_conversation').",
            },
        },
        "required": ["target_person", "proposal_kind", "proposed_text"],
    },
}

LIST_PEOPLE_PROPOSALS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "list_people_proposals",
    "description": (
        "Read-only list of your pending, accepted, rejected (WITH visible rejection_reason), "
        "or superseded people-memory proposals."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["pending", "accepted", "rejected", "superseded"],
            },
            "target_person": {"type": "string"},
            "proposal_kind": {
                "type": "string",
                "enum": ["addition", "correction"],
            },
            "limit": {"type": "integer"},
        },
    },
}

AUDIT_PEOPLE_PROPOSAL_TOOL_SCHEMA: dict[str, Any] = {
    "name": "audit_people_proposal",
    "description": (
        "Primary-host home audit of a pending people-memory proposal: `approve` (applies "
        "non-destructively with stale_base hash check, zero hallway indexing), `reject` "
        "(requires visible rejection_reason; never writes), or `supersede`."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "proposal_id": {"type": "string"},
            "decision": {
                "type": "string",
                "enum": ["approve", "reject", "supersede"],
            },
            "reason": {"type": "string"},
            "edited_text": {"type": "string"},
            "force_on_stale_base": {"type": "boolean"},
        },
        "required": ["proposal_id", "decision"],
    },
}


def make_lookup_people_memory_tool_handler(
    *,
    speaker: SpeakerIdentity,
    enabled: bool = False,
    resident_slug: str = "",
    library_dir: str | Path | None = None,
    proposals_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handle(args: dict[str, Any]) -> dict[str, Any]:
        return lookup_people_memory(
            str(args.get("query") or ""),
            speaker=speaker,
            library_dir=library_dir,
            proposals_dir=proposals_dir,
            enabled=enabled,
            resident_slug=resident_slug,
            surface="home",
            stats_dir=stats_dir,
            now_utc=now_fn() if now_fn is not None else None,
        )

    return _handle


def make_propose_people_memory_tool_handler(
    *,
    speaker: SpeakerIdentity,
    enabled: bool = False,
    resident_slug: str = "",
    library_dir: str | Path | None = None,
    proposals_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handle(args: dict[str, Any]) -> dict[str, Any]:
        return create_people_proposal(
            target_person=str(args.get("target_person") or ""),
            proposal_kind=str(args.get("proposal_kind") or ""),
            proposed_text=str(args.get("proposed_text") or ""),
            reason=str(args.get("reason") or ""),
            target_claim_id=str(args.get("target_claim_id") or ""),
            create_new_record=bool(args.get("create_new_record", False)),
            provenance={
                "source_kind": str(args.get("source_kind") or "told_conversation"),
                "told_by": str(args.get("told_by") or speaker.username or ""),
            },
            speaker=speaker,
            resident_slug=resident_slug,
            surface="home",
            enabled=enabled,
            library_dir=library_dir,
            proposals_dir=proposals_dir,
            stats_dir=stats_dir,
            now_utc=now_fn() if now_fn is not None else None,
        )

    return _handle


def make_list_people_proposals_tool_handler(
    *,
    speaker: SpeakerIdentity,
    library_dir: str | Path | None = None,
    proposals_dir: str | Path | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handle(args: dict[str, Any]) -> dict[str, Any]:
        rows = list_people_proposals(
            speaker=speaker,
            status=str(args.get("status") or ""),
            target_person=str(args.get("target_person") or ""),
            proposal_kind=str(args.get("proposal_kind") or ""),
            limit=int(args.get("limit") or 20),
            library_dir=library_dir,
            proposals_dir=proposals_dir,
        )
        return {"ok": True, "count": len(rows), "proposals": rows}

    return _handle


def make_audit_people_proposal_tool_handler(
    *,
    speaker: SpeakerIdentity,
    library_dir: str | Path | None = None,
    proposals_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handle(args: dict[str, Any]) -> dict[str, Any]:
        if not speaker.is_primary:
            return {"ok": False, "error_code": "primary_only", "error": "Only the primary host may audit people proposals."}
        pid = str(args.get("proposal_id") or "").strip()
        dec = str(args.get("decision") or "").strip().lower()
        rsn = str(args.get("reason") or "").strip()
        actor = str(speaker.username or "").strip()
        if not actor:
            return {"ok": False, "error_code": "missing_actor", "error": "Authenticated speaker username required."}
        ts_now = now_fn() if now_fn is not None else None
        if dec == "approve":
            from companion.guards.approval_receipts import build_source_ref

            return approve_people_proposal(
                pid,
                actor=actor,
                reason=rsn,
                edited_text=str(args.get("edited_text") or "") or None,
                force_on_stale_base=bool(args.get("force_on_stale_base", False)),
                library_dir=library_dir,
                proposals_dir=proposals_dir,
                archive_dir=archive_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
                stats_dir=stats_dir,
                approver_channel="resident_home",
                approver_verified_by="primary_speaker_session",
                source_ref=build_source_ref(ref_type="proposal_id", ref_id=pid) if pid else build_source_ref(unattributed_reason="people_audit_tool_without_proposal_id"),
                now_utc=ts_now,
            )
        if dec == "reject":
            return reject_people_proposal(
                pid,
                actor=actor,
                reason=rsn,
                library_dir=library_dir,
                proposals_dir=proposals_dir,
                stats_dir=stats_dir,
                now_utc=ts_now,
            )
        if dec == "supersede":
            return supersede_people_proposal(
                pid,
                actor=actor,
                reason=rsn or "superseded",
                library_dir=library_dir,
                proposals_dir=proposals_dir,
                stats_dir=stats_dir,
                now_utc=ts_now,
            )
        return {"ok": False, "error_code": "invalid_decision", "error": f"Unknown decision: {dec!r}"}

    return _handle
