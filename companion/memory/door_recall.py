"""Phase 5 v1 — Multi-Door Recall Tiers & Default-Deny Cross-Door Policy (`companion/memory/door_recall.py`).

Wiring, Seam & Merge-Neutrality Status (Honest Boundaries):
    - **Zero production callers today:** `door_recall.py` is a merge-neutral library +
      test-only policy, indexing, candidate-ranking, audit, and allowlist-governance layer.
    - **No config loader or channel-to-door mapping yet:** `opt_in_flag` strings recorded in
      `DEFAULT_DOOR_RECALL_POLICIES[*].resolved_config` are planned flag names ONLY — there
      is currently no config loader, no Discord/mailbox channel-to-door dispatcher, and no
      runtime enabling code path. Setting those flag names in live config does nothing yet.
    - **Zero resident-facing tools mounted:** Default isolated scaffold `active_tools` remains
      exact `54` (`GEMINI_API_KEY_FREE` unset, default `CompanionSettings`); live resident
      inventories may differ based on chip, environment, or separately opted-in features.
    - **Ephemeral per-process HMAC `query_hash`:** Uses an ephemeral per-process key
      (`os.urandom(32)` generated at import/boot) by default. This supports repeat-query
      correlation within one process lifetime ONLY and is NOT a stable cross-restart or
      cross-process dedupe key (deliberate privacy tradeoff vs persisting a long-lived
      HMAC secret on disk).
    - Exposing any cross-door recall helper or widening any door allowlist requires explicit
      per-resident/Sofia opt-in backed by a Stage 2 approval receipt.

Design Invariants (Phase 5 v1 Contract):
- **Door x content tier separation (default deny):**
  Five named doors (`home`, `discord_living_room`, `discord_residents`,
  `discord_humans_general`, `mailbox_letters`) each carry an explicit `DoorRecallPolicy`
  with `allowed_stores`, `allowed_content_tiers` (`pointer`, `verified_quote`,
  `generated_summary`), caps (`max_candidates`, `max_returned`, `max_chars_per_item`),
  resolved config values, and a deterministic `allowlist_version` digest. Unknown doors
  and unlisted stores fail closed.
- **Pointer default cross-door:**
  Cross-door candidates default strictly to pointer rows (`store`, `id`, `door_id`,
  timestamps, counts). Verbatim text is allowed ONLY for `commitment | refusal | position`
  verified quotes (`continuity_map.verify_quote_row_against_store`), only when the door
  allowlists `verified_quote`, and only for the resident's own words when
  `allow_verbatim_own_words_only=True`. Optional generated summaries sit strictly outside
  `provenance` labelled `generated: True, outside_provenance: True` and are egress-checked.
- **Associative candidates, NEVER silent injections:**
  Index is keyed by door. Allowlist, privacy, owner, and guest filters run **BEFORE**
  scoring so denied items are never scored and never returned. Code withholds first;
  the resident chooses whether to open or speak (`delivery_mode="candidates_not_injected"`).
- **Metadata-only audit on EVERY attempt including refusals (`door_recall_audit.jsonl`):**
  Records `door`, `actor`, `requester`, keyed HMAC-SHA256 `query_hash` (never raw query),
  `window_label`, `stores_queried`, `eligible_candidate_count`, `returned_ids`,
  `withheld_counts` (`not_allowlisted`, `other_owner`, `door_closed`,
  `withheld_confidential`), explicit `miss_count` vs `withheld_total` split, typed
  `outcome`, `allowlist_version`, and per-door Stage 1 `OmissionReceipt`.
- **Hard privacy boundaries:**
  `diary`, `letters` (outside `mailbox_letters`), `confidences`, `credentials`,
  `cosmology`, `scratchpad`, `.env`, `secrets`, `tokens` NEVER cross doors.
  `mailbox_correspondence` is permitted ONLY inside `mailbox_letters` for the resident's
  own correspondence with explicit third-party provenance. Family (`discord_living_room`)
  records never cross to `discord_residents` or `discord_humans_general`. Guest doors are
  strictly scoped to guest sessions and never access primary sessions/stores.
- **Allowlist widening governance:**
  Widening any door allowlist or cap requires an active, committed Stage 2 approval
  receipt covering the exact scope digest; autonomous resident paths cannot widen their
  own door silently.
- **Correction reuse:**
  Reuses Stage 4 append-only corrections (`append_continuity_correction`,
  `revert_continuity_correction`, `read_continuity_corrections`) with side-by-side
  contested flags, owner authority, verified-only `unknown` overwrite, and SHA-verified
  revert.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import os
import re
import threading
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from companion.guards.approval_receipts import (
    build_resolved_effective_scope,
    is_receipt_active,
    receipt_covers_scope,
)
from companion.memory.continuity_map import (
    FORBIDDEN_COMPACTION_STORE_TOKENS,
    VALID_QUOTE_COMMITMENT_KINDS,
    append_continuity_correction,
    assert_compaction_source_allowed,
    assert_egress_safe,
    read_continuity_corrections,
    revert_continuity_correction,
    verify_quote_row_against_store,
)
from companion.memory.omission import OmissionReceipt, render_omission_line
from companion.memory.stats import resolve_stats_dir

DOOR_RECALL_SCHEMA_VERSION = 1
DOOR_RECALL_AUDIT_FILENAME = "door_recall_audit.jsonl"

VALID_RECALL_DOORS: frozenset[str] = frozenset(
    {
        "home",
        "discord_living_room",
        "discord_residents",
        "discord_humans_general",
        "mailbox_letters",
    }
)

VALID_CONTENT_TIERS: frozenset[str] = frozenset(
    {
        "pointer",
        "verified_quote",
        "generated_summary",
    }
)

VALID_WITHHELD_REASONS: frozenset[str] = frozenset(
    {
        "not_allowlisted",
        "other_owner",
        "door_closed",
        "withheld_confidential",
    }
)

VALID_DOOR_RECALL_OUTCOMES: frozenset[str] = frozenset(
    {
        "candidates_returned",
        "miss_no_match",
        "withheld_all",
        "door_closed",
        "silent_by_choice",
    }
)

# Stores that are ALWAYS confidential/forbidden across ALL doors (including mailbox_letters).
ALWAYS_CONFIDENTIAL_STORES: frozenset[str] = frozenset(
    {
        "diary",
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

# Mailbox correspondence is allowed ONLY inside `mailbox_letters` (never crosses out!).
MAILBOX_ONLY_STORES: frozenset[str] = frozenset(
    {
        "mailbox_correspondence",
        "mailbox",
        "letters",
    }
)

# Family-scoped stores cannot cross into non-family Discord doors (`discord_residents`, `discord_humans_general`).
FAMILY_SCOPED_STORES: frozenset[str] = frozenset(
    {
        "discord_living_room_record",
        "porch_summary_living_room",
        "human",
    }
)

_SAFE_TOKEN_RE = re.compile(r"[^a-zA-Z0-9_.:@T/+-]+")
_BOOT_HMAC_KEY: bytes = os.urandom(32)
_AUDIT_LOCK = threading.Lock()


def _now_dt(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def _iso(ts: dt.datetime) -> str:
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")


def _clean_token(value: str, *, max_len: int = 64) -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", str(value or "").strip()).strip("_")
    return cleaned[:max_len]


def hash_door_query(
    query: str,
    *,
    resident_id: str = "",
    hmac_key: bytes | None = None,
) -> str:
    """Compute keyed HMAC-SHA256 of normalized query (never logs raw query text or unsalted SHA-256).

    Key scope: defaults to an **ephemeral per-process** key (`os.urandom(32)` at boot).
    Repeat queries correlate within a single process lifetime only; hashes are NOT stable
    dedupe identifiers across restarts or separate processes (intentional privacy tradeoff
    avoiding a persisted long-lived query-correlation key on disk).
    """
    key = hmac_key if hmac_key is not None else _BOOT_HMAC_KEY
    norm = " ".join(str(query or "").strip().lower().split())
    msg = f"{_clean_token(resident_id, max_len=48)}|{norm}".encode("utf-8")
    return hmac.new(key, msg, hashlib.sha256).hexdigest()[:32]


def _store_is_confidential_for_door(store: str, door: str) -> bool:
    clean = str(store or "").strip().lower()
    if not clean:
        return True
    # Always confidential regardless of door.
    for tok in ALWAYS_CONFIDENTIAL_STORES:
        if tok == clean or f"/{tok}" in clean or f"\\{tok}" in clean or f"{tok}." in clean or f"_{tok}" in clean:
            return True
    # Mailbox/letters are confidential on every door EXCEPT `mailbox_letters`.
    if door != "mailbox_letters":
        for tok in MAILBOX_ONLY_STORES:
            if tok == clean or f"/{tok}" in clean or f"\\{tok}" in clean or f"{tok}." in clean:
                return True
    return False


# ---------------------------------------------------------------------------
# Door x Content Tier Policy (Default Deny + Deterministic Allowlist Version)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class DoorRecallPolicy:
    """Explicit resolved policy for one recall door (default deny)."""

    door_id: str
    enabled: bool = False
    allowed_stores: frozenset[str] = frozenset()
    allowed_content_tiers: frozenset[str] = frozenset({"pointer"})
    max_candidates: int = 20
    max_returned: int = 5
    max_chars_per_item: int = 240
    allow_verbatim_own_words_only: bool = True
    guest_only: bool = False
    resolved_config: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.door_id not in VALID_RECALL_DOORS:
            raise ValueError(
                f"invalid door_id {self.door_id!r}; expected one of {sorted(VALID_RECALL_DOORS)}"
            )
        for st in self.allowed_stores:
            if _store_is_confidential_for_door(st, self.door_id):
                raise PermissionError(
                    f"compaction_forbidden_store: store {st!r} cannot be allowlisted on door {self.door_id!r}"
                )
            if self.door_id in ("discord_residents", "discord_humans_general") and st in FAMILY_SCOPED_STORES:
                raise PermissionError(
                    f"family_store_forbidden_on_non_family_door: store={st!r} door={self.door_id!r}"
                )
        for tier in self.allowed_content_tiers:
            if tier not in VALID_CONTENT_TIERS:
                raise ValueError(
                    f"invalid content_tier {tier!r}; expected one of {sorted(VALID_CONTENT_TIERS)}"
                )

    @property
    def allowlist_version(self) -> str:
        payload = {
            "door_id": self.door_id,
            "enabled": bool(self.enabled),
            "allowed_stores": sorted(self.allowed_stores),
            "allowed_content_tiers": sorted(self.allowed_content_tiers),
            "max_candidates": int(self.max_candidates),
            "max_returned": int(self.max_returned),
            "max_chars_per_item": int(self.max_chars_per_item),
            "allow_verbatim_own_words_only": bool(self.allow_verbatim_own_words_only),
            "guest_only": bool(self.guest_only),
        }
        digest = hashlib.sha256(
            json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return f"alv1_{digest[:16]}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "door_id": self.door_id,
            "enabled": bool(self.enabled),
            "allowed_stores": sorted(self.allowed_stores),
            "allowed_content_tiers": sorted(self.allowed_content_tiers),
            "max_candidates": int(self.max_candidates),
            "max_returned": int(self.max_returned),
            "max_chars_per_item": int(self.max_chars_per_item),
            "allow_verbatim_own_words_only": bool(self.allow_verbatim_own_words_only),
            "guest_only": bool(self.guest_only),
            "allowlist_version": self.allowlist_version,
            "resolved_config": dict(self.resolved_config),
        }


# Merge-neutral default policies: cross-door recall defaults CLOSED (`enabled=False`)
# with strict per-door store allowlists and pointer-default tiers.
DEFAULT_DOOR_RECALL_POLICIES: dict[str, DoorRecallPolicy] = {
    "home": DoorRecallPolicy(
        door_id="home",
        enabled=False,
        allowed_stores=frozenset(
            {
                "turns_primary",
                "positions",
                "threads",
                "interests",
                "mistakes",
                "people",
                "continuity_maps",
            }
        ),
        allowed_content_tiers=frozenset({"pointer", "verified_quote"}),
        max_candidates=30,
        max_returned=8,
        max_chars_per_item=320,
        allow_verbatim_own_words_only=True,
        resolved_config={
            "default_policy": True,
            "opt_in_flag_name_only": "door_recall_home_enabled",
            "runtime_loader_wired": False,
        },
    ),
    "discord_living_room": DoorRecallPolicy(
        door_id="discord_living_room",
        enabled=False,
        allowed_stores=frozenset(
            {
                "porch_summary_living_room",
                "discord_living_room_record",
                "positions",
            }
        ),
        allowed_content_tiers=frozenset({"pointer", "verified_quote"}),
        max_candidates=16,
        max_returned=4,
        max_chars_per_item=200,
        allow_verbatim_own_words_only=True,
        resolved_config={
            "default_policy": True,
            "opt_in_flag_name_only": "door_recall_living_room_enabled",
            "runtime_loader_wired": False,
        },
    ),
    "discord_residents": DoorRecallPolicy(
        door_id="discord_residents",
        enabled=False,
        allowed_stores=frozenset(
            {
                "discord_residents_record",
                "positions",
                "threads",
            }
        ),
        allowed_content_tiers=frozenset({"pointer"}),
        max_candidates=12,
        max_returned=3,
        max_chars_per_item=160,
        allow_verbatim_own_words_only=True,
        resolved_config={
            "default_policy": True,
            "opt_in_flag_name_only": "door_recall_residents_enabled",
            "runtime_loader_wired": False,
        },
    ),
    "discord_humans_general": DoorRecallPolicy(
        door_id="discord_humans_general",
        enabled=False,
        allowed_stores=frozenset(),  # Default deny: zero stores until explicitly approved
        allowed_content_tiers=frozenset({"pointer"}),
        max_candidates=8,
        max_returned=2,
        max_chars_per_item=120,
        allow_verbatim_own_words_only=True,
        resolved_config={
            "default_policy": True,
            "opt_in_flag_name_only": "door_recall_humans_general_enabled",
            "runtime_loader_wired": False,
        },
    ),
    "mailbox_letters": DoorRecallPolicy(
        door_id="mailbox_letters",
        enabled=False,
        allowed_stores=frozenset(
            {
                "mailbox_correspondence",
                "people",
            }
        ),
        allowed_content_tiers=frozenset({"pointer", "verified_quote"}),
        max_candidates=16,
        max_returned=4,
        max_chars_per_item=240,
        allow_verbatim_own_words_only=True,
        resolved_config={
            "default_policy": True,
            "opt_in_flag_name_only": "door_recall_mailbox_enabled",
            "runtime_loader_wired": False,
        },
    ),
}


def get_default_door_policy(door_id: str) -> DoorRecallPolicy | None:
    return DEFAULT_DOOR_RECALL_POLICIES.get(str(door_id or "").strip())


# ---------------------------------------------------------------------------
# Allowlist Widening Governance (Requires Stage 2 Approval Receipt Scope Digest)
# ---------------------------------------------------------------------------


def build_door_widening_scope(
    *,
    old_policy: DoorRecallPolicy,
    proposed_policy: DoorRecallPolicy,
    entity_slug: str = "",
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Build exact Stage 2 `resolved_effective_scope` for widening a door allowlist/cap."""
    if old_policy.door_id != proposed_policy.door_id:
        raise ValueError("old_policy and proposed_policy must refer to the same door_id")
    added_stores = sorted(proposed_policy.allowed_stores - old_policy.allowed_stores)
    added_tiers = sorted(proposed_policy.allowed_content_tiers - old_policy.allowed_content_tiers)
    return build_resolved_effective_scope(
        surface="door_recall_allowlist",
        target_path=f"config/door_recall/{old_policy.door_id}.json",
        operation="widen_door_allowlist",
        entity_slug=entity_slug,
        effective_flags={
            "door_id": old_policy.door_id,
            "old_allowlist_version": old_policy.allowlist_version,
            "new_allowlist_version": proposed_policy.allowlist_version,
            "enabled": bool(proposed_policy.enabled),
            "added_stores": added_stores,
            "added_tiers": added_tiers,
            "max_candidates": int(proposed_policy.max_candidates),
            "max_returned": int(proposed_policy.max_returned),
            "max_chars_per_item": int(proposed_policy.max_chars_per_item),
            "allow_verbatim_own_words_only": bool(proposed_policy.allow_verbatim_own_words_only),
        },
        now_utc=_now_dt(now_utc),
    )


def _is_policy_widening(old_p: DoorRecallPolicy, new_p: DoorRecallPolicy) -> bool:
    if not old_p.enabled and new_p.enabled:
        return True
    if not new_p.allowed_stores.issubset(old_p.allowed_stores):
        return True
    if not new_p.allowed_content_tiers.issubset(old_p.allowed_content_tiers):
        return True
    if int(new_p.max_candidates) > int(old_p.max_candidates):
        return True
    if int(new_p.max_returned) > int(old_p.max_returned):
        return True
    if int(new_p.max_chars_per_item) > int(old_p.max_chars_per_item):
        return True
    if old_p.allow_verbatim_own_words_only and not new_p.allow_verbatim_own_words_only:
        return True
    return False


def widen_door_allowlist(
    *,
    old_policy: DoorRecallPolicy,
    proposed_policy: DoorRecallPolicy,
    actor_channel: str,
    approval_receipt_id: str = "",
    entity_slug: str = "",
    approvals_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Validate and authorize a door recall policy transition.

    - Narrowing/disabling is permitted safely without widening approval.
    - Widening (`enabled False->True`, new store/tier, higher cap, relaxing own-words-only):
      1. Hard-refuses `actor_channel == "autonomous_path"` (resident cannot widen own door silently).
      2. Requires an active, committed Stage 2 approval receipt covering the exact widening scope digest.
    """
    if old_policy.door_id != proposed_policy.door_id:
        raise ValueError("old_policy and proposed_policy must have identical door_id")

    widening = _is_policy_widening(old_policy, proposed_policy)
    if not widening:
        return {
            "approved": True,
            "widening": False,
            "door_id": proposed_policy.door_id,
            "old_allowlist_version": old_policy.allowlist_version,
            "new_allowlist_version": proposed_policy.allowlist_version,
            "policy": proposed_policy,
        }

    if str(actor_channel or "").strip() == "autonomous_path":
        raise PermissionError(
            f"resident_cannot_widen_own_door_silently: door={proposed_policy.door_id!r}"
        )

    rid = str(approval_receipt_id or "").strip()
    if not rid:
        raise PermissionError(
            f"door_widening_requires_valid_approval_receipt: door={proposed_policy.door_id!r}"
        )
    active, active_reason = is_receipt_active(rid, approvals_dir=approvals_dir)
    if not active:
        raise PermissionError(
            f"door_widening_requires_valid_approval_receipt: receipt={rid!r} state={active_reason!r}"
        )

    expected_scope = build_door_widening_scope(
        old_policy=old_policy,
        proposed_policy=proposed_policy,
        entity_slug=entity_slug,
        now_utc=now_utc,
    )
    covers, cover_reason = receipt_covers_scope(
        rid,
        current_resolved_scope=expected_scope,
        approvals_dir=approvals_dir,
    )
    if not covers:
        raise PermissionError(
            f"door_widening_scope_mismatch: receipt={rid!r} reason={cover_reason!r}"
        )

    return {
        "approved": True,
        "widening": True,
        "approval_receipt_id": rid,
        "door_id": proposed_policy.door_id,
        "old_allowlist_version": old_policy.allowlist_version,
        "new_allowlist_version": proposed_policy.allowlist_version,
        "scope_digest": expected_scope,
        "policy": proposed_policy,
    }


# ---------------------------------------------------------------------------
# Door-Keyed Index & Filter-Before-Scoring Candidate Retrieval
# ---------------------------------------------------------------------------


class DoorRecallIndex:
    """In-memory recall index strictly keyed by `door_id` (associative candidates, not injections)."""

    def __init__(self) -> None:
        self._by_door: dict[str, list[dict[str, Any]]] = {d: [] for d in sorted(VALID_RECALL_DOORS)}

    def add_item(
        self,
        *,
        door_id: str,
        item_id: str,
        store: str,
        owner_id: str,
        timestamp_utc: str,
        searchable_tokens: Sequence[str] = (),
        counts: Mapping[str, int] | None = None,
        source_ref: Mapping[str, Any] | None = None,
        quote_row: Mapping[str, Any] | None = None,
        quote_author_id: str = "",
        generated_summary: str = "",
        third_party_provenance: Mapping[str, Any] | None = None,
        participants: Sequence[str] = (),
        guest_owner_username: str = "",
        session_id: str = "",
        is_confidential: bool = False,
    ) -> dict[str, Any]:
        if door_id not in VALID_RECALL_DOORS:
            raise ValueError(f"invalid door_id: {door_id!r}")
        clean_owner = _clean_token(owner_id, max_len=64)
        if not clean_owner:
            raise ValueError("owner_id must be non-empty (unowned items refused default-deny)")
        entry: dict[str, Any] = {
            "door_id": door_id,
            "id": _clean_token(item_id, max_len=64),
            "store": _clean_token(store, max_len=64),
            "owner_id": clean_owner,
            "timestamp_utc": str(timestamp_utc or "").strip(),
            "searchable_tokens": [str(t).strip().lower() for t in searchable_tokens if str(t).strip()],
            "counts": {
                _clean_token(str(k), max_len=32): max(0, int(v))
                for k, v in (counts or {}).items()
                if k and v is not None
            },
            "source_ref": dict(source_ref or {}),
            "quote_row": dict(quote_row) if isinstance(quote_row, Mapping) else None,
            "quote_author_id": _clean_token(quote_author_id, max_len=64),
            "generated_summary": str(generated_summary or "").strip(),
            "third_party_provenance": (
                dict(third_party_provenance)
                if isinstance(third_party_provenance, Mapping)
                else None
            ),
            "participants": [_clean_token(str(p), max_len=64) for p in participants if p],
            "guest_owner_username": _clean_token(guest_owner_username, max_len=64).lower(),
            "session_id": _clean_token(session_id, max_len=64),
            "is_confidential": bool(is_confidential),
        }
        self._by_door[door_id].append(entry)
        return entry

    def items_for_door(self, door_id: str) -> list[dict[str, Any]]:
        return list(self._by_door.get(door_id, ()))


def _default_score_item(query_tokens: set[str], item: Mapping[str, Any]) -> float:
    item_tokens = set(item.get("searchable_tokens") or ())
    if not query_tokens or not item_tokens:
        return 0.0
    overlap = len(query_tokens & item_tokens)
    if overlap == 0:
        return 0.0
    return round(overlap / float(len(query_tokens)), 4)


def _append_door_recall_audit(
    record: dict[str, Any],
    *,
    stats_dir: str | Path | None = None,
) -> bool:
    try:
        sdir = resolve_stats_dir(stats_dir)
        sdir.mkdir(parents=True, exist_ok=True)
        apath = sdir / DOOR_RECALL_AUDIT_FILENAME
        line = json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n"
        with _AUDIT_LOCK:
            with apath.open("a", encoding="utf-8") as fh:
                fh.write(line)
        return True
    except OSError:
        return False


def query_door_recall(
    *,
    index: DoorRecallIndex,
    door_id: str,
    policy: DoorRecallPolicy | None,
    query: str,
    resident_id: str,
    actor: str,
    requester: str,
    requested_content_tier: str = "pointer",
    window_label: str = "active",
    min_score: float = 0.01,
    is_guest: bool = False,
    guest_username: str = "",
    guest_session_ids: Sequence[str] = (),
    resident_chose_silence: bool = False,
    scorer: Callable[[set[str], Mapping[str, Any]], float] | None = None,
    turns_db_path: str | Path | None = None,
    turns_con: Any = None,
    stats_dir: str | Path | None = None,
    hmac_key: bytes | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Query associative recall candidates for one door, enforcing allowlist BEFORE scoring.

    - Returns candidates ONLY (`delivery_mode="candidates_not_injected"`), never silent injection.
    - Writes metadata-only audit entry to `door_recall_audit.jsonl` for EVERY attempt (including
      refusals and closed doors) with keyed HMAC `query_hash` (never raw query text!).
    """
    ts_dt = _now_dt(now_utc)
    ts_iso = _iso(ts_dt)
    aid = f"dra_{ts_dt.strftime('%Y%m%dT%H%M%SZ')}_{uuid.uuid4().hex[:6]}"
    q_hash = hash_door_query(query, resident_id=resident_id, hmac_key=hmac_key)
    clean_door = _clean_token(door_id, max_len=48)
    clean_resident = _clean_token(resident_id, max_len=64)
    clean_guest = _clean_token(guest_username, max_len=64).lower()
    guest_sess_set = {_clean_token(str(s), max_len=64) for s in guest_session_ids if s}
    req_tier = str(requested_content_tier or "pointer").strip()
    if req_tier not in VALID_CONTENT_TIERS:
        req_tier = "pointer"

    withheld_counts: dict[str, int] = {k: 0 for k in sorted(VALID_WITHHELD_REASONS)}

    def _finalize(
        *,
        outcome: str,
        candidates: list[dict[str, Any]],
        eligible_count: int,
        miss_count: int,
        capped_count: int,
        stores_queried: list[str],
        allowlist_ver: str,
    ) -> dict[str, Any]:
        withheld_total = sum(withheld_counts.values())
        omitted_total = withheld_total + capped_count
        reasons: list[str] = []
        if withheld_counts["door_closed"] > 0:
            reasons.append("door_closed")
        if withheld_counts["not_allowlisted"] > 0:
            reasons.append("not_allowlisted")
        if withheld_counts["other_owner"] > 0:
            reasons.append("other_owner")
        if withheld_counts["withheld_confidential"] > 0:
            reasons.append("withheld_confidential")
        if capped_count > 0:
            reasons.append("door_return_cap")

        omission = OmissionReceipt(
            surface="door_recall",
            items_total=len(candidates) + omitted_total,
            items_kept=len(candidates),
            items_omitted=omitted_total,
            max_items_bound=int(policy.max_returned) if policy is not None else 0,
            trimmed_reasons=tuple(reasons),
            bounds={
                "door_id": clean_door,
                "withheld_not_allowlisted": withheld_counts["not_allowlisted"],
                "withheld_other_owner": withheld_counts["other_owner"],
                "withheld_door_closed": withheld_counts["door_closed"],
                "withheld_confidential": withheld_counts["withheld_confidential"],
                "capped_by_door_limit": capped_count,
            },
        )
        returned_ids = [str(c["id"]) for c in candidates]
        audit_rec: dict[str, Any] = {
            "schema_version": DOOR_RECALL_SCHEMA_VERSION,
            "audit_id": aid,
            "timestamp_utc": ts_iso,
            "door": clean_door,
            "actor": _clean_token(actor, max_len=64),
            "requester": _clean_token(requester, max_len=64),
            "query_hash": q_hash,
            "window_label": _clean_token(window_label, max_len=48),
            "stores_queried": sorted(set(stores_queried)),
            "eligible_candidate_count": int(eligible_count),
            "returned_ids": returned_ids,
            "withheld_counts": dict(withheld_counts),
            "withheld_total": withheld_total,
            "miss_count": int(miss_count),
            "miss_vs_withheld": {
                "miss_count": int(miss_count),
                "withheld_total": withheld_total,
            },
            "outcome": outcome,
            "allowlist_version": allowlist_ver,
            "omission_receipt": omission.to_dict(),
        }
        audit_written = _append_door_recall_audit(audit_rec, stats_dir=stats_dir)
        return {
            "schema_version": DOOR_RECALL_SCHEMA_VERSION,
            "delivery_mode": "candidates_not_injected",
            "resident_chooses_open_or_speak": True,
            "door": clean_door,
            "outcome": outcome,
            "candidates": candidates,
            "returned_ids": returned_ids,
            "eligible_candidate_count": int(eligible_count),
            "miss_count": int(miss_count),
            "withheld_counts": dict(withheld_counts),
            "withheld_total": withheld_total,
            "allowlist_version": allowlist_ver,
            "omission_receipt": omission.to_dict(),
            "omission_line": render_omission_line(omission),
            "audit": audit_rec,
            "audit_written": audit_written,
        }

    # Explicit resident-chosen silence is a complete typed outcome (zero scoring, audited).
    if resident_chose_silence:
        return _finalize(
            outcome="silent_by_choice",
            candidates=[],
            eligible_count=0,
            miss_count=0,
            capped_count=0,
            stores_queried=[],
            allowlist_ver=policy.allowlist_version if policy is not None else "door_unknown",
        )

    # Default deny: unknown door, missing policy, or disabled door -> `door_closed` (0 items scored!).
    raw_items = index.items_for_door(clean_door) if clean_door in VALID_RECALL_DOORS else []
    if clean_door not in VALID_RECALL_DOORS or policy is None or not policy.enabled or policy.door_id != clean_door:
        withheld_counts["door_closed"] = len(raw_items)
        return _finalize(
            outcome="door_closed",
            candidates=[],
            eligible_count=0,
            miss_count=0,
            capped_count=0,
            stores_queried=[],
            allowlist_ver=policy.allowlist_version if policy is not None else "door_closed_no_policy",
        )

    # Phase 1: FILTER ALLOWLIST, PRIVACY, OWNER & GUEST WALL **BEFORE** ANY SCORING!
    eligible_items: list[dict[str, Any]] = []
    stores_queried: set[str] = set()
    for item in raw_items:
        store = str(item.get("store") or "")
        # 1a. Confidential / forbidden privacy stores NEVER pass (and NEVER get scored!).
        if bool(item.get("is_confidential")) or _store_is_confidential_for_door(store, clean_door):
            withheld_counts["withheld_confidential"] += 1
            continue

        # 1b. Family content NEVER crosses into non-family Discord doors!
        if clean_door in ("discord_residents", "discord_humans_general") and store in FAMILY_SCOPED_STORES:
            withheld_counts["not_allowlisted"] += 1
            continue

        # 1c. Explicit door store allowlist (default deny).
        if store not in policy.allowed_stores:
            withheld_counts["not_allowlisted"] += 1
            continue

        # 1d. Guest door isolation: guests ONLY see their own guest sessions/records!
        if is_guest:
            item_guest = str(item.get("guest_owner_username") or "").lower()
            item_sess = str(item.get("session_id") or "")
            if not clean_guest or item_guest != clean_guest:
                withheld_counts["other_owner"] += 1
                continue
            if guest_sess_set and item_sess and item_sess not in guest_sess_set:
                withheld_counts["other_owner"] += 1
                continue
        else:
            # 1e. Resident ownership / mailbox correspondence check (unowned items ALWAYS withheld default-deny!).
            item_owner = str(item.get("owner_id") or "").strip()
            participants = set(item.get("participants") or ())
            if clean_door == "mailbox_letters" and store in MAILBOX_ONLY_STORES:
                if not item_owner or (clean_resident not in participants and item_owner != clean_resident):
                    withheld_counts["other_owner"] += 1
                    continue
            elif not item_owner or item_owner != clean_resident:
                withheld_counts["other_owner"] += 1
                continue

        stores_queried.add(store)
        eligible_items.append(item)

    # Bound pre-scoring candidate pool by door's `max_candidates` cap.
    capped_by_pool = max(0, len(eligible_items) - int(policy.max_candidates))
    pool = eligible_items[: int(policy.max_candidates)]

    if not pool:
        outcome = "withheld_all" if sum(withheld_counts.values()) > 0 else "miss_no_match"
        return _finalize(
            outcome=outcome,
            candidates=[],
            eligible_count=0,
            miss_count=0,
            capped_count=0,
            stores_queried=sorted(stores_queried),
            allowlist_ver=policy.allowlist_version,
        )

    # Phase 2: SCORE ONLY ALLOWLISTED ELIGIBLE ITEMS!
    q_tokens = {tok for tok in re.findall(r"[a-z0-9_]+", str(query or "").lower()) if tok}
    score_fn = scorer if scorer is not None else _default_score_item
    scored: list[tuple[float, dict[str, Any]]] = []
    miss_count = 0
    for item in pool:
        sc = float(score_fn(q_tokens, item))
        if sc >= float(min_score):
            scored.append((sc, item))
        else:
            miss_count += 1

    scored.sort(key=lambda pair: (-pair[0], str(pair[1].get("id") or "")))
    capped_by_return = max(0, len(scored) - int(policy.max_returned))
    kept_pairs = scored[: int(policy.max_returned)]

    # Phase 3: RENDER POINTER-DEFAULT CANDIDATES (with strict content-tier enforcement).
    effective_tier = req_tier if req_tier in policy.allowed_content_tiers else "pointer"
    candidates: list[dict[str, Any]] = []
    for sc, item in kept_pairs:
        cand: dict[str, Any] = {
            "id": str(item["id"]),
            "door_id": clean_door,
            "content_tier": "pointer",
            "row_kind": "pointer",
            "score": round(sc, 4),
            "timestamp_utc": str(item.get("timestamp_utc") or ""),
            "counts": dict(item.get("counts") or {}),
            "provenance": {
                "store": str(item["store"]),
                "id": str(item["id"]),
                "door_id": clean_door,
                "source_ref": dict(item.get("source_ref") or {}),
                "contains_generated_prose": False,
                **(
                    {"third_party_provenance": dict(item["third_party_provenance"])}
                    if clean_door == "mailbox_letters" and isinstance(item.get("third_party_provenance"), dict)
                    else {}
                ),
            },
        }

        # Verbatim quote ONLY if door allowlists `verified_quote`, commitment/refusal/position,
        # own words when required, AND verified against stored turns.sqlite!
        if effective_tier == "verified_quote" and isinstance(item.get("quote_row"), dict):
            qrow = item["quote_row"]
            ck = str(qrow.get("commitment_kind") or "")
            q_author = str(item.get("quote_author_id") or "")
            own_words_ok = (not policy.allow_verbatim_own_words_only) or (q_author == clean_resident)
            if ck in VALID_QUOTE_COMMITMENT_KINDS and own_words_ok:
                try:
                    verify_quote_row_against_store(
                        qrow, turns_db_path=turns_db_path, turns_con=turns_con
                    )
                    qtxt = str(qrow.get("verbatim_text") or "")[: int(policy.max_chars_per_item)]
                    assert_egress_safe(qtxt)
                    cand["content_tier"] = "verified_quote"
                    cand["row_kind"] = "quote"
                    cand["is_quote"] = True
                    cand["commitment_kind"] = ck
                    cand["verbatim_text"] = qtxt
                    cand["quote_provenance"] = dict(qrow.get("provenance") or {})
                except (ValueError, PermissionError):
                    # Fail closed back to pointer-only row!
                    pass

        # Generated summary ONLY if door allowlists `generated_summary`, strictly outside provenance & egress-checked!
        if effective_tier == "generated_summary" and item.get("generated_summary"):
            gtxt = str(item["generated_summary"])[: int(policy.max_chars_per_item)]
            try:
                safe_g = assert_egress_safe(gtxt)
                cand["content_tier"] = "generated_summary"
                cand["generated_summary"] = {
                    "generated": True,
                    "outside_provenance": True,
                    "egress_checked": True,
                    "text": safe_g,
                }
            except PermissionError:
                pass

        candidates.append(cand)

    if candidates:
        outcome = "candidates_returned"
    elif sum(withheld_counts.values()) > 0 and miss_count == 0:
        outcome = "withheld_all"
    else:
        outcome = "miss_no_match"

    return _finalize(
        outcome=outcome,
        candidates=candidates,
        eligible_count=len(eligible_items),
        miss_count=miss_count,
        capped_count=capped_by_pool + capped_by_return,
        stores_queried=sorted(stores_queried),
        allowlist_ver=policy.allowlist_version,
    )


__all__ = [
    "ALWAYS_CONFIDENTIAL_STORES",
    "DEFAULT_DOOR_RECALL_POLICIES",
    "DOOR_RECALL_AUDIT_FILENAME",
    "DOOR_RECALL_SCHEMA_VERSION",
    "FAMILY_SCOPED_STORES",
    "MAILBOX_ONLY_STORES",
    "VALID_CONTENT_TIERS",
    "VALID_DOOR_RECALL_OUTCOMES",
    "VALID_RECALL_DOORS",
    "VALID_WITHHELD_REASONS",
    "DoorRecallIndex",
    "DoorRecallPolicy",
    "append_continuity_correction",
    "build_door_widening_scope",
    "get_default_door_policy",
    "hash_door_query",
    "query_door_recall",
    "read_continuity_corrections",
    "revert_continuity_correction",
    "widen_door_allowlist",
]
