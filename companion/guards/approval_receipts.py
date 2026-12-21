"""Canonical Approval Receipts (Stage 2 Governance Plumbing).

Design Invariants (Azoth, Morgana & Sofia Stage 2 Rulings & Follow-Up Hardening):
- **Canonical index, never duplicate truth:** Stores ONLY identifiers (`receipt_id`,
  `op_key`, `draft_id`, `change_id`, `proposal_id`, `suggestion_id`, `changelog_id`),
  cryptographic digests (`payload_sha256`, `before_sha256`, `after_sha256`,
  `fingerprint_sha256`, `resolved_scope_sha256`), and metadata. ZERO payload prose,
  ZERO secrets (secret references `env:...`/`vault:...`/`keyring:...` only).
- **Stage 1 post-write verification on every receipt write:** `begin_approval_receipt`,
  `commit_approval_receipt`, `abort_approval_receipt`, and `revoke_approval_receipt`
  (both new `rev_*.json` and target `apr_*.json` flip) independently re-read persisted
  bytes via `verify_written_file(...)`, restore prior bytes on failure when updating an
  existing receipt file, record typed failure diagnostics, and raise typed / compound errors.
- **Resolved effective scope at approval moment:** Freezes the resolved effective
  channels, flags, target_path, operation, and secret references at the instant of
  approval (`resolved_scope_sha256`). Any later allowlist/scope edit is NOT covered
  by an old receipt (`receipt_covers_scope(...)` returns `(False, "scope_drift_not_covered_by_receipt")`).
- **Crash-safe two-phase boundary & revocation authority:**
  - `begin_approval_receipt(...)` writes `status="pending"` BEFORE live write;
    `commit_approval_receipt(...)` flips to `status="committed"` INSIDE the operation
    boundary after live write; `abort_approval_receipt(...)` flips to `status="aborted"` on failure.
  - `revoke_approval_receipt(...)` writes & verifies the committed `rev_*.json` FIRST,
    then updates the target `apr_*.json`. `is_receipt_active(...)` and resident listings
    check BOTH the target's `revoked_by_receipt_id` field AND any committed `rev_*.json`
    referencing the target, so a crash strictly between those two writes still renders the
    committed revocation immediately effective on the very next call.
- **Strict writer separation (no magic-string bypass):** Approval writers and revocation
  writers are separately allowlisted. `companion.memory.autonomy` may ONLY emit
  `autonomous_path` approval receipts and can NEVER stamp host channels under any argument.
  Host-initiated revocation of an autonomous change uses the dedicated narrow entry point
  `revoke_autonomous_change_receipt(...)`, which is authorized ONLY for revocations.
- **Explicit harness-stamped source_ref:** Never allows silent null/empty. Unattributed
  actions must carry `attributed=False`, `ref_type="unattributed"`, and a non-empty
  `unattributed_reason`.
- **Honest Clause VI / Resident Refusal semantics:** Approval receipts NEVER override
  resident refusal or Clause VI protections. Each receipt records honestly whether the
  caller actually verified live refusal state (`clause_vi_enforcement`:
  `"checked_by_caller"` vs `"recorded_statement_only"`). Passing `resident_refused=True`
  hard-raises `PermissionError("clause_vi_resident_refusal_cannot_be_overridden")`.
- **Reconciliation visibility:** Default resident listing (`list_resident_approval_receipts`)
  returns an envelope surfacing `pending_count`, `pending_receipt_ids`, `aborted_count`,
  and `needs_reconciliation` (metadata only, zero payload/secrets).
- **No default expiry:** `expires_at_utc` is always `None` by default. Optional
  `review_date_utc` is strictly prompt-only (no auto-expire, no auto-renew).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import uuid
from pathlib import Path
from typing import Any

from companion.config import get_data_dir
from companion.guards.write_verifier import (
    _atomic_write_bytes_direct,
    format_verification_failure_message,
    record_typed_write_failure,
    restore_backup_and_verify,
    snapshot_file_sha256_readonly,
    verify_written_file,
)
from companion.logging_store import log_companion_event

APPROVAL_RECEIPT_SCHEMA_VERSION = 1

CLAUSE_VI_NON_OVERRIDE_STATEMENT = (
    "Recorded non-override policy: approval receipts record authorized scope only and NEVER "
    "override resident refusal or Clause VI protections. Refusal-state enforcement occurs "
    "only where `clause_vi_enforcement == 'checked_by_caller'`."
)
REVIEW_DATE_SEMANTICS = "prompt_only_no_auto_expire_no_auto_renew"

HOST_APPROVAL_CHANNELS: frozenset[str] = frozenset({"web_host", "discord_host", "cli_host"})
ALL_APPROVER_CHANNELS: frozenset[str] = frozenset(
    {"web_host", "discord_host", "cli_host", "autonomous_path", "resident_home"}
)
AUTONOMOUS_WRITER_SOURCES: frozenset[str] = frozenset(
    {"self_reflection", "tune", "dreamcycle", "idle_thoughts", "chat_tool", "autonomous"}
)

# Explicit writer allowlist for APPROVAL receipts (`begin_approval_receipt`).
# Note:
# - `companion.memory.autonomy` is STRICTLY restricted to `autonomous_path` ONLY
#   (zero host channels; no magic-string bypass).
# - No broad wildcard `ALL_APPROVER_CHANNELS` writer exists; standing host opt-ins use
#   the narrow host-only writer `companion.guards.approval_receipts.standing_opt_in`.
AUTHORIZED_APPROVAL_WRITERS: dict[str, frozenset[str]] = {
    "companion.memory.promotion": frozenset({"web_host", "cli_host", "discord_host"}),
    "companion.memory.shelf_proposals": frozenset({"web_host", "cli_host"}),
    "companion.memory.people_lookup": frozenset({"web_host", "cli_host", "resident_home"}),
    "companion.discord.memory_proposals": frozenset({"web_host", "cli_host", "discord_host"}),
    "companion.discord.porch_summary": frozenset({"web_host", "cli_host"}),
    "companion.memory.autonomy": frozenset({"autonomous_path"}),
    "companion.guards.approval_receipts.standing_opt_in": frozenset({"web_host", "cli_host"}),
}

# Separate narrow writer allowlist for REVOCATION receipts (`revoke_approval_receipt`).
# None of these writers may emit approval receipts via `begin_approval_receipt`.
AUTHORIZED_REVOCATION_WRITERS: dict[str, frozenset[str]] = {
    "companion.guards.approval_receipts.host_revoke": frozenset({"web_host", "cli_host"}),
    "companion.guards.approval_receipts.host_revert": frozenset({"web_host", "cli_host"}),
    "companion.guards.approval_receipts.resident_revoke": frozenset({"resident_home"}),
}

# Backward-compatible read-only alias enumerating all approval writers.
AUTHORIZED_RECEIPT_WRITERS: dict[str, frozenset[str]] = dict(AUTHORIZED_APPROVAL_WRITERS)

VALID_SOURCE_REF_TYPES: frozenset[str] = frozenset(
    {"turn_id", "message_id", "suggestion_id", "draft_id", "proposal_id", "change_id", "unattributed"}
)

_RECEIPT_ID_RE = re.compile(r"^(apr|rev)_[0-9a-f]{12}$")
_SECRET_REF_RE = re.compile(r"^(env|vault|keyring):[A-Za-z0-9_.:/-]{1,80}$")
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _now_dt(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def _canonical_sha256(obj: Any) -> str:
    raw = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def digest_payload(payload: Any) -> str:
    """Compute a SHA-256 digest of a payload without retaining any payload text."""
    if isinstance(payload, (bytes, bytearray)):
        return hashlib.sha256(bytes(payload)).hexdigest()
    if isinstance(payload, str):
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()
    return _canonical_sha256(payload)


def resolve_approvals_dir(
    approvals_dir: str | Path | None = None,
    *,
    fallback_base: str | Path | None = None,
) -> Path:
    if approvals_dir is not None:
        return Path(approvals_dir)
    if fallback_base is not None:
        return Path(fallback_base) / "approvals"
    return get_data_dir() / "approvals"


def infer_sibling_approvals_dir(*paths: str | Path | None) -> Path | None:
    """Derive an isolated `<data_root>/approvals` dir when callers pass custom `tmp_path` dirs."""
    for p in paths:
        if p is None:
            continue
        pp = Path(p)
        if pp.name in (
            "library",
            "drafts",
            "changes",
            "backups",
            "shelf",
            "shelf_proposals",
            "people_proposals",
            "discord",
            "stats",
            "logs",
        ):
            return pp.parent / "approvals"
        return pp / "approvals"
    return None


def _infer_sibling_stats_and_logs(approvals_dir: Path, logs_dir: str | Path | None = None) -> tuple[Path | None, Path | None]:
    parent = approvals_dir.parent if approvals_dir.name == "approvals" else None
    eff_stats = (parent / "stats") if parent is not None else None
    eff_logs = Path(logs_dir) if logs_dir is not None else ((parent / "logs") if parent is not None else None)
    return eff_stats, eff_logs


def _write_and_verify_receipt_file(
    rpath: Path,
    receipt_obj: dict[str, Any],
    *,
    operation: str,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Atomically write receipt JSON and independently verify persisted bytes via Stage 1 verifier.

    If an existing receipt file was being updated and verification fails, restores the prior
    bytes and independently verifies the rollback before raising a typed / compound error.
    """
    ts_dt = _now_dt(now_utc)
    payload_bytes = (
        json.dumps(receipt_obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n"
    ).encode("utf-8")
    target_label = f"data/approvals/{rpath.name}"
    before_sha = snapshot_file_sha256_readonly(rpath)
    before_bytes: bytes | None = None
    if rpath.is_file():
        try:
            before_bytes = rpath.read_bytes()
        except OSError:
            before_bytes = None

    _atomic_write_bytes_direct(rpath, payload_bytes)
    verification = verify_written_file(
        rpath,
        payload_bytes,
        target_label=target_label,
        before_sha256=before_sha,
        require_valid_json=True,
        now_utc=ts_dt,
    )
    if not verification.verified:
        rollback_receipt = restore_backup_and_verify(
            target_path=rpath,
            backup_bytes=before_bytes,
            target_label=target_label,
            require_valid_json=True,
            now_utc=ts_dt,
        )
        eff_stats, eff_logs = _infer_sibling_stats_and_logs(rpath.parent, logs_dir=logs_dir)
        record_typed_write_failure(
            engine="approval_receipts",
            operation=operation,
            target_label=target_label,
            failure_class=verification.verdict,
            error_code=verification.error_code,
            expected_sha256=verification.expected_sha256,
            observed_sha256=verification.observed_sha256,
            rollback_receipt=rollback_receipt,
            stats_dir=eff_stats,
            logs_dir=eff_logs,
            now_utc=ts_dt,
        )
        raise RuntimeError(format_verification_failure_message(verification, rollback_receipt))
    return verification.to_dict()


def _validate_secret_refs(secret_refs: list[str] | tuple[str, ...] | None) -> list[str]:
    cleaned: list[str] = []
    for raw in secret_refs or ():
        s = str(raw or "").strip()
        if not s:
            continue
        if not _SECRET_REF_RE.fullmatch(s):
            raise ValueError(
                "raw_secret_not_allowed_in_approval_receipt: secret_refs must use "
                "reference tokens like 'env:NAME', 'vault:NAME', or 'keyring:NAME'"
            )
        if s not in cleaned:
            cleaned.append(s)
    cleaned.sort()
    return cleaned


def build_source_ref(
    *,
    ref_type: str = "",
    ref_id: str = "",
    unattributed_reason: str = "",
) -> dict[str, Any]:
    """Build an explicit harness-stamped source_ref. Never permits silent null/empty."""
    clean_id = str(ref_id or "").strip()[:120]
    clean_type = str(ref_type or "").strip().lower()
    clean_reason = " ".join(str(unattributed_reason or "").split()).strip()[:160]

    if clean_id:
        if clean_type not in VALID_SOURCE_REF_TYPES or clean_type == "unattributed":
            raise ValueError(
                f"invalid source_ref ref_type {clean_type!r} for attributed ref_id"
            )
        return {
            "attributed": True,
            "ref_type": clean_type,
            "ref_id": clean_id,
            "unattributed_reason": "",
        }

    if not clean_reason:
        raise ValueError(
            "unattributed approval receipt requires an explicit non-empty unattributed_reason "
            "(silent null source_ref is forbidden)"
        )
    return {
        "attributed": False,
        "ref_type": "unattributed",
        "ref_id": "",
        "unattributed_reason": clean_reason,
    }


def build_resolved_effective_scope(
    *,
    surface: str,
    target_path: str,
    operation: str,
    entity_slug: str = "",
    effective_channels: list[str] | tuple[str, ...] | None = None,
    effective_flags: dict[str, Any] | None = None,
    secret_refs: list[str] | tuple[str, ...] | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Freeze the exact resolved effective scope at the moment of approval."""
    ts_iso = _now_dt(now_utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    clean_channels = sorted({str(c).strip() for c in (effective_channels or ()) if str(c).strip()})
    clean_flags: dict[str, Any] = {}
    if isinstance(effective_flags, dict):
        for k in sorted(effective_flags.keys()):
            v = effective_flags[k]
            if isinstance(v, (bool, int, float)) or v is None:
                clean_flags[str(k)] = v
            elif isinstance(v, str):
                clean_flags[str(k)] = v.strip()[:80]
            elif isinstance(v, (list, tuple, set)):
                clean_flags[str(k)] = sorted(str(x).strip()[:80] for x in v if str(x).strip())
    clean_secret_refs = _validate_secret_refs(secret_refs)
    core = {
        "surface": str(surface or "unknown").strip()[:64],
        "entity_slug": str(entity_slug or "").strip()[:64],
        "target_path": str(target_path or "").strip()[:200],
        "operation": str(operation or "").strip()[:64],
        "effective_channels": clean_channels,
        "effective_flags": clean_flags,
        "secret_refs": clean_secret_refs,
    }
    return {
        **core,
        "resolved_at_utc": ts_iso,
        "resolved_scope_sha256": _canonical_sha256(core),
    }


def compute_resolved_scope_sha256(resolved_scope: dict[str, Any]) -> str:
    """Recompute the canonical scope digest for drift comparison."""
    core = {
        "surface": str(resolved_scope.get("surface") or "unknown").strip()[:64],
        "entity_slug": str(resolved_scope.get("entity_slug") or "").strip()[:64],
        "target_path": str(resolved_scope.get("target_path") or "").strip()[:200],
        "operation": str(resolved_scope.get("operation") or "").strip()[:64],
        "effective_channels": sorted(
            {str(c).strip() for c in (resolved_scope.get("effective_channels") or ()) if str(c).strip()}
        ),
        "effective_flags": dict(resolved_scope.get("effective_flags") or {}),
        "secret_refs": _validate_secret_refs(resolved_scope.get("secret_refs")),
    }
    return _canonical_sha256(core)


def _compute_scope_fingerprint(
    *,
    target_path: str,
    operation: str,
    revision: int | str | None,
    payload_sha256: str,
    before_sha256: str,
    after_sha256: str,
    backup_path: str,
) -> dict[str, Any]:
    backup_label = Path(backup_path).name[:120] if str(backup_path or "").strip() else ""
    fp_core = {
        "target_path": str(target_path or "").strip()[:200],
        "operation": str(operation or "").strip()[:64],
        "revision": revision,
        "payload_sha256": str(payload_sha256 or "")[:64],
        "before_sha256": str(before_sha256 or "")[:64],
        "after_sha256": str(after_sha256 or "")[:64],
        "backup_path": backup_label,
    }
    return {
        **fp_core,
        "fingerprint_sha256": _canonical_sha256(fp_core),
    }


def _validate_writer_and_approver(
    *,
    writer_module: str,
    approver_username: str,
    approver_channel: str,
    approver_verified_by: str,
    receipt_kind: str = "approval",
    caller_source: str = "",
) -> dict[str, str]:
    wmod = str(writer_module or "").strip()
    allow_map = (
        AUTHORIZED_REVOCATION_WRITERS
        if receipt_kind == "revocation"
        else AUTHORIZED_APPROVAL_WRITERS
    )
    if wmod not in allow_map:
        raise PermissionError(
            f"unauthorized_receipt_writer: {wmod!r} is not allowed to emit {receipt_kind!r} receipts"
        )

    chan = str(approver_channel or "").strip().lower()
    if chan not in ALL_APPROVER_CHANNELS:
        raise ValueError(f"invalid approver_channel: {chan!r}")
    if chan not in allow_map[wmod]:
        if wmod == "companion.memory.autonomy" and chan in HOST_APPROVAL_CHANNELS:
            raise PermissionError(
                f"autonomous_path_cannot_stamp_host_approval: writer={wmod!r}, channel={chan!r}"
            )
        raise PermissionError(
            f"writer_channel_not_authorized: writer {wmod!r} may not emit {receipt_kind!r} receipts on channel {chan!r}"
        )

    src_low = str(caller_source or "").strip().lower()
    if src_low in AUTONOMOUS_WRITER_SOURCES and chan in HOST_APPROVAL_CHANNELS:
        raise PermissionError(
            f"autonomous_path_cannot_stamp_host_approval: writer={wmod!r}, source={src_low!r}, channel={chan!r}"
        )

    uname = str(approver_username or "").strip()[:64]
    if not uname:
        raise ValueError("approver_username must be non-empty")
    vby = str(approver_verified_by or "").strip()[:64]
    if not vby:
        raise ValueError("approver_verified_by must be non-empty")

    return {
        "username": uname,
        "channel": chan,
        "verified_by": vby,
        "writer_module": wmod,
    }


def _receipt_path(receipt_id: str, approvals_dir: Path) -> Path:
    rid = str(receipt_id or "").strip()
    if not _RECEIPT_ID_RE.fullmatch(rid):
        raise ValueError(f"invalid receipt_id: {rid!r}")
    base = approvals_dir.resolve()
    target = (base / f"{rid}.json").resolve()
    if target.parent != base:
        raise PermissionError(f"path traversal refused: {rid!r}")
    return target


def _find_committed_revocation_for(target_receipt_id: str, approvals_dir: Path) -> str:
    """Scan committed `rev_*.json` receipts referencing `target_receipt_id`.

    Guarantees that if a process crashes strictly between writing `rev_*.json` and flipping
    `revoked_by_receipt_id` on `apr_*.json`, the committed revocation STILL takes effect
    immediately on the very next check.
    """
    if not approvals_dir.is_dir():
        return ""
    for path in sorted(approvals_dir.glob("rev_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if (
            data.get("receipt_kind") == "revocation"
            and data.get("status") == "committed"
            and str(data.get("revokes_receipt_id") or "") == target_receipt_id
        ):
            return str(data.get("receipt_id") or path.stem)
    return ""


def _build_revocation_index(approvals_dir: Path) -> dict[str, str]:
    """Map `target_receipt_id -> rev_id` across all committed `rev_*.json` files."""
    idx: dict[str, str] = {}
    if not approvals_dir.is_dir():
        return idx
    for path in sorted(approvals_dir.glob("rev_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if data.get("receipt_kind") == "revocation" and data.get("status") == "committed":
            tgt = str(data.get("revokes_receipt_id") or "").strip()
            rid = str(data.get("receipt_id") or path.stem).strip()
            if tgt and rid:
                idx[tgt] = rid
    return idx


def begin_approval_receipt(
    *,
    op_key: str,
    writer_module: str,
    approver_username: str,
    approver_channel: str,
    approver_verified_by: str,
    resolved_effective_scope: dict[str, Any],
    payload_sha256: str,
    source_ref: dict[str, Any],
    record_refs: dict[str, Any] | None = None,
    before_sha256: str = "",
    revision: int | str | None = None,
    revocable: bool = True,
    revocable_by: str | None = "revoke_approval_receipt",
    review_date_utc: str | None = None,
    resident_refused: bool = False,
    clause_vi_checked: bool = False,
    caller_source: str = "",
    approvals_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Phase 1 (BEFORE live write): atomically persist and verify a `status='pending'` receipt."""
    if resident_refused:
        raise PermissionError(
            "clause_vi_resident_refusal_cannot_be_overridden: approval receipt cannot override resident refusal"
        )

    approver = _validate_writer_and_approver(
        writer_module=writer_module,
        approver_username=approver_username,
        approver_channel=approver_channel,
        approver_verified_by=approver_verified_by,
        receipt_kind="approval",
        caller_source=caller_source,
    )

    clean_op_key = str(op_key or "").strip()[:160]
    if not clean_op_key:
        raise ValueError("op_key must be non-empty")

    if not isinstance(source_ref, dict):
        raise ValueError("source_ref must be a dict built by build_source_ref()")
    validated_source_ref = build_source_ref(
        ref_type=str(source_ref.get("ref_type") or ""),
        ref_id=str(source_ref.get("ref_id") or ""),
        unattributed_reason=str(source_ref.get("unattributed_reason") or ""),
    )

    if revocable:
        clean_rev_by: str | None = str(revocable_by or "").strip()[:80] or None
        if clean_rev_by is None:
            raise ValueError("revocable=True requires a non-empty revocable_by mechanism")
    else:
        clean_rev_by = None

    clean_review_date: str | None = None
    if review_date_utc is not None and str(review_date_utc).strip():
        rd = str(review_date_utc).strip()
        if not _ISO_DATE_RE.fullmatch(rd):
            raise ValueError(f"review_date_utc must be YYYY-MM-DD, got {rd!r}")
        clean_review_date = rd

    _validate_secret_refs(resolved_effective_scope.get("secret_refs"))

    ts_dt = _now_dt(now_utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    rid = f"apr_{uuid.uuid4().hex[:12]}"

    refs_in = record_refs if isinstance(record_refs, dict) else {}
    clean_refs = {
        "draft_id": str(refs_in.get("draft_id") or "")[:80],
        "change_id": str(refs_in.get("change_id") or "")[:80],
        "proposal_id": str(refs_in.get("proposal_id") or "")[:80],
        "suggestion_id": str(refs_in.get("suggestion_id") or "")[:80],
        "changelog_id": str(refs_in.get("changelog_id") or "")[:120],
    }

    target_path = str(resolved_effective_scope.get("target_path") or "")
    operation = str(resolved_effective_scope.get("operation") or "")
    fingerprint = _compute_scope_fingerprint(
        target_path=target_path,
        operation=operation,
        revision=revision,
        payload_sha256=str(payload_sha256 or ""),
        before_sha256=str(before_sha256 or ""),
        after_sha256="",
        backup_path="",
    )

    receipt: dict[str, Any] = {
        "schema_version": APPROVAL_RECEIPT_SCHEMA_VERSION,
        "receipt_id": rid,
        "receipt_kind": "approval",
        "status": "pending",
        "op_key": clean_op_key,
        "record_refs": clean_refs,
        "scope_fingerprint": fingerprint,
        "resolved_effective_scope": dict(resolved_effective_scope),
        "approver": approver,
        "source_ref": validated_source_ref,
        "revocable": bool(revocable),
        "revocable_by": clean_rev_by,
        "revokes_receipt_id": "",
        "revoked_by_receipt_id": "",
        "revoked_at_utc": "",
        "never_overrides_resident_refusal": True,
        "clause_vi_enforcement": "checked_by_caller" if clause_vi_checked else "recorded_statement_only",
        "clause_vi_non_override": CLAUSE_VI_NON_OVERRIDE_STATEMENT,
        "expires_at_utc": None,
        "review_date_utc": clean_review_date,
        "review_date_semantics": REVIEW_DATE_SEMANTICS,
        "created_at_utc": ts_iso,
        "committed_at_utc": "",
        "abort_reason": "",
    }

    adir = resolve_approvals_dir(approvals_dir)
    adir.mkdir(parents=True, exist_ok=True)
    rpath = _receipt_path(rid, adir)
    _write_and_verify_receipt_file(
        rpath,
        receipt,
        operation="begin_approval_receipt",
        logs_dir=logs_dir,
        now_utc=ts_dt,
    )
    try:
        log_companion_event(
            category="approval_receipts",
            level="info",
            message=f"Approval receipt {rid} pending ({clean_op_key})",
            detail={
                "receipt_id": rid,
                "status": "pending",
                "op_key": clean_op_key,
                "approver": approver,
                "resolved_scope_sha256": resolved_effective_scope.get("resolved_scope_sha256", ""),
            },
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
    except Exception:
        pass
    return receipt


def commit_approval_receipt(
    receipt_id: str,
    *,
    after_sha256: str = "",
    target_file_path: str | Path | None = None,
    backup_path: str = "",
    changelog_id: str = "",
    change_id: str = "",
    proposal_id: str = "",
    draft_id: str = "",
    suggestion_id: str = "",
    revision: int | str | None = None,
    approvals_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Phase 2a (INSIDE operation boundary after live write): flip pending receipt to `committed` and verify."""
    adir = resolve_approvals_dir(approvals_dir)
    rpath = _receipt_path(receipt_id, adir)
    if not rpath.is_file():
        raise FileNotFoundError(f"approval receipt {receipt_id!r} not found")
    rec = json.loads(rpath.read_text(encoding="utf-8"))
    if rec.get("status") != "pending":
        raise ValueError(f"cannot commit receipt {receipt_id!r} from status={rec.get('status')!r}")

    eff_after = str(after_sha256 or "").strip()
    if not eff_after and target_file_path is not None:
        eff_after = snapshot_file_sha256_readonly(target_file_path) or ""

    refs = dict(rec.get("record_refs") or {})
    if changelog_id:
        refs["changelog_id"] = str(changelog_id)[:120]
    if change_id:
        refs["change_id"] = str(change_id)[:80]
    if proposal_id:
        refs["proposal_id"] = str(proposal_id)[:80]
    if draft_id:
        refs["draft_id"] = str(draft_id)[:80]
    if suggestion_id:
        refs["suggestion_id"] = str(suggestion_id)[:80]

    old_fp = dict(rec.get("scope_fingerprint") or {})
    eff_rev = revision if revision is not None else old_fp.get("revision")
    new_fp = _compute_scope_fingerprint(
        target_path=str(old_fp.get("target_path") or ""),
        operation=str(old_fp.get("operation") or ""),
        revision=eff_rev,
        payload_sha256=str(old_fp.get("payload_sha256") or ""),
        before_sha256=str(old_fp.get("before_sha256") or ""),
        after_sha256=eff_after,
        backup_path=str(backup_path or old_fp.get("backup_path") or ""),
    )

    ts_dt = _now_dt(now_utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    rec["status"] = "committed"
    rec["committed_at_utc"] = ts_iso
    rec["record_refs"] = refs
    rec["scope_fingerprint"] = new_fp

    _write_and_verify_receipt_file(
        rpath,
        rec,
        operation="commit_approval_receipt",
        logs_dir=logs_dir,
        now_utc=ts_dt,
    )
    try:
        log_companion_event(
            category="approval_receipts",
            level="info",
            message=f"Approval receipt {receipt_id} committed ({rec.get('op_key', '')})",
            detail={
                "receipt_id": receipt_id,
                "status": "committed",
                "op_key": rec.get("op_key", ""),
                "fingerprint_sha256": new_fp["fingerprint_sha256"],
                "after_sha256_prefix": eff_after[:16],
            },
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
    except Exception:
        pass
    return rec


def abort_approval_receipt(
    receipt_id: str,
    *,
    abort_reason: str,
    approvals_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Phase 2b (on write/verification failure): flip pending receipt to `aborted` and verify."""
    adir = resolve_approvals_dir(approvals_dir)
    rpath = _receipt_path(receipt_id, adir)
    if not rpath.is_file():
        raise FileNotFoundError(f"approval receipt {receipt_id!r} not found")
    rec = json.loads(rpath.read_text(encoding="utf-8"))
    if rec.get("status") == "committed":
        raise ValueError(f"cannot abort already-committed receipt {receipt_id!r}")

    ts_dt = _now_dt(now_utc)
    clean_reason = re.sub(r"[^a-zA-Z0-9_.:|=-]+", "_", str(abort_reason or "aborted").strip())[:120]
    rec["status"] = "aborted"
    rec["abort_reason"] = clean_reason or "aborted"
    _write_and_verify_receipt_file(
        rpath,
        rec,
        operation="abort_approval_receipt",
        logs_dir=logs_dir,
        now_utc=ts_dt,
    )
    try:
        log_companion_event(
            category="approval_receipts",
            level="warning",
            message=f"Approval receipt {receipt_id} aborted ({rec['abort_reason']})",
            detail={
                "receipt_id": receipt_id,
                "status": "aborted",
                "op_key": rec.get("op_key", ""),
                "abort_reason": rec["abort_reason"],
            },
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
    except Exception:
        pass
    return rec


def load_approval_receipt(
    receipt_id: str,
    *,
    approvals_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    adir = resolve_approvals_dir(approvals_dir)
    try:
        rpath = _receipt_path(receipt_id, adir)
    except (ValueError, PermissionError):
        return None
    if not rpath.is_file():
        return None
    try:
        data = json.loads(rpath.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return None


def revoke_approval_receipt(
    target_receipt_id: str,
    *,
    writer_module: str,
    approver_username: str,
    approver_channel: str,
    approver_verified_by: str,
    reason_code: str = "host_revoked",
    source_ref: dict[str, Any] | None = None,
    approvals_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Revoke a revocable committed approval receipt by writing & verifying its own revocation receipt.

    Write order & crash-window safety:
    1. Writes and independently verifies the committed `rev_*.json` receipt FIRST.
    2. Flips `revoked_by_receipt_id` on `apr_*.json` and independently verifies it.
    Even if step 2 fails or crashes, `rev_*.json` is authoritative and `is_receipt_active`
    immediately recognizes the revocation on the very next call.
    """
    adir = resolve_approvals_dir(approvals_dir)
    target_path = _receipt_path(target_receipt_id, adir)
    if not target_path.is_file():
        raise FileNotFoundError(f"approval receipt {target_receipt_id!r} not found")
    target = json.loads(target_path.read_text(encoding="utf-8"))
    if target.get("status") != "committed":
        raise ValueError(f"cannot revoke non-committed receipt {target_receipt_id!r} (status={target.get('status')!r})")
    if target.get("receipt_kind") != "approval":
        raise ValueError(f"cannot revoke non-approval receipt {target_receipt_id!r}")
    if not target.get("revocable"):
        raise ValueError(f"receipt {target_receipt_id!r} is marked revocable=False")
    existing_rev = str(target.get("revoked_by_receipt_id") or "").strip() or _find_committed_revocation_for(
        target_receipt_id, adir
    )
    if existing_rev:
        raise ValueError(
            f"receipt {target_receipt_id!r} was already revoked by {existing_rev!r}"
        )

    approver = _validate_writer_and_approver(
        writer_module=writer_module,
        approver_username=approver_username,
        approver_channel=approver_channel,
        approver_verified_by=approver_verified_by,
        receipt_kind="revocation",
    )
    eff_source_ref = (
        build_source_ref(
            ref_type=str(source_ref.get("ref_type") or ""),
            ref_id=str(source_ref.get("ref_id") or ""),
            unattributed_reason=str(source_ref.get("unattributed_reason") or ""),
        )
        if isinstance(source_ref, dict)
        else build_source_ref(unattributed_reason=f"revocation:{reason_code}")
    )

    ts_dt = _now_dt(now_utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    rev_id = f"rev_{uuid.uuid4().hex[:12]}"
    clean_reason = re.sub(r"[^a-zA-Z0-9_.:-]+", "_", str(reason_code or "host_revoked").strip())[:80]

    rev_receipt: dict[str, Any] = {
        "schema_version": APPROVAL_RECEIPT_SCHEMA_VERSION,
        "receipt_id": rev_id,
        "receipt_kind": "revocation",
        "status": "committed",
        "op_key": f"revoke:{target_receipt_id}",
        "record_refs": dict(target.get("record_refs") or {}),
        "scope_fingerprint": dict(target.get("scope_fingerprint") or {}),
        "resolved_effective_scope": dict(target.get("resolved_effective_scope") or {}),
        "approver": approver,
        "source_ref": eff_source_ref,
        "revocable": False,
        "revocable_by": None,
        "revokes_receipt_id": target_receipt_id,
        "revoked_by_receipt_id": "",
        "revoked_at_utc": "",
        "revocation_reason_code": clean_reason or "host_revoked",
        "never_overrides_resident_refusal": True,
        "clause_vi_enforcement": "recorded_statement_only",
        "clause_vi_non_override": CLAUSE_VI_NON_OVERRIDE_STATEMENT,
        "expires_at_utc": None,
        "review_date_utc": None,
        "review_date_semantics": REVIEW_DATE_SEMANTICS,
        "created_at_utc": ts_iso,
        "committed_at_utc": ts_iso,
        "abort_reason": "",
    }

    # Step 1: Authoritative revocation receipt written & verified FIRST.
    rev_path = _receipt_path(rev_id, adir)
    _write_and_verify_receipt_file(
        rev_path,
        rev_receipt,
        operation="revoke_approval_receipt:write_revocation",
        logs_dir=logs_dir,
        now_utc=ts_dt,
    )

    # Step 2: Denormalized back-pointer on target approval receipt written & verified.
    target["revoked_by_receipt_id"] = rev_id
    target["revoked_at_utc"] = ts_iso
    _write_and_verify_receipt_file(
        target_path,
        target,
        operation="revoke_approval_receipt:flip_target",
        logs_dir=logs_dir,
        now_utc=ts_dt,
    )
    try:
        log_companion_event(
            category="approval_receipts",
            level="info",
            message=f"Approval receipt {target_receipt_id} revoked by {rev_id} ({clean_reason})",
            detail={
                "revocation_receipt_id": rev_id,
                "revokes_receipt_id": target_receipt_id,
                "approver": approver,
                "reason_code": clean_reason,
            },
            logs_dir=logs_dir,
            now_utc=ts_dt,
        )
    except Exception:
        pass
    return rev_receipt


def revoke_host_approval_receipt(
    target_receipt_id: str,
    *,
    approver_username: str,
    approver_channel: str,
    approver_verified_by: str,
    reason_code: str = "host_revoked",
    source_ref: dict[str, Any] | None = None,
    approvals_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Dedicated narrow-permission entry point for host-initiated revocations (`web_host`/`cli_host` only)."""
    return revoke_approval_receipt(
        target_receipt_id,
        writer_module="companion.guards.approval_receipts.host_revoke",
        approver_username=approver_username,
        approver_channel=approver_channel,
        approver_verified_by=approver_verified_by,
        reason_code=reason_code,
        source_ref=source_ref,
        approvals_dir=approvals_dir,
        logs_dir=logs_dir,
        now_utc=now_utc,
    )


def revoke_autonomous_change_receipt(
    target_receipt_id: str,
    *,
    change_id: str,
    approver_username: str,
    approver_channel: str,
    approver_verified_by: str,
    approvals_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Dedicated narrow-permission entry point for host-initiated revert revocations.

    Uses `companion.guards.approval_receipts.host_revert`, which is authorized ONLY in
    `AUTHORIZED_REVOCATION_WRITERS` (for `web_host`/`cli_host`) and can NEVER emit
    approval receipts via `begin_approval_receipt`.
    """
    return revoke_approval_receipt(
        target_receipt_id,
        approver_username=approver_username,
        approver_channel=approver_channel,
        approver_verified_by=approver_verified_by,
        writer_module="companion.guards.approval_receipts.host_revert",
        reason_code="reverted_to_backup",
        source_ref=build_source_ref(ref_type="change_id", ref_id=change_id),
        approvals_dir=approvals_dir,
        logs_dir=logs_dir,
        now_utc=now_utc,
    )


def is_receipt_active(
    receipt_or_id: str | dict[str, Any],
    *,
    approvals_dir: str | Path | None = None,
) -> tuple[bool, str]:
    """Check whether a receipt is committed, an approval, and unrevoked.

    Checks BOTH the target's `revoked_by_receipt_id` field AND any committed `rev_*.json`
    referencing the target in `approvals_dir` so revocations are crash-safe.
    """
    adir = resolve_approvals_dir(approvals_dir) if approvals_dir is not None else None
    if isinstance(receipt_or_id, str):
        rec = load_approval_receipt(receipt_or_id, approvals_dir=approvals_dir)
        rid = receipt_or_id
    elif isinstance(receipt_or_id, dict):
        rid = str(receipt_or_id.get("receipt_id") or "")
        reloaded = load_approval_receipt(rid, approvals_dir=approvals_dir) if (rid and approvals_dir is not None) else None
        rec = reloaded if reloaded is not None else receipt_or_id
    else:
        rec = None
        rid = ""

    if rec is None:
        return False, "receipt_not_found"
    if rec.get("receipt_kind") != "approval":
        return False, "not_an_approval_receipt"
    if rec.get("status") != "committed":
        return False, f"receipt_status_{rec.get('status') or 'unknown'}"
    if rec.get("revoked_by_receipt_id"):
        return False, f"revoked_by:{rec['revoked_by_receipt_id']}"
    if adir is not None and rid:
        rev_found = _find_committed_revocation_for(rid, adir)
        if rev_found:
            return False, f"revoked_by:{rev_found}"
    return True, "active"


def receipt_covers_scope(
    receipt_or_id: str | dict[str, Any],
    *,
    current_resolved_scope: dict[str, Any],
    approvals_dir: str | Path | None = None,
) -> tuple[bool, str]:
    """Verify an active receipt covers the exact current resolved effective scope (no scope drift)."""
    active, reason = is_receipt_active(receipt_or_id, approvals_dir=approvals_dir)
    if not active:
        return False, reason
    rec = (
        load_approval_receipt(receipt_or_id, approvals_dir=approvals_dir)
        if isinstance(receipt_or_id, str)
        else (
            load_approval_receipt(str(receipt_or_id.get("receipt_id") or ""), approvals_dir=approvals_dir)
            if approvals_dir is not None
            else receipt_or_id
        )
    )
    if rec is None:
        return False, "receipt_not_found"
    recorded_hash = str((rec.get("resolved_effective_scope") or {}).get("resolved_scope_sha256") or "")
    current_hash = compute_resolved_scope_sha256(current_resolved_scope)
    if not recorded_hash or recorded_hash != current_hash:
        return False, "scope_drift_not_covered_by_receipt"
    return True, "covered"


def render_resident_approval_receipt(
    receipt: dict[str, Any],
    *,
    effective_revoked_by: str = "",
) -> dict[str, Any]:
    """Build a strictly read-only, metadata-only resident-facing view showing effective scope."""
    res_scope = dict(receipt.get("resolved_effective_scope") or {})
    fp = dict(receipt.get("scope_fingerprint") or {})
    rev_by = str(effective_revoked_by or receipt.get("revoked_by_receipt_id") or "")
    return {
        "schema_version": int(receipt.get("schema_version") or APPROVAL_RECEIPT_SCHEMA_VERSION),
        "receipt_id": str(receipt.get("receipt_id") or ""),
        "receipt_kind": str(receipt.get("receipt_kind") or "approval"),
        "status": str(receipt.get("status") or ""),
        "op_key": str(receipt.get("op_key") or ""),
        "record_refs": dict(receipt.get("record_refs") or {}),
        "effective_scope": {
            "surface": res_scope.get("surface", ""),
            "entity_slug": res_scope.get("entity_slug", ""),
            "target_path": res_scope.get("target_path", ""),
            "operation": res_scope.get("operation", ""),
            "effective_channels": list(res_scope.get("effective_channels") or []),
            "effective_flags": dict(res_scope.get("effective_flags") or {}),
            "secret_refs": list(res_scope.get("secret_refs") or []),
            "resolved_scope_sha256": res_scope.get("resolved_scope_sha256", ""),
        },
        "scope_fingerprint": {
            "target_path": fp.get("target_path", ""),
            "operation": fp.get("operation", ""),
            "revision": fp.get("revision"),
            "payload_sha256": fp.get("payload_sha256", ""),
            "after_sha256": fp.get("after_sha256", ""),
            "backup_path": fp.get("backup_path", ""),
            "fingerprint_sha256": fp.get("fingerprint_sha256", ""),
        },
        "approver": dict(receipt.get("approver") or {}),
        "source_ref": dict(receipt.get("source_ref") or {}),
        "revocable": bool(receipt.get("revocable", False)),
        "revocable_by": receipt.get("revocable_by"),
        "revokes_receipt_id": str(receipt.get("revokes_receipt_id") or ""),
        "revoked_by_receipt_id": rev_by,
        "never_overrides_resident_refusal": True,
        "clause_vi_enforcement": str(receipt.get("clause_vi_enforcement") or "recorded_statement_only"),
        "expires_at_utc": receipt.get("expires_at_utc"),
        "review_date_utc": receipt.get("review_date_utc"),
        "review_date_semantics": REVIEW_DATE_SEMANTICS,
        "committed_at_utc": str(receipt.get("committed_at_utc") or ""),
        "read_only": True,
    }


def list_resident_approval_receipts(
    *,
    approvals_dir: str | Path | None = None,
    include_revoked: bool = True,
    include_incomplete: bool = False,
    limit: int = 50,
) -> dict[str, Any]:
    """Read-only resident listing surfacing committed receipts AND pending/aborted reconciliation counts.

    Metadata only (identifiers & digests): ZERO payload text, ZERO secrets.
    """
    adir = resolve_approvals_dir(approvals_dir)
    if not adir.is_dir():
        return {
            "receipts": [],
            "pending_count": 0,
            "pending_receipt_ids": [],
            "aborted_count": 0,
            "needs_reconciliation": False,
            "read_only": True,
        }
    rev_index = _build_revocation_index(adir)
    items: list[dict[str, Any]] = []
    pending_ids: list[str] = []
    aborted_count = 0

    for path in sorted(adir.glob("*.json")):
        try:
            rec = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(rec, dict):
            continue
        st = str(rec.get("status") or "")
        rid = str(rec.get("receipt_id") or path.stem)
        if st == "pending":
            pending_ids.append(rid)
        elif st == "aborted":
            aborted_count += 1
        if not include_incomplete and st != "committed":
            continue
        eff_rev_by = str(rec.get("revoked_by_receipt_id") or "") or rev_index.get(rid, "")
        if not include_revoked and eff_rev_by:
            continue
        items.append(render_resident_approval_receipt(rec, effective_revoked_by=eff_rev_by))

    items.sort(key=lambda r: (str(r.get("committed_at_utc") or ""), str(r.get("receipt_id") or "")), reverse=True)
    return {
        "receipts": items[: max(1, int(limit))],
        "pending_count": len(pending_ids),
        "pending_receipt_ids": sorted(pending_ids),
        "aborted_count": aborted_count,
        "needs_reconciliation": len(pending_ids) > 0,
        "read_only": True,
    }


def list_receipts_due_for_review(
    *,
    approvals_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Prompt-only check for active receipts whose optional review_date_utc has arrived.

    Strictly read-only: NEVER auto-expires and NEVER auto-renews any receipt.
    Also surfaces pending reconciliation counts (zero payload/secrets).
    """
    today_iso = _now_dt(now_utc).date().isoformat()
    listing = list_resident_approval_receipts(
        approvals_dir=approvals_dir,
        include_revoked=False,
        include_incomplete=False,
        limit=500,
    )
    due: list[dict[str, Any]] = []
    for rec in listing["receipts"]:
        if rec.get("receipt_kind") != "approval":
            continue
        rd = str(rec.get("review_date_utc") or "").strip()
        if rd and rd <= today_iso:
            due.append(rec)
    return {
        "due_receipts": due,
        "due_count": len(due),
        "pending_count": listing["pending_count"],
        "pending_receipt_ids": listing["pending_receipt_ids"],
        "needs_reconciliation": listing["needs_reconciliation"],
        "review_date_semantics": REVIEW_DATE_SEMANTICS,
        "read_only": True,
    }
