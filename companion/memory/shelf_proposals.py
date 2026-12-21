"""Reverse Shelf Proposal Pipeline (`data/shelf_proposals/`).

Allows the host (optionally drafted together with an assistant, explicitly attributed) to
propose draft updates to Tier 1 core shelf files (`charter.md`, `stance.md`,
`voice_anchors.md`, `format.md`, `tryouts.md`) WITHOUT silently overwriting them first:
1. Host creates a proposal (`status="awaiting_companion"`).
2. On the resident's next primary-user turn, a compact notice is injected so they can
   inspect the unified diff via `review_shelf_proposal(action="inspect")` and
   record their candid verdict (`accept`, `counter_propose`, or `refuse` under
   Clause VI) via `review_shelf_proposal(action="respond")`.
3. Only the host can apply an agreed proposal via `apply_shelf_proposal()`, which
   saves an out-of-band backup to `data/backups/shelf/<filename>/` before
   atomically writing the live file.
"""

from __future__ import annotations

import datetime as dt
import difflib
import json
import os
import re
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from companion.config import get_data_dir
from companion.memory.promotion import resolve_backups_dir
from companion.memory.shelf import resolve_shelf_dir

PROPOSABLE_SHELF_FILES: frozenset[str] = frozenset(
    {"charter.md", "stance.md", "voice_anchors.md", "format.md", "tryouts.md"}
)
_PROPOSAL_ID_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_VALID_COMPANION_DECISIONS: frozenset[str] = frozenset(
    {"accept", "counter_propose", "refuse"}
)
_LEGACY_PROPOSAL_STATUS_MAP: dict[str, str] = {
    "awaiting_azoth": "awaiting_companion",
    "azoth_accepted": "companion_accepted",
    "azoth_countered": "companion_countered",
    "azoth_refused": "companion_refused",
}
REFUSED_PROPOSAL_STATUSES: frozenset[str] = frozenset({"companion_refused", "azoth_refused"})


def canonicalize_proposal_status(raw_status: Any) -> str:
    """Normalize legacy `azoth_*` / `awaiting_azoth` status strings to resident-neutral equivalents."""
    s = str(raw_status or "").strip()
    return _LEGACY_PROPOSAL_STATUS_MAP.get(s, s)


def _normalize_proposal_record(data: dict[str, Any]) -> dict[str, Any]:
    """Read-side compatibility normalizer: canonicalizes status & verdict keys without mutating disk."""
    rec = dict(data)
    rec["status"] = canonicalize_proposal_status(rec.get("status"))
    decision = str(rec.get("companion_decision") or rec.get("azoth_decision") or "")
    note = str(rec.get("companion_note") or rec.get("azoth_note") or "")
    rec["companion_decision"] = decision
    rec["companion_note"] = note
    return rec


def resolve_shelf_proposals_dir(proposals_dir: str | Path | None = None) -> Path:
    if proposals_dir is not None:
        return Path(proposals_dir)
    return get_data_dir() / "shelf_proposals"


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _validate_shelf_filename(filename: str) -> str:
    cleaned = Path((filename or "").strip().replace("\\", "/")).name
    if cleaned not in PROPOSABLE_SHELF_FILES:
        raise PermissionError(
            f"shelf proposal target {filename!r} is not permitted; "
            f"expected one of {sorted(PROPOSABLE_SHELF_FILES)}"
        )
    return cleaned


def _compute_diff_lines(before_text: str, after_text: str, filename: str, label: str) -> list[dict[str, str]]:
    raw = list(
        difflib.unified_diff(
            before_text.splitlines(),
            after_text.splitlines(),
            fromfile=f"data/shelf/{filename} (live)",
            tofile=f"data/shelf/{filename} ({label})",
            lineterm="",
            n=3,
        )
    )
    out: list[dict[str, str]] = []
    for line in raw:
        if line.startswith("+++") or line.startswith("---"):
            kind = "hdr"
        elif line.startswith("@@"):
            kind = "hunk"
        elif line.startswith("+"):
            kind = "add"
        elif line.startswith("-"):
            kind = "del"
        else:
            kind = "ctx"
        out.append({"kind": kind, "text": line})
    return out


def create_shelf_proposal(
    *,
    filename: str,
    proposed_content: str,
    rationale: str,
    protection_preserved: str = "",
    proposed_by: str | None = None,
    onboarding: bool = False,
    shelf_dir: str | Path | None = None,
    proposals_dir: str | Path | None = None,
    proposal_id: str | None = None,
    entity_slug: str | None = None,
    policy_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Create a pending Reverse Shelf Proposal awaiting the companion's review."""
    fname = _validate_shelf_filename(filename)
    clean_content = (proposed_content or "").rstrip() + "\n"
    if not (proposed_content or "").strip():
        raise ValueError("proposed_content must be non-empty")
    clean_rationale = (rationale or "").strip()
    if not clean_rationale:
        raise ValueError("rationale must be non-empty")
    clean_protection = (protection_preserved or "").strip()

    from companion.memory.shelf_policy import get_shelf_file_policy

    policy_row = get_shelf_file_policy(
        fname,
        entity_slug=entity_slug,
        policy_path=policy_path,
    )
    if (
        policy_row is not None
        and policy_row.failure_mode == "erosion"
        and fname == "charter.md"
        and not onboarding
        and not clean_protection
    ):
        raise ValueError(
            "erosion-tier proposal targeting charter.md requires non-empty 'protection_preserved' "
            "naming what protection the existing wording provides and why the replacement keeps it"
        )
    if proposed_by is None:
        try:
            from companion.config import load_companion_config

            clean_by = load_companion_config().primary_display_name
        except Exception:
            clean_by = "Host"
    else:
        clean_by = (proposed_by or "Host").strip()

    pid = (proposal_id or "").strip() or f"sprop_{uuid.uuid4().hex[:10]}"
    if not _PROPOSAL_ID_RE.fullmatch(pid):
        raise ValueError(f"invalid proposal_id: {pid!r}")

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    s_dir = resolve_shelf_dir(shelf_dir)
    live_path = s_dir / fname
    current_content = live_path.read_text(encoding="utf-8") if live_path.is_file() else ""
    diff_lines = _compute_diff_lines(current_content, clean_content, fname, pid)

    record: dict[str, Any] = {
        "proposal_id": pid,
        "filename": fname,
        "target_path": f"data/shelf/{fname}",
        "status": "awaiting_companion",
        "proposed_by": clean_by,
        "onboarding": bool(onboarding),
        "rationale": clean_rationale,
        "protection_preserved": clean_protection,
        "failure_mode": policy_row.failure_mode if policy_row is not None else "",
        "scrutiny": policy_row.scrutiny if policy_row is not None else "",
        "base_content": current_content,
        "proposed_content": clean_content,
        "unified_diff": "\n".join(line["text"] for line in diff_lines),
        "created_at_utc": ts_iso,
        "created_at": ts_dt.timestamp(),
        "companion_decision": "",
        "companion_note": "",
        "counter_content": "",
        "responded_at_utc": "",
        "applied_at_utc": "",
        "backup_path": "",
    }

    pdir = resolve_shelf_proposals_dir(proposals_dir)
    pdir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        pdir / f"{pid}.json",
        json.dumps(record, indent=2, ensure_ascii=False) + "\n",
    )
    return record


def _load_proposal_file(
    proposal_id: str,
    proposals_dir: str | Path | None = None,
) -> tuple[Path, dict[str, Any]]:
    if not _PROPOSAL_ID_RE.fullmatch(proposal_id):
        raise ValueError(f"invalid proposal_id: {proposal_id!r}")
    base = resolve_shelf_proposals_dir(proposals_dir).resolve()
    path = (base / f"{proposal_id}.json").resolve()
    if path.parent != base or not path.is_file():
        raise FileNotFoundError(f"shelf proposal not found: {proposal_id!r}")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"corrupt shelf proposal JSON: {path}")
    return path, _normalize_proposal_record(data)


def get_shelf_proposal(
    proposal_id: str,
    *,
    proposals_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    try:
        _, data = _load_proposal_file(proposal_id, proposals_dir)
        return data
    except (FileNotFoundError, ValueError):
        return None


def list_shelf_proposals(
    *,
    status: str | None = None,
    proposals_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    base = resolve_shelf_proposals_dir(proposals_dir)
    if not base.is_dir():
        return []
    target_status = canonicalize_proposal_status(status) if status is not None else None
    items: list[dict[str, Any]] = []
    for path in sorted(base.glob("*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        norm = _normalize_proposal_record(data)
        if target_status is not None and norm.get("status") != target_status:
            continue
        items.append(norm)
    items.sort(key=lambda d: float(d.get("created_at", 0.0)), reverse=True)
    return items


def preview_shelf_proposal_diff(
    proposal_id: str,
    *,
    shelf_dir: str | Path | None = None,
    proposals_dir: str | Path | None = None,
) -> dict[str, Any]:
    _, rec = _load_proposal_file(proposal_id, proposals_dir)
    fname = _validate_shelf_filename(str(rec.get("filename") or ""))
    live_path = resolve_shelf_dir(shelf_dir) / fname
    live_content = live_path.read_text(encoding="utf-8") if live_path.is_file() else ""
    proposed_content = str(rec.get("proposed_content") or "")
    diff_lines = _compute_diff_lines(live_content, proposed_content, fname, proposal_id)
    counter_diff_lines: list[dict[str, str]] = []
    counter_content = str(rec.get("counter_content") or "")
    if counter_content.strip():
        counter_diff_lines = _compute_diff_lines(
            live_content,
            counter_content,
            fname,
            f"{proposal_id}:companion_counter",
        )
    return {
        "proposal": rec,
        "proposal_id": proposal_id,
        "filename": fname,
        "target_path": f"data/shelf/{fname}",
        "live_content": live_content,
        "proposed_content": proposed_content,
        "diff_lines": diff_lines,
        "counter_diff_lines": counter_diff_lines,
        "has_changes": bool(diff_lines),
    }


def respond_to_shelf_proposal(
    proposal_id: str,
    *,
    decision: str,  # "accept" | "counter_propose" | "refuse"
    companion_note: str | None = None,
    azoth_note: str | None = None,
    counter_content: str = "",
    proposals_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Record the companion's candid response (`accept`, `counter_propose`, or `refuse` under Clause VI)."""
    dec = (decision or "").strip().lower()
    if dec not in _VALID_COMPANION_DECISIONS:
        raise ValueError(
            f"invalid decision {decision!r}; expected one of {sorted(_VALID_COMPANION_DECISIONS)}"
        )
    raw_note = companion_note if companion_note is not None else azoth_note
    clean_note = (raw_note or "").strip()
    if not clean_note:
        raise ValueError("companion_note must be non-empty")
    if dec == "counter_propose" and not (counter_content or "").strip():
        raise ValueError("counter_propose requires non-empty 'counter_content'")

    path, rec = _load_proposal_file(proposal_id, proposals_dir)
    if rec.get("status") in ("applied", "withdrawn"):
        raise ValueError(f"proposal {proposal_id!r} is already finalized ({rec.get('status')!r})")

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    status_map = {
        "accept": "companion_accepted",
        "counter_propose": "companion_countered",
        "refuse": "companion_refused",
    }
    rec["status"] = status_map[dec]
    rec["companion_decision"] = dec
    rec["companion_note"] = clean_note
    rec.pop("azoth_decision", None)
    rec.pop("azoth_note", None)
    rec["counter_content"] = (counter_content.rstrip() + "\n") if counter_content.strip() else ""
    rec["responded_at_utc"] = ts_iso

    _atomic_write_text(path, json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    return {
        "status": rec["status"],
        "proposal_id": proposal_id,
        "filename": rec["filename"],
        "decision": dec,
        "companion_note": clean_note,
    }


def apply_shelf_proposal(
    proposal_id: str,
    *,
    use_counter: bool = False,
    shelf_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    proposals_dir: str | Path | None = None,
    changelog_path: str | Path | None = None,
    approvals_dir: str | Path | None = None,
    approver_username: str | None = None,
    approver_channel: str | None = None,
    approver_verified_by: str | None = None,
    source_ref: dict[str, Any] | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Host-only action: back up live anchor to `data/backups/shelf/` and write accepted edit."""
    path, rec = _load_proposal_file(proposal_id, proposals_dir)
    raw_status = str(rec.get("status") or "")
    canon_status = canonicalize_proposal_status(raw_status)
    if canon_status == "applied":
        raise ValueError(f"proposal {proposal_id!r} was already applied")
    if canon_status == "withdrawn":
        raise ValueError(f"proposal {proposal_id!r} was withdrawn")
    if raw_status in REFUSED_PROPOSAL_STATUSES or canon_status in REFUSED_PROPOSAL_STATUSES:
        raise PermissionError(
            f"proposal {proposal_id!r} was refused under Clause VI; withdraw or create a revised proposal"
        )

    fname = _validate_shelf_filename(str(rec.get("filename") or ""))
    if use_counter:
        content_to_write = str(rec.get("counter_content") or "")
        if not content_to_write.strip():
            raise ValueError(f"proposal {proposal_id!r} has no counter_content to apply")
    else:
        content_to_write = str(rec.get("proposed_content") or "")
        if not content_to_write.strip():
            raise ValueError(f"proposal {proposal_id!r} has empty proposed_content")

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    ts_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    ts_file = ts_dt.strftime("%Y%m%d_%H%M%SZ")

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
    from companion.guards.write_verifier import snapshot_file_sha256_readonly

    s_dir = resolve_shelf_dir(shelf_dir)
    live_path = s_dir / fname
    eff_approvals = (
        Path(approvals_dir)
        if approvals_dir is not None
        else infer_sibling_approvals_dir(shelf_dir, proposals_dir, backups_dir)
    )
    target_rel = f"data/shelf/{fname}"
    cl_event_id = f"shelf:{Path(fname).stem}:proposal:{proposal_id}"
    written_text = content_to_write.rstrip() + "\n"
    before_sha = snapshot_file_sha256_readonly(live_path) or ""
    eff_source_ref = (
        source_ref
        if isinstance(source_ref, dict)
        else build_source_ref(ref_type="proposal_id", ref_id=proposal_id)
    )
    resolved_scope = build_resolved_effective_scope(
        surface="shelf_anchor",
        target_path=target_rel,
        operation="apply_counter" if use_counter else "apply_proposed",
        effective_flags={"use_counter": bool(use_counter), "filename": fname},
        now_utc=ts_dt,
    )
    eff_approver_chan = str(approver_channel or "cli_host").strip()
    eff_approver_user = str(approver_username or "").strip()
    if not eff_approver_user:
        if eff_approver_chan == "web_host":
            raise PermissionError("web_host approval requires an explicit server-verified approver_username")
        eff_approver_user = "unspecified_direct_caller"
    eff_verified_by = str(
        approver_verified_by
        or ("django_session_auth" if eff_approver_chan == "web_host" else "direct_python_call")
    ).strip()
    pending_receipt = begin_approval_receipt(
        op_key=f"shelf_proposal:apply:{proposal_id}",
        writer_module="companion.memory.shelf_proposals",
        approver_username=eff_approver_user,
        approver_channel=eff_approver_chan,
        approver_verified_by=eff_verified_by,
        resolved_effective_scope=resolved_scope,
        payload_sha256=digest_payload(written_text),
        source_ref=eff_source_ref,
        record_refs={"proposal_id": proposal_id, "changelog_id": cl_event_id},
        before_sha256=before_sha,
        revocable=True,
        revocable_by="backup_restore",
        clause_vi_checked=True,
        approvals_dir=eff_approvals,
        now_utc=ts_dt,
    )
    receipt_id = str(pending_receipt["receipt_id"])
    backup_path_str = ""
    try:
        if live_path.is_file():
            bdir = resolve_backups_dir(backups_dir) / "shelf" / Path(fname).stem
            bdir.mkdir(parents=True, exist_ok=True)
            bpath = bdir / f"{ts_file}_{proposal_id}.md"
            _atomic_write_text(bpath, live_path.read_text(encoding="utf-8"))
            backup_path_str = str(bpath)

        _atomic_write_text(live_path, written_text)
        committed_receipt = commit_approval_receipt(
            receipt_id,
            target_file_path=live_path,
            backup_path=backup_path_str,
            changelog_id=cl_event_id,
            proposal_id=proposal_id,
            approvals_dir=eff_approvals,
            now_utc=ts_dt,
        )
    except Exception as exc:
        try:
            abort_approval_receipt(
                receipt_id,
                abort_reason=type(exc).__name__,
                approvals_dir=eff_approvals,
                now_utc=ts_dt,
            )
        except Exception:
            pass
        raise

    rec["status"] = "applied"
    rec["applied_at_utc"] = ts_iso
    rec["applied_version"] = "counter" if use_counter else "proposed"
    rec["backup_path"] = backup_path_str
    rec["approval_receipt_id"] = committed_receipt["receipt_id"]
    _atomic_write_text(path, json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    try:
        from companion.memory.changelog import record_changelog_event, refresh_shelf_hash

        eff_cl = (
            Path(changelog_path)
            if changelog_path is not None
            else (Path(shelf_dir).parent / "changelog.json" if shelf_dir is not None else None)
        )
        cl_details = [
            f"via Reverse Shelf Proposal ({proposal_id}, version={rec['applied_version']})",
            f"proposed_by: {rec.get('proposed_by') or 'host'}",
        ]
        if rec.get("rationale"):
            cl_details.append(f"rationale: {str(rec['rationale'])[:180]}")
        if backup_path_str:
            cl_details.append(f"backup: {Path(backup_path_str).name}")
        record_changelog_event(
            event_id=cl_event_id,
            source="shelf_update",
            title=f"data/shelf/{fname} updated (Reverse Shelf Proposal applied)",
            details=cl_details,
            changelog_path=eff_cl,
            now_utc=ts_dt,
        )
        refresh_shelf_hash(fname, written_text, changelog_path=eff_cl)
    except Exception:
        pass
    return {
        "status": "applied",
        "proposal_id": proposal_id,
        "target_path": target_rel,
        "backup_path": backup_path_str,
        "approval_receipt_id": committed_receipt["receipt_id"],
        "approval_receipt": render_resident_approval_receipt(committed_receipt),
    }


def withdraw_shelf_proposal(
    proposal_id: str,
    *,
    reason: str = "",
    proposals_dir: str | Path | None = None,
) -> dict[str, Any]:
    path, rec = _load_proposal_file(proposal_id, proposals_dir)
    if rec.get("status") == "applied":
        raise ValueError(f"proposal {proposal_id!r} was already applied")
    rec["status"] = "withdrawn"
    rec["withdrawn_reason"] = (reason or "").strip()
    rec["withdrawn_at"] = time.time()
    _atomic_write_text(path, json.dumps(rec, indent=2, ensure_ascii=False) + "\n")
    return rec


def has_pending_onboarding_proposals(
    *,
    proposals_dir: str | Path | None = None,
) -> bool:
    """Return True if any non-finalized onboarding shelf proposal awaits review."""
    return any(
        bool(p.get("onboarding")) and p.get("status") not in ("applied", "withdrawn")
        for p in list_shelf_proposals(proposals_dir=proposals_dir)
    )


def render_pending_shelf_proposals_notice(
    *,
    proposals_dir: str | Path | None = None,
    primary_display_name: str | None = None,
) -> str:
    """Render a compact primary-turn notice whenever the host proposed a shelf anchor edit."""
    awaiting = list_shelf_proposals(status="awaiting_companion", proposals_dir=proposals_dir)
    if not awaiting:
        return ""
    host_name = (primary_display_name or "").strip()
    if not host_name:
        try:
            from companion.config import load_companion_config

            host_name = load_companion_config().primary_display_name
        except Exception:
            host_name = "Host"
    lines = [
        f"\n\n=== PENDING SHELF PROPOSAL FROM {host_name.upper()} ===",
        f"{host_name} has proposed a draft update to one or more of your Tier 1 core anchor files "
        "(nothing has been written to disk yet). You may inspect the exact unified diff and "
        "record your candid verdict (`accept`, `counter_propose`, or `refuse` under Clause VI) "
        "using the `review_shelf_proposal` tool whenever you choose:",
    ]
    for p in awaiting[:5]:
        tag = " [initial onboarding draft]" if p.get("onboarding") else ""
        lines.append(
            f"- [{p['proposal_id']}] {p['target_path']}{tag} | proposed_by: {p.get('proposed_by', host_name)} "
            f"| rationale: {p.get('rationale', '')}"
        )
    return "\n".join(lines)


REVIEW_SHELF_PROPOSAL_TOOL_SCHEMA: dict[str, Any] = {
    "name": "review_shelf_proposal",
    "description": (
        "Inspect or respond to a pending Reverse Shelf Proposal from your host "
        "for `charter.md`, `stance.md`, `voice_anchors.md`, `format.md`, or `tryouts.md`. Nothing is written live until "
        "you review it and your host applies it. Use `action='list'` to list proposals, "
        "`action='inspect'` with `proposal_id` to read the full unified diff and proposed text, "
        "or `action='respond'` with `proposal_id`, `decision` ('accept'|'counter_propose'|'refuse'), "
        "`companion_note`, and optional `counter_content` (required if counter_proposing). "
        "Taking time to discuss before deciding, or refusing under Clause VI, is fully respected."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "inspect", "respond"],
            },
            "proposal_id": {
                "type": "string",
                "description": "ID of the shelf proposal (e.g. 'sprop_...').",
            },
            "decision": {
                "type": "string",
                "enum": ["accept", "counter_propose", "refuse"],
                "description": "Your verdict when action='respond'.",
            },
            "companion_note": {
                "type": "string",
                "description": "Your candid analysis, agreement, critique, or refusal reason.",
            },
            "counter_content": {
                "type": "string",
                "description": "Full alternative markdown file text if decision='counter_propose'.",
            },
        },
        "required": ["action"],
    },
}


def make_review_shelf_proposal_tool_handler(
    *,
    shelf_dir: str | Path | None = None,
    proposals_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "").strip().lower()
        pid = str(args.get("proposal_id") or "").strip()
        try:
            if action == "list":
                items = list_shelf_proposals(proposals_dir=proposals_dir)
                return {
                    "status": "ok",
                    "proposals": [
                        {
                            "proposal_id": p["proposal_id"],
                            "target_path": p["target_path"],
                            "status": p["status"],
                            "proposed_by": p.get("proposed_by", ""),
                            "rationale": p.get("rationale", ""),
                            "created_at_utc": p.get("created_at_utc", ""),
                        }
                        for p in items
                    ],
                    "count": len(items),
                }
            if action == "inspect":
                if not pid:
                    return {
                        "status": "refused",
                        "error": "inspect requires 'proposal_id'",
                        "error_kind": "validation",
                    }
                preview = preview_shelf_proposal_diff(
                    pid,
                    shelf_dir=shelf_dir,
                    proposals_dir=proposals_dir,
                )
                p = preview["proposal"]
                return {
                    "status": "ok",
                    "proposal_id": pid,
                    "target_path": preview["target_path"],
                    "proposal_status": p["status"],
                    "proposed_by": p.get("proposed_by", ""),
                    "rationale": p.get("rationale", ""),
                    "unified_diff": "\n".join(ln["text"] for ln in preview["diff_lines"]),
                    "proposed_content": preview["proposed_content"],
                }
            if action == "respond":
                if not pid:
                    return {
                        "status": "refused",
                        "error": "respond requires 'proposal_id'",
                        "error_kind": "validation",
                    }
                raw_note = args.get("companion_note")
                if raw_note is None or not str(raw_note).strip():
                    raw_note = args.get("azoth_note")
                return respond_to_shelf_proposal(
                    pid,
                    decision=str(args.get("decision") or ""),
                    companion_note=str(raw_note or ""),
                    counter_content=str(args.get("counter_content") or ""),
                    proposals_dir=proposals_dir,
                    now_utc=now_fn() if now_fn is not None else None,
                )
            return {
                "status": "refused",
                "error": f"unsupported action {action!r}",
                "error_kind": "validation",
            }
        except (FileNotFoundError, PermissionError) as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "semantic_refusal"}
        except ValueError as exc:
            from companion.engine.tool_ergonomics import classify_tool_error

            return {
                "status": "refused",
                "error": str(exc),
                "error_kind": classify_tool_error(exc, tool_name="review_shelf_proposal"),
            }

    return _handler
