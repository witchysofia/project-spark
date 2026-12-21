"""Per-resident, per-channel Discord porch summary store (non-instruction continuity record).

Invariants:
- Files live strictly under `<discord_dir>/` (isolated per entity & per channel):
  - `porch-summary-<channel_id>.md` (human & resident readable Markdown)
  - `porch-summary-<channel_id>.meta.json` (`version`, `sha256`, `updated_at_utc`, `updated_by`, `approved`)
  - `porch-summary-backups/<channel_id>.v<version>.md` (prior approved revisions)
  - `porch-summary-proposals/<channel_id>/<proposal_id>.json` (resident-proposed updates; NEVER silently applied)
- No silent auto-rewriting of resident positions: live summaries change ONLY via approved
  Sofia/resident edit path or approved proposal.
- Metadata logs record version/hash/channel/actor only — zero summary text.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import re
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.discord.state import DoorwayMetadataLog, resolve_discord_data_dir

_CHANNEL_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_PROPOSAL_ID_RE = re.compile(r"^prop_[a-f0-9]{10,24}$")
MAX_PORCH_SUMMARY_CHARS = 8000


def _now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _validate_channel_id(channel_id: str) -> str:
    cid = str(channel_id or "").strip()
    if not cid or not _CHANNEL_ID_RE.fullmatch(cid) or ".." in cid:
        raise ValueError(f"invalid Discord channel_id for porch summary: {channel_id!r}")
    return cid


def _validate_proposal_id(proposal_id: str) -> str:
    pid = str(proposal_id or "").strip()
    if not pid or not _PROPOSAL_ID_RE.fullmatch(pid):
        raise ValueError(f"invalid porch summary proposal_id: {proposal_id!r}")
    return pid


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    except Exception:
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    _atomic_write_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def _summary_paths(channel_id: str, discord_dir: str | Path | None = None) -> tuple[Path, Path]:
    cid = _validate_channel_id(channel_id)
    base = resolve_discord_data_dir(discord_dir).resolve()
    md_path = (base / f"porch-summary-{cid}.md").resolve()
    meta_path = (base / f"porch-summary-{cid}.meta.json").resolve()
    if md_path.parent != base or meta_path.parent != base:
        raise ValueError("porch summary path escapes discord data dir")
    return md_path, meta_path


def _proposals_dir(channel_id: str, discord_dir: str | Path | None = None) -> Path:
    cid = _validate_channel_id(channel_id)
    base = resolve_discord_data_dir(discord_dir).resolve()
    pdir = (base / "porch-summary-proposals" / cid).resolve()
    if not str(pdir).startswith(str(base)):
        raise ValueError("porch summary proposal path escapes discord data dir")
    return pdir


@dataclass(frozen=True)
class PorchSummary:
    channel_id: str
    content: str
    version: int
    sha256: str
    sha256_prefix: str
    updated_at_utc: str
    updated_by: str
    approved: bool
    note: str = ""
    path: str = ""


def load_porch_summary(
    channel_id: str,
    *,
    discord_dir: str | Path | None = None,
) -> PorchSummary | None:
    """Load one resident/channel porch summary, returning `None` cleanly if absent."""
    try:
        cid = _validate_channel_id(channel_id)
        md_path, meta_path = _summary_paths(cid, discord_dir)
    except ValueError:
        return None
    if not md_path.is_file():
        return None
    try:
        content = md_path.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if not content:
        return None
    digest = _sha256_text(content)
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        try:
            loaded = json.loads(meta_path.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                meta = loaded
        except (OSError, ValueError):
            meta = {}
    version = max(1, int(meta.get("version") or 1))
    return PorchSummary(
        channel_id=cid,
        content=content,
        version=version,
        sha256=digest,
        sha256_prefix=digest[:12],
        updated_at_utc=str(meta.get("updated_at_utc") or ""),
        updated_by=str(meta.get("updated_by") or "unknown"),
        approved=bool(meta.get("approved", True)),
        note=str(meta.get("note") or ""),
        path=str(md_path),
    )


def write_approved_porch_summary(
    channel_id: str,
    content: str,
    *,
    actor: str,
    note: str = "",
    discord_dir: str | Path | None = None,
    metadata_log: DoorwayMetadataLog | None = None,
) -> PorchSummary:
    """Write an explicitly approved porch summary revision with backup, version bump & hash."""
    cid = _validate_channel_id(channel_id)
    cleaned = str(content or "").strip()
    if not cleaned:
        raise ValueError("porch summary content cannot be empty")
    if len(cleaned) > MAX_PORCH_SUMMARY_CHARS:
        raise ValueError(
            f"porch summary exceeds max length ({len(cleaned)} > {MAX_PORCH_SUMMARY_CHARS} chars)"
        )
    clean_actor = str(actor or "").strip()[:64]
    if not clean_actor:
        raise ValueError("actor is required for porch summary updates")

    base = resolve_discord_data_dir(discord_dir).resolve()
    md_path, meta_path = _summary_paths(cid, base)
    existing = load_porch_summary(cid, discord_dir=base)
    next_version = (existing.version + 1) if existing is not None else 1

    if existing is not None:
        backup_dir = base / "porch-summary-backups"
        backup_path = backup_dir / f"{cid}.v{existing.version}.md"
        _atomic_write_text(backup_path, existing.content + "\n")

    digest = _sha256_text(cleaned)
    now_iso = _now_iso()
    _atomic_write_text(md_path, cleaned + "\n")
    meta = {
        "channel_id": cid,
        "version": next_version,
        "sha256": digest,
        "sha256_prefix": digest[:12],
        "updated_at_utc": now_iso,
        "updated_by": clean_actor,
        "approved": True,
        "note": str(note or "").strip()[:240],
    }
    _atomic_write_json(meta_path, meta)

    if metadata_log is not None:
        metadata_log.write(
            "porch_summary_updated",
            channel_id=cid,
            actor=clean_actor,
            porch_summary_version=next_version,
            porch_summary_sha256_prefix=digest[:12],
            chars=len(cleaned),
        )

    return PorchSummary(
        channel_id=cid,
        content=cleaned,
        version=next_version,
        sha256=digest,
        sha256_prefix=digest[:12],
        updated_at_utc=now_iso,
        updated_by=clean_actor,
        approved=True,
        note=meta["note"],
        path=str(md_path),
    )


def create_porch_summary_proposal(
    channel_id: str,
    proposed_content: str,
    *,
    rationale: str = "",
    wake_id: str = "",
    author: str = "resident",
    discord_dir: str | Path | None = None,
    metadata_log: DoorwayMetadataLog | None = None,
) -> dict[str, Any]:
    """Queue a resident-proposed porch summary update (NEVER overwrites live summary directly)."""
    cid = _validate_channel_id(channel_id)
    cleaned = str(proposed_content or "").strip()
    if not cleaned:
        raise ValueError("proposed porch summary content cannot be empty")
    if len(cleaned) > MAX_PORCH_SUMMARY_CHARS:
        raise ValueError(
            f"proposed porch summary exceeds max length ({len(cleaned)} > {MAX_PORCH_SUMMARY_CHARS} chars)"
        )
    base = resolve_discord_data_dir(discord_dir).resolve()
    current = load_porch_summary(cid, discord_dir=base)
    prop_id = f"prop_{uuid.uuid4().hex[:12]}"
    digest = _sha256_text(cleaned)
    now_iso = _now_iso()
    record: dict[str, Any] = {
        "proposal_id": prop_id,
        "channel_id": cid,
        "status": "pending",
        "author": str(author or "resident").strip()[:64],
        "wake_id": str(wake_id or "").strip()[:64],
        "base_version": current.version if current is not None else 0,
        "base_sha256_prefix": current.sha256_prefix if current is not None else "",
        "proposed_sha256": digest,
        "proposed_sha256_prefix": digest[:12],
        "rationale": str(rationale or "").strip()[:400],
        "proposed_content": cleaned,
        "created_at_utc": now_iso,
        "resolved_at_utc": "",
        "resolved_by": "",
    }
    prop_path = _proposals_dir(cid, base) / f"{prop_id}.json"
    _atomic_write_json(prop_path, record)

    if metadata_log is not None:
        metadata_log.write(
            "porch_summary_proposed",
            channel_id=cid,
            proposal_id=prop_id,
            wake_id=record["wake_id"],
            author=record["author"],
            base_version=record["base_version"],
            base_sha256_prefix=record["base_sha256_prefix"],
            proposed_sha256_prefix=digest[:12],
            chars=len(cleaned),
        )
    return {
        "ok": True,
        "proposal_id": prop_id,
        "channel_id": cid,
        "status": "pending",
        "base_version": record["base_version"],
        "proposed_sha256_prefix": digest[:12],
    }


def list_porch_summary_proposals(
    channel_id: str,
    *,
    discord_dir: str | Path | None = None,
    status: str = "pending",
) -> list[dict[str, Any]]:
    """List porch summary proposals for one channel (summary metadata + proposed text for host review)."""
    cid = _validate_channel_id(channel_id)
    pdir = _proposals_dir(cid, discord_dir)
    if not pdir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(pdir.glob("prop_*.json")):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        if status and data.get("status") != status:
            continue
        out.append(data)
    return out


def approve_porch_summary_proposal(
    channel_id: str,
    proposal_id: str,
    *,
    actor: str | None = None,
    approver_channel: str = "cli_host",
    approver_verified_by: str | None = None,
    source_ref: dict[str, Any] | None = None,
    discord_dir: str | Path | None = None,
    approvals_dir: str | Path | None = None,
    metadata_log: DoorwayMetadataLog | None = None,
) -> dict[str, Any]:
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

    cid = _validate_channel_id(channel_id)
    pid = _validate_proposal_id(proposal_id)
    base = resolve_discord_data_dir(discord_dir).resolve()
    prop_path = _proposals_dir(cid, base) / f"{pid}.json"
    if not prop_path.is_file():
        raise FileNotFoundError(f"proposal {pid} not found for channel {cid}")
    data = json.loads(prop_path.read_text(encoding="utf-8"))
    if data.get("status") != "pending":
        raise ValueError(f"proposal {pid} is already {data.get('status')!r}")

    eff_approvals = (
        Path(approvals_dir)
        if approvals_dir is not None
        else infer_sibling_approvals_dir(base)
    )
    eff_chan = str(approver_channel or "cli_host").strip()
    eff_actor = str(actor or "").strip()
    if not eff_actor:
        if eff_chan == "web_host":
            raise PermissionError(
                "web_host approval requires an explicit server-verified actor username "
                "(use companion.views._web_approver_context)"
            )
        eff_actor = "unspecified_local_cli"
    eff_verified_by = str(
        approver_verified_by
        or ("django_session_auth" if eff_chan == "web_host" else "local_cli")
    ).strip()
    proposed_text = str(data.get("proposed_content") or "")
    summary_md_path, _summary_meta_path = _summary_paths(cid, base)
    before_sha = snapshot_file_sha256_readonly(summary_md_path) or ""
    eff_source_ref = (
        source_ref
        if isinstance(source_ref, dict)
        else build_source_ref(ref_type="proposal_id", ref_id=pid)
    )
    resolved_scope = build_resolved_effective_scope(
        surface="discord_porch_summary",
        target_path=f"data/discord/porch-summary-{cid}.md",
        operation="approve_porch_summary_proposal",
        effective_channels=[cid],
        effective_flags={"base_version": int(data.get("base_version") or 0)},
    )
    pending_receipt = begin_approval_receipt(
        op_key=f"porch_summary:approve:{cid}:{pid}",
        writer_module="companion.discord.porch_summary",
        approver_username=eff_actor,
        approver_channel=eff_chan,
        approver_verified_by=eff_verified_by,
        resolved_effective_scope=resolved_scope,
        payload_sha256=digest_payload(proposed_text),
        source_ref=eff_source_ref,
        record_refs={"proposal_id": pid},
        before_sha256=before_sha,
        revocable=True,
        revocable_by="write_approved_porch_summary",
        approvals_dir=eff_approvals,
    )
    receipt_id = str(pending_receipt["receipt_id"])
    try:
        summary = write_approved_porch_summary(
            cid,
            proposed_text,
            actor=eff_actor,
            note=f"approved proposal {pid}",
            discord_dir=base,
            metadata_log=metadata_log,
        )
        committed_receipt = commit_approval_receipt(
            receipt_id,
            target_file_path=summary_md_path,
            proposal_id=pid,
            revision=summary.version,
            approvals_dir=eff_approvals,
        )
    except Exception as exc:
        try:
            abort_approval_receipt(
                receipt_id,
                abort_reason=type(exc).__name__,
                approvals_dir=eff_approvals,
            )
        except Exception:
            pass
        raise

    data["status"] = "approved"
    data["resolved_at_utc"] = _now_iso()
    data["resolved_by"] = eff_actor[:64]
    data["applied_version"] = summary.version
    data["approval_receipt_id"] = committed_receipt["receipt_id"]
    _atomic_write_json(prop_path, data)
    return {
        "ok": True,
        "proposal_id": pid,
        "channel_id": cid,
        "status": "approved",
        "version": summary.version,
        "sha256_prefix": summary.sha256_prefix,
        "approval_receipt_id": committed_receipt["receipt_id"],
        "approval_receipt": render_resident_approval_receipt(committed_receipt),
    }


def reject_porch_summary_proposal(
    channel_id: str,
    proposal_id: str,
    *,
    actor: str = "sofia",
    reason: str = "",
    discord_dir: str | Path | None = None,
    metadata_log: DoorwayMetadataLog | None = None,
) -> dict[str, Any]:
    cid = _validate_channel_id(channel_id)
    pid = _validate_proposal_id(proposal_id)
    base = resolve_discord_data_dir(discord_dir).resolve()
    prop_path = _proposals_dir(cid, base) / f"{pid}.json"
    if not prop_path.is_file():
        raise FileNotFoundError(f"proposal {pid} not found for channel {cid}")
    data = json.loads(prop_path.read_text(encoding="utf-8"))
    if data.get("status") != "pending":
        raise ValueError(f"proposal {pid} is already {data.get('status')!r}")
    data["status"] = "rejected"
    data["resolved_at_utc"] = _now_iso()
    data["resolved_by"] = str(actor or "sofia").strip()[:64]
    data["reject_reason"] = str(reason or "").strip()[:240]
    _atomic_write_json(prop_path, data)
    if metadata_log is not None:
        metadata_log.write(
            "porch_summary_rejected",
            channel_id=cid,
            proposal_id=pid,
            actor=data["resolved_by"],
        )
    return {
        "ok": True,
        "proposal_id": pid,
        "channel_id": cid,
        "status": "rejected",
    }
