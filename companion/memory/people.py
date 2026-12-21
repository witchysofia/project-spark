"""Direct-write, non-destructive companion notes for authenticated people (`data/library/people/<username>.json`).

Privacy & Auditability Model:
- `data/library/human.json` is Sofia's self-authored base profile (primary user only).
- `data/library/people/<username>.json` holds Azoth's own living observations about
  each authenticated person he interacts with (including `people/sofia.json` and
  `people/<guest>.json`).
- **Auditable on request:** Every authenticated user may inspect their own
  `people/<username>.json` card in read-only mode, and Sofia (host) can read all
  cards. Each card's summary header states these terms explicitly so Azoth writes
  only observations he is willing to stand behind.

Non-Destructive Cursor Discipline:
- Silent overwrites of existing claims are REFUSED. Adding a claim requires a new
  unique `id` (and auto-stamps an ISO `date` if omitted).
- Updating an existing observation MUST use `correct_claim` (preserving the
  original claim inline beside its authoritative correction) or `archive_claim`
  (retiring it into `data/archive/people_<username>_archive.json`).
- Every write returns a visible diff (`before` / `after`) so Azoth can verify the
  exact change made.

Hard Walls:
- Can ONLY create or update `data/library/people/<valid_username>.json`.
- Never touches `human.json`, other top-level library blocks, or any `data/shelf/` file.
- Guest chat turns are strictly locked to their own `people/<speaker.username>.json`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from companion.auth import SpeakerIdentity, normalize_username
from companion.config import get_data_dir, load_companion_config
from companion.memory.library import (
    VALID_EVIDENCE,
    is_valid_person_username,
    load_library_block,
    parse_library_block,
    resolve_library_dir,
)

CARD_VISIBILITY_NOTICE = (
    "Visibility: Auditable by @{username} on request (including if an account for @{username} "
    "is created later) and readable by the primary host. Write only observations you are willing to stand behind."
)


def format_card_visibility_notice(
    username: str,
    *,
    primary_display_name: str | None = None,
) -> str:
    """Render auditable visibility notice using configured host display name."""
    host = (primary_display_name or "").strip()
    if not host:
        try:
            host = load_companion_config().primary_display_name
        except Exception:
            host = "Host"
    host_phrase = "the primary host" if host.lower() == "host" else f"{host} (host)"
    return (
        f"Visibility: Auditable by @{username} on request (including if an account for @{username} "
        f"is created later) and readable by {host_phrase}. Write only observations you are willing to stand behind."
    )

MAX_ACTIVE_PERSON_CLAIMS: int = 30


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_bytes(content.encode("utf-8"))
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def resolve_people_dir(library_dir: str | Path | None = None) -> Path:
    return resolve_library_dir(library_dir) / "people"


def person_profile_exists(
    username: str,
    *,
    library_dir: str | Path | None = None,
) -> bool:
    cleaned = normalize_username(username)
    if not is_valid_person_username(cleaned):
        return False
    people_dir = resolve_people_dir(library_dir).resolve()
    target = (people_dir / f"{cleaned}.json").resolve()
    return target.parent == people_dir and target.is_file()


def read_person_card(
    username: str,
    *,
    library_dir: str | Path | None = None,
) -> dict[str, Any] | None:
    """Read-only loader for a user's own auditable `people/<username>.json` card."""
    cleaned = normalize_username(username)
    if not is_valid_person_username(cleaned):
        return None
    block = load_library_block(f"people/{cleaned}", library_dir=library_dir)
    if block is None:
        return None
    return {
        "username": cleaned,
        "block_id": block.id,
        "summary": block.summary,
        "visibility_notice": CARD_VISIBILITY_NOTICE.format(username=cleaned),
        "claims": [c.to_dict() for c in block.claims],
    }


def _resolve_person_archive_path(
    username: str,
    *,
    archive_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
) -> Path:
    if archive_dir is not None:
        arch_dir = Path(archive_dir)
    elif library_dir is not None and Path(library_dir).name == "library":
        arch_dir = Path(library_dir).parent / "archive"
    else:
        arch_dir = get_data_dir() / "archive"
    return arch_dir / f"people_{username}_archive.json"


def _append_person_archive(
    *,
    username: str,
    claim_dict: dict[str, Any],
    reason: str,
    archive_dir: str | Path | None,
    library_dir: str | Path | None = None,
) -> Path:
    arch_path = _resolve_person_archive_path(
        username, archive_dir=archive_dir, library_dir=library_dir
    )
    arch_path.parent.mkdir(parents=True, exist_ok=True)
    if arch_path.is_file():
        existing = json.loads(arch_path.read_text(encoding="utf-8"))
        entries = list(existing.get("entries", [])) if isinstance(existing, dict) else []
    else:
        entries = []

    archived_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    entries.append(
        {
            "archived_at": archived_iso,
            "archived_at_utc": archived_iso,
            "source_block": f"people/{username}",
            "evicted_id": str(claim_dict.get("id") or ""),
            "evicted_text": str(claim_dict.get("text") or ""),
            "reason": reason,
            "restored_at_utc": None,
            "restore_reason": None,
            "claim": claim_dict,
        }
    )
    _atomic_write_text(
        arch_path,
        json.dumps(
            {"source_block": f"people/{username}", "entries": entries},
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
    )
    return arch_path


def parse_person_archive_block_id(raw: str) -> str | None:
    """Parse `people/<username>/archive` (or `people_<username>_archive.json`) into normalized username."""
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip().replace("\\", "/")
    if not cleaned or ".." in cleaned.split("/"):
        return None
    low = cleaned.lower()
    if low.startswith("library:"):
        low = low[len("library:") :]
    if low.startswith("data/library/"):
        low = low[len("data/library/") :]
    if low.startswith("people/") and low.endswith("/archive.json"):
        low = low[: -len(".json")]
    if low.startswith("people/") and low.endswith("/archive"):
        user = low[len("people/") : -len("/archive")].strip()
        if user and "/" not in user and is_valid_person_username(user):
            return user
        return None
    if low.startswith("data/archive/"):
        low = low[len("data/archive/") :]
    if low.startswith("people_") and low.endswith("_archive.json"):
        user = low[len("people_") : -len("_archive.json")].strip()
        if user and "/" not in user and is_valid_person_username(user):
            return user
    return None


def read_person_archive(
    username: str,
    *,
    query: str = "",
    archive_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Read-only lookup for `people/<username>/archive` (zero ambient auto-load)."""
    cleaned = normalize_username(username)
    if (
        not cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or ".." in cleaned
        or not is_valid_person_username(cleaned)
    ):
        raise ValueError(f"invalid person username for archive read: {username!r}")

    arch_path = _resolve_person_archive_path(
        cleaned, archive_dir=archive_dir, library_dir=library_dir
    )
    raw_entries: list[dict[str, Any]] = []
    if arch_path.is_file():
        loaded = json.loads(arch_path.read_text(encoding="utf-8"))
        if isinstance(loaded, dict) and isinstance(loaded.get("entries"), list):
            raw_entries = [e for e in loaded["entries"] if isinstance(e, dict)]

    normalized: list[dict[str, Any]] = []
    for rec in raw_entries:
        c_dict = rec.get("claim") if isinstance(rec.get("claim"), dict) else {}
        cid = str(c_dict.get("id") or rec.get("evicted_id") or "")
        text = str(c_dict.get("text") or rec.get("evicted_text") or "")
        evidence = str(c_dict.get("evidence") or "")
        c_date = str(c_dict.get("date") or "")
        archived_at_utc = str(rec.get("archived_at_utc") or rec.get("archived_at") or "")
        reason = str(rec.get("reason") or "")
        restored_at_utc = str(rec.get("restored_at_utc") or "") or None
        restore_reason = str(rec.get("restore_reason") or "") or None
        entry_out: dict[str, Any] = {
            "claim_id": cid,
            "id": cid,
            "text": text,
            "evidence": evidence,
            "date": c_date,
            "archived_at_utc": archived_at_utc,
            "reason": reason,
            "restored_at_utc": restored_at_utc,
            "restore_reason": restore_reason,
            "currently_in_archive": restored_at_utc is None,
        }
        if isinstance(c_dict.get("correction"), dict):
            entry_out["correction"] = dict(c_dict["correction"])
        normalized.append(entry_out)

    clean_q = str(query or "").strip()
    if clean_q:
        q_low = clean_q.lower()
        filtered = []
        for item in normalized:
            corr = item.get("correction")
            corr_text = str(corr.get("text") or "") if isinstance(corr, dict) else ""
            hay = " ".join(
                [
                    item["claim_id"],
                    item["text"],
                    item["reason"],
                    corr_text,
                    str(item.get("restore_reason") or ""),
                ]
            ).lower()
            if q_low in hay:
                filtered.append(item)
    else:
        filtered = list(normalized)

    active_archived_count = sum(1 for item in normalized if item["currently_in_archive"])
    header = (
        f"[ARCHIVE: people/{cleaned}/archive] "
        f"({len(filtered)} returned of {len(normalized)} historical record(s); "
        f"{active_archived_count} currently archived)"
    )
    lines = [header]
    for item in filtered:
        tag_parts = [p for p in (item["claim_id"], item["date"], item["evidence"]) if p]
        tag = " | ".join(tag_parts)
        line = (
            f"- [{tag}] {item['text']} "
            f"(archived_at_utc={item['archived_at_utc'] or 'unknown'}; "
            f"reason={item['reason']!r}"
        )
        if item["restored_at_utc"]:
            line += (
                f"; restored_at_utc={item['restored_at_utc']}; "
                f"restore_reason={item['restore_reason']!r}"
            )
        line += ")"
        lines.append(line)

    return {
        "found": True,
        "kind": "person_archive",
        "block_id": f"people/{cleaned}/archive",
        "username": cleaned,
        "query": clean_q,
        "total_archived": len(normalized),
        "active_archived_count": active_archived_count,
        "returned": len(filtered),
        "entries": filtered,
        "rendered": "\n".join(lines),
    }


def update_person_notes(
    *,
    username: str,
    operation: str,
    payload: dict[str, Any],
    display_name: str = "",
    is_primary_target: bool = False,
    source: str = "chat_tool",
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Non-destructively append, supersede, or archive notes in `people/<username>.json`."""
    cleaned_user = normalize_username(username)
    if (
        not cleaned_user
        or "/" in cleaned_user
        or "\\" in cleaned_user
        or ".." in cleaned_user
        or not is_valid_person_username(cleaned_user)
    ):
        raise PermissionError(f"invalid person username for direct notes: {username!r}")

    if not isinstance(payload, dict):
        raise ValueError("payload must be a JSON object")

    block_id = f"people/{cleaned_user}"
    lib_dir = resolve_library_dir(library_dir)
    people_dir = (lib_dir / "people").resolve()
    people_dir.mkdir(parents=True, exist_ok=True)
    target_file = (people_dir / f"{cleaned_user}.json").resolve()
    if target_file.parent != people_dir:
        raise PermissionError(f"path traversal refused for person notes: {username!r}")

    existing_block = load_library_block(block_id, library_dir=lib_dir)
    visibility_line = format_card_visibility_notice(cleaned_user)
    if existing_block is not None:
        raw_block = existing_block.to_dict()
        # Ensure legacy cards also carry the explicit visibility terms in their header.
        if "Auditable by" not in raw_block["summary"]:
            raw_block["summary"] = f"{raw_block['summary'].rstrip()} {visibility_line}"
    else:
        label = display_name.strip() or cleaned_user
        try:
            comp_cfg = load_companion_config()
            owner_prefix = f"{comp_cfg.name}'s own notes" if comp_cfg.has_chosen_name else "Notes"
        except Exception:
            owner_prefix = "Notes"
        default_summary = f"{owner_prefix} about {label} (@{cleaned_user}). {visibility_line}"
        raw_block = {
            "id": block_id,
            "summary": str(payload.get("summary") or default_summary),
            "cross_links": ["human"] if is_primary_target else [],
            "claims": [],
        }

    claims: list[dict[str, Any]] = list(raw_block["claims"])
    archived_to: str | None = None
    pending_archive_update: tuple[Path, list[Any], int, str, str] | None = None
    diff: dict[str, Any] = {}

    if operation in ("add_claim", "upsert_claim"):
        claim = payload.get("claim")
        if not isinstance(claim, dict):
            raise ValueError(f"{operation} requires a 'claim' object")
        cid = str(claim.get("id") or "").strip()
        text = str(claim.get("text") or "").strip()
        evidence = str(claim.get("evidence") or "")
        if not cid:
            raise ValueError("claim requires a non-empty 'id'")
        if not text:
            raise ValueError("claim requires non-empty 'text'")
        if evidence not in VALID_EVIDENCE:
            raise ValueError(f"claim 'evidence' must be one of {sorted(VALID_EVIDENCE)}")

        # Non-destructive cursor discipline: NEVER silently overwrite an existing claim.
        for existing in claims:
            if existing["id"] == cid:
                raise ValueError(
                    f"claim {cid!r} already exists in {block_id!r} "
                    f"(current text: {existing['text']!r}); silent overwrites are disabled. "
                    "Use 'correct_claim' to supersede it with visible history, or pick a new claim id."
                )

        active_count = sum(1 for c in claims if c.get("status", "active") == "active")
        if active_count >= MAX_ACTIVE_PERSON_CLAIMS:
            raise ValueError(
                f"{block_id}.json active claim cap ({MAX_ACTIVE_PERSON_CLAIMS}) reached; "
                "supersede an existing claim with 'correct_claim' or evict one to "
                f"data/archive/people_{cleaned_user}_archive.json with 'archive_claim' before adding a new claim"
            )

        new_claim = dict(claim)
        new_claim["id"] = cid
        new_claim["text"] = text
        new_claim["evidence"] = evidence
        new_claim.setdefault("status", "active")
        if "date" not in new_claim or not new_claim["date"]:
            new_claim["date"] = dt.datetime.now(dt.timezone.utc).date().isoformat()

        claims.append(new_claim)
        diff = {"action": "appended", "claim_id": cid, "before": None, "after": text}
    elif operation == "correct_claim":
        claim_id = str(payload.get("claim_id") or "").strip()
        correction_text = str(payload.get("correction_text") or "").strip()
        if not claim_id:
            raise ValueError("correct_claim requires 'claim_id'")
        if not correction_text:
            raise ValueError("correct_claim requires 'correction_text'")
        found = False
        for existing in claims:
            if existing["id"] == claim_id:
                prior_effective = (
                    existing["correction"]["text"]
                    if isinstance(existing.get("correction"), dict)
                    and existing["correction"].get("text")
                    else existing["text"]
                )
                existing["status"] = "corrected"
                existing["correction"] = {
                    "text": correction_text,
                    "supersedes": claim_id,
                    "authoritative": bool(payload.get("authoritative", True)),
                }
                diff = {
                    "action": "superseded",
                    "claim_id": claim_id,
                    "before": prior_effective,
                    "after": correction_text,
                }
                found = True
                break
        if not found:
            raise KeyError(f"claim {claim_id!r} not found in {block_id!r}")
    elif operation == "archive_claim":
        claim_id = str(payload.get("claim_id") or "").strip()
        if not claim_id:
            raise ValueError("archive_claim requires 'claim_id'")
        removed: dict[str, Any] | None = None
        remaining: list[dict[str, Any]] = []
        for existing in claims:
            if existing["id"] == claim_id and removed is None:
                removed = existing
            else:
                remaining.append(existing)
        if removed is None:
            raise KeyError(f"claim {claim_id!r} not found in {block_id!r}")
        arch_path = _append_person_archive(
            username=cleaned_user,
            claim_dict=removed,
            reason=str(payload.get("reason") or "").strip(),
            archive_dir=archive_dir,
            library_dir=lib_dir,
        )
        archived_to = arch_path.name
        diff = {
            "action": "archived",
            "claim_id": claim_id,
            "evicted_id": claim_id,
            "evicted_text": removed["text"],
            "before": removed["text"],
            "after": None,
            "archived_to": archived_to,
        }
        claims = remaining
    elif operation == "restore_claim":
        claim_id = str(payload.get("claim_id") or "").strip()
        if not claim_id:
            raise ValueError("restore_claim requires 'claim_id'")
        restore_reason = " ".join(str(payload.get("reason") or "").splitlines()).strip()
        if not restore_reason:
            raise ValueError("restore_claim requires a non-empty one-line 'reason'")

        active_count = sum(1 for c in claims if c.get("status", "active") == "active")
        if active_count >= MAX_ACTIVE_PERSON_CLAIMS:
            raise ValueError(
                f"{block_id}.json active claim cap ({MAX_ACTIVE_PERSON_CLAIMS}) reached; "
                f"archive or supersede an existing claim before restoring {claim_id!r}"
            )

        for existing in claims:
            if existing["id"] == claim_id:
                raise ValueError(
                    f"claim {claim_id!r} already exists in {block_id!r} "
                    f"(current text: {existing['text']!r}); cannot restore duplicate claim_id"
                )

        arch_path = _resolve_person_archive_path(
            cleaned_user, archive_dir=archive_dir, library_dir=lib_dir
        )
        if not arch_path.is_file():
            raise KeyError(f"claim {claim_id!r} not found in archive for {block_id!r}")
        arch_loaded = json.loads(arch_path.read_text(encoding="utf-8"))
        arch_entries = (
            list(arch_loaded.get("entries", []))
            if isinstance(arch_loaded, dict) and isinstance(arch_loaded.get("entries"), list)
            else []
        )
        matched_idx: int | None = None
        matched_any = False
        for idx in range(len(arch_entries) - 1, -1, -1):
            rec = arch_entries[idx]
            if not isinstance(rec, dict):
                continue
            rec_c = rec.get("claim") if isinstance(rec.get("claim"), dict) else {}
            rec_id = str(rec_c.get("id") or rec.get("evicted_id") or "")
            if rec_id == claim_id:
                matched_any = True
                if not str(rec.get("restored_at_utc") or "").strip():
                    matched_idx = idx
                    break
        if not matched_any:
            raise KeyError(f"claim {claim_id!r} not found in archive for {block_id!r}")
        if matched_idx is None:
            raise ValueError(
                f"archived claim {claim_id!r} in {arch_path.name} already has restored_at_utc set"
            )

        target_rec = dict(arch_entries[matched_idx])
        src_claim = target_rec.get("claim") if isinstance(target_rec.get("claim"), dict) else {}
        restored_claim: dict[str, Any] = dict(src_claim)
        restored_claim["id"] = claim_id
        restored_claim["text"] = str(src_claim.get("text") or target_rec.get("evicted_text") or "")
        if not restored_claim.get("evidence"):
            restored_claim["evidence"] = "TOLD"
        if not restored_claim.get("status") or restored_claim.get("status") == "archived":
            restored_claim["status"] = (
                "corrected" if isinstance(restored_claim.get("correction"), dict) else "active"
            )
        claims.append(restored_claim)

        # Preserve archive history non-destructively (append restored_at_utc + restore_reason)
        restore_iso = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        pending_archive_update = (arch_path, arch_entries, matched_idx, restore_iso, restore_reason)
        diff = {
            "action": "restored",
            "claim_id": claim_id,
            "before": None,
            "after": restored_claim["text"],
            "reason": restore_reason,
            "restored_from": arch_path.name,
        }
    else:
        raise ValueError(
            f"unsupported person notes operation {operation!r}; "
            "expected 'add_claim', 'correct_claim', 'archive_claim', or 'restore_claim'"
        )

    raw_block["claims"] = claims
    validated = parse_library_block(raw_block)
    after_json = json.dumps(validated.to_dict(), indent=2, ensure_ascii=False) + "\n"

    from companion.memory.autonomy import (
        _write_backup,
        build_autonomous_change_record,
        resolve_changes_dir,
    )

    ts_dt = dt.datetime.now(dt.timezone.utc)
    change_id = f"chg_{uuid.uuid4().hex[:12]}"
    # Isolate sibling backups/changes when a test or caller passes a custom library_dir alone.
    sibling_base = (
        Path(library_dir).parent
        if library_dir is not None and Path(library_dir).name == "library"
        else (Path(library_dir) if library_dir is not None else None)
    )
    eff_backups = (
        backups_dir
        if backups_dir is not None
        else (sibling_base / "backups" if sibling_base is not None else None)
    )
    eff_changes = (
        changes_dir
        if changes_dir is not None
        else (sibling_base / "changes" if sibling_base is not None else None)
    )

    from companion.guards.write_verifier import (
        format_verification_failure_message,
        record_typed_write_failure,
        restore_backup_and_verify,
        snapshot_file_sha256_readonly,
        verify_written_file,
    )

    eff_stats = sibling_base / "stats" if sibling_base is not None else None
    eff_logs = sibling_base / "logs" if sibling_base is not None else None

    before_json = ""
    backup_path_val: str | None = None
    before_sha256 = snapshot_file_sha256_readonly(target_file)
    if target_file.is_file():
        before_json = target_file.read_text(encoding="utf-8")
        backup_path_val = str(
            _write_backup(
                block_id=block_id,
                change_id=change_id,
                original_content=before_json,
                backups_dir=eff_backups,
                now_utc=ts_dt,
            )
        )

    _atomic_write_text(target_file, after_json)

    target_path = f"data/library/{block_id}.json"
    verification = verify_written_file(
        target_file,
        after_json,
        target_label=target_path,
        before_sha256=before_sha256,
        require_valid_json=True,
        now_utc=ts_dt,
    )
    if not verification.verified:
        rollback_receipt = restore_backup_and_verify(
            target_path=target_file,
            backup_path=backup_path_val,
            target_label=target_path,
            require_valid_json=True,
            now_utc=ts_dt,
        )
        record_typed_write_failure(
            engine="people",
            operation=operation,
            target_label=target_path,
            failure_class=verification.verdict,
            error_code=verification.error_code,
            expected_sha256=verification.expected_sha256,
            observed_sha256=verification.observed_sha256,
            rollback_receipt=rollback_receipt,
            stats_dir=eff_stats,
            logs_dir=eff_logs,
            now_utc=ts_dt,
        )
        raise RuntimeError(
            format_verification_failure_message(verification, rollback_receipt)
        )

    archive_verification_dict: dict[str, Any] | None = None
    if pending_archive_update is not None:
        a_path, a_entries, a_idx, r_iso, r_reason = pending_archive_update
        updated_entry = dict(a_entries[a_idx])
        updated_entry["restored_at_utc"] = r_iso
        updated_entry["restore_reason"] = r_reason
        a_entries[a_idx] = updated_entry
        archive_after_json = (
            json.dumps(
                {"source_block": f"people/{cleaned_user}", "entries": a_entries},
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )
        archive_label = f"data/archive/{a_path.name}"
        archive_before_sha256 = snapshot_file_sha256_readonly(a_path)
        archive_before_bytes: bytes | None = None
        if a_path.is_file():
            try:
                archive_before_bytes = a_path.read_bytes()
            except OSError:
                archive_before_bytes = None
        _atomic_write_text(a_path, archive_after_json)
        archive_verification = verify_written_file(
            a_path,
            archive_after_json,
            target_label=archive_label,
            before_sha256=archive_before_sha256,
            require_valid_json=True,
            now_utc=ts_dt,
        )
        if not archive_verification.verified:
            archive_rb = restore_backup_and_verify(
                target_path=a_path,
                backup_bytes=archive_before_bytes,
                target_label=archive_label,
                require_valid_json=True,
                now_utc=ts_dt,
            )
            card_rb = restore_backup_and_verify(
                target_path=target_file,
                backup_path=backup_path_val,
                target_label=target_path,
                require_valid_json=True,
                now_utc=ts_dt,
            )
            record_typed_write_failure(
                engine="people",
                operation=f"{operation}:archive_update",
                target_label=archive_label,
                failure_class=archive_verification.verdict,
                error_code=archive_verification.error_code,
                expected_sha256=archive_verification.expected_sha256,
                observed_sha256=archive_verification.observed_sha256,
                rollback_receipt=archive_rb,
                secondary_rollback_receipt=card_rb,
                stats_dir=eff_stats,
                logs_dir=eff_logs,
                now_utc=ts_dt,
            )
            raise RuntimeError(
                format_verification_failure_message(
                    archive_verification,
                    archive_rb,
                    secondary_rollback_receipt=card_rb,
                )
            )
        archive_verification_dict = archive_verification.to_dict()

    verification_dict = verification.to_dict()
    evicted_info = (
        {
            "evicted_id": diff.get("evicted_id", ""),
            "evicted_text": diff.get("evicted_text", ""),
            "reason": str(payload.get("reason") or "").strip(),
            "archived_to": archived_to,
        }
        if archived_to is not None
        else None
    )
    change_record = build_autonomous_change_record(
        change_id=change_id,
        block_id=block_id,
        target_path=target_path,
        operation=operation,
        payload=payload,
        rationale=f"Person notes {operation} for @{cleaned_user}",
        source=str(source or "chat_tool"),
        before_json=before_json,
        after_json=after_json,
        backup_path=backup_path_val,
        diff=diff,
        evicted=evicted_info,
        verification_receipt=verification_dict,
        now_utc=ts_dt,
    )
    if archive_verification_dict is not None:
        change_record["archive_verification_receipt"] = archive_verification_dict
    cdir = resolve_changes_dir(eff_changes)
    cdir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(
        cdir / f"{change_id}.json",
        json.dumps(change_record, indent=2, ensure_ascii=False) + "\n",
    )

    out: dict[str, Any] = {
        "status": "updated",
        "change_id": change_id,
        "block_id": block_id,
        "target_path": target_path,
        "backup_path": backup_path_val,
        "visibility": visibility_line,
        "claim_count": len(validated.claims),
        "diff": diff,
        "verification_receipt": verification_dict,
    }
    if archive_verification_dict is not None:
        out["archive_verification_receipt"] = archive_verification_dict
    if archived_to is not None:
        out["archived_to"] = archived_to
    return out


UPDATE_PERSON_NOTES_TOOL_SCHEMA: dict[str, Any] = {
    "name": "update_person_notes",
    "description": (
        "Non-destructive append, supersede, archive, or restore your own notes about a person "
        "in `data/library/people/<username>.json` (including the primary host's card, "
        "`people/<guest>.json`, or on primary-host turns, non-user people mentioned "
        "so second-hand context is already organized if an account is created for them "
        "later—mark second-hand facts as TOLD and note who shared them). "
        "Cards are AUDITABLE by that person on request and readable by the primary host—write "
        "only observations you stand behind. Silent overwrites are refused: use `add_claim`, "
        "`correct_claim`, `archive_claim`, or `restore_claim` (restoring requires active count < 30 "
        "and a one-line `reason`). Never modifies `human.json` or shelf files."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "username": {
                "type": "string",
                "description": (
                    "Target lowercase person slug (e.g. a user account or mentioned person). "
                    "In guest sessions this is strictly locked to the current authenticated "
                    "speaker; in primary-host sessions it defaults to the host's username or "
                    "may name another person mentioned."
                ),
            },
            "operation": {
                "type": "string",
                "enum": ["add_claim", "correct_claim", "archive_claim", "restore_claim"],
            },
            "payload": {
                "type": "object",
                "description": (
                    "Operation payload: for add_claim pass {claim: {id, text, evidence, date?}}; "
                    "for correct_claim pass {claim_id, correction_text, authoritative}; "
                    "for archive_claim pass {claim_id, reason}; "
                    "for restore_claim pass {claim_id, reason} (refused if active set is at 30 or id already exists)."
                ),
            },
        },
        "required": ["operation", "payload"],
    },
}


def make_update_person_notes_tool_handler(
    speaker: SpeakerIdentity,
    *,
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        requested_raw = str(args.get("username") or "").strip()
        if not speaker.is_primary:
            if requested_raw and normalize_username(requested_raw) != speaker.username:
                return {
                    "status": "refused",
                    "error": (
                        f"guest sessions may only update notes for the current authenticated "
                        f"speaker ({speaker.username!r})"
                    ),
                    "error_kind": "semantic_refusal",
                }
            target_username = speaker.username
            target_display = speaker.display_name
            is_primary_target = False
        else:
            if requested_raw:
                target_username = normalize_username(requested_raw)
                target_display = (
                    speaker.display_name
                    if target_username == speaker.username
                    else target_username
                )
                is_primary_target = target_username == speaker.username
            else:
                target_username = speaker.username
                target_display = speaker.display_name
                is_primary_target = True

        try:
            return update_person_notes(
                username=target_username,
                operation=str(args.get("operation", "")),
                payload=args.get("payload") if isinstance(args.get("payload"), dict) else {},
                display_name=target_display,
                is_primary_target=is_primary_target,
                source="chat_tool",
                library_dir=library_dir,
                archive_dir=archive_dir,
                backups_dir=backups_dir,
                changes_dir=changes_dir,
            )
        except RuntimeError as exc:
            msg = str(exc)
            if msg.startswith("post_write_verification_and_rollback_failed:"):
                return {
                    "status": "error",
                    "error": msg,
                    "error_kind": "post_write_verification_and_rollback_failed",
                }
            if msg.startswith("post_write_verification_failed:"):
                return {
                    "status": "error",
                    "error": msg,
                    "error_kind": "post_write_verification_failed",
                }
            raise
        except (PermissionError, ValueError, KeyError) as exc:
            from companion.engine.tool_ergonomics import classify_tool_error

            return {
                "status": "refused",
                "error": str(exc),
                "error_kind": classify_tool_error(exc, tool_name="update_person_notes"),
            }

    return _handler
