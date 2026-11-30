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
        tmp_path.write_text(content, encoding="utf-8")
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


def _append_person_archive(
    *,
    username: str,
    claim_dict: dict[str, Any],
    reason: str,
    archive_dir: str | Path | None,
) -> Path:
    arch_dir = (
        Path(archive_dir)
        if archive_dir is not None
        else get_data_dir() / "archive"
    )
    arch_dir.mkdir(parents=True, exist_ok=True)
    arch_path = arch_dir / f"people_{username}_archive.json"
    if arch_path.is_file():
        existing = json.loads(arch_path.read_text(encoding="utf-8"))
        entries = list(existing.get("entries", [])) if isinstance(existing, dict) else []
    else:
        entries = []

    entries.append(
        {
            "archived_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source_block": f"people/{username}",
            "evicted_id": str(claim_dict.get("id") or ""),
            "evicted_text": str(claim_dict.get("text") or ""),
            "reason": reason,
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
    else:
        raise ValueError(
            f"unsupported person notes operation {operation!r}; "
            "expected 'add_claim', 'correct_claim', or 'archive_claim'"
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

    before_json = ""
    backup_path_val: str | None = None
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
        now_utc=ts_dt,
    )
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
    }
    if archived_to is not None:
        out["archived_to"] = archived_to
    return out


UPDATE_PERSON_NOTES_TOOL_SCHEMA: dict[str, Any] = {
    "name": "update_person_notes",
    "description": (
        "Non-destructively append, supersede, or archive your own notes about a person "
        "in `data/library/people/<username>.json` (including the primary host's card, "
        "`people/<guest>.json`, or on primary-host turns, non-user people mentioned "
        "so second-hand context is already organized if an account is created for them "
        "later—mark second-hand facts as TOLD and note who shared them). "
        "Cards are AUDITABLE by that person on request and readable by the primary host—write "
        "only observations you stand behind. Silent overwrites are refused: use `add_claim`, "
        "`correct_claim`, or `archive_claim`. Never modifies `human.json` or shelf files."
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
                "enum": ["add_claim", "correct_claim", "archive_claim"],
            },
            "payload": {
                "type": "object",
                "description": (
                    "Operation payload: for add_claim pass {claim: {id, text, evidence, date?}}; "
                    "for correct_claim pass {claim_id, correction_text, authoritative}; "
                    "for archive_claim pass {claim_id, reason}."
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
        except (PermissionError, ValueError, KeyError) as exc:
            from companion.engine.tool_ergonomics import classify_tool_error

            return {
                "status": "refused",
                "error": str(exc),
                "error_kind": classify_tool_error(exc, tool_name="update_person_notes"),
            }

    return _handler
