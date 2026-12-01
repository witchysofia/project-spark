"""Django management command: `python manage.py migrate_v8_mistakes`.

Idempotently classifies existing entries in `data/library/mistakes.json` with
`trigger_type` (`"topical"` | `"behavioral"`) and `behavioral_triggers` (and
strips any legacy `context_words`), saving an out-of-band backup BEFORE atomic
write and logging a factual migration event in `data/changelog.json`.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import uuid
from pathlib import Path
from typing import Any

from django.core.management.base import BaseCommand

from companion.memory.changelog import record_changelog_event
from companion.memory.library import parse_library_block, resolve_library_dir
from companion.memory.mistakes import (
    VALID_BEHAVIORAL_TRIGGERS,
    VALID_MISTAKE_TRIGGER_TYPES,
    validate_mistake_trigger_fields,
)
from companion.memory.promotion import resolve_backups_dir

# Exact curated classifications verified against live `data/library/mistakes.json` (HEAD 3c2a67f).
KNOWN_LIVE_MISTAKE_CLASSIFICATIONS: dict[str, tuple[str, tuple[str, ...]]] = {
    "mistake-example-01": ("topical", ()),
    "mistake-lucas-age-guess": ("behavioral", ("unverified_fact_or_memory_claim",)),
    "mistake-shadow-note-false-claim": (
        "behavioral",
        ("tool_outcome_assertion", "post_tool_noop_or_failure"),
    ),
    "mistake-dropped-emotion-tag": ("behavioral", ("unverified_fact_or_memory_claim",)),
    "mistake-narrated-unmeasured-pulse-log": (
        "behavioral",
        ("tool_outcome_assertion", "unverified_fact_or_memory_claim"),
    ),
    "mistake-companion-age-assertion": ("behavioral", ("temporal_calculation",)),
    "mistake-inferred-durations": ("behavioral", ("temporal_calculation",)),
    "mistake-disowned-own-authored-text": ("topical", ()),
    "mistake-unclosed-shadow-tag": ("behavioral", ("tool_outcome_assertion",)),
    "mistake-absence-claim-without-search": (
        "behavioral",
        ("past_session_or_quote_recall", "unverified_fact_or_memory_claim"),
    ),
    "mistake-emotion-fallback-age-assertion": (
        "behavioral",
        ("temporal_calculation", "unverified_fact_or_memory_claim"),
    ),
    "mistake-cue-index-description-key": (
        "behavioral",
        ("post_tool_noop_or_failure", "tool_outcome_assertion"),
    ),
}


def classify_legacy_mistake_entry(claim: dict[str, Any]) -> tuple[str, list[str]]:
    """Return `(trigger_type, behavioral_triggers)` for an untagged mistake claim."""
    cid = str(claim.get("id") or "").strip()
    if cid in KNOWN_LIVE_MISTAKE_CLASSIFICATIONS:
        ttype, trigs = KNOWN_LIVE_MISTAKE_CLASSIFICATIONS[cid]
        return ttype, list(trigs)

    hay = (
        f"{claim.get('text', '')} "
        f"{(claim.get('correction') or {}).get('text', '') if isinstance(claim.get('correction'), dict) else ''}"
    ).lower()
    inferred: list[str] = []
    if any(k in hay for k in ("elapsed", "runtime clock", "duration", "timestamp", "days old", "minutes")):
        inferred.append("temporal_calculation")
    if any(k in hay for k in ("search_archive", "read_session_turns", "on record", "yesterday's meeting")):
        inferred.append("past_session_or_quote_recall")
    if any(k in hay for k in ("tool failure", "http 400", "no-op", "assumed schemas", "dry-run")):
        inferred.append("post_tool_noop_or_failure")
    if any(k in hay for k in ("claimed i had loaded", "unrun tool", "wrote nothing", "tool call")):
        inferred.append("tool_outcome_assertion")
    if any(k in hay for k in ("fabricated a guess", "unmeasured", "unverified premise", "read_logs")):
        inferred.append("unverified_fact_or_memory_claim")

    deduped = [t for t in dict.fromkeys(inferred) if t in VALID_BEHAVIORAL_TRIGGERS]
    if deduped:
        return "behavioral", deduped
    return "topical", []


def migrate_mistakes_file(
    *,
    library_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changelog_path: str | Path | None = None,
    dry_run: bool = False,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Idempotently migrate `mistakes.json` entries to `trigger_type` + `behavioral_triggers`."""
    lib_dir = resolve_library_dir(library_dir)
    target = lib_dir / "mistakes.json"
    if not target.is_file():
        return {
            "status": "missing",
            "path": str(target),
            "updated": 0,
            "already_valid": 0,
            "backup_path": "",
        }

    original_text = target.read_text(encoding="utf-8")
    raw = json.loads(original_text)
    if not isinstance(raw, dict) or not isinstance(raw.get("claims"), list):
        raise ValueError(f"corrupt mistakes.json structure at {target}")

    updated_count = 0
    already_valid = 0
    details: list[str] = []

    for claim in raw["claims"]:
        if not isinstance(claim, dict):
            continue
        cid = str(claim.get("id") or "").strip()
        had_context_words = "context_words" in claim
        existing_type = str(claim.get("trigger_type") or "").strip().lower()
        existing_bt = claim.get("behavioral_triggers")

        if (
            not had_context_words
            and existing_type in VALID_MISTAKE_TRIGGER_TYPES
            and (
                (existing_type == "topical" and (existing_bt is None or existing_bt == []))
                or (
                    existing_type == "behavioral"
                    and isinstance(existing_bt, list)
                    and bool(existing_bt)
                    and all(str(t) in VALID_BEHAVIORAL_TRIGGERS for t in existing_bt)
                )
            )
        ):
            if existing_type == "topical" and existing_bt is None:
                claim["behavioral_triggers"] = []
                updated_count += 1
                details.append(f"{cid}: normalized topical behavioral_triggers=[]")
            else:
                already_valid += 1
            continue

        claim.pop("context_words", None)
        if existing_type in VALID_MISTAKE_TRIGGER_TYPES:
            norm_type, norm_bt = validate_mistake_trigger_fields(
                trigger_type=existing_type,
                behavioral_triggers=existing_bt if existing_type == "behavioral" else [],
            )
        else:
            norm_type, norm_bt = classify_legacy_mistake_entry(claim)
            norm_type, norm_bt = validate_mistake_trigger_fields(
                trigger_type=norm_type,
                behavioral_triggers=norm_bt,
            )

        claim["trigger_type"] = norm_type
        claim["behavioral_triggers"] = norm_bt
        updated_count += 1
        details.append(f"{cid} -> {norm_type} {norm_bt}")

    # Validate before writing anything to disk; preserve explicit `behavioral_triggers: []` on
    # topical claims so subsequent runs see normalized entries and remain idempotent (`noop`).
    validated = parse_library_block(raw, path=target)
    out_dict = validated.to_dict()
    for claim_dict in out_dict.get("claims", []):
        if claim_dict.get("trigger_type") == "topical" and "behavioral_triggers" not in claim_dict:
            claim_dict["behavioral_triggers"] = []
    after_text = json.dumps(out_dict, indent=2, ensure_ascii=False) + "\n"

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)

    backup_path_str = ""
    if updated_count > 0 and not dry_run:
        bdir = resolve_backups_dir(backups_dir) / "mistakes"
        bdir.mkdir(parents=True, exist_ok=True)
        bpath = bdir / f"{ts_dt.strftime('%Y%m%d_%H%M%SZ')}_migrate_v8_mistakes.json"
        tmp_b = bpath.parent / f".{bpath.name}.{uuid.uuid4().hex}.tmp"
        tmp_b.write_text(original_text, encoding="utf-8")
        os.replace(tmp_b, bpath)
        backup_path_str = str(bpath)

        tmp_t = target.parent / f".{target.name}.{uuid.uuid4().hex}.tmp"
        try:
            tmp_t.write_text(after_text, encoding="utf-8")
            os.replace(tmp_t, target)
        except Exception:
            if tmp_t.exists():
                tmp_t.unlink(missing_ok=True)
            raise

        today_str = ts_dt.strftime("%Y-%m-%d")
        record_changelog_event(
            event_id=f"migration:v8_mistakes:{today_str}",
            source="migration",
            title=f"Migrated {updated_count} mistakes.json entries to trigger_type + behavioral_triggers",
            details=[
                f"Updated {updated_count} entry(s); {already_valid} already compliant",
                "Retired manual context_words; topical entries tagged trigger_type='topical' for LTM mistake_pointer",
                f"Backup saved to {Path(backup_path_str).name}",
            ],
            changelog_path=changelog_path,
            now_utc=ts_dt,
        )

    return {
        "status": "dry_run" if dry_run else ("updated" if updated_count > 0 else "noop"),
        "path": str(target),
        "updated": updated_count,
        "already_valid": already_valid,
        "backup_path": backup_path_str,
        "details": details,
    }


from companion.management.entity_command import EntityScopedCommandMixin


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "Idempotently back up data/library/mistakes.json, assign trigger_type "
        "('topical'|'behavioral') + behavioral_triggers to all entries, and record "
        "a migration event in data/changelog.json."
    )

    def add_arguments(self, parser: Any) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument(
            "--dry-run",
            action="store_true",
            help="Preview classifications without modifying mistakes.json or changelog.json.",
        )
        parser.add_argument(
            "--library-dir",
            default=None,
            help="Optional library directory override.",
        )
        parser.add_argument(
            "--backups-dir",
            default=None,
            help="Optional backups directory override.",
        )
        parser.add_argument(
            "--changelog-path",
            default=None,
            help="Optional changelog.json path override.",
        )

    def handle(self, *args: Any, **options: Any) -> None:
        def _run(_ctx: Any) -> None:
            res = migrate_mistakes_file(
                library_dir=options.get("library_dir"),
                backups_dir=options.get("backups_dir"),
                changelog_path=options.get("changelog_path"),
                dry_run=bool(options.get("dry_run", False)),
            )
            self.stdout.write(
                self.style.SUCCESS(
                    f"migrate_v8_mistakes ({res['status']}): "
                    f"updated={res['updated']}, already_valid={res['already_valid']}"
                    + (f", backup={res['backup_path']}" if res["backup_path"] else "")
                )
            )
            for line in res.get("details", []):
                self.stdout.write(f"  - {line}")

        if options.get("library_dir"):
            _run(None)
        else:
            self.run_for_entities(options, _run)
