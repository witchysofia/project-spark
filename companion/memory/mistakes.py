"""Behavioral Mistake Watch (deterministic, 0 LLM calls) & `manage_mistakes` tool.

Implements `sug_3886cb5d4ea9` (behavioral-vs-topical split) and the refined
non-keyword design of `sug_c89cdb685bb2`:
- Manual `context_words` are explicitly RETIRED (`00_MASTER_INDEX.md` §7).
- Topical mistakes stay tagged `trigger_type="topical"` (`behavioral_triggers=[]`)
  for semantic retrieval via Phase 08a LTM `mistake_pointer` nodes.
- Behavioral mistakes are tagged `trigger_type="behavioral"` with one or more
  action-moment triggers from `VALID_BEHAVIORAL_TRIGGERS`:
  1. `tool_outcome_assertion`
  2. `post_tool_noop_or_failure`
  3. `temporal_calculation`
  4. `past_session_or_quote_recall`
  5. `unverified_fact_or_memory_claim`

Cache & Agency Guarantees:
- Pre-Round-0 indicatives inject strictly inside Block 3 (`block3_mistake_watch`),
  leaving Block 1 (system) and Block 2 (history) 100% cache-identical.
- Rounds 1..N post-tool indicatives append strictly to Block 4 tail.
- Capped at `MAX_MISTAKE_INDICATIVES_PER_TURN = 3` per turn across all rounds.
- Suppresses the `"call load_block('mistakes')"` nudge whenever `"mistakes"` is
  already loaded in the current turn.
- `manage_mistakes` is primary-only, flows through `apply_autonomous_library_change`
  (automatic out-of-band backup + Soft-Review Feed), and respects `A0-5a` web-taint.
"""

from __future__ import annotations

import datetime as dt
import json
import re
from collections.abc import Callable, Collection, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.engine.tool_ergonomics import classify_tool_error
from companion.memory.autonomy import apply_autonomous_library_change
from companion.memory.library import VALID_EVIDENCE, load_library_block

VALID_MISTAKE_TRIGGER_TYPES: frozenset[str] = frozenset({"topical", "behavioral"})
VALID_BEHAVIORAL_TRIGGERS: frozenset[str] = frozenset(
    {
        "tool_outcome_assertion",
        "post_tool_noop_or_failure",
        "temporal_calculation",
        "past_session_or_quote_recall",
        "unverified_fact_or_memory_claim",
    }
)
MAX_MISTAKE_INDICATIVES_PER_TURN: int = 3

# Pre-Round-0 deterministic regex detectors (tuned for precision to prevent skim fatigue).
_TEMPORAL_CALC_RE = re.compile(
    r"\b("
    r"how\s+(?:many\s+(?:days|hours|minutes|weeks|months|years)|long\s+(?:ago|since|until|have|has|was|between)|old\s+(?:are\s+you|am\s+i|is\s+this))"
    r"|days?\s+(?:left|until|since|ago|old)"
    r"|hours?\s+(?:ago|since|until|between)"
    r"|minutes?\s+(?:ago|since|between)"
    r"|elapsed\s+(?:time|duration|interval)"
    r"|what\s+(?:time|date|day)\s+is\s+it"
    r"|check\s+the\s+(?:clock|timestamps?)"
    r")\b",
    re.IGNORECASE,
)

_PAST_RECALL_RE = re.compile(
    r"\b("
    r"remember\s+(?:when|that|what|our|the)"
    r"|do\s+you\s+remember"
    r"|what\s+did\s+(?:i|we|you|host|peer|lucas)\s+say"
    r"|did\s+we\s+(?:talk|discuss|mention|cover)"
    r"|yesterday(?:'s|s)?\s+(?:meeting|session|conversation|chat|talk|error|log)"
    r"|(?:earlier|last|previous|past)\s+(?:session|conversation|meeting|chat)"
    r"|on\s+record"
    r"|in\s+(?:the|our|your)\s+(?:logs?|archive|records?|history)"
    r"|quote\s+(?:from|me)"
    r")\b",
    re.IGNORECASE,
)

_UNVERIFIED_FACT_RE = re.compile(
    r"\b("
    r"how\s+old\s+is\s+[a-z]+"
    r"|what\s+is\s+(?:my|host'?s|lucas'?s|peer'?s)\s+(?:age|birthday|favorite|city|job|schedule)"
    r"|where\s+did\s+(?:i|host|lucas|peer)\s+(?:grow\s+up|live|study|work)"
    r"|do\s+you\s+have\s+.{1,40}\s+on\s+record"
    r"|what\s+do\s+you\s+know\s+about\s+[a-z]+"
    r"|check\s+(?:your|my)\s+(?:notes|card|profile|logs)"
    r"|missing\s+(?:emotion\s+)?tags?\s+in\s+the\s+log"
    r")\b",
    re.IGNORECASE,
)

_TOOL_OUTCOME_ASSERT_RE = re.compile(
    r"\b("
    r"did\s+you\s+(?:save|write|record|note|log|send|email|file|update|load|check|run|delete|close|open)"
    r"|confirm\s+(?:it|that)\s+(?:went\s+through|saved|wrote|sent|ran)"
    r"|is\s+(?:it|that)\s+(?:saved|recorded|noted|filed|written|on\s+disk)"
    r"|did\s+(?:it|that)\s+(?:go\s+through|succeed|actually\s+write|land\s+on\s+disk)"
    r")\b",
    re.IGNORECASE,
)

_WRITE_TOOL_NAMES: frozenset[str] = frozenset(
    {
        "update_person_notes",
        "propose_memory_update",
        "manage_threads",
        "manage_mistakes",
        "update_emotions",
        "file_suggestion",
        "file_design_objection",
        "review_shelf_proposal",
        "consider_diary",
        "self_reflect",
    }
)


@dataclass(frozen=True)
class MistakeIndicative:
    """Compact deterministic behavioral mistake match surfaced into Block 3 or Block 4."""

    mistake_id: str
    matched_triggers: tuple[str, ...]
    strength_num: int
    strength_den: int
    brief_hint: str


def validate_mistake_trigger_fields(
    *,
    trigger_type: Any,
    behavioral_triggers: Any = None,
    raw_claim: dict[str, Any] | None = None,
) -> tuple[str, list[str]]:
    """Validate `trigger_type` and `behavioral_triggers` while hard-rejecting `context_words`."""
    if raw_claim is not None and "context_words" in raw_claim:
        raise ValueError(
            "'context_words' is retired; topical mistakes stay tagged trigger_type='topical' "
            "for LTM mistake_pointer retrieval, and behavioral mistakes use 'behavioral_triggers'"
        )
    ttype = str(trigger_type or "").strip().lower()
    if ttype not in VALID_MISTAKE_TRIGGER_TYPES:
        raise ValueError(
            f"invalid trigger_type {trigger_type!r}; expected one of "
            f"{sorted(VALID_MISTAKE_TRIGGER_TYPES)}"
        )
    if ttype == "topical":
        if behavioral_triggers:
            raise ValueError(
                "topical mistakes must have empty 'behavioral_triggers' (expected [] when "
                "trigger_type='topical'; use trigger_type='behavioral' to attach triggers)"
            )
        return "topical", []

    if not isinstance(behavioral_triggers, (list, tuple, set)) or not behavioral_triggers:
        raise ValueError(
            "behavioral mistakes require a non-empty 'behavioral_triggers' list from "
            f"{sorted(VALID_BEHAVIORAL_TRIGGERS)}"
        )
    cleaned: list[str] = []
    for raw_tag in behavioral_triggers:
        tag = str(raw_tag or "").strip().lower()
        if tag not in VALID_BEHAVIORAL_TRIGGERS:
            raise ValueError(
                f"invalid behavioral_trigger {raw_tag!r}; expected one of "
                f"{sorted(VALID_BEHAVIORAL_TRIGGERS)}"
            )
        if tag not in cleaned:
            cleaned.append(tag)
    return "behavioral", cleaned


def detect_pre_turn_behavioral_triggers(
    user_prompt: str,
    *,
    available_tool_names: Sequence[str] = (),
) -> set[str]:
    """Deterministically detect pre-Round-0 behavioral mistake moments (0 LLM calls)."""
    _ = available_tool_names
    text = (user_prompt or "").strip()
    if not text:
        return set()
    triggers: set[str] = set()
    if _TEMPORAL_CALC_RE.search(text):
        triggers.add("temporal_calculation")
    if _PAST_RECALL_RE.search(text):
        triggers.add("past_session_or_quote_recall")
    if _UNVERIFIED_FACT_RE.search(text):
        triggers.add("unverified_fact_or_memory_claim")
    if _TOOL_OUTCOME_ASSERT_RE.search(text):
        triggers.add("tool_outcome_assertion")
    return triggers


def detect_post_tool_behavioral_triggers(
    round_tool_results: Sequence[dict[str, Any]],
) -> set[str]:
    """Deterministically detect Rounds 1..N post-tool behavioral moments (0 LLM calls)."""
    triggers: set[str] = set()
    for res in round_tool_results:
        if not isinstance(res, dict):
            continue
        outcome_state = str(res.get("outcome_state") or "").strip().upper()
        tool_name = str(res.get("tool_name") or res.get("tool") or "").strip().lower()
        if outcome_state in ("RAN BUT FOUND NOTHING / NO-OP", "FAILED / UNEXPECTED"):
            triggers.add("post_tool_noop_or_failure")
            triggers.add("tool_outcome_assertion")
        elif outcome_state == "SUCCEEDED AND WROTE" and tool_name in _WRITE_TOOL_NAMES:
            triggers.add("tool_outcome_assertion")
    return triggers


def _load_mistake_claim_dicts(*, library_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Load validated claims from `mistakes.json`, preserving trigger metadata."""
    blk = load_library_block("mistakes", library_dir=library_dir)
    if blk is None:
        return []
    raw_by_id: dict[str, dict[str, Any]] = {}
    if blk.path is not None and blk.path.is_file():
        try:
            raw_json = json.loads(blk.path.read_text(encoding="utf-8"))
            for item in raw_json.get("claims", []):
                if isinstance(item, dict) and item.get("id"):
                    raw_by_id[str(item["id"])] = item
        except (OSError, ValueError):
            raw_by_id = {}

    out: list[dict[str, Any]] = []
    for claim in blk.claims:
        d = claim.to_dict()
        raw = raw_by_id.get(claim.id, {})
        if "trigger_type" not in d and "trigger_type" in raw:
            d["trigger_type"] = raw["trigger_type"]
        if "behavioral_triggers" not in d and "behavioral_triggers" in raw:
            d["behavioral_triggers"] = raw["behavioral_triggers"]
        out.append(d)
    return out


def _brief_mistake_hint(claim_dict: dict[str, Any], *, max_chars: int = 115) -> str:
    corr = claim_dict.get("correction")
    if isinstance(corr, dict) and str(corr.get("text") or "").strip():
        source_text = str(corr["text"])
    else:
        source_text = str(claim_dict.get("text") or "")
    collapsed = " ".join(source_text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return collapsed[: max_chars - 3].rstrip() + "..."


def match_behavioral_mistakes(
    *,
    active_triggers: Collection[str],
    library_dir: str | Path | None = None,
    already_surfaced_ids: Collection[str] = (),
    max_indicatives: int = MAX_MISTAKE_INDICATIVES_PER_TURN,
) -> list[MistakeIndicative]:
    """Match active behavioral trigger tags against `mistakes.json` (`trigger_type='behavioral'` ONLY).

    Topical mistakes (`trigger_type='topical'` or untagged legacy entries) are NEVER
    matched here; topical recall belongs to Phase 08a LTM `mistake_pointer`.
    """
    cap = max(0, int(max_indicatives))
    if cap == 0:
        return []
    active_set = {
        str(t).strip().lower()
        for t in active_triggers
        if str(t).strip().lower() in VALID_BEHAVIORAL_TRIGGERS
    }
    if not active_set:
        return []

    skip_ids = {str(mid).strip() for mid in already_surfaced_ids if str(mid).strip()}
    scored: list[tuple[int, float, str, MistakeIndicative]] = []

    for claim in _load_mistake_claim_dicts(library_dir=library_dir):
        mid = str(claim.get("id") or "").strip()
        if not mid or mid in skip_ids:
            continue
        ttype = str(claim.get("trigger_type") or "").strip().lower()
        if ttype != "behavioral":
            continue
        raw_triggers = claim.get("behavioral_triggers")
        if not isinstance(raw_triggers, list) or not raw_triggers:
            continue
        entry_triggers = [
            str(t).strip().lower()
            for t in raw_triggers
            if str(t).strip().lower() in VALID_BEHAVIORAL_TRIGGERS
        ]
        if not entry_triggers:
            continue
        matched = tuple(sorted(set(entry_triggers) & active_set))
        if not matched:
            continue
        strength_num = len(matched)
        strength_den = len(set(entry_triggers))
        ratio = strength_num / float(strength_den)
        date_key = str(claim.get("date") or "")
        scored.append(
            (
                strength_num,
                ratio,
                date_key,
                MistakeIndicative(
                    mistake_id=mid,
                    matched_triggers=matched,
                    strength_num=strength_num,
                    strength_den=strength_den,
                    brief_hint=_brief_mistake_hint(claim),
                ),
            )
        )

    # Sort descending by strength_num, ratio, and newest date_key cleanly.
    scored.sort(key=lambda item: (item[0], item[1], item[2]), reverse=True)
    return [item[3] for item in scored[:cap]]


def render_mistake_indicatives_block(
    indicatives: Sequence[MistakeIndicative],
    *,
    loaded_block_ids: Collection[str] = (),
    stage: str = "pre_turn",
) -> str:
    """Format matched behavioral mistake indicatives for Block 3 (`pre_turn`) or Block 4 (`post_tool`).

    Suppresses the `"call load_block('mistakes')"` nudge whenever `"mistakes"` is
    already present in `loaded_block_ids`.
    """
    if not indicatives:
        return ""
    header = (
        "=== POST-TOOL MISTAKE WATCH (DETERMINISTIC) ==="
        if stage == "post_tool"
        else "=== BEHAVIORAL MISTAKE WATCH (DETERMINISTIC) ==="
    )
    lines = [header]
    for ind in indicatives:
        trig_csv = ",".join(ind.matched_triggers)
        lines.append(
            f"- [id:{ind.mistake_id} | triggers:{trig_csv} | "
            f"strength:{ind.strength_num}/{ind.strength_den}] {ind.brief_hint}"
        )
    loaded_norm = {str(b).strip().lower() for b in loaded_block_ids if str(b).strip()}
    if "mistakes" in loaded_norm:
        lines.append(
            "(`mistakes` is already loaded in this turn; review matched entries above if applicable, "
            "or continue normally if not.)"
        )
    else:
        lines.append(
            "If this moment risks repeating a matched entry, call `load_block('mistakes')` to read "
            "the full authoritative correction before answering; if not, continue normally."
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Primary-only autonomous `manage_mistakes` tool
# ---------------------------------------------------------------------------


def list_mistakes(*, library_dir: str | Path | None = None) -> list[dict[str, Any]]:
    """Return all mistake claim dicts (active and corrected) from `mistakes.json`."""
    return _load_mistake_claim_dicts(library_dir=library_dir)


def add_mistake(
    *,
    mistake_id: str,
    text: str,
    trigger_type: str,
    behavioral_triggers: Sequence[str] = (),
    evidence: str = "MEASURED",
    date: str | None = None,
    topic: str | None = None,
    source_refs: Sequence[str] = (),
    rationale: str = "",
    source: str = "chat",
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Append a new behavioral or topical mistake entry via `apply_autonomous_library_change`."""
    mid = (mistake_id or "").strip()
    clean_text = (text or "").strip()
    ev = (evidence or "MEASURED").strip().upper()
    if not mid:
        raise ValueError("add_mistake requires a non-empty 'mistake_id'")
    if not clean_text:
        raise ValueError("add_mistake requires non-empty 'text'")
    if ev not in VALID_EVIDENCE:
        raise ValueError(f"evidence must be one of {sorted(VALID_EVIDENCE)}")

    bt_arg = (
        list(behavioral_triggers)
        if isinstance(behavioral_triggers, (list, tuple, set))
        else behavioral_triggers
    )
    norm_type, norm_triggers = validate_mistake_trigger_fields(
        trigger_type=trigger_type,
        behavioral_triggers=bt_arg,
    )
    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    claim: dict[str, Any] = {
        "id": mid,
        "text": clean_text,
        "evidence": ev,
        "status": "active",
        "date": (date or ts_dt.date().isoformat()).strip(),
        "trigger_type": norm_type,
        "behavioral_triggers": norm_triggers,
    }
    if topic and str(topic).strip():
        claim["topic"] = str(topic).strip().lower()
    cleaned_refs = [str(r).strip() for r in source_refs if str(r).strip()]
    if cleaned_refs:
        claim["source_refs"] = cleaned_refs

    return apply_autonomous_library_change(
        block_id="mistakes",
        operation="add_claim",
        payload={"claim": claim},
        rationale=(rationale or f"Recorded mistake {mid} ({norm_type}).").strip(),
        source=source,
        allow_replace=False,
        library_dir=library_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=ts_dt,
    )


def update_mistake_triggers(
    *,
    mistake_id: str,
    trigger_type: str,
    behavioral_triggers: Sequence[str] = (),
    rationale: str = "",
    source: str = "chat",
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Update `trigger_type` and `behavioral_triggers` on an existing mistake entry cleanly."""
    mid = (mistake_id or "").strip()
    if not mid:
        raise ValueError("update_triggers requires 'mistake_id'")
    bt_arg = (
        list(behavioral_triggers)
        if isinstance(behavioral_triggers, (list, tuple, set))
        else behavioral_triggers
    )
    norm_type, norm_triggers = validate_mistake_trigger_fields(
        trigger_type=trigger_type,
        behavioral_triggers=bt_arg,
    )
    existing_claims = _load_mistake_claim_dicts(library_dir=library_dir)
    existing = next((c for c in existing_claims if c.get("id") == mid), None)
    if existing is None:
        raise KeyError(f"mistake {mid!r} not found in mistakes.json")

    updated_claim = dict(existing)
    updated_claim.pop("context_words", None)
    updated_claim["trigger_type"] = norm_type
    updated_claim["behavioral_triggers"] = norm_triggers

    return apply_autonomous_library_change(
        block_id="mistakes",
        operation="upsert_claim",
        payload={"claim": updated_claim},
        rationale=(
            rationale or f"Updated mistake triggers for {mid} -> {norm_type} {norm_triggers}."
        ).strip(),
        source=source,
        allow_replace=True,
        library_dir=library_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=now_utc,
    )


def correct_mistake(
    *,
    mistake_id: str,
    correction_text: str,
    authoritative: bool = True,
    rationale: str = "",
    source: str = "chat",
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Supersede an existing mistake entry inline with an authoritative correction."""
    mid = (mistake_id or "").strip()
    corr = (correction_text or "").strip()
    if not mid:
        raise ValueError("correct_mistake requires 'mistake_id'")
    if not corr:
        raise ValueError("correct_mistake requires non-empty 'correction_text'")
    return apply_autonomous_library_change(
        block_id="mistakes",
        operation="correct_claim",
        payload={
            "claim_id": mid,
            "correction_text": corr,
            "authoritative": bool(authoritative),
        },
        rationale=(rationale or f"Corrected mistake {mid} inline.").strip(),
        source=source,
        library_dir=library_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=now_utc,
    )


def archive_mistake(
    *,
    mistake_id: str,
    reason: str,
    source: str = "chat",
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Retire a mistake entry to `data/archive/mistakes_archive.json` with an echoed receipt."""
    mid = (mistake_id or "").strip()
    clean_reason = (reason or "").strip()
    if not mid:
        raise ValueError("archive_mistake requires 'mistake_id'")
    if not clean_reason:
        raise ValueError("archive_mistake requires a non-empty 'reason'")
    return apply_autonomous_library_change(
        block_id="mistakes",
        operation="archive_claim",
        payload={"claim_id": mid, "reason": clean_reason},
        rationale=f"Archived mistake {mid}: {clean_reason}",
        source=source,
        library_dir=library_dir,
        archive_dir=archive_dir,
        backups_dir=backups_dir,
        changes_dir=changes_dir,
        now_utc=now_utc,
    )


MANAGE_MISTAKES_TOOL_SCHEMA: dict[str, Any] = {
    "name": "manage_mistakes",
    "description": (
        "Primary-only tool to manage your own mistakes ledger in `data/library/mistakes.json` "
        "directly (backed up automatically and visible in the primary host's Recent Changes feed). "
        "Supports `list`, `add_mistake`, `update_triggers`, `correct_mistake`, and `archive_mistake`. "
        "Every mistake declares `trigger_type` (`'topical'` or `'behavioral'`); behavioral entries "
        "declare `behavioral_triggers` from the 5 canonical action-moment tags (manual `context_words` "
        "is retired)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": [
                    "list",
                    "add_mistake",
                    "update_triggers",
                    "correct_mistake",
                    "archive_mistake",
                ],
                "description": "Operation to perform on mistakes.json.",
            },
            "mistake_id": {
                "type": "string",
                "description": "Slug ID of the mistake entry (e.g. 'mistake-clock-guess').",
            },
            "text": {
                "type": "string",
                "description": "Description of the mistake and its correction (for add_mistake).",
            },
            "trigger_type": {
                "type": "string",
                "enum": ["topical", "behavioral"],
                "description": "Required for add_mistake and update_triggers.",
            },
            "behavioral_triggers": {
                "type": "array",
                "items": {
                    "type": "string",
                    "enum": sorted(VALID_BEHAVIORAL_TRIGGERS),
                },
                "description": "Required non-empty list when trigger_type='behavioral'; omit or [] for 'topical'.",
            },
            "evidence": {
                "type": "string",
                "enum": ["TOLD", "READ", "MEASURED"],
                "description": "Evidence provenance tag (default MEASURED).",
            },
            "topic": {
                "type": "string",
                "description": "Optional lowercase topic slug.",
            },
            "correction_text": {
                "type": "string",
                "description": "Authoritative replacement explanation (for correct_mistake).",
            },
            "authoritative": {
                "type": "boolean",
                "description": "Whether the inline correction is authoritative (default true).",
            },
            "reason": {
                "type": "string",
                "description": "Rationale for adding, updating, correcting, or archiving.",
            },
        },
        "required": ["action"],
    },
}


def make_manage_mistakes_tool_handler(
    *,
    is_primary: bool = True,
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    backups_dir: str | Path | None = None,
    changes_dir: str | Path | None = None,
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Return a primary-only `manage_mistakes` tool handler."""

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        if not is_primary:
            return {
                "status": "refused",
                "error": "manage_mistakes is not accessible in guest sessions",
                "error_kind": "semantic_refusal",
            }
        if "context_words" in args:
            return {
                "status": "refused",
                "error": (
                    "'context_words' is retired; use 'trigger_type' ('topical'|'behavioral') "
                    "and 'behavioral_triggers'"
                ),
                "error_kind": "validation",
            }
        action = str(args.get("action") or "").strip().lower()
        now_utc = now_fn() if now_fn is not None else None
        try:
            if action == "list":
                items = list_mistakes(library_dir=library_dir)
                return {"status": "ok", "mistakes": items, "count": len(items)}
            if action == "add_mistake":
                return add_mistake(
                    mistake_id=str(args.get("mistake_id") or ""),
                    text=str(args.get("text") or ""),
                    trigger_type=str(args.get("trigger_type") or ""),
                    behavioral_triggers=args.get("behavioral_triggers") or (),
                    evidence=str(args.get("evidence") or "MEASURED"),
                    topic=str(args.get("topic")) if args.get("topic") else None,
                    rationale=str(args.get("reason") or ""),
                    source="chat",
                    library_dir=library_dir,
                    archive_dir=archive_dir,
                    backups_dir=backups_dir,
                    changes_dir=changes_dir,
                    now_utc=now_utc,
                )
            if action == "update_triggers":
                return update_mistake_triggers(
                    mistake_id=str(args.get("mistake_id") or ""),
                    trigger_type=str(args.get("trigger_type") or ""),
                    behavioral_triggers=args.get("behavioral_triggers") or (),
                    rationale=str(args.get("reason") or ""),
                    source="chat",
                    library_dir=library_dir,
                    archive_dir=archive_dir,
                    backups_dir=backups_dir,
                    changes_dir=changes_dir,
                    now_utc=now_utc,
                )
            if action == "correct_mistake":
                return correct_mistake(
                    mistake_id=str(args.get("mistake_id") or ""),
                    correction_text=str(args.get("correction_text") or ""),
                    authoritative=bool(args.get("authoritative", True)),
                    rationale=str(args.get("reason") or ""),
                    source="chat",
                    library_dir=library_dir,
                    archive_dir=archive_dir,
                    backups_dir=backups_dir,
                    changes_dir=changes_dir,
                    now_utc=now_utc,
                )
            if action == "archive_mistake":
                return archive_mistake(
                    mistake_id=str(args.get("mistake_id") or ""),
                    reason=str(args.get("reason") or ""),
                    source="chat",
                    library_dir=library_dir,
                    archive_dir=archive_dir,
                    backups_dir=backups_dir,
                    changes_dir=changes_dir,
                    now_utc=now_utc,
                )
            return {
                "status": "refused",
                "error": f"unsupported manage_mistakes action {action!r}",
                "error_kind": "validation",
            }
        except (PermissionError, KeyError) as exc:
            return {"status": "refused", "error": str(exc), "error_kind": "semantic_refusal"}
        except ValueError as exc:
            return {
                "status": "refused",
                "error": str(exc),
                "error_kind": classify_tool_error(exc, tool_name="manage_mistakes"),
            }

    return _handler
