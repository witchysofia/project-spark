"""Tool call ergonomics: conditional help text, error gating, and explicit 3-state outcomes.

Implements `sug_2ec6fe0f31ae`:
1. Conditional help text: concise payload-shape specs emitted ONLY when complex
   nested tools (`update_person_notes`, `propose_memory_update`, `manage_threads`,
   `review_shelf_proposal`) are active in the turn.
2. Error classification (`validation` vs `semantic_refusal`): gates the single
   validation retry with verbatim validator feedback (0 retries for semantic refusals).
3. Explicit outcome states (`SUCCEEDED AND WROTE`, `SUCCEEDED (READ-ONLY)`,
   `RAN BUT FOUND NOTHING / NO-OP`, `FAILED / UNEXPECTED`) so empty reads and
   no-ops are never misreported as writes.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any


class SchemaValidationError(ValueError):
    """Raised on malformed/missing-field payloads eligible for 1 schema retry."""


COMPLEX_TOOL_HELP: dict[str, str] = {
    "update_person_notes": (
        "- `update_person_notes`: payload MUST wrap a `claim` object for `add_claim`:\n"
        '  `{"username": "<slug>", "operation": "add_claim", "payload": {"claim": {"id": "<unique-id>", "text": "...", "evidence": "TOLD|READ|MEASURED", "date": "YYYY-MM-DD"}}}`\n'
        '  For `correct_claim`: `{"claim_id": "<id>", "correction_text": "...", "authoritative": true}`; '
        'for `archive_claim`: `{"claim_id": "<id>", "reason": "..."}`.'
    ),
    "propose_memory_update": (
        "- `propose_memory_update`: pass `target` (`data/library/<block>.json` or `data/shelf/cue_index.md`), "
        "`operation`, `payload`, `rationale`.\n"
        '  For claim-schema `upsert_claim`: `payload={"claim": {"id": "...", "text": "...", "evidence": "TOLD|READ|MEASURED"}}` '
        '(for `positions.json`, `claim` ALSO requires `"date": "YYYY-MM-DD"` and `"topic": "<slug>"`).\n'
        '  For belief-schema (`data/library/beliefs.json`): `upsert_claim` requires '
        '`payload={"claim": {"id": "...", "text": "...", "chosen_on": "YYYY-MM-DD", "commits_to": "...", "abandonment_condition": "..."}}` '
        '(and FORBIDS `evidence`); `add_reaffirmation` takes `payload={"claim_id": "bel-01", "date": "YYYY-MM-DD"}`.\n'
        '  For `cue_index.md` `upsert_cue_entry`: `payload={"block_id": "<id>", "summary": "...", "cues": ["..."]}`.\n'
        '  For per-block JSON cues on any library block (`update_cues`): `payload={"cues": ["phrase1", "phrase2"]}` (pass `[]` to explicitly disable cue routing).\n'
        '  For block header metadata (`update_block_meta`): `payload={"summary": "...", "summary_reviewed_on": "YYYY-MM-DD"}` (stamps `summary_reviewed_on` to today if omitted and preserves previous summary verbatim in receipt).'
    ),
    "manage_threads": (
        "- `manage_threads`: pass `action` (`list|open_thread|append_thread|touch_thread|close_thread`).\n"
        '  `open_thread` opens a new thread (`thread_id` + `text`, optional `user`); '
        '`append_thread` appends `text` onto an existing thread without retyping and preserves its opening date; '
        '`touch_thread` replaces full `text` (preserving existing date when omitted); '
        '`close_thread` requires `thread_id`, `resolution` (`resolved|dead|superseded`), and `reason`.'
    ),
    "review_shelf_proposal": (
        "- `review_shelf_proposal`: pass `action` (`inspect|respond`) + `proposal_id`.\n"
        '  `respond` requires `decision` (`accept|counter_propose|refuse`) + `note` '
        "(and `counter_content` when `decision='counter_propose'`)."
    ),
    "review_suggestion": (
        "- `review_suggestion`: pass `action` (`list|inspect|respond|request_review|set_visibility`).\n"
        "  `inspect` requires `suggestion_id`; `respond` requires `suggestion_id` + `note` "
        "(append-only; original text is never modified) plus optional `request_review_from` "
        "(another resident or `'primary_host'`, max 5 resident back-and-forths) and `request_note`; "
        "`request_review` requires `suggestion_id` + `request_review_from`; "
        "`set_visibility` (author-only on open suggestions) requires `suggestion_id` + boolean `shared_visibility`."
    ),
    "manage_mistakes": (
        "- `manage_mistakes`: pass `action` (`list|add_mistake|update_triggers|correct_mistake|archive_mistake`).\n"
        '  `add_mistake` requires `mistake_id`, `text`, `trigger_type` (`topical|behavioral`) '
        "+ non-empty `behavioral_triggers` when `behavioral` (`context_words` is retired); "
        '`update_triggers` requires `mistake_id`, `trigger_type` (+ `behavioral_triggers` if behavioral); '
        '`correct_mistake` requires `mistake_id`, `correction_text`; `archive_mistake` requires `mistake_id`, `reason`.'
    ),
    "schedule_knock": (
        "- `schedule_knock`: pass `action` (`list|schedule|reschedule|cancel`).\n"
        '  `schedule` requires EITHER `target_time_iso` OR `in_duration` (not both) + non-empty `rationale` '
        "(optional `anchor_turn_id`/`anchor_session_id`/`anchor_thread_id`).\n"
        '  `reschedule` requires `knock_id` + new time; `cancel` requires `knock_id` + `cancel_reason`.'
    ),
    "record_reading": (
        "- `record_reading`: pass `source_url`, `title`, `summary` (2-3 factual sentences), "
        "optional `activity_kind`, `companion_take`, `share_worthy` (bool), and `topic`."
    ),
    "record_watching": (
        "- `record_watching`: pass `source_url` (public YouTube URL), `title`, `summary` "
        "(2-3 factual sentences), optional `companion_take`, `share_worthy` (bool), `topic`, "
        "and `receipt_id` (auto-resolves to newest watch_youtube receipt if omitted)."
    ),
    "mailbox_queue_letter": (
        "- `mailbox_queue_letter`: pass `body` (plain text), optional `subject` (empty string "
        "`''` is valid), and optional `recipient` (default `'peer'`). Delivers directly to "
        "in-house residents (`status='delivered'`), or queues external letters for host approval."
    ),
    "review_dream_candidates": (
        "- `review_dream_candidates`: pass `action` (`list|endorse|reject|ignore`). "
        "For `endorse|reject|ignore`, pass `dream_id`, optional `destination` "
        "(`carryover` or the companion-owned Tier 2 block), `edited_text`, and `note`."
    ),
    "manage_nightmare_consent": (
        "- `manage_nightmare_consent`: pass `action` (`status|grant|renew|revoke_and_halt`).\n"
        "  `grant`/`renew` require `note` in your own words; `revoke_and_halt` writes `data/nightmares/OFF` immediately."
    ),
}


def build_conditional_tool_help_block(active_tool_names: Sequence[str]) -> str:
    """Render concise payload-shape help ONLY for complex nested tools present in `active_tool_names`."""
    selected = [COMPLEX_TOOL_HELP[name] for name in active_tool_names if name in COMPLEX_TOOL_HELP]
    if not selected:
        return ""
    return (
        "\n\n=== COMPLEX TOOL PAYLOAD SHAPES (CONDITIONAL HELP) ===\n"
        + "\n".join(selected)
    )


def get_tool_shape_hint(tool_name: str) -> str:
    return COMPLEX_TOOL_HELP.get((tool_name or "").strip(), "")


_SEMANTIC_REFUSAL_MARKERS: tuple[str, ...] = (
    "not found",
    "already exists",
    "silent overwrites are refused",
    "active claim cap",
    "reserved",
    "cannot mutate",
    "protected shelf file",
    "human-authored shelf file",
    "guest sessions may only",
    "not accessible in this account scope",
    "is not permitted",
    "refusing automated write",
    "cannot remove baseline",
    "already been responded",
    "cannot respond",
    "quota spent",
    "invalid grounds",
    "citation verification failed",
    "not a valid autonomous",
    "read-only reference block",
    "hard-blocked",
    "cannot create, archive, or rewrite",
    "outside allowlisted scaffold roots",
    "path is denied by scaffold policy",
    "denied scaffold path",
    "symlink escapes repository root",
)

_VALIDATION_MARKERS: tuple[str, ...] = (
    "requires ",
    "require ",
    "forbids the 'evidence' field",
    "must be ",
    "must contain",
    "must not be empty",
    "invalid iso date",
    "invalid thread resolution",
    "invalid action",
    "invalid decision",
    "invalid emotion label",
    "invalid block_id",
    "invalid change_id",
    "invalid username",
    "invalid claim",
    "unsupported ",
    "unknown operation",
    "unknown action",
    "expected ",
    "missing ",
    "exceeds short token",
    "exceeding the ",
    "exceeds the ",
    "non-empty",
)


def classify_tool_error(exc_or_msg: Exception | str, *, tool_name: str = "") -> str:
    """Classify a failure as `'validation'` (1 retry allowed) or `'semantic_refusal'` (0 retries)."""
    _ = tool_name
    if isinstance(exc_or_msg, SchemaValidationError):
        return "validation"
    if isinstance(exc_or_msg, (PermissionError, KeyError, FileNotFoundError)):
        return "semantic_refusal"

    msg = str(exc_or_msg or "").strip().lower()
    if not msg:
        return "semantic_refusal"

    for marker in _SEMANTIC_REFUSAL_MARKERS:
        if marker in msg:
            return "semantic_refusal"
    for marker in _VALIDATION_MARKERS:
        if marker in msg:
            return "validation"
    return "semantic_refusal"


def _write_summary(tool_name: str, result: dict[str, Any]) -> str:
    if tool_name == "update_person_notes":
        diff = result.get("diff") if isinstance(result.get("diff"), dict) else {}
        return f"updated {result.get('target_path', 'person card')} ({diff.get('action', 'updated')} {diff.get('claim_id', '')})".strip()
    if tool_name == "propose_memory_update":
        return f"queued draft {result.get('draft_id', '')} for {result.get('target_path', '')}".strip()
    if tool_name == "manage_threads":
        if result.get("appended"):
            return (
                f"appended to thread {result.get('thread_id', '')} in threads.json "
                f"(date={result.get('date', '')}, prev_date={result.get('previous_date', '')}, "
                f"len={result.get('previous_text_length', 0)}->{result.get('text_length', 0)}, "
                f"change_id={result.get('change_id', '')})"
            ).strip()
        return f"updated threads.json (change_id={result.get('change_id', '')})".strip()
    if tool_name == "manage_mistakes":
        return f"updated mistakes.json (change_id={result.get('change_id', '')})".strip()
    if tool_name == "file_suggestion":
        vis = " [shared]" if result.get("shared_visibility") else ""
        req = result.get("review_request") if isinstance(result.get("review_request"), dict) else None
        req_part = f" -> review requested from {req.get('target_display_name') or req.get('target_slug')}" if req else ""
        return f"filed suggestion {result.get('suggestion_id', '')}{vis}: {result.get('title', '')}{req_part}".strip()
    if tool_name == "review_suggestion":
        sid = result.get("suggestion_id", "")
        st = result.get("status", "reviewed")
        if st in ("visibility_updated", "unchanged") and "shared_visibility" in result:
            vis_label = "shared" if result.get("shared_visibility") else "private"
            return f"set suggestion {sid} visibility -> {vis_label} ({st})".strip()
        req = result.get("review_request") if isinstance(result.get("review_request"), dict) else None
        req_part = (
            f" -> handed to {req.get('target_display_name') or req.get('target_slug')}"
            if req
            else ""
        )
        return f"{st} suggestion {sid}{req_part}".strip()
    if tool_name == "file_design_objection":
        return f"filed objection {result.get('objection_id', '')} on {result.get('target', '')}".strip()
    if tool_name == "review_shelf_proposal":
        return f"recorded shelf proposal verdict ({result.get('status', 'responded')}) for {result.get('proposal_id', '')}".strip()
    if tool_name == "update_emotions":
        return f"updated {result.get('target_path', 'data/shelf/emotions.md')} ({result.get('operation', 'updated')})".strip()
    if tool_name == "consider_diary":
        date_val = result.get("date") or result.get("date_str") or ""
        return f"wrote diary entry for {date_val} ({result.get('turns_recorded', 0)} turns)".strip()
    if tool_name == "self_reflect":
        return f"completed self_reflection with actions={list(result.get('chosen_actions') or [])}".strip()
    if tool_name == "schedule_knock":
        st = str(result.get("status") or "updated")
        kid = str(result.get("knock_id") or "")
        return f"schedule_knock {st} {kid}".strip()
    if tool_name == "record_reading":
        rid = result.get("entry_id") or result.get("claim_id") or result.get("id") or ""
        return f"recorded reading {rid} ({result.get('source_url', '')})".strip()
    if tool_name == "record_watching":
        rid = result.get("entry_id") or result.get("claim_id") or result.get("id") or ""
        vid = result.get("video_id") or ""
        return f"recorded watching {rid} ({vid or result.get('source_url', '')})".strip()
    if tool_name == "browser_bookmark":
        bm = result.get("bookmark") if isinstance(result.get("bookmark"), dict) else {}
        if bm or result.get("status") == "bookmarked":
            bm_id = bm.get("bookmark_id") or result.get("bookmark_id") or ""
            bm_url = bm.get("url") or result.get("url") or ""
            return f"saved browser bookmark {bm_id} ({bm_url})".strip()
        if "removed" in result:
            return f"removed {result.get('removed', 0)} browser bookmark(s)".strip()
        return "updated browser bookmarks"
    if tool_name == "mailbox_queue_letter":
        if (
            str(result.get("delivery_mode") or "").strip().lower() == "in_house_direct"
            or str(result.get("status") or "").strip().lower() == "delivered"
        ):
            recip = str(result.get("recipient") or "resident").strip()
            inbox_id = str(result.get("delivered_inbox_id") or "").strip()
            suffix = f" (inbox_id={inbox_id})" if inbox_id else ""
            return (
                f"delivered in-house letter {result.get('letter_id', '')} "
                f"to {recip}{suffix}"
            ).strip()
        return f"queued outbound letter {result.get('letter_id', '')} awaiting the primary host's approval (not sent)".strip()
    if tool_name == "mailbox_withdraw_letter":
        return f"withdrew queued letter {result.get('letter_id', '')} with plain statement".strip()
    if tool_name == "review_dream_candidates":
        return f"resolved dream candidate {result.get('dream_id', '')} ({result.get('status', 'resolved')})".strip()
    if tool_name == "manage_nightmare_consent":
        return f"updated nightmare consent ({result.get('action', '')} -> {result.get('consent_status', '')})".strip()
    if tool_name == "attach_thinking":
        att = result.get("attached") or []
        alr = result.get("already_attached") or []
        miss = result.get("missing_or_expired") or []
        miss_part = f", {len(miss)} missing/expired" if miss else ""
        return (
            f"attached {len(att)} thinking trace(s) "
            f"({len(alr)} already attached{miss_part}) to {result.get('mistake_id', '')}"
        ).strip()
    if tool_name == "manage_scratchpad":
        st = str(result.get("status") or "updated")
        nid = str(result.get("note_id") or "")
        kind = str(result.get("kind") or "")
        cnt = int(result.get("note_count") or 0)
        mx = int(result.get("max_notes") or 10)
        tok = int(result.get("token_estimate") or 0)
        kind_part = f" [{kind}]" if kind else ""
        nid_part = f" {nid}" if nid else ""
        return f"{st}{nid_part}{kind_part} ({cnt}/{mx} notes, ~{tok} tok)".strip()
    if tool_name == "resolve_carryover_thought":
        tid = str(result.get("thought_id") or "")
        outcome = str(result.get("outcome") or "resolved")
        rtype = str(result.get("ref_type") or "")
        rid = str(result.get("ref_id") or "")
        ref_part = f", ref={rtype}:{rid}" if (rtype and rid) else ", no ref"
        cnt = int(result.get("active_count") or 0)
        cap = int(result.get("cap") or 3)
        return f"resolved carryover {tid} ({outcome}{ref_part}; {cnt}/{cap} active)".strip()
    return f"{tool_name} wrote changes"


def annotate_tool_result(
    tool_name: str,
    args: dict[str, Any] | None,
    result: dict[str, Any],
) -> dict[str, Any]:
    """Attach explicit `outcome_state` and `result_line` distinguishing writes, no-ops, reads, and failures."""
    out = dict(result)
    status = str(out.get("status") or "").strip().lower()
    err_text = str(out.get("error") or out.get("detail") or "").strip()

    # 1. Explicit failures / refusals
    if status in ("error", "refused") or out.get("ok") is False:
        err_kind = str(out.get("error_kind") or classify_tool_error(err_text, tool_name=tool_name))
        out["error_kind"] = err_kind
        out["outcome_state"] = "FAILED / UNEXPECTED"
        out["result_line"] = f"FAILED / UNEXPECTED [{err_kind}]: {err_text or status or 'tool refused'}"
        return out

    # 2. Replay dedupe / skipped no-ops
    if status == "not_replayed":
        out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
        out["result_line"] = f"RAN BUT FOUND NOTHING / NO-OP: {out.get('detail') or 'already executed in this turn'}"
        return out

    # 3. Tool-specific write vs no-op vs read-only classification
    if tool_name == "consider_diary":
        if status == "parse_error":
            out["error_kind"] = "semantic_refusal"
            out["outcome_state"] = "FAILED / UNEXPECTED"
            out["result_line"] = (
                "FAILED / UNEXPECTED [semantic_refusal]: consider_diary output could not be parsed; turns kept unrecorded"
            )
        elif out.get("wrote"):
            out["outcome_state"] = "SUCCEEDED AND WROTE"
            out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        else:
            reason_val = out.get("reason") or out.get("status") or "skipped"
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = (
                f"RAN BUT FOUND NOTHING / NO-OP: consider_diary did not write (reason={reason_val})"
            )
        return out

    if tool_name == "self_reflect":
        if status == "triage_parse_error":
            out["error_kind"] = "semantic_refusal"
            out["outcome_state"] = "FAILED / UNEXPECTED"
            out["result_line"] = (
                "FAILED / UNEXPECTED [semantic_refusal]: self_reflect triage output could not be parsed; turns kept unreflected"
            )
            return out
        outcomes = out.get("action_outcomes") or []
        wrote_any = any(
            isinstance(item, dict)
            and (
                item.get("status") in ("updated", "drafted", "filed", "reviewed")
                or item.get("wrote") is True
            )
            for item in outcomes
        )
        if out.get("ran") and wrote_any:
            out["outcome_state"] = "SUCCEEDED AND WROTE"
            out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        else:
            reason_val = out.get("reason") or out.get("status") or "nothing_new"
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = (
                f"RAN BUT FOUND NOTHING / NO-OP: self_reflect made 0 writes (reason={reason_val})"
            )
        return out

    if tool_name in (
        "update_person_notes",
        "propose_memory_update",
        "file_suggestion",
        "file_design_objection",
        "update_emotions",
        "resolve_carryover_thought",
        "annotate_drift_report",
    ):
        out["outcome_state"] = "SUCCEEDED AND WROTE"
        out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        return out

    if tool_name == "manage_threads":
        action = str((args or {}).get("action") or "").strip().lower()
        if action in ("open_thread", "append_thread", "touch_thread", "close_thread"):
            out["outcome_state"] = "SUCCEEDED AND WROTE"
            out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        else:
            raw_threads = (
                out.get("active_threads")
                if isinstance(out.get("active_threads"), list)
                else (out.get("threads") or [])
            )
            cnt = int(out["count"]) if out.get("count") is not None else len(raw_threads)
            if cnt == 0:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: 0 active open threads"
            else:
                out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
                out["result_line"] = f"SUCCEEDED (READ-ONLY): listed {cnt} active thread(s)"
        return out

    if tool_name == "manage_mistakes":
        action = str((args or {}).get("action") or "").strip().lower()
        if action in ("add_mistake", "update_triggers", "correct_mistake", "archive_mistake"):
            out["outcome_state"] = "SUCCEEDED AND WROTE"
            out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        else:
            raw_items = out.get("mistakes") if isinstance(out.get("mistakes"), list) else []
            cnt = int(out["count"]) if out.get("count") is not None else len(raw_items)
            if cnt == 0:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: 0 entries in mistakes.json"
            else:
                out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
                out["result_line"] = f"SUCCEEDED (READ-ONLY): listed {cnt} mistake entry(s)"
        return out

    if tool_name == "review_shelf_proposal":
        action = str((args or {}).get("action") or "").strip().lower()
        if action == "respond":
            out["outcome_state"] = "SUCCEEDED AND WROTE"
            out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        elif action == "list" or ("proposals" in out and "proposal_id" not in out):
            raw_props = out.get("proposals") or []
            cnt = int(out["count"]) if out.get("count") is not None else len(raw_props)
            if cnt == 0:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: 0 shelf proposals found"
            else:
                out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
                out["result_line"] = f"SUCCEEDED (READ-ONLY): listed {cnt} shelf proposal(s)"
        elif out.get("found") is False:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: proposal not found"
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = f"SUCCEEDED (READ-ONLY): inspected shelf proposal {out.get('proposal_id', '')}"
        return out

    if tool_name == "review_suggestion":
        action = str((args or {}).get("action") or "").strip().lower()
        if action == "set_visibility":
            if status == "unchanged":
                vis_label = "shared" if out.get("shared_visibility") else "private"
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = (
                    f"RAN BUT FOUND NOTHING / NO-OP: suggestion {out.get('suggestion_id', '')} "
                    f"was already {vis_label}"
                )
            else:
                out["outcome_state"] = "SUCCEEDED AND WROTE"
                out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        elif action in ("respond", "comment", "request_review"):
            out["outcome_state"] = "SUCCEEDED AND WROTE"
            out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        elif action == "list":
            cnt = int(out.get("count") or 0)
            aw = int(out.get("awaiting_count") or 0)
            if cnt == 0:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: 0 open suggestions visible"
            else:
                out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
                out["result_line"] = (
                    f"SUCCEEDED (READ-ONLY): listed {cnt} open suggestion(s) ({aw} awaiting your review)"
                )
        else:
            sug_obj = out.get("suggestion") if isinstance(out.get("suggestion"), dict) else {}
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): inspected suggestion {sug_obj.get('suggestion_id', '')}"
            )
        return out

    if tool_name == "manage_nightmare_consent":
        action = str((args or {}).get("action") or out.get("action") or "").strip().lower()
        if action in ("grant", "renew", "revoke_and_halt"):
            out["outcome_state"] = "SUCCEEDED AND WROTE"
            out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): nightmare consent={out.get('consent_status', 'none')}, "
                f"off_switch={bool(out.get('off_switch_active', False))}"
            )
        return out

    if tool_name == "schedule_knock":
        action = str((args or {}).get("action") or "").strip().lower()
        if action in ("schedule", "cancel", "reschedule"):
            out["outcome_state"] = "SUCCEEDED AND WROTE"
            out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        else:
            raw_knocks = out.get("pending_knocks") or []
            cnt = int(out["count"]) if out.get("count") is not None else len(raw_knocks)
            if cnt == 0:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: 0 pending scheduled knocks"
            else:
                out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
                out["result_line"] = (
                    f"SUCCEEDED (READ-ONLY): listed {cnt} pending scheduled knock(s)"
                )
        return out

    # Read-only lookup tools
    if tool_name == "load_block":
        if out.get("found") is False:
            err_msg = str(out.get("error") or "").strip()
            if "not accessible" in err_msg.lower():
                out["error_kind"] = "semantic_refusal"
                out["outcome_state"] = "FAILED / UNEXPECTED"
                out["result_line"] = f"FAILED / UNEXPECTED [semantic_refusal]: {err_msg}"
            else:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = f"RAN BUT FOUND NOTHING / NO-OP: block {out.get('block_id', '')!r} not found"
        elif out.get("kind") == "person_archive":
            ret = int(out.get("returned") or 0)
            tot = int(out.get("total_archived") or 0)
            q_str = str(out.get("query") or "").strip()
            bid = out.get("block_id", "")
            if q_str and ret == 0:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = (
                    f"RAN BUT FOUND NOTHING / NO-OP: 0 archived claim(s) matched {q_str!r} in {bid} (total={tot})"
                )
            elif ret == 0:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = f"RAN BUT FOUND NOTHING / NO-OP: {bid} has 0 archived claims"
            else:
                out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
                out["result_line"] = (
                    f"SUCCEEDED (READ-ONLY): loaded {ret}/{tot} archived claim(s) from {bid}"
                    + (f" for query={q_str!r}" if q_str else "")
                )
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = f"SUCCEEDED (READ-ONLY): loaded block {out.get('block_id', '')!r}"
        return out

    if tool_name == "search_archive":
        matches_list = out.get("matches") or []
        ret_m = int(
            out["returned_matches"]
            if out.get("returned_matches") is not None
            else (out.get("total") if out.get("total") is not None else len(matches_list))
        )
        total_m = int(
            out["total_matches"]
            if out.get("total_matches") is not None
            else (out.get("total") if out.get("total") is not None else len(matches_list))
        )
        hidden_m = int(
            out["hidden_matches"]
            if out.get("hidden_matches") is not None
            else max(0, total_m - ret_m)
        )
        search_status = str(out.get("search_status") or "").strip().lower()
        turns_db_searched = out.get("turns_db_searched")
        arch_searched = out.get("archive_files_searched")
        exact_n = int(out.get("exact_phrase_matches") or 0)
        fallback_n = int(out.get("token_fallback_matches") or 0)
        fallback_used = bool(out.get("fallback_used"))
        if total_m == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            if search_status == "empty_query":
                out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: search_archive received an empty query"
            elif search_status == "db_absent" or turns_db_searched is False:
                arch_part = f"; archive_files_searched={int(arch_searched or 0)}" if arch_searched is not None else ""
                out["result_line"] = (
                    f"RAN BUT FOUND NOTHING / NO-OP: search_archive matched 0 results for {out.get('query', '')!r} "
                    f"(turns.sqlite absent{arch_part})"
                )
            else:
                turns_scored = out.get("turns_scored")
                turns_part = (
                    f"{int(turns_scored)} turn(s)"
                    if turns_scored is not None
                    else "turns.sqlite"
                )
                src_note = (
                    f" (searched {turns_part} + {int(arch_searched or 0)} archive file(s))"
                    if turns_db_searched is True
                    else ""
                )
                out["result_line"] = (
                    f"RAN BUT FOUND NOTHING / NO-OP: search_archive matched 0 results for {out.get('query', '')!r}{src_note}"
                )
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            fb_note = (
                f" [exact_phrase={exact_n}, token_fallback={fallback_n}]"
                if fallback_used
                else ""
            )
            if out.get("truncated") or hidden_m > 0:
                out["result_line"] = (
                    f"SUCCEEDED (READ-ONLY): search_archive found {total_m} match(es) "
                    f"(truncated; showing {ret_m}, {hidden_m} hidden){fb_note}"
                )
            else:
                out["result_line"] = (
                    f"SUCCEEDED (READ-ONLY): search_archive found {total_m} match(es){fb_note}"
                )
        return out

    if tool_name == "list_sessions":
        cnt = int(out.get("count") or len(out.get("sessions") or []))
        if cnt == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: 0 sessions found"
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = f"SUCCEEDED (READ-ONLY): listed {cnt} session(s)"
        return out

    if tool_name == "read_session_turns":
        if out.get("found") is False:
            if out.get("error"):
                out["outcome_state"] = "FAILED / UNEXPECTED"
                out["error_kind"] = "semantic_refusal"
                out["result_line"] = f"FAILED / UNEXPECTED [semantic_refusal]: {out['error']}"
            else:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: session not found"
        elif int(out.get("count") or len(out.get("turns") or [])) == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: 0 turns in session"
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = f"SUCCEEDED (READ-ONLY): read {out.get('count', 0)} turn(s) from session"
        return out

    if tool_name == "read_diary":
        is_list_only = bool((args or {}).get("list_only")) or (
            "dates" in out and "entries" not in out
        )
        if is_list_only:
            dates = out.get("dates") or []
            date_cnt = (
                int(out["total_dates"])
                if out.get("total_dates") is not None
                else len(dates)
            )
            entry_total = (
                int(out["total_entries"])
                if out.get("total_entries") is not None
                else sum(
                    int(d.get("entry_count") or 0)
                    for d in dates
                    if isinstance(d, dict)
                )
            )
            if date_cnt == 0 and entry_total == 0:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: 0 diary dates found"
            else:
                out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
                out["result_line"] = (
                    f"SUCCEEDED (READ-ONLY): listed {date_cnt} diary date(s) "
                    f"({entry_total} total entry(s))"
                )
            return out

        cnt = len(out.get("entries") or [])
        if cnt == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: 0 diary entries matched"
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = f"SUCCEEDED (READ-ONLY): read {cnt} diary entry(s)"
        return out

    if tool_name == "read_logs":
        cnt = int(out.get("companion_count") or 0) + int(out.get("server_count") or 0)
        if cnt == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: 0 log lines matched"
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = f"SUCCEEDED (READ-ONLY): read {cnt} log record(s)"
        return out

    if tool_name in ("read_suggestions", "read_design_objections", "read_changelog", "list_drafts"):
        list_key = (
            "suggestions"
            if tool_name == "read_suggestions"
            else (
                "objections"
                if tool_name == "read_design_objections"
                else ("drafts" if tool_name == "list_drafts" else "events")
            )
        )
        cnt = len(out.get(list_key) or [])
        if cnt == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = f"RAN BUT FOUND NOTHING / NO-OP: {tool_name} returned 0 items"
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = f"SUCCEEDED (READ-ONLY): {tool_name} returned {cnt} item(s)"
        return out

    if tool_name == "store_read":
        entries = out.get("entries") or []
        trunc = " (truncated; more unread entries remain)" if out.get("truncated") else ""
        if not entries:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: store_read returned no unread entries"
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): store_read returned {len(entries)} discrete entry/entries{trunc}"
            )
        return out

    if tool_name == "store_write":
        eid = str(out.get("entry_id") or "")
        out["outcome_state"] = "SUCCEEDED AND WROTE"
        out["result_line"] = f"SUCCEEDED AND WROTE: store_write appended {eid or 'entry'}"
        return out

    if tool_name == "web_search":
        cnt = len(out.get("results") or [])
        if cnt == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: web_search returned 0 results"
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = f"SUCCEEDED (READ-ONLY): web_search returned {cnt} result(s)"
        return out

    if tool_name == "fetch_webpage":
        text = str(out.get("text") or out.get("content") or "").strip()
        if not text:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: fetched empty page"
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = f"SUCCEEDED (READ-ONLY): fetched webpage ({len(text)} chars)"
        return out

    if tool_name == "list_scaffold_files":
        cnt = int(out.get("returned") or len(out.get("files") or []))
        if cnt == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: list_scaffold_files matched 0 files"
        elif out.get("truncated"):
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY, TRUNCATED [{out.get('cap_reason')}]): "
                f"listed {cnt}/{out.get('total_matching', cnt)} file(s)"
            )
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = f"SUCCEEDED (READ-ONLY): listed {cnt} scaffold file(s)"
        return out

    if tool_name == "read_scaffold_span":
        ret_lines = int(out.get("returned_lines") or 0)
        if ret_lines == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = (
                f"RAN BUT FOUND NOTHING / NO-OP: {out.get('path', '')} returned 0 lines "
                f"(total_lines={out.get('total_lines', 0)})"
            )
        elif out.get("truncated"):
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY, TRUNCATED [{out.get('cap_reason')}]): "
                f"read {ret_lines}/{out.get('requested_lines', ret_lines)} requested line(s) "
                f"of {out.get('path', '')} (total_lines={out.get('total_lines', 0)})"
            )
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): read {out.get('path', '')} "
                f"L{out.get('start_line', 1)}-L{out.get('end_line', 0)}/{out.get('total_lines', 0)}"
            )
        return out

    if tool_name == "read_shared":
        if out.get("kind") == "search":
            total_m = int(out.get("total_matches") or 0)
            chunks = out.get("matching_chunks") or []
            if total_m == 0:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = (
                    f"RAN BUT FOUND NOTHING / NO-OP: 0 matches for {out.get('query', '')!r} "
                    f"in shared/{out.get('path', '.')}"
                )
            else:
                out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
                out["result_line"] = (
                    f"SUCCEEDED (READ-ONLY): found {total_m} match(es) for {out.get('query', '')!r} "
                    f"across {len(chunks)} chunk(s) in shared/{out.get('path', '.')}"
                )
        elif out.get("kind") == "directory":
            dirs = out.get("dirs") or []
            files = out.get("files") or []
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): listed shared/{out.get('path', '.')} "
                f"({len(dirs)} dir(s), {len(files)} file(s))"
            )
        elif out.get("kind") == "file":
            ret_lines = int(out.get("returned_lines") or 0)
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): read shared/{out.get('path', '')} "
                f"L{out.get('start_line', 1)}-L{out.get('end_line', 0)}/{out.get('total_lines', 0)}"
                if ret_lines > 0
                else f"RAN BUT FOUND NOTHING / NO-OP: shared/{out.get('path', '')} returned 0 lines"
            )
        return out

    if tool_name == "lookup_scaffold_symbol":
        cnt = int(out.get("returned") or len(out.get("matches") or []))
        if cnt == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = (
                f"RAN BUT FOUND NOTHING / NO-OP: symbol {out.get('symbol_name', '')!r} not found"
            )
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): found {cnt} definition(s) for {out.get('symbol_name', '')!r}"
            )
        return out

    if tool_name == "search_scaffold_files":
        total_m = int(out.get("total_matches") or 0)
        ret_m = int(out.get("returned_matches") or len(out.get("matches") or []))
        files_searched = int(out.get("files_searched") or 0)
        files_matched = int(out.get("files_matched") or 0)
        hidden_m = int(out.get("hidden_matches") or 0)
        if total_m == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = (
                f"RAN BUT FOUND NOTHING / NO-OP: 0 matches for {out.get('query', '')!r} "
                f"across {files_searched} scaffold file(s)"
            )
        else:
            trunc_part = (
                f" (truncated; showing {ret_m}, {hidden_m} hidden)"
                if out.get("truncated")
                else ""
            )
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): found {total_m} match(es) for {out.get('query', '')!r} "
                f"across {files_matched} file(s){trunc_part}"
            )
        return out

    if tool_name == "list_env_var_names":
        cnt = int(out.get("count") or len(out.get("variables") or []))
        out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
        out["result_line"] = f"SUCCEEDED (READ-ONLY): listed {cnt} env var name(s) (values redacted)"
        return out

    if tool_name == "read_telemetry_summary":
        stream = str(out.get("stream") or "")
        out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
        out["result_line"] = (
            f"SUCCEEDED (READ-ONLY): summarized {stream!r} telemetry "
            f"(recent={out.get('recent_returned', 0)})"
        )
        return out

    if tool_name == "verify_plan_citations":
        out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
        out["result_line"] = (
            f"SUCCEEDED (READ-ONLY): verified {out.get('checked', 0)} citation(s) "
            f"(ok={out.get('ok_count', 0)}, drifted={out.get('drifted_count', 0)}, "
            f"missing={out.get('missing_count', 0)}, denied={out.get('denied_count', 0)})"
        )
        return out

    if tool_name == "record_reading":
        if status in ("duplicate_skipped", "duplicate", "no_op", "unchanged"):
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: reading entry already recorded"
        else:
            rid = str(out.get("receipt_id") or "").strip()
            rc_note = f" (anchored receipt={rid})" if rid else ""
            out["outcome_state"] = "SUCCEEDED AND WROTE"
            out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}{rc_note}"
        return out

    if tool_name == "read_reading_source":
        if status == "integrity_error":
            out["outcome_state"] = "FAILED"
            out["result_line"] = f"FAILED: {out.get('error') or 'receipt SHA-256 mismatch'}"
        elif status in ("receipt_evicted", "receipt_truncated", "not_found", "no_receipt", "refused"):
            out["outcome_state"] = "REFUSED"
            out["result_line"] = f"REFUSED: {out.get('error') or status}"
        elif out.get("ok") is True:
            off = int(out.get("offset_used") or 0)
            ret = int(out.get("returned_chars") or 0)
            tot = int(out.get("total_chars") or 0)
            sto = int(out.get("stored_chars") or tot)
            trunc_tag = f" [truncated at {sto}/{tot}]" if out.get("receipt_truncated") else ""
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): read_reading_source read offset {off}..{off + ret}/{tot} "
                f"({ret} chars{trunc_tag}, sha256={str(out.get('sha256') or '')[:12]})"
            )
        else:
            out["outcome_state"] = "FAILED"
            out["result_line"] = f"FAILED: {out.get('error') or 'read_reading_source failed'}"
        return out

    if tool_name == "watch_youtube":
        if status == "refused":
            out["outcome_state"] = "REFUSED"
            out["result_line"] = f"REFUSED: {out.get('error') or 'watch_youtube refused'}"
        elif out.get("ok") is True:
            vid = str(out.get("video_id") or "")
            clip = out.get("clip_window")
            clip_part = f", clip={clip}" if clip else ""
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): watch_youtube({vid}{clip_part}, "
                "direct video/audio attached for next round only)"
            )
        else:
            out["outcome_state"] = "FAILED"
            out["result_line"] = f"FAILED: {out.get('error') or 'watch_youtube failed'}"
        return out

    if tool_name == "rewatch_youtube":
        if status == "refused":
            out["outcome_state"] = "REFUSED"
            out["result_line"] = f"REFUSED: {out.get('error') or 'rewatch_youtube refused'}"
        elif out.get("ok") is True:
            eid = str(out.get("entry_id") or "")
            vid = str(out.get("video_id") or "")
            clip = out.get("clip_window")
            clip_part = f", clip={clip}" if clip else ""
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): rewatch_youtube({eid or vid}{clip_part}, "
                "direct video/audio rewatch attached for next round only)"
            )
        else:
            out["outcome_state"] = "FAILED"
            out["result_line"] = f"FAILED: {out.get('error') or 'rewatch_youtube failed'}"
        return out

    if tool_name == "secondhand_youtube_summary":
        if status == "refused":
            out["outcome_state"] = "REFUSED"
            out["result_line"] = f"REFUSED: {out.get('error') or 'secondhand_youtube_summary refused'}"
        elif out.get("ok") is True:
            vid = str(out.get("video_id") or "")
            mode = str(out.get("processing_mode") or "static")
            mod = str(out.get("model") or "gemini")
            in_t = int(out.get("input_tokens") or 0)
            out_t = int(out.get("output_tokens") or 0)
            th_t = int(out.get("thinking_tokens") or 0)
            rid = str(out.get("receipt_id") or "")
            rc_part = f", receipt={rid}" if rid else ""
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): secondhand_youtube_summary({vid}, mode={mode}, model={mod}, "
                f"in={in_t}, out={out_t}, think={th_t}{rc_part})"
            )
        else:
            out["outcome_state"] = "FAILED"
            out["result_line"] = f"FAILED: {out.get('error') or 'secondhand_youtube_summary failed'}"
        return out

    if tool_name == "capture_youtube_frame":
        if status == "refused":
            out["outcome_state"] = "REFUSED"
            out["result_line"] = f"REFUSED: {out.get('error') or 'capture_youtube_frame refused'}"
        elif out.get("ok") is True:
            vid = str(out.get("video_id") or "")
            ts_lbl = str(out.get("timestamp") or "")
            w = int(out.get("width") or 0)
            h = int(out.get("height") or 0)
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): capture_youtube_frame({vid} @ {ts_lbl}, "
                f"{w}x{h} JPEG passed inline to active vision chip)"
            )
        else:
            out["outcome_state"] = "FAILED"
            out["result_line"] = f"FAILED: {out.get('error') or 'capture_youtube_frame failed'}"
        return out

    if tool_name == "record_watching":
        if status in ("duplicate_skipped", "duplicate", "no_op", "unchanged"):
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: watching entry already recorded"
        else:
            rid = str(out.get("receipt_id") or "").strip()
            rc_note = f" (anchored receipt={rid})" if rid else ""
            out["outcome_state"] = "SUCCEEDED AND WROTE"
            out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}{rc_note}"
        return out

    if tool_name == "read_watching_source":
        if status == "integrity_error":
            out["outcome_state"] = "FAILED"
            out["result_line"] = f"FAILED: {out.get('error') or 'watch receipt SHA-256 mismatch'}"
        elif status in ("receipt_evicted", "receipt_truncated", "not_found", "no_receipt", "refused"):
            out["outcome_state"] = "REFUSED"
            out["result_line"] = f"REFUSED: {out.get('error') or status}"
        elif out.get("ok") is True:
            off = int(out.get("offset_used") or 0)
            ret = int(out.get("returned_chars") or 0)
            tot = int(out.get("total_chars") or 0)
            sto = int(out.get("stored_chars") or tot)
            mode = str(out.get("processing_mode") or "static")
            trunc_tag = f" [truncated at {sto}/{tot}]" if out.get("receipt_truncated") else ""
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): read_watching_source (mode={mode}) read offset "
                f"{off}..{off + ret}/{tot} ({ret} chars{trunc_tag}, "
                f"sha256={str(out.get('sha256') or '')[:12]})"
            )
        else:
            out["outcome_state"] = "FAILED"
            out["result_line"] = f"FAILED: {out.get('error') or 'read_watching_source failed'}"
        return out

    if tool_name == "browser_bookmark":
        action = str((args or {}).get("action") or "").strip().lower()
        if action == "add" or status == "bookmarked" or "bookmark" in out:
            out["outcome_state"] = "SUCCEEDED AND WROTE"
            out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        elif action == "remove" or "removed" in out:
            removed_n = int(out.get("removed") or 0)
            if removed_n == 0:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = (
                    "RAN BUT FOUND NOTHING / NO-OP: browser_bookmark matched 0 bookmarks to remove"
                )
            else:
                out["outcome_state"] = "SUCCEEDED AND WROTE"
                out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        else:
            items = out.get("bookmarks") or []
            cnt = int(out["count"]) if out.get("count") is not None else len(items)
            if cnt == 0:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: browser_bookmark returned 0 bookmarks"
            else:
                out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
                out["result_line"] = f"SUCCEEDED (READ-ONLY): browser_bookmark returned {cnt} item(s)"
        return out

    if tool_name in ("browser_list_tabs", "browser_history"):
        items = out.get("tabs") if tool_name == "browser_list_tabs" else out.get("history")
        cnt = int(out["count"]) if out.get("count") is not None else len(items or [])
        if cnt == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = f"RAN BUT FOUND NOTHING / NO-OP: {tool_name} returned 0 items"
        elif tool_name == "browser_history" and (
            out.get("visited_count") is not None or out.get("restored_count") is not None
        ):
            v_n = int(out.get("visited_count") or 0)
            r_n = int(out.get("restored_count") or 0)
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): browser_history returned {cnt} item(s) "
                f"({v_n} visited, {r_n} restored)"
            )
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = f"SUCCEEDED (READ-ONLY): {tool_name} returned {cnt} item(s)"
        return out

    if tool_name == "browser_find_in_page":
        excerpts_n = int(out.get("matches") or len(out.get("excerpts") or []))
        total_m = int(out.get("total_matches") if out.get("total_matches") is not None else excerpts_n)
        if total_m == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = (
                f"RAN BUT FOUND NOTHING / NO-OP: browser_find_in_page matched 0 excerpts for {out.get('query', '')!r}"
            )
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            off_cnt = len(out.get("match_offsets") or [])
            if off_cnt > excerpts_n or total_m > excerpts_n:
                out["result_line"] = (
                    f"SUCCEEDED (READ-ONLY): browser_find_in_page found {total_m} total match(es) "
                    f"(showing {excerpts_n} excerpt(s), {off_cnt} offset(s))"
                )
            else:
                out["result_line"] = f"SUCCEEDED (READ-ONLY): browser_find_in_page matched {excerpts_n} excerpt(s)"
        return out

    if tool_name in ("browser_read_page", "browser_search"):
        raw_t = str(out.get("text") or "").strip()
        if not raw_t:
            c_str = str(out.get("content") or "").strip()
            if (
                c_str.startswith("<external_data ")
                and c_str.endswith("</external_data>")
                and "\n" in c_str
            ):
                raw_t = c_str.split("\n", 1)[1].rsplit("\n</external_data>", 1)[0].strip()
            else:
                raw_t = c_str
        if not raw_t:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = f"RAN BUT FOUND NOTHING / NO-OP: {tool_name} returned empty page text"
        elif tool_name == "browser_read_page" and out.get("total_chars") is not None:
            tot = int(out.get("total_chars") or 0)
            off = int(out.get("offset_used") or 0)
            ret = int(out.get("returned_chars") or 0)
            more_tag = f"; has_more=True next_offset={out.get('next_offset')}" if out.get("has_more") else "; end"
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): browser_read_page read offset {off}..{off + ret}/{tot} ({ret} chars{more_tag})"
            )
        else:
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = f"SUCCEEDED (READ-ONLY): {tool_name} read page ({len(raw_t)} chars)"
        return out

    if tool_name.startswith("browser_"):
        if status in ("no_active_session", "already_closed", "no_op"):
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = f"RAN BUT FOUND NOTHING / NO-OP: {tool_name} ({status})"
        else:
            url_hint = str(out.get("url") or out.get("title") or out.get("tab_id") or status or "").strip()
            suffix = f" ({url_hint[:80]})" if url_hint else ""
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = f"SUCCEEDED (READ-ONLY): {tool_name} completed{suffix}"
        return out

    if tool_name == "mailbox_list":
        if "inbound" in out or "outbox" in out:
            inbound_rows = out.get("inbound") or []
            outbox_rows = out.get("outbox") or []
            if not inbound_rows and not outbox_rows:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: mailbox has 0 letters"
            else:
                out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
                out["result_line"] = (
                    f"SUCCEEDED (READ-ONLY): listed {len(inbound_rows)} inbound and "
                    f"{len(outbox_rows)} outbox letter metadata row(s)"
                )
        else:
            letters = out.get("letters") or []
            if not letters:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: mailbox has 0 letters"
            else:
                out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
                out["result_line"] = f"SUCCEEDED (READ-ONLY): listed {len(letters)} letter metadata row(s)"
        return out

    if tool_name == "mailbox_open_letter":
        if out.get("found") is False or status == "not_found":
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: letter not found"
        elif out.get("folder") == "outbox":
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): read own outbox letter {out.get('letter_id', '')} "
                f"to {out.get('recipient', '')} ({out.get('status', '')})"
            ).strip()
        else:
            arrived = out.get("arrival_at_utc") or out.get("arrived_at_utc") or ""
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): opened letter {out.get('letter_id', '')} "
                f"(arrived {arrived})"
            ).strip()
        return out

    if tool_name in ("mailbox_queue_letter", "mailbox_withdraw_letter"):
        out["outcome_state"] = "SUCCEEDED AND WROTE"
        out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        return out

    if tool_name == "attach_thinking":
        att = out.get("attached") or []
        alr = out.get("already_attached") or []
        miss = out.get("missing_or_expired") or []
        reasons = out.get("missing_reasons") or {}
        mid = out.get("mistake_id", "")
        if len(att) > 0:
            out["outcome_state"] = "SUCCEEDED AND WROTE"
            out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        else:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            parts: list[str] = [f"attached 0 thinking trace(s) to {mid}"]
            if miss:
                distinct = sorted({str(reasons.get(t) or "") for t in miss if reasons.get(t)})
                reason_tag = f" ({', '.join(distinct)})" if distinct else ""
                parts.append(f"{len(miss)} missing/expired{reason_tag}")
            if alr:
                parts.append(f"{len(alr)} already attached")
            out["result_line"] = f"RAN BUT FOUND NOTHING / NO-OP: {'; '.join(parts)}"
        return out

    if tool_name == "read_mistake_thinking":
        if not out.get("found"):
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = (
                f"RAN BUT FOUND NOTHING / NO-OP: no attached thinking found for {out.get('mistake_id', '')}"
            ).strip()
        else:
            cnt = len(out.get("artifacts") or [])
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): loaded {cnt} attached thinking trace(s) for {out.get('mistake_id', '')}"
            ).strip()
        return out

    if tool_name == "read_watching_thinking":
        if status == "refused":
            out["outcome_state"] = "REFUSED"
            out["result_line"] = f"REFUSED: {out.get('error') or 'read_watching_thinking refused'}"
        elif not out.get("found"):
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = (
                f"RAN BUT FOUND NOTHING / NO-OP: no pinned watching thinking found for {out.get('entry_id', '')}"
            ).strip()
        else:
            cnt = len(out.get("artifacts") or [])
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): loaded {cnt} pinned watching thinking trace(s) for {out.get('entry_id', '')}"
            ).strip()
        return out

    if tool_name == "read_session_thinking":
        found_cnt = int(out.get("found_count") or 0)
        miss_cnt = int(out.get("missing_count") or 0)
        avail_note = str(out.get("availability_note") or "").strip()
        trunc_tag = "; truncated" if out.get("any_truncated") else ""
        note_tag = f" ({avail_note})" if avail_note else ""
        if found_cnt == 0 and miss_cnt == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = (
                f"RAN BUT FOUND NOTHING / NO-OP: no prior assistant turns in this session{note_tag}"
            )
        elif found_cnt == 0:
            out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
            out["result_line"] = (
                f"RAN BUT FOUND NOTHING / NO-OP: {miss_cnt} turn(s) checked, trace(s) not kept{note_tag}"
            )
        else:
            miss_part = f", {miss_cnt} not kept" if miss_cnt else ""
            out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
            out["result_line"] = (
                f"SUCCEEDED (READ-ONLY): loaded {found_cnt} session thinking trace(s)"
                f"{miss_part}{note_tag}{trunc_tag}"
            )
        return out

    if tool_name == "review_dream_candidates":
        action = str((args or {}).get("action") or "list").strip().lower()
        if action in ("endorse", "reject", "ignore"):
            out["outcome_state"] = "SUCCEEDED AND WROTE"
            out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        else:
            cnt = int(out["count"]) if out.get("count") is not None else len(out.get("candidates") or [])
            if cnt == 0:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = "RAN BUT FOUND NOTHING / NO-OP: 0 pending dream candidates"
            else:
                out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
                out["result_line"] = f"SUCCEEDED (READ-ONLY): listed {cnt} pending dream candidate(s)"
        return out

    if tool_name == "manage_scratchpad":
        action = str((args or {}).get("action") or "").strip().lower()
        if action == "list":
            cnt = int(out.get("note_count") or len(out.get("notes") or []))
            mx = int(out.get("max_notes") or 10)
            tok = int(out.get("token_estimate") or 0)
            if cnt == 0:
                out["outcome_state"] = "RAN BUT FOUND NOTHING / NO-OP"
                out["result_line"] = f"RAN BUT FOUND NOTHING / NO-OP: 0/{mx} scratchpad notes"
            else:
                out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
                out["result_line"] = f"SUCCEEDED (READ-ONLY): listed {cnt}/{mx} scratchpad note(s) (~{tok} tok)"
            return out
        out["outcome_state"] = "SUCCEEDED AND WROTE"
        out["result_line"] = f"SUCCEEDED AND WROTE: {_write_summary(tool_name, out)}"
        return out

    out["outcome_state"] = "SUCCEEDED (READ-ONLY)"
    out["result_line"] = f"SUCCEEDED (READ-ONLY): {tool_name} completed"
    return out
