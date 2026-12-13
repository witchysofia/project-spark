"""Tool-based Turn Format Protocol (`sug_482760e2b379` + `sug_a769303e6ebc`).

Replaces inline `<shadow>...</shadow>`, `opened: <slug>`, and `<emotion>...</emotion>`
text tags with two schema-validated tools:
- `turn_open`: mandatory before any visible prose (research tools may run first so
  `claim` pointers can cite verified `call: N` tool indices from the current turn!).
- `turn_close`: explicitly marked `terminal: true` in its schema; when accepted,
  immediately finalizes the turn and closes the stream with ZERO additional LLM call.
- `mark_read_no_reply` as the first & sole action dispenses with both tools.
- Dedicated format retry budget: 3 attempts per tool / 6 total per turn, completely
  separate from `max_tool_rounds`, reusing the existing structured validation error path.
- Fail-open claim verification: bad `claim` pointers or `checked` content mismatches
  never silence or abort the turn; the claim is stored as `unverified` with audit telemetry.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

TURN_FORMAT_MAX_ATTEMPTS_PER_TOOL = 3
TURN_FORMAT_MAX_ATTEMPTS_PER_TURN = 6
TURN_FORMAT_CUTOFF_DATE = "2026-12-13"
TURN_FORMAT_PROTOCOL_TOOL = "tool_v1"
TURN_FORMAT_PROTOCOL_LEGACY = "legacy_tags"
TURN_FORMAT_TOOL_NAMES: frozenset[str] = frozenset({"turn_open", "turn_close"})

_NONE_SENTINELS: frozenset[str] = frozenset({"none", "nenhum", "nenhuma", "n/a"})
_QUOTED_LIT_RE = re.compile(r'["\'`]([^"\'`]{3,80})["\'`]')
_MULTI_DIGIT_RE = re.compile(r"\b\d{2,}\b")


def _clean_labels(allowed_emotions: Mapping[str, Any] | Sequence[str]) -> list[str]:
    if isinstance(allowed_emotions, Mapping):
        raw = list(allowed_emotions.keys())
    else:
        raw = list(allowed_emotions)
    out = [str(x).strip().lower() for x in raw if str(x).strip()]
    return out if out else ["neutral"]


def build_turn_open_schema(allowed_emotions: Mapping[str, Any] | Sequence[str]) -> dict[str, Any]:
    """Build dynamic `turn_open` schema with enum populated live from `emotions.md`."""
    labels = _clean_labels(allowed_emotions)
    return {
        "name": "turn_open",
        "description": (
            "Open your visible reply before emitting any visible prose (costs 0 normal tool rounds; "
            "emit ZERO visible text in the same message as `turn_open`). Run any needed research "
            "tools FIRST so you can cite their returned `call_index` inside `claim`. "
            "Skipped completely on silent `mark_read_no_reply` turns."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "opening_label": {
                    "type": "string",
                    "enum": labels,
                    "description": "Your genuine opening emotional read from `emotions.md`.",
                },
                "opening_reason": {
                    "type": "string",
                    "description": "Brief honest reason for your opening emotional read.",
                },
                "note_prospective": {
                    "type": "string",
                    "description": (
                        "1 concise sentence stating what you plan to do with the loaded context "
                        "(use 'none' / 'nenhum' if no special lookup or plan applies; never name "
                        "a library block that was not loaded this turn)."
                    ),
                },
                "claim": {
                    "description": (
                        "Either the sentinel string 'none' when your reply makes no verifiable "
                        "record/count/superlative/clock claim, OR a non-empty array of pointer objects: "
                        "{kind: 'tool_call', call: <call_index from tool output>}, "
                        "{kind: 'block', block_id: '<loaded block id>'}, or "
                        "{kind: 'runtime_clock'} (no extra fields; cites figures from <turn_context> clock). "
                        "Empty array [] is invalid."
                    ),
                    "oneOf": [
                        {"type": "string", "enum": ["none"]},
                        {
                            "type": "array",
                            "minItems": 1,
                            "items": {
                                "type": "object",
                                "properties": {
                                    "kind": {
                                        "type": "string",
                                        "enum": ["tool_call", "block", "runtime_clock"],
                                    },
                                    "call": {"type": "integer"},
                                    "block_id": {"type": "string"},
                                },
                                "required": ["kind"],
                            },
                        },
                    ],
                },
                "checked": {
                    "type": "string",
                    "description": (
                        "Required when `claim` is a non-empty pointer array: name the specific "
                        "sentence/assertion in your upcoming reply sustained by the pointed call(s)."
                    ),
                },
            },
            "required": ["opening_label", "opening_reason", "note_prospective"],
        },
    }


def build_turn_close_schema(allowed_emotions: Mapping[str, Any] | Sequence[str]) -> dict[str, Any]:
    """Build dynamic terminal `turn_close` schema with enum populated live from `emotions.md`."""
    labels = _clean_labels(allowed_emotions)
    return {
        "name": "turn_close",
        "terminal": True,
        "description": (
            "TERMINAL tool — call ALONE at the very end of your visible reply after all prose "
            "is written (never batched with any other tool; costs 0 normal tool rounds). Once "
            "accepted, the harness immediately records your closing emotion & reflective note "
            "and finishes the turn with NO further model invocation."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "closing_label": {
                    "type": "string",
                    "enum": labels,
                    "description": "Your honest closing emotional read from `emotions.md`.",
                },
                "closing_reason": {
                    "type": "string",
                    "description": "Brief honest reason for your closing emotional read (or why it shifted).",
                },
                "note_reflective": {
                    "type": "string",
                    "description": (
                        "1-2 sentences capturing what stood out or shifted between opening and closing."
                    ),
                },
            },
            "required": ["closing_label", "closing_reason", "note_reflective"],
        },
    }


def is_terminal_tool_schema(schema: Mapping[str, Any] | None) -> bool:
    """Structurally detect terminal early-exit tools from their schema (`terminal: true`)."""
    return isinstance(schema, Mapping) and schema.get("terminal") is True


def _detect_unloaded_block_mentions(
    note_text: str,
    *,
    known_library_block_ids: frozenset[str],
    loaded_block_ids: set[str],
) -> list[str]:
    """Return any unloaded library block IDs explicitly claimed as loaded/referenced in `note_prospective`."""
    text = (note_text or "").strip()
    if not text or text.lower() in _NONE_SENTINELS:
        return []
    unloaded = known_library_block_ids - {b.lower() for b in loaded_block_ids}
    if not unloaded:
        return []
    low = text.lower()
    flagged: list[str] = []
    # Match explicit code/file mentions (`threads`, threads.json) or explicit load verbs ("loaded threads", "carreguei threads").
    for bid in sorted(unloaded):
        escaped = re.escape(bid)
        patterns = (
            rf"`{escaped}`",
            rf"\b{escaped}\.json\b",
            rf"\b(?:loaded|checked|read|opened|carreguei|li|abri)\s+(?:the\s+|o\s+|a\s+)?(?:block\s+|bloco\s+)?{escaped}\b",
        )
        if any(re.search(pat, low) for pat in patterns):
            flagged.append(bid)
    return flagged


def _verify_claim_pointers(
    pointers: list[dict[str, Any]],
    *,
    checked_text: str,
    turn_tool_calls_audit: Sequence[dict[str, Any]],
    turn_tool_raw_outputs: Mapping[int, str],
    loaded_block_ids: set[str],
    loaded_block_texts: Mapping[str, str] | None = None,
    clock_text: str = "",
) -> list[str]:
    """Verify `claim` pointers against turn audit, loaded blocks, and runtime clock (fail-open)."""
    mismatches: list[str] = []
    audit_by_idx = {
        int(a["call_index"]): a
        for a in turn_tool_calls_audit
        if isinstance(a, dict) and a.get("call_index") is not None
    }
    loaded_low = {b.lower() for b in loaded_block_ids}
    block_texts_low = {
        str(k).strip().lower(): str(v)
        for k, v in (loaded_block_texts or {}).items()
        if str(k).strip() and str(v).strip()
    }
    pointed_outputs: list[str] = []

    for p in pointers:
        kind = str(p.get("kind") or "").strip().lower()
        if kind == "tool_call":
            c_idx = int(p["call"])
            if c_idx not in audit_by_idx:
                mismatches.append(f"tool_call call={c_idx} does not exist in this turn's tool log")
            else:
                out_txt = str(turn_tool_raw_outputs.get(c_idx) or "")
                if out_txt:
                    pointed_outputs.append(out_txt)
        elif kind == "block":
            bid = str(p.get("block_id") or "").strip().lower()
            if bid not in loaded_low:
                mismatches.append(f"block {bid!r} was not loaded in this turn")
            else:
                blk_txt = block_texts_low.get(bid, "")
                if blk_txt:
                    pointed_outputs.append(blk_txt)
        elif kind == "runtime_clock":
            if (clock_text or "").strip():
                pointed_outputs.append(clock_text)
            else:
                mismatches.append("runtime_clock was not present in this turn's context")

    # Content check (Azoth rev_fb25ea2f #4 + Morgana sug_037faf1824de): if `checked` cites explicit
    # quoted literals or multi-digit numbers AND we have non-empty pointed outputs (tool result,
    # loaded block text, or rendered runtime clock), confirm at least one cited fragment appears.
    if pointed_outputs and checked_text.strip():
        combined_low = "\n".join(pointed_outputs).lower()
        quoted = [m.group(1).strip().lower() for m in _QUOTED_LIT_RE.finditer(checked_text)]
        nums = [m.group(0) for m in _MULTI_DIGIT_RE.finditer(checked_text)]
        cited_tokens = [tok for tok in (quoted + nums) if tok]
        if cited_tokens and not any(tok in combined_low for tok in cited_tokens):
            mismatches.append(
                f"checked cited value(s) {cited_tokens[:3]} not found in pointed source output(s)"
            )
    return mismatches


@dataclass
class TurnFormatState:
    """Per-turn state machine & dedicated 3/6 retry counter for `turn_open` / `turn_close`."""

    max_attempts_per_tool: int = TURN_FORMAT_MAX_ATTEMPTS_PER_TOOL
    max_attempts_per_turn: int = TURN_FORMAT_MAX_ATTEMPTS_PER_TURN

    open_accepted: bool = False
    close_accepted: bool = False
    unclosed: bool = False
    open_attempts: int = 0
    close_attempts: int = 0
    total_attempts: int = 0

    opening_label: str = ""
    opening_reason: str = ""
    note_prospective: str = ""
    closing_label: str = ""
    closing_reason: str = ""
    note_reflective: str = ""

    claim_status: str = ""  # "verified" | "unverified" | "none" | ""
    claim_pointers: list[dict[str, Any]] = field(default_factory=list)
    claim_checked: str = ""
    claim_mismatches: list[str] = field(default_factory=list)

    def open_retries_remaining(self) -> int:
        return max(
            0,
            min(
                self.max_attempts_per_tool - self.open_attempts,
                self.max_attempts_per_turn - self.total_attempts,
            ),
        )

    def close_retries_remaining(self) -> int:
        return max(
            0,
            min(
                self.max_attempts_per_tool - self.close_attempts,
                self.max_attempts_per_turn - self.total_attempts,
            ),
        )

    def record_pre_open_prose_violation(self) -> dict[str, Any]:
        self.open_attempts += 1
        self.total_attempts += 1
        rem = self.open_retries_remaining()
        return {
            "retry_allowed": rem > 0,
            "retries_remaining": rem,
            "error": (
                "Visible prose emitted before `turn_open` was accepted. "
                "Call `turn_open` FIRST with ZERO visible text, then stream your reply on the next round."
            ),
        }

    def record_missing_close_violation(self) -> dict[str, Any]:
        self.close_attempts += 1
        self.total_attempts += 1
        rem = self.close_retries_remaining()
        if rem <= 0:
            self.unclosed = True
        return {
            "retry_allowed": rem > 0,
            "retries_remaining": rem,
            "error": (
                "Visible reply already streamed, but `turn_close` was not called. "
                "Call `turn_close` ALONE now to record your closing emotion and reflective note."
            ),
        }

    def validate_and_apply_open(
        self,
        args: dict[str, Any],
        *,
        allowed_emotions: Mapping[str, Any] | Sequence[str],
        known_library_block_ids: frozenset[str],
        loaded_block_ids: set[str],
        turn_tool_calls_audit: Sequence[dict[str, Any]],
        turn_tool_raw_outputs: Mapping[int, str],
        loaded_block_texts: Mapping[str, str] | None = None,
        clock_text: str = "",
        emitted_visible_prose: bool = False,
    ) -> dict[str, Any]:
        self.open_attempts += 1
        self.total_attempts += 1
        labels = _clean_labels(allowed_emotions)
        labels_set = set(labels)

        def _fail(msg: str) -> dict[str, Any]:
            rem = self.open_retries_remaining()
            if rem <= 0 and not self.open_accepted:
                self.unclosed = True
            return {
                "ok": False,
                "status": "refused",
                "error_kind": "validation",
                "error": msg,
                "retry_allowed": rem > 0,
                "retries_remaining": rem,
                "expected_shape": (
                    "turn_open(opening_label=<slug from emotions.md>, opening_reason=<non-empty>, "
                    "note_prospective=<1 sentence or 'none'>, "
                    "claim='none' | [{kind:'tool_call', call:N} | {kind:'block', block_id:'...'} | {kind:'runtime_clock'}], "
                    "checked=<reply sentence when claim is non-empty>)"
                ),
            }

        if self.open_accepted:
            return _fail("turn_open was already accepted in this turn")
        if emitted_visible_prose:
            return _fail(
                "Option (c) violation: emit ZERO visible text in the same message as `turn_open`. "
                "Call `turn_open` with no reply prose first, then stream your reply on the next round."
            )

        o_label = str(args.get("opening_label") or "").strip().lower()
        o_reason = " ".join(str(args.get("opening_reason") or "").split()).strip()
        n_prosp = " ".join(str(args.get("note_prospective") or "").split()).strip()

        if not o_label or o_label not in labels_set:
            return _fail(
                f"opening_label {o_label!r} is not in allowed emotions.md labels ({', '.join(labels)})"
            )
        if not o_reason:
            return _fail("opening_reason must be non-empty")
        if not n_prosp:
            return _fail("note_prospective must be non-empty (use 'none' or 'nenhum' if nothing applies)")

        unloaded_mentions = _detect_unloaded_block_mentions(
            n_prosp,
            known_library_block_ids=known_library_block_ids,
            loaded_block_ids=loaded_block_ids,
        )
        if unloaded_mentions:
            return _fail(
                f"note_prospective references unloaded block(s) {unloaded_mentions}; "
                "load them first or omit unloaded block names"
            )

        raw_claim = args.get("claim", None)
        checked_str = " ".join(str(args.get("checked") or "").split()).strip()
        parsed_pointers: list[dict[str, Any]] = []
        claim_is_none = False

        if raw_claim is None:
            claim_is_none = True
        elif isinstance(raw_claim, str):
            if raw_claim.strip().lower() in _NONE_SENTINELS:
                claim_is_none = True
            else:
                return _fail(
                    "claim string must be sentinel 'none'; for pointers pass a non-empty array of "
                    "{kind: 'tool_call', call: N}, {kind: 'block', block_id: '...'}, or {kind: 'runtime_clock'}"
                )
        elif isinstance(raw_claim, list):
            if len(raw_claim) == 0:
                return _fail(
                    "claim cannot be an empty array []; pass sentinel 'none' when no verifiable claim applies"
                )
            for idx, item in enumerate(raw_claim):
                if not isinstance(item, dict):
                    return _fail(f"claim[{idx}] must be an object with 'kind'")
                k = str(item.get("kind") or "").strip().lower()
                if k == "tool_call":
                    c_raw = item.get("call")
                    if isinstance(c_raw, bool) or not isinstance(c_raw, int) or c_raw < 1:
                        return _fail(
                            f"claim[{idx}] with kind='tool_call' requires positive integer 'call' (from tool output call_index)"
                        )
                    parsed_pointers.append({"kind": "tool_call", "call": c_raw})
                elif k == "block":
                    bid = str(item.get("block_id") or "").strip()
                    if not bid:
                        return _fail(f"claim[{idx}] with kind='block' requires non-empty 'block_id'")
                    parsed_pointers.append({"kind": "block", "block_id": bid})
                elif k == "runtime_clock":
                    parsed_pointers.append({"kind": "runtime_clock"})
                else:
                    return _fail(
                        f"claim[{idx}].kind must be 'tool_call', 'block', or 'runtime_clock', got {k!r}"
                    )
            if not checked_str:
                return _fail(
                    "checked is required when claim pointers are provided; name the specific reply sentence sustained"
                )
        else:
            return _fail("claim must be sentinel 'none' or a non-empty array of pointer objects")

        # Schema is valid! Now run fail-open pointer & content verification.
        mismatches: list[str] = []
        if claim_is_none:
            c_status = "none"
        else:
            mismatches = _verify_claim_pointers(
                parsed_pointers,
                checked_text=checked_str,
                turn_tool_calls_audit=turn_tool_calls_audit,
                turn_tool_raw_outputs=turn_tool_raw_outputs,
                loaded_block_ids=loaded_block_ids,
                loaded_block_texts=loaded_block_texts,
                clock_text=clock_text,
            )
            c_status = "unverified" if mismatches else "verified"

        self.open_accepted = True
        self.opening_label = o_label
        self.opening_reason = o_reason
        self.note_prospective = n_prosp
        self.claim_status = c_status
        self.claim_pointers = parsed_pointers
        self.claim_checked = checked_str
        self.claim_mismatches = mismatches

        out: dict[str, Any] = {
            "ok": True,
            "status": "accepted",
            "opening_label": o_label,
            "claim_verification": c_status,
            "note": "Turn opened. Stream your visible reply now, then call `turn_close` alone at the end.",
        }
        if mismatches:
            out["claim_warnings"] = list(mismatches)
            out["warning"] = (
                "Claim pointer/content verification flagged as 'unverified' (turn NOT blocked; "
                "recorded in audit telemetry)."
            )
        return out

    def validate_and_apply_close(
        self,
        args: dict[str, Any],
        *,
        allowed_emotions: Mapping[str, Any] | Sequence[str],
        batched_with_other_tools: bool = False,
    ) -> dict[str, Any]:
        self.close_attempts += 1
        self.total_attempts += 1
        labels = _clean_labels(allowed_emotions)
        labels_set = set(labels)

        def _fail(msg: str) -> dict[str, Any]:
            rem = self.close_retries_remaining()
            if rem <= 0:
                self.unclosed = True
            return {
                "ok": False,
                "status": "refused",
                "error_kind": "validation",
                "error": msg,
                "retry_allowed": rem > 0,
                "retries_remaining": rem,
                "expected_shape": (
                    "turn_close(closing_label=<slug from emotions.md>, closing_reason=<non-empty>, "
                    "note_reflective=<1-2 sentences>) — must be called ALONE after turn_open"
                ),
            }

        if batched_with_other_tools:
            return _fail("turn_close is terminal and cannot be called in the same batch as another tool")
        if not self.open_accepted:
            return _fail("call turn_open before calling turn_close")
        if self.close_accepted:
            return _fail("turn_close was already accepted in this turn")

        c_label = str(args.get("closing_label") or "").strip().lower()
        c_reason = " ".join(str(args.get("closing_reason") or "").split()).strip()
        n_refl = " ".join(str(args.get("note_reflective") or "").split()).strip()

        if not c_label or c_label not in labels_set:
            return _fail(
                f"closing_label {c_label!r} is not in allowed emotions.md labels ({', '.join(labels)})"
            )
        if not c_reason:
            return _fail("closing_reason must be non-empty")
        if not n_refl:
            return _fail("note_reflective must be non-empty")

        self.close_accepted = True
        self.closing_label = c_label
        self.closing_reason = c_reason
        self.note_reflective = n_refl
        return {
            "ok": True,
            "status": "accepted",
            "terminal": True,
            "closing_label": c_label,
        }

    def render_shadow_note(self) -> str:
        """Combine prospective note, compact claim verification line, and reflective note cleanly."""
        parts: list[str] = []
        if self.note_prospective and self.note_prospective.lower() not in _NONE_SENTINELS:
            parts.append(self.note_prospective)
        if self.claim_status in ("verified", "unverified") and self.claim_checked:
            ptr_bits: list[str] = []
            for p in self.claim_pointers:
                if p.get("kind") == "tool_call":
                    ptr_bits.append(f"call:{p.get('call')}")
                elif p.get("kind") == "block":
                    ptr_bits.append(f"block:{p.get('block_id')}")
                elif p.get("kind") == "runtime_clock":
                    ptr_bits.append("runtime_clock")
            ptr_str = ", ".join(ptr_bits)
            parts.append(f"claim [{self.claim_status}] ({ptr_str}): {self.claim_checked}")
        if self.note_reflective:
            parts.append(self.note_reflective)
        if not parts and self.note_prospective:
            parts.append(self.note_prospective)
        return "\n".join(parts).strip()
