"""Explicit truncation & omission receipts (Stage 1 Honesty Plumbing).

Design Invariants (Azoth & Morgana Stage 1 Requirements):
- **Visible in the resident's own turn (Azoth):** When anything is dropped, evicted,
  sliced, or character-trimmed before reaching the resident, a compact deterministic
  `<omission_receipt ... />` line is rendered directly into the resident's turn context
  or tool output — never hidden exclusively in a server log.
- **Counts and bounds ONLY — NEVER dropped text (Morgana):** Omission receipts record
  exact counts (`items_total`, `items_kept`, `items_omitted`, `fields_trimmed_count`),
  explicit bounds (`budget_chars`, `used_chars`, `max_items_bound`, `per_field_char_bound`,
  and allowlisted opaque metadata bounds such as turn IDs or UTC boundaries), and
  reason codes. They MUST NEVER contain excerpts, previews, or paraphrases of omitted
  or trimmed content.
- **Zero noise when unclipped:** When `items_omitted == 0 and fields_trimmed_count == 0`,
  `render_omission_line(...)` returns `""` so unclipped prompts stay byte-identical.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

ALLOWED_OMISSION_SURFACES: frozenset[str] = frozenset(
    {
        "home_turn",
        "discord_wake",
        "associative_search",
        "self_reflection",
        "door_recall",
    }
)

# Strictly allowlisted metadata-only bound keys. Any unknown key is dropped so
# accidental prose/content fields can never slip into an omission receipt.
ALLOWED_BOUND_KEYS: frozenset[str] = frozenset(
    {
        "first_omitted_id",
        "last_omitted_id",
        "earliest_omitted_utc",
        "latest_omitted_utc",
        "dropped_turns",
        "dropped_messages",
        "dropped_warm_messages",
        "recall_clipped_stm",
        "recall_clipped_ltm",
        "recall_clipped_mistakes",
        "omitted_by_limit",
        "omitted_by_char_budget",
        "omitted_denied_drafts",
        "omitted_flagged_changes",
        "omitted_suggestions",
        "omitted_dreams",
        "omitted_turns",
        "channels_clipped",
        "door_id",
        "withheld_not_allowlisted",
        "withheld_other_owner",
        "withheld_door_closed",
        "withheld_confidential",
        "capped_by_door_limit",
    }
)

_SAFE_TOKEN_RE = re.compile(r"[^a-zA-Z0-9_.:@T/+-]+")


def _clean_token(value: str, *, max_len: int = 48) -> str:
    cleaned = _SAFE_TOKEN_RE.sub("_", str(value or "").strip()).strip("_")
    return cleaned[:max_len]


def _sanitize_bounds(raw: dict[str, Any] | None) -> dict[str, int | str | bool]:
    if not isinstance(raw, dict):
        return {}
    out: dict[str, int | str | bool] = {}
    for k, v in raw.items():
        key = str(k or "").strip()
        if key not in ALLOWED_BOUND_KEYS or v is None:
            continue
        if isinstance(v, bool):
            out[key] = v
        elif isinstance(v, int):
            if v != 0:
                out[key] = v
        elif isinstance(v, str):
            tok = _clean_token(v, max_len=40)
            if tok:
                out[key] = tok
    return out


@dataclass(frozen=True)
class OmissionReceipt:
    """Counts-and-bounds-only receipt describing omitted or trimmed context."""

    surface: str
    items_total: int
    items_kept: int
    items_omitted: int
    fields_trimmed_count: int = 0
    budget_chars: int | None = None
    used_chars: int | None = None
    max_items_bound: int | None = None
    per_field_char_bound: int | None = None
    trimmed_reasons: tuple[str, ...] = ()
    provenance_preserved: bool = True
    bounds: dict[str, int | str | bool] = field(default_factory=dict)

    def __post_init__(self) -> None:
        surf = str(self.surface or "").strip()
        if surf not in ALLOWED_OMISSION_SURFACES:
            surf = _clean_token(surf, max_len=32) or "unknown"
        object.__setattr__(self, "surface", surf)
        total = max(0, int(self.items_total))
        kept = max(0, int(self.items_kept))
        omitted = max(0, int(self.items_omitted))
        if total < kept + omitted:
            total = kept + omitted
        object.__setattr__(self, "items_total", total)
        object.__setattr__(self, "items_kept", kept)
        object.__setattr__(self, "items_omitted", omitted)
        object.__setattr__(self, "fields_trimmed_count", max(0, int(self.fields_trimmed_count)))
        reasons = tuple(
            dict.fromkeys(
                tok
                for tok in (_clean_token(r, max_len=48) for r in (self.trimmed_reasons or ()))
                if tok
            )
        )
        object.__setattr__(self, "trimmed_reasons", reasons)
        object.__setattr__(self, "provenance_preserved", bool(self.provenance_preserved))
        object.__setattr__(self, "bounds", _sanitize_bounds(self.bounds))

    @property
    def has_omissions(self) -> bool:
        return self.items_omitted > 0 or self.fields_trimmed_count > 0

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "surface": self.surface,
            "has_omissions": self.has_omissions,
            "items_total": self.items_total,
            "items_kept": self.items_kept,
            "items_omitted": self.items_omitted,
            "fields_trimmed_count": self.fields_trimmed_count,
            "trimmed_reasons": list(self.trimmed_reasons),
            "provenance_preserved": self.provenance_preserved,
        }
        if self.budget_chars is not None:
            out["budget_chars"] = int(self.budget_chars)
        if self.used_chars is not None:
            out["used_chars"] = int(self.used_chars)
        if self.max_items_bound is not None:
            out["max_items_bound"] = int(self.max_items_bound)
        if self.per_field_char_bound is not None:
            out["per_field_char_bound"] = int(self.per_field_char_bound)
        if self.bounds:
            out["bounds"] = dict(self.bounds)
        return out


def render_omission_line(receipt: OmissionReceipt) -> str:
    """Render a deterministic, resident-visible single-line receipt, or '' when unclipped.

    Contains strictly counts, bounds, and reason codes — NEVER dropped text.
    """
    if not receipt.has_omissions:
        return ""
    attrs: list[str] = [
        f'surface="{receipt.surface}"',
        f'kept="{receipt.items_kept}/{receipt.items_total}"',
        f'omitted="{receipt.items_omitted}"',
    ]
    if receipt.fields_trimmed_count > 0:
        attrs.append(f'fields_trimmed="{receipt.fields_trimmed_count}"')
    if receipt.max_items_bound is not None:
        attrs.append(f'max_items="{int(receipt.max_items_bound)}"')
    if receipt.budget_chars is not None:
        attrs.append(f'budget_chars="{int(receipt.budget_chars)}"')
    if receipt.used_chars is not None:
        attrs.append(f'used_chars="{int(receipt.used_chars)}"')
    if receipt.per_field_char_bound is not None:
        attrs.append(f'per_field_char_bound="{int(receipt.per_field_char_bound)}"')
    if receipt.trimmed_reasons:
        attrs.append(f'reasons="{",".join(receipt.trimmed_reasons)}"')
    for k in sorted(receipt.bounds.keys()):
        v = receipt.bounds[k]
        val_str = "true" if v is True else ("false" if v is False else str(v))
        attrs.append(f'{k}="{val_str}"')
    attrs.append(
        f'provenance_preserved="{"true" if receipt.provenance_preserved else "false"}"'
    )
    return f"<omission_receipt {' '.join(attrs)} />"
