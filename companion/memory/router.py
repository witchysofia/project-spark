"""Retrieval router, cue-index matcher, and read-only Tier 2 / Tier 3 tools.

- `parse_cue_index()` / `route_phrase()`: maps casual, indirect human phrasing
  through `data/shelf/cue_index.md` to Tier 2 library block IDs.
- `load_block(block_id)`: read-only Tier 2 tool handler returning structured
  claims with inline corrections, or a clean structured not-found result.
- `search_archive(query)`: read-only Tier 3 tool searching `turns.sqlite`
  (opened strictly read-only with schema verification) and `data/archive/`
  without auto-injecting or mutating state.
"""

from __future__ import annotations

import datetime as dt
import re
import sqlite3
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.config import get_data_dir, load_companion_config
from companion.engine.clock import compute_record_age
from companion.guards.db import (
    TURNS_EXPECTED_TABLES,
    SchemaError,
    format_epoch_utc,
    get_session,
    get_session_turns_window,
    list_sessions_with_counts,
    open_turns_db,
    resolve_turn_speaker,
)
from companion.memory.library import (
    Claim,
    LibraryBlock,
    list_library_blocks,
    list_library_blocks_safe,
    load_library_block,
    normalize_block_id,
    render_block_for_context,
    resolve_library_dir,
)
from companion.memory.shelf import resolve_shelf_dir

_CUE_LINE_RE = re.compile(
    r"^\s*[-*]\s*`(?P<block_id>[a-z0-9][a-z0-9_./-]*)`\s*\|\s*(?P<summary>[^|]+?)\s*\|\s*cues:\s*(?P<cues>.+?)\s*$",
    re.IGNORECASE,
)

_TOKEN_RE = re.compile(r"[a-z0-9]+")

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a", "about", "all", "am", "an", "and", "any", "are", "as", "at",
        "be", "been", "but", "by", "can", "could", "did", "do", "does",
        "for", "from", "get", "got", "had", "has", "have", "he", "her",
        "here", "him", "his", "how", "i", "if", "in", "into", "is", "it",
        "its", "just", "like", "me", "more", "my", "no", "not", "now", "of",
        "on", "one", "or", "our", "out", "really", "say", "she", "so",
        "some", "still", "tell", "than", "that", "the", "their", "them",
        "then", "there", "these", "they", "thing", "things", "this", "those",
        "to", "too", "up", "us", "very", "was", "we", "were", "what", "when",
        "where", "which", "who", "why", "will", "with", "would", "you", "your",
    }
)


@dataclass(frozen=True)
class CueEntry:
    id: str
    summary: str
    cues: tuple[str, ...]
    source: str = "cue_index_md"  # "block_json" | "cue_index_md"


@dataclass(frozen=True)
class CueIndexLoadResult:
    """Explicit diagnostic result of resolving effective Tier 2 cue routing entries.

    Precedence per Tier 2 block (`sug_2995c3eb9716`):
    1. `block.cues` is non-empty -> authoritative from block JSON.
    2. `block.cues == ()` (explicit `"cues": []`) -> explicitly excluded from routing.
    3. `block.cues is None` -> falls back to `data/shelf/cue_index.md` if present.
    4. Neither present -> tracked in `unconfigured_blocks` so absence is measurable.
    """

    entries: tuple[CueEntry, ...]
    status: str = "ok"  # "ok" | "degraded" | "error"
    source: str = "none"  # "block_json" | "cue_index_md" | "mixed" | "none"
    total_blocks: int = 0
    routable_blocks: int = 0
    explicitly_disabled_blocks: tuple[str, ...] = ()
    unconfigured_blocks: tuple[str, ...] = ()
    unconfigured_empty_blocks: tuple[str, ...] = ()
    orphan_cue_ids: tuple[str, ...] = ()
    failed_blocks: tuple[str, ...] = ()
    cue_index_present: bool = False
    cue_index_parse_error: str = ""
    error: str = ""


@dataclass(frozen=True)
class RouteMatch:
    id: str
    score: float
    matched_cues: tuple[str, ...]
    summary: str
    block: LibraryBlock | None = None


@dataclass(frozen=True)
class CueAutoLoadItem:
    id: str
    matched_cues: tuple[str, ...]
    score: float
    loaded: bool
    summary: str
    block: LibraryBlock | None = None
    match_arm: str = "deterministic"  # "deterministic" | "semantic" | "both"
    semantic_cosine: float | None = None


def _ascii_fold(text: str) -> str:
    return unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")


def _normalize_text(text: str) -> str:
    tokens = _TOKEN_RE.findall(_ascii_fold(text).lower())
    return " ".join(tokens)


def _stem_token(tok: str) -> str:
    if len(tok) > 5 and tok.endswith("ing"):
        return tok[:-3]
    if len(tok) > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if len(tok) > 4 and tok.endswith("ed"):
        return tok[:-2]
    if len(tok) > 4 and tok.endswith("es"):
        return tok[:-2]
    if len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
        return tok[:-1]
    return tok


def _content_tokens(text: str) -> set[str]:
    return {
        _stem_token(t)
        for t in _TOKEN_RE.findall(_ascii_fold(text).lower())
        if t not in _STOPWORDS and len(t) > 1
    }


def parse_cue_index_text(text: str) -> list[CueEntry]:
    """Parse cue index lines of the form: `- `block_id` | summary | cues: a, b, c`."""
    entries: list[CueEntry] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        match = _CUE_LINE_RE.match(stripped)
        if not match:
            continue
        block_id = match.group("block_id").strip().lower()
        summary = match.group("summary").strip()
        cues = tuple(
            c.strip() for c in match.group("cues").split(",") if c.strip()
        )
        entries.append(CueEntry(id=block_id, summary=summary, cues=cues))
    return entries


def load_cue_index(*, shelf_dir: str | Path | None = None) -> list[CueEntry]:
    cue_path = resolve_shelf_dir(shelf_dir) / "cue_index.md"
    if not cue_path.is_file():
        return []
    return parse_cue_index_text(cue_path.read_text(encoding="utf-8"))


def load_effective_cue_entries(
    *,
    shelf_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
) -> CueIndexLoadResult:
    """Resolve effective cue routing entries from per-block JSON `cues` + `cue_index.md` fallback.

    Fails closed diagnostically (`status='error'` / `'degraded'`) instead of returning a silent
    empty list when `cue_index.md` is missing or unparseable and blocks lack JSON `cues`.
    """
    cue_path = resolve_shelf_dir(shelf_dir) / "cue_index.md"
    cue_index_present = cue_path.is_file()
    cue_index_parse_error = ""
    md_entries: list[CueEntry] = []
    if cue_index_present:
        try:
            raw_md = cue_path.read_text(encoding="utf-8")
            if not raw_md.strip():
                cue_index_parse_error = f"{cue_path.name} is empty (0 non-whitespace bytes)"
            else:
                md_entries = parse_cue_index_text(raw_md)
                if not md_entries:
                    cue_index_parse_error = (
                        f"{cue_path.name} parsed 0 valid cue entries (check bullet syntax)"
                    )
        except OSError as exc:
            cue_index_parse_error = f"failed reading {cue_path.name}: {exc}"

    md_by_id: dict[str, CueEntry] = {e.id: e for e in md_entries}

    # Inspect disk Tier 2 blocks only when library_dir is explicitly provided or exists on disk.
    disk_blocks: list[LibraryBlock] = []
    failed_block_ids: list[str] = []
    lib_dir_path = resolve_library_dir(library_dir)
    if lib_dir_path.is_dir():
        disk_blocks, failed_info = list_library_blocks_safe(
            library_dir=lib_dir_path,
            include_people=True,
        )
        failed_block_ids = [str(fb.get("block_id") or "") for fb in failed_info if fb.get("block_id")]

    blocks_by_id: dict[str, LibraryBlock] = {b.id: b for b in disk_blocks}
    effective: list[CueEntry] = []
    disabled_ids: list[str] = []
    unconfigured_ids: list[str] = []
    unconfigured_empty_ids: list[str] = []
    used_json = False
    used_md = False

    # 1. Resolve every disk block using strict 3-state semantics.
    #    An empty stub (`0` active claims) carrying `"cues": []` has nothing to disable and
    #    counts as `unconfigured_empty` rather than `disabled` (leaving its file untouched).
    for blk in disk_blocks:
        has_active = any(c.status == "active" for c in blk.claims)
        if blk.cues is not None:
            if len(blk.cues) == 0:
                if has_active:
                    disabled_ids.append(blk.id)
                else:
                    unconfigured_empty_ids.append(blk.id)
            else:
                used_json = True
                effective.append(
                    CueEntry(
                        id=blk.id,
                        summary=blk.summary,
                        cues=blk.cues,
                        source="block_json",
                    )
                )
        elif blk.id in md_by_id:
            used_md = True
            md_e = md_by_id[blk.id]
            effective.append(
                CueEntry(
                    id=blk.id,
                    summary=blk.summary or md_e.summary,
                    cues=md_e.cues,
                    source="cue_index_md",
                )
            )
        else:
            if has_active:
                unconfigured_ids.append(blk.id)
            else:
                unconfigured_empty_ids.append(blk.id)

    # 2. Preserve cue_index.md entries whose target isn't in `blocks_by_id` (tracks orphans when
    #    a live library exists, and preserves pure cue_index.md routing when no library_dir exists).
    orphan_ids: list[str] = []
    seen_eff_ids = {e.id for e in effective} | set(disabled_ids) | set(unconfigured_empty_ids)
    for md_e in md_entries:
        if md_e.id in seen_eff_ids:
            continue
        if blocks_by_id:
            orphan_ids.append(md_e.id)
        used_md = True
        effective.append(md_e)

    if used_json and used_md:
        source = "mixed"
    elif used_json:
        source = "block_json"
    elif used_md:
        source = "cue_index_md"
    else:
        source = "none"

    routable_count = sum(1 for e in effective if e.id in blocks_by_id) if blocks_by_id else len(effective)
    active_total_blocks = (
        max(
            routable_count,
            len(blocks_by_id) - len(unconfigured_empty_ids) - len(disabled_ids),
        )
        if blocks_by_id
        else len(effective)
    )

    status = "ok"
    error_msg = ""
    if not effective:
        if blocks_by_id and len(disabled_ids) == len(blocks_by_id):
            status = "ok"
        elif cue_index_parse_error:
            status = "error"
            error_msg = f"cue routing unavailable: {cue_index_parse_error} and 0 blocks declare JSON cues"
        elif not cue_index_present:
            status = "error"
            error_msg = "cue routing unavailable: cue_index.md missing and 0 blocks declare JSON cues"
        elif blocks_by_id and (len(disabled_ids) + len(unconfigured_empty_ids)) == len(blocks_by_id):
            status = "ok"
        else:
            status = "error"
            error_msg = "cue routing unavailable: 0 routable entries found"
    elif cue_index_parse_error and unconfigured_ids:
        status = "degraded"
        error_msg = (
            f"{cue_index_parse_error}; {len(unconfigured_ids)} block(s) unconfigured: "
            + ", ".join(unconfigured_ids[:8])
        )
    elif failed_block_ids:
        status = "degraded"
        error_msg = f"{len(failed_block_ids)} unreadable library block(s): {', '.join(failed_block_ids[:6])}"
    elif unconfigured_ids:
        status = "degraded"
        error_msg = f"{len(unconfigured_ids)} active block(s) have no cues configured"

    return CueIndexLoadResult(
        entries=tuple(effective),
        status=status,
        source=source,
        total_blocks=active_total_blocks,
        routable_blocks=routable_count,
        explicitly_disabled_blocks=tuple(sorted(disabled_ids)),
        unconfigured_blocks=tuple(sorted(unconfigured_ids)),
        unconfigured_empty_blocks=tuple(sorted(unconfigured_empty_ids)),
        orphan_cue_ids=tuple(sorted(orphan_ids)),
        failed_blocks=tuple(sorted(failed_block_ids)),
        cue_index_present=cue_index_present,
        cue_index_parse_error=cue_index_parse_error,
        error=error_msg,
    )


def route_phrase(
    phrase: str,
    *,
    entries: list[CueEntry] | tuple[CueEntry, ...] | None = None,
    shelf_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    min_score: float = 1.0,
) -> RouteMatch | None:
    """Route a casual human phrase to the best matching Tier 2 library block ID."""
    if not phrase or not phrase.strip():
        return None

    cue_entries = (
        entries
        if entries is not None
        else load_effective_cue_entries(shelf_dir=shelf_dir, library_dir=library_dir).entries
    )
    if not cue_entries:
        return None

    norm_phrase = _normalize_text(phrase)
    phrase_tokens = _content_tokens(phrase)

    best_entry: CueEntry | None = None
    best_score = 0.0
    best_matched: list[str] = []

    for entry in cue_entries:
        score = 0.0
        matched: list[str] = []

        for cue in entry.cues:
            norm_cue = _normalize_text(cue)
            if not norm_cue:
                continue
            # 1. Exact whole-phrase boundary match inside normalized input
            if re.search(rf"(?:^|\s){re.escape(norm_cue)}(?:\s|$)", norm_phrase):
                cue_word_count = len(norm_cue.split())
                score += 4.0 + 1.5 * cue_word_count
                matched.append(cue)
                continue

            # 2. Content-token overlap against individual cue phrase
            cue_tokens = _content_tokens(cue)
            if cue_tokens and phrase_tokens:
                overlap = cue_tokens & phrase_tokens
                if overlap:
                    ratio = len(overlap) / len(cue_tokens)
                    if ratio == 1.0:
                        score += 3.0 + len(overlap)
                        matched.append(cue)
                    elif len(overlap) >= 2 or (len(cue_tokens) == 1 and ratio == 1.0):
                        score += 2.0 * ratio + 0.5 * len(overlap)
                        matched.append(cue)
                    elif ratio >= 0.5:
                        score += 1.0 * ratio
                        matched.append(cue)

        # 3. Low-weight summary token overlap as gentle fallback / tie-breaker
        summary_tokens = _content_tokens(entry.summary)
        summary_overlap = summary_tokens & phrase_tokens
        if summary_overlap:
            score += 0.35 * len(summary_overlap)

        # 4. Exact block_id token mention
        if _stem_token(entry.id) in phrase_tokens:
            score += 0.75

        if score > best_score:
            best_score = score
            best_entry = entry
            best_matched = matched

    if best_entry is None or best_score < min_score:
        return None

    block = load_library_block(best_entry.id, library_dir=library_dir)
    return RouteMatch(
        id=best_entry.id,
        score=best_score,
        matched_cues=tuple(dict.fromkeys(best_matched)),
        summary=best_entry.summary,
        block=block,
    )


def _filter_block_claims(
    block: LibraryBlock,
    allowed_claim_filter: Callable[[str, Claim], bool] | None,
) -> LibraryBlock:
    if allowed_claim_filter is None:
        return block
    filtered_claims = tuple(
        c for c in block.claims if allowed_claim_filter(block.id, c)
    )
    if len(filtered_claims) == len(block.claims):
        return block
    return LibraryBlock(
        id=block.id,
        summary=block.summary,
        cross_links=block.cross_links,
        claims=filtered_claims,
        path=block.path,
        entry_schema=block.entry_schema,
        rules=block.rules,
        cues=block.cues,
    )


def match_cue_blocks(
    phrase: str,
    *,
    entries: list[CueEntry] | tuple[CueEntry, ...] | None = None,
    cue_load_result: CueIndexLoadResult | None = None,
    shelf_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    allowed_block_filter: Callable[[str], bool] | None = None,
    allowed_claim_filter: Callable[[str, Claim], bool] | None = None,
    max_auto_load: int = 2,
) -> list[CueAutoLoadItem]:
    """Deterministically match explicit cues in a user message against per-block JSON `cues` + `cue_index.md`.

    Matches use exact normalized phrase boundaries (plus full stemmed matching
    for cues composed strictly of content words, so stopword phrases like
    'my work' never false-trigger on 'work'). Top `max_auto_load` matching
    blocks are marked `loaded=True` with their `LibraryBlock` attached; any
    remaining matched blocks are marked `loaded=False` so the model can choose
    to fetch them via `load_block`.
    """
    if not phrase or not phrase.strip():
        return []

    if entries is not None:
        cue_entries = entries
    elif cue_load_result is not None:
        cue_entries = cue_load_result.entries
    else:
        cue_entries = load_effective_cue_entries(
            shelf_dir=shelf_dir,
            library_dir=library_dir,
        ).entries
    if not cue_entries:
        return []

    norm_phrase = _normalize_text(phrase)
    if not norm_phrase:
        return []
    phrase_tokens = _content_tokens(phrase)
    cap = max(0, int(max_auto_load))

    candidates: list[tuple[CueEntry, float, tuple[str, ...], int, int]] = []
    for idx, entry in enumerate(cue_entries):
        if allowed_block_filter is not None and not allowed_block_filter(entry.id):
            continue

        score = 0.0
        matched: list[str] = []
        earliest_pos = len(norm_phrase) + 1

        for cue in entry.cues:
            norm_cue = _normalize_text(cue)
            if not norm_cue:
                continue

            exact_match = re.search(
                rf"(?:^|\s)({re.escape(norm_cue)})(?:\s|$)",
                norm_phrase,
            )
            if exact_match is not None:
                cue_word_count = len(norm_cue.split())
                score += 4.0 + 1.5 * cue_word_count
                matched.append(cue)
                earliest_pos = min(earliest_pos, exact_match.start(1))
                continue

            raw_cue_words = norm_cue.split()
            if (
                raw_cue_words
                and phrase_tokens
                and all(w not in _STOPWORDS and len(w) > 1 for w in raw_cue_words)
            ):
                stemmed_cue = {_stem_token(w) for w in raw_cue_words}
                if stemmed_cue <= phrase_tokens:
                    score += 3.0 + len(stemmed_cue)
                    matched.append(cue)
                    for tok_m in _TOKEN_RE.finditer(norm_phrase):
                        if _stem_token(tok_m.group(0)) in stemmed_cue:
                            earliest_pos = min(earliest_pos, tok_m.start())
                            break

        if matched:
            deduped = tuple(dict.fromkeys(matched))
            candidates.append((entry, score, deduped, earliest_pos, idx))

    if not candidates:
        return []

    candidates.sort(key=lambda item: (-item[1], item[3], item[4]))

    results: list[CueAutoLoadItem] = []
    loaded_count = 0
    for entry, score, matched_cues, _pos, _idx in candidates:
        block = load_library_block(entry.id, library_dir=library_dir)
        if block is None:
            continue
        block = _filter_block_claims(block, allowed_claim_filter)
        if loaded_count < cap:
            loaded_count += 1
            results.append(
                CueAutoLoadItem(
                    id=entry.id,
                    matched_cues=matched_cues,
                    score=score,
                    loaded=True,
                    summary=entry.summary,
                    block=block,
                )
            )
        else:
            results.append(
                CueAutoLoadItem(
                    id=entry.id,
                    matched_cues=matched_cues,
                    score=score,
                    loaded=False,
                    summary=entry.summary,
                    block=None,
                )
            )
    return results


def _clip_cue_summary(summary: str, *, max_chars: int = 120) -> str:
    """Normalize whitespace and ellipsize a cue summary without ever touching cue lists."""
    clean = " ".join(str(summary or "").split())
    if not clean or len(clean) <= max_chars:
        return clean
    return clean[: max(1, max_chars - 1)].rstrip() + "…"


def merge_semantic_cue_hints(
    deterministic_items: Sequence[CueAutoLoadItem],
    *,
    query_vector: Sequence[float],
    vectors_db_path: str | Path | None,
    cue_load_result: CueIndexLoadResult,
    speaker_username: str,
    is_primary: bool = True,
    allowed_block_filter: Callable[[str], bool] | None = None,
    min_cosine: float = 0.63,
    max_hints: int = 2,
    logs_dir: str | Path | None = None,
    telemetry_out: dict[str, Any] | None = None,
) -> list[CueAutoLoadItem]:
    """Combine deterministic cue matches with zero-extra-call semantic cue hints.

    Reuses the turn's existing multilingual query vector against cached `kind='cue_descriptor'`
    rows in `memory_vectors.sqlite` (opened strictly read-only):
    - Deterministic items that ALSO pass `min_cosine` are annotated with `match_arm='both'`.
    - Additional blocks above `min_cosine` (up to `max_hints`) are appended strictly as
      `loaded=False` (`NOT LOADED`) hints with `match_arm='semantic'` so they never
      auto-load noise or eat full block tokens uninvited.
    """
    base_items = list(deterministic_items)
    if telemetry_out is not None:
        telemetry_out.setdefault("sem_invoked", False)
        telemetry_out.setdefault("sem_scored", 0)
        telemetry_out.setdefault("sem_top_block", "")
        telemetry_out.setdefault("sem_top_cosine", None)
        telemetry_out.setdefault("sem_bail_reason", "")
    if not query_vector:
        if telemetry_out is not None:
            telemetry_out["sem_bail_reason"] = "empty_query_vector"
        return base_items
    if vectors_db_path is None:
        if telemetry_out is not None:
            telemetry_out["sem_bail_reason"] = "no_vectors_db_path"
        return base_items
    vpath = Path(vectors_db_path)
    if not vpath.is_file():
        if telemetry_out is not None:
            telemetry_out["sem_bail_reason"] = "vectors_db_missing"
        return base_items

    routable_by_id: dict[str, CueEntry] = {
        e.id: e for e in cue_load_result.entries if e.cues
    }
    disabled_set = set(cue_load_result.explicitly_disabled_blocks)
    if not routable_by_id:
        if telemetry_out is not None:
            telemetry_out["sem_bail_reason"] = "no_routable_entries"
        return base_items

    try:
        from companion.memory.vector_store import open_vectors_db, query_visible_ltm

        vcon = open_vectors_db(vpath, readonly=True)
        try:
            scored_rows = query_visible_ltm(
                vcon,
                query_vector=query_vector,
                viewer_username=speaker_username,
                is_primary=is_primary,
                kinds=("cue_descriptor",),
                min_cosine=0.0,
                limit=max(32, len(routable_by_id) + 8),
                logs_dir=logs_dir,
            )
        finally:
            vcon.close()
    except Exception:
        if telemetry_out is not None:
            telemetry_out["sem_bail_reason"] = "query_error"
        return base_items

    if not scored_rows:
        if telemetry_out is not None:
            telemetry_out["sem_invoked"] = True
            telemetry_out["sem_scored"] = 0
            telemetry_out["sem_bail_reason"] = "no_cue_descriptors"
        return base_items

    top_bid = ""
    top_cos: float | None = None
    scored_visible = 0
    sem_scores_by_block: dict[str, float] = {}
    for row in scored_rows:
        bid = str(row.get("source_block_id") or "").strip().lower()
        if not bid or bid in disabled_set or bid not in routable_by_id:
            continue
        if allowed_block_filter is not None and not allowed_block_filter(bid):
            continue
        cos = float(row.get("cosine") or 0.0)
        scored_visible += 1
        if top_cos is None or cos > top_cos:
            top_cos = cos
            top_bid = bid
        if cos < float(min_cosine):
            continue
        if bid not in sem_scores_by_block or cos > sem_scores_by_block[bid]:
            sem_scores_by_block[bid] = cos

    if telemetry_out is not None:
        telemetry_out["sem_invoked"] = True
        telemetry_out["sem_scored"] = scored_visible
        telemetry_out["sem_top_block"] = top_bid
        telemetry_out["sem_top_cosine"] = round(top_cos, 3) if top_cos is not None else None

    if not sem_scores_by_block:
        return base_items

    out: list[CueAutoLoadItem] = []
    seen_ids: set[str] = set()
    for item in base_items:
        bid = item.id.strip().lower()
        seen_ids.add(bid)
        if bid in sem_scores_by_block:
            out.append(
                CueAutoLoadItem(
                    id=item.id,
                    matched_cues=item.matched_cues,
                    score=item.score,
                    loaded=item.loaded,
                    summary=item.summary,
                    block=item.block,
                    match_arm="both",
                    semantic_cosine=round(sem_scores_by_block[bid], 3),
                )
            )
        else:
            out.append(item)

    hint_cap = max(0, int(max_hints))
    if hint_cap > 0:
        new_candidates = sorted(
            (
                (bid, cos)
                for bid, cos in sem_scores_by_block.items()
                if bid not in seen_ids
            ),
            key=lambda kv: (-kv[1], kv[0]),
        )
        for bid, cos in new_candidates[:hint_cap]:
            entry = routable_by_id[bid]
            out.append(
                CueAutoLoadItem(
                    id=entry.id,
                    matched_cues=(),
                    score=cos,
                    loaded=False,
                    summary=entry.summary,
                    block=None,
                    match_arm="semantic",
                    semantic_cosine=round(cos, 3),
                )
            )

    return out


def render_cue_matches_block(
    items: list[CueAutoLoadItem],
    *,
    max_auto_load: int = 2,
    summary_max_chars: int = 120,
) -> str:
    """Format deterministic cue matches and semantic cue hints with explicit arm provenance."""
    if not items:
        return ""

    has_semantic = any(item.match_arm in ("semantic", "both") for item in items)
    if has_semantic:
        lines = [
            "\n\n=== MATCHED CUES (DETERMINISTIC + SEMANTIC HINTS) ===",
            f"Tier 2 cue matches for the latest user message (deterministic auto-load cap: {max(0, int(max_auto_load))} per turn; semantic cue hits surface as NOT LOADED hints only).",
            "Blocks marked LOADED are already provided below; blocks marked NOT LOADED were capped or matched semantically—use `load_block` to get them if you want.",
        ]
    else:
        lines = [
            "\n\n=== MATCHED CUES (DETERMINISTIC) ===",
            f"Deterministic Tier 2 cue matches for the latest user message (auto-load cap: {max(0, int(max_auto_load))} per turn).",
            "Blocks marked LOADED are already provided below; blocks marked NOT LOADED were capped—use `load_block` to get them if you want.",
        ]

    for item in items:
        cues_label = ", ".join(item.matched_cues)
        clipped_summary = _clip_cue_summary(item.summary, max_chars=summary_max_chars)
        summary_part = f" | {clipped_summary}" if clipped_summary else ""
        if item.match_arm == "semantic":
            cos_part = f" (cos={item.semantic_cosine:.2f})" if item.semantic_cosine is not None else ""
            header_meta = f"via: semantic{cos_part}"
        elif item.match_arm == "both":
            cos_part = f" (cos={item.semantic_cosine:.2f})" if item.semantic_cosine is not None else ""
            header_meta = f"matched: {cues_label} | via: both{cos_part}"
        else:
            header_meta = f"matched: {cues_label}"

        if item.loaded and item.block is not None:
            lines.append("")
            lines.append(f"[CUE: {item.id} | {header_meta}] LOADED{summary_part}")
            lines.append(render_block_for_context(item.block))
        else:
            lines.append("")
            lines.append(
                f'[CUE: {item.id} | {header_meta}] NOT LOADED{summary_part} — use `load_block("{item.id}")` to get it if you want.'
            )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Read-only Tier 2 and Tier 3 tool handlers
# ---------------------------------------------------------------------------


def load_block(
    block_id: str,
    *,
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    query: str = "",
    allowed_block_filter: Callable[[str], bool] | None = None,
    allowed_claim_filter: Callable[[str, Claim], bool] | None = None,
) -> dict[str, Any]:
    """Read-only Tier 2 tool: load a library block or `people/<username>/archive` (with optional keyword `query`)."""
    from companion.memory.people import parse_person_archive_block_id, read_person_archive

    arch_user = parse_person_archive_block_id(block_id)
    if arch_user is not None:
        arch_block_id = f"people/{arch_user}/archive"
        person_scope_id = f"people/{arch_user}"
        if allowed_block_filter is not None and not allowed_block_filter(person_scope_id):
            available = [
                b.id
                for b in list_library_blocks(library_dir=library_dir)
                if allowed_block_filter(b.id)
            ]
            return {
                "found": False,
                "block_id": arch_block_id,
                "error": f"library block {block_id!r} is not accessible in this session",
                "available_blocks": available,
            }
        return read_person_archive(
            arch_user,
            query=query,
            archive_dir=archive_dir,
            library_dir=library_dir,
        )

    norm_id = normalize_block_id(block_id)
    check_id = norm_id if norm_id is not None else block_id
    if allowed_block_filter is not None and not allowed_block_filter(check_id):
        available = [
            b.id
            for b in list_library_blocks(library_dir=library_dir)
            if allowed_block_filter(b.id)
        ]
        return {
            "found": False,
            "block_id": check_id,
            "error": f"library block {block_id!r} is not accessible in this session",
            "available_blocks": available,
        }
    block = load_library_block(check_id, library_dir=library_dir)
    if block is None:
        available = [
            b.id
            for b in list_library_blocks(library_dir=library_dir)
            if allowed_block_filter is None or allowed_block_filter(b.id)
        ]
        return {
            "found": False,
            "block_id": block_id,
            "error": f"library block {block_id!r} not found",
            "available_blocks": available,
        }
    block = _filter_block_claims(block, allowed_claim_filter)
    out: dict[str, Any] = {
        "found": True,
        "block_id": block.id,
        "entry_schema": block.entry_schema,
        "summary": block.summary,
        "cross_links": list(block.cross_links),
        "claims": [c.to_dict() for c in block.claims],
        "rendered": render_block_for_context(block),
    }
    if block.rules:
        out["rules"] = list(block.rules)
    return out


def _excerpt(text: str, query_lower: str, radius: int = 120) -> str:
    idx = text.lower().find(query_lower)
    if idx < 0:
        # Fall back to the first matching token offset for multi-word queries.
        tokens = _TOKEN_RE.findall(_ascii_fold(query_lower))
        lower_folded = _ascii_fold(text).lower()
        for tok in tokens:
            pos = lower_folded.find(tok)
            if pos >= 0:
                idx = pos
                break
    if idx < 0:
        return text[: radius * 2].strip()
    start = max(0, idx - radius)
    end = min(len(text), idx + len(query_lower) + radius)
    prefix = "..." if start > 0 else ""
    suffix = "..." if end < len(text) else ""
    return f"{prefix}{text[start:end].strip()}{suffix}"


def _match_rank(haystack: str, q_lower: str, query_tokens: list[str]) -> int:
    """Return 2 for exact phrase match, 1 for all-tokens match (accent-folded), 0 otherwise."""
    if not haystack:
        return 0
    if q_lower in haystack.lower():
        return 2
    folded_q = _ascii_fold(q_lower)
    folded_hay = _ascii_fold(haystack).lower()
    if folded_q and folded_q in folded_hay:
        return 2
    if len(query_tokens) >= 2:
        if all(tok in folded_hay for tok in query_tokens):
            return 1
    return 0


def _safe_names() -> tuple[str, str, str]:
    try:
        cfg = load_companion_config()
        return cfg.name, cfg.primary_username, cfg.primary_display_name
    except Exception:
        return "Azoth", "sofia", "Sofia"


def search_archive(
    query: str,
    *,
    turns_db_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
    limit: int = 10,
    owner_username: str | None = None,
    include_archive_files: bool = True,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Read-only Tier 3 archive search across `turns.sqlite` and `data/archive/`.

    Supports exact phrase matching (ranked first) AND multi-word all-tokens
    matching with accent folding. Labels every matched turn with its actual
    `speaker` (resident name, host name, or `@guest`) and `timestamp_utc` rather than
    raw API role strings. Never creates or mutates SQLite files or archive files.
    """
    eff_limit = max(1, int(limit or 10))
    cleaned = (query or "").strip()
    if not cleaned:
        return {
            "query": cleaned,
            "matches": [],
            "total": 0,
            "total_matches": 0,
            "returned_matches": 0,
            "hidden_matches": 0,
            "truncated": False,
            "cap_reason": "",
            "exact_phrase_matches": 0,
            "token_fallback_matches": 0,
            "fallback_used": False,
            "search_status": "empty_query",
            "turns_db_searched": False,
            "turns_scored": 0,
            "archive_files_searched": 0,
            "query_tokens": [],
        }

    q_lower = cleaned.lower()
    query_tokens = [
        t for t in _TOKEN_RE.findall(_ascii_fold(q_lower))
        if len(t) > 1 and t not in _STOPWORDS
    ] or _TOKEN_RE.findall(_ascii_fold(q_lower))

    ref_now = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    comp_name, prim_user, prim_display = _safe_names()
    ranked_matches: list[tuple[int, float, dict[str, Any]]] = []
    turns_db_searched = False
    turns_scored = 0
    archive_files_searched = 0

    # 1. Read-only search in turns.sqlite (only if it already exists)
    db_path = (
        Path(turns_db_path)
        if turns_db_path is not None
        else get_data_dir() / "db" / "turns.sqlite"
    )
    if db_path.is_file():
        uri = f"file:{db_path.resolve().as_posix()}?mode=ro"
        con = sqlite3.connect(uri, uri=True)
        con.row_factory = sqlite3.Row
        try:
            present = {
                r[0]
                for r in con.execute(
                    "SELECT name FROM sqlite_master "
                    "WHERE type='table' AND name NOT LIKE 'sqlite_%'"
                ).fetchall()
            }
            extra = present - TURNS_EXPECTED_TABLES
            if extra:
                raise SchemaError(
                    f"refusing read-only search on {db_path.name}: unexpected tables {sorted(extra)}"
                )
            if "turns" in present:
                turns_db_searched = True
                turn_cols = {
                    str(c["name"])
                    for c in con.execute("PRAGMA table_info(turns)").fetchall()
                }
                has_speaker_col = "speaker" in turn_cols
                has_iso_col = "created_at_utc" in turn_cols
                has_sessions = "sessions" in present
                sess_cols = (
                    {
                        str(c["name"])
                        for c in con.execute("PRAGMA table_info(sessions)").fetchall()
                    }
                    if has_sessions
                    else set()
                )
                sel_speaker = "t.speaker" if has_speaker_col else "'' AS speaker"
                sel_iso = "t.created_at_utc" if has_iso_col else "'' AS created_at_utc"
                sel_sk = "t.silence_kind" if "silence_kind" in turn_cols else "'' AS silence_kind"
                sel_sr = "t.silence_reason" if "silence_reason" in turn_cols else "'' AS silence_reason"

                if owner_username is not None and has_sessions:
                    if "owner_username" in sess_cols:
                        rows = con.execute(
                            f"SELECT t.turn_id, t.session_id, t.role, t.status, {sel_speaker}, {sel_iso}, "
                            f"       t.content, t.shadow_note, {sel_sk}, {sel_sr}, t.started_at, s.owner_username "
                            "FROM turns t "
                            "JOIN sessions s ON t.session_id = s.session_id "
                            "WHERE s.owner_username = ? AND t.status IN ('done', 'read_no_reply') "
                            "ORDER BY t.started_at DESC",
                            (owner_username.strip().lower(),),
                        ).fetchall()
                    else:
                        rows = []
                elif has_sessions and "owner_username" in sess_cols:
                    rows = con.execute(
                        f"SELECT t.turn_id, t.session_id, t.role, t.status, {sel_speaker}, {sel_iso}, "
                        f"       t.content, t.shadow_note, {sel_sk}, {sel_sr}, t.started_at, s.owner_username "
                        "FROM turns t "
                        "LEFT JOIN sessions s ON t.session_id = s.session_id "
                        "WHERE t.status IN ('done', 'read_no_reply') ORDER BY t.started_at DESC"
                    ).fetchall()
                else:
                    rows = con.execute(
                        f"SELECT turn_id, session_id, role, status, {sel_speaker}, {sel_iso}, "
                        f"       content, shadow_note, {sel_sk}, {sel_sr}, started_at, '' AS owner_username "
                        "FROM turns WHERE status IN ('done', 'read_no_reply') ORDER BY started_at DESC"
                    ).fetchall()

                from companion.guards.db import format_silence_turn_summary

                for row in rows:
                    turns_scored += 1
                    row_dict = dict(row)
                    is_silent_row = str(row_dict.get("status") or "") == "read_no_reply"
                    base_body = (
                        format_silence_turn_summary(row_dict)
                        if is_silent_row
                        else str(row_dict.get("content") or "")
                    )
                    haystack = "\n".join(
                        part
                        for part in (
                            base_body,
                            str(row_dict.get("shadow_note") or ""),
                            str(row_dict.get("silence_kind") or ""),
                            str(row_dict.get("silence_reason") or ""),
                        )
                        if part
                    )
                    rank = _match_rank(haystack, q_lower, query_tokens)
                    if rank > 0:
                        spk = (row_dict.get("speaker") or "").strip() or resolve_turn_speaker(
                            row_dict["role"],
                            owner_username=row_dict.get("owner_username") or "",
                            companion_name=comp_name,
                            primary_username=prim_user,
                            primary_display_name=prim_display,
                        )
                        ts_val = float(row_dict.get("started_at") or 0.0)
                        ts_iso = (row_dict.get("created_at_utc") or "").strip() or format_epoch_utc(ts_val)
                        match_item: dict[str, Any] = {
                            "source": "turns",
                            "haystack": "turn",
                            "match_type": "exact_phrase" if rank == 2 else "token_fallback",
                            "ref": f"session:{row_dict['session_id']}/turn:{row_dict['turn_id']}",
                            "session_id": row_dict["session_id"],
                            "turn_id": row_dict["turn_id"],
                            "speaker": spk,
                            "timestamp": ts_val,
                            "timestamp_utc": ts_iso,
                            "excerpt": _excerpt(
                                f"{base_body} {row_dict.get('shadow_note') or ''}".strip()
                                if is_silent_row
                                else (row_dict.get("content") or row_dict.get("shadow_note") or ""),
                                q_lower,
                            ),
                        }
                        if is_silent_row:
                            match_item["status"] = "read_no_reply"
                            match_item["silence_kind"] = str(row_dict.get("silence_kind") or "")
                            match_item["silence_reason"] = str(row_dict.get("silence_reason") or "")
                        rec_age = compute_record_age(ts_iso or ts_val, now_utc=ref_now)
                        if rec_age is not None:
                            match_item["age"], match_item["age_hours"] = rec_age
                        ranked_matches.append((rank, ts_val, match_item))
        finally:
            con.close()

    # 2. Read-only search in data/archive/ files (skipped for isolated guest sessions)
    arch_dir = (
        Path(archive_dir)
        if archive_dir is not None
        else get_data_dir() / "archive"
    )
    if include_archive_files and arch_dir.is_dir():
        for file_path in sorted(arch_dir.rglob("*")):
            if not file_path.is_file() or file_path.name == ".gitkeep":
                continue
            try:
                text = file_path.read_text(encoding="utf-8", errors="ignore")
            except OSError:
                continue
            archive_files_searched += 1
            rank = _match_rank(text, q_lower, query_tokens)
            if rank > 0:
                rel = file_path.relative_to(arch_dir).as_posix()
                mtime = file_path.stat().st_mtime
                arch_ts_iso = format_epoch_utc(mtime)
                arch_item: dict[str, Any] = {
                    "source": "archive",
                    "haystack": "file",
                    "match_type": "exact_phrase" if rank == 2 else "token_fallback",
                    "ref": rel,
                    "speaker": "archive",
                    "timestamp": mtime,
                    "timestamp_utc": arch_ts_iso,
                    "excerpt": _excerpt(text, q_lower),
                }
                arch_age = compute_record_age(arch_ts_iso, now_utc=ref_now)
                if arch_age is not None:
                    arch_item["age"], arch_item["age_hours"] = arch_age
                ranked_matches.append((rank, mtime, arch_item))

    # Sort exact-phrase matches first, then newest first.
    ranked_matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
    total_matches = len(ranked_matches)
    exact_phrase_matches = sum(1 for item in ranked_matches if item[0] == 2)
    token_fallback_matches = sum(1 for item in ranked_matches if item[0] == 1)
    fallback_used = token_fallback_matches > 0
    final_matches = [m[2] for m in ranked_matches[:eff_limit]]
    returned_matches = len(final_matches)
    hidden_matches = max(0, total_matches - returned_matches)
    truncated = hidden_matches > 0
    if total_matches > 0:
        search_status = "ok"
    elif not turns_db_searched and archive_files_searched == 0:
        search_status = "db_absent"
    else:
        search_status = "zero_matches"
    return {
        "query": cleaned,
        "matches": final_matches,
        "total": returned_matches,
        "total_matches": total_matches,
        "returned_matches": returned_matches,
        "hidden_matches": hidden_matches,
        "truncated": truncated,
        "cap_reason": "limit_cap" if truncated else "",
        "exact_phrase_matches": exact_phrase_matches,
        "token_fallback_matches": token_fallback_matches,
        "fallback_used": fallback_used,
        "search_status": search_status,
        "turns_db_searched": turns_db_searched,
        "turns_scored": turns_scored,
        "archive_files_searched": archive_files_searched,
        "query_tokens": list(query_tokens),
    }


# ---------------------------------------------------------------------------
# Cross-session read-only continuity tools (`list_sessions`, `read_session_turns`)
# ---------------------------------------------------------------------------


def list_sessions_for_tool(
    *,
    turns_db_path: str | Path | None = None,
    owner_username: str | None = None,
    limit: int = 10,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Read-only tool: list recent sessions with titles, turn counts, and UTC timestamps."""
    db_path = (
        Path(turns_db_path)
        if turns_db_path is not None
        else get_data_dir() / "db" / "turns.sqlite"
    )
    if not db_path.is_file():
        return {"sessions": [], "count": 0}
    cap = max(1, min(30, int(limit)))
    con = open_turns_db(db_path)
    try:
        rows = list_sessions_with_counts(con, owner_username=owner_username, limit=cap)
    finally:
        con.close()
    ref_now = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    sessions: list[dict[str, Any]] = []
    for r in rows:
        updated_iso = r.get("updated_at_utc") or ""
        ex_cnt = int(r.get("exchange_count") or 0)
        msg_cnt = int(r.get("turn_count") or 0)
        s_item: dict[str, Any] = {
            "session_id": r["session_id"],
            "title": r["title"],
            "owner_username": r["owner_username"],
            "turn_count": msg_cnt,
            "message_count": msg_cnt,
            "exchange_count": ex_cnt,
            "created_at_utc": r.get("created_at_utc") or "",
            "updated_at_utc": updated_iso,
        }
        s_age = compute_record_age(updated_iso, now_utc=ref_now)
        if s_age is not None:
            s_item["age"], s_item["age_hours"] = s_age
        sessions.append(s_item)
    return {"sessions": sessions, "count": len(sessions)}


def read_session_turns_for_tool(
    session_id: str,
    *,
    limit: int = 20,
    around_turn_id: str | None = None,
    include_shadow_notes: bool = False,
    allow_shadow_notes: bool | None = None,
    turns_db_path: str | Path | None = None,
    owner_username: str | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Read-only tool: read completed turns from a specific session (speaker-scoped)."""
    sid = (session_id or "").strip()
    if not sid:
        return {"found": False, "error": "session_id is required"}
    eff_allow_shadow = (
        bool(allow_shadow_notes)
        if allow_shadow_notes is not None
        else (owner_username is None)
    )
    if include_shadow_notes and not eff_allow_shadow:
        return {
            "found": False,
            "status": "refused",
            "session_id": sid,
            "error": "include_shadow_notes is restricted to primary-host sessions",
            "error_kind": "semantic_refusal",
        }
    db_path = (
        Path(turns_db_path)
        if turns_db_path is not None
        else get_data_dir() / "db" / "turns.sqlite"
    )
    if not db_path.is_file():
        return {"found": False, "session_id": sid, "error": "turns database not found"}

    ref_now = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    comp_name, prim_user, prim_display = _safe_names()
    con = open_turns_db(db_path)
    try:
        sess = get_session(con, sid)
        if sess is None and len(sid) >= 8 and re.fullmatch(r"[0-9a-fA-F]+", sid):
            prefix_lower = sid.lower()
            if owner_username is not None:
                cand_rows = con.execute(
                    "SELECT session_id, title, owner_username, created_at, updated_at "
                    "FROM sessions WHERE LOWER(session_id) LIKE ? AND owner_username = ? LIMIT 3",
                    (f"{prefix_lower}%", owner_username.strip().lower()),
                ).fetchall()
            else:
                cand_rows = con.execute(
                    "SELECT session_id, title, owner_username, created_at, updated_at "
                    "FROM sessions WHERE LOWER(session_id) LIKE ? LIMIT 3",
                    (f"{prefix_lower}%",),
                ).fetchall()
            if len(cand_rows) == 1:
                sess = dict(cand_rows[0])
            elif len(cand_rows) > 1:
                return {
                    "found": False,
                    "session_id": sid,
                    "error": (
                        f"ambiguous session_id prefix {sid!r} matches multiple sessions; "
                        "pass the full session_id from list_sessions"
                    ),
                }
        if sess is None:
            return {"found": False, "session_id": sid, "error": f"session {sid!r} not found"}
        if owner_username is not None and sess.get("owner_username") != owner_username.strip().lower():
            return {
                "found": False,
                "session_id": sid,
                "error": f"session {sid!r} is not accessible in this account scope",
            }
        resolved_sid = str(sess["session_id"])
        rows = get_session_turns_window(
            con,
            resolved_sid,
            limit=limit,
            around_turn_id=(around_turn_id or "").strip() or None,
        )
    finally:
        con.close()

    sess_owner = str(sess.get("owner_username") or "")
    turns_out: list[dict[str, Any]] = []
    for r in rows:
        spk = (str(r.get("speaker") or "")).strip() or resolve_turn_speaker(
            str(r.get("role") or ""),
            owner_username=sess_owner,
            companion_name=comp_name,
            primary_username=prim_user,
            primary_display_name=prim_display,
        )
        ts_iso = (str(r.get("created_at_utc") or "")).strip() or format_epoch_utc(
            r.get("finished_at") or r.get("started_at")
        )
        from companion.guards.db import format_silence_turn_summary

        is_silent = str(r.get("status") or "") == "read_no_reply"
        turn_content = format_silence_turn_summary(r) if is_silent else r["content"]
        from companion.memory.attachments import (
            format_attachments_label,
            parse_attachments_json,
        )

        atts = parse_attachments_json(r.get("attachments_json"))
        if atts:
            att_note = f"[Attached image(s): {format_attachments_label(atts)}]"
            turn_content = f"{turn_content}\n{att_note}".strip() if turn_content else att_note
        turn_entry: dict[str, Any] = {
            "turn_id": r["turn_id"],
            "session_id": resolved_sid,
            "speaker": spk,
            "timestamp_utc": ts_iso,
            "content": turn_content,
        }
        if is_silent:
            turn_entry["status"] = "read_no_reply"
            turn_entry["silence_kind"] = str(r.get("silence_kind") or "")
            turn_entry["silence_reason"] = str(r.get("silence_reason") or "")
            if eff_allow_shadow and str(r.get("shadow_note") or "").strip():
                turn_entry["shadow_note"] = str(r.get("shadow_note") or "").strip()
        if include_shadow_notes and eff_allow_shadow and str(r.get("role") or "") == "assistant":
            turn_entry["shadow_note"] = str(r.get("shadow_note") or "").strip()
        if r.get("typing_char_count") is not None:
            turn_entry["typing_char_count"] = int(r["typing_char_count"])
            turn_entry["typing_checked_at_utc"] = str(r.get("typing_checked_at_utc") or "")
        raw_meta = str(r.get("initiative_meta") or "").strip()
        if raw_meta.startswith("{"):
            import json as _json

            try:
                parsed_meta = _json.loads(raw_meta)
            except ValueError:
                parsed_meta = None
            if isinstance(parsed_meta, dict) and parsed_meta.get("transport") == "gemini_live":
                turn_entry["transport"] = "gemini_live"
                if parsed_meta.get("call_id"):
                    turn_entry["call_id"] = str(parsed_meta["call_id"])
                if parsed_meta.get("input_modality"):
                    turn_entry["input_modality"] = str(parsed_meta["input_modality"])
                if parsed_meta.get("interrupted"):
                    turn_entry["interrupted"] = True
                if parsed_meta.get("call_close_status"):
                    turn_entry["call_close_status"] = str(parsed_meta["call_close_status"])
        emo_src = str(r.get("emotion_source") or "").strip()
        if emo_src in ("live_self_report", "live_inferred"):
            turn_entry["emotion"] = str(r.get("emotion") or "neutral")
            turn_entry["emotion_source"] = emo_src
        raw_tc = str(r.get("tool_calls_json") or "").strip()
        if raw_tc and turn_entry.get("transport") == "gemini_live":
            import json as _json

            try:
                parsed_tc = _json.loads(raw_tc)
                if isinstance(parsed_tc, list) and parsed_tc:
                    turn_entry["tool_calls"] = parsed_tc
            except ValueError:
                pass
        from companion.guards.db import parse_turn_taint_sources

        parsed_taint = parse_turn_taint_sources(r.get("taint_sources_json"))
        if parsed_taint is None:
            if str(r.get("role") or "") == "assistant":
                turn_entry["taint_recorded"] = False
                turn_entry["taint_sources"] = None
        else:
            turn_entry["taint_recorded"] = True
            turn_entry["taint_sources"] = parsed_taint
        t_age = compute_record_age(ts_iso, now_utc=ref_now)
        if t_age is not None:
            turn_entry["age"], turn_entry["age_hours"] = t_age
        turns_out.append(turn_entry)
    return {
        "found": True,
        "session_id": resolved_sid,
        "title": sess["title"],
        "owner_username": sess_owner,
        "turns": turns_out,
        "count": len(turns_out),
    }


LIST_SESSIONS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "list_sessions",
    "description": (
        "Read-only cross-session continuity tool. List recent sessions with their session_id, "
        "title, turn_count, and timestamps (strictly scoped to the current user on guest turns)."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "limit": {
                "type": "integer",
                "description": "Maximum number of sessions to return (1 to 30, default 10).",
            }
        },
    },
}


READ_SESSION_TURNS_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_session_turns",
    "description": (
        "Read-only cross-session continuity tool. Read completed messages from a specific session "
        "by `session_id` (optionally centered around `around_turn_id`). Each turn includes exact "
        "`turn_id`, `speaker` (actual name), `timestamp_utc`, and `content`. Pass "
        "`include_shadow_notes=true` on primary-host sessions to also return stored `shadow_note` "
        "entries for assistant turns. Strictly scoped to the current user on guest turns."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "session_id": {
                "type": "string",
                "description": "Exact session_id from `list_sessions` or `search_archive`.",
            },
            "limit": {
                "type": "integer",
                "description": "Maximum turns to return (1 to 50, default 20).",
            },
            "around_turn_id": {
                "type": "string",
                "description": "Optional turn_id to center the returned window around.",
            },
            "include_shadow_notes": {
                "type": "boolean",
                "description": (
                    "Optional (default false, primary-host sessions only): include each assistant "
                    "turn's stored `shadow_note` column."
                ),
            },
        },
        "required": ["session_id"],
    },
}
