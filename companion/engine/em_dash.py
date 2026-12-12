"""Empirical em-dash measurement and opt-in display/outbound stripping (`sug_597fd03c5b08`).

Measurements (`measure_em_dashes`) run on every completed turn while leaving
`turns.sqlite` 100% raw verbatim. When an entity opts in via
`companion.json: em_dash_strip_enabled = true`, `strip_em_dashes` removes
unprotected U+2014 (`—`) characters at the display layer and in outbound
mailbox letters while preserving fenced code blocks, inline code, blockquotes,
and quotations verbatim, failing safely to the unmodified original text on any
error.
"""

from __future__ import annotations

import re
from typing import Any

EM_DASH = "\u2014"
MAX_EM_DASH_EXCERPTS = 10
EM_DASH_EXCERPT_RADIUS = 60

_FENCE_LINE_RE = re.compile(r"^[ \t]{0,3}(`{3,}|~{3,})(.*)$")


def _compute_protected_reasons(text: str) -> dict[int, str]:
    """Return a mapping of char index -> protection reason for protected U+2014 positions.

    Protected contexts (never counted as unprotected prose candidates):
    - Fenced code blocks (``` or ~~~)
    - Inline backtick code spans (`...`)
    - Markdown blockquote lines (`> ...`)
    - Quotations (`“...”`, `"..."`, `‘...’`, and word-boundary paired `'...'`)
      with conservative fallback: unclosed double/opening-single quotes in a
      paragraph mark remaining text in that paragraph as `ambiguous_quote`.
    """
    n = len(text)
    reasons: dict[int, str] = {}
    if n == 0 or EM_DASH not in text:
        return reasons

    # 1. Line pass: identify fenced code blocks and blockquote lines.
    in_fence = False
    fence_char = ""
    fence_len = 0
    fenced_mask = [False] * n
    quote_line_mask = [False] * n

    pos = 0
    for line in text.splitlines(keepends=True):
        line_start = pos
        line_end = pos + len(line)
        pos = line_end
        stripped = line.rstrip("\r\n")

        if not in_fence:
            m = _FENCE_LINE_RE.match(stripped)
            if m is not None:
                marker = m.group(1)
                candidate_char = marker[0]
                tail = m.group(2)
                # CommonMark info strings for backtick fences cannot contain backticks.
                if candidate_char != "`" or "`" not in tail:
                    in_fence = True
                    fence_char = candidate_char
                    fence_len = len(marker)
                    for i in range(line_start, line_end):
                        fenced_mask[i] = True
                        if text[i] == EM_DASH:
                            reasons[i] = "code_fence"
                    continue
            if stripped.lstrip(" \t").startswith(">"):
                for i in range(line_start, line_end):
                    quote_line_mask[i] = True
                    if text[i] == EM_DASH:
                        reasons[i] = "blockquote"
        else:
            for i in range(line_start, line_end):
                fenced_mask[i] = True
                if text[i] == EM_DASH:
                    reasons[i] = "code_fence"
            s_left = stripped.lstrip(" \t")
            if s_left.startswith(fence_char * fence_len):
                rest = s_left.lstrip(fence_char)
                if not rest.strip():
                    in_fence = False
                    fence_char = ""
                    fence_len = 0

    # 2. Inline code spans across non-fenced regions (do not cross blank lines).
    inline_mask = [False] * n
    i = 0
    while i < n:
        if fenced_mask[i]:
            i += 1
            continue
        if text[i] == "`":
            tick_start = i
            while i < n and text[i] == "`" and not fenced_mask[i]:
                i += 1
            tick_len = i - tick_start
            # Scan forward for a matching run of exact length `tick_len` within same paragraph.
            scan = i
            matched_end = -1
            while scan < n and not fenced_mask[scan]:
                if text[scan : scan + 2] == "\n\n" or text[scan : scan + 4] == "\r\n\r\n":
                    break
                if text[scan] == "`":
                    run_start = scan
                    while scan < n and text[scan] == "`" and not fenced_mask[scan]:
                        scan += 1
                    if (scan - run_start) == tick_len:
                        matched_end = scan
                        break
                    continue
                scan += 1
            if matched_end != -1:
                for k in range(tick_start, matched_end):
                    inline_mask[k] = True
                    if text[k] == EM_DASH and k not in reasons:
                        reasons[k] = "inline_code"
                i = matched_end
                continue
        i += 1

    # 3. Paragraph-scoped quote protection (ignoring fenced / inline-code / blockquote chars).
    # Split non-fenced text into paragraph slices separated by blank lines.
    para_start = 0
    idx = 0
    while idx <= n:
        at_end = idx == n
        is_blank_sep = False
        sep_len = 0
        if not at_end:
            if text[idx : idx + 2] == "\n\n":
                is_blank_sep = True
                sep_len = 2
            elif text[idx : idx + 4] == "\r\n\r\n":
                is_blank_sep = True
                sep_len = 4
        if at_end or is_blank_sep:
            _mark_paragraph_quotes(
                text=text,
                start=para_start,
                end=idx,
                fenced_mask=fenced_mask,
                inline_mask=inline_mask,
                quote_line_mask=quote_line_mask,
                reasons=reasons,
            )
            if at_end:
                break
            idx += sep_len
            para_start = idx
            continue
        idx += 1

    return reasons


def _mark_paragraph_quotes(
    *,
    text: str,
    start: int,
    end: int,
    fenced_mask: list[bool],
    inline_mask: list[bool],
    quote_line_mask: list[bool],
    reasons: dict[int, str],
) -> None:
    def _eligible(p: int) -> bool:
        return not (fenced_mask[p] or inline_mask[p] or quote_line_mask[p])

    # Typographic double quotes: “...”
    curly_double_open: int | None = None
    # Straight double quotes: "..."
    straight_double_open: int | None = None
    # Word-boundary paired single quotes: ‘...’ or '...'
    single_open_char: str = ""
    single_open_pos: int | None = None

    for p in range(start, end):
        if not _eligible(p):
            continue
        ch = text[p]

        # Skip inside any already-active explicit quote when tracking nested differently?
        # Track each quote family cleanly; mark `reasons` at closing or ambiguity flush.
        if ch == "\u201c":
            if curly_double_open is None:
                curly_double_open = p
        elif ch == "\u201d":
            if curly_double_open is not None:
                for k in range(curly_double_open, p + 1):
                    if text[k] == EM_DASH and k not in reasons:
                        reasons[k] = "quoted_double"
                curly_double_open = None
        elif ch == '"':
            if straight_double_open is None:
                straight_double_open = p
            else:
                for k in range(straight_double_open, p + 1):
                    if text[k] == EM_DASH and k not in reasons:
                        reasons[k] = "quoted_double"
                straight_double_open = None
        elif ch in ("\u2018", "\u2019", "'"):
            prev_ch = text[p - 1] if p > 0 else ""
            next_ch = text[p + 1] if p + 1 < len(text) else ""
            # Ignore internal apostrophes / contractions (`don't`, `it’s`, `o'clock`).
            if prev_ch.isalnum() and next_ch.isalnum():
                continue
            can_open = (
                ch in ("\u2018", "'")
                and (not prev_ch or not prev_ch.isalnum())
                and bool(next_ch)
                and not next_ch.isspace()
            )
            can_close = (
                ch in ("\u2019", "'")
                and bool(prev_ch)
                and not prev_ch.isspace()
                and (not next_ch or not next_ch.isalnum())
            )
            if single_open_pos is None:
                if can_open:
                    single_open_char = "\u2019" if ch == "\u2018" else "'"
                    single_open_pos = p
            else:
                expected_match = ch == single_open_char or (single_open_char == "\u2019" and ch == "'")
                if can_close and expected_match:
                    for k in range(single_open_pos, p + 1):
                        if text[k] == EM_DASH and k not in reasons:
                            reasons[k] = "quoted_single"
                    single_open_pos = None
                    single_open_char = ""

    # Conservative ambiguity guard: any unclosed quote within this paragraph
    # leaves its tail marked `ambiguous_quote` so it is never treated as unprotected.
    for unclosed_pos in (curly_double_open, straight_double_open, single_open_pos):
        if unclosed_pos is not None:
            for k in range(unclosed_pos, end):
                if _eligible(k) and text[k] == EM_DASH and k not in reasons:
                    reasons[k] = "ambiguous_quote"


def measure_em_dashes(
    text: str,
    *,
    max_excerpts: int = MAX_EM_DASH_EXCERPTS,
    excerpt_radius: int = EM_DASH_EXCERPT_RADIUS,
) -> dict[str, Any]:
    """Measure U+2014 (`—`) occurrences and bounded context excerpts without modifying text."""
    body = str(text or "")
    if EM_DASH not in body:
        return {
            "raw_count": 0,
            "unprotected_count": 0,
            "protected_count": 0,
            "rewriting_enabled": False,
            "excerpts": [],
            "excerpts_truncated": False,
        }

    cap = max(0, int(max_excerpts))
    radius = max(1, int(excerpt_radius))
    protected = _compute_protected_reasons(body)

    positions = [i for i, ch in enumerate(body) if ch == EM_DASH]
    protected_count = sum(1 for idx in positions if idx in protected)
    raw_count = len(positions)
    unprotected_count = raw_count - protected_count

    excerpts: list[dict[str, Any]] = []
    for idx in positions[:cap]:
        win_start = max(0, idx - radius)
        win_end = min(len(body), idx + 1 + radius)
        reason = protected.get(idx, "")
        snippet = body[win_start:win_end].replace("\r\n", "\n").replace("\r", "\n")
        excerpts.append(
            {
                "offset": idx,
                "protected": bool(reason),
                **({"reason": reason} if reason else {}),
                "excerpt": snippet,
            }
        )

    return {
        "raw_count": raw_count,
        "unprotected_count": unprotected_count,
        "protected_count": protected_count,
        "rewriting_enabled": False,
        "excerpts": excerpts,
        "excerpts_truncated": raw_count > cap,
    }


def strip_em_dashes(text: str) -> tuple[str, dict[str, Any]]:
    """Fail-safe stripping of unprotected U+2014 (`—`) characters.

    Preserves every protected position identified by `_compute_protected_reasons`
    (fenced code blocks, inline code spans, Markdown blockquotes, paired double
    or single quotes, and unclosed `ambiguous_quote` tails). Replaces each
    unprotected em-dash cleanly with `, ` (never ellipsis), avoiding double
    spaces or trailing spaces before newlines/punctuation.

    Never raises and never drops text: any unexpected exception returns the
    unmodified original text with `stripped_count=0` and an `error` field.
    """
    body = str(text or "")
    if EM_DASH not in body:
        return body, {
            "raw_count": 0,
            "unprotected_count": 0,
            "protected_count": 0,
            "stripped_count": 0,
            "rewriting_enabled": True,
        }

    try:
        protected = _compute_protected_reasons(body)
        positions = [i for i, ch in enumerate(body) if ch == EM_DASH]
        raw_count = len(positions)
        unprotected_positions = [i for i in positions if i not in protected]
        protected_count = raw_count - len(unprotected_positions)
        if not unprotected_positions:
            return body, {
                "raw_count": raw_count,
                "unprotected_count": 0,
                "protected_count": protected_count,
                "stripped_count": 0,
                "rewriting_enabled": True,
            }

        buf = body
        # Apply replacements from right to left so earlier character indices never shift.
        for idx in reversed(unprotected_positions):
            left = idx
            while left > 0 and buf[left - 1] in (" ", "\t") and (left - 1) not in protected:
                left -= 1
            right = idx + 1
            while right < len(buf) and buf[right] in (" ", "\t") and right not in protected:
                right += 1

            char_before = buf[left - 1] if left > 0 else ""
            char_after = buf[right] if right < len(buf) else ""

            if not char_before or char_before in ("\n", "\r"):
                replacement = ""
            elif char_before in (",", ";", ":", ".", "!", "?"):
                replacement = " " if (char_after and char_after not in ("\n", "\r")) else ""
            elif not char_after or char_after in ("\n", "\r"):
                replacement = ","
            elif char_after in (")", "]", "}", ",", ";", ":", ".", "!", "?"):
                replacement = ""
            else:
                replacement = ", "

            buf = buf[:left] + replacement + buf[right:]

        return buf, {
            "raw_count": raw_count,
            "unprotected_count": len(unprotected_positions),
            "protected_count": protected_count,
            "stripped_count": len(unprotected_positions),
            "rewriting_enabled": True,
        }
    except Exception as exc:
        return body, {
            "raw_count": body.count(EM_DASH),
            "unprotected_count": 0,
            "protected_count": 0,
            "stripped_count": 0,
            "rewriting_enabled": True,
            "error": str(exc),
        }


def maybe_strip_em_dashes(text: str, *, enabled: bool) -> str:
    """Return `text` with unprotected em-dashes stripped when `enabled` is True."""
    raw = str(text or "")
    if not enabled or EM_DASH not in raw:
        return raw
    cleaned, _ = strip_em_dashes(raw)
    return cleaned
