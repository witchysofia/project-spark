"""Streaming `<shadow>...</shadow>`, start tag `opened: <slug>`, and end tag `<emotion>...</emotion>` parser.

Buffers initial characters until either:
- `<shadow>...</shadow>` closes cleanly, emitting `("shadow", note)`; or
- A non-matching prefix proves no `<shadow>` tag was sent, emitting
  `("shadow", "")` and proceeding cleanly.

Immediately after `</shadow>` (or at the start of the stream if `<shadow>` was
omitted), captures and strips the start tag line `opened: <slug>` across
arbitrary chunk splits so raw `opened:` lines never leak into visible reply
text while normal prose starting with `O`/`Opened` passes through intact.

Also detects and strips end tag `<emotion>label | brief reasoning</emotion>`
tags across arbitrary chunk splits, with `A1` parser hardening:
- Literal `<emotion>` mentions inside inline backticks (`` `<emotion>` ``) or
  fenced code blocks (```` ```...``` ````) are emitted verbatim as prose and
  never swallowed as control tags.
- Unclosed mid-prose `<emotion>` tags that span a paragraph break (`\n\n`) or
  exceed `max_emotion_chars` are flushed back as visible prose rather than
  silently deleting up to 400 characters of the reply.
- Truncated closing tags at EOF (e.g. `<emotion>intrigued | got cut off</emo`)
  recover a valid leading emotion slug cleanly without leaking raw `<emotion>`
  markup into visible display.
"""

from __future__ import annotations

import re
from collections.abc import Collection
from dataclasses import dataclass

OPEN_TAG = "<shadow>"
CLOSE_TAG = "</shadow>"
OPENED_PREFIX = "opened:"
EMOTION_OPEN_TAG = "<emotion>"
EMOTION_CLOSE_TAG = "</emotion>"
_VALID_EMOTION_SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,47}$")
_OPENED_PARTIAL_TAIL_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}[ \t]*\r?$")
_PARTIAL_CLOSE_EMOTION_RE = re.compile(r"</(?:e(?:m(?:o(?:t(?:i(?:o(?:n)?)?)?)?)?)?)?$", re.IGNORECASE)
_SHADOW_BLANK_LINE_RE = re.compile(r"\r?\n[ \t]*\r?\n")
_SHADOW_OPENED_LINE_RE = re.compile(r"(?im)(?:^|\r?\n)([ \t]*opened:[ \t]*)")


def validate_opened_emotion(
    raw_slug: str,
    allowed_labels: Collection[str],
) -> tuple[str | None, str]:
    """Validate a captured start tag `opened: <slug>` against `allowed_labels`.

    Returns `(label_or_none, error_reason_if_invalid)`.
    """
    cleaned = str(raw_slug or "").strip().lower()
    if not cleaned:
        return None, "missing_start_emotion"
    if not _VALID_EMOTION_SLUG_RE.fullmatch(cleaned):
        return None, f"malformed_start_emotion_label:{raw_slug!r}"
    norm_allowed = {
        str(lbl or "").strip().lower()
        for lbl in allowed_labels
        if str(lbl or "").strip()
    }
    if cleaned not in norm_allowed:
        return None, f"unknown_start_emotion_label:{cleaned!r}"
    return cleaned, ""


def _parse_emotion_inner(raw_inner: str) -> tuple[str, str]:
    """Split `<emotion>` inner content into normalized `(label, reasoning)`."""
    collapsed = " ".join((raw_inner or "").split())
    if not collapsed:
        return "", ""
    if "|" in collapsed:
        raw_lbl, raw_reason = collapsed.split("|", 1)
    elif ":" in collapsed:
        raw_lbl, raw_reason = collapsed.split(":", 1)
    else:
        raw_lbl, raw_reason = collapsed, ""
    label = raw_lbl.strip().lower().strip("`'\"")
    reasoning = raw_reason.strip()
    return label, reasoning


@dataclass(frozen=True)
class ParsedStreamEvent:
    kind: str  # "shadow" | "token"
    text: str


class ShadowStreamParser:
    """Incremental parser for `<shadow>...</shadow>`, start tag `opened: <slug>`, and end tag `<emotion>...</emotion>`."""

    def __init__(
        self,
        *,
        max_prefix_ws: int = 32,
        max_shadow_chars: int = 2000,
        max_opened_chars: int = 80,
        max_emotion_chars: int = 400,
    ) -> None:
        # States: PREFIX | IN_SHADOW | AFTER_SHADOW_WS | START_TAG | BODY_LEADING_WS | BODY | DONE
        self._state = "PREFIX"
        self._buf = ""
        self._shadow_buf = ""
        self._opened_buf = ""
        self._opened_leading_ws = ""
        self._body_scan_buf = ""
        self._in_emotion = False
        self._emotion_buf = ""
        self._in_code_fence = False
        self._inline_code_ticks = 0
        self._last_visible_char = ""
        self._max_prefix_ws = max_prefix_ws
        self._max_shadow_chars = max_shadow_chars
        self._max_opened_chars = max_opened_chars
        self._max_emotion_chars = max_emotion_chars
        self.shadow_note: str = ""
        self.shadow_emitted: bool = False
        self.had_shadow_opener: bool = False
        self.shadow_closed_explicitly: bool = False
        self.shadow_auto_closed_reason: str = ""
        self.orphaned_shadow_close_stripped: bool = False
        self.opened_emotion_raw: str = ""
        self.emotion_tags_raw: list[str] = []
        self.malformed_emotion_tag: bool = False
        self.opened_line_reclassified: bool = False
        self.opened_line_reclassified_chars: int = 0
        self.opened_line_reclassified_branch: str = ""
        self.displaced_opened_in_body: bool = False
        self._body_line_buf: str = ""
        self._body_line_has_code: bool = False
        self._body_parts: list[str] = []

    @property
    def visible_text(self) -> str:
        text = "".join(self._body_parts)
        if self.emotion_tags_raw or self.orphaned_shadow_close_stripped:
            return text.rstrip()
        return text

    def feed(self, chunk: str) -> list[ParsedStreamEvent]:
        if not chunk or self._state == "DONE":
            return []

        events: list[ParsedStreamEvent] = []
        if self._state == "BODY":
            self._feed_body(chunk, events)
            return events

        if self._state == "BODY_LEADING_WS":
            stripped = chunk.lstrip(" \t\r\n")
            if stripped:
                self._state = "BODY"
                self._feed_body(stripped, events)
            return events

        if self._state == "AFTER_SHADOW_WS":
            stripped = chunk.lstrip(" \t\r\n")
            if stripped:
                self._state = "START_TAG"
                self._opened_leading_ws = ""
                self._opened_buf = stripped
                self._process_start_tag(events)
            return events

        if self._state == "START_TAG":
            self._opened_buf += chunk
            self._process_start_tag(events)
            return events

        if self._state == "PREFIX":
            self._buf += chunk
            self._process_prefix(events)
            return events

        if self._state == "IN_SHADOW":
            self._shadow_buf += chunk
            self._process_in_shadow(events)
            return events

        return events

    def finish(self) -> list[ParsedStreamEvent]:
        if self._state == "DONE":
            return []
        events: list[ParsedStreamEvent] = []

        if self._state == "PREFIX":
            if not self.shadow_emitted:
                self.shadow_note = ""
                self.shadow_emitted = True
                events.append(ParsedStreamEvent("shadow", ""))
            if self._buf:
                leftover = self._buf
                self._buf = ""
                self._enter_start_tag_from_no_shadow(leftover, events)
        elif self._state == "IN_SHADOW":
            # First check if a pending closing tag or early boundary at EOF can finalize normally.
            self._process_in_shadow(events, eof=True)
            if self._state == "IN_SHADOW":
                # Stream ended before `</shadow>` with no early boundary: flag explicitly!
                self.shadow_note = self._shadow_buf.strip()
                self.shadow_emitted = True
                self.shadow_closed_explicitly = False
                self.shadow_auto_closed_reason = "eof_unclosed"
                events.append(ParsedStreamEvent("shadow", self.shadow_note))
                self._shadow_buf = ""

        if self._state == "START_TAG":
            # Check if the buffered single line at EOF is a complete `opened: <slug>` start tag.
            candidate_line = self._opened_buf.rstrip("\r\n")
            if candidate_line.lower().startswith(OPENED_PREFIX):
                slug = candidate_line[len(OPENED_PREFIX) :].strip(" \t").lower()
                if slug and _VALID_EMOTION_SLUG_RE.fullmatch(slug):
                    self.opened_emotion_raw = slug
                    self._opened_buf = ""
                    self._opened_leading_ws = ""
                else:
                    self._flush_opened_as_body(events, branch="eof_invalid_slug")
            else:
                self._flush_opened_as_body(events, branch="eof_non_opened")

        # Flush any buffered tail in body/emotion scan buffers.
        if self._in_emotion:
            # A1 hardening: if truncated at EOF inside `<emotion>label | reason</emo`,
            # recover a valid leading slug cleanly without leaking raw `<emotion>` markup.
            raw_tail = _PARTIAL_CLOSE_EMOTION_RE.sub("", self._body_scan_buf).strip()
            recovered_lbl, _ = _parse_emotion_inner(raw_tail)
            if recovered_lbl and _VALID_EMOTION_SLUG_RE.fullmatch(recovered_lbl):
                self.emotion_tags_raw.append(raw_tail)
            else:
                self.malformed_emotion_tag = True
            self._in_emotion = False
            self._emotion_buf = ""
            self._body_scan_buf = ""
        if self._body_scan_buf:
            lower_tail = self._body_scan_buf.lower()
            if (
                not self._in_code_fence
                and self._inline_code_ticks == 0
                and (
                    EMOTION_OPEN_TAG.startswith(lower_tail)
                    or (self.had_shadow_opener and CLOSE_TAG.startswith(lower_tail))
                )
            ):
                # Truncated prefix like "<emo" at EOF is malformed tag rather than prose;
                # truncated "</sha" at EOF is emitted literally as text unless longer than 2 chars?
                if EMOTION_OPEN_TAG.startswith(lower_tail) and len(lower_tail) > 1:
                    self.malformed_emotion_tag = True
                    self._body_scan_buf = ""
                elif self.had_shadow_opener and CLOSE_TAG.startswith(lower_tail) and len(lower_tail) > 2:
                    self.orphaned_shadow_close_stripped = True
                    self._body_scan_buf = ""
                else:
                    self._emit_visible(self._body_scan_buf, events)
                    self._body_scan_buf = ""
            else:
                self._emit_visible(self._body_scan_buf, events)
                self._body_scan_buf = ""

        if self._body_line_buf:
            self._inspect_completed_body_line(
                self._body_line_buf,
                had_code=self._body_line_has_code,
            )
            self._body_line_buf = ""
            self._body_line_has_code = False

        self._state = "DONE"
        return events

    def _inspect_completed_body_line(self, line: str, *, had_code: bool) -> None:
        """Detect a standalone displaced `opened: <slug>` body line when start-tag capture failed."""
        if had_code or self.opened_emotion_raw:
            return
        stripped = line.strip(" \t\r\n")
        if not stripped.lower().startswith(OPENED_PREFIX):
            return
        slug = stripped[len(OPENED_PREFIX) :].strip(" \t").lower()
        if slug and _VALID_EMOTION_SLUG_RE.fullmatch(slug):
            self.displaced_opened_in_body = True

    def _emit_visible(self, text: str, events: list[ParsedStreamEvent]) -> None:
        if not text:
            return
        for seg in text.splitlines(keepends=True):
            if self._inline_code_ticks > 0 and self._last_visible_char == "\n" and seg in ("\n", "\r\n"):
                self._inline_code_ticks = 0
            if not self._body_line_buf:
                self._body_line_has_code = bool(self._in_code_fence or self._inline_code_ticks > 0)
            elif self._in_code_fence or self._inline_code_ticks > 0:
                self._body_line_has_code = True
            if "`" in seg:
                self._body_line_has_code = True
            self._body_line_buf += seg
            self._last_visible_char = seg[-1]
            if seg.endswith("\n"):
                self._inspect_completed_body_line(
                    self._body_line_buf,
                    had_code=self._body_line_has_code,
                )
                self._body_line_buf = ""
                self._body_line_has_code = False
        self._body_parts.append(text)
        events.append(ParsedStreamEvent("token", text))

    def _enter_start_tag_from_no_shadow(
        self,
        text: str,
        events: list[ParsedStreamEvent],
    ) -> None:
        stripped = text.lstrip(" \t\r\n")
        if not stripped:
            self._state = "BODY"
            self._feed_body(text, events)
            return
        leading_len = len(text) - len(stripped)
        self._opened_leading_ws = text[:leading_len]
        self._opened_buf = stripped
        self._state = "START_TAG"
        self._process_start_tag(events)

    def _flush_opened_as_body(
        self,
        events: list[ParsedStreamEvent],
        *,
        branch: str = "other",
    ) -> None:
        had_opened_prefix = self._opened_buf.lstrip(" \t\r\n").lower().startswith(OPENED_PREFIX)
        flushed = self._opened_leading_ws + self._opened_buf
        self._opened_leading_ws = ""
        self._opened_buf = ""
        self._state = "BODY"
        if had_opened_prefix and flushed:
            self.opened_line_reclassified = True
            self.opened_line_reclassified_chars += len(flushed)
            self.opened_line_reclassified_branch = branch
        if flushed:
            self._feed_body(flushed, events)

    def _process_start_tag(self, events: list[ParsedStreamEvent]) -> None:
        lower = self._opened_buf.lower()
        if len(lower) < len(OPENED_PREFIX):
            if OPENED_PREFIX.startswith(lower):
                return
            self._flush_opened_as_body(events, branch="short_prefix_mismatch")
            return

        if not lower.startswith(OPENED_PREFIX):
            self._flush_opened_as_body(events, branch="non_opened_prefix")
            return

        nl_idx = self._opened_buf.find("\n")
        if nl_idx != -1:
            line = self._opened_buf[:nl_idx].rstrip("\r")
            slug = line[len(OPENED_PREFIX) :].strip(" \t").lower()
            if slug and _VALID_EMOTION_SLUG_RE.fullmatch(slug):
                self.opened_emotion_raw = slug
                remainder = self._opened_buf[nl_idx + 1 :].lstrip(" \t\r\n")
                self._opened_buf = ""
                self._opened_leading_ws = ""
                if remainder:
                    self._state = "BODY"
                    self._feed_body(remainder, events)
                else:
                    self._state = "BODY_LEADING_WS"
                return
            self._flush_opened_as_body(events, branch="nl_invalid_slug")
            return

        if len(self._opened_buf) > self._max_opened_chars:
            self._flush_opened_as_body(events, branch="max_opened_chars")
            return

        after = self._opened_buf[len(OPENED_PREFIX) :].lstrip(" \t")
        if after and not _OPENED_PARTIAL_TAIL_RE.fullmatch(after):
            self._flush_opened_as_body(events, branch="partial_tail_mismatch")
            return

    def _consume_backticks(self, run_len: int, events: list[ParsedStreamEvent]) -> None:
        ticks = "`" * run_len
        self._emit_visible(ticks, events)
        if run_len >= 3:
            self._in_code_fence = not self._in_code_fence
            self._inline_code_ticks = 0
        elif not self._in_code_fence:
            if self._inline_code_ticks == 0:
                self._inline_code_ticks = run_len
            elif self._inline_code_ticks == run_len:
                self._inline_code_ticks = 0

    def _feed_body(self, text: str, events: list[ParsedStreamEvent]) -> None:
        self._body_scan_buf += text
        while self._body_scan_buf:
            if self._in_emotion:
                lower_emo = self._body_scan_buf.lower()
                close_idx = lower_emo.find(EMOTION_CLOSE_TAG)
                para_break = self._body_scan_buf.find("\n\n")
                crlf_para_break = self._body_scan_buf.find("\r\n\r\n")
                if crlf_para_break != -1 and (para_break == -1 or crlf_para_break < para_break):
                    para_break = crlf_para_break
                if close_idx != -1 and (para_break == -1 or close_idx < para_break):
                    inner = self._body_scan_buf[:close_idx].strip()
                    self.emotion_tags_raw.append(inner)
                    self._body_scan_buf = self._body_scan_buf[close_idx + len(EMOTION_CLOSE_TAG) :]
                    self._in_emotion = False
                    # Strip immediate single space/newline left after an inline `<emotion>` tag.
                    if self._body_scan_buf and not self._body_parts:
                        self._body_scan_buf = self._body_scan_buf.lstrip(" \t\r\n")
                    continue
                if para_break != -1 or len(self._body_scan_buf) > self._max_emotion_chars:
                    # A1 hardening: unclosed literal `<emotion>` mid-prose must NOT delete up to
                    # 400 chars of reply prose; flush the literal open tag as visible text and
                    # keep scanning the remainder normally so a real closing end tag still parses.
                    self._in_emotion = False
                    self._emit_visible(EMOTION_OPEN_TAG, events)
                    continue
                return

            lt_idx = self._body_scan_buf.find("<")
            bt_idx = self._body_scan_buf.find("`")

            if lt_idx == -1 and bt_idx == -1:
                self._emit_visible(self._body_scan_buf, events)
                self._body_scan_buf = ""
                return

            # Advance up to whichever special char (`<` or `` ` ``) comes first.
            next_idx = (
                bt_idx
                if lt_idx == -1
                else lt_idx
                if bt_idx == -1
                else min(lt_idx, bt_idx)
            )
            if next_idx > 0:
                self._emit_visible(self._body_scan_buf[:next_idx], events)
                self._body_scan_buf = self._body_scan_buf[next_idx:]

            if self._body_scan_buf[0] == "`":
                run_end = 0
                while run_end < len(self._body_scan_buf) and self._body_scan_buf[run_end] == "`":
                    run_end += 1
                if run_end == len(self._body_scan_buf) and run_end < 3:
                    # Could be a split ``` fence across chunks; wait for next chunk or finish().
                    return
                self._body_scan_buf = self._body_scan_buf[run_end:]
                self._consume_backticks(run_end, events)
                continue

            # Inside inline code or a fenced code block: `<emotion>` is literal prose, never a tag.
            if self._in_code_fence or self._inline_code_ticks > 0:
                self._emit_visible(self._body_scan_buf[0], events)
                self._body_scan_buf = self._body_scan_buf[1:]
                continue

            lower_tail = self._body_scan_buf.lower()
            if lower_tail.startswith(EMOTION_OPEN_TAG):
                self._in_emotion = True
                self._body_scan_buf = self._body_scan_buf[len(EMOTION_OPEN_TAG) :]
                continue

            if self.had_shadow_opener and lower_tail.startswith(CLOSE_TAG):
                # Stray closing `</shadow>` placed after early-closed shadow block: strip silently
                # while recording the placement defect for diagnostics.
                self.orphaned_shadow_close_stripped = True
                self._body_scan_buf = self._body_scan_buf[len(CLOSE_TAG) :]
                continue

            if EMOTION_OPEN_TAG.startswith(lower_tail) or (
                self.had_shadow_opener and CLOSE_TAG.startswith(lower_tail)
            ):
                # Potential split `<emotion>` or `</shadow>` prefix across chunks; wait for more.
                return

            # Not an `<emotion>` tag (e.g. `<notashadow>`); emit `<` and continue scanning.
            self._emit_visible(self._body_scan_buf[0], events)
            self._body_scan_buf = self._body_scan_buf[1:]

    def _process_prefix(self, events: list[ParsedStreamEvent]) -> None:
        trimmed = self._buf.lstrip(" \t\r\n")
        if not trimmed:
            if len(self._buf) >= self._max_prefix_ws:
                self._emit_no_shadow(events)
            return

        lower_trimmed = trimmed.lower()
        if lower_trimmed.startswith(OPEN_TAG):
            self._state = "IN_SHADOW"
            self.had_shadow_opener = True
            self._shadow_buf = trimmed[len(OPEN_TAG) :]
            self._buf = ""
            self._process_in_shadow(events)
            return

        if OPEN_TAG.startswith(lower_trimmed):
            # Still a valid prefix of `<shadow>` (e.g. "<", "<s", "<sha"); keep waiting.
            return

        # Proven no `<shadow>` tag is present.
        self._emit_no_shadow(events)

    def _emit_no_shadow(self, events: list[ParsedStreamEvent]) -> None:
        self.shadow_note = ""
        self.shadow_emitted = True
        events.append(ParsedStreamEvent("shadow", ""))
        if self._buf:
            buf_text = self._buf
            self._buf = ""
            self._enter_start_tag_from_no_shadow(buf_text, events)
        else:
            self._state = "BODY"

    def _find_real_shadow_close(self, *, eof: bool = False) -> int | None:
        """Return index of real `</shadow>`, skipping backtick-quoted `` `</shadow>` `` mentions.

        Returns `None` when a `</shadow>` immediately preceded by a backtick lands right at
        the end of the current chunk and needs one more character (or EOF) to disambiguate.
        """
        buf = self._shadow_buf
        lower_shadow = buf.lower()
        search_from = 0
        while True:
            idx = lower_shadow.find(CLOSE_TAG, search_from)
            if idx == -1:
                return -1
            if idx > 0 and buf[idx - 1] == "`":
                after_idx = idx + len(CLOSE_TAG)
                if after_idx == len(buf):
                    if not eof:
                        return None
                    return idx
                if buf[after_idx] == "`":
                    search_from = after_idx + 1
                    continue
            return idx

    def _find_early_shadow_boundary(
        self,
        *,
        close_idx: int,
        eof: bool,
    ) -> tuple[str, int, int, str]:
        """Enforce Item 4 (`sug_3adfb8c5b2fb`): close shadow at first blank line or `opened:` line.

        Returns `(status, cut_idx, remainder_idx, reason)` where `status` is:
        - `"none"`: no early boundary before `close_idx`
        - `"wait"`: buffer ends with whitespace or partial prefix of blank/`opened:`/`</shadow>`; wait for chunk
        - `"close"`: close at `cut_idx`, hand `remainder_idx:` to `START_TAG` with `reason`.
        """
        buf = self._shadow_buf
        limit = close_idx if close_idx != -1 else len(buf)
        candidates: list[tuple[int, int, str]] = []

        opened_m = _SHADOW_OPENED_LINE_RE.search(buf)
        if opened_m is not None and opened_m.start() < limit:
            candidates.append((opened_m.start(), opened_m.start(1), "opened_line"))

        blank_m = _SHADOW_BLANK_LINE_RE.search(buf)
        if blank_m is not None and blank_m.start() < limit:
            after_blank = buf[blank_m.end() : limit]
            if close_idx != -1:
                if after_blank.strip():
                    candidates.append((blank_m.start(), blank_m.end(), "blank_line"))
            else:
                if after_blank.strip():
                    lower_after = after_blank.lstrip(" \t").lower()
                    if not eof and CLOSE_TAG.startswith(lower_after) and len(lower_after) < len(CLOSE_TAG):
                        return "wait", -1, -1, ""
                    candidates.append((blank_m.start(), blank_m.end(), "blank_line"))
                elif eof:
                    candidates.append((blank_m.start(), blank_m.end(), "blank_line"))

        if candidates:
            # Close at whichever early boundary appeared first.
            cut_idx, rem_idx, reason = min(candidates, key=lambda c: (c[0], 0 if c[2] == "opened_line" else 1))
            return "close", cut_idx, rem_idx, reason

        if not eof and close_idx == -1 and len(buf) <= self._max_shadow_chars:
            # If the buffer currently ends at a trailing blank-line candidate or partial `opened:` / `</shadow>`,
            # pause briefly for the next chunk rather than swallowing lines prematurely.
            if blank_m is not None and not buf[blank_m.end() :].strip():
                return "wait", -1, -1, ""
            if buf.endswith(("\n", "\r")):
                return "wait", -1, -1, ""
            if "\n" in buf:
                last_line = buf.rsplit("\n", 1)[-1].lstrip(" \t").lower()
                if last_line and ("opened:".startswith(last_line) or CLOSE_TAG.startswith(last_line)):
                    return "wait", -1, -1, ""
            elif CLOSE_TAG.startswith(buf.lstrip(" \t").lower()) and buf.lstrip(" \t"):
                return "wait", -1, -1, ""

        return "none", -1, -1, ""

    def _finalize_shadow_exit(
        self,
        events: list[ParsedStreamEvent],
        *,
        note_end: int,
        remainder_start: int,
        explicit_close: bool,
        auto_reason: str = "",
    ) -> None:
        self.shadow_note = self._shadow_buf[:note_end].strip()
        self.shadow_emitted = True
        self.shadow_closed_explicitly = bool(explicit_close)
        self.shadow_auto_closed_reason = str(auto_reason or "")
        events.append(ParsedStreamEvent("shadow", self.shadow_note))

        remainder = self._shadow_buf[remainder_start:]
        self._shadow_buf = ""
        stripped = remainder.lstrip(" \t\r\n")
        if stripped:
            self._state = "START_TAG"
            self._opened_leading_ws = ""
            self._opened_buf = stripped
            self._process_start_tag(events)
        else:
            self._state = "AFTER_SHADOW_WS"

    def _process_in_shadow(self, events: list[ParsedStreamEvent], *, eof: bool = False) -> None:
        close_idx = self._find_real_shadow_close(eof=eof)
        if close_idx is None:
            if len(self._shadow_buf) <= self._max_shadow_chars:
                return
            close_idx = -1

        early_status, cut_idx, rem_idx, early_reason = self._find_early_shadow_boundary(
            close_idx=close_idx,
            eof=eof,
        )
        if early_status == "wait" and len(self._shadow_buf) <= self._max_shadow_chars:
            return
        if early_status == "close":
            self._finalize_shadow_exit(
                events,
                note_end=cut_idx,
                remainder_start=rem_idx,
                explicit_close=False,
                auto_reason=early_reason,
            )
            return

        if close_idx != -1:
            self._finalize_shadow_exit(
                events,
                note_end=close_idx,
                remainder_start=close_idx + len(CLOSE_TAG),
                explicit_close=True,
                auto_reason="",
            )
            return

        if len(self._shadow_buf) > self._max_shadow_chars:
            # Safety guard against a runaway unclosed `<shadow>` tag.
            self._finalize_shadow_exit(
                events,
                note_end=self._max_shadow_chars,
                remainder_start=self._max_shadow_chars,
                explicit_close=False,
                auto_reason="max_shadow_chars",
            )

    def extract_validated_opened_emotion(
        self,
        allowed_labels: Collection[str],
    ) -> tuple[str | None, str]:
        """Validate the captured start tag `opened: <slug>` against `allowed_labels`."""
        return validate_opened_emotion(self.opened_emotion_raw, allowed_labels)

    def extract_validated_emotion(
        self,
        allowed_labels: Collection[str],
    ) -> tuple[str | None, str, str]:
        """Validate end tag `<emotion>label | reasoning</emotion>` against `allowed_labels`.

        Returns `(label_or_none, reasoning_text, error_reason_if_invalid)`.
        """
        norm_allowed = {str(lbl or "").strip().lower() for lbl in allowed_labels if str(lbl or "").strip()}
        if self.malformed_emotion_tag:
            return None, "", "malformed_emotion_tag"
        if not self.emotion_tags_raw:
            return None, "", "missing_emotion_tag"
        if len(self.emotion_tags_raw) > 1:
            return None, "", f"multiple_emotion_tags ({len(self.emotion_tags_raw)})"

        raw_inner = " ".join((self.emotion_tags_raw[0] or "").split())
        if not raw_inner:
            return None, "", "empty_emotion_tag"

        label, reasoning = _parse_emotion_inner(raw_inner)
        if not label or not _VALID_EMOTION_SLUG_RE.fullmatch(label):
            raw_lbl = raw_inner.split("|", 1)[0] if "|" in raw_inner else raw_inner.split(":", 1)[0]
            return None, reasoning, f"malformed_emotion_label:{raw_lbl!r}"
        if label not in norm_allowed:
            return None, reasoning, f"unknown_emotion_label:{label!r}"
        return label, reasoning, ""
