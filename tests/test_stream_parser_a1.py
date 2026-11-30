"""Tests for `A1` (`G2`) ShadowStreamParser hardening (backticked/fenced `<emotion>` literals and unclosed-tag safety)."""

from __future__ import annotations

import pytest

from companion.engine.stream_parser import ShadowStreamParser


def _parse_chunked(raw: str, chunk_size: int) -> tuple[ShadowStreamParser, str]:
    p = ShadowStreamParser()
    events = []
    for i in range(0, len(raw), chunk_size):
        events.extend(p.feed(raw[i : i + chunk_size]))
    events.extend(p.finish())
    tokens = "".join(e.text for e in events if e.kind == "token")
    return p, tokens


class TestA1EmotionParserHardening:
    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 7, 32])
    def test_backticked_emotion_literal_does_not_swallow_prose_or_break_end_tag(
        self, chunk_size: int
    ) -> None:
        raw = (
            "<shadow>Explaining the tag format.</shadow>\n"
            "opened: neutral\n"
            "The `<emotion>` tag sits at the tail, and ``<emotion>label | reason</emotion>`` "
            "is the full syntax.\n"
            "<emotion>satisfied | explained clearly</emotion>"
        )
        p, tokens = _parse_chunked(raw, chunk_size)

        assert p.opened_emotion_raw == "neutral"
        assert p.malformed_emotion_tag is False
        assert p.visible_text == (
            "The `<emotion>` tag sits at the tail, and ``<emotion>label | reason</emotion>`` "
            "is the full syntax."
        )
        assert "`<emotion>`" in tokens
        lbl, reason, err = p.extract_validated_emotion({"neutral", "satisfied"})
        assert lbl == "satisfied"
        assert reason == "explained clearly"
        assert err == ""

    @pytest.mark.parametrize("chunk_size", [1, 2, 5, 19])
    def test_fenced_code_block_emotion_literal_is_emitted_verbatim(self, chunk_size: int) -> None:
        raw = (
            "<shadow>Showing example.</shadow>\n"
            "opened: intrigued\n"
            "Example:\n"
            "```\n"
            "<emotion>intrigued | example inside fence</emotion>\n"
            "```\n"
            "That is the whole shape.\n"
            "<emotion>neutral | clear example</emotion>"
        )
        p, _ = _parse_chunked(raw, chunk_size)

        assert p.malformed_emotion_tag is False
        assert "<emotion>intrigued | example inside fence</emotion>" in p.visible_text
        assert "That is the whole shape." in p.visible_text
        lbl, reason, err = p.extract_validated_emotion({"neutral", "intrigued"})
        assert lbl == "neutral"
        assert reason == "clear example"
        assert err == ""

    @pytest.mark.parametrize("chunk_size", [1, 3, 13])
    def test_stray_unclosed_backtick_resets_at_paragraph_break_so_end_tag_still_parses(
        self, chunk_size: int
    ) -> None:
        raw = (
            "<shadow>Quick note.</shadow>\n"
            "Here is a stray ` backtick in paragraph one.\n\n"
            "Paragraph two closes cleanly.\n"
            "<emotion>happy | recovered across paragraph</emotion>"
        )
        p, _ = _parse_chunked(raw, chunk_size)

        assert "stray ` backtick" in p.visible_text
        assert "Paragraph two closes cleanly." in p.visible_text
        lbl, reason, err = p.extract_validated_emotion({"neutral", "happy"})
        assert lbl == "happy"
        assert reason == "recovered across paragraph"
        assert err == ""

    @pytest.mark.parametrize("chunk_size", [1, 4, 21])
    def test_unclosed_mid_prose_emotion_tag_never_deletes_prose_and_allows_real_end_tag(
        self, chunk_size: int
    ) -> None:
        raw = (
            "<shadow>Checking prose safety.</shadow>\n"
            "Sometimes I talk about the <emotion> tag without backticks.\n\n"
            "This entire second paragraph must never be swallowed.\n"
            "<emotion>satisfied | prose intact</emotion>"
        )
        p, _ = _parse_chunked(raw, chunk_size)

        assert p.malformed_emotion_tag is False
        assert "Sometimes I talk about the <emotion> tag without backticks." in p.visible_text
        assert "This entire second paragraph must never be swallowed." in p.visible_text
        lbl, reason, err = p.extract_validated_emotion({"neutral", "satisfied"})
        assert lbl == "satisfied"
        assert reason == "prose intact"
        assert err == ""

    @pytest.mark.parametrize("chunk_size", [1, 5, 32])
    def test_unclosed_mid_prose_over_400_chars_flushes_prose_instead_of_swallowing(
        self, chunk_size: int
    ) -> None:
        long_prose = "word " * 100  # 500 chars > max_emotion_chars (400)
        raw = (
            "<shadow>Long paragraph.</shadow>\n"
            f"Mentioning <emotion> mid-line: {long_prose.strip()}.\n"
            "<emotion>neutral | still parsed after flush</emotion>"
        )
        p, _ = _parse_chunked(raw, chunk_size)

        assert p.malformed_emotion_tag is False
        assert long_prose.strip() in p.visible_text
        lbl, reason, err = p.extract_validated_emotion({"neutral"})
        assert lbl == "neutral"
        assert reason == "still parsed after flush"
        assert err == ""

    @pytest.mark.parametrize("chunk_size", [1, 3, 17])
    def test_eof_truncated_closing_emotion_tag_recovers_valid_slug_without_leaking(
        self, chunk_size: int
    ) -> None:
        raw = (
            "<shadow>Close to max tokens.</shadow>\n"
            "opened: neutral\n"
            "Finished the answer cleanly.\n"
            "<emotion>wistful | cut off right before closing</emo"
        )
        p, tokens = _parse_chunked(raw, chunk_size)

        assert p.malformed_emotion_tag is False
        assert p.visible_text == "Finished the answer cleanly."
        assert "<emotion>" not in tokens
        assert "</emo" not in tokens
        lbl, reason, err = p.extract_validated_emotion({"neutral", "wistful"})
        assert lbl == "wistful"
        assert reason == "cut off right before closing"
        assert err == ""

    def test_eof_empty_unclosed_emotion_tag_still_flags_malformed_without_leaking(self) -> None:
        p, tokens = _parse_chunked("<shadow>Oops.</shadow>\nHi.\n<emotion>", 3)
        assert p.visible_text.rstrip() == "Hi."
        assert "<emotion>" not in tokens
        lbl, _, err = p.extract_validated_emotion({"neutral"})
        assert lbl is None
        assert err == "malformed_emotion_tag"
