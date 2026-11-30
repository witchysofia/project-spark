"""Isolated tests for Phase 02e: epoch-pinned stepped eviction, token fitting, & thin prompt layout slots."""

from __future__ import annotations

from companion.auth import SpeakerIdentity
from companion.engine.context_fit import (
    BASE_HISTORY_TURN_WINDOW,
    DEFAULT_STEPPED_EVICTION_CHUNK,
    IMAGE_TOKEN_ESTIMATE,
    compute_stepped_window_floor,
    estimate_message_tokens,
    estimate_text_tokens,
    fit_history_groups,
    group_history_turns,
    shrink_history_groups_on_overflow,
    slice_stepped_history,
)
from companion.engine.prompt_layout import (
    assemble_turn_prompt,
    wrap_shelf_for_instruction_style,
)


def test_context_fit_stepped_eviction_preserves_prefix_cache_without_summarization() -> None:
    """Epoch-pinned stepped eviction keeps Block 2 prefix byte-identical for N=10 turns & never summarizes."""
    assert BASE_HISTORY_TURN_WINDOW == 30
    assert DEFAULT_STEPPED_EVICTION_CHUNK == 10

    # Floor stays 0 for 0..39, jumps to 10 at 40..49, jumps to 20 at 50..59.
    assert compute_stepped_window_floor(0) == 0
    assert compute_stepped_window_floor(30) == 0
    assert compute_stepped_window_floor(39) == 0
    assert compute_stepped_window_floor(40) == 10
    assert compute_stepped_window_floor(49) == 10
    assert compute_stepped_window_floor(50) == 20

    all_rows = [
        {"turn_id": f"t_{i:03d}", "role": "user" if i % 2 == 0 else "assistant", "content": f"Verbatim turn {i}"}
        for i in range(60)
    ]

    # Across turns 30..39, every new slice starts with the EXACT same turn_id ("t_000") and
    # strictly extends the previous slice (100% prefix match!).
    prev_slice, prev_dropped = slice_stepped_history(all_rows[:30])
    assert prev_dropped == 0
    assert len(prev_slice) == 30
    for total in range(31, 40):
        curr_slice, dropped = slice_stepped_history(all_rows[:total])
        assert dropped == 0
        assert len(curr_slice) == total
        assert curr_slice[: len(prev_slice)] == prev_slice
        prev_slice = curr_slice

    # At total=40, exactly 10 whole turns drop cleanly from the front (NO summary row inserted!).
    slice_40, dropped_40 = slice_stepped_history(all_rows[:40])
    assert dropped_40 == 10
    assert len(slice_40) == 30
    assert slice_40[0]["turn_id"] == "t_010"
    assert slice_40[-1]["turn_id"] == "t_039"
    assert all(row["content"].startswith("Verbatim turn ") for row in slice_40)

    # Across turns 41..49, floor stays pinned at 10 -> 9 consecutive turns share byte-identical prefix!
    prev_40 = slice_40
    for total in range(41, 50):
        curr_slice, dropped = slice_stepped_history(all_rows[:total])
        assert dropped == 10
        assert curr_slice[: len(prev_40)] == prev_40
        prev_40 = curr_slice

    # At total=50, floor advances to 20 -> drops turns 10..19 as one whole-turn chunk.
    slice_50, dropped_50 = slice_stepped_history(all_rows[:50])
    assert dropped_50 == 20
    assert len(slice_50) == 30
    assert slice_50[0]["turn_id"] == "t_020"


def test_token_estimation_ascii_non_ascii_and_images_and_turn_group_fitting() -> None:
    # ASCII: ceil(8 / 4) = 2; non-ASCII: 3 CJK chars = 3 -> total 5.
    assert estimate_text_tokens("abcdefgh") == 2
    assert estimate_text_tokens("日本語") == 3
    assert estimate_text_tokens("abcd日本語") == 1 + 3

    # Image estimate adds exactly 1024 tokens per attached image.
    plain_tok = estimate_message_tokens({"role": "user", "content": "Look at this."})
    img_tok = estimate_message_tokens(
        {
            "role": "user",
            "content": "Look at this.",
            "images": [
                {"mime_type": "image/jpeg", "data_b64": "AAAA"},
                {"mime_type": "image/png", "data_b64": "BBBB"},
            ],
        }
    )
    assert img_tok - plain_tok == 2 * IMAGE_TOKEN_ESTIMATE

    # Tool-call / tool-result chain stays grouped atomically with its triggering user turn.
    history = [
        {"role": "user", "content": "First question " + ("a" * 200)},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": "c1", "name": "load_block", "arguments": {"block_id": "interests"}}],
        },
        {"role": "tool", "tool_call_id": "c1", "name": "load_block", "content": '{"found": true}'},
        {"role": "assistant", "content": "First answer " + ("b" * 200)},
        {"role": "user", "content": "Second short question"},
        {"role": "assistant", "content": "Second short answer"},
    ]
    groups = group_history_turns(history)
    assert len(groups) == 2
    assert len(groups[0]) == 4  # user + assistant(tool_calls) + tool + assistant
    assert len(groups[1]) == 2  # user + assistant

    # Tight budget drops Group 0 atomically (all 4 messages) and preserves Group 1 intact!
    g1_tokens = sum(estimate_message_tokens(m) for m in groups[1])
    kept, dropped = fit_history_groups(history, max_history_tokens=g1_tokens + 5)
    assert dropped == 4
    assert kept == groups[1]
    assert all(m["role"] != "tool" for m in kept)  # no orphaned tool messages!

    # Overflow shrink drops oldest half of turn groups cleanly.
    shrunk, shrunk_dropped = shrink_history_groups_on_overflow(history)
    assert shrunk_dropped == 4
    assert shrunk == groups[1]


def test_prompt_layout_anthropic_thin_wrapper_and_block3_slots_keep_block1_clean() -> None:
    raw_shelf = (
        "=== SHELF: charter.md ===\nClause I stays verbatim.\n\n"
        "=== SHELF: stance.md ===\nDirect and candid."
    )
    # Standard style is strictly byte-identical.
    assert wrap_shelf_for_instruction_style(raw_shelf, instruction_style="standard") == raw_shelf

    # Anthropic style wraps thinly in <shelf_file name="..."> with zero prose modification.
    wrapped = wrap_shelf_for_instruction_style(raw_shelf, instruction_style="anthropic")
    assert '<shelf_file name="charter.md">\nClause I stays verbatim.\n</shelf_file>' in wrapped
    assert '<shelf_file name="stance.md">\nDirect and candid.\n</shelf_file>' in wrapped

    speaker = SpeakerIdentity(username="host", display_name="the primary host", is_primary=True)
    assembled_std = assemble_turn_prompt(
        shelf_text=raw_shelf,
        speaker=speaker,
        allowed_emotion_labels=["neutral", "intrigued"],
        tool_names=["load_block"],
        messages=[{"role": "user", "content": "Hello"}],
        prior_completed_turns=42,
        person_notes_exists=True,
        clock_block="=== RUNTIME CLOCK (MEASURED) ===\nutc: 2026-12-02T12:00:00Z",
        carryover_block="",
        shelf_proposals_notice="",
        anchor_notice="",
        changelog_block="",
        matched_cues_block="",
        inventory_block="=== RUNTIME INVENTORY (MEASURED) ===\npending_drafts: 0",
        instruction_style="standard",
        history_window_trimmed_note="=== HISTORY WINDOW (MEASURED) ===\n10 older whole turns omitted; call read_session_turns if needed.",
        active_suppressions_note="=== ACTIVE SUPPRESSIONS (OPERATIONAL) ===\nnone",
    )
    # Block 1 has ZERO volatile trim/suppression notes; both live cleanly inside Block 3 <turn_context>!
    assert "HISTORY WINDOW" not in assembled_std.system_prompt
    assert "ACTIVE SUPPRESSIONS" not in assembled_std.system_prompt
    assert "=== HISTORY WINDOW (MEASURED) ===" in assembled_std.turn_context_block
    assert "=== ACTIVE SUPPRESSIONS (OPERATIONAL) ===" in assembled_std.turn_context_block
    assert "Invoke tools directly via structured tool_use blocks" not in assembled_std.system_prompt

    assembled_anth = assemble_turn_prompt(
        shelf_text=raw_shelf,
        speaker=speaker,
        allowed_emotion_labels=["neutral"],
        tool_names=["load_block"],
        messages=[{"role": "user", "content": "Hello"}],
        prior_completed_turns=0,
        person_notes_exists=False,
        clock_block="=== RUNTIME CLOCK (MEASURED) ===\nutc: 2026-12-02T12:00:00Z",
        carryover_block="",
        shelf_proposals_notice="",
        anchor_notice="",
        changelog_block="",
        matched_cues_block="",
        inventory_block="",
        instruction_style="anthropic",
    )
    assert '<shelf_file name="charter.md">' in assembled_anth.system_prompt
    assert "Invoke tools directly via structured tool_use blocks when needed; emit plain text otherwise." in assembled_anth.system_prompt
