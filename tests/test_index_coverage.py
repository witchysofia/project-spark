"""Index coverage tests modeled on Pattern §10 (`check_index`).

Verifies that casual, indirect human phrasing fires the right Tier 2 library
block ID against both isolated fixtures and the real `data/shelf/cue_index.md`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from companion.memory.router import (
    match_cue_blocks,
    parse_cue_index_text,
    render_cue_matches_block,
    route_phrase,
)


def check_index(
    route: Callable[[str], Any],
    cases: list[tuple[str, str]],
) -> list[dict[str, Any]]:
    """Pattern §10: evaluate `route(phrase)` against casual-phrasing expectations."""
    misses: list[dict[str, Any]] = []
    for phrase, expected in cases:
        got = route(phrase)
        got_id = getattr(got, "id", None)
        if got_id != expected:
            misses.append({"said": phrase, "wanted": expected, "got": got_id})
    return misses


SAMPLE_CUE_INDEX = """
# Cue Index (test fixture)
- `human` | Facts about Sofia | cues: sofia, about me, who i am, my schedule, my preferences, my life
- `project` | How this companion scaffold works | cues: how you work, your memory, your portraits, sqlite, django, htmx, shelf, architecture
- `mistakes` | Past mistakes and corrections | cues: what went wrong, that bug from before, earlier mistake, got wrong, correction, messed up
- `interests` | Grounded preoccupations and opinions | cues: what you care about, craftsmanship, nocturnal quiet, late hours, architecture history, human habits
"""


def test_check_index_resolves_casual_phrasing() -> None:
    entries = parse_cue_index_text(SAMPLE_CUE_INDEX)
    cases = [
        ("do you still remember my preferences?", "human"),
        ("wait, how does your memory actually work?", "project"),
        ("that bug from before where you got something wrong", "mistakes"),
        ("what do you actually like about late hours and craftsmanship?", "interests"),
    ]

    misses = check_index(lambda phrase: route_phrase(phrase, entries=entries), cases)
    assert misses == [], f"Index coverage misses: {misses}"


def test_check_index_reports_miss_when_cue_is_absent() -> None:
    entries = parse_cue_index_text(SAMPLE_CUE_INDEX)
    misses = check_index(
        lambda phrase: route_phrase(phrase, entries=entries),
        [("unindexed obscure topic xyzzy", "human")],
    )
    assert len(misses) == 1
    assert misses[0]["wanted"] == "human"
    assert misses[0]["got"] is None


def test_real_shelf_cue_index_coverage(tmp_path: Path) -> None:
    """Verify casual phrasing fires every starter Tier 2 block in starter `cue_index.example.md`."""
    from companion.memory.shelf import materialize_starter_shelf

    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    entries = parse_cue_index_text((shelf_dir / "cue_index.md").read_text(encoding="utf-8"))
    real_cases = [
        ("what do you actually know about me so far?", "human"),
        ("did I ever tell you my schedule or timezone?", "human"),
        ("remind me how your memory tiers and pixel art portraits work", "project"),
        ("why is the kill switch off by default?", "project"),
        ("remember that bug from before when something went wrong?", "mistakes"),
        ("did we write down a correction for that earlier mistake?", "mistakes"),
        ("why do you care about anything or what are your interests?", "interests"),
        ("what are your opinions on what draws your attention?", "interests"),
        ("who designed your appearance and portrait theme?", "origin"),
        ("have you changed your mind on your past stance?", "positions"),
        ("what did you argue in your positions before?", "positions"),
        ("do we have any loose threads or unfinished arguments to pick up?", "threads"),
    ]

    misses = check_index(lambda phrase: route_phrase(phrase, entries=entries), real_cases)
    assert misses == [], f"Starter cue_index coverage misses: {misses}"


def test_match_cue_blocks_handles_accents_and_avoids_stopword_noise(tmp_path: Path) -> None:
    import json
    from companion.memory.library import materialize_starter_library
    from companion.memory.shelf import materialize_starter_shelf

    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    # Add an isolated accent-folding cue & fact in tmp_path only
    (shelf_dir / "cue_index.md").write_text(
        (shelf_dir / "cue_index.md").read_text(encoding="utf-8")
        + "\n- `human` | Host facts | cues: florianopolis, city note\n",
        encoding="utf-8",
    )
    human_data = json.loads((lib_dir / "human.json").read_text(encoding="utf-8"))
    human_data["claims"].append(
        {
            "id": "human-city",
            "text": "Host lived in Florianopolis.",
            "evidence": "TOLD",
            "status": "active",
        }
    )
    (lib_dir / "human.json").write_text(json.dumps(human_data, indent=2), encoding="utf-8")

    # Accent folding: Florianópolis -> florianopolis
    accent_matches = match_cue_blocks(
        "It is rainy in Florianópolis today.",
        shelf_dir=shelf_dir,
        library_dir=lib_dir,
    )
    assert [m.id for m in accent_matches] == ["human"]
    assert accent_matches[0].loaded is True
    rendered = render_cue_matches_block(accent_matches, max_auto_load=2)
    assert "[CUE: human | matched: florianopolis] LOADED" in rendered
    assert "Host lived in Florianopolis." in rendered

    # Stopword phrases like "my work" / "how you work" must not false-trigger on "work".
    assert match_cue_blocks("does this code work?", shelf_dir=shelf_dir, library_dir=lib_dir) == []
    assert (
        match_cue_blocks(
            "Quiet evening, nothing much going on.",
            shelf_dir=shelf_dir,
            library_dir=lib_dir,
        )
        == []
    )


def test_match_cue_blocks_caps_autoload_and_marks_overflow_not_loaded(tmp_path: Path) -> None:
    from companion.memory.library import materialize_starter_library
    from companion.memory.shelf import materialize_starter_shelf

    shelf_dir = materialize_starter_shelf(tmp_path / "shelf")
    lib_dir = materialize_starter_library(tmp_path / "library")
    matches = match_cue_blocks(
        "Tell me about me, your sqlite portraits, your interests, and your past stance.",
        max_auto_load=2,
        shelf_dir=shelf_dir,
        library_dir=lib_dir,
    )
    assert len(matches) == 4
    loaded = [m for m in matches if m.loaded]
    overflow = [m for m in matches if not m.loaded]
    assert len(loaded) == 2
    assert len(overflow) == 2
    assert all(m.block is not None for m in loaded)
    assert all(m.block is None for m in overflow)

    rendered = render_cue_matches_block(matches, max_auto_load=2)
    assert "=== MATCHED CUES (DETERMINISTIC) ===" in rendered
    for m in loaded:
        assert f"[CUE: {m.id} |" in rendered
        assert "] LOADED" in rendered
        assert f"LIBRARY BLOCK: {m.id}" in rendered
    for m in overflow:
        assert f"[CUE: {m.id} |" in rendered
        assert "] NOT LOADED" in rendered
        assert f'— use `load_block("{m.id}")` to get it if you want.' in rendered
        assert f"LIBRARY BLOCK: {m.id}" not in rendered
