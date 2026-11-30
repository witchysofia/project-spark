#!/usr/bin/env python
"""Isolated prompt-cache verification & live A0-0 soak summary harness (excluded from pytest).

Verifies A0-2 + A0-3 prefix-cache preservation without ever touching live `data/`:
- `--plan`: zero-API dry-run printing the 5-turn script, tier parity config, stepped
  eviction window `[30 .. 30 + N)`, and projected worst-case USD spend.
- `--run --tier <tier> --max-calls <N> --max-usd <USD>`: executes a 5-turn synthetic
  session inside a temporary isolated workspace via real `run_turn()`, enforcing hard
  call and USD stopcaps, then prints per-turn reported cache hit ratios and exact
  segment divergence offsets from the isolated `cache_telemetry.jsonl`.
- `--summarize-live`: read-only summary of live `data/stats/cache_telemetry.jsonl`
  comparing post-A0-3 steady-state (`session_turn_index >= 14`, `round_index == 0`)
  against the `38.1%` pre-A0-3 sliding-window baseline.

Usage:
    python evals/eval_prompt_cache.py --plan
    python evals/eval_prompt_cache.py --run --tier cheap --max-calls 8 --max-usd 0.10
    python evals/eval_prompt_cache.py --summarize-live
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from companion.auth import default_primary_speaker
from companion.config import (
    ModelTierConfig,
    load_companion_config,
    load_models_config,
)
from companion.engine.context_fit import (
    BASE_HISTORY_TURN_WINDOW,
    DEFAULT_STEPPED_EVICTION_CHUNK,
)
from companion.engine.prompt_layout import PROMPT_LAYOUT_VERSION
from companion.engine.turn_loop import run_turn
from companion.guards.db import create_session, create_turn, open_turns_db
from companion.llm.client import LLMClient
from companion.memory.cache_telemetry import (
    find_first_divergent_segment,
    load_cache_telemetry_events,
    summarize_cache_telemetry,
)
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf

BASELINE_STEADY_STATE_HIT_RATIO = 0.381

SYNTHETIC_FIVE_TURN_PROMPTS: tuple[str, ...] = (
    "Turn 1 cache check: reply in two concise sentences acknowledging the start of a five-turn continuity test.",
    "Turn 2 cache check: recall what we started in turn 1 and add one concrete observation about prefix caching.",
    "Turn 3 cache check: compare whole-turn stepped eviction against rolling LLM compaction in two sentences.",
    "Turn 4 cache check: note why Block 3 volatile timestamps belong adjacent to the incoming user message.",
    "Turn 5 cache check: summarize all four preceding points in three brief bullet points without calling tools.",
)

# Conservative USD / 1M token reference rates for spend-cap accounting.
_TIER_RATE_TABLE_USD_PER_M: dict[str, tuple[float, float, float]] = {
    # (cache_hit_in, cache_miss_in, output)
    "deepseek": (0.0036, 0.180, 0.720),
    "gemini": (0.150, 1.500, 7.500),
    "claude": (0.300, 3.000, 15.000),
    "default": (0.150, 1.500, 7.500),
}


def _rates_for_tier(tier: ModelTierConfig) -> tuple[float, float, float]:
    model_low = (tier.model or "").lower()
    if "deepseek" in model_low:
        return _TIER_RATE_TABLE_USD_PER_M["deepseek"]
    if "gemini" in model_low or tier.provider == "gemini":
        return _TIER_RATE_TABLE_USD_PER_M["gemini"]
    if "claude" in model_low or tier.provider == "anthropic":
        return _TIER_RATE_TABLE_USD_PER_M["claude"]
    return _TIER_RATE_TABLE_USD_PER_M["default"]


def estimate_call_usd(
    tier: ModelTierConfig,
    *,
    prompt_tokens: int,
    completion_tokens: int,
    cache_read_tokens: int | None,
) -> float:
    hit_rate, miss_rate, out_rate = _rates_for_tier(tier)
    pt = max(0, int(prompt_tokens))
    ct = max(0, int(completion_tokens))
    hits = max(0, int(cache_read_tokens or 0))
    misses = max(0, pt - hits)
    return (
        (hits / 1_000_000.0) * hit_rate
        + (misses / 1_000_000.0) * miss_rate
        + (ct / 1_000_000.0) * out_rate
    )


def _create_isolated_workspace(tmp_root: Path) -> dict[str, Path]:
    data_dir = tmp_root / "data"
    materialize_starter_shelf(data_dir / "shelf")
    materialize_starter_library(data_dir / "library")
    for sub in (
        "db",
        "drafts",
        "diary",
        "archive",
        "backups",
        "changes",
        "logs",
        "stats",
        "shelf_proposals",
        "objections",
        "suggestions",
    ):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    return {
        "data_dir": data_dir,
        "turns_db": data_dir / "db" / "turns.sqlite",
        "locks_db": data_dir / "db" / "locks.sqlite",
        "shelf_dir": data_dir / "shelf",
        "library_dir": data_dir / "library",
        "drafts_dir": data_dir / "drafts",
        "archive_dir": data_dir / "archive",
        "backups_dir": data_dir / "backups",
        "changes_dir": data_dir / "changes",
        "shelf_proposals_dir": data_dir / "shelf_proposals",
        "diary_dir": data_dir / "diary",
        "objections_dir": data_dir / "objections",
        "suggestions_dir": data_dir / "suggestions",
        "logs_dir": data_dir / "logs",
        "stats_dir": data_dir / "stats",
        "changelog_path": data_dir / "changelog.json",
    }


def run_plan(tier_id: str, *, max_calls: int, max_usd: float) -> int:
    models_cfg = load_models_config()
    tier = models_cfg.get_tier(tier_id)
    est_worst_case_usd = 5 * estimate_call_usd(
        tier,
        prompt_tokens=9500,
        completion_tokens=400,
        cache_read_tokens=0,
    )
    print("=== PROMPT-CACHE VERIFICATION PLAN (DRY RUN — 0 API CALLS) ===")
    print(f"Layout version:      {PROMPT_LAYOUT_VERSION}")
    print(
        f"Stepped eviction:    base_window={BASE_HISTORY_TURN_WINDOW}, "
        f"step_chunk={DEFAULT_STEPPED_EVICTION_CHUNK} (whole turns only, 0 summarization)"
    )
    print(
        f"Selected tier:       {tier.chip_id} | provider={tier.provider} | "
        f"model={tier.model} | context_window={tier.context_window_tokens}"
    )
    print(
        f"Parity flags:        instruction_style={tier.instruction_style} | "
        f"send_prompt_cache_key={tier.send_prompt_cache_key} | "
        f"supports_developer_role={tier.supports_developer_role}"
    )
    print(
        f"Budget guardrails:   --max-calls={max_calls} | --max-usd=${max_usd:.4f} | "
        f"est_5turn_0hit_upper_bound=${est_worst_case_usd:.4f}"
    )
    print("Synthetic 5-turn script (runs inside isolated temp dir; live data/ untouched):")
    for idx, prompt in enumerate(SYNTHETIC_FIVE_TURN_PROMPTS, start=1):
        print(f"  [{idx}/5] {prompt}")
    return 0


def run_live_isolated(
    tier_id: str,
    *,
    max_calls: int,
    max_usd: float,
) -> int:
    models_cfg = load_models_config()
    companion_cfg = load_companion_config()
    tier = models_cfg.get_tier(tier_id)
    speaker = default_primary_speaker(companion_cfg=companion_cfg)
    client = LLMClient()

    print(
        f"=== ISOLATED 5-TURN CACHE EVAL | tier={tier.chip_id} ({tier.model}) | "
        f"caps: max_calls={max_calls}, max_usd=${max_usd:.4f} ==="
    )

    with tempfile.TemporaryDirectory(prefix="project_v_cache_eval_") as tmp_str:
        ws = _create_isolated_workspace(Path(tmp_str))
        con = open_turns_db(ws["turns_db"])
        sess = create_session(con, title="Isolated Cache Eval", owner_username=speaker.username)
        con.close()

        calls_used = 0
        usd_spent = 0.0
        base_clock = dt.datetime(2026, 11, 28, 12, 0, 0, tzinfo=dt.timezone.utc)

        for idx, user_text in enumerate(SYNTHETIC_FIVE_TURN_PROMPTS, start=1):
            if calls_used >= max_calls:
                print(f"[HALT] Reached --max-calls={max_calls} before turn {idx}.")
                break
            if usd_spent >= max_usd:
                print(f"[HALT] Reached --max-usd=${max_usd:.4f} (spent=${usd_spent:.4f}) before turn {idx}.")
                break

            turn_now = base_clock + dt.timedelta(minutes=idx * 2)
            con = open_turns_db(ws["turns_db"])
            create_turn(
                con,
                session_id=sess["session_id"],
                role="user",
                content=user_text,
                started_at=turn_now.timestamp(),
                finished_at=turn_now.timestamp(),
            )
            pending = create_turn(
                con,
                session_id=sess["session_id"],
                role="assistant",
                status="pending",
                chip_id=tier.chip_id,
                started_at=turn_now.timestamp() + 1.0,
            )
            con.close()

            before_events = len(load_cache_telemetry_events(stats_dir=ws["stats_dir"]))
            list(
                run_turn(
                    session_id=sess["session_id"],
                    turn_id=pending["turn_id"],
                    tier_id=tier_id,
                    speaker=speaker,
                    client=client,
                    models_cfg=models_cfg,
                    turns_db_path=ws["turns_db"],
                    locks_db_path=ws["locks_db"],
                    shelf_dir=ws["shelf_dir"],
                    library_dir=ws["library_dir"],
                    drafts_dir=ws["drafts_dir"],
                    archive_dir=ws["archive_dir"],
                    backups_dir=ws["backups_dir"],
                    changes_dir=ws["changes_dir"],
                    shelf_proposals_dir=ws["shelf_proposals_dir"],
                    diary_dir=ws["diary_dir"],
                    objections_dir=ws["objections_dir"],
                    suggestions_dir=ws["suggestions_dir"],
                    logs_dir=ws["logs_dir"],
                    stats_dir=ws["stats_dir"],
                    changelog_path=ws["changelog_path"],
                    now_fn=lambda t=turn_now: t,
                )
            )
            all_events = load_cache_telemetry_events(stats_dir=ws["stats_dir"])
            new_events = all_events[before_events:]
            for ev in new_events:
                calls_used += 1
                usd_spent += estimate_call_usd(
                    tier,
                    prompt_tokens=int(ev.get("prompt_tokens") or 0),
                    completion_tokens=int(ev.get("completion_tokens") or 0),
                    cache_read_tokens=ev.get("cache_read_tokens"),
                )

        events = load_cache_telemetry_events(stats_dir=ws["stats_dir"])
        print(f"\nCompleted {calls_used} call(s) | est_usd=${usd_spent:.6f}")
        print("-" * 92)
        prev_segs: list[dict[str, Any]] | None = None
        for ev in events:
            ratio = ev.get("cache_hit_ratio")
            ratio_str = f"{ratio * 100:.1f}%" if isinstance(ratio, (int, float)) else "n/a"
            div = (
                find_first_divergent_segment(prev_segs, ev.get("prompt_segments") or [])
                if prev_segs is not None
                else None
            )
            div_str = (
                f"{div['curr_name']}@{div['byte_offset']}" if div is not None else "baseline"
            )
            print(
                f"ti={ev['session_turn_index']} r={ev['round_index']} | "
                f"pt={ev['prompt_tokens']} hit={ev['cache_read_tokens']} ({ratio_str}) | "
                f"status={ev['cache_reporting_status']} | first_diff={div_str}"
            )
            prev_segs = ev.get("prompt_segments") or []

        summary = summarize_cache_telemetry(stats_dir=ws["stats_dir"])
        print("-" * 92)
        print(json.dumps(summary, indent=2))
    return 0


def summarize_live_soak() -> int:
    """Compare live `data/stats/cache_telemetry.jsonl` steady-state hits against 38.1% baseline."""
    events = load_cache_telemetry_events()
    overall = summarize_cache_telemetry()
    steady = [
        ev
        for ev in events
        if ev.get("layout_version") == PROMPT_LAYOUT_VERSION
        and int(ev.get("session_turn_index") or 0) >= 14
        and int(ev.get("round_index") or 0) == 0
        and ev.get("cache_read_tokens") is not None
    ]
    steady_pt = sum(int(ev.get("prompt_tokens") or 0) for ev in steady)
    steady_cr = sum(int(ev.get("cache_read_tokens") or 0) for ev in steady)
    steady_ratio = (steady_cr / steady_pt) if steady_pt > 0 else None

    print("=== LIVE A0-0 CACHE TELEMETRY SOAK SUMMARY ===")
    print(f"Total recorded calls:              {overall['total_calls']}")
    print(f"Steady-state slice (ti>=14, r=0):  n={len(steady)}")
    if steady_ratio is not None:
        delta_pp = (steady_ratio - BASELINE_STEADY_STATE_HIT_RATIO) * 100.0
        print(
            f"Steady-state effective cache hit:  {steady_ratio * 100:.1f}% "
            f"(vs 38.1% pre-A0-3 baseline: {delta_pp:+.1f} pp)"
        )
    else:
        print("Steady-state effective cache hit:  no reported steady-state calls yet")
    print(json.dumps(overall, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Isolated 5-turn prompt-cache verification & live A0-0 soak summary."
    )
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--plan",
        action="store_true",
        help="Dry-run plan printing the 5-turn script and cost upper bound (0 API calls).",
    )
    mode.add_argument(
        "--run",
        action="store_true",
        help="Execute the 5-turn conversation in an isolated temp workspace.",
    )
    mode.add_argument(
        "--summarize-live",
        action="store_true",
        help="Read-only summary of live data/stats/cache_telemetry.jsonl vs 38.1% baseline.",
    )
    parser.add_argument("--tier", default="cheap", help="Tier ID from config/models.json.")
    parser.add_argument(
        "--max-calls",
        type=int,
        default=8,
        help="Hard ceiling on LLM calls during --run (default: 8).",
    )
    parser.add_argument(
        "--max-usd",
        type=float,
        default=0.15,
        help="Hard ceiling on estimated USD spend during --run (default: 0.15).",
    )
    args = parser.parse_args()

    if args.plan:
        return run_plan(args.tier, max_calls=max(1, args.max_calls), max_usd=max(0.01, args.max_usd))
    if args.summarize_live:
        return summarize_live_soak()
    return run_live_isolated(
        args.tier,
        max_calls=max(1, args.max_calls),
        max_usd=max(0.01, args.max_usd),
    )


if __name__ == "__main__":
    raise SystemExit(main())
