"""Deprecated compatibility shim — `dreamcycle` was renamed to `tune` (`sug_5f1925f2ab6c`).

Import directly from `companion.engine.tune` in all new code. All legacy public and
test-imported symbols are re-exported here without duplicating logic.
"""

from __future__ import annotations

from companion.engine.tune import (
    MAX_TUNE_OPS as MAX_DREAMCYCLE_OPS,
    MAX_TUNE_TOOL_ROUNDS as MAX_DREAMCYCLE_TOOL_ROUNDS,
    SPOTLIGHT_TIER2_QUOTA_EVERY_N,
    STALE_EXEMPT_BLOCKS,
    TUNE_LOCK_KEY as DREAMCYCLE_LOCK_KEY,
    TuneResult as DreamcycleResult,
    _META_TUNE_LAST_SIG as _META_DREAMCYCLE_LAST_SIG,
    _META_TUNE_LAST_TS as _META_DREAMCYCLE_LAST_TS,
    _TUNE_SYSTEM_SUFFIX as _DREAMCYCLE_SYSTEM_SUFFIX,
    _render_block_with_ages,
    _run_tune_completion as _run_dreamcycle_completion,
    _sample_tune_associations as _sample_dreamcycle_associations,
    compute_tune_shelf_fingerprint as compute_dreamcycle_shelf_fingerprint,
    run_tune as run_dreamcycle,
)

__all__ = [
    "DREAMCYCLE_LOCK_KEY",
    "DreamcycleResult",
    "MAX_DREAMCYCLE_OPS",
    "MAX_DREAMCYCLE_TOOL_ROUNDS",
    "SPOTLIGHT_TIER2_QUOTA_EVERY_N",
    "STALE_EXEMPT_BLOCKS",
    "_DREAMCYCLE_SYSTEM_SUFFIX",
    "_META_DREAMCYCLE_LAST_SIG",
    "_META_DREAMCYCLE_LAST_TS",
    "_render_block_with_ages",
    "_run_dreamcycle_completion",
    "_sample_dreamcycle_associations",
    "compute_dreamcycle_shelf_fingerprint",
    "run_dreamcycle",
]
