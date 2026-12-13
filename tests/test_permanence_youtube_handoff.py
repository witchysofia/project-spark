"""Tests for Permanence P5: search_youtube, 20m/day quota + 10m auto-clip, single-round video-chip handoff, and trace pinning."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from companion.config import ModelTierConfig, ModelsConfig
from companion.engine.permanence import run_permanence_cycle
from companion.llm.client import CompletionResult, ToolCall
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.thinking_store import read_watching_thinking
from companion.security.untrusted import UrlProvenanceAllowlist
from companion.tools.youtube import (
    compute_permanence_clip_window,
    get_permanence_youtube_daily_usage,
    record_permanence_youtube_watch_seconds,
    search_youtube,
)


def _models_with_video() -> ModelsConfig:
    cheap = ModelTierConfig(
        chip_id="cheap",
        provider="openai_compatible",
        model="deepseek-cheap",
        endpoint="http://localhost:1",
        api_key_env="",
        max_tokens=1024,
        temperature=0.5,
        supports_vision=False,
        supports_video=False,
    )
    premium = ModelTierConfig(
        chip_id="premium",
        provider="gemini",
        model="gemini-3.8-flash",
        endpoint="https://generativelanguage.googleapis.com/v1beta/models",
        api_key_env="",
        max_tokens=2048,
        temperature=0.5,
        supports_vision=True,
        supports_video=True,
    )
    return ModelsConfig(
        default_chat_tier="cheap",
        background_jobs={"self_reflection": "cheap"},
        tiers={"cheap": cheap, "premium": premium},
    )


def _write_basic_workspace(tmp_path: Path) -> tuple[Path, Path, Path]:
    shelf = materialize_starter_shelf(tmp_path / "shelf")
    lib = materialize_starter_library(tmp_path / "library")
    comp_cfg = tmp_path / "companion.json"
    comp_cfg.write_text(
        json.dumps(
            {
                "name": "Companion",
                "timezone": "UTC",
                "portrait_scale": 1,
                "shelf_token_cap": 4500,
                "primary_username": "host",
                "primary_display_name": "Host",
            }
        ),
        encoding="utf-8",
    )
    return shelf, lib, comp_cfg


def test_compute_permanence_clip_window_10m_autoclip_and_20m_daily_quota() -> None:
    # 1. Short 4-minute song -> no clip, bills 240s
    short = compute_permanence_clip_window(
        video_duration_seconds=240,
        max_watch_seconds=600,
        remaining_daily_seconds=1200,
    )
    assert short["allowed"] is True
    assert short["auto_clipped"] is False
    assert short["watched_seconds"] == 240
    assert short["start_offset"] is None and short["end_offset"] is None
    assert short["has_more_video"] is False

    # 2. 45-minute lecture -> auto-clipped to 0s..600s (10 min), tells resident where to resume
    long_vid = compute_permanence_clip_window(
        video_duration_seconds=2700,
        max_watch_seconds=600,
        remaining_daily_seconds=1200,
    )
    assert long_vid["allowed"] is True
    assert long_vid["auto_clipped"] is True
    assert long_vid["clip_reason"] == "per_watch_max_duration"
    assert long_vid["start_offset"] == "0s"
    assert long_vid["end_offset"] == "600s"
    assert long_vid["watched_seconds"] == 600
    assert long_vid["has_more_video"] is True
    assert long_vid["resume_from_offset"] == "600s"

    # 3. Remaining daily quota only 240s -> auto-clips to remaining 240s from start_offset
    low_quota = compute_permanence_clip_window(
        start_offset="600s",
        video_duration_seconds=2700,
        max_watch_seconds=600,
        remaining_daily_seconds=240,
    )
    assert low_quota["allowed"] is True
    assert low_quota["auto_clipped"] is True
    assert low_quota["clip_reason"] == "daily_quota_remaining"
    assert low_quota["start_offset"] == "600s"
    assert low_quota["end_offset"] == "840s"
    assert low_quota["watched_seconds"] == 240
    assert low_quota["resume_from_offset"] == "840s"

    # 4. Unknown duration -> fail-safe auto-clip to 600s
    unk = compute_permanence_clip_window(
        video_duration_seconds=None,
        max_watch_seconds=600,
        remaining_daily_seconds=1200,
    )
    assert unk["allowed"] is True
    assert unk["auto_clipped"] is True
    assert unk["clip_reason"] == "unknown_duration_capped"
    assert unk["start_offset"] == "0s"
    assert unk["end_offset"] == "600s"
    assert unk["watched_seconds"] == 600

    # 5. Zero remaining quota -> hard refused
    zero = compute_permanence_clip_window(
        video_duration_seconds=180,
        max_watch_seconds=600,
        remaining_daily_seconds=0,
    )
    assert zero["allowed"] is False
    assert zero["error_code"] == "daily_quota_exhausted"


def test_search_youtube_seeds_allowlist_and_fences_output() -> None:
    allowlist = UrlProvenanceAllowlist()

    def _fake_searcher(query: str, max_results: int) -> list[dict[str, Any]]:
        assert query == "organ fugue"
        assert max_results == 3
        return [
            {
                "id": "dQw4w9WgXcQ",
                "title": "Fugue in D Minor",
                "channel": "Archive Organ",
                "duration": 540,
                "view_count": 12345,
            }
        ]

    res = search_youtube(
        query="organ fugue",
        max_results=3,
        allowlist=allowlist,
        ytdlp_searcher=_fake_searcher,
    )
    assert res["ok"] is True
    assert res["count"] == 1
    assert res["results"][0]["duration_seconds"] == 540
    assert "<external_data" in res["fenced_content"]
    assert allowlist.check_url("https://www.youtube.com/watch?v=dQw4w9WgXcQ")[0] is True


def test_permanence_single_round_video_handoff_autoclip_trace_pin_and_return_to_cheap(
    tmp_path: Path,
) -> None:
    shelf, lib, comp_cfg = _write_basic_workspace(tmp_path)
    models = _models_with_video()
    assert models.get_video_tier() is not None
    assert models.get_video_tier().chip_id == "premium"

    def _fake_searcher(_query: str, _max_results: int) -> list[dict[str, Any]]:
        return [
            {
                "id": "abcDEF12345",
                "title": "45-Minute Lecture on Automata",
                "channel": "Science Channel",
                "duration": 2700,  # 45 minutes -> must auto-clip to 10m (600s)!
                "view_count": 9000,
            }
        ]

    call_log: list[dict[str, Any]] = []

    class _HandoffLLM:
        def __init__(self) -> None:
            self.step = 0

        def complete(
            self,
            tier: Any,
            *,
            system_prompt: str,
            messages: list[dict[str, Any]],
            tools: Any = None,
            include_thoughts: bool = False,
        ) -> CompletionResult:
            self.step += 1
            has_video_attachment = any(bool(m.get("videos")) for m in messages if isinstance(m, dict))
            video_payloads = [m.get("videos") for m in messages if isinstance(m, dict) and m.get("videos")]
            call_log.append(
                {
                    "step": self.step,
                    "chip_id": tier.chip_id,
                    "include_thoughts": include_thoughts,
                    "has_video": has_video_attachment,
                    "videos": video_payloads,
                }
            )
            if self.step == 1:
                return CompletionResult(
                    content="",
                    tool_calls=(
                        ToolCall(id="s1", name="search_youtube", arguments={"query": "automata lecture"}),
                    ),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=50,
                    completion_tokens=20,
                    finish_reason="tool_calls",
                )
            if self.step == 2:
                return CompletionResult(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="w1",
                            name="watch_youtube",
                            arguments={"url": "https://www.youtube.com/watch?v=abcDEF12345"},
                        ),
                    ),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=60,
                    completion_tokens=20,
                    finish_reason="tool_calls",
                )
            if self.step == 3:
                # THIS IS THE SINGLE VIDEO HANDOFF ROUND ON PREMIUM!
                return CompletionResult(
                    content="",
                    reasoning_content="The opening ten minutes explain escapement gears with vivid brass models.",
                    tool_calls=(
                        ToolCall(
                            id="r1",
                            name="record_watching",
                            arguments={
                                "source_url": "https://www.youtube.com/watch?v=abcDEF12345",
                                "title": "45-Minute Lecture on Automata (first 10m)",
                                "summary": "Covers early clockwork escapement mechanisms in the first 10 minutes.",
                                "companion_take": "The mechanical demonstrations made the torque feedback click.",
                                "share_worthy": True,
                            },
                        ),
                    ),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=300,
                    completion_tokens=80,
                    thinking_tokens=45,
                    finish_reason="tool_calls",
                )
            # Round 4 MUST be back on cheap with ZERO video payload attached!
            return CompletionResult(
                content='{"decision": "done", "activity": "tech_study", "note": "Watched opening 10m and recorded."}',
                tool_calls=(),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=70,
                completion_tokens=25,
                finish_reason="stop",
            )

    now = dt.datetime(2026, 12, 13, 15, 0, tzinfo=dt.timezone.utc)
    res = run_permanence_cycle(
        trigger="pulse",
        client=_HandoffLLM(),
        models_cfg=models,
        turns_db_path=tmp_path / "db" / "turns.sqlite",
        locks_db_path=tmp_path / "db" / "locks.sqlite",
        shelf_dir=shelf,
        library_dir=lib,
        archive_dir=tmp_path / "archive",
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
        cache_dir=tmp_path / "cache",
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
        logs_dir=tmp_path / "logs",
        thinking_dir=tmp_path / "thinking",
        companion_cfg_path=comp_cfg,
        youtube_searcher=_fake_searcher,
        now_fn=lambda: now,
    )

    assert res.ran is True
    assert res.reason == "recorded"
    assert len(res.recorded_ids) == 1

    # Verify exact chip trajectory: cheap -> cheap -> premium (with video + thoughts) -> cheap (video stripped!)
    assert [c["chip_id"] for c in call_log] == ["cheap", "cheap", "premium", "cheap"]
    assert [c["has_video"] for c in call_log] == [False, False, True, False]
    assert [c["include_thoughts"] for c in call_log] == [False, False, True, False]
    attached_clip = call_log[2]["videos"][0][0]
    assert attached_clip["start_offset"] == "0s"
    assert attached_clip["end_offset"] == "600s"

    # Verify 20m/day quota ledger debited 600s -> 600s remaining
    quota = get_permanence_youtube_daily_usage(stats_dir=tmp_path / "stats", timezone_name="UTC", now_utc=now)
    assert quota["seconds_used"] == 600
    assert quota["seconds_remaining"] == 600

    # Verify watching_log entry forced unattended provenance + pinned native thinking trace!
    wlog = json.loads((lib / "watching_log.json").read_text(encoding="utf-8"))
    assert len(wlog["claims"]) == 1
    entry = wlog["claims"][0]
    assert entry["origin"] == "permanence_unattended"
    assert entry["human_reviewed"] is False
    assert entry["processing_mode"] == "direct"
    assert len(entry.get("watch_thoughts") or []) == 1

    pinned = read_watching_thinking(
        entry["id"],
        thinking_dir=tmp_path / "thinking",
        library_dir=lib,
        archive_dir=tmp_path / "archive",
    )
    assert pinned["status"] == "ok"
    assert "escapement gears" in pinned["artifacts"][0]["rounds"][0]["text"]


def test_permanence_youtube_respects_daily_quota_and_off_switch(tmp_path: Path) -> None:
    shelf, lib, comp_cfg = _write_basic_workspace(tmp_path)
    models = _models_with_video()
    now = dt.datetime(2026, 12, 13, 15, 0, tzinfo=dt.timezone.utc)

    # Pre-exhaust today's 20m (1200s) quota -> watch_youtube must refuse cleanly!
    record_permanence_youtube_watch_seconds(
        video_id="prev1234567",
        url="https://www.youtube.com/watch?v=prev1234567",
        watched_seconds=1200,
        stats_dir=tmp_path / "stats",
        timezone_name="UTC",
        now_utc=now,
    )

    watch_tool_outputs: list[dict[str, Any]] = []

    class _QuotaLLM:
        def __init__(self) -> None:
            self.step = 0

        def complete(
            self,
            tier: Any,
            *,
            system_prompt: str,
            messages: list[dict[str, Any]],
            tools: Any = None,
            include_thoughts: bool = False,
        ) -> CompletionResult:
            self.step += 1
            for m in messages:
                if m.get("role") == "tool" and m.get("name") == "watch_youtube":
                    watch_tool_outputs.append(json.loads(m["content"]))
            if self.step == 1:
                return CompletionResult(
                    content="",
                    tool_calls=(
                        ToolCall(
                            id="w1",
                            name="watch_youtube",
                            arguments={"url": "https://www.youtube.com/watch?v=abcDEF12345"},
                        ),
                    ),
                    chip_id=tier.chip_id,
                    model=tier.model,
                    endpoint=tier.endpoint,
                    prompt_tokens=20,
                    completion_tokens=10,
                    finish_reason="tool_calls",
                )
            return CompletionResult(
                content='{"decision": "silence", "activity": "none", "skip_reason": "Daily quota used."}',
                tool_calls=(),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=20,
                completion_tokens=10,
                finish_reason="stop",
            )

    run_permanence_cycle(
        trigger="pulse",
        client=_QuotaLLM(),
        models_cfg=models,
        turns_db_path=tmp_path / "db" / "turns.sqlite",
        locks_db_path=tmp_path / "db" / "locks.sqlite",
        shelf_dir=shelf,
        library_dir=lib,
        stats_dir=tmp_path / "stats",
        switches_dir=tmp_path / "switches",
        logs_dir=tmp_path / "logs",
        companion_cfg_path=comp_cfg,
        youtube_duration_prober=lambda _u: 300,
        now_fn=lambda: now,
    )
    assert len(watch_tool_outputs) == 1
    assert watch_tool_outputs[0]["ok"] is False
    assert watch_tool_outputs[0]["error_code"] == "daily_quota_exhausted"

    # Now test watch_youtube.OFF -> neither search_youtube nor watch_youtube nor record_watching is mounted!
    sw_dir = tmp_path / "switches"
    sw_dir.mkdir(parents=True, exist_ok=True)
    (sw_dir / "watch_youtube.OFF").write_text("off", encoding="utf-8")

    mounted_off: list[set[str]] = []

    class _InspectLLM:
        def complete(
            self, tier: Any, *, system_prompt: str, messages: list[dict[str, Any]], tools: Any = None
        ) -> CompletionResult:
            if tools:
                mounted_off.append({t["name"] for t in tools})
            return CompletionResult(
                content='{"decision": "silence", "activity": "none", "skip_reason": "Quiet."}',
                tool_calls=(),
                chip_id=tier.chip_id,
                model=tier.model,
                endpoint=tier.endpoint,
                prompt_tokens=10,
                completion_tokens=10,
                finish_reason="stop",
            )

    run_permanence_cycle(
        trigger="pulse",
        client=_InspectLLM(),
        models_cfg=models,
        turns_db_path=tmp_path / "db" / "turns.sqlite",
        locks_db_path=tmp_path / "db" / "locks.sqlite",
        shelf_dir=shelf,
        library_dir=lib,
        stats_dir=tmp_path / "stats",
        switches_dir=sw_dir,
        logs_dir=tmp_path / "logs",
        companion_cfg_path=comp_cfg,
        now_fn=lambda: now,
    )
    assert mounted_off
    assert {"search_youtube", "watch_youtube", "record_watching"}.isdisjoint(mounted_off[0])
