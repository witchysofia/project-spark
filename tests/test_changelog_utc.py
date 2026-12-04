"""Tests for true UTC `Z` normalization in `data/changelog.json` (`sug_5be456555cb7`)."""

from __future__ import annotations

import json
from pathlib import Path

from companion.memory.changelog import (
    ChangelogEvent,
    _normalize_timestamp_utc,
    load_changelog_events,
    render_unseen_changelog_block,
    sync_changelog,
)


class TestChangelogUtcNormalization:
    def test_normalize_timestamp_utc_converts_local_offsets_to_z(self) -> None:
        assert _normalize_timestamp_utc("2026-12-04T15:48:58-03:00") == "2026-12-04T18:48:58Z"
        assert _normalize_timestamp_utc("2026-12-04T15:53:58-03:00") == "2026-12-04T18:53:58Z"
        assert _normalize_timestamp_utc("2026-12-04T23:30:00-03:00") == "2026-12-05T02:30:00Z"
        assert _normalize_timestamp_utc("2026-12-04T18:48:58Z") == "2026-12-04T18:48:58Z"
        assert _normalize_timestamp_utc("2026-12-04T18:48:58+00:00") == "2026-12-04T18:48:58Z"

    def test_sync_changelog_backfills_existing_offset_timestamps_in_place(self, tmp_path: Path) -> None:
        cl_path = tmp_path / "data" / "changelog.json"
        cl_path.parent.mkdir(parents=True, exist_ok=True)
        cl_path.write_text(
            json.dumps(
                {
                    "last_synced_sha": "abc1234",
                    "config_hashes": {},
                    "config_snapshots": {},
                    "events": [
                        {
                            "id": "git:9d55e83",
                            "timestamp_utc": "2026-12-04T15:48:58-03:00",
                            "source": "git_commit",
                            "title": "fix(test): sample commit",
                            "details": [],
                        },
                        {
                            "id": "config:companion.json:1234567890",
                            "timestamp_utc": "2026-12-04T19:00:00Z",
                            "source": "config_change",
                            "title": "config/companion.json updated",
                            "details": [],
                        },
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

        # Defense-in-depth on read before sync
        pre_events = load_changelog_events(changelog_path=cl_path)
        assert pre_events[0].timestamp_utc == "2026-12-04T18:48:58Z"

        # sync_changelog rewrites the file on disk with normalized Z timestamps
        sync_changelog(
            changelog_path=cl_path,
            repo_dir=tmp_path / "no_git_here",
            config_dir=tmp_path / "no_cfg_here",
        )
        raw_after = json.loads(cl_path.read_text(encoding="utf-8"))
        assert raw_after["events"][0]["timestamp_utc"] == "2026-12-04T18:48:58Z"
        assert raw_after["events"][1]["timestamp_utc"] == "2026-12-04T19:00:00Z"

    def test_render_unseen_changelog_block_preserves_trailing_z(self) -> None:
        block = render_unseen_changelog_block(
            [
                ChangelogEvent(
                    id="git:9d55e83",
                    timestamp_utc="2026-12-04T15:48:58-03:00",
                    source="git_commit",
                    title="fix(test): sample commit",
                )
            ]
        )
        assert "2026-12-04T18:48:58Z" in block
        assert "15:48:58" not in block
