"""Django management command: `python manage.py backfill_memory_vectors`.

Idempotently backfills `memory_vectors.sqlite`:
- Completed `turns.sqlite` rows grounded strictly by `turns.started_at`
  (`--recent-days 14` default, or `--all-turns`).
- Active Tier 2 library pointers (`sync_library_pointers_to_ltm`, unless `--skip-library`).
- NEVER opens or indexes `data/diary/` prose (only `turns.diary_recorded` boolean).
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from django.core.management.base import BaseCommand

from companion.config import load_companion_config
from companion.guards.db import open_turns_db
from companion.memory.associative import (
    index_turn_to_stm,
    sanitize_turn_for_indexing,
    sync_library_pointers_to_ltm,
)
from companion.memory.embeddings import EmbeddingClient
from companion.memory.vector_store import open_vectors_db


def run_backfill_memory_vectors(
    *,
    recent_days: int = 14,
    all_turns: bool = False,
    skip_library: bool = False,
    dry_run: bool = False,
    turns_db_path: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    library_dir: str | Path | None = None,
    attachments_dir: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    embedding_client: EmbeddingClient | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Execute idempotent STM + LTM vector backfill grounded on `turns.started_at`."""
    now_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=dt.timezone.utc)
    cutoff_epoch = 0.0 if all_turns else (now_dt.timestamp() - max(1, int(recent_days)) * 86400.0)

    cfg = load_companion_config(companion_cfg_path)
    client = embedding_client if embedding_client is not None else EmbeddingClient()

    tcon = open_turns_db(turns_db_path)
    vcon = open_vectors_db(vectors_db_path)
    try:
        rows = tcon.execute(
            "SELECT t.*, COALESCE(s.owner_username, '') AS owner_username "
            "FROM turns t "
            "JOIN sessions s ON t.session_id = s.session_id "
            "WHERE t.status = 'done' "
            "  AND t.role IN ('user', 'assistant') "
            "  AND t.started_at >= ? "
            "ORDER BY t.started_at ASC, t.rowid ASC",
            (cutoff_epoch,),
        ).fetchall()

        turns_scanned = 0
        turns_indexed = 0
        turns_skipped = 0

        for raw_row in rows:
            turns_scanned += 1
            row = dict(raw_row)
            sanitized = sanitize_turn_for_indexing(row)
            if sanitized is None:
                turns_skipped += 1
                continue

            existing = vcon.execute(
                "SELECT 1 FROM stm_memories WHERE source_turn_id = ? LIMIT 1",
                (str(row["turn_id"]),),
            ).fetchone()
            if existing is not None:
                turns_skipped += 1
                continue

            if dry_run:
                turns_indexed += 1
                continue

            owner = str(row.get("owner_username") or "").strip().lower() or cfg.primary_username
            stm_id = index_turn_to_stm(
                vcon,
                row,
                owner_scope=owner,
                embedding_client=client,
                attachments_dir=attachments_dir,
                now_utc=now_dt,
            )
            if stm_id:
                turns_indexed += 1
            else:
                turns_skipped += 1

        ltm_res: dict[str, Any] = {
            "synced": 0,
            "skipped_unchanged": 0,
            "archived_stale": 0,
        }
        if not skip_library:
            ltm_res = sync_library_pointers_to_ltm(
                vcon,
                library_dir=library_dir,
                embedding_client=client,
                primary_username=cfg.primary_username,
                dry_run=dry_run,
                now_utc=now_dt,
            )

        return {
            "dry_run": dry_run,
            "all_turns": all_turns,
            "recent_days": recent_days,
            "turns_scanned": turns_scanned,
            "turns_indexed": turns_indexed,
            "turns_skipped": turns_skipped,
            "ltm_synced": int(ltm_res.get("synced", 0)),
            "ltm_skipped_unchanged": int(ltm_res.get("skipped_unchanged", 0)),
            "ltm_archived_stale": int(ltm_res.get("archived_stale", 0)),
        }
    finally:
        vcon.close()
        tcon.close()


class Command(BaseCommand):
    help = (
        "Idempotently backfill memory_vectors.sqlite from recent/all completed turns "
        "and Tier 2 library blocks (never opens data/diary/)."
    )

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--recent-days",
            type=int,
            default=14,
            help="Backfill completed turns from the last N days (default: 14).",
        )
        parser.add_argument(
            "--all-turns",
            action="store_true",
            default=False,
            help="Backfill all historical completed turns regardless of age.",
        )
        parser.add_argument(
            "--skip-library",
            action="store_true",
            default=False,
            help="Skip Tier 2 library LTM pointer sync.",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            default=False,
            help="Report candidate counts without embedding or writing to SQLite.",
        )

    def handle(self, *args, **options) -> None:
        res = run_backfill_memory_vectors(
            recent_days=int(options["recent_days"]),
            all_turns=bool(options["all_turns"]),
            skip_library=bool(options["skip_library"]),
            dry_run=bool(options["dry_run"]),
        )
        prefix = "[DRY-RUN] " if res["dry_run"] else ""
        self.stdout.write(
            self.style.SUCCESS(
                f"{prefix}Backfill complete: turns_scanned={res['turns_scanned']}, "
                f"turns_indexed={res['turns_indexed']}, turns_skipped={res['turns_skipped']}, "
                f"ltm_synced={res['ltm_synced']}, ltm_unchanged={res['ltm_skipped_unchanged']}, "
                f"ltm_archived={res['ltm_archived_stale']}"
            )
        )
