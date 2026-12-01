"""Django management command: `python manage.py reembed_memories`.

Re-embeds active `stm_memories` and `ltm_memories` rows via `batchEmbedContents`
and swaps updated vectors + `vector_meta` atomically inside SQLite transactions.
"""

from __future__ import annotations

import datetime as dt
from pathlib import Path
from typing import Any

from django.core.management.base import BaseCommand

from companion.memory.embeddings import EmbedInput, EmbedPart, EmbeddingClient
from companion.memory.vector_store import open_vectors_db, pack_f32_vector


def run_reembed_memories(
    *,
    batch_size: int = 50,
    force: bool = False,
    dry_run: bool = False,
    vectors_db_path: str | Path | None = None,
    embedding_client: EmbeddingClient | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Atomically re-embed STM and LTM rows whose model/dimension differs from active config."""
    now_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if now_dt.tzinfo is None:
        now_dt = now_dt.replace(tzinfo=dt.timezone.utc)

    client = embedding_client if embedding_client is not None else EmbeddingClient()
    cfg_obj = getattr(client, "cfg", None)
    target_model = str(
        getattr(client, "model", None)
        or (getattr(cfg_obj, "model", None) if cfg_obj is not None else None)
        or "gemini-embedding-2"
    )
    target_dim = int(
        getattr(client, "output_dimensionality", None)
        or getattr(client, "dimensions", None)
        or (getattr(cfg_obj, "dimensions", None) if cfg_obj is not None else None)
        or 768
    )
    safe_batch = max(1, min(100, int(batch_size)))

    vcon = open_vectors_db(vectors_db_path)
    try:
        counts = {"stm_updated": 0, "ltm_updated": 0, "skipped": 0, "dry_run": dry_run}
        for table, key_name in (("stm_memories", "stm_updated"), ("ltm_memories", "ltm_updated")):
            where = "WHERE status = 'active'" if table == "ltm_memories" else "WHERE 1=1"
            rows = vcon.execute(
                f"SELECT id, text, embedding_model, embedding_dim FROM {table} {where} ORDER BY rowid ASC"
            ).fetchall()

            pending: list[dict[str, Any]] = []
            for r in rows:
                if (
                    not force
                    and str(r["embedding_model"] or "") == target_model
                    and int(r["embedding_dim"] or 0) == target_dim
                ):
                    counts["skipped"] += 1
                    continue
                if not str(r["text"] or "").strip():
                    counts["skipped"] += 1
                    continue
                pending.append(dict(r))

            if dry_run:
                counts[key_name] = len(pending)
                continue

            for idx in range(0, len(pending), safe_batch):
                chunk = pending[idx : idx + safe_batch]
                inputs = [
                    EmbedInput(
                        parts=(EmbedPart(kind="text", text=str(item["text"])),),
                        task_type="RETRIEVAL_DOCUMENT",
                    )
                    for item in chunk
                ]
                vectors = client.embed_batch(inputs)
                if len(vectors) != len(chunk):
                    raise RuntimeError(
                        f"batchEmbedContents returned {len(vectors)} vectors for {len(chunk)} items"
                    )
                vcon.execute("BEGIN IMMEDIATE")
                try:
                    for item, vec in zip(chunk, vectors):
                        vcon.execute(
                            f"UPDATE {table} SET vector = ?, embedding = ?, "
                            "embedding_model = ?, embedding_dim = ? WHERE id = ?",
                            (
                                pack_f32_vector(vec.values),
                                pack_f32_vector(vec.values),
                                vec.model,
                                len(vec.values),
                                str(item["id"]),
                            ),
                        )
                    vcon.execute("COMMIT")
                except Exception:
                    if vcon.in_transaction:
                        vcon.execute("ROLLBACK")
                    raise
                counts[key_name] += len(chunk)

        if not dry_run and (counts["stm_updated"] > 0 or counts["ltm_updated"] > 0):
            vcon.execute("BEGIN IMMEDIATE")
            try:
                for k, v in (
                    ("active_embedding_model", target_model),
                    ("active_embedding_dim", str(target_dim)),
                    ("last_reembed_at_utc", now_dt.strftime("%Y-%m-%dT%H:%M:%SZ")),
                ):
                    vcon.execute(
                        "INSERT INTO vector_meta(key, value) VALUES (?, ?) "
                        "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                        (k, v),
                    )
                vcon.execute("COMMIT")
            except Exception:
                if vcon.in_transaction:
                    vcon.execute("ROLLBACK")
                raise

        return counts
    finally:
        vcon.close()


from companion.management.entity_command import EntityScopedCommandMixin


class Command(EntityScopedCommandMixin, BaseCommand):
    help = "Atomically re-embed STM and LTM memories via batchEmbedContents."

    def add_arguments(self, parser) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument("--batch-size", type=int, default=50, help="Batch size (1..100).")
        parser.add_argument(
            "--force",
            action="store_true",
            default=False,
            help="Re-embed all active rows even if model/dim already matches.",
        )
        parser.add_argument(
            "--dry-run",
            action="store_true",
            default=False,
            help="Count rows needing re-embed without calling API or writing.",
        )

    def handle(self, *args, **options) -> None:
        def _run(_ctx) -> None:
            res = run_reembed_memories(
                batch_size=int(options["batch_size"]),
                force=bool(options["force"]),
                dry_run=bool(options["dry_run"]),
            )
            prefix = "[DRY-RUN] " if res["dry_run"] else ""
            self.stdout.write(
                self.style.SUCCESS(
                    f"{prefix}Re-embed complete: stm_updated={res['stm_updated']}, "
                    f"ltm_updated={res['ltm_updated']}, skipped={res['skipped']}"
                )
            )

        self.run_for_entities(options, _run)
