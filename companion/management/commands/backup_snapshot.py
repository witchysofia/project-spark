"""Django management command: `python manage.py backup_snapshot`."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

from django.core.management.base import BaseCommand, CommandError

from companion.config import get_data_dir
from companion.guards.backups import (
    BackupError,
    BackupIntegrityError,
    create_encrypted_backup_snapshot,
    prune_old_backups,
    restore_encrypted_backup_snapshot,
)
from companion.management.entity_command import EntityScopedCommandMixin


class Command(EntityScopedCommandMixin, BaseCommand):
    help = (
        "Create (or restore/verify) an encrypted, authenticated snapshot backup "
        "of SQLite databases (via .backup()), library, shelf, archive, and raw Base64 diary."
    )

    def add_arguments(self, parser) -> None:
        self.add_entity_arguments(parser)
        parser.add_argument(
            "--data-dir",
            dest="data_dir",
            default=None,
            help="Source data directory (defaults to configured data/).",
        )
        parser.add_argument(
            "--output-dir",
            dest="output_dir",
            default=None,
            help="Local output directory for encrypted snapshots (default: data/backups/snapshots).",
        )
        parser.add_argument(
            "--offsite-dir",
            dest="offsite_dir",
            default=None,
            help="Optional secondary/offsite directory (e.g. external drive or synced vault).",
        )
        parser.add_argument(
            "--passphrase-env",
            dest="passphrase_env",
            default="COMPANION_BACKUP_PASSPHRASE",
            help="Environment variable holding the backup passphrase (default: COMPANION_BACKUP_PASSPHRASE).",
        )
        parser.add_argument(
            "--passphrase-file",
            dest="passphrase_file",
            default=None,
            help="Optional path to a UTF-8 file containing the passphrase (alternative to env var).",
        )
        parser.add_argument(
            "--include-nightmares-bank",
            action="store_true",
            default=False,
            help="Explicitly include data/nightmares/bank/ (excluded by default).",
        )
        parser.add_argument(
            "--keep",
            type=int,
            default=14,
            help="Number of newest snapshots to retain in output/offsite dirs (0 disables pruning).",
        )
        parser.add_argument(
            "--verify-restore",
            action="store_true",
            default=False,
            help="Immediately execute an isolated restore drill into a temporary directory.",
        )
        parser.add_argument(
            "--restore",
            dest="restore_archive",
            default=None,
            help="Path to an existing .pvbk archive to restore instead of creating a snapshot.",
        )
        parser.add_argument(
            "--dest-dir",
            dest="dest_dir",
            default=None,
            help="Destination directory when using --restore.",
        )

    def _resolve_passphrase(self, options: dict) -> str:
        pf = options.get("passphrase_file")
        if pf:
            p = Path(pf)
            if not p.is_file():
                raise CommandError(f"passphrase file not found: {p}")
            secret = p.read_text(encoding="utf-8").strip()
        else:
            env_name = str(options.get("passphrase_env") or "COMPANION_BACKUP_PASSPHRASE").strip()
            secret = os.environ.get(env_name, "").strip()
            if not secret:
                raise CommandError(
                    f"backup passphrase env var {env_name!r} is unset or empty; refusing unencrypted backup"
                )
        if len(secret) < 8:
            raise CommandError("backup passphrase must be at least 8 characters")
        return secret

    def handle(self, *args, **options) -> None:
        passphrase = self._resolve_passphrase(options)

        # Restore mode
        if options.get("restore_archive"):
            dest_dir = options.get("dest_dir")
            if not dest_dir:
                raise CommandError("--dest-dir is required when using --restore")
            try:
                res = restore_encrypted_backup_snapshot(
                    options["restore_archive"],
                    dest_dir=dest_dir,
                    passphrase=passphrase,
                )
            except (BackupIntegrityError, BackupError, FileNotFoundError, ValueError) as exc:
                raise CommandError(str(exc)) from exc
            self.stdout.write(
                self.style.SUCCESS(
                    f"Restored snapshot {res['snapshot_id'] or 'archive'} to {res['dest_dir']} "
                    f"(files={res['restored_count']}, dbs_ok={len(res['verified_dbs'])})"
                )
            )
            return

        # Snapshot creation mode
        def _run_snapshot(_ctx) -> None:
            src_data = Path(options["data_dir"]) if options.get("data_dir") else get_data_dir()
            out_dir = (
                Path(options["output_dir"])
                if options.get("output_dir")
                else src_data / "backups" / "snapshots"
            )
            offsite_dir = Path(options["offsite_dir"]) if options.get("offsite_dir") else None

            try:
                manifest = create_encrypted_backup_snapshot(
                    data_dir=src_data,
                    output_dir=out_dir,
                    offsite_dir=offsite_dir,
                    passphrase=passphrase,
                    include_nightmares_bank=bool(options.get("include_nightmares_bank", False)),
                )
            except (BackupError, FileNotFoundError, ValueError) as exc:
                raise CommandError(str(exc)) from exc

            verified_msg = ""
            if options.get("verify_restore"):
                try:
                    with tempfile.TemporaryDirectory(prefix="spark_drill_") as drill_dir:
                        drill = restore_encrypted_backup_snapshot(
                            manifest.archive_path,
                            dest_dir=drill_dir,
                            passphrase=passphrase,
                        )
                        verified_msg = (
                            f", restore_drill=OK (files={drill['restored_count']}, "
                            f"dbs_ok={len(drill['verified_dbs'])})"
                        )
                except (BackupIntegrityError, BackupError, ValueError) as exc:
                    raise CommandError(f"restore drill failed: {exc}") from exc

            keep = int(options.get("keep") or 0)
            pruned_local = prune_old_backups(out_dir, keep=keep) if keep > 0 else []
            pruned_offsite = (
                prune_old_backups(offsite_dir, keep=keep)
                if (keep > 0 and offsite_dir is not None)
                else []
            )

            self.stdout.write(
                self.style.SUCCESS(
                    f"Encrypted snapshot {manifest.snapshot_id} created: {manifest.archive_path} "
                    f"(bytes={manifest.archive_bytes}, sha256={manifest.archive_sha256[:12]}, "
                    f"dbs={len(manifest.db_files)}, files={len(manifest.bundled_paths)}, "
                    f"offsite={'yes' if manifest.offsite_archive_path else 'no'}, "
                    f"pruned={len(pruned_local) + len(pruned_offsite)}{verified_msg})"
                )
            )

        if options.get("data_dir"):
            _run_snapshot(None)
        else:
            self.run_for_entities(options, _run_snapshot)
