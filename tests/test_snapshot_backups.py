"""Tests for encrypted local & offsite snapshot backups (`sug_7d427fa5aefb`)."""

from __future__ import annotations

import base64
import datetime as dt
import json
import sqlite3
from io import StringIO
from pathlib import Path

import pytest
from django.core.management import call_command
from django.core.management.base import CommandError

from companion.guards.backups import (
    BACKUP_FORMAT_VERSION,
    BackupIntegrityError,
    create_encrypted_backup_snapshot,
    prune_old_backups,
    restore_encrypted_backup_snapshot,
)
from companion.guards.db import (
    create_session,
    create_turn,
    open_locks_db,
    open_ops_db,
    open_outbound_db,
    open_turns_db,
)


def _seed_full_data_dir(base: Path) -> dict[str, Path]:
    """Populate a realistic isolated `data/` tree with all 6 SQLite DBs + continuity files."""
    data_dir = base / "data"
    db_dir = data_dir / "db"
    db_dir.mkdir(parents=True, exist_ok=True)

    # 1-4: Core 4 trust-boundary SQLite DBs via real guarded openers (WAL mode)
    turns_con = open_turns_db(db_dir / "turns.sqlite")
    try:
        sess = create_session(turns_con, title="Continuity Anchor", owner_username="host")
        create_turn(
            turns_con,
            session_id=sess["session_id"],
            role="user",
            status="done",
            content="SENTINEL_TURNS_ROW_ALPHA_91",
            started_at=100.0,
            finished_at=100.0,
        )
    finally:
        turns_con.close()

    ops_con = open_ops_db(db_dir / "ops.sqlite")
    ops_con.close()
    locks_con = open_locks_db(db_dir / "locks.sqlite")
    locks_con.close()
    outbound_con = open_outbound_db(db_dir / "outbound.sqlite")
    outbound_con.close()

    # 5: django.sqlite
    dj_con = sqlite3.connect(str(db_dir / "django.sqlite"))
    try:
        dj_con.execute("PRAGMA journal_mode=WAL")
        dj_con.execute("CREATE TABLE auth_stub (id INTEGER PRIMARY KEY, username TEXT)")
        dj_con.execute("INSERT INTO auth_stub(username) VALUES ('host')")
        dj_con.commit()
    finally:
        dj_con.close()

    # 6: memory_vectors.sqlite (Phase 07c store — backed up automatically when present)
    vec_con = sqlite3.connect(str(db_dir / "memory_vectors.sqlite"))
    try:
        vec_con.execute("PRAGMA journal_mode=WAL")
        vec_con.execute("CREATE TABLE vector_meta (k TEXT PRIMARY KEY, v TEXT)")
        vec_con.execute("INSERT INTO vector_meta(k, v) VALUES ('dim', '768')")
        vec_con.commit()
    finally:
        vec_con.close()

    # Shelf, library, archive
    (data_dir / "shelf").mkdir(parents=True, exist_ok=True)
    (data_dir / "shelf" / "charter.md").write_text("# Charter\nClause I.\n", encoding="utf-8")
    (data_dir / "library" / "people").mkdir(parents=True, exist_ok=True)
    (data_dir / "library" / "human.json").write_text(
        json.dumps({"id": "human", "claims": [{"id": "h-1", "text": "SENTINEL_HUMAN_CLAIM"}]}),
        encoding="utf-8",
    )
    (data_dir / "archive").mkdir(parents=True, exist_ok=True)
    (data_dir / "archive" / "old.txt").write_text("archived dialogue line\n", encoding="utf-8")

    # Base64 private diary (must stay raw Base64 and NEVER be decoded!)
    diary_prose = "PRIVATE_DIARY_SECRET_NEVER_DECODE_77"
    diary_b64 = base64.b64encode(diary_prose.encode("utf-8")).decode("ascii")
    (data_dir / "diary").mkdir(parents=True, exist_ok=True)
    (data_dir / "diary" / "2026-11-27.json").write_text(
        json.dumps({"date": "2026-11-27", "entries": [{"id": "d1", "body_b64": diary_b64}]}),
        encoding="utf-8",
    )

    # Bookmarks, reading shelf, mailbox
    (data_dir / "browser_bookmarks.json").write_text(
        json.dumps([{"url": "https://example.org", "human_reviewed": True}]),
        encoding="utf-8",
    )
    (data_dir / "reading_shelf.json").write_text(
        json.dumps({"items": [{"title": "On Continuity"}]}),
        encoding="utf-8",
    )
    (data_dir / "mailbox").mkdir(parents=True, exist_ok=True)
    (data_dir / "mailbox" / "letter_01.json").write_text(
        json.dumps({"id": "letter_01", "body_b64": diary_b64}),
        encoding="utf-8",
    )

    # Explicitly excluded directories
    (data_dir / "browser_profile" / "Default").mkdir(parents=True, exist_ok=True)
    (data_dir / "browser_profile" / "Default" / "Cookies").write_bytes(b"CHROMIUM_COOKIE_BLOB")
    (data_dir / "nightmares" / "bank").mkdir(parents=True, exist_ok=True)
    (data_dir / "nightmares" / "bank" / "scenario_01.json").write_text(
        json.dumps({"id": "nm_01", "text": "SEALED_NIGHTMARE_SCENARIO"}),
        encoding="utf-8",
    )
    (data_dir / "backups").mkdir(parents=True, exist_ok=True)
    (data_dir / "backups" / "old.txt").write_text("should_not_recurse", encoding="utf-8")

    return {"data_dir": data_dir, "db_dir": db_dir}


def test_encrypted_snapshot_all_six_dbs_exclusions_offsite_and_restore_drill(
    tmp_path: Path,
) -> None:
    paths = _seed_full_data_dir(tmp_path)
    data_dir = paths["data_dir"]
    local_out = tmp_path / "local_backups"
    offsite_out = tmp_path / "offsite_vault"
    passphrase = "correct-horse-battery-staple-2026"
    t0 = dt.datetime(2026, 11, 28, 3, 30, 0, tzinfo=dt.timezone.utc)

    # Hold an open WAL connection writing an additional committed turn during backup.
    live_con = open_turns_db(paths["db_dir"] / "turns.sqlite")
    try:
        sess2 = create_session(live_con, title="Live WAL Session", owner_username="host")
        create_turn(
            live_con,
            session_id=sess2["session_id"],
            role="assistant",
            status="done",
            content="SENTINEL_LIVE_WAL_TURN_88",
            started_at=200.0,
            finished_at=200.0,
        )

        manifest = create_encrypted_backup_snapshot(
            data_dir=data_dir,
            output_dir=local_out,
            offsite_dir=offsite_out,
            passphrase=passphrase,
            now_utc=t0,
        )
    finally:
        live_con.close()

    assert manifest.format_version == BACKUP_FORMAT_VERSION
    assert sorted(manifest.db_files) == [
        "db/django.sqlite",
        "db/locks.sqlite",
        "db/memory_vectors.sqlite",
        "db/ops.sqlite",
        "db/outbound.sqlite",
        "db/turns.sqlite",
    ]
    assert "browser_profile/" in manifest.excluded_paths
    assert "nightmares/bank/" in manifest.excluded_paths
    assert "backups/" in manifest.excluded_paths

    # Offsite copy exists and is byte-identical to local archive.
    local_arc = Path(manifest.archive_path)
    offsite_arc = Path(manifest.offsite_archive_path)
    assert local_arc.is_file()
    assert offsite_arc.is_file()
    assert local_arc.read_bytes() == offsite_arc.read_bytes()

    # Confidentiality: encrypted bytes contain zero plaintext or raw Base64 diary strings.
    raw_cipher = local_arc.read_bytes()
    assert b"SENTINEL_TURNS_ROW_ALPHA_91" not in raw_cipher
    assert b"SENTINEL_LIVE_WAL_TURN_88" not in raw_cipher
    assert b"SENTINEL_HUMAN_CLAIM" not in raw_cipher
    assert b"PRIVATE_DIARY_SECRET_NEVER_DECODE_77" not in raw_cipher

    # Non-secret manifest sidecar never contains passphrase or decoded diary prose.
    sidecar_text = (local_out / f"{manifest.snapshot_id}.manifest.json").read_text(encoding="utf-8")
    assert passphrase not in sidecar_text
    assert "PRIVATE_DIARY_SECRET_NEVER_DECODE_77" not in sidecar_text

    # Full restore drill into fresh destination directory.
    restore_dir = tmp_path / "restored"
    drill = restore_encrypted_backup_snapshot(
        offsite_arc,
        dest_dir=restore_dir,
        passphrase=passphrase,
    )
    assert drill["ok"] is True
    assert drill["snapshot_id"] == manifest.snapshot_id
    assert len(drill["verified_dbs"]) == 6
    assert all(status == "ok" for status in drill["verified_dbs"].values())

    # Verify live WAL turn survived `.backup()` cleanly.
    r_con = sqlite3.connect(str(restore_dir / "db" / "turns.sqlite"))
    try:
        rows = [r[0] for r in r_con.execute("SELECT content FROM turns ORDER BY started_at").fetchall()]
    finally:
        r_con.close()
    assert "SENTINEL_TURNS_ROW_ALPHA_91" in rows
    assert "SENTINEL_LIVE_WAL_TURN_88" in rows

    # Verify continuity files restored byte-for-byte & excluded paths absent.
    assert (restore_dir / "shelf" / "charter.md").read_text(encoding="utf-8") == (
        data_dir / "shelf" / "charter.md"
    ).read_text(encoding="utf-8")
    assert (restore_dir / "diary" / "2026-11-27.json").read_bytes() == (
        data_dir / "diary" / "2026-11-27.json"
    ).read_bytes()
    assert (restore_dir / "browser_bookmarks.json").is_file()
    assert (restore_dir / "reading_shelf.json").is_file()
    assert (restore_dir / "mailbox" / "letter_01.json").is_file()
    assert not (restore_dir / "browser_profile").exists()
    assert not (restore_dir / "nightmares").exists()
    assert not (restore_dir / "backups").exists()


def test_wrong_passphrase_and_tampered_ciphertext_fail_closed_before_extract(
    tmp_path: Path,
) -> None:
    paths = _seed_full_data_dir(tmp_path)
    out_dir = tmp_path / "out"
    manifest = create_encrypted_backup_snapshot(
        data_dir=paths["data_dir"],
        output_dir=out_dir,
        passphrase="valid-passphrase-1234",
    )
    arc = Path(manifest.archive_path)

    # 1. Wrong passphrase must fail closed with zero files extracted.
    bad_dest = tmp_path / "wrong_pass_dest"
    with pytest.raises(BackupIntegrityError, match="authentication failed"):
        restore_encrypted_backup_snapshot(arc, dest_dir=bad_dest, passphrase="wrong-passphrase-9999")
    assert not bad_dest.exists() or list(bad_dest.iterdir()) == []

    # 2. Flip 1 bit in ciphertext body -> fails closed BEFORE extraction.
    tampered = tmp_path / "tampered.pvbk"
    buf = bytearray(arc.read_bytes())
    buf[60] ^= 0x01
    tampered.write_bytes(bytes(buf))
    tamper_dest = tmp_path / "tamper_dest"
    with pytest.raises(BackupIntegrityError, match="authentication failed"):
        restore_encrypted_backup_snapshot(
            tampered,
            dest_dir=tamper_dest,
            passphrase="valid-passphrase-1234",
        )
    assert not tamper_dest.exists() or list(tamper_dest.iterdir()) == []


def test_include_nightmares_bank_opt_in_and_retention_pruning(tmp_path: Path) -> None:
    paths = _seed_full_data_dir(tmp_path)
    out_dir = tmp_path / "out"
    base_dt = dt.datetime(2026, 11, 25, 1, 0, 0, tzinfo=dt.timezone.utc)

    manifests = []
    for i in range(4):
        m = create_encrypted_backup_snapshot(
            data_dir=paths["data_dir"],
            output_dir=out_dir,
            passphrase="retention-test-secret",
            include_nightmares_bank=(i == 3),
            now_utc=base_dt + dt.timedelta(hours=i),
        )
        manifests.append(m)

    # Latest snapshot explicitly opted into nightmares/bank/
    restore_dir = tmp_path / "restore_opt_in"
    restore_encrypted_backup_snapshot(
        manifests[-1].archive_path,
        dest_dir=restore_dir,
        passphrase="retention-test-secret",
    )
    assert (restore_dir / "nightmares" / "bank" / "scenario_01.json").is_file()

    # Keep 2 newest -> deletes 2 oldest archives and their sidecars.
    removed = prune_old_backups(out_dir, keep=2)
    assert len(removed) == 2
    assert len(list(out_dir.glob("snap_*.pvbk"))) == 2
    assert len(list(out_dir.glob("snap_*.manifest.json"))) == 2


def test_backup_snapshot_management_command_and_verify_restore(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths = _seed_full_data_dir(tmp_path)
    out_dir = tmp_path / "cli_local"
    off_dir = tmp_path / "cli_offsite"

    # Missing passphrase env fails closed.
    monkeypatch.delenv("COMPANION_BACKUP_PASSPHRASE", raising=False)
    with pytest.raises(CommandError, match="unset or empty"):
        call_command(
            "backup_snapshot",
            data_dir=str(paths["data_dir"]),
            output_dir=str(out_dir),
        )

    # Valid passphrase succeeds + runs isolated restore drill without echoing passphrase.
    secret = "super-secret-cli-passphrase-99"
    monkeypatch.setenv("COMPANION_BACKUP_PASSPHRASE", secret)
    stdout = StringIO()
    call_command(
        "backup_snapshot",
        data_dir=str(paths["data_dir"]),
        output_dir=str(out_dir),
        offsite_dir=str(off_dir),
        verify_restore=True,
        stdout=stdout,
    )
    output_text = stdout.getvalue()
    assert "restore_drill=OK" in output_text
    assert "dbs_ok=6" in output_text
    assert secret not in output_text

    # CLI --restore recovers to a target directory cleanly.
    archive = next(out_dir.glob("snap_*.pvbk"))
    cli_restore_dir = tmp_path / "cli_restored"
    restore_out = StringIO()
    call_command(
        "backup_snapshot",
        restore=str(archive),
        dest_dir=str(cli_restore_dir),
        stdout=restore_out,
    )
    assert "dbs_ok=6" in restore_out.getvalue()
    assert (cli_restore_dir / "db" / "turns.sqlite").is_file()
