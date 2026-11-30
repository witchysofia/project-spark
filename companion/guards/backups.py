"""Encrypted local & offsite snapshot backups (`sug_7d427fa5aefb`).

Creates consistent, authenticated encrypted archives of the companion's continuity state
using zero external pip dependencies (pure Python 3.12+ stdlib):
- Consistent SQLite snapshots via `sqlite3.Connection.backup()` across all 6
  runtime databases (`turns.sqlite`, `ops.sqlite`, `locks.sqlite`,
  `outbound.sqlite`, `django.sqlite`, and `memory_vectors.sqlite` when present),
  each checked with `PRAGMA integrity_check` before archiving.
- Bundles `shelf/`, `library/`, `archive/`, raw Base64 `diary/` (NEVER decoded
  or logged), `mailbox/` (when present), `browser_bookmarks.json`,
  `reading_shelf.json`, `carryover.json`, `changelog.json`, `objections/`,
  `suggestions/`, `shelf_proposals/`, `drafts/`, and `changes/`.
- Hard-excludes `browser_profile/`, `backups/`, `logs/`, and (by default)
  `nightmares/bank/`.
- Encrypts using versioned container `PVBK0001`:
  PBKDF2-HMAC-SHA256 (separate 256-bit enc & MAC keys) + HMAC-SHA256-CTR
  keystream + Encrypt-then-MAC HMAC-SHA256 verified BEFORE any decryption.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import os
import secrets
import shutil
import sqlite3
import struct
import tarfile
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.config import get_data_dir

BACKUP_FORMAT_MAGIC: bytes = b"PVBK0001"
BACKUP_FORMAT_VERSION: str = "PVBK0001"
BACKUP_FILE_EXTENSION: str = ".pvbk"
PBKDF2_ITERATIONS: int = 200_000
_MIN_PBKDF2_ITERATIONS: int = 10_000
_SALT_BYTES: int = 16
_NONCE_BYTES: int = 16
_TAG_BYTES: int = 32
_HEADER_STRUCT = struct.Struct(">8sI16s16s")  # 44 bytes
_CHUNK_BYTES: int = 64 * 1024  # 64 KiB (multiple of 32 bytes)

KNOWN_SQLITE_DBS: tuple[str, ...] = (
    "turns.sqlite",
    "ops.sqlite",
    "locks.sqlite",
    "outbound.sqlite",
    "django.sqlite",
    "memory_vectors.sqlite",
)

BUNDLED_SUBDIRS: tuple[str, ...] = (
    "shelf",
    "library",
    "archive",
    "diary",
    "mailbox",
    "objections",
    "suggestions",
    "shelf_proposals",
    "drafts",
    "changes",
)

BUNDLED_TOP_FILES: tuple[str, ...] = (
    "browser_bookmarks.json",
    "reading_shelf.json",
    "carryover.json",
    "changelog.json",
)

ALWAYS_EXCLUDED_SUBDIRS: tuple[str, ...] = (
    "browser_profile",
    "backups",
    "logs",
)


class BackupError(RuntimeError):
    """Base error for backup snapshot creation or restoration."""


class BackupIntegrityError(ValueError):
    """Raised when an encrypted backup fails header, passphrase, or HMAC verification."""


@dataclass(frozen=True)
class BackupManifest:
    """Non-secret metadata summary for one encrypted backup snapshot."""

    snapshot_id: str
    created_at_utc: str
    archive_path: str
    offsite_archive_path: str
    archive_sha256: str
    archive_bytes: int
    db_files: tuple[str, ...]
    bundled_paths: tuple[str, ...]
    excluded_paths: tuple[str, ...]
    include_nightmares_bank: bool
    format_version: str = BACKUP_FORMAT_VERSION

    def to_dict(self) -> dict[str, Any]:
        return {
            "snapshot_id": self.snapshot_id,
            "created_at_utc": self.created_at_utc,
            "archive_path": self.archive_path,
            "offsite_archive_path": self.offsite_archive_path,
            "archive_sha256": self.archive_sha256,
            "archive_bytes": self.archive_bytes,
            "db_files": list(self.db_files),
            "bundled_paths": list(self.bundled_paths),
            "excluded_paths": list(self.excluded_paths),
            "include_nightmares_bank": self.include_nightmares_bank,
            "format_version": self.format_version,
        }


def _derive_keys(passphrase: str, salt: bytes, iterations: int) -> tuple[bytes, bytes]:
    if not isinstance(passphrase, str) or len(passphrase) < 8:
        raise ValueError("backup passphrase must be a string of at least 8 characters")
    if iterations < _MIN_PBKDF2_ITERATIONS:
        raise ValueError(f"KDF iterations must be >= {_MIN_PBKDF2_ITERATIONS}")
    master = hashlib.pbkdf2_hmac(
        "sha256",
        passphrase.encode("utf-8"),
        salt,
        iterations,
        dklen=64,
    )
    return master[:32], master[32:]


def _xor_ctr_chunk(
    chunk: bytes,
    *,
    enc_key: bytes,
    nonce: bytes,
    start_counter: int,
) -> tuple[bytes, int]:
    """XOR `chunk` against an HMAC-SHA256-CTR keystream starting at `start_counter`."""
    length = len(chunk)
    if length == 0:
        return b"", start_counter
    blocks_needed = (length + 31) // 32
    ks_parts = [
        hmac.digest(enc_key, nonce + struct.pack(">Q", start_counter + idx), "sha256")
        for idx in range(blocks_needed)
    ]
    keystream = b"".join(ks_parts)[:length]
    xored = (
        int.from_bytes(chunk, "big") ^ int.from_bytes(keystream, "big")
    ).to_bytes(length, "big")
    return xored, start_counter + blocks_needed


def _encrypt_file_etm(
    src_path: Path,
    dst_path: Path,
    *,
    passphrase: str,
    iterations: int = PBKDF2_ITERATIONS,
) -> tuple[str, int]:
    """Encrypt `src_path` atomically to `dst_path` using `PVBK0001` Encrypt-then-MAC."""
    salt = secrets.token_bytes(_SALT_BYTES)
    nonce = secrets.token_bytes(_NONCE_BYTES)
    enc_key, mac_key = _derive_keys(passphrase, salt, iterations)
    header = _HEADER_STRUCT.pack(BACKUP_FORMAT_MAGIC, iterations, salt, nonce)

    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.parent / f".{dst_path.name}.{uuid.uuid4().hex}.tmp"
    mac_ctx = hmac.new(mac_key, header, hashlib.sha256)
    file_hasher = hashlib.sha256()
    total_bytes = 0
    counter = 0

    try:
        with src_path.open("rb") as fin, tmp_path.open("wb") as fout:
            fout.write(header)
            file_hasher.update(header)
            total_bytes += len(header)
            while True:
                plain = fin.read(_CHUNK_BYTES)
                if not plain:
                    break
                ct, counter = _xor_ctr_chunk(
                    plain,
                    enc_key=enc_key,
                    nonce=nonce,
                    start_counter=counter,
                )
                fout.write(ct)
                mac_ctx.update(ct)
                file_hasher.update(ct)
                total_bytes += len(ct)
            tag = mac_ctx.digest()
            fout.write(tag)
            file_hasher.update(tag)
            total_bytes += len(tag)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp_path, dst_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return file_hasher.hexdigest(), total_bytes


def _decrypt_file_etm(
    archive_path: Path,
    dst_plain_path: Path,
    *,
    passphrase: str,
) -> None:
    """Verify full HMAC-SHA256 BEFORE decrypting any bytes from a `PVBK0001` file."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"backup archive not found: {archive_path}")

    file_size = archive_path.stat().st_size
    min_size = _HEADER_STRUCT.size + _TAG_BYTES
    if file_size < min_size:
        raise BackupIntegrityError("backup archive is truncated or corrupt")

    ciphertext_len = file_size - _HEADER_STRUCT.size - _TAG_BYTES

    with archive_path.open("rb") as fin:
        header = fin.read(_HEADER_STRUCT.size)
        magic, iterations, salt, nonce = _HEADER_STRUCT.unpack(header)
        if magic != BACKUP_FORMAT_MAGIC:
            raise BackupIntegrityError(f"unsupported backup format magic: {magic!r}")
        if iterations < _MIN_PBKDF2_ITERATIONS:
            raise BackupIntegrityError(f"unsafe KDF iteration count: {iterations}")

        try:
            enc_key, mac_key = _derive_keys(passphrase, salt, iterations)
        except ValueError as exc:
            raise BackupIntegrityError(str(exc)) from exc

        # Pass 1: authenticate header + entire ciphertext BEFORE decrypting.
        mac_ctx = hmac.new(mac_key, header, hashlib.sha256)
        remaining = ciphertext_len
        while remaining > 0:
            ct = fin.read(min(_CHUNK_BYTES, remaining))
            if not ct:
                raise BackupIntegrityError("unexpected EOF during authentication")
            mac_ctx.update(ct)
            remaining -= len(ct)
        stored_tag = fin.read(_TAG_BYTES)
        if len(stored_tag) != _TAG_BYTES:
            raise BackupIntegrityError("missing authentication tag")

        if not hmac.compare_digest(mac_ctx.digest(), stored_tag):
            raise BackupIntegrityError(
                "backup authentication failed: wrong passphrase or tampered archive"
            )

        # Pass 2: decrypt authenticated ciphertext into dst_plain_path.
        fin.seek(_HEADER_STRUCT.size)
        counter = 0
        remaining = ciphertext_len
        with dst_plain_path.open("wb") as fout:
            while remaining > 0:
                ct = fin.read(min(_CHUNK_BYTES, remaining))
                if not ct:
                    raise BackupIntegrityError("unexpected EOF during decryption")
                plain, counter = _xor_ctr_chunk(
                    ct,
                    enc_key=enc_key,
                    nonce=nonce,
                    start_counter=counter,
                )
                fout.write(plain)
                remaining -= len(ct)
            fout.flush()


def _sqlite_backup_consistent(src_db: Path, dst_db: Path) -> None:
    """Snapshot `src_db` safely via SQLite's online `.backup()` API and verify integrity."""
    dst_db.parent.mkdir(parents=True, exist_ok=True)
    src_con = sqlite3.connect(str(src_db), timeout=30.0)
    dst_con = sqlite3.connect(str(dst_db), timeout=30.0)
    try:
        src_con.backup(dst_con, pages=256)
        dst_con.commit()
        check = dst_con.execute("PRAGMA integrity_check").fetchone()
        if not check or str(check[0]).lower() != "ok":
            raise BackupError(
                f"SQLite backup integrity_check failed for {src_db.name}: {check!r}"
            )
    finally:
        dst_con.close()
        src_con.close()


def _copy_file_atomic(src_path: Path, dst_path: Path) -> None:
    dst_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dst_path.parent / f".{dst_path.name}.{uuid.uuid4().hex}.tmp"
    try:
        with src_path.open("rb") as fin, tmp_path.open("wb") as fout:
            shutil.copyfileobj(fin, fout, length=_CHUNK_BYTES)
            fout.flush()
            os.fsync(fout.fileno())
        os.replace(tmp_path, dst_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _add_directory_raw_to_tar(
    tf: tarfile.TarFile,
    *,
    root_dir: Path,
    arc_prefix: str,
    bundled_paths: list[str],
) -> None:
    """Add regular files under `root_dir` byte-for-byte (never decoding diary prose)."""
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames.sort()
        # Never walk into __pycache__ or dot-tmp staging leftovers.
        dirnames[:] = [d for d in dirnames if d != "__pycache__"]
        for fname in sorted(filenames):
            if fname.endswith(".tmp"):
                continue
            full_path = Path(dirpath) / fname
            if full_path.is_symlink() or not full_path.is_file():
                continue
            rel = full_path.relative_to(root_dir).as_posix()
            arcname = f"{arc_prefix}/{rel}"
            tf.add(full_path, arcname=arcname, recursive=False)
            bundled_paths.append(arcname)


def create_encrypted_backup_snapshot(
    *,
    data_dir: str | Path | None = None,
    output_dir: str | Path,
    passphrase: str,
    offsite_dir: str | Path | None = None,
    include_nightmares_bank: bool = False,
    now_utc: dt.datetime | None = None,
) -> BackupManifest:
    """Create a consistent, authenticated encrypted snapshot of `data_dir`.

    Copies the encrypted archive (and non-secret manifest sidecar) to `output_dir`
    and, when provided, atomically replicates both to `offsite_dir`.
    """
    if not isinstance(passphrase, str) or len(passphrase) < 8:
        raise ValueError("backup passphrase must be at least 8 characters")

    src_data = Path(data_dir).resolve() if data_dir is not None else get_data_dir().resolve()
    if not src_data.is_dir():
        raise FileNotFoundError(f"data directory does not exist: {src_data}")

    ts_dt = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts_dt.tzinfo is None:
        ts_dt = ts_dt.replace(tzinfo=dt.timezone.utc)
    else:
        ts_dt = ts_dt.astimezone(dt.timezone.utc)
    created_iso = ts_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    snapshot_id = f"snap_{ts_dt.strftime('%Y%m%d_%H%M%SZ')}_{uuid.uuid4().hex[:6]}"

    out_root = Path(output_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    archive_name = f"{snapshot_id}{BACKUP_FILE_EXTENSION}"
    local_archive = out_root / archive_name

    db_files: list[str] = []
    bundled_paths: list[str] = []
    excluded_paths: list[str] = []

    for excl in ALWAYS_EXCLUDED_SUBDIRS:
        if (src_data / excl).exists():
            excluded_paths.append(f"{excl}/")
    nightmares_bank = src_data / "nightmares" / "bank"
    if nightmares_bank.exists() and not include_nightmares_bank:
        excluded_paths.append("nightmares/bank/")

    with tempfile.TemporaryDirectory(prefix="companion_backup_") as tmp_str:
        tmp_root = Path(tmp_str)
        staged_db_dir = tmp_root / "db"
        tar_gz_path = tmp_root / f"{snapshot_id}.tar.gz"

        # 1. Snapshot every present SQLite DB safely via SQLite `.backup()`.
        src_db_dir = src_data / "db"
        if src_db_dir.is_dir():
            for db_name in KNOWN_SQLITE_DBS:
                src_db = src_db_dir / db_name
                if src_db.is_file():
                    dst_db = staged_db_dir / db_name
                    _sqlite_backup_consistent(src_db, dst_db)
                    db_files.append(f"db/{db_name}")

        # 2. Pack SQLite copies + raw continuity directories/files into tar.gz.
        with tarfile.open(tar_gz_path, mode="w:gz", compresslevel=6) as tf:
            for rel_db in db_files:
                staged_file = tmp_root / rel_db
                tf.add(staged_file, arcname=rel_db, recursive=False)
                bundled_paths.append(rel_db)

            for subdir in BUNDLED_SUBDIRS:
                target_sub = src_data / subdir
                if target_sub.is_dir() and not target_sub.is_symlink():
                    _add_directory_raw_to_tar(
                        tf,
                        root_dir=target_sub,
                        arc_prefix=subdir,
                        bundled_paths=bundled_paths,
                    )

            for fname in BUNDLED_TOP_FILES:
                target_file = src_data / fname
                if target_file.is_file() and not target_file.is_symlink():
                    tf.add(target_file, arcname=fname, recursive=False)
                    bundled_paths.append(fname)

            if include_nightmares_bank and nightmares_bank.is_dir() and not nightmares_bank.is_symlink():
                _add_directory_raw_to_tar(
                    tf,
                    root_dir=nightmares_bank,
                    arc_prefix="nightmares/bank",
                    bundled_paths=bundled_paths,
                )

            # Embed non-secret internal metadata JSON inside the encrypted tar.
            internal_meta = {
                "snapshot_id": snapshot_id,
                "created_at_utc": created_iso,
                "format_version": BACKUP_FORMAT_VERSION,
                "db_files": db_files,
                "bundled_paths": bundled_paths,
                "excluded_paths": excluded_paths,
                "include_nightmares_bank": bool(include_nightmares_bank),
            }
            meta_file = tmp_root / "_snapshot_meta.json"
            meta_file.write_text(
                json.dumps(internal_meta, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            tf.add(meta_file, arcname="_snapshot_meta.json", recursive=False)

        # 3. Encrypt tar.gz atomically to local output_dir.
        archive_sha256, archive_bytes = _encrypt_file_etm(
            tar_gz_path,
            local_archive,
            passphrase=passphrase,
        )

    # 4. Replicate encrypted archive to optional offsite_dir atomically.
    offsite_archive_str = ""
    if offsite_dir is not None:
        off_root = Path(offsite_dir).resolve()
        off_root.mkdir(parents=True, exist_ok=True)
        off_archive = off_root / archive_name
        _copy_file_atomic(local_archive, off_archive)
        offsite_archive_str = str(off_archive)

    manifest = BackupManifest(
        snapshot_id=snapshot_id,
        created_at_utc=created_iso,
        archive_path=str(local_archive),
        offsite_archive_path=offsite_archive_str,
        archive_sha256=archive_sha256,
        archive_bytes=archive_bytes,
        db_files=tuple(db_files),
        bundled_paths=tuple(bundled_paths),
        excluded_paths=tuple(excluded_paths),
        include_nightmares_bank=bool(include_nightmares_bank),
    )

    # 5. Write non-secret manifest sidecars locally and offsite.
    local_manifest_path = out_root / f"{snapshot_id}.manifest.json"
    _write_json_atomic(local_manifest_path, manifest.to_dict())
    if offsite_dir is not None:
        off_manifest_path = Path(offsite_dir).resolve() / f"{snapshot_id}.manifest.json"
        _write_json_atomic(off_manifest_path, manifest.to_dict())

    return manifest


def _validate_safe_tar_member(member: tarfile.TarInfo, dest_root: Path) -> Path:
    """Reject traversal, absolute paths, symlinks, hardlinks, and device nodes."""
    if not (member.isfile() or member.isdir()):
        raise BackupIntegrityError(
            f"refusing unsafe tar member type for {member.name!r}"
        )
    if member.issym() or member.islnk():
        raise BackupIntegrityError(
            f"refusing link member inside backup archive: {member.name!r}"
        )
    raw_name = member.name.replace("\\", "/")
    if raw_name.startswith("/") or ":" in raw_name:
        raise BackupIntegrityError(f"refusing absolute tar member path: {member.name!r}")
    parts = [p for p in raw_name.split("/") if p not in ("", ".")]
    if any(p == ".." for p in parts):
        raise BackupIntegrityError(f"refusing path traversal tar member: {member.name!r}")
    target = (dest_root.joinpath(*parts)).resolve()
    if not target.is_relative_to(dest_root):
        raise BackupIntegrityError(
            f"tar member escapes destination directory: {member.name!r}"
        )
    return target


def restore_encrypted_backup_snapshot(
    archive_path: str | Path,
    *,
    dest_dir: str | Path,
    passphrase: str,
) -> dict[str, Any]:
    """Authenticate, decrypt, safely extract, and verify a `PVBK0001` snapshot.

    Verifies full HMAC-SHA256 BEFORE decrypting or writing any files to `dest_dir`,
    then verifies `PRAGMA integrity_check == 'ok'` on every restored SQLite DB.
    """
    src_archive = Path(archive_path).resolve()
    dest_root = Path(dest_dir).resolve()

    with tempfile.TemporaryDirectory(prefix="spark_restore_") as tmp_str:
        decrypted_tar = Path(tmp_str) / "restored.tar.gz"
        _decrypt_file_etm(src_archive, decrypted_tar, passphrase=passphrase)

        dest_root.mkdir(parents=True, exist_ok=True)
        restored_files: list[str] = []
        snapshot_meta: dict[str, Any] = {}

        try:
            with tarfile.open(decrypted_tar, mode="r:gz") as tf:
                members = tf.getmembers()
                # Validate ALL members before writing anything to dest_root.
                validated: list[tuple[tarfile.TarInfo, Path]] = [
                    (m, _validate_safe_tar_member(m, dest_root)) for m in members
                ]
                for member, target_path in validated:
                    if member.isdir():
                        target_path.mkdir(parents=True, exist_ok=True)
                        continue
                    extracted = tf.extractfile(member)
                    if extracted is None:
                        continue
                    data = extracted.read()
                    if member.name == "_snapshot_meta.json":
                        try:
                            parsed_meta = json.loads(data.decode("utf-8"))
                            if isinstance(parsed_meta, dict):
                                snapshot_meta = parsed_meta
                        except (UnicodeDecodeError, ValueError):
                            pass
                        continue
                    target_path.parent.mkdir(parents=True, exist_ok=True)
                    target_path.write_bytes(data)
                    restored_files.append(member.name.replace("\\", "/"))
        except tarfile.TarError as exc:
            raise BackupIntegrityError(f"corrupt tar archive inside backup: {exc}") from exc

    # Verify SQLite integrity_check on every restored database file.
    verified_dbs: dict[str, str] = {}
    restored_db_dir = dest_root / "db"
    if restored_db_dir.is_dir():
        for db_path in sorted(restored_db_dir.glob("*.sqlite")):
            con = sqlite3.connect(str(db_path), timeout=30.0)
            try:
                row = con.execute("PRAGMA integrity_check").fetchone()
                status = str(row[0]) if row else "unknown"
            finally:
                con.close()
            verified_dbs[db_path.name] = status
            if status.lower() != "ok":
                raise BackupIntegrityError(
                    f"restored SQLite DB failed integrity_check: {db_path.name} -> {status!r}"
                )

    return {
        "ok": True,
        "archive_path": str(src_archive),
        "dest_dir": str(dest_root),
        "snapshot_id": str(snapshot_meta.get("snapshot_id") or ""),
        "created_at_utc": str(snapshot_meta.get("created_at_utc") or ""),
        "restored_count": len(restored_files),
        "restored_files": sorted(restored_files),
        "verified_dbs": verified_dbs,
    }


def prune_old_backups(
    directory: str | Path,
    *,
    keep: int = 14,
) -> list[str]:
    """Delete oldest `snap_*.pvbk` archives (and matching manifest sidecars) beyond `keep`."""
    if keep <= 0:
        return []
    root = Path(directory)
    if not root.is_dir():
        return []
    archives = sorted(root.glob(f"snap_*{BACKUP_FILE_EXTENSION}"))
    if len(archives) <= keep:
        return []
    to_remove = archives[: len(archives) - keep]
    removed: list[str] = []
    for arc in to_remove:
        stem = arc.name[: -len(BACKUP_FILE_EXTENSION)]
        sidecar = root / f"{stem}.manifest.json"
        arc.unlink(missing_ok=True)
        sidecar.unlink(missing_ok=True)
        removed.append(arc.name)
    return removed
