"""Immutable Era Snapshot builder and integrity verifier (Layer 5 Continuity).

Copies all Tier 1 shelf files (`data/shelf/`) plus a small sample of recent
completed turns and a SHA-256 manifest into an immutable directory:
`data/eras/<YYYYMMDD_HHMMSS>_<label>/`.

Era snapshots serve as living voice calibration reference and are never
overwritten once created.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.config import get_data_dir, load_companion_config
from companion.guards.db import list_session_turns, list_sessions, open_turns_db
from companion.memory.library import resolve_library_dir
from companion.memory.shelf import (
    SHELF_FILENAMES,
    estimate_tokens,
    resolve_shelf_dir,
    resolve_shelf_file,
)

_LABEL_CLEAN_RE = re.compile(r"[^a-z0-9_-]+")


@dataclass(frozen=True)
class EraSnapshotResult:
    snapshot_dir: Path
    label: str
    slug: str
    created_at: str
    shelf_files: tuple[str, ...]
    turn_sample_count: int
    manifest_path: Path
    library_files: tuple[str, ...] = ()
    primary_only_turns: bool = True


def resolve_eras_dir(eras_dir: str | Path | None = None) -> Path:
    if eras_dir is not None:
        return Path(eras_dir)
    return get_data_dir() / "eras"


def sanitize_era_label(label: str) -> str:
    if not isinstance(label, str) or not label.strip():
        raise ValueError("era snapshot label must be a non-empty string")
    slug = _LABEL_CLEAN_RE.sub("_", label.strip().lower()).strip("_-")
    if not slug:
        raise ValueError(f"era snapshot label {label!r} produced an empty slug")
    return slug[:64]


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _collect_recent_turns_sample(
    turns_db_path: Path,
    *,
    sample_limit: int,
    owner_username: str | None = None,
) -> list[dict[str, Any]]:
    """Collect recent completed turns, defaulting to primary-user sessions when `owner_username` is set.

    Legacy single-user sessions (`owner_username == ''`) are treated as belonging to the
    primary human so pre-auth calibration sessions remain included while named guest accounts
    are strictly excluded unless `owner_username=None`.
    """
    if not turns_db_path.is_file() or sample_limit <= 0:
        return []
    target_owner = owner_username.strip().lower() if owner_username is not None else None
    con = open_turns_db(turns_db_path)
    try:
        sessions = list_sessions(con)
        collected: list[dict[str, Any]] = []
        for sess in sessions:
            sess_owner = str(sess.get("owner_username") or "").strip().lower()
            if target_owner is not None and sess_owner not in (target_owner, ""):
                continue
            turns = list_session_turns(con, sess["session_id"])
            for t in reversed(turns):
                if t["status"] != "done":
                    continue
                collected.append(
                    {
                        "session_id": t["session_id"],
                        "turn_id": t["turn_id"],
                        "role": t["role"],
                        "speaker": t.get("speaker", ""),
                        "owner_username": sess_owner or (target_owner or ""),
                        "content": t["content"],
                        "shadow_note": t["shadow_note"],
                        "emotion": t["emotion"],
                        "chip_id": t["chip_id"],
                        "model": t["model"],
                        "started_at": t["started_at"],
                        "created_at_utc": t.get("created_at_utc", ""),
                    }
                )
                if len(collected) >= sample_limit:
                    return list(reversed(collected))
        return list(reversed(collected))
    finally:
        con.close()


def _copy_library_json_files(
    src_library: Path,
    dst_library: Path,
) -> tuple[list[str], dict[str, str]]:
    """Copy all `.json` files under `data/library/` (including `people/`), strictly excluding `diary`."""
    copied_rel: list[str] = []
    hashes: dict[str, str] = {}
    if not src_library.is_dir():
        return copied_rel, hashes

    root_resolved = src_library.resolve()
    for src_path in sorted(src_library.rglob("*.json")):
        if not src_path.is_file():
            continue
        try:
            resolved = src_path.resolve()
            rel_path = resolved.relative_to(root_resolved)
        except (OSError, ValueError):
            # Refuse symlinks escaping data/library/.
            continue
        # Hard privacy invariant: NEVER copy anything under a `diary` path segment.
        if any(part.lower() == "diary" for part in rel_path.parts):
            continue
        rel_posix = rel_path.as_posix()
        dst_path = dst_library / rel_path
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(resolved, dst_path)
        manifest_key = f"library/{rel_posix}"
        hashes[manifest_key] = _sha256_bytes(dst_path.read_bytes())
        copied_rel.append(rel_posix)
    return copied_rel, hashes


def create_era_snapshot(
    label: str,
    *,
    shelf_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    eras_dir: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    turns_sample_limit: int = 10,
    include_library: bool = True,
    primary_only_turns: bool = True,
    timestamp: dt.datetime | None = None,
) -> EraSnapshotResult:
    """Create an immutable era snapshot in `data/eras/<YYYYMMDD_HHMMSS>_<label>/`.

    Includes all Tier 1 shelf files, optionally all Tier 2 `data/library/**/*.json` files
    (including `people/`, STRICTLY excluding `data/diary/`), a recent completed turn sample
    (defaulting to primary-user sessions only), and a SHA-256 `manifest.json`.
    """
    slug = sanitize_era_label(label)
    cfg = load_companion_config(companion_cfg_path)
    src_shelf = resolve_shelf_dir(shelf_dir)
    base_eras = resolve_eras_dir(eras_dir)
    base_eras.mkdir(parents=True, exist_ok=True)

    ts = timestamp if timestamp is not None else dt.datetime.now(dt.timezone.utc)
    stamp = ts.strftime("%Y%m%d_%H%M%S")
    snapshot_dir = base_eras / f"{stamp}_{slug}"
    if snapshot_dir.exists():
        raise FileExistsError(
            f"era snapshot directory already exists and is immutable: {snapshot_dir}"
        )

    # Verify all required live shelf files exist (fail closed; never snapshot .example.md).
    from companion.memory.shelf import (
        CUE_INDEX_FILENAME,
        FORMAT_SHELF_FILENAME,
        active_shelf_filenames,
    )

    include_format = bool(cfg.format_shelf_enabled) or (src_shelf / FORMAT_SHELF_FILENAME).is_file()
    snapshot_shelf_files = active_shelf_filenames(include_format=include_format)
    if (src_shelf / CUE_INDEX_FILENAME).is_file():
        snapshot_shelf_files = snapshot_shelf_files + (CUE_INDEX_FILENAME,)
    resolved_files = {
        f: resolve_shelf_file(f, shelf_dir=src_shelf, fallback_to_example=False)
        for f in snapshot_shelf_files
    }
    missing = [f for f, p in resolved_files.items() if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"cannot snapshot era; missing shelf files: {missing}")

    snapshot_dir.mkdir(parents=False, exist_ok=False)
    shelf_out_dir = snapshot_dir / "shelf"
    shelf_out_dir.mkdir(parents=False, exist_ok=False)

    file_hashes: dict[str, str] = {}
    total_tokens = 0
    for fname in snapshot_shelf_files:
        src = resolved_files[fname]
        dst = shelf_out_dir / fname
        shutil.copy2(src, dst)
        raw_bytes = dst.read_bytes()
        file_hashes[f"shelf/{fname}"] = _sha256_bytes(raw_bytes)
        total_tokens += estimate_tokens(raw_bytes.decode("utf-8"))

    copied_library_files: list[str] = []
    if include_library:
        src_library = resolve_library_dir(library_dir)
        lib_out_dir = snapshot_dir / "library"
        copied_library_files, lib_hashes = _copy_library_json_files(src_library, lib_out_dir)
        file_hashes.update(lib_hashes)

    db_path = (
        Path(turns_db_path)
        if turns_db_path is not None
        else get_data_dir() / "db" / "turns.sqlite"
    )
    sample_owner = cfg.primary_username if primary_only_turns else None
    sample_turns = _collect_recent_turns_sample(
        db_path,
        sample_limit=turns_sample_limit,
        owner_username=sample_owner,
    )
    turns_sample_path = snapshot_dir / "recent_turns.json"
    turns_bytes = (json.dumps(sample_turns, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    turns_sample_path.write_bytes(turns_bytes)
    file_hashes["recent_turns.json"] = _sha256_bytes(turns_bytes)

    manifest = {
        "immutable": True,
        "label": label.strip(),
        "slug": slug,
        "created_at": ts.isoformat(),
        "companion_name": cfg.name,
        "shelf_token_estimate": total_tokens,
        "include_library": bool(include_library),
        "library_file_count": len(copied_library_files),
        "primary_only_turns": bool(primary_only_turns),
        "turn_sample_count": len(sample_turns),
        "sha256": file_hashes,
    }
    manifest_path = snapshot_dir / "manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    return EraSnapshotResult(
        snapshot_dir=snapshot_dir,
        label=label.strip(),
        slug=slug,
        created_at=ts.isoformat(),
        shelf_files=snapshot_shelf_files,
        turn_sample_count=len(sample_turns),
        manifest_path=manifest_path,
        library_files=tuple(copied_library_files),
        primary_only_turns=bool(primary_only_turns),
    )


def verify_era_snapshot(snapshot_dir: str | Path) -> bool:
    """Verify every file recorded in `manifest.json` matches its immutable SHA-256 hash."""
    root = Path(snapshot_dir)
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return False
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    hashes = manifest.get("sha256")
    if not isinstance(hashes, dict) or not hashes:
        return False
    for rel_path, expected_hash in hashes.items():
        file_path = root / rel_path
        if not file_path.is_file():
            return False
        if _sha256_bytes(file_path.read_bytes()) != expected_hash:
            return False
    return True
