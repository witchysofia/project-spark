"""Read-only `read_shared` tool for browsing and reading `<base_dir>/shared/`.

Allows the companion (primary-user turns) to traverse directories and read files
placed in the house-wide `shared/` directory while strictly confining all paths
and symlinks inside `shared/`.
"""

from __future__ import annotations

import datetime as dt
import hashlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

from companion.config import get_base_dir
from companion.logging_store import log_companion_event

SHARED_DIR_NAME = "shared"
MAX_SHARED_LIST_ENTRIES = 200
MAX_SHARED_SPAN_LINES = 400
MAX_SHARED_SPAN_CHARS = 48_000
MAX_SHARED_SEARCH_MATCHES = 100


class SharedAccessError(PermissionError):
    """Raised when a requested path attempts to escape `shared/`."""


def resolve_shared_root(
    *,
    shared_dir: str | Path | None = None,
    repo_dir: str | Path | None = None,
) -> Path:
    if shared_dir is not None:
        return Path(shared_dir)
    base = Path(repo_dir) if repo_dir is not None else get_base_dir()
    return base / SHARED_DIR_NAME


def _normalize_shared_rel_path(raw_path: str) -> str:
    cleaned = str(raw_path or "").strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if cleaned in ("", "."):
        return ""
    if "\x00" in cleaned:
        raise SharedAccessError("denied shared path: NUL byte in path")
    if cleaned.startswith("/") or (len(cleaned) >= 2 and cleaned[1] == ":"):
        raise SharedAccessError("denied shared path: absolute paths are not permitted")
    parts = [p for p in cleaned.split("/") if p]
    if any(p == ".." for p in parts):
        raise SharedAccessError("denied shared path: parent traversal '..' is not permitted")
    return "/".join(parts)


def _audit_shared_read(
    *,
    action: str,
    rel_path: str,
    ok: bool,
    detail: str = "",
    logs_dir: str | Path | None = None,
    turn_id: str = "",
    now_utc: dt.datetime | None = None,
) -> None:
    try:
        log_companion_event(
            category="shared_read",
            level="info" if ok else "warning",
            message=f"read_shared({action}, {rel_path or '.'!r}) -> {'ok' if ok else 'refused'}",
            detail={
                "action": action,
                "path": rel_path or ".",
                "ok": ok,
                "detail": detail,
                "turn_id": turn_id,
            },
            logs_dir=logs_dir,
            now_utc=now_utc,
        )
    except Exception:
        pass


def _search_file_lines(
    target: Path,
    *,
    rel_path: str,
    query: str,
    case_sensitive: bool,
    remaining_matches: int,
) -> tuple[int, list[dict[str, Any]], list[dict[str, Any]]] | None:
    """Search one UTF-8 file for `query`; returns `(total_matches, chunks, matches)` or `None` if binary."""
    try:
        text = target.read_bytes().decode("utf-8")
    except (OSError, UnicodeDecodeError):
        return None

    needle = query if case_sensitive else query.casefold()
    lines = text.splitlines()
    total_lines = len(lines)
    total_matches = 0
    chunk_counts: dict[int, int] = {}
    matches: list[dict[str, Any]] = []

    for idx, line in enumerate(lines, start=1):
        hay = line if case_sensitive else line.casefold()
        if needle not in hay:
            continue
        total_matches += 1
        chunk_idx = ((idx - 1) // MAX_SHARED_SPAN_LINES) + 1
        chunk_counts[chunk_idx] = chunk_counts.get(chunk_idx, 0) + 1
        if len(matches) < remaining_matches:
            c_start = (chunk_idx - 1) * MAX_SHARED_SPAN_LINES + 1
            c_end = min(total_lines, chunk_idx * MAX_SHARED_SPAN_LINES)
            matches.append(
                {
                    "path": rel_path,
                    "line": idx,
                    "chunk_index": chunk_idx,
                    "chunk_start_line": c_start,
                    "chunk_end_line": c_end,
                    "snippet": line.strip()[:240],
                }
            )

    chunks = [
        {
            "path": rel_path,
            "chunk_index": c_idx,
            "start_line": (c_idx - 1) * MAX_SHARED_SPAN_LINES + 1,
            "end_line": min(total_lines, c_idx * MAX_SHARED_SPAN_LINES),
            "match_count": count,
        }
        for c_idx, count in sorted(chunk_counts.items())
    ]
    return total_matches, chunks, matches


def read_shared(
    path: str = "",
    *,
    query: str = "",
    case_sensitive: bool = False,
    max_matches: int = 50,
    start_line: int = 1,
    end_line: int | None = None,
    recursive: bool = False,
    max_entries: int = MAX_SHARED_LIST_ENTRIES,
    shared_dir: str | Path | None = None,
    repo_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    turn_id: str = "",
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Traverse a folder, read a file, or search for a string (with chunk locations) inside `shared/`."""
    try:
        rel_posix = _normalize_shared_rel_path(path)
    except SharedAccessError as exc:
        _audit_shared_read(
            action="access",
            rel_path=str(path or ""),
            ok=False,
            detail=str(exc),
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {"ok": False, "status": "refused", "error": str(exc)}

    root_raw = resolve_shared_root(shared_dir=shared_dir, repo_dir=repo_dir)
    if not root_raw.exists():
        _audit_shared_read(
            action="list",
            rel_path=rel_posix,
            ok=True,
            detail="shared directory does not exist yet",
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {
            "ok": True,
            "kind": "directory",
            "path": rel_posix or ".",
            "dirs": [],
            "files": [],
            "total_entries": 0,
            "truncated": False,
        }

    root = root_raw.resolve(strict=True)
    candidate = root if not rel_posix else (root / rel_posix)
    if not candidate.exists():
        _audit_shared_read(
            action="lookup",
            rel_path=rel_posix,
            ok=False,
            detail="path not found",
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {
            "ok": False,
            "status": "not_found",
            "path": rel_posix or ".",
            "error": f"Path not found in shared/: {rel_posix or '.'!r}",
        }

    target = candidate.resolve(strict=True)
    if target != root and root not in target.parents:
        err = "denied shared path: symlink or path escapes shared/ root"
        _audit_shared_read(
            action="escape_attempt",
            rel_path=rel_posix,
            ok=False,
            detail=err,
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {"ok": False, "status": "refused", "error": err}

    clean_query = str(query or "")
    if clean_query:
        match_cap = max(1, min(int(max_matches or 50), MAX_SHARED_SEARCH_MATCHES))
        all_chunks: list[dict[str, Any]] = []
        all_matches: list[dict[str, Any]] = []
        total_matches = 0
        files_searched = 0
        files_matched = 0

        if target.is_file():
            search_targets = [target]
        else:
            search_targets = []
            for child in sorted(target.rglob("*")):
                if child.name == ".gitkeep":
                    continue
                try:
                    rc = child.resolve(strict=True)
                except OSError:
                    continue
                if rc.is_file() and (rc == root or root in rc.parents):
                    search_targets.append(rc)

        for file_path in search_targets:
            rel_file = file_path.relative_to(root).as_posix()
            res = _search_file_lines(
                file_path,
                rel_path=rel_file,
                query=clean_query,
                case_sensitive=bool(case_sensitive),
                remaining_matches=max(0, match_cap - len(all_matches)),
            )
            if res is None:
                continue
            files_searched += 1
            f_total, f_chunks, f_matches = res
            if f_total > 0:
                files_matched += 1
                total_matches += f_total
                all_chunks.extend(f_chunks)
                all_matches.extend(f_matches)

        _audit_shared_read(
            action="search",
            rel_path=rel_posix,
            ok=True,
            detail=f"query_len={len(clean_query)}, matches={total_matches}, chunks={len(all_chunks)}",
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {
            "ok": True,
            "kind": "search",
            "path": rel_posix or ".",
            "query": clean_query,
            "case_sensitive": bool(case_sensitive),
            "chunk_size_lines": MAX_SHARED_SPAN_LINES,
            "files_searched": files_searched,
            "files_matched": files_matched,
            "total_matches": total_matches,
            "returned_matches": len(all_matches),
            "truncated": total_matches > len(all_matches),
            "matching_chunks": all_chunks,
            "matches": all_matches,
        }

    if target.is_dir():
        limit = max(1, min(int(max_entries or MAX_SHARED_LIST_ENTRIES), MAX_SHARED_LIST_ENTRIES))
        dirs: list[str] = []
        files: list[dict[str, Any]] = []
        total_entries = 0
        truncated = False

        iterator = sorted(target.rglob("*")) if recursive else sorted(target.iterdir())
        for child in iterator:
            if child.name == ".gitkeep":
                continue
            try:
                resolved_child = child.resolve(strict=True)
            except OSError:
                continue
            if root not in resolved_child.parents:
                continue
            rel_child = resolved_child.relative_to(root).as_posix()
            total_entries += 1
            if len(dirs) + len(files) >= limit:
                truncated = True
                continue
            if resolved_child.is_dir():
                dirs.append(rel_child)
            elif resolved_child.is_file():
                try:
                    size_b = resolved_child.stat().st_size
                except OSError:
                    size_b = 0
                files.append({"path": rel_child, "size_bytes": size_b})

        _audit_shared_read(
            action="list",
            rel_path=rel_posix,
            ok=True,
            detail=f"dirs={len(dirs)}, files={len(files)}",
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {
            "ok": True,
            "kind": "directory",
            "path": rel_posix or ".",
            "recursive": bool(recursive),
            "dirs": dirs,
            "files": files,
            "total_entries": total_entries,
            "truncated": truncated,
        }

    # Regular file read
    raw_bytes = target.read_bytes()
    sha256 = hashlib.sha256(raw_bytes).hexdigest()
    try:
        text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        _audit_shared_read(
            action="read_binary",
            rel_path=rel_posix,
            ok=False,
            detail=f"non-UTF8 binary file ({len(raw_bytes)} bytes)",
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {
            "ok": False,
            "kind": "file",
            "is_binary": True,
            "path": rel_posix,
            "size_bytes": len(raw_bytes),
            "sha256": sha256,
            "error": "File is not UTF-8 text (binary file cannot be displayed as text).",
        }

    all_lines = text.splitlines()
    total_lines = len(all_lines)
    s_line = max(1, int(start_line or 1))
    req_end = total_lines if end_line is None else max(s_line, int(end_line))
    e_line = min(total_lines, req_end, s_line + MAX_SHARED_SPAN_LINES - 1)
    requested_lines = max(0, min(total_lines, req_end) - s_line + 1) if total_lines > 0 and s_line <= total_lines else 0

    selected = all_lines[s_line - 1 : e_line] if total_lines > 0 and s_line <= total_lines else []
    truncated = req_end < total_lines and False
    cap_reason = ""
    if requested_lines > MAX_SHARED_SPAN_LINES:
        truncated = True
        cap_reason = f"max_lines={MAX_SHARED_SPAN_LINES}"

    out_lines: list[str] = []
    char_count = 0
    for idx, line in enumerate(selected, start=s_line):
        numbered = f"{idx}: {line}"
        if out_lines and char_count + len(numbered) + 1 > MAX_SHARED_SPAN_CHARS:
            truncated = True
            cap_reason = f"max_chars={MAX_SHARED_SPAN_CHARS}"
            e_line = idx - 1
            break
        out_lines.append(numbered)
        char_count += len(numbered) + 1

    returned_lines = len(out_lines)
    _audit_shared_read(
        action="read_file",
        rel_path=rel_posix,
        ok=True,
        detail=f"lines={s_line}-{e_line}/{total_lines}",
        logs_dir=logs_dir,
        turn_id=turn_id,
        now_utc=now_utc,
    )
    return {
        "ok": True,
        "kind": "file",
        "path": rel_posix,
        "size_bytes": len(raw_bytes),
        "sha256": sha256,
        "total_lines": total_lines,
        "start_line": s_line,
        "end_line": e_line if returned_lines > 0 else s_line - 1,
        "requested_lines": requested_lines,
        "returned_lines": returned_lines,
        "truncated": truncated,
        "cap_reason": cap_reason,
        "content": "\n".join(out_lines),
    }


READ_SHARED_TOOL_SCHEMA: dict[str, Any] = {
    "name": "read_shared",
    "description": (
        "Read-only tool (primary & trusted users): browse folders, read text files, or search for a "
        "string inside the house `shared/` directory. Pass `path=''` (or a subfolder) to list "
        "directories/files; pass a file path to read lines (`start_line`/`end_line`, 400 lines/chunk); "
        "or pass `query` (on a file or folder) to find matching lines and which 400-line chunks contain them."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "path": {
                "type": "string",
                "description": (
                    "Relative path inside `shared/` (e.g. '' or '.' for root, "
                    "'notes/subdir' for a folder, or 'notes/file.md' for a file)."
                ),
            },
            "query": {
                "type": "string",
                "description": (
                    "Optional search string. When set, searches the target file (or all text files under "
                    "the target folder) and returns matching snippets plus the exact `matching_chunks` "
                    "(`start_line`..`end_line`) to read next."
                ),
            },
            "case_sensitive": {
                "type": "boolean",
                "description": "Whether `query` search is case-sensitive (default false).",
            },
            "max_matches": {
                "type": "integer",
                "description": "Maximum matching line snippets to return when `query` is set (1-100, default 50).",
            },
            "recursive": {
                "type": "boolean",
                "description": "When `path` is a directory, set true to list nested subfolders/files recursively.",
            },
            "start_line": {
                "type": "integer",
                "description": "1-based start line when reading a file (default 1).",
            },
            "end_line": {
                "type": "integer",
                "description": "Optional 1-based inclusive end line when reading a file (capped at 400 lines per call).",
            },
        },
    },
}


def make_shared_read_tool_handler(
    *,
    shared_dir: str | Path | None = None,
    repo_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    turn_id: str = "",
    now_fn: Callable[[], dt.datetime] | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    def _now() -> dt.datetime:
        return now_fn() if now_fn is not None else dt.datetime.now(dt.timezone.utc)

    def _handler(args: dict[str, Any]) -> dict[str, Any]:
        return read_shared(
            path=str(args.get("path") or ""),
            query=str(args.get("query") or ""),
            case_sensitive=bool(args.get("case_sensitive", False)),
            max_matches=int(args.get("max_matches") or 50),
            start_line=int(args.get("start_line") or 1),
            end_line=int(args["end_line"]) if args.get("end_line") is not None else None,
            recursive=bool(args.get("recursive", False)),
            shared_dir=shared_dir,
            repo_dir=repo_dir,
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=_now(),
        )

    return _handler
