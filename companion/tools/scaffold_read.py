"""Read-only scaffold source inspection, narrow telemetry summary, and citation verifier (`sug_0522f367dc2c`).

Primary-user-only read-only tools allowing the companion to inspect its own scaffold
source, verify plan citations against live AST/lines, check env variable names
(never values), and independently verify measured cache & emotion telemetry.

Hard Security Guarantees:
- Strict read-only: zero write paths anywhere in this module.
- `Path.resolve(strict=True)` is ALWAYS executed BEFORE allowlist prefix checks
  so symlinks / directory junctions escaping allowlisted roots or targeting
  `.env` / `data/diary/` / `data/nightmares/` / `data/db/` are hard-refused.
- Zero tree-wide regex/glob text search tool (`search_scaffold_files` uses bounded literal
  substring matching with file-size, binary, and result caps under the same strict gate).
- Every call (allowed or refused) is audit-logged to `data/logs/companion.jsonl`
  under `category="scaffold_read"` without ever logging secrets or file bodies.
"""

from __future__ import annotations

import ast
import datetime as dt
import hashlib
import json
import os
import re
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from companion.config import get_base_dir
from companion.logging_store import log_companion_event
from companion.memory.cache_telemetry import (
    load_cache_telemetry_events,
    summarize_cache_telemetry,
)
from companion.memory.emotion_telemetry import (
    evaluate_format_reminder_gate,
    infer_emotion_salience_adjustment,
    load_emotion_telemetry_events,
    summarize_emotion_telemetry,
)

ALLOWED_READ_ROOTS: tuple[str, ...] = (
    "companion",
    "config",
    "tests",
    "docs/future_implementations",
    "data/library",
    "data/shelf",
    "data/backups/shelf",
    "data/test_runs",
)

ENTITY_SCOPED_READ_ROOTS: tuple[str, ...] = (
    "config",
    "data/library",
    "data/shelf",
    "data/backups/shelf",
)

# Strictly `config` ONLY may fall back to house-root `config/` in multi-entity mode
# so residents can inspect house-level configs (`shelf_policy.json`, `shared_store.json`,
# `models.json`, etc.) without EVER crossing into house/sibling `data/library` or `data/shelf`.
HOUSE_CONFIG_FALLBACK_ROOT: str = "config"

DENIED_PATH_PREFIXES: tuple[str, ...] = (
    ".env",
    "entities",
    "data/diary",
    "data/nightmares",
    "data/thinking",
    "data/db",
    "data/backups",
    "data/browser_profile",
    "data/attachments",
    "data/mailbox",
    "data/store",
    "data/audit",
)

# Narrow, explicitly enumerated carve-outs inside `DENIED_PATH_PREFIXES` (`sug_5f52b4fb9ed1`, `sug_6ee34f40360a`).
# Every carve-out MUST also be present in `ALLOWED_READ_ROOTS` and is logged via `gate_exception` on use.
DENY_EXCEPTIONS: tuple[str, ...] = (
    "data/backups/shelf",
)

MAX_LIST_ENTRIES: int = 200
MAX_SPAN_LINES: int = 200
MAX_SPAN_CHARS: int = 24_000
MAX_SYMBOL_MATCHES: int = 30
DEFAULT_SEARCH_MATCHES: int = 50
MAX_SEARCH_MATCHES: int = 200
MAX_SEARCH_CHUNKS: int = 50
MAX_SEARCH_FILE_BYTES: int = 1_000_000
MAX_SEARCH_LINE_CHARS: int = 200
MAX_CITATIONS_PER_CALL: int = 50
MAX_RECENT_TELEMETRY: int = 50

_ENV_KEY_RE = re.compile(r"^(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")


class ScaffoldAccessError(PermissionError):
    """Raised when a requested path violates allowlist, denylist, or symlink confinement."""


def _resolve_repo_root(repo_dir: str | Path | None = None) -> Path:
    base = Path(repo_dir) if repo_dir is not None else get_base_dir()
    return base.resolve(strict=True)


def _normalize_rel_input(raw_path: str) -> str:
    cleaned = str(raw_path or "").strip().replace("\\", "/")
    while cleaned.startswith("./"):
        cleaned = cleaned[2:]
    if not cleaned:
        raise ValueError("path must be a non-empty repository-relative path")
    if "\x00" in cleaned:
        raise ScaffoldAccessError("denied scaffold path: NUL byte in path")
    if cleaned.startswith("/") or (len(cleaned) >= 2 and cleaned[1] == ":"):
        raise ScaffoldAccessError("denied scaffold path: absolute paths are not permitted")
    parts = [p for p in cleaned.split("/") if p]
    if any(p == ".." for p in parts):
        raise ScaffoldAccessError("denied scaffold path: parent traversal '..' is not permitted")
    return "/".join(parts)


def _matches_prefix(low: str, prefix: str) -> bool:
    p = prefix.strip().lower().rstrip("/")
    return bool(p) and (low == p or low.startswith(p + "/"))


def _matched_deny_exception(rel_posix: str) -> str | None:
    low = rel_posix.strip().lower().lstrip("/")
    for exc in DENY_EXCEPTIONS:
        if _matches_prefix(low, exc):
            return exc
    return None


def _evaluate_path_gate(rel_posix: str) -> tuple[bool, str, bool]:
    """Evaluate a normalized repo-relative POSIX path fail-closed.

    Order: secret/git segments -> `DENIED_PATH_PREFIXES` -> `DENY_EXCEPTIONS` -> `ALLOWED_READ_ROOTS` -> refuse.
    Returns `(allowed, matched_rule, via_deny_exception)`.
    """
    low = rel_posix.strip().lower().lstrip("/")
    if not low:
        return False, "deny:empty", False
    segments = low.split("/")
    if any(seg == ".git" or seg == ".env" or seg.startswith(".env.") for seg in segments):
        return False, "deny:secret_or_git", False

    matched_deny: str | None = None
    for pref in DENIED_PATH_PREFIXES:
        if _matches_prefix(low, pref):
            matched_deny = pref
            break

    matched_allow: str | None = None
    for root in ALLOWED_READ_ROOTS:
        if _matches_prefix(low, root):
            matched_allow = root
            break

    if matched_deny is not None:
        exc = _matched_deny_exception(low)
        if exc is not None and matched_allow is not None:
            return True, f"deny_exception:{exc}", True
        return False, f"deny:{matched_deny}", False

    if matched_allow is not None:
        return True, f"allow:{matched_allow}", False

    return False, "outside_allowlist", False


def _matches_denied_prefix(rel_posix: str) -> bool:
    low = rel_posix.strip().lower().lstrip("/")
    if not low:
        return True
    segments = low.split("/")
    if any(seg == ".git" or seg == ".env" or seg.startswith(".env.") for seg in segments):
        return True
    if _matched_deny_exception(low) is not None:
        return False
    for pref in DENIED_PATH_PREFIXES:
        if _matches_prefix(low, pref):
            return True
    return False


def _matches_allowed_root(rel_posix: str) -> bool:
    low = rel_posix.strip().lower().lstrip("/")
    for root in ALLOWED_READ_ROOTS:
        if _matches_prefix(low, root):
            return True
    return False


def _matches_entity_scoped_root(rel_posix: str) -> bool:
    low = rel_posix.strip().lower().lstrip("/")
    for root in ENTITY_SCOPED_READ_ROOTS:
        if _matches_prefix(low, root):
            return True
    return False


def _matches_house_config_root(rel_posix: str) -> bool:
    low = rel_posix.strip().lower().lstrip("/")
    return _matches_prefix(low, HOUSE_CONFIG_FALLBACK_ROOT)


def _format_scaffold_gate_summary() -> str:
    """Single-source description string interpolated directly from gate constants (`sug_6ee34f40360a`)."""
    allowed_str = ", ".join(f"`{r}/`" for r in ALLOWED_READ_ROOTS)
    denied_str = ", ".join(
        f"`{p}`" if p.startswith(".") else f"`{p}/`" for p in DENIED_PATH_PREFIXES
    )
    if DENY_EXCEPTIONS:
        exc_str = ", ".join(f"`{e}/`" for e in DENY_EXCEPTIONS)
        return (
            f"Allowed roots: {allowed_str}. "
            f"Hard-refused prefixes: {denied_str} "
            f"(narrow deny-exceptions: {exc_str}, entity-scoped and logged via `gate_exception`; "
            "all other paths outside allowed roots are refused fail-closed)."
        )
    return (
        f"Allowed roots: {allowed_str}. "
        f"Hard-refused prefixes: {denied_str} "
        "(all other paths outside allowed roots are refused fail-closed)."
    )


def _active_entity_root_for(repo_root: Path) -> Path | None:
    """Return active entity's resolved `root_dir` when it sits under `repo_root`."""
    from companion.entities import get_active_entity

    ctx = get_active_entity()
    if ctx is None:
        return None
    try:
        ent_root = ctx.root_dir.resolve(strict=True)
    except OSError:
        return None
    if not ent_root.is_relative_to(repo_root):
        return None
    return ent_root


def _resolve_allowed_file_with_rule(
    raw_path: str,
    *,
    repo_root: Path,
) -> tuple[Path, str, str, bool]:
    """Resolve `raw_path` with `Path.resolve(strict=True)` and return `(resolved, canonical_rel, matched_rule, via_deny_exception)`."""
    norm_input = _normalize_rel_input(raw_path)

    # Check normalized input against denied prefixes immediately (prevents existence probing).
    if _matches_denied_prefix(norm_input):
        raise ScaffoldAccessError(f"path is denied by scaffold policy: {norm_input!r}")

    ent_root = _active_entity_root_for(repo_root)
    is_ent_scoped = ent_root is not None and _matches_entity_scoped_root(norm_input)
    if is_ent_scoped:
        anchor_root = ent_root
    else:
        anchor_root = repo_root

    candidate = anchor_root / Path(norm_input)
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError as exc:
        if is_ent_scoped and _matches_house_config_root(norm_input):
            # House-root fallback strictly for `config/<file>` (never `data/library` or `data/shelf`).
            anchor_root = repo_root
            house_candidate = repo_root / Path(norm_input)
            try:
                resolved = house_candidate.resolve(strict=True)
            except FileNotFoundError as exc2:
                raise FileNotFoundError(
                    f"scaffold config file not found in active entity or house config: {norm_input!r}"
                ) from exc2
            except OSError as exc2:
                raise ScaffoldAccessError(
                    f"cannot resolve scaffold path {norm_input!r}: {exc2}"
                ) from exc2
        else:
            allowed_pre, rule_pre, _ = _evaluate_path_gate(norm_input)
            if not allowed_pre:
                raise ScaffoldAccessError(
                    f"path is outside allowlisted scaffold roots ({rule_pre}): {norm_input!r}"
                ) from exc
            if is_ent_scoped:
                raise FileNotFoundError(
                    f"scaffold file not found in active entity scope: {norm_input!r}"
                ) from exc
            raise FileNotFoundError(f"scaffold file not found: {norm_input!r}") from exc
    except OSError as exc:
        raise ScaffoldAccessError(f"cannot resolve scaffold path {norm_input!r}: {exc}") from exc

    # Verify resolved real path stays strictly inside its confinement root
    # (prevents symlinks/junctions from escaping repo or crossing into a sibling entity).
    if not resolved.is_relative_to(anchor_root):
        raise ScaffoldAccessError(
            f"symlink escapes repository root for requested path: {norm_input!r}"
        )

    canonical_rel = resolved.relative_to(anchor_root).as_posix()

    # Check resolved canonical path fail-closed against denylist, deny-exceptions, and allowlist.
    allowed, matched_rule, via_deny_exception = _evaluate_path_gate(canonical_rel)
    if not allowed:
        if matched_rule.startswith("deny:"):
            raise ScaffoldAccessError(
                f"path is denied by scaffold policy after symlink resolution ({matched_rule}): {norm_input!r}"
            )
        raise ScaffoldAccessError(
            f"path is outside allowlisted scaffold roots after symlink resolution ({matched_rule}): {norm_input!r}"
        )
    if not resolved.is_file():
        raise ValueError(f"target is not a regular file: {canonical_rel!r}")

    return resolved, canonical_rel, matched_rule, via_deny_exception


def _resolve_allowed_file(
    raw_path: str,
    *,
    repo_root: Path,
) -> tuple[Path, str]:
    """Resolve `raw_path` with `Path.resolve(strict=True)` BEFORE allowlist validation."""
    resolved, canonical_rel, _rule, _via_exc = _resolve_allowed_file_with_rule(
        raw_path,
        repo_root=repo_root,
    )
    return resolved, canonical_rel


def _log_gate_exception(
    *,
    tool: str,
    normalized_path: str,
    matched_rule: str,
    logs_dir: str | Path | None = None,
    turn_id: str = "",
    now_utc: dt.datetime | None = None,
) -> None:
    """Emit a structured `gate_exception` log event (zero file prose) when a read passes via `DENY_EXCEPTIONS`."""
    detail: dict[str, Any] = {
        "event": "gate_exception",
        "tool": str(tool),
        "normalized_path": str(normalized_path),
        "matched_rule": str(matched_rule),
    }
    if turn_id:
        detail["turn_id"] = turn_id
    log_companion_event(
        category="scaffold_read",
        level="info",
        message=f"gate_exception:{tool} ({matched_rule}) {normalized_path}",
        detail=detail,
        logs_dir=logs_dir,
        now_utc=now_utc,
        emit_python_log=False,
    )


def _audit_log(
    *,
    tool: str,
    status: str,
    detail: dict[str, Any],
    logs_dir: str | Path | None = None,
    turn_id: str = "",
    now_utc: dt.datetime | None = None,
) -> None:
    payload = {"tool": tool, "status": status, **detail}
    if turn_id:
        payload["turn_id"] = turn_id
    log_companion_event(
        category="scaffold_read",
        level="info" if status == "ok" else "warning",
        message=f"scaffold_read:{tool} ({status})",
        detail=payload,
        logs_dir=logs_dir,
        now_utc=now_utc,
        emit_python_log=False,
    )


def _iter_allowlisted_files(
    repo_root: Path,
    *,
    prefix: str = "",
) -> list[tuple[Path, str]]:
    """Yield `(resolved_path, canonical_rel)` for all allowlisted regular files."""
    clean_prefix = ""
    if prefix:
        clean_prefix = _normalize_rel_input(prefix)
        if _matches_denied_prefix(clean_prefix):
            raise ScaffoldAccessError(f"path is denied by scaffold policy: {clean_prefix!r}")
        # Allow either a subpath of an allowed root OR an ancestor of an allowed root (e.g. "data" or "docs").
        is_allowed_or_ancestor = _matches_allowed_root(clean_prefix) or any(
            r.lower().startswith(clean_prefix.lower() + "/") for r in ALLOWED_READ_ROOTS
        )
        if not is_allowed_or_ancestor:
            raise ScaffoldAccessError(
                f"prefix is outside allowlisted scaffold roots: {clean_prefix!r}"
            )

    seen_rel: set[str] = set()
    results: list[tuple[Path, str]] = []
    ent_root = _active_entity_root_for(repo_root)

    for root_rel in ALLOWED_READ_ROOTS:
        if ent_root is not None and _matches_entity_scoped_root(root_rel):
            anchor_roots = [ent_root]
            if _matches_house_config_root(root_rel):
                anchor_roots.append(repo_root)
        else:
            anchor_roots = [repo_root]
        for anchor_root in anchor_roots:
            root_candidate = anchor_root / Path(root_rel)
            if not root_candidate.exists():
                continue
            try:
                root_resolved = root_candidate.resolve(strict=True)
            except OSError:
                continue
            if not root_resolved.is_relative_to(anchor_root):
                continue
            for dirpath, dirnames, filenames in os.walk(root_resolved):
                dirnames.sort()
                dirnames[:] = [
                    d
                    for d in dirnames
                    if d != "__pycache__"
                    and not d.startswith(".")
                    and not (Path(dirpath) / d).is_symlink()
                ]
                for fname in sorted(filenames):
                    if fname.endswith((".pyc", ".pyo")):
                        continue
                    fpath = Path(dirpath) / fname
                    try:
                        fresolved = fpath.resolve(strict=True)
                    except OSError:
                        continue
                    if not fresolved.is_file() or not fresolved.is_relative_to(anchor_root):
                        continue
                    crel = fresolved.relative_to(anchor_root).as_posix()
                    if _matches_denied_prefix(crel) or not _matches_allowed_root(crel):
                        continue
                    if clean_prefix and not (
                        crel == clean_prefix or crel.startswith(clean_prefix + "/")
                    ):
                        continue
                    if crel not in seen_rel:
                        seen_rel.add(crel)
                        results.append((fresolved, crel))

    results.sort(key=lambda item: item[1])
    return results


def _collect_ast_symbols(source: str) -> list[dict[str, Any]]:
    """Extract classes, functions, async functions, and top-level constants via `ast.parse`."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return []

    symbols: list[dict[str, Any]] = []

    def _visit(node: ast.AST, parents: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                qual = ".".join((*parents, child.name))
                symbols.append(
                    {
                        "qualname": qual,
                        "name": child.name,
                        "kind": "class",
                        "start_line": int(child.lineno),
                        "end_line": int(getattr(child, "end_lineno", child.lineno) or child.lineno),
                        "signature": "",
                    }
                )
                _visit(child, (*parents, child.name))
            elif isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                qual = ".".join((*parents, child.name))
                kind = "async_function" if isinstance(child, ast.AsyncFunctionDef) else "function"
                try:
                    sig = f"({ast.unparse(child.args)})"
                except Exception:
                    sig = "()"
                symbols.append(
                    {
                        "qualname": qual,
                        "name": child.name,
                        "kind": kind,
                        "start_line": int(child.lineno),
                        "end_line": int(getattr(child, "end_lineno", child.lineno) or child.lineno),
                        "signature": sig,
                    }
                )
                _visit(child, (*parents, child.name))
            elif not parents and isinstance(child, ast.Assign):
                for tgt in child.targets:
                    if isinstance(tgt, ast.Name):
                        symbols.append(
                            {
                                "qualname": tgt.id,
                                "name": tgt.id,
                                "kind": "constant",
                                "start_line": int(child.lineno),
                                "end_line": int(
                                    getattr(child, "end_lineno", child.lineno) or child.lineno
                                ),
                                "signature": "",
                            }
                        )
            elif not parents and isinstance(child, ast.AnnAssign) and isinstance(
                child.target, ast.Name
            ):
                symbols.append(
                    {
                        "qualname": child.target.id,
                        "name": child.target.id,
                        "kind": "constant",
                        "start_line": int(child.lineno),
                        "end_line": int(
                            getattr(child, "end_lineno", child.lineno) or child.lineno
                        ),
                        "signature": "",
                    }
                )

    _visit(tree, ())
    return symbols


def _find_enclosing_symbol(
    symbols: Sequence[dict[str, Any]],
    start_line: int,
    end_line: int,
) -> dict[str, Any] | None:
    """Return the innermost class/function enclosing `start_line` (or midpoint of span)."""
    target_line = start_line
    enclosing = [
        s
        for s in symbols
        if s["kind"] in ("class", "function", "async_function")
        and s["start_line"] <= target_line <= s["end_line"]
    ]
    if not enclosing and end_line >= start_line:
        mid = (start_line + end_line) // 2
        enclosing = [
            s
            for s in symbols
            if s["kind"] in ("class", "function", "async_function")
            and s["start_line"] <= mid <= s["end_line"]
        ]
    if not enclosing:
        return None
    enclosing.sort(key=lambda s: (s["end_line"] - s["start_line"], -s["qualname"].count(".")))
    best = enclosing[0]
    return {
        "qualname": best["qualname"],
        "kind": best["kind"],
        "start_line": best["start_line"],
        "end_line": best["end_line"],
    }


def list_scaffold_files(
    prefix: str = "",
    *,
    max_entries: int = MAX_LIST_ENTRIES,
    repo_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    turn_id: str = "",
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """List allowlisted scaffold files under an optional repository-relative prefix."""
    repo_root = _resolve_repo_root(repo_dir)
    cap = max(1, min(int(max_entries or MAX_LIST_ENTRIES), MAX_LIST_ENTRIES))
    try:
        items = _iter_allowlisted_files(repo_root, prefix=prefix)
    except (ScaffoldAccessError, ValueError) as exc:
        _audit_log(
            tool="list_scaffold_files",
            status="refused",
            detail={"prefix": str(prefix or ""), "error": str(exc)},
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {"ok": False, "status": "refused", "error": str(exc)}

    total = len(items)
    truncated = total > cap
    sliced = items[:cap]
    entries = [
        {"path": crel, "bytes": int(fpath.stat().st_size)}
        for fpath, crel in sliced
    ]
    norm_prefix = _normalize_rel_input(prefix) if prefix else ""
    if norm_prefix:
        _allowed_p, matched_p_rule, via_exc_p = _evaluate_path_gate(norm_prefix)
        if via_exc_p:
            _log_gate_exception(
                tool="list_scaffold_files",
                normalized_path=norm_prefix,
                matched_rule=matched_p_rule,
                logs_dir=logs_dir,
                turn_id=turn_id,
                now_utc=now_utc,
            )
    _audit_log(
        tool="list_scaffold_files",
        status="ok",
        detail={
            "prefix": norm_prefix,
            "returned": len(entries),
            "total_matching": total,
            "truncated": truncated,
        },
        logs_dir=logs_dir,
        turn_id=turn_id,
        now_utc=now_utc,
    )
    return {
        "ok": True,
        "evidence": "MEASURED",
        "prefix": norm_prefix,
        "allowed_roots": list(ALLOWED_READ_ROOTS),
        "deny_exceptions": list(DENY_EXCEPTIONS),
        "files": entries,
        "returned": len(entries),
        "total_matching": total,
        "truncated": truncated,
        "cap_reason": "max_entries_cap" if truncated else "",
    }


def read_scaffold_span(
    path: str,
    start_line: int = 1,
    end_line: int | None = None,
    *,
    max_lines: int = MAX_SPAN_LINES,
    max_chars: int = MAX_SPAN_CHARS,
    repo_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    turn_id: str = "",
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Read an exact numbered line span with AST enclosing symbol, total_lines, and loud truncation."""
    repo_root = _resolve_repo_root(repo_dir)
    try:
        resolved, canonical_rel, matched_rule, via_deny_exception = _resolve_allowed_file_with_rule(
            path,
            repo_root=repo_root,
        )
    except (ScaffoldAccessError, FileNotFoundError, ValueError) as exc:
        _audit_log(
            tool="read_scaffold_span",
            status="refused",
            detail={"path": str(path or ""), "error": str(exc)},
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {"ok": False, "status": "refused", "error": str(exc)}

    if via_deny_exception:
        _log_gate_exception(
            tool="read_scaffold_span",
            normalized_path=canonical_rel,
            matched_rule=matched_rule,
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )

    raw_bytes = resolved.read_bytes()
    sha12 = hashlib.sha256(raw_bytes).hexdigest()[:12]
    text = raw_bytes.decode("utf-8", errors="replace")
    all_lines = text.splitlines()
    total_lines = len(all_lines)

    eff_max_lines = max(1, min(int(max_lines or MAX_SPAN_LINES), MAX_SPAN_LINES))
    eff_max_chars = max(200, min(int(max_chars or MAX_SPAN_CHARS), MAX_SPAN_CHARS))

    try:
        req_start = max(1, int(start_line))
    except (TypeError, ValueError):
        return {"ok": False, "status": "refused", "error": "start_line must be a positive integer"}

    if end_line is None:
        req_end = min(total_lines, req_start + eff_max_lines - 1) if total_lines > 0 else 0
    else:
        try:
            req_end = int(end_line)
        except (TypeError, ValueError):
            return {"ok": False, "status": "refused", "error": "end_line must be an integer"}
        if req_end < req_start:
            return {"ok": False, "status": "refused", "error": "end_line must be >= start_line"}

    if total_lines == 0 or req_start > total_lines:
        _audit_log(
            tool="read_scaffold_span",
            status="ok",
            detail={
                "path": canonical_rel,
                "matched_rule": matched_rule,
                "start_line": req_start,
                "end_line": req_end,
                "total_lines": total_lines,
                "returned_lines": 0,
                "truncated": False,
            },
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {
            "ok": True,
            "evidence": "MEASURED",
            "path": canonical_rel,
            "matched_rule": matched_rule,
            "sha256_prefix": sha12,
            "start_line": req_start,
            "end_line": req_start - 1,
            "total_lines": total_lines,
            "requested_lines": 0,
            "returned_lines": 0,
            "truncated": False,
            "cap_reason": "",
            "enclosing_symbol": None,
            "symbols_in_span": [],
            "content": "",
        }

    clamped_req_end = min(req_end, total_lines)
    requested_lines = clamped_req_end - req_start + 1

    truncated = False
    cap_reason = ""
    effective_end = clamped_req_end
    if requested_lines > eff_max_lines:
        effective_end = req_start + eff_max_lines - 1
        truncated = True
        cap_reason = "max_lines_cap"

    numbered: list[str] = []
    used_chars = 0
    actual_end = req_start - 1
    for ln_no in range(req_start, effective_end + 1):
        formatted = f"{ln_no}: {all_lines[ln_no - 1]}"
        added = len(formatted) + (1 if numbered else 0)
        if numbered and used_chars + added > eff_max_chars:
            truncated = True
            cap_reason = "max_chars_cap"
            break
        if not numbered and added > eff_max_chars:
            numbered.append(formatted[:eff_max_chars])
            used_chars = eff_max_chars
            actual_end = ln_no
            truncated = True
            cap_reason = "max_chars_cap"
            break
        numbered.append(formatted)
        used_chars += added
        actual_end = ln_no

    returned_lines = len(numbered)
    enclosing_symbol: dict[str, Any] | None = None
    symbols_in_span: list[dict[str, Any]] = []
    if resolved.suffix.lower() == ".py":
        ast_syms = _collect_ast_symbols(text)
        enclosing_symbol = _find_enclosing_symbol(ast_syms, req_start, actual_end)
        symbols_in_span = [
            {
                "qualname": s["qualname"],
                "kind": s["kind"],
                "start_line": s["start_line"],
                "end_line": s["end_line"],
            }
            for s in ast_syms
            if s["start_line"] <= actual_end and s["end_line"] >= req_start
        ][:20]

    _audit_log(
        tool="read_scaffold_span",
        status="ok",
        detail={
            "path": canonical_rel,
            "matched_rule": matched_rule,
            "start_line": req_start,
            "end_line": actual_end,
            "total_lines": total_lines,
            "requested_lines": requested_lines,
            "returned_lines": returned_lines,
            "truncated": truncated,
            "cap_reason": cap_reason,
        },
        logs_dir=logs_dir,
        turn_id=turn_id,
        now_utc=now_utc,
    )

    result_payload: dict[str, Any] = {
        "ok": True,
        "evidence": "MEASURED",
        "path": canonical_rel,
        "matched_rule": matched_rule,
        "sha256_prefix": sha12,
        "start_line": req_start,
        "end_line": actual_end,
        "total_lines": total_lines,
        "requested_lines": requested_lines,
        "returned_lines": returned_lines,
        "truncated": truncated,
        "cap_reason": cap_reason,
        "enclosing_symbol": enclosing_symbol,
        "symbols_in_span": symbols_in_span,
        "content": "\n".join(numbered),
    }
    if canonical_rel == "data/test_runs/latest.json":
        try:
            from companion.testing.artifact import evaluate_artifact_freshness

            parsed_art = json.loads(text)
            if isinstance(parsed_art, dict):
                result_payload["test_artifact_freshness"] = evaluate_artifact_freshness(
                    parsed_art,
                    repo_dir=repo_root,
                )
        except Exception as exc:
            result_payload["test_artifact_freshness"] = {
                "fresh": False,
                "status": "parse_error",
                "notice": f"STALE/UNREADABLE: failed to verify artifact ({type(exc).__name__}).",
            }
    return result_payload


def lookup_scaffold_symbol(
    symbol_name: str,
    *,
    path: str = "",
    max_matches: int = MAX_SYMBOL_MATCHES,
    repo_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    turn_id: str = "",
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """AST-only symbol definition lookup across allowlisted Python files (no regex text grep)."""
    target = str(symbol_name or "").strip()
    if not target:
        return {"ok": False, "status": "refused", "error": "symbol_name must be a non-empty string"}

    repo_root = _resolve_repo_root(repo_dir)
    cap = max(1, min(int(max_matches or MAX_SYMBOL_MATCHES), MAX_SYMBOL_MATCHES))

    try:
        files = _iter_allowlisted_files(repo_root, prefix=path)
    except (ScaffoldAccessError, ValueError) as exc:
        _audit_log(
            tool="lookup_scaffold_symbol",
            status="refused",
            detail={"symbol_name": target, "path": str(path or ""), "error": str(exc)},
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {"ok": False, "status": "refused", "error": str(exc)}

    py_files = [(fp, rel) for fp, rel in files if fp.suffix.lower() == ".py"]
    exact_matches: list[dict[str, Any]] = []
    ci_matches: list[dict[str, Any]] = []
    target_low = target.lower()

    for fp, rel in py_files:
        try:
            src = fp.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
        total_lines = len(src.splitlines())
        for sym in _collect_ast_symbols(src):
            q = sym["qualname"]
            n = sym["name"]
            entry = {
                "path": rel,
                "qualname": q,
                "kind": sym["kind"],
                "start_line": sym["start_line"],
                "end_line": sym["end_line"],
                "signature": sym["signature"],
                "total_lines": total_lines,
            }
            if q == target or n == target or q.endswith("." + target):
                exact_matches.append(entry)
            elif (
                q.lower() == target_low
                or n.lower() == target_low
                or q.lower().endswith("." + target_low)
            ):
                ci_matches.append(entry)

    all_matches = exact_matches if exact_matches else ci_matches
    total = len(all_matches)
    truncated = total > cap
    sliced = all_matches[:cap]

    _audit_log(
        tool="lookup_scaffold_symbol",
        status="ok",
        detail={
            "symbol_name": target,
            "path": str(path or ""),
            "returned": len(sliced),
            "total_matches": total,
            "truncated": truncated,
        },
        logs_dir=logs_dir,
        turn_id=turn_id,
        now_utc=now_utc,
    )

    return {
        "ok": True,
        "evidence": "MEASURED",
        "symbol_name": target,
        "matches": sliced,
        "returned": len(sliced),
        "total_matches": total,
        "truncated": truncated,
        "cap_reason": "max_matches_cap" if truncated else "",
    }


def _format_match_preview(line: str, needle: str, *, case_sensitive: bool) -> str:
    """Return a trimmed <=200-char preview of `line` keeping the matched substring visible."""
    clean = line.strip()
    if len(clean) <= MAX_SEARCH_LINE_CHARS:
        return clean
    hay = clean if case_sensitive else clean.casefold()
    pos = hay.find(needle)
    if pos < 0 or pos + len(needle) <= MAX_SEARCH_LINE_CHARS - 1:
        return clean[: MAX_SEARCH_LINE_CHARS - 1].rstrip() + "…"
    half = max(40, (MAX_SEARCH_LINE_CHARS - len(needle)) // 2)
    start = max(0, pos - half)
    end = min(len(clean), start + MAX_SEARCH_LINE_CHARS - 2)
    start = max(0, end - (MAX_SEARCH_LINE_CHARS - 2))
    prefix = "…" if start > 0 else ""
    suffix = "…" if end < len(clean) else ""
    return f"{prefix}{clean[start:end]}{suffix}"


def search_scaffold_files(
    query: str,
    *,
    prefix: str = "",
    max_matches: int = DEFAULT_SEARCH_MATCHES,
    case_sensitive: bool = False,
    repo_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    turn_id: str = "",
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Literal UTF-8 substring search over allowlisted scaffold files with 200-line chunk addresses.

    Reuses `_iter_allowlisted_files` verbatim so denied roots, secrets, and symlinks remain strictly blocked.
    Never reads or modifies live runtime data outside allowlisted text roots.
    """
    raw_q = str(query or "")
    if not raw_q.strip() or "\n" in raw_q or "\r" in raw_q:
        err = "query must be a non-empty single-line search string"
        _audit_log(
            tool="search_scaffold_files",
            status="refused",
            detail={"query": raw_q[:80], "prefix": str(prefix or ""), "error": err},
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {"ok": False, "status": "refused", "error": err}

    try:
        cap_raw = int(DEFAULT_SEARCH_MATCHES if max_matches is None else max_matches)
    except (TypeError, ValueError):
        err = "max_matches must be a positive integer"
        _audit_log(
            tool="search_scaffold_files",
            status="refused",
            detail={"query": raw_q[:80], "prefix": str(prefix or ""), "error": err},
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {"ok": False, "status": "refused", "error": err}

    cap = max(1, min(cap_raw, MAX_SEARCH_MATCHES))
    cs = bool(case_sensitive)
    needle = raw_q if cs else raw_q.casefold()

    repo_root = _resolve_repo_root(repo_dir)
    try:
        files = _iter_allowlisted_files(repo_root, prefix=prefix)
    except (ScaffoldAccessError, ValueError) as exc:
        _audit_log(
            tool="search_scaffold_files",
            status="refused",
            detail={"query": raw_q[:80], "prefix": str(prefix or ""), "error": str(exc)},
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {"ok": False, "status": "refused", "error": str(exc)}

    files_searched = 0
    files_matched = 0
    files_skipped = 0
    total_matches = 0
    matches: list[dict[str, Any]] = []
    per_file_counts: dict[str, int] = {}
    matching_chunks: list[dict[str, Any]] = []
    total_chunks = 0

    for fp, rel in files:
        try:
            st_size = fp.stat().st_size
        except OSError:
            files_skipped += 1
            continue
        if st_size > MAX_SEARCH_FILE_BYTES:
            files_skipped += 1
            continue
        try:
            raw_bytes = fp.read_bytes()
        except OSError:
            files_skipped += 1
            continue
        if b"\x00" in raw_bytes[:8192]:
            files_skipped += 1
            continue
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError:
            files_skipped += 1
            continue

        files_searched += 1
        lines = text.splitlines()
        total_lines = len(lines)
        file_hits = 0
        chunk_counts: dict[int, int] = {}

        for ln_no, line in enumerate(lines, start=1):
            hay = line if cs else line.casefold()
            if needle not in hay:
                continue
            file_hits += 1
            chunk_idx = ((ln_no - 1) // MAX_SPAN_LINES) + 1
            chunk_counts[chunk_idx] = chunk_counts.get(chunk_idx, 0) + 1
            if len(matches) < cap:
                c_start = (chunk_idx - 1) * MAX_SPAN_LINES + 1
                c_end = min(total_lines, chunk_idx * MAX_SPAN_LINES)
                matches.append(
                    {
                        "path": rel,
                        "line_number": ln_no,
                        "line": _format_match_preview(line, needle, case_sensitive=cs),
                        "chunk_start": c_start,
                        "chunk_end": c_end,
                    }
                )

        if file_hits > 0:
            _ok_s, s_rule, via_exc_s = _evaluate_path_gate(rel)
            if via_exc_s:
                _log_gate_exception(
                    tool="search_scaffold_files",
                    normalized_path=rel,
                    matched_rule=s_rule,
                    logs_dir=logs_dir,
                    turn_id=turn_id,
                    now_utc=now_utc,
                )
            files_matched += 1
            total_matches += file_hits
            per_file_counts[rel] = file_hits
            for c_idx, c_hits in sorted(chunk_counts.items()):
                total_chunks += 1
                if len(matching_chunks) < MAX_SEARCH_CHUNKS:
                    matching_chunks.append(
                        {
                            "path": rel,
                            "start_line": (c_idx - 1) * MAX_SPAN_LINES + 1,
                            "end_line": min(total_lines, c_idx * MAX_SPAN_LINES),
                            "match_count": c_hits,
                        }
                    )

    returned_matches = len(matches)
    hidden_matches = max(0, total_matches - returned_matches)
    truncated = hidden_matches > 0

    _audit_log(
        tool="search_scaffold_files",
        status="ok",
        detail={
            "query": raw_q[:120],
            "prefix": str(prefix or ""),
            "case_sensitive": cs,
            "files_searched": files_searched,
            "files_matched": files_matched,
            "files_skipped": files_skipped,
            "total_matches": total_matches,
            "returned_matches": returned_matches,
            "truncated": truncated,
        },
        logs_dir=logs_dir,
        turn_id=turn_id,
        now_utc=now_utc,
    )

    return {
        "ok": True,
        "evidence": "MEASURED",
        "query": raw_q,
        "prefix": str(prefix or ""),
        "case_sensitive": cs,
        "chunk_size_lines": MAX_SPAN_LINES,
        "files_searched": files_searched,
        "files_matched": files_matched,
        "files_skipped": files_skipped,
        "total_matches": total_matches,
        "returned_matches": returned_matches,
        "hidden_matches": hidden_matches,
        "truncated": truncated,
        "cap_reason": "max_matches_cap" if truncated else "",
        "per_file_counts": per_file_counts,
        "matching_chunks": matching_chunks,
        "chunks_truncated": total_chunks > len(matching_chunks),
        "matches": matches,
    }


def list_env_var_names(
    *,
    repo_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    turn_id: str = "",
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Return ONLY environment variable names and boolean non-empty presence — NEVER values."""
    repo_root = _resolve_repo_root(repo_dir)
    dotenv_presence: dict[str, bool] = {}

    dotenv_path = repo_root / ".env"
    if dotenv_path.is_file() and not dotenv_path.is_symlink():
        try:
            for line in dotenv_path.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                m = _ENV_KEY_RE.match(stripped)
                if m:
                    key = m.group(1)
                    val_non_empty = bool(m.group(2).strip().strip('"').strip("'"))
                    dotenv_presence[key] = val_non_empty
        except OSError:
            pass

    example_names: set[str] = set()
    example_path = repo_root / ".env.example"
    if example_path.is_file() and not example_path.is_symlink():
        try:
            for line in example_path.read_text(encoding="utf-8", errors="replace").splitlines():
                stripped = line.strip()
                if not stripped or stripped.startswith("#"):
                    continue
                m = _ENV_KEY_RE.match(stripped)
                if m:
                    example_names.add(m.group(1))
        except OSError:
            pass

    model_referenced: set[str] = set()
    models_cfg_path = repo_root / "config" / "models.json"
    if models_cfg_path.is_file():
        try:
            raw_models = json.loads(models_cfg_path.read_text(encoding="utf-8"))
            tiers = raw_models.get("tiers") if isinstance(raw_models, dict) else None
            if isinstance(tiers, dict):
                for entry in tiers.values():
                    if isinstance(entry, dict) and isinstance(entry.get("api_key_env"), str):
                        env_name = entry["api_key_env"].strip()
                        if env_name:
                            model_referenced.add(env_name)
        except (OSError, ValueError):
            pass

    all_names = sorted(set(dotenv_presence.keys()) | example_names | model_referenced)
    variables = [
        {
            "name": name,
            "in_dotenv": name in dotenv_presence,
            "is_set_non_empty": bool(
                dotenv_presence.get(name, False) or bool(os.environ.get(name, "").strip())
            ),
            "referenced_in_models_config": name in model_referenced,
        }
        for name in all_names
    ]

    _audit_log(
        tool="list_env_var_names",
        status="ok",
        detail={"count": len(variables)},
        logs_dir=logs_dir,
        turn_id=turn_id,
        now_utc=now_utc,
    )

    return {
        "ok": True,
        "evidence": "MEASURED",
        "variables": variables,
        "count": len(variables),
        "values_exposed": False,
    }


def _aggregate_cache_slice(events: Sequence[dict[str, Any]]) -> dict[str, Any]:
    reported = [e for e in events if e.get("cache_read_tokens") is not None]
    pt = sum(int(e.get("prompt_tokens") or 0) for e in reported)
    cr = sum(int(e.get("cache_read_tokens") or 0) for e in reported)
    ui = sum(int(e.get("uncached_input_tokens") or 0) for e in reported)
    ct = sum(int(e.get("completion_tokens") or 0) for e in events)
    return {
        "calls": len(events),
        "reported_calls": len(reported),
        "prompt_tokens": pt,
        "cache_read_tokens": cr,
        "uncached_input_tokens": ui,
        "completion_tokens": ct,
        "effective_cache_hit_ratio": round(cr / pt, 4) if pt > 0 else None,
    }


def _load_jsonl_records(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    try:
        for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except ValueError:
                continue
            if isinstance(obj, dict):
                out.append(obj)
    except OSError:
        return []
    return out


def read_telemetry_summary(
    stream: str = "cache",
    recent_limit: int = 10,
    *,
    stats_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    carryover_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    turn_id: str = "",
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Return measured aggregate statistics + recent numeric/label rows (zero raw prose)."""
    clean_stream = str(stream or "").strip().lower()
    if clean_stream not in ("cache", "emotion", "associative", "utilization", "format", "carryover"):
        err = (
            f"unsupported telemetry stream {clean_stream!r}; "
            "expected 'cache', 'emotion', 'associative', 'utilization', 'format', or 'carryover'"
        )
        _audit_log(
            tool="read_telemetry_summary",
            status="refused",
            detail={"stream": clean_stream, "error": err},
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {"ok": False, "status": "refused", "error": err}

    try:
        limit = max(1, min(int(recent_limit), MAX_RECENT_TELEMETRY))
    except (TypeError, ValueError):
        limit = 10

    if clean_stream == "cache":
        summary = summarize_cache_telemetry(stats_dir=stats_dir)
        all_events = load_cache_telemetry_events(stats_dir=stats_dir)
        v2_events = [
            e for e in all_events if str(e.get("layout_version") or "").startswith("v2")
        ]
        v2_growing = [
            e
            for e in v2_events
            if int(e.get("session_turn_index") or 0) < 14
            and int(e.get("round_index") or 0) == 0
        ]
        v2_sliding = [
            e
            for e in v2_events
            if int(e.get("session_turn_index") or 0) >= 14
            and int(e.get("round_index") or 0) == 0
        ]
        v2_tool_rounds = [
            e for e in v2_events if int(e.get("round_index") or 0) > 0
        ]
        v2_long_tail = [
            e
            for e in v2_events
            if int(e.get("prompt_tokens") or 0) >= 30_000
            and int(e.get("round_index") or 0) == 0
        ]

        peak_total = summary["peak_window_counts"]["peak"] + summary["peak_window_counts"]["off_peak"]
        peak_pct = (
            round(summary["peak_window_counts"]["peak"] / peak_total, 4)
            if peak_total > 0
            else None
        )

        recent = [
            {
                "timestamp_utc": str(ev.get("timestamp_utc") or ""),
                "operation": str(ev.get("operation") or ("chat" if ev.get("turn_id") else "unknown")),
                "session_id": str(ev.get("session_id") or ""),
                "turn_id": str(ev.get("turn_id") or ""),
                "session_turn_index": int(ev.get("session_turn_index") or 0),
                "round_index": int(ev.get("round_index") or 0),
                "layout_version": str(ev.get("layout_version") or ""),
                "chip_id": str(ev.get("chip_id") or ""),
                "model": str(ev.get("model") or ""),
                "provider": str(ev.get("provider") or ""),
                "deepseek_peak_window": str(ev.get("deepseek_peak_window") or ""),
                "prompt_tokens": int(ev.get("prompt_tokens") or 0),
                "cache_read_tokens": ev.get("cache_read_tokens"),
                "cache_creation_tokens": ev.get("cache_creation_tokens"),
                "uncached_input_tokens": ev.get("uncached_input_tokens"),
                "completion_tokens": int(ev.get("completion_tokens") or 0),
                "cache_hit_ratio": ev.get("cache_hit_ratio"),
                "cache_reporting_status": str(ev.get("cache_reporting_status") or ""),
                "total_segment_bytes": int(ev.get("total_segment_bytes") or 0),
                "segment_count": len(ev.get("prompt_segments") or []),
            }
            for ev in all_events[-limit:]
        ]

        _audit_log(
            tool="read_telemetry_summary",
            status="ok",
            detail={"stream": "cache", "total_calls": summary["total_calls"], "recent_returned": len(recent)},
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {
            "ok": True,
            "evidence": "MEASURED",
            "stream": "cache",
            "summary": summary,
            "v2_slices": {
                "growing_r0_ti_lt_14": _aggregate_cache_slice(v2_growing),
                "steady_state_sliding_r0_ti_ge_14": _aggregate_cache_slice(v2_sliding),
                "intra_turn_tool_rounds_r_gt_0": _aggregate_cache_slice(v2_tool_rounds),
                "long_session_tail_r0_pt_ge_30k": _aggregate_cache_slice(v2_long_tail),
            },
            "peak_share_ratio": peak_pct,
            "recent": recent,
            "recent_returned": len(recent),
        }

    if clean_stream == "emotion":
        summary = summarize_emotion_telemetry(stats_dir=stats_dir, shelf_dir=shelf_dir)
        gate = evaluate_format_reminder_gate(stats_dir=stats_dir)
        all_events = load_emotion_telemetry_events(stats_dir=stats_dir)
        recent = [
            {
                "timestamp_utc": str(ev.get("timestamp_utc") or ""),
                "turn_id": str(ev.get("turn_id") or ""),
                "chip_id": str(ev.get("chip_id") or ""),
                "model": str(ev.get("model") or ""),
                "turn_mode": str(ev.get("turn_mode") or ""),
                "tool_rounds": int(ev.get("tool_rounds") or 0),
                "completion_tokens": int(ev.get("completion_tokens") or 0),
                "outcome": str(ev.get("outcome") or ""),
                "settled_emotion": str(ev.get("settled_emotion") or ""),
                "emotion_source": str(ev.get("emotion_source") or ""),
                "start_emotion": str(ev.get("start_emotion") or ""),
                "end_emotion": str(ev.get("end_emotion") or ""),
                "start_error": str(ev.get("start_error") or ""),
                "end_error": str(ev.get("end_error") or ""),
                "revised": bool(ev.get("revised", False)),
                "applied_adjustment": (
                    float(ev["applied_adjustment"])
                    if ev.get("applied_adjustment") is not None
                    else infer_emotion_salience_adjustment(
                        emotion_source=str(ev.get("emotion_source") or ""),
                        settled_emotion=str(ev.get("settled_emotion") or ""),
                    )
                ),
            }
            for ev in all_events[-limit:]
        ]

        _audit_log(
            tool="read_telemetry_summary",
            status="ok",
            detail={"stream": "emotion", "total_turns": summary["total_turns"], "recent_returned": len(recent)},
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {
            "ok": True,
            "evidence": "MEASURED",
            "stream": "emotion",
            "summary": summary,
            "format_reminder_gate": gate,
            "recent": recent,
            "recent_returned": len(recent),
        }

    if clean_stream == "format":
        from companion.memory.format_failures import summarize_format_failures_for_tool

        payload = summarize_format_failures_for_tool(
            stats_dir=stats_dir,
            recent_limit=limit,
            now_utc=now_utc,
        )
        _audit_log(
            tool="read_telemetry_summary",
            status="ok",
            detail={
                "stream": "format",
                "total_events": payload["summary"]["total_events"],
                "recent_returned": payload["recent_returned"],
            },
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return payload

    if clean_stream == "carryover":
        from companion.memory.carryover import summarize_carryover_metrics

        inferred_data_dir = Path(stats_dir).parent if stats_dir is not None else None
        eff_carryover = (
            carryover_path
            if carryover_path is not None
            else (inferred_data_dir / "carryover.json" if inferred_data_dir is not None else None)
        )
        eff_archive = (
            archive_dir
            if archive_dir is not None
            else (inferred_data_dir / "archive" if inferred_data_dir is not None else None)
        )
        metrics = summarize_carryover_metrics(
            carryover_path=eff_carryover,
            archive_dir=eff_archive,
            now_utc=now_utc,
            recent_limit=limit,
        )
        recent_rows = list(metrics.pop("recent", []))
        _audit_log(
            tool="read_telemetry_summary",
            status="ok",
            detail={
                "stream": "carryover",
                "active_count": metrics["active_count"],
                "untouched_evictions": metrics["all_time"]["untouched_evictions"],
                "recent_returned": len(recent_rows),
            },
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {
            "ok": True,
            "evidence": "MEASURED",
            "stream": "carryover",
            "summary": metrics,
            "recent": recent_rows,
            "recent_returned": len(recent_rows),
        }

    if clean_stream == "associative":
        import statistics

        from companion.logging_store import resolve_logs_dir
        from companion.memory.associative import (
            SHADOW_LOG_FILENAME,
            WORKSPACE_UTILIZATION_FILENAME,
        )
        from companion.memory.stats import resolve_stats_dir

        shadow_path = resolve_logs_dir(logs_dir) / SHADOW_LOG_FILENAME
        all_events = _load_jsonl_records(shadow_path)
        total_turns = len(all_events)

        # Cross-read post-turn expansion counters from workspace_utilization.jsonl so
        # flat-vs-gated + budget + expansion counters are legible in a single associative query.
        util_events = _load_jsonl_records(resolve_stats_dir(stats_dir) / WORKSPACE_UTILIZATION_FILENAME)
        exp_total = 0
        exp_turns = 0
        exp_by_tool: dict[str, int] = {}
        for uev in util_events:
            u_items = uev.get("expanded_items") if isinstance(uev.get("expanded_items"), list) else []
            u_cnt = int(uev.get("expanded_count") or len(u_items))
            exp_total += u_cnt
            if u_cnt > 0:
                exp_turns += 1
            for ei in u_items:
                if isinstance(ei, dict):
                    tn = str(ei.get("tool") or "unknown")
                    exp_by_tool[tn] = exp_by_tool.get(tn, 0) + 1

        by_mode: dict[str, int] = {}
        gate_tier_dist: dict[str, int] = {}
        latencies: list[float] = []
        error_count = 0
        adaptive_turns = 0
        gated_stm_tot = 0
        gated_ltm_tot = 0
        gated_mis_tot = 0
        stm_clipped_tot = 0
        ltm_clipped_tot = 0
        mis_clipped_tot = 0
        flat_turns = 0
        flat_stm_sel_tot = 0
        flat_ltm_sel_tot = 0
        flat_stm_cand_tot = 0
        flat_ltm_cand_tot = 0
        suppressed_tot = 0
        trimmed_tot = 0
        dropped_tot = 0
        turns_with_trim = 0
        turns_with_drop = 0

        for ev in all_events:
            mode = str(ev.get("mode") or "unknown")
            by_mode[mode] = by_mode.get(mode, 0) + 1
            if ev.get("error"):
                error_count += 1
            lat = ev.get("query_latency_ms")
            if isinstance(lat, (int, float)):
                latencies.append(float(lat))
            gs = ev.get("gating_summary") if isinstance(ev.get("gating_summary"), dict) else {}
            if gs.get("adaptive_enabled"):
                adaptive_turns += 1

            stm_list = ev.get("stm_recalled") if isinstance(ev.get("stm_recalled"), list) else []
            ltm_list = ev.get("ltm_recalled") if isinstance(ev.get("ltm_recalled"), list) else []
            mis_list = ev.get("mistakes_recalled") if isinstance(ev.get("mistakes_recalled"), list) else []
            gated_stm_tot += len(stm_list)
            gated_ltm_tot += len(ltm_list)
            gated_mis_tot += len(mis_list)
            for item in stm_list + ltm_list + mis_list:
                if isinstance(item, dict):
                    gt = str(item.get("gate_tier") or "flat")
                    gate_tier_dist[gt] = gate_tier_dist.get(gt, 0) + 1

            cs = ev.get("clip_stats") if isinstance(ev.get("clip_stats"), dict) else {}
            stm_clipped_tot += int(cs.get("stm_clipped") or 0)
            ltm_clipped_tot += int(cs.get("ltm_clipped") or 0)
            mis_clipped_tot += int(cs.get("mistake_clipped") or 0)

            fac = ev.get("flat_arm_comparison") if isinstance(ev.get("flat_arm_comparison"), dict) else {}
            if fac:
                flat_turns += 1
                flat_stm_cand_tot += int(fac.get("flat_stm_candidates") or 0)
                flat_ltm_cand_tot += int(fac.get("flat_ltm_candidates") or 0)
                flat_stm_sel_tot += len(fac.get("flat_stm_ids") or [])
                flat_ltm_sel_tot += len(fac.get("flat_ltm_ids") or [])
                suppressed_tot += int(fac.get("suppressed_count") or 0)

            tr_n = int(ev.get("token_trimmed_count") or 0)
            dr_n = int(ev.get("dropped_count") or 0)
            trimmed_tot += tr_n
            dropped_tot += dr_n
            if tr_n > 0:
                turns_with_trim += 1
            if dr_n > 0:
                turns_with_drop += 1

        def _compact_recent_assoc(ev: dict[str, Any]) -> dict[str, Any]:
            stm_list = ev.get("stm_recalled") if isinstance(ev.get("stm_recalled"), list) else []
            ltm_list = ev.get("ltm_recalled") if isinstance(ev.get("ltm_recalled"), list) else []
            mis_list = ev.get("mistakes_recalled") if isinstance(ev.get("mistakes_recalled"), list) else []
            tiers: dict[str, int] = {}
            for item in stm_list + ltm_list + mis_list:
                if isinstance(item, dict):
                    gt = str(item.get("gate_tier") or "flat")
                    tiers[gt] = tiers.get(gt, 0) + 1
            cs = ev.get("clip_stats") if isinstance(ev.get("clip_stats"), dict) else {}
            gs = ev.get("gating_summary") if isinstance(ev.get("gating_summary"), dict) else {}
            fac = ev.get("flat_arm_comparison") if isinstance(ev.get("flat_arm_comparison"), dict) else {}
            suppressed_meta = [
                {
                    "id": str(s.get("id") or ""),
                    "kind": str(s.get("kind") or ""),
                    "block_id": str(s.get("block_id") or ""),
                    "turn_id": str(s.get("turn_id") or ""),
                    "cosine": s.get("cosine"),
                    "gate_tier": str(s.get("gate_tier") or ""),
                    "required_cosine": s.get("required_cosine"),
                }
                for s in (fac.get("suppressed_by_gate") or [])
                if isinstance(s, dict)
            ]
            return {
                "timestamp_utc": str(ev.get("timestamp_utc") or ""),
                "turn_id": str(ev.get("turn_id") or ""),
                "session_id": str(ev.get("session_id") or ""),
                "mode": str(ev.get("mode") or ""),
                "query_latency_ms": ev.get("query_latency_ms"),
                "adaptive_enabled": bool(gs.get("adaptive_enabled", False)),
                "gated_counts": {
                    "stm": len(stm_list),
                    "ltm": len(ltm_list),
                    "mistakes": len(mis_list),
                },
                "flat_arm_counts": (
                    {
                        "stm_candidates": int(fac.get("flat_stm_candidates") or 0),
                        "ltm_candidates": int(fac.get("flat_ltm_candidates") or 0),
                        "stm_selected": len(fac.get("flat_stm_ids") or []),
                        "ltm_selected": len(fac.get("flat_ltm_ids") or []),
                        "suppressed_count": int(fac.get("suppressed_count") or 0),
                    }
                    if fac
                    else None
                ),
                "stm_clipped": int(cs.get("stm_clipped") or 0),
                "ltm_clipped": int(cs.get("ltm_clipped") or 0),
                "mistake_clipped": int(cs.get("mistake_clipped") or 0),
                "gate_tiers": tiers,
                "warm_blocks": gs.get("warm_blocks") if isinstance(gs.get("warm_blocks"), dict) else {},
                "distress_boost_active": bool(gs.get("distress_boost_active", False)),
                "class_tokens": ev.get("class_tokens") if isinstance(ev.get("class_tokens"), dict) else {},
                "token_trimmed_count": int(ev.get("token_trimmed_count") or 0),
                "dropped_count": int(ev.get("dropped_count") or 0),
                "suppressed_by_gate": suppressed_meta,
                "candidate_trace": (
                    ev.get("candidate_trace")
                    if isinstance(ev.get("candidate_trace"), dict)
                    else {}
                ),
                "error": str(ev.get("error") or ""),
            }

        summary = {
            "total_turns": total_turns,
            "by_mode": by_mode,
            "error_count": error_count,
            "adaptive_gating_turns": adaptive_turns,
            "avg_query_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else None,
            "median_query_latency_ms": round(statistics.median(latencies), 2) if latencies else None,
            "gated_selected": {
                "stm_total": gated_stm_tot,
                "ltm_total": gated_ltm_tot,
                "mistakes_total": gated_mis_tot,
                "stm_avg": round(gated_stm_tot / total_turns, 3) if total_turns else 0.0,
                "ltm_avg": round(gated_ltm_tot / total_turns, 3) if total_turns else 0.0,
                "mistakes_avg": round(gated_mis_tot / total_turns, 3) if total_turns else 0.0,
            },
            "flat_arm_selected": {
                "measured_turns": flat_turns,
                "stm_total": flat_stm_sel_tot,
                "ltm_total": flat_ltm_sel_tot,
                "flat_stm_candidates_avg": round(flat_stm_cand_tot / flat_turns, 2) if flat_turns else None,
                "flat_ltm_candidates_avg": round(flat_ltm_cand_tot / flat_turns, 2) if flat_turns else None,
                "suppressed_total": suppressed_tot,
                "suppressed_avg": round(suppressed_tot / flat_turns, 3) if flat_turns else None,
            },
            "clipped": {
                "stm_clipped_total": stm_clipped_tot,
                "stm_clipped_avg": round(stm_clipped_tot / total_turns, 2) if total_turns else 0.0,
                "ltm_clipped_total": ltm_clipped_tot,
                "ltm_clipped_avg": round(ltm_clipped_tot / total_turns, 2) if total_turns else 0.0,
                "mistake_clipped_total": mis_clipped_tot,
            },
            "gate_tier_distribution": gate_tier_dist,
            "budget_counters": {
                "token_trimmed_total": trimmed_tot,
                "dropped_total": dropped_tot,
                "turns_with_trim": turns_with_trim,
                "turns_with_drop": turns_with_drop,
            },
            "expansion_counters": {
                "utilization_turns": len(util_events),
                "expanded_total": exp_total,
                "turns_with_expansion": exp_turns,
                "expanded_rate": round(exp_turns / len(util_events), 4) if util_events else 0.0,
                "expanded_by_tool": exp_by_tool,
            },
        }
        recent = [_compact_recent_assoc(ev) for ev in all_events[-limit:]]
        _audit_log(
            tool="read_telemetry_summary",
            status="ok",
            detail={"stream": "associative", "total_turns": total_turns, "recent_returned": len(recent)},
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=now_utc,
        )
        return {
            "ok": True,
            "evidence": "MEASURED",
            "stream": "associative",
            "summary": summary,
            "recent": recent,
            "recent_returned": len(recent),
        }

    # stream == "utilization"
    from companion.memory.associative import WORKSPACE_UTILIZATION_FILENAME
    from companion.memory.stats import resolve_stats_dir

    util_path = resolve_stats_dir(stats_dir) / WORKSPACE_UTILIZATION_FILENAME
    all_events = _load_jsonl_records(util_path)
    total_turns = len(all_events)

    by_recall_mode: dict[str, int] = {}
    stm_sh_tot = 0
    ltm_sh_tot = 0
    mis_sh_tot = 0
    stm_ac_tot = 0
    ltm_ac_tot = 0
    mis_ac_tot = 0
    stm_cl_tot = 0
    ltm_cl_tot = 0
    mis_cl_tot = 0
    trimmed_tot = 0
    dropped_tot = 0
    expanded_tot = 0
    turns_with_exp = 0
    expanded_by_tool: dict[str, int] = {}

    for ev in all_events:
        rm = str(ev.get("recall_mode") or "unknown")
        by_recall_mode[rm] = by_recall_mode.get(rm, 0) + 1
        ch = ev.get("channels") if isinstance(ev.get("channels"), dict) else {}
        ch_stm = ch.get("associative_stm") if isinstance(ch.get("associative_stm"), dict) else {}
        ch_ltm = ch.get("associative_ltm") if isinstance(ch.get("associative_ltm"), dict) else {}
        ch_mis = ch.get("mistake_watch") if isinstance(ch.get("mistake_watch"), dict) else {}

        stm_sh_tot += int(ch_stm.get("shadow_est_tokens") or 0)
        ltm_sh_tot += int(ch_ltm.get("shadow_est_tokens") or 0)
        mis_sh_tot += int(ch_mis.get("shadow_est_tokens") or 0)
        stm_ac_tot += int(ch_stm.get("est_tokens") or 0)
        ltm_ac_tot += int(ch_ltm.get("est_tokens") or 0)
        mis_ac_tot += int(ch_mis.get("est_tokens") or 0)
        stm_cl_tot += int(ch_stm.get("clipped") or 0)
        ltm_cl_tot += int(ch_ltm.get("clipped") or 0)
        mis_cl_tot += int(ch_mis.get("clipped") or 0)

        trimmed_tot += int(ev.get("token_trimmed_count") or 0)
        dropped_tot += int(ev.get("dropped_count") or 0)
        exp_items = ev.get("expanded_items") if isinstance(ev.get("expanded_items"), list) else []
        exp_cnt = int(ev.get("expanded_count") or len(exp_items))
        expanded_tot += exp_cnt
        if exp_cnt > 0:
            turns_with_exp += 1
        for ei in exp_items:
            if isinstance(ei, dict):
                tn = str(ei.get("tool") or "unknown")
                expanded_by_tool[tn] = expanded_by_tool.get(tn, 0) + 1

    def _compact_recent_util(ev: dict[str, Any]) -> dict[str, Any]:
        ch = ev.get("channels") if isinstance(ev.get("channels"), dict) else {}
        ch_stm = ch.get("associative_stm") if isinstance(ch.get("associative_stm"), dict) else {}
        ch_ltm = ch.get("associative_ltm") if isinstance(ch.get("associative_ltm"), dict) else {}
        ch_mis = ch.get("mistake_watch") if isinstance(ch.get("mistake_watch"), dict) else {}
        exp_items = ev.get("expanded_items") if isinstance(ev.get("expanded_items"), list) else []
        return {
            "timestamp_utc": str(ev.get("timestamp_utc") or ""),
            "turn_id": str(ev.get("turn_id") or ""),
            "session_id": str(ev.get("session_id") or ""),
            "recall_mode": str(ev.get("recall_mode") or ""),
            "speaker_trust_tier": str(ev.get("speaker_trust_tier") or ""),
            "stm_count": int(ch_stm.get("count") or 0),
            "ltm_count": int(ch_ltm.get("count") or 0),
            "mistake_count": int(ch_mis.get("count") or 0),
            "stm_shadow_est_tokens": int(ch_stm.get("shadow_est_tokens") or 0),
            "ltm_shadow_est_tokens": int(ch_ltm.get("shadow_est_tokens") or 0),
            "mistake_shadow_est_tokens": int(ch_mis.get("shadow_est_tokens") or 0),
            "stm_est_tokens": int(ch_stm.get("est_tokens") or 0),
            "ltm_est_tokens": int(ch_ltm.get("est_tokens") or 0),
            "mistake_est_tokens": int(ch_mis.get("est_tokens") or 0),
            "stm_clipped": int(ch_stm.get("clipped") or 0),
            "ltm_clipped": int(ch_ltm.get("clipped") or 0),
            "mistake_clipped": int(ch_mis.get("clipped") or 0),
            "token_trimmed_count": int(ev.get("token_trimmed_count") or 0),
            "dropped_count": int(ev.get("dropped_count") or 0),
            "expanded_count": int(ev.get("expanded_count") or len(exp_items)),
            "expanded_items": exp_items,
        }

    summary = {
        "total_turns": total_turns,
        "by_recall_mode": by_recall_mode,
        "avg_shadow_est_tokens": {
            "stm": round(stm_sh_tot / total_turns, 2) if total_turns else 0.0,
            "ltm": round(ltm_sh_tot / total_turns, 2) if total_turns else 0.0,
            "mistakes": round(mis_sh_tot / total_turns, 2) if total_turns else 0.0,
            "total_associative": round((stm_sh_tot + ltm_sh_tot + mis_sh_tot) / total_turns, 2)
            if total_turns
            else 0.0,
        },
        "avg_active_est_tokens": {
            "stm": round(stm_ac_tot / total_turns, 2) if total_turns else 0.0,
            "ltm": round(ltm_ac_tot / total_turns, 2) if total_turns else 0.0,
            "mistakes": round(mis_ac_tot / total_turns, 2) if total_turns else 0.0,
            "total_associative": round((stm_ac_tot + ltm_ac_tot + mis_ac_tot) / total_turns, 2)
            if total_turns
            else 0.0,
        },
        "avg_clipped": {
            "stm": round(stm_cl_tot / total_turns, 2) if total_turns else 0.0,
            "ltm": round(ltm_cl_tot / total_turns, 2) if total_turns else 0.0,
            "mistakes": round(mis_cl_tot / total_turns, 2) if total_turns else 0.0,
        },
        "token_trimmed_total": trimmed_tot,
        "dropped_total": dropped_tot,
        "expanded_total": expanded_tot,
        "turns_with_expansion": turns_with_exp,
        "expanded_rate": round(turns_with_exp / total_turns, 4) if total_turns else 0.0,
        "expanded_by_tool": expanded_by_tool,
    }
    recent = [_compact_recent_util(ev) for ev in all_events[-limit:]]
    _audit_log(
        tool="read_telemetry_summary",
        status="ok",
        detail={"stream": "utilization", "total_turns": total_turns, "recent_returned": len(recent)},
        logs_dir=logs_dir,
        turn_id=turn_id,
        now_utc=now_utc,
    )
    return {
        "ok": True,
        "evidence": "MEASURED",
        "stream": "utilization",
        "summary": summary,
        "recent": recent,
        "recent_returned": len(recent),
    }


def verify_plan_citations(
    citations: Sequence[dict[str, Any]],
    *,
    repo_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    turn_id: str = "",
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Verify file/line/symbol/snippet citations against the live allowlisted tree."""
    if not isinstance(citations, Sequence) or isinstance(citations, (str, bytes)):
        return {"ok": False, "status": "refused", "error": "citations must be a list of objects"}

    repo_root = _resolve_repo_root(repo_dir)
    total_requested = len(citations)
    truncated = total_requested > MAX_CITATIONS_PER_CALL
    batch = list(citations[:MAX_CITATIONS_PER_CALL])

    results: list[dict[str, Any]] = []
    counts = {"ok": 0, "drifted": 0, "missing": 0, "denied": 0}

    for item in batch:
        if not isinstance(item, dict):
            results.append({"status": "missing", "error": "citation entry must be an object"})
            counts["missing"] += 1
            continue

        raw_path = str(item.get("path") or "").strip()
        exp_symbol = str(item.get("expected_symbol") or "").strip()
        exp_snippet = str(item.get("expected_snippet") or "")
        raw_start = item.get("start_line")
        raw_end = item.get("end_line")

        try:
            resolved, crel, matched_rule, via_deny_exception = _resolve_allowed_file_with_rule(
                raw_path,
                repo_root=repo_root,
            )
        except ScaffoldAccessError as exc:
            results.append({"path": raw_path, "status": "denied", "error": str(exc)})
            counts["denied"] += 1
            continue
        except (FileNotFoundError, ValueError) as exc:
            results.append({"path": raw_path, "status": "missing_file", "error": str(exc)})
            counts["missing"] += 1
            continue

        if via_deny_exception:
            _log_gate_exception(
                tool="verify_plan_citations",
                normalized_path=crel,
                matched_rule=matched_rule,
                logs_dir=logs_dir,
                turn_id=turn_id,
                now_utc=now_utc,
            )

        text = resolved.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        total_lines = len(lines)

        start_ln = 1 if raw_start is None else int(raw_start)
        end_ln = start_ln if raw_end is None else int(raw_end)
        if start_ln < 1 or end_ln < start_ln or start_ln > total_lines or end_ln > total_lines:
            results.append(
                {
                    "path": crel,
                    "start_line": start_ln,
                    "end_line": end_ln,
                    "total_lines": total_lines,
                    "status": "out_of_range",
                    "error": f"cited span L{start_ln}-L{end_ln} exceeds file bounds 1..{total_lines}",
                }
            )
            counts["missing"] += 1
            continue

        span_text = "\n".join(lines[start_ln - 1 : end_ln])
        verdict: dict[str, Any] = {
            "path": crel,
            "matched_rule": matched_rule,
            "start_line": start_ln,
            "end_line": end_ln,
            "total_lines": total_lines,
            "status": "ok",
        }

        if exp_symbol and resolved.suffix.lower() == ".py":
            ast_syms = _collect_ast_symbols(text)
            overlapping = [
                s
                for s in ast_syms
                if s["start_line"] <= end_ln
                and s["end_line"] >= start_ln
                and (
                    s["qualname"] == exp_symbol
                    or s["name"] == exp_symbol
                    or s["qualname"].endswith("." + exp_symbol)
                )
            ]
            if not overlapping:
                relocated = [
                    {
                        "qualname": s["qualname"],
                        "start_line": s["start_line"],
                        "end_line": s["end_line"],
                    }
                    for s in ast_syms
                    if s["qualname"] == exp_symbol
                    or s["name"] == exp_symbol
                    or s["qualname"].endswith("." + exp_symbol)
                ]
                verdict["status"] = "drifted_symbol"
                verdict["expected_symbol"] = exp_symbol
                verdict["actual_enclosing"] = _find_enclosing_symbol(ast_syms, start_ln, end_ln)
                verdict["relocated_matches"] = relocated[:5]
                counts["drifted"] += 1
                results.append(verdict)
                continue

        if exp_snippet and exp_snippet not in span_text:
            verdict["status"] = "drifted_snippet"
            verdict["expected_snippet"] = exp_snippet[:120]
            counts["drifted"] += 1
            results.append(verdict)
            continue

        counts["ok"] += 1
        results.append(verdict)

    all_valid = counts["drifted"] == 0 and counts["missing"] == 0 and counts["denied"] == 0
    _audit_log(
        tool="verify_plan_citations",
        status="ok",
        detail={
            "checked": len(results),
            "all_valid": all_valid,
            **counts,
        },
        logs_dir=logs_dir,
        turn_id=turn_id,
        now_utc=now_utc,
    )
    return {
        "ok": True,
        "evidence": "MEASURED",
        "all_valid": all_valid,
        "checked": len(results),
        "total_requested": total_requested,
        "truncated": truncated,
        "cap_reason": "max_citations_cap" if truncated else "",
        "ok_count": counts["ok"],
        "drifted_count": counts["drifted"],
        "missing_count": counts["missing"],
        "denied_count": counts["denied"],
        "results": results,
    }


SCAFFOLD_TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "list_scaffold_files",
        "description": (
            "Read-only primary-only tool: list files under allowlisted scaffold roots. "
            + _format_scaffold_gate_summary()
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "prefix": {
                    "type": "string",
                    "description": "Optional repo-relative directory prefix inside allowlisted roots (e.g. 'companion/engine').",
                },
                "max_entries": {
                    "type": "integer",
                    "description": "Max files to return (1-200, default 200).",
                },
            },
        },
    },
    {
        "name": "read_scaffold_span",
        "description": (
            "Read-only primary-only tool: read a numbered line span from an allowlisted scaffold file. "
            "Returns `total_lines`, `matched_rule`, AST `enclosing_symbol` (for `.py` files), `sha256_prefix`, and loud "
            "truncation flags (`truncated`, `requested_lines`, `returned_lines`, `cap_reason`) if capped. "
            + _format_scaffold_gate_summary()
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Repo-relative path inside allowlisted scaffold roots.",
                },
                "start_line": {
                    "type": "integer",
                    "description": "1-based start line (default 1).",
                },
                "end_line": {
                    "type": "integer",
                    "description": "1-based inclusive end line (optional; capped at 200 lines / 24,000 chars).",
                },
            },
            "required": ["path"],
        },
    },
    {
        "name": "lookup_scaffold_symbol",
        "description": (
            "Read-only primary-only tool: AST-only symbol definition lookup (classes, functions, "
            "async functions, top-level constants) across allowlisted Python files. Returns exact file "
            "paths, start/end line spans, signatures, and `total_lines`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "symbol_name": {
                    "type": "string",
                    "description": "Symbol name or qualified name (e.g. 'run_turn' or 'BackupManifest').",
                },
                "path": {
                    "type": "string",
                    "description": "Optional allowlisted subpath filter (e.g. 'companion/engine').",
                },
            },
            "required": ["symbol_name"],
        },
    },
    {
        "name": "search_scaffold_files",
        "description": (
            "Read-only primary-only tool: literal UTF-8 substring search across allowlisted scaffold "
            "source/config/test files under the exact same access gate as `read_scaffold_span`. "
            "Skips binaries and >1 MB files; returns repo-relative paths, 1-based line numbers, "
            "~200-char line previews, `per_file_counts`, loud totals, and 200-line `matching_chunks` "
            "ready for `read_scaffold_span`."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Non-empty literal single-line substring to search for.",
                },
                "prefix": {
                    "type": "string",
                    "description": "Optional allowlisted subpath filter (e.g. 'companion/engine').",
                },
                "max_matches": {
                    "type": "integer",
                    "description": "Max match rows to return (1-200, default 50; total counts always accurate).",
                },
                "case_sensitive": {
                    "type": "boolean",
                    "description": "Optional case sensitivity flag (default false).",
                },
            },
            "required": ["query"],
        },
    },
    {
        "name": "list_env_var_names",
        "description": (
            "Read-only primary-only tool: list environment variable NAMES configured in `.env`, "
            "`.env.example`, or `config/models.json` with boolean non-empty status. NEVER returns secret values."
        ),
        "parameters": {
            "type": "object",
            "properties": {},
        },
    },
    {
        "name": "read_telemetry_summary",
        "description": (
            "Read-only primary-only tool: read measured aggregate statistics and recent numeric/label "
            "entries from `cache_telemetry.jsonl` (`stream='cache'`), `emotion_telemetry.jsonl` "
            "(`stream='emotion'`), `associative_shadow.jsonl` (`stream='associative'`), "
            "`workspace_utilization.jsonl` (`stream='utilization'`), `format_failures.jsonl` "
            "(`stream='format'`), or carryover lifecycle metrics including untouched evictions "
            "(`stream='carryover'`). Never exposes raw prompt, reply, or recalled memory prose."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "stream": {
                    "type": "string",
                    "enum": ["cache", "emotion", "associative", "utilization", "format", "carryover"],
                    "description": (
                        "Telemetry stream to summarize ('cache', 'emotion', 'associative', "
                        "'utilization', 'format', or 'carryover')."
                    ),
                },
                "recent_limit": {
                    "type": "integer",
                    "description": "Number of recent numeric/label records to include (1-50, default 10).",
                },
            },
            "required": ["stream"],
        },
    },
    {
        "name": "verify_plan_citations",
        "description": (
            "Read-only primary-only tool: verify a list of file/line/symbol/snippet citations against "
            "the live allowlisted scaffold tree to detect drifted or missing spans."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "citations": {
                    "type": "array",
                    "description": "List of citation objects with `path` and optional `start_line`, `end_line`, `expected_symbol`, `expected_snippet`.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "path": {"type": "string"},
                            "start_line": {"type": "integer"},
                            "end_line": {"type": "integer"},
                            "expected_symbol": {"type": "string"},
                            "expected_snippet": {"type": "string"},
                        },
                        "required": ["path"],
                    },
                }
            },
            "required": ["citations"],
        },
    },
]


def make_scaffold_tool_handlers(
    *,
    repo_dir: str | Path | None = None,
    stats_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    carryover_path: str | Path | None = None,
    archive_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    turn_id: str = "",
    now_fn: Callable[[], dt.datetime] | None = None,
) -> dict[str, Callable[[dict[str, Any]], dict[str, Any]]]:
    """Build primary-user-only read-only scaffold tool handlers bound to isolated paths."""

    def _now() -> dt.datetime:
        return now_fn() if now_fn is not None else dt.datetime.now(dt.timezone.utc)

    return {
        "list_scaffold_files": lambda args: list_scaffold_files(
            prefix=str(args.get("prefix") or ""),
            max_entries=int(args.get("max_entries") or MAX_LIST_ENTRIES),
            repo_dir=repo_dir,
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=_now(),
        ),
        "read_scaffold_span": lambda args: read_scaffold_span(
            path=str(args.get("path") or ""),
            start_line=int(args.get("start_line") or 1),
            end_line=int(args["end_line"]) if args.get("end_line") is not None else None,
            repo_dir=repo_dir,
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=_now(),
        ),
        "lookup_scaffold_symbol": lambda args: lookup_scaffold_symbol(
            symbol_name=str(args.get("symbol_name") or ""),
            path=str(args.get("path") or ""),
            repo_dir=repo_dir,
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=_now(),
        ),
        "search_scaffold_files": lambda args: search_scaffold_files(
            query=str(args.get("query") or ""),
            prefix=str(args.get("prefix") or ""),
            max_matches=(
                int(args["max_matches"])
                if args.get("max_matches") is not None
                else DEFAULT_SEARCH_MATCHES
            ),
            case_sensitive=bool(args.get("case_sensitive", False)),
            repo_dir=repo_dir,
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=_now(),
        ),
        "list_env_var_names": lambda _args: list_env_var_names(
            repo_dir=repo_dir,
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=_now(),
        ),
        "read_telemetry_summary": lambda args: read_telemetry_summary(
            stream=str(args.get("stream") or "cache"),
            recent_limit=int(args.get("recent_limit") or 10),
            stats_dir=stats_dir,
            shelf_dir=shelf_dir,
            carryover_path=carryover_path,
            archive_dir=archive_dir,
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=_now(),
        ),
        "verify_plan_citations": lambda args: verify_plan_citations(
            citations=args.get("citations") if isinstance(args.get("citations"), list) else [],
            repo_dir=repo_dir,
            logs_dir=logs_dir,
            turn_id=turn_id,
            now_utc=_now(),
        ),
    }
