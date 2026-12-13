"""Per-run SHA-pinned test artifact dump (`sug_c21c56d7fb36`).

Deliberately a flat machine-readable dump (NEVER a dashboard badge or health indicator):
- `tree_sha`: exact commit SHA tested (or `dirty:<short-sha>` when working tree has uncommitted edits)
- `finished_at_utc`: ISO-8601 UTC completion timestamp
- `totals`: `{passed, failed, error, skipped}`
- `per_file`: `{<test_file>: {passed, failed, error, skipped}}` (passing nodeids are never listed)
- `failures`: `[{nodeid, one_line_reason}]` only (`[]` on zero failures)

When read against a repository whose current `HEAD` does not match `tree_sha` (or when
`tree_sha` is `dirty:*`), `evaluate_artifact_freshness` flags the artifact visibly STALE.
"""

from __future__ import annotations

import datetime as dt
import json
import os
import subprocess
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

from companion.config import get_base_dir

TEST_ARTIFACT_REL_PATH = "data/test_runs/latest.json"


def _run_git(args: list[str], *, repo_dir: Path) -> tuple[int, str]:
    try:
        proc = subprocess.run(
            ["git", *args],
            cwd=str(repo_dir),
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        return int(proc.returncode), (proc.stdout or "").strip()
    except (OSError, subprocess.SubprocessError):
        return 1, ""


def get_git_tree_sha(repo_dir: str | Path | None = None) -> tuple[str, str, bool]:
    """Return `(tree_sha, short_sha, is_dirty)` for `repo_dir`."""
    root = Path(repo_dir).resolve() if repo_dir is not None else get_base_dir().resolve()
    rc_head, full_sha = _run_git(["rev-parse", "HEAD"], repo_dir=root)
    if rc_head != 0 or not full_sha:
        return "unknown", "unknown", False
    short_sha = full_sha[:7]
    # Check tracked working-tree modifications (ignore untracked noise files outside git index).
    rc_stat, status_out = _run_git(["status", "--porcelain", "--untracked-files=no"], repo_dir=root)
    is_dirty = rc_stat == 0 and bool(status_out.strip())
    tree_sha = f"dirty:{short_sha}" if is_dirty else full_sha
    return tree_sha, short_sha, is_dirty


def _one_line_reason(text: str) -> str:
    clean = " ".join(str(text or "").splitlines()).strip()
    if len(clean) > 240:
        return clean[:237] + "..."
    return clean


def _derive_file_and_nodeid(case: ET.Element) -> tuple[str, str]:
    file_attr = str(case.attrib.get("file") or "").replace("\\", "/").strip()
    classname = str(case.attrib.get("classname") or "").strip()
    name = str(case.attrib.get("name") or "").strip()
    if not file_attr and classname:
        parts = classname.split(".")
        if parts and parts[0] == "tests" and len(parts) >= 2:
            file_attr = f"tests/{parts[1]}.py"
        else:
            file_attr = classname.replace(".", "/") + ".py"
    if not file_attr:
        file_attr = "unknown"
    if classname and name:
        nodeid = f"{file_attr}::{classname.split('.')[-1]}::{name}" if "." in classname and not classname.endswith(Path(file_attr).stem) else f"{file_attr}::{name}"
    else:
        nodeid = f"{file_attr}::{name}" if name else file_attr
    return file_attr, nodeid


def parse_junit_xml_to_artifact(
    xml_path: str | Path,
    *,
    tree_sha: str,
    tree_sha_short: str = "",
    is_dirty: bool = False,
    finished_at_utc: str | None = None,
) -> dict[str, Any]:
    """Convert a pytest `--junitxml` report into the minimal SHA-pinned artifact JSON dict."""
    ts = finished_at_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    tree = ET.parse(Path(xml_path))
    root = tree.getroot()

    totals = {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
    per_file: dict[str, dict[str, int]] = {}
    failures: list[dict[str, str]] = []

    for case in root.iter("testcase"):
        file_key, nodeid = _derive_file_and_nodeid(case)
        bucket = per_file.setdefault(
            file_key, {"passed": 0, "failed": 0, "error": 0, "skipped": 0}
        )
        fail_el = case.find("failure")
        err_el = case.find("error")
        skip_el = case.find("skipped")
        if fail_el is not None:
            totals["failed"] += 1
            bucket["failed"] += 1
            reason = fail_el.attrib.get("message") or (fail_el.text or "")
            failures.append({"nodeid": nodeid, "one_line_reason": _one_line_reason(reason)})
        elif err_el is not None:
            totals["error"] += 1
            bucket["error"] += 1
            reason = err_el.attrib.get("message") or (err_el.text or "")
            failures.append({"nodeid": nodeid, "one_line_reason": _one_line_reason(reason)})
        elif skip_el is not None:
            totals["skipped"] += 1
            bucket["skipped"] += 1
        else:
            totals["passed"] += 1
            bucket["passed"] += 1

    eff_short = tree_sha_short or (
        tree_sha.split(":", 1)[1][:7] if tree_sha.startswith("dirty:") else tree_sha[:7]
    )
    return {
        "schema_version": 1,
        "tree_sha": str(tree_sha),
        "tree_sha_short": eff_short,
        "is_dirty": bool(is_dirty or str(tree_sha).startswith("dirty:")),
        "finished_at_utc": ts,
        "totals": totals,
        "per_file": {k: per_file[k] for k in sorted(per_file.keys())},
        "failures": failures,
    }


def write_test_run_artifact(
    artifact: dict[str, Any],
    *,
    repo_dir: str | Path | None = None,
    out_path: str | Path | None = None,
) -> Path:
    """Atomically write the test artifact dump to `<repo_root>/data/test_runs/latest.json`."""
    root = Path(repo_dir).resolve() if repo_dir is not None else get_base_dir().resolve()
    target = Path(out_path) if out_path is not None else (root / TEST_ARTIFACT_REL_PATH)
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(artifact, indent=2, ensure_ascii=False) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".test_art_", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(payload)
        os.replace(tmp_name, target)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return target


def evaluate_artifact_freshness(
    artifact: dict[str, Any],
    *,
    repo_dir: str | Path | None = None,
    current_head_sha: str | None = None,
) -> dict[str, Any]:
    """Compare an artifact's `tree_sha` against live git `HEAD`; flag stale visibly."""
    art_sha = str(artifact.get("tree_sha") or "").strip()
    if current_head_sha is None:
        head_sha, _, head_dirty = get_git_tree_sha(repo_dir=repo_dir)
    else:
        head_sha = str(current_head_sha).strip()
        head_dirty = head_sha.startswith("dirty:")

    if not art_sha or art_sha == "unknown":
        return {
            "fresh": False,
            "status": "stale_unknown_artifact_sha",
            "artifact_tree_sha": art_sha or "unknown",
            "current_head_sha": head_sha,
            "notice": "STALE: artifact has no pinned tree_sha; cannot verify against current HEAD.",
        }
    if art_sha.startswith("dirty:") or bool(artifact.get("is_dirty")):
        return {
            "fresh": False,
            "status": "stale_dirty_tree",
            "artifact_tree_sha": art_sha,
            "current_head_sha": head_sha,
            "notice": f"STALE: artifact was captured on a dirty working tree ({art_sha}), not a committed HEAD.",
        }
    if not head_sha or head_sha == "unknown":
        return {
            "fresh": False,
            "status": "unknown_head",
            "artifact_tree_sha": art_sha,
            "current_head_sha": "unknown",
            "notice": "STALE/UNVERIFIED: could not read current git HEAD to verify artifact freshness.",
        }
    if head_dirty:
        return {
            "fresh": False,
            "status": "stale_working_tree_dirty",
            "artifact_tree_sha": art_sha,
            "current_head_sha": head_sha,
            "notice": (
                f"STALE: working tree has uncommitted changes ({head_sha}); "
                f"artifact pinned to {art_sha[:12]} does not cover uncommitted edits."
            ),
        }
    if art_sha == head_sha or (len(art_sha) >= 7 and head_sha.startswith(art_sha)):
        return {
            "fresh": True,
            "status": "current",
            "artifact_tree_sha": art_sha,
            "current_head_sha": head_sha,
            "notice": f"CURRENT: artifact tree_sha matches HEAD ({head_sha[:7]}).",
        }
    return {
        "fresh": False,
        "status": "stale_sha_mismatch",
        "artifact_tree_sha": art_sha,
        "current_head_sha": head_sha,
        "notice": (
            f"STALE: artifact tree_sha ({art_sha[:12]}) != current HEAD ({head_sha[:12]}); "
            "do not cite as evidence for the current tree."
        ),
    }
