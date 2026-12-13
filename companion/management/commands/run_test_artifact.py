"""Host CLI to run pytest and emit a SHA-pinned test artifact dump (`sug_c21c56d7fb36`)."""

from __future__ import annotations

import subprocess
import sys
import tempfile
from pathlib import Path

from django.core.management.base import BaseCommand

from companion.config import get_base_dir
from companion.testing.artifact import (
    get_git_tree_sha,
    parse_junit_xml_to_artifact,
    write_test_run_artifact,
)


class Command(BaseCommand):
    help = (
        "Run pytest (or convert an existing --junitxml file) and write a minimal "
        "SHA-pinned test artifact to data/test_runs/latest.json."
    )

    def add_arguments(self, parser) -> None:
        parser.add_argument(
            "--from-junit",
            default="",
            help="Convert an existing JUnit XML file instead of executing pytest.",
        )
        parser.add_argument(
            "--out",
            default="",
            help="Optional custom output JSON path (default: <repo_root>/data/test_runs/latest.json).",
        )
        parser.add_argument(
            "pytest_args",
            nargs="*",
            help="Optional extra arguments passed through to pytest (e.g. specific test paths).",
        )

    def handle(self, *args, **options) -> None:
        repo_root = get_base_dir().resolve()
        tree_sha, short_sha, is_dirty = get_git_tree_sha(repo_root)
        from_junit = str(options.get("from_junit") or "").strip()
        out_opt = str(options.get("out") or "").strip() or None

        if from_junit:
            xml_path = Path(from_junit)
            artifact = parse_junit_xml_to_artifact(
                xml_path,
                tree_sha=tree_sha,
                tree_sha_short=short_sha,
                is_dirty=is_dirty,
            )
            written = write_test_run_artifact(artifact, repo_dir=repo_root, out_path=out_opt)
            self.stdout.write(
                f"Test artifact written to {written} (tree_sha={artifact['tree_sha']}, "
                f"totals={artifact['totals']}, failures={len(artifact['failures'])})"
            )
            return

        pytest_args = list(options.get("pytest_args") or [])
        with tempfile.TemporaryDirectory(prefix="pytest_art_") as tmp_dir:
            xml_path = Path(tmp_dir) / "junit.xml"
            cmd = [sys.executable, "-m", "pytest", "-q", f"--junitxml={xml_path}", *pytest_args]
            proc = subprocess.run(cmd, cwd=str(repo_root), check=False)
            if not xml_path.is_file():
                self.stderr.write(f"pytest did not produce JUnit XML (exit={proc.returncode})")
                sys.exit(proc.returncode or 1)
            artifact = parse_junit_xml_to_artifact(
                xml_path,
                tree_sha=tree_sha,
                tree_sha_short=short_sha,
                is_dirty=is_dirty,
            )
            written = write_test_run_artifact(artifact, repo_dir=repo_root, out_path=out_opt)
            self.stdout.write(
                f"Test artifact written to {written} (tree_sha={artifact['tree_sha']}, "
                f"totals={artifact['totals']}, failures={len(artifact['failures'])})"
            )
            if proc.returncode != 0:
                sys.exit(proc.returncode)
