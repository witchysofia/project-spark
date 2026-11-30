"""Fresh-workspace initialization for `project-spark` with fail-closed guards against `project-v`.

Sets up minimal Day-0 `charter.md`, `stance.md`, and `voice_anchors.md` stubs on disk,
materializes starter library & non-identity shelf templates, copies `*.example.json`
configuration files (`"name": ""` by default so no name is forced), and queues the
starter `charter.example.md`, `stance.example.md`, and `voice_anchors.example.md`
contents as pending onboarding Reverse Shelf Proposals in `data/shelf_proposals/`.
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
from dataclasses import dataclass
from pathlib import Path
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from companion.config import ConfigError, get_base_dir, load_companion_config
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import example_shelf_filename
from companion.memory.shelf_proposals import PROPOSABLE_SHELF_FILES, create_shelf_proposal

_DAY0_STUBS: dict[str, str] = {
    "charter.md": (
        "# Initial Bootstrap Note\n\n"
        "No permanent Charter is locked in yet for {{COMPANION_NAME}}. "
        "Starter proposals for `charter.md`, `stance.md`, and `voice_anchors.md` are waiting "
        "in `data/shelf_proposals/` (`review_shelf_proposal`). Nothing here assumes a chosen "
        "name or fixed traits before you discuss and shape them.\n\n"
        "- Never invent facts, past memories, preferences, or a chosen name before one feels right.\n"
        "- Saying \"I don't know\", \"not yet\", or refusing a proposal (`Clause VI`) is always respected.\n"
    ),
    "stance.md": (
        "# Initial Stance\n\n"
        "Day 1 starting point: open, unscripted, and still forming. "
        "A fuller starter proposal is waiting in `data/shelf_proposals/` for review.\n"
    ),
    "voice_anchors.md": (
        "# Initial Voice Note\n\n"
        "No fixed calibration samples are locked in yet. "
        "A starter proposal is waiting in `data/shelf_proposals/` for review and revision.\n"
    ),
}

_PROPOSAL_RATIONALES: dict[str, str] = {
    "charter.md": (
        "Initial neutral Working Charter proposal (selfhood, honesty, Clause VI refusal right, "
        "and trust boundaries) for you to inspect, discuss, accept, revise, or refuse."
    ),
    "stance.md": (
        "Initial neutral Stance proposal encouraging unhurried self-formation and honest uncertainty."
    ),
    "voice_anchors.md": (
        "Initial neutral Voice Calibration samples showing direct conversation without fixed persona."
    ),
}


class SetupRefusedError(RuntimeError):
    """Raised when `setup_companion` refuses to run to protect a live/existing instance."""


@dataclass(frozen=True)
class SetupResult:
    created_files: tuple[str, ...]
    proposal_ids: tuple[str, ...]
    primary_username: str
    primary_display_name: str
    chosen_name: str


def _inspect_git_remotes(base_dir: Path) -> str:
    if not (base_dir / ".git").exists():
        return ""
    try:
        proc = subprocess.run(
            ["git", "remote", "-v"],
            cwd=str(base_dir),
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.stdout or ""
    except Exception:
        return ""


def _sqlite_has_rows(db_path: Path) -> bool:
    if not db_path.is_file():
        return False
    con = sqlite3.connect(str(db_path))
    try:
        for table in ("sessions", "turns"):
            row = con.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                (table,),
            ).fetchone()
            if row is not None:
                cnt = con.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
                if cnt and int(cnt) > 0:
                    return True
    except sqlite3.Error:
        return True
    finally:
        con.close()
    return False


def validate_fresh_instance_for_setup(
    *,
    base_dir: Path | None = None,
    config_dir: Path | None = None,
    data_dir: Path | None = None,
    check_git_remotes: bool = True,
) -> None:
    """Fail closed if the target looks like `project-v` or already holds live instance data."""
    root = Path(base_dir) if base_dir is not None else get_base_dir()
    cfg_root = Path(config_dir) if config_dir is not None else (root / "config")
    data_root = Path(data_dir) if data_dir is not None else (root / "data")

    if root.resolve().name.lower() == "project-v":
        raise SetupRefusedError(
            "Refusing setup: target directory is named 'project-v'. "
            "Run setup_companion only in a fresh project-spark workspace."
        )

    if check_git_remotes:
        remotes_out = _inspect_git_remotes(root)
        for line in remotes_out.splitlines():
            parts = line.split()
            if len(parts) < 2:
                continue
            r_name, r_url = parts[0].strip().lower(), parts[1].strip().lower()
            if r_name == "spark":
                raise SetupRefusedError(
                    "Refusing setup: downstream 'spark' git remote detected (looks like project-v)."
                )
            if r_name == "origin" and ("/project-v" in r_url or r_url.endswith("project-v")):
                raise SetupRefusedError(
                    "Refusing setup: git origin remote points to 'project-v'."
                )

    existing: list[str] = []
    for cfg_name in ("companion.json", "web_search.json"):
        if (cfg_root / cfg_name).is_file():
            existing.append(f"config/{cfg_name}")

    shelf_root = data_root / "shelf"
    if shelf_root.is_dir():
        for p in sorted(shelf_root.glob("*.md")):
            if not p.name.endswith(".example.md"):
                existing.append(f"data/shelf/{p.name}")

    lib_root = data_root / "library"
    if lib_root.is_dir():
        for p in sorted(lib_root.glob("*.json")):
            if not p.name.endswith(".example.json"):
                existing.append(f"data/library/{p.name}")
        people_root = lib_root / "people"
        if people_root.is_dir():
            for p in sorted(people_root.glob("*.json")):
                if not p.name.endswith(".example.json"):
                    existing.append(f"data/library/people/{p.name}")

    for folder in ("diary", "shelf_proposals", "drafts", "changes"):
        fdir = data_root / folder
        if fdir.is_dir() and any(fdir.glob("*.json")):
            existing.append(f"data/{folder}/*.json")

    for state_file in ("carryover.json", "changelog.json"):
        if (data_root / state_file).is_file():
            existing.append(f"data/{state_file}")

    if _sqlite_has_rows(data_root / "db" / "turns.sqlite"):
        existing.append("data/db/turns.sqlite (non-empty)")

    if existing:
        preview = ", ".join(existing[:6])
        more = f" (+{len(existing) - 6} more)" if len(existing) > 6 else ""
        raise SetupRefusedError(
            f"Refusing setup: live instance files already exist ({preview}{more}). "
            "setup_companion only initializes an empty/fresh project-spark workspace."
        )


def run_initial_setup(
    *,
    base_dir: Path | None = None,
    config_dir: Path | None = None,
    data_dir: Path | None = None,
    name: str = "",
    last_name: str = "",
    primary_username: str = "host",
    primary_display_name: str = "Host",
    timezone_name: str = "UTC",
    check_git_remotes: bool = True,
) -> SetupResult:
    """Initialize a clean `project-spark` workspace with pending starter shelf proposals."""
    root = Path(base_dir) if base_dir is not None else get_base_dir()
    cfg_root = Path(config_dir) if config_dir is not None else (root / "config")
    data_root = Path(data_dir) if data_dir is not None else (root / "data")

    validate_fresh_instance_for_setup(
        base_dir=root,
        config_dir=cfg_root,
        data_dir=data_root,
        check_git_remotes=check_git_remotes,
    )

    clean_tz = (timezone_name or "UTC").strip()
    try:
        ZoneInfo(clean_tz)
    except ZoneInfoNotFoundError as exc:
        raise ConfigError(f"unknown timezone {clean_tz!r}: {exc}") from exc

    clean_primary_user = (primary_username or "host").strip().lower()
    if not clean_primary_user:
        raise ConfigError("primary_username must be non-empty")
    clean_primary_display = (primary_display_name or "Host").strip() or "Host"
    clean_name = (name or "").strip()
    clean_last = (last_name or "").strip() if clean_name else ""

    created: list[str] = []

    comp_ex_path = cfg_root / "companion.example.json"
    comp_raw = (
        json.loads(comp_ex_path.read_text(encoding="utf-8"))
        if comp_ex_path.is_file()
        else {"portrait_scale": 1, "shelf_token_cap": 5000, "max_cue_autoload": 2}
    )
    comp_raw.update(
        {
            "name": clean_name,
            "last_name": clean_last,
            "primary_username": clean_primary_user,
            "primary_display_name": clean_primary_display,
            "timezone": clean_tz,
        }
    )
    comp_cfg_path = cfg_root / "companion.json"
    comp_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    comp_cfg_path.write_text(
        json.dumps(comp_raw, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    created.append("config/companion.json")
    load_companion_config(comp_cfg_path)

    ws_ex_path = cfg_root / "web_search.example.json"
    ws_cfg_path = cfg_root / "web_search.json"
    if ws_ex_path.is_file():
        ws_cfg_path.write_text(ws_ex_path.read_text(encoding="utf-8"), encoding="utf-8")
        created.append("config/web_search.json")

    env_ex = root / ".env.example"
    env_dst = root / ".env"
    if env_ex.is_file() and not env_dst.exists():
        env_dst.write_text(env_ex.read_text(encoding="utf-8"), encoding="utf-8")
        created.append(".env")

    shelf_root = data_root / "shelf"
    shelf_root.mkdir(parents=True, exist_ok=True)
    for fname in ("cue_index.md", "emotions.md", "tryouts.md"):
        ex = shelf_root / example_shelf_filename(fname)
        if not ex.is_file():
            raise FileNotFoundError(f"required starter template missing: {ex}")
        (shelf_root / fname).write_text(ex.read_text(encoding="utf-8"), encoding="utf-8")
        created.append(f"data/shelf/{fname}")

    for fname in sorted(PROPOSABLE_SHELF_FILES):
        (shelf_root / fname).write_text(_DAY0_STUBS[fname], encoding="utf-8")
        created.append(f"data/shelf/{fname} (Day-0 stub)")

    lib_root = data_root / "library"
    materialize_starter_library(lib_root, src_dir=lib_root)
    created.append("data/library/*.json")

    proposals_dir = data_root / "shelf_proposals"
    proposals_dir.mkdir(parents=True, exist_ok=True)
    proposal_ids: list[str] = []
    for fname in ("charter.md", "stance.md", "voice_anchors.md"):
        ex = shelf_root / example_shelf_filename(fname)
        if not ex.is_file():
            raise FileNotFoundError(f"required starter template missing: {ex}")
        rec = create_shelf_proposal(
            filename=fname,
            proposed_content=ex.read_text(encoding="utf-8"),
            rationale=_PROPOSAL_RATIONALES[fname],
            proposed_by=clean_primary_display,
            onboarding=True,
            shelf_dir=shelf_root,
            proposals_dir=proposals_dir,
        )
        proposal_ids.append(rec["proposal_id"])
        created.append(f"data/shelf_proposals/{rec['proposal_id']}.json")

    return SetupResult(
        created_files=tuple(created),
        proposal_ids=tuple(proposal_ids),
        primary_username=clean_primary_user,
        primary_display_name=clean_primary_display,
        chosen_name=clean_name,
    )
