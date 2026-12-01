# AGENTS.md — Contributor & Coding-Agent Guide (`project-spark` -> `project-v`)

This file defines the two-repo development workflow, git discipline, and architectural invariants for any coding agent or developer working on the companion scaffold.

---

## 0. Two-Repo Workflow (`project-spark` Staging -> `project-v` Live)

All engineering work flows **strictly one way**:

1. **Stage everything in `project-spark` first (`D:\dev\project-spark`):**
   - **Never edit code, UI templates, or tests directly in `project-v`.** Make, verify, and commit all code changes in `project-spark` first.
   - `project-spark` contains **zero** personal user data, live secrets, or character art — only directory `.gitkeep` skeletons, sanitized `*.example.*` templates (`config/*.example.json`, `data/shelf/*.example.md`, `data/library/*.example.json`), and generic transparent placeholder portraits (`static/portraits/*.png`).
   - Do not modify `static/portraits/` in feature commits unless adding a new generic placeholder state, so `project-v`'s custom portraits never hit merge conflicts.

2. **Bring verified commits into `project-v` (`D:\dev\project-v`) safely:**
   Live instance files in `project-v` (`config/companion.json`, `config/web_search.json`, `data/shelf/*.md`, `data/library/*.json`, `data/library/people/*.json`, SQLite stores, diaries, logs, drafts, backups, changes, shelf proposals) are untracked and `.gitignore`d, while `project-v` keeps its own `static/portraits/*.png`.
   To import reviewed updates into `project-v` without disturbing live state:
   ```powershell
   # 1. Inspect working state first (never run `git clean -fd` in project-v!)
   git status -s

   # 2. Fetch and inspect incoming commits from spark
   git fetch spark
   git log --stat HEAD..spark/main

   # 3. Merge (recommended; baseline-anchored against spark/main) or cherry-pick specific commits
   git merge --no-ff spark/main
   # Or: git cherry-pick <commit-sha>

   # 4. Verify & migrate if needed
   .\.venv\Scripts\python.exe manage.py check
   .\.venv\Scripts\python.exe manage.py migrate --check
   .\.venv\Scripts\python.exe -m pytest -q

   # 5. Surface the imported commits to Azoth on his next primary turn
   .\.venv\Scripts\python.exe manage.py sync_changelog
   ```
   If an incoming commit updates an `*.example.*` schema or `config/models.json` / `config/pulse.json`, reconcile your untracked live `data/` or `config/` files manually if new required keys were introduced.

3. **Multi-Entity House Instances (e.g., `D:\dev\witchy-house`):**
   - Multi-entity mode activates automatically when untracked `entities/registry.json` exists. Each resident lives under `entities/<slug>/{data,config,portraits}/` with completely isolated SQLite databases, shelf, library, diary, portraits, per-room `theme` palette, and independent background pulse threads, while sharing `data/db/django.sqlite` and one Django server.
   - `entities/*` is `.gitignore`d except `entities/.gitkeep` and `entities/registry.example.json` so `project-spark` stays free of personal resident state.
   - In multi-entity mode, entity-scoped management commands require `--entity <slug>` or `--all-entities` (e.g. `manage.py sync_changelog --all-entities`, `manage.py backfill_memory_vectors --entity second --all-turns`, `manage.py check_vector_consistency --all-entities`).
   - Use `manage.py rename_entity <old_slug> <new_slug> [--display-name "..."] [--dry-run]` to rename any room folder/URL losslessly while preserving immutable `entity_id` and adding a `302` alias redirect from `/e/<old_slug>/...`.

---

## 1. Environment & Tooling

- **OS / Shell:** Windows (PowerShell). Note that PowerShell 5.1 does not support `&&`; chain dependent commands with `; if ($?) { ... }`.
- **Python Environment:** Always use the virtual environment:
  ```powershell
  .\.venv\Scripts\python.exe manage.py check
  .\.venv\Scripts\python.exe -m pytest -q
  ```
- **Never push to any git remote** unless explicitly requested by the host.

---

## 2. Git Management & Atomic, Auditable Commits

Treat git history as a primary audit trail:

1. **Use atomic Conventional Commits (`feat(<scope>): ...`, `fix(<scope>): ...`, `test(<scope>): ...`):**
   - Break work into **small, bounded, single-purpose commits** grouped by subsystem/layer (e.g., `feat(turn_loop): ...`, `feat(tune): ...`, `feat(ui): ...`, `feat(reflection): ...`).
   - Avoid bundling unrelated UI, engine, and template edits into one monolithic commit. Each commit should be easy to read, review, and revert independently.
   - Write clear, factual commit subjects — in `project-v` they are surfaced directly in `[SYSTEM CHANGELOG]`.

2. **Stage files explicitly — never `git add -A` blindly:**
   - Check `git status -s` before staging and `git add` only the exact files belonging to the current atomic change.
   - Leave unrelated working-tree edits or local runtime state untouched.
   - Never commit `.env`, untracked live `config/companion.json` or `config/web_search.json`, live `data/shelf/*.md`, live `data/library/*.json` / `data/library/people/*.json`, SQLite runtime stores (`data/db/*.sqlite*`), private diary files (`data/diary/`), logs (`data/logs/`), backups (`data/backups/`), or runtime queues (`data/drafts/`, `data/changes/`, `data/shelf_proposals/`, `data/stats/`).

---

## 3. Keeping the Companion in the Loop (`sync_changelog` in `project-v`)

Scaffold change awareness is **measured and event-driven**, not guessed from memory:

- [companion/memory/changelog.py](companion/memory/changelog.py) builds `data/changelog.json` from:
  1. Real Git commits (`git log`) since `last_synced_sha` (redacting `.env` and `data/diary/`).
  2. Non-secret config diffs across `config/companion.json`, `config/models.json`, `config/outbound.json`, `config/pulse.json`, `config/reachout.json`, and `config/web_search.json`.
  3. Recorded migration events.
- Unread events are injected once into `[SYSTEM CHANGELOG]` on the next primary-user turn (marked seen only after the turn finishes) and remain queryable via `read_changelog`.

Run `.\.venv\Scripts\python.exe manage.py sync_changelog` in `project-v` after bringing over commits from `project-spark`.

---

## 4. Core Architectural & Safety Invariants

- **Tier 1A Core Identity Anchors (`data/shelf/charter.md`, `stance.md`, `voice_anchors.md`):**
  - Hard-refused to runtime write tools. Use the Reverse Shelf Proposal pipeline (`companion/memory/shelf_proposals.py`, `data/shelf_proposals/`) when proposing anchor updates for companion review first.
- **Tier 2 Ownership Split:**
  - Host-authored reference blocks (`human.json`, `project.json`, `origin.json`, `cosmology.json`) and `data/shelf/cue_index.md` require pre-approval via Pending Drafts (`companion/memory/promotion.py`).
  - Companion-owned Tier 2 blocks (`threads`, `positions`, `interests`, `mistakes`, custom `<slug>`, `people/*`) use non-destructive autonomous writes (`companion/memory/autonomy.py`) with automatic out-of-band backups (`data/backups/`) and post-hoc review (`data/changes/`).
- **Private Diary (`data/diary/`):**
  - Stored in Base64. Never decode, log, or expose diary prose in UI views, `/api/menu-status/`, or non-internal summaries.
- **Guest Isolation & Fail-Closed Outbound:**
  - Guest accounts (`not speaker.is_primary`) must never access primary drawers, `human.json`, `cosmology.json`, `carryover.json`, `shelf_proposals`, `changes`, `reach_out`, `read_logs`, or primary-user sessions; non-primary tiers are restricted to `GUEST_ALLOWED_TIERS`.
  - Keep `config/outbound.json` (`enabled: false`) fail-closed for external networks.
- **Test Isolation:**
  - Always use `materialize_starter_shelf(...)` / `materialize_starter_library(...)` (which read tracked `*.example.*` templates) and isolate `turns_db_path`, `locks_db_path`, `library_dir`, `diary_dir`, `changes_dir`, `stats_dir`, `logs_dir`, `drafts_dir`, `backups_dir`, and `shelf_proposals_dir` under `tmp_path` so `pytest` works cleanly in `project-spark` and never reads or mutates live `data/` in `project-v`.

---

## 5. Standard Verification Checklist

Before finishing work in `project-spark`:
1. `.\.venv\Scripts\python.exe manage.py check` — `0` issues.
2. `.\.venv\Scripts\python.exe -m pytest -q` — all tests passing.
3. Commit cleanly in `project-spark` using atomic `feat(<scope>): ...` / `fix(<scope>): ...` messages.
4. When bringing changes into `project-v`, follow Section 0 (merge/cherry-pick -> `check` -> `pytest -q` -> `sync_changelog`).
