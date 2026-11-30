# project-spark

A local-first, persistent AI companion scaffold built around a clear two-half separation: **swappable LLM chips** (`config/models.json`) wrapped by a **persistent disk scaffold** (charter, stance, voice anchors, three-tier memory, trust-boundary SQLite stores, Base64 diary, autonomous pulse passes, and defensive guards), presented through a dark Django + locally vendored HTMX 2 + SSE web interface with an 11-state portrait state machine.

`project-spark` holds the clean scaffold, starter `*.example.*` templates, generic transparent featureless placeholder portraits, and full test suite. Personal identity files, secrets, SQLite stores, diaries, and custom art stay local and untracked.

---

## Architecture Overview

### 1. Swappable Chips vs. Persistent Disk Scaffold
- **Model tiers (`config/models.json`):** Supports `local`, `local-unbound`, `cheap`, and `premium` tiers across:
  - `openai_compatible` — OpenAI, DeepSeek, OpenRouter, and local Ollama / llama.cpp.
  - `anthropic` — Anthropic Messages API.
  - `gemini` — Native Google AI Studio Gemini API (`:streamGenerateContent?alt=sse` with `x-goog-api-key`).
  Every completed turn logs its exact `speaker`, `created_at_utc`, `chip_id`, `model`, `endpoint`, and token counts in `data/db/turns.sqlite`.
- **Background chip policy (`companion/guards/chip_policy.py`):** Background tasks enforce explicit allowlists before any model call.
- **Disk as truth (`companion/engine/turn_loop.py`):** Every turn boots fresh from `data/shelf/`, resolving `{{COMPANION_NAME}}` and `{{COMPANION_FULL_NAME}}` from `config/companion.json` (falling back to `config/companion.example.json` if uncustomized), checking the estimated token budget against `shelf_token_cap`, and injecting runtime clock, inventory, anchor hash notice, changelog, and cue matches.

### 2. Three-Tier Memory & Ownership Architecture
- **Tier 1A — Core Identity Anchors (`data/shelf/charter.md`, `stance.md`, `voice_anchors.md`, `tryouts.md`, `emotions.md`):**
  Loaded fresh on every turn. `charter.md` and `voice_anchors.md` are hard-refused to runtime write tools; proposed updates go through the **Reverse Shelf Proposal Pipeline** (`companion/memory/shelf_proposals.py`, `data/shelf_proposals/`).
- **Tier 1B — Retrieval Map (`data/shelf/cue_index.md`):**
  Deterministic cue matching (`companion/memory/router.py`) auto-loads up to `max_cue_autoload` matching blocks per turn and surfaces overflow as pointers for on-demand `load_block`.
- **Tier 1C — Live Carryover Pad (`data/carryover.json`):**
  Holds up to `3` half-formed thoughts from `idle_thoughts`, evicted with archive receipts to `data/archive/carryover_archive.json`.
- **Tier 2A — Host-Authored Reference (`human.json`, `project.json`, `origin.json`, `cosmology.json`):**
  Gated through Pending Drafts (`companion/memory/promotion.py`, `data/drafts/`) and promoted atomically via `ops.sqlite`.
- **Tier 2B — Companion-Owned Living Mind (`threads.json`, `positions.json`, `interests.json`, `mistakes.json`, `beliefs.json`, custom `<slug>.json`, `people/<slug>.json`):**
  Non-destructive autonomous writes (`companion/memory/autonomy.py`, `companion/memory/threads.py`) with automatic out-of-band backups (`data/backups/`) and post-hoc review (`data/changes/`).
- **Tier 3 — Deep Archive, Base64 Diary, & Eras (`turns.sqlite`, `data/archive/`, `data/diary/`, `data/eras/`):**
  Speaker-scoped archive search, private Base64 diary entries with provenance, and immutable SHA-256 era snapshots.

### 3. Autonomous Pulse Engine & Trust Boundaries
- Four background passes configured in `config/pulse.json` and `config/reachout.json`: `self_reflection`, `idle_thoughts`, `dreamcycle`, and host-idle-aware `reach_out`.
- Separate single-responsibility SQLite stores under `data/db/` (`django.sqlite`, `turns.sqlite`, `ops.sqlite`, `locks.sqlite`, `outbound.sqlite`) with schema validation guards.
- Fail-closed outbound messaging (`config/outbound.json` `"enabled": false`) and per-user isolation across `primary`, `family`, and `guest` roles (`companion/auth.py`).

---

## Quickstart

1. **Create a virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
2. **Copy example configuration & starter identity templates (all live files stay untracked in `.gitignore`):**
   ```powershell
   Copy-Item .env.example .env
   Copy-Item config\companion.example.json config\companion.json
   Copy-Item config\web_search.example.json config\web_search.json
   Get-ChildItem data\shelf\*.example.md | ForEach-Object { Copy-Item $_.FullName ($_.FullName -replace '\.example\.md$','.md') }
   Get-ChildItem data\library\*.example.json | ForEach-Object { Copy-Item $_.FullName ($_.FullName -replace '\.example\.json$','.json') }
   # Add API keys to .env, edit config\companion.json, customize data\shelf\ & data\library\,
   # and optionally replace static\portraits\*.png with your own artwork.
   ```
3. **Initialize Django's database, create the primary user, and run:**
   ```powershell
   .\.venv\Scripts\python.exe manage.py migrate
   .\.venv\Scripts\python.exe manage.py create_user --username host --display-name Host --primary
   .\.venv\Scripts\python.exe manage.py runserver
   ```
4. Open **`http://127.0.0.1:8000/`**.

---

## Verification Commands

```powershell
.\.venv\Scripts\python.exe manage.py check
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe manage.py sync_changelog
```
