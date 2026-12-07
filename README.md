# project-spark

A local-first, persistent AI companion scaffold built around a strict two-half separation: **swappable LLM chips** (`config/models.json`) wrapped by a **persistent disk scaffold** (core identity anchors, multi-tier memory, single-responsibility SQLite stores, encrypted/Base64 private diary, autonomous pulse passes, bounded source receipts, and fail-closed security & spend guardrails), served through a Django + locally vendored HTMX 2 + SSE web interface with an 11-state portrait state machine and optional multi-entity house support.

`project-spark` holds the clean, reusable scaffold: tracked code, sanitized `*.example.*` templates, generic transparent placeholder portraits, and the automated test suite. Personal identity files, API keys, live configs, SQLite stores, diaries, custom portraits, and live multi-entity rooms stay local and `.gitignore`d.

---

## Architecture Overview

### 1. Multi-Entity House & Rooms (`companion/entities.py`)
- **Single-entity by default:** Without `entities/registry.json`, all resolvers read top-level `data/`, `config/`, and `static/portraits/`.
- **Multi-entity house mode:** Activates automatically when `entities/registry.json` exists. Each resident lives under `entities/<slug>/{data,config,portraits}/` with completely isolated SQLite databases, shelf, library, diary, logs, receipts, portraits, room theme palette, and independent background pulse threads—sharing only `data/db/django.sqlite` and one Django server.
- **Lossless room routing & rename:** Rooms mount under `/e/<slug>/...` with immutable `entity_id` identifiers; `manage.py rename_entity` renames a room folder/slug while keeping `302` alias redirects from retired URLs.

### 2. Swappable LLM Chips, Prompt Layout & Multimodal Perception
- **Provider adapters (`companion/llm/client.py`, `config/models.json`):** Supports `local`, `local-unbound`, `cheap`, and `premium` tiers across:
  - `openai_compatible` (OpenAI, DeepSeek, OpenRouter, local Ollama / llama.cpp)
  - `anthropic` (Anthropic Messages API, including prompt caching and signed thinking blocks)
  - `gemini` (Native Google AI Studio `:streamGenerateContent?alt=sse`, `x-goog-api-key`, native `thoughtsTokenCount`, and direct YouTube `file_data` parts)
- **Explicit capability flags:** Each tier declares `supports_vision` and `supports_video` (auto-enabled for native Gemini vision tiers like `gemini-3.8-flash`), surfaced in Block 3 as `active_chip: <chip> (<model>, text-only|vision|vision+video)`.
- **Cache-friendly 4-block prompt layout (`companion/engine/prompt_layout.py`, `turn_loop.py`):**
  - **Block 1 (stable prefix):** Tier 1 shelf anchors booted fresh from disk each turn, preserving cross-round prefix caching.
  - **Block 2 (stepped history):** Epoch-pinned whole-turn eviction window (`turns.sqlite`), zero hidden summarization.
  - **Block 3 (per-turn dynamic context):** Measured UTC/local clock, runtime inventory, anchor-hash drift notices, measured `[SYSTEM CHANGELOG]` diffs, cue matches, pending reverse shelf proposals, pending suggestion review requests, and typing cadence (`typing_state.py`).
  - **Block 4 (intra-turn rounds):** Tool calls, tool results, and ephemeral in-turn media attachments.
- **Turn provenance (`data/db/turns.sqlite`):** Every completed turn persists exact `speaker`, `created_at_utc`, `chip_id`, `model`, `endpoint`, token counts, optional silence metadata (`mark_read_no_reply`), and nullable `taint_sources_json` (`NULL` = pre-migration unrecorded, `[]` = clean, JSON list = external-input turn).

### 3. Three-Tier Memory, Ownership Split & Recall
- **Tier 1A — Core Identity Anchors (`data/shelf/`):**
  - `charter.md`, `stance.md`, and `voice_anchors.md` are hard-refused to runtime write tools; proposed edits go through the **Reverse Shelf Proposal Pipeline** (`companion/memory/shelf_proposals.py`, `data/shelf_proposals/`) for resident inspection (`review_shelf_proposal`) before anything is applied.
  - `emotions.md` (customizable emotion taxonomy), `tryouts.md`, and `format.md` complete the shelf bundle, with measured token-cap checks and `shelf_hashes` drift tracking in `changelog.json`.
- **Tier 1B — Retrieval Map (`data/shelf/cue_index.md`):**
  - Deterministic cue matching (`companion/memory/router.py`) auto-loads up to `max_cue_autoload` matching blocks and surfaces overflow pointers for on-demand `load_block`.
- **Tier 1C — Live Carryover Pad (`data/carryover.json`):**
  - Holds up to `3` half-formed thoughts from `idle_thoughts`, archived to `data/archive/carryover_archive.json` on eviction.
- **Tier 2A — Host-Authored Reference (`human.json`, `project.json`, `origin.json`, `cosmology.json`):**
  - Gated through **Pending Drafts** (`companion/memory/promotion.py`, `data/drafts/`) requiring explicit host pre-approval before atomic promotion via `ops.sqlite`.
- **Tier 2B — Companion-Owned Living Mind (`companion/memory/autonomy.py`):**
  - Non-destructive autonomous writes backed by automatic out-of-band snapshots (`data/backups/`) and post-hoc host review (`data/changes/`):
    - Working state: `threads.json`, `positions.json`, `interests.json`, `mistakes.json` (split into `topical` vs `behavioral` triggers), `beliefs.json` (conduct-grounded commitments), and custom `<slug>.json` blocks.
    - Sparse reflective interior (zero-quota): `wants.json`, `questions.json`, `regrets.json`, `changes.json`.
    - Per-person cards: `people/<slug>.json` with non-destructive archive querying (`load_block("people/<slug>/archive", query=...)`) and `restore_claim` preserving restore history.
    - Outward ledgers: metadata-only `reading_log.json` and `watching_log.json` (`evidence="READ"`, 30-entry FIFO archival to `data/archive/`).
- **Tier 3 — Deep Archive, Private Diary, Thinking Traces & Vectors:**
  - Speaker-scoped archive search (`turns.sqlite`), immutable SHA-256 era snapshots (`data/eras/`), and Base64-encoded private diary (`data/diary/`, never decoded in UI views or external summaries).
  - 30-day ephemeral native thinking store (`companion/memory/thinking_store.py`, `data/thinking/`, `read_session_thinking`, `attach_thinking`, `read_mistake_thinking`) and RAM-only per-session scratchpad (`scratchpad_store.py`).
  - Optional associative vector recall (`memory_vectors.sqlite`, `companion/memory/associative.py`, `contradiction_nli.py`) strictly isolated from lookup-by-id source receipts.

### 4. Waking Tools, Web/YouTube Perception & Bounded Receipts
- **Headed Browser & Web Fetch (`companion/tools/browser_session.py`, `web_search.py`):**
  - Primary-only Playwright browser (`browser_navigate`, sanitized coordinate-aligned `browser_read_page` / `browser_find_in_page`, `browser_screenshot`, bookmarks, history) plus `web_search` and `fetch_webpage`.
- **Bounded Source Receipt Stores (`companion/memory/source_receipts.py`):**
  - Independent content-addressed LRU caches (`data/cache/page_receipts/` and `data/cache/watch_receipts/`, `512 KB`/receipt, `25 MB`/store per entity).
  - Persists both `stored_chars` and `total_chars`, distinguishes `receipt_truncated` from `receipt_evicted`, verifies SHA-256 on every read (`integrity_error` on mismatch), and stays strictly lookup-by-id (zero vector/similarity recall).
  - Anchored as metadata only in `reading_log.json` / `watching_log.json` and readable at zero external API cost via `read_reading_source` and `read_watching_source` with full turn-taint parity.
- **YouTube Perception Split (`companion/tools/youtube.py`):**
  - **`watch_youtube`** (direct perception — mounted only on `supports_video` chips like `gemini-3.8-flash`): attaches a single public YouTube URL (+ optional clip offsets) directly to the active chip's next round, then drops the stream immediately after that round (never re-billed on follow-up rounds or persisted into subsequent turns).
  - **`secondhand_youtube_summary`** (mounted on all primary waking chat tiers): routes a dedicated Gemini sub-call (`static` 1 FPS default or opt-in `agentic` via `/v1beta/interactions`), captures the analysis into `data/cache/watch_receipts/`, and tracks spend under the dedicated `watch_youtube` workload budget.
  - **`capture_youtube_frame`** (mounted on `supports_vision` chips): grabs a single timestamped JPEG frame via `yt-dlp` stream resolution + `ffmpeg` keyframe seek (no full video download) and passes it inline to the active vision chip.
- **Introspection & Measurement:** Read-only allowlisted scaffold inspection (`scaffold_read.py`), shared folder reads (`shared_read.py`), measured changelog awareness (`changelog.py`), and verbatim-preserving reply em-dash measurement (`em_dash.py`).

### 5. House Collaboration: Suggestions, Objections & Peer Mailbox
- **Constructive Suggestions (`companion/memory/suggestions.py`):**
  - Structured triage (`class`, `participation_preference`, 1-line `triage_reason`), optional house-wide `shared_visibility`, append-only `review_notes` (original text is immutable), and targeted review requests (`review_suggestion`).
  - Residents can tag another resident (never themselves, max `5` back-and-forths) or `'primary_host'` (pausing resident handoffs until the host accepts or routes review). The host's Suggestions drawer provides **Request Review** (dropdown of all house entities + note, working on both shared and non-shared suggestions) and **Accept & Clear Pause**.
  - Pending review requests surface in waking chat Block 3 alongside reverse shelf proposals and in self-reflection Phase 1/2.
- **Design Objections (`companion/memory/objections.py`):** Separate channel for architectural or boundary issues requiring written host responses.
- **Peer Mailbox (`companion/memory/mailbox.py`, `mailbox_loop.py`):** Supports direct in-house delivery between house residents and host-approved external correspondence (fail-closed by default).

### 6. Autonomous Pulse Engine & Background Passes
Configured in `config/pulse.json` and `config/reachout.json` with persistent randomized next-run schedules (`turns.sqlite` metadata) and strict per-engine tool/sink allowlists (`companion/guards/engine_policy.py`, `chip_policy.py`):
- **`diary`:** Periodic private Base64 diary pass over unrecorded turns.
- **`self_reflection`:** Two-phase triage and structured write pass (living mind, sparse interior blocks, suggestions, review requests, flagged changes, denied drafts, dream endorsements, scheduled knocks).
- **`tune`:** Mechanical memory hygiene and consistency pass.
- **`idle_thoughts`:** Enforces inward/outward tool separation (inward reads private memory with zero web tools; outward explores web with zero private memory tools).
- **`reach_out` & `scheduled_knocks`:** Host-idle-aware initiative knocks with verifiable provenance.
- **`dream`:** Overnight quarantined dream candidates requiring explicit waking endorsement (`review_dream_candidates`).
- **`permanence`:** Unattended outward feed/serial reading (`outward_activities.py`) logged to `reading_log.json` with `human_reviewed=false` until cleared.
- **`mailbox`:** Background correspondence loop.
- **`nightmares` (opt-in, consent-gated):** Adversarial safety/resilience sandbox (`nightmares_gate.py`, `nightmares_sandbox.py`) with hard kill switch (`data/nightmares/OFF`) and unilateral revocation (`manage_nightmare_consent`).

### 7. Security, Trust Boundaries & Spend Guardrails
- **Single-responsibility SQLite stores (`data/db/`):** `django.sqlite`, `turns.sqlite`, `ops.sqlite`, `locks.sqlite`, `outbound.sqlite`, and `memory_vectors.sqlite`.
- **Fail-closed untrusted-content pipeline (`companion/security/untrusted.py`, `injection_scanner.py`):**
  - URL provenance allowlist (user-prompt URLs, search results, DOM links, and `human_reviewed=true` bookmarks/readings only).
  - Sanitization + `<external_data provenance="READ">` fencing + optional injection scanner.
  - Turn taint state blocks direct live memory writes and commitment mutations (`manage_nightmare_consent` `grant`/`renew` while keeping `status` and `revoke_and_halt` always open; `review_dream_candidates` `endorse`; external `mailbox_queue_letter`; `schedule_knock`) on web-tainted turns, routes drafts with taint notices, and stamps intake tools (`record_reading`, `record_watching`, `file_suggestion`, `review_suggestion`, `file_design_objection`, `manage_scratchpad`) with neutral `external-input turn` provenance badges.
- **Account & Guest Isolation (`companion/auth.py`, `guest_access.py`):** Strict separation across `primary`, `family`, and `guest` roles; guests never access primary drawers, private blocks, receipts, YouTube tools, mailbox, or primary sessions. Outbound external networking stays fail-closed (`config/outbound.json` `"enabled": false`).
- **Token Ceilings & Spend Tracking (`companion/guards/workload_budgets.py`, `cache_telemetry.py`, `usage_rates.py`):**
  - Independent daily/monthly token ceilings and `data/switches/<workload>.OFF` kill switches across background workloads plus `watch_youtube`.
  - First-class `prompt_tokens`, `cache_read_tokens`, `completion_tokens`, and `thinking_tokens` tracking with live USD spend reporting on `/house/usage/`.

### 8. Web Interface (`companion/views.py`, `companion/templates/`)
- Dark/themed Django + vendored HTMX 2 + SSE streaming chat (`stream_parser.py`, `sse.py`) with an 11-state portrait machine and live Markdown rendering.
- Primary-host drawers: **Drafts & Soft-Review Changes**, **Shelf & Reverse Proposals**, **Suggestions**, **Objections**, **Diary**, **Thinking Inspector**, **Scratchpad**, **Reflection / Pulse Controls**, **Config**, **Guests**, and the house-wide **`/house/usage/`** spend & ceiling dashboard.

---

## Quickstart

### Single-Entity Workspace
1. **Create a virtual environment and install dependencies:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
   *(Optional: run `playwright install chromium` if enabling the waking headed browser in `config/browser.json`.)*
2. **Initialize a fresh workspace** (copies `*.example.*` templates and queues core shelf files as initial Reverse Shelf Proposals for the resident to review):
   ```powershell
   .\.venv\Scripts\python.exe manage.py setup_companion --primary-username host --primary-display-name Host --timezone UTC
   ```
   Add API keys to `.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`) and optionally replace `static\portraits\*.png`.
3. **Run migrations, create the primary user, and start the server:**
   ```powershell
   .\.venv\Scripts\python.exe manage.py migrate
   .\.venv\Scripts\python.exe manage.py create_user --username host --display-name Host --primary
   .\.venv\Scripts\python.exe manage.py runserver
   ```
4. Open **`http://127.0.0.1:8000/`**.

### Multi-Entity House
To add additional isolated residents under `entities/<slug>/`:
```powershell
.\.venv\Scripts\python.exe manage.py create_entity <slug> --display-name "<Name>"
# Rename a room losslessly (keeps immutable entity_id + 302 alias redirect):
.\.venv\Scripts\python.exe manage.py rename_entity <old_slug> <new_slug> --display-name "<New Name>"
```
In multi-entity mode, entity-scoped management commands take `--entity <slug>` or `--all-entities`.

---

## Common Management & Verification Commands

```powershell
# Django & test verification
.\.venv\Scripts\python.exe manage.py check
.\.venv\Scripts\python.exe manage.py migrate --check
.\.venv\Scripts\python.exe -m pytest -q

# Sync measured Git + config changelog for resident awareness
.\.venv\Scripts\python.exe manage.py sync_changelog              # single-entity
.\.venv\Scripts\python.exe manage.py sync_changelog --all-entities  # multi-entity

# Inspect or run pulse modules manually
.\.venv\Scripts\python.exe manage.py run_pulse --status          # add --entity <slug> in multi-entity mode
.\.venv\Scripts\python.exe manage.py run_pulse --once
.\.venv\Scripts\python.exe manage.py run_pulse --force self_reflection

# Vector consistency, backups & era snapshots
.\.venv\Scripts\python.exe manage.py check_vector_consistency
.\.venv\Scripts\python.exe manage.py backup_snapshot
.\.venv\Scripts\python.exe manage.py snapshot_era
```
