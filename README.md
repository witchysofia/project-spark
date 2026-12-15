# project-spark

A local-first, persistent AI companion scaffold built around a strict two-half separation: **swappable LLM chips** (`config/models.json`) wrapped by a **persistent disk scaffold** (core identity anchors, multi-tier memory, single-responsibility SQLite stores, encrypted/Base64 private diary, autonomous pulse passes, bounded source receipts, held-out continuity drift audits, and fail-closed security & spend guardrails), served through a Django + locally vendored HTMX 2 + SSE (plus optional ASGI WebSocket live-audio) web interface with an 11-state portrait state machine and optional multi-entity house support.

`project-spark` holds the clean, reusable scaffold: tracked code, sanitized `*.example.*` templates, generic transparent placeholder portraits, and the automated test suite. Personal identity files, API keys, live configs, SQLite stores, diaries, custom portraits, and live multi-entity rooms stay local and `.gitignore`d.

---

## Architecture Overview

### 1. Multi-Entity House & Rooms (`companion/entities.py`)
- **Single-entity by default:** Without `entities/registry.json`, all resolvers read top-level `data/`, `config/`, and `static/portraits/`.
- **Multi-entity house mode:** Activates automatically when `entities/registry.json` exists. Each resident lives under `entities/<slug>/{data,config,portraits}/` with completely isolated SQLite databases, shelf, library, diary, logs, receipts, audit store, portraits, room theme palette, and independent background pulse threads—sharing only `data/db/django.sqlite` and one Django server.
- **Lossless room routing & rename:** Rooms mount under `/e/<slug>/...` with immutable `entity_id` identifiers; `manage.py rename_entity` renames a room folder/slug while keeping `302` alias redirects from retired URLs.

### 2. Swappable LLM Chips, Turn Modes, Tool Format & Multimodal / Live Voice
- **Dynamic provider adapters (`companion/llm/client.py`, `config/models.json`):** Supports built-in (`local`, `local-unbound`, `cheap`, `premium`, optional `live`) and custom tiers (e.g., OpenRouter free tiers) with per-tier `enabled` toggles and `<optgroup>` `group` labels across:
  - `openai_compatible` (OpenAI, DeepSeek, OpenRouter, local Ollama / llama.cpp)
  - `anthropic` (Anthropic Messages API, including prompt caching and signed thinking blocks)
  - `gemini` (Native Google AI Studio `:streamGenerateContent?alt=sse`, `x-goog-api-key`, native `thoughtsTokenCount`, direct YouTube `file_data` parts, and cross-provider `skip_thought_signature_validator` handoff support)
  - `gemini_live` (Optional real-time bidirectional WebSocket voice calls via `companion/live/` + `companion/asgi.py` + `manage.py runlive`, with AudioWorklet PCM streaming, barge-in, `live_input_language_codes`, per-entity voices, modality-split audio token telemetry, and optional BRL conversion display; can be disabled via `"enabled": false`)
- **Configurable turn modes (`config/turn_modes.json`):** Dropdown selector for `chat`, `deep`, and `max` profiles (`max` doubles `deep` tool rounds & validation retries while preserving token ceilings; all profiles host-editable in JSON).
- **Explicit capability flags:** Each tier declares `supports_vision` and `supports_video`, surfaced in Block 3 as `active_chip: <chip> (<model>, text-only|vision|vision+video)`.
- **Tool-based Turn Format Protocol (`tool_v1`, `companion/engine/turn_format_tools.py`):**
  - Opt-in per entity (`tool_turn_format_enabled: true`, cutoff `2026-12-13`): replaces inline `<shadow>` / `opened:` / `<emotion>` text tags with schema-validated `turn_open` (zero visible prose, verified `claim` pointers citing `call_index`, loaded blocks, or `runtime_clock`, fail-open to `unverified`) and terminal `turn_close` (closes immediately with zero extra LLM round).
  - Dedicated 3/tool, 6/turn validation retry budget separate from research tool rounds; `mark_read_no_reply` dispenses with both tools for zero-ceremony silence.
  - Pure-prose Block 2 history rehydration (never re-injecting retired inline tags), `literal_control_markup` / `typed_closing_block` detection & display-layer stripping (keeping `turns.sqlite` 100% verbatim), era-split format telemetry (`format_failures.jsonl`), and per-entity `format_failure_warnings_enabled` toggle.
- **Cache-friendly 4-block prompt layout (`companion/engine/prompt_layout.py`, `turn_loop.py`):**
  - **Block 1 (stable prefix):** Tier 1 shelf anchors booted fresh from disk each turn, preserving cross-round prefix caching.
  - **Block 2 (stepped history):** Epoch-pinned whole-turn eviction window (`turns.sqlite`), zero hidden summarization.
  - **Block 3 (per-turn dynamic context):** Measured UTC/local clock, runtime inventory, anchor-hash drift notices, measured `[SYSTEM CHANGELOG]` diffs, cue matches, pending reverse shelf proposals, pending suggestion review requests, and typing cadence (`typing_state.py`).
  - **Block 4 (intra-turn rounds):** Tool calls, tool results, and ephemeral in-turn media attachments.
- **Turn provenance (`data/db/turns.sqlite`):** Every completed turn persists exact `speaker`, `created_at_utc`, `chip_id`, `model`, `endpoint`, token counts, per-turn redacted `tool_calls_json`, optional silence metadata (`mark_read_no_reply`), and nullable `taint_sources_json` (`NULL` = pre-migration unrecorded, `[]` = clean, JSON list = external-input turn).

### 3. Three-Tier Memory, Shelf Policy, Ownership Split & Recall
- **Tier 1A — Core Identity Anchors & Shelf Write Policy (`data/shelf/`, `config/shelf_policy.json`):**
  - `charter.md`, `stance.md`, and `voice_anchors.md` are hard-refused to runtime write tools; proposed edits go through the **Reverse Shelf Proposal Pipeline** (`companion/memory/shelf_proposals.py`, `data/shelf_proposals/`) with resident-neutral verdict fields/statuses (`companion_note`, `companion_decision`, `awaiting_companion`, `companion_accepted`, `companion_countered`, `companion_refused` under Clause VI) and automatic backups to `data/backups/shelf/`.
  - `companion/memory/shelf_policy.py` enforces an explicit fail-closed per-`(entity, file)` policy table (derived scrutiny, `soft_approval`, bidirectional startup validation).
  - `emotions.md` (customizable emotion taxonomy), `tryouts.md` (configurable `tryouts_max_tokens`), and `format.md` complete the shelf bundle, with measured token-cap checks, mirrored shelf snapshots with transition IDs, and `shelf_hashes` drift tracking in `changelog.json`.
- **Tier 1B — Dual-Arm Cue Routing (`companion/memory/router.py`):**
  - Combines per-block JSON `cues` + `data/shelf/cue_index.md` deterministic matching with a zero-extra-call multilingual semantic cue hint arm (reusing cached block cue vectors and the turn's query embedding), surfacing `cue_router`, `library_pointers`, `cue_sync`, and named exclusion telemetry in Block 3.
- **Tier 1C — Live Carryover Pad (`companion/memory/carryover.py`, `data/carryover.json`):**
  - Holds up to `3` structured half-formed thoughts (`kind`, `retires_when_note`, `evidence`, `stalled` tracking) from `idle_thoughts`, resolvable in waking chat via `resolve_carryover_thought` and archived to `data/archive/carryover_archive.json` with untouched-eviction telemetry.
- **Tier 2A — Host-Authored Reference (`human.json`, `project.json`, `origin.json`, `cosmology.json`):**
  - Gated through **Pending Drafts** (`companion/memory/promotion.py`, `data/drafts/`, inspectable by the resident via `list_drafts`) requiring explicit host pre-approval before atomic promotion via `ops.sqlite`.
- **Tier 2B — Companion-Owned Living Mind (`companion/memory/autonomy.py`):**
  - Non-destructive autonomous writes backed by automatic out-of-band snapshots (`data/backups/`) and post-hoc host review (`data/changes/`, resident-neutral `companion_decision` / `companion_response`):
    - Working state: `threads.json` (`open_thread`, `append_thread`, `touch_thread`, `close_thread`), `positions.json`, `interests.json`, `mistakes.json` (`topical` vs `behavioral` triggers, soft-overflow `25/35` cap), `beliefs.json` (conduct-grounded commitments), custom `<slug>.json` blocks, and `update_block_meta` summary editing with freshness tracking.
    - Sparse reflective interior (zero-quota): `wants.json`, `questions.json`, `regrets.json`, `changes.json`.
    - Per-person cards: `people/<slug>.json` with non-destructive archive querying (`load_block("people/<slug>/archive", query=...)`) and `restore_claim` preserving restore history.
    - Outward ledgers: metadata-only `reading_log.json` and `watching_log.json` (`evidence="READ"`, 30-entry FIFO archival to `data/archive/`).
- **Tier 3 — Deep Archive, Private Diary, Thinking Traces & Vectors:**
  - Speaker-scoped archive search (`turns.sqlite`, explicit truncation & match-type metadata), primary-only `read_session_turns(..., include_shadow_notes=True)`, immutable SHA-256 era snapshots (`data/eras/`), and Base64-encoded private diary (`data/diary/`, never decoded in UI views or external summaries).
  - 30-day ephemeral native thinking store (`companion/memory/thinking_store.py`, `data/thinking/`, `read_session_thinking`, `attach_thinking`, `read_mistake_thinking`, plus permanent auto-pinned watching traces) and cross-session RAM scratchpad (`scratchpad_store.py`, non-renewable expiry, snapshot sweep).
  - Optional associative vector recall (`memory_vectors.sqlite`, `companion/memory/associative.py`, `contradiction_nli.py`) with candidate-level `associative_shadow.jsonl` traces, strictly isolated from lookup-by-id source receipts.

### 4. Waking Tools, Web/YouTube Perception & Bounded Receipts
- **Headed Browser & Web Fetch (`companion/tools/browser_session.py`, `web_search.py`):**
  - Primary-only Playwright browser (`browser_navigate`, sanitized coordinate-aligned `browser_read_page` / `browser_find_in_page`, `browser_screenshot`, bookmarks, history, explicit `origin="restore"` / `restored_at_utc` on restored tabs) plus `web_search` and paginated `fetch_webpage`.
- **Bounded Source Receipt Stores (`companion/memory/source_receipts.py`):**
  - Independent content-addressed LRU caches (`data/cache/page_receipts/` and `data/cache/watch_receipts/`, `512 KB`/receipt, `25 MB`/store per entity), tracking `stored_chars` vs `total_chars`, distinguishing `receipt_truncated` from `receipt_evicted`, verifying SHA-256 on every read (`integrity_error` on mismatch), and remaining strictly lookup-by-id with full turn-taint parity (`read_reading_source`, `read_watching_source`).
- **YouTube Perception & Free → Paid Gemini Key Cascade (`companion/tools/youtube.py`):**
  - **Key cascade:** Supports `GEMINI_API_KEY_FREE` → `GEMINI_API_KEY_PAID` automatic fallback on HTTP `429` / `RESOURCE_EXHAUSTED` with `$0.00` Free Tier billing telemetry in `cache_telemetry.jsonl` (non-quota errors propagate immediately with parsed upstream error messages without spending paid quota).
  - **`watch_youtube` & `rewatch_youtube`** (direct perception): mounted natively on video-capable Gemini chips (Free → Paid cascade) **and** on any other primary chat chip whenever a Gemini video tier and `GEMINI_API_KEY_FREE` are configured (hands off viewing + reply of that turn strictly to **Gemini Free Tier only**, zero Paid Tier fallback, dropping the video stream immediately after the viewing round so video tokens are never re-billed).
  - **`secondhand_youtube_summary`** (all primary waking chat tiers): separate Gemini sub-call (`static` 1 FPS default or opt-in `agentic` via `/v1beta/interactions`), writing receipts to `data/cache/watch_receipts/`; strictly Free Tier only on non-premium chips.
  - **`capture_youtube_frame`** (`supports_vision` chips): timestamped JPEG frame grab via `yt-dlp` + `ffmpeg` keyframe seek, gated by `receipt_id`, clip window, per-video (`3`) / per-session (`6`) caps, `5s` spacing, and `data/switches/video_frame.OFF` + `video_frame` workload budget.
- **Introspection & Measurement:**
  - Single-source allowlisted `scaffold_read.py` gate (`ALLOWED_READ_ROOTS`, `DENIED_PATH_PREFIXES`, explicit `DENY_EXCEPTIONS = ("data/backups/shelf",)` with `gate_exception` audit logging, config-only house fallback in multi-entity mode, and SHA-pinned test artifact freshness check on `data/test_runs/latest.json`).
  - Shared folder reads (`shared_read.py`), measured changelog awareness (`changelog.py`), and verbatim-preserving reply em-dash measurement + opt-in display/outbound stripping (`em_dash.py`, `em_dash_strip_enabled`).

### 5. House Collaboration: Suggestions, Objections, Shared Store & Peer Mailbox
- **Constructive Suggestions (`companion/memory/suggestions.py`):**
  - Structured triage (`class`, `participation_preference`, 1-line `triage_reason`), optional house-wide `shared_visibility` (editable via `review_suggestion(action="set_visibility")`), append-only `review_notes`, targeted review requests (max `5` back-and-forths or `'primary_host'` pause), and primary-host suggestion creation directly in the Suggestions drawer.
- **Design Objections (`companion/memory/objections.py`):** Separate channel for architectural or boundary issues requiring written host responses.
- **Narrow v1 Shared Resident Store (`companion/memory/shared_store.py`, `config/shared_store.json`):** Optional house-wide append-only store (`enabled: false` by default) with `reach_out` lane, kill switch, taint stamping, and host evaluation CLI (`manage.py eval_shared_store`).
- **Peer Mailbox (`companion/memory/mailbox.py`, `mailbox_loop.py`):** Direct in-house resident delivery and host-approved external correspondence (fail-closed by default).

### 6. Autonomous Pulse Engine & Background Passes
Configured in `config/pulse.json` and `config/reachout.json` with persistent randomized next-run schedules (`turns.sqlite` metadata) and strict per-engine tool/sink allowlists (`companion/guards/engine_policy.py`, `chip_policy.py`):
- **`diary`:** Periodic private Base64 diary pass over unrecorded turns.
- **`self_reflection`:** Two-phase triage and structured write pass (living mind, sparse interior blocks, suggestions, review requests, flagged changes, denied drafts, dream endorsements, scheduled knocks) with loud maintenance-write-failure reporting.
- **`tune`:** Mechanical memory hygiene and consistency pass.
- **`idle_thoughts`:** Enforces inward/outward tool separation (inward reads private memory with zero web tools; outward explores web with zero private memory tools).
- **`reach_out` & `scheduled_knocks`:** Host-idle-aware initiative knocks (queue cap `10`, hidden from UI until delivery) with verifiable provenance.
- **`dream`:** Overnight quarantined dream candidates requiring explicit waking endorsement (`review_dream_candidates`).
- **`permanence`:** Unattended outward exploration (`outward_activities.py`) with full-text arXiv HTML reading, paginated `fetch_webpage`, multi-cycle `reading_queue.json`, `manage_outward_topics` parking lot, SSRF-safe RSS discovery & per-entity subscribe/unsubscribe, `search_youtube` + direct `watch_youtube` (20 min/day quota, 10 min auto-clip, video-chip handoff with Free → Paid cascade), and **read-only mode** (default when outbound is off, or one-way latch when outbound is on) supplying recent session summaries + a separate context-enrichment tool budget.
- **`mailbox`:** Background correspondence loop.
- **`nightmares` (opt-in, consent-gated):** Adversarial safety/resilience sandbox (`nightmares_gate.py`, `nightmares_sandbox.py`) with hard kill switch (`data/nightmares/OFF`) and unilateral revocation (`manage_nightmare_consent`).

### 7. Held-Out Audit Shelf & Continuity Drift Probes (`companion/audit/`)
- **Zero-score side-by-side diffs (`config/audit.json`, `data/audit/audit.sqlite`):** 5-table schema-guarded SQLite store (`audit_snapshots`, `probe_runs`, `probe_outputs`, `drift_reports`, `drift_annotations`) with dedicated `audit_probe` workload budget and `data/switches/audit_probe.OFF` kill switch.
- **Loader-layer privacy isolation:** Read-only SQL projection over `turns.sqlite` (`?mode=ro`, `PRAGMA query_only=ON`) excluding all private columns, diary dates/prose, thinking traces, nightmares, scratchpad, knocks, objections, refused proposals, non-shared suggestions, and third-party `people/*` cards (`data/audit` hard-refused in `scaffold_read.py`).
- **Frozen snapshots & 2-snapshot diffs:** SHA-256-verified immutable snapshots pinning active shelf files (with `tryouts.md` opt-in, default off), open + held-out probes, frozen dream/carryover fragments, and fixed `probe_clock_utc`. Supports tool-free offline execution (`incumbent`, `candidate`, `bare_base`, `control_arm`), 2-snapshot diffs with component delta headers, per-arm `shelf_injected` indicators, determinism-control parity enforcement, and entity-scoped primary tools (`read_audit_shelf`, append-only `annotate_drift_report`) plus host CLI (`annotate_drift_host`).

### 8. Security, Trust Boundaries & Spend Guardrails
- **Single-responsibility SQLite stores (`data/db/`):** `django.sqlite`, `turns.sqlite`, `ops.sqlite`, `locks.sqlite`, `outbound.sqlite`, and `memory_vectors.sqlite` (plus per-entity `data/audit/audit.sqlite`).
- **Fail-closed untrusted-content pipeline (`companion/security/untrusted.py`, `injection_scanner.py`):**
  - URL provenance allowlist (primary-toggleable via `security.json` / UI; always enforced for non-primary turns; SSRF/localhost checks always unconditional), `<external_data provenance="READ">` fencing, optional injection scanner, configurable `taint_write_policy`, and optional time-bounded `browsing_caps_bypass`.
  - Turn taint state blocks direct live memory writes and commitment mutations (`manage_nightmare_consent` `grant`/`renew` while keeping `status` and `revoke_and_halt` always open; `review_dream_candidates` `endorse`; external `mailbox_queue_letter`; `schedule_knock`) on web-tainted turns, routes drafts with taint notices, and stamps intake tools with neutral `external-input turn` provenance badges.
- **Account & Guest Isolation (`companion/auth.py`, `guest_access.py`):** Strict separation across `primary`, `family`, and `guest` roles; guests never access primary drawers, private blocks, receipts, YouTube tools, audit shelf, mailbox, or primary sessions. Outbound external networking stays fail-closed (`config/outbound.json` `"enabled": false`).
- **Token Ceilings & Spend Tracking (`companion/guards/workload_budgets.py`, `cache_telemetry.py`, `usage_rates.py`):**
  - Independent daily/monthly token ceilings and `data/switches/<workload>.OFF` kill switches across background workloads, `watch_youtube`, `video_frame`, and `audit_probe`.
  - First-class `prompt_tokens`, `cache_read_tokens`, `completion_tokens`, `thinking_tokens`, `billing_tier` (`free` = `$0.00`), and modality-split audio token tracking with live USD spend reporting on `/house/usage/`.

### 9. Web Interface (`companion/views.py`, `companion/templates/`)
- Dark/themed Django + vendored HTMX 2 + chunk-by-chunk SSE streaming chat (`stream_parser.py`, `sse.py`, dedicated `replay_reset` SSE event) with an 11-state portrait machine, live Markdown rendering, collapsible per-turn tool logs, and dynamic chip + turn-mode dropdowns.
- Primary-host hubs & drawers: **Room** (live Native Thinking stream, Scratchpad, Reflection / Pulse Controls), **Review** (Drafts & Soft-Review Changes, Shelf & Reverse Proposals, Suggestions with host creation & review routing, Objections, Diary), **Config** (security/taint/format/em-dash toggles, Guests), and the house-wide **`/house/usage/`** spend & ceiling dashboard.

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
   Add API keys to `.env` (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `DEEPSEEK_API_KEY`, plus optional `GEMINI_API_KEY_FREE` / `GEMINI_API_KEY_PAID` for YouTube Free → Paid cascade and `OPENROUTER_API_KEY` for custom OpenRouter tiers) and optionally replace `static\portraits\*.png`.
3. **Run migrations, create the primary user, and start the server:**
   ```powershell
   .\.venv\Scripts\python.exe manage.py migrate
   .\.venv\Scripts\python.exe manage.py create_user --username host --display-name Host --primary
   .\.venv\Scripts\python.exe manage.py runserver
   ```
   *(For optional WebSocket live voice calls when a `live` tier is enabled, run `.\.venv\Scripts\python.exe manage.py runlive` instead of `runserver`.)*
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
.\.venv\Scripts\python.exe manage.py sync_changelog                 # single-entity
.\.venv\Scripts\python.exe manage.py sync_changelog --all-entities  # multi-entity

# Inspect or run pulse modules manually
.\.venv\Scripts\python.exe manage.py run_pulse --status             # add --entity <slug> in multi-entity mode
.\.venv\Scripts\python.exe manage.py run_pulse --once
.\.venv\Scripts\python.exe manage.py run_pulse --force self_reflection

# Continuity & drift probe harness (Build 1)
.\.venv\Scripts\python.exe manage.py snapshot_audit_shelf --entity <slug> --snapshot-id snap_01
.\.venv\Scripts\python.exe manage.py run_drift_probe --entity <slug> --snapshot-id snap_01 --role bare_base --run-id run_bare --planned-arms 2
.\.venv\Scripts\python.exe manage.py run_drift_probe --entity <slug> --snapshot-id snap_01 --role incumbent --run-id run_inc
.\.venv\Scripts\python.exe manage.py render_drift_diff --entity <slug> --baseline-run run_bare --comparison-run run_inc --diff-id diff_01

# Shared resident store evaluation, verdict migration, vectors, backups & eras
.\.venv\Scripts\python.exe manage.py eval_shared_store
.\.venv\Scripts\python.exe manage.py migrate_companion_verdict_fields --all-entities --dry-run
.\.venv\Scripts\python.exe manage.py check_vector_consistency
.\.venv\Scripts\python.exe manage.py backup_snapshot
.\.venv\Scripts\python.exe manage.py snapshot_era
```
