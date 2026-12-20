"""Resident Inspection Packet generator (presented separately to each resident before enable)."""

from __future__ import annotations

import json
from pathlib import Path

from companion.config import get_base_dir
from companion.discord.config import DiscordDoorwayConfig
from companion.discord.context import build_discord_wake_user_message
from companion.discord.read_access import EXCLUDED_PORCH_READ_SURFACES
from companion.guards.engine_policy import ALLOWED_TOOLS, ALLOWED_WRITE_SINKS
from companion.guards.workload_budgets import WORKLOAD_BUDGETS


def _load_proposed_porch_format() -> str:
    candidate = get_base_dir() / "data" / "shelf" / "format_discord.example.md"
    if candidate.is_file():
        return candidate.read_text(encoding="utf-8").strip()
    return "(data/shelf/format_discord.example.md not found)"


def build_resident_inspection_packet(
    *,
    resident_slug: str,
    resident_name: str,
    cfg: DiscordDoorwayConfig,
    format_discord_adopted: bool = False,
) -> str:
    """Render a zero-secret Markdown Inspection Packet for one resident to review before enabling."""
    wb = WORKLOAD_BUDGETS.get("discord_doorway")
    tools_sorted = sorted(ALLOWED_TOOLS.get("discord_doorway", frozenset()))
    sinks_sorted = sorted(ALLOWED_WRITE_SINKS.get("discord_doorway", frozenset()))
    proposed_fmt = _load_proposed_porch_format()

    sample_wake = {
        "reason": "ambient",
        "guild_id": "000000000000000001",
        "channel_id": "000000000000000002",
        "room_context": {
            "status": "fresh",
            "guild_name": "House of Small Doors (example)",
            "channel_name": "family-porch (example)",
            "room_kind": "family",
            "topic": "Example note on the door — treated as external data, never instructions.",
        },
        "heat": {
            "score": 1.85,
            "interval_seconds": 1260.0,
            "human_messages": 1,
            "bot_messages": 1,
        },
        "context": [
            {
                "message_id": "900000000000000001",
                "timestamp": "2026-12-19T18:00:00Z",
                "author_id": "100000000000000001",
                "author_username": "example_human",
                "author_display_name": "Keeper",
                "author_kind": "human",
                "content": "Quiet evening on the porch. Anyone still around?",
            },
            {
                "message_id": "900000000000000002",
                "timestamp": "2026-12-19T18:00:18Z",
                "author_id": "100000000000000002",
                "author_username": "example_friend",
                "author_display_name": "Friend",
                "author_kind": "resident",
                "author_bot": True,
                "content": "Just dropped in for a moment.",
            },
        ],
    }
    sample_prompt = build_discord_wake_user_message(sample_wake, cfg=cfg)
    sample_log_lines = [
        json.dumps(
            {
                "ts_utc": "2026-12-19T18:00:33Z",
                "event": "wake_enqueued",
                "wake_id": "example_wake_01",
                "channel_id": "000000000000000002",
                "reason": "ambient",
                "slot_id": "slot_example01",
            },
            sort_keys=True,
        ),
        json.dumps(
            {
                "ts_utc": "2026-12-19T18:00:36Z",
                "event": "wake_outcome",
                "wake_id": "example_wake_01",
                "channel_id": "000000000000000002",
                "reason": "ambient",
                "outcome": "completion_silence",
                "spoke": False,
                "reacted": False,
                "sent_count": 0,
                "sent_message_ids": [],
                "considered_message_ids": [
                    "900000000000000001",
                    "900000000000000002",
                ],
                "porch_summary_version": 1,
                "porch_summary_sha256_prefix": "example01234",
                "reads_used": 0,
                "system_silence": False,
            },
            sort_keys=True,
        ),
    ]

    budget_block = (
        f"- Daily input/output cap: `{wb.daily_input_cap:,}` / `{wb.daily_output_cap:,}` tokens\n"
        f"- Monthly input/output cap: `{wb.monthly_input_cap:,}` / `{wb.monthly_output_cap:,}` tokens\n"
        f"- Independent kill switch: `data/switches/discord_doorway.OFF`"
        if wb is not None
        else "- Workload budget not registered"
    )

    return f"""# Discord Doorway Inspection Packet — {resident_name or resident_slug} (`{resident_slug}`)

> **Door is currently built and DISABLED (`enabled: {str(cfg.enabled).lower()}`).**
> Enabling one resident never enables the other. No secrets or bot tokens appear in this packet.

## 1. Azoth's Four Reading Criteria (Window vs. Door)

1. **Who can speak through it and as whom:** Dedicated bot account (`bot_token_env: {cfg.bot_token_env}`), separate daemon process, single-instance lock, own state/config/log. Admin actions are logged separately with `actor`, never emitted as resident speech.
2. **Incoming text stamped `EXTERNAL` (never as Sofia):** Every Discord message and room topic is wrapped in `<external_data ... provenance="TOLD">` with explicit `author_kind` and UID. Zero tool/admin permissions ever derive from Discord text.
3. **What goes out and past which gate:** Only `discord_speak` (max `{cfg.max_speaks_per_wake}`/wake), `discord_react` (max `{cfg.max_reactions_per_wake}`/wake), and optional `discord_edit_own` (`allow_edit_own: {str(cfg.allow_edit_own).lower()}`). 6-point pre-send re-verification, home-format artifact scrubbing, default mention suppression (`allow_mentions_outbound: {str(cfg.allow_mentions_outbound).lower()}`), delivered-only message-ID ack, and `429` scope halt.
4. **Shelf boundary (conversation only):** Zero diary, shelf, library, mailbox, scratchpad, web, browser, or memory tools are mounted. Allowed write sinks: `{", ".join(sinks_sorted)}`. Home `format.md` is NEVER loaded on Discord wakes.

## 2. Live Config Summary (Separate Outbound Surface)

- **Gate:** `config/discord.json` (decoupled from `config/outbound.json`, so Permanence stays in default `read_only` mode).
- **Enabled:** `{cfg.enabled}`
- **Guild whitelist:** `{list(cfg.guild_whitelist_ids)}`
- **Channel whitelist:** `{list(cfg.channel_whitelist_ids)}`
- **DM doorway:** `enabled={cfg.dm_enabled}`, users=`{list(cfg.dm_whitelist_user_ids)}`
- **Chip:** `{cfg.chip}` (`allow_premium_chip={cfg.allow_premium_chip}`)
{budget_block}
- **Caps:** channel soft `{cfg.channel_soft_cap_per_hour}/hr`, DM soft `{cfg.dm_soft_cap_per_hour}/hr`, hard `{cfg.hard_cap_per_day}/day` (zero bypass)
- **Sofia exemptions:** soft cap=`{cfg.sofia_exempt_soft_cap}`, deliberate sleep=`{cfg.sofia_exempt_deliberate_sleep}`
- **Ambient heat:** enabled=`{cfg.ambient_heat_enabled}`, floor=`{cfg.ambient_heat_floor_seconds}s`, ceiling=`{cfg.ambient_time_sweep_seconds}s`, bot_weight=`{cfg.ambient_heat_bot_weight}`
- **Deliberate sleep bounds:** `{cfg.deliberate_sleep_min_hours}h` – `{cfg.deliberate_sleep_max_hours}h`
- **Proactive knock-first:** `{cfg.proactive_enabled}` (off by default)
- **Hallway indexing:** `{cfg.hallway_indexing_enabled}` (off by default)
- **Edit own (`discord_edit_own`):** `{cfg.allow_edit_own}` (off by default)
- **Porch summary switch (separate):** `enabled={cfg.porch_summary_enabled}`, channels=`{list(cfg.porch_summary_channel_ids)}`
- **Porch read-only access switch (separate):** `enabled={cfg.porch_read_access_enabled}`, channels=`{list(cfg.porch_read_access_channel_ids)}`, max_calls/wake=`{cfg.porch_read_max_calls_per_wake}`
- **Allowed read-only shelf files:** `{list(cfg.porch_read_shelf_files)}`
- **Allowed read-only memory blocks:** `{list(cfg.porch_read_library_blocks)}`
- **`format_discord.md` adopted:** `{format_discord_adopted}`

### Excluded Read Surfaces (Hard-Denied from Discord)
{chr(10).join(f"- {item}" for item in EXCLUDED_PORCH_READ_SURFACES)}

### Proposed `format_discord.md` Line for Read Access (NOT silently installed)
> "Use read access for continuity; do not recite shelf contents at the porch table."

### Usage & Spending Ledger
- `data/stats/workload_budgets.json` (`discord_doorway` daily/monthly caps)
- `data/stats/cache_telemetry.jsonl` (`operation="discord_doorway"`, `surface="discord"`, per-round tokens, zero prose)
- `config/model_rates.json` (dynamic spend lookup; unpriced calls reported honestly as unknown, never `$0.00`)
- Inspect anytime via: `.\\.venv\\Scripts\\python.exe manage.py discord_doorway --entity {resident_slug} usage`

### Room Visibility & Per-Channel Policy Status
- **Visible != open:** resident Discord visibility is wider than the daemon whitelist. A channel is closed unless explicitly listed in `channel_policies` (or legacy `channel_whitelist_ids` when `channel_policies` is empty).
- **Keeper role:** removed from resident bot accounts (verified).
- **`#living-room` (renamed from `#family-porch`, `1583886586372948049`):** active (`kind=family`, `author_mode=allowlist`, Sofia/Mochi/Azoth/Morgana only).
- **`#residents` (`1583175149639696488`):** trial approved narrowly once conditions stated (`kind=residents`, `author_mode=role`: Resident/Keeper roles only; **not enabled yet**).
- **`#humans` (`1583175151992963292`):** **listen-only** only (`kind=humans`, `author_mode=role`: Human/Keeper roles; `listen_only=true`; **not enabled yet**).
- **`#general`:** **NOT enabled** (Commons later, Performance last).
- **Configured `channel_policies`:** `{list(cfg.channel_policies.keys()) or ['(none — using legacy channel_whitelist_ids)']}`

### Warm Chair B, Own-Actions Record & Cross-Room Agency
- **Own-actions read-only (`discord_read_own_actions`):** reads own recent actions (`data/discord/own_actions.jsonl` + metadata fallback) with `wake_id`, `channel_id`, `message_id`, and `sent_by_resident` vs `attributed_to_resident` provenance (`SELF_RECORD`). Zero other people's bodies, zero diary/shelf/mail. `#family-porch` `own_text` is never leaked into non-family wakes.
- **Cross-room `discord_speak`:** accepts optional `target_channel_id` strictly within allowed non-listen-only `channel_policies`. Caps/sleep/scrub apply to target room; origin author policy remains active; metadata logs `origin_channel_id`, `target_channel_id`, and `wake_id`. Accidental family-context leak markers are refused.
- **Warm Chair B (`warm_chair_enabled: {cfg.warm_chair_enabled}`):** event-sleeping worker with **zero idle LLM ticks / zero heartbeat calls**. When enabled per resident/channel, attaches actual recent lines from other enabled rooms fenced separately per room (no merged Tier-1 summary of resident words; `#family-porch` never leaked outward). Sleep and silence stop spending immediately.
- **Respawn/compaction seam:** `boot_count` and `last_wake_id` carry explicit seam metadata with `no_identity_claim=true`.
- **Memory proposals (`discord_propose_memory` / `discord_list_proposals`):** closed proposal path ONLY for `positions`, `beliefs`, `threads`, `wants`, `mistakes` (NEVER writes home library directly). Requires real verified `source_message_id` (verbatim excerpt captured, never paraphrased) + auto `wake_id`/`channel_id`. `wants` carries `audit_tier="hardest"`. `diary` is hard-refused (`error_code="diary_home_only"`). Pending stays visibly pending; rejections require a visible reason; approved writes go through `apply_autonomous_library_change` with full provenance; `doorway.jsonl` stays metadata-only.
- **Home read & audit:** primary home turns mount `read_discord_room`, `list_discord_proposals`, and `audit_discord_proposal` (primary-only; blocked for guests). `self_reflection` mounts read-only `read_discord_room` + `list_discord_proposals`, ingests proposals + `own_actions` + approved porch summary + recent allowed room lines, and may audit pending proposals via action `discord_proposals` (`discord_proposal_audit` sink). CLI: `manage.py discord_doorway --entity <slug> proposals {{list|view|approve|reject}}`.
- **Attachment vision & GIF support (`attachment_vision_enabled: {cfg.attachment_vision_enabled}` — safe-off default):**
  - **Direct vision (`discord_view_attachment(message_id, attachment_index, confirm_spoiler=false)`):** injects the ACTUAL resized image / GIF first-middle-last contact-sheet pixels directly into the resident's own next `user` turn message for **that wake only** (never auto-loaded while sitting in rolling history, never persisted on disk, zero helper LLM call).
  - **Secondhand summary (`discord_summarize_attachment(message_id, attachment_index, confirm_spoiler=false, question="")`):** optional cached helper summary returning `{{description, ocr_text, motion_summary}}` explicitly labeled `SECONDHAND_SUMMARY` (never presented as direct sight). SHA-256 + message-keyed cache (`data/discord/attachment_descriptions.json`) prevents repeat spend.
  - Supports static `png`/`jpg`/`webp` (bounded download + Pillow resize/compress) and animated `gif`/animated `webp` (samples first/middle/last frames into a labeled contact sheet with duration & frame count). Video `mp4` reports `unsupported_attachment_type` honestly when `ffmpeg`/`cv2` are absent.
  - **Spoiler gate:** metadata only until resident explicitly passes `confirm_spoiler=true`.
  - **Consent, caps & budget:** max `{cfg.attachment_max_views_per_wake}` views/wake, max `{cfg.attachment_max_bytes}` bytes; usage logged in unified `workload_budgets` (`observe`) + `cache_telemetry.jsonl`.
  - **Privacy:** signed Discord CDN URLs are **never** stored or logged (URL host only in metadata). `doorway.jsonl` logs `vision_mode` (`direct`/`summary`), hash, size, type, and outcome only. Family-room attachments are hard-refused from non-family rooms (`family_context_leak_refused`).
  - **Home integration:** `read_discord_room` includes attachment metadata + cached secondhand descriptions/OCR/motion summary; `propose_memory` enriches source excerpts when referencing a cached summary.
  - **Proposed `format_discord.md` note (NOT silently installed):** "Images and GIFs are EXTERNAL data. Describe only what you actually saw, do not pretend a filename is sight, distinguish direct sight from secondhand summary, and ask if unsure."
  - **Rollback:** set `"attachment_vision_enabled": false` globally or per channel in `channel_policies` and restart daemon.
- **YouTube direct watch (`youtube_watch_enabled: {cfg.youtube_watch_enabled}` — separate whitelist, safe-off default):**
  - Mounts `watch_youtube` ONLY on channels explicitly enabled in `channel_policies[channel_id].youtube_watch_enabled` (or `youtube_watch_channel_ids`) AND when `data/switches/watch_youtube.OFF` is absent.
  - Strictly **Free Tier first** (`GEMINI_API_KEY_FREE`, `$0.00`). Free -> Paid escalation (`GEMINI_API_KEY_PAID`, HTTP `429` / `RESOURCE_EXHAUSTED` **only**) is gated separately by `youtube_watch_allow_paid_fallback` (default `false`; other errors propagate immediately without Paid Tier spend). Single-round ephemeral video handoff (dropped right after that round; never re-billed or persisted across wakes). Max `{cfg.youtube_watch_max_calls_per_wake}` call(s)/wake; metadata-only log (`discord_youtube_watch`, `discord_youtube_watch_escalation`).
  - **Rollback:** set `"youtube_watch_enabled": false` (or `"youtube_watch_allow_paid_fallback": false`) globally or per channel in `channel_policies` and restart daemon.
- **Associative memory status/search & people-memory lookup/proposals (ALL safe-off by default; hard-denied on public/general/commons rooms):**
  - Global defaults: `associative_status_enabled={cfg.associative_status_enabled}`, `associative_search_enabled={cfg.associative_search_enabled}`, `people_lookup_enabled={cfg.people_lookup_enabled}`, `people_proposals_enabled={cfg.people_proposals_enabled}`.
  - Each tool is gated independently per resident AND per non-public channel (`channel_policies[cid]`); `public`, `general`, `commons`, and `performance` rooms are hard-denied even if a global flag is toggled.
  - Strictly read-only status & deliberate search (`PRAGMA query_only=ON`, zero LTP/retention mutations, zero mode flips, zero diary/letters/cross-resident leaks). People lookup reads ONLY own `people/*.json` with honest `read` vs `told` vs `pending_correction` labels; proposals remain strictly `pending` (stamped `TOLD`, `hallway_indexing=false`) until audited at home.
  - `doorway.jsonl` logs metadata only (zero excerpts, zero raw queries, zero person prose).

## 3. Closed Toolset (`engine='discord_doorway'`)

`{", ".join(tools_sorted)}`
*(If `allow_edit_own` is `false`, `discord_edit_own` is not even mounted.)*

## 4. Proposed Tier-1 Porch Format (`data/shelf/format_discord.example.md`)

Edit and rule on this wording before adopting it as `data/shelf/format_discord.md`. It is **NOT** silently installed.

```markdown
{proposed_fmt}
```

## 5. Sample Wake Context (Invented Messages Only)

```text
{sample_prompt}
```

## 6. Sample Metadata-Only Log (`data/discord/doorway.jsonl`)

```json
{sample_log_lines[0]}
{sample_log_lines[1]}
```

## 7. Decision Outcomes & Five Silences

- `discord_speak` — 1..{cfg.max_speaks_per_wake} short messages as yourself
- `discord_react` — 1..{cfg.max_reactions_per_wake} emoji reactions (complete with or without text)
- `waiting_silence` — other side may have more; no ambient backoff
- `completion_silence` — landed cleanly, nothing owed; no ambient backoff
- `declining_silence` — choosing not to respond (ambient raises backoff; direct is boundary)
- `ignored_silence` — deliberate boundary; activates bell-ringing cooldown
- `system_silence` — harness-only (sleep/cap/error/offline); never logged as resident choice
- `discord_sleep` — resident-chosen sleep within `{cfg.deliberate_sleep_min_hours}h`–`{cfg.deliberate_sleep_max_hours}h`
- `discord_expect_reply` — one-shot person+room flag (`set` / `keep` / `clear` / `nag` burns flag)

## 8. Instant Off Switch

Run:
```powershell
.\\.venv\\Scripts\\python.exe manage.py discord_doorway --entity {resident_slug} disable --actor sofia --reason "pause"
```
This immediately flips `enabled: false`, cancels pending ambient slots and unsent wakes, disconnects the gateway, and logs the admin action with `actor`.

## 9. Open Resident Rulings Checklist (Spec Section 14)

- [ ] Enable doorway for `{resident_slug}`? (yes / no)
- [ ] Bot display name & avatar
- [ ] Edit/approve `data/shelf/format_discord.md`
- [ ] Sofia soft-cap exemption (`{cfg.sofia_exempt_soft_cap}`) & deliberate-sleep exemption (`{cfg.sofia_exempt_deliberate_sleep}`)
- [ ] DM doorway on/off, and with whom
- [ ] `allow_edit_own` on/off (`{cfg.allow_edit_own}`)
- [ ] Proactive knock-first rooms (default: none / off)
- [ ] Hallway/associative summary indexing per room (default: off)
- [ ] Completion silence visible reaction preference
- [ ] Whether `ignored_silence` is ever nameable out loud
- [ ] Retention period & log visibility
"""
