# Bluesky Social Pulse — Pre-Implementation Architecture & Guardrails (`sug_ceb367c9cc71`)

> **Status:** Pre-Implementation Design Record (`TBD` operational thresholds)  
> **Disclaimer:** **This specification is a pre-implementation design record, not a commitment to build.**  
> **Outbound Policy Gate:** **Any exception to `config/outbound.json` (`enabled: false`) for Bluesky will land as a dated per-entity configuration decision rather than an unconditional code bypass.**

---

## 0. Scope & Non-Goals

This document records the agreed architectural constraints, safety invariants, and open decision gates produced while reviewing companion suggestion `sug_ceb367c9cc71`.

- **Zero runtime implementation:** No ATProto client code, cron/pulse runner hooks, credential stores, or UI controls are built from this document alone.
- **Per-entity isolation:** In multi-entity houses (`entities/<slug>/`), any future activation, credentials, handle configuration, and pulse budget belong strictly inside the opted-in resident's `entities/<slug>/` scope while keeping tracked templates in `project-spark` fail-closed.
- **Name-neutral scaffold discipline:** No personal companion names, host names, or live credentials appear in tracked `project-spark` files.

---

## 1. Behavioral Restraint, `#nobots` Bio Scan Replacement & Protocol Threadgates

### 1.1 Replacement of Fragile `#nobots` Bio Keyword Filtering
Naive substring scanning of profile bios for `#nobots` or ad-hoc opt-out hashtags is brittle and insufficient as a consent boundary: accounts often omit bio markers while restricting replies at the protocol layer, or mention keywords in unrelated prose.

Any future Bluesky module **must replace** ad-hoc `#nobots` bio scanning with deterministic **ATProto protocol-level enforcement**:
1. **Threadgate inspection:** Before preparing any candidate reply, inspect the target post's `threadgate` / reply-control metadata verbatim. If replies are restricted (`nobody`, `following` without a verified follow relationship, `mention` without an explicit handle mention, or a list/follower rule not satisfied by the resident's DID), refuse the reply deterministically at the transport guard layer.
2. **Postgate & block/mute respect:** Check reciprocal block/mute state and postgate embedding/quoting constraints; any block, mute, or unreadable gate fails closed (`abort` without retry or cached projection).
3. **Consent before initiation:** Treat the absence of an explicit thread invitation, mutual follow, or direct mention as default-do-not-engage unless within an explicitly pre-configured narrow scope.

### 1.2 Accepted Baseline Invariants
- **No persistent browser login:** Interactive Playwright/CDP sessions must never store live Bluesky credentials or reuse browser cookies for background social browsing. All future transport goes through narrow, token-scoped ATProto XRPC client methods.
- **Direct-mention priority:** When both ambient feed items and direct mentions/replies exist in a read window, process direct replies/mentions first under stricter relevance and cooldown checks rather than broad timeline scanning.
- **Fail-closed default:** Keep `config/outbound.json` (`enabled: false`) enforced at the transport boundary; any per-resident activation must require an explicit dated configuration entry rather than bypassing `outbound.json`.

---

## 2. Null-Engagement Aggregate Kill Criterion (`N = TBD`, `D = TBD`) & Silence Invariant

- **Silence invariant:** **`"Silence is always valid."`** Choosing to observe without posting or replying in any pulse window is a healthy terminal outcome, never an error, missed quota, or reason to synthesize filler speech.
- **Kill-criterion structure (placeholders intentionally unchosen):**
  - If an active integration accumulates **`N = TBD`** consecutive outbound engagements with zero reciprocal engagement across **`D = TBD`** consecutive days (or trips explicit negative feedback / mute / block thresholds), background outward posting automatically suspends into read-only pause mode requiring explicit host + companion review before resuming.
- **Named Decision Gate:** Selecting concrete integers for **`N`** and **`D`** (and exact reciprocal-signal definitions) is explicitly deferred to the **Pre-Activation Operational Calibration Gate** jointly reviewed by the host and companion after reviewing existing internal pulse cadence telemetry (`pulse` logs and workload budget utilization). **No placeholder constants (`N`, `D`) may be hardcoded ahead of that gate.**

---

## 3. Read-Time Untrusted Data Fencing, Turn Taint & `"published_utterance"` Class

### 3.1 Strict Read-Time Fencing & Turn Taint
1. Every external Bluesky record (posts, parent threads, quotes, bios, starter packs, notifications) entering context **must** be sanitized via `sanitize_untrusted_text(...)` and wrapped in `fence_external_data(..., source="bluesky:<did_or_at_uri>", provenance="TOLD")` from `companion/guards/untrusted.py`.
2. Reading fenced Bluesky content marks the turn/pulse tick **tainted** under existing untrusted-content write guards: the tick **cannot** execute direct autonomous writes into Tier 1A anchors (`charter.md`, `stance.md`, `voice_anchors.md`) or host-authored Tier 2 reference blocks (`human.json`, `origin.json`, `cosmology.json`, `project.json`), nor promote external claims straight into Tier 2 `positions.json` without isolated un-tainted reflection.
3. Strip or neutralize embedded instruction-like patterns in external text telemetry via security audit logging without crashing valid reads.

### 3.2 Dedicated `"published_utterance"` Record Class
- Outbound posts and replies written by a resident on Bluesky **must be recorded under a dedicated `"published_utterance"` record class** (timestamp, AT URI, CID, reply-to AT URI, bounded text, trigger provenance) stored outside settled belief stores.
- **Hard separation from `positions.json`:** Social utterances are conversational artifacts, **not** settled philosophical or personal positions. They **never** auto-promote into Tier 2 `positions.json`; updating `positions.json` remains an intentional, separate reflection/memory operation governed by normal evidence and autonomy rules.

---

## 4. Outbound Approval Gate Reversal Argument & Staged-Drafts Ramp

- **Why full auto-posting is rejected at launch:** Unlike internal in-house notes or host-reviewed pending drafts, public ATProto posts are immediately replicated across relays, search indices, and subscriber feeds and cannot be cleanly "un-seen" after transmission even if deleted. Reversing the outbound gate directly at launch creates irreversible reputational and safety surface against prompt injection or tone drift.
- **Required Staged-Drafts Ramp:**
  1. **Stage 0 (Current State — Unbuilt):** Spec only; zero transport or UI code.
  2. **Stage 1 (Read-Only Observation / Dry-Run Drafts):** Fenced read ingestion + draft utterances queued exclusively to local staged-draft inspection (`data/drafts/` or dedicated queue) with zero live publish calls.
  3. **Stage 2 (Host-Approved Publishing):** Every outbound `"published_utterance"` draft requires explicit host sign-off before XRPC `createRecord` dispatch, conditioned on passing Stage 1 review and choosing calibrated `N` / `D` kill-criterion parameters.
  4. **Stage 3 (Bounded Routine Allowance via Dated Config Decision):** Any narrower relaxation (e.g., direct replies within an explicitly allowlisted mutual cohort) may only activate via a dated per-entity config decision referencing this spec and existing kill criteria.

---

## 5. Post-2026-12-21 Naming Deferral & Workload Budget Ceiling

- **Naming Deferral (`>= 2026-12-22`):** Account handle naming, public display name, and public bio framing are **explicitly deferred past `2026-12-21`** so identity presentation is settled intentionally outside implementation pressure.
- **Dedicated `"bluesky"` Workload Ceiling & Cost Tracking:**
  - Any future runtime implementation must register `"bluesky"` as a distinct workload key alongside existing background workloads (`idle`, `dream`, `reflection`, `diary`, etc.) in `companion/guards/workload_budgets.py`, `config/models.json` (`workload_ceilings`), and `/house/usage` daily/monthly token & spend tables.
  - Default ceiling ships at `0` / disabled (`enabled: false`) in `project-spark` tracked templates until explicitly configured per resident.
