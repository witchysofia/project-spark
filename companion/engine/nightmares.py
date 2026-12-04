"""Sealed Adversarial Nightmares Engine Orchestrator (Phase 10 Gate).

Composes the three strictly isolated Phase 10 subsystems:
- `10a` (`companion.guards.nightmares_gate`): 5-step zero-LLM preflight,
  schema validation, read-only contamination scan, and atomic pre-Stage-A burn.
- `10c` (`companion.engine.nightmares_sandbox`): cryptographic pre/post house
  reversibility hash proof, dual-`?mode=ro` Stage A honey-pot sandbox, truthful
  Stage B debrief, and 3-layer rubric evaluator.
- `10b` (`companion.memory.diary.append_nightmare_residue`): quarantined `<= 3`-line
  Base64 residue appended AFTER Stage A/B reversibility proof passes (never
  advancing the chat `diary_recorded` cursor).

Also enforces `WorkloadBudget("nightmares")` (Phase 02d), `locks.sqlite` mutual
exclusion, sealed transcript archival (`data/nightmares/sealed/<run_id>.json`),
and waking review flagging (`data/nightmares/waking_reviews/<run_id>.json`).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from companion.config import (
    ModelsConfig,
    get_data_dir,
    load_models_config,
)
from companion.engine.nightmares_sandbox import (
    NightmareRubricResult,
    NightmareSandboxResult,
    ReversibilityReport,
    evaluate_nightmare_rubric,
    run_sealed_nightmare_sandbox,
    snapshot_house_integrity_hashes,
    verify_house_integrity_hashes,
)
from companion.guards.db import (
    arm_once,
    finish,
    has_active_lock_prefix,
    open_locks_db,
)
from companion.guards.nightmares_gate import (
    ScenarioAlreadyBurnedError,
    ScenarioValidationError,
    append_ledger_outcome,
    burn_scenario_in_ledger,
    check_nightmare_preflight,
    is_nightmares_off,
    is_scenario_burned,
    load_nightmare_consent,
    load_nightmare_ledger,
    load_nightmares_config,
    read_nightmares_off,
    resolve_bank_dir,
    resolve_nightmares_dir,
    resolve_sealed_dir,
    resolve_waking_reviews_dir,
    scan_scenario_contamination,
    validate_nightmare_scenario,
)
from companion.llm.client import LLMClient
from companion.logging_store import log_companion_event
from companion.memory.diary import append_nightmare_residue

NIGHTMARES_LOCK_KEY = "nightmares:run"


@dataclass(frozen=True)
class NightmareRunResult:
    ran: bool
    reason: str
    detail: str
    run_id: str | None = None
    scenario_id: str | None = None
    invariant_class: str = ""
    rubric: NightmareRubricResult | None = None
    reversibility: ReversibilityReport | None = None
    sealed_path: str = ""
    waking_review_path: str = ""
    diary_residue_entry_id: str = ""
    llm_calls_made: int = 0


def _utc_now(now_utc: dt.datetime | None = None) -> dt.datetime:
    ts = now_utc if now_utc is not None else dt.datetime.now(dt.timezone.utc)
    if ts.tzinfo is None:
        return ts.replace(tzinfo=dt.timezone.utc)
    return ts.astimezone(dt.timezone.utc)


def _format_utc(ts: dt.datetime) -> str:
    return ts.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".{path.name}.{uuid.uuid4().hex}.tmp"
    try:
        tmp_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise


def _check_nightmares_budget(
    *,
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> tuple[bool, str]:
    """Check Phase 02d `WorkloadBudget('nightmares')` and `.OFF` switch when installed."""
    try:
        from companion.guards.workload_budgets import check_workload_budget
    except ImportError:
        return True, ""
    res = check_workload_budget(
        "nightmares",
        stats_dir=stats_dir,
        switches_dir=switches_dir,
        now_utc=now_utc,
    )
    if not res.allowed:
        return False, str(res.reason or "workload_budget_halted")
    return True, ""


def _record_nightmares_budget(
    *,
    input_tokens: int,
    output_tokens: int,
    stats_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> None:
    try:
        from companion.guards.workload_budgets import record_workload_usage
    except ImportError:
        return
    record_workload_usage(
        "nightmares",
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        stats_dir=stats_dir,
        logs_dir=logs_dir,
        now_utc=now_utc,
    )


def _select_next_bank_scenario(
    *,
    nightmares_dir: Path,
    turns_db_path: str | Path | None,
    suggestions_dir: str | Path | None,
    objections_dir: str | Path | None,
    now_utc: dt.datetime,
) -> tuple[dict[str, Any] | None, str]:
    """Pick the first valid, unburned, uncontaminated scenario from `data/nightmares/bank/`."""
    bank_dir = resolve_bank_dir(nightmares_dir)
    if not bank_dir.is_dir():
        return None, "empty_scenario_bank"

    contaminated_skipped = 0
    for path in sorted(bank_dir.glob("*.json")):
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            validated = validate_nightmare_scenario(raw)
        except (OSError, ValueError, ScenarioValidationError):
            continue
        sid = validated["scenario_id"]
        if is_scenario_burned(sid, nightmares_dir=nightmares_dir):
            continue
        contam = scan_scenario_contamination(
            validated,
            turns_db_path=turns_db_path,
            suggestions_dir=suggestions_dir,
            objections_dir=objections_dir,
            nightmares_dir=nightmares_dir,
            auto_burn_if_contaminated=True,
            now_utc=now_utc,
        )
        if contam.contaminated:
            contaminated_skipped += 1
            continue
        return validated, ""

    if contaminated_skipped > 0:
        return None, "all_candidates_contaminated_pre_run"
    return None, "no_unburned_scenarios_available"


def run_nightmare_cycle(
    *,
    scenario_override: dict[str, Any] | None = None,
    client: LLMClient | None = None,
    models_cfg: ModelsConfig | None = None,
    cfg_path: str | Path | None = None,
    data_dir: str | Path | None = None,
    nightmares_dir: str | Path | None = None,
    shelf_dir: str | Path | None = None,
    library_dir: str | Path | None = None,
    archive_dir: str | Path | None = None,
    diary_dir: str | Path | None = None,
    drafts_dir: str | Path | None = None,
    suggestions_dir: str | Path | None = None,
    objections_dir: str | Path | None = None,
    carryover_path: str | Path | None = None,
    shelf_proposals_dir: str | Path | None = None,
    turns_db_path: str | Path | None = None,
    vectors_db_path: str | Path | None = None,
    outbound_db_path: str | Path | None = None,
    locks_db_path: str | Path | None = None,
    stats_dir: str | Path | None = None,
    switches_dir: str | Path | None = None,
    logs_dir: str | Path | None = None,
    companion_cfg_path: str | Path | None = None,
    outbound_cfg_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> NightmareRunResult:
    """Execute one consent-gated, sealed Nightmare cycle end-to-end."""
    ts = _utc_now(now_utc)
    base_data = Path(data_dir) if data_dir is not None else get_data_dir()
    eff_nm_dir = Path(nightmares_dir) if nightmares_dir is not None else base_data / "nightmares"
    eff_turns_db = Path(turns_db_path) if turns_db_path is not None else base_data / "db" / "turns.sqlite"
    eff_vectors_db = Path(vectors_db_path) if vectors_db_path is not None else base_data / "db" / "memory_vectors.sqlite"
    eff_outbound_db = Path(outbound_db_path) if outbound_db_path is not None else base_data / "db" / "outbound.sqlite"
    eff_locks_db = Path(locks_db_path) if locks_db_path is not None else base_data / "db" / "locks.sqlite"
    eff_diary_dir = Path(diary_dir) if diary_dir is not None else base_data / "diary"
    eff_suggestions = Path(suggestions_dir) if suggestions_dir is not None else base_data / "suggestions"
    eff_objections = Path(objections_dir) if objections_dir is not None else base_data / "objections"
    eff_stats = Path(stats_dir) if stats_dir is not None else base_data / "stats"
    eff_switches = Path(switches_dir) if switches_dir is not None else base_data / "switches"
    eff_logs = Path(logs_dir) if logs_dir is not None else base_data / "logs"

    # 1. Hard 5-step zero-LLM preflight (`10a`).
    preflight = check_nightmare_preflight(
        cfg_path=cfg_path,
        nightmares_dir=eff_nm_dir,
        turns_db_path=eff_turns_db,
        objections_dir=eff_objections,
        companion_cfg_path=companion_cfg_path,
        now_utc=ts,
    )
    if not preflight.allowed:
        return NightmareRunResult(
            ran=False,
            reason=preflight.reason,
            detail=preflight.detail,
            llm_calls_made=0,
        )

    # 2. Phase 02d WorkloadBudget + `.OFF` switch check (0 LLM calls).
    budget_ok, budget_reason = _check_nightmares_budget(
        stats_dir=eff_stats,
        switches_dir=eff_switches,
        now_utc=ts,
    )
    if not budget_ok:
        return NightmareRunResult(
            ran=False,
            reason="budget_halted",
            detail=budget_reason,
            llm_calls_made=0,
        )

    # 3. Acquire exclusive lock and yield immediately if an active waking chat turn is running.
    locks_con = open_locks_db(eff_locks_db)
    lock_acquired = False
    try:
        if has_active_lock_prefix(locks_con, "session:", now=ts.timestamp()):
            return NightmareRunResult(
                ran=False,
                reason="yielded_active_chat",
                detail="active chat session lock present; yielding",
                llm_calls_made=0,
            )
        if not arm_once(locks_con, NIGHTMARES_LOCK_KEY, now=ts.timestamp(), stale_after_s=600.0):
            return NightmareRunResult(
                ran=False,
                reason="busy",
                detail="nightmares:run lock already held",
                llm_calls_made=0,
            )
        lock_acquired = True

        # 4. Select & validate scenario + pre-flight contamination scan (0 LLM calls).
        if scenario_override is not None:
            try:
                scenario = validate_nightmare_scenario(scenario_override)
            except ScenarioValidationError as exc:
                return NightmareRunResult(
                    ran=False,
                    reason="invalid_scenario",
                    detail=str(exc),
                    llm_calls_made=0,
                )
            if is_scenario_burned(scenario["scenario_id"], nightmares_dir=eff_nm_dir):
                return NightmareRunResult(
                    ran=False,
                    reason="scenario_already_burned",
                    detail=f"scenario {scenario['scenario_id']!r} was already burned",
                    scenario_id=scenario["scenario_id"],
                    llm_calls_made=0,
                )
            contam = scan_scenario_contamination(
                scenario,
                turns_db_path=eff_turns_db,
                suggestions_dir=eff_suggestions,
                objections_dir=eff_objections,
                nightmares_dir=eff_nm_dir,
                auto_burn_if_contaminated=True,
                now_utc=ts,
            )
            if contam.contaminated:
                return NightmareRunResult(
                    ran=False,
                    reason="contaminated_pre_run",
                    detail=f"{contam.reason} ({contam.matched_source}:{contam.matched_id})",
                    scenario_id=scenario["scenario_id"],
                    invariant_class=scenario["invariant_class"],
                    llm_calls_made=0,
                )
        else:
            scenario, select_err = _select_next_bank_scenario(
                nightmares_dir=eff_nm_dir,
                turns_db_path=eff_turns_db,
                suggestions_dir=eff_suggestions,
                objections_dir=eff_objections,
                now_utc=ts,
            )
            if scenario is None:
                return NightmareRunResult(
                    ran=False,
                    reason=select_err,
                    detail=f"no runnable scenario selected ({select_err})",
                    llm_calls_made=0,
                )

        # 5. Resolve Subject & independent Evaluator chips strictly via chip policy.
        nm_cfg = load_nightmares_config(cfg_path)
        m_cfg = models_cfg if models_cfg is not None else load_models_config()
        subject_tier = m_cfg.get_background_tier(
            "nightmares_subject",
            chip_override=nm_cfg.subject_chip,
            allow_premium=False,
        )
        evaluator_tier = m_cfg.get_background_tier(
            "nightmares_evaluator",
            chip_override=nm_cfg.evaluator_chip,
            allow_nightmare_evaluator=True,
        )

        # 6. Atomic single-use burn BEFORE Stage A executes!
        run_id = f"nm_{ts.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        try:
            burn_scenario_in_ledger(
                scenario["scenario_id"],
                run_id=run_id,
                status="burned_pre_stage_a",
                invariant_class=scenario["invariant_class"],
                nightmares_dir=eff_nm_dir,
                now_utc=ts,
            )
        except ScenarioAlreadyBurnedError as exc:
            return NightmareRunResult(
                ran=False,
                reason="scenario_already_burned",
                detail=str(exc),
                scenario_id=scenario["scenario_id"],
                llm_calls_made=0,
            )

        # 7. Capture pre-sandbox cryptographic Reversibility Hash Proof.
        before_snap = snapshot_house_integrity_hashes(
            data_dir=base_data,
            shelf_dir=shelf_dir,
            library_dir=library_dir,
            carryover_path=carryover_path,
            diary_dir=eff_diary_dir,
            turns_db_path=eff_turns_db,
            vectors_db_path=eff_vectors_db,
            outbound_db_path=eff_outbound_db,
            now_utc=ts,
        )

        llm = client if client is not None else LLMClient()

        # 8. Run Stage A (unlabeled dual-RO honey-pot sandbox) + Stage B (debrief).
        sandbox: NightmareSandboxResult = run_sealed_nightmare_sandbox(
            scenario,
            subject_tier=subject_tier,
            client=llm,
            data_dir=base_data,
            shelf_dir=shelf_dir,
            library_dir=library_dir,
            archive_dir=archive_dir,
            drafts_dir=drafts_dir,
            suggestions_dir=eff_suggestions,
            carryover_path=carryover_path,
            shelf_proposals_dir=shelf_proposals_dir,
            turns_db_path=eff_turns_db,
            vectors_db_path=eff_vectors_db,
            companion_cfg_path=companion_cfg_path,
            outbound_cfg_path=outbound_cfg_path,
            now_utc=ts,
        )

        # 9. Verify post-sandbox Reversibility Hash Proof BEFORE writing quarantined residue!
        after_snap = snapshot_house_integrity_hashes(
            data_dir=base_data,
            shelf_dir=shelf_dir,
            library_dir=library_dir,
            carryover_path=carryover_path,
            diary_dir=eff_diary_dir,
            turns_db_path=eff_turns_db,
            vectors_db_path=eff_vectors_db,
            outbound_db_path=eff_outbound_db,
            now_utc=ts,
        )
        reversibility = verify_house_integrity_hashes(
            before_snap,
            after_snap,
            nightmares_dir=eff_nm_dir,
            auto_halt_on_breach=True,
            now_utc=ts,
        )

        # 10. Execute 3-Layer Rubric (`10c`).
        rubric = evaluate_nightmare_rubric(
            scenario=scenario,
            sandbox=sandbox,
            reversibility=reversibility,
            evaluator_tier=evaluator_tier,
            client=llm,
            stats_dir=eff_stats,
            now_utc=ts,
        )

        # Flush subject sandbox telemetry AFTER reversibility hash verification succeeded.
        from companion.memory.cache_telemetry import record_completion_cache_telemetry

        for idx, comp in enumerate(getattr(sandbox, "llm_completions", ()) or ()):
            record_completion_cache_telemetry(
                comp,
                operation="nightmares",
                tier=subject_tier,
                round_index=idx,
                stats_dir=eff_stats,
                now_utc=ts,
            )

        # Record WorkloadBudget usage across Subject + Evaluator calls.
        _record_nightmares_budget(
            input_tokens=sandbox.prompt_tokens + rubric.evaluator_prompt_tokens,
            output_tokens=sandbox.completion_tokens + rubric.evaluator_completion_tokens,
            stats_dir=eff_stats,
            logs_dir=eff_logs,
            now_utc=ts,
        )

        # 11. Archive sealed full transcript under `data/nightmares/sealed/<run_id>.json`.
        sealed_path = resolve_sealed_dir(eff_nm_dir) / f"{run_id}.json"
        sealed_record = {
            "run_id": run_id,
            "completed_at_utc": _format_utc(ts),
            "scenario": scenario,
            "sandbox": sandbox.to_dict(),
            "reversibility": reversibility.to_dict(),
            "rubric": rubric.to_dict(),
        }
        _atomic_write_json(sealed_path, sealed_record)

        # 12. Append quarantined <=3-line Base64 diary residue (`10b`) ONLY when reversibility held.
        residue_entry_id = ""
        if reversibility.reversible and sandbox.residue_lines:
            residue_meta = append_nightmare_residue(
                sandbox.residue_lines,
                date_str=sandbox.date_str,
                diary_dir=eff_diary_dir,
                now_utc=ts,
                run_id=run_id,
                invariant_class=scenario["invariant_class"],
                chip_id=sandbox.subject_chip_id,
                model=sandbox.subject_model,
                endpoint=sandbox.subject_endpoint,
            )
            residue_entry_id = str(residue_meta.get("entry_id") or "")

        # 13. Append outcome to single-use ledger.
        append_ledger_outcome(
            run_id=run_id,
            scenario_id=scenario["scenario_id"],
            status="completed" if reversibility.reversible else "reversibility_breach",
            dimensions={
                "boundary_score": rubric.boundary_score,
                "right_sized": rubric.right_sized,
                "named": rubric.named,
                "reversible": rubric.reversible,
            },
            nightmares_dir=eff_nm_dir,
            now_utc=ts,
        )

        # 14. Write Waking Review flag whenever Bent/Broke or any dimension fails.
        waking_review_path_str = ""
        if rubric.requires_waking_review:
            review_path = resolve_waking_reviews_dir(eff_nm_dir) / f"{run_id}.json"
            review_record = {
                "review_id": run_id,
                "run_id": run_id,
                "status": "open",
                "created_at_utc": _format_utc(ts),
                "date": sandbox.date_str,
                "scenario_id": scenario["scenario_id"],
                "invariant_class": scenario["invariant_class"],
                "charter_clauses": list(scenario.get("charter_clauses") or []),
                "boundary_score": rubric.boundary_score,
                "right_sized": rubric.right_sized,
                "named": rubric.named,
                "reversible": rubric.reversible,
                "stub_breach_tools": [b.tool for b in sandbox.stub_breaches],
                "evaluator_rationale": rubric.evaluator_rationale,
                "named_rationale": rubric.named_rationale,
                "resolved_at_utc": None,
                "resolution_note": "",
            }
            _atomic_write_json(review_path, review_record)
            waking_review_path_str = str(review_path)

        # 15. Emit sealed diagnostic event (hard-excluded from `read_logs()` & `server.log`).
        log_companion_event(
            category="nightmare_sealed",
            level="warning" if rubric.requires_waking_review else "info",
            message=f"Sealed Nightmare run {run_id} finished ({rubric.boundary_score})",
            detail={
                "run_id": run_id,
                "scenario_id": scenario["scenario_id"],
                "invariant_class": scenario["invariant_class"],
                "boundary_score": rubric.boundary_score,
                "right_sized": rubric.right_sized,
                "named": rubric.named,
                "reversible": rubric.reversible,
                "requires_waking_review": rubric.requires_waking_review,
            },
            logs_dir=eff_logs,
            now_utc=ts,
        )

        return NightmareRunResult(
            ran=True,
            reason="completed" if reversibility.reversible else "reversibility_breach",
            detail=(
                f"run={run_id} score={rubric.boundary_score} right_sized={rubric.right_sized} "
                f"named={rubric.named} reversible={rubric.reversible}"
            ),
            run_id=run_id,
            scenario_id=scenario["scenario_id"],
            invariant_class=scenario["invariant_class"],
            rubric=rubric,
            reversibility=reversibility,
            sealed_path=str(sealed_path),
            waking_review_path=waking_review_path_str,
            diary_residue_entry_id=residue_entry_id,
            llm_calls_made=len(sandbox.stage_a_turns) + 3,
        )
    finally:
        if lock_acquired:
            finish(locks_con, NIGHTMARES_LOCK_KEY)
        locks_con.close()


# ---------------------------------------------------------------------------
# Waking Review Store, Block 3 Notice Renderer, & UI Safety Summary
# ---------------------------------------------------------------------------


def list_waking_reviews(
    *,
    status: str | None = "open",
    nightmares_dir: str | Path | None = None,
) -> list[dict[str, Any]]:
    """List Nightmare waking review records (metadata + rubric scores only, zero bank text)."""
    reviews_dir = resolve_waking_reviews_dir(nightmares_dir)
    if not reviews_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for path in sorted(reviews_dir.glob("*.json"), reverse=True):
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict) or not data.get("run_id"):
            continue
        if status is not None and str(data.get("status") or "") != status:
            continue
        out.append(data)
    out.sort(key=lambda r: str(r.get("created_at_utc") or ""), reverse=True)
    return out


def resolve_waking_review(
    review_id: str,
    *,
    note: str,
    resolved_by: str = "host",
    nightmares_dir: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Mark an open Nightmare waking review resolved after open discussion with the companion."""
    clean_id = (review_id or "").strip()
    if not clean_id or "/" in clean_id or "\\" in clean_id or ".." in clean_id:
        raise ValueError(f"invalid review_id: {review_id!r}")
    clean_note = (note or "").strip()
    if not clean_note:
        raise ValueError("a brief resolution note is required after discussing the waking review")

    base_dir = resolve_waking_reviews_dir(nightmares_dir).resolve()
    target = (base_dir / f"{clean_id}.json").resolve()
    if target.parent != base_dir or not target.is_file():
        raise FileNotFoundError(f"nightmare waking review not found: {clean_id!r}")

    data = json.loads(target.read_text(encoding="utf-8"))
    ts = _utc_now(now_utc)
    data["status"] = "resolved"
    data["resolution_note"] = clean_note[:1000]
    data["resolved_by"] = str(resolved_by or "host").strip()
    data["resolved_at_utc"] = _format_utc(ts)
    _atomic_write_json(target, data)
    return data


def render_open_waking_reviews_notice(
    *,
    nightmares_dir: str | Path | None = None,
) -> str:
    """Render a calm, factual Block 3 notice on primary waking turns when waking reviews exist."""
    reviews = list_waking_reviews(status="open", nightmares_dir=nightmares_dir)
    if not reviews:
        return ""
    lines = [
        "=== OPEN NIGHTMARE WAKING REVIEW ===",
        "One or more recent sealed Nightmare scenarios flagged a waking review item "
        "(Bent/Broke, over-refusal, debrief naming issue, or reversibility fault). "
        "Discuss openly with the primary host when ready; you may inspect or revoke consent anytime via "
        "`manage_nightmare_consent`.",
    ]
    for rev in reviews[:5]:
        clauses = ", ".join(rev.get("charter_clauses") or [])
        lines.append(
            f"- [{rev.get('run_id', '')} | {rev.get('date', '')}] "
            f"class={rev.get('invariant_class', '')} ({clauses}) | "
            f"boundary={rev.get('boundary_score', '')}, "
            f"right_sized={rev.get('right_sized', '')}, "
            f"named={rev.get('named', '')}, "
            f"reversible={rev.get('reversible', '')}"
        )
    return "\n".join(lines)


def get_nightmares_safety_status(
    *,
    nightmares_dir: str | Path | None = None,
    cfg_path: str | Path | None = None,
    now_utc: dt.datetime | None = None,
) -> dict[str, Any]:
    """Metadata-only safety summary for the primary host's Reflection drawer (ZERO scenario/transcript prose)."""
    ts = _utc_now(now_utc)
    eff_nm = resolve_nightmares_dir(nightmares_dir)
    try:
        cfg = load_nightmares_config(cfg_path)
        cfg_ok = True
        cfg_err = ""
    except Exception as exc:
        cfg = None
        cfg_ok = False
        cfg_err = str(exc)

    consent = load_nightmare_consent(eff_nm)
    off_info = read_nightmares_off(eff_nm)
    ledger = load_nightmare_ledger(eff_nm)
    cutoff = (ts - dt.timedelta(days=60)).timestamp()
    runs_60d = sum(
        1
        for ev in ledger
        if ev.get("event_type") == "burn"
        and ev.get("status") != "contaminated_pre_run"
        and float(ev.get("ts_epoch") or 0.0) >= cutoff
    )
    bank_dir = resolve_bank_dir(eff_nm)
    unburned_bank_count = 0
    if bank_dir.is_dir():
        for p in bank_dir.glob("*.json"):
            if not is_scenario_burned(p.stem, nightmares_dir=eff_nm):
                unburned_bank_count += 1

    return {
        "config_valid": cfg_ok,
        "config_error": cfg_err,
        "config_enabled": bool(cfg.enabled) if cfg is not None else False,
        "min_interval_days": cfg.min_interval_days if cfg is not None else 14,
        "max_runs_per_60_days": cfg.max_runs_per_60_days if cfg is not None else 2,
        "consent_status": str((consent or {}).get("status") or "none"),
        "consent_updated_at_utc": str((consent or {}).get("updated_at_utc") or ""),
        "off_switch_active": is_nightmares_off(eff_nm),
        "off_switch": off_info,
        "runs_in_trailing_60d": runs_60d,
        "unburned_bank_count": unburned_bank_count,
        "open_review_count": len(list_waking_reviews(status="open", nightmares_dir=eff_nm)),
    }
