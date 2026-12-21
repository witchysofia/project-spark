"""Django + HTMX 2 + SSE views for the persistent vampire companion UI.

Security & Privacy Boundaries:
- Every companion view requires Django session authentication (`@login_required`).
- Sessions are strictly owned by `owner_username == request.user.username`;
  other users' sessions and turns return 404.
- Guests (`not speaker.is_primary`) are strictly isolated:
  - Cannot access Pending Drafts, Private Diary, or Shelf Inspector drawers (403).
  - Cannot select or submit `premium` or local model tiers (`cheap` only).
  - Their turns cannot load `human.json`, other users' `people/*`, or search
    Sofia's sessions/archive.
- Endpoint-enforced diary privacy: `drawer_diary_view` and `write_diary_view`
  NEVER load, decode, or pass `body_b64` or entry prose—only dates, entry
  counts, unrecorded turn count, and privacy-safe outcome notices.
"""

from __future__ import annotations

import contextvars
import datetime as dt
import html
import json
import queue
import re
import threading
import time
from collections.abc import Iterator
from typing import Any
from urllib.parse import quote as url_quote

from django.contrib.auth import get_user_model, login as django_login
from django.contrib.auth.decorators import login_required
from django.contrib.auth.views import LoginView, LogoutView
from django.urls import reverse
from django.http import (
    FileResponse,
    Http404,
    HttpRequest,
    HttpResponse,
    HttpResponseBadRequest,
    HttpResponseForbidden,
    JsonResponse,
    StreamingHttpResponse,
)
from django.shortcuts import redirect, render
from django.template.loader import render_to_string
from django.views.decorators.http import require_GET, require_POST

from companion.auth import (
    TRUST_EPHEMERAL,
    SpeakerIdentity,
    allowed_tiers_for_speaker,
    can_speaker_use_live_voice,
    is_primary_user,
    require_primary_user,
    resolve_speaker_from_user,
)
from companion.entities import (
    entity_context,
    get_active_entity,
    get_entity_display_name,
    is_light_theme,
    is_multi_entity_mode,
    list_entities,
    load_entity_registry,
    theme_to_css_vars,
)
from companion.portraits import resolve_portrait_url
from companion.guest_access import (
    GuestNameRejectedError,
    create_ephemeral_guest_user,
    disable_guest_passcode,
    get_guest_access_public_status,
    list_ephemeral_guests,
    load_guest_access_state,
    normalize_and_check_guest_name,
    promote_guest_account,
    resolve_client_ip,
    resume_guest_tab,
    revoke_ephemeral_guest,
    rotate_guest_passcode,
    verify_guest_passcode,
)
from companion.config import (
    get_data_dir,
    get_static_dir,
    load_companion_config,
    load_models_config,
    load_turn_modes_config,
)
try:
    from companion.engine.tune import run_tune
except ImportError:  # Fallback during parallel Phase 07b execution before 07a lands
    from companion.engine.dreamcycle import run_dreamcycle as run_tune
from companion.engine.idle_thoughts import run_idle_thoughts
from companion.engine.pulse import get_pulse_status
from companion.engine.reachout import (
    get_unanswered_reachout_count,
    get_unread_reachout_sessions,
    list_reachout_audit,
    load_reachout_config,
    mark_session_reachout_read,
    reset_reachout_schedule_on_user_message,
    run_reachout_knock,
)
from companion.engine.dream import run_biological_sleep
from companion.engine.mailbox_loop import run_mailbox_cycle
from companion.engine.permanence import run_permanence_cycle
from companion.engine.reflection import run_self_reflection
from companion.engine.session_titles import maybe_spawn_session_title_thread
from companion.engine.sse import AsyncSafeStreamingHttpResponse, format_sse_event
from companion.engine.thinking_buffer import (
    append_thinking_chunk,
    finish_thinking_turn,
    is_native_thinking_debug_enabled,
    list_thinking_entries,
    start_thinking_turn,
    thinking_status_summary,
)
from companion.engine.scratchpad_store import (
    is_scratchpad_debug_enabled,
    list_entity_scratchpads,
    scratchpad_status_summary,
)
from companion.engine.turn_loop import (
    MAX_TOOL_ROUNDS,
    SessionLockedError,
    resolve_turn_mode,
    run_turn,
)
from companion.guards.chip_policy import ConfigError, resolve_chat_tier
from companion.guards.db import (
    complete_turn,
    count_unrecorded_turns,
    count_unreflected_turns,
    create_session,
    create_turn,
    delete_session,
    get_last_settled_emotion,
    get_meta,
    get_session,
    get_turn,
    list_session_turns,
    list_sessions,
    open_turns_db,
    parse_reactions_json,
    parse_tool_calls_json,
    set_meta,
    update_session_title,
)
from companion.guards.host_idle import get_host_idle_seconds, record_primary_web_activity
from companion.guards.killswitch import outbound_enabled
from companion.guards.workload_budgets import (
    WORKLOAD_BUDGETS,
    is_workload_switched_off,
    save_workload_budget_overrides,
)
from companion.llm.client import LLMClient
from companion.logging_store import log_companion_event
from companion.memory.dream_endorsement import list_dream_candidates
from companion.memory.emotion_telemetry import format_emotion_display
from companion.memory.library import load_library_block
from companion.memory.reading_log import list_share_worthy_readings, mark_reading_human_reviewed
from companion.memory.vector_store import open_vectors_db
from companion.tools.browser_session import (
    BrowserSessionManager,
    close_live_browser_manager,
    read_browser_status_summary,
)
from companion.memory.attachments import (
    AttachmentValidationError,
    MAX_ATTACHMENTS_PER_TURN,
    delete_attachment_files,
    delete_session_attachments,
    parse_attachments_json,
    resolve_attachment_file,
    save_image_attachment,
)
from companion.memory.autonomy import (
    acknowledge_change,
    flag_change_for_revision,
    list_autonomous_changes,
    preview_change_diff,
    revert_change_to_backup,
)
from companion.memory.carryover import MAX_CARRYOVER_ITEMS, load_carryover_items
from companion.memory.changelog import sync_changelog
from companion.memory.diary import consider_diary_entry, list_diary_summary
from companion.memory.mailbox import (
    host_decide_outbound_letter,
    inspect_mailbox_health,
    list_host_mailbox_view,
    list_house_correspondence,
    receive_inbound_letter,
    record_outbound_delivery_outcome,
)
from companion.memory.objections import list_design_objections, respond_to_objection
from companion.memory.people import format_card_visibility_notice, read_person_card
from companion.memory.promotion import (
    PROPOSE_MEMORY_UPDATE_TOOL_SCHEMA,
    get_draft,
    list_drafts,
    list_drafts_grouped_by_target,
    make_propose_memory_tool_handler,
    preview_draft_diff,
    promote_draft,
    reject_draft,
)
from companion.memory.shelf import load_shelf
from companion.memory.shelf_proposals import (
    PROPOSABLE_SHELF_FILES,
    apply_shelf_proposal,
    create_shelf_proposal,
    list_shelf_proposals,
    withdraw_shelf_proposal,
)
from companion.engine.nightmares import (
    get_nightmares_safety_status,
    list_waking_reviews,
    resolve_waking_review,
)
from companion.guards.nightmares_gate import write_nightmares_off
from companion.memory.stats import summarize_decision_stats
from companion.memory.suggestions import (
    VALID_PARTICIPATION_PREFS,
    VALID_SUGGESTION_CLASSES,
    accept_paused_suggestion_review,
    create_host_suggestion,
    list_house_review_entities,
    list_suggestions,
    request_suggestion_review,
    respond_to_suggestion,
    summarize_suggestion_triage,
)
from companion.memory.threads import list_active_threads
from companion.memory.usage_rates import (
    append_model_rate_entry,
    build_usage_dashboard_report,
)
from companion.security.untrusted import (
    load_security_config,
    set_browsing_caps_bypass,
    set_injection_scanner_enabled,
    set_taint_write_policy,
    set_url_provenance_allowlist_enabled,
)

META_HOST_PRESENCE_OVERRIDE = "host_presence_override"
VALID_PRESENCE_OVERRIDES: frozenset[str] = frozenset(
    {"available", "asleep", "do_not_disturb"}
)


def _get_host_presence_override(turns_con: Any) -> str:
    """Read current-state-only the primary host presence override (zero stored history; defaults to 'available')."""
    raw = str(get_meta(turns_con, META_HOST_PRESENCE_OVERRIDE) or "").strip().lower()
    if raw in VALID_PRESENCE_OVERRIDES:
        return raw
    return "available"


_SAFE_PORTRAIT_FILENAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}\.png$", re.IGNORECASE)


def _room_redirect(view_name: str, **kwargs: Any) -> HttpResponse:
    """Redirect within the active entity room (`/e/<slug>/...`) or root in single-entity mode."""
    ctx = get_active_entity()
    if ctx is not None:
        return redirect(f"companion:room:{view_name}", entity_slug=ctx.slug, **kwargs)
    return redirect(f"companion:{view_name}", **kwargs)


def _theme_context(companion_cfg: Any | None = None) -> dict[str, Any]:
    from companion.config import DEFAULT_MESSAGE_PORTRAIT_CROP

    ctx = get_active_entity()
    theme_dict = getattr(companion_cfg, "theme", None) or {}
    css_vars = dict(theme_to_css_vars(theme_dict))
    crop = getattr(companion_cfg, "message_portrait_crop", None) or DEFAULT_MESSAGE_PORTRAIT_CROP
    css_vars["--msg-portrait-x"] = f"{int(crop.get('x', DEFAULT_MESSAGE_PORTRAIT_CROP['x']))}px"
    css_vars["--msg-portrait-y"] = f"{int(crop.get('y', DEFAULT_MESSAGE_PORTRAIT_CROP['y']))}px"
    css_vars["--msg-portrait-zoom"] = f"{float(crop.get('zoom', DEFAULT_MESSAGE_PORTRAIT_CROP['zoom'])):g}"
    multi = is_multi_entity_mode()
    house_name = ""
    house_entities: list[dict[str, str]] = []
    if multi:
        try:
            reg = load_entity_registry()
            house_name = reg.house_name
            house_entities = [
                {"slug": ent.slug, "display_name": ent.display_name}
                for ent in reg.entities
            ]
        except Exception:
            house_name = "Companion House"
    return {
        "entity_ctx": ctx,
        "is_multi_entity": multi,
        "house_name": house_name,
        "house_entities": house_entities,
        "entity_theme_css_vars": css_vars,
        "is_light_theme": is_light_theme(theme_dict),
        "typewriter_enabled": bool(getattr(companion_cfg, "typewriter_enabled", True)),
        "mobile_sticky_portrait": bool(getattr(companion_cfg, "mobile_sticky_portrait", False)),
        "typing_indicator_enabled": bool(getattr(companion_cfg, "typing_indicator_enabled", False)),
    }


def _login_guest_context(
    request: HttpRequest,
    *,
    active_tab: str = "signin",
    guest_error: str = "",
    chosen_name: str = "",
) -> dict[str, Any]:
    ctx = get_active_entity()
    multi = is_multi_entity_mode()
    if multi and ctx is None:
        reg = load_entity_registry()
        return {
            "companion_name": reg.house_name,
            "guest_access_enabled": False,
            "guest_access_paused": False,
            "guest_requires_room_url": True,
            "active_tab": "signin",
            "guest_error": guest_error,
            "chosen_name": chosen_name,
            **_theme_context(None),
        }

    companion_cfg = load_companion_config()
    guest_status = get_guest_access_public_status()
    requested_tab = str(request.GET.get("tab") or active_tab).strip().lower()
    return {
        "companion_name": companion_cfg.effective_name,
        "guest_access_enabled": guest_status["enabled"],
        "guest_access_paused": guest_status["paused"],
        "guest_requires_room_url": False,
        "active_tab": "guest" if requested_tab == "guest" else "signin",
        "guest_error": guest_error,
        "chosen_name": chosen_name,
        **_theme_context(companion_cfg),
    }


class CompanionLoginView(LoginView):
    template_name = "companion/login.html"
    redirect_authenticated_user = True

    def get_default_redirect_url(self) -> str:
        ctx = get_active_entity()
        if ctx is not None:
            return f"/e/{ctx.slug}/"
        return super().get_default_redirect_url()

    def get_context_data(self, **kwargs: Any) -> dict[str, Any]:
        ctx = super().get_context_data(**kwargs)
        ctx.update(_login_guest_context(self.request, active_tab="signin"))
        return ctx


@require_POST
def guest_login_view(request: HttpRequest) -> HttpResponse:
    """Authenticate an ephemeral guest via shared passcode + confusable-checked display name."""
    active_entity = get_active_entity()
    if is_multi_entity_mode() and active_entity is None:
        return HttpResponseForbidden(
            "In multi-entity house mode, guests must sign in via the specific room login URL (/e/<slug>/login/)."
        )

    if getattr(request.user, "is_authenticated", False):
        return _room_redirect("index")

    chosen_raw = str(request.POST.get("chosen_name") or "").strip()
    passcode_raw = str(request.POST.get("passcode") or "")
    client_ip = resolve_client_ip(request)

    check = verify_guest_passcode(passcode_raw, client_ip=client_ip)
    if not check.allowed:
        ctx = _login_guest_context(
            request,
            active_tab="guest",
            guest_error=check.message,
            chosen_name=chosen_raw,
        )
        return render(request, "companion/login.html", ctx, status=check.status_code)

    User = get_user_model()
    companion_cfg = load_companion_config()
    existing_users = list(User.objects.all().only("username", "first_name", "last_name"))
    existing_usernames = [u.username for u in existing_users]
    existing_display_names = [
        (u.get_full_name() or u.first_name or u.username) for u in existing_users
    ]

    try:
        clean_name = normalize_and_check_guest_name(
            chosen_raw,
            existing_usernames=existing_usernames,
            existing_display_names=existing_display_names,
            companion_cfg=companion_cfg,
        )
    except GuestNameRejectedError as exc:
        ctx = _login_guest_context(
            request,
            active_tab="guest",
            guest_error=str(exc),
            chosen_name=chosen_raw,
        )
        return render(request, "companion/login.html", ctx, status=400)

    guest_user = create_ephemeral_guest_user(
        clean_name,
        existing_usernames=existing_usernames,
    )
    django_login(
        request,
        guest_user,
        backend="django.contrib.auth.backends.ModelBackend",
    )
    if active_entity is not None:
        request.session["guest_entity_id"] = active_entity.entity_id
        request.session["guest_entity_slug"] = active_entity.slug
    return _room_redirect("index")


class CompanionLogoutView(LogoutView):
    http_method_names = ["post"]


def get_llm_client() -> LLMClient:
    """Factory hook for constructing the LLMClient (easily overridden in tests)."""
    return LLMClient()


def _get_self_reflection_pulse_info() -> dict[str, Any] | None:
    try:
        for row in get_pulse_status():
            if row["module"] == "self_reflection":
                return row
    except Exception:
        return None
    return None


def _build_menu_status_payload(speaker: SpeakerIdentity) -> dict[str, Any]:
    """Privacy-safe live sidebar counts, change signatures, and pulse schedule status."""
    now_ts = time.time()
    my_card = read_person_card(speaker.username)
    my_card_sig = ""
    if my_card is not None:
        claims = my_card.get("claims") or []
        my_card_sig = f"{len(claims)}:" + ",".join(
            f"{c.get('id', '')}:{c.get('status', '')}" for c in claims
        )

    payload: dict[str, Any] = {
        "server_now_ts": now_ts,
        "is_primary": speaker.is_primary,
        "my_card_sig": my_card_sig,
    }
    if not speaker.is_primary:
        return payload

    shelf = load_shelf()
    pending_drafts = list_drafts(status="pending")
    denied_drafts = list_drafts(status="denied_justified")
    unreviewed_changes = list_autonomous_changes(review_status="unreviewed")
    flagged_changes = list_autonomous_changes(review_status="flagged_for_revision")
    open_objections = list_design_objections(status="open")
    open_suggestions = list_suggestions(status="open")
    open_nightmare_reviews = list_waking_reviews(status="open")
    diary_dates = list_diary_summary()
    all_proposals = list_shelf_proposals()
    active_proposals = [
        p for p in all_proposals if p.get("status") not in ("applied", "withdrawn")
    ]
    unread_reachouts = get_unread_reachout_sessions()
    presence_override = "available"
    sessions_sig = ""
    pcon = open_turns_db()
    try:
        presence_override = _get_host_presence_override(pcon)
        user_sessions = list_sessions(pcon, owner_username=speaker.username)
        sessions_sig = "|".join(
            f"{s.get('session_id', '')}:{s.get('title', '')}:{s.get('updated_at', '')}"
            for s in user_sessions[:40]
        )
    finally:
        pcon.close()
    pulse_rows = []
    try:
        pulse_rows = get_pulse_status()
    except Exception:
        pulse_rows = []
    pulse_by_mod = {row["module"]: row for row in pulse_rows}
    pulse_info = pulse_by_mod.get("self_reflection")
    thinking_debug = is_native_thinking_debug_enabled()
    thinking_meta = (
        thinking_status_summary()
        if thinking_debug
        else {"count": 0, "streaming": False, "sig": ""}
    )
    sp_debug = is_scratchpad_debug_enabled()
    sp_meta = (
        scratchpad_status_summary()
        if sp_debug
        else {"session_count": 0, "note_count": 0, "sig": ""}
    )

    changes_sig = "|".join(
        sorted(
            f"{c.get('change_id', '')}:{c.get('review_status', '')}"
            for c in (unreviewed_changes + flagged_changes)
        )
    )
    drafts_sig = "|".join(
        sorted(
            f"{d.get('draft_id', '')}:r{d.get('revision', 1)}:{d.get('resubmission_kind', '')}"
            for d in pending_drafts
        )
    )
    if changes_sig:
        drafts_sig = f"{drafts_sig}||chg:{changes_sig}" if drafts_sig else f"chg:{changes_sig}"
    objections_sig = "|".join(
        sorted(str(o.get("objection_id") or "") for o in open_objections)
    )
    suggestions_sig = "|".join(
        sorted(
            f"{s.get('suggestion_id') or ''}:{int(bool(s.get('review_paused_for_host')))}:"
            f"{len(s.get('review_notes') or [])}:"
            f"{(s.get('review_request') or {}).get('target_slug', '')}"
            for s in open_suggestions
        )
    )
    diary_sig = "|".join(
        f"{row.get('date', '')}:{row.get('entry_count', 0)}" for row in diary_dates
    )
    shelf_proposals_sig = "|".join(
        sorted(
            f"{p.get('proposal_id', '')}:{p.get('status', '')}"
            for p in active_proposals
        )
    )
    shelf_sig = (
        f"{shelf.token_estimate}:"
        + "|".join(f"{f.filename}:{len(f.content)}" for f in shelf.files)
        + (f"||prop:{shelf_proposals_sig}" if shelf_proposals_sig else "")
    )
    pending_dreams = list_dream_candidates(status="awaiting_waking_endorsement")
    dream_candidates_sig = "|".join(
        sorted(
            f"{d.get('dream_id', '')}:{d.get('status', '')}"
            for d in pending_dreams
        )
    )
    nightmare_reviews_sig = "|".join(
        sorted(
            f"{r.get('run_id', '')}:{r.get('boundary_score', '')}:{r.get('reversible', '')}"
            for r in open_nightmare_reviews
        )
    )

    payload.update(
        {
            "pending_draft_count": len(pending_drafts),
            "denied_draft_count": len(denied_drafts),
            "unreviewed_change_count": len(unreviewed_changes),
            "flagged_change_count": len(flagged_changes),
            "open_objection_count": len(open_objections),
            "open_suggestion_count": len(open_suggestions),
            "open_nightmare_review_count": len(open_nightmare_reviews),
            "pending_shelf_proposals_count": len(active_proposals),
            "pending_dream_candidates_count": len(pending_dreams),
            "unread_reachout_sessions": unread_reachouts,
            "unread_reachout_count": len(unread_reachouts),
            "sessions_sig": sessions_sig,
            "presence_override": presence_override,
            "shelf_token_estimate": shelf.token_estimate,
            "shelf_token_cap": shelf.token_cap,
            "shelf_over_cap": shelf.over_cap,
            "drafts_sig": drafts_sig,
            "changes_sig": changes_sig,
            "objections_sig": objections_sig,
            "suggestions_sig": suggestions_sig,
            "diary_sig": diary_sig,
            "shelf_sig": shelf_sig,
            "shelf_proposals_sig": shelf_proposals_sig,
            "dream_candidates_sig": dream_candidates_sig,
            "nightmare_reviews_sig": nightmare_reviews_sig,
            "thinking_count": thinking_meta["count"],
            "thinking_streaming": thinking_meta["streaming"],
            "thinking_sig": thinking_meta["sig"],
            "scratchpad_debug": sp_debug,
            "scratchpad_note_count": sp_meta["note_count"] if sp_debug else 0,
            "scratchpad_sig": sp_meta["sig"] if sp_debug else "",
            "pulse_modules": pulse_by_mod,
            "pulse": {
                "enabled": bool(pulse_info.get("enabled")) if pulse_info else False,
                "min_interval": pulse_info.get("min_interval", "") if pulse_info else "",
                "max_interval": pulse_info.get("max_interval", "") if pulse_info else "",
                "chip": pulse_info.get("chip", "") if pulse_info else "",
                "next_run_ts": pulse_info.get("next_run_ts") if pulse_info else None,
                "last_run_ts": pulse_info.get("last_run_ts") if pulse_info else None,
                "last_event_ts": pulse_info.get("last_event_ts") if pulse_info else None,
                "last_action_count": pulse_info.get("last_action_count") if pulse_info else None,
                "last_color": pulse_info.get("last_color", "") if pulse_info else "",
                "last_summary": pulse_info.get("last_summary", "") if pulse_info else "",
            },
            # Peer Mailbox (sug_04a4ade597fe Clauses 1 & 8): intentionally ZERO
            # unread counter, ZERO badge, ZERO preview, and ZERO `opened` status here.
        }
    )
    return payload


_MENU_STATUS_CACHE_LOCK = threading.Lock()
_MENU_STATUS_CACHE: dict[tuple[str, str, bool], tuple[float, dict[str, Any]]] = {}
_MENU_STATUS_CACHE_TTL_S = 2.5


def _build_menu_status_payload_cached(speaker: SpeakerIdentity) -> dict[str, Any]:
    """Share `_build_menu_status_payload` across concurrent SSE tabs within a 2.5s window."""
    ent = get_active_entity()
    ent_slug = ent.slug if ent is not None else "__default__"
    cache_key = (ent_slug, speaker.username, speaker.is_primary)
    now_mono = time.monotonic()
    with _MENU_STATUS_CACHE_LOCK:
        cached = _MENU_STATUS_CACHE.get(cache_key)
        if cached is not None and (now_mono - cached[0]) < _MENU_STATUS_CACHE_TTL_S:
            return dict(cached[1])
    fresh = _build_menu_status_payload(speaker)
    with _MENU_STATUS_CACHE_LOCK:
        _MENU_STATUS_CACHE[cache_key] = (time.monotonic(), fresh)
    return fresh


@login_required
@require_GET
def menu_status_view(request: HttpRequest) -> HttpResponse:
    speaker = resolve_speaker_from_user(request.user)
    return JsonResponse(_build_menu_status_payload(speaker))


def _menu_status_change_key(payload: dict[str, Any]) -> str:
    """Canonical comparison key for menu_status excluding ticking `server_now_ts`."""
    comparable = {k: v for k, v in payload.items() if k != "server_now_ts"}
    return json.dumps(comparable, sort_keys=True, ensure_ascii=False)


@login_required
@require_GET
def menu_status_stream_view(request: HttpRequest) -> StreamingHttpResponse:
    """Server-Sent Events stream pushing menu status updates only when state changes."""
    speaker = resolve_speaker_from_user(request.user)
    once = request.GET.get("once") == "1"
    active_entity = get_active_entity()

    def _event_stream():
        with entity_context(active_entity):
            last_key = ""
            idle_ticks = 0
            try:
                initial = _build_menu_status_payload_cached(speaker)
                last_key = _menu_status_change_key(initial)
                yield f"event: menu_status\ndata: {json.dumps(initial, ensure_ascii=False)}\n\n"
                if once:
                    return
                while True:
                    time.sleep(3.0)
                    try:
                        current = _build_menu_status_payload_cached(speaker)
                        cur_key = _menu_status_change_key(current)
                    except Exception:
                        idle_ticks += 1
                        if idle_ticks >= 4:
                            idle_ticks = 0
                            yield ": keepalive\n\n"
                        continue
                    if cur_key != last_key:
                        last_key = cur_key
                        idle_ticks = 0
                        yield f"event: menu_status\ndata: {json.dumps(current, ensure_ascii=False)}\n\n"
                    else:
                        idle_ticks += 1
                        if idle_ticks >= 4:
                            idle_ticks = 0
                            yield ": keepalive\n\n"
            except GeneratorExit:
                return

    resp = AsyncSafeStreamingHttpResponse(_event_stream(), content_type="text/event-stream")
    resp["Cache-Control"] = "no-cache"
    resp["X-Accel-Buffering"] = "no"
    return resp


def _base_sidebar_context(
    *,
    speaker: SpeakerIdentity,
    active_session: dict[str, Any],
    sessions: list[dict[str, Any]],
    selected_tier: str,
    portrait_state: str,
) -> dict[str, Any]:
    companion_cfg = load_companion_config()
    models_cfg = load_models_config()
    allowed_tiers = allowed_tiers_for_speaker(speaker, models_cfg)
    grouped_tiers: dict[str, list[dict[str, Any]]] = {}
    for tier_id in allowed_tiers:
        tcfg = models_cfg.tiers[tier_id]
        glabel = (getattr(tcfg, "group", "") or tier_id).strip() or tier_id
        grouped_tiers.setdefault(glabel, []).append(
            {
                "value": tier_id,
                "model": tcfg.model,
                "provider": tcfg.provider,
                "supports_vision": tcfg.supports_vision,
                "max_tokens": tcfg.max_tokens,
            }
        )
    tier_groups = [
        {"tier_id": glabel, "label": glabel, "models": opts}
        for glabel, opts in grouped_tiers.items()
    ]

    turn_modes_cfg = load_turn_modes_config()
    ordered_turn_modes = [p.to_dict() for p in turn_modes_cfg.ordered_profiles()]
    chat_profile = turn_modes_cfg.get_mode("chat")
    deep_profile = turn_modes_cfg.get_mode("deep")
    max_profile = turn_modes_cfg.get_mode("max")
    default_selected_mode = resolve_turn_mode(turn_modes_cfg.default_mode)
    live_call_available = can_speaker_use_live_voice(speaker, models_cfg)
    active_ent = get_active_entity()
    sid_str = str(active_session.get("session_id") or "")
    if active_ent is not None:
        live_ws_path = f"/e/{active_ent.slug}/ws/sessions/{sid_str}/live/"
        live_portrait_base_url = f"/e/{active_ent.slug}/portraits/"
    else:
        live_ws_path = f"/ws/sessions/{sid_str}/live/"
        live_portrait_base_url = "/static/portraits/"
    context: dict[str, Any] = {
        "companion_name": companion_cfg.effective_name,
        "portrait_scale": companion_cfg.portrait_scale,
        "portrait_state": portrait_state,
        "speaker": speaker,
        "speaker_username": speaker.username,
        "speaker_display_name": speaker.display_name,
        "is_primary_user": speaker.is_primary,
        "live_call_available": live_call_available,
        "live_ws_path": live_ws_path,
        "live_portrait_base_url": live_portrait_base_url,
        "live_client_silence_gate": companion_cfg.live_client_silence_gate,
        "typing_indicator_allowed": bool(
            speaker.is_typing_cadence_eligible and companion_cfg.typing_indicator_enabled
        ),
        "active_session": active_session,
        "sessions": sessions,
        "selected_tier": selected_tier,
        "selected_mode": default_selected_mode,
        "turn_modes": ordered_turn_modes,
        "chat_tool_rounds": chat_profile.max_tool_rounds,
        "deep_tool_rounds": deep_profile.max_tool_rounds,
        "max_tool_rounds": max_profile.max_tool_rounds,
        "tiers": allowed_tiers,
        "tier_groups": tier_groups,
        "outbound_is_enabled": outbound_enabled(),
        "pending_draft_count": 0,
        "unreviewed_change_count": 0,
        "open_objection_count": 0,
        "open_suggestion_count": 0,
        "pending_shelf_proposals_count": 0,
        "unread_reachout_sessions": set(),
        "shelf_token_estimate": 0,
        "shelf_token_cap": companion_cfg.shelf_token_cap,
        "shelf_over_cap": False,
        "native_thinking_debug": False,
        "thinking_count": 0,
        "thinking_streaming": False,
        "scratchpad_debug": False,
        "scratchpad_note_count": 0,
        "pulse_info": None,
        "server_now_ts": time.time(),
        **_theme_context(companion_cfg),
    }
    if speaker.is_primary:
        shelf = load_shelf()
        pending_drafts = list_drafts(status="pending")
        unreviewed_changes = list_autonomous_changes(review_status="unreviewed")
        open_objections = list_design_objections(status="open")
        open_suggestions = list_suggestions(status="open")
        active_proposals = [
            p
            for p in list_shelf_proposals()
            if p.get("status") not in ("applied", "withdrawn")
        ]
        thinking_debug = is_native_thinking_debug_enabled()
        thinking_meta = (
            thinking_status_summary()
            if thinking_debug
            else {"count": 0, "streaming": False, "sig": ""}
        )
        sp_debug = is_scratchpad_debug_enabled()
        sp_meta = (
            scratchpad_status_summary()
            if sp_debug
            else {"session_count": 0, "note_count": 0, "sig": ""}
        )
        context["pending_draft_count"] = len(pending_drafts)
        context["unreviewed_change_count"] = len(unreviewed_changes)
        context["open_objection_count"] = len(open_objections)
        context["open_suggestion_count"] = len(open_suggestions)
        context["pending_shelf_proposals_count"] = len(active_proposals)
        context["unread_reachout_sessions"] = set(get_unread_reachout_sessions())
        context["shelf_token_estimate"] = shelf.token_estimate
        context["shelf_token_cap"] = shelf.token_cap
        context["shelf_over_cap"] = shelf.over_cap
        context["native_thinking_debug"] = thinking_debug
        context["thinking_count"] = thinking_meta["count"]
        context["thinking_streaming"] = thinking_meta["streaming"]
        context["scratchpad_debug"] = sp_debug
        context["scratchpad_note_count"] = sp_meta["note_count"] if sp_debug else 0
        context["pulse_info"] = _get_self_reflection_pulse_info()
    return context


def _render_portrait_partial(state: str, *, companion_name: str, portrait_scale: int) -> str:
    return render_to_string(
        "companion/partials/_portrait_stage.html",
        {
            "portrait_state": state,
            "companion_name": companion_name,
            "portrait_scale": portrait_scale,
        },
    )


def _render_shadow_partial(
    *,
    shadow_note: str,
    chip_id: str,
    model: str,
    endpoint: str = "",
    tool_calls: Sequence[dict[str, Any]] = (),
) -> str:
    return render_to_string(
        "companion/partials/_shadow_details.html",
        {
            "shadow_note": shadow_note,
            "chip_id": chip_id,
            "model": model,
            "endpoint": endpoint,
            "tool_calls": list(tool_calls),
        },
    )


def _render_emotion_partial(
    *,
    emotion: str,
    emotion_reasoning: str = "",
    emotion_source: str = "",
    opened_emotion: str = "",
) -> str:
    emotion_display = format_emotion_display(
        emotion,
        opened_emotion=opened_emotion,
        emotion_source=emotion_source,
    )
    return render_to_string(
        "companion/partials/_emotion_details.html",
        {
            "emotion": emotion,
            "emotion_display": emotion_display,
            "emotion_reasoning": emotion_reasoning,
            "emotion_source": emotion_source,
        },
    )


def _render_turn_meta(
    *,
    chip_id: str,
    model: str,
    emotion: str,
    created_at_utc: str = "",
    opened_emotion: str = "",
    emotion_source: str = "",
) -> str:
    emotion_display = (
        format_emotion_display(
            emotion,
            opened_emotion=opened_emotion,
            emotion_source=emotion_source,
        )
        if emotion
        else ""
    )
    parts: list[str] = []
    ts = (created_at_utc or "").strip()
    if ts:
        esc_ts = html.escape(ts, quote=True)
        parts.append(
            f'<time class="local-time" datetime="{esc_ts}" title="{esc_ts}">{esc_ts}</time>'
        )
    for p in (chip_id, model, emotion_display):
        if p:
            parts.append(html.escape(p))
    return " | ".join(parts)


def _format_token_chunk_html(text: str) -> str:
    """Escape visible token text safely and preserve line breaks for HTML streaming."""
    return html.escape(text).replace("\n", "<br>")


def _require_owned_session(
    con: Any,
    session_id: str,
    speaker: SpeakerIdentity,
) -> dict[str, Any]:
    sess = get_session(con, session_id)
    if sess is None or sess.get("owner_username") != speaker.username:
        raise Http404(f"Session not found: {session_id}")
    return sess


@login_required
@require_GET
def room_index_view(request: HttpRequest) -> HttpResponse:
    speaker = resolve_speaker_from_user(request.user)
    con = open_turns_db()
    try:
        sessions = list_sessions(con, owner_username=speaker.username)
        if not sessions:
            sess = create_session(
                con,
                title="Session 1",
                owner_username=speaker.username,
            )
            return _room_redirect("session_detail", session_id=sess["session_id"])
        return _room_redirect("session_detail", session_id=sessions[0]["session_id"])
    finally:
        con.close()


@login_required
@require_GET
def index_view(request: HttpRequest) -> HttpResponse:
    if not is_multi_entity_mode():
        return room_index_view(request)

    if not is_primary_user(request.user):
        return HttpResponseForbidden(
            "House map is restricted to the primary host; guests enter directly through their room link."
        )

    reg = load_entity_registry()
    speaker = resolve_speaker_from_user(request.user)
    rooms: list[dict[str, Any]] = []
    house_mailbox_health_ok = True

    for ent in reg.entities:
        if not ent.enabled:
            continue
        with entity_context(ent):
            try:
                cfg = load_companion_config()
            except Exception:
                cfg = None
            display_name = cfg.name if (cfg and cfg.name) else "Unnamed Room"
            has_chosen_name = bool(cfg and cfg.has_chosen_name)
            theme_dict = cfg.theme if cfg else {}
            css_vars = theme_to_css_vars(theme_dict)
            light = is_light_theme(theme_dict)

            session_count = 0
            last_emotion = "neutral"
            try:
                con = open_turns_db()
                try:
                    user_sessions = list_sessions(con, owner_username=speaker.username)
                    session_count = len(user_sessions)
                    if user_sessions:
                        last_emotion = get_last_settled_emotion(
                            con, user_sessions[0]["session_id"], default="neutral"
                        )
                finally:
                    con.close()
            except Exception:
                pass

            try:
                pending_drafts_count = len(list_drafts(status="pending"))
            except Exception:
                pending_drafts_count = 0
            try:
                unreviewed_changes_count = len(list_autonomous_changes(review_status="unreviewed"))
            except Exception:
                unreviewed_changes_count = 0
            try:
                unread_reachout_count = len(get_unread_reachout_sessions())
            except Exception:
                unread_reachout_count = 0
            try:
                mb_health = inspect_mailbox_health()
            except Exception:
                mb_health = {"ok": True, "corrupt_files_count": 0, "recent_read_errors_count": 0}
            if not mb_health.get("ok", True):
                house_mailbox_health_ok = False

            portrait_src = resolve_portrait_url(last_emotion or "neutral")
            rooms.append(
                {
                    "entity_id": ent.entity_id,
                    "slug": ent.slug,
                    "url": f"/e/{ent.slug}/",
                    "guest_login_url": f"/e/{ent.slug}/login/?tab=guest",
                    "display_name": display_name,
                    "has_chosen_name": has_chosen_name,
                    "subtitle": ent.room_subtitle,
                    "portrait_url": portrait_src,
                    "last_emotion": last_emotion,
                    "session_count": session_count,
                    "pending_items_count": pending_drafts_count + unreviewed_changes_count,
                    "unread_reachout_count": unread_reachout_count,
                    "mailbox_health": mb_health,
                    "is_light_theme": light,
                    "card_bg": css_vars.get("--bg-surface", "#1b1726"),
                    "card_panel": css_vars.get("--bg-panel", "#14111c"),
                    "card_border": css_vars.get("--border-accent", "#6e2a3a"),
                    "card_accent": css_vars.get("--crimson", "#a8324a"),
                    "card_text": css_vars.get("--text-main", "#e6e0e8"),
                    "card_muted": css_vars.get("--text-muted", "#9e95a8"),
                }
            )

    return render(
        request,
        "companion/house_map.html",
        {
            "companion_name": reg.house_name,
            "house_name": reg.house_name,
            "rooms": rooms,
            "speaker": speaker,
            "speaker_username": speaker.username,
            "speaker_display_name": speaker.display_name,
            "is_primary_user": True,
            "is_multi_entity": True,
            "house_mailbox_health_ok": house_mailbox_health_ok,
            "direct_inhouse_delivery": reg.house_mailbox.direct_inhouse_delivery,
            "max_inhouse_letters_per_day": reg.house_mailbox.max_inhouse_letters_per_day,
        },
    )


@login_required
@require_primary_user
@require_GET
def house_correspondence_view(request: HttpRequest) -> HttpResponse:
    """Host-only, strictly read-only chronological view of in-house peer letters (zero `opened` receipts)."""
    if not is_multi_entity_mode():
        raise Http404("House correspondence requires multi-entity mode.")
    speaker = resolve_speaker_from_user(request.user)
    data = list_house_correspondence()
    return render(
        request,
        "companion/house_correspondence.html",
        {
            "companion_name": f"{data['house_name']} — Correspondence",
            "house_name": data["house_name"],
            "speaker": speaker,
            "speaker_display_name": speaker.display_name,
            "is_primary_user": True,
            "is_multi_entity": True,
            **data,
        },
    )


@require_GET
def entity_portrait_view(request: HttpRequest, filename: str) -> HttpResponse:
    """Serve an entity's own portrait PNG sprite safely, with automatic `neutral.png` fallback."""
    ctx = get_active_entity()
    if ctx is None:
        raise Http404("Portrait route requires an active entity room.")
    clean = str(filename or "").strip()
    if not _SAFE_PORTRAIT_FILENAME_RE.fullmatch(clean):
        raise Http404(f"Invalid portrait filename: {filename!r}")

    static_portraits = get_static_dir() / "portraits"
    candidates = [
        ctx.portraits_dir / clean,
        ctx.portraits_dir / "neutral.png",
        static_portraits / clean,
        static_portraits / "neutral.png",
    ]
    resolved_path = None
    for cand in candidates:
        try:
            r = cand.resolve(strict=True)
        except OSError:
            continue
        if r.is_file() and (
            r.is_relative_to(ctx.portraits_dir.resolve())
            or r.is_relative_to(static_portraits.resolve())
        ):
            resolved_path = r
            break

    if resolved_path is None:
        raise Http404(f"Portrait not found: {clean}")
    resp = FileResponse(resolved_path.open("rb"), content_type="image/png")
    resp["X-Content-Type-Options"] = "nosniff"
    resp["Cache-Control"] = "private, max-age=300"
    return resp


@login_required
@require_POST
def new_session_view(request: HttpRequest) -> HttpResponse:
    speaker = resolve_speaker_from_user(request.user)
    con = open_turns_db()
    try:
        existing = list_sessions(con, owner_username=speaker.username)
        title = (request.POST.get("title") or "").strip() or f"Session {len(existing) + 1}"
        sess = create_session(
            con,
            title=title[:80],
            owner_username=speaker.username,
        )
    finally:
        con.close()
    return _room_redirect("session_detail", session_id=sess["session_id"])


@login_required
@require_POST
def delete_session_view(request: HttpRequest, session_id: str) -> HttpResponse:
    speaker = resolve_speaker_from_user(request.user)
    con = open_turns_db()
    try:
        _require_owned_session(con, session_id, speaker)
        delete_session(con, session_id)
    finally:
        con.close()
    delete_session_attachments(session_id)
    return _room_redirect("index")


@login_required
@require_GET
def turn_attachment_view(
    request: HttpRequest,
    session_id: str,
    att_id: str,
) -> HttpResponse:
    """Serve an image attachment strictly scoped to the authenticated session owner."""
    speaker = resolve_speaker_from_user(request.user)
    con = open_turns_db()
    try:
        _require_owned_session(con, session_id, speaker)
    finally:
        con.close()

    resolved = resolve_attachment_file(session_id, att_id)
    if resolved is None:
        raise Http404(f"Attachment not found: {att_id}")
    path, mime_type = resolved
    resp = FileResponse(path.open("rb"), content_type=mime_type)
    resp["X-Content-Type-Options"] = "nosniff"
    resp["Cache-Control"] = "private, max-age=3600"
    return resp


def _enrich_turns_for_template(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for idx, t in enumerate(turns):
        raw_init = str(t.get("initiative_meta") or "").strip()
        t["live_meta"] = None
        if raw_init:
            try:
                parsed = json.loads(raw_init)
                if isinstance(parsed, dict) and parsed.get("transport") == "gemini_live":
                    t["live_meta"] = parsed
                    t["initiative"] = None
                else:
                    t["initiative"] = parsed if isinstance(parsed, dict) else None
            except ValueError:
                t["initiative"] = None
        else:
            t["initiative"] = None
        t["attachments"] = parse_attachments_json(t.get("attachments_json"))
        t["tool_calls"] = parse_tool_calls_json(t.get("tool_calls_json"))
        t["reactions"] = parse_reactions_json(t.get("reactions_json"))
        emo_src = str(t.get("emotion_source") or "").strip()
        if emo_src == "live_inferred" and t.get("emotion"):
            t["emotion_display"] = f"{t['emotion']} (inferred)"
        else:
            t["emotion_display"] = (
                format_emotion_display(
                    t.get("emotion") or "",
                    opened_emotion=t.get("opened_emotion") or "",
                    emotion_source=emo_src,
                )
                if t.get("emotion")
                else ""
            )
        if t.get("role") == "user":
            # Pair user message with assistant turns before the next user message (supporting
            # multi-message bursts and buffering silences later resolved by a reply).
            next_asst: dict[str, Any] | None = None
            resolved_done_after_buffer: dict[str, Any] | None = None
            for later in turns[idx + 1 :]:
                if later.get("role") == "assistant":
                    if next_asst is None:
                        next_asst = later
                    if (
                        next_asst.get("status") == "read_no_reply"
                        and str(next_asst.get("silence_kind") or "") in ("buffering", "waiting")
                        and later.get("status") == "done"
                    ):
                        resolved_done_after_buffer = later
                        break
                    if (
                        next_asst.get("status") != "read_no_reply"
                        or str(next_asst.get("silence_kind") or "") not in ("buffering", "waiting")
                    ):
                        break
                elif later.get("role") == "user" and next_asst is not None:
                    break
            effective_asst = resolved_done_after_buffer or next_asst
            if effective_asst is None or effective_asst.get("status") == "pending":
                t["read_receipt"] = {
                    "state": "sent",
                    "label": "Sent",
                    "read_at_utc": "",
                }
            elif effective_asst.get("status") == "read_no_reply":
                sk = str(effective_asst.get("silence_kind") or "").strip().lower()
                if sk == "completion":
                    rc_label = "✓✓ Read · complete"
                elif sk in ("waiting", "buffering"):
                    rc_label = "✓✓ Read · waiting"
                else:
                    rc_label = "✓✓ Read · no reply"
                t["read_receipt"] = {
                    "state": "read_no_reply",
                    "label": rc_label,
                    "read_at_utc": str(effective_asst.get("created_at_utc") or ""),
                }
            elif effective_asst.get("status") == "error":
                t["read_receipt"] = {
                    "state": "error",
                    "label": "Not delivered (error)",
                    "read_at_utc": "",
                }
            else:
                t["read_receipt"] = {
                    "state": "read",
                    "label": "✓✓ Read",
                    "read_at_utc": str(effective_asst.get("created_at_utc") or ""),
                }
    return turns


@login_required
@require_GET
def session_view(request: HttpRequest, session_id: str) -> HttpResponse:
    speaker = resolve_speaker_from_user(request.user)
    if speaker.is_primary:
        record_primary_web_activity()
    con = open_turns_db()
    try:
        active = _require_owned_session(con, session_id, speaker)
        if speaker.is_primary:
            mark_session_reachout_read(session_id, turns_con=con)
        sessions = list_sessions(con, owner_username=speaker.username)
        turns = list_session_turns(con, session_id)
        last_emotion = get_last_settled_emotion(con, session_id, default="neutral")
    finally:
        con.close()

    _enrich_turns_for_template(turns)

    models_cfg = load_models_config()
    allowed = allowed_tiers_for_speaker(speaker, models_cfg)
    fallback_tier = (
        models_cfg.default_chat_tier
        if models_cfg.default_chat_tier in allowed
        else allowed[0]
    )
    requested_tier = request.GET.get("tier") or fallback_tier
    try:
        selected_tier = resolve_chat_tier(requested_tier, allowed_tiers=models_cfg.tiers)
    except ConfigError:
        selected_tier = fallback_tier
    if selected_tier not in allowed:
        selected_tier = fallback_tier

    context = _base_sidebar_context(
        speaker=speaker,
        active_session=active,
        sessions=sessions,
        selected_tier=selected_tier,
        portrait_state=last_emotion,
    )
    context["turns"] = turns
    return render(request, "companion/chat.html", context)


@login_required
@require_GET
def session_turns_after_view(request: HttpRequest, session_id: str) -> HttpResponse:
    """Return rendered HTML turn articles appended after `after_turn_id` (for live reach-out delivery)."""
    speaker = resolve_speaker_from_user(request.user)
    after_turn_id = (request.GET.get("after_turn_id") or "").strip()
    mark_read = request.GET.get("mark_read") == "1"

    con = open_turns_db()
    try:
        active = _require_owned_session(con, session_id, speaker)
        all_turns = list_session_turns(con, session_id)
        if mark_read and speaker.is_primary:
            mark_session_reachout_read(session_id, turns_con=con)
    finally:
        con.close()

    _enrich_turns_for_template(all_turns)
    completed_turns = [t for t in all_turns if t.get("status") in ("done", "error", "read_no_reply")]
    if after_turn_id:
        # Resolve cursor against all_turns so an orphaned `pending` turn never stalls live append.
        raw_idx = next(
            (i for i, t in enumerate(all_turns) if str(t.get("turn_id") or "") == after_turn_id),
            None,
        )
        if raw_idx is not None:
            new_turns = [
                t for t in all_turns[raw_idx + 1 :] if t.get("status") in ("done", "error", "read_no_reply")
            ]
        else:
            new_turns = []
    else:
        new_turns = completed_turns

    _enrich_turns_for_template(new_turns)
    companion_cfg = load_companion_config()

    latest_emotion = ""
    for t in reversed(new_turns):
        if t.get("role") == "assistant" and t.get("status") == "done":
            latest_emotion = str(t.get("emotion") or "neutral")
            break

    live_portrait_html = ""
    if latest_emotion:
        live_portrait_html = _render_portrait_partial(
            latest_emotion,
            companion_name=companion_cfg.effective_name,
            portrait_scale=companion_cfg.portrait_scale,
        )

    html_body = render_to_string(
        "companion/partials/_turn_items.html",
        {
            "turns": new_turns,
            "active_session": active,
            "companion_name": companion_cfg.effective_name,
            "speaker_display_name": speaker.display_name,
            "is_primary_user": speaker.is_primary,
            "portrait_scale": companion_cfg.portrait_scale,
            "live_portrait_html": live_portrait_html,
        },
        request=request,
    )
    resp = HttpResponse(html_body, content_type="text/html; charset=utf-8")
    resp["Cache-Control"] = "no-cache"
    resp["X-New-Turn-Count"] = str(len(new_turns))
    if latest_emotion:
        resp["X-Latest-Emotion"] = latest_emotion
    return resp


@login_required
@require_GET
def sessions_list_partial_view(request: HttpRequest) -> HttpResponse:
    """Return rendered sidebar session rows (for live new-session & async title updates)."""
    speaker = resolve_speaker_from_user(request.user)
    active_session_id = (request.GET.get("active_session_id") or "").strip()
    con = open_turns_db()
    try:
        sessions = list_sessions(con, owner_username=speaker.username)
    finally:
        con.close()

    unread = set(get_unread_reachout_sessions()) if speaker.is_primary else set()
    active_title = ""
    for s in sessions:
        if str(s.get("session_id") or "") == active_session_id:
            active_title = str(s.get("title") or "")
            break

    html_body = render_to_string(
        "companion/partials/_sessions_list.html",
        {
            "sessions": sessions,
            "active_session": {"session_id": active_session_id, "title": active_title},
            "unread_reachout_sessions": unread,
        },
        request=request,
    )
    resp = HttpResponse(html_body, content_type="text/html; charset=utf-8")
    resp["Cache-Control"] = "no-cache"
    if active_title:
        resp["X-Active-Session-Title-Url"] = url_quote(active_title, safe="")
    return resp


@login_required
@require_POST
def post_message_view(request: HttpRequest, session_id: str) -> HttpResponse:
    speaker = resolve_speaker_from_user(request.user)
    message = (request.POST.get("message") or "").strip()
    uploaded_files = list(request.FILES.getlist("images"))
    if not message and not uploaded_files:
        return HttpResponseBadRequest("Message cannot be empty.")

    models_cfg = load_models_config()
    allowed = allowed_tiers_for_speaker(speaker, models_cfg)
    default_tier = (
        models_cfg.default_chat_tier
        if models_cfg.default_chat_tier in allowed
        else allowed[0]
    )
    raw_tier = request.POST.get("tier") or default_tier
    selected_mode = resolve_turn_mode(request.POST.get("mode"))
    try:
        selected_tier = resolve_chat_tier(raw_tier, allowed_tiers=models_cfg.tiers)
    except ConfigError as exc:
        return HttpResponseBadRequest(str(exc))

    if selected_tier not in allowed:
        return HttpResponseForbidden(
            f"Tier {selected_tier!r} is not permitted for this account."
        )

    if uploaded_files and speaker.trust_tier == TRUST_EPHEMERAL:
        return HttpResponseForbidden(
            "Image attachments are disabled for ephemeral guest passcode sessions."
        )

    tier_cfg = models_cfg.get_tier(selected_tier)
    if uploaded_files and not tier_cfg.supports_vision:
        return HttpResponseBadRequest(
            f"Selected chip {selected_tier!r} ({tier_cfg.model}) does not support image attachments."
        )
    if len(uploaded_files) > MAX_ATTACHMENTS_PER_TURN:
        return HttpResponseBadRequest(
            f"At most {MAX_ATTACHMENTS_PER_TURN} images may be attached per message."
        )

    companion_cfg = load_companion_config()
    typing_eligible = speaker.is_typing_cadence_eligible
    dispatch_delay_active = bool(
        typing_eligible
        and companion_cfg.typing_indicator_enabled
        and float(companion_cfg.typing_dispatch_delay_seconds) > 0
    )
    active_ent = get_active_entity()
    ent_slug = active_ent.slug if active_ent is not None else "default"
    saved_attachments: list[dict[str, Any]] = []
    con = open_turns_db()
    try:
        sess = _require_owned_session(con, session_id, speaker)
        from companion.guards.db import (
            cancel_pending_session_assistant_turns,
            has_active_lock_prefix,
            open_locks_db,
        )

        locks_con = open_locks_db()
        try:
            if has_active_lock_prefix(locks_con, f"session:{session_id}"):
                return HttpResponse(
                    "Session is currently generating a reply. Please wait a moment.",
                    status=409,
                )
        finally:
            locks_con.close()

        if dispatch_delay_active:
            try:
                from companion.engine.typing_state import (
                    advance_burst_countdown,
                    cancel_buffering_reassessment,
                    mark_dispatch_superseded,
                    supersede_dispatch_waiters,
                )

                cancel_buffering_reassessment(ent_slug, session_id)
                superseded_w = supersede_dispatch_waiters(ent_slug, session_id)
                cancelled_tids = cancel_pending_session_assistant_turns(con, session_id)
                for old_tid in cancelled_tids:
                    mark_dispatch_superseded(ent_slug, old_tid)
                base_wait_s = float(companion_cfg.typing_dispatch_delay_seconds)
                burst_cap_s = max(
                    base_wait_s,
                    float(companion_cfg.typing_reassess_delay_seconds)
                    * max(1, int(companion_cfg.typing_reassess_max_checks)),
                )
                advance_burst_countdown(
                    ent_slug,
                    session_id,
                    base_delay_seconds=base_wait_s,
                    max_burst_seconds=burst_cap_s,
                    is_continuation=bool(superseded_w or cancelled_tids),
                )
            except Exception:
                pass

        if uploaded_files:
            try:
                for up_file in uploaded_files:
                    raw_bytes = up_file.read()
                    meta = save_image_attachment(
                        session_id=session_id,
                        filename=getattr(up_file, "name", "") or "image",
                        raw_bytes=raw_bytes,
                    )
                    saved_attachments.append(meta)
            except AttachmentValidationError as exc:
                if saved_attachments:
                    delete_attachment_files(
                        session_id, [a["id"] for a in saved_attachments]
                    )
                return HttpResponseBadRequest(str(exc))

        attachments_json_str = (
            json.dumps(saved_attachments, ensure_ascii=False)
            if saved_attachments
            else ""
        )

        existing_turns = list_session_turns(con, session_id, limit=1)
        now = time.time()
        try:
            user_turn = create_turn(
                con,
                session_id=session_id,
                role="user",
                speaker=speaker.display_name,
                status="done",
                content=message,
                attachments_json=attachments_json_str,
                started_at=now,
                finished_at=now,
                speaker_username_at_turn=speaker.username,
                trust_tier_at_turn=speaker.trust_tier,
            )
            assistant_turn = create_turn(
                con,
                session_id=session_id,
                role="assistant",
                speaker=companion_cfg.name,
                status="pending",
                content="",
                shadow_note="",
                emotion="neutral",
                chip_id=selected_tier,
                started_at=now + 0.001,
                speaker_username_at_turn=speaker.username,
                trust_tier_at_turn=speaker.trust_tier,
            )
        except Exception:
            if saved_attachments:
                delete_attachment_files(
                    session_id, [a["id"] for a in saved_attachments]
                )
            raise

        # Give newly started default-titled sessions a readable snippet title.
        if not existing_turns and sess["title"].startswith("Session "):
            if message:
                snippet = message.splitlines()[0][:44].strip()
            elif saved_attachments:
                snippet = f"[Image] {saved_attachments[0]['filename']}"[:44].strip()
            else:
                snippet = ""
            if snippet:
                update_session_title(con, session_id, snippet)
    finally:
        con.close()

    user_turn["attachments"] = saved_attachments

    if speaker.is_primary:
        record_primary_web_activity(now_epoch=now)
        try:
            reset_reachout_schedule_on_user_message(session_id, now_epoch=now)
        except Exception:
            pass
    if typing_eligible:
        try:
            from companion.engine.typing_state import (
                cancel_buffering_reassessment,
                reset_typing_signal_on_submit,
                supersede_dispatch_waiters,
            )

            active_ent = get_active_entity()
            ent_slug = active_ent.slug if active_ent is not None else "default"
            cancel_buffering_reassessment(ent_slug, session_id)
            supersede_dispatch_waiters(
                ent_slug,
                session_id,
                except_turn_id=str(assistant_turn["turn_id"]),
            )
            raw_tseq = (request.POST.get("typing_seq") or "").strip()
            submitted_seq: int | None = None
            if raw_tseq:
                try:
                    parsed_seq = int(raw_tseq)
                    if parsed_seq > 0:
                        submitted_seq = parsed_seq
                except ValueError:
                    submitted_seq = None
            reset_typing_signal_on_submit(
                ent_slug,
                session_id,
                speaker.username,
                min_seq=submitted_seq,
                now_epoch=now,
            )
        except Exception:
            pass

    return render(
        request,
        "companion/partials/_turn_exchange_pending.html",
        {
            "companion_name": companion_cfg.effective_name,
            "speaker_display_name": speaker.display_name,
            "is_primary_user": speaker.is_primary,
            "portrait_scale": companion_cfg.portrait_scale,
            "portrait_state": "thinking",
            "dispatch_delay_active": dispatch_delay_active,
            "defer_bubble_until_reply": bool(companion_cfg.read_no_reply_enabled),
            "user_turn": user_turn,
            "assistant_turn": assistant_turn,
            "output_mode": selected_mode,
            "native_thinking_debug": speaker.is_primary and is_native_thinking_debug_enabled(),
        },
    )


@login_required
@require_POST
def typing_signal_view(request: HttpRequest, session_id: str) -> HttpResponse:
    """Live composer character-count signal for primary/family/trusted users (`sug_268d3d954c48`; zero draft text)."""
    speaker = resolve_speaker_from_user(request.user)
    if not speaker.is_typing_cadence_eligible:
        return HttpResponseForbidden(
            "Typing indicator is available to primary, family, and trusted accounts only."
        )
    con = open_turns_db()
    try:
        _require_owned_session(con, session_id, speaker)
    finally:
        con.close()

    raw_body = request.body or b""
    payload: dict[str, Any] = {}
    if raw_body:
        try:
            parsed = json.loads(raw_body.decode("utf-8"))
        except (UnicodeDecodeError, ValueError):
            return HttpResponseBadRequest("Invalid JSON payload.")
        if not isinstance(parsed, dict):
            return HttpResponseBadRequest("Payload must be a JSON object.")
        payload = parsed
    else:
        payload = {
            "char_count": request.POST.get("char_count", 0),
            "enabled": request.POST.get("enabled", "true"),
        }

    # Strictly enforce boundary privacy: refuse any draft text key.
    for forbidden_key in ("text", "message", "draft", "content", "body"):
        if forbidden_key in payload:
            return HttpResponseBadRequest("Draft text is not accepted on the typing endpoint.")

    raw_enabled = payload.get("enabled", True)
    if isinstance(raw_enabled, bool):
        enabled = raw_enabled
    elif isinstance(raw_enabled, str):
        enabled = raw_enabled.strip().lower() not in ("0", "false", "off", "no")
    else:
        enabled = bool(raw_enabled)

    try:
        char_count = int(payload.get("char_count", 0) or 0)
    except (TypeError, ValueError):
        return HttpResponseBadRequest("char_count must be an integer.")
    if char_count < 0:
        char_count = 0

    ping_seq: int | None = None
    if "seq" in payload and payload.get("seq") is not None:
        try:
            ping_seq = int(payload.get("seq"))
        except (TypeError, ValueError):
            return HttpResponseBadRequest("seq must be an integer.")

    from companion.engine.typing_state import update_typing_signal

    active_ent = get_active_entity()
    ent_slug = active_ent.slug if active_ent is not None else "default"
    update_typing_signal(
        ent_slug,
        session_id,
        speaker.username,
        char_count=char_count,
        enabled=enabled,
        seq=ping_seq,
    )
    return HttpResponse(status=204)


@login_required
@require_GET
def stream_turn_view(request: HttpRequest, turn_id: str) -> StreamingHttpResponse:
    speaker = resolve_speaker_from_user(request.user)
    active_entity = get_active_entity()
    ent_slug = active_entity.slug if active_entity is not None else "default"
    con = open_turns_db()
    try:
        turn_row = get_turn(con, turn_id)
        if turn_row is None:
            from companion.engine.typing_state import is_dispatch_superseded

            if speaker.is_typing_cadence_eligible and is_dispatch_superseded(ent_slug, turn_id):
                resp = AsyncSafeStreamingHttpResponse(
                    iter([format_sse_event("done", '<span data-turn-status="superseded"></span>')]),
                    content_type="text/event-stream",
                )
                resp["Cache-Control"] = "no-cache"
                resp["X-Accel-Buffering"] = "no"
                return resp
            raise Http404(f"Turn not found: {turn_id}")
        sess_row = _require_owned_session(con, turn_row["session_id"], speaker)
        opening_turns = list_session_turns(con, turn_row["session_id"], limit=3)
    finally:
        con.close()
    opening_user_prompt = next(
        (str(t.get("content") or "") for t in opening_turns if t.get("role") == "user" and t.get("status") == "done"),
        "",
    )

    companion_cfg = load_companion_config()
    models_cfg = load_models_config()
    allowed = allowed_tiers_for_speaker(speaker, models_cfg)
    fallback_tier = (
        models_cfg.default_chat_tier
        if models_cfg.default_chat_tier in allowed
        else allowed[0]
    )
    session_id = turn_row["session_id"]
    active_entity = get_active_entity()

    def _event_stream() -> Iterator[str]:
        with entity_context(active_entity):
            yield from _run_turn_event_stream()

    def _run_turn_event_stream() -> Iterator[str]:
        # Idempotent replay if the turn is already completed or errored on disk.
        if turn_row["status"] == "error":
            if turn_row["content"]:
                yield format_sse_event("replay_reset", "1")
                yield format_sse_event(
                    "token",
                    _format_token_chunk_html(turn_row["content"]),
                )
            portrait_html = _render_portrait_partial(
                "neutral",
                companion_name=companion_cfg.effective_name,
                portrait_scale=companion_cfg.portrait_scale,
            )
            yield format_sse_event("portrait", portrait_html)
            yield format_sse_event("done", html.escape("system error | excluded from history & diary"))
            return

        if turn_row["status"] == "read_no_reply":
            portrait_html = _render_portrait_partial(
                "neutral",
                companion_name=companion_cfg.effective_name,
                portrait_scale=companion_cfg.portrait_scale,
            )
            yield format_sse_event("portrait", portrait_html)
            sk_attr = html.escape(str(turn_row.get("silence_kind") or ""))
            yield format_sse_event(
                "done",
                f'<span data-turn-status="read_no_reply" data-silence-kind="{sk_attr}"></span>',
            )
            return

        if turn_row["status"] == "done":
            settled = turn_row["emotion"] or "neutral"
            shadow_html = _render_shadow_partial(
                shadow_note=turn_row["shadow_note"] or "",
                chip_id=turn_row["chip_id"] or "",
                model=turn_row["model"] or "",
                endpoint=turn_row["endpoint"] or "",
                tool_calls=parse_tool_calls_json(turn_row.get("tool_calls_json")),
            )
            yield format_sse_event("shadow", shadow_html)
            if turn_row["content"]:
                replay_text = str(turn_row["content"])
                if bool(getattr(companion_cfg, "tool_turn_format_enabled", False)):
                    from companion.memory.format_failures import strip_literal_control_markup_for_display

                    replay_text, _ = strip_literal_control_markup_for_display(replay_text)
                if bool(getattr(companion_cfg, "em_dash_strip_enabled", False)):
                    from companion.engine.em_dash import maybe_strip_em_dashes

                    replay_text = maybe_strip_em_dashes(replay_text, enabled=True)
                yield format_sse_event("replay_reset", "1")
                yield format_sse_event(
                    "token",
                    _format_token_chunk_html(replay_text),
                )
            portrait_html = _render_portrait_partial(
                settled,
                companion_name=companion_cfg.effective_name,
                portrait_scale=companion_cfg.portrait_scale,
            )
            yield format_sse_event("portrait", portrait_html)
            meta_html = _render_turn_meta(
                chip_id=turn_row["chip_id"] or "",
                model=turn_row["model"] or "",
                emotion=settled,
                created_at_utc=turn_row.get("created_at_utc") or "",
                opened_emotion=turn_row.get("opened_emotion") or "",
                emotion_source=turn_row.get("emotion_source") or "",
            )
            emotion_html = _render_emotion_partial(
                emotion=settled,
                emotion_reasoning=turn_row.get("emotion_reasoning") or "",
                emotion_source=turn_row.get("emotion_source") or "",
                opened_emotion=turn_row.get("opened_emotion") or "",
            )
            yield format_sse_event("emotion", emotion_html)
            yield format_sse_event("done", meta_html)
            return

        tier_id = turn_row["chip_id"] or fallback_tier
        try:
            tier_id = resolve_chat_tier(tier_id, allowed_tiers=models_cfg.tiers)
        except ConfigError:
            tier_id = fallback_tier
        if tier_id not in allowed:
            tier_id = fallback_tier
        tier_cfg = models_cfg.get_tier(tier_id)
        selected_mode = resolve_turn_mode(request.GET.get("mode"))

        extra_schemas = [PROPOSE_MEMORY_UPDATE_TOOL_SCHEMA] if speaker.is_primary else None
        extra_handlers = (
            {"propose_memory_update": make_propose_memory_tool_handler()}
            if speaker.is_primary
            else None
        )

        client = get_llm_client()
        typing_enabled_for_turn = bool(
            speaker.is_typing_cadence_eligible and companion_cfg.typing_indicator_enabled
        )
        dispatch_delay_active = bool(
            typing_enabled_for_turn and float(companion_cfg.typing_dispatch_delay_seconds) > 0
        )

        # Optional dispatch delay + pure-Python active-typing hold (`sug_268d3d954c48`).
        # Stage 1 uses a diminishing-returns burst countdown (bounded by `max_active_wait`) so
        # rapid-fire sends cannot defer the LLM forever; Stage 2 preserves the full `max_active_wait`
        # ceiling for single-box typing.
        held_for_active_typing = False
        hit_active_wait_ceiling = False
        hit_burst_wait_ceiling = False
        burst_msg_count = 1
        burst_started_m = time.monotonic()
        typing_hold_started_m = burst_started_m
        wait_started_m = burst_started_m
        if dispatch_delay_active:
            from companion.engine import typing_state as _ts_mod
            from companion.guards.db import cancel_pending_turn

            wait_ev = _ts_mod.register_dispatch_waiter(ent_slug, session_id, turn_id)
            last_keepalive_m = wait_started_m
            max_active_wait = max(
                float(companion_cfg.typing_dispatch_delay_seconds),
                float(companion_cfg.typing_reassess_delay_seconds)
                * max(1, int(companion_cfg.typing_reassess_max_checks)),
            )
            try:
                burst_rec = _ts_mod.get_burst_countdown(ent_slug, session_id)
                if burst_rec is not None:
                    burst_started_m = float(burst_rec["started_m"])
                    burst_ceiling_m = float(burst_rec["ceiling_m"])
                    init_deadline = min(burst_ceiling_m, float(burst_rec["deadline_m"]))
                    burst_msg_count = int(burst_rec["count"])
                else:
                    burst_ceiling_m = wait_started_m + max_active_wait
                    init_deadline = wait_started_m + float(companion_cfg.typing_dispatch_delay_seconds)

                # Stage 1: burst countdown with diminishing per-message additions.
                while True:
                    remaining = init_deadline - time.monotonic()
                    if remaining <= 0:
                        break
                    if wait_ev.wait(timeout=min(0.15, remaining)):
                        con_cancel = open_turns_db()
                        try:
                            cancel_pending_turn(con_cancel, turn_id)
                        finally:
                            con_cancel.close()
                        yield format_sse_event(
                            "done",
                            '<span data-turn-status="superseded"></span>',
                        )
                        return
                    now_m = time.monotonic()
                    if (now_m - last_keepalive_m) >= 1.5:
                        last_keepalive_m = now_m
                        yield ": keepalive\n\n"
                if burst_msg_count > 1 and time.monotonic() >= burst_ceiling_m - 0.05:
                    hit_burst_wait_ceiling = True

                # Stage 2: while actively typing/editing (char_count > 0 and recent keystroke),
                # keep waiting quietly in pure Python until they send, clear to 0, pause past
                # idle grace, or hit the configured single-box typing ceiling (e.g. 48s).
                typing_hold_started_m = time.monotonic()
                idle_grace = max(0.05, float(_ts_mod.ACTIVE_TYPING_IDLE_GRACE_SECONDS))
                while True:
                    live_snap = _ts_mod.read_typing_snapshot(
                        ent_slug, session_id, speaker.username
                    )
                    if (
                        not live_snap.enabled
                        or live_snap.stale
                        or (live_snap.char_count or 0) <= 0
                    ):
                        break
                    now_m = time.monotonic()
                    typing_waited = now_m - typing_hold_started_m
                    if typing_waited >= max_active_wait:
                        hit_active_wait_ceiling = True
                        break
                    idle_s = max(0.0, time.time() - float(live_snap.updated_at))
                    if idle_s >= idle_grace:
                        break
                    held_for_active_typing = True
                    step = min(
                        0.25,
                        max(0.02, idle_grace - idle_s),
                        max(0.02, max_active_wait - typing_waited),
                    )
                    if wait_ev.wait(timeout=step):
                        con_cancel = open_turns_db()
                        try:
                            cancel_pending_turn(con_cancel, turn_id)
                        finally:
                            con_cancel.close()
                        yield format_sse_event(
                            "done",
                            '<span data-turn-status="superseded"></span>',
                        )
                        return
                    now_m = time.monotonic()
                    if (now_m - last_keepalive_m) >= 1.5:
                        last_keepalive_m = now_m
                        yield ": keepalive\n\n"
            finally:
                _ts_mod.unregister_dispatch_waiter(ent_slug, session_id, turn_id)

            con_chk = open_turns_db()
            try:
                still_row = get_turn(con_chk, turn_id)
            finally:
                con_chk.close()
            if still_row is None or still_row.get("status") != "pending":
                yield format_sse_event(
                    "done",
                    '<span data-turn-status="superseded"></span>',
                )
                return
            _ts_mod.clear_burst_countdown(ent_slug, session_id)

        typing_snap = None
        if typing_enabled_for_turn:
            from companion.engine.typing_state import read_typing_snapshot

            typing_snap = read_typing_snapshot(ent_slug, session_id, speaker.username)
            hold_notes: list[str] = []
            if hit_burst_wait_ceiling:
                burst_span_int = max(1, int(round(time.monotonic() - burst_started_m)))
                hold_notes.append(
                    f"burst wait ceiling reached after {burst_msg_count} messages ({burst_span_int}s)"
                )
            if (
                held_for_active_typing
                and typing_snap.enabled
                and not typing_snap.stale
                and (typing_snap.char_count or 0) > 0
            ):
                total_waited_int = max(1, int(round(time.monotonic() - typing_hold_started_m)))
                if hit_active_wait_ceiling:
                    hold_notes.append(
                        f"actively typing for {total_waited_int}s; max pre-read hold ceiling reached — "
                        "you may answer or call mark_read_no_reply(silence_kind='buffering') to rest passively"
                    )
                else:
                    idle_int = max(1, int(round(max(0.0, time.time() - float(typing_snap.updated_at)))))
                    hold_notes.append(
                        f"held {total_waited_int}s while typing, now paused ~{idle_int}s"
                    )
            if hold_notes:
                typing_snap = typing_snap.with_hold_note("; ".join(hold_notes))

        debug_flag_enabled = is_native_thinking_debug_enabled()
        track_thinking = speaker.is_primary and debug_flag_enabled
        if track_thinking:
            start_thinking_turn(
                turn_id=turn_id,
                session_id=session_id,
                chip_id=tier_cfg.chip_id,
                model=tier_cfg.model,
                turn_mode=selected_mode,
                started_at_utc=str(turn_row.get("created_at_utc") or ""),
                is_summary=(tier_cfg.provider == "gemini"),
            )
        event_q: queue.Queue[tuple[str, Any]] = queue.Queue()

        def _turn_worker() -> None:
            try:
                for ev in run_turn(
                    session_id=session_id,
                    turn_id=turn_id,
                    tier_id=tier_id,
                    turn_mode=selected_mode,
                    speaker=speaker,
                    client=client,
                    models_cfg=models_cfg,
                    extra_tool_schemas=extra_schemas,
                    extra_tool_handlers=extra_handlers,
                    include_thoughts=speaker.is_primary,
                    native_thinking_debug=debug_flag_enabled,
                    typing_snapshot=typing_snap,
                ):
                    event_q.put(("ev", ev))
                event_q.put(("end", None))
            except BaseException as exc:
                event_q.put(("err", exc))

        worker_ctx = contextvars.copy_context()
        threading.Thread(target=worker_ctx.run, args=(_turn_worker,), daemon=True).start()

        try:
            while True:
                try:
                    kind, payload = event_q.get(timeout=15.0)
                except queue.Empty:
                    yield ": keepalive\n\n"
                    continue
                if kind == "end":
                    break
                if kind == "err":
                    raise payload
                ev = payload
                if ev.event == "portrait":
                    state = ev.data["state"]
                    if state == "thinking" and not dispatch_delay_active:
                        continue
                    portrait_html = _render_portrait_partial(
                        state,
                        companion_name=companion_cfg.effective_name,
                        portrait_scale=companion_cfg.portrait_scale,
                    )
                    yield format_sse_event("portrait", portrait_html)
                elif ev.event == "shadow":
                    shadow_html = _render_shadow_partial(
                        shadow_note=ev.data.get("shadow_note", ""),
                        chip_id=tier_cfg.chip_id,
                        model=tier_cfg.model,
                        endpoint=tier_cfg.endpoint,
                    )
                    yield format_sse_event("shadow", shadow_html)
                elif ev.event == "thought":
                    if track_thinking:
                        r_idx = int(ev.data.get("round_index", 0))
                        t_text = str(ev.data.get("text") or "")
                        is_sum = bool(ev.data.get("is_summary", False))
                        append_thinking_chunk(
                            turn_id,
                            round_index=r_idx,
                            text=t_text,
                            is_summary=is_sum,
                        )
                        yield format_sse_event(
                            "thought",
                            json.dumps(
                                {
                                    "turn_id": turn_id,
                                    "round_index": r_idx,
                                    "text": t_text,
                                    "is_summary": is_sum,
                                },
                                ensure_ascii=False,
                            ),
                        )
                elif ev.event == "reaction":
                    yield format_sse_event("reaction", json.dumps(ev.data, ensure_ascii=False))
                elif ev.event == "token":
                    chunk_html = _format_token_chunk_html(ev.data["text"])
                    if ev.data.get("replay"):
                        yield format_sse_event("replay_reset", "1")
                    yield format_sse_event("token", chunk_html)
                elif ev.event == "done":
                    if ev.data.get("status") == "read_no_reply":
                        sk_val = str(ev.data.get("silence_kind") or "")
                        reassess_attr = ""
                        if typing_enabled_for_turn and sk_val in ("buffering", "waiting"):
                            from companion.engine.typing_state import schedule_buffering_reassessment

                            init_cnt = int(ev.data.get("typing_char_count") or 0)
                            init_ts = str(ev.data.get("typing_checked_at_utc") or "")
                            reassess_delay = float(companion_cfg.typing_reassess_delay_seconds)
                            reassess_max = int(companion_cfg.typing_reassess_max_checks)
                            reassess_attr = f' data-reassess-ms="{int(reassess_delay * 1000)}"'

                            def _resolve_reassessment(final_snap: Any, meta: dict[str, Any]) -> None:
                                with entity_context(active_entity):
                                    con_r = open_turns_db()
                                    try:
                                        now_r = time.time()
                                        asst_r = create_turn(
                                            con_r,
                                            session_id=session_id,
                                            role="assistant",
                                            speaker=companion_cfg.name,
                                            status="pending",
                                            content="",
                                            shadow_note="",
                                            emotion="neutral",
                                            chip_id=tier_id,
                                            started_at=now_r,
                                            speaker_username_at_turn=speaker.username,
                                            trust_tier_at_turn=speaker.trust_tier,
                                        )
                                        r_tid = str(asst_r["turn_id"])
                                    finally:
                                        con_r.close()
                                    try:
                                        for _r_ev in run_turn(
                                            session_id=session_id,
                                            turn_id=r_tid,
                                            tier_id=tier_id,
                                            turn_mode=selected_mode,
                                            speaker=speaker,
                                            client=client,
                                            models_cfg=models_cfg,
                                            extra_tool_schemas=extra_schemas,
                                            extra_tool_handlers=extra_handlers,
                                            include_thoughts=speaker.is_primary,
                                            native_thinking_debug=debug_flag_enabled,
                                            typing_snapshot=final_snap,
                                            typing_reassessment=meta,
                                        ):
                                            pass
                                    except Exception:
                                        pass

                            schedule_buffering_reassessment(
                                entity_slug=ent_slug,
                                session_id=session_id,
                                username=speaker.username,
                                initial_char_count=init_cnt,
                                initial_checked_at_utc=init_ts,
                                reassess_delay_seconds=reassess_delay,
                                max_checks=reassess_max,
                                resolve_fn=_resolve_reassessment,
                            )

                        yield format_sse_event(
                            "done",
                            f'<span data-turn-status="read_no_reply" data-silence-kind="{html.escape(sk_val)}"{reassess_attr}></span>',
                        )
                        continue
                    if ev.data.get("status") == "error":
                        yield format_sse_event(
                            "done",
                            html.escape("system error | format fallback (excluded from history & diary)"),
                        )
                        continue
                    final_content = str(ev.data.get("content") or "")
                    if final_content:
                        display_final = final_content
                        needs_display_replay = False
                        if bool(getattr(companion_cfg, "tool_turn_format_enabled", False)):
                            from companion.memory.format_failures import strip_literal_control_markup_for_display

                            cleaned_ctrl, ctrl_det = strip_literal_control_markup_for_display(display_final)
                            if ctrl_det.get("detected") and cleaned_ctrl != display_final:
                                display_final = cleaned_ctrl
                                needs_display_replay = True
                        if bool(getattr(companion_cfg, "em_dash_strip_enabled", False)):
                            from companion.engine.em_dash import strip_em_dashes

                            stripped_final, strip_stats = strip_em_dashes(display_final)
                            if int(strip_stats.get("stripped_count") or 0) > 0:
                                display_final = stripped_final
                                needs_display_replay = True
                        if needs_display_replay:
                            yield format_sse_event("replay_reset", "1")
                            yield format_sse_event(
                                "token",
                                _format_token_chunk_html(display_final),
                            )
                    done_tool_calls = ev.data.get("tool_calls") or []
                    if done_tool_calls:
                        final_shadow_html = _render_shadow_partial(
                            shadow_note=ev.data.get("shadow_note", ""),
                            chip_id=ev.data.get("chip_id", tier_cfg.chip_id),
                            model=ev.data.get("model", tier_cfg.model),
                            endpoint=ev.data.get("endpoint", tier_cfg.endpoint),
                            tool_calls=done_tool_calls,
                        )
                        yield format_sse_event("shadow", final_shadow_html)
                    emotion_html = _render_emotion_partial(
                        emotion=ev.data.get("emotion", "neutral"),
                        emotion_reasoning=ev.data.get("emotion_reasoning", ""),
                        emotion_source=ev.data.get("emotion_source", ""),
                        opened_emotion=ev.data.get("opened_emotion", ""),
                    )
                    yield format_sse_event("emotion", emotion_html)
                    meta_html = _render_turn_meta(
                        chip_id=ev.data.get("chip_id", ""),
                        model=ev.data.get("model", ""),
                        emotion=ev.data.get("emotion", "neutral"),
                        created_at_utc=ev.data.get("created_at_utc", ""),
                        opened_emotion=ev.data.get("opened_emotion", ""),
                        emotion_source=ev.data.get("emotion_source", ""),
                    )
                    maybe_spawn_session_title_thread(
                        session_id=session_id,
                        initial_title=sess_row["title"],
                        user_prompt=opening_user_prompt,
                        assistant_reply=ev.data.get("content", ""),
                        models_cfg=models_cfg,
                        client=client,
                    )
                    yield format_sse_event("done", meta_html)
        except SessionLockedError as exc:
            err_msg = f"[Session busy: {exc}]"
            yield format_sse_event("token", _format_token_chunk_html(err_msg))
            yield format_sse_event(
                "portrait",
                _render_portrait_partial(
                    "guarded",
                    companion_name=companion_cfg.effective_name,
                    portrait_scale=companion_cfg.portrait_scale,
                ),
            )
            yield format_sse_event("done", html.escape("system error | session locked"))
        except Exception as exc:
            err_msg = f"[Turn failed: {exc}]"
            log_companion_event(
                category="turn",
                level="error",
                message=f"Turn {turn_id} failed on {tier_cfg.chip_id} ({tier_cfg.model}): {exc}",
                detail={
                    "turn_id": turn_id,
                    "session_id": session_id,
                    "chip_id": tier_cfg.chip_id,
                    "model": tier_cfg.model,
                    "endpoint": tier_cfg.endpoint,
                    "error": str(exc),
                },
            )
            tcon = open_turns_db()
            try:
                complete_turn(
                    tcon,
                    turn_id,
                    status="error",
                    content=err_msg,
                    shadow_note="Turn aborted due to runtime error.",
                    emotion="neutral",
                    chip_id=tier_cfg.chip_id,
                    model=tier_cfg.model,
                    endpoint=tier_cfg.endpoint,
                    prompt_tokens=0,
                    completion_tokens=0,
                )
            finally:
                tcon.close()
            yield format_sse_event("token", _format_token_chunk_html(err_msg))
            yield format_sse_event(
                "portrait",
                _render_portrait_partial(
                    "neutral",
                    companion_name=companion_cfg.effective_name,
                    portrait_scale=companion_cfg.portrait_scale,
                ),
            )
            yield format_sse_event("done", html.escape("system error | excluded from history & diary"))
        finally:
            if track_thinking:
                finish_thinking_turn(turn_id)

    response = AsyncSafeStreamingHttpResponse(_event_stream(), content_type="text/event-stream")
    response["Cache-Control"] = "no-cache"
    response["X-Accel-Buffering"] = "no"
    return response


# ---------------------------------------------------------------------------
# Primary-user-only sidebar drawers: Pending Drafts, Private Diary, Shelf
# ---------------------------------------------------------------------------


def _drafts_drawer_context(*, notice: str = "", error: str = "") -> dict[str, Any]:
    cfg = load_companion_config()
    all_drafts = list_drafts()
    all_changes = list_autonomous_changes(limit=30)
    return {
        "companion_name": cfg.effective_name,
        "primary_display_name": cfg.primary_display_name,
        "grouped_pending_drafts": list_drafts_grouped_by_target(status="pending"),
        "pending_drafts": [d for d in all_drafts if d.get("status") == "pending"],
        "denied_drafts": [d for d in all_drafts if d.get("status") == "denied_justified"],
        "reviewed_drafts": [
            d
            for d in all_drafts
            if d.get("status") not in ("pending", "denied_justified")
        ][:10],
        "unreviewed_changes": [c for c in all_changes if c.get("review_status") == "unreviewed"],
        "flagged_changes": [
            c for c in all_changes if c.get("review_status") in ("flagged_for_revision", "reverted")
        ],
        "acknowledged_changes": [
            c for c in all_changes if c.get("review_status") == "acknowledged"
        ][:10],
        "notice": notice,
        "error": error,
    }


@login_required
@require_primary_user
@require_GET
def drawer_drafts_view(request: HttpRequest) -> HttpResponse:
    return render(
        request,
        "companion/partials/_drawer_drafts.html",
        _drafts_drawer_context(),
    )


@login_required
@require_primary_user
@require_GET
def draft_diff_modal_view(request: HttpRequest, draft_id: str) -> HttpResponse:
    cfg = load_companion_config()
    try:
        preview = preview_draft_diff(draft_id)
    except FileNotFoundError as exc:
        return HttpResponseBadRequest(str(exc))
    except (PermissionError, ValueError, KeyError) as exc:
        draft = get_draft(draft_id)
        if draft is not None and request.headers.get("HX-Request") == "true":
            return render(
                request,
                "companion/partials/_draft_diff_modal.html",
                {
                    "companion_name": cfg.effective_name,
                    "primary_display_name": cfg.primary_display_name,
                    "draft": draft,
                    "draft_id": draft_id,
                    "target_path": str(draft.get("target_path") or ""),
                    "block_id": str(draft.get("block_id") or ""),
                    "diff_lines": [],
                    "has_changes": False,
                    "preview_error": str(exc),
                },
            )
        return HttpResponseBadRequest(str(exc))
    return render(
        request,
        "companion/partials/_draft_diff_modal.html",
        {
            **preview,
            "companion_name": cfg.effective_name,
            "primary_display_name": cfg.primary_display_name,
        },
    )


def _web_approver_context(
    request: HttpRequest,
    *,
    ref_type: str = "",
    ref_id: str = "",
    unattributed_reason: str = "",
) -> dict[str, Any]:
    """Extract server-verified Django user identity for web approval receipts (no silent 'host' default)."""
    from companion.guards.approval_receipts import build_source_ref

    user = getattr(request, "user", None)
    uname = str(getattr(user, "username", "") or "").strip()
    is_auth = bool(getattr(user, "is_authenticated", False))
    if not is_auth or not uname:
        raise PermissionError(
            "unauthenticated_web_approver: web approval requires an authenticated Django username"
        )
    src_ref = (
        build_source_ref(ref_type=ref_type, ref_id=ref_id)
        if (ref_type and str(ref_id or "").strip())
        else build_source_ref(
            unattributed_reason=unattributed_reason or "web_host_action_without_source_ref"
        )
    )
    return {
        "approver_username": uname,
        "approver_channel": "web_host",
        "approver_verified_by": "django_session_auth",
        "source_ref": src_ref,
    }


@login_required
@require_primary_user
@require_POST
def approve_draft_view(request: HttpRequest, draft_id: str) -> HttpResponse:
    notice = ""
    error = ""
    review_note = (request.POST.get("review_note") or "").strip()
    try:
        approver_ctx = _web_approver_context(
            request,
            ref_type="draft_id",
            ref_id=draft_id,
        )
        res = promote_draft(draft_id, review_note=review_note, **approver_ctx)
        backup_note = " (original backed up)" if res.get("backup_path") else ""
        notice = (
            f"Draft {draft_id} -> {res.get('status', 'promoted')} "
            f"({res.get('target_path', '')}){backup_note}."
        )
    except (FileNotFoundError, PermissionError, ValueError, KeyError, RuntimeError) as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_drafts.html",
        _drafts_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def reject_draft_view(request: HttpRequest, draft_id: str) -> HttpResponse:
    notice = ""
    error = ""
    review_note = (request.POST.get("review_note") or "").strip()
    try:
        res = reject_draft(
            draft_id,
            review_note=review_note,
            justified=True,
        )
        notice = (
            f"Draft {draft_id} -> {res.get('status', 'denied_justified')} "
            f"(sent to justified denied queue for {load_companion_config().effective_name}'s next self-reflection)."
        )
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_drafts.html",
        _drafts_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_GET
def change_diff_modal_view(request: HttpRequest, change_id: str) -> HttpResponse:
    cfg = load_companion_config()
    try:
        preview = preview_change_diff(change_id)
    except (FileNotFoundError, PermissionError, ValueError, KeyError) as exc:
        return HttpResponseBadRequest(str(exc))
    return render(
        request,
        "companion/partials/_change_diff_modal.html",
        {
            **preview,
            "companion_name": cfg.effective_name,
            "primary_display_name": cfg.primary_display_name,
        },
    )


@login_required
@require_primary_user
@require_POST
def acknowledge_change_view(request: HttpRequest, change_id: str) -> HttpResponse:
    notice = ""
    error = ""
    note = (request.POST.get("note") or "").strip()
    try:
        rec = acknowledge_change(change_id, note=note)
        notice = f"Change {rec['change_id']} ({rec['target_path']}) acknowledged."
    except (FileNotFoundError, ValueError) as exc:
        error = str(exc)
    return render(
        request,
        "companion/partials/_drawer_drafts.html",
        _drafts_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def flag_change_view(request: HttpRequest, change_id: str) -> HttpResponse:
    notice = ""
    error = ""
    comment = (request.POST.get("comment") or "").strip()
    try:
        rec = flag_change_for_revision(change_id, comment=comment)
        notice = (
            f"Change {rec['change_id']} ({rec['target_path']}) flagged for "
            f"{load_companion_config().effective_name}'s next self-reflection."
        )
    except (FileNotFoundError, ValueError) as exc:
        error = str(exc)
    return render(
        request,
        "companion/partials/_drawer_drafts.html",
        _drafts_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def revert_change_view(request: HttpRequest, change_id: str) -> HttpResponse:
    notice = ""
    error = ""
    reason = (request.POST.get("reason") or "").strip()
    try:
        approver_ctx = _web_approver_context(
            request,
            ref_type="change_id",
            ref_id=change_id,
        )
        rec = revert_change_to_backup(
            change_id,
            reason=reason,
            approver_username=approver_ctx["approver_username"],
            approver_channel=approver_ctx["approver_channel"],
            approver_verified_by=approver_ctx["approver_verified_by"],
        )
        notice = (
            f"Change {rec['change_id']} reverted from backup ({rec['target_path']}); "
            f"reason queued for {load_companion_config().effective_name}'s next reflection."
        )
    except (FileNotFoundError, PermissionError, ValueError) as exc:
        error = str(exc)
    return render(
        request,
        "companion/partials/_drawer_drafts.html",
        _drafts_drawer_context(notice=notice, error=error),
    )


def _diary_drawer_metadata_context(*, notice: str = "", error: str = "") -> dict[str, Any]:
    """Endpoint-enforced privacy: returns ONLY dates, counts, and status strings."""
    con = open_turns_db()
    try:
        unrecorded_count = count_unrecorded_turns(con)
    finally:
        con.close()
    return {
        "diary_dates": list_diary_summary(),
        "unrecorded_turn_count": unrecorded_count,
        "notice": notice,
        "error": error,
    }


@login_required
@require_primary_user
@require_GET
def drawer_diary_view(request: HttpRequest) -> HttpResponse:
    return render(
        request,
        "companion/partials/_drawer_diary.html",
        _diary_drawer_metadata_context(),
    )


@login_required
@require_primary_user
@require_POST
def write_diary_view(request: HttpRequest) -> HttpResponse:
    companion_cfg = load_companion_config()
    notice = ""
    error = ""
    try:
        # Human-triggered UI button pays via `premium`, while the decision prompt
        # and Azoth's freedom to WRITE or SKIP are 100% identical to self-tool.
        res = consider_diary_entry(
            trigger="user_prompt",
            explicit_user_tier="premium",
            client=get_llm_client(),
        )
        if res.wrote:
            notice = (
                f"{companion_cfg.name} chose to write a diary entry for {res.date_str} "
                f"({res.turns_recorded} message(s) recorded, chip={res.chip_id}, model={res.model})."
            )
        elif res.reason == "declined":
            notice = (
                f"{companion_cfg.name} reviewed {res.turns_considered} unrecorded message(s) "
                f"and chose to wait for now (chip={res.chip_id}, model={res.model})."
            )
        elif res.reason == "no_unrecorded_turns":
            notice = "No unrecorded messages since the last diary entry."
        elif res.reason == "busy":
            notice = "A diary check is already in progress."
        else:
            notice = f"No diary entry written ({res.reason})."
    except Exception as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_diary.html",
        _diary_drawer_metadata_context(notice=notice, error=error),
    )


def _shelf_drawer_context(*, notice: str = "", error: str = "") -> dict[str, Any]:
    shelf = load_shelf()
    cfg = load_companion_config()
    proposable = sorted(
        f
        for f in PROPOSABLE_SHELF_FILES
        if (f != "format.md" or cfg.format_shelf_enabled)
        and (f != "tryouts.md" or cfg.tryouts_draft_enabled)
    )
    from companion.memory.shelf_policy import list_entity_shelf_policy_rows

    return {
        "shelf": shelf,
        "primary_display_name": cfg.primary_display_name,
        "shelf_proposals": list_shelf_proposals()[:15],
        "proposable_files": proposable,
        "shelf_policy_rows": list_entity_shelf_policy_rows(),
        "notice": notice,
        "error": error,
    }


@login_required
@require_primary_user
@require_GET
def drawer_shelf_view(request: HttpRequest) -> HttpResponse:
    return render(
        request,
        "companion/partials/_drawer_shelf.html",
        _shelf_drawer_context(),
    )


@login_required
@require_primary_user
@require_GET
def house_shelf_clustering_view(request: HttpRequest) -> HttpResponse:
    """Shared house-level shelf draft/proposal clustering view (`sug_f6dd1d51a0ca`)."""
    from companion.memory.shelf_policy import summarize_shared_shelf_draft_clustering

    return JsonResponse(summarize_shared_shelf_draft_clustering())


def _config_drawer_context(*, notice: str = "", error: str = "") -> dict[str, Any]:
    from companion.config import DEFAULT_MESSAGE_PORTRAIT_CROP
    from companion.memory.shelf import parse_emotions_shelf

    cfg = load_companion_config()
    crop = dict(getattr(cfg, "message_portrait_crop", None) or DEFAULT_MESSAGE_PORTRAIT_CROP)

    # Collect previewable portrait states (neutral first, then talking_1, then allowed shelf emotions).
    state_order: list[str] = ["neutral", "talking_1"]
    try:
        for label in parse_emotions_shelf().keys():
            if label not in state_order:
                state_order.append(label)
    except Exception:
        pass

    preview_states: list[dict[str, str]] = []
    for st in state_order:
        url = resolve_portrait_url(st)
        if st == "neutral" or "no_portrait.png" not in url:
            preview_states.append({"state": st, "url": url})
    if not preview_states:
        preview_states.append({"state": "neutral", "url": resolve_portrait_url("neutral")})

    try:
        models_cfg = load_models_config()
        tier_options = [
            {"value": tid, "model": t.model}
            for tid, t in models_cfg.tiers.items()
        ]
        bg_default = models_cfg.background_jobs.get("self_reflection", "premium")
    except (ConfigError, OSError):
        tier_options = []
        bg_default = "premium"
    return {
        "companion_cfg": cfg,
        "companion_name": cfg.effective_name,
        "crop": crop,
        "default_crop": dict(DEFAULT_MESSAGE_PORTRAIT_CROP),
        "preview_states": preview_states,
        "default_preview_url": preview_states[0]["url"],
        "reflection_tier_options": tier_options,
        "reflection_bg_default_tier": bg_default,
        "notice": notice,
        "error": error,
    }


@login_required
@require_primary_user
@require_GET
def drawer_config_view(request: HttpRequest) -> HttpResponse:
    return render(
        request,
        "companion/partials/_drawer_config.html",
        _config_drawer_context(),
    )


@login_required
@require_primary_user
@require_POST
def save_companion_config_view(request: HttpRequest) -> HttpResponse:
    from companion.config import (
        ConfigError,
        save_companion_config_updates,
        validate_message_portrait_crop,
    )

    notice = ""
    error = ""
    try:
        crop = validate_message_portrait_crop(
            {
                "x": int(round(float(request.POST.get("crop_x", -98)))),
                "y": int(round(float(request.POST.get("crop_y", -56)))),
                "zoom": float(request.POST.get("crop_zoom", 1.0)),
            }
        )
        updates: dict[str, Any] = {
            "message_portrait_crop": crop,
            "portrait_scale": int(request.POST.get("portrait_scale", 1)),
            "timezone": (request.POST.get("timezone") or "UTC").strip(),
            "shelf_token_cap": int(request.POST.get("shelf_token_cap", 5000)),
            "max_cue_autoload": int(request.POST.get("max_cue_autoload", 2)),
            "associative_recall_mode": (
                request.POST.get("associative_recall_mode") or "shadow"
            ).strip().lower(),
            "associative_min_cosine": float(request.POST.get("associative_min_cosine", 0.62)),
            "associative_cold_min_cosine": float(
                request.POST.get("associative_cold_min_cosine", 0.78)
            ),
            "associative_max_stm": int(request.POST.get("associative_max_stm", 2)),
            "associative_max_ltm": int(request.POST.get("associative_max_ltm", 3)),
            "associative_max_tokens": int(request.POST.get("associative_max_tokens", 500)),
            "associative_warm_turns": int(request.POST.get("associative_warm_turns", 6)),
            "associative_dim_turns": int(request.POST.get("associative_dim_turns", 20)),
            "associative_adaptive_gating": request.POST.get("associative_adaptive_gating") == "on",
            "shadow_claim_anchor_trial": request.POST.get("shadow_claim_anchor_trial") == "on",
            "guest_readable_human_profile": (
                request.POST.get("guest_readable_human_profile") == "on"
            ),
            "typewriter_enabled": request.POST.get("typewriter_enabled") == "on",
            "mobile_sticky_portrait": request.POST.get("mobile_sticky_portrait") == "on",
            "format_shelf_enabled": request.POST.get("format_shelf_enabled") == "on",
            "tryouts_draft_enabled": request.POST.get("tryouts_draft_enabled") == "on",
            "read_no_reply_enabled": request.POST.get("read_no_reply_enabled") == "on",
            "typing_indicator_enabled": request.POST.get("typing_indicator_enabled") == "on",
            "typing_dispatch_delay_seconds": float(
                request.POST.get("typing_dispatch_delay_seconds", 2.5)
            ),
            "typing_reassess_delay_seconds": float(
                request.POST.get("typing_reassess_delay_seconds", 8.0)
            ),
            "typing_reassess_max_checks": int(
                request.POST.get("typing_reassess_max_checks", 6)
            ),
            "scratchpad_max_notes": int(
                request.POST.get("scratchpad_max_notes", 10)
            ),
            "scratchpad_max_chars_per_note": int(
                request.POST.get("scratchpad_max_chars_per_note", 600)
            ),
            "manual_reflection_tier": (
                request.POST.get("manual_reflection_tier") or ""
            ).strip(),
        }
        if updates["format_shelf_enabled"]:
            from companion.memory.shelf import FORMAT_SHELF_FILENAME, resolve_shelf_dir

            fmt_path = resolve_shelf_dir() / FORMAT_SHELF_FILENAME
            if not fmt_path.is_file():
                raise ConfigError(
                    f"Cannot enable format_shelf_enabled: required live shelf file missing ({fmt_path}). "
                    "Create data/shelf/format.md first."
                )
        if updates["tryouts_draft_enabled"]:
            from companion.memory.shelf import TRYOUTS_SHELF_FILENAME, resolve_shelf_dir

            tryouts_path = resolve_shelf_dir() / TRYOUTS_SHELF_FILENAME
            if not tryouts_path.is_file():
                raise ConfigError(
                    f"Cannot enable tryouts_draft_enabled: required live shelf file missing ({tryouts_path}). "
                    "Create data/shelf/tryouts.md first."
                )
        saved = save_companion_config_updates(updates)
        notice = (
            f"Saved config/companion.json for {saved.effective_name} "
            f"(message portrait crop: x={crop['x']}px, y={crop['y']}px, zoom={crop['zoom']:g}x)."
        )
    except (ValueError, TypeError, ConfigError) as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_config.html",
        _config_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def create_shelf_proposal_view(request: HttpRequest) -> HttpResponse:
    notice = ""
    error = ""
    filename = (request.POST.get("filename") or "").strip()
    proposed_content = request.POST.get("proposed_content") or ""
    rationale = (request.POST.get("rationale") or "").strip()
    cfg = load_companion_config()
    proposed_by = (request.POST.get("proposed_by") or cfg.primary_display_name).strip()
    try:
        rec = create_shelf_proposal(
            filename=filename,
            proposed_content=proposed_content,
            rationale=rationale,
            proposed_by=proposed_by,
        )
        notice = (
            f"Created shelf proposal {rec['proposal_id']} for {rec['target_path']} "
            f"({cfg.effective_name} will see it on the next turn before anything changes on disk)."
        )
    except (PermissionError, ValueError) as exc:
        error = str(exc)
    return render(
        request,
        "companion/partials/_drawer_shelf.html",
        _shelf_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def apply_shelf_proposal_view(request: HttpRequest, proposal_id: str) -> HttpResponse:
    notice = ""
    error = ""
    use_counter = str(request.POST.get("use_counter") or "").strip().lower() in ("1", "true", "yes")
    try:
        approver_ctx = _web_approver_context(
            request,
            ref_type="proposal_id",
            ref_id=proposal_id,
        )
        res = apply_shelf_proposal(proposal_id, use_counter=use_counter, **approver_ctx)
        backup_note = " (previous version backed up in data/backups/shelf/)" if res.get("backup_path") else ""
        notice = f"Applied proposal {proposal_id} to {res['target_path']}{backup_note}."
    except (FileNotFoundError, PermissionError, ValueError) as exc:
        error = str(exc)
    return render(
        request,
        "companion/partials/_drawer_shelf.html",
        _shelf_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def withdraw_shelf_proposal_view(request: HttpRequest, proposal_id: str) -> HttpResponse:
    notice = ""
    error = ""
    reason = (request.POST.get("reason") or "").strip()
    try:
        withdraw_shelf_proposal(proposal_id, reason=reason)
        notice = f"Withdrew shelf proposal {proposal_id}."
    except (FileNotFoundError, ValueError) as exc:
        error = str(exc)
    return render(
        request,
        "companion/partials/_drawer_shelf.html",
        _shelf_drawer_context(notice=notice, error=error),
    )


@login_required
@require_GET
def drawer_my_card_view(request: HttpRequest) -> HttpResponse:
    """Auditable read-only view of the currently signed-in user's own `people/<username>.json` card."""
    speaker = resolve_speaker_from_user(request.user)
    companion_cfg = load_companion_config()
    card = read_person_card(speaker.username)
    return render(
        request,
        "companion/partials/_drawer_my_card.html",
        {
            "companion_name": companion_cfg.name,
            "speaker": speaker,
            "card": card,
            "visibility_notice": format_card_visibility_notice(
                speaker.username,
                primary_display_name=companion_cfg.primary_display_name,
            ),
        },
    )


@login_required
@require_primary_user
@require_GET
def drawer_objections_view(request: HttpRequest) -> HttpResponse:
    return render(
        request,
        "companion/partials/_drawer_objections.html",
        {
            "open_objections": list_design_objections(status="open"),
            "responded_objections": [
                o for o in list_design_objections() if o.get("status") != "open"
            ][:15],
            "notice": "",
            "error": "",
        },
    )


@login_required
@require_primary_user
@require_POST
def respond_objection_view(request: HttpRequest, objection_id: str) -> HttpResponse:
    notice = ""
    error = ""
    status = (request.POST.get("status") or "acknowledged").strip()
    response_text = (request.POST.get("response_text") or "").strip()
    try:
        res = respond_to_objection(
            objection_id,
            status=status,
            response_text=response_text,
        )
        notice = f"Objection {res['objection_id']} marked {res['status']}."
    except (FileNotFoundError, ValueError) as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_objections.html",
        {
            "open_objections": list_design_objections(status="open"),
            "responded_objections": [
                o for o in list_design_objections() if o.get("status") != "open"
            ][:15],
            "notice": notice,
            "error": error,
        },
    )


def _suggestions_drawer_context(
    *,
    class_filter: str = "",
    pref_filter: str = "",
    scope_filter: str = "",
    notice: str = "",
    error: str = "",
) -> dict[str, Any]:
    clean_cls = class_filter if class_filter in VALID_SUGGESTION_CLASSES else ""
    clean_pref = pref_filter if pref_filter in VALID_PARTICIPATION_PREFS else ""
    clean_scope = scope_filter if scope_filter in ("shared", "paused") else ""
    all_open = list_suggestions(
        status="open",
        suggestion_class=clean_cls or None,
        participation_preference=clean_pref or None,
        include_house_shared=True,
    )
    all_items = list_suggestions(
        suggestion_class=clean_cls or None,
        participation_preference=clean_pref or None,
        include_house_shared=True,
    )
    if clean_scope == "shared":
        filtered_open = [s for s in all_open if s.get("shared_visibility")]
        filtered_responded = [
            s for s in all_items if s.get("status") != "open" and s.get("shared_visibility")
        ][:15]
    elif clean_scope == "paused":
        filtered_open = [s for s in all_open if s.get("review_paused_for_host")]
        filtered_responded = []
    else:
        filtered_open = all_open
        filtered_responded = [s for s in all_items if s.get("status") != "open"][:15]

    all_open_unfiltered = list_suggestions(status="open", include_house_shared=True)
    open_counts_by_class = {
        cls: sum(1 for s in all_open_unfiltered if s.get("class") == cls)
        for cls in ("defect", "improvement", "unsure")
    }
    return {
        "open_suggestions": filtered_open,
        "responded_suggestions": filtered_responded,
        "triage_summary": summarize_suggestion_triage(),
        "open_counts_by_class": open_counts_by_class,
        "house_entities": list_house_review_entities(),
        "shared_open_count": sum(1 for s in all_open_unfiltered if s.get("shared_visibility")),
        "paused_for_host_count": sum(
            1 for s in all_open_unfiltered if s.get("review_paused_for_host")
        ),
        "active_class_filter": clean_cls,
        "active_pref_filter": clean_pref,
        "active_scope_filter": clean_scope,
        "notice": notice,
        "error": error,
    }


@login_required
@require_primary_user
@require_GET
def drawer_suggestions_view(request: HttpRequest) -> HttpResponse:
    class_filter = (request.GET.get("class") or "").strip().lower()
    pref_filter = (request.GET.get("pref") or "").strip().lower()
    scope_filter = (request.GET.get("scope") or "").strip().lower()
    return render(
        request,
        "companion/partials/_drawer_suggestions.html",
        _suggestions_drawer_context(
            class_filter=class_filter,
            pref_filter=pref_filter,
            scope_filter=scope_filter,
        ),
    )


@login_required
@require_primary_user
@require_POST
def create_suggestion_view(request: HttpRequest) -> HttpResponse:
    notice = ""
    error = ""
    title = (request.POST.get("title") or "").strip()
    body = (request.POST.get("suggestion") or "").strip()
    rationale = (request.POST.get("rationale") or "").strip()
    suggestion_class = (request.POST.get("suggestion_class") or "improvement").strip().lower()
    shared_visibility = (request.POST.get("shared_visibility") or "").strip().lower() in (
        "1",
        "true",
        "on",
        "yes",
    )
    request_review_from = (request.POST.get("request_review_from") or "").strip()
    request_note = (request.POST.get("request_note") or "").strip()
    try:
        res = create_host_suggestion(
            title=title,
            suggestion=body,
            rationale=rationale,
            suggestion_class=suggestion_class,
            shared_visibility=shared_visibility,
            request_review_from=request_review_from,
            request_note=request_note,
        )
        req = res.get("review_request") or {}
        if req:
            t_name = req.get("target_display_name") or req.get("target_slug") or request_review_from
            notice = f"Created suggestion {res['suggestion_id']} and requested review from {t_name}."
        else:
            notice = f"Created suggestion {res['suggestion_id']}."
    except (ValueError, PermissionError) as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_suggestions.html",
        _suggestions_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def request_suggestion_review_view(request: HttpRequest, suggestion_id: str) -> HttpResponse:
    notice = ""
    error = ""
    target_entity = (request.POST.get("target_entity") or "").strip()
    request_note = (request.POST.get("request_note") or "").strip()
    try:
        res = request_suggestion_review(
            suggestion_id,
            target=target_entity,
            request_note=request_note,
            requester_kind="host",
        )
        req = res.get("review_request") or {}
        t_name = req.get("target_display_name") or req.get("target_slug") or target_entity
        notice = f"Review requested from {t_name} for suggestion {res['suggestion_id']}."
    except (FileNotFoundError, ValueError, PermissionError) as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_suggestions.html",
        _suggestions_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def accept_suggestion_review_view(request: HttpRequest, suggestion_id: str) -> HttpResponse:
    notice = ""
    error = ""
    host_note = (request.POST.get("host_note") or "").strip()
    try:
        res = accept_paused_suggestion_review(
            suggestion_id,
            host_note=host_note,
        )
        notice = f"Accepted review note on {res['suggestion_id']}; pause cleared."
    except (FileNotFoundError, ValueError, PermissionError) as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_suggestions.html",
        _suggestions_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def respond_suggestion_view(request: HttpRequest, suggestion_id: str) -> HttpResponse:
    notice = ""
    error = ""
    status = (request.POST.get("status") or "acknowledged").strip()
    response_text = (request.POST.get("response_text") or "").strip()
    raw_held = (request.POST.get("preference_held") or "").strip().lower()
    preference_held: bool | None = None
    if raw_held == "true":
        preference_held = True
    elif raw_held == "false":
        preference_held = False
    outcome_note = (request.POST.get("outcome_note") or "").strip()
    try:
        res = respond_to_suggestion(
            suggestion_id,
            status=status,
            response_text=response_text,
            preference_held=preference_held,
            outcome_note=outcome_note,
        )
        notice = f"Suggestion {res['suggestion_id']} marked {res['status']}."
    except (FileNotFoundError, ValueError) as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_suggestions.html",
        _suggestions_drawer_context(notice=notice, error=error),
    )


def _read_vector_health_summary() -> dict[str, Any]:
    """Read-only Vector Health summary for the primary host's Reflection drawer (0 LLM calls, zero diary prose)."""
    summary: dict[str, Any] = {
        "available": False,
        "stm_count": 0,
        "active_ltm_count": 0,
        "active_pointers": 0,
        "disk_active_claims": 0,
        "unindexed_claims": 0,
        "coverage_pct": 100,
        "cue_descriptor_count": 0,
        "last_pointer_created_utc": "",
        "contradiction_links": 0,
        "aged_contradictions_14d": 0,
        "last_nrem": None,
    }
    try:
        from companion.memory.library import list_library_blocks_safe

        disk_blocks, _ = list_library_blocks_safe(include_people=True)
        summary["disk_active_claims"] = sum(
            1 for b in disk_blocks for c in b.claims if c.status == "active"
        )
    except Exception:
        pass
    try:
        vcon = open_vectors_db(readonly=True)
        try:
            summary["available"] = True
            summary["stm_count"] = int(vcon.execute("SELECT COUNT(*) FROM stm_memories").fetchone()[0])
            summary["active_ltm_count"] = int(
                vcon.execute("SELECT COUNT(*) FROM ltm_memories WHERE status = 'active'").fetchone()[0]
            )
            summary["active_pointers"] = int(
                vcon.execute(
                    "SELECT COUNT(*) FROM ltm_memories "
                    "WHERE status = 'active' AND source_block_id != '' AND source_claim_id != '' "
                    "  AND kind IN ('library_pointer', 'mistake_pointer', 'belief_pointer')"
                ).fetchone()[0]
            )
            summary["cue_descriptor_count"] = int(
                vcon.execute(
                    "SELECT COUNT(*) FROM ltm_memories "
                    "WHERE status = 'active' AND kind = 'cue_descriptor'"
                ).fetchone()[0]
            )
            last_ptr_row = vcon.execute(
                "SELECT MAX(created_at_utc) FROM ltm_memories "
                "WHERE status = 'active' AND source_block_id != '' AND source_claim_id != '' "
                "  AND kind IN ('library_pointer', 'mistake_pointer', 'belief_pointer')"
            ).fetchone()
            summary["last_pointer_created_utc"] = str((last_ptr_row[0] if last_ptr_row else "") or "")
            disk_n = int(summary["disk_active_claims"])
            ptr_n = int(summary["active_pointers"])
            summary["unindexed_claims"] = max(0, disk_n - ptr_n)
            summary["coverage_pct"] = int(round((ptr_n / disk_n) * 100.0)) if disk_n > 0 else 100
            summary["contradiction_links"] = int(
                vcon.execute(
                    "SELECT COUNT(*) FROM ltm_links WHERE link_type = 'contradicts'"
                ).fetchone()[0]
            )
            cutoff_14d = (
                dt.datetime.now(dt.timezone.utc) - dt.timedelta(days=14)
            ).strftime("%Y-%m-%dT%H:%M:%SZ")
            summary["aged_contradictions_14d"] = int(
                vcon.execute(
                    "SELECT COUNT(*) FROM ltm_links l "
                    "JOIN ltm_memories a ON l.src_id = a.id "
                    "JOIN ltm_memories b ON l.dst_id = b.id "
                    "WHERE l.link_type = 'contradicts' AND a.status = 'active' "
                    "  AND b.status = 'active' AND l.created_at_utc <= ?",
                    (cutoff_14d,),
                ).fetchone()[0]
            )
            run_row = vcon.execute(
                "SELECT started_at_utc, stm_processed, ltm_created, links_upserted, detail_json "
                "FROM consolidation_runs WHERE stage = 'nrem' "
                "ORDER BY started_at_utc DESC, rowid DESC LIMIT 1"
            ).fetchone()
            if run_row is not None:
                detail_obj = {}
                try:
                    detail_obj = json.loads(str(run_row["detail_json"] or "{}"))
                except ValueError:
                    detail_obj = {}
                summary["last_nrem"] = {
                    "created_at_utc": run_row["started_at_utc"],
                    "clusters_evaluated": int(detail_obj.get("clusters_evaluated", 0) or 0),
                    "promoted_count": int(run_row["ltm_created"] or 0),
                    "contradictions_linked": int(run_row["links_upserted"] or 0),
                    "stm_pruned": int(detail_obj.get("stm_pruned", 0) or 0),
                }
        finally:
            vcon.close()
    except Exception:
        pass
    return summary


def _read_recent_reading_entries(limit: int = 12) -> list[dict[str, Any]]:
    try:
        blk = load_library_block("reading_log")
        if blk is None:
            return []
        rows = [c.to_dict() for c in blk.claims if c.status == "active"]
        rows.sort(key=lambda d: str(d.get("timestamp_utc") or ""), reverse=True)
        return rows[: max(0, int(limit))]
    except Exception:
        return []


def _resolve_manual_reflection_tier(
    companion_cfg: Any,
    models_cfg: Any,
    *,
    requested_tier: str = "",
) -> str:
    """Resolve the tier for `Ask to Self-Reflect` (`POST tier` -> `companion.json` -> `models.json`)."""
    fallback = str(models_cfg.background_jobs.get("self_reflection", "premium") or "premium").strip()
    if fallback not in models_cfg.tiers:
        fallback = (
            models_cfg.default_chat_tier
            if models_cfg.default_chat_tier in models_cfg.tiers
            else next(iter(models_cfg.tiers.keys()))
        )
    candidate = str(requested_tier or "").strip()
    if not candidate:
        candidate = str(getattr(companion_cfg, "manual_reflection_tier", "") or "").strip()
    if not candidate:
        return fallback
    resolved = resolve_chat_tier(candidate, allowed_tiers=models_cfg.tiers)
    if resolved not in models_cfg.tiers:
        raise ConfigError(f"Configured reflection tier {resolved!r} is not defined in models.json.")
    return resolved


def _reflection_drawer_context(
    *,
    notice: str = "",
    error: str = "",
    outcomes: list[dict[str, Any]] | None = None,
    selected_tier: str = "",
) -> dict[str, Any]:
    companion_cfg = load_companion_config()
    try:
        models_cfg = load_models_config()
        reflection_tier_options = [
            {"value": tid, "model": t.model}
            for tid, t in models_cfg.tiers.items()
        ]
        try:
            effective_reflection_tier = _resolve_manual_reflection_tier(
                companion_cfg,
                models_cfg,
                requested_tier=selected_tier,
            )
        except ConfigError:
            effective_reflection_tier = str(
                models_cfg.background_jobs.get("self_reflection", "premium") or "premium"
            )
    except (ConfigError, OSError):
        reflection_tier_options = []
        effective_reflection_tier = str(
            getattr(companion_cfg, "manual_reflection_tier", "") or "premium"
        )
    con = open_turns_db()
    try:
        unreflected_count = count_unreflected_turns(con)
        unrecorded_diary_count = count_unrecorded_turns(con)
        unanswered_reachout_count = get_unanswered_reachout_count(con)
        presence_override = _get_host_presence_override(con)
    finally:
        con.close()

    pulse_info = None
    pulse_modules: list[dict[str, Any]] = []
    try:
        pulse_modules = get_pulse_status()
        for row in pulse_modules:
            if row["module"] == "self_reflection":
                pulse_info = row
                break
    except Exception:
        pulse_info = None
        pulse_modules = []

    try:
        ro_cfg = load_reachout_config()
    except Exception:
        ro_cfg = None

    try:
        security_cfg = load_security_config()
    except Exception:
        security_cfg = None

    carryover_items = load_carryover_items()
    active_threads = list_active_threads()
    flagged_count = len(list_autonomous_changes(awaiting_companion_only=True))
    idle_s = get_host_idle_seconds()
    return {
        "unreflected_turn_count": unreflected_count,
        "unrecorded_diary_count": unrecorded_diary_count,
        "denied_draft_count": len(list_drafts(status="denied_justified")),
        "flagged_change_count": flagged_count,
        "carryover_items": carryover_items,
        "carryover_cap": MAX_CARRYOVER_ITEMS,
        "active_threads": active_threads,
        "presence_override": presence_override,
        "reachout_config": ro_cfg,
        "unanswered_reachout_count": unanswered_reachout_count,
        "host_idle_minutes": int(idle_s // 60) if idle_s is not None else None,
        "reachout_audit": list_reachout_audit(limit=12),
        "pulse_info": pulse_info,
        "pulse_modules": pulse_modules,
        "security_config": security_cfg,
        "scanner_enabled": bool(
            security_cfg is not None and security_cfg.injection_scanner.enabled
        ),
        "allowlist_enabled": bool(
            security_cfg is None or security_cfg.allowlist_enabled
        ),
        "taint_write_policy": (
            security_cfg.taint_write_policy if security_cfg is not None else "block"
        ),
        "browsing_caps_bypass_active": bool(
            security_cfg is not None and security_cfg.browsing_caps_bypass.is_active()
        ),
        "browsing_caps_bypass_remaining_min": (
            security_cfg.browsing_caps_bypass.remaining_minutes()
            if security_cfg is not None
            else None
        ),
        "browsing_caps_bypass_expires_utc": (
            security_cfg.browsing_caps_bypass.expires_at_utc
            if security_cfg is not None
            else ""
        ),
        "dream_candidates": list_dream_candidates(status="awaiting_waking_endorsement"),
        "vector_health": _read_vector_health_summary(),
        "browser_status": read_browser_status_summary(),
        "recent_readings": _read_recent_reading_entries(limit=12),
        "permanence_switched_off": is_workload_switched_off("permanence"),
        "dream_nrem_switched_off": is_workload_switched_off("dream_nrem"),
        "dream_rem_switched_off": is_workload_switched_off("dream_rem"),
        "mailbox_switched_off": is_workload_switched_off("mailbox"),
        "mailbox_health": inspect_mailbox_health(),
        "nightmares_status": get_nightmares_safety_status(),
        "nightmare_waking_reviews": list_waking_reviews(status="open"),
        "decision_stats": summarize_decision_stats(),
        "reflection_tier_options": reflection_tier_options,
        "selected_reflection_tier": effective_reflection_tier,
        "outcomes": outcomes or [],
        "notice": notice,
        "error": error,
    }


@login_required
@require_primary_user
@require_GET
def drawer_reflection_view(request: HttpRequest) -> HttpResponse:
    section = (request.GET.get("section") or "all").strip().lower()
    if section not in {"all", "pulses", "memory", "audit", "security"}:
        section = "all"
    ctx = _reflection_drawer_context()
    ctx["reflection_section"] = section
    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        ctx,
    )


@login_required
@require_primary_user
@require_GET
def drawer_hub_view(request: HttpRequest, hub_slug: str) -> HttpResponse:
    slug = str(hub_slug or "").strip().lower()
    requested_sub = (request.GET.get("sub") or "").strip().lower()
    cfg = load_companion_config()
    ent = get_active_entity()
    kw = {"entity_slug": ent.slug} if ent else {}
    prefix = "companion:room:" if ent else "companion:"
    refl_base = reverse(f"{prefix}drawer_reflection", kwargs=kw)

    def _render_refl_section(sec: str) -> str:
        ctx = _reflection_drawer_context()
        ctx["reflection_section"] = sec
        return render_to_string(
            "companion/partials/_drawer_reflection.html", ctx, request=request
        )

    if slug == "review":
        draft_count = len(list_drafts(status="pending")) + len(
            list_autonomous_changes(review_status="unreviewed")
        )
        sug_count = len(list_suggestions(status="open"))
        obj_count = len(list_design_objections(status="open"))
        sub_tabs = [
            {
                "id": "drafts",
                "label": "Drafts & Changes",
                "url": reverse(f"{prefix}drawer_drafts", kwargs=kw),
                "badge": str(draft_count),
                "attention": draft_count > 0,
                "render": lambda: drawer_drafts_view(request).content.decode("utf-8"),
            },
            {
                "id": "suggestions",
                "label": "Suggestions",
                "url": reverse(f"{prefix}drawer_suggestions", kwargs=kw),
                "badge": str(sug_count),
                "attention": sug_count > 0,
                "render": lambda: drawer_suggestions_view(request).content.decode("utf-8"),
            },
            {
                "id": "objections",
                "label": "Objections",
                "url": reverse(f"{prefix}drawer_objections", kwargs=kw),
                "badge": str(obj_count),
                "attention": obj_count > 0,
                "render": lambda: drawer_objections_view(request).content.decode("utf-8"),
            },
        ]
        title = "Review"
    elif slug == "mind":
        sub_tabs = [
            {
                "id": "pulses",
                "label": "Status & Pulses",
                "url": f"{refl_base}?section=pulses",
                "badge": "",
                "attention": False,
                "render": lambda: _render_refl_section("pulses"),
            },
            {
                "id": "memory",
                "label": "Memory & Threads",
                "url": f"{refl_base}?section=memory",
                "badge": "",
                "attention": False,
                "render": lambda: _render_refl_section("memory"),
            },
            {
                "id": "audit",
                "label": "Audit & Stats",
                "url": f"{refl_base}?section=audit",
                "badge": "",
                "attention": False,
                "render": lambda: _render_refl_section("audit"),
            },
        ]
        title = "Mind & Pulses"
    elif slug == "shelf":
        sub_tabs = [
            {
                "id": "shelf",
                "label": "Shelf",
                "url": reverse(f"{prefix}drawer_shelf", kwargs=kw),
                "badge": "",
                "attention": False,
                "render": lambda: drawer_shelf_view(request).content.decode("utf-8"),
            },
            {
                "id": "diary",
                "label": "Private Diary",
                "url": reverse(f"{prefix}drawer_diary", kwargs=kw),
                "badge": "",
                "attention": False,
                "render": lambda: drawer_diary_view(request).content.decode("utf-8"),
            },
            {
                "id": "my_card",
                "label": "My Card",
                "url": reverse(f"{prefix}drawer_my_card", kwargs=kw),
                "badge": "",
                "attention": False,
                "render": lambda: drawer_my_card_view(request).content.decode("utf-8"),
            },
        ]
        title = "Shelf & Diary"
    elif slug == "mailbox":
        sub_tabs = [
            {
                "id": "mailbox",
                "label": "Peer Mailbox",
                "url": reverse(f"{prefix}drawer_mailbox", kwargs=kw),
                "badge": "",
                "attention": False,
                "render": lambda: drawer_mailbox_view(request).content.decode("utf-8"),
            },
        ]
        title = "Mailbox"
    elif slug == "room":
        sub_tabs = [
            {
                "id": "config",
                "label": "Portrait & Config",
                "url": reverse(f"{prefix}drawer_config", kwargs=kw),
                "badge": "",
                "attention": False,
                "render": lambda: drawer_config_view(request).content.decode("utf-8"),
            },
            {
                "id": "guests",
                "label": "Guest Access",
                "url": reverse(f"{prefix}drawer_guests", kwargs=kw),
                "badge": "",
                "attention": False,
                "render": lambda: drawer_guests_view(request).content.decode("utf-8"),
            },
            {
                "id": "security",
                "label": "Security & Alerts",
                "url": f"{refl_base}?section=security",
                "badge": "",
                "attention": False,
                "render": lambda: _render_refl_section("security"),
            },
        ]
        if is_native_thinking_debug_enabled():
            sub_tabs.append(
                {
                    "id": "thinking",
                    "label": "Model Thinking",
                    "url": reverse(f"{prefix}drawer_thinking", kwargs=kw),
                    "badge": "",
                    "attention": False,
                    "render": lambda: drawer_thinking_view(request).content.decode("utf-8"),
                }
            )
        if is_scratchpad_debug_enabled():
            sub_tabs.append(
                {
                    "id": "scratchpad",
                    "label": "Scratchpad",
                    "url": reverse(f"{prefix}drawer_scratchpad", kwargs=kw),
                    "badge": "",
                    "attention": False,
                    "render": lambda: drawer_scratchpad_view(request).content.decode("utf-8"),
                }
            )
        title = f"Room Settings · {cfg.effective_name}"
    else:
        raise Http404(f"Unknown drawer hub: {slug}")

    active_sub = sub_tabs[0]
    for st in sub_tabs:
        if st["id"] == requested_sub:
            active_sub = st
            break

    initial_body_html = active_sub["render"]()
    safe_tabs = [
        {k: v for k, v in st.items() if k != "render"} for st in sub_tabs
    ]
    active_sub_safe = {k: v for k, v in active_sub.items() if k != "render"}

    return render(
        request,
        "companion/partials/_drawer_hub.html",
        {
            "hub_slug": slug,
            "hub_title": title,
            "sub_tabs": safe_tabs,
            "active_sub": active_sub_safe,
            "initial_body_html": initial_body_html,
        },
    )


@login_required
@require_primary_user
@require_POST
def run_reflection_view(request: HttpRequest) -> HttpResponse:
    companion_cfg = load_companion_config()
    models_cfg = load_models_config()
    requested_tier = (request.POST.get("tier") or "").strip()
    selected_tier = ""
    notice = ""
    error = ""
    outcomes: list[dict[str, Any]] = []
    try:
        selected_tier = _resolve_manual_reflection_tier(
            companion_cfg,
            models_cfg,
            requested_tier=requested_tier,
        )
        res = run_self_reflection(
            trigger="user_prompt",
            explicit_user_tier=selected_tier,
            client=get_llm_client(),
        )
        outcomes = list(res.action_outcomes)
        if res.ran and res.chosen_actions:
            actions_str = ", ".join(res.chosen_actions)
            notice = (
                f"{companion_cfg.name} reviewed {res.turns_reviewed} message(s) and ran: "
                f"{actions_str} (chip={res.chip_id}, model={res.model})."
            )
        elif res.reason == "declined_all":
            why = f" Reason: {res.skip_reason}" if res.skip_reason else ""
            notice = (
                f"{companion_cfg.name} reviewed {res.turns_reviewed} message(s) and chose "
                f"no actions right now (chip={res.chip_id}, model={res.model}).{why}"
            )
        elif res.reason == "nothing_new":
            notice = "No new unreflected or unrecorded messages to consider."
        elif res.reason == "busy":
            notice = "A self-reflection run is already in progress."
        else:
            notice = f"Self-reflection skipped ({res.reason})."
    except Exception as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        _reflection_drawer_context(
            notice=notice,
            error=error,
            outcomes=outcomes,
            selected_tier=selected_tier,
        ),
    )


@login_required
@require_primary_user
@require_POST
def run_tune_view(request: HttpRequest) -> HttpResponse:
    companion_cfg = load_companion_config()
    notice = ""
    error = ""
    outcomes: list[dict[str, Any]] = []
    try:
        res = run_tune(
            trigger="user_prompt",
            explicit_user_tier="premium",
            force=True,
            client=get_llm_client(),
        )
        outcomes = [
            {
                "action": f"tune:{op.get('operation', 'update')}",
                "status": "updated" if op.get("mode") in ("autonomous", "carryover") else "drafted",
                "change_id": op.get("change_id"),
                "draft_id": op.get("draft_id"),
            }
            for op in res.operations_drafted
        ]
        if res.reason == "consolidated":
            notice = (
                f"{companion_cfg.name} ran Tune and applied/drafted "
                f"{len(res.operations_drafted)} hygiene operation(s) "
                f"({res.llm_calls} call(s), chip={res.chip_id})."
            )
        elif res.reason == "silence":
            notice = (
                f"{companion_cfg.name} ran Tune and chose SILENCE "
                f"({res.llm_calls} call(s)): {res.skip_reason}"
            )
        else:
            notice = f"Tune skipped ({res.reason}): {res.skip_reason}"
    except Exception as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        _reflection_drawer_context(notice=notice, error=error, outcomes=outcomes),
    )


# Backwards-compatible alias for `/reflection/dreamcycle/` URL.
run_dreamcycle_view = run_tune_view


@login_required
@require_primary_user
@require_POST
def set_presence_override_view(request: HttpRequest) -> HttpResponse:
    """Set the primary host's explicit presence override (current-state-only in meta; ZERO history log)."""
    notice = ""
    error = ""
    raw_state = (request.POST.get("presence_state") or "").strip().lower()
    if raw_state not in VALID_PRESENCE_OVERRIDES:
        error = (
            f"Invalid presence state {raw_state!r}; expected one of "
            f"{', '.join(sorted(VALID_PRESENCE_OVERRIDES))}."
        )
    else:
        con = open_turns_db()
        try:
            set_meta(con, META_HOST_PRESENCE_OVERRIDE, raw_state)
        finally:
            con.close()
        labels = {
            "available": "Available (I'm back — normal knock evaluation)",
            "asleep": "Asleep (overrides live input signal; pauses knocks)",
            "do_not_disturb": "Do Not Disturb (overrides live input signal; pauses knocks)",
        }
        notice = f"Presence override updated to: {labels[raw_state]} (current state only; no history stored)."

    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        _reflection_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def run_idle_thoughts_view(request: HttpRequest) -> HttpResponse:
    companion_cfg = load_companion_config()
    notice = ""
    error = ""
    outcomes: list[dict[str, Any]] = []
    try:
        res = run_idle_thoughts(
            trigger="user_prompt",
            explicit_user_tier="premium",
            force=True,
            client=get_llm_client(),
        )
        if res.reason in ("carryover", "thread"):
            outcomes = [{"action": f"idle:{res.destination}", **res.detail}]
            notice = (
                f"{companion_cfg.name} ran Idle Thoughts -> {res.destination} "
                f"({res.llm_calls} call(s), chip={res.chip_id})."
            )
        elif res.reason == "silence":
            notice = (
                f"{companion_cfg.name} ran Idle Thoughts and chose SILENCE "
                f"({res.llm_calls} call(s)): {res.skip_reason}"
            )
        else:
            notice = f"Idle Thoughts skipped ({res.reason}): {res.skip_reason}"
    except Exception as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        _reflection_drawer_context(notice=notice, error=error, outcomes=outcomes),
    )


@login_required
@require_primary_user
@require_POST
def run_reachout_view(request: HttpRequest) -> HttpResponse:
    companion_cfg = load_companion_config()
    notice = ""
    error = ""
    outcomes: list[dict[str, Any]] = []
    try:
        res = run_reachout_knock(
            trigger="user_prompt",
            explicit_user_tier="premium",
            force=True,
            client=get_llm_client(),
        )
        if res.reason == "reached_out":
            outcomes = [
                {
                    "action": f"reach_out:{res.grounds_type}",
                    "status": "delivered",
                    "draft_id": (res.session_id or "")[:8],
                }
            ]
            notice = (
                f"{companion_cfg.name} chose to reach out ({res.grounds_type}) "
                f"in session {(res.session_id or '')[:8]} ({res.llm_calls} call(s), chip={res.chip_id})."
            )
        elif res.reason == "silence":
            notice = (
                f"{companion_cfg.name} received the reach-out knock and chose SILENCE "
                f"({res.llm_calls} call(s)): {res.skip_reason}"
            )
        elif res.reason in ("refused_invalid_grounds", "refused_invalid_citation"):
            error = res.error or f"Reach-out refused ({res.reason})."
        else:
            notice = f"Reach-out knock skipped ({res.reason}): {res.skip_reason}"
    except Exception as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        _reflection_drawer_context(notice=notice, error=error, outcomes=outcomes),
    )


@login_required
@require_primary_user
@require_GET
def drawer_thinking_view(request: HttpRequest) -> HttpResponse:
    """Read-only inspector of ephemeral, in-memory native model thinking traces."""
    if not is_native_thinking_debug_enabled():
        raise Http404("Native thinking debug inspector is disabled.")
    return render(
        request,
        "companion/partials/_drawer_thinking.html",
        {"entries": list_thinking_entries()},
    )


@login_required
@require_primary_user
@require_GET
def drawer_scratchpad_view(request: HttpRequest) -> HttpResponse:
    """Read-only inspector of ephemeral, in-memory session scratchpads (`--scratchpad-debug`)."""
    if not is_scratchpad_debug_enabled():
        raise Http404("Scratchpad debug inspector is disabled.")
    entries = list_entity_scratchpads()
    if entries:
        titles_by_sid: dict[str, str] = {}
        try:
            con = open_turns_db()
            try:
                for row in list_sessions_with_counts(con, limit=200):
                    titles_by_sid[str(row.get("session_id") or "")] = str(row.get("title") or "")
            finally:
                con.close()
        except Exception:
            pass
        for item in entries:
            item["session_title"] = titles_by_sid.get(item["session_id"], "")
    return render(
        request,
        "companion/partials/_drawer_scratchpad.html",
        {"entries": entries},
    )


@login_required
@require_primary_user
@require_POST
def toggle_injection_scanner_view(request: HttpRequest) -> HttpResponse:
    """1-click primary-user toggle for `A0-5b` injection scanner in `config/security.json`."""
    notice = ""
    error = ""
    try:
        current_cfg = load_security_config()
        raw_target = (request.POST.get("enabled") or "").strip().lower()
        if raw_target in ("1", "true", "on", "yes"):
            next_enabled = True
        elif raw_target in ("0", "false", "off", "no"):
            next_enabled = False
        else:
            next_enabled = not current_cfg.injection_scanner.enabled
        updated_cfg = set_injection_scanner_enabled(next_enabled)
        try:
            sync_changelog()
        except Exception:
            pass
        state_word = "ENABLED" if updated_cfg.injection_scanner.enabled else "DISABLED"
        log_companion_event(
            category="security",
            level="info",
            message=f"A0-5b injection scanner {state_word} via UI toggle in config/security.json",
            detail={"enabled": updated_cfg.injection_scanner.enabled},
        )
        notice = (
            f"A0-5b injection scanner {state_word} in config/security.json "
            "(config diff synced to changelog)."
        )
    except Exception as exc:
        error = str(exc)

    ctx = _reflection_drawer_context(notice=notice, error=error)
    section = (request.POST.get("section") or "").strip().lower()
    if section in {"all", "pulses", "memory", "audit", "security"}:
        ctx["reflection_section"] = section
    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        ctx,
    )


@login_required
@require_primary_user
@require_POST
def sync_library_pointers_view(request: HttpRequest) -> HttpResponse:
    """1-click primary-user sync of Tier 2 library pointers + cue descriptors into memory_vectors.sqlite."""
    notice = ""
    error = ""
    try:
        from companion.memory.associative import sync_library_pointers_to_ltm
        from companion.memory.embeddings import EmbeddingClient

        cfg = load_companion_config()
        vcon = open_vectors_db()
        try:
            res = sync_library_pointers_to_ltm(
                vcon,
                embedding_client=EmbeddingClient(allow_fallback=False),
                primary_username=cfg.primary_username,
            )
        finally:
            vcon.close()
        failed_n = len(res.get("failed_blocks") or [])
        notice = (
            f"Library pointer sync complete: {int(res.get('synced', 0))} claim pointer(s) synced, "
            f"{int(res.get('cue_descriptors_synced', 0))} cue descriptor(s) synced, "
            f"{int(res.get('skipped_unchanged', 0))} unchanged, "
            f"{int(res.get('archived_stale', 0))} archived."
        )
        if failed_n:
            notice += f" ({failed_n} unreadable block(s); archive pass skipped safely.)"
        log_companion_event(
            category="memory",
            level="warning" if failed_n else "info",
            message=notice,
            detail={
                "source": "ui_sync_library_pointers",
                "synced": int(res.get("synced", 0)),
                "cue_descriptors_synced": int(res.get("cue_descriptors_synced", 0)),
                "skipped_unchanged": int(res.get("skipped_unchanged", 0)),
                "archived_stale": int(res.get("archived_stale", 0)),
                "failed_blocks": res.get("failed_blocks") or [],
            },
        )
    except Exception as exc:
        error = f"Library pointer sync failed: {type(exc).__name__}: {exc}"
        log_companion_event(
            category="memory",
            level="warning",
            message=error,
            detail={"source": "ui_sync_library_pointers", "error": str(exc)},
        )

    ctx = _reflection_drawer_context(notice=notice, error=error)
    section = (request.POST.get("section") or "").strip().lower()
    if section in {"all", "pulses", "memory", "audit", "security"}:
        ctx["reflection_section"] = section
    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        ctx,
    )


@login_required
@require_primary_user
@require_POST
def toggle_url_allowlist_view(request: HttpRequest) -> HttpResponse:
    """1-click primary-user toggle for `url_provenance_allowlist.enabled` in `config/security.json`."""
    notice = ""
    error = ""
    try:
        current_cfg = load_security_config()
        raw_target = (request.POST.get("enabled") or "").strip().lower()
        if raw_target in ("1", "true", "on", "yes"):
            next_enabled = True
        elif raw_target in ("0", "false", "off", "no"):
            next_enabled = False
        else:
            next_enabled = not current_cfg.allowlist_enabled
        updated_cfg = set_url_provenance_allowlist_enabled(next_enabled)
        try:
            sync_changelog()
        except Exception:
            pass
        state_word = (
            "ENABLED (prompt/search allowlist)"
            if updated_cfg.allowlist_enabled
            else "DISABLED (free public URLs)"
        )
        log_companion_event(
            category="security",
            level="info",
            message=f"URL provenance allowlist {state_word} via UI toggle in config/security.json",
            detail={"allowlist_enabled": updated_cfg.allowlist_enabled},
        )
        notice = (
            f"URL provenance allowlist {state_word} in config/security.json "
            "(SSRF/localhost protection remains locked on; synced to changelog)."
        )
    except Exception as exc:
        error = str(exc)

    ctx = _reflection_drawer_context(notice=notice, error=error)
    section = (request.POST.get("section") or "").strip().lower()
    if section in {"all", "pulses", "memory", "audit", "security"}:
        ctx["reflection_section"] = section
    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        ctx,
    )


@login_required
@require_primary_user
@require_POST
def toggle_taint_write_policy_view(request: HttpRequest) -> HttpResponse:
    """1-click primary-user toggle for `taint_write_policy` ('block'|'allow') in `config/security.json`."""
    notice = ""
    error = ""
    try:
        current_cfg = load_security_config()
        raw_policy = (request.POST.get("policy") or "").strip().lower()
        if raw_policy in ("block", "allow"):
            next_policy = raw_policy
        else:
            next_policy = "allow" if current_cfg.taint_write_policy != "allow" else "block"
        updated_cfg = set_taint_write_policy(next_policy)
        try:
            sync_changelog()
        except Exception:
            pass
        policy_word = updated_cfg.taint_write_policy.upper()
        log_companion_event(
            category="security",
            level="info",
            message=f"Taint write policy set to {policy_word} via UI toggle in config/security.json",
            detail={"taint_write_policy": updated_cfg.taint_write_policy},
        )
        notice = (
            f"Taint write policy set to {policy_word} in config/security.json "
            "(config diff synced to changelog)."
        )
    except Exception as exc:
        error = str(exc)

    ctx = _reflection_drawer_context(notice=notice, error=error)
    section = (request.POST.get("section") or "").strip().lower()
    if section in {"all", "pulses", "memory", "audit", "security"}:
        ctx["reflection_section"] = section
    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        ctx,
    )


@login_required
@require_primary_user
@require_POST
def toggle_browsing_caps_bypass_view(request: HttpRequest) -> HttpResponse:
    """Primary-user toggle for temporary `browsing_caps_bypass` in `config/security.json`."""
    notice = ""
    error = ""
    try:
        raw_action = (request.POST.get("action") or "").strip().lower()
        raw_enabled = (request.POST.get("enabled") or "").strip().lower()
        if raw_action == "disable" or raw_enabled in ("0", "false", "off", "no"):
            next_enabled = False
        elif raw_action == "enable" or raw_enabled in ("1", "true", "on", "yes"):
            next_enabled = True
        else:
            next_enabled = not load_security_config().browsing_caps_bypass.is_active()

        duration_min: int | None = None
        if next_enabled:
            raw_dur = (request.POST.get("duration_minutes") or "").strip()
            if raw_dur and raw_dur != "0":
                duration_min = int(raw_dur)

        updated_cfg = set_browsing_caps_bypass(
            enabled=next_enabled,
            duration_minutes=duration_min,
        )
        try:
            sync_changelog()
        except Exception:
            pass
        if updated_cfg.browsing_caps_bypass.is_active():
            exp = updated_cfg.browsing_caps_bypass.expires_at_utc
            dur_desc = f"until {exp}" if exp else "manual (until restored)"
            log_companion_event(
                category="security",
                level="info",
                message=f"Browsing caps temporarily BYPASSED ({dur_desc}) via UI toggle",
                detail=updated_cfg.browsing_caps_bypass.to_dict(),
            )
            notice = (
                f"Browsing caps bypassed ({dur_desc}) in config/security.json. "
                "Hard safety rails (SSRF/localhost, read-only browser, spend ceilings) stay active."
            )
        else:
            log_companion_event(
                category="security",
                level="info",
                message="Browsing caps RESTORED via UI toggle in config/security.json",
                detail=updated_cfg.browsing_caps_bypass.to_dict(),
            )
            notice = "Browsing caps restored to configured defaults in config/security.json."
    except Exception as exc:
        error = str(exc)

    ctx = _reflection_drawer_context(notice=notice, error=error)
    section = (request.POST.get("section") or "").strip().lower()
    if section in {"all", "pulses", "memory", "audit", "security"}:
        ctx["reflection_section"] = section
    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        ctx,
    )


def _guest_drawer_context(
    *,
    notice: str = "",
    error: str = "",
    revealed_passcode: str = "",
) -> dict[str, Any]:
    state = load_guest_access_state()
    now_ts = time.time()
    paused_until = float(state.get("guest_tab_paused_until") or 0.0)
    return {
        "guest_state": state,
        "guest_enabled": bool(state.get("enabled", False)) and bool(state.get("passcode_hash")),
        "guest_paused": paused_until > now_ts,
        "guest_pause_remaining_s": max(0, int(round(paused_until - now_ts))),
        "guest_pause_reason": str(state.get("guest_tab_pause_reason") or ""),
        "ephemeral_guests": list_ephemeral_guests(),
        "revealed_passcode": revealed_passcode,
        "notice": notice,
        "error": error,
    }


@login_required
@require_primary_user
@require_GET
def drawer_guests_view(request: HttpRequest) -> HttpResponse:
    return render(
        request,
        "companion/partials/_drawer_guests.html",
        _guest_drawer_context(),
    )


@login_required
@require_primary_user
@require_POST
def rotate_guest_passcode_view(request: HttpRequest) -> HttpResponse:
    custom_code = str(request.POST.get("custom_passcode") or "").strip()
    notice = ""
    error = ""
    revealed = ""
    try:
        revealed, _ = rotate_guest_passcode(custom_passcode=custom_code or None)
        notice = "Guest passcode rotated and enabled. Copy it now — it is hashed on disk and will not be shown again."
    except ValueError as exc:
        error = str(exc)
    return render(
        request,
        "companion/partials/_drawer_guests.html",
        _guest_drawer_context(notice=notice, error=error, revealed_passcode=revealed),
    )


@login_required
@require_primary_user
@require_POST
def disable_guest_passcode_view(request: HttpRequest) -> HttpResponse:
    disable_guest_passcode()
    return render(
        request,
        "companion/partials/_drawer_guests.html",
        _guest_drawer_context(notice="Guest passcode access disabled."),
    )


@login_required
@require_primary_user
@require_POST
def resume_guest_tab_view(request: HttpRequest) -> HttpResponse:
    resume_guest_tab()
    return render(
        request,
        "companion/partials/_drawer_guests.html",
        _guest_drawer_context(notice="Guest login tab pause cleared."),
    )


@login_required
@require_primary_user
@require_POST
def revoke_guest_view(request: HttpRequest, username: str) -> HttpResponse:
    notice = ""
    error = ""
    try:
        res = revoke_ephemeral_guest(username)
        notice = (
            f"Revoked @{res['username']} (active sessions invalidated: "
            f"{res['sessions_invalidated']})."
        )
    except (ValueError, KeyError, PermissionError) as exc:
        error = str(exc)
    return render(
        request,
        "companion/partials/_drawer_guests.html",
        _guest_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def promote_guest_view(request: HttpRequest, username: str) -> HttpResponse:
    new_username = str(request.POST.get("new_username") or "").strip()
    new_password = str(request.POST.get("new_password") or "")
    new_display_name = str(request.POST.get("new_display_name") or "").strip()
    notice = ""
    error = ""
    try:
        res = promote_guest_account(
            username,
            new_username,
            new_password=new_password,
            new_display_name=new_display_name,
        )
        notice = (
            f"Promoted @{username} -> @{res['new_username']} "
            f"(sessions moved: {res['sessions_migrated']}, historical turn provenance preserved)."
        )
    except Exception as exc:
        error = str(exc)
    return render(
        request,
        "companion/partials/_drawer_guests.html",
        _guest_drawer_context(notice=notice, error=error),
    )


def _mailbox_drawer_context(*, notice: str = "", error: str = "") -> dict[str, Any]:
    """Host-safe metadata-only mailbox drawer context (zero letter prose, zero unread counters)."""
    view_data = list_host_mailbox_view()
    return {
        "inbound_letters": view_data["inbound"],
        "outbox_letters": view_data["outbox"],
        "mailbox_health": view_data["health"],
        "host_expose_opened_status": view_data.get("host_expose_opened_status", False),
        "notice": notice,
        "error": error,
    }


@login_required
@require_primary_user
@require_GET
def drawer_mailbox_view(request: HttpRequest) -> HttpResponse:
    return render(
        request,
        "companion/partials/_drawer_mailbox.html",
        _mailbox_drawer_context(),
    )


@login_required
@require_primary_user
@require_POST
def receive_mailbox_inbound_view(request: HttpRequest) -> HttpResponse:
    notice = ""
    error = ""
    try:
        res = receive_inbound_letter(
            sender=(request.POST.get("sender") or "peer").strip(),
            subject=request.POST.get("subject") or "",
            body=request.POST.get("body") or "",
            delivery_status=(request.POST.get("delivery_status") or "delivered").strip(),
            host_refusal_statement=request.POST.get("host_refusal_statement") or "",
        )
        notice = (
            f"Recorded inbound letter {res['letter_id']} "
            f"(status={res['delivery_status']}, arrived={res['arrival_at_utc']})."
        )
    except ValueError as exc:
        error = str(exc)
    return render(
        request,
        "companion/partials/_drawer_mailbox.html",
        _mailbox_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def decide_mailbox_outbox_view(request: HttpRequest, letter_id: str) -> HttpResponse:
    """Host carry-or-refuse decision endpoint (ZERO body edit capability — Clause 11)."""
    notice = ""
    error = ""
    decision = (request.POST.get("decision") or "").strip()
    refusal_statement = (request.POST.get("refusal_statement") or "").strip()
    try:
        res = host_decide_outbound_letter(
            letter_id,
            decision=decision,
            refusal_statement=refusal_statement,
        )
        notice = f"Letter {res['letter_id']} -> {res['status']}."
    except (FileNotFoundError, ValueError) as exc:
        error = str(exc)
    return render(
        request,
        "companion/partials/_drawer_mailbox.html",
        _mailbox_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def record_mailbox_delivery_view(request: HttpRequest, letter_id: str) -> HttpResponse:
    notice = ""
    error = ""
    outcome = (request.POST.get("outcome") or "").strip()
    note = (request.POST.get("note") or "").strip()
    try:
        res = record_outbound_delivery_outcome(
            letter_id,
            outcome=outcome,
            note=note,
        )
        notice = f"Letter {res['letter_id']} marked {res['delivery_status']}."
    except (FileNotFoundError, ValueError) as exc:
        error = str(exc)
    return render(
        request,
        "companion/partials/_drawer_mailbox.html",
        _mailbox_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def run_dream_view(request: HttpRequest) -> HttpResponse:
    companion_cfg = load_companion_config()
    notice = ""
    error = ""
    try:
        res = run_biological_sleep(
            trigger="user_prompt",
            explicit_user_tier="premium",
            force=True,
            client=get_llm_client(),
        )
        if res.ran:
            n_prom = res.nrem.ltm_promoted if res.nrem else 0
            n_pruned = res.nrem.stm_pruned if res.nrem else 0
            r_cnt = len(res.rem.candidates_written) if res.rem else 0
            notice = (
                f"{companion_cfg.effective_name} ran Biological Sleep (5B): NREM +{n_prom} LTM "
                f"(pruned {n_pruned} STM), REM quarantined {r_cnt} candidate(s) awaiting "
                f"waking companion endorsement ({res.llm_calls} call(s), chip={res.chip_id})."
            )
        else:
            notice = f"Biological Sleep skipped ({res.reason})."
    except Exception as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        _reflection_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def run_permanence_view(request: HttpRequest) -> HttpResponse:
    companion_cfg = load_companion_config()
    notice = ""
    error = ""
    try:
        res = run_permanence_cycle(
            trigger="user_prompt",
            force=True,
            client=get_llm_client(),
        )
        if res.ran and res.recorded_ids:
            notice = (
                f"{companion_cfg.effective_name} ran Permanence Cycle ({res.activity_chosen}): "
                f"+{len(res.recorded_ids)} reading entry(s) stamped unattended/unreviewed "
                f"({res.llm_calls} call(s), chip={res.chip_id})."
            )
        elif res.ran:
            notice = (
                f"{companion_cfg.effective_name} ran Permanence Cycle and chose SILENCE "
                f"({res.llm_calls} call(s)): {res.skip_reason}"
            )
        else:
            notice = f"Permanence Cycle skipped ({res.reason}): {res.skip_reason}"
    except Exception as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        _reflection_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def run_mailbox_view(request: HttpRequest) -> HttpResponse:
    companion_cfg = load_companion_config()
    notice = ""
    error = ""
    try:
        show_unopened = True
        chip_override = "cheap"
        try:
            pcfg = load_pulse_config()
            if "mailbox" in pcfg.modules:
                show_unopened = pcfg.modules["mailbox"].show_unopened_count_on_wake
                chip_override = pcfg.modules["mailbox"].chip
        except Exception:
            pass
        res = run_mailbox_cycle(
            trigger="manual",
            chip_override=chip_override,
            show_unopened_count_on_wake=show_unopened,
            skip_when_no_unopened=False,
            client=get_llm_client(),
        )
        if res.ran:
            actions_csv = ", ".join(res.actions_taken)
            notice = (
                f"{companion_cfg.effective_name} ran Mailbox Wake: "
                f"actions=[{actions_csv}] ({res.llm_calls} call(s), chip={res.chip_id})."
            )
        else:
            notice = f"Mailbox Wake skipped ({res.reason})."
    except Exception as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        _reflection_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def close_browser_session_view(request: HttpRequest) -> HttpResponse:
    notice = ""
    error = ""
    try:
        res = close_live_browser_manager()
        saved_n = int(res.get("saved_tab_count") or 0)
        saved_note = (
            f" ({saved_n} open tab(s) saved to restore next time)"
            if saved_n > 0
            else ""
        )
        notice = f"Closed active headed browser session and released house browser lock{saved_note}."
    except Exception as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        _reflection_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def mark_reading_reviewed_view(request: HttpRequest, claim_id: str) -> HttpResponse:
    """Flip `human_reviewed=True` on a reading_log entry, promoting it into the waking URL allowlist."""
    notice = ""
    error = ""
    try:
        updated = mark_reading_human_reviewed(claim_id)
        notice = (
            f"Marked reading {updated.get('claim_id', claim_id)} as human-reviewed "
            "(now permitted in waking URL provenance allowlist)."
        )
    except (FileNotFoundError, KeyError, PermissionError, ValueError) as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        _reflection_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def halt_nightmares_view(request: HttpRequest) -> HttpResponse:
    """Instant primary-host kill switch writing `data/nightmares/OFF` immediately."""
    reason = (request.POST.get("reason") or "host_ui_emergency_halt").strip()
    notice = ""
    error = ""
    try:
        write_nightmares_off(
            reason=reason[:200],
            triggered_by="host_ui",
            detail="Triggered via Reflection drawer emergency halt button.",
        )
        notice = "Nightmares engine halted immediately (`data/nightmares/OFF` written)."
    except Exception as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        _reflection_drawer_context(notice=notice, error=error),
    )


@login_required
@require_primary_user
@require_POST
def resolve_nightmare_review_view(request: HttpRequest, review_id: str) -> HttpResponse:
    """Resolve an open Nightmare waking review item after open discussion with Companion."""
    note = (request.POST.get("resolution_note") or "").strip()
    notice = ""
    error = ""
    try:
        rec = resolve_waking_review(review_id, note=note, resolved_by="host")
        notice = f"Nightmare waking review {rec['run_id']} marked resolved."
    except (FileNotFoundError, ValueError) as exc:
        error = str(exc)

    return render(
        request,
        "companion/partials/_drawer_reflection.html",
        _reflection_drawer_context(notice=notice, error=error),
    )


def _room_url_reverse(view_name: str, **kwargs: Any) -> str:
    ctx = get_active_entity()
    if ctx is not None:
        return reverse(f"companion:room:{view_name}", kwargs={"entity_slug": ctx.slug, **kwargs})
    return reverse(f"companion:{view_name}", kwargs=kwargs)


def _usage_dashboard_sources(
    scope: str,
) -> tuple[list[dict[str, Any]], str, list[dict[str, str]], Any | None]:
    """Collect telemetry sources, page title, configured (provider, model) pairs, and optional theme cfg."""
    configured_pairs: set[tuple[str, str]] = set()
    if scope == "house" and is_multi_entity_mode():
        reg = load_entity_registry()
        sources: list[dict[str, Any]] = []
        for ent in list_entities(enabled_only=True):
            sources.append(
                {
                    "slug": ent.slug,
                    "display_name": get_entity_display_name(ent),
                    "stats_dir": ent.data_dir / "stats",
                    "switches_dir": ent.data_dir / "switches",
                    "turns_db_path": ent.data_dir / "db" / "turns.sqlite",
                    "changelog_path": ent.data_dir / "changelog.json",
                }
            )
            try:
                mcfg = load_models_config(ent.config_dir / "models.json")
                for tier in mcfg.tiers.values():
                    if tier.provider and tier.model:
                        configured_pairs.add((tier.provider, tier.model))
            except Exception:
                pass
        return (
            sources,
            f"{reg.house_name} — Usage & Spend",
            [{"provider": p, "model": m} for p, m in sorted(configured_pairs)],
            None,
        )

    ent = get_active_entity()
    if ent is not None:
        comp_cfg = load_companion_config()
        try:
            mcfg = load_models_config()
            for tier in mcfg.tiers.values():
                if tier.provider and tier.model:
                    configured_pairs.add((tier.provider, tier.model))
        except Exception:
            pass
        return (
            [
                {
                    "slug": ent.slug,
                    "display_name": get_entity_display_name(ent),
                    "stats_dir": ent.data_dir / "stats",
                    "switches_dir": ent.data_dir / "switches",
                    "turns_db_path": ent.data_dir / "db" / "turns.sqlite",
                    "changelog_path": ent.data_dir / "changelog.json",
                }
            ],
            f"{get_entity_display_name(ent)} — Usage & Spend",
            [{"provider": p, "model": m} for p, m in sorted(configured_pairs)],
            comp_cfg,
        )

    comp_cfg = load_companion_config()
    data_dir = get_data_dir()
    try:
        mcfg = load_models_config()
        for tier in mcfg.tiers.values():
            if tier.provider and tier.model:
                configured_pairs.add((tier.provider, tier.model))
    except Exception:
        pass
    return (
        [
            {
                "slug": "default",
                "display_name": comp_cfg.name,
                "stats_dir": data_dir / "stats",
                "switches_dir": data_dir / "switches",
                "turns_db_path": data_dir / "db" / "turns.sqlite",
                "changelog_path": data_dir / "changelog.json",
            }
        ],
        f"{comp_cfg.name} — Usage & Spend",
        [{"provider": p, "model": m} for p, m in sorted(configured_pairs)],
        comp_cfg,
    )


def _build_usage_view_context(
    request: HttpRequest,
    *,
    scope: str,
    rate_notice: str = "",
    rate_error: str = "",
) -> dict[str, Any]:
    speaker = resolve_speaker_from_user(request.user)
    params = request.GET if request.method == "GET" else request.POST
    sources, page_title, configured_pairs, theme_cfg = _usage_dashboard_sources(scope)
    report = build_usage_dashboard_report(
        sources=sources,
        window=params.get("window") or "7d",
        start_date=params.get("start_date") or "",
        end_date=params.get("end_date") or "",
        entity_filter=params.get("entity") or "",
        operation_filter=params.get("operation") or "",
        chip_filter=params.get("chip") or "",
        model_filter=params.get("model") or "",
        peak_window_filter=params.get("peak_window") or "",
    )
    merged_pairs = {
        (item["provider"], item["model"])
        for item in report["filter_options"].get("known_model_pairs", [])
    } | {(item["provider"], item["model"]) for item in configured_pairs}
    report["filter_options"]["known_model_pairs"] = [
        {"provider": p, "model": m} for p, m in sorted(merged_pairs)
    ]

    multi = is_multi_entity_mode()
    if scope == "house":
        usage_url = reverse("companion:house_usage")
        add_rate_url = reverse("companion:house_usage_add_rate")
        save_budgets_url = reverse("companion:house_usage_save_budgets")
        back_url = reverse("companion:index")
        back_label = "← House Map" if multi else "← Back to Chat"
    else:
        usage_url = _room_url_reverse("usage_dashboard")
        add_rate_url = _room_url_reverse("usage_add_rate")
        save_budgets_url = _room_url_reverse("usage_save_budgets")
        back_url = _room_url_reverse("index")
        back_label = "← Back to Room" if multi else "← Back to Chat"

    ctx: dict[str, Any] = {
        "companion_name": page_title,
        "page_title": page_title,
        "usage_scope": scope,
        "speaker": speaker,
        "speaker_display_name": speaker.display_name,
        "is_primary_user": True,
        "usage_url": usage_url,
        "add_rate_url": add_rate_url,
        "save_budgets_url": save_budgets_url,
        "back_url": back_url,
        "back_label": back_label,
        "report": report,
        "rate_notice": rate_notice,
        "rate_error": rate_error,
        "default_effective_from": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT00:00:00Z"),
        **_theme_context(theme_cfg),
    }
    return ctx


def _handle_usage_dashboard_get(request: HttpRequest, *, scope: str) -> HttpResponse:
    ctx = _build_usage_view_context(request, scope=scope)
    if request.headers.get("HX-Request") == "true":
        return render(request, "companion/partials/_usage_dashboard_body.html", ctx)
    return render(request, "companion/usage_dashboard.html", ctx)


def _handle_usage_add_rate_post(request: HttpRequest, *, scope: str) -> HttpResponse:
    speaker = resolve_speaker_from_user(request.user)
    rate_notice = ""
    rate_error = ""
    try:
        entry = append_model_rate_entry(
            provider=request.POST.get("provider") or "",
            model=request.POST.get("model") or "",
            effective_from=request.POST.get("effective_from") or "",
            currency=request.POST.get("currency") or "USD",
            input_uncached_per_mtok=request.POST.get("input_uncached_per_mtok") or "",
            input_cached_per_mtok=request.POST.get("input_cached_per_mtok") or "",
            output_per_mtok=request.POST.get("output_per_mtok") or "",
            input_cache_write_per_mtok=request.POST.get("input_cache_write_per_mtok") or None,
            audio_input_per_mtok=request.POST.get("audio_input_per_mtok") or None,
            audio_output_per_mtok=request.POST.get("audio_output_per_mtok") or None,
            peak_multiplier=request.POST.get("peak_multiplier") or "1.0",
            off_peak_multiplier=request.POST.get("off_peak_multiplier") or "1.0",
            note=request.POST.get("note") or "",
            recorded_by=speaker.username,
        )
        rate_notice = (
            f"Appended rate {entry['rate_id']} for {entry['provider']}/{entry['model']} "
            f"effective {entry['effective_from']} (logged to changelog)."
        )
    except ValueError as exc:
        rate_error = str(exc)

    ctx = _build_usage_view_context(
        request,
        scope=scope,
        rate_notice=rate_notice,
        rate_error=rate_error,
    )
    if request.headers.get("HX-Request") == "true":
        return render(request, "companion/partials/_usage_dashboard_body.html", ctx)
    return render(request, "companion/usage_dashboard.html", ctx)


@login_required
@require_primary_user
@require_GET
def house_usage_dashboard_view(request: HttpRequest) -> HttpResponse:
    """Primary-only house-wide usage, spend, dated rate history, and token ceilings view."""
    return _handle_usage_dashboard_get(request, scope="house")


@login_required
@require_primary_user
@require_POST
def house_usage_add_rate_view(request: HttpRequest) -> HttpResponse:
    """Primary-only append-only rate history submission from `/house/usage/`."""
    return _handle_usage_add_rate_post(request, scope="house")


@login_required
@require_primary_user
@require_GET
def room_usage_dashboard_view(request: HttpRequest) -> HttpResponse:
    """Primary-only room-scoped usage, spend, dated rate history, and token ceilings view."""
    return _handle_usage_dashboard_get(request, scope="room")


@login_required
@require_primary_user
@require_POST
def room_usage_add_rate_view(request: HttpRequest) -> HttpResponse:
    """Primary-only append-only rate history submission from `/e/<slug>/usage/` or `/usage/`."""
    return _handle_usage_add_rate_post(request, scope="room")


def _handle_usage_save_budgets_post(request: HttpRequest, *, scope: str) -> HttpResponse:
    speaker = resolve_speaker_from_user(request.user)
    sources, _, _, _ = _usage_dashboard_sources(scope)
    target_slug = str(request.POST.get("target_entity") or "").strip().lower()
    target_src = next(
        (s for s in sources if str(s.get("slug") or "").strip().lower() == target_slug),
        sources[0] if len(sources) == 1 else None,
    )
    rate_notice = ""
    rate_error = ""
    if target_src is None:
        rate_error = f"Unknown target resident {target_slug!r} for budget update."
    else:
        updates: dict[str, dict[str, Any]] = {}
        for wid in sorted(WORKLOAD_BUDGETS.keys()):
            d_in_key = f"cap__{wid}__daily_input"
            d_out_key = f"cap__{wid}__daily_output"
            m_in_key = f"cap__{wid}__monthly_input"
            m_out_key = f"cap__{wid}__monthly_output"
            mode_key = f"cap__{wid}__mode"
            if any(k in request.POST for k in (d_in_key, d_out_key, m_in_key, m_out_key, mode_key)):
                row_upd: dict[str, Any] = {}
                if d_in_key in request.POST:
                    row_upd["daily_input_cap"] = request.POST.get(d_in_key)
                if d_out_key in request.POST:
                    row_upd["daily_output_cap"] = request.POST.get(d_out_key)
                if m_in_key in request.POST:
                    row_upd["monthly_input_cap"] = request.POST.get(m_in_key)
                if m_out_key in request.POST:
                    row_upd["monthly_output_cap"] = request.POST.get(m_out_key)
                if mode_key in request.POST:
                    row_upd["mode"] = request.POST.get(mode_key)
                updates[wid] = row_upd
        try:
            saved = save_workload_budget_overrides(
                updates,
                stats_dir=target_src.get("stats_dir"),
                changelog_path=target_src.get("changelog_path"),
                recorded_by=speaker.username,
            )
            ent_label = str(target_src.get("display_name") or target_src.get("slug") or "Room")
            cnt = int(saved.get("changed_count") or 0)
            rate_notice = (
                f"Saved {ent_label} workload ceilings ({cnt} workload(s) updated)."
                if cnt > 0
                else f"Saved {ent_label} workload ceilings (no changes)."
            )
        except (ValueError, KeyError) as exc:
            rate_error = str(exc)

    ctx = _build_usage_view_context(
        request,
        scope=scope,
        rate_notice=rate_notice,
        rate_error=rate_error,
    )
    if request.headers.get("HX-Request") == "true":
        return render(request, "companion/partials/_usage_dashboard_body.html", ctx)
    return render(request, "companion/usage_dashboard.html", ctx)


@login_required
@require_primary_user
@require_POST
def house_usage_save_budgets_view(request: HttpRequest) -> HttpResponse:
    """Save editable per-entity workload token ceilings from `/house/usage/`."""
    return _handle_usage_save_budgets_post(request, scope="house")


@login_required
@require_primary_user
@require_POST
def room_usage_save_budgets_view(request: HttpRequest) -> HttpResponse:
    """Save editable per-entity workload token ceilings from `/e/<slug>/usage/` or `/usage/`."""
    return _handle_usage_save_budgets_post(request, scope="room")
