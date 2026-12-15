from __future__ import annotations

from collections.abc import Callable
from functools import wraps
from typing import Any

from django.urls import include, path

from companion import correspondent_views, views

app_name = "companion"


def _room_view(view_fn: Callable[..., Any]) -> Callable[..., Any]:
    """Strip the URL-captured `entity_slug` kwarg after `EntityContextMiddleware` binds it."""

    @wraps(view_fn)
    def _wrapped(request: Any, *args: Any, entity_slug: str = "", **kwargs: Any) -> Any:
        _ = entity_slug
        return view_fn(request, *args, **kwargs)

    return _wrapped


_ROOM_ROUTE_SPECS: tuple[tuple[str, Callable[..., Any], str], ...] = (
    ("sessions/new/", views.new_session_view, "new_session"),
    ("sessions/<str:session_id>/", views.session_view, "session_detail"),
    (
        "sessions/<str:session_id>/turns/after/",
        views.session_turns_after_view,
        "session_turns_after",
    ),
    ("partials/sessions/", views.sessions_list_partial_view, "sessions_list_partial"),
    ("sessions/<str:session_id>/delete/", views.delete_session_view, "delete_session"),
    ("sessions/<str:session_id>/messages/", views.post_message_view, "post_message"),
    ("sessions/<str:session_id>/typing/", views.typing_signal_view, "typing_signal"),
    (
        "sessions/<str:session_id>/attachments/<str:att_id>/",
        views.turn_attachment_view,
        "turn_attachment",
    ),
    ("turns/<str:turn_id>/stream/", views.stream_turn_view, "turn_stream"),
    ("drawers/drafts/", views.drawer_drafts_view, "drawer_drafts"),
    ("drafts/<str:draft_id>/diff/", views.draft_diff_modal_view, "draft_diff"),
    ("drafts/<str:draft_id>/approve/", views.approve_draft_view, "approve_draft"),
    ("drafts/<str:draft_id>/reject/", views.reject_draft_view, "reject_draft"),
    ("changes/<str:change_id>/diff/", views.change_diff_modal_view, "change_diff"),
    ("changes/<str:change_id>/acknowledge/", views.acknowledge_change_view, "acknowledge_change"),
    ("changes/<str:change_id>/flag/", views.flag_change_view, "flag_change"),
    ("changes/<str:change_id>/revert/", views.revert_change_view, "revert_change"),
    ("drawers/diary/", views.drawer_diary_view, "drawer_diary"),
    ("diary/write/", views.write_diary_view, "write_diary"),
    ("drawers/shelf/", views.drawer_shelf_view, "drawer_shelf"),
    ("drawers/config/", views.drawer_config_view, "drawer_config"),
    ("config/companion/save/", views.save_companion_config_view, "save_companion_config"),
    ("drawers/thinking/", views.drawer_thinking_view, "drawer_thinking"),
    ("drawers/scratchpad/", views.drawer_scratchpad_view, "drawer_scratchpad"),
    ("shelf/proposals/create/", views.create_shelf_proposal_view, "create_shelf_proposal"),
    (
        "shelf/proposals/<str:proposal_id>/apply/",
        views.apply_shelf_proposal_view,
        "apply_shelf_proposal",
    ),
    (
        "shelf/proposals/<str:proposal_id>/withdraw/",
        views.withdraw_shelf_proposal_view,
        "withdraw_shelf_proposal",
    ),
    ("drawers/my-card/", views.drawer_my_card_view, "drawer_my_card"),
    ("drawers/objections/", views.drawer_objections_view, "drawer_objections"),
    (
        "objections/<str:objection_id>/respond/",
        views.respond_objection_view,
        "respond_objection",
    ),
    ("drawers/suggestions/", views.drawer_suggestions_view, "drawer_suggestions"),
    (
        "suggestions/create/",
        views.create_suggestion_view,
        "create_suggestion",
    ),
    (
        "suggestions/<str:suggestion_id>/respond/",
        views.respond_suggestion_view,
        "respond_suggestion",
    ),
    (
        "suggestions/<str:suggestion_id>/request-review/",
        views.request_suggestion_review_view,
        "request_suggestion_review",
    ),
    (
        "suggestions/<str:suggestion_id>/accept-review/",
        views.accept_suggestion_review_view,
        "accept_suggestion_review",
    ),
    ("drawers/reflection/", views.drawer_reflection_view, "drawer_reflection"),
    ("drawers/hub/<str:hub_slug>/", views.drawer_hub_view, "drawer_hub"),
    ("drawers/guests/", views.drawer_guests_view, "drawer_guests"),
    ("guests/passcode/rotate/", views.rotate_guest_passcode_view, "rotate_guest_passcode"),
    ("guests/passcode/disable/", views.disable_guest_passcode_view, "disable_guest_passcode"),
    ("guests/passcode/resume/", views.resume_guest_tab_view, "resume_guest_tab"),
    ("guests/<str:username>/revoke/", views.revoke_guest_view, "revoke_guest"),
    ("guests/<str:username>/promote/", views.promote_guest_view, "promote_guest"),
    ("reflection/run/", views.run_reflection_view, "run_reflection"),
    ("reflection/tune/", views.run_tune_view, "run_tune"),
    ("reflection/dreamcycle/", views.run_dreamcycle_view, "run_dreamcycle"),
    ("reflection/idle-thoughts/", views.run_idle_thoughts_view, "run_idle_thoughts"),
    ("reflection/reach-out/", views.run_reachout_view, "run_reachout"),
    ("reflection/dream/", views.run_dream_view, "run_dream"),
    ("nightmares/halt/", views.halt_nightmares_view, "halt_nightmares"),
    (
        "nightmares/reviews/<str:review_id>/resolve/",
        views.resolve_nightmare_review_view,
        "resolve_nightmare_review",
    ),
    ("reflection/permanence/", views.run_permanence_view, "run_permanence"),
    ("reflection/mailbox/", views.run_mailbox_view, "run_mailbox"),
    ("reflection/browser/close/", views.close_browser_session_view, "close_browser_session"),
    (
        "reading-log/<str:claim_id>/mark-reviewed/",
        views.mark_reading_reviewed_view,
        "mark_reading_reviewed",
    ),
    (
        "reflection/presence-override/",
        views.set_presence_override_view,
        "set_presence_override",
    ),
    (
        "reflection/vectors/sync-pointers/",
        views.sync_library_pointers_view,
        "sync_library_pointers",
    ),
    (
        "reflection/security/toggle-scanner/",
        views.toggle_injection_scanner_view,
        "toggle_injection_scanner",
    ),
    (
        "reflection/security/toggle-url-allowlist/",
        views.toggle_url_allowlist_view,
        "toggle_url_allowlist",
    ),
    (
        "reflection/security/toggle-taint-policy/",
        views.toggle_taint_write_policy_view,
        "toggle_taint_write_policy",
    ),
    (
        "reflection/security/browsing-caps/",
        views.toggle_browsing_caps_bypass_view,
        "toggle_browsing_caps_bypass",
    ),
    ("drawers/mailbox/", views.drawer_mailbox_view, "drawer_mailbox"),
    ("mailbox/inbound/receive/", views.receive_mailbox_inbound_view, "receive_mailbox_inbound"),
    (
        "mailbox/outbox/<str:letter_id>/decide/",
        views.decide_mailbox_outbox_view,
        "decide_mailbox_outbox",
    ),
    (
        "mailbox/outbox/<str:letter_id>/delivery/",
        views.record_mailbox_delivery_view,
        "record_mailbox_delivery",
    ),
    ("usage/", views.room_usage_dashboard_view, "usage_dashboard"),
    ("usage/rates/add/", views.room_usage_add_rate_view, "usage_add_rate"),
    ("usage/budgets/save/", views.room_usage_save_budgets_view, "usage_save_budgets"),
    ("api/menu-status/", views.menu_status_view, "menu_status"),
    ("api/menu-status/stream/", views.menu_status_stream_view, "menu_status_stream"),
)

room_urlpatterns = [
    path("", _room_view(views.room_index_view), name="index"),
    path("login/", _room_view(views.CompanionLoginView.as_view()), name="login"),
    path("login/guest/", _room_view(views.guest_login_view), name="guest_login"),
    path("portraits/<str:filename>", _room_view(views.entity_portrait_view), name="entity_portrait"),
    *(path(route, _room_view(view_fn), name=name) for route, view_fn, name in _ROOM_ROUTE_SPECS),
]

urlpatterns = [
    path("login/", views.CompanionLoginView.as_view(), name="login"),
    path("login/guest/", views.guest_login_view, name="guest_login"),
    path("logout/", views.CompanionLogoutView.as_view(), name="logout"),
    path(
        "api/correspondent/mailbox/status/",
        correspondent_views.correspondent_status_view,
        name="correspondent_mailbox_status",
    ),
    path(
        "api/correspondent/mailbox/outbox/",
        correspondent_views.correspondent_outbox_view,
        name="correspondent_mailbox_outbox",
    ),
    path(
        "api/correspondent/mailbox/outbox/<str:entity_slug>/<str:letter_id>/ack/",
        correspondent_views.correspondent_outbox_ack_view,
        name="correspondent_mailbox_outbox_ack",
    ),
    path(
        "api/correspondent/mailbox/inbox/",
        correspondent_views.correspondent_inbox_view,
        name="correspondent_mailbox_inbox",
    ),
    path("", views.index_view, name="index"),
    path(
        "house/correspondence/",
        views.house_correspondence_view,
        name="house_correspondence",
    ),
    path(
        "house/shelf-clustering/",
        views.house_shelf_clustering_view,
        name="house_shelf_clustering",
    ),
    path(
        "house/usage/",
        views.house_usage_dashboard_view,
        name="house_usage",
    ),
    path(
        "house/usage/rates/add/",
        views.house_usage_add_rate_view,
        name="house_usage_add_rate",
    ),
    path(
        "house/usage/budgets/save/",
        views.house_usage_save_budgets_view,
        name="house_usage_save_budgets",
    ),
    path("e/<slug:entity_slug>/", include((room_urlpatterns, "room"))),
    # Single-entity backward-compatible root routes:
    *(path(route, view_fn, name=name) for route, view_fn, name in _ROOM_ROUTE_SPECS),
]
