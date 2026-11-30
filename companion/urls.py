from django.urls import path

from companion import views

app_name = "companion"

urlpatterns = [
    path("login/", views.CompanionLoginView.as_view(), name="login"),
    path("login/guest/", views.guest_login_view, name="guest_login"),
    path("logout/", views.CompanionLogoutView.as_view(), name="logout"),
    path("", views.index_view, name="index"),
    path("sessions/new/", views.new_session_view, name="new_session"),
    path("sessions/<str:session_id>/", views.session_view, name="session_detail"),
    path(
        "sessions/<str:session_id>/delete/",
        views.delete_session_view,
        name="delete_session",
    ),
    path(
        "sessions/<str:session_id>/messages/",
        views.post_message_view,
        name="post_message",
    ),
    path(
        "sessions/<str:session_id>/attachments/<str:att_id>/",
        views.turn_attachment_view,
        name="turn_attachment",
    ),
    path("turns/<str:turn_id>/stream/", views.stream_turn_view, name="turn_stream"),
    path("drawers/drafts/", views.drawer_drafts_view, name="drawer_drafts"),
    path(
        "drafts/<str:draft_id>/diff/",
        views.draft_diff_modal_view,
        name="draft_diff",
    ),
    path(
        "drafts/<str:draft_id>/approve/",
        views.approve_draft_view,
        name="approve_draft",
    ),
    path(
        "drafts/<str:draft_id>/reject/",
        views.reject_draft_view,
        name="reject_draft",
    ),
    path(
        "changes/<str:change_id>/diff/",
        views.change_diff_modal_view,
        name="change_diff",
    ),
    path(
        "changes/<str:change_id>/acknowledge/",
        views.acknowledge_change_view,
        name="acknowledge_change",
    ),
    path(
        "changes/<str:change_id>/flag/",
        views.flag_change_view,
        name="flag_change",
    ),
    path(
        "changes/<str:change_id>/revert/",
        views.revert_change_view,
        name="revert_change",
    ),
    path("drawers/diary/", views.drawer_diary_view, name="drawer_diary"),
    path("diary/write/", views.write_diary_view, name="write_diary"),
    path("drawers/shelf/", views.drawer_shelf_view, name="drawer_shelf"),
    path("drawers/thinking/", views.drawer_thinking_view, name="drawer_thinking"),
    path(
        "shelf/proposals/create/",
        views.create_shelf_proposal_view,
        name="create_shelf_proposal",
    ),
    path(
        "shelf/proposals/<str:proposal_id>/apply/",
        views.apply_shelf_proposal_view,
        name="apply_shelf_proposal",
    ),
    path(
        "shelf/proposals/<str:proposal_id>/withdraw/",
        views.withdraw_shelf_proposal_view,
        name="withdraw_shelf_proposal",
    ),
    path("drawers/my-card/", views.drawer_my_card_view, name="drawer_my_card"),
    path("drawers/objections/", views.drawer_objections_view, name="drawer_objections"),
    path(
        "objections/<str:objection_id>/respond/",
        views.respond_objection_view,
        name="respond_objection",
    ),
    path("drawers/suggestions/", views.drawer_suggestions_view, name="drawer_suggestions"),
    path(
        "suggestions/<str:suggestion_id>/respond/",
        views.respond_suggestion_view,
        name="respond_suggestion",
    ),
    path("drawers/reflection/", views.drawer_reflection_view, name="drawer_reflection"),
    path("drawers/guests/", views.drawer_guests_view, name="drawer_guests"),
    path(
        "guests/passcode/rotate/",
        views.rotate_guest_passcode_view,
        name="rotate_guest_passcode",
    ),
    path(
        "guests/passcode/disable/",
        views.disable_guest_passcode_view,
        name="disable_guest_passcode",
    ),
    path(
        "guests/passcode/resume/",
        views.resume_guest_tab_view,
        name="resume_guest_tab",
    ),
    path(
        "guests/<str:username>/revoke/",
        views.revoke_guest_view,
        name="revoke_guest",
    ),
    path(
        "guests/<str:username>/promote/",
        views.promote_guest_view,
        name="promote_guest",
    ),
    path("reflection/run/", views.run_reflection_view, name="run_reflection"),
    path("reflection/tune/", views.run_tune_view, name="run_tune"),
    path("reflection/dreamcycle/", views.run_dreamcycle_view, name="run_dreamcycle"),
    path("reflection/idle-thoughts/", views.run_idle_thoughts_view, name="run_idle_thoughts"),
    path("reflection/reach-out/", views.run_reachout_view, name="run_reachout"),
    path("reflection/dream/", views.run_dream_view, name="run_dream"),
    path("nightmares/halt/", views.halt_nightmares_view, name="halt_nightmares"),
    path(
        "nightmares/reviews/<str:review_id>/resolve/",
        views.resolve_nightmare_review_view,
        name="resolve_nightmare_review",
    ),
    path("reflection/permanence/", views.run_permanence_view, name="run_permanence"),
    path("reflection/browser/close/", views.close_browser_session_view, name="close_browser_session"),
    path(
        "reading-log/<str:claim_id>/mark-reviewed/",
        views.mark_reading_reviewed_view,
        name="mark_reading_reviewed",
    ),
    path(
        "reflection/scheduled-knocks/<str:knock_id>/cancel/",
        views.cancel_scheduled_knock_view,
        name="cancel_scheduled_knock",
    ),
    path(
        "reflection/presence-override/",
        views.set_presence_override_view,
        name="set_presence_override",
    ),
    path(
        "reflection/security/toggle-scanner/",
        views.toggle_injection_scanner_view,
        name="toggle_injection_scanner",
    ),
    path("drawers/mailbox/", views.drawer_mailbox_view, name="drawer_mailbox"),
    path(
        "mailbox/inbound/receive/",
        views.receive_mailbox_inbound_view,
        name="receive_mailbox_inbound",
    ),
    path(
        "mailbox/outbox/<str:letter_id>/decide/",
        views.decide_mailbox_outbox_view,
        name="decide_mailbox_outbox",
    ),
    path(
        "mailbox/outbox/<str:letter_id>/delivery/",
        views.record_mailbox_delivery_view,
        name="record_mailbox_delivery",
    ),
    path("api/menu-status/", views.menu_status_view, name="menu_status"),
    path("api/menu-status/stream/", views.menu_status_stream_view, name="menu_status_stream"),
]
