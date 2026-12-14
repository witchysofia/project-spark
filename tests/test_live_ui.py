"""UI & template tests for primary-only Start Call button, mid-call text box, and live turn badges."""

from __future__ import annotations

import json

from companion.views import _enrich_turns_for_template


def test_enrich_turns_separates_live_meta_and_marks_inferred_emotion():
    turns = [
        {
            "turn_id": "t_u1",
            "role": "user",
            "status": "done",
            "content": "Check ID 42",
            "initiative_meta": json.dumps(
                {
                    "transport": "gemini_live",
                    "call_id": "call_1",
                    "input_modality": "typed_in_call",
                }
            ),
        },
        {
            "turn_id": "t_a1",
            "role": "assistant",
            "status": "done",
            "content": "I checked—",
            "emotion": "guarded",
            "emotion_source": "live_inferred",
            "initiative_meta": json.dumps(
                {
                    "transport": "gemini_live",
                    "call_id": "call_1",
                    "input_modality": "typed_in_call",
                    "interrupted": True,
                }
            ),
        },
        {
            "turn_id": "t_a2",
            "role": "assistant",
            "status": "done",
            "content": "Confirmed.",
            "emotion": "intrigued",
            "emotion_source": "live_self_report",
            "initiative_meta": json.dumps(
                {
                    "transport": "gemini_live",
                    "call_id": "call_1",
                    "input_modality": "voice_transcription",
                }
            ),
        },
    ]

    enriched = _enrich_turns_for_template(turns)
    # Never misclassified as an Initiative reach-out
    assert enriched[0]["initiative"] is None
    assert enriched[1]["initiative"] is None
    assert enriched[0]["live_meta"]["input_modality"] == "typed_in_call"
    assert enriched[1]["live_meta"]["interrupted"] is True
    # Strict visual distinction for classifier-inferred vs self-reported emotion
    assert enriched[1]["emotion_display"] == "guarded (inferred)"
    assert "(inferred)" not in enriched[2]["emotion_display"]
    assert "intrigued" in enriched[2]["emotion_display"]


def test_chat_template_gates_start_call_button_to_primary_user_only():
    from django.template.loader import render_to_string

    base_ctx = {
        "companion_name": "Morgana",
        "portrait_scale": 1,
        "portrait_state": "neutral",
        "speaker_username": "sofia",
        "speaker_display_name": "Sofia",
        "active_session": {"session_id": "sess_1", "title": "Evening"},
        "sessions": [],
        "turns": [],
        "selected_tier": "cheap",
        "selected_mode": "chat",
        "turn_modes": [],
        "tier_groups": [
            {
                "tier_id": "cheap",
                "label": "cheap",
                "models": [
                    {
                        "value": "cheap",
                        "model": "deepseek-flash",
                        "provider": "openai_compatible",
                        "supports_vision": False,
                        "max_tokens": 4096,
                    }
                ],
            }
        ],
        "outbound_is_enabled": False,
        "pending_draft_count": 0,
        "unreviewed_change_count": 0,
        "open_objection_count": 0,
        "open_suggestion_count": 0,
        "pending_shelf_proposals_count": 0,
        "unread_reachout_sessions": set(),
        "live_ws_path": "/ws/sessions/sess_1/live/",
        "live_portrait_base_url": "/static/portraits/",
        "live_client_silence_gate": True,
    }

    primary_html = render_to_string(
        "companion/chat.html",
        {**base_ctx, "is_primary_user": True, "live_call_available": True},
    )
    assert 'id="start-live-call-btn"' in primary_html
    assert 'id="live-call-bar"' in primary_html
    assert 'id="live-text-input"' in primary_html
    assert 'id="live-end-call-btn"' in primary_html
    assert 'id="live-wrapup-btn"' not in primary_html
    assert 'value="live"' not in primary_html

    guest_html = render_to_string(
        "companion/chat.html",
        {**base_ctx, "is_primary_user": False, "live_call_available": False},
    )
    assert 'id="start-live-call-btn"' not in guest_html
    assert 'id="live-call-bar"' not in guest_html
