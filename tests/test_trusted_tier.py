"""Tests for the `trusted` permanent user tier (identical to `family`, except `human` is blocked)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from django.contrib.auth import get_user_model
from django.contrib.auth.models import Group
from django.core.management import call_command

from companion.auth import (
    FAMILY_GROUP_NAME,
    TRUST_PERMANENT,
    TRUSTED_GROUP_NAME,
    SpeakerIdentity,
    resolve_speaker_from_user,
)
from companion.engine.prompt_layout import build_block1_speaker_static
from companion.engine.turn_loop import _make_block_filter, _make_claim_filter
from companion.memory.library import materialize_starter_library
from companion.memory.threads import make_manage_threads_tool_handler


def test_create_user_trusted_group_and_resolve_speaker(tmp_path: Path) -> None:
    cfg_path = tmp_path / "companion.json"
    cfg_path.write_text(
        json.dumps(
            {
                "name": "Azoth",
                "primary_username": "sofia",
                "primary_display_name": "Sofia",
            }
        ),
        encoding="utf-8",
    )

    call_command(
        "create_user",
        "alex",
        "--password",
        "secretpass123",
        "--display-name",
        "Alex",
        "--trusted",
    )
    User = get_user_model()
    user = User.objects.get(username="alex")
    assert user.groups.filter(name=TRUSTED_GROUP_NAME).exists()
    assert not user.groups.filter(name=FAMILY_GROUP_NAME).exists()
    assert not user.is_superuser

    sp = resolve_speaker_from_user(user, companion_cfg_path=cfg_path)
    assert sp.is_primary is False
    assert sp.is_family is False
    assert sp.is_trusted is True
    assert sp.trust_tier == TRUST_PERMANENT
    assert sp.role_label == "trusted"

    # Cannot combine --family and --trusted
    with pytest.raises(Exception):
        call_command("create_user", "bad", "--password", "secretpass123", "--family", "--trusted")


def test_trusted_block_filter_threads_and_prompt(tmp_path: Path) -> None:
    trusted_sp = SpeakerIdentity(
        username="alex",
        display_name="Alex",
        is_primary=False,
        is_family=False,
        is_trusted=True,
        trust_tier=TRUST_PERMANENT,
    )
    family_sp = SpeakerIdentity(
        username="mom",
        display_name="Mom",
        is_primary=False,
        is_family=True,
        is_trusted=False,
        trust_tier=TRUST_PERMANENT,
    )

    t_filter = _make_block_filter(trusted_sp)
    f_filter = _make_block_filter(family_sp)

    # Family allows `human`, denies `cosmology`
    assert f_filter("human") is True
    assert f_filter("cosmology") is False

    # Trusted denies BOTH `human` and `cosmology`, while allowing companion & people/* blocks
    assert t_filter("human") is False
    assert t_filter("cosmology") is False
    assert t_filter("positions") is True
    assert t_filter("threads") is True
    assert t_filter("mistakes") is True
    assert t_filter("people/alex") is True
    assert t_filter("people/sofia") is True

    # Thread visibility & manage_threads match family (unfiltered across users)
    assert _make_claim_filter(trusted_sp, primary_username="sofia") is None
    lib_dir = materialize_starter_library(tmp_path / "library")
    handler = make_manage_threads_tool_handler(
        speaker=trusted_sp,
        library_dir=lib_dir,
        archive_dir=tmp_path / "archive",
        backups_dir=tmp_path / "backups",
        changes_dir=tmp_path / "changes",
    )
    listed = handler({"action": "list"})
    assert listed["status"] == "ok"

    # Prompt layout describes trusted user accurately without claiming `human.json` access
    block_text = build_block1_speaker_static(
        trusted_sp,
        primary_display_name="Sofia",
    )
    assert "trusted user" in block_text
    assert "`human.json`, `cosmology.json`" in block_text
