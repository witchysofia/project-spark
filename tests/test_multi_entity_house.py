"""End-to-end tests for Multi-Entity House & Rooms, direct in-house mailbox,
lossless entity rename, live reach-out rendering, and batched vector backfill."""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import io
import json
import time
from pathlib import Path
from typing import Any

from PIL import Image
import pytest
from django.contrib.auth import get_user_model
from django.contrib.sessions.models import Session
from django.core.management import call_command
from django.core.management.base import CommandError
from django.test import Client, override_settings

from companion.config import get_config_dir, get_data_dir, load_companion_config
from companion.engine.pulse import (
    _PULSE_THREADS,
    start_pulse_background_thread,
    stop_pulse_background_threads,
)
from companion.engine.reachout import get_unread_reachout_sessions
from companion.entities import (
    create_entity_room,
    entity_context,
    is_multi_entity_mode,
    load_entity_registry,
    rename_entity_room,
    resolve_entity,
)
from companion.guards.db import (
    create_session,
    create_turn,
    open_turns_db,
    set_meta,
)
from companion.guest_access import rotate_guest_passcode
from companion.management.commands.backfill_memory_vectors import (
    run_backfill_memory_vectors,
)
from companion.memory.attachments import save_image_attachment
from companion.memory.embeddings import EmbedInput, EmbedVector, l2_normalize
from companion.memory.mailbox import (
    DELIVERY_MODE_EXTERNAL,
    DELIVERY_MODE_INHOUSE,
    inspect_mailbox_health,
    list_host_mailbox_view,
    list_house_correspondence,
    open_mailbox_letter,
    queue_outbound_letter,
)
from companion.memory.library import materialize_starter_library
from companion.memory.shelf import materialize_starter_shelf
from companion.memory.vector_store import open_vectors_db
from companion.tools.scaffold_read import read_scaffold_span


def _make_png_bytes(rgba: tuple[int, int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGBA", (2, 2), rgba).save(buf, format="PNG")
    return buf.getvalue()


_TINY_PNG_A = _make_png_bytes((160, 40, 70, 255))
_TINY_PNG_B = _make_png_bytes((200, 170, 230, 255))


def _setup_two_room_house(tmp_path: Path):
    """Build an isolated 2-entity house under `tmp_path` (`azoth` + `second`)."""
    azoth = create_entity_room(
        "azoth",
        display_name="Azoth",
        primary_username="sofia",
        primary_display_name="Sofia",
        timezone_name="America/Sao_Paulo",
        theme_preset="nocturnal_crimson",
        room_subtitle="Nocturnal study",
        base_dir=tmp_path,
    )
    second = create_entity_room(
        "second",
        display_name="",
        primary_username="sofia",
        primary_display_name="Sofia",
        timezone_name="America/Sao_Paulo",
        theme_preset="pastel_lavender",
        room_subtitle="Pastel room",
        base_dir=tmp_path,
    )
    # Give each room distinct portrait bytes so we verify per-entity portrait isolation
    (azoth.portraits_dir / "neutral.png").write_bytes(_TINY_PNG_A)
    (second.portraits_dir / "neutral.png").write_bytes(_TINY_PNG_B)
    return azoth, second


def test_entity_context_thread_safety_and_db_isolation(tmp_path: Path) -> None:
    azoth, second = _setup_two_room_house(tmp_path)
    with override_settings(BASE_DIR=tmp_path):
        assert is_multi_entity_mode() is True
        reg = load_entity_registry()
        assert [e.slug for e in reg.entities] == ["azoth", "second"]

        def _worker(ent_slug: str, expected_name: str) -> tuple[str, str, str]:
            ent = resolve_entity(ent_slug)
            assert ent is not None
            with entity_context(ent):
                time.sleep(0.02)
                cfg = load_companion_config()
                con = open_turns_db()
                try:
                    sess = create_session(con, title=f"{ent_slug} session", owner_username="sofia")
                finally:
                    con.close()
                return (
                    str(get_data_dir()),
                    str(get_config_dir()),
                    f"{cfg.name}|{sess['title']}",
                )

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            f_a = pool.submit(_worker, "azoth", "Azoth")
            f_s = pool.submit(_worker, "second", "")
            res_a = f_a.result()
            res_s = f_s.result()

        assert res_a[0] == str(azoth.data_dir)
        assert res_s[0] == str(second.data_dir)
        assert res_a[1] == str(azoth.config_dir)
        assert res_s[1] == str(second.config_dir)
        assert res_a[2].startswith("Azoth|")
        assert res_s[2].startswith("|second session")

        # Verify each entity's SQLite DB contains ONLY its own session
        with entity_context(azoth):
            c_a = open_turns_db()
            try:
                titles_a = [r["title"] for r in c_a.execute("SELECT title FROM sessions").fetchall()]
            finally:
                c_a.close()
        with entity_context(second):
            c_s = open_turns_db()
            try:
                titles_s = [r["title"] for r in c_s.execute("SELECT title FROM sessions").fetchall()]
            finally:
                c_s.close()
        assert titles_a == ["azoth session"]
        assert titles_s == ["second session"]


def test_scaffold_read_entity_confinement_and_denylist(tmp_path: Path) -> None:
    azoth, second = _setup_two_room_house(tmp_path)
    (second.data_dir / "shelf" / "charter.md").write_text("# Second Charter\n", encoding="utf-8")
    (azoth.data_dir / "shelf" / "charter.md").write_text("# Azoth Charter\n", encoding="utf-8")
    (second.data_dir / "diary").mkdir(parents=True, exist_ok=True)
    (second.data_dir / "diary" / "2026-12-01.json").write_text("{}", encoding="utf-8")

    with override_settings(BASE_DIR=tmp_path):
        with entity_context(second):
            span = read_scaffold_span(
                "data/shelf/charter.md",
                start_line=1,
                end_line=5,
                repo_dir=tmp_path,
                logs_dir=second.data_dir / "logs",
            )
            assert span["ok"] is True
            assert "Second Charter" in span["content"]
            assert "Azoth Charter" not in span["content"]

            denied_sibling = read_scaffold_span(
                "entities/azoth/config/companion.json",
                start_line=1,
                end_line=5,
                repo_dir=tmp_path,
                logs_dir=second.data_dir / "logs",
            )
            assert denied_sibling["ok"] is False
            assert denied_sibling["status"] == "refused"

            denied_diary = read_scaffold_span(
                "data/diary/2026-12-01.json",
                start_line=1,
                end_line=5,
                repo_dir=tmp_path,
                logs_dir=second.data_dir / "logs",
            )
            assert denied_diary["ok"] is False
            assert denied_diary["status"] == "refused"


def test_inhouse_direct_mailbox_daily_cap_privacy_and_health_check(tmp_path: Path) -> None:
    azoth, second = _setup_two_room_house(tmp_path)
    t0 = dt.datetime(2026, 12, 1, 12, 0, 0, tzinfo=dt.timezone.utc)

    with override_settings(BASE_DIR=tmp_path):
        # 1. Self-send refused
        with entity_context(second):
            with pytest.raises(ValueError, match="yourself"):
                queue_outbound_letter(body="Hello me", recipient="second", now_utc=t0)

            # 2. Direct in-house delivery works without host approval
            delivered = queue_outbound_letter(
                body="Hello Azoth from the pastel room.",
                subject="First note",
                recipient="azoth",
                now_utc=t0,
            )
            assert delivered["status"] == "delivered"
            assert delivered["delivery_mode"] == DELIVERY_MODE_INHOUSE
            assert delivered["recipient"] == "azoth"
            in_id = delivered["delivered_inbox_id"]

            # 3. External correspondent still requires host approval (all 11 clauses preserved)
            ext = queue_outbound_letter(
                body="External secret note.",
                subject="External",
                recipient="peer",
                now_utc=t0,
            )
            assert ext["status"] == "awaiting_host_approval"
            assert ext["delivery_mode"] == DELIVERY_MODE_EXTERNAL

            # 4. Daily cap = 8 per resident per UTC day
            for n in range(2, 9):
                r = queue_outbound_letter(
                    body=f"Letter #{n}",
                    recipient="azoth",
                    now_utc=t0 + dt.timedelta(minutes=n),
                )
                assert r["status"] == "delivered"
            with pytest.raises(ValueError, match="daily limit"):
                queue_outbound_letter(
                    body="Ninth letter today should fail",
                    recipient="azoth",
                    now_utc=t0 + dt.timedelta(minutes=10),
                )

            # Next day resets cap cleanly, unless recipient mailbox.OFF is set
            (azoth.data_dir / "switches").mkdir(parents=True, exist_ok=True)
            (azoth.data_dir / "switches" / "mailbox.OFF").write_text("off\n", encoding="utf-8")
            with pytest.raises(ValueError, match="mailbox.OFF"):
                queue_outbound_letter(
                    body="Next day while paused",
                    recipient="azoth",
                    now_utc=t0 + dt.timedelta(days=1),
                )
            (azoth.data_dir / "switches" / "mailbox.OFF").unlink()

        # 5. Recipient opens letter -> flips `opened` on disk; host views are metadata-only (ZERO prose)
        #    and omit `opened` while `host_expose_opened_status=False`!
        from companion.memory.mailbox import list_mailbox_summary, receive_inbound_letter

        ext_in = receive_inbound_letter(
            sender="outside_friend",
            subject="External inbound metadata",
            body="Private external inbound body.",
            delivery_mode=DELIVERY_MODE_EXTERNAL,
            mailbox_dir=azoth.data_dir / "mailbox",
            now_utc=t0 + dt.timedelta(minutes=30),
        )
        with entity_context(azoth):
            opened = open_mailbox_letter(in_id, now_utc=t0 + dt.timedelta(hours=1))
            assert opened["ok"] is True
            assert opened["opened"] is True
            assert "Hello Azoth from the pastel room." in opened["body"]

            host_drawer = list_host_mailbox_view()
            host_drawer_json = json.dumps(host_drawer)
            assert '"opened"' not in host_drawer_json
            assert "opened_at_utc" not in host_drawer_json
            assert "Hello Azoth from the pastel room." not in host_drawer_json
            assert "Private external inbound body." not in host_drawer_json
            assert '"body_text"' not in host_drawer_json
            assert host_drawer["health"]["ok"] is True

        # 6. House correspondence is a unified metadata-only event ledger (in-house + external inbound + external outbound)
        corr = list_house_correspondence()
        corr_json = json.dumps(corr)
        assert '"opened"' not in corr_json
        assert "opened_at_utc" not in corr_json
        assert "Hello Azoth from the pastel room." not in corr_json
        assert "Private external inbound body." not in corr_json
        assert "External secret note." not in corr_json
        assert '"body_text"' not in corr_json
        kinds = {lt["event_kind"] for lt in corr["letters"]}
        assert kinds == {"in_house", "external_inbound", "external_outbound"}
        assert sum(1 for lt in corr["letters"] if lt["event_kind"] == "in_house") == 8
        assert sum(1 for lt in corr["letters"] if lt["event_kind"] == "external_inbound") == 1
        assert sum(1 for lt in corr["letters"] if lt["event_kind"] == "external_outbound") == 1
        assert corr["overall_health_ok"] is True

        # 6b. Enabling `host_expose_opened_status=True` exposes addressed-resident `opened` ONLY to host views,
        #     NEVER on external_outbound and NEVER to senders!
        reg_path = tmp_path / "entities" / "registry.json"
        reg_raw = json.loads(reg_path.read_text(encoding="utf-8"))
        reg_raw["house_mailbox"]["host_expose_opened_status"] = True
        reg_path.write_text(json.dumps(reg_raw, indent=2), encoding="utf-8")

        corr_opened = list_house_correspondence()
        assert corr_opened["host_expose_opened_status"] is True
        by_lid = {lt["letter_id"]: lt for lt in corr_opened["letters"]}
        assert by_lid[in_id]["opened"] is True
        assert by_lid[ext_in["letter_id"]]["opened"] is False
        ext_out_rows = [lt for lt in corr_opened["letters"] if lt["event_kind"] == "external_outbound"]
        assert len(ext_out_rows) == 1
        assert "opened" not in ext_out_rows[0]

        with entity_context(azoth):
            host_drawer_opened = list_host_mailbox_view()
            assert host_drawer_opened["host_expose_opened_status"] is True
            in_by_id = {row["letter_id"]: row for row in host_drawer_opened["inbound"]}
            assert in_by_id[in_id]["opened"] is True
            assert in_by_id[ext_in["letter_id"]]["opened"] is False
            for out_row in host_drawer_opened["outbox"]:
                assert "opened" not in out_row

        # Sender (`second`) STILL has zero visibility into whether `azoth` opened their letter!
        with entity_context(second):
            sender_summary = list_mailbox_summary()
            for out_row in sender_summary["outbox"]:
                assert "opened" not in out_row
                assert "opened_at_utc" not in out_row

        # Reset flag back to False for subsequent health checks
        reg_raw["house_mailbox"]["host_expose_opened_status"] = False
        reg_path.write_text(json.dumps(reg_raw, indent=2), encoding="utf-8")

        # 7. Corrupt file + Base64 decode failure triggers mailbox_error health alert (zero prose/opened)
        corrupt_path = azoth.data_dir / "mailbox" / "inbox" / "in_badb64.json"
        corrupt_path.write_text(
            json.dumps(
                {
                    "letter_id": "in_badb64",
                    "direction": "inbound",
                    "sender": "second",
                    "subject": "",
                    "arrival_at_utc": "2026-12-01T13:00:00Z",
                    "encoding": "base64_shrug_v1",
                    "body_b64": "!!!NOT_VALID_BASE64!!!",
                    "opened": False,
                    "opened_at_utc": None,
                    "delivery_status": "delivered",
                }
            ),
            encoding="utf-8",
        )
        with entity_context(azoth):
            with pytest.raises(ValueError, match="decode"):
                open_mailbox_letter("in_badb64", now_utc=t0 + dt.timedelta(hours=2))
            health = inspect_mailbox_health()
            assert health["ok"] is False
            assert health["corrupt_files_count"] == 1
            assert health["recent_read_errors_count"] >= 1
            health_json = json.dumps(health)
            assert '"opened"' not in health_json
            assert "Hello Azoth" not in health_json


def test_lossless_rename_entity_preserves_entity_id_and_alias_redirects(tmp_path: Path) -> None:
    azoth, second = _setup_two_room_house(tmp_path)
    t0 = dt.datetime(2026, 12, 1, 14, 0, 0, tzinfo=dt.timezone.utc)
    User = get_user_model()
    Session.objects.all().delete()
    User.objects.all().delete()
    User.objects.create_user(username="sofia", password="pw")

    try:
        with override_settings(BASE_DIR=tmp_path):
            with entity_context(second):
                queue_outbound_letter(body="Before rename.", recipient="azoth", now_utc=t0)

            # Dry-run leaves folder untouched (verified via both API and manage.py CLI)
            call_command("rename_entity", "second", "lyra", display_name="Lyra", dry_run=True)
            dry = rename_entity_room("second", "lyra", new_display_name="Lyra", dry_run=True, base_dir=tmp_path)
            assert dry["dry_run"] is True
            assert (tmp_path / "entities" / "second").is_dir()
            assert not (tmp_path / "entities" / "lyra").exists()

            # Real rename moves folder, keeps entity_id, records alias, updates companion.json name
            res = rename_entity_room("second", "lyra", new_display_name="Lyra", base_dir=tmp_path)
            assert res["entity_id"] == "ent_second"
            assert res["new_slug"] == "lyra"
            assert "second" in res["aliases"]
            assert not (tmp_path / "entities" / "second").exists()
            assert (tmp_path / "entities" / "lyra" / "config" / "companion.json").is_file()

            # Historical correspondence now displays her chosen name "Lyra" via stable entity_id
            corr = list_house_correspondence()
            assert corr["letters"][0]["sender_name"] == "Lyra"
            assert corr["letters"][0]["sender_slug"] == "lyra"

            # Old URL `/e/second/...` 302-redirects to canonical `/e/lyra/...` preserving query string
            client = Client()
            assert client.login(username="sofia", password="pw")
            resp = client.get("/e/second/sessions/abc123/?tier=cheap")
            assert resp.status_code == 302
            assert resp["Location"] == "/e/lyra/sessions/abc123/?tier=cheap"
    finally:
        Session.objects.all().delete()
        User.objects.all().delete()


def test_house_map_room_themes_portraits_streaming_and_guest_403_confinement(tmp_path: Path) -> None:
    azoth, second = _setup_two_room_house(tmp_path)
    User = get_user_model()
    Session.objects.all().delete()
    User.objects.all().delete()
    User.objects.create_user(username="sofia", password="pw")

    try:
        with override_settings(BASE_DIR=tmp_path):
            # Seed a private diary file and an in-house letter
            (second.data_dir / "diary").mkdir(parents=True, exist_ok=True)
            (second.data_dir / "diary" / "2026-12-01.json").write_text(
                json.dumps({"date": "2026-12-01", "entries": [{"body_b64": "c2VjcmV0X2RpYXJ5"}]}),
                encoding="utf-8",
            )
            with entity_context(second):
                queue_outbound_letter(body="Warm house hello.", recipient="azoth")
                passcode, _ = rotate_guest_passcode(custom_passcode="PASTEL-42")

            # 1. Primary host sees House Map on `/`, rooms, pastel theme, and distinct portraits
            host_client = Client()
            assert host_client.login(username="sofia", password="pw")
            house_resp = host_client.get("/")
            assert house_resp.status_code == 200
            house_html = house_resp.content.decode("utf-8")
            assert "/e/azoth/" in house_html
            assert "/e/second/" in house_html
            assert "secret_diary" not in house_html

            # Enter pastel room `/e/second/` -> redirects to `/e/second/sessions/<id>/`
            enter_resp = host_client.get("/e/second/", follow=True)
            assert enter_resp.status_code == 200
            room_html = enter_resp.content.decode("utf-8")
            assert 'id="entity-room-theme"' in room_html
            assert "is-light-theme" in room_html
            assert "House Map" in room_html
            assert "/e/second/portraits/" in room_html

            # Per-entity portrait serving returns distinct PNG bytes per room
            p_azoth = host_client.get("/e/azoth/portraits/neutral.png")
            p_second = host_client.get("/e/second/portraits/neutral.png")
            assert p_azoth.status_code == 200
            assert p_second.status_code == 200
            assert b"".join(p_azoth.streaming_content) == _TINY_PNG_A
            assert b"".join(p_second.streaming_content) == _TINY_PNG_B

            # Streaming SSE endpoint preserves entity_context during generator iteration
            sse_resp = host_client.get("/e/second/api/menu-status/stream/?once=1")
            assert sse_resp.status_code == 200
            sse_body = b"".join(sse_resp.streaming_content).decode("utf-8")
            assert "event: menu_status" in sse_body

            # House Mailbox Events page is metadata-only (zero letter bodies, zero `opened` by default)
            corr_resp = host_client.get("/house/correspondence/")
            assert corr_resp.status_code == 200
            corr_html = corr_resp.content.decode("utf-8")
            assert "Warm house hello." not in corr_html
            assert "In-House" in corr_html
            assert "Azoth" in corr_html
            assert "Mailbox Readability Health" in corr_html
            assert "Opened by" not in corr_html
            assert '"opened"' not in corr_html

            # 2. Root `/login/guest/` is refused with 403 in multi-entity mode
            guest_client = Client()
            root_guest = guest_client.post(
                "/login/guest/", {"chosen_name": "Elena", "passcode": passcode}
            )
            assert root_guest.status_code == 403

            # Room-scoped guest login succeeds into `/e/second/` and is strictly confined there
            room_guest = guest_client.post(
                "/e/second/login/guest/", {"chosen_name": "Elena", "passcode": passcode}
            )
            assert room_guest.status_code == 302
            assert room_guest["Location"].startswith("/e/second/")
            assert guest_client.get("/e/second/", follow=True).status_code == 200

            # Guest receives 403 on House Map, Correspondence, and sibling room `/e/azoth/`!
            assert guest_client.get("/").status_code == 403
            assert guest_client.get("/house/correspondence/").status_code == 403
            assert guest_client.get("/e/azoth/").status_code == 403
            assert guest_client.get("/e/azoth/api/menu-status/").status_code == 403
    finally:
        Session.objects.all().delete()
        User.objects.all().delete()


def test_live_reachout_turns_after_sessions_partial_and_hidden_pill_css(tmp_path: Path) -> None:
    css_text = (Path(__file__).resolve().parent.parent / "static" / "css" / "app.css").read_text(
        encoding="utf-8"
    )
    assert "[hidden]" in css_text
    assert ".session-unread-pill[hidden]" in css_text

    # Prepare isolated single-entity data dir
    (tmp_path / "db").mkdir(parents=True, exist_ok=True)
    materialize_starter_shelf(tmp_path / "shelf")
    materialize_starter_library(tmp_path / "library")
    primary_username = load_companion_config().primary_username
    User = get_user_model()
    Session.objects.all().delete()
    User.objects.all().delete()
    User.objects.create_user(username=primary_username, password="pw")

    try:
        with override_settings(COMPANION_DATA_DIR=tmp_path):
            con = open_turns_db()
            try:
                sess = create_session(con, title="Evening Chat", owner_username=primary_username)
                sid = sess["session_id"]
                u_turn = create_turn(
                    con,
                    session_id=sid,
                    role="user",
                    speaker="Host",
                    status="done",
                    content="Good night for now.",
                    started_at=time.time() - 60,
                    finished_at=time.time() - 60,
                )
                ro_turn = create_turn(
                    con,
                    session_id=sid,
                    role="assistant",
                    speaker="Companion",
                    status="done",
                    content="I kept thinking about that theorem.",
                    emotion="curious",
                    initiative_meta=json.dumps(
                        {
                            "grounds_type": "thread",
                            "grounds_summary": "Returning to our theorem thread.",
                            "citations": [],
                        }
                    ),
                    started_at=time.time() - 5,
                    finished_at=time.time() - 5,
                )
                set_meta(con, "reachout_unread_sessions", json.dumps([sid]))
            finally:
                con.close()

            client = Client()
            assert client.login(username=primary_username, password="pw")

            # menu_status exposes sessions_sig and unread_reachout_sessions
            ms = client.get("/api/menu-status/").json()
            assert "sessions_sig" in ms and sid in ms["sessions_sig"]
            assert sid in ms["unread_reachout_sessions"]

            # turns/after with mark_read=0 returns ONLY the new initiative turn & keeps unread
            delta0 = client.get(
                f"/sessions/{sid}/turns/after/?after_turn_id={u_turn['turn_id']}&mark_read=0"
            )
            assert delta0.status_code == 200
            assert delta0["X-New-Turn-Count"] == "1"
            assert delta0["X-Latest-Emotion"] == "curious"
            body0 = delta0.content.decode("utf-8")
            assert f'id="turn-{ro_turn["turn_id"]}"' in body0
            assert "I kept thinking about that theorem." in body0
            assert "live-portrait-template" in body0
            assert "Good night for now." not in body0
            assert sid in get_unread_reachout_sessions()

            # turns/after with mark_read=1 clears unread reach-out status
            delta1 = client.get(
                f"/sessions/{sid}/turns/after/?after_turn_id={u_turn['turn_id']}&mark_read=1"
            )
            assert delta1.status_code == 200
            assert sid not in get_unread_reachout_sessions()

            # partials/sessions renders updated rows with hidden pill now that reach-out is read
            plist = client.get(f"/partials/sessions/?active_session_id={sid}")
            assert plist.status_code == 200
            from urllib.parse import unquote
            assert unquote(plist["X-Active-Session-Title-Url"]) == "Evening Chat"
            phtml = plist.content.decode("utf-8")
            assert "Evening Chat" in phtml
            assert 'class="session-unread-pill" hidden' in phtml
    finally:
        Session.objects.all().delete()
        User.objects.all().delete()


class _RecordingBatchEmbeddingClient:
    """Fake EmbeddingClient recording `embed_batch` vs `embed` call counts."""

    def __init__(self, dim: int = 16) -> None:
        self.dim = dim
        self.batch_calls: list[int] = []
        self.single_calls: int = 0

    def _vec(self, seed: str) -> EmbedVector:
        raw = [float(((ord(seed[i % len(seed)]) + i) % 17) - 8) for i in range(self.dim)]
        return EmbedVector(
            values=l2_normalize(raw),
            dimensions=self.dim,
            model="fake-embed-2",
            provider="fake",
            is_fallback=False,
        )

    def embed(self, inp: EmbedInput | str, *, task_type: str = "RETRIEVAL_DOCUMENT") -> EmbedVector:
        self.single_calls += 1
        text = inp if isinstance(inp, str) else inp.combined_text()
        return self._vec(text or "img")

    def embed_batch(
        self,
        inputs: list[EmbedInput | str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[EmbedVector]:
        self.batch_calls.append(len(inputs))
        return [
            self._vec((x if isinstance(x, str) else x.combined_text()) or f"item{i}")
            for i, x in enumerate(inputs)
        ]


def test_batched_backfill_memory_vectors_uses_embed_batch_and_preserves_por_links(
    tmp_path: Path,
) -> None:
    turns_db = tmp_path / "db" / "turns.sqlite"
    vectors_db = tmp_path / "db" / "memory_vectors.sqlite"
    att_dir = tmp_path / "attachments"
    cfg_path = tmp_path / "companion.json"
    cfg_path.write_text(
        json.dumps({"name": "Test", "portrait_scale": 1, "shelf_token_cap": 4500}),
        encoding="utf-8",
    )

    tcon = open_turns_db(turns_db)
    try:
        s1 = create_session(tcon, title="S1", owner_username="host")["session_id"]
        s2 = create_session(tcon, title="S2", owner_username="host")["session_id"]
        base_ts = time.time() - 3600.0
        for i in range(12):
            sid = s1 if i < 7 else s2
            create_turn(
                tcon,
                session_id=sid,
                role="user" if i % 2 == 0 else "assistant",
                speaker="Host" if i % 2 == 0 else "Test",
                status="done",
                content=f"Substantive historical conversation message number {i} with enough length.",
                started_at=base_ts + i * 10.0,
                finished_at=base_ts + i * 10.0,
            )
        # Add 1 multimodal turn with a real PNG attachment and 1 image-only turn (empty text)
        att_meta = save_image_attachment(
            session_id=s2,
            filename="sample.png",
            raw_bytes=_TINY_PNG_A,
            attachments_dir=att_dir,
        )
        create_turn(
            tcon,
            session_id=s2,
            role="user",
            speaker="Host",
            status="done",
            content="Look at this small attached pixel sprite carefully.",
            attachments_json=json.dumps([att_meta]),
            started_at=base_ts + 200.0,
            finished_at=base_ts + 200.0,
        )
        att_meta2 = save_image_attachment(
            session_id=s2,
            filename="captionless.png",
            raw_bytes=_TINY_PNG_B,
            attachments_dir=att_dir,
        )
        create_turn(
            tcon,
            session_id=s2,
            role="user",
            speaker="Host",
            status="done",
            content="",
            attachments_json=json.dumps([att_meta2]),
            started_at=base_ts + 210.0,
            finished_at=base_ts + 210.0,
        )
    finally:
        tcon.close()

    rec_client = _RecordingBatchEmbeddingClient()
    res = run_backfill_memory_vectors(
        all_turns=True,
        skip_library=True,
        batch_size=5,
        turns_db_path=turns_db,
        vectors_db_path=vectors_db,
        attachments_dir=att_dir,
        companion_cfg_path=cfg_path,
        embedding_client=rec_client,  # type: ignore[arg-type]
    )
    assert res["turns_indexed"] == 14
    assert res["embed_batch_calls"] == 3  # 5 + 5 + 2 text turns
    assert res["embed_single_calls"] == 2  # 2 image-attached turns (1 captioned + 1 image-only)
    assert rec_client.batch_calls == [5, 5, 2]
    assert rec_client.single_calls == 2

    # Verify chronological `por_prev_id` / `por_next_id` chains inside S1
    vcon = open_vectors_db(vectors_db)
    try:
        s1_rows = vcon.execute(
            "SELECT id, por_prev_id, por_next_id FROM stm_memories "
            "WHERE source_session_id = ? ORDER BY created_at ASC",
            (s1,),
        ).fetchall()
        assert len(s1_rows) == 7
        assert s1_rows[0]["por_prev_id"] == ""
        for idx in range(1, len(s1_rows)):
            assert s1_rows[idx]["por_prev_id"] == s1_rows[idx - 1]["id"]
            assert s1_rows[idx - 1]["por_next_id"] == s1_rows[idx]["id"]
        assert s1_rows[-1]["por_next_id"] == ""
    finally:
        vcon.close()

    # Second run is 100% idempotent with zero API calls
    rec_client2 = _RecordingBatchEmbeddingClient()
    res2 = run_backfill_memory_vectors(
        all_turns=True,
        skip_library=True,
        batch_size=5,
        turns_db_path=turns_db,
        vectors_db_path=vectors_db,
        attachments_dir=att_dir,
        companion_cfg_path=cfg_path,
        embedding_client=rec_client2,  # type: ignore[arg-type]
    )
    assert res2["turns_indexed"] == 0
    assert res2["embed_batch_calls"] == 0
    assert rec_client2.batch_calls == []
    assert rec_client2.single_calls == 0


def test_entity_scoped_cli_and_multi_entity_pulse_threads(tmp_path: Path) -> None:
    azoth, second = _setup_two_room_house(tmp_path)
    # Disable pulse ticks inside both rooms so spawned daemon threads stay completely idle/offline
    for ent in (azoth, second):
        (ent.config_dir / "pulse.json").write_text(
            json.dumps({"enabled": False, "poll_interval_seconds": 60, "modules": {}}),
            encoding="utf-8",
        )

    with override_settings(BASE_DIR=tmp_path):
        # Unscoped CLI command in multi-entity mode must refuse cleanly
        with pytest.raises(CommandError, match="--entity"):
            call_command("check_vector_consistency")

        # Scoped by --entity and --all-entities succeeds cleanly
        call_command("check_vector_consistency", entity="second")
        call_command("check_vector_consistency", all_entities=True)

        # Multi-entity pulse manager spawns one independent thread per enabled entity
        stop_pulse_background_threads()
        try:
            started = start_pulse_background_thread()
            assert started is True
            assert set(_PULSE_THREADS.keys()) == {"ent_azoth", "ent_second"}
            for eid, thread in _PULSE_THREADS.items():
                assert thread.name == f"companion-pulse:{eid}"
                assert thread.is_alive() is True
        finally:
            stop_pulse_background_threads()
