"""Tests for vision capability config, validated image attachments, multimodal LLM
serialization, vision-aware turn routing, and auth-scoped web upload/serving."""

from __future__ import annotations

import base64
import io
import json
import shutil
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from django.conf import settings
from django.contrib.auth import get_user_model
from django.contrib.sessions.models import Session
from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import Client, override_settings
from PIL import Image

from companion import views as companion_views
from companion.config import ModelsConfig, ModelTierConfig, load_models_config
from companion.engine.turn_loop import _recent_messages_from_turns, run_turn
from companion.guards.chip_policy import ConfigError
from companion.guards.db import (
    create_session,
    create_turn,
    list_session_turns,
    open_turns_db,
)
from companion.llm.client import (
    CompletionResult,
    LLMClient,
    LLMError,
    StreamChunk,
    _to_anthropic_messages,
    _to_gemini_contents,
    _to_openai_messages,
)
from companion.memory.attachments import (
    MAX_ATTACHMENT_BYTES,
    MAX_INLINE_HISTORY_IMAGES,
    AttachmentValidationError,
    delete_session_attachments,
    parse_attachments_json,
    resolve_attachment_file,
    save_image_attachment,
)
from companion.memory.changelog import _is_redacted_path, _sanitize_config_snapshot
from companion.memory.diary import _format_unrecorded_transcript
from companion.memory.router import read_session_turns_for_tool


def _make_image_bytes(fmt: str = "PNG", size: tuple[int, int] = (12, 8), color: tuple[int, int, int] = (160, 40, 60)) -> bytes:
    buf = io.BytesIO()
    img = Image.new("RGB", size, color=color)
    img.save(buf, format=fmt)
    return buf.getvalue()


class RecordingVisionLLMClient(LLMClient):
    """Test double that records incoming messages/system_prompt while enforcing LLMClient guards."""

    def __init__(
        self,
        stream_rounds: list[list[StreamChunk]],
        complete_results: list[CompletionResult] | None = None,
    ) -> None:
        super().__init__()
        self._stream_rounds = list(stream_rounds)
        self._complete_results = list(complete_results or [])
        self.recorded_calls: list[dict[str, Any]] = []

    def stream_chat(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> Iterator[StreamChunk]:
        # Run the same fail-closed check as real LLMClient.
        for msg in messages:
            if msg.get("images"):
                if msg.get("role") != "user":
                    raise LLMError("non-user images forbidden")
                if not tier.supports_vision:
                    raise LLMError("vision not supported on tier")
        self.recorded_calls.append(
            {
                "tier": tier,
                "system_prompt": system_prompt,
                "messages": messages,
                "tools": tools,
            }
        )
        yield from self._stream_rounds.pop(0)

    def complete(
        self,
        tier: ModelTierConfig,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
    ) -> CompletionResult:
        if self._complete_results:
            return self._complete_results.pop(0)
        return CompletionResult(
            content="neutral",
            tool_calls=(),
            chip_id=tier.chip_id,
            model=tier.model,
            endpoint=tier.endpoint,
            prompt_tokens=10,
            completion_tokens=2,
        )


@pytest.fixture
def isolated_env(tmp_path: Path) -> Iterator[dict[str, Any]]:
    data_dir = tmp_path / "data"
    shutil.copytree(Path(settings.COMPANION_DATA_DIR) / "shelf", data_dir / "shelf")
    shutil.copytree(
        Path(settings.COMPANION_DATA_DIR) / "library",
        data_dir / "library",
        ignore=shutil.ignore_patterns("people"),
    )
    for sub in (
        "db",
        "drafts",
        "diary",
        "eras",
        "archive",
        "attachments",
        "backups",
        "changes",
        "logs",
        "stats",
        "shelf_proposals",
        "objections",
        "suggestions",
    ):
        (data_dir / sub).mkdir(parents=True, exist_ok=True)
    (data_dir / "library" / "people").mkdir(parents=True, exist_ok=True)

    User = get_user_model()
    Session.objects.all().delete()
    User.objects.all().delete()
    sofia = User.objects.create_superuser(
        username="sofia",
        email="",
        password="sofia-test-password",
        first_name="Sofia",
    )
    guest = User.objects.create_user(
        username="elena",
        email="",
        password="guest-test-password",
        first_name="Elena",
    )
    with override_settings(COMPANION_DATA_DIR=data_dir):
        yield {"data_dir": data_dir, "sofia": sofia, "guest": guest}
    Session.objects.all().delete()
    User.objects.all().delete()


class TestVisionConfigAndChangelog:
    def test_live_models_config_vision_flags(self) -> None:
        cfg = load_models_config()
        assert cfg.tiers["cheap"].model == "deepseek-flash"
        assert cfg.tiers["cheap"].supports_vision is True
        assert cfg.tiers["premium"].supports_vision is True
        assert cfg.tiers["local"].supports_vision is False

    def test_models_config_defaults_and_rejects_non_bool_supports_vision(
        self, tmp_path: Path
    ) -> None:
        default_cfg = tmp_path / "models_default.json"
        default_cfg.write_text(
            json.dumps(
                {
                    "default_chat_tier": "cheap",
                    "tiers": {
                        "cheap": {
                            "provider": "openai_compatible",
                            "model": "deepseek-flash",
                            "endpoint": "https://api.deepseek.com/chat/completions",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        loaded = load_models_config(default_cfg)
        assert loaded.tiers["cheap"].supports_vision is False

        bad_cfg = tmp_path / "models_bad.json"
        bad_cfg.write_text(
            json.dumps(
                {
                    "default_chat_tier": "cheap",
                    "tiers": {
                        "cheap": {
                            "provider": "openai_compatible",
                            "model": "deepseek-flash",
                            "endpoint": "https://api.deepseek.com/chat/completions",
                            "supports_vision": "yes",
                        }
                    },
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ConfigError, match="supports_vision"):
            load_models_config(bad_cfg)

    def test_changelog_tracks_supports_vision_and_redacts_attachments(self) -> None:
        snap = _sanitize_config_snapshot(
            "models.json",
            {
                "default_chat_tier": "cheap",
                "tiers": {
                    "cheap": {
                        "provider": "openai_compatible",
                        "model": "deepseek-flash",
                        "endpoint": "https://api.deepseek.com/chat/completions",
                        "supports_vision": True,
                    },
                    "local": {
                        "provider": "openai_compatible",
                        "model": "qwen2.5:3b",
                        "endpoint": "http://127.0.0.1:11434/v1/chat/completions",
                    },
                },
            },
        )
        assert snap["tiers"]["cheap"]["supports_vision"] is True
        assert snap["tiers"]["local"]["supports_vision"] is False
        assert _is_redacted_path("data/attachments/sess1/att_abc.png") is True


class TestAttachmentStorage:
    @pytest.mark.parametrize(
        ("fmt", "expected_mime", "expected_ext"),
        [
            ("PNG", "image/png", ".png"),
            ("JPEG", "image/jpeg", ".jpg"),
            ("GIF", "image/gif", ".gif"),
            ("WEBP", "image/webp", ".webp"),
        ],
    )
    def test_save_and_resolve_supported_formats(
        self, tmp_path: Path, fmt: str, expected_mime: str, expected_ext: str
    ) -> None:
        raw = _make_image_bytes(fmt=fmt, size=(16, 10))
        meta = save_image_attachment(
            session_id="sess_01",
            filename=f"../weird/path/sample.{fmt.lower()}",
            raw_bytes=raw,
            attachments_dir=tmp_path / "attachments",
        )
        assert meta["id"].startswith("att_")
        assert meta["mime_type"] == expected_mime
        assert meta["ext"] == expected_ext
        assert meta["width"] == 16
        assert meta["height"] == 10
        assert meta["size_bytes"] == len(raw)
        assert "/" not in meta["filename"]
        assert "\\" not in meta["filename"]

        resolved = resolve_attachment_file(
            "sess_01",
            meta["id"],
            attachments_dir=tmp_path / "attachments",
        )
        assert resolved is not None
        path, mime = resolved
        assert mime == expected_mime
        assert path.read_bytes() == raw

    def test_rejects_corrupt_spoofed_oversized_and_traversal(self, tmp_path: Path) -> None:
        att_dir = tmp_path / "attachments"
        with pytest.raises(AttachmentValidationError, match="not a valid"):
            save_image_attachment(
                session_id="sess_01",
                filename="fake.png",
                raw_bytes=b"<html>not an image</html>",
                attachments_dir=att_dir,
            )
        with pytest.raises(AttachmentValidationError, match="empty"):
            save_image_attachment(
                session_id="sess_01",
                filename="empty.png",
                raw_bytes=b"",
                attachments_dir=att_dir,
            )
        with pytest.raises(AttachmentValidationError, match="exceeds maximum"):
            save_image_attachment(
                session_id="sess_01",
                filename="huge.png",
                raw_bytes=b"\x89PNG\r\n\x1a\n" + (b"\x00" * MAX_ATTACHMENT_BYTES),
                attachments_dir=att_dir,
            )
        with pytest.raises(AttachmentValidationError, match="invalid session_id"):
            save_image_attachment(
                session_id="../escape",
                filename="ok.png",
                raw_bytes=_make_image_bytes("PNG"),
                attachments_dir=att_dir,
            )
        assert resolve_attachment_file("../escape", "att_0123456789abcdef", attachments_dir=att_dir) is None
        assert resolve_attachment_file("sess_01", "../secret", attachments_dir=att_dir) is None

    def test_a1_2_downscales_oversized_images_strips_exif_transposes_and_blocks_bombs(
        self, tmp_path: Path
    ) -> None:
        att_dir = tmp_path / "attachments"

        # 1. Oversized 3200x1600 image -> resized proportionally to <= 2000px long edge
        big_raw = _make_image_bytes(fmt="PNG", size=(3200, 1600))
        big_meta = save_image_attachment(
            session_id="sess_hard",
            filename="huge_screenshot.png",
            raw_bytes=big_raw,
            attachments_dir=att_dir,
        )
        assert big_meta["width"] == 2000
        assert big_meta["height"] == 1000
        assert big_meta["size_bytes"] <= int(3.5 * 1024 * 1024)

        # 2. JPEG with EXIF Orientation=6 (90 deg CW) + GPS/Software tags -> transposed & stripped!
        exif_buf = io.BytesIO()
        src = Image.new("RGB", (40, 20), color=(20, 120, 220))
        exif = src.getexif()
        exif[0x0112] = 6  # Orientation: Rotate 90 CW (40x20 -> 20x40 after transpose)
        exif[0x0131] = "SecretCamera 1.0"  # Software tag
        src.save(exif_buf, format="JPEG", exif=exif.tobytes())
        exif_meta = save_image_attachment(
            session_id="sess_hard",
            filename="photo.jpg",
            raw_bytes=exif_buf.getvalue(),
            attachments_dir=att_dir,
        )
        assert exif_meta["width"] == 20
        assert exif_meta["height"] == 40
        resolved = resolve_attachment_file("sess_hard", exif_meta["id"], attachments_dir=att_dir)
        assert resolved is not None
        with Image.open(resolved[0]) as saved_img:
            assert len(saved_img.getexif()) == 0
            assert b"SecretCamera" not in resolved[0].read_bytes()

        # 3. Decompression bomb (single edge > 16,384 px) rejected before pixel decode
        bomb_buf = io.BytesIO()
        # Craft a tiny valid PNG header claiming 20000x10 (1-bit palletized compresses to a few KB)
        bomb_img = Image.new("1", (17000, 10), color=0)
        bomb_img.save(bomb_buf, format="PNG")
        with pytest.raises(AttachmentValidationError, match="safety limit"):
            save_image_attachment(
                session_id="sess_hard",
                filename="bomb.png",
                raw_bytes=bomb_buf.getvalue(),
                attachments_dir=att_dir,
            )

    def test_delete_session_attachments_is_scoped(self, tmp_path: Path) -> None:
        att_dir = tmp_path / "attachments"
        m1 = save_image_attachment(
            session_id="sess_a",
            filename="a.png",
            raw_bytes=_make_image_bytes("PNG"),
            attachments_dir=att_dir,
        )
        m2 = save_image_attachment(
            session_id="sess_b",
            filename="b.png",
            raw_bytes=_make_image_bytes("PNG"),
            attachments_dir=att_dir,
        )
        assert delete_session_attachments("sess_a", attachments_dir=att_dir) is True
        assert resolve_attachment_file("sess_a", m1["id"], attachments_dir=att_dir) is None
        assert resolve_attachment_file("sess_b", m2["id"], attachments_dir=att_dir) is not None


class TestLLMMultimodalSerialization:
    def test_openai_gemini_and_anthropic_formatters(self) -> None:
        b64 = base64.b64encode(_make_image_bytes("PNG")).decode("ascii")
        msgs = [
            {"role": "user", "content": "Plain text only"},
            {
                "role": "user",
                "content": "What is this?",
                "images": [{"mime_type": "image/png", "data_b64": b64}],
            },
            {
                "role": "user",
                "content": "",
                "images": [{"mime_type": "image/jpeg", "data_b64": b64}],
            },
        ]

        oa = _to_openai_messages("sys", msgs)
        assert oa[1] == {"role": "user", "content": "Plain text only"}
        assert oa[2]["content"] == [
            {"type": "text", "text": "What is this?"},
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}", "detail": "auto"},
            },
        ]
        # Image-only user message omits empty text block.
        assert oa[3]["content"] == [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{b64}", "detail": "auto"},
            }
        ]

        gm = _to_gemini_contents(msgs)
        assert gm[0] == {"role": "user", "parts": [{"text": "Plain text only"}]}
        assert gm[1] == {
            "role": "user",
            "parts": [
                {"text": "What is this?"},
                {"inlineData": {"mimeType": "image/png", "data": b64}},
            ],
        }
        assert gm[2] == {
            "role": "user",
            "parts": [{"inlineData": {"mimeType": "image/jpeg", "data": b64}}],
        }

        an = _to_anthropic_messages(msgs)
        assert an[0] == {"role": "user", "content": "Plain text only"}
        assert an[1] == {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": b64},
                },
                {"type": "text", "text": "What is this?"},
            ],
        }
        assert an[2] == {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/jpeg", "data": b64},
                }
            ],
        }

    def test_stream_chat_sends_openai_image_payload_and_fails_closed_without_vision(
        self,
    ) -> None:
        captured: list[dict[str, Any]] = []

        def _handler(request: httpx.Request) -> httpx.Response:
            captured.append(json.loads(request.content.decode("utf-8")))
            sse = (
                'data: {"model":"deepseek-flash","choices":[{"delta":{"content":"I see a red rectangle."}}]}\n\n'
                'data: {"model":"deepseek-flash","choices":[],"usage":{"prompt_tokens":120,"completion_tokens":8}}\n\n'
                "data: [DONE]\n\n"
            )
            return httpx.Response(200, text=sse, headers={"Content-Type": "text/event-stream"})

        http_client = httpx.Client(transport=httpx.MockTransport(_handler))
        llm = LLMClient(http_client=http_client)
        b64 = base64.b64encode(_make_image_bytes("PNG")).decode("ascii")
        vision_tier = ModelTierConfig(
            chip_id="cheap",
            provider="openai_compatible",
            model="deepseek-flash",
            endpoint="https://api.deepseek.com/chat/completions",
            api_key_env="",
            supports_vision=True,
        )
        non_vision_tier = ModelTierConfig(
            chip_id="local",
            provider="openai_compatible",
            model="qwen2.5:3b",
            endpoint="http://127.0.0.1:11434/v1/chat/completions",
            api_key_env="",
            supports_vision=False,
        )

        # Fail closed when tier does not support vision
        with pytest.raises(LLMError, match="supports_vision"):
            list(
                llm.stream_chat(
                    non_vision_tier,
                    system_prompt="sys",
                    messages=[
                        {
                            "role": "user",
                            "content": "Look",
                            "images": [{"mime_type": "image/png", "data_b64": b64}],
                        }
                    ],
                )
            )
        assert captured == []

        # Fail closed if images ever appear on an assistant message
        with pytest.raises(LLMError, match="only supported on 'user'"):
            list(
                llm.stream_chat(
                    vision_tier,
                    system_prompt="sys",
                    messages=[
                        {
                            "role": "assistant",
                            "content": "bad",
                            "images": [{"mime_type": "image/png", "data_b64": b64}],
                        }
                    ],
                )
            )
        assert captured == []

        # Succeeds and transmits image_url data URL on vision tier
        res = llm.complete(
            vision_tier,
            system_prompt="sys",
            messages=[
                {
                    "role": "user",
                    "content": "Look at this.",
                    "images": [{"mime_type": "image/png", "data_b64": b64}],
                }
            ],
        )
        assert res.content == "I see a red rectangle."
        assert len(captured) == 1
        user_msg = captured[0]["messages"][1]
        assert user_msg["role"] == "user"
        assert user_msg["content"][0] == {"type": "text", "text": "Look at this."}
        assert user_msg["content"][1]["type"] == "image_url"
        assert user_msg["content"][1]["image_url"]["url"] == f"data:image/png;base64,{b64}"
        http_client.close()


class TestTurnLoopVisionRouting:
    def test_turn_loop_sends_images_on_vision_tier_and_annotates_honestly_on_text_only_tier(
        self, isolated_env: dict[str, Any]
    ) -> None:
        data_dir: Path = isolated_env["data_dir"]
        turns_db = data_dir / "db" / "turns.sqlite"
        locks_db = data_dir / "db" / "locks.sqlite"
        att_dir = data_dir / "attachments"

        con = open_turns_db(turns_db)
        sess = create_session(con, title="Vision Test", owner_username="sofia")
        raw_png = _make_image_bytes("PNG", size=(20, 14))
        meta = save_image_attachment(
            session_id=sess["session_id"],
            filename="portrait_sketch.png",
            raw_bytes=raw_png,
            attachments_dir=att_dir,
        )
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            content="What do you think of this sketch?",
            attachments_json=json.dumps([meta]),
            started_at=100.0,
            finished_at=100.0,
        )
        pending_vision = create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="pending",
            chip_id="cheap",
            started_at=101.0,
        )
        con.close()

        models_cfg = ModelsConfig(
            default_chat_tier="cheap",
            background_jobs={"emotion_classifier": "cheap"},
            tiers={
                "cheap": ModelTierConfig(
                    chip_id="cheap",
                    provider="openai_compatible",
                    model="deepseek-flash",
                    endpoint="https://api.deepseek.com/chat/completions",
                    api_key_env="",
                    supports_vision=True,
                ),
                "local": ModelTierConfig(
                    chip_id="local",
                    provider="openai_compatible",
                    model="qwen2.5:3b",
                    endpoint="http://127.0.0.1:11434/v1/chat/completions",
                    api_key_env="",
                    supports_vision=False,
                ),
            },
        )

        # 1. Vision tier receives inline base64 image + vision chip tag in RUNTIME INVENTORY
        llm_vision = RecordingVisionLLMClient(
            stream_rounds=[
                [
                    StreamChunk(
                        "text",
                        "<shadow>Looking closely at the sketch.</shadow>Clean silhouette.\n<emotion>intrigued | clean lines</emotion>",
                    ),
                    StreamChunk(
                        "done",
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com/chat/completions",
                        prompt_tokens=150,
                        completion_tokens=20,
                    ),
                ]
            ]
        )
        list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pending_vision["turn_id"],
                tier_id="cheap",
                client=llm_vision,
                models_cfg=models_cfg,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                attachments_dir=att_dir,
                shelf_dir=data_dir / "shelf",
                library_dir=data_dir / "library",
            )
        )
        assert len(llm_vision.recorded_calls) == 1
        call = llm_vision.recorded_calls[0]
        user_msg = call["messages"][0]
        assert "active_chip: cheap (deepseek-flash, vision)" in user_msg["content"]
        assert user_msg["content"].endswith("What do you think of this sketch?")
        assert len(user_msg["images"]) == 1
        assert user_msg["images"][0]["mime_type"] == "image/png"
        assert base64.b64decode(user_msg["images"][0]["data_b64"]) == raw_png

        # 2. Switch mid-session to text-only `local` chip -> omits bytes + appends honest note
        con = open_turns_db(turns_db)
        create_turn(
            con,
            session_id=sess["session_id"],
            role="user",
            content="Can you still see it now?",
            started_at=102.0,
            finished_at=102.0,
        )
        pending_local = create_turn(
            con,
            session_id=sess["session_id"],
            role="assistant",
            status="pending",
            chip_id="local",
            started_at=103.0,
        )
        con.close()

        llm_local = RecordingVisionLLMClient(
            stream_rounds=[
                [
                    StreamChunk(
                        "text",
                        "<shadow>On text-only chip now.</shadow>Not on this chip.\n<emotion>neutral | plain fact</emotion>",
                    ),
                    StreamChunk(
                        "done",
                        model="qwen2.5:3b",
                        endpoint="http://127.0.0.1:11434/v1/chat/completions",
                        prompt_tokens=110,
                        completion_tokens=15,
                    ),
                ]
            ]
        )
        list(
            run_turn(
                session_id=sess["session_id"],
                turn_id=pending_local["turn_id"],
                tier_id="local",
                client=llm_local,
                models_cfg=models_cfg,
                turns_db_path=turns_db,
                locks_db_path=locks_db,
                attachments_dir=att_dir,
                shelf_dir=data_dir / "shelf",
                library_dir=data_dir / "library",
            )
        )
        assert len(llm_local.recorded_calls) == 1
        local_call = llm_local.recorded_calls[0]
        assert "active_chip: local (qwen2.5:3b, text-only)" in local_call["messages"][-1]["content"]
        first_user = local_call["messages"][0]
        assert "images" not in first_user
        assert "portrait_sketch.png" in first_user["content"]
        assert "does not support vision" in first_user["content"]

        # 3. Verify offline transcript readers note attached images cleanly without bytes
        con = open_turns_db(turns_db)
        turns_list = list_session_turns(con, sess["session_id"])
        con.close()
        transcript = _format_unrecorded_transcript(
            turns_list,
            companion_name="Azoth",
            primary_username="sofia",
            primary_display_name="Sofia",
        )
        assert "[Attached image(s): portrait_sketch.png]" in transcript
        tool_res = read_session_turns_for_tool(
            sess["session_id"],
            turns_db_path=turns_db,
        )
        assert tool_res["found"] is True
        assert "[Attached image(s): portrait_sketch.png]" in tool_res["turns"][0]["content"]

    def test_inline_image_window_prioritizes_newest_images(self, tmp_path: Path) -> None:
        att_dir = tmp_path / "attachments"
        turns: list[dict[str, Any]] = []
        total = MAX_INLINE_HISTORY_IMAGES + 2
        for idx in range(total):
            meta = save_image_attachment(
                session_id="sess_cap",
                filename=f"img_{idx}.png",
                raw_bytes=_make_image_bytes("PNG"),
                attachments_dir=att_dir,
            )
            turns.append(
                {
                    "turn_id": f"t_{idx}",
                    "session_id": "sess_cap",
                    "role": "user",
                    "status": "done",
                    "content": "",
                    "attachments_json": json.dumps([meta]),
                }
            )
        messages, last_prompt = _recent_messages_from_turns(
            turns,
            exclude_turn_id="pending_x",
            supports_vision=True,
            attachments_dir=att_dir,
        )
        assert len(messages) == total
        # First 2 oldest images omitted from active inline window with truthful note
        for idx in range(2):
            assert "images" not in messages[idx]
            assert f"img_{idx}.png" in messages[idx]["content"]
            assert "omitted from the active inline vision window" in messages[idx]["content"]
        # Most recent MAX_INLINE_HISTORY_IMAGES images loaded inline
        for idx in range(2, total):
            assert len(messages[idx]["images"]) == 1
            assert messages[idx]["images"][0]["filename"] == f"img_{idx}.png"
        assert last_prompt == f"[Attached image(s): img_{total - 1}.png]"


class TestWebVisionAttachments:
    def test_chat_page_exposes_vision_flags_and_multipart_composer_without_cdn(
        self, isolated_env: dict[str, Any]
    ) -> None:
        client = Client()
        assert client.login(username="sofia", password="sofia-test-password") is True
        resp = client.get("/", follow=True)
        assert resp.status_code == 200
        html_body = resp.content.decode("utf-8")
        assert "https://" not in html_body
        assert "http://" not in html_body
        assert 'enctype="multipart/form-data"' in html_body
        assert 'hx-encoding="multipart/form-data"' in html_body
        assert 'id="attach-image-btn"' in html_body
        assert 'id="chat-image-input"' in html_body
        assert 'data-supports-vision="true"' in html_body
        assert 'data-supports-vision="false"' in html_body

    def test_upload_render_stream_isolation_and_delete_cleanup(
        self, isolated_env: dict[str, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        data_dir: Path = isolated_env["data_dir"]
        sofia_client = Client()
        assert sofia_client.login(username="sofia", password="sofia-test-password") is True

        con = open_turns_db()
        sess = create_session(con, title="Session 1", owner_username="sofia")
        con.close()
        sid = sess["session_id"]

        png_bytes = _make_image_bytes("PNG", size=(24, 18))

        # 1. Non-vision tier (`local`) refuses image upload cleanly with 400 and saves nothing
        bad_tier_resp = sofia_client.post(
            f"/sessions/{sid}/messages/",
            {
                "tier": "local",
                "message": "Try on local",
                "images": [SimpleUploadedFile("shot.png", png_bytes, content_type="image/png")],
            },
        )
        assert bad_tier_resp.status_code == 400
        assert not (data_dir / "attachments" / sid).exists()

        # 2. Fake/corrupt bytes fail with 400 and save nothing
        corrupt_resp = sofia_client.post(
            f"/sessions/{sid}/messages/",
            {
                "tier": "cheap",
                "message": "Corrupt",
                "images": [SimpleUploadedFile("evil.png", b"not-a-png", content_type="image/png")],
            },
        )
        assert corrupt_resp.status_code == 400

        # 3. Valid image-only upload on vision tier (`cheap`) succeeds & titles session cleanly
        ok_resp = sofia_client.post(
            f"/sessions/{sid}/messages/",
            {
                "tier": "cheap",
                "message": "",
                "images": [SimpleUploadedFile("moonlight.png", png_bytes, content_type="image/png")],
            },
        )
        assert ok_resp.status_code == 200
        partial_html = ok_resp.content.decode("utf-8")

        con = open_turns_db()
        turns = list_session_turns(con, sid)
        con.close()
        assert len(turns) == 2
        user_turn, assistant_turn = turns[0], turns[1]
        atts = parse_attachments_json(user_turn["attachments_json"])
        assert len(atts) == 1
        att_id = atts[0]["id"]
        att_url = f"/sessions/{sid}/attachments/{att_id}/"
        assert att_url in partial_html
        assert 'class="msg-attachment-img"' in partial_html

        # Reloading session page also renders the attachment thumbnail
        page_resp = sofia_client.get(f"/sessions/{sid}/")
        assert page_resp.status_code == 200
        assert att_url in page_resp.content.decode("utf-8")

        # 4. Owner can fetch attachment; guest gets 404 (strict session isolation)
        img_resp = sofia_client.get(att_url)
        assert img_resp.status_code == 200
        assert img_resp["Content-Type"] == "image/png"
        assert img_resp["X-Content-Type-Options"] == "nosniff"
        assert b"".join(img_resp.streaming_content) == png_bytes

        guest_client = Client()
        assert guest_client.login(username="elena", password="guest-test-password") is True
        guest_resp = guest_client.get(att_url)
        assert guest_resp.status_code == 404

        # 5. Streaming the assistant turn delivers the exact base64 image to the vision LLM
        fake_llm = RecordingVisionLLMClient(
            stream_rounds=[
                [
                    StreamChunk(
                        "text",
                        "<shadow>Looking at the uploaded frame.</shadow>I see it clearly.\n<emotion>warm | shared image</emotion>",
                    ),
                    StreamChunk(
                        "done",
                        model="deepseek-flash",
                        endpoint="https://api.deepseek.com/chat/completions",
                        prompt_tokens=140,
                        completion_tokens=14,
                    ),
                ]
            ]
        )
        monkeypatch.setattr(companion_views, "get_llm_client", lambda: fake_llm)
        sse_resp = sofia_client.get(f"/turns/{assistant_turn['turn_id']}/stream/")
        assert sse_resp.status_code == 200
        _ = b"".join(sse_resp.streaming_content)
        assert len(fake_llm.recorded_calls) == 1
        sent_user = fake_llm.recorded_calls[0]["messages"][0]
        assert len(sent_user["images"]) == 1
        assert base64.b64decode(sent_user["images"][0]["data_b64"]) == png_bytes

        # 6. Deleting session removes attachments directory cleanly from disk
        assert (data_dir / "attachments" / sid).is_dir()
        del_resp = sofia_client.post(f"/sessions/{sid}/delete/")
        assert del_resp.status_code == 302
        assert not (data_dir / "attachments" / sid).exists()
