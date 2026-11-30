"""Isolated tests for Phase 07d (embeddings config, companion 5A knobs, changelog redaction, & EmbeddingClient)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from companion.config import (
    EmbeddingConfig,
    load_companion_config,
    load_models_config,
)
from companion.guards.chip_policy import ConfigError
from companion.memory.changelog import _sanitize_config_snapshot, sync_changelog
from companion.memory.embeddings import (
    GEMINI_BATCH_EMBED_LIMIT,
    LEXICAL_FALLBACK_DIM,
    LEXICAL_FALLBACK_MODEL,
    EmbedInput,
    EmbeddingClient,
    EmbeddingError,
    ScriptedEmbeddingClient,
    l2_normalize,
)


class _FakeResponse:
    def __init__(self, status_code: int, body: dict[str, Any]) -> None:
        self.status_code = status_code
        self._body = body

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> dict[str, Any]:
        return self._body


class _FakeHttpClient:
    def __init__(self, responder: Any) -> None:
        self._responder = responder
        self.requests: list[dict[str, Any]] = []

    def post(self, url: str, *, headers: dict[str, str], json: dict[str, Any], timeout: float) -> _FakeResponse:
        self.requests.append({"url": url, "headers": dict(headers), "json": json, "timeout": timeout})
        return self._responder(url, headers, json)


def test_live_repo_models_and_companion_configs_load_cleanly() -> None:
    mcfg = load_models_config()
    assert mcfg.embeddings.enabled is True
    assert mcfg.embeddings.provider == "gemini"
    assert mcfg.embeddings.model == "gemini-embedding-2"
    assert mcfg.embeddings.dimensions == 768
    assert mcfg.embeddings.api_key_env == "GEMINI_API_KEY"

    ccfg = load_companion_config()
    assert ccfg.associative_recall_mode == "shadow"
    assert ccfg.associative_min_cosine == pytest.approx(0.62)
    assert ccfg.associative_max_stm == 2
    assert ccfg.associative_max_ltm == 3
    assert ccfg.associative_max_tokens == 500
    assert ccfg.guest_readable_human_profile is False


def test_config_validation_rejects_bad_dimensions_and_associative_knobs(tmp_path: Path) -> None:
    bad_models = tmp_path / "models.json"
    bad_models.write_text(
        json.dumps(
            {
                "default_chat_tier": "cheap",
                "tiers": {
                    "cheap": {
                        "provider": "openai_compatible",
                        "model": "m",
                        "endpoint": "http://127.0.0.1:9/v1",
                    }
                },
                "embeddings": {"enabled": True, "provider": "gemini", "dimensions": 64},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="128\\.\\.3072"):
        load_models_config(bad_models)

    bad_comp = tmp_path / "companion.json"
    bad_comp.write_text(
        json.dumps({"name": "Companion", "associative_recall_mode": "turbo"}),
        encoding="utf-8",
    )
    with pytest.raises(ConfigError, match="associative_recall_mode"):
        load_companion_config(bad_comp)


def test_changelog_sanitizes_embeddings_without_api_keys_and_tracks_5a_knobs(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "SUPER_SECRET_KEY_VALUE_999")
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    changelog_path = tmp_path / "changelog.json"

    (cfg_dir / "models.json").write_text(
        json.dumps(
            {
                "default_chat_tier": "cheap",
                "tiers": {"cheap": {"provider": "openai_compatible", "model": "m", "endpoint": "ep"}},
                "embeddings": {
                    "enabled": True,
                    "provider": "gemini",
                    "model": "gemini-embedding-2",
                    "endpoint": "https://generativelanguage.googleapis.com/v1beta/models",
                    "api_key_env": "GEMINI_API_KEY",
                    "dimensions": 768,
                    "timeout_seconds": 15.0,
                },
            }
        ),
        encoding="utf-8",
    )
    (cfg_dir / "companion.json").write_text(
        json.dumps({"name": "Companion", "associative_recall_mode": "shadow", "associative_min_cosine": 0.62}),
        encoding="utf-8",
    )
    sync_changelog(changelog_path=changelog_path, repo_dir=tmp_path / "no_git", config_dir=cfg_dir)

    # Flip associative_recall_mode from shadow -> active and confirm diff recorded without secret leak.
    (cfg_dir / "companion.json").write_text(
        json.dumps({"name": "Companion", "associative_recall_mode": "active", "associative_min_cosine": 0.62}),
        encoding="utf-8",
    )
    res = sync_changelog(changelog_path=changelog_path, repo_dir=tmp_path / "no_git", config_dir=cfg_dir)
    assert res["added_count"] == 1
    raw_log = changelog_path.read_text(encoding="utf-8")
    assert "associative_recall_mode: 'shadow' -> 'active'" in raw_log
    assert "SUPER_SECRET_KEY_VALUE_999" not in raw_log

    snap = _sanitize_config_snapshot(
        "models.json", json.loads((cfg_dir / "models.json").read_text(encoding="utf-8"))
    )
    assert snap["embeddings"]["model"] == "gemini-embedding-2"
    assert snap["embeddings"]["dimensions"] == 768
    assert "SUPER_SECRET_KEY_VALUE_999" not in json.dumps(snap)


def test_gemini_multimodal_single_and_batch_chunking_with_local_l2_norm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-gem-key")
    cfg = EmbeddingConfig(
        enabled=True,
        provider="gemini",
        model="gemini-embedding-2",
        endpoint="https://generativelanguage.googleapis.com/v1beta/models",
        api_key_env="GEMINI_API_KEY",
        dimensions=768,
        timeout_seconds=10.0,
    )

    def _responder(url: str, headers: dict[str, str], body: dict[str, Any]) -> _FakeResponse:
        assert headers["x-goog-api-key"] == "test-gem-key"
        if url.endswith(":embedContent"):
            assert body["outputDimensionality"] == 768
            return _FakeResponse(200, {"embedding": {"values": [3.0, 4.0] + [0.0] * 766}})
        if url.endswith(":batchEmbedContents"):
            reqs = body["requests"]
            assert len(reqs) <= GEMINI_BATCH_EMBED_LIMIT
            return _FakeResponse(
                200,
                {"embeddings": [{"values": [6.0, 8.0] + [0.0] * 766} for _ in reqs]},
            )
        raise AssertionError(f"unexpected URL {url}")

    fake_http = _FakeHttpClient(_responder)
    client = EmbeddingClient(cfg=cfg, http_client=fake_http, allow_fallback=False)

    # 1. Single multimodal call (text + inlineData image).
    mm = EmbedInput.from_multimodal(
        "Sketch of the clockwork tower",
        images=[("image/png", "iVBORw0KGgo=")],
        task_type="RETRIEVAL_DOCUMENT",
    )
    v1 = client.embed_one(mm)
    assert v1.is_fallback is False
    assert v1.dimensions == 768
    assert math.isclose(v1.values[0], 0.6, abs_tol=1e-6)
    assert math.isclose(v1.values[1], 0.8, abs_tol=1e-6)
    assert math.isclose(sum(x * x for x in v1.vector), 1.0, abs_tol=1e-6)
    sent_parts = fake_http.requests[0]["json"]["content"]["parts"]
    assert sent_parts[0] == {"text": "Sketch of the clockwork tower"}
    assert sent_parts[1] == {"inlineData": {"mimeType": "image/png", "data": "iVBORw0KGgo="}}

    # 2. Batch call of 120 items chunks into 50 + 50 + 20 = 3 HTTP requests!
    batch_vecs = client.embed_batch([f"doc {i}" for i in range(120)])
    assert len(batch_vecs) == 120
    assert len(fake_http.requests) == 1 + 3
    assert [len(r["json"]["requests"]) for r in fake_http.requests[1:]] == [50, 50, 20]
    assert all(math.isclose(v.values[0], 0.6, abs_tol=1e-6) for v in batch_vecs)


def test_openai_compatible_and_lexical_fallback_and_scripted_double(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("OPENAI_EMB_KEY", "oa-key")
    oa_cfg = EmbeddingConfig(
        enabled=True,
        provider="openai_compatible",
        model="text-embedding-3-small",
        endpoint="https://api.example.test/v1",
        api_key_env="OPENAI_EMB_KEY",
        dimensions=256,
    )

    def _oa_resp(url: str, headers: dict[str, str], body: dict[str, Any]) -> _FakeResponse:
        assert url == "https://api.example.test/v1/embeddings"
        assert headers["Authorization"] == "Bearer oa-key"
        # Deliberately out-of-order indices to test sorting by `index`.
        return _FakeResponse(
            200,
            {
                "data": [
                    {"index": 1, "embedding": [0.0, 5.0]},
                    {"index": 0, "embedding": [5.0, 0.0]},
                ]
            },
        )

    oa_client = EmbeddingClient(cfg=oa_cfg, http_client=_FakeHttpClient(_oa_resp), allow_fallback=False)
    vecs = oa_client.embed_batch(["first", "second"])
    assert vecs[0].values == pytest.approx((1.0, 0.0))
    assert vecs[1].values == pytest.approx((0.0, 1.0))

    # Deterministic lexical fallback on HTTP 500 error (and raises when allow_fallback=False).
    fail_http = _FakeHttpClient(lambda _u, _h, _b: _FakeResponse(500, {"error": "down"}))
    fb_client = EmbeddingClient(cfg=oa_cfg, http_client=fail_http, allow_fallback=True)
    fv_a = fb_client.embed_one("mechanical clockwork escapement")
    fv_b = fb_client.embed_one("mechanical clockwork escapements")
    fv_c = fb_client.embed_one("tropical marine coral reefs")
    assert fv_a.is_fallback is True
    assert fv_a.model == LEXICAL_FALLBACK_MODEL
    assert fv_a.dimensions == LEXICAL_FALLBACK_DIM
    sim_close = sum(x * y for x, y in zip(fv_a.values, fv_b.values))
    sim_far = sum(x * y for x, y in zip(fv_a.values, fv_c.values))
    assert sim_close > sim_far

    strict_client = EmbeddingClient(cfg=oa_cfg, http_client=fail_http, allow_fallback=False)
    with pytest.raises(EmbeddingError):
        strict_client.embed_one("must fail")

    # ScriptedEmbeddingClient test double.
    scripted = ScriptedEmbeddingClient(
        vector_map={"alpha": [3.0, 4.0]},
        default_vector=[1.0, 0.0],
    )
    sa = scripted.embed("alpha")
    sb = scripted.embed("other")
    assert sa.values == pytest.approx(l2_normalize([3.0, 4.0]))
    assert sb.values == pytest.approx((1.0, 0.0))
    assert len(scripted.calls) == 2
