"""Multimodal embedding client (`gemini-embedding-2`, OpenAI-compat, fastembed, & lexical fallback).

Supports:
- `gemini`: Native Google AI Studio `:embedContent` (multimodal text + `inlineData` images,
  `outputDimensionality` MRL truncation, local L2 normalization) and `:batchEmbedContents`
  (chunked to `<= 50` requests per HTTP call).
- `openai_compatible`: `/embeddings` endpoint with Bearer auth + local L2 normalization.
- `fastembed`: Optional local `fastembed.TextEmbedding` (falls back cleanly when absent).
- `lexical_fallback`: Zero-dependency deterministic `lexical_char4_v1` (256-dim, signed
  feature hashing, L2-normalized, `is_fallback=True`) so offline tests and degraded
  networks never crash or misattribute fallback vectors as Gemini output.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import httpx

from companion.config import EmbeddingConfig, load_models_config

GEMINI_BATCH_EMBED_LIMIT = 50
LEXICAL_FALLBACK_MODEL = "lexical_char4_v1"
LEXICAL_FALLBACK_DIM = 256
VALID_TASK_TYPES: frozenset[str] = frozenset(
    {"RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY", "SEMANTIC_SIMILARITY", "CLUSTERING"}
)
_WORD_RE = re.compile(r"[a-z0-9_]+", re.IGNORECASE)


class EmbeddingError(RuntimeError):
    """Raised when an embedding request fails and `allow_fallback=False`."""


@dataclass(frozen=True)
class EmbedPart:
    kind: str = "text"  # "text" | "image"
    text: str = ""
    mime_type: str = ""
    data_b64: str = ""

    def __post_init__(self) -> None:
        norm_kind = str(self.kind or "").strip().lower()
        if norm_kind not in ("text", "image"):
            raise ValueError(f"unsupported EmbedPart kind {self.kind!r}; expected 'text' or 'image'")
        if norm_kind == "image" and (not self.mime_type.strip() or not self.data_b64.strip()):
            raise ValueError("image EmbedPart requires non-empty 'mime_type' and 'data_b64'")


@dataclass(frozen=True)
class EmbedInput:
    parts: tuple[EmbedPart, ...]
    task_type: str = "RETRIEVAL_DOCUMENT"
    title: str = ""

    @classmethod
    def from_text(
        cls,
        text: str,
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
        title: str = "",
    ) -> EmbedInput:
        clean = str(text or "").strip()
        parts = (EmbedPart(kind="text", text=clean),) if clean else ()
        return cls(parts=parts, task_type=task_type, title=title)

    @classmethod
    def from_multimodal(
        cls,
        text: str = "",
        *,
        images: Sequence[tuple[str, str]] = (),
        task_type: str = "RETRIEVAL_DOCUMENT",
        title: str = "",
    ) -> EmbedInput:
        parts: list[EmbedPart] = []
        clean = str(text or "").strip()
        if clean:
            parts.append(EmbedPart(kind="text", text=clean))
        for mime_type, data_b64 in images:
            if mime_type and data_b64:
                parts.append(
                    EmbedPart(kind="image", mime_type=str(mime_type), data_b64=str(data_b64))
                )
        return cls(parts=tuple(parts), task_type=task_type, title=title)

    def combined_text(self) -> str:
        chunks: list[str] = []
        for part in self.parts:
            if part.kind == "text" and part.text.strip():
                chunks.append(part.text.strip())
            elif part.kind == "image":
                digest = hashlib.sha256(part.data_b64.encode("ascii", errors="ignore")).hexdigest()[:12]
                chunks.append(f"[image:{part.mime_type}:{digest}]")
        return "\n".join(chunks).strip()


@dataclass(frozen=True)
class EmbedVector:
    values: tuple[float, ...]
    dimensions: int
    model: str
    provider: str
    is_fallback: bool = False
    fallback_reason: str = ""

    @property
    def vector(self) -> tuple[float, ...]:
        """Alias for `.values` used by downstream sleep/NREM helpers."""
        return self.values


def l2_normalize(values: Sequence[float]) -> tuple[float, ...]:
    """Return an L2 unit-normalized tuple of floats (validating non-empty & finite values)."""
    floats = [float(x) for x in values]
    if not floats:
        raise ValueError("l2_normalize requires a non-empty vector")
    for x in floats:
        if not math.isfinite(x):
            raise ValueError(f"l2_normalize encountered non-finite value: {x!r}")
    norm_sq = sum(x * x for x in floats)
    if norm_sq <= 0.0:
        return tuple(0.0 for _ in floats)
    inv_norm = 1.0 / math.sqrt(norm_sq)
    return tuple(x * inv_norm for x in floats)


def _coerce_input(inp: EmbedInput | str, *, task_type: str = "RETRIEVAL_DOCUMENT") -> EmbedInput:
    if isinstance(inp, EmbedInput):
        return inp
    return EmbedInput.from_text(str(inp), task_type=task_type)


def _embed_lexical_fallback(
    inp: EmbedInput,
    *,
    dimensions: int = LEXICAL_FALLBACK_DIM,
    reason: str = "",
) -> EmbedVector:
    """Deterministic zero-dependency char-4-gram + word signed feature hash embedding."""
    dim = max(16, int(dimensions))
    buf = [0.0] * dim
    text = inp.combined_text().lower()
    if not text:
        text = "[empty]"

    features: list[tuple[str, float]] = []
    padded = f"  {text}  "
    for i in range(max(0, len(padded) - 3)):
        features.append((f"c4:{padded[i : i + 4]}", 1.0))
    for tok in _WORD_RE.findall(text):
        features.append((f"w:{tok}", 2.0))

    for feat, weight in features:
        digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
        val = int.from_bytes(digest, "little")
        bucket = val % dim
        sign = 1.0 if ((val >> 32) & 1) == 0 else -1.0
        buf[bucket] += sign * weight

    unit = l2_normalize(buf)
    return EmbedVector(
        values=unit,
        dimensions=dim,
        model=LEXICAL_FALLBACK_MODEL,
        provider="lexical_fallback",
        is_fallback=True,
        fallback_reason=str(reason or "lexical_fallback"),
    )


def _gemini_parts_payload(inp: EmbedInput) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for part in inp.parts:
        if part.kind == "text":
            if part.text.strip():
                out.append({"text": part.text})
        elif part.kind == "image":
            out.append(
                {
                    "inlineData": {
                        "mimeType": part.mime_type,
                        "data": part.data_b64,
                    }
                }
            )
    if not out:
        out.append({"text": ""})
    return out


class EmbeddingClient:
    """Provider-agnostic multimodal embedding client with injectable HTTP transport."""

    def __init__(
        self,
        cfg: EmbeddingConfig | None = None,
        *,
        http_client: Any = None,
        allow_fallback: bool = True,
    ) -> None:
        if cfg is None:
            try:
                cfg = load_models_config().embeddings
            except Exception:
                cfg = EmbeddingConfig()
        self.cfg = cfg
        self._http_client = http_client
        self.allow_fallback = bool(allow_fallback)

    def _post_json(
        self,
        url: str,
        *,
        headers: dict[str, str],
        payload: dict[str, Any],
    ) -> dict[str, Any]:
        if self._http_client is not None:
            resp = self._http_client.post(
                url,
                headers=headers,
                json=payload,
                timeout=self.cfg.timeout_seconds,
            )
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                raise EmbeddingError(f"embedding endpoint returned non-object JSON from {url}")
            return data

        with httpx.Client(timeout=self.cfg.timeout_seconds) as client:
            resp = client.post(url, headers=headers, json=payload)
            resp.raise_for_status()
            data = resp.json()
            if not isinstance(data, dict):
                raise EmbeddingError(f"embedding endpoint returned non-object JSON from {url}")
            return data

    def _gemini_embed_single(self, inp: EmbedInput, api_key: str) -> EmbedVector:
        base = self.cfg.endpoint.rstrip("/")
        model_slug = self.cfg.model.strip()
        url = f"{base}/{model_slug}:embedContent"
        task = inp.task_type if inp.task_type in VALID_TASK_TYPES else "RETRIEVAL_DOCUMENT"
        body: dict[str, Any] = {
            "model": f"models/{model_slug}",
            "content": {"parts": _gemini_parts_payload(inp)},
            "taskType": task,
            "outputDimensionality": int(self.cfg.dimensions),
        }
        if inp.title and task == "RETRIEVAL_DOCUMENT":
            body["title"] = inp.title
        data = self._post_json(
            url,
            headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
            payload=body,
        )
        raw_emb = data.get("embedding")
        raw_vals = raw_emb.get("values") if isinstance(raw_emb, dict) else None
        if not isinstance(raw_vals, list) or not raw_vals:
            raise EmbeddingError("Gemini :embedContent response missing embedding.values")
        unit = l2_normalize(raw_vals)
        return EmbedVector(
            values=unit,
            dimensions=len(unit),
            model=model_slug,
            provider="gemini",
            is_fallback=False,
        )

    def _gemini_embed_batch(self, inputs: Sequence[EmbedInput], api_key: str) -> list[EmbedVector]:
        base = self.cfg.endpoint.rstrip("/")
        model_slug = self.cfg.model.strip()
        url = f"{base}/{model_slug}:batchEmbedContents"
        out: list[EmbedVector] = []
        for start in range(0, len(inputs), GEMINI_BATCH_EMBED_LIMIT):
            chunk = inputs[start : start + GEMINI_BATCH_EMBED_LIMIT]
            requests_payload: list[dict[str, Any]] = []
            for inp in chunk:
                task = inp.task_type if inp.task_type in VALID_TASK_TYPES else "RETRIEVAL_DOCUMENT"
                req: dict[str, Any] = {
                    "model": f"models/{model_slug}",
                    "content": {"parts": _gemini_parts_payload(inp)},
                    "taskType": task,
                    "outputDimensionality": int(self.cfg.dimensions),
                }
                if inp.title and task == "RETRIEVAL_DOCUMENT":
                    req["title"] = inp.title
                requests_payload.append(req)
            data = self._post_json(
                url,
                headers={"x-goog-api-key": api_key, "Content-Type": "application/json"},
                payload={"requests": requests_payload},
            )
            raw_list = data.get("embeddings")
            if not isinstance(raw_list, list) or len(raw_list) != len(chunk):
                raise EmbeddingError(
                    f"Gemini :batchEmbedContents returned {len(raw_list) if isinstance(raw_list, list) else 'invalid'} "
                    f"embeddings for chunk of {len(chunk)}"
                )
            for item in raw_list:
                raw_vals = item.get("values") if isinstance(item, dict) else None
                if not isinstance(raw_vals, list) or not raw_vals:
                    raise EmbeddingError("Gemini :batchEmbedContents item missing values")
                unit = l2_normalize(raw_vals)
                out.append(
                    EmbedVector(
                        values=unit,
                        dimensions=len(unit),
                        model=model_slug,
                        provider="gemini",
                        is_fallback=False,
                    )
                )
        return out

    def _openai_embed_batch(self, inputs: Sequence[EmbedInput], api_key: str) -> list[EmbedVector]:
        url = self.cfg.endpoint.strip()
        if not url.endswith("/embeddings"):
            url = url.rstrip("/") + "/embeddings"
        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        payload: dict[str, Any] = {
            "model": self.cfg.model.strip(),
            "input": [inp.combined_text() or "[empty]" for inp in inputs],
            "dimensions": int(self.cfg.dimensions),
        }
        data = self._post_json(url, headers=headers, payload=payload)
        raw_items = data.get("data")
        if not isinstance(raw_items, list) or len(raw_items) != len(inputs):
            raise EmbeddingError("OpenAI-compatible /embeddings response size mismatch")
        ordered = sorted(raw_items, key=lambda r: int(r.get("index", 0)))
        out: list[EmbedVector] = []
        for item in ordered:
            raw_vals = item.get("embedding")
            if not isinstance(raw_vals, list) or not raw_vals:
                raise EmbeddingError("OpenAI-compatible /embeddings item missing embedding")
            unit = l2_normalize(raw_vals)
            out.append(
                EmbedVector(
                    values=unit,
                    dimensions=len(unit),
                    model=self.cfg.model.strip(),
                    provider="openai_compatible",
                    is_fallback=False,
                )
            )
        return out

    def _fastembed_batch(self, inputs: Sequence[EmbedInput]) -> list[EmbedVector]:
        try:
            from fastembed import TextEmbedding  # type: ignore[import-not-found]
        except ImportError as exc:
            raise EmbeddingError("fastembed package is not installed") from exc
        model = TextEmbedding(model_name=self.cfg.model.strip())
        texts = [inp.combined_text() or "[empty]" for inp in inputs]
        out: list[EmbedVector] = []
        for raw_vec in model.embed(texts):
            unit = l2_normalize(list(raw_vec))
            out.append(
                EmbedVector(
                    values=unit,
                    dimensions=len(unit),
                    model=self.cfg.model.strip(),
                    provider="fastembed",
                    is_fallback=False,
                )
            )
        return out

    def _fallback_or_raise(self, inp: EmbedInput, reason: str, exc: Exception | None = None) -> EmbedVector:
        if not self.allow_fallback:
            if exc is not None:
                raise EmbeddingError(reason) from exc
            raise EmbeddingError(reason)
        return _embed_lexical_fallback(inp, dimensions=LEXICAL_FALLBACK_DIM, reason=reason)

    def embed(
        self,
        inp: EmbedInput | str,
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> EmbedVector:
        """Embed a single text or multimodal `EmbedInput` into a unit-normalized `EmbedVector`."""
        coerced = _coerce_input(inp, task_type=task_type)
        if not self.cfg.enabled or self.cfg.provider == "lexical_fallback":
            why = "embeddings_disabled" if not self.cfg.enabled else "configured_lexical_fallback"
            return _embed_lexical_fallback(coerced, dimensions=LEXICAL_FALLBACK_DIM, reason=why)

        api_key = self.cfg.resolve_api_key()
        try:
            if self.cfg.provider == "gemini":
                if not api_key:
                    return self._fallback_or_raise(
                        coerced, f"missing_api_key:{self.cfg.api_key_env}"
                    )
                return self._gemini_embed_single(coerced, api_key)
            if self.cfg.provider == "openai_compatible":
                return self._openai_embed_batch([coerced], api_key)[0]
            if self.cfg.provider == "fastembed":
                return self._fastembed_batch([coerced])[0]
            return self._fallback_or_raise(coerced, f"unsupported_provider:{self.cfg.provider}")
        except Exception as exc:
            return self._fallback_or_raise(coerced, f"provider_error:{exc}", exc=exc)

    embed_one = embed

    def embed_batch(
        self,
        inputs: Sequence[EmbedInput | str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[EmbedVector]:
        """Embed a sequence of inputs (using Gemini `:batchEmbedContents` chunked to <=50/call)."""
        coerced = [_coerce_input(x, task_type=task_type) for x in inputs]
        if not coerced:
            return []
        if not self.cfg.enabled or self.cfg.provider == "lexical_fallback":
            why = "embeddings_disabled" if not self.cfg.enabled else "configured_lexical_fallback"
            return [
                _embed_lexical_fallback(x, dimensions=LEXICAL_FALLBACK_DIM, reason=why)
                for x in coerced
            ]

        api_key = self.cfg.resolve_api_key()
        try:
            if self.cfg.provider == "gemini":
                if not api_key:
                    return [
                        self._fallback_or_raise(x, f"missing_api_key:{self.cfg.api_key_env}")
                        for x in coerced
                    ]
                return self._gemini_embed_batch(coerced, api_key)
            if self.cfg.provider == "openai_compatible":
                return self._openai_embed_batch(coerced, api_key)
            if self.cfg.provider == "fastembed":
                return self._fastembed_batch(coerced)
            return [
                self._fallback_or_raise(x, f"unsupported_provider:{self.cfg.provider}")
                for x in coerced
            ]
        except Exception as exc:
            return [
                self._fallback_or_raise(x, f"provider_error:{exc}", exc=exc)
                for x in coerced
            ]


class ScriptedEmbeddingClient:
    """Deterministic zero-network test double matching `EmbeddingClient`."""

    def __init__(
        self,
        vector_map: dict[str, Sequence[float]] | None = None,
        *,
        default_vector: Sequence[float] | None = None,
        dimensions: int = 768,
        model: str = "scripted-embedding-test",
    ) -> None:
        self._vector_map = {k: l2_normalize(v) for k, v in (vector_map or {}).items()}
        self._default_vector = l2_normalize(default_vector) if default_vector is not None else None
        self.dimensions = (
            len(self._default_vector) if self._default_vector is not None else int(dimensions)
        )
        self.model = model
        self.calls: list[dict[str, Any]] = []

    def embed(
        self,
        inp: EmbedInput | str,
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> EmbedVector:
        coerced = _coerce_input(inp, task_type=task_type)
        text = coerced.combined_text()
        self.calls.append({"text": text, "task_type": coerced.task_type, "parts": len(coerced.parts)})
        if text in self._vector_map:
            vec = self._vector_map[text]
        elif self._default_vector is not None:
            vec = self._default_vector
        else:
            vec = _embed_lexical_fallback(coerced, dimensions=self.dimensions, reason="scripted").values
        return EmbedVector(
            values=vec,
            dimensions=len(vec),
            model=self.model,
            provider="scripted",
            is_fallback=False,
        )

    embed_one = embed

    def embed_batch(
        self,
        inputs: Sequence[EmbedInput | str],
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
    ) -> list[EmbedVector]:
        return [self.embed(x, task_type=task_type) for x in inputs]
