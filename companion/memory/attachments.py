"""Validated, session-scoped image attachment storage (`data/attachments/`).

Security & Privacy Invariants:
- Only verified PNG, JPEG, GIF, and WebP images (validated via Pillow magic bytes
  and structural `verify()`, never trusting client Content-Type or extension alone)
  are persisted.
- Files are stored exclusively under `data/attachments/<session_id>/att_<hex><ext>`
  with strict regex guards and resolved-path containment checks preventing path
  traversal.
- Session ownership is enforced at the view layer (`turn_attachment_view`) so
  guest and primary attachments remain completely isolated.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from PIL import Image, ImageOps, UnidentifiedImageError

from companion.config import get_data_dir

MAX_ATTACHMENTS_PER_TURN: int = 4
MAX_ATTACHMENT_BYTES: int = 10 * 1024 * 1024  # 10 MiB raw upload limit
MAX_STORED_ATTACHMENT_BYTES: int = int(3.5 * 1024 * 1024)  # 3.5 MiB stored cap after hardening
MAX_IMAGE_PIXELS: int = 40_000_000  # 40 MP decompression-bomb cap
MAX_IMAGE_DIMENSION_PX: int = 16_384  # max width or height before decode
MAX_IMAGE_LONG_EDGE_PX: int = 2_000  # downscale long edge to <= 2000 px
MAX_INLINE_HISTORY_IMAGES: int = 6

_SENSITIVE_INFO_KEYS: frozenset[str] = frozenset(
    {"exif", "gps", "comment", "xml:com.adobe.xmp", "xmp", "photoshop", "adobe"}
)
_BENIGN_IMAGE_INFO_KEYS: frozenset[str] = frozenset(
    {
        "transparency",
        "gamma",
        "dpi",
        "aspect",
        "srgb",
        "chromaticity",
        "background",
        "compression",
        "interlace",
        "jfif",
        "jfif_version",
        "jfif_unit",
        "jfif_density",
        "progressive",
        "version",
        "duration",
        "loop",
        "extension",
    }
)

# Pillow format name -> (canonical MIME type, canonical file extension)
ALLOWED_IMAGE_FORMATS: dict[str, tuple[str, str]] = {
    "PNG": ("image/png", ".png"),
    "JPEG": ("image/jpeg", ".jpg"),
    "GIF": ("image/gif", ".gif"),
    "WEBP": ("image/webp", ".webp"),
}

_SAFE_SESSION_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
_SAFE_ATT_ID_RE = re.compile(r"^att_[0-9a-f]{16,32}$")
_UNSAFE_FILENAME_CHARS_RE = re.compile(r"[^A-Za-z0-9._ -]+")


class AttachmentValidationError(ValueError):
    """Raised when an uploaded image fails size, format, or path validation."""


def resolve_attachments_dir(attachments_dir: str | Path | None = None) -> Path:
    if attachments_dir is not None:
        return Path(attachments_dir)
    return get_data_dir() / "attachments"


def _validate_session_id(session_id: str) -> str:
    sid = (session_id or "").strip()
    if not _SAFE_SESSION_ID_RE.fullmatch(sid):
        raise AttachmentValidationError(f"invalid session_id for attachment: {session_id!r}")
    return sid


def _sanitize_filename(filename: str, fallback_ext: str) -> str:
    raw_name = Path(str(filename or "").replace("\\", "/")).name.strip()
    cleaned = _UNSAFE_FILENAME_CHARS_RE.sub("_", raw_name).strip(" .")
    if not cleaned:
        return f"image{fallback_ext}"
    if len(cleaned) > 80:
        stem, dot, ext = cleaned.rpartition(".")
        if dot and stem and len(ext) <= 8:
            cleaned = stem[: 79 - len(ext)] + "." + ext
        else:
            cleaned = cleaned[:80]
    return cleaned


def _ensure_within(base_dir: Path, target: Path) -> Path:
    base_resolved = base_dir.resolve()
    target_resolved = target.resolve()
    try:
        target_resolved.relative_to(base_resolved)
    except ValueError as exc:
        raise AttachmentValidationError("attachment path escapes attachments directory") from exc
    return target_resolved


def _encode_hardened_image(
    img: Image.Image,
    fmt: str,
) -> tuple[bytes, str, str, str]:
    """Re-encode a clean pixel buffer without EXIF/GPS metadata under `MAX_STORED_ATTACHMENT_BYTES`."""
    target_fmt = fmt
    clean = img.copy()
    clean.info.clear()

    def _save_bytes(im: Image.Image, out_fmt: str, *, quality: int | None = None) -> bytes:
        buf = io.BytesIO()
        save_kwargs: dict[str, Any] = {}
        if out_fmt == "JPEG":
            rgb = im.convert("RGB") if im.mode != "RGB" else im
            save_kwargs.update({"quality": quality or 88, "optimize": True})
            rgb.save(buf, format="JPEG", **save_kwargs)
        elif out_fmt == "WEBP":
            save_kwargs.update({"quality": quality or 85, "method": 4})
            im.save(buf, format="WEBP", **save_kwargs)
        elif out_fmt == "PNG":
            save_kwargs.update({"optimize": True})
            im.save(buf, format="PNG", **save_kwargs)
        else:
            im.save(buf, format=out_fmt)
        return buf.getvalue()

    if target_fmt in ("JPEG", "WEBP"):
        for q in (88, 80, 72, 62, 50):
            encoded = _save_bytes(clean, target_fmt, quality=q)
            if len(encoded) <= MAX_STORED_ATTACHMENT_BYTES:
                mime, ext = ALLOWED_IMAGE_FORMATS[target_fmt]
                return encoded, target_fmt, mime, ext
    else:
        encoded = _save_bytes(clean, target_fmt)
        if len(encoded) <= MAX_STORED_ATTACHMENT_BYTES:
            mime, ext = ALLOWED_IMAGE_FORMATS[target_fmt]
            return encoded, target_fmt, mime, ext
        # Large lossless PNG/GIF exceeding 3.5 MiB -> fall back to stripped RGB JPEG.
        for q in (88, 80, 70, 58):
            encoded = _save_bytes(clean, "JPEG", quality=q)
            if len(encoded) <= MAX_STORED_ATTACHMENT_BYTES:
                mime, ext = ALLOWED_IMAGE_FORMATS["JPEG"]
                return encoded, "JPEG", mime, ext

    raise AttachmentValidationError(
        "image still exceeds maximum stored size (3.5 MiB) after resizing and compression"
    )


def save_image_attachment(
    *,
    session_id: str,
    filename: str,
    raw_bytes: bytes,
    attachments_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Validate, harden (bomb cap, EXIF transpose/strip, <=2000px resize, <=3.5 MiB), and save an image."""
    sid = _validate_session_id(session_id)
    if not isinstance(raw_bytes, (bytes, bytearray)) or len(raw_bytes) == 0:
        raise AttachmentValidationError("image file is empty")
    data = bytes(raw_bytes)
    if len(data) > MAX_ATTACHMENT_BYTES:
        max_mb = MAX_ATTACHMENT_BYTES // (1024 * 1024)
        raise AttachmentValidationError(
            f"image exceeds maximum allowed size of {max_mb} MiB"
        )

    # Phase 1: Header-only inspection & decompression-bomb check BEFORE pixel decode.
    prev_max_pixels = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        try:
            with Image.open(io.BytesIO(data)) as img:
                fmt = (img.format or "").upper()
                width, height = img.size
                if fmt not in ALLOWED_IMAGE_FORMATS:
                    raise AttachmentValidationError(
                        f"unsupported image format {fmt or 'unknown'!r}; allowed: PNG, JPEG, GIF, WebP"
                    )
                if width <= 0 or height <= 0:
                    raise AttachmentValidationError("image has invalid dimensions")
                if (
                    width > MAX_IMAGE_DIMENSION_PX
                    or height > MAX_IMAGE_DIMENSION_PX
                    or (width * height) > MAX_IMAGE_PIXELS
                ):
                    raise AttachmentValidationError(
                        f"image dimensions ({width}x{height}) exceed safety limit "
                        f"({MAX_IMAGE_DIMENSION_PX}px edge / {MAX_IMAGE_PIXELS // 1_000_000} MP)"
                    )
                img.verify()
        except Image.DecompressionBombError as exc:
            raise AttachmentValidationError(
                f"image exceeds decompression-bomb safety limit ({MAX_IMAGE_PIXELS // 1_000_000} MP)"
            ) from exc
        except AttachmentValidationError:
            raise
        except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
            raise AttachmentValidationError("file is not a valid supported image") from exc

        # Phase 2: EXIF transpose/strip, <=2000px long-edge downscaling, and <=3.5 MiB cap.
        mime_type, ext = ALLOWED_IMAGE_FORMATS[fmt]
        with Image.open(io.BytesIO(data)) as img2:
            has_exif = bool(img2.getexif())
            info_keys_lower = {str(k).lower() for k in img2.info.keys()}
            has_sensitive_info = bool(info_keys_lower & _SENSITIVE_INFO_KEYS) or any(
                isinstance(v, str) and str(k).lower() not in _BENIGN_IMAGE_INFO_KEYS
                for k, v in img2.info.items()
            )
            needs_resize = max(width, height) > MAX_IMAGE_LONG_EDGE_PX
            needs_recompress = len(data) > MAX_STORED_ATTACHMENT_BYTES

            if has_exif or has_sensitive_info or needs_resize or needs_recompress:
                img2.load()
                worked = ImageOps.exif_transpose(img2)
                w2, h2 = worked.size
                if max(w2, h2) > MAX_IMAGE_LONG_EDGE_PX:
                    scale = MAX_IMAGE_LONG_EDGE_PX / float(max(w2, h2))
                    new_w = max(1, int(round(w2 * scale)))
                    new_h = max(1, int(round(h2 * scale)))
                    worked = worked.resize((new_w, new_h), Image.Resampling.LANCZOS)
                data, fmt, mime_type, ext = _encode_hardened_image(worked, fmt)
                width, height = worked.size
    finally:
        Image.MAX_IMAGE_PIXELS = prev_max_pixels

    safe_name = _sanitize_filename(filename, ext)
    att_id = f"att_{uuid.uuid4().hex[:20]}"

    base_dir = resolve_attachments_dir(attachments_dir)
    session_dir = base_dir / sid
    session_dir.mkdir(parents=True, exist_ok=True)
    target = session_dir / f"{att_id}{ext}"
    _ensure_within(base_dir, target)

    tmp_path = session_dir / f".{att_id}.{uuid.uuid4().hex[:8]}.tmp"
    try:
        tmp_path.write_bytes(data)
        os.replace(tmp_path, target)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    return {
        "id": att_id,
        "filename": safe_name,
        "mime_type": mime_type,
        "ext": ext,
        "size_bytes": len(data),
        "width": int(width),
        "height": int(height),
    }


def resolve_attachment_file(
    session_id: str,
    att_id: str,
    *,
    attachments_dir: str | Path | None = None,
) -> tuple[Path, str] | None:
    """Safely resolve a stored attachment file and its canonical MIME type."""
    sid = (session_id or "").strip()
    aid = (att_id or "").strip()
    if not _SAFE_SESSION_ID_RE.fullmatch(sid) or not _SAFE_ATT_ID_RE.fullmatch(aid):
        return None

    base_dir = resolve_attachments_dir(attachments_dir)
    if not base_dir.is_dir():
        return None
    session_dir = base_dir / sid
    try:
        _ensure_within(base_dir, session_dir)
    except AttachmentValidationError:
        return None
    if not session_dir.is_dir():
        return None

    for mime_type, ext in ALLOWED_IMAGE_FORMATS.values():
        candidate = session_dir / f"{aid}{ext}"
        try:
            resolved = _ensure_within(base_dir, candidate)
        except AttachmentValidationError:
            continue
        if resolved.is_file():
            return resolved, mime_type
    return None


def load_attachment_base64(
    session_id: str,
    att_meta: dict[str, Any],
    *,
    attachments_dir: str | Path | None = None,
) -> tuple[str, str] | None:
    """Load an attachment from disk and return `(mime_type, base64_ascii)` or `None`."""
    att_id = str(att_meta.get("id") or "").strip()
    if not att_id:
        return None
    resolved = resolve_attachment_file(
        session_id,
        att_id,
        attachments_dir=attachments_dir,
    )
    if resolved is None:
        return None
    path, mime_type = resolved
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if not data or len(data) > MAX_ATTACHMENT_BYTES:
        return None
    return mime_type, base64.b64encode(data).decode("ascii")


def parse_attachments_json(raw: Any) -> list[dict[str, Any]]:
    """Safely parse `turns.attachments_json` into a list of validated metadata dicts."""
    if not raw:
        return []
    if isinstance(raw, list):
        items = raw
    elif isinstance(raw, str):
        text = raw.strip()
        if not text:
            return []
        try:
            parsed = json.loads(text)
        except ValueError:
            return []
        if not isinstance(parsed, list):
            return []
        items = parsed
    else:
        return []

    out: list[dict[str, Any]] = []
    for item in items:
        if not isinstance(item, dict):
            continue
        att_id = str(item.get("id") or "").strip()
        if not _SAFE_ATT_ID_RE.fullmatch(att_id):
            continue
        out.append(
            {
                "id": att_id,
                "filename": str(item.get("filename") or att_id),
                "mime_type": str(item.get("mime_type") or "image/png"),
                "ext": str(item.get("ext") or ""),
                "size_bytes": int(item.get("size_bytes") or 0),
                "width": int(item.get("width") or 0),
                "height": int(item.get("height") or 0),
            }
        )
    return out


def format_attachments_label(attachments: Sequence[dict[str, Any]]) -> str:
    """Return a concise comma-separated filename summary for text-only transcripts/notices."""
    names = [str(a.get("filename") or a.get("id") or "image") for a in attachments]
    return ", ".join(names)


def delete_attachment_files(
    session_id: str,
    att_ids: Sequence[str],
    *,
    attachments_dir: str | Path | None = None,
) -> None:
    """Best-effort cleanup of individual attachment files (e.g. after a failed DB insert)."""
    for att_id in att_ids:
        resolved = resolve_attachment_file(
            session_id,
            att_id,
            attachments_dir=attachments_dir,
        )
        if resolved is not None:
            resolved[0].unlink(missing_ok=True)


def delete_session_attachments(
    session_id: str,
    *,
    attachments_dir: str | Path | None = None,
) -> bool:
    """Delete all stored image attachments belonging to a deleted session."""
    sid = (session_id or "").strip()
    if not _SAFE_SESSION_ID_RE.fullmatch(sid):
        return False
    base_dir = resolve_attachments_dir(attachments_dir)
    if not base_dir.is_dir():
        return False
    session_dir = base_dir / sid
    try:
        resolved = _ensure_within(base_dir, session_dir)
    except AttachmentValidationError:
        return False
    if not resolved.is_dir():
        return False
    shutil.rmtree(resolved, ignore_errors=True)
    return True
