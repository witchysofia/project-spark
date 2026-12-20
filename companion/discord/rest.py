"""Discord REST v10 executor (`httpx`), outbound artifact scrubbing, and 429 scope halt.

Safety invariants:
- Default `allowed_mentions: {"parse": []}` (zero unsolicited pings).
- Strips any leaked home-format tags (`<shadow>`, `<emotion>`, `<turn_open>`, `<turn_close>`,
  `opened:`) before anything leaves the house.
- Delivery is reported ONLY when Discord returns 2xx with a confirmed message ID.
- HTTP 429 parses `Retry-After` / `X-RateLimit-Scope` and halts the affected scope cleanly
  with ZERO retry storm.
- `edit_own_message` verifies bot authorship and refuses substantive meaning edits without
  a visible correction marker.
"""

from __future__ import annotations

import re
from typing import Any
from urllib.parse import quote

import httpx

from companion.memory.format_failures import strip_literal_control_markup_for_display

DISCORD_API_BASE = "https://discord.com/api/v10"
DISCORD_MAX_MESSAGE_CHARS = 2000
ALLOWED_ATTACHMENT_HOSTS: frozenset[str] = frozenset(
    {"cdn.discordapp.com", "media.discordapp.net"}
)

_SHADOW_BLOCK_RE = re.compile(r"<shadow>.*?</shadow>", re.IGNORECASE | re.DOTALL)
_EMOTION_BLOCK_RE = re.compile(r"<emotion>.*?</emotion>", re.IGNORECASE | re.DOTALL)
_OPENED_LINE_RE = re.compile(r"^\s*opened\s*:\s*[a-z0-9_-]+\s*$", re.IGNORECASE | re.MULTILINE)
_VISIBLE_CORRECTION_RE = re.compile(
    r"(?:\bcorrection\s*:|\bedit\s*:|\bactually\b|\(correction\b|\(edited\b|\*correction\*)",
    re.IGNORECASE,
)


def scrub_outbound_discord_text(text: str) -> str:
    """Defense-in-depth: strip home-format shadow/emotion/control-markup artifacts before send."""
    cleaned = str(text or "")
    cleaned = _SHADOW_BLOCK_RE.sub("", cleaned)
    cleaned = _EMOTION_BLOCK_RE.sub("", cleaned)
    cleaned = _OPENED_LINE_RE.sub("", cleaned)
    cleaned, _ = strip_literal_control_markup_for_display(cleaned)
    cleaned = cleaned.strip()
    if cleaned.upper() in ("SILENT", "(SILENT)", "[SILENT]"):
        return ""
    return cleaned


def _looks_like_meaning_edit(old_text: str, new_text: str) -> bool:
    """Heuristic distinguishing minor typo/punctuation fixes from substantive meaning edits."""
    a = " ".join(old_text.lower().split())
    b = " ".join(new_text.lower().split())
    if a == b:
        return False
    # Checking negation flips or large length/token deltas.
    neg_words = {"not", "no", "never", "don't", "dont", "can't", "cant", "won't", "wont", "isn't", "isnt"}
    a_words = set(re.findall(r"[a-z']+", a))
    b_words = set(re.findall(r"[a-z']+", b))
    if (a_words & neg_words) != (b_words & neg_words):
        return True
    if not a_words or not b_words:
        return True
    overlap = len(a_words & b_words) / max(len(a_words), len(b_words))
    return overlap < 0.72


class DiscordRestClient:
    """Injectable `httpx` client for Discord REST v10."""

    def __init__(
        self,
        bot_token: str,
        *,
        http_client: httpx.Client | None = None,
        api_base: str = DISCORD_API_BASE,
        timeout: float = 15.0,
    ) -> None:
        self._bot_token = bot_token
        self._external_client = http_client
        self._api_base = api_base.rstrip("/")
        self._timeout = timeout

    def _headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bot {self._bot_token}",
            "Content-Type": "application/json",
            "User-Agent": "project-spark-discord-doorway (1.0)",
        }

    def _get_client(self) -> tuple[httpx.Client, bool]:
        if self._external_client is not None:
            return self._external_client, False
        return httpx.Client(timeout=self._timeout), True

    def _handle_rate_limit(self, resp: httpx.Response, channel_id: str) -> dict[str, Any]:
        try:
            body = resp.json()
        except ValueError:
            body = {}
        retry_after = body.get("retry_after") or resp.headers.get("Retry-After") or 5.0
        try:
            retry_s = max(1.0, float(retry_after))
        except (TypeError, ValueError):
            retry_s = 5.0
        scope = str(resp.headers.get("X-RateLimit-Scope") or "").strip().lower()
        is_global = bool(body.get("global")) or scope == "global"
        return {
            "ok": False,
            "error": "rate_limited",
            "status_code": 429,
            "retry_after": retry_s,
            "is_global": is_global,
            "channel_id": channel_id,
        }

    def send_message(
        self,
        channel_id: str,
        content: str,
        *,
        reply_to_message_id: str | None = None,
        allow_mentions: bool = False,
        allowed_user_ids: tuple[str, ...] = (),
    ) -> dict[str, Any]:
        cleaned = scrub_outbound_discord_text(content)
        if not cleaned:
            return {"ok": False, "error": "empty_after_scrub"}
        if len(cleaned) > DISCORD_MAX_MESSAGE_CHARS:
            cleaned = cleaned[: DISCORD_MAX_MESSAGE_CHARS - 3].rstrip() + "..."

        allowed_mentions: dict[str, Any] = {"parse": []}
        if allow_mentions and allowed_user_ids:
            allowed_mentions["users"] = [str(uid) for uid in allowed_user_ids if str(uid).strip()]

        payload: dict[str, Any] = {
            "content": cleaned,
            "allowed_mentions": allowed_mentions,
        }
        if reply_to_message_id:
            payload["message_reference"] = {
                "message_id": str(reply_to_message_id),
                "fail_if_not_exists": False,
            }

        client, should_close = self._get_client()
        try:
            resp = client.post(
                f"{self._api_base}/channels/{quote(str(channel_id), safe='')}/messages",
                headers=self._headers(),
                json=payload,
            )
            if resp.status_code == 429:
                return self._handle_rate_limit(resp, str(channel_id))
            if resp.status_code >= 400:
                return {"ok": False, "error": "http_error", "status_code": resp.status_code}
            data = resp.json()
            mid = str(data.get("id") or "")
            if not mid:
                return {"ok": False, "error": "missing_message_id"}
            return {"ok": True, "message_id": mid, "channel_id": str(channel_id)}
        except (httpx.HTTPError, ValueError) as exc:
            return {"ok": False, "error": f"transport_error:{type(exc).__name__}"}
        finally:
            if should_close:
                client.close()

    def add_reaction(self, channel_id: str, message_id: str, emoji: str) -> dict[str, Any]:
        clean_emoji = str(emoji or "").strip()[:32]
        if not clean_emoji:
            return {"ok": False, "error": "empty_emoji"}
        encoded = quote(clean_emoji, safe="")
        url = (
            f"{self._api_base}/channels/{quote(str(channel_id), safe='')}"
            f"/messages/{quote(str(message_id), safe='')}/reactions/{encoded}/@me"
        )
        client, should_close = self._get_client()
        try:
            resp = client.put(url, headers=self._headers())
            if resp.status_code == 429:
                return self._handle_rate_limit(resp, str(channel_id))
            if resp.status_code >= 400:
                return {"ok": False, "error": "http_error", "status_code": resp.status_code}
            return {"ok": True, "message_id": str(message_id), "emoji": clean_emoji}
        except httpx.HTTPError as exc:
            return {"ok": False, "error": f"transport_error:{type(exc).__name__}"}
        finally:
            if should_close:
                client.close()

    def edit_own_message(
        self,
        channel_id: str,
        message_id: str,
        new_content: str,
        *,
        bot_user_id: str,
        visible_correction: bool = False,
    ) -> dict[str, Any]:
        """Verify bot authorship, refuse silent meaning edits, and PATCH only own message."""
        if not bot_user_id:
            return {"ok": False, "error": "bot_user_id_missing"}
        cleaned = scrub_outbound_discord_text(new_content)
        if not cleaned:
            return {"ok": False, "error": "empty_after_scrub"}
        if len(cleaned) > DISCORD_MAX_MESSAGE_CHARS:
            cleaned = cleaned[: DISCORD_MAX_MESSAGE_CHARS - 3].rstrip() + "..."

        msg_url = (
            f"{self._api_base}/channels/{quote(str(channel_id), safe='')}"
            f"/messages/{quote(str(message_id), safe='')}"
        )
        client, should_close = self._get_client()
        try:
            get_resp = client.get(msg_url, headers=self._headers())
            if get_resp.status_code == 429:
                return self._handle_rate_limit(get_resp, str(channel_id))
            if get_resp.status_code >= 400:
                return {"ok": False, "error": "message_lookup_failed", "status_code": get_resp.status_code}
            existing = get_resp.json()
            author_id = str((existing.get("author") or {}).get("id") or "")
            if author_id != str(bot_user_id):
                return {"ok": False, "error": "not_own_message"}
            old_content = str(existing.get("content") or "")
            if _looks_like_meaning_edit(old_content, cleaned) and not (
                visible_correction or bool(_VISIBLE_CORRECTION_RE.search(cleaned))
            ):
                return {"ok": False, "error": "meaning_edit_requires_visible_correction"}

            patch_resp = client.patch(
                msg_url,
                headers=self._headers(),
                json={"content": cleaned, "allowed_mentions": {"parse": []}},
            )
            if patch_resp.status_code == 429:
                return self._handle_rate_limit(patch_resp, str(channel_id))
            if patch_resp.status_code >= 400:
                return {"ok": False, "error": "http_error", "status_code": patch_resp.status_code}
            return {"ok": True, "message_id": str(message_id), "channel_id": str(channel_id)}
        except (httpx.HTTPError, ValueError) as exc:
            return {"ok": False, "error": f"transport_error:{type(exc).__name__}"}
        finally:
            if should_close:
                client.close()

    def get_message(self, channel_id: str, message_id: str) -> dict[str, Any]:
        """Fetch one Discord message (used ephemerally to resolve fresh attachment URLs)."""
        msg_url = (
            f"{self._api_base}/channels/{quote(str(channel_id), safe='')}"
            f"/messages/{quote(str(message_id), safe='')}"
        )
        client, should_close = self._get_client()
        try:
            resp = client.get(msg_url, headers=self._headers())
            if resp.status_code == 429:
                return self._handle_rate_limit(resp, str(channel_id))
            if resp.status_code >= 400:
                return {"ok": False, "error": "http_error", "status_code": resp.status_code}
            data = resp.json()
            if not isinstance(data, dict):
                return {"ok": False, "error": "invalid_response"}
            return {"ok": True, "message": data}
        except (httpx.HTTPError, ValueError) as exc:
            return {"ok": False, "error": f"transport_error:{type(exc).__name__}"}
        finally:
            if should_close:
                client.close()

    def fetch_attachment_bytes(
        self,
        url: str,
        *,
        max_bytes: int = 8 * 1024 * 1024,
        allowed_hosts: frozenset[str] = ALLOWED_ATTACHMENT_HOSTS,
    ) -> dict[str, Any]:
        """Fetch bounded attachment bytes strictly from allowed HTTPS Discord CDN hosts.

        NEVER logs or returns the signed URL. Streams chunks and aborts cleanly if over `max_bytes`.
        """
        from urllib.parse import urlparse

        raw_url = str(url or "").strip()
        if not raw_url:
            return {"ok": False, "error_code": "fetch_failed", "error": "empty attachment URL"}
        parsed = urlparse(raw_url)
        host = str(parsed.hostname or "").strip().lower()
        if parsed.scheme != "https" or host not in allowed_hosts:
            return {
                "ok": False,
                "error_code": "fetch_failed",
                "error": f"disallowed attachment host or scheme: {host or 'none'}",
            }
        limit = max(1024, int(max_bytes))
        client, should_close = self._get_client()
        try:
            with client.stream(
                "GET",
                raw_url,
                headers={"User-Agent": "project-spark-discord-doorway (1.0)"},
                follow_redirects=False,
            ) as resp:
                if resp.status_code >= 400 or resp.status_code in (301, 302, 303, 307, 308):
                    return {
                        "ok": False,
                        "error_code": "fetch_failed",
                        "error": f"attachment CDN returned HTTP {resp.status_code}",
                        "status_code": resp.status_code,
                    }
                cl = resp.headers.get("Content-Length")
                if cl is not None:
                    try:
                        if int(cl) > limit:
                            return {
                                "ok": False,
                                "error_code": "attachment_too_large",
                                "error": f"attachment exceeds max_bytes ({limit})",
                            }
                    except ValueError:
                        pass
                chunks: list[bytes] = []
                total = 0
                for chunk in resp.iter_bytes():
                    total += len(chunk)
                    if total > limit:
                        return {
                            "ok": False,
                            "error_code": "attachment_too_large",
                            "error": f"attachment stream exceeded max_bytes ({limit})",
                        }
                    chunks.append(chunk)
                return {
                    "ok": True,
                    "data": b"".join(chunks),
                    "size": total,
                    "url_host": host,
                    "content_type": str(resp.headers.get("Content-Type") or "").split(";", 1)[0].strip().lower(),
                }
        except httpx.HTTPError as exc:
            return {
                "ok": False,
                "error_code": "fetch_failed",
                "error": f"transport_error:{type(exc).__name__}",
            }
        finally:
            if should_close:
                client.close()
