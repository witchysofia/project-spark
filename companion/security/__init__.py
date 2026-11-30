"""Defense-in-depth untrusted input firewall and provenance enforcement."""

from __future__ import annotations

from companion.security.untrusted import (
    DEFAULT_DIRECT_BLOCKED_TOOLS,
    InjectionScannerConfig,
    SanitizeReport,
    SecurityConfig,
    TurnTaintState,
    UrlProvenanceAllowlist,
    escape_untrusted_tags,
    extract_urls_from_text,
    fence_external_data,
    fence_historical_audit_span,
    fence_recalled_external_data,
    fence_recalled_guest_turn,
    load_security_config,
    resolve_security_config_path,
    sanitize_untrusted_text,
)

__all__ = [
    "DEFAULT_DIRECT_BLOCKED_TOOLS",
    "InjectionScannerConfig",
    "SanitizeReport",
    "SecurityConfig",
    "TurnTaintState",
    "UrlProvenanceAllowlist",
    "escape_untrusted_tags",
    "extract_urls_from_text",
    "fence_external_data",
    "fence_historical_audit_span",
    "fence_recalled_external_data",
    "fence_recalled_guest_turn",
    "load_security_config",
    "resolve_security_config_path",
    "sanitize_untrusted_text",
]
