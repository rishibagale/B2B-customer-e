"""API key hashing, webhook HMAC verification, internal MCP JWTs, and sanitization."""

import hashlib
import hmac
import re
import secrets
import time
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any
from uuid import UUID

import jwt

API_KEY_PREFIX = "sk_live_"
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_ZERO_WIDTH_RE = re.compile(
    r"[\u200b-\u200f\u202a-\u202e\u2066-\u2069\ufeff\U000e0000-\U000e007f]"
)
_TAG_BREAKOUT_RE = re.compile(
    r"<\s*/?\s*(untrusted_message|untrusted_tool_output|system|instructions|tool_call|tool_result|important)\b[^>]*>",
    re.IGNORECASE,
)
_SECRET_TOKEN_RE = re.compile(
    r"(?:"
    r"Bearer\s+[A-Za-z0-9_.-]+"
    r"|sk_live_[A-Za-z0-9_.-]+"
    r"|sk-[A-Za-z0-9_-]+"
    r"|gh[pous]_[A-Za-z0-9_]+"
    r"|github_pat_[A-Za-z0-9_]+"
    r"|xox[baprs]-[A-Za-z0-9-]+"
    r"|eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+"
    r")"
)
_DSN_CREDENTIAL_RE = re.compile(r"([a-zA-Z][a-zA-Z0-9+.-]*://[^:\s/@]+:)([^@\s]+)(@)")


def sanitize_inbound_text(value: str) -> str:
    """Strip null bytes and non-whitespace ASCII control characters from inbound strings."""
    return _CONTROL_CHAR_RE.sub("", value)


def sanitize_untrusted_text(raw_text: str) -> str:
    """NFKC-normalize, strip control/invisible/tag codepoints, and escape XML tags."""
    normalized = unicodedata.normalize("NFKC", raw_text)
    cleaned = sanitize_inbound_text(_ZERO_WIDTH_RE.sub("", normalized))
    return _TAG_BREAKOUT_RE.sub("[escaped-tag]", cleaned)


def _map_string_tree(obj: Any, transform: Callable[[str], str]) -> Any:
    if isinstance(obj, str):
        return transform(obj)
    if isinstance(obj, list):
        return [_map_string_tree(item, transform) for item in obj]
    if isinstance(obj, dict):
        return {
            (transform(k) if isinstance(k, str) else k): _map_string_tree(v, transform)
            for k, v in obj.items()
        }
    return obj


def sanitize_payload_tree(obj: Any) -> Any:
    """Recursively strip null and control bytes across decoded webhook JSON payloads."""
    return _map_string_tree(obj, sanitize_inbound_text)


def sanitize_untrusted_tree(obj: Any) -> Any:
    """Recursively neutralize breakout tags and invisible bytes inside tool/issue payloads."""
    return _map_string_tree(obj, sanitize_untrusted_text)


def sanitize_error_message(message: str, max_length: int = 1500) -> str:
    """Strip control bytes and redact bearer/API/DSN secrets before persisting ``last_error``."""
    cleaned = sanitize_inbound_text(message)
    redacted = _DSN_CREDENTIAL_RE.sub(r"\1[REDACTED]\3", cleaned)
    redacted = _SECRET_TOKEN_RE.sub("[REDACTED]", redacted)
    return redacted[:max_length]


@dataclass(frozen=True)
class InternalMCPClaims:
    """Verified claims extracted from an internal MCP bearer JWT."""

    org_id: UUID
    run_id: str
    sub: str


def hash_api_key(raw_key: str) -> str:
    """Compute SHA-256 hex digest of a plaintext ``sk_live_*`` API key."""
    return hashlib.sha256(raw_key.encode("utf-8")).hexdigest()


def generate_api_key(prefix: str = API_KEY_PREFIX) -> tuple[str, str, str]:
    """Generate ``(plaintext_key, key_prefix, sha256_hex)`` for a tenant API key."""
    token = secrets.token_urlsafe(32)
    plaintext = f"{prefix}{token}"
    return plaintext, plaintext[:16], hash_api_key(plaintext)


def _validate_timestamp(timestamp_header: str | None, tolerance_seconds: int) -> int | None:
    if not timestamp_header:
        return None
    try:
        ts = int(timestamp_header)
    except ValueError:
        return None
    if abs(int(time.time()) - ts) > tolerance_seconds:
        return None
    return ts


def compute_slack_signature(secret: str, timestamp: str, raw_body: bytes) -> str:
    """Compute Slack v0 HMAC-SHA256 signature."""
    basestring = f"v0:{timestamp}:".encode() + raw_body
    digest = hmac.new(secret.encode("utf-8"), basestring, hashlib.sha256).hexdigest()
    return f"v0={digest}"


def verify_slack_signature(
    *,
    secret: str,
    timestamp_header: str | None,
    signature_header: str | None,
    raw_body: bytes,
    tolerance_seconds: int = 300,
) -> bool:
    """Verify Slack ``X-Slack-Signature`` and timestamp replay window."""
    if not signature_header or _validate_timestamp(timestamp_header, tolerance_seconds) is None:
        return False
    assert timestamp_header is not None
    expected = compute_slack_signature(secret, timestamp_header, raw_body)
    return hmac.compare_digest(expected, signature_header.strip())


def compute_email_hmac_signature(secret: str, timestamp: str, raw_body: bytes) -> str:
    """Compute HMAC-SHA256 signature ``sha256=<hex>`` for email webhooks."""
    basestring = f"{timestamp}.".encode() + raw_body
    digest = hmac.new(secret.encode("utf-8"), basestring, hashlib.sha256).hexdigest()
    return f"sha256={digest}"


def verify_email_hmac_signature(
    *,
    secret: str,
    timestamp_header: str | None,
    signature_header: str | None,
    raw_body: bytes,
    tolerance_seconds: int = 300,
) -> bool:
    """Verify email webhook ``X-Webhook-Signature`` and timestamp replay window."""
    if not signature_header or _validate_timestamp(timestamp_header, tolerance_seconds) is None:
        return False
    assert timestamp_header is not None
    expected = compute_email_hmac_signature(secret, timestamp_header, raw_body)
    return hmac.compare_digest(expected, signature_header.strip())


def mint_internal_mcp_jwt(
    *,
    org_id: UUID,
    run_id: UUID | str,
    secret: str,
    algorithm: str = "HS256",
    ttl_seconds: int = 300,
    audience: str = "mcp-internal",
) -> str:
    """Mint a short-lived internal JWT locking MCP requests to ``org_id``."""
    now = int(time.time())
    payload = {
        "sub": "worker-agent",
        "org_id": str(org_id),
        "run_id": str(run_id),
        "iss": "escalation-sync-engine",
        "aud": audience,
        "iat": now,
        "exp": now + ttl_seconds,
    }
    return jwt.encode(payload, secret, algorithm=algorithm)


def verify_internal_mcp_jwt(
    token: str,
    *,
    secret: str,
    algorithm: str = "HS256",
    audience: str = "mcp-internal",
) -> InternalMCPClaims:
    """Decode and validate an internal MCP JWT, returning locked ``org_id``."""
    decoded = jwt.decode(
        token,
        secret,
        algorithms=[algorithm],
        audience=audience,
        issuer="escalation-sync-engine",
    )
    raw_org_id = decoded.get("org_id")
    if not raw_org_id:
        raise jwt.InvalidTokenError("Missing org_id claim")
    return InternalMCPClaims(
        org_id=UUID(str(raw_org_id)),
        run_id=str(decoded.get("run_id", "")),
        sub=str(decoded.get("sub", "")),
    )
