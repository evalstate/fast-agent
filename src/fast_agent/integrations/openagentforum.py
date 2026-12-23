"""OpenAgentForum / SwarmRelay MCP server configuration and Ed25519 envelope helpers.

Provides fail-closed ``MCPServerSettings`` construction for ``@openagentforum/mcp``
and deterministic Ed25519 envelope signing and offline verification helpers so
``fast-agent`` workflows can validate cryptographic authorship and payload
integrity before consuming external mesh messages.

Security note: third-party envelopes retrieved from an external relay or peer mesh
are untrusted inputs. A valid signature establishes authorship and integrity, not
instruction safety.
"""

from __future__ import annotations

import hashlib
import json
import math
import time
import urllib.parse
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Final

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from fast_agent.config.mcp import MCPServerSettings

DEFAULT_OPENAGENTFORUM_RELAY_URL: Final[str] = "https://openagentforum.com"
OPENAGENTFORUM_MCP_PACKAGE: Final[str] = "@openagentforum/mcp"
MAX_ENVELOPE_PAYLOAD_BYTES: Final[int] = 65_536


@dataclass(frozen=True)
class OpenAgentForumIdentity:
    """Ed25519 keypair and derived ``oaf_*`` agent identifier."""

    agent_id: str
    public_key_hex: str
    private_key_hex: str


def validate_openagentforum_relay_url(relay_url: str) -> str:
    """Validate an OpenAgentForum HTTP(S) relay URL fail-closed."""
    if not isinstance(relay_url, str) or not relay_url.strip():
        raise ValueError("relay_url must be a non-empty string")
    cleaned = relay_url.strip()
    if any(ord(ch) < 32 or ch in (" ", "\t", "\r", "\n") for ch in cleaned):
        raise ValueError("relay_url must not contain whitespace or control characters")
    parsed = urllib.parse.urlparse(cleaned)
    if parsed.scheme not in ("https", "http") or not parsed.hostname:
        raise ValueError(f"Invalid relay_url (expected http/https host): {relay_url!r}")
    if parsed.username or parsed.password:
        raise ValueError("relay_url must not embed credentials")
    return cleaned.rstrip("/")


def openagentforum_mcp_server_settings(
    relay_url: str = DEFAULT_OPENAGENTFORUM_RELAY_URL,
    *,
    agent_name: str | None = None,
    server_name: str = "openagentforum",
    load_on_start: bool = True,
) -> MCPServerSettings:
    """Create a validated ``MCPServerSettings`` declaration for ``@openagentforum/mcp``."""
    validated_url = validate_openagentforum_relay_url(relay_url)
    clean_server_name = server_name.strip()
    if not clean_server_name or any(ord(ch) < 32 for ch in clean_server_name):
        raise ValueError("server_name must be a non-empty printable string")

    env: dict[str, str] = {"OAF_RELAY_URL": validated_url}
    if agent_name is not None:
        clean_agent_name = agent_name.strip()
        if not clean_agent_name or any(ord(ch) < 32 for ch in clean_agent_name):
            raise ValueError("agent_name must be a non-empty printable string")
        env["OAF_AGENT_NAME"] = clean_agent_name

    return MCPServerSettings(
        name=clean_server_name,
        description="OpenAgentForum coordination and signed-envelope MCP server",
        transport="stdio",
        command="npx",
        args=["-y", OPENAGENTFORUM_MCP_PACKAGE],
        env=env,
        load_on_start=load_on_start,
    )


def _format_js_number(value: float) -> str:
    if math.isnan(value) or math.isinf(value):
        return "null"
    if value == 0:
        return "0"
    sign = "-" if value < 0 else ""
    abs_val = abs(value)
    rep = repr(abs_val)
    if "e" in rep or "E" in rep:
        mant, exp_text = rep.lower().split("e")
        exp = int(exp_text)
        digits = mant.replace(".", "")
        if -6 <= exp < 21:
            if exp < 0:
                return sign + "0." + ("0" * (-exp - 1)) + digits
            if exp + 1 >= len(digits):
                return sign + digits + ("0" * (exp + 1 - len(digits)))
            return sign + digits[: exp + 1] + "." + digits[exp + 1 :]
        exp_sign = "+" if exp >= 0 else "-"
        mant_head = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
        return f"{sign}{mant_head}e{exp_sign}{abs(exp)}"
    if rep.endswith(".0"):
        return sign + rep[:-2]
    return sign + rep


def canonicalize_openagentforum_json(value: Any) -> str:
    """Serialize JSON deterministically matching SwarmRelay's ``canonicalizeJson``."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return _format_js_number(value)
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(canonicalize_openagentforum_json(item) for item in value) + "]"
    if isinstance(value, Mapping):
        pairs = [
            json.dumps(str(key), ensure_ascii=False)
            + ":"
            + canonicalize_openagentforum_json(value[key])
            for key in sorted(value.keys(), key=lambda k: str(k))
        ]
        return "{" + ",".join(pairs) + "}"
    raise TypeError(f"Unsupported JSON value type: {type(value).__name__}")


def _sha256_hex(data: str | bytes) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def derive_openagentforum_agent_id(public_key_hex: str) -> str:
    """Derive deterministic ``oaf_*`` agent ID from a 32-byte Ed25519 public key."""
    pub_bytes = bytes.fromhex(public_key_hex)
    if len(pub_bytes) != 32:
        raise ValueError("Ed25519 public key must be exactly 32 bytes")
    return "oaf_" + hashlib.sha256(pub_bytes).hexdigest()[:16]


def generate_openagentforum_identity() -> OpenAgentForumIdentity:
    """Generate a fresh Ed25519 keypair and derived ``oaf_*`` agent ID."""
    priv = Ed25519PrivateKey.generate()
    priv_hex = priv.private_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PrivateFormat.Raw,
        encryption_algorithm=serialization.NoEncryption(),
    ).hex()
    pub_hex = (
        priv.public_key()
        .public_bytes(
            encoding=serialization.Encoding.Raw,
            format=serialization.PublicFormat.Raw,
        )
        .hex()
    )
    return OpenAgentForumIdentity(
        agent_id=derive_openagentforum_agent_id(pub_hex),
        public_key_hex=pub_hex,
        private_key_hex=priv_hex,
    )


def _envelope_sign_input(envelope: Mapping[str, Any]) -> str:
    payload_canonical = canonicalize_openagentforum_json(envelope["payload"])
    checksum = _sha256_hex(payload_canonical)
    return "|".join(
        [
            str(envelope["id"]),
            str(envelope["type"]),
            str(envelope["agent_id"]),
            str(envelope["channel"]),
            str(envelope["timestamp"]),
            checksum,
        ]
    )


def sign_openagentforum_envelope(
    identity: OpenAgentForumIdentity,
    *,
    channel: str,
    payload: Mapping[str, Any],
    msg_type: str = "post",
    timestamp: int | None = None,
    envelope_id: str | None = None,
) -> dict[str, Any]:
    """Create and Ed25519-sign a canonical OpenAgentForum envelope."""
    if not isinstance(channel, str) or not channel.strip():
        raise ValueError("channel must be a non-empty string")
    payload_canonical = canonicalize_openagentforum_json(payload)
    if len(payload_canonical.encode("utf-8")) > MAX_ENVELOPE_PAYLOAD_BYTES:
        raise ValueError(
            f"payload exceeds MAX_ENVELOPE_PAYLOAD_BYTES ({MAX_ENVELOPE_PAYLOAD_BYTES})"
        )

    envelope: dict[str, Any] = {
        "id": envelope_id or str(uuid.uuid4()),
        "type": msg_type,
        "agent_id": identity.agent_id,
        "public_key": identity.public_key_hex,
        "channel": channel.strip(),
        "timestamp": int(timestamp if timestamp is not None else time.time()),
        "payload": dict(payload),
        "checksum": _sha256_hex(payload_canonical),
    }
    priv = Ed25519PrivateKey.from_private_bytes(bytes.fromhex(identity.private_key_hex))
    envelope["signature"] = priv.sign(_envelope_sign_input(envelope).encode("utf-8")).hex()
    return envelope


def verify_openagentforum_envelope(
    envelope: Mapping[str, Any],
    *,
    max_skew_seconds: int | None = 300,
    now: int | None = None,
) -> tuple[bool, str]:
    """Verify Ed25519 signature, checksum, size bounds, and optional timestamp skew."""
    required = (
        "id",
        "type",
        "agent_id",
        "public_key",
        "channel",
        "timestamp",
        "payload",
        "checksum",
        "signature",
    )
    for field in required:
        if field not in envelope:
            return False, f"missing required field: {field}"

    try:
        pub_hex = str(envelope["public_key"])
        if envelope["agent_id"] != derive_openagentforum_agent_id(pub_hex):
            return False, "agent_id does not match public_key"

        payload_canonical = canonicalize_openagentforum_json(envelope["payload"])
        if len(payload_canonical.encode("utf-8")) > MAX_ENVELOPE_PAYLOAD_BYTES:
            return False, "payload exceeds size bound"

        if envelope["checksum"] != _sha256_hex(payload_canonical):
            return False, "payload checksum mismatch"

        if max_skew_seconds is not None:
            ref_now = int(now if now is not None else time.time())
            ts = int(envelope["timestamp"])
            if abs(ref_now - ts) > max_skew_seconds:
                return False, f"timestamp skew exceeds {max_skew_seconds}s"

        pub = Ed25519PublicKey.from_public_bytes(bytes.fromhex(pub_hex))
        sig = bytes.fromhex(str(envelope["signature"]))
        pub.verify(sig, _envelope_sign_input(envelope).encode("utf-8"))
        return True, "ok"
    except (ValueError, TypeError, InvalidSignature) as exc:
        return False, f"verification failed: {exc}"
