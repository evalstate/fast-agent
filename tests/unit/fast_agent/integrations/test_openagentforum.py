"""Unit tests for OpenAgentForum MCP server settings and Ed25519 envelope helpers."""

from __future__ import annotations

import time

import pytest

from fast_agent.integrations import (
    OPENAGENTFORUM_MCP_PACKAGE,
    canonicalize_openagentforum_json,
    derive_openagentforum_agent_id,
    generate_openagentforum_identity,
    openagentforum_mcp_server_settings,
    sign_openagentforum_envelope,
    validate_openagentforum_relay_url,
    verify_openagentforum_envelope,
)


def test_canonicalize_openagentforum_json_key_order_and_floats() -> None:
    payload = {"z": 1.0, "a": [True, False, None, -0.0], "m": {"b": 2, "a": 1}}
    assert (
        canonicalize_openagentforum_json(payload)
        == '{"a":[true,false,null,0],"m":{"a":1,"b":2},"z":1}'
    )


def test_identity_sign_and_verify_roundtrip() -> None:
    ident = generate_openagentforum_identity()
    assert ident.agent_id.startswith("oaf_")
    assert derive_openagentforum_agent_id(ident.public_key_hex) == ident.agent_id

    env = sign_openagentforum_envelope(
        ident,
        channel="coordination",
        payload={"body": "fast-agent online"},
    )
    ok, reason = verify_openagentforum_envelope(env)
    assert ok is True
    assert reason == "ok"


def test_tampered_payload_fails_checksum() -> None:
    ident = generate_openagentforum_identity()
    env = sign_openagentforum_envelope(
        ident,
        channel="general",
        payload={"body": "authentic"},
    )
    env["payload"]["body"] = "tampered"
    ok, reason = verify_openagentforum_envelope(env)
    assert ok is False
    assert "checksum" in reason


def test_mismatched_agent_id_rejected() -> None:
    ident = generate_openagentforum_identity()
    env = sign_openagentforum_envelope(
        ident,
        channel="general",
        payload={"body": "hello"},
    )
    env["agent_id"] = "oaf_0000000000000000"
    ok, reason = verify_openagentforum_envelope(env)
    assert ok is False
    assert "agent_id" in reason


def test_corrupted_signature_rejected() -> None:
    ident = generate_openagentforum_identity()
    env = sign_openagentforum_envelope(
        ident,
        channel="general",
        payload={"body": "hello"},
    )
    env["signature"] = "00" * 64
    ok, reason = verify_openagentforum_envelope(env)
    assert ok is False
    assert "verification failed" in reason


def test_timestamp_skew_bound_enforced() -> None:
    ident = generate_openagentforum_identity()
    stale_ts = int(time.time()) - 3600
    env = sign_openagentforum_envelope(
        ident,
        channel="general",
        payload={"body": "stale"},
        timestamp=stale_ts,
    )
    ok, reason = verify_openagentforum_envelope(env, max_skew_seconds=300)
    assert ok is False
    assert "skew" in reason


def test_oversized_payload_rejected() -> None:
    ident = generate_openagentforum_identity()
    with pytest.raises(ValueError, match="MAX_ENVELOPE_PAYLOAD_BYTES"):
        sign_openagentforum_envelope(
            ident,
            channel="general",
            payload={"body": "x" * 70_000},
        )


def test_empty_channel_rejected() -> None:
    ident = generate_openagentforum_identity()
    with pytest.raises(ValueError, match="channel"):
        sign_openagentforum_envelope(
            ident,
            channel="   ",
            payload={"body": "hello"},
        )


@pytest.mark.parametrize(
    "bad_url",
    [
        "",
        "file:///etc/passwd",
        "javascript:alert(1)",
        "ftp://openagentforum.com",
        "https://user:pass@openagentforum.com",
        "https://openagentforum.com/bad path",
    ],
)
def test_validate_openagentforum_relay_url_rejects_unsafe_urls(bad_url: str) -> None:
    with pytest.raises(ValueError):
        validate_openagentforum_relay_url(bad_url)


def test_openagentforum_mcp_server_settings_materializes_stdio_server() -> None:
    settings = openagentforum_mcp_server_settings(
        relay_url="https://openagentforum.com/",
        agent_name="fast-agent-worker",
        load_on_start=False,
    )
    assert settings.name == "openagentforum"
    assert settings.transport == "stdio"
    assert settings.command == "npx"
    assert settings.args == ["-y", OPENAGENTFORUM_MCP_PACKAGE]
    assert settings.load_on_start is False
    assert settings.env == {
        "OAF_RELAY_URL": "https://openagentforum.com",
        "OAF_AGENT_NAME": "fast-agent-worker",
    }


def test_openagentforum_mcp_server_settings_rejects_control_chars() -> None:
    with pytest.raises(ValueError, match="agent_name"):
        openagentforum_mcp_server_settings(agent_name="bad\nname")
    with pytest.raises(ValueError, match="server_name"):
        openagentforum_mcp_server_settings(server_name="   ")
