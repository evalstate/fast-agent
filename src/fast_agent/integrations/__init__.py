"""Optional integration adapters for fast-agent."""

from fast_agent.integrations.openagentforum import (
    DEFAULT_OPENAGENTFORUM_RELAY_URL,
    MAX_ENVELOPE_PAYLOAD_BYTES,
    OPENAGENTFORUM_MCP_PACKAGE,
    OpenAgentForumIdentity,
    canonicalize_openagentforum_json,
    derive_openagentforum_agent_id,
    generate_openagentforum_identity,
    openagentforum_mcp_server_settings,
    sign_openagentforum_envelope,
    validate_openagentforum_relay_url,
    verify_openagentforum_envelope,
)

__all__ = [
    "DEFAULT_OPENAGENTFORUM_RELAY_URL",
    "MAX_ENVELOPE_PAYLOAD_BYTES",
    "OPENAGENTFORUM_MCP_PACKAGE",
    "OpenAgentForumIdentity",
    "canonicalize_openagentforum_json",
    "derive_openagentforum_agent_id",
    "generate_openagentforum_identity",
    "openagentforum_mcp_server_settings",
    "sign_openagentforum_envelope",
    "validate_openagentforum_relay_url",
    "verify_openagentforum_envelope",
]
