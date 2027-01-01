"""Transition and snapshot contracts independent of connection or UI machinery."""

import pytest

from fast_agent.config import MCPServerSettings
from fast_agent.mcp.server_lifecycle import ServerLifecycle, ServerPhase, StartupFailure


def test_only_a_live_attempt_may_publish_or_abort() -> None:
    config = MCPServerSettings(name="server", command="echo")
    servers = ServerLifecycle(["server"])
    servers.set_providers(["external"])
    with pytest.raises(ValueError, match="PROVIDER"):
        servers.begin("external", config)
    with pytest.raises(ValueError, match="PROVIDER"):
        servers.detach("external")
    with pytest.raises(RuntimeError, match="No attachment"):
        servers.attach("server")
    servers.begin("server", config)
    with pytest.raises(ValueError, match="CONNECTING"):
        servers.begin("server", config)
    with pytest.raises(ValueError, match="CONNECTING"):
        servers.detach("server")
    servers.attach("server")
    with pytest.raises(RuntimeError, match="No attachment"):
        servers.fail("server", StartupFailure.from_error(ConnectionError()))
    with pytest.raises(RuntimeError, match="No attachment"):
        servers.abort("server")
    servers.reset(for_reload=True)
    assert servers.phase("external") is ServerPhase.PROVIDER
    assert servers.phase("server") is ServerPhase.CONFIGURED


def test_invalidated_attachment_generation_is_never_reused() -> None:
    config = MCPServerSettings(name="server", command="echo")
    servers = ServerLifecycle([])
    servers.begin("server", config)
    servers.attach("server")
    generation = servers.attachment_id("server")
    assert generation is not None
    servers.begin("server", config)
    assert servers.attachment_id("server") != generation
    servers.abort("server")
    assert not servers.keys()
    assert servers.attachment_id("server") is None
    servers.begin("server", config)
    servers.attach("server")
    assert servers.attachment_id("server") != generation
