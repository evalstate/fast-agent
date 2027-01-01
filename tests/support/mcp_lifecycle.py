from __future__ import annotations

from typing import TYPE_CHECKING

from fast_agent.config import MCPServerSettings
from fast_agent.mcp.server_lifecycle import ServerInventory, ServerLifecycle, StartupFailure

if TYPE_CHECKING:
    from fast_agent.mcp.mcp_aggregator import MCPAggregator


def seed_attachment(
    aggregator: MCPAggregator, key: str, config: MCPServerSettings | None = None
) -> None:
    """Attach a test server without connecting or discovering its tools."""
    context = aggregator.context
    if config is None and context is not None and context.server_registry is not None:
        config = aggregator._server_config(key)
    aggregator._servers.begin(key, config or MCPServerSettings(name=key))
    aggregator._servers.attach(key)


def inventory_with_failure(*, attached: str, failed: str, name: str) -> ServerInventory:
    servers = ServerLifecycle([attached, failed])
    servers.begin(attached, MCPServerSettings(name=attached))
    servers.attach(attached)
    servers.begin(failed, MCPServerSettings(name=name))
    servers.fail(failed, StartupFailure.from_error(ConnectionError("not available")))
    return servers.inventory(lambda key: name if key == failed else key)
