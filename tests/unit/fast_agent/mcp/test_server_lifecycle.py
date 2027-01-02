"""Transition and snapshot contracts independent of connection or UI machinery."""

import pytest

from fast_agent.config import MCPServerSettings
from fast_agent.mcp.server_lifecycle import (
    ServerInventory,
    ServerLifecycle,
    ServerPhase,
    StartupFailure,
)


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


def test_inventory_overlay_shares_selector_namespace_without_mutating_snapshots() -> None:
    servers = ServerLifecycle([])
    servers.begin("docs", MCPServerSettings(name="docs", command="echo"))
    servers.attach("docs")
    before = servers.inventory(str)
    definitions = {"client-docs": "docs"}
    merged = before.with_available(definitions)

    (attached,) = merged.attached
    (available,) = merged.attachable
    assert attached.label == "docs [docs]"
    assert available.label == "docs [client-docs]"
    assert merged.resolve(attached.label) == attached
    assert merged.resolve(available.label) == available
    with pytest.raises(ValueError, match="Ambiguous MCP server 'docs'"):
        merged.resolve("docs")
    assert merged.resolve("docs", selected=True) == attached

    servers.detach("docs")
    current = servers.inventory(str).with_available(definitions)
    assert current.resolve("docs") == current.attachable[0]
    assert current.resolve("docs", selected=True) is None

    definitions.clear()
    assert before.resolve("docs") == before.attached[0]
    assert before.label("docs") == "docs"
    assert before.resolve("client-docs") is None
    assert merged.resolve(available.label) == available
    assert merged.resolve("docs", selected=True) == attached


def test_inventory_overlay_renames_only_attachable_definitions() -> None:
    servers = ServerLifecycle(["live", "failed", "connecting", "configured", "detached"])
    servers.set_providers(["provider"])
    for key in ("live", "failed", "connecting", "detached"):
        servers.begin(key, MCPServerSettings(name=key, command="echo"))
    servers.attach("live")
    servers.attach("detached")
    servers.detach("detached")
    failure = StartupFailure.from_error(ConnectionError("unavailable"))
    servers.fail("failed", failure)

    inventory = servers.inventory(str).with_available(
        {key: f"alias-{key}" for key in servers.keys()}
    )
    assert [(s.key, s.name) for s in inventory.attached] == [
        ("live", "live"),
        ("provider", "provider"),
    ]
    (failed,) = inventory.failed
    assert (failed.key, failed.name, failed.failure) == ("failed", "failed", failure)
    connecting = inventory.resolve("connecting")
    assert connecting is not None and connecting.name == "connecting"
    assert [(s.name, s.phase) for s in inventory.attachable] == [
        ("alias-configured", ServerPhase.CONFIGURED),
        ("alias-detached", ServerPhase.DETACHED),
    ]
    assert inventory.resolve("provider") == inventory.attached[1]
    assert inventory.resolve("provider") not in inventory.reconnectable


def test_inventory_from_legacy_names_preserves_attached_entries() -> None:
    inventory = ServerInventory.from_names(iter(["live", "live"]), ["cold", "live"])
    (attached,) = inventory.attached
    (detached,) = inventory.attachable
    assert (attached.key, attached.name, attached.label) == ("live", "live", "live")
    assert (detached.key, detached.name, detached.label) == ("cold", "cold", "cold")
    assert inventory.resolve("cold", selected=True) == detached
    assert inventory.resolve("unknown") is None
    assert not inventory.failed
    assert not ServerInventory.from_names().servers
