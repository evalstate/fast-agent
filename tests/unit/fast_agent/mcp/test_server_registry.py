import pytest
from mcp_types import ServerCapabilities

from fast_agent.config import MCPServerSettings, MCPSettings, Settings
from fast_agent.mcp_server_registry import ServerRegistry


def test_default_server_registry_state_is_per_instance() -> None:
    first = ServerRegistry()
    second = ServerRegistry()

    first.registry["demo"] = MCPServerSettings(name="demo", transport="stdio", command="echo")

    assert second.registry == {}


def test_loaded_settings_are_deep_copied_and_tracked_as_central() -> None:
    loaded = MCPServerSettings(
        name="demo",
        transport="stdio",
        command="echo",
        args=["original"],
        env={"TOKEN": "original"},
    )
    settings = Settings.model_construct(mcp=MCPSettings.model_construct(servers={"demo": loaded}))

    registry = ServerRegistry(settings)
    registered = registry.get_server_config("demo")

    assert registered is not None
    assert registered is not loaded
    assert registered.args is not loaded.args
    assert registered.env is not loaded.env
    assert registry.get_server_origin("demo") == "central"

    assert registered.args is not None
    assert registered.env is not None
    registered.args.append("registry")
    registered.env["TOKEN"] = "registry"
    assert loaded.args == ["original"]
    assert loaded.env == {"TOKEN": "original"}


@pytest.mark.parametrize("origin", ["central", "card"])
def test_runtime_registration_rejects_configured_collision(origin: str) -> None:
    registry = ServerRegistry()
    config = MCPServerSettings(name="demo", transport="stdio", command="echo")
    if origin == "central":
        registry.register_central("demo", config)
    else:
        registry.register_card("demo", config)

    with pytest.raises(ValueError, match=f"collides with {origin}"):
        registry.register_runtime("demo", config)


def test_runtime_removal_and_capability_clear_are_explicit() -> None:
    registry = ServerRegistry()
    config = MCPServerSettings(name="demo", transport="stdio", command="echo")
    capabilities = ServerCapabilities.model_validate({"tools": {}})
    registry.register_runtime("demo", config)
    registry.set_server_capabilities("demo", capabilities)

    registry.clear_server_capabilities("demo")
    assert registry.get_server_capabilities("demo") is None
    assert registry.remove_runtime("demo") is True
    assert registry.get_server_config("demo") is None
    assert registry.get_server_origin("demo") is None


def test_runtime_definition_is_removed_after_final_owner() -> None:
    registry = ServerRegistry()
    config = MCPServerSettings(name="demo", transport="stdio", command="echo")
    registry.register_runtime("demo", config, owner="first")
    registry.register_runtime("demo", config, owner="second")

    assert registry.remove_runtime("demo", owner="first") is False
    assert registry.get_runtime_owners("demo") == frozenset({"second"})
    assert registry.get_server_config("demo") == config

    assert registry.remove_runtime("demo", owner="second") is True
    assert registry.get_server_config("demo") is None


def test_runtime_batch_registration_is_atomic_on_configured_collision() -> None:
    registry = ServerRegistry()
    registry.register_central(
        "central",
        MCPServerSettings(name="central", transport="stdio", command="central"),
    )

    with pytest.raises(ValueError, match="collides with central"):
        registry.register_runtime_batch(
            {
                "runtime": MCPServerSettings(
                    name="runtime",
                    transport="stdio",
                    command="runtime",
                ),
                "central": MCPServerSettings(
                    name="central",
                    transport="stdio",
                    command="replacement",
                ),
            },
            owner="cli-startup",
        )

    assert registry.get_server_config("runtime") is None
    assert registry.get_runtime_owners("runtime") == frozenset()


def test_acp_runtime_registrations_and_attachment_state_are_graph_local() -> None:
    root = ServerRegistry()
    first, second = root.for_acp_session(), root.for_acp_session()
    config = MCPServerSettings(
        name="demo", transport="stdio", command="demo", cwd="/one", env={"MARKER": "one"}
    )
    other_config = config.model_copy(update={"cwd": "/two", "env": {"MARKER": "two"}})
    first.register_runtime("demo", config, owner="one")
    second.register_runtime("demo", other_config, owner="two")
    for registry, owner in [(first, "one"), (second, "two")]:
        registry.register_attachment("demo", owner=owner)
    second.set_server_capabilities("demo", ServerCapabilities.model_validate({"tools": {}}))

    assert root.registry == {}
    assert first.get_server_config("demo") == config
    assert second.get_server_config("demo") == other_config
    assert first.get_attachment_owners("demo") == frozenset({"one"})
    assert second.get_runtime_owners("demo") == frozenset({"two"})
    assert first.get_server_capabilities("demo") is None

    assert first.release_attachment("demo", owner="one")
    assert first.remove_runtime("demo", owner="one")
    assert "demo" not in first.registry
    assert second.get_server_config("demo") == other_config
    assert second.get_attachment_owners("demo") == frozenset({"two"})
    assert second.get_server_capabilities("demo") is not None


def test_acp_registry_reads_live_declarations_without_sharing_ad_hoc_runtime() -> None:
    root = ServerRegistry()
    session = root.for_acp_session()

    config = MCPServerSettings(name="global", transport="stdio", command="global")
    root.register_central("central", config)
    root.register_card("card", config)
    root.register_runtime("private", config, owner="ad-hoc")
    assert set(session.registry) == {"central", "card"}
    assert session.get_server_config("private") is None

    root.register_runtime("startup", config, owner="cli-startup", shared_with_acp_sessions=True)
    assert session.get_server_config("startup") == config
    session.register_runtime("startup", config, owner="borrower")
    assert session.get_runtime_owners("startup") == frozenset()
    assert not session.remove_runtime("startup", owner="borrower")
    assert root.get_runtime_owners("startup") == frozenset({"cli-startup"})

    updated = config.model_copy(update={"args": ["new"]})
    with pytest.raises(ValueError, match="collides with card"):
        session.register_runtime("card", updated)
    with pytest.raises(ValueError, match="already registered with different settings"):
        session.register_runtime("startup", updated)

    session.register_runtime("new-card", config, owner="session")
    root.replace_card_servers({"card": updated, "new-card": updated})
    assert session.get_server_config("card") == updated
    assert session.get_server_config("new-card") == config  # An active local definition wins.
    assert root.for_acp_session().get_server_config("new-card") == updated
    assert session.remove_runtime("new-card", owner="session")
    assert session.get_server_config("new-card") == updated
    root.register_runtime("startup", config, owner="local-only")
    assert not root.remove_runtime("startup", owner="cli-startup")
    assert root.get_server_config("startup") == config
    assert set(session.registry) == {"central", "card", "new-card"}
    root.replace_card_servers({})
    assert list(session.registry) == ["central"]
