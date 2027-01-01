from __future__ import annotations

import pytest
from pydantic import ValidationError

from fast_agent.config import MCPServerSettings, MCPSettings, Settings, load_yaml_mapping
from fast_agent.mcp.server_declaration import MCPServerDeclaration


def test_default_mcp_settings_are_per_settings_instance() -> None:
    first = Settings()
    second = Settings()

    assert first.mcp is not None
    assert second.mcp is not None
    first.mcp.servers["demo"] = MCPServerSettings(name="demo", transport="stdio", command="echo")

    assert second.mcp.servers == {}


def test_mcp_source_and_effective_views_preserve_shorthand_and_redact_secrets() -> None:
    settings = Settings.model_validate(
        {
            "mcp": {
                "defaults": {"protocol_mode": "modern"},
                "servers": {
                    "docs": {
                        "target": "https://user:password@example.com/mcp",
                        "headers": {
                            "Authorization": "Bearer secret",
                            "Cookie": "session=secret",
                            "X-Api-Key": "secret",
                            "X-Tenant": "engineering",
                        },
                        "auth": {
                            "api_key": "secret",
                            "client_secret": "secret",
                        },
                    }
                },
            }
        }
    )

    assert settings.mcp is not None
    source = settings.mcp.source_server_view()
    effective = settings.mcp.effective_server_view()

    assert source["docs"]["target"] == "https://[REDACTED]@example.com/mcp"
    assert source["docs"]["headers"] == {
        "Authorization": "[REDACTED]",
        "Cookie": "[REDACTED]",
        "X-Api-Key": "[REDACTED]",
        "X-Tenant": "engineering",
    }
    assert source["docs"]["auth"]["api_key"] == "[REDACTED]"
    assert source["docs"]["auth"]["client_secret"] == "[REDACTED]"
    assert "transport" not in source["docs"]
    assert effective["docs"]["protocol_mode"] == "modern"
    assert effective["docs"]["headers"]["Authorization"] == "[REDACTED]"
    assert effective["docs"]["_provenance"]["url"] == "target"
    assert effective["docs"]["_provenance"]["protocol_mode"] == "mcp.defaults"


@pytest.mark.parametrize("url_field", ["target", "url"])
def test_wrapping_mcp_settings_preserves_token_headers_and_source(url_field: str) -> None:
    original = MCPSettings.model_validate(
        {
            "servers": {
                "docs": {
                    url_field: "https://example.com",
                    "access_token": "secret-token",
                    "headers": {"X-Tenant": "engineering"},
                }
            }
        }
    )

    wrapped = Settings(mcp=original, _env_file=None)

    assert wrapped.mcp is not None
    assert wrapped.mcp.servers["docs"].headers == {
        "X-Tenant": "engineering",
        "Authorization": "Bearer secret-token",
    }
    assert wrapped.mcp.source_server_view()["docs"] == {
        url_field: "https://example.com",
        "access_token": "[REDACTED]",
        "headers": {"X-Tenant": "engineering"},
    }
    effective = wrapped.mcp.effective_server_view()["docs"]
    assert effective["url"] == "https://example.com/mcp"
    assert effective["headers"]["Authorization"] == "[REDACTED]"
    assert effective["access_token"] == "[REDACTED]"
    assert effective["_provenance"]["url"] == ("target" if url_field == "target" else "declaration")


@pytest.mark.parametrize("wrap", [False, True])
def test_typed_servers_keep_generated_auth_and_implicit_transport(wrap: bool) -> None:
    servers = {
        "docs": MCPServerSettings(url="https://example.com", access_token="secret-token"),
        "mail": MCPServerSettings(
            management="provider", connector_id="connector_gmail", access_token="provider-token"
        ),
    }
    mcp = MCPSettings(servers=servers) if wrap else {"servers": servers}
    wrapped = Settings(mcp=mcp, _env_file=None)

    assert wrapped.mcp is not None
    assert wrapped.mcp.servers["docs"].headers == {"Authorization": "Bearer secret-token"}
    assert wrapped.mcp.servers["mail"].connector_id == "connector_gmail"
    assert "headers" not in wrapped.mcp.source_server_view()["docs"]
    effective = wrapped.mcp.effective_server_view()["docs"]
    assert effective["_provenance"]["headers"] == "model_default"
    assert servers["docs"].headers == {"Authorization": "Bearer secret-token"}


def test_wrapping_resolved_mcp_preserves_nested_edits_and_server_precedence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = MCPSettings(servers={"docs": MCPServerSettings(command="echo")})
    original.client.auto_sampling = False
    original.diagnostics.timeline.steps = 42
    monkeypatch.setenv("MCP__SERVERS__DOCS__LOAD_ON_START", "false")

    wrapped = Settings(mcp=original, _env_file=None)

    assert wrapped.mcp is not None
    assert wrapped.mcp.client.auto_sampling is False
    assert wrapped.mcp.diagnostics.timeline.steps == 42
    assert wrapped.mcp.servers["docs"].load_on_start is True


def test_config_mcp_target_shorthand_url_expansion() -> None:
    settings = Settings.model_validate(
        {
            "mcp": {
                "servers": {
                    "demo": {
                        "target": "https://demo.hf.space",
                    }
                }
            }
        }
    )

    assert settings.mcp is not None
    demo = settings.mcp.servers["demo"]
    assert demo.name == "demo"
    assert demo.transport == "http"
    assert demo.url == "https://demo.hf.space/mcp"
    assert demo.protocol_mode == "auto"


@pytest.mark.parametrize("protocol_mode", ["auto", "modern", "legacy"])
def test_mcp_server_settings_accepts_protocol_modes(protocol_mode: str) -> None:
    settings = MCPServerSettings.model_validate({"protocol_mode": protocol_mode})

    assert settings.protocol_mode == protocol_mode


def test_mcp_server_settings_rejects_invalid_protocol_mode() -> None:
    with pytest.raises(ValidationError, match="protocol_mode"):
        MCPServerSettings.model_validate({"protocol_mode": "discover"})


def test_mcp_server_settings_rejects_forced_modern_over_legacy_sse() -> None:
    with pytest.raises(ValidationError, match="not supported with legacy SSE"):
        MCPServerSettings.model_validate(
            {
                "transport": "sse",
                "url": "https://example.com/sse",
                "protocol_mode": "modern",
            }
        )


@pytest.mark.parametrize(
    "server",
    [
        pytest.param({"target": "https://example.com/sse"}, id="target"),
        pytest.param({"transport": "sse", "url": "https://example.com/sse"}, id="explicit"),
        pytest.param(MCPServerSettings(transport="sse", url="https://example.com/sse"), id="typed"),
    ],
)
def test_mcp_settings_rejects_inherited_modern_over_legacy_sse(
    server: dict[str, str] | MCPServerSettings,
) -> None:
    with pytest.raises(ValidationError, match="not supported with legacy SSE"):
        MCPSettings.model_validate(
            {"defaults": {"protocol_mode": "modern"}, "servers": {"demo": server}}
        )


def test_shorthand_null_uses_builtin_value_while_omitted_fields_inherit() -> None:
    mcp = MCPSettings.model_validate(
        {
            "defaults": {"protocol_mode": "modern", "include_instructions": False},
            "servers": {"stream": {"target": "https://example.com/sse", "protocol_mode": None}},
        }
    )
    assert mcp.servers["stream"].protocol_mode == "auto"
    assert mcp.servers["stream"].include_instructions is False


def test_card_declaration_validates_inherited_protocol() -> None:
    declaration = MCPServerDeclaration(target="https://example.com/sse")
    with pytest.raises(ValidationError, match="not supported with legacy SSE"):
        declaration.materialize(
            source_path="mcp_connect.docs", defaults={"protocol_mode": "modern"}
        )


@pytest.mark.parametrize("protocol_mode", ["legacy", "auto"])
def test_mcp_server_protocol_mode_overrides_inherited_modern_for_sse(protocol_mode: str) -> None:
    settings = MCPSettings.model_validate(
        {
            "defaults": {"protocol_mode": "modern"},
            "servers": {
                "demo": {"target": "https://example.com/sse", "protocol_mode": protocol_mode}
            },
        }
    )

    assert settings.servers["demo"].transport == "sse"
    assert settings.servers["demo"].protocol_mode == protocol_mode


def test_config_mcp_target_shorthand_preserves_operational_siblings() -> None:
    settings = Settings.model_validate(
        {
            "mcp": {
                "defaults": {
                    "protocol_mode": "legacy",
                    "reconnect_on_disconnect": False,
                    "include_instructions": False,
                },
                "servers": {
                    "secure_api": {
                        "target": "https://api.example.com",
                        "load_on_start": False,
                        "reconnect_on_disconnect": True,
                        "headers": {"Authorization": "Bearer override"},
                    }
                },
            }
        }
    )

    assert settings.mcp is not None
    secure_api = settings.mcp.servers["secure_api"]
    assert secure_api.load_on_start is False
    assert secure_api.transport == "http"
    assert secure_api.url == "https://api.example.com/mcp"
    assert secure_api.headers == {"Authorization": "Bearer override"}
    assert secure_api.protocol_mode == "legacy"
    assert secure_api.reconnect_on_disconnect is True
    assert secure_api.include_instructions is False


def test_config_mcp_target_shorthand_keeps_legacy_canonical_shape() -> None:
    settings = Settings.model_validate(
        {
            "mcp": {
                "servers": {
                    "filesystem": {
                        "command": "npx",
                        "args": ["@modelcontextprotocol/server-filesystem"],
                    }
                }
            }
        }
    )

    assert settings.mcp is not None
    filesystem = settings.mcp.servers["filesystem"]
    assert filesystem.transport == "stdio"
    assert filesystem.command == "npx"
    assert filesystem.args == ["@modelcontextprotocol/server-filesystem"]


def test_mcp_server_settings_rejects_boolean_max_missed_pings() -> None:
    assert MCPServerSettings.model_validate({"max_missed_pings": "3"}).max_missed_pings == 3

    with pytest.raises(TypeError, match="max_missed_pings must be an integer"):
        MCPServerSettings.model_validate({"max_missed_pings": True})


def test_config_mcp_target_shorthand_rejects_embedded_cli_flags() -> None:
    with pytest.raises(ValidationError) as exc_info:
        Settings.model_validate(
            {
                "mcp": {
                    "servers": {
                        "bad": {
                            "target": "https://example.com --auth token",
                        }
                    }
                }
            }
        )

    message = str(exc_info.value)
    assert "mcp.servers.bad.target" in message
    assert "pure target string" in message
    assert "--auth" in message


def test_config_mcp_targets_is_rejected_with_migration_command() -> None:
    with pytest.raises(ValidationError) as exc_info:
        Settings.model_validate(
            {
                "mcp": {
                    "targets": ["https://example.com"],
                }
            }
        )

    message = str(exc_info.value)
    assert "`mcp.targets` is no longer supported" in message
    assert "`fast-agent config migrate-mcp`" in message


def test_provider_managed_target_normalizes_url_and_access_token() -> None:
    settings = Settings.model_validate(
        {
            "mcp": {
                "servers": {
                    "stripe": {
                        "target": "https://mcp.stripe.com",
                        "management": "provider",
                        "access_token": "Bearer token-123",
                    }
                }
            }
        }
    )

    assert settings.mcp is not None
    stripe = settings.mcp.servers["stripe"]
    assert stripe.management == "provider"
    assert stripe.url == "https://mcp.stripe.com/mcp"
    assert stripe.access_token == "token-123"
    assert stripe.headers is None


def test_provider_managed_direct_url_normalizes_url_and_access_token() -> None:
    settings = Settings.model_validate(
        {
            "mcp": {
                "servers": {
                    "demo": {
                        "url": "https://demo.hf.space",
                        "management": "provider",
                        "access_token": "Bearer token-123",
                    }
                }
            }
        }
    )

    assert settings.mcp is not None
    demo = settings.mcp.servers["demo"]
    assert demo.management == "provider"
    assert demo.url == "https://demo.hf.space/mcp"
    assert demo.access_token == "token-123"
    assert demo.headers is None


def test_client_managed_access_token_synthesizes_authorization_header() -> None:
    settings = Settings.model_validate(
        {
            "mcp": {
                "servers": {
                    "demo": {
                        "url": "https://demo.hf.space",
                        "access_token": "Bearer secret-token",
                    }
                }
            }
        }
    )

    assert settings.mcp is not None
    demo = settings.mcp.servers["demo"]
    assert demo.url == "https://demo.hf.space/mcp"
    assert demo.access_token == "secret-token"
    assert demo.headers == {"Authorization": "Bearer secret-token"}


def test_target_shorthand_with_access_token_keeps_synthesized_authorization_header() -> None:
    settings = Settings.model_validate(
        {
            "mcp": {
                "servers": {
                    "demo": {
                        "target": "https://demo.hf.space",
                        "access_token": "Bearer secret-token",
                    }
                }
            }
        }
    )

    assert settings.mcp is not None
    demo = settings.mcp.servers["demo"]
    assert demo.url == "https://demo.hf.space/mcp"
    assert demo.access_token == "secret-token"
    assert demo.headers == {"Authorization": "Bearer secret-token"}


@pytest.mark.parametrize("url_field", ["target", "url"])
def test_access_token_conflicts_with_explicit_authorization_header(url_field: str) -> None:
    with pytest.raises(
        ValidationError, match=r"access_token cannot be combined with headers\.Authorization"
    ):
        MCPSettings.model_validate(
            {
                "servers": {
                    "demo": {
                        url_field: "https://example.com",
                        "access_token": "token-123",
                        "headers": {" Authorization ": "Bearer token-123"},
                    }
                }
            }
        )


def test_provider_managed_rejects_prompt_and_resource_settings() -> None:
    with pytest.raises(ValidationError) as exc_info:
        Settings.model_validate(
            {
                "mcp": {
                    "servers": {
                        "demo": {
                            "management": "provider",
                            "url": "https://example.com",
                            "headers": {"X-Test": "1"},
                        }
                    }
                }
            }
        )

    assert "Provider-managed MCP servers have unsupported settings" in str(exc_info.value)


def test_provider_managed_connector_requires_access_token() -> None:
    with pytest.raises(ValidationError) as exc_info:
        Settings.model_validate(
            {
                "mcp": {
                    "servers": {
                        "dropbox": {
                            "management": "provider",
                            "connector_id": "connector_dropbox",
                        }
                    }
                }
            }
        )

    assert "Provider-managed connectors require access_token" in str(exc_info.value)


def test_provider_managed_connector_rejects_explicit_transport() -> None:
    with pytest.raises(ValidationError) as exc_info:
        Settings.model_validate(
            {
                "mcp": {
                    "servers": {
                        "dropbox": {
                            "management": "provider",
                            "connector_id": "connector_dropbox",
                            "access_token": "token-123",
                            "transport": "http",
                        }
                    }
                }
            }
        )

    assert "Provider-managed MCP servers have unsupported settings: transport" in str(
        exc_info.value
    )


def test_provider_managed_connector_rejects_url_combo() -> None:
    with pytest.raises(ValidationError) as exc_info:
        Settings.model_validate(
            {
                "mcp": {
                    "servers": {
                        "dropbox": {
                            "management": "provider",
                            "url": "https://example.com",
                            "connector_id": "connector_dropbox",
                            "access_token": "token-123",
                        }
                    }
                }
            }
        )

    assert "exactly one of url or connector_id" in str(exc_info.value)


def test_provider_managed_connector_rejects_unknown_connector_id() -> None:
    with pytest.raises(ValidationError) as exc_info:
        Settings.model_validate(
            {
                "mcp": {
                    "servers": {
                        "dropbox": {
                            "management": "provider",
                            "connector_id": "connector_not_real",
                            "access_token": "token-123",
                        }
                    }
                }
            }
        )

    assert "connector_id must be one of:" in str(exc_info.value)


def test_merged_mcp_server_uses_first_yaml_source_then_explicit_overrides(tmp_path) -> None:
    path = tmp_path / "fast-agent.yaml"
    path.write_text(
        """\
mcp:
  servers:
    first: &first {command: echo, args: [first]}
    second: &second {command: python, args: [second]}
    merged:
      <<: [*first, *second]
      args: [explicit]
""",
        encoding="utf-8",
    )

    settings = Settings.model_validate(load_yaml_mapping(path))
    assert settings.mcp is not None
    server = settings.mcp.servers["merged"]
    assert server.command == "echo"
    assert server.args == ["explicit"]


def test_load_yaml_mapping_resolves_provider_access_token_env(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path,
) -> None:
    monkeypatch.setenv("STRIPE_TOKEN", "secret-from-env")
    config_path = tmp_path / "fastagent.config.yaml"
    config_path.write_text(
        "\n".join(
            [
                "mcp:",
                "  servers:",
                "    stripe:",
                "      management: provider",
                "      url: https://mcp.stripe.com",
                "      access_token: ${STRIPE_TOKEN}",
            ]
        ),
        encoding="utf-8",
    )

    payload = load_yaml_mapping(config_path)
    settings = Settings.model_validate(payload)

    assert settings.mcp is not None
    assert settings.mcp.servers["stripe"].access_token == "secret-from-env"
