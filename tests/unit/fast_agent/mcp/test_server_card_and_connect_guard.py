"""MCP Server Card resolution, guarded attach, and deterministic connect hints."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx2
import pytest
from mcp.client.oauth import PreRegistrationRequiredError

from fast_agent.commands.context import CommandContext
from fast_agent.commands.handlers.mcp_runtime import handle_mcp_connect, handle_mcp_connect_settings
from fast_agent.config import MCPServerSettings, MCPSettings, Settings
from fast_agent.mcp.connect_targets import parse_connect_command_text
from fast_agent.mcp.mcp_aggregator import MCPAttachOptions, MCPAttachResult
from fast_agent.mcp.oauth_client import OAuthEvent
from fast_agent.mcp.runtime import McpRuntime
from fast_agent.mcp.server_card import (
    fetch_and_resolve_mcp_server_card,
    rebuild_edited_mcp_card_settings,
    resolve_direct_mcp_endpoint,
    resolve_mcp_server_card,
)
from fast_agent.mcp.server_lifecycle import ServerInventory, ServerLifecycle, StartupFailure
from fast_agent.net import (
    NetworkPolicyError,
    OutboundNetworkPolicy,
    SafeAsyncHTTPTransport,
    compute_sha256_digest,
)
from fast_agent.ui.command_payloads import McpConnectCommand
from fast_agent.ui.live.command_io import _handle_live_mcp_connect
from fast_agent.ui.prompt.parser import parse_special_input

V1 = "https://static.modelcontextprotocol.io/schemas/v1/server-card.schema.json"
DEFAULT = OutboundNetworkPolicy()
URL = "https://api.example.com/v1/stream"


def test_v1_prefers_http_and_falls_through_unusable_remotes():
    card = {
        "$schema": V1,
        "name": "example",
        "remotes": [
            {"type": "sse", "url": "https://example.com/events"},
            {"type": "streamable-http", "url": "https://example.com/{tenant}"},
            {
                "type": "streamable-http",
                "url": URL,
                "headers": [
                    {"name": "Authorization", "isRequired": True, "isSecret": True},
                ],
            },
            {
                "type": "streamable-http",
                "url": "https://api.example.com/{version}/stream",
                "variables": {"version": {"default": "v1"}},
                "headers": [
                    {"name": "X-Skip", "isSecret": True, "value": "secret"},
                    {
                        "name": "X-Version",
                        "value": "{prefix}-{version}",
                        "isRequired": True,
                        "variables": {"prefix": {"value": "test"}},
                    },
                ],
            },
        ],
    }
    resolved = resolve_mcp_server_card(card, policy=DEFAULT, definition_cache=False)
    assert resolved.server_name == "example"
    assert resolved.transport == "http"
    assert resolved.settings.headers == {"X-Version": "test-v1"}
    assert resolved.endpoint_url == resolved.settings.url == URL
    assert resolved.settings.preserve_url_path
    assert resolved.settings.disallow_private_networks
    assert not resolved.settings.definition_cache
    assert len(resolved.warnings) == 2
    assert MCPServerSettings(url=URL).url == URL + "/mcp"


@pytest.mark.parametrize("url", ["ftp://site.test/x", "https:///x", "https://:8080"])
def test_preserve_path_does_not_skip_url_validation(url):
    with pytest.raises(ValueError):
        MCPServerSettings(url=url, transport="http", preserve_url_path=True)


def test_selected_remote_group_never_falls_back_to_another_origin():
    others = [
        {"type": "streamable-http", "url": "https://other.example/{tenant}"},
        {"type": "streamable-http", "url": "https://other.example/mcp"},
    ]
    card = {"remotes": [*others, {"type": "sse", "url": URL}]}
    resolved = resolve_mcp_server_card(card, policy=DEFAULT, remote_urls=(URL,))
    assert resolved.endpoint_url == URL
    assert not resolved.warnings
    with pytest.raises(ValueError, match="selected remote"):
        resolve_mcp_server_card({"remotes": others}, policy=DEFAULT, remote_urls=(URL,))


def test_explicit_schema_and_required_headers_are_not_ignored():
    with pytest.raises(ValueError, match="remotes"):
        resolve_mcp_server_card({"$schema": V1, "url": URL}, policy=DEFAULT)
    with pytest.raises(ValueError, match="Unsupported"):
        resolve_mcp_server_card({"$schema": "unknown", "url": URL}, policy=DEFAULT)
    with pytest.raises(ValueError, match="requires header"):
        resolve_mcp_server_card(
            {
                "remotes": [
                    {
                        "type": "streamable-http",
                        "url": URL,
                        "headers": [{"name": "X-Key", "isRequired": True}],
                    },
                ]
            },
            policy=DEFAULT,
        )
    legacy = resolve_mcp_server_card({"url": URL}, policy=DEFAULT)
    assert legacy.endpoint_url == legacy.settings.url == URL
    sse = resolve_mcp_server_card(
        {
            "remotes": [
                {"type": "streamable-http", "url": "{unbound}"},
                {"type": "sse", "url": URL},
            ]
        },
        policy=DEFAULT,
    )
    assert sse.transport == sse.settings.transport == "sse"


@pytest.mark.asyncio
async def test_fetched_card_verifies_original_bytes(monkeypatch):
    data = b'{ "url": "https://site.test/custom" }'

    async def serve(self, request):
        return httpx2.Response(200, content=data)

    monkeypatch.setattr(SafeAsyncHTTPTransport, "handle_async_request", serve)
    resolved = await fetch_and_resolve_mcp_server_card(
        "https://site.test/card",
        policy=DEFAULT,
        expected_digest=compute_sha256_digest(data),
    )
    assert resolved.endpoint_url == "https://site.test/custom"
    with pytest.raises(ValueError, match="mismatch"):
        await fetch_and_resolve_mcp_server_card(
            "https://site.test/card",
            policy=DEFAULT,
            expected_digest=compute_sha256_digest(b"other"),
        )


def test_only_exact_private_exception_survives_attach_and_origin_edit():
    policy = OutboundNetworkPolicy(
        allowed_private_origins=frozenset({"https://10.0.0.1", "https://10.0.0.2"})
    )
    with pytest.raises(NetworkPolicyError):
        resolve_direct_mcp_endpoint("https://10.0.0.1:9999/path", policy=policy)
    card = resolve_mcp_server_card(
        {
            "remotes": [
                {
                    "type": "streamable-http",
                    "url": "https://10.0.0.1/path",
                    "headers": [{"name": "X-Key", "value": "key"}],
                },
            ]
        },
        policy=policy,
    )
    assert card.settings.allowed_private_origins == ["https://10.0.0.1"]
    assert card.settings.disallow_private_networks
    same = rebuild_edited_mcp_card_settings(card, "https://10.0.0.1:443/other", policy=policy)
    assert same.settings.headers == {"X-Key": "key"}
    changed = rebuild_edited_mcp_card_settings(card, "https://10.0.0.2/other", policy=policy)
    assert not changed.settings.headers
    assert changed.settings.allowed_private_origins == ["https://10.0.0.2"]
    assert changed.settings.disallow_private_networks
    with pytest.raises(NetworkPolicyError):
        rebuild_edited_mcp_card_settings(card, "https://169.254.169.254/", policy=policy)


def test_bare_domain_guard_and_executable_exceptions(monkeypatch):
    monkeypatch.setattr("shutil.which", lambda name: None)
    for target in ("huggingface.co", "mcp.example.com --name demo"):
        host = target.split()[0]
        with pytest.raises(ValueError) as failure:
            parse_connect_command_text(target)
        assert f"/connect https://{host}/mcp" in str(failure.value)
        assert f"/discover {host}" in str(failure.value)
    for command in ("my-server", "my_script.py", "./tool.com", "demo.js", "tool.exe"):
        assert parse_connect_command_text(command).target.mode == "stdio"
    monkeypatch.setattr("shutil.which", lambda name: "/bin/tool.com")
    assert parse_connect_command_text("tool.com").target.mode == "stdio"


def _context(**servers: MCPServerSettings) -> CommandContext:
    provider = Mock()
    provider._agent.return_value = object()
    return CommandContext(
        agent_provider=provider,
        current_agent_name="main",
        io=Mock(),
        settings=Settings(mcp=MCPSettings(servers=servers)),
    )


def _manager() -> Mock:
    manager = Mock(spec=McpRuntime)
    manager.attach.return_value = MCPAttachResult(
        server_name="example",
        transport="http",
        attached=True,
        already_attached=False,
        tools_added=["example.echo"],
        prompts_added=[],
        warnings=[],
    )
    manager.inventory.return_value = ServerInventory.from_names()
    return manager


@pytest.mark.asyncio
async def test_dotted_configured_name_has_priority():
    manager = _manager()
    ctx = _context(**{"site.example": MCPServerSettings(url=URL)})
    await handle_mcp_connect(
        ctx,
        manager=manager,
        agent_name="main",
        request=parse_connect_command_text("site.example", resolve_configured_name=True),
        resolve_configured_name=True,
    )
    assert manager.attach.await_args.args == ("main", "site.example")
    assert manager.attach.await_args.kwargs["config"] is None


@pytest.mark.asyncio
async def test_settings_first_attach_preserves_settings_progress_and_oauth():
    resolved = resolve_direct_mcp_endpoint(URL, server_name="example", policy=DEFAULT)
    manager = _manager()
    progress = AsyncMock()
    outcome = await handle_mcp_connect_settings(
        _context(),
        manager=manager,
        agent_name="main",
        server_name="example",
        server_config=resolved.settings,
        attach_options=MCPAttachOptions(startup_timeout_seconds=12.0),
        on_progress=progress,
    )
    kwargs = manager.attach.await_args.kwargs
    assert kwargs["config"] is resolved.settings
    assert kwargs["options"].startup_timeout_seconds == 12.0
    assert "example connected · 1 tool" in str(outcome.messages[0].text)
    await kwargs["options"].oauth_event_handler(
        OAuthEvent(
            event_type="authorization_url",
            server_name="example",
            url="https://auth.test/login",
        )
    )
    progress.assert_any_await("Open this link to authorize: https://auth.test/login")


@pytest.mark.asyncio
@pytest.mark.parametrize("previous", ["attached", "failed", None])
async def test_interactive_cancel_only_detaches_new_server(previous):
    manager = _manager()
    servers = ServerLifecycle([])
    if previous:
        servers.begin("example", MCPServerSettings())
        if previous == "failed":
            servers.fail("example", StartupFailure.from_error(ConnectionError("offline")))
        else:
            servers.attach("example")
    manager.inventory.return_value = servers.inventory(lambda key: "alias")
    manager.attach.side_effect = asyncio.CancelledError()
    command = parse_special_input(f"/connect {URL} --name example")
    assert isinstance(command, McpConnectCommand)
    outcome = await _handle_live_mcp_connect(
        command,
        context=_context(),
        prompt_provider=SimpleNamespace(mcp_runtime=manager),
        current_agent="main",
        store=None,
    )
    assert "cancelled" in outcome.messages[0].plain_text()
    assert manager.detach.await_count == (0 if previous else 1)


@pytest.mark.asyncio
async def test_interactive_cancel_uses_configured_key_not_inferred_command_name():
    manager = _manager()
    manager.inventory.return_value = ServerInventory.from_names(detached=["site.example"])
    manager.attach.side_effect = asyncio.CancelledError()
    command = parse_special_input("/connect site.example")
    assert isinstance(command, McpConnectCommand)
    await _handle_live_mcp_connect(
        command,
        context=_context(**{"site.example": MCPServerSettings(url=URL)}),
        prompt_provider=SimpleNamespace(mcp_runtime=manager),
        current_agent="main",
        store=None,
    )
    manager.detach.assert_awaited_once_with("main", "site.example")


@pytest.mark.asyncio
async def test_unavailable_inventory_does_not_prevent_direct_connect():
    manager = _manager()
    manager.inventory.side_effect = RuntimeError("cannot list")
    command = parse_special_input(f"/connect {URL} --name example")
    assert isinstance(command, McpConnectCommand)
    await _handle_live_mcp_connect(
        command,
        context=_context(),
        prompt_provider=SimpleNamespace(mcp_runtime=manager),
        current_agent="main",
        store=None,
    )
    manager.attach.assert_awaited_once()


@pytest.mark.asyncio
@pytest.mark.parametrize("error", ["HTTP 404", "HTTP 405", "Invalid Content-Type: text/html"])
async def test_root_site_connect_failures_suggest_discovery(error):
    manager = _manager()
    manager.attach.side_effect = RuntimeError(error)
    outcome = await handle_mcp_connect(
        _context(),
        manager=manager,
        agent_name="main",
        request=parse_connect_command_text("https://site.test/"),
    )
    assert "/discover https://site.test" in str(outcome.messages[0].text)


@pytest.mark.asyncio
async def test_root_oauth_registration_failure_keeps_auth_remediation():
    manager = _manager()
    manager.attach.side_effect = PreRegistrationRequiredError("Registration failed: HTTP 404")
    outcome = await handle_mcp_connect(
        _context(),
        manager=manager,
        agent_name="main",
        request=parse_connect_command_text("https://site.test/"),
    )
    message = str(outcome.messages[0].text)
    assert "CIMD" in message
    assert "/discover" not in message


@pytest.mark.parametrize("name", ["Host", "Content-Length", "transfer-encoding", "X-Bad\nName"])
def test_card_cannot_replace_transport_headers(name):
    remote = {
        "type": "streamable-http",
        "url": URL,
        "headers": [{"name": name, "value": "untrusted"}],
    }
    with pytest.raises(ValueError, match="header name"):
        resolve_mcp_server_card({"remotes": [remote]}, policy=DEFAULT)
