"""Tests for Client ID Metadata Document (CIMD) support."""

import socket
import threading
import urllib.request
from collections.abc import Awaitable, Callable, Mapping
from typing import Any, Literal, TypeAlias, cast

import pytest
from mcp.client.auth import AuthorizationCodeResult, OAuthFlowError
from pydantic import ValidationError

from fast_agent.config import MCPServerAuthSettings, MCPServerSettings
from fast_agent.core.keyring_utils import KeyringStatus
from fast_agent.mcp.oauth_client import (
    OAuthFlowCancelledError,
    _CallbackServer,
    _print_authorization_link,
    _read_callback_url_with_abort,
    build_oauth_provider,
)

AsyncCallbackHandler: TypeAlias = Callable[[], Awaitable[AuthorizationCodeResult]]


def _callback_handler(captured_kwargs: Mapping[str, object]) -> AsyncCallbackHandler:
    """Return the async callback handler captured from OAuthClientProvider kwargs."""
    callback_handler = captured_kwargs.get("callback_handler")
    assert callable(callback_handler)
    return cast("AsyncCallbackHandler", callback_handler)


def _capture_provider_kwargs(monkeypatch: pytest.MonkeyPatch) -> dict[str, object]:
    """Replace OAuthClientProvider and return the kwargs it gets constructed with."""
    captured_kwargs: dict[str, object] = {}

    class MockOAuthClientProvider:
        def __init__(self, **kwargs):
            captured_kwargs.update(kwargs)

    monkeypatch.setattr("fast_agent.mcp.oauth_client.OAuthClientProvider", MockOAuthClientProvider)
    return captured_kwargs


def _http_config(**kwargs) -> MCPServerSettings:
    return MCPServerSettings(name="test", transport="http", url="https://example.com/mcp", **kwargs)


def _redirect_uris(captured_kwargs: Mapping[str, object]) -> list[str]:
    client_metadata = captured_kwargs.get("client_metadata")
    assert client_metadata is not None
    return [str(uri) for uri in cast("Any", client_metadata).redirect_uris]


class TestCIMDConfigValidation:
    """Test CIMD URL validation in MCPServerAuthSettings."""

    @pytest.mark.parametrize(
        "url",
        ["https://example.com/client.json", "https://example.com/oauth/client-metadata.json"],
    )
    def test_valid_cimd_url(self, url: str):
        """HTTPS URLs with a non-root path are accepted."""
        assert MCPServerAuthSettings(client_metadata_url=url).client_metadata_url == url

    @pytest.mark.parametrize(
        ("url", "message"),
        [
            ("http://example.com/client.json", "client_metadata_url must use HTTPS scheme"),
            ("https://example.com/", "client_metadata_url must have a non-root pathname"),
            ("https://example.com", "client_metadata_url must have a non-root pathname"),
        ],
        ids=["rejects-http", "rejects-root-path", "rejects-no-path"],
    )
    def test_invalid_cimd_url(self, url: str, message: str):
        with pytest.raises(ValidationError) as exc_info:
            MCPServerAuthSettings(client_metadata_url=url)
        assert message in str(exc_info.value)

    def test_cimd_url_none_by_default(self):
        """client_metadata_url should be None by default."""
        auth = MCPServerAuthSettings()
        assert auth.client_metadata_url is None


class TestCIMDOAuthProvider:
    """Test that CIMD URL is passed to OAuthClientProvider."""

    @pytest.mark.parametrize(
        ("transport", "url"),
        [("http", "https://example.com/mcp"), ("sse", "https://example.com/sse")],
    )
    def test_build_oauth_provider_with_cimd_url(
        self, monkeypatch, transport: Literal["http", "sse"], url: str
    ):
        """build_oauth_provider should pass client_metadata_url to OAuthClientProvider."""
        captured_kwargs = _capture_provider_kwargs(monkeypatch)
        auth = MCPServerAuthSettings(client_metadata_url="https://example.com/client.json")

        build_oauth_provider(
            MCPServerSettings(name="test", transport=transport, url=url, auth=auth)
        )

        assert captured_kwargs.get("client_metadata_url") == "https://example.com/client.json"

    def test_build_oauth_provider_without_cimd_url(self, monkeypatch):
        """build_oauth_provider should use the default CIMD URL when not configured."""
        captured_kwargs = _capture_provider_kwargs(monkeypatch)

        build_oauth_provider(_http_config())

        assert (
            captured_kwargs.get("client_metadata_url")
            == "https://fast-agent.ai/oauth/client-v3.json"
        )

    def test_build_oauth_provider_includes_logo_uri_in_client_metadata(self, monkeypatch):
        """build_oauth_provider should include logo_uri in generated client metadata."""
        captured_kwargs = {}

        class MockOAuthClientProvider:
            def __init__(self, **kwargs):
                captured_kwargs.update(kwargs)

        monkeypatch.setattr(
            "fast_agent.mcp.oauth_client.OAuthClientProvider",
            MockOAuthClientProvider,
        )

        config = MCPServerSettings(
            name="test",
            transport="http",
            url="https://example.com/mcp",
        )

        build_oauth_provider(config)

        client_metadata = captured_kwargs.get("client_metadata")
        assert client_metadata is not None
        assert str(client_metadata.logo_uri) == "https://fast-agent.ai/logo.png"

    @pytest.mark.parametrize("env_value", ["", "   "])
    def test_build_oauth_provider_can_disable_default_cimd_with_env(self, monkeypatch, env_value):
        """Setting FAST_AGENT_OAUTH_CLIENT_METADATA_URL to empty should disable default CIMD."""
        captured_kwargs = _capture_provider_kwargs(monkeypatch)
        monkeypatch.setenv("FAST_AGENT_OAUTH_CLIENT_METADATA_URL", env_value)

        build_oauth_provider(_http_config())

        assert captured_kwargs.get("client_metadata_url") is None

    @pytest.mark.parametrize(
        "config",
        [
            MCPServerSettings(
                name="test",
                transport="stdio",
                command="echo",
                auth=MCPServerAuthSettings(client_metadata_url="https://example.com/client.json"),
            ),
            MCPServerSettings(
                name="test",
                transport="http",
                url="https://example.com/mcp",
                auth=MCPServerAuthSettings(
                    oauth=False, client_metadata_url="https://example.com/client.json"
                ),
            ),
        ],
        ids=["stdio-transport", "oauth-disabled"],
    )
    def test_build_oauth_provider_ignores_cimd_without_oauth(self, config: MCPServerSettings):
        """build_oauth_provider returns None when the server does not use OAuth."""
        assert build_oauth_provider(config) is None

    def test_build_oauth_provider_uses_loopback_ip(self, monkeypatch):
        """build_oauth_provider should use 127.0.0.1 (loopback IP) for RFC 8252 compliance."""
        captured_kwargs = _capture_provider_kwargs(monkeypatch)

        build_oauth_provider(_http_config())

        # Check that redirect_uris use 127.0.0.1 instead of localhost
        redirect_uris = _redirect_uris(captured_kwargs)
        assert all("127.0.0.1" in uri for uri in redirect_uris)
        assert not any("localhost" in uri for uri in redirect_uris)

    def test_build_oauth_provider_registers_fallback_ports(self, monkeypatch):
        """build_oauth_provider should register multiple ports for fallback support."""
        captured_kwargs = _capture_provider_kwargs(monkeypatch)

        build_oauth_provider(_http_config())

        redirect_uris = _redirect_uris(captured_kwargs)
        # Should have multiple redirect URIs for port fallback
        assert len(redirect_uris) >= 3
        # Should include default port 3030
        assert any(":3030/" in uri for uri in redirect_uris)

    def test_build_oauth_provider_uses_selected_primary_redirect_port(self, monkeypatch):
        """Primary redirect URI should use the pre-selected callback port."""
        captured_kwargs = _capture_provider_kwargs(monkeypatch)
        monkeypatch.setattr(
            "fast_agent.mcp.oauth_client._select_preferred_redirect_port",
            lambda _preferred: 31337,
        )

        build_oauth_provider(_http_config())

        redirect_uris = _redirect_uris(captured_kwargs)
        assert redirect_uris[0].startswith("http://127.0.0.1:31337/")


class TestCallbackServerPortFallback:
    """Test RFC 8252 compliant port fallback in _CallbackServer."""

    def test_callback_server_uses_loopback_ip(self):
        """_CallbackServer binds an ephemeral port on 127.0.0.1 (RFC 8252)."""
        server = _CallbackServer(port=0, path="/callback")  # Use ephemeral port
        try:
            server.start()
            # The server is bound to 127.0.0.1
            assert server._server is not None
            assert server._server.server_address[0] == "127.0.0.1"
            assert server._server.server_address[1] > 0
        finally:
            server.stop()

    def test_callback_server_get_redirect_uri(self):
        """get_redirect_uri should return the actual bound port."""
        server = _CallbackServer(port=0, path="/callback")
        try:
            server.start()
            redirect_uri = server.get_redirect_uri()
            assert redirect_uri.startswith("http://127.0.0.1:")
            assert redirect_uri.endswith("/callback")
            assert server._server is not None
            assert f":{server._server.server_address[1]}/" in redirect_uri
        finally:
            server.stop()

    def test_callback_server_port_fallback(self):
        """_CallbackServer should fall back to next port if preferred is in use."""
        # Occupy the preferred port
        blocker = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        blocker.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            blocker.bind(("127.0.0.1", 13030))  # Use unusual port to avoid conflicts
            blocker.listen(1)

            # Try to start server on blocked port
            server = _CallbackServer(port=13030, path="/callback")
            try:
                server.start()
                # Should have fallen back to a different port
                assert server._server is not None
                assert server._server.server_address[1] != 13030
            finally:
                server.stop()
        finally:
            blocker.close()

    def test_callback_server_get_redirect_uri_before_start_raises(self):
        """get_redirect_uri should raise if called before start()."""
        server = _CallbackServer(port=3030, path="/callback")
        with pytest.raises(RuntimeError, match="Server not started"):
            server.get_redirect_uri()

    def test_callback_server_preserves_authorization_response_issuer(self) -> None:
        server = _CallbackServer(port=0, path="/callback")
        try:
            server.start()
            callback_url = (
                f"{server.get_redirect_uri()}?code=abc&state=xyz&iss=https%3A%2F%2Fissuer.example"
            )
            with urllib.request.urlopen(callback_url) as response:
                assert response.status == 200

            assert server.wait(timeout_seconds=1) == AuthorizationCodeResult(
                code="abc",
                state="xyz",
                iss="https://issuer.example",
            )
        finally:
            server.stop()


def test_callback_server_wait_respects_abort_event() -> None:
    server = _CallbackServer(port=0, path="/callback")
    abort_event = threading.Event()
    abort_event.set()

    with pytest.raises(OAuthFlowCancelledError):
        server.wait(timeout_seconds=300, abort_event=abort_event)


@pytest.mark.asyncio
async def test_print_authorization_link_falls_back_when_console_write_blocks(monkeypatch) -> None:
    fallback_lines: list[str] = []

    def _blocked_print(*_args, **_kwargs) -> None:
        raise BlockingIOError(11, "would block")

    def _capture_stderr(text: str) -> None:
        fallback_lines.append(text)

    monkeypatch.setattr("fast_agent.mcp.oauth_client.console.ensure_blocking_console", lambda: None)
    monkeypatch.setattr("fast_agent.mcp.oauth_client.console.console.print", _blocked_print)
    monkeypatch.setattr("fast_agent.mcp.oauth_client._safe_stderr_write", _capture_stderr)

    await _print_authorization_link("https://example.com/oauth")

    assert any("Open this link to authorize" in line for line in fallback_lines)
    assert any("https://example.com/oauth" in line for line in fallback_lines)


@pytest.mark.asyncio
async def test_print_authorization_link_prints_keyring_warning_literally(monkeypatch) -> None:
    printed: list[tuple[object, str | None]] = []

    def _capture_print(message: object, **kwargs: object) -> None:
        fallback = kwargs.get("fallback")
        assert fallback is None or isinstance(fallback, str)
        printed.append((message, fallback))

    monkeypatch.setattr("fast_agent.mcp.oauth_client._safe_console_print", _capture_print)
    monkeypatch.setattr(
        "fast_agent.core.keyring_utils.get_keyring_status",
        lambda: KeyringStatus(name="[mock] backend", available=True, writable=False),
    )

    await _print_authorization_link("https://example.com/oauth", warn_if_no_keyring=True)

    warning, fallback = printed[-1]
    assert getattr(warning, "plain", warning) == (
        "Warning: Keyring backend '[mock] backend' not writable — tokens will not be persisted."
    )
    assert fallback == (
        "Warning: Keyring backend '[mock] backend' not writable — tokens will not be persisted."
    )


def test_read_callback_url_with_abort_event() -> None:
    abort_event = threading.Event()
    abort_event.set()

    with pytest.raises(OAuthFlowCancelledError):
        _read_callback_url_with_abort("Callback URL:", abort_event)


@pytest.mark.asyncio
async def test_callback_handler_does_not_fallback_to_paste_flow_on_cancel(monkeypatch) -> None:
    captured_kwargs = _capture_provider_kwargs(monkeypatch)

    config = _http_config()
    provider = build_oauth_provider(config)
    assert provider is not None

    monkeypatch.setattr("fast_agent.mcp.oauth_client._safe_console_print", lambda *_, **__: None)
    monkeypatch.setattr("fast_agent.mcp.oauth_client._safe_stderr_write", lambda *_: None)

    monkeypatch.setattr("fast_agent.mcp.oauth_client._CallbackServer.start", lambda _self: None)
    monkeypatch.setattr("fast_agent.mcp.oauth_client._CallbackServer.stop", lambda _self: None)

    def _cancel_wait(*_args, **_kwargs):
        raise OAuthFlowCancelledError("cancelled")

    monkeypatch.setattr("fast_agent.mcp.oauth_client._CallbackServer.wait", _cancel_wait)

    def _unexpected_paste_flow(*_args, **_kwargs):
        raise AssertionError("paste fallback should not run on cancellation")

    monkeypatch.setattr(
        "fast_agent.mcp.oauth_client._read_callback_url_with_abort",
        _unexpected_paste_flow,
    )

    callback_handler = _callback_handler(captured_kwargs)

    with pytest.raises(OAuthFlowCancelledError):
        await callback_handler()


@pytest.mark.asyncio
async def test_callback_handler_disables_paste_fallback_when_configured(monkeypatch) -> None:
    captured_kwargs = _capture_provider_kwargs(monkeypatch)

    config = _http_config()
    provider = build_oauth_provider(config, allow_paste_fallback=False)
    assert provider is not None

    monkeypatch.setattr(
        "fast_agent.mcp.oauth_client._CallbackServer.start",
        lambda _self: (_ for _ in ()).throw(RuntimeError("bind failed")),
    )
    monkeypatch.setattr("fast_agent.mcp.oauth_client._safe_console_print", lambda *_, **__: None)
    monkeypatch.setattr("fast_agent.mcp.oauth_client._safe_stderr_write", lambda *_: None)

    called = {"paste": False}

    def _unexpected_paste(*_args, **_kwargs):
        called["paste"] = True
        return ""

    monkeypatch.setattr(
        "fast_agent.mcp.oauth_client._read_callback_url_with_abort",
        _unexpected_paste,
    )

    callback_handler = _callback_handler(captured_kwargs)

    with pytest.raises(OAuthFlowError, match="paste fallback is disabled"):
        await callback_handler()

    assert called["paste"] is False
