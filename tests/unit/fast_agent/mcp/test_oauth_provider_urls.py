from typing import TYPE_CHECKING
from urllib.parse import urlencode

import httpx2 as httpx
import pytest
from mcp.client.auth import OAuthFlowError, OAuthRegistrationError
from mcp.shared.auth import OAuthClientInformationFull, OAuthToken, ProtectedResourceMetadata
from pydantic import AnyHttpUrl

from fast_agent.config import MCPServerAuthSettings, MCPServerSettings
from fast_agent.core.exceptions import walk_exception_chain
from fast_agent.mcp import oauth_client
from fast_agent.mcp.oauth_client import build_oauth_provider, compute_server_identity
from fast_agent.mcp.oauth_prompt import OAuthCallbackPromptRequest, use_live_oauth_callback_prompt

if TYPE_CHECKING:
    from fast_agent.core.logging.events import Event


def test_server_identity_canonicalizes_host_case_and_default_ports() -> None:
    lower = MCPServerSettings(
        name="lower",
        transport="http",
        url="https://example.com/api/mcp",
    )
    upper = MCPServerSettings(
        name="upper",
        transport="http",
        url="HTTPS://EXAMPLE.COM/api/mcp",
    )
    default_port = MCPServerSettings(
        name="port",
        transport="http",
        url="https://example.com:443/api/mcp",
    )

    assert {
        compute_server_identity(lower),
        compute_server_identity(upper),
        compute_server_identity(default_port),
    } == {"https://example.com/api"}


@pytest.mark.asyncio
async def test_build_oauth_provider_preserves_http_endpoint_for_resource_validation() -> None:
    config = MCPServerSettings(
        name="test",
        transport="http",
        url="https://example.com/api/mcp?login#fragment",
        auth=MCPServerAuthSettings(persist="memory"),
    )

    provider = build_oauth_provider(config, emit_console_output=False)

    assert provider is not None
    assert provider.context.server_url == "https://example.com/api/mcp"
    assert compute_server_identity(config) == "https://example.com/api"

    prm = ProtectedResourceMetadata(
        resource=AnyHttpUrl("https://example.com/api/mcp"),
        authorization_servers=[AnyHttpUrl("https://auth.example.com")],
    )
    await provider._validate_resource_match(prm)


@pytest.mark.asyncio
async def test_build_oauth_provider_preserves_sse_endpoint_for_resource_validation() -> None:
    config = MCPServerSettings(
        name="test",
        transport="sse",
        url="https://example.com/nested/sse/?login#fragment",
        auth=MCPServerAuthSettings(persist="memory"),
    )

    provider = build_oauth_provider(config, emit_console_output=False)

    assert provider is not None
    assert provider.context.server_url == "https://example.com/nested/sse"
    assert compute_server_identity(config) == "https://example.com/nested"

    prm = ProtectedResourceMetadata(
        resource=AnyHttpUrl("https://example.com/nested/sse"),
        authorization_servers=[AnyHttpUrl("https://auth.example.com")],
    )
    await provider._validate_resource_match(prm)


@pytest.mark.asyncio
async def test_build_oauth_provider_checks_endpoint_parent_and_root_prm_urls() -> None:
    config = MCPServerSettings(
        name="test",
        transport="http",
        url="https://example.com/api/mcp?login#fragment",
        auth=MCPServerAuthSettings(persist="memory"),
    )

    provider = build_oauth_provider(config, emit_console_output=False)

    assert provider is not None
    provider._initialized = True

    request = httpx.Request("GET", "https://example.com/api/mcp")
    flow = provider.async_auth_flow(request)

    first_request = await flow.__anext__()
    assert first_request is request

    endpoint_discovery_request = await flow.asend(httpx.Response(401, request=request))
    assert str(endpoint_discovery_request.url) == (
        "https://example.com/.well-known/oauth-protected-resource/api/mcp"
    )

    parent_discovery_request = await flow.asend(
        httpx.Response(404, request=endpoint_discovery_request)
    )
    assert str(parent_discovery_request.url) == (
        "https://example.com/.well-known/oauth-protected-resource/api"
    )

    root_discovery_request = await flow.asend(httpx.Response(404, request=parent_discovery_request))
    assert (
        str(root_discovery_request.url)
        == "https://example.com/.well-known/oauth-protected-resource"
    )

    await flow.aclose()


@pytest.mark.asyncio
async def test_oauth_registration_rejects_credentials_the_client_cannot_use() -> None:
    config = MCPServerSettings(
        name="test",
        transport="http",
        url="https://resource.example/api/mcp",
        auth=MCPServerAuthSettings(persist="memory", client_metadata_url=None),
    )
    provider = build_oauth_provider(config, emit_console_output=False)
    assert provider is not None
    provider._initialized = True
    assert config.url is not None

    request = httpx.Request("GET", config.url)
    flow = provider.async_auth_flow(request)
    assert await anext(flow) is request

    prm_request = await flow.asend(httpx.Response(401, request=request))
    metadata_request = await flow.asend(
        httpx.Response(
            200,
            request=prm_request,
            json={
                "resource": config.url,
                "authorization_servers": ["https://auth.example.com"],
                "scopes_supported": ["read"],
            },
        )
    )
    registration_request = await flow.asend(
        httpx.Response(
            200,
            request=metadata_request,
            json={
                "issuer": "https://auth.example.com",
                "authorization_endpoint": "https://auth.example.com/authorize",
                "token_endpoint": "https://auth.example.com/token",
                "registration_endpoint": "https://auth.example.com/register",
                "scopes_supported": ["read", "offline_access"],
            },
        )
    )
    assert provider.context.client_metadata.scope == "read offline_access"

    with pytest.raises(OAuthRegistrationError, match="private_key_jwt"):
        await flow.asend(
            httpx.Response(
                201,
                request=registration_request,
                json={
                    "client_id": "unusable-client",
                    "token_endpoint_auth_method": "private_key_jwt",
                },
            )
        )
    assert await provider.context.storage.get_client_info() is None


@pytest.mark.asyncio
async def test_oauth_metadata_issuer_must_match_protected_resource_metadata() -> None:
    config = MCPServerSettings(
        name="test",
        transport="http",
        url="https://resource.example/api/mcp",
        auth=MCPServerAuthSettings(persist="memory"),
    )
    provider = build_oauth_provider(config, emit_console_output=False)
    assert provider is not None
    provider._initialized = True
    assert config.url is not None

    request = httpx.Request("GET", config.url)
    flow = provider.async_auth_flow(request)
    assert await anext(flow) is request

    prm_request = await flow.asend(httpx.Response(401, request=request))
    metadata_request = await flow.asend(
        httpx.Response(
            200,
            request=prm_request,
            json={
                "resource": config.url,
                "authorization_servers": ["https://auth.example.com"],
            },
        )
    )

    with pytest.raises(OAuthFlowError, match="issuer mismatch"):
        await flow.asend(
            httpx.Response(
                200,
                request=metadata_request,
                json={
                    "issuer": "https://evil.example.com",
                    "authorization_endpoint": "https://evil.example.com/authorize",
                    "token_endpoint": "https://evil.example.com/token",
                },
            )
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("issuer", ["https://resource.example", "https://new-auth.example.com"])
async def test_legacy_oauth_discovery_discards_credentials_bound_to_another_issuer(
    issuer: str,
) -> None:
    config = MCPServerSettings(
        name="test",
        transport="http",
        url="https://resource.example/api/mcp",
        auth=MCPServerAuthSettings(persist="memory", client_metadata_url=None),
    )
    provider = build_oauth_provider(config, emit_console_output=False)
    assert provider is not None
    provider._initialized = True
    provider.context.client_info = OAuthClientInformationFull(
        client_id="old-client",
        issuer="https://old-auth.example.com",
    )
    assert config.url is not None

    request = httpx.Request("GET", config.url)
    flow = provider.async_auth_flow(request)
    assert await anext(flow) is request

    discovery_request = await flow.asend(httpx.Response(401, request=request))
    for _ in range(3):
        next_request = await flow.asend(httpx.Response(404, request=discovery_request))
        discovery_request = next_request

    metadata = httpx.Response(
        200,
        request=discovery_request,
        json={
            "issuer": issuer,
            "authorization_endpoint": f"{issuer}/authorize",
            "token_endpoint": f"{issuer}/token",
            "registration_endpoint": f"{issuer}/register",
        },
    )
    # Without protected-resource metadata the issuer must be the resource origin.
    if issuer == "https://resource.example":
        registration_request = await flow.asend(metadata)
        assert str(registration_request.url) == f"{issuer}/register"
    else:
        with pytest.raises(OAuthFlowError, match="issuer mismatch"):
            await flow.asend(metadata)
    assert provider.context.client_info is None
    await flow.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("bound_issuer", "bound_client_id", "refresh_status"),
    [
        ("https://auth.example", "client", 200),
        ("https://auth.example", "client", 400),
        ("https://other.example", "client", None),
        ("https://auth.example", "other", None),
        (None, None, None),
    ],
)
async def test_stored_refresh_requires_rediscovered_issuer_and_client(
    bound_issuer: str | None,
    bound_client_id: str | None,
    refresh_status: int | None,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    resource = "https://resource.example/mcp"
    issuer = "https://auth.example"
    provider = build_oauth_provider(
        MCPServerSettings(
            name="test",
            transport="http",
            url=resource,
            auth=MCPServerAuthSettings(persist="memory"),
        ),
        emit_console_output=False,
    )
    assert provider is not None
    await provider.context.storage.set_client_info(
        OAuthClientInformationFull(client_id="client", issuer=issuer)
    )
    await provider.context.storage.set_tokens(
        OAuthToken(
            access_token="expired",
            token_type="Bearer",
            refresh_token="stored-refresh",
            bound_issuer=bound_issuer,
            bound_client_id=bound_client_id,
        )
    )

    async def login() -> httpx.Request:
        if refresh_status == 400:
            return httpx.Request(
                "POST", f"{issuer}/token", data={"grant_type": "authorization_code"}
            )
        raise OAuthFlowError("interactive login required")

    monkeypatch.setattr(provider, "_perform_authorization", login)
    provider.context.token_expiry_time = 1
    request = httpx.Request("GET", resource)
    flow = provider.async_auth_flow(request)
    assert await anext(flow) is request
    discovery = await flow.asend(httpx.Response(401, request=request))
    metadata = await flow.asend(
        httpx.Response(
            200,
            request=discovery,
            json={"resource": resource, "authorization_servers": [issuer]},
        )
    )
    response = httpx.Response(
        200,
        request=metadata,
        json={
            "issuer": issuer,
            "authorization_endpoint": f"{issuer}/authorize",
            "token_endpoint": f"{issuer}/token",
        },
    )
    if refresh_status is None:
        with pytest.raises(OAuthFlowError, match="interactive login required"):
            await flow.asend(response)
        return
    refresh = await flow.asend(response)
    assert str(refresh.url) == f"{issuer}/token"
    assert b"refresh_token=stored-refresh" in refresh.content
    token_request = refresh
    if refresh_status == 400:
        token_request = await flow.asend(httpx.Response(400, request=refresh))
        assert b"grant_type=authorization_code" in token_request.content
    retried = await flow.asend(
        httpx.Response(
            200, request=token_request, json={"access_token": "new", "token_type": "Bearer"}
        )
    )
    assert retried.headers["authorization"] == "Bearer new"
    with pytest.raises(StopAsyncIteration):
        await flow.asend(httpx.Response(200, request=retried))

    # A transient store may not return the new credentials on a second read.
    async def no_tokens() -> None:
        return None

    monkeypatch.setattr(provider.context.storage, "get_tokens", no_tokens)
    next_flow = provider.async_auth_flow(httpx.Request("GET", resource))
    assert (await anext(next_flow)).headers["authorization"] == "Bearer new"
    await next_flow.aclose()


@pytest.mark.asyncio
async def test_oauth_metadata_url_is_sent_but_diagnostics_exclude_credentials(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAST_AGENT_TRACE_MCP_OAUTH", "1")
    monkeypatch.setattr(oauth_client, "_select_oauth_redirect_port", lambda port: port)
    diagnostics: list[Event] = []
    monkeypatch.setattr(oauth_client.logger, "_emit_event", diagnostics.append)

    provider = build_oauth_provider(
        MCPServerSettings(
            name="test",
            transport="http",
            url="https://resource.example/mcp",
            auth=MCPServerAuthSettings(persist="memory"),
        ),
        emit_console_output=False,
    )
    assert provider is not None
    metadata_url = "https://test:trace-userinfo@auth.example/prm?nonce=trace-query#trace-fragment"
    request = httpx.Request("GET", "https://resource.example/mcp")
    flow = provider.async_auth_flow(request)
    assert await anext(flow) is request
    discovery = await flow.asend(
        httpx.Response(
            401,
            headers={"WWW-Authenticate": f'Bearer resource_metadata="{metadata_url}"'},
            request=request,
        )
    )
    assert str(discovery.url) == metadata_url
    next_discovery = await flow.asend(httpx.Response(404, request=discovery))

    async def broken_metadata_response(_response: httpx.Response) -> None:
        raise RuntimeError(f"Metadata request failed for {metadata_url}")

    monkeypatch.setattr(
        oauth_client, "handle_protected_resource_response", broken_metadata_response
    )
    # The SDK exception still propagates to its caller, but isn't serialized into a log.
    with pytest.raises(RuntimeError, match="Metadata request failed"):
        await flow.asend(httpx.Response(500, request=next_discovery))

    stderr = capsys.readouterr().err
    assert "https://auth.example/prm" in stderr
    assert any(
        "Protected resource metadata discovery failed" in item.message for item in diagnostics
    )
    assert any(item.type == "error" for item in diagnostics)
    assert "https://auth.example/prm" in repr(diagnostics)
    for secret in ("trace-userinfo", "trace-query", "trace-fragment"):
        assert secret not in stderr
        assert secret not in repr(diagnostics)


@pytest.mark.asyncio
@pytest.mark.parametrize("prompt_raises", [False, True])
async def test_oauth_callback_errors_do_not_expose_sensitive_urls(
    prompt_raises: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    authorization_url = "https://auth.example/authorize?state=authorization-secret"
    callback_url = "http://127.0.0.1:3030/callback?code=callback-secret"
    diagnostics: list[Event] = []
    monkeypatch.setattr(oauth_client.logger, "_emit_event", diagnostics.append)

    async def unavailable(_context: oauth_client._OAuthCallbackContext) -> None:
        raise OSError(f"Callback listener failed for {callback_url}")

    monkeypatch.setattr(oauth_client, "_capture_local_oauth_callback", unavailable)
    errors: list[str] = []

    async def event_handler(event: oauth_client.OAuthEvent) -> None:
        if event.event_type == "oauth_error":
            assert event.message is not None
            errors.append(event.message)

    requests: list[OAuthCallbackPromptRequest] = []

    async def prompt(request: OAuthCallbackPromptRequest) -> str:
        requests.append(request)
        if prompt_raises:
            raise RuntimeError(f"Prompt failed for {authorization_url}")
        # Error descriptions are decoded query values and can contain other secrets.
        query = urlencode({"error": "access_denied", "error_description": callback_url})
        return f"http://127.0.0.1:3030/callback?{query}"

    context = oauth_client._OAuthCallbackContext(
        event_handler=event_handler,
        server_name="test",
        emit_console_output=False,
        abort_event=None,
        selected_redirect_port=3030,
        redirect_path="/callback",
        allow_paste_fallback=True,
        authorization_url=authorization_url,
    )
    expected_error = "Failed to read callback" if prompt_raises else "Invalid OAuth callback"
    with (
        use_live_oauth_callback_prompt(prompt),
        pytest.raises(RuntimeError, match=expected_error) as captured,
    ):
        await oauth_client._handle_oauth_callback(context)

    assert len(requests) == 1
    assert requests[0].authorization_url == authorization_url
    assert "callback-secret" not in requests[0].reason
    assert len(errors) == 2
    exception_text = "\n".join(str(error) for error in walk_exception_chain(captured.value))
    for secret in ("authorization-secret", "callback-secret"):
        assert secret not in exception_text
        assert secret not in repr(errors)
        assert secret not in repr(diagnostics)
