from __future__ import annotations

import json
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, ClassVar, cast

import httpx
import httpx2
import pytest
from acp.exceptions import RequestError
from google.genai.errors import ClientError as GoogleClientError
from openai import AuthenticationError, RateLimitError

from fast_agent.acp.server.agent_acp_server import AgentACPServer
from fast_agent.acp.server.provider_auth import (
    auth_required,
    provider_prompt_error,
    provider_request_failed,
)
from fast_agent.config.settings import Settings
from fast_agent.context import Context
from fast_agent.core.exceptions import ProviderCredentialRejectedError, ProviderKeyError
from fast_agent.core.fastagent import AgentInstance
from fast_agent.llm.provider.openai import codex_oauth
from fast_agent.llm.provider.openai.codex_responses import CodexResponsesLLM
from fast_agent.llm.provider.openai.llm_huggingface import HuggingFaceLLM
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider.openai.responses_websocket import ResponsesWebSocketError
from fast_agent.llm.provider_types import Provider

if TYPE_CHECKING:
    from pathlib import Path

    from acp import Client as ACPClient

    from fast_agent.interfaces import AgentProtocol


def test_provider_failure_without_status_includes_safe_client_guidance() -> None:
    error = provider_request_failed(None)
    assert isinstance(error.data, dict)
    assert "model doctor" in error.data["details"]
    assert "statusCode" not in error.data


class _Agent:
    instruction = ""
    acp_commands: ClassVar[dict[str, object]] = {}

    def __init__(self) -> None:
        self.config = SimpleNamespace(default=False, model=None)


class _AuthAgent(_Agent):
    class _Llm:
        provider = Provider.OPENAI

    llm = _Llm()


class _App:
    no_home_mode = False

    def _agent(self, _name: str):
        return _Agent()

    def agent_names(self):
        return ["main"]

    async def list_prompts(self, namespace: str | None, agent_name: str | None = None):
        del namespace, agent_name
        return {}


def _build_server(agent: AgentProtocol | None = None) -> AgentACPServer:
    active_agent = agent or cast("AgentProtocol", _Agent())
    app = _App()
    instance = AgentInstance(
        app=cast("Any", app),
        agents={"main": active_agent},
        registry_version=0,
    )

    async def create_instance() -> AgentInstance:
        return instance

    async def dispose_instance(_instance: AgentInstance) -> None:
        return None

    return AgentACPServer(
        bootstrap_instance=instance,
        create_instance=create_instance,
        dispose_instance=dispose_instance,
        server_name="test",
        permissions_enabled=False,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("method", ["authenticate", "auth_status"])
async def test_auth_methods_require_initialization(method: str) -> None:
    server = _build_server()

    kwargs = {"method_id": "fast-agent-ai-secrets"} if method == "authenticate" else {}
    with pytest.raises(RequestError) as exc_info:
        await getattr(server, method)(**kwargs)

    assert exc_info.value.code == -32600


@pytest.mark.asyncio
async def test_authenticate_does_not_acknowledge_external_setup() -> None:
    server = _build_server(cast("AgentProtocol", _AuthAgent()))
    init = await server.initialize(protocol_version=1)

    assert init.auth_methods == []
    with pytest.raises(RequestError) as exc_info:
        await server.authenticate(method_id="fast-agent-ai-secrets")

    assert exc_info.value.code == -32602


def test_provider_auth_error_prefers_outer_http_status() -> None:
    request = httpx2.Request("POST", "https://example.invalid/v1")
    outer = RateLimitError(
        "outer private message", response=httpx2.Response(429, request=request), body={}
    )
    outer.__cause__ = AuthenticationError(
        "earlier private message", response=httpx2.Response(401, request=request), body={}
    )

    assert provider_prompt_error(outer) == (429, False)


@pytest.mark.asyncio
async def test_hf_implicit_credentials_are_unknown_without_discovery(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("FAST_AGENT_SERVE_OAUTH", raising=False)
    llm = HuggingFaceLLM(context=Context(config=Settings.model_construct()))

    def network_check_not_allowed(*args, **kwargs):
        pytest.fail("auth/status must not ask a provider or Hub auth to validate")

    monkeypatch.setattr(llm, "validate_provider_credentials", network_check_not_allowed)
    monkeypatch.setattr(
        "fast_agent.llm.provider_key_manager.get_huggingface_hub_token", network_check_not_allowed
    )
    agent = cast("AgentProtocol", SimpleNamespace(config=SimpleNamespace(default=True), llm=llm))
    server = _build_server(agent)
    await server.initialize(protocol_version=1)

    assert (await server.auth_status()).state == "unknown"


@pytest.mark.asyncio
async def test_auth_failure_survives_optional_store_and_notification_failures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("CODEX_API_KEY", raising=False)
    llm = CodexResponsesLLM(context=Context(config=Settings.model_construct()), transport="sse")
    agent = cast("AgentProtocol", SimpleNamespace(config=SimpleNamespace(default=True), llm=llm))
    server = _build_server(agent)
    await server.initialize(protocol_version=1)

    def unavailable_store():
        raise RuntimeError("private keyring diagnostic")

    async def unavailable_client(**kwargs):
        raise ConnectionError("private disconnect diagnostic")

    monkeypatch.setattr(
        "fast_agent.llm.provider.openai.codex_oauth.load_codex_tokens", unavailable_store
    )
    server._connection = cast("ACPClient", SimpleNamespace(auth_status_update=unavailable_client))
    assert (await server.auth_status()).state == "unknown"

    other_agent = SimpleNamespace(llm=SimpleNamespace(provider=Provider.OPENAI, model_name="other"))
    await server._provider_auth_required("secondary", other_agent, rejected=True)
    assert (await server.auth_status()).state == "unknown"

    error = await server._provider_auth_required("main", agent, rejected=True)
    assert error.code == -32000
    assert "uvx fast-agent-acp auth provider login codex" in str(error)
    assert "private" not in str(error)
    assert (await server.auth_status()).state == "unauthenticated"


@pytest.mark.asyncio
@pytest.mark.parametrize("via_websocket", [False, True], ids=["refresh", "ws-refresh"])
@pytest.mark.parametrize(
    ("status", "error_body", "needs_login"),
    [
        (400, {"error": "invalid_grant"}, True),
        (400, {"error": {"code": "invalid_grant"}}, True),
        (400, {"error": "invalid_request"}, False),
        (401, {"error": "unauthorized"}, True),
        (429, {"error": "invalid_grant"}, False),
        (503, {"error": "unavailable"}, False),
        (None, None, False),
    ],
    ids=["invalid-grant", "nested-invalid-grant", "other-400", "401", "429", "503", "connect"],
)
async def test_codex_refresh_only_requires_login_for_confirmed_rejection(
    monkeypatch: pytest.MonkeyPatch,
    via_websocket: bool,
    status: int | None,
    error_body: dict[str, object] | None,
    needs_login: bool,
) -> None:
    marker = "private-refresh-error-marker"
    requests = 0
    connections = 0

    def mock_response(request: httpx.Request) -> httpx.Response:
        nonlocal requests
        requests += 1
        if status is None:
            raise httpx.ConnectError(marker, request=request)
        return httpx.Response(status, json={**(error_body or {}), "error_description": marker})

    client = httpx.Client(transport=httpx.MockTransport(mock_response))
    monkeypatch.setattr(codex_oauth.httpx, "Client", lambda **_kwargs: client)

    def refresh(*, force_refresh: bool) -> str:
        assert force_refresh
        return codex_oauth.refresh_codex_tokens("synthetic-refresh-token").access_token

    async def rejected_connection(*args: object, **kwargs: object) -> None:
        nonlocal connections
        connections += 1
        raise ResponsesWebSocketError("synthetic WS rejection", status=401)

    monkeypatch.setattr(codex_oauth, "get_codex_access_token", refresh)
    monkeypatch.setattr(ResponsesLLM, "_create_websocket_connection", rejected_connection)
    llm = CodexResponsesLLM(context=Context(config=Settings.model_construct()), transport="sse")

    with pytest.raises(ProviderKeyError) as raised:
        if via_websocket:
            await llm._create_websocket_connection("wss://example.invalid", {}, None)
        else:
            refresh(force_refresh=True)

    assert requests == 1
    assert connections == int(via_websocket)
    assert isinstance(raised.value, ProviderCredentialRejectedError) == needs_login
    assert provider_prompt_error(raised.value) == (status, needs_login)
    assert marker not in str(raised.value)


@pytest.mark.parametrize(
    ("status", "reason", "needs_login"),
    [(400, "API_KEY_INVALID", True), (400, "OTHER_REASON", False), (429, "API_KEY_INVALID", False)],
)
def test_google_bad_request_is_auth_only_with_typed_invalid_key(
    status: int, reason: str, needs_login: bool
) -> None:
    error = GoogleClientError(
        status,
        {
            "error": {
                "message": "The API key is invalid",
                "details": [
                    {"@type": "type.googleapis.com/google.rpc.ErrorInfo", "reason": reason}
                ],
            },
        },
    )

    assert provider_prompt_error(error) == (status, needs_login)


def test_codex_cli_precedence_has_an_actionable_login_hint(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    cli_auth = tmp_path / "codex-cli" / "auth.json"
    cli_auth.parent.mkdir()
    cli_auth.write_text(
        json.dumps(
            {"tokens": {"access_token": "private-cli-token", "refresh_token": "private-refresh"}}
        )
    )
    monkeypatch.setenv("CODEX_AUTH_JSON_PATH", str(cli_auth))
    monkeypatch.delenv("FAST_AGENT_AUTH_FILE", raising=False)
    monkeypatch.delenv("CODEX_API_KEY", raising=False)

    def no_store_lookup(*args: object, **kwargs: object) -> None:
        pytest.fail("An unexpired Codex CLI credential should not consult the fast-agent store")

    monkeypatch.setattr(codex_oauth, "load_oauth_credential", no_store_lookup)
    assert codex_oauth.get_codex_token_status()["source"] == "auth.json"
    llm = CodexResponsesLLM(context=Context(config=Settings.model_construct()), transport="sse")

    error = auth_required(SimpleNamespace(llm=llm), rejected=True)

    assert error.code == -32000
    assert "run ‘codex login’ for that profile" in str(error)
    assert "CLI sign-in takes precedence" in str(error)
    assert "Restart" in str(error)
    assert "private-" not in str(error)
    assert str(cli_auth) not in str(error)
