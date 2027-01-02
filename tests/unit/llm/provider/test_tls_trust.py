"""Exercise TLS policy against synthetic stores without using host trust."""

from __future__ import annotations

import asyncio
import os
import ssl
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import AsyncMock, Mock

import httpcore2
import httpx2
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec

from fast_agent.config import MCPServerSettings, Settings
from fast_agent.context import Context
from fast_agent.llm.provider.anthropic.llm_anthropic import AnthropicLLM
from fast_agent.llm.provider.anthropic.llm_anthropic_vertex import AnthropicVertexLLM
from fast_agent.llm.provider.copilot.broker import CopilotEndpoint
from fast_agent.llm.provider.copilot.chat_completions import CopilotChatCompletionsLLM
from fast_agent.llm.provider.copilot.messages import CopilotMessagesLLM
from fast_agent.llm.provider.copilot.responses import CopilotResponsesLLM
from fast_agent.llm.provider.openai.codex_responses import CodexResponsesLLM
from fast_agent.llm.provider.openai.llm_azure import AzureOpenAILLM
from fast_agent.llm.provider.openai.llm_deepseek import DeepSeekResponsesLLM
from fast_agent.llm.provider.openai.metaai_responses import MetaAIResponsesLLM
from fast_agent.llm.provider.openai.openresponses import OpenResponsesLLM
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider.openai.xai_responses import XAIResponsesLLM
from fast_agent.llm.provider.tls_errors import (
    ProviderTLSConfigurationError,
    ProviderTLSVerificationError,
)
from fast_agent.llm.provider.tls_trust import resolve_provider_tls
from fast_agent.mcp import client_gateway
from fast_agent.mcp.oauth_client import _oauth_http_client
from fast_agent.net import tls_trust

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Literal


@dataclass(frozen=True)
class Root:
    bundle: Path
    der: bytes
    server: ssl.SSLContext


def _root(tmp_path: Path, name: str) -> Root:
    key = ec.generate_private_key(ec.SECP256R1())
    subject = x509.Name([x509.NameAttribute(x509.NameOID.COMMON_NAME, name)])
    now = datetime.now(UTC)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(days=1))
        .not_valid_after(now + timedelta(days=1))
        .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
        .add_extension(
            x509.KeyUsage(True, False, False, False, False, True, True, False, False), True
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), False)
        .add_extension(x509.SubjectAlternativeName([x509.DNSName("localhost")]), False)
        .sign(key, hashes.SHA256())
    )
    bundle = tmp_path / f"{name}.pem"
    bundle.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    keyfile = tmp_path / f"{name}.key"
    keyfile.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    server = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    server.load_cert_chain(bundle, keyfile)
    return Root(bundle, cert.public_bytes(serialization.Encoding.DER), server)


def _handshake(client_context: ssl.SSLContext, server_context: ssl.SSLContext) -> None:
    """Verify a real handshake over memory BIOs without opening a socket."""
    client_in, client_out = ssl.MemoryBIO(), ssl.MemoryBIO()
    server_in, server_out = ssl.MemoryBIO(), ssl.MemoryBIO()
    client = client_context.wrap_bio(client_in, client_out, server_hostname="localhost")
    server = server_context.wrap_bio(server_in, server_out, server_side=True)
    for _ in range(10):
        completed = 0
        for peer, output, incoming in (
            (client, client_out, server_in),
            (server, server_out, client_in),
        ):
            try:
                peer.do_handshake()
                completed += 1
            except ssl.SSLWantReadError:
                pass
            incoming.write(output.read())
        if completed == 2:
            return
    pytest.fail("TLS handshake did not finish")


@dataclass(frozen=True)
class Stores:
    paths: tls_trust._SystemPaths
    private: Root
    packaged: Root


@pytest.fixture
def stores(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Stores:
    paths = tls_trust._SystemPaths(
        cafile=tmp_path / "compiled.pem",
        capath=tmp_path / "compiled-certs",
        distro_bundles=(tmp_path / "distro.pem",),
        additional_capaths=(tmp_path / "distro-certs",),
    )
    private = _root(tmp_path, "private-root")
    packaged = _root(tmp_path, "packaged-root")
    monkeypatch.setattr(tls_trust, "_system_paths", lambda: paths)
    monkeypatch.setattr(tls_trust, "platform", SimpleNamespace(system=lambda: "Linux"))
    monkeypatch.setattr(tls_trust.certifi, "where", lambda: str(packaged.bundle))
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    return Stores(paths, private, packaged)


def _install_hashed_ca(path: Path, root: Root) -> None:
    path.mkdir()
    # OpenSSL subject_hash for the fixture's fixed CN=private-root.
    (path / "4014abe4.0").symlink_to(root.bundle)


@pytest.mark.parametrize("location", ["compiled", "distro"])
def test_system_bundle_keeps_only_system_roots(stores: Stores, location: str) -> None:
    bundle = stores.paths.cafile if location == "compiled" else stores.paths.distro_bundles[0]
    if location == "distro":
        # A scaffold without hash entries does not shadow a usable distro bundle.
        stores.paths.capath.mkdir()
    bundle.write_bytes(stores.private.bundle.read_bytes())
    trust = resolve_provider_tls("auto")
    assert trust.source == "system" and not trust.fallback
    assert trust.context.verify_flags & ssl.VERIFY_X509_STRICT
    assert trust.context.verify_flags & ssl.VERIFY_X509_PARTIAL_CHAIN
    assert trust.context.get_ca_certs(binary_form=True) == [stores.private.der]
    _handshake(trust.context, stores.private.server)
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(trust.context, stores.packaged.server)


@pytest.mark.parametrize("location", ["compiled", "conventional"])
def test_hashed_only_system_store_is_loaded_lazily(stores: Stores, location: str) -> None:
    directory = (
        stores.paths.capath if location == "compiled" else stores.paths.additional_capaths[0]
    )
    _install_hashed_ca(directory, stores.private)

    trust = resolve_provider_tls("system")
    assert trust.source == "system" and not trust.fallback
    assert trust.context.get_ca_certs() == []
    _handshake(trust.context, stores.private.server)


def test_positive_absence_falls_back_only_under_auto(stores: Stores) -> None:
    before = os.environ.copy()
    trust = resolve_provider_tls("auto")
    assert trust.source == "certifi" and trust.fallback
    assert trust.context.verify_mode == ssl.CERT_REQUIRED
    assert trust.context.check_hostname
    assert trust.context.verify_flags & ssl.VERIFY_X509_STRICT
    assert trust.context.verify_flags & ssl.VERIFY_X509_PARTIAL_CHAIN
    assert trust.context.get_ca_certs(binary_form=True) == [stores.packaged.der]
    _handshake(trust.context, stores.packaged.server)
    assert not stores.paths.cafile.exists() and not stores.paths.capath.exists()
    assert os.environ == before
    with pytest.raises(ProviderTLSConfigurationError):
        resolve_provider_tls("system")


@pytest.mark.parametrize("layout", ["empty", "unhashed", "malformed", "dangling"])
def test_ambiguous_system_store_does_not_fall_back(stores: Stores, layout: str) -> None:
    paths = stores.paths
    if layout == "malformed":
        paths.cafile.write_text("not a CA bundle")
    elif layout == "dangling":
        paths.cafile.symlink_to(paths.cafile.with_suffix(".missing"))
    else:
        directory = paths.additional_capaths[0]
        directory.mkdir()
        if layout == "unhashed":
            (directory / "root.pem").write_bytes(stores.private.bundle.read_bytes())

    with pytest.raises(ProviderTLSConfigurationError):
        resolve_provider_tls("auto")


def test_dangling_ancestor_prevents_fallback(
    stores: Stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    directory = stores.paths.cafile.parent / "dangling-dir"
    directory.symlink_to(directory.with_suffix(".missing"), target_is_directory=True)
    paths = replace(stores.paths, distro_bundles=(directory / "bundle.pem",))
    monkeypatch.setattr(tls_trust, "_system_paths", lambda: paths)

    with pytest.raises(ProviderTLSConfigurationError):
        resolve_provider_tls("auto")


@pytest.mark.parametrize("entry", ["broken", "malformed", "uppercase", "nonzero"])
def test_unusable_hashed_store_cannot_be_bypassed(stores: Stores, entry: str) -> None:
    directory = stores.paths.capath
    directory.mkdir()
    stores.paths.distro_bundles[0].write_bytes(stores.packaged.bundle.read_bytes())
    if entry == "broken":
        (directory / "4014abe4.0").symlink_to(directory / "missing.pem")
    elif entry == "malformed":
        (directory / "4014abe4.0").write_text("not a CA certificate")
    else:
        name = "4014ABE4.0" if entry == "uppercase" else "4014abe4.1"
        (directory / name).symlink_to(stores.private.bundle)
    with pytest.raises(ProviderTLSConfigurationError):
        resolve_provider_tls("auto")


def test_certifi_explicitly_replaces_system_roots_and_policies_remain_isolated(
    stores: Stores,
) -> None:
    stores.paths.cafile.write_bytes(stores.private.bundle.read_bytes())
    with ThreadPoolExecutor(max_workers=2) as pool:
        public = pool.submit(resolve_provider_tls, "certifi")
        private = pool.submit(resolve_provider_tls, "system")
        packaged = public.result()
        system = private.result()

    assert packaged.source == "certifi" and not packaged.fallback
    assert packaged.context.get_ca_certs(binary_form=True) == [stores.packaged.der]
    assert system.context.get_ca_certs(binary_form=True) == [stores.private.der]
    assert packaged.context is not system.context


@pytest.mark.parametrize("policy", ["auto", "system", "certifi"])
def test_env_ca_file_beats_policy_and_ca_directory(
    stores: Stores, monkeypatch: pytest.MonkeyPatch, policy: Literal["auto", "system", "certifi"]
) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", str(stores.private.bundle))
    monkeypatch.setenv("SSL_CERT_DIR", "")
    trust = resolve_provider_tls(policy)
    assert trust.source == "env" and not trust.fallback
    assert (
        trust.context.verify_flags
        == ssl.create_default_context(cafile=stores.private.bundle).verify_flags
    )
    assert trust.context.get_ca_certs(binary_form=True) == [stores.private.der]


def test_env_ca_directory_path_list(stores: Stores, monkeypatch: pytest.MonkeyPatch) -> None:
    _install_hashed_ca(stores.paths.capath, stores.private)
    monkeypatch.setenv(
        "SSL_CERT_DIR",
        os.pathsep.join((str(stores.paths.additional_capaths[0]), str(stores.paths.capath))),
    )
    trust = resolve_provider_tls("certifi")
    assert trust.source == "env" and not trust.fallback
    assert (
        trust.context.verify_flags
        == ssl.create_default_context(cafile=stores.private.bundle).verify_flags
    )
    _handshake(trust.context, stores.private.server)
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(trust.context, stores.packaged.server)


@pytest.mark.parametrize("name", ["SSL_CERT_FILE", "SSL_CERT_DIR"])
@pytest.mark.parametrize("value", ["", "sensitive-missing-path"])
def test_invalid_env_override_never_falls_back(
    stores: Stores, monkeypatch: pytest.MonkeyPatch, name: str, value: str
) -> None:
    monkeypatch.setenv(name, value)
    with pytest.raises(ProviderTLSConfigurationError) as exc:
        resolve_provider_tls("certifi")
    assert "sensitive-missing-path" not in str(exc.value)

    trust = resolve_provider_tls("auto", trust_env=False)
    assert trust.source == "certifi" and trust.fallback


def test_isolated_system_policy_ignores_ambient_trust(
    stores: Stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    stores.paths.cafile.write_bytes(stores.private.bundle.read_bytes())
    monkeypatch.setenv("SSL_CERT_FILE", str(stores.packaged.bundle))

    trust = resolve_provider_tls("system", trust_env=False)
    assert trust.source == "system"
    assert trust.context.get_ca_certs(binary_form=True) == [stores.private.der]


@pytest.mark.parametrize("policy", ["auto", "certifi"])
@pytest.mark.parametrize("layout", ["missing", "malformed"])
def test_unloadable_packaged_bundle_is_configuration_error(
    stores: Stores, policy: Literal["auto", "certifi"], layout: str
) -> None:
    if layout == "missing":
        stores.packaged.bundle.unlink()
    else:
        stores.packaged.bundle.write_text("not a CA bundle")
    with pytest.raises(ProviderTLSConfigurationError):
        resolve_provider_tls(policy)


def test_native_system_context_is_preserved(
    stores: Stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tls_trust, "platform", SimpleNamespace(system=lambda: "Darwin"))
    native_context = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)

    def native_helper(*, trust_env: bool) -> ssl.SSLContext:
        assert not trust_env
        return native_context

    monkeypatch.setattr(tls_trust.httpx2, "create_ssl_context", native_helper)
    assert resolve_provider_tls("auto").context is native_context


@pytest.mark.parametrize("operation", ["lstat", "scandir"])
def test_inaccessible_store_is_not_absent(
    stores: Stores, monkeypatch: pytest.MonkeyPatch, operation: str
) -> None:
    stores.paths.capath.mkdir()

    def fail(*args: object, **kwargs: object) -> None:
        raise PermissionError("private path")

    if operation == "lstat":
        monkeypatch.setattr(type(stores.paths.cafile), "lstat", fail)
    else:
        monkeypatch.setattr(tls_trust.os, "scandir", fail)
    with pytest.raises(ProviderTLSConfigurationError):
        resolve_provider_tls("auto")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("provider", "model"),
    [
        (CodexResponsesLLM, "gpt-6.3-astra"),
        (ResponsesLLM, "gpt-6.3-astra"),
        (DeepSeekResponsesLLM, "deepseek-flash"),
        (MetaAIResponsesLLM, "muse-spark-1.3"),
        (OpenResponsesLLM, "test-model"),
        (XAIResponsesLLM, "grok-4.7"),
    ],
)
async def test_responses_https_and_wss_share_verified_fallback(
    stores: Stores, monkeypatch: pytest.MonkeyPatch, provider: type[ResponsesLLM], model: str
) -> None:
    # Exercise both SDKs through to their dialers without opening sockets.
    monkeypatch.setenv("no_proxy", "*")
    monkeypatch.setattr(
        "fast_agent.llm.provider.openai.codex_responses.parse_chatgpt_account_id",
        lambda _: "test-account",
    )
    http = Mock(side_effect=ssl.SSLCertVerificationError())
    ws = AsyncMock(side_effect=ssl.SSLCertVerificationError())
    monkeypatch.setattr("aiohttp.TCPConnector", http)
    monkeypatch.setattr(asyncio.get_running_loop(), "create_connection", ws)
    llm = provider(
        context=Context(config=Settings(_env_file=None, provider_tls_trust="auto")),
        model=model,
        api_key="test",
        base_url="https://example.invalid/v1",
    )

    async def request() -> None:
        async with llm._responses_client() as client:
            await client.responses.create(model=model, input="test")

    for reply in (
        await llm._execute_with_retry(request),
        await llm._execute_with_retry(
            llm._create_websocket_connection, "wss://example.invalid/v1/responses", {}, None
        ),
    ):
        assert "tls_verification" in reply.content[0].text

    http.assert_called_once()
    ws.assert_awaited_once()
    context = http.call_args.kwargs["ssl"]
    assert ws.await_args_list[0].kwargs["ssl"] is context
    assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED
    _handshake(context, stores.packaged.server)
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(context, stores.private.server)


@pytest.mark.asyncio
async def test_responses_system_requires_roots_only_for_secure_urls(
    stores: Stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("no_proxy", "*")
    dial = AsyncMock(side_effect=ConnectionRefusedError)
    monkeypatch.setattr(asyncio.get_running_loop(), "create_connection", dial)
    llm = ResponsesLLM(
        context=Context(config=Settings(_env_file=None, provider_tls_trust="system")),
        model="gpt-6.3-astra",
        api_key="test",
        base_url="http://example.invalid/v1",
    )
    async with llm._responses_client():
        pass
    with pytest.raises(ProviderTLSConfigurationError):
        await llm._create_websocket_connection("wss://example.invalid/v1/responses", {}, None)
    dial.assert_not_called()
    with pytest.raises(ConnectionRefusedError):
        await llm._create_websocket_connection("ws://example.invalid/v1/responses", {}, None)
    assert "ssl" not in dial.await_args_list[0].kwargs


@pytest.fixture
def tls_dial(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Intercept connection setup below the SDK and HTTP transport, before socket I/O."""
    monkeypatch.setenv("no_proxy", "*")
    dial = AsyncMock(side_effect=ssl.SSLCertVerificationError())
    stream = SimpleNamespace(start_tls=dial)
    monkeypatch.setattr(httpcore2.AnyIOBackend, "connect_tcp", AsyncMock(return_value=stream))
    return dial


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wire", "model"),
    [
        ("chat_completions", "gemini-helium"),
        ("messages", "claude-sonnet-5"),
        ("responses", "gpt-6-astra"),
    ],
)
async def test_copilot_verified_fallback_is_isolated_and_terminal(
    stores: Stores,
    tls_dial: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    wire: Literal["chat_completions", "messages", "responses"],
    model: str,
) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", str(stores.private.bundle))
    context = Context(config=Settings(_env_file=None, provider_tls_trust="auto", llm_retries=2))
    if wire == "messages":
        llm = CopilotMessagesLLM(context=context, model=model)
    elif wire == "responses":
        llm = CopilotResponsesLLM(context=context, model=model)
    else:
        llm = CopilotChatCompletionsLLM(context=context, model=model)
    llm._copilot_endpoint.set(
        CopilotEndpoint(
            model, wire, "sse", "https://copilot.invalid/v1", {"authorization": "Bearer test"}
        )
    )

    async def request() -> None:
        if isinstance(llm, CopilotMessagesLLM):
            async with llm._initialize_anthropic_client() as client:
                await client.messages.create(model=model, messages=[], max_tokens=1)
        elif isinstance(llm, CopilotResponsesLLM):
            async with llm._responses_client() as client:
                await client.responses.create(model=model, input="test")
        else:
            async with llm._openai_client() as client:
                await client.chat.completions.create(model=model, messages=[])

    error = await llm._execute_with_retry(request, on_final_error=lambda exc: exc)
    assert isinstance(error, ProviderTLSVerificationError)
    tls_dial.assert_awaited_once()
    roots = tls_dial.await_args_list[0].kwargs["ssl_context"]
    assert roots.check_hostname and roots.verify_mode == ssl.CERT_REQUIRED
    _handshake(roots, stores.packaged.server)
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(roots, stores.private.server)

    if isinstance(llm, CopilotResponsesLLM):
        ws = AsyncMock(side_effect=ssl.SSLCertVerificationError())
        monkeypatch.setattr(asyncio.get_running_loop(), "create_connection", ws)
        with pytest.raises(ssl.SSLCertVerificationError):
            await llm._create_websocket_connection("wss://copilot.invalid/v1/responses", {}, None)
        ws.assert_awaited_once()
        assert ws.await_args_list[0].kwargs["ssl"] is roots


@pytest.mark.asyncio
@pytest.mark.parametrize("transport", ["http", "sse", "oauth"])
@pytest.mark.parametrize("pinned", [False, True])
@pytest.mark.parametrize("override", [False, True])
async def test_mcp_verified_fallback_and_environment_isolation(
    stores: Stores,
    tls_dial: AsyncMock,
    monkeypatch: pytest.MonkeyPatch,
    transport: Literal["http", "sse", "oauth"],
    pinned: bool,
    override: bool,
) -> None:
    if override:
        monkeypatch.setenv("SSL_CERT_FILE", str(stores.private.bundle))
    resolver = AsyncMock(return_value=["93.184.216.34"])
    monkeypatch.setattr("fast_agent.net.transport.resolve_and_validate_host", resolver)
    url = "https://mcp.example.org/mcp"
    config = MCPServerSettings(
        url=url,
        transport="sse" if transport == "sse" else "http",
        disallow_private_networks=pinned,
    )
    if transport == "oauth":
        client = _oauth_http_client(config)
    else:
        sdk = Mock()
        monkeypatch.setattr(
            client_gateway, "sse_client" if transport == "sse" else "streamable_http_client", sdk
        )
        client_gateway._create_transport(
            server_name="tls",
            config=config,
            oauth_mode="disabled",
            oauth_active=False,
            hooks=client_gateway.MCPClientHooks(),
        )
        options = sdk.call_args.kwargs
        client = options["httpx_client_factory"]() if transport == "sse" else options["http_client"]

    async with client:
        with pytest.raises(ssl.SSLCertVerificationError):
            await client.get(url)
    assert resolver.await_count == int(pinned)
    tls_dial.assert_awaited_once()
    kwargs = tls_dial.await_args_list[0].kwargs
    assert kwargs["server_hostname"] == "mcp.example.org"
    roots = kwargs["ssl_context"]
    assert roots.check_hostname and roots.verify_mode == ssl.CERT_REQUIRED
    accepted, rejected = stores.packaged, stores.private
    if override and not pinned:
        accepted, rejected = rejected, accepted
    _handshake(roots, accepted.server)
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(roots, rejected.server)


def test_copilot_system_policy_does_not_substitute_packaged_or_ambient_roots(
    stores: Stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", str(stores.private.bundle))
    llm = CopilotChatCompletionsLLM(
        context=Context(config=Settings(_env_file=None, provider_tls_trust="system")),
        model="gemini-helium",
    )
    llm._copilot_endpoint.set(
        CopilotEndpoint("gemini-helium", "chat_completions", "sse", "https://copilot.invalid", {})
    )
    with pytest.raises(ProviderTLSConfigurationError):
        llm._openai_client()


def test_mcp_oauth_invalid_override_does_not_fall_back(
    stores: Stores, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SSL_CERT_FILE", str(stores.paths.cafile))
    with pytest.raises(httpx2.ConnectError, match="CA store") as exc:
        _oauth_http_client(MCPServerSettings(url="https://mcp.example.org/mcp"))
    assert str(stores.paths.cafile) not in str(exc.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", ["azure", "azure-ad", "anthropic", "vertex"])
@pytest.mark.parametrize("store", ["absent", "override", "system-required", "http"])
async def test_azure_and_messages_sdk_tls(
    stores: Stores, tls_dial: AsyncMock, monkeypatch: pytest.MonkeyPatch, provider: str, store: str
) -> None:
    if store == "override":
        monkeypatch.setenv("SSL_CERT_FILE", str(stores.private.bundle))
    url = "http://localhost:8080" if store == "http" else "https://example.invalid"
    config = Settings.model_validate(
        {
            "provider_tls_trust": "system" if store in ("system-required", "http") else "auto",
            "azure": {
                "api_key": None if provider == "azure-ad" else "test",
                "azure_deployment": "test",
                "base_url": url,
                "use_default_azure_credential": provider == "azure-ad",
            },
        }
    )
    context = Context(config=config)
    model = "claude-sonnet-4-6"
    credential = Mock()
    if provider == "vertex":
        credentials = SimpleNamespace(expired=False, token="test")
        monkeypatch.setattr(
            AnthropicVertexLLM, "_vertex_auth", lambda self: ("project", credentials)
        )
        llm = AnthropicVertexLLM(context=context, model=model, base_url=url)
    elif provider == "anthropic":
        llm = AnthropicLLM(context=context, model=model, base_url=url, api_key="test")
    else:
        credential.get_token.return_value.token = "test"
        monkeypatch.setattr(
            "fast_agent.llm.provider.openai.llm_azure.DefaultAzureCredential", lambda: credential
        )
        llm = AzureOpenAILLM(context=context)

    async def request() -> None:
        if isinstance(llm, AzureOpenAILLM):
            async with llm._openai_client() as client:
                if store == "http":
                    assert not client._client.follow_redirects
                    return
                await client.chat.completions.create(model="test", messages=[])
        else:
            async with llm._initialize_anthropic_client() as client:
                if store == "http":
                    assert not client._client.follow_redirects
                    return
                await client.messages.create(model=model, messages=[], max_tokens=1)

    if store == "http":
        await request()
        tls_dial.assert_not_awaited()
        return
    reply = await llm._execute_with_retry(request)
    if store == "system-required":
        assert "tls_configuration" in reply.content[0].text
        tls_dial.assert_not_awaited()
        return
    assert "tls_verification" in reply.content[0].text
    if provider == "azure-ad":
        credential.get_token.assert_called_once_with("https://cognitiveservices.azure.com/.default")
    else:
        credential.get_token.assert_not_called()
    tls_dial.assert_awaited_once()
    roots = tls_dial.await_args_list[0].kwargs["ssl_context"]
    assert roots.verify_mode == ssl.CERT_REQUIRED and roots.check_hostname
    accepted, rejected = stores.packaged, stores.private
    if store == "override":
        accepted, rejected = rejected, accepted
    _handshake(roots, accepted.server)
    with pytest.raises(ssl.SSLCertVerificationError):
        _handshake(roots, rejected.server)
