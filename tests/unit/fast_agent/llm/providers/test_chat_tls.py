"""Exercise provider trust through real Chat SDK transports on IPv4 loopback."""

from __future__ import annotations

import json
import os
import ssl
import sys
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import IPv4Address
from threading import Event as ThreadEvent
from threading import Thread
from typing import TYPE_CHECKING, Literal, cast

import openai
import pytest
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID
from mcp.types import TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.config import HuggingFaceSettings, Settings
from fast_agent.constants import FAST_AGENT_PROVIDER_ERROR, FAST_AGENT_RETRY
from fast_agent.context import Context
from fast_agent.core.logging.logger import Logger
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider import tls_trust
from fast_agent.llm.provider.openai.llm_huggingface import HuggingFaceLLM
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt import Prompt
from fast_agent.types.llm_stop_reason import LlmStopReason

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path
    from socket import socket

    from fast_agent.core.logging.events import Event
    from fast_agent.llm.stream_types import StreamChunk
    from fast_agent.mcp.prompt import PromptMessageExtended

pytestmark = [
    pytest.mark.asyncio,
    pytest.mark.skipif(sys.platform != "linux", reason="tests Linux trust-store policy"),
]

_MODEL = "tls-loopback-fixture"
_TOKEN = "fixture-not-a-token-8275"
_HEADER = "fixture-not-a-header-secret-5327"
_PROMPT = "fixture-private-prompt-7961"
_CA_PATH_SENTINEL = "fixture-private-ca-path-1658"
_CHAT = ("POST", "/v1/chat/completions")
_MODELS = ("GET", "/v1/models")
_Policy = Literal["auto", "system", "certifi"]
_Stall = Literal["handshake", "start", "idle"]


def _certificate_builder(name: str) -> x509.CertificateBuilder:
    return (
        x509.CertificateBuilder()
        .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, name)]))
        .serial_number(x509.random_serial_number())
    )


def _test_ca(path: Path) -> tuple[x509.Certificate, ec.EllipticCurvePrivateKey]:
    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(UTC)
    cert = (
        _certificate_builder(path.stem)
        .issuer_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, path.stem)]))
        .public_key(key.public_key())
        .not_valid_before(now - timedelta(days=3))
        .not_valid_after(now + timedelta(days=3))
        .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
        .add_extension(
            x509.KeyUsage(
                digital_signature=False,
                content_commitment=False,
                key_encipherment=False,
                data_encipherment=False,
                key_agreement=False,
                key_cert_sign=True,
                crl_sign=True,
                encipher_only=False,
                decipher_only=False,
            ),
            critical=True,
        )
        .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
        .sign(key, hashes.SHA256())
    )
    path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    return cert, key


def _server_tls(
    tmp_path: Path, ca_bundle: Path, *, wrong_hostname: bool = False, expired: bool = False
) -> ssl.SSLContext:
    ca, signer = _test_ca(ca_bundle)
    key = ec.generate_private_key(ec.SECP256R1())
    now = datetime.now(UTC)
    cert = (
        _certificate_builder("loopback")
        .issuer_name(ca.subject)
        .public_key(key.public_key())
        .not_valid_before(now - timedelta(days=2))
        .not_valid_after(now + timedelta(days=-1 if expired else 1))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(
            x509.AuthorityKeyIdentifier.from_issuer_public_key(signer.public_key()), critical=False
        )
        .add_extension(
            x509.SubjectAlternativeName(
                [x509.IPAddress(IPv4Address("127.0.0.2" if wrong_hostname else "127.0.0.1"))]
            ),
            critical=False,
        )
        .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
        .sign(signer, hashes.SHA256())
    )
    chain = tmp_path / "leaf.pem"
    chain.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    keyfile = tmp_path / "key.pem"
    keyfile.write_bytes(
        key.private_bytes(
            serialization.Encoding.PEM,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )
    )
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(chain, keyfile)
    return context


def _chat_event(content: str, *, finish: str | None = None) -> bytes:
    payload = {
        "id": "chatcmpl-loopback",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": _MODEL,
        "choices": [{"index": 0, "delta": {"content": content}, "finish_reason": finish}],
    }
    return f"data: {json.dumps(payload)}\n\n".encode()


class _LoopbackHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: object) -> None:
        pass

    def _record_request(self) -> _LoopbackServer:
        server = cast("_LoopbackServer", self.server)
        server.requests.append((self.command, self.path))
        server.auth_headers.append(
            (self.headers.get("Authorization"), self.headers.get("X-Fixture"))
        )
        return server

    def do_CONNECT(self) -> None:
        self._record_request()
        self.send_error(502)  # Recording proxy; never connect to a remote target.

    def do_GET(self) -> None:
        self._record_request()
        payload = json.dumps({"data": [{"id": _MODEL, "context_length": 4096}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["Content-Length"]))
        server = self._record_request()
        if server.stall != "start":
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            if server.stall == "idle":
                self.wfile.write(_chat_event("uncommitted partial reply"))
            else:
                self.wfile.write(_chat_event("verified reply", finish="stop") + b"data: [DONE]\n\n")
                return
        server.release_stalls.wait()  # Leave the requested phase stalled until teardown.


class _LoopbackServer(ThreadingHTTPServer):
    daemon_threads = False

    def __init__(self, tls: ssl.SSLContext, stall: _Stall | None) -> None:
        super().__init__(("127.0.0.1", 0), _LoopbackHandler)
        self.tls = tls
        self.stall = stall
        self.release_stalls = ThreadEvent()
        self.connections = 0
        self.requests: list[tuple[str, str]] = []
        self.auth_headers: list[tuple[str | None, str | None]] = []

    @property
    def url(self) -> str:
        return f"https://127.0.0.1:{self.server_port}/v1"

    def get_request(self) -> tuple[socket, tuple[str, int]]:
        request, address = super().get_request()
        self.connections += 1  # Includes connections rejected before any HTTP request.
        return request, address

    def finish_request(
        self, request: socket | tuple[bytes, socket], client_address: tuple[str, int]
    ) -> None:
        request = cast("socket", request)  # This HTTP server accepts only stream sockets.
        request.settimeout(5)
        try:
            if self.stall == "handshake":
                request.recv(4096)  # Consume the ClientHello but never speak TLS.
                self.release_stalls.wait()
            else:
                with self.tls.wrap_socket(request, server_side=True) as connection:
                    super().finish_request(connection, client_address)
        except (ConnectionError, TimeoutError, ssl.SSLError):
            pass


@contextmanager
def _serve(tls: ssl.SSLContext, *, stall: _Stall | None = None) -> Generator[_LoopbackServer]:
    with _LoopbackServer(tls, stall) as server:
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
        worker.start()
        try:
            yield server
        finally:
            server.release_stalls.set()
            server.shutdown()
            worker.join()


class _RecordingLogger(Logger):
    def __init__(self) -> None:
        super().__init__("chat-tls-test")
        self.events: list[Event] = []

    def _emit_event(self, event: Event) -> None:
        self.events.append(event)


@pytest.fixture(params=["aiohttp", "httpx2"])
def local_trust(
    monkeypatch: pytest.MonkeyPatch, request: pytest.FixtureRequest, local_roots: None
) -> None:
    if request.param == "httpx2":
        monkeypatch.setattr(openai, "DefaultAioHttpClient", openai.DefaultAsyncHttpx2Client)


@pytest.fixture
def local_roots(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setattr(
        tls_trust,
        "_system_paths",
        lambda: tls_trust._SystemPaths(
            cafile=tmp_path / "system.pem",
            capath=tmp_path / "system-hash",
            distro_bundles=(),
            additional_capaths=(),
        ),
    )
    monkeypatch.setattr(tls_trust.certifi, "where", lambda: str(tmp_path / "packaged.pem"))


def _llm(server: _LoopbackServer, policy: _Policy, *, preflight: bool = False) -> HuggingFaceLLM:
    model = f"hf.{_MODEL}" + ("" if preflight else "?context_window=8k")
    llm = ModelFactory.create_factory(model)(
        agent=LlmAgent(AgentConfig(name="chat-tls-test")),
        context=Context(
            config=Settings(
                _env_file=None,
                hf=HuggingFaceSettings(
                    base_url=server.url, api_key=_TOKEN, default_headers={"X-Fixture": _HEADER}
                ),
                llm_retries=1,
                provider_tls_trust=policy,
            ),
        ),
    )
    assert isinstance(llm, HuggingFaceLLM)
    llm.retry_backoff_seconds = 0
    llm.logger = _RecordingLogger()
    return llm


async def _generate(llm: HuggingFaceLLM, *, timeout: float = 5) -> PromptMessageExtended:
    return await llm.generate([Prompt.user(_PROMPT)], RequestParams(streaming_timeout=timeout))


def _channel(message: PromptMessageExtended, name: str) -> dict[str, object]:
    assert message.channels is not None
    (block,) = message.channels[name]
    assert isinstance(block, TextContent)
    return json.loads(block.text)


def _assert_tls_error(
    reply: PromptMessageExtended,
    llm: HuggingFaceLLM,
    capsys: pytest.CaptureFixture[str],
    category: str,
) -> None:
    assert reply.stop_reason == LlmStopReason.ERROR
    provider_error = _channel(reply, FAST_AGENT_PROVIDER_ERROR)
    assert provider_error["category"] == category
    assert provider_error["remediation"]
    assert FAST_AGENT_RETRY not in (reply.channels or {})
    events = cast("_RecordingLogger", llm.logger).events
    captured = capsys.readouterr()
    output = "\n".join(
        [reply.model_dump_json(), *(event.model_dump_json() for event in events), *captured]
    )
    for sentinel in (
        _TOKEN,
        _HEADER,
        _PROMPT,
        _CA_PATH_SENTINEL,
        "Traceback (most recent call last)",
    ):
        assert sentinel not in output
    assert "Retrying" not in captured.err


@pytest.mark.usefixtures("local_trust")
@pytest.mark.parametrize(
    ("policy", "issuer", "private_store"),
    [
        ("auto", "packaged", False),
        ("auto", "system", True),
        ("system", "system", True),
        ("certifi", "packaged", True),
    ],
)
async def test_verified_chat_trust(
    tmp_path: Path, policy: _Policy, issuer: str, private_store: bool
) -> None:
    tls = _server_tls(tmp_path, tmp_path / f"{issuer}.pem")
    if private_store and issuer != "system":
        _test_ca(tmp_path / "system.pem")
    before = dict(os.environ)
    with _serve(tls) as server:
        llm = _llm(server, policy)
        reply = await _generate(llm)

    assert reply.stop_reason == LlmStopReason.END_TURN
    assert reply.content == [TextContent(type="text", text="verified reply")]
    assert server.connections == 1
    assert server.requests == [_CHAT]
    assert server.auth_headers == [(f"Bearer {_TOKEN}", _HEADER)]
    assert dict(os.environ) == before
    events = cast("_RecordingLogger", llm.logger).events
    fallback_events = [event for event in events if "certifi" in event.message.lower()]
    assert len(fallback_events) == int(policy == "auto" and not private_store)
    for event in fallback_events:
        assert event.data["data"]["source"] == "certifi"
        assert str(tmp_path) not in event.model_dump_json()


@pytest.mark.usefixtures("local_trust")
@pytest.mark.parametrize("rejection", ["unknown-issuer", "wrong-hostname", "expired"])
async def test_certificate_rejection_is_terminal(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], rejection: str
) -> None:
    tls = _server_tls(
        tmp_path,
        tmp_path / "packaged.pem",
        wrong_hostname=rejection == "wrong-hostname",
        expired=rejection == "expired",
    )
    if rejection == "unknown-issuer":
        _test_ca(tmp_path / "system.pem")
    with _serve(tls) as server:
        llm = _llm(server, "auto")
        reply = await _generate(llm)

    assert server.connections == 1
    assert server.requests == []
    _assert_tls_error(reply, llm, capsys, "tls_verification")


@pytest.mark.usefixtures("local_trust")
async def test_models_preflight_uses_chat_trust_and_stops_before_chat(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    tls = _server_tls(tmp_path, tmp_path / "packaged.pem")
    _test_ca(tmp_path / "system.pem")
    with _serve(tls) as server:
        llm = _llm(server, "system", preflight=True)
        reply = await _generate(llm)
        assert server.connections == 1
        assert server.requests == []
        _assert_tls_error(reply, llm, capsys, "tls_verification")

        # Positive control: the same endpoint and model really do use /models
        # before chat when trusted by the explicitly selected packaged CA.
        accepted = await _generate(_llm(server, "certifi", preflight=True))

    assert accepted.stop_reason == LlmStopReason.END_TURN
    assert server.requests == [_MODELS, _CHAT]
    assert server.auth_headers == [(f"Bearer {_TOKEN}", _HEADER)] * 2


@pytest.mark.usefixtures("local_trust")
@pytest.mark.parametrize("broken_trust", ["system-absent", "auto-empty-store", "invalid-override"])
async def test_invalid_trust_does_not_connect(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    broken_trust: str,
) -> None:
    tls = _server_tls(tmp_path, tmp_path / "packaged.pem")
    if broken_trust == "auto-empty-store":
        (tmp_path / "system-hash").mkdir()
    if broken_trust == "invalid-override":
        monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / _CA_PATH_SENTINEL))
    with _serve(tls) as server:
        llm = _llm(server, "system" if broken_trust == "system-absent" else "auto")
        reply = await _generate(llm)

    assert server.connections == 0
    assert server.requests == []
    _assert_tls_error(reply, llm, capsys, "tls_configuration")


@pytest.mark.usefixtures("local_trust")
@pytest.mark.parametrize("stall", ["handshake", "start", "idle"])
async def test_genuine_timeout_still_retries(tmp_path: Path, stall: _Stall) -> None:
    tls = _server_tls(tmp_path, tmp_path / "packaged.pem")
    chunks: list[StreamChunk] = []
    with _serve(tls, stall=stall) as server:
        llm = _llm(server, "auto")
        llm.add_stream_listener(chunks.append)
        reply = await _generate(llm, timeout=0.5)

    events = cast("_RecordingLogger", llm.logger).events
    assert sum("certifi" in event.message.lower() for event in events) == 1
    assert [chunk.event for chunk in chunks if chunk.event != "delta"] == ["rollback"] * 2
    if stall == "idle":
        assert [chunk.text for chunk in chunks if chunk.event == "delta"] == [
            "uncommitted partial reply",
            "uncommitted partial reply",
        ]
        assert "uncommitted partial reply" not in reply.model_dump_json()
    assert server.connections == 2
    assert server.requests == ([] if stall == "handshake" else [_CHAT, _CHAT])
    assert reply.stop_reason == LlmStopReason.ERROR
    assert "timeout" in str(_channel(reply, FAST_AGENT_PROVIDER_ERROR)["error_type"]).lower()
    assert _channel(reply, FAST_AGENT_RETRY)["provider_attempts"] == 2


@pytest.mark.usefixtures("local_roots")
@pytest.mark.parametrize("preflight", [True, False])
async def test_https_proxy_cannot_bypass_chat_trust(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, preflight: bool
) -> None:
    # The proxy is trusted by the packaged bundle only; the origin by system only.
    proxy_tls = _server_tls(tmp_path, tmp_path / "packaged.pem")
    origin_tls = _server_tls(tmp_path, tmp_path / "system.pem")
    with _serve(proxy_tls) as proxy, _serve(origin_tls) as origin:
        monkeypatch.delenv("NO_PROXY")
        monkeypatch.setenv("https_proxy", f"https://127.0.0.1:{proxy.server_port}")
        rejected = await _generate(_llm(origin, "system", preflight=preflight))
        assert _channel(rejected, FAST_AGENT_PROVIDER_ERROR)["category"] == "tls_verification"
        assert proxy.connections == 1
        assert proxy.requests == []  # No CONNECT before proxy identity is verified.
        assert origin.connections == 0

        monkeypatch.setenv("NO_PROXY", "127.0.0.1")
        accepted = await _generate(_llm(origin, "system", preflight=preflight))
        assert accepted.stop_reason == LlmStopReason.END_TURN
        assert proxy.connections == 1
        assert origin.requests == ([_MODELS, _CHAT] if preflight else [_CHAT])
