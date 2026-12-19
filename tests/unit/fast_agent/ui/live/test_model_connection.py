"""Live endpoint connection contracts with HTTP mocked at the transport boundary."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import httpx
import pytest

from fast_agent.llm import model_overlays
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live.model_connection import ModelConnection
from fast_agent.ui.live.model_picker_sheet import ModelPickerSheet
from fast_agent.ui.live.sheet_host import KeyEvent, PasteEvent, SheetHost, layout_frame
from fast_agent.ui.model_picker_common import ModelPickerSnapshot, ProviderOption
from fast_agent.ui.model_picker_state import ModelPickerController

if TYPE_CHECKING:
    from pathlib import Path


def _keys(sheet: ModelConnection, *keys: str) -> None:
    for key in keys:
        sheet.handle(KeyEvent(key))


def _enter_env(sheet: ModelConnection, name: str) -> None:
    _keys(sheet, "tab", "right", "tab")
    sheet.handle(PasteEvent(name))


def _enter_bearer(sheet: ModelConnection, secret: str) -> None:
    _keys(sheet, "tab", "left", "tab")
    sheet.handle(PasteEvent(secret))


async def _effect(sheet: ModelConnection, key: str = "enter") -> None:
    step = sheet.handle(KeyEvent(key))
    assert step is not None and not step.done and step.effect is not None
    await step.effect()


def _render(sheet: ModelConnection) -> str:
    return "\n".join(line.plain for line, _ in layout_frame(sheet.frame(), cols=86, max_rows=10))


def _transport(
    monkeypatch: pytest.MonkeyPatch,
    *,
    ids: tuple[str, ...] = ("acme/edge",),
    models_status: int = 200,
    location: str = "",
) -> list[httpx.Request]:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/v1/models":
            return httpx.Response(
                models_status,
                headers={"location": location} if location else None,
                json={"data": [{"id": name, "context_length": 32000} for name in ids]},
            )
        return httpx.Response(404)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(respond))
    return requests


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "endpoint",
    [
        "https://api.example.test",
        "https://test.endpoints.huggingface.cloud",
        "http://localhost:8000",
    ],
)
async def test_no_auth_never_uses_ambient_credentials(
    monkeypatch: pytest.MonkeyPatch, endpoint: str
) -> None:
    monkeypatch.setenv("GENERIC_API_KEY", "ambient-generic")
    monkeypatch.setenv("HF_TOKEN", "ambient-hf")
    monkeypatch.setattr(model_overlays, "_EPHEMERAL_MODEL_OVERLAYS", {})
    requests = _transport(monkeypatch, ids=("acme/edge", "acme/second"))
    sheet = ModelConnection(initial_url=endpoint)
    rendered = _render(sheet)
    assert "Authentication" in rendered and "None" in rendered
    assert not requests

    await _effect(sheet)
    assert [row.label for row in sheet.frame().rows] == ["acme/edge", "acme/second"]
    assert requests[0].url.path == "/v1/models"
    assert all(request.url.host == httpx.URL(endpoint).host for request in requests)
    assert all("authorization" not in request.headers for request in requests)
    assert not model_overlays.load_model_overlay_registry().resolve_model_string("acme/edge")

    _keys(sheet, "down")
    results: list[str | None] = []
    sheet.set_finish_callback(results.append)
    await _effect(sheet)
    spec = results[0]
    assert spec is not None
    resolved = ModelFactory.resolve_model_spec(spec)
    assert resolved.wire_model_name == "acme/second"
    assert resolved.overlay is not None
    assert resolved.overlay.manifest.connection.base_url == f"{endpoint}/v1"
    assert resolved.overlay.resolved_api_key() == ""


@pytest.mark.parametrize(
    ("url", "message"),
    [
        ("https://user:secret-in-url@api.example.test", "Remove credentials"),
        ("https://api.example.test/?token=secret-in-url", "query string"),
        ("https://api.example.test/#secret-in-url", "fragment"),
        ("https://api.example.test\\@example.test", "full http"),
        ("https://api.example.test:65536", "hostname and port"),
    ],
)
def test_rejects_unsafe_urls_without_discovery_or_echo(url: str, message: str) -> None:
    sheet = ModelConnection(initial_url=url)
    step = sheet.handle(KeyEvent("enter"))
    assert step is not None and step.effect is None
    assert message in sheet.frame().status
    assert "secret-in-url" not in _render(sheet)


def test_missing_env_name_or_value_fails_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("EXPLICIT_API_KEY", raising=False)
    sheet = ModelConnection(initial_url="https://api.example.test")
    _enter_env(sheet, "EXPLICIT_API_KEY")
    step = sheet.handle(KeyEvent("enter"))
    assert step is not None and step.effect is None
    assert "unset or empty" in sheet.frame().status
    # Clearing the name can't fall back to configured or detected auth.
    _keys(sheet, "ctrl+u")
    step = sheet.handle(KeyEvent("enter"))
    assert step is not None and step.effect is None
    assert "variable name" in sheet.frame().status


@pytest.mark.parametrize("host", ["api.example.test", "localhost", "127.0.0.1", "[::1]"])
@pytest.mark.parametrize("auth", ["env", "bearer"])
def test_http_credentials_rejected_before_discovery(
    monkeypatch: pytest.MonkeyPatch, host: str, auth: str
) -> None:
    sheet = ModelConnection(initial_url=f"http://{host}:8000")
    if auth == "env":
        monkeypatch.setenv("EXPLICIT_API_KEY", "example-raw-token")
        _enter_env(sheet, "EXPLICIT_API_KEY")
    else:
        _enter_bearer(sheet, "example-raw-token")
    step = sheet.handle(KeyEvent("enter"))
    assert step is not None and step.effect is None
    assert "Use HTTPS" in sheet.frame().status
    assert "example-raw-token" not in _render(sheet)


@pytest.mark.asyncio
async def test_escape_cancels_nested_discovery_without_closing_picker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def respond(_request: httpx.Request) -> httpx.Response:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise
        return httpx.Response(500)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(respond))
    provider = ProviderOption(provider=Provider.GENERIC, active=True, curated_entries=())
    controller = ModelPickerController(ModelPickerSnapshot((provider,), {}), unified=True)
    host = SheetHost(ModelPickerSheet(controller))
    try:
        host.handle_event(PasteEvent("http://localhost:8000"))
        host.handle_event(KeyEvent("enter"))
        async with asyncio.timeout(1):
            await started.wait()
            host.handle_event(KeyEvent("escape"))
            await cancelled.wait()
        assert not host.future.done()
        host.handle_event(PasteEvent("http://localhost:9000"))
        assert host.sheet.frame().echo == "http://localhost:9000/v1"
    finally:
        host.finish(None)


@pytest.mark.asyncio
async def test_escape_before_effect_starts_skips_request(monkeypatch: pytest.MonkeyPatch) -> None:
    requests = _transport(monkeypatch)
    sheet = ModelConnection(initial_url="http://localhost:8000")
    step = sheet.handle(KeyEvent("enter"))
    assert step is not None and step.effect is not None
    sheet.handle(KeyEvent("escape"))
    await step.effect()
    assert not requests


@pytest.mark.asyncio
async def test_bearer_is_masked_and_not_forwarded_to_redirects(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    requests = _transport(
        monkeypatch, models_status=307, location="https://different.example.test/v1/models"
    )
    sheet = ModelConnection(initial_url="https://api.example.test")
    secret = "secret-raw-bearer-for-test"
    _enter_bearer(sheet, f"Bearer {secret}\r\n")
    rendered = _render(sheet)
    assert "Bearer token" in rendered and "Session bearer" in rendered and "•••" in rendered
    assert secret not in rendered

    await _effect(sheet)
    assert len(requests) == 1 and requests[0].url.host == "api.example.test"
    assert requests[0].headers["authorization"] == f"Bearer {secret}"
    assert sheet.frame().status_kind == "error"
    assert secret not in (_render(sheet) + caplog.text)


@pytest.mark.asyncio
async def test_insert_blocks_memory_only_routes_and_ignores_reflected_token(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    secret = "raw-bearer-reflection"
    _transport(monkeypatch, ids=(f"reflected/{secret}", "acme/edge"))
    sheet = ModelConnection(initial_url="https://127.0.0.1:8000", insert=True)
    _enter_bearer(sheet, secret)
    await _effect(sheet)
    assert [row.label for row in sheet.frame().rows] == ["acme/edge"]
    assert secret not in _render(sheet)
    for key in ("enter", "ctrl+s"):
        step = sheet.handle(KeyEvent(key))
        assert step is not None and not step.done and step.effect is None
        assert "Reconnect" in sheet.frame().status
    cancel = sheet.handle(KeyEvent("escape"))
    assert cancel is not None and cancel.done and cancel.result is None


@pytest.mark.asyncio
async def test_session_bearer_is_registered_only_when_the_route_is_used(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(model_overlays, "_EPHEMERAL_MODEL_OVERLAYS", {})
    requests = _transport(monkeypatch)
    sheet = ModelConnection(initial_url="https://127.0.0.1:8000/v1")
    secret = "raw-bearer-for-session"
    _enter_bearer(sheet, secret)
    await _effect(sheet)
    _keys(sheet, "ctrl+s")
    assert "Reconnect" in sheet.frame().status
    assert not model_overlays.load_model_overlay_registry().overlays

    finished: list[str | None] = []
    sheet.set_finish_callback(finished.append)
    await _effect(sheet)
    assert all(request.headers["authorization"] == f"Bearer {secret}" for request in requests)
    (spec,) = finished
    assert spec is not None and secret not in spec
    overlay = ModelFactory.resolve_model_spec(spec).overlay
    assert overlay is not None and overlay.resolved_api_key() == secret
    assert secret not in repr(overlay)


@pytest.mark.asyncio
async def test_tune_and_save_env_alias_then_explicitly_insert(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("EXPLICIT_API_KEY", "chosen-key-not-for-disk")
    monkeypatch.setenv("GENERIC_API_KEY", "ambient-key-not-for-network")
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path))
    monkeypatch.delenv("FAST_AGENT_RUNTIME_HOME", raising=False)
    monkeypatch.setattr(model_overlays, "_EPHEMERAL_MODEL_OVERLAYS", {})
    requests = _transport(monkeypatch)
    sheet = ModelConnection(
        initial_url="https://api.example.test", insert=True, start_path=tmp_path
    )
    _enter_env(sheet, "EXPLICIT_API_KEY")
    assert "Environment variable" in _render(sheet)
    await _effect(sheet)
    assert requests and all(
        request.headers["authorization"] == "Bearer chosen-key-not-for-disk" for request in requests
    )

    await _effect(sheet, "f3")
    assert sheet.frame().title == "tune model"
    assert any(row.key == "profile" for row in sheet.frame().rows)
    _keys(sheet, "down")
    sheet.handle(PasteEvent("70"))
    _keys(sheet, "enter")
    tuned = sheet.frame()
    assert tuned.title == "Discovered models"
    assert tuned.echo is not None and tuned.echo.endswith("?compact_at=0.7")
    assert "endpoint-model" not in tuned.echo
    assert "cost unknown" in tuned.summary

    # Unsaved endpoints cannot be inserted into the draft; Enter opens Save.
    opened = sheet.handle(KeyEvent("enter"))
    assert opened is not None and not opened.done
    assert sheet.frame().title == "Save overlay"
    assert not list(tmp_path.rglob("*.yaml"))
    saved = sheet.handle(KeyEvent("enter"))
    assert saved is not None and not saved.done
    assert "Alias saved" in sheet.frame().status

    (manifest_path,) = tmp_path.rglob("*.yaml")
    manifest = manifest_path.read_text()
    assert "EXPLICIT_API_KEY" in manifest and "chosen-key-not-for-disk" not in manifest
    inserted = sheet.handle(KeyEvent("enter"))
    assert inserted is not None and inserted.done
    assert inserted.result == "edge-lab?compact_at=0.7"
    assert len(model_overlays.load_model_overlay_registry().overlays) == 1
