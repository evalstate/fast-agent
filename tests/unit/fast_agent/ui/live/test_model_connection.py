"""Live endpoint connection contracts with HTTP mocked at the transport boundary."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

import httpx
import pytest

from fast_agent.llm import model_overlays
from fast_agent.llm.model_display_name import resolve_resolved_model_display_name
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider_types import Provider
from fast_agent.ui.live.model_connection import ModelConnection
from fast_agent.ui.live.model_picker_sheet import ModelPickerSheet
from fast_agent.ui.live.sheet_host import KeyEvent, PasteEvent, SheetHost, TextEvent, layout_frame
from fast_agent.ui.model_picker_common import ModelPickerSnapshot, ProviderOption, build_snapshot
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


@pytest.mark.asyncio
async def test_no_home_allows_a_session_route_but_never_offers_to_save(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setattr(model_overlays, "_EPHEMERAL_MODEL_OVERLAYS", {})
    requests = _transport(monkeypatch)
    sheet = ModelConnection(
        initial_url="http://localhost:8000",
        home=tmp_path,
        no_home=True,
        config_payload={"compaction": {"auto": False}},
    )
    await _effect(sheet)
    probes = len(requests)
    assert "ctrl+s" not in _render(sheet)
    _keys(sheet, "ctrl_s")
    assert "--no-home" in sheet.frame().status
    assert len(requests) == probes
    await _effect(sheet, "f3")
    assert "Automatic compaction is off" in sheet.frame().status
    _keys(sheet, "ctrl_s")
    assert sheet.frame().title == "tune model"
    _keys(sheet, "escape")
    selected = sheet.handle(KeyEvent("enter"))
    assert selected and selected.done and selected.result
    assert ModelFactory.resolve_model_spec(selected.result).wire_model_name == "acme/edge"
    assert not (tmp_path / "model-overlays").exists()


@pytest.mark.asyncio
async def test_filter_and_tune_a_discovered_model_without_changing_the_wire_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _transport(monkeypatch, ids=("first", "team/Qwen-4B", "team/Qwen-7B"))
    sheet = ModelConnection(initial_url="http://localhost:8000")
    await _effect(sheet)
    probes = len(requests)
    sheet.handle(TextEvent("q"))
    sheet.handle(PasteEvent("wen\r\nTEAM"))
    assert [r.label for r in sheet.frame().rows] == ["team/Qwen-4B", "team/Qwen-7B"]
    assert len(requests) == probes

    host = SheetHost(sheet)
    frame, lines = host.layout(40, 16, reserved_rows=1)
    assert frame.query == "qwen TEAM"
    assert "esc clear" in "\n".join(line.plain for line, _ in lines)
    sheet.handle(KeyEvent("focus_row", row_index=1))
    _keys(sheet, "ctrl_x")
    tune = sheet.handle(TextEvent("3"))
    assert tune is not None and tune.effect is not None
    await tune.effect()
    assert sheet.frame().title == "tune model"
    _keys(sheet, "escape")
    assert sheet.frame().query == "qwen TEAM" and sheet.frame().cursor == 1
    chosen = sheet.handle(KeyEvent("enter"))
    assert chosen is not None and chosen.done and chosen.result
    assert ModelFactory.resolve_model_spec(chosen.result).wire_model_name == "team/Qwen-7B"
    await host.aclose()


@pytest.mark.asyncio
async def test_no_discovered_match_cannot_act_and_escape_clears_then_closes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _transport(monkeypatch, ids=("team/Qwen", "team/Llama"))
    sheet = ModelConnection(initial_url="http://localhost:8000")
    await _effect(sheet)
    probes = len(requests)
    sheet.handle(PasteEvent("llxama"))
    assert not sheet.frame().rows and "No matching models" in _render(sheet)
    for key in ("down", "enter", "f3", "ctrl_s"):
        step = sheet.handle(KeyEvent(key))
        assert step is not None and not step.done and step.effect is None
    _keys(sheet, "home", "right", "right", "delete")
    assert [r.label for r in sheet.frame().rows] == ["team/Llama"]
    _keys(sheet, "escape")
    assert len(sheet.frame().rows) == 2 and not sheet.frame().query
    assert sheet.frame().cursor == 1  # Clearing a search should keep the selected route.
    assert len(requests) == probes
    cancelled = sheet.handle(KeyEvent("escape"))
    assert cancelled is not None and cancelled.done and cancelled.result is None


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
@pytest.mark.parametrize("key", ["enter", "ctrl_r"])
async def test_escape_cancels_nested_discovery_without_closing_picker(
    monkeypatch: pytest.MonkeyPatch,
    key: str,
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
    controller = ModelPickerController(ModelPickerSnapshot((provider,), {}))
    host = SheetHost(ModelPickerSheet(controller))
    try:
        host.handle_event(PasteEvent("http://localhost:8000"))
        host.handle_event(KeyEvent(key))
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
@pytest.mark.parametrize("reference", [None, "$team.writer"])
async def test_portable_choices_block_memory_only_routes_and_ignore_reflected_token(
    monkeypatch: pytest.MonkeyPatch,
    reference: str | None,
) -> None:
    secret = "raw-bearer-reflection"
    _transport(monkeypatch, ids=(f"reflected/{secret}", "acme/edge"))
    sheet = ModelConnection(
        initial_url="https://127.0.0.1:8000", insert=reference is None, reference=reference
    )
    _enter_bearer(sheet, secret)
    await _effect(sheet)
    assert [row.label for row in sheet.frame().rows] == ["acme/edge"]
    assert secret not in _render(sheet)
    sheet.handle(PasteEvent("reflected"))
    assert not sheet.frame().rows
    _keys(sheet, "ctrl_u")
    assert [row.label for row in sheet.frame().rows] == ["acme/edge"]
    assert "Reconnect" in sheet.frame().status
    keys = {hint.key for hint in sheet.frame().hints}
    assert "ctrl+r" in keys and "enter" not in keys and "ctrl+s" not in keys
    for key in ("enter", "ctrl+s"):
        step = sheet.handle(KeyEvent(key))
        assert step is not None and not step.done and step.effect is None
        assert "Reconnect" in sheet.frame().status
    await _effect(sheet, "f3")
    assert "save as" not in _render(sheet)
    sheet.handle(KeyEvent("ctrl_s"))
    assert sheet.frame().title == "tune model"
    _keys(sheet, "escape")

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

    # Reopening Insert resolves the registered model without carrying the
    # discovery sheet. Do not offer to persist a memory-only bearer token.
    snapshot = build_snapshot(config_payload={}, defer_oauth=True, defer_adc=True)
    controller = ModelPickerController(snapshot)
    picker = ModelPickerSheet(controller, insert=True)
    controller.select_tab("overlays")
    picker.handle(TextEvent(overlay.name))
    assert "ctrl+s" not in {hint.key for hint in picker.frame().hints}
    for key in ("enter", "ctrl_s"):
        result = picker.handle(KeyEvent(key))
        assert result and not result.done
        assert "reconnect" in picker.frame().status
    picker.handle(KeyEvent("f3"))
    assert "ctrl+s" not in {hint.key for hint in picker.frame().hints}


@pytest.mark.asyncio
@pytest.mark.parametrize("reference", [None, "$team.writer"])
async def test_tune_and_save_env_alias_then_explicitly_insert_or_assign(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, reference: str | None
) -> None:
    monkeypatch.setenv("EXPLICIT_API_KEY", "chosen-key-not-for-disk")
    monkeypatch.setenv("GENERIC_API_KEY", "ambient-key-not-for-network")
    monkeypatch.setenv("FAST_AGENT_HOME", str(tmp_path))
    monkeypatch.delenv("FAST_AGENT_RUNTIME_HOME", raising=False)
    monkeypatch.setattr(model_overlays, "_EPHEMERAL_MODEL_OVERLAYS", {})
    requests = _transport(monkeypatch)
    sheet = ModelConnection(
        initial_url="https://api.example.test",
        insert=reference is None,
        reference=reference,
        start_path=tmp_path,
    )
    _enter_env(sheet, "EXPLICIT_API_KEY")
    assert "Environment variable" in _render(sheet)
    await _effect(sheet)
    assert "enter save first" in _render(sheet)
    assert (reference or "draft") in sheet.frame().status
    assert requests and all(
        request.headers["authorization"] == "Bearer chosen-key-not-for-disk" for request in requests
    )

    sheet.handle(TextEvent("edge"))
    await _effect(sheet, "f3")
    assert sheet.frame().title == "tune model"
    assert any(row.key == "profile" for row in sheet.frame().rows)
    _keys(sheet, "down")
    sheet.handle(PasteEvent("70"))
    _keys(sheet, "ctrl_s")
    assert sheet.frame().title == "Save as…"
    _keys(sheet, "escape")
    assert sheet.frame().title == "tune model"
    assert "70" in _render(sheet)
    _keys(sheet, "enter")
    tuned = sheet.frame()
    assert tuned.title == "Discovered models"
    assert tuned.echo is not None and tuned.echo.endswith("?compact_at=0.7")
    assert "endpoint-model" not in tuned.echo
    assert "cost unknown" in tuned.summary

    # A worker or a reference must have a portable name before selection.
    opened = sheet.handle(KeyEvent("enter"))
    assert opened is not None and not opened.done
    assert sheet.frame().title == "Save as…"
    assert not list(tmp_path.rglob("*.yaml"))
    saved = sheet.handle(KeyEvent("enter"))
    assert saved is not None and not saved.done
    assert sheet.frame().query == "edge"
    assert "Model saved" in sheet.frame().status
    assert ("enter assign" if reference else "enter insert name") in _render(sheet)
    assert (reference or "insert its name") in sheet.frame().status

    (manifest_path,) = tmp_path.rglob("*.yaml")
    manifest = manifest_path.read_text()
    assert "EXPLICIT_API_KEY" in manifest and "chosen-key-not-for-disk" not in manifest
    inserted = sheet.handle(KeyEvent("enter"))
    assert inserted is not None and inserted.done
    assert inserted.result == "edge-lab"
    point = ModelFactory.resolve_model_spec(inserted.result).model_config.compact_at
    assert point and point.fraction == 0.7
    assert len(model_overlays.load_model_overlay_registry().overlays) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("status", "message"), [(401, "Access denied"), (403, "Access denied"), (200, "no models")]
)
async def test_discovery_distinguishes_access_from_an_empty_catalog(
    monkeypatch: pytest.MonkeyPatch, status: int, message: str
) -> None:
    _transport(monkeypatch, ids=(), models_status=status)
    sheet = ModelConnection(initial_url="https://api.example.test")
    await _effect(sheet)
    assert message in sheet.frame().status
    assert sheet.frame().status_kind == "error"


@pytest.mark.asyncio
async def test_router_list_and_tune_distinguish_configured_from_training_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def respond(request: httpx.Request) -> httpx.Response:
        assert not request.url.query
        if request.url.path == "/props":
            return httpx.Response(200, json={"role": "router", "models_autoload": True})
        assert request.url.path == "/v1/models"
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "id": "gemma-4-26B-A4B-it",
                        "aliases": ["local assistant"],
                        "owned_by": "llamacpp",
                        "status": {"value": "unloaded"},
                        "context_length": 8192,
                        "meta": {"n_ctx_train": 262144},
                    }
                ]
            },
        )

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", lambda **_: httpx.MockTransport(respond))
    sheet = ModelConnection(initial_url="http://localhost:8080")
    await _effect(sheet)
    sheet.handle(PasteEvent("ASSISTANT gemma"))
    assert "unloaded · configured ctx 8,192" in _render(sheet)
    await _effect(sheet, "f3")
    assert "google/gemma-4-26b-a4b-it" in _render(sheet)
    _keys(sheet, "escape")
    assert "unloaded · configured ctx 8,192" in _render(sheet)


@pytest.fixture
def local_catalogs(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    for key in (
        "LLAMA_CPP_URL",
        "LLAMA_ARG_HOST",
        "LLAMA_ARG_PORT",
        "VLLM_BASE_URL",
        "OPENAI_BASE_URL",
        "GENERIC_BASE_URL",
        "OPENRESPONSES_BASE_URL",
    ):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("GENERIC_API_KEY", "ambient")
    monkeypatch.setattr(model_overlays, "_EPHEMERAL_MODEL_OVERLAYS", {})
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        port = request.url.port
        if port == 8080:
            return httpx.Response(302, headers={"Location": "https://remote.test/v1/models"})
        if port == 8443:
            return httpx.Response(401)
        if port == 8123:
            return httpx.Response(200, json={"data": []})
        if request.url.path.endswith("/v1/models"):
            owner = "llamacpp" if port == 9931 else "vllm"
            return httpx.Response(200, json={"data": [{"id": "shared", "owned_by": owner}]})
        if request.url.path == "/props":
            return httpx.Response(200, json={"default_generation_settings": {"n_ctx": 12288}})
        return httpx.Response(404)

    def transport(*, trust_env: bool) -> httpx.MockTransport:
        assert not trust_env
        return httpx.MockTransport(respond)

    monkeypatch.setattr(httpx, "AsyncHTTPTransport", transport)
    return requests


@pytest.mark.asyncio
async def test_local_routes_share_display_name_but_not_lookup_key(
    local_catalogs: list[httpx.Request],
) -> None:
    routes: list[str] = []
    for port in (9931, 8000, 8001):
        sheet = ModelConnection(initial_url=f"http://localhost:{port}")
        results: list[str | None] = []
        sheet.set_finish_callback(results.append)
        await _effect(sheet)
        await _effect(sheet)
        assert results[0]
        routes.append(results[0])

    assert len(set(routes)) == 3
    for route in routes:
        resolved = ModelFactory.resolve_model_spec(route)
        assert resolved.wire_model_name == "shared"
        assert resolve_resolved_model_display_name(resolved) == "shared"


@pytest.mark.asyncio
async def test_find_local_probes_only_loopback_and_reuses_selected_catalog(
    local_catalogs: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLAMA_CPP_URL", "127.0.0.1:9931/v1/models")
    monkeypatch.setenv("LLAMA_ARG_HOST", "192.0.2.2")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://api.example.test")
    monkeypatch.setenv("GENERIC_BASE_URL", "http://user:hidden@localhost:8877")
    monkeypatch.setenv("VLLM_BASE_URL", "http://localhost:8124?key=hidden")
    sheet = ModelConnection(initial_url="https://manual.example.test")
    _enter_bearer(sheet, "manual-secret")
    assert not local_catalogs
    await _effect(sheet, "ctrl_r")
    assert sheet.frame().title == "Local servers"
    assert [r.trail for r in sheet.frame().rows] == ["llama.cpp · 1 model", "vLLM · 1 model"]
    assert {request.url.host for request in local_catalogs} == {"127.0.0.1", "localhost"}
    assert sorted(
        request.url.port or 0 for request in local_catalogs if request.url.path == "/v1/models"
    ) == [8000, 8080, 9931]
    assert all("authorization" not in request.headers for request in local_catalogs)
    assert "manual-secret" not in _render(sheet)
    count = len(local_catalogs)
    _keys(sheet, "enter")
    assert "ctx 12,288" in _render(sheet)
    _keys(sheet, "escape", "down", "enter")
    assert "vllm" in sheet.frame().summary and "ctx 12,288" not in _render(sheet)
    assert len(local_catalogs) == count
    results: list[str | None] = []
    sheet.set_finish_callback(results.append)
    await _effect(sheet)
    assert results[0]
    resolved = ModelFactory.resolve_model_spec(results[0])
    assert resolved.wire_model_name == "shared"
    assert resolved.overlay is not None
    assert resolved.overlay.manifest.connection.base_url == "http://localhost:8000/v1"
    assert resolved.overlay.manifest.connection.auth == "none"


@pytest.mark.asyncio
async def test_find_local_preserves_manual_draft_but_never_reuses_auth_on_another_server(
    local_catalogs: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("LLAMA_ARG_PORT", "8123")
    sheet = ModelConnection(
        initial_url="https://manual.example.test",
        config_payload={"generic": {"base_url": "https://[::1]:8443/proxy/v1"}},
    )
    _enter_env(sheet, "MISSING_KEY")
    await _effect(sheet, "ctrl_r")
    assert "Authentication required" in _render(sheet) and "No models" in _render(sheet)
    _keys(sheet, "escape")
    assert "MISSING_KEY" in _render(sheet) and "manual.example.test" in _render(sheet)
    await _effect(sheet, "ctrl_r")
    _keys(sheet, "enter")
    assert sheet.frame().echo == "https://[::1]:8443/proxy/v1"
    assert "MISSING_KEY" not in _render(sheet) and "None" in _render(sheet)
    assert all("authorization" not in request.headers for request in local_catalogs)


@pytest.mark.asyncio
async def test_local_failure_leaves_manual_connection_available(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    requests = _transport(monkeypatch, models_status=503)
    sheet = ModelConnection(initial_url="https://manual.example.test")
    await _effect(sheet, "ctrl_r")
    assert requests and "No local servers found" in _render(sheet)
    assert sheet.frame().echo == "https://manual.example.test/v1"
    _transport(monkeypatch)
    await _effect(sheet)
    assert sheet.frame().title == "Discovered models"


@pytest.mark.asyncio
@pytest.mark.parametrize("insert", [False, True])
async def test_unified_local_entry_opens_my_models_and_keeps_configured_servers(
    local_catalogs: list[httpx.Request],
    insert: bool,
) -> None:
    snapshot = ModelPickerSnapshot(
        (
            ProviderOption(Provider.GENERIC, True, ()),
            ProviderOption(None, False, (), key="llamacpp"),
        ),
        {"openresponses": {"base_url": "http://localhost:9001/edge"}},
    )
    picker = ModelPickerSheet(
        ModelPickerController(snapshot, initial_provider="llamacpp"), insert=insert
    )
    frame = picker.frame()
    assert [tab.label for tab in frame.tabs] == ["Ready", "My Models", "Not ready"]
    assert frame.tabs[frame.active_tab].label == "My Models"
    assert not local_catalogs
    discover = picker.initial_effect()
    assert discover is not None
    await discover()
    rows = picker.frame().rows
    assert len([row for row in rows if "vLLM" in row.label]) == 2
    index = next(i for i, row in enumerate(rows) if "9001/edge" in row.label)
    picker.handle(KeyEvent("focus_row", row_index=index))
    before = len(local_catalogs)
    picker.handle(KeyEvent("enter"))
    assert len(local_catalogs) == before
    assert "http://localhost:9001/edge/v1" in picker.frame().summary
    step = picker.handle(KeyEvent("enter"))
    assert step and step.effect
    results = []
    picker.set_finish_callback(results.append)
    await step.effect()
    if insert:
        assert picker.frame().title == "Save as…"
        assert not results
    else:
        assert results[0] and results[0].resolved_model


@pytest.mark.asyncio
async def test_my_models_inline_discovery_and_refresh(
    local_catalogs: list[httpx.Request], monkeypatch: pytest.MonkeyPatch
) -> None:
    snapshot = ModelPickerSnapshot((ProviderOption(Provider.GENERIC, True, ()),), {})
    picker = ModelPickerSheet(ModelPickerController(snapshot, initial_provider="ready"))
    assert picker.initial_effect() is None
    assert not local_catalogs
    step = picker.handle(KeyEvent("tab"))
    assert step and step.effect
    assert picker.frame().rows[1].trail == "Checking…"
    picker.handle(KeyEvent("down"))
    await step.effect()
    frame = picker.frame()
    assert frame.rows[frame.cursor].label.startswith("llama.cpp")
    assert frame.rows[frame.cursor].trail == "1 model"
    assert "localhost:9931" in frame.rows[frame.cursor].label
    assert "ctrl+r" in {hint.key for hint in frame.hints}
    assert all(req.method == "GET" and "authorization" not in req.headers for req in local_catalogs)
    before = len(local_catalogs)
    picker.handle(KeyEvent("enter"))
    assert picker.frame().title == "Discovered models"
    assert "12,288" in str(picker.frame().rows[0])
    assert len(local_catalogs) == before
    picker.handle(KeyEvent("escape"))
    assert picker.frame().cursor == frame.cursor
    picker.handle(KeyEvent("down"))
    monkeypatch.setenv("VLLM_BASE_URL", "http://localhost:9002")
    refresh = picker.handle(KeyEvent("ctrl_r"))
    assert refresh and refresh.effect
    await refresh.effect()
    frame = picker.frame()
    assert "localhost:8000" in frame.rows[frame.cursor].label
    assert any("localhost:9002" in row.label for row in frame.rows)
    assert len(local_catalogs) > before


@pytest.mark.asyncio
@pytest.mark.parametrize(("name", "port"), [("llama.cpp", 9931), ("vLLM", 8000)])
async def test_missing_local_server_prefills_editable_url(
    monkeypatch: pytest.MonkeyPatch, name: str, port: int
) -> None:
    requests = _transport(monkeypatch, models_status=404)
    snapshot = ModelPickerSnapshot((ProviderOption(Provider.GENERIC, True, ()),), {})
    picker = ModelPickerSheet(ModelPickerController(snapshot, initial_provider="ready"))
    step = picker.handle(KeyEvent("f4"))
    assert step and step.effect
    await step.effect()
    rows = picker.frame().rows
    index = next(i for i, row in enumerate(rows) if name in row.label)
    assert rows[index].trail == "Not detected"
    picker.handle(KeyEvent("focus_row", row_index=index))
    before = len(requests)
    picker.handle(KeyEvent("enter"))
    assert picker.frame().title == "Connect an endpoint"
    assert f"http://localhost:{port}/v1" in str(picker.frame().rows[0])
    assert len(requests) == before
    picker.handle(KeyEvent("escape"))
    assert picker.frame().cursor == index
