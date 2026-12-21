from __future__ import annotations

import json
import threading
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import TYPE_CHECKING
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest

from fast_agent.llm.llamacpp_discovery import (
    LlamaCppChatTemplateCaps,
    LlamaCppDiscoveredModel,
    LlamaCppDiscoveryError,
    LlamaCppModelListing,
    build_ephemeral_llamacpp_overlay,
    build_llamacpp_overlay_manifest,
    build_llamacpp_runtime_model_parameters,
    default_overlay_name_for_model,
    discover_llamacpp_models,
    interrogate_llamacpp_model,
    normalize_llamacpp_url,
)
from fast_agent.llm.model_display_name import resolve_resolved_model_display_name
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.model_overlays import (
    load_model_overlay_registry,
    write_model_overlay_manifest,
)
from fast_agent.llm.model_url_discovery import (
    build_ephemeral_model_url_overlay,
    discover_model_url_catalog,
    interrogate_model_url_model,
)
from fast_agent.llm.reasoning_effort import ReasoningEffortSetting

if TYPE_CHECKING:
    from collections.abc import Generator
    from pathlib import Path


def test_normalize_llamacpp_url_accepts_root_and_v1_urls() -> None:
    root = normalize_llamacpp_url("http://localhost:8080")
    assert root.server_url == "http://localhost:8080"
    assert root.request_base_url == "http://localhost:8080/v1"
    assert root.models_urls()[0] == "http://localhost:8080/v1/models"

    v1 = normalize_llamacpp_url("http://localhost:8080/v1")
    assert v1.server_url == "http://localhost:8080"
    assert v1.request_base_url == "http://localhost:8080/v1"
    assert v1.models_urls()[0] == "http://localhost:8080/v1/models"


def test_default_overlay_name_for_model_normalizes_model_leaf() -> None:
    assert default_overlay_name_for_model(" owner/ Qwen 3.5:Q4_K_M ") == (
        "llamacpp-qwen-3-5-q4-k-m"
    )


def test_build_llamacpp_overlay_manifest_omits_sampling_defaults_by_default() -> None:
    manifest = build_llamacpp_overlay_manifest(
        overlay_name="qwen-local",
        discovered_model=LlamaCppDiscoveredModel(
            listing=LlamaCppModelListing(
                model_id="unsloth/Qwen3.5-9B-GGUF",
                owned_by="llamacpp",
                training_context_window=262144,
            ),
            props_url="http://localhost:8080/props?model=unsloth%2FQwen3.5-9B-GGUF",
            runtime_context_window=75264,
            max_output_tokens=2048,
            temperature=0.800000011920929,
            top_k=40,
            top_p=0.949999988079071,
            min_p=0.05000000074505806,
            tokenizes=("text/plain", "image/jpeg", "image/png", "image/webp"),
            model_alias="Qwen local",
        ),
        base_url="http://localhost:8080/v1",
        auth="none",
        api_key_env=None,
        secret_ref=None,
        current=True,
    )

    payload = manifest.model_dump(mode="json", exclude_none=True)
    assert payload["provider"] == "openresponses"
    assert payload["connection"]["base_url"] == "http://localhost:8080/v1"
    assert payload["defaults"]["max_tokens"] == 2048
    assert "temperature" not in payload["defaults"]
    assert "top_k" not in payload["defaults"]
    assert "top_p" not in payload["defaults"]
    assert "min_p" not in payload["defaults"]
    assert payload["metadata"]["context_window"] == 75264
    assert payload["metadata"]["max_output_tokens"] == 2048
    assert payload["metadata"]["tokenizes"] == [
        "text/plain",
        "image/jpeg",
        "image/png",
        "image/webp",
    ]
    assert payload["picker"]["label"] == "Qwen local"
    assert payload["picker"]["description"] == "Imported from llama.cpp"


def test_build_llamacpp_overlay_manifest_can_include_sampling_defaults() -> None:
    manifest = build_llamacpp_overlay_manifest(
        overlay_name="qwen-local",
        discovered_model=LlamaCppDiscoveredModel(
            listing=LlamaCppModelListing(
                model_id="unsloth/Qwen3.5-9B-GGUF",
                owned_by="llamacpp",
                training_context_window=262144,
            ),
            props_url="http://localhost:8080/props?model=unsloth%2FQwen3.5-9B-GGUF",
            runtime_context_window=75264,
            max_output_tokens=2048,
            temperature=0.800000011920929,
            top_k=40,
            top_p=0.949999988079071,
            min_p=0.05000000074505806,
            tokenizes=("text/plain", "image/jpeg", "image/png", "image/webp"),
            model_alias="Qwen local",
        ),
        base_url="http://localhost:8080/v1",
        auth="none",
        api_key_env=None,
        secret_ref=None,
        current=True,
        include_sampling_defaults=True,
    )

    payload = manifest.model_dump(mode="json", exclude_none=True)
    assert payload["defaults"]["temperature"] == 0.8
    assert payload["defaults"]["top_k"] == 40
    assert payload["defaults"]["top_p"] == 0.95
    assert payload["defaults"]["min_p"] == 0.05


_ROUTER_MODEL_ID = "unsloth/Qwen3.5-9B-GGUF:Q4_K_M"
_QUALIFIED_PROPS = "/props?model=unsloth%2FQwen3.5-9B-GGUF%3AQ4_K_M"


@dataclass
class _RouterState:
    loaded: bool
    requests: list[tuple[str, str | None]] = field(default_factory=list)


@contextmanager
def _router_server(
    *,
    initially_loaded: bool,
    default_autoload: bool = True,
    replace_card_after_load: bool = False,
    props_context: int = 77056,
) -> Generator[tuple[str, _RouterState]]:
    state = _RouterState(loaded=initially_loaded)

    class _Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            state.requests.append((self.path, self.headers.get("Authorization")))

            if parsed.path == "/v1/models":
                primary = {
                    "id": (
                        "unrelated-model"
                        if state.loaded and replace_card_after_load
                        else _ROUTER_MODEL_ID
                    ),
                    "owned_by": "llamacpp",
                    "status": {"value": "loaded" if state.loaded else "unloaded"},
                    "context_length": 72000 if state.loaded else 65536,
                    "meta": {"n_ctx": 73000, "n_ctx_train": 262144} if state.loaded else {},
                }
                self._write_json(
                    {
                        "data": [
                            primary,
                            {
                                "id": "loaded-legacy",
                                "status": {
                                    "value": "loaded",
                                    # Another advertised origin, but the same local
                                    # listener so a regression can never contact a remote host.
                                    "args": [
                                        "--host",
                                        "localhost",
                                        "--port",
                                        str(server.server_address[1]),
                                    ],
                                },
                                "context_length": 32768,
                            },
                            {
                                "id": "stopped-preset",
                                "status": "unloaded",
                                "context_length": 16384,
                                "meta": {"n_ctx": 34567, "n_ctx_train": 131072},
                            },
                            {"id": "training-only", "meta": {"n_ctx_train": 4096}},
                        ]
                    }
                )
                return

            if parsed.path == "/props":
                query = parse_qs(parsed.query)
                if not query:
                    # An unqualified request succeeds but reports the router, not the model.
                    self._write_json({"role": "router", "model_alias": "llama-server"})
                    return
                autoload = query.get("autoload", [str(default_autoload).lower()])[0]
                if query.get("model") == [_ROUTER_MODEL_ID] and (
                    state.loaded or autoload == "true"
                ):
                    state.loaded = True
                    self._write_json(
                        {
                            "default_generation_settings": {
                                "n_ctx": props_context,
                                "params": {"n_predict": 2048},
                            }
                        }
                    )
                    return

            self.send_response(404)
            self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

        def _write_json(self, payload: object) -> None:
            body = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    thread = threading.Thread(
        target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}", state
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.asyncio
async def test_discover_llamacpp_router_context_uses_only_the_router_catalog() -> None:
    with _router_server(initially_loaded=True) as (url, state):
        catalog = await discover_llamacpp_models(url=url, api_key="test-token")
        assert state.requests == [("/v1/models", "Bearer test-token")]

    assert catalog.router_mode
    primary, loaded_legacy, stopped, training_only = catalog.models

    assert primary.runtime_context_window == primary.effective_context_window == 73000
    assert primary.training_context_window == 262144
    assert primary.configured_context_window is None

    assert loaded_legacy.runtime_context_window == loaded_legacy.effective_context_window == 32768
    assert loaded_legacy.training_context_window is None

    assert stopped.configured_context_window == stopped.effective_context_window == 16384
    assert stopped.training_context_window == 131072
    assert stopped.runtime_context_window is None

    assert training_only.effective_context_window == 4096


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("autoload", "server_default", "loads"),
    [(None, True, True), (True, False, True), (False, True, False), (None, False, False)],
)
async def test_interrogate_llamacpp_router_respects_autoload(
    autoload: bool | None, server_default: bool, loads: bool
) -> None:
    with _router_server(initially_loaded=False, default_autoload=server_default) as (url, state):
        catalog = await discover_llamacpp_models(url=url)
        assert not state.loaded
        assert catalog.models[0].effective_context_window == 65536
        assert catalog.models[0].runtime_context_window is None
        assert catalog.models[0].training_context_window is None

        if loads:
            discovered = await interrogate_llamacpp_model(
                catalog=catalog, model_id=_ROUTER_MODEL_ID, autoload=autoload
            )
            assert discovered.listing.training_context_window == 262144
            assert discovered.listing.runtime_context_window == 73000
            assert discovered.effective_context_window == 77056
            assert discovered.context_window_source == "runtime"
        else:
            with pytest.raises(LlamaCppDiscoveryError, match="HTTP 404"):
                await interrogate_llamacpp_model(
                    catalog=catalog, model_id=_ROUTER_MODEL_ID, autoload=autoload
                )

        assert state.loaded is loads
        props = (
            _QUALIFIED_PROPS
            if autoload is None
            else (f"{_QUALIFIED_PROPS}&autoload={str(autoload).lower()}")
        )
        assert [path for path, _ in state.requests] == [
            "/v1/models",
            props,
            *(["/v1/models"] if loads else []),
        ]


@pytest.mark.asyncio
async def test_interrogate_llamacpp_router_never_uses_an_unrelated_refreshed_card() -> None:
    with _router_server(initially_loaded=False, replace_card_after_load=True, props_context=0) as (
        url,
        _,
    ):
        catalog = await discover_llamacpp_models(url=url)
        discovered = await interrogate_llamacpp_model(catalog=catalog, model_id=_ROUTER_MODEL_ID)

    assert discovered.listing == catalog.models[0]
    assert discovered.effective_context_window == 65536
    assert discovered.context_window_source == "catalog"


def test_candidate_local_llamacpp_urls_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    from fast_agent.llm.llamacpp_discovery import (
        DEFAULT_LLAMA_CPP_URL,
        LEGACY_LLAMA_CPP_URL,
        candidate_local_llamacpp_urls,
    )

    monkeypatch.delenv("LLAMA_ARG_HOST", raising=False)
    monkeypatch.delenv("LLAMA_ARG_PORT", raising=False)

    assert DEFAULT_LLAMA_CPP_URL == "http://localhost:9931/v1"
    assert candidate_local_llamacpp_urls() == (
        "http://localhost:9931/v1",
        LEGACY_LLAMA_CPP_URL,
    )
    assert candidate_local_llamacpp_urls("http://127.0.0.1:7777") == ("http://127.0.0.1:7777/v1",)

    monkeypatch.setenv("LLAMA_ARG_HOST", "0.0.0.0")
    monkeypatch.setenv("LLAMA_ARG_PORT", "11435")
    assert candidate_local_llamacpp_urls() == (
        "http://localhost:11435/v1",
        "http://localhost:9931/v1",
        "http://localhost:8080/v1",
    )

    for ipv6_host in ("::1", "[::1]"):
        monkeypatch.setenv("LLAMA_ARG_HOST", ipv6_host)
        assert candidate_local_llamacpp_urls()[0] == "http://[::1]:11435/v1"


def test_props_urls_supports_autoload_false() -> None:
    from fast_agent.llm.llamacpp_discovery import normalize_llamacpp_url

    endpoints = normalize_llamacpp_url("http://localhost:9931/v1")
    assert endpoints.props_urls(model_id="org/model:Q4_K_M", autoload=False) == (
        "http://localhost:9931/props?model=org%2Fmodel%3AQ4_K_M&autoload=false",
    )


@pytest.mark.parametrize(
    ("raw_name", "expected_key"),
    [
        ("Inkling-2-Mini-IQ4_NL", "thinkingmachines/inkling-2-mini"),
        ("ggml-org/Inkling-2-Mini-GGUF:IQ4_NL", "thinkingmachines/inkling-2-mini"),
        ("unsloth/gemma-4-26B-A4B-it-GGUF:UD-Q4_K_XL", "google/gemma-4-26b-a4b-it"),
        ("unsloth/Qwen3.6-35B-A3B-GGUF:UD-Q4_K_XL", "qwen/qwen3.6-35b-a3b"),
        ("Muse-Glimmer-30B-Q4_K_M.gguf", "meta-models/muse-glimmer-30b"),
        ("Qwen3.6-27B-Q8_0.gguf", "qwen/qwen3.6-27b"),
    ],
)
def test_match_llamacpp_model_database_entry(raw_name: str, expected_key: str) -> None:
    from fast_agent.llm.llamacpp_discovery import match_llamacpp_model_database_entry

    matched = match_llamacpp_model_database_entry(raw_name)
    assert matched is not None
    assert matched[0] == expected_key


def test_build_llamacpp_runtime_model_parameters_merges_db_and_live_server(
    tmp_path: Path,
) -> None:
    from fast_agent.llm.model_overlays import (
        clear_ephemeral_model_overlays,
        register_ephemeral_model_overlay,
    )

    discovered = LlamaCppDiscoveredModel(
        listing=LlamaCppModelListing(
            model_id="Inkling-2-Mini-IQ4_NL",
            owned_by="llamacpp",
            training_context_window=1048576,
            status="loaded",
        ),
        props_url="http://localhost:9931/props",
        runtime_context_window=32768,
        max_output_tokens=None,
        temperature=0.7,
        top_k=40,
        top_p=0.95,
        min_p=0.05,
        tokenizes=("text/plain", "image/jpeg", "image/png", "image/webp"),
        model_alias="Inkling-2-Mini-IQ4_NL",
        chat_template_caps=LlamaCppChatTemplateCaps(
            supports_tools=True,
            supports_parallel_tool_calls=True,
            supports_reasoning_effort=True,
            reasoning_effort_levels=("none", "low", "medium", "high"),
        ),
        matched_database_model="thinkingmachines/inkling-2-mini",
    )

    params = build_llamacpp_runtime_model_parameters(discovered)
    assert params.context_window == 32768
    assert params.json_mode == "schema"
    assert params.structured_tool_policy == "defer"
    assert params.reasoning == "reasoning_content"
    assert "image/png" in params.tokenizes
    assert params.reasoning_effort_spec is not None
    assert params.reasoning_effort_spec.allowed_efforts == ["none", "low", "medium", "high"]

    overlay = build_ephemeral_llamacpp_overlay(
        discovered_model=discovered,
        base_url="http://localhost:9931/v1",
    )
    try:
        register_ephemeral_model_overlay(overlay)
        registry = load_model_overlay_registry()
        loaded = registry.by_name().get(overlay.name)
        assert loaded is not None
        assert loaded.build_model_parameters() == params
        resolved = ModelFactory.resolve_model_spec(overlay.name)
        assert resolve_resolved_model_display_name(resolved) == "Inkling-2-Mini-IQ4_NL"
    finally:
        clear_ephemeral_model_overlays()

    # The local llama.cpp import path uses this same manifest without the live override.
    write_model_overlay_manifest(overlay.manifest, home=tmp_path)
    imported = load_model_overlay_registry(home=tmp_path).by_name()[overlay.name]
    imported_params = imported.build_model_parameters()
    assert imported_params is not None
    assert imported_params.reasoning_effort_spec == params.reasoning_effort_spec


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("caps", "selectable"),
    [
        pytest.param(
            {
                "supports_reasoning_effort": False,
                "reasoning_effort_levels": [],
                "reasoning_effort_rejected": [],
                "supports_preserve_reasoning": False,
            },
            None,
            id="real-gemma-no-effort-selector",
        ),
        pytest.param(
            {
                "supports_reasoning_effort": True,
                "reasoning_effort_levels": ["low", "medium", "max"],
                "reasoning_effort_rejected": ["high"],
                "supports_preserve_reasoning": True,
            },
            "effort",
            id="live-effort-levels",
        ),
        pytest.param(
            {"supports_preserve_reasoning": True},
            "toggle",
            id="preserve-only-is-unknown-effort",
        ),
        pytest.param(None, "toggle", id="old-endpoint-profile-fallback"),
    ],
)
async def test_model_url_overlay_reopen_keeps_live_reasoning_capabilities(
    tmp_path: Path,
    caps: dict[str, object] | None,
    selectable: str | None,
) -> None:
    model_id = "gemma-4-26B-A4B-it"

    def reply(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": model_id, "owned_by": "llamacpp"}]})
        if request.url.path == "/props":
            props: dict[str, object] = {
                "default_generation_settings": {"n_ctx": 65536},
                "chat_template": "{% set enable_thinking = enable_thinking | default(false) %}",
            }
            if caps is not None:
                props["chat_template_caps"] = caps
            return httpx.Response(200, json=props)
        return httpx.Response(404)

    transport = httpx.MockTransport(reply)
    catalog = await discover_model_url_catalog(
        "http://localhost:9931",
        allow_implicit_auth=False,
        transport=transport,
    )
    discovered = await interrogate_model_url_model(
        catalog=catalog,
        model_id=model_id,
        transport=transport,
    )
    assert discovered.matched_database_model == "google/gemma-4-26b-a4b-it"
    live = build_ephemeral_model_url_overlay(discovered=discovered, catalog=catalog)
    live_params = live.build_model_parameters()
    assert live_params is not None
    live_spec = live_params.reasoning_effort_spec
    if selectable is None:
        assert live_spec is None
    else:
        assert live_spec is not None
        assert live_spec.kind == selectable
        if selectable == "effort":
            assert live_spec.allowed_efforts == ["low", "medium", "max"]
            assert live_spec.default == ReasoningEffortSetting(kind="effort", value="medium")

    saved_manifest = live.manifest.model_copy(update={"name": "my-gemma"})
    saved_path = write_model_overlay_manifest(saved_manifest, home=tmp_path)
    if caps is None or "supports_reasoning_effort" not in caps:
        assert "reasoning_effort_spec" not in saved_path.read_text()
    reopened = load_model_overlay_registry(home=tmp_path).by_name()["my-gemma"]
    reopened_params = reopened.build_model_parameters()
    assert reopened_params is not None
    assert reopened_params.reasoning == live_params.reasoning == "reasoning_content"
    assert reopened_params.reasoning_effort_spec == live_spec


def test_llamacpp_preserve_reasoning_is_not_a_reasoning_selector(tmp_path: Path) -> None:
    discovered = LlamaCppDiscoveredModel(
        listing=LlamaCppModelListing(
            model_id="unmatched-local-template",
            owned_by=None,
            training_context_window=None,
        ),
        props_url="http://localhost:9931/props",
        runtime_context_window=32768,
        max_output_tokens=2048,
        temperature=None,
        top_k=None,
        top_p=None,
        min_p=None,
        tokenizes=("text/plain",),
        model_alias=None,
        chat_template_caps=LlamaCppChatTemplateCaps(supports_preserve_reasoning=True),
    )
    overlay = build_ephemeral_llamacpp_overlay(
        discovered_model=discovered,
        base_url="http://localhost:9931/v1",
    )
    write_model_overlay_manifest(overlay.manifest, home=tmp_path)
    reopened = load_model_overlay_registry(home=tmp_path).by_name()[overlay.name]
    for candidate in (overlay, reopened):
        params = candidate.build_model_parameters()
        assert params is not None
        assert params.reasoning_effort_spec is None
        assert params.reasoning is None


@pytest.mark.asyncio
async def test_openresponses_inlines_local_file_image_as_data_uri(tmp_path) -> None:
    import base64

    from fast_agent.llm.provider.openai.openresponses import OpenResponsesLLM

    img_path = tmp_path / "sample.png"
    raw_png = b"\x89PNG\r\n\x1a\nfake-png-bytes"
    img_path.write_bytes(raw_png)

    llm = OpenResponsesLLM.__new__(OpenResponsesLLM)
    part = {"type": "input_image", "image_url": img_path.as_uri()}
    from typing import Any, cast

    normalized, uploaded = await llm._normalize_input_image_part(cast("Any", None), part)

    assert uploaded is False
    expected_b64 = base64.b64encode(raw_png).decode("ascii")
    assert normalized["image_url"] == f"data:image/png;base64,{expected_b64}"


def test_parse_models_payload_reads_meta_n_ctx_into_runtime_context_window() -> None:
    from fast_agent.llm.llamacpp_discovery import _parse_models_payload

    payload = {
        "data": [
            {
                "id": "ggml-org/Inkling-2-Mini-GGUF:IQ4_NL",
                "owned_by": "llamacpp",
                "meta": {"n_ctx": 65536, "n_ctx_train": 1048576},
            }
        ]
    }
    models, router_mode = _parse_models_payload(payload)
    assert router_mode is False
    assert len(models) == 1
    assert models[0].runtime_context_window == 65536
    assert models[0].training_context_window == 1048576
    assert models[0].effective_context_window == 65536


def test_build_llamacpp_overlay_manifest_persists_matched_profile_and_omits_unbounded_max_tokens() -> (
    None
):
    from fast_agent.llm.llamacpp_discovery import (
        LlamaCppDiscoveredModel,
        LlamaCppModelListing,
        build_llamacpp_overlay_manifest,
    )

    discovered = LlamaCppDiscoveredModel(
        listing=LlamaCppModelListing(
            model_id="ggml-org/Inkling-2-Mini-GGUF:IQ4_NL",
            owned_by="llamacpp",
            training_context_window=1048576,
            runtime_context_window=65536,
        ),
        props_url="http://localhost:9931/props",
        runtime_context_window=65536,
        max_output_tokens=None,
        temperature=0.7,
        top_k=40,
        top_p=0.95,
        min_p=0.05,
        tokenizes=("text/plain",),
        model_alias=None,
        matched_database_model="thinkingmachines/inkling-2-mini",
    )

    manifest = build_llamacpp_overlay_manifest(
        overlay_name="inkling-local",
        discovered_model=discovered,
        base_url="http://localhost:9931/v1",
        auth="none",
        api_key_env=None,
        secret_ref=None,
        current=True,
    )
    assert manifest.profile == "thinkingmachines/inkling-2-mini"
    assert manifest.metadata.context_window == 65536
    assert manifest.metadata.max_output_tokens is None
    assert manifest.defaults.max_tokens is None
    assert manifest.defaults.temperature is None
