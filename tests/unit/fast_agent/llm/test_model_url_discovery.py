from __future__ import annotations

import asyncio
import inspect
import json
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import httpx
import pytest
import typer
from openai._models import FinalRequestOptions

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.cli.commands.go import (
    _resolve_model_url_model,
    _resolve_model_url_options,
    _select_model_url_listing,
)
from fast_agent.cli.constants import GO_SPECIFIC_OPTIONS
from fast_agent.config import GenericSettings, HuggingFaceSettings, Settings
from fast_agent.context import Context
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.model_display_name import resolve_llm_display_name
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.model_overlays import (
    LoadedModelOverlay,
    ModelOverlayConnection,
    ModelOverlayManifest,
    clear_ephemeral_model_overlays,
    register_ephemeral_model_overlay,
    serialize_model_overlay_manifest,
)
from fast_agent.llm.model_url_discovery import (
    ModelUrlDiscoveryError,
    build_ephemeral_model_url_overlay,
    discover_model_url_catalog,
    interrogate_model_url_model,
    is_huggingface_endpoint_url,
    normalize_model_url,
    resolve_model_url_auth,
)
from fast_agent.llm.provider.openai.llm_generic import GenericLLM
from fast_agent.llm.provider.openai.llm_huggingface import HuggingFaceLLM
from fast_agent.llm.provider.openai.openresponses import OpenResponsesLLM
from fast_agent.llm.provider_types import Provider
from fast_agent.mcp.prompt import Prompt
from fast_agent.ui.live.model_overlay_save import ModelOverlaySave
from fast_agent.ui.live.sheet_host import KeyEvent

if TYPE_CHECKING:
    from collections.abc import AsyncIterator, Iterator


@pytest.fixture(autouse=True)
def _clean_ephemeral_overlays() -> Iterator[None]:
    clear_ephemeral_model_overlays()
    yield
    clear_ephemeral_model_overlays()


def _mock_transport(
    routes: dict[str, tuple[int, object]],
) -> tuple[httpx.MockTransport, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        key = request.url.path
        if request.url.query:
            query_key = f"{key}?{request.url.query.decode('utf-8')}"
            if query_key in routes:
                status, body = routes[query_key]
                return httpx.Response(status, json=body)
        if key in routes:
            status, body = routes[key]
            return httpx.Response(status, json=body)
        return httpx.Response(404, json={"detail": "not found"})

    return httpx.MockTransport(handler), seen


def _vllm_transport(
    model_id: str, *, max_model_len: int, root: str | None = None
) -> httpx.MockTransport:
    entry = {"id": model_id, "owned_by": "vllm", "max_model_len": max_model_len}
    if root is not None:
        entry["root"] = root
    transport, _ = _mock_transport({"/v1/models": (200, {"data": [entry]})})
    return transport


@pytest.mark.parametrize(
    ("url", "server_url"),
    [
        (
            "https://abc123.endpoints.huggingface.cloud",
            "https://abc123.endpoints.huggingface.cloud",
        ),
        (
            "https://abc123.endpoints.huggingface.cloud/v1/",
            "https://abc123.endpoints.huggingface.cloud",
        ),
        ("demo.endpoints.huggingface.cloud", "https://demo.endpoints.huggingface.cloud"),
        ("demo.endpoints.huggingface.cloud.", "https://demo.endpoints.huggingface.cloud."),
        ("https://example.test/proxy/models/v1/models/", "https://example.test/proxy/models"),
        ("http://localhost:8080/proxy/models", "http://localhost:8080/proxy"),
    ],
    ids=[
        "bare",
        "versioned",
        "schemeless",
        "schemeless-trailing-dot",
        "pasted-versioned-catalog",
        "pasted-legacy-catalog",
    ],
)
def test_normalize_model_url(url: str, server_url: str) -> None:
    endpoint = normalize_model_url(url)
    assert endpoint.server_url == server_url
    assert endpoint.request_base_url == f"{server_url}/v1"


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://abc123.endpoints.huggingface.cloud/v1", True),
        ("https://ABC123.ENDPOINTS.HUGGINGFACE.CLOUD", True),
        ("http://localhost:8000/v1", False),
        ("https://router.huggingface.co/v1", False),
        ("demo.endpoints.huggingface.cloud", True),
        ("demo.endpoints.huggingface.cloud.", True),
        ("https://demo.endpoints.huggingface.cloud./v1", True),
        ("https://demo.endpoints.huggingface.cloud.evil.com/v1", False),
    ],
    ids=[
        "dedicated",
        "uppercase",
        "localhost",
        "router",
        "schemeless",
        "trailing-dot",
        "trailing-dot-with-version",
        "lookalike",
    ],
)
def test_hf_endpoint_detection(url: str, expected: bool) -> None:
    assert is_huggingface_endpoint_url(url) is expected


@pytest.mark.parametrize(
    ("cli_token", "key_env", "hf_token", "configured", "source", "token", "connection_auth"),
    [
        (
            "Bearer hf_from_cli_flag",
            "CUSTOM_EP_KEY",
            "hf_from_env",
            True,
            "model_auth",
            "hf_from_cli_flag",
            (None, None, "hf_from_cli_flag"),
        ),
        (
            None,
            "CUSTOM_EP_KEY",
            "hf_from_env",
            True,
            "api_key_env",
            "hf_from_custom_env",
            ("env", "CUSTOM_EP_KEY", None),
        ),
        (None, None, "hf_from_env", True, "hf_token_env", "hf_from_env", ("env", "HF_TOKEN", None)),
        (
            None,
            None,
            None,
            True,
            "hf_secrets_file",
            "hf_from_secrets_yaml",
            (None, None, "hf_from_secrets_yaml"),
        ),
        (None, None, None, False, "none", None, ("none", None, None)),
    ],
    ids=["explicit-bearer", "custom-env", "hf-token", "secrets-file", "never-use-hub-cache"],
)
def test_auth_precedence_for_hf_endpoints_is_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
    cli_token: str | None,
    key_env: str | None,
    hf_token: str | None,
    configured: bool,
    source: str,
    token: str | None,
    connection_auth: tuple[str | None, str | None, str | None],
) -> None:
    settings = (
        Settings(hf=HuggingFaceSettings(api_key="hf_from_secrets_yaml"))
        if configured
        else Settings()
    )
    if hf_token is None:
        monkeypatch.delenv("HF_TOKEN", raising=False)
    else:
        monkeypatch.setenv("HF_TOKEN", hf_token)
    monkeypatch.setenv("CUSTOM_EP_KEY", "hf_from_custom_env")
    monkeypatch.setattr(
        "fast_agent.utils.huggingface_hub.get_huggingface_hub_token",
        lambda: "hf_from_cache_must_not_be_used",
    )

    auth = resolve_model_url_auth(
        "https://6b020222f37d8c631304ae17.endpoints.huggingface.cloud/v1",
        model_auth=cli_token,
        api_key_env=key_env,
        config=settings,
    )
    assert auth.provider is Provider.HUGGINGFACE
    assert auth.source == source
    assert auth.token == token
    assert auth.overlay_connection_auth() == connection_auth
    if token is not None:
        assert token not in repr(auth)


def test_auth_precedence_for_non_hf_endpoints(monkeypatch: pytest.MonkeyPatch) -> None:
    url = "http://localhost:8000/v1"
    monkeypatch.delenv("GENERIC_API_KEY", raising=False)

    unauth = resolve_model_url_auth(url)
    assert unauth.provider is Provider.GENERIC
    assert unauth.source == "none"
    assert unauth.token is None
    assert unauth.overlay_connection_auth() == ("none", None, None)

    monkeypatch.setenv("GENERIC_API_KEY", "generic_secret")
    with_env = resolve_model_url_auth(url)
    assert with_env.provider is Provider.GENERIC
    assert with_env.source == "generic_api_key_env"
    assert with_env.token == "generic_secret"
    assert with_env.overlay_connection_auth() == ("env", "GENERIC_API_KEY", None)

    with pytest.raises(ModelUrlDiscoveryError, match="MISSING_VAR"):
        resolve_model_url_auth(url, api_key_env="MISSING_VAR")


@pytest.mark.asyncio
async def test_discover_hf_vllm_endpoint_builds_custom_inkling_overlay(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    url = "https://6b020222f37d8c631304ae17.endpoints.huggingface.cloud"
    transport, requests = _mock_transport(
        {
            "/v1/models": (
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": "thinkingmachines/Inkling-2-Mini",
                            "owned_by": "vllm",
                            "root": "thinkingmachines/Inkling-2-Mini",
                            "max_model_len": 196608,
                        }
                    ],
                },
            ),
            "/version": (200, {"version": "0.11.2"}),
        }
    )

    catalog = await discover_model_url_catalog(
        url,
        model_auth="Bearer hf_live_secret_token",
        transport=transport,
    )
    assert catalog.server_kind == "vllm"
    assert catalog.server_version == "0.11.2"
    assert catalog.auth.provider is Provider.HUGGINGFACE
    assert requests[0].headers["Authorization"] == "Bearer hf_live_secret_token"

    discovered = await interrogate_model_url_model(
        catalog=catalog,
        model_id="thinkingmachines/Inkling-2-Mini",
        transport=transport,
    )
    assert discovered.matched_database_model == "thinkingmachines/inkling-2-mini"
    assert discovered.effective_context_window == 196_608

    overlay = build_ephemeral_model_url_overlay(discovered=discovered, catalog=catalog)
    assert overlay.provider is Provider.HUGGINGFACE
    assert overlay.manifest.profile == "thinkingmachines/inkling-2-mini"
    assert "hf_live_secret_token" not in serialize_model_overlay_manifest(overlay.manifest)
    assert "hf_live_secret_token" not in repr(overlay)

    register_ephemeral_model_overlay(overlay)
    resolved = ModelFactory.resolve_model_spec(f"{overlay.name}?reasoning=medium")
    assert resolved.source == "overlay"
    assert resolved.provider is Provider.HUGGINGFACE
    assert resolved.context_window == 196_608
    assert resolved.overlay_name == "vllm-inkling-2-mini"
    assert resolved.wire_model_name == "thinkingmachines/Inkling-2-Mini"

    llm = ModelFactory.create_factory_for_resolved_model(resolved)(
        agent=LlmAgent(AgentConfig(name="vllm-hf")),
        context=Context(config=Settings()),
    )
    assert isinstance(llm, HuggingFaceLLM)
    assert resolve_llm_display_name(llm) == "Inkling-2-Mini"
    assert llm._base_url() == "https://6b020222f37d8c631304ae17.endpoints.huggingface.cloud/v1"
    assert llm._api_key() == "hf_live_secret_token"
    assert llm._get_model_stream_mode("thinkingmachines/Inkling-2-Mini") == "openai"
    assert llm._preserves_raw_reasoning_history("thinkingmachines/Inkling-2-Mini") is True

    request = llm._prepare_api_request(
        [{"role": "user", "content": "hello"}],
        None,
        llm.default_request_params,
    )
    assert request["model"] == "thinkingmachines/Inkling-2-Mini"
    assert request["reasoning_effort"] == "medium"
    assert "max_tokens" not in request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "wire_id", "root", "engine"),
    [
        (
            "https://example.endpoints.huggingface.cloud",
            "meta-models/Muse-Glimmer-1.5-30B-NVFP4",
            "/repository",
            "vllm",
        ),
        ("http://localhost:8000", "local-alias", "meta-models/Muse-Glimmer-1.5-30B", "vllm"),
        ("http://localhost:8080", "Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", None, "llamacpp"),
    ],
)
async def test_glimmer_15_discovery_keeps_wire_id_and_live_limits(
    url: str, wire_id: str, root: str | None, engine: str
) -> None:
    if engine == "vllm":
        transport = _vllm_transport(wire_id, max_model_len=65_536, root=root)
    else:
        transport, _ = _mock_transport(
            {
                "/v1/models": (200, {"data": [{"id": wire_id, "owned_by": engine}]}),
                "/props": (200, {"default_generation_settings": {"n_ctx": 65_536}}),
            }
        )
    catalog = await discover_model_url_catalog(url, model_auth="Bearer test", transport=transport)
    discovered = await interrogate_model_url_model(
        catalog=catalog, model_id=wire_id, transport=transport
    )
    assert discovered.server_kind == engine
    overlay = build_ephemeral_model_url_overlay(discovered=discovered, catalog=catalog)
    register_ephemeral_model_overlay(overlay)
    resolved = ModelFactory.resolve_model_spec(f"{overlay.name}?reasoning=high")
    assert resolved.context_window == 65_536
    assert resolved.max_output_tokens == 65_536
    assert resolved.resolve_ptc_enabled() is False
    llm = ModelFactory.create_factory_for_resolved_model(resolved)(
        agent=LlmAgent(AgentConfig(name="glimmer-discovery")),
        context=Context(config=Settings()),
    )
    assert isinstance(llm, (GenericLLM, HuggingFaceLLM))
    request = llm._prepare_api_request(
        [{"role": "user", "content": "hello"}], None, llm.default_request_params
    )
    assert request["model"] == wire_id
    assert request["extra_body"]["chat_template_kwargs"] == {"reasoning_effort": "high"}
    assert "reasoning_effort" not in request


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wire_id", "root", "query"),
    [
        ("mistralai/NemoChonk-Nano-95B-A7B-Preview", None, ""),
        ("nano", "mistralai/NemoChonk-Nano-95B-A7B-Preview", ""),
        ("./mistral-5-nano-mxfp4", None, "profile=mistralai/NemoChonk-Nano-95B-A7B-Preview"),
    ],
)
async def test_vllm_nemochonk_effort_preserves_served_name_and_limits(
    wire_id: str, root: str | None, query: str
) -> None:
    transport = _vllm_transport(wire_id, max_model_len=65_536, root=root)
    catalog = await discover_model_url_catalog("http://localhost:8000", transport=transport)
    discovered = await interrogate_model_url_model(
        catalog=catalog, model_id=wire_id, transport=transport
    )
    overlay = build_ephemeral_model_url_overlay(discovered=discovered, catalog=catalog)
    register_ephemeral_model_overlay(overlay)
    spec = overlay.name + (f"?{query}" if query else "")
    prefix = spec + ("&" if query else "?")
    resolved = ModelFactory.resolve_model_spec(spec)
    assert resolved.context_window == 65_536
    assert resolved.max_output_tokens == 65_536
    assert resolved.model_params is not None
    assert "image/png" in resolved.model_params.tokenizes
    assert resolved.resolve_ptc_enabled() is True
    assert ModelFactory.resolve_model_spec(prefix + "ptc=off").resolve_ptc_enabled() is False

    context = Context(config=Settings())
    agent = LlmAgent(AgentConfig("nano"), context=context)
    for effort in (None, "high"):
        factory = ModelFactory.create_factory(prefix + f"reasoning={effort}" if effort else spec)
        llm = factory(agent, context=context)
        assert isinstance(llm, GenericLLM)
        request = llm._prepare_api_request([], None, llm.default_request_params)
        assert request["model"] == wire_id
        assert "max_tokens" not in request
        if effort is None:
            assert "reasoning_effort" not in request
        else:
            assert request["reasoning_effort"] == effort


@pytest.mark.asyncio
@pytest.mark.parametrize("modalities", [["text"], ["text", "image"]])
async def test_vllm_gateway_modalities_take_priority_over_explicit_profile(
    modalities: list[str],
) -> None:
    card = {
        "id": "served",
        "owned_by": "vllm",
        "architecture": {"input_modalities": modalities},
    }
    transport, _ = _mock_transport({"/v1/models": (200, {"data": [card]})})
    catalog = await discover_model_url_catalog("http://localhost:8000", transport=transport)
    discovered = await interrogate_model_url_model(
        catalog=catalog, model_id="served", transport=transport
    )
    overlay = build_ephemeral_model_url_overlay(discovered=discovered, catalog=catalog)
    register_ephemeral_model_overlay(overlay)
    resolved = ModelFactory.resolve_model_spec(
        f"{overlay.name}?profile=mistralai/NemoChonk-Nano-95B-A7B-Preview"
    )
    assert resolved.model_params is not None
    assert ("image/png" in resolved.model_params.tokenizes) == ("image" in modalities)


@pytest.mark.asyncio
async def test_discover_vllm_matches_model_database_by_root_and_overrides_context(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GENERIC_API_KEY", raising=False)
    transport, _ = _mock_transport(
        {
            "/v1/models": (
                200,
                {
                    "data": [
                        {
                            "id": "my-served-inkling",
                            "owned_by": "vllm",
                            "root": "/models/thinkingmachines/Inkling-2-Mini",
                            "max_model_len": 131072,
                        }
                    ]
                },
            ),
        }
    )

    catalog = await discover_model_url_catalog("http://localhost:8000", transport=transport)
    assert catalog.server_kind == "vllm"
    assert catalog.server_version is None
    assert catalog.auth.provider is Provider.GENERIC

    discovered = await interrogate_model_url_model(
        catalog=catalog,
        model_id="my-served-inkling",
        transport=transport,
    )
    assert discovered.matched_database_model == "thinkingmachines/inkling-2-mini"

    overlay = build_ephemeral_model_url_overlay(discovered=discovered, catalog=catalog)
    params = overlay.build_model_parameters()
    assert params is not None
    assert params.context_window == 131_072
    assert params.default_provider is Provider.GENERIC
    base_params = ModelDatabase.get_model_params("thinkingmachines/inkling-2-mini")
    assert base_params is not None
    assert params.reasoning == base_params.reasoning


@pytest.mark.asyncio
async def test_discover_llamacpp_via_model_url_reads_props_and_n_ctx(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GENERIC_API_KEY", raising=False)
    transport, _ = _mock_transport(
        {
            "/v1/models": (
                200,
                {
                    "data": [
                        {
                            "id": "unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
                            "owned_by": "llamacpp",
                            "meta": {"n_ctx_train": 262144},
                        }
                    ]
                },
            ),
            "/props": (
                200,
                {
                    "default_generation_settings": {
                        "n_ctx": 65536,
                        "params": {"n_predict": 4096},
                    },
                    "model_alias": "Qwen3.5-9B",
                    "modalities": {"vision": True, "audio": False},
                },
            ),
        }
    )

    catalog = await discover_model_url_catalog("http://localhost:8080/v1", transport=transport)
    assert catalog.server_kind == "llamacpp"

    discovered = await interrogate_model_url_model(
        catalog=catalog,
        model_id="unsloth/Qwen3.5-9B-GGUF:Q4_K_M",
        transport=transport,
    )
    assert discovered.effective_context_window == 65_536
    assert discovered.max_output_tokens == 4096
    assert discovered.tokenizes is not None
    assert "image/png" in discovered.tokenizes


@pytest.mark.asyncio
async def test_discover_generic_openai_compatible_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GENERIC_API_KEY", raising=False)
    transport, _ = _mock_transport(
        {
            "/v1/models": (
                200,
                {"data": [{"id": "acme/custom-model-v1", "owned_by": "acme"}]},
            ),
        }
    )

    catalog = await discover_model_url_catalog("http://127.0.0.1:9000", transport=transport)
    assert catalog.server_kind == "generic"
    assert catalog.auth.provider is Provider.GENERIC

    discovered = await interrogate_model_url_model(
        catalog=catalog,
        model_id="acme/custom-model-v1",
        transport=transport,
    )
    assert discovered.matched_database_model is None
    overlay = build_ephemeral_model_url_overlay(discovered=discovered, catalog=catalog)
    params = overlay.build_model_parameters()
    assert params is not None
    assert params.context_window == 32_768
    assert params.default_provider is Provider.GENERIC


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "auth", "expected_hints"),
    [
        (
            "https://demo.endpoints.huggingface.cloud/v1",
            "hf_super_secret_should_not_appear",
            ["HF_TOKEN", "hf.api_key", "fastagent.secrets.yaml"],
        ),
        ("https://llm.example.test/v1", None, ["GENERIC_API_KEY"]),
    ],
    ids=["hf-explicit-secret", "generic-no-auth"],
)
async def test_discover_401_errors_are_actionable_and_never_leak_secrets(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    auth: str | None,
    expected_hints: list[str],
) -> None:
    monkeypatch.delenv("HF_TOKEN", raising=False)
    monkeypatch.delenv("GENERIC_API_KEY", raising=False)
    transport, _ = _mock_transport({"/v1/models": (401, {"error": "Unauthorized"})})
    with pytest.raises(ModelUrlDiscoveryError) as exc:
        await discover_model_url_catalog(url, model_auth=auth, transport=transport)
    message = str(exc.value)
    for hint in ["401", "--model-auth", "--model-api-key-env", *expected_hints]:
        assert hint in message
    assert "hf_super_secret_should_not_appear" not in message


@pytest.mark.parametrize(
    ("url", "auth", "key_env", "local", "base_url", "error"),
    [
        (None, "tok", None, False, None, "Requires --model-url"),
        (None, None, "MY_KEY", False, None, "Requires --model-url"),
        ("http://localhost:8000", None, None, True, None, "Cannot be combined with --local"),
        (
            "http://localhost:8000",
            None,
            None,
            False,
            "http://localhost:8000/v1",
            "Cannot be combined with --base-url",
        ),
        (
            "https://llm.example.com/v1",
            "Bearer secret",
            "MY_ENDPOINT_KEY",
            False,
            None,
            "--model-api-key-env",
        ),
    ],
    ids=[
        "auth-needs-url",
        "key-env-needs-url",
        "local-conflict",
        "base-url-conflict",
        "auth-and-key-env",
    ],
)
def test_invalid_model_url_options(
    url: str | None,
    auth: str | None,
    key_env: str | None,
    local: bool,
    base_url: str | None,
    error: str,
) -> None:
    with pytest.raises(typer.BadParameter, match=error):
        _resolve_model_url_options(
            url,
            model_auth=auth,
            model_api_key_env=key_env,
            local=local,
            base_url=base_url,
            model=None,
            force_model_picker=False,
        )


def test_go_cli_model_url_option_validation_and_routing() -> None:
    assert "--model-url" in GO_SPECIFIC_OPTIONS
    assert "--model-auth" in GO_SPECIFIC_OPTIONS
    assert "--model-api-key-env" in GO_SPECIFIC_OPTIONS

    assert (
        _resolve_model_url_options(
            " https://demo.endpoints.huggingface.cloud ",
            model_auth="Bearer secret",
            model_api_key_env=None,
            local=False,
            base_url=None,
            model="?reasoning=high",
            force_model_picker=False,
        )
        == "https://demo.endpoints.huggingface.cloud"
    )


@pytest.mark.parametrize(
    ("alias", "root"),
    [
        ("new:local", "example/Uncatalogued-Model"),
        ("oss:local", "openai/gpt-oss-120b"),
        ("nano:local", "mistralai/NemoChonk-Nano-95B-A7B-Preview"),
        ("glimmer:local", "meta-models/Muse-Glimmer-1.5-30B"),
    ],
)
def test_model_url_responses_preserves_alias_and_sends_only_explicit_effort(
    monkeypatch: pytest.MonkeyPatch, alias: str, root: str
) -> None:
    transport = _vllm_transport(alias, max_model_len=65536, root=root)

    async def discover(url: str, **kwargs: object):
        return await discover_model_url_catalog(url, transport=transport, allow_implicit_auth=False)

    monkeypatch.setattr("fast_agent.llm.model_url_discovery.discover_model_url_catalog", discover)
    spec = _resolve_model_url_model(
        model_url="http://localhost:8000",
        model_api="responses",
        model_auth=None,
        model_api_key_env=None,
        requested_model=None,
        config_path=None,
        quiet=True,
    )
    agent = LlmAgent(AgentConfig("vllm"), context=Context(config=Settings()))
    for query, expected in [("", None), ("?reasoning=high", {"effort": "high"})]:
        llm = ModelFactory.create_factory(spec + query)(agent)
        assert isinstance(llm, OpenResponsesLLM)
        args = llm._build_response_args([], llm.default_request_params, None)
        assert args["model"] == alias
        assert args["store"] is False
        assert args.get("reasoning") == expected
        assert not {"reasoning_effort", "max_output_tokens", "include"} & args.keys()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("root", "profile", "encrypted"),
    [
        ("gpt-5-mini", None, True),
        ("gemini-2.5-pro", None, True),
        ("claude-sonnet-4-6", None, True),
        ("deepseek-v4-pro", None, False),
        ("example/Uncatalogued-Model", "gpt-5-mini", True),
        ("gpt-5-mini", "openai/gpt-oss-120b", False),
    ],
)
async def test_model_url_responses_uses_effective_profile_for_replay(
    root: str, profile: str | None, encrypted: bool
) -> None:
    transport = _vllm_transport("served-alias", max_model_len=65536, root=root)
    catalog = await discover_model_url_catalog(
        "http://localhost:8000", transport=transport, allow_implicit_auth=False
    )
    discovered = await interrogate_model_url_model(
        catalog=catalog, model_id="served-alias", transport=transport
    )
    overlay = build_ephemeral_model_url_overlay(
        discovered=discovered, catalog=catalog, use_responses=True
    )
    register_ephemeral_model_overlay(overlay)
    spec = overlay.name + (f"?profile={profile}" if profile else "")
    llm = ModelFactory.create_factory(spec)(LlmAgent(AgentConfig("vllm")))
    assert isinstance(llm, OpenResponsesLLM)
    args = llm._build_response_args([], llm.default_request_params, None)
    assert args["model"] == "served-alias"
    assert ("reasoning.encrypted_content" in args.get("include", [])) is encrypted


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("responses", "profile", "reported_context", "ceiling"),
    [
        (False, None, None, 16_384),
        (True, None, None, 16_384),
        (True, "Qwen/Qwen4-35B-A3B", None, 32_768),
        (True, "Qwen/Qwen4-35B-A3B", 65_536, 65_536),
        (True, "gpt-5-mini", 8192, 8192),
    ],
)
async def test_save_model_url_preserves_requests(
    responses: bool, profile: str | None, reported_context: int | None, ceiling: int
) -> None:
    entry: dict[str, object] = {"id": "lab-model", "owned_by": "vllm"}
    if reported_context:
        entry["max_model_len"] = reported_context
    transport, _ = _mock_transport({"/v1/models": (200, {"data": [entry]})})
    catalog = await discover_model_url_catalog(
        "http://localhost:8000", transport=transport, allow_implicit_auth=False
    )
    discovered = await interrogate_model_url_model(
        catalog=catalog, model_id="lab-model", transport=transport
    )
    overlay = build_ephemeral_model_url_overlay(
        discovered=discovered, catalog=catalog, use_responses=responses
    )
    register_ephemeral_model_overlay(overlay)
    spec = overlay.name + (f"?profile={profile}" if profile else "")
    agent = LlmAgent(AgentConfig("vllm"), context=Context(config=Settings()))
    before = ModelFactory.create_factory(spec)(agent)
    sheet = ModelOverlaySave(spec, overlay=overlay)
    detail = sheet.frame().detail
    assert detail is not None
    assert any("(fallback)" in line.plain for line in detail.lines) == (reported_context is None)
    step = sheet.handle(KeyEvent("enter"))
    assert step and step.result, sheet.frame().status
    clear_ephemeral_model_overlays()
    after = ModelFactory.create_factory(step.result)(agent)
    assert after.resolved_model.overlay is not None
    assert after.resolved_model.overlay.manifest.metadata.max_output_tokens is None
    assert (
        after.resolved_model.context_window
        == before.resolved_model.context_window
        == (reported_context or 32_768)
    )
    assert (
        after.resolved_model.max_output_tokens == before.resolved_model.max_output_tokens == ceiling
    )
    if not responses:
        assert isinstance(before, GenericLLM) and isinstance(after, GenericLLM)
        assert after.resolved_model.reasoning_mode == before.resolved_model.reasoning_mode is None
        assert after._prepare_api_request([], None, after.default_request_params) == (
            before._prepare_api_request([], None, before.default_request_params)
        )
        return

    assert isinstance(before, OpenResponsesLLM) and isinstance(after, OpenResponsesLLM)
    args = after._build_response_args([], after.default_request_params, None)
    assert args == before._build_response_args([], before.default_request_params, None)
    if profile == "gpt-5-mini":
        assert "reasoning.encrypted_content" in args["include"]
        return
    assert not {"include", "max_output_tokens"} & args.keys()

    # Continue a turn captured before saving, using only the reloaded route.
    item = SimpleNamespace(
        type="reasoning",
        id="rs_1",
        summary=[],
        content=[SimpleNamespace(type="reasoning_text", text="  Check request.\n")],
    )
    message = Prompt.assistant("Done.")
    message.channels = before._responses_reasoning_channels(SimpleNamespace(output=[item]), [])
    replay = after._convert_message_to_items(message)
    followup = after._build_response_args(replay, after.default_request_params, None)
    assert followup["input"][0]["content"] == [
        {"type": "reasoning_text", "text": "  Check request.\n"}
    ]


def test_resolve_model_url_model_preserves_query_suffix_and_does_not_print_secret(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    transport, _ = _mock_transport(
        {
            "/v1/models": (
                200,
                {
                    "data": [
                        {
                            "id": "thinkingmachines/Inkling-2-Mini",
                            "owned_by": "vllm",
                            "root": "thinkingmachines/Inkling-2-Mini",
                            "max_model_len": 262144,
                        }
                    ]
                },
            ),
            "/version": (200, {"version": "0.11.2"}),
        }
    )

    real_discover = discover_model_url_catalog

    async def _discover_with_mock(
        url: str,
        *,
        model_auth: str | None = None,
        api_key_env: str | None = None,
        config: object | None = None,
    ):
        return await real_discover(
            url,
            model_auth=model_auth,
            api_key_env=api_key_env,
            config=config,
            transport=transport,
        )

    monkeypatch.setattr(
        "fast_agent.llm.model_url_discovery.discover_model_url_catalog",
        _discover_with_mock,
    )

    model_spec = _resolve_model_url_model(
        model_url="https://demo.endpoints.huggingface.cloud",
        model_auth="Bearer hf_never_echo_this_token",
        model_api_key_env=None,
        requested_model="?reasoning=xhigh",
        config_path=None,
        quiet=False,
    )
    assert model_spec == "vllm-inkling-2-mini?reasoning=xhigh"

    captured = capsys.readouterr()
    assert "Endpoint (vllm 0.11.2):" in captured.err
    assert "ctx 262,144" in captured.err
    assert "profile: thinkingmachines/inkling-2-mini" in captured.err
    assert "hf_never_echo_this_token" not in captured.err
    assert "hf_never_echo_this_token" not in captured.out
    assert json.dumps({"spec": model_spec})  # sanity check non-empty string


@pytest.mark.asyncio
async def test_no_auth_model_url_overlay_constructs_openai_client_without_api_keys(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for env_name in ("OPENAI_API_KEY", "GENERIC_API_KEY", "HF_TOKEN"):
        monkeypatch.delenv(env_name, raising=False)

    transport = _vllm_transport("local-qwen", max_model_len=16384)
    catalog = await discover_model_url_catalog(
        "http://localhost:8000",
        transport=transport,
    )
    discovered = await interrogate_model_url_model(
        catalog=catalog,
        model_id="local-qwen",
        transport=transport,
    )
    overlay = build_ephemeral_model_url_overlay(discovered=discovered, catalog=catalog)
    register_ephemeral_model_overlay(overlay)

    context = Context(config=Settings())
    agent = LlmAgent(AgentConfig("no-auth-agent"), context=context)
    llm = ModelFactory.create_factory(overlay.name)(agent)
    assert isinstance(llm, GenericLLM)

    client = llm._openai_client()
    assert str(client.base_url).rstrip("/") == "http://localhost:8000/v1"
    request_args = llm._prepare_api_request(
        [{"role": "user", "content": "hi"}],
        None,
        llm.default_request_params,
    )
    assert request_args["model"] == "local-qwen"

    built_request = client._build_request(
        FinalRequestOptions(method="post", url="/chat/completions", json_data=request_args)
    )
    lower_headers = {k.lower(): v for k, v in built_request.headers.items()}
    assert "authorization" not in lower_headers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("url", "model_auth", "overlay_name", "expected_auth"),
    [
        ("http://localhost:8000", None, "ephemeral-generic-no-auth", None),
        (
            "https://llm.example.com/v1",
            "explicit_model_auth_tok",
            "ephemeral-generic-explicit-auth",
            "Bearer explicit_model_auth_tok",
        ),
        (
            "https://demo.endpoints.huggingface.cloud",
            None,
            "ephemeral-hf-origin",
            "Bearer hf_test_token",
        ),
    ],
    ids=["generic-unauthenticated", "generic-explicit-auth", "hf-auth"],
)
@pytest.mark.parametrize("use_responses", [False, True])
async def test_model_url_overlay_suppresses_inherited_provider_and_sdk_ambient_headers(
    use_responses: bool,
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    model_auth: str | None,
    overlay_name: str,
    expected_auth: str | None,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("GENERIC_API_KEY", raising=False)
    monkeypatch.setenv("HF_TOKEN", "hf_test_token")
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-OpenAI-Gateway: sdk-leak, X-API-Key: sdk-key")
    monkeypatch.setenv("OPENAI_ORG_ID", "org-leak")
    monkeypatch.setenv("OPENAI_PROJECT_ID", "proj-leak")

    settings = Settings(
        generic=GenericSettings(default_headers={"X-API-Key": "generic-gateway-secret"}),
        hf=HuggingFaceSettings(default_headers={"X-Gateway-Key": "hf-gateway-secret"}),
    )

    transport = _vllm_transport("served-model", max_model_len=32768)
    catalog = await discover_model_url_catalog(
        url,
        model_auth=model_auth,
        config=settings,
        transport=transport,
    )
    discovered = await interrogate_model_url_model(
        catalog=catalog,
        model_id="served-model",
        transport=transport,
    )
    overlay = build_ephemeral_model_url_overlay(
        discovered=discovered,
        catalog=catalog,
        overlay_name=overlay_name,
        use_responses=use_responses,
    )
    register_ephemeral_model_overlay(overlay)

    context = Context(config=settings)
    agent = LlmAgent(AgentConfig(f"agent-{overlay_name}"), context=context)
    llm = ModelFactory.create_factory(overlay.name)(agent, context=context)
    if use_responses:
        assert isinstance(llm, OpenResponsesLLM)
        client = llm._responses_client()
    else:
        assert isinstance(llm, (GenericLLM, HuggingFaceLLM))
        client = llm._openai_client()
    assert llm._default_headers() == {}
    built = client._build_request(
        FinalRequestOptions(
            method="post",
            url="/responses" if use_responses else "/chat/completions",
            json_data={"model": "served-model"},
        )
    )
    lower_headers = {k.lower(): v for k, v in built.headers.items()}
    assert "x-api-key" not in lower_headers
    assert "x-gateway-key" not in lower_headers
    assert "x-openai-gateway" not in lower_headers
    assert "openai-organization" not in lower_headers
    assert "openai-project" not in lower_headers
    if expected_auth is None:
        assert "authorization" not in lower_headers
    else:
        assert lower_headers.get("authorization") == expected_auth


def test_explicit_http_hf_endpoint_refuses_cleartext_credentials(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HF_TOKEN", "hf_never_send_over_http")
    with pytest.raises(ModelUrlDiscoveryError, match="require https://"):
        resolve_model_url_auth("http://demo.endpoints.huggingface.cloud/v1")


@pytest.mark.parametrize(
    ("url", "source", "token"),
    [
        ("http://gpu-box.internal:8000", "none", None),
        ("http://localhost:8000", "generic_api_key_env", "generic_ambient_secret"),
        ("https://gpu-box.internal:8000", "generic_api_key_env", "generic_ambient_secret"),
    ],
    ids=["remote-cleartext", "loopback", "remote-tls"],
)
def test_ambient_generic_api_key_requires_secure_transport_or_loopback(
    monkeypatch: pytest.MonkeyPatch,
    url: str,
    source: str,
    token: str | None,
) -> None:
    monkeypatch.setenv("GENERIC_API_KEY", "generic_ambient_secret")
    auth = resolve_model_url_auth(url)
    assert auth.source == source
    assert auth.token == token


def test_model_url_rejects_userinfo_without_leaking_credentials() -> None:
    with pytest.raises(ModelUrlDiscoveryError) as exc_info:
        normalize_model_url("https://alice:super-secret-pw@demo.endpoints.huggingface.cloud/v1")
    message = str(exc_info.value)
    assert "userinfo" in message.lower()
    assert "super-secret-pw" not in message
    assert "alice" not in message


def test_model_url_rejects_control_chars_in_tokens_without_leaking_secret(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bad_secret = "tok_secret_value\r\nX-Injected: 1"
    with pytest.raises(ModelUrlDiscoveryError) as exc_info:
        resolve_model_url_auth(
            "https://demo.endpoints.huggingface.cloud",
            model_auth=bad_secret,
        )
    assert "control characters" in str(exc_info.value)
    assert "tok_secret_value" not in str(exc_info.value)

    monkeypatch.setenv("BAD_CUSTOM_KEY", bad_secret)
    with pytest.raises(ModelUrlDiscoveryError) as exc_info:
        resolve_model_url_auth(
            "https://llm.example.com/v1",
            api_key_env="BAD_CUSTOM_KEY",
        )
    assert "tok_secret_value" not in str(exc_info.value)

    monkeypatch.setenv("HF_TOKEN", bad_secret)
    with pytest.raises(ModelUrlDiscoveryError) as exc_info:
        resolve_model_url_auth("https://demo.endpoints.huggingface.cloud")
    assert "tok_secret_value" not in str(exc_info.value)


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["/v1/models", "/props"])
async def test_probe_stops_reading_oversized_chunked_response(path: str) -> None:
    class Oversized(httpx.AsyncByteStream):
        closed = False

        async def __aiter__(self) -> AsyncIterator[bytes]:
            chunk = b" " * (1024 * 1024)
            for _ in range(3):
                yield chunk
            pytest.fail("read beyond the response budget")

        async def aclose(self) -> None:
            self.closed = True

    stream = Oversized()

    def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == path:
            return httpx.Response(200, stream=stream)
        return httpx.Response(200, json={"data": [{"id": "test-model"}]})

    discover = discover_model_url_catalog(
        "http://localhost:8000",
        allow_implicit_auth=False,
        transport=httpx.MockTransport(respond),
    )
    if path == "/v1/models":
        with pytest.raises(ModelUrlDiscoveryError, match="exceeds"):
            await discover
    else:
        # An oversized optional /props response must not discard a valid catalog.
        catalog = await discover
        assert catalog.models[0].model_id == "test-model"
    assert stream.closed


@pytest.mark.asyncio
async def test_optional_probe_deadline_preserves_catalog() -> None:
    async def respond(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "test-model"}]})
        assert request.url.path == "/props"
        await asyncio.Event().wait()
        return httpx.Response(500)

    async with asyncio.timeout(1):
        catalog = await discover_model_url_catalog(
            "http://localhost:8000",
            timeout_seconds=0.05,
            allow_implicit_auth=False,
            transport=httpx.MockTransport(respond),
        )
        assert catalog.models[0].model_id == "test-model"


@pytest.mark.asyncio
async def test_required_probe_deadline_is_reported_as_discovery_failure() -> None:
    async def respond(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/models"
        await asyncio.Event().wait()
        return httpx.Response(500)

    async with asyncio.timeout(1):
        with pytest.raises(ModelUrlDiscoveryError, match="timed out"):
            await discover_model_url_catalog(
                "https://example.test",
                timeout_seconds=0.05,
                allow_implicit_auth=False,
                transport=httpx.MockTransport(respond),
            )


@pytest.mark.asyncio
async def test_transport_error_does_not_leak_raw_exception_secret() -> None:
    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("failed with Authorization: Bearer super-secret-transport-token")

    transport = httpx.MockTransport(failing_handler)
    with pytest.raises(ModelUrlDiscoveryError) as exc_info:
        await discover_model_url_catalog(
            "https://demo.endpoints.huggingface.cloud",
            model_auth="hf_real_token",
            transport=transport,
        )
    message = str(exc_info.value)
    assert "ConnectError" in message
    assert "super-secret-transport-token" not in message
    assert "hf_real_token" not in message
    assert exc_info.value.__cause__ is None


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("wire_id", "root"),
    [
        ("thinkingmachines/inkling-2-mini", None),
        ("acme/custom-inkling-alias", "thinkingmachines/Inkling-2-Mini"),
        ("acme/custom-inkling:fp8", "thinkingmachines/Inkling-2-Mini"),
    ],
    ids=["lowercase-wire-id", "renamed-via-root", "opaque-id-with-colon"],
)
async def test_ephemeral_hf_endpoint_retains_wire_id_and_inkling_profile(
    wire_id: str,
    root: str | None,
) -> None:
    transport = _vllm_transport(wire_id, max_model_len=131072, root=root)
    catalog = await discover_model_url_catalog(
        "https://demo.endpoints.huggingface.cloud", model_auth="hf_test_token", transport=transport
    )
    discovered = await interrogate_model_url_model(
        catalog=catalog, model_id=wire_id, transport=transport
    )
    assert discovered.matched_database_model == "thinkingmachines/inkling-2-mini"
    overlay = build_ephemeral_model_url_overlay(
        discovered=discovered, catalog=catalog, overlay_name="hf-inkling"
    )
    register_ephemeral_model_overlay(overlay)
    context = Context(config=Settings())
    agent = LlmAgent(AgentConfig("inkling"), context=context)
    llm = ModelFactory.create_factory(overlay.name)(agent)
    assert isinstance(llm, HuggingFaceLLM)
    assert resolve_llm_display_name(llm) == "hf-inkling"
    assert llm._hf_provider_suffix is None
    profile = llm._route_profile(llm.default_request_params.model)
    assert profile is not None
    assert profile.preserve_raw_reasoning is True
    assert profile.omit_default_max_tokens is True
    args = llm._prepare_api_request(
        [{"role": "user", "content": "hi"}], None, llm.default_request_params
    )
    assert args["model"] == wire_id
    assert args["reasoning_effort"] == "high"
    assert "max_tokens" not in args


@pytest.mark.asyncio
async def test_select_model_url_listing_exact_id_beats_earlier_alias_and_rejects_ambiguous() -> (
    None
):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "model-alpha",
                            "aliases": ["target", "shared-alias"],
                            "owned_by": "vllm",
                            "max_model_len": 8192,
                        },
                        {
                            "id": "target",
                            "aliases": ["shared-alias"],
                            "owned_by": "vllm",
                            "max_model_len": 16384,
                        },
                    ]
                },
            )
        return httpx.Response(404)

    catalog = await discover_model_url_catalog(
        "http://localhost:8000",
        transport=httpx.MockTransport(handler),
    )

    # Exact wire ID ("target") must win over earlier item's alias ("target")
    selected = _select_model_url_listing(catalog, requested_model="target")
    assert selected.model_id == "target"

    # Ambiguous alias match must fail cleanly
    with pytest.raises(typer.BadParameter, match="matched multiple models"):
        _select_model_url_listing(catalog, requested_model="shared-alias")


@pytest.mark.asyncio
@pytest.mark.parametrize("returns_wrong_model", [False, True])
async def test_multimodel_llamacpp_never_falls_back_to_unqualified_props(
    returns_wrong_model: bool,
) -> None:
    seen_paths: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_paths.append(str(request.url))
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {"id": "model-a", "owned_by": "llamacpp", "meta": {"n_ctx_train": 131072}},
                        {
                            "id": "model-b",
                            "owned_by": "llamacpp",
                            "meta": {"n_ctx_train": 16384},
                            "status": {"value": "loaded"},
                        },
                    ]
                },
            )
        if request.url.path == "/props" and request.url.query == b"":
            return httpx.Response(
                200,
                json={
                    "default_generation_settings": {"n_ctx": 65536},
                    "modalities": {"vision": True, "audio": False},
                    "model_alias": "model-a-alias",
                },
            )
        if request.url.path == "/props" and request.url.query == b"model=model-b&autoload=false":
            if returns_wrong_model:
                return httpx.Response(
                    200,
                    json={
                        "model_alias": "model-a",
                        "default_generation_settings": {"n_ctx": 65536},
                    },
                )
            return httpx.Response(404)
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    catalog = await discover_model_url_catalog("http://localhost:9931", transport=transport)
    assert catalog.server_kind == "llamacpp"

    seen_paths.clear()
    discovered_b = await interrogate_model_url_model(
        catalog=catalog,
        model_id="model-b",
        transport=transport,
    )
    assert seen_paths == ["http://localhost:9931/props?model=model-b&autoload=false"]
    assert discovered_b.runtime_context_window is None
    assert discovered_b.effective_context_window == 16384
    assert discovered_b.tokenizes is None
    assert discovered_b.model_alias is None


@pytest.mark.asyncio
async def test_llamacpp_props_take_precedence_over_advertised_max_model_len() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "qwen-gguf",
                            "owned_by": "llamacpp",
                            "max_model_len": 16384,
                        }
                    ]
                },
            )
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={"default_generation_settings": {"n_ctx": 32768}},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    catalog = await discover_model_url_catalog("http://localhost:9931", transport=transport)
    assert catalog.server_kind == "llamacpp"
    discovered = await interrogate_model_url_model(
        catalog=catalog,
        model_id="qwen-gguf",
        transport=transport,
    )
    assert discovered.effective_context_window == 32768


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["loaded", "sleeping", "unloaded"])
async def test_single_entry_llamacpp_router_uses_only_safe_selected_props(status: str) -> None:
    model_id = "preset/my-model:v1+gpu"
    auth = "test-router-token"
    transport, seen = _mock_transport(
        {
            "/proxy/runner/v1/models": (
                200,
                {
                    "object": "list",
                    "data": [
                        {
                            "id": model_id,
                            "owned_by": "llamacpp",
                            "aliases": ["thinkingmachines/Inkling-2-Mini"],
                            "status": {
                                "value": status,
                                "args": ["--host", "child.internal", "--port", "8123"],
                            },
                            "architecture": {
                                "input_modalities": ["text", "image"],
                                "output_modalities": ["text", "audio"],
                            },
                            "context_length": 32768,
                            "meta": {"n_ctx_train": 262144},
                        }
                    ],
                },
            ),
            "/proxy/runner/props": (
                200,
                {
                    "role": "router",
                    "models_autoload": True,
                    "model_alias": "llama-server",
                    "default_generation_settings": {"n_ctx": 0, "params": None},
                    "modalities": {"vision": False},
                    "build_info": "llama.cpp build-id",
                    "connect_code": "not-discovery-metadata",
                },
            ),
            "/proxy/runner/props?model=preset%2Fmy-model%3Av1%2Bgpu&autoload=false": (
                200,
                {
                    "model_alias": model_id,
                    "default_generation_settings": {"n_ctx": 16384},
                    "modalities": {"vision": True, "audio": True},
                },
            ),
        }
    )

    catalog = await discover_model_url_catalog(
        "https://example.test/proxy/runner/v1",
        model_auth=auth,
        transport=transport,
    )
    assert catalog.server_kind == "llamacpp"
    assert catalog.server_version == "llama.cpp build-id"
    assert catalog.models[0].training_context_window == 262144
    assert [request.url.path for request in seen] == [
        "/proxy/runner/v1/models",
        "/proxy/runner/props",
    ]
    assert all(not request.url.query for request in seen)
    assert auth not in repr(catalog)
    assert "not-discovery-metadata" not in repr(catalog)

    discovered = await interrogate_model_url_model(
        catalog=catalog, model_id=model_id, transport=transport
    )
    assert discovered.tokenizes is not None
    assert "image/png" in discovered.tokenizes
    assert discovered.matched_database_model == "thinkingmachines/inkling-2-mini"
    if status == "unloaded":
        assert len(seen) == 2  # even asking for metadata must not load or wake a model
        assert discovered.listing.configured_context_window == 32768
        assert discovered.runtime_context_window is None
        assert discovered.effective_context_window == 32768
        assert discovered.model_alias is None  # ignore the router's dummy alias
        assert "audio/wav" not in discovered.tokenizes  # output capability, not input
    else:
        assert len(seen) == 3
        assert seen[-1].url.path == "/proxy/runner/props"
        assert dict(seen[-1].url.params) == {"model": model_id, "autoload": "false"}
        assert discovered.runtime_context_window == 16384
        assert discovered.model_alias == model_id
        assert "audio/wav" in discovered.tokenizes
    assert all(
        request.method == "GET"
        and request.url.host == "example.test"
        and request.headers["Authorization"] == f"Bearer {auth}"
        for request in seen
    )


@pytest.mark.asyncio
async def test_prefixed_llamacpp_legacy_list_fallback_and_malformed_props() -> None:
    transport, seen = _mock_transport(
        {
            "/llama/models": (
                200,
                {
                    "data": [
                        {
                            "id": "served",
                            "owned_by": "llamacpp",
                            "aliases": ["alias", None],
                            "status": {"value": None, "args": ["internal-secret-arg"]},
                            "architecture": {"input_modalities": ["text", "video"]},
                            "meta": {"n_ctx": 4096, "n_ctx_train": 131072},
                        }
                    ]
                },
            ),
            "/llama/props": (200, {"default_generation_settings": {"n_ctx": "bad"}}),
        }
    )
    catalog = await discover_model_url_catalog(
        "https://example.test/llama/models?reload=1", transport=transport
    )
    discovered = await interrogate_model_url_model(
        catalog=catalog, model_id="served", transport=transport
    )

    assert [request.url.path for request in seen] == [
        "/llama/v1/models",
        "/llama/models",
        "/llama/props",
    ]
    assert catalog.models_url == "https://example.test/llama/models"
    assert "reload" not in catalog.endpoints.requested_url
    assert all(not request.url.query for request in seen)
    assert catalog.endpoints.request_base_url == "https://example.test/llama/v1"
    assert discovered.runtime_context_window == 4096
    assert discovered.listing.training_context_window == 131072
    assert discovered.listing.aliases == ("alias",)
    assert discovered.tokenizes == ("text/plain", "video/mp4", "video/webm")
    assert "internal-secret-arg" not in repr(catalog)


@pytest.mark.asyncio
async def test_prefixed_vllm_catalog_preserves_served_aliases_and_adapter_metadata() -> None:
    root = "/repository/thinkingmachines/Inkling-2-Mini"
    transport, seen = _mock_transport(
        {
            "/gateway/engine/v1/models": (
                200,
                {
                    "object": "list",
                    "data": [
                        {"id": "serve-a", "owned_by": "vllm", "root": root, "max_model_len": 65536},
                        {"id": "serve-b", "owned_by": "vllm", "root": root, "max_model_len": 65536},
                        {
                            "id": "custom-adapter",
                            "owned_by": "vllm",
                            "root": "/adapters/custom",
                            "parent": "serve-b",
                            "max_model_len": None,
                        },
                    ],
                },
            ),
            "/gateway/engine/version": (200, {"version": "0.0.0.dev"}),
        }
    )
    catalog = await discover_model_url_catalog(
        "https://example.test/gateway/engine/v1/models", transport=transport
    )
    assert _select_model_url_listing(catalog, requested_model="serve-b").model_id == "serve-b"
    assert catalog.models[-1].max_model_len == 65536  # available before selecting the adapter
    with pytest.raises(typer.BadParameter, match="matched multiple models by root/alias"):
        _select_model_url_listing(catalog, requested_model=root)
    discovered = await interrogate_model_url_model(
        catalog=catalog, model_id="custom-adapter", transport=transport
    )
    overlay = build_ephemeral_model_url_overlay(discovered=discovered, catalog=catalog)
    assert catalog.server_kind == "vllm"
    assert catalog.server_version == "0.0.0.dev"
    assert [model.model_id for model in catalog.models] == ["serve-a", "serve-b", "custom-adapter"]
    assert discovered.runtime_context_window == 65536
    assert discovered.matched_database_model == "thinkingmachines/inkling-2-mini"
    assert discovered.max_output_tokens is None
    assert discovered.tokenizes is None  # no runtime input modalities in the vLLM model card
    assert overlay.manifest.model == "custom-adapter"
    assert [request.url.path for request in seen] == [
        "/gateway/engine/v1/models",
        "/gateway/engine/version",
    ]
    assert all(request.method == "GET" for request in seen)


@pytest.mark.asyncio
async def test_unbranded_model_with_context_and_version_is_not_treated_as_vllm() -> None:
    transport, seen = _mock_transport(
        {
            "/v1/models": (200, {"data": [{"id": "serve-a", "max_model_len": 16384}]}),
            "/version": (200, {"version": "1.2.3"}),
            "/props": (200, {"build_info": "generic-app", "modalities": {"audio": True}}),
        }
    )
    catalog = await discover_model_url_catalog("https://example.test", transport=transport)
    assert catalog.server_kind == "generic"
    assert catalog.server_version is None
    assert catalog.models[0].max_model_len == 16384
    assert all(request.url.path != "/version" for request in seen)


@pytest.mark.asyncio
async def test_optional_props_does_not_follow_cross_origin_redirect() -> None:
    requests: list[httpx.Request] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        if request.url.path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "served", "owned_by": "llamacpp"}]})
        return httpx.Response(307, headers={"Location": "https://elsewhere.test/props"})

    catalog = await discover_model_url_catalog(
        "https://example.test",
        model_auth="test-token",
        transport=httpx.MockTransport(respond),
    )
    assert catalog.server_kind == "llamacpp"
    assert [request.url.host for request in requests] == ["example.test", "example.test"]


@pytest.mark.asyncio
async def test_models_payload_tolerates_string_status_and_null_aliases() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={
                    "data": [
                        {
                            "id": "vendor-model",
                            "owned_by": "custom",
                            "status": "available",
                            "aliases": None,
                            "meta": {"n_ctx_train": "not-an-int"},
                        }
                    ]
                },
            )
        return httpx.Response(404)

    catalog = await discover_model_url_catalog(
        "http://localhost:8000",
        transport=httpx.MockTransport(handler),
    )
    assert len(catalog.models) == 1
    assert catalog.models[0].model_id == "vendor-model"
    assert catalog.models[0].status == "available"
    assert catalog.models[0].aliases == ()


@pytest.mark.asyncio
async def test_live_n_predict_is_clamped_to_context_window() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/models":
            return httpx.Response(
                200,
                json={"data": [{"id": "tiny-ctx-model", "owned_by": "llamacpp"}]},
            )
        if request.url.path == "/props":
            return httpx.Response(
                200,
                json={
                    "default_generation_settings": {
                        "n_ctx": 8192,
                        "params": {"n_predict": 32768},
                    }
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    catalog = await discover_model_url_catalog("http://localhost:9931", transport=transport)
    discovered = await interrogate_model_url_model(
        catalog=catalog,
        model_id="tiny-ctx-model",
        transport=transport,
    )
    overlay = build_ephemeral_model_url_overlay(discovered=discovered, catalog=catalog)
    assert overlay.override_model_parameters is not None
    assert overlay.override_model_parameters.context_window == 8192
    assert overlay.override_model_parameters.max_output_tokens == 8192
    assert overlay.manifest.metadata.max_output_tokens == 8192
    assert overlay.manifest.defaults.max_tokens is None
    assert overlay.manifest.metadata.max_output_tokens == 8192


@pytest.mark.parametrize(
    "bad_url",
    [
        "http://[::1",
        "http://localhost:99999",
        "https://user:topsecret@example.com/v1",
    ],
    ids=["invalid-ipv6", "port-out-of-range", "userinfo"],
)
def test_resolve_model_url_model_handles_malformed_url_and_userinfo_cleanly(
    bad_url: str,
    capsys: pytest.CaptureFixture[str],
) -> None:
    with pytest.raises(typer.Exit) as exc_info:
        _resolve_model_url_model(
            model_url=bad_url,
            model_auth=None,
            model_api_key_env=None,
            requested_model=None,
            config_path=None,
            quiet=False,
        )
    assert exc_info.value.exit_code == 1
    captured = capsys.readouterr()
    assert "Error:" in captured.err
    assert "topsecret" not in captured.err
    assert "topsecret" not in captured.out


def test_malformed_nfkc_host_with_userinfo_does_not_leak_credentials() -> None:
    with pytest.raises(ModelUrlDiscoveryError) as exc_info:
        normalize_model_url("https://alice:super-secret-nfkc@bad℀host.example/v1")
    message = str(exc_info.value)
    assert "super-secret-nfkc" not in message
    assert "alice" not in message
    assert exc_info.value.__cause__ is None


def test_discover_model_url_catalog_does_not_expose_unvalidated_auth_override() -> None:
    params = inspect.signature(discover_model_url_catalog).parameters
    assert "auth" not in params


@pytest.mark.asyncio
async def test_model_url_discovery_matches_google_gemma_4_without_validation_error() -> None:
    transport = _vllm_transport("google/gemma-4-31b-it", max_model_len=131072)
    catalog = await discover_model_url_catalog("http://localhost:8000", transport=transport)
    discovered = await interrogate_model_url_model(
        catalog=catalog,
        model_id="google/gemma-4-31b-it",
        transport=transport,
    )
    assert discovered.matched_database_model == "google/gemma-4-31b-it"
    overlay = build_ephemeral_model_url_overlay(discovered=discovered, catalog=catalog)
    assert overlay.manifest.profile == "google/gemma-4-31b-it"
    assert overlay.manifest.model == "google/gemma-4-31b-it"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "opaque_id",
    [
        "generic/foo",
        "generic.foo",
        "myalias.high",
        "model?v=2",
    ],
    ids=["provider-slash", "provider-dot", "reasoning-suffix", "query"],
)
async def test_opaque_discovered_wire_model_ids_survive_spec_resolution(opaque_id: str) -> None:
    transport = _vllm_transport(opaque_id, max_model_len=16384)
    catalog = await discover_model_url_catalog("http://localhost:8000", transport=transport)
    discovered = await interrogate_model_url_model(
        catalog=catalog,
        model_id=opaque_id,
        transport=transport,
    )
    overlay = build_ephemeral_model_url_overlay(
        discovered=discovered,
        catalog=catalog,
        overlay_name="opaque-wire-test",
    )
    register_ephemeral_model_overlay(overlay)

    resolved = ModelFactory.resolve_model_spec(overlay.name)
    assert resolved.wire_model_name == opaque_id
    assert resolved.model_config.model_name == opaque_id

    context = Context(config=Settings())
    agent = LlmAgent(AgentConfig("opaque-agent"), context=context)
    llm = ModelFactory.create_factory_for_resolved_model(resolved)(agent)
    assert isinstance(llm, GenericLLM)
    args = llm._prepare_api_request(
        [{"role": "user", "content": "hi"}],
        None,
        llm.default_request_params,
    )
    assert args["model"] == opaque_id


def test_saved_overlay_preserves_same_origin_headers_and_isolates_different_origin(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.setenv("OPENAI_CUSTOM_HEADERS", "X-OpenAI-Leak: should-not-leak")
    settings = Settings(
        generic=GenericSettings(
            base_url="https://gateway.corp/v1",
            default_headers={"X-Corp-Key": "keep-same-origin"},
        )
    )
    context = Context(config=settings)

    same_origin = LoadedModelOverlay(
        manifest=ModelOverlayManifest(
            name="saved-same-origin",
            provider=Provider.GENERIC,
            model="corp-model",
            connection=ModelOverlayConnection(
                base_url="https://gateway.corp/v1",
                auth="none",
            ),
        ),
        manifest_path=Path("saved-same-origin.yaml"),
    )
    register_ephemeral_model_overlay(same_origin)
    agent_same = LlmAgent(AgentConfig("same-origin"), context=context)
    llm_same = ModelFactory.create_factory(same_origin.name)(agent_same, context=context)
    assert isinstance(llm_same, GenericLLM)
    assert llm_same._default_headers() == {"X-Corp-Key": "keep-same-origin"}
    req_same = llm_same._openai_client()._build_request(
        FinalRequestOptions(
            method="post",
            url="/chat/completions",
            json_data={"model": "corp-model", "messages": []},
        )
    )
    same_headers = {k.lower(): v for k, v in req_same.headers.items()}
    assert same_headers.get("x-corp-key") == "keep-same-origin"
    assert "authorization" not in same_headers

    diff_origin = LoadedModelOverlay(
        manifest=ModelOverlayManifest(
            name="saved-diff-origin",
            provider=Provider.GENERIC,
            model="other-model",
            connection=ModelOverlayConnection(
                base_url="https://other-host.example/v1",
                auth="none",
            ),
        ),
        manifest_path=Path("saved-diff-origin.yaml"),
    )
    register_ephemeral_model_overlay(diff_origin)
    agent_diff = LlmAgent(AgentConfig("diff-origin"), context=context)
    llm_diff = ModelFactory.create_factory(diff_origin.name)(agent_diff, context=context)
    assert isinstance(llm_diff, GenericLLM)
    assert llm_diff._default_headers() == {}
    req_diff = llm_diff._openai_client()._build_request(
        FinalRequestOptions(
            method="post",
            url="/chat/completions",
            json_data={"model": "other-model", "messages": []},
        )
    )
    diff_headers = {k.lower(): v for k, v in req_diff.headers.items()}
    assert "x-corp-key" not in diff_headers
    assert "x-openai-leak" not in diff_headers
    assert "authorization" not in diff_headers


def test_opaque_overlay_validates_model_specific_query_flags() -> None:
    from fast_agent.core.exceptions import ModelConfigError
    from fast_agent.llm.model_factory import ModelFactory
    from fast_agent.llm.reasoning_effort import ReasoningEffortSetting

    direct_kimi = LoadedModelOverlay(
        manifest=ModelOverlayManifest(
            name="direct-kimi-opaque",
            provider=Provider.HUGGINGFACE,
            model="moonshotai/Kimi-K2.5",
            connection=ModelOverlayConnection(
                base_url="https://router.example.com/v1",
                auth="none",
            ),
        ),
        manifest_path=Path("direct-kimi-opaque.yaml"),
        preserve_wire_model_name=True,
    )
    renamed_kimi = LoadedModelOverlay(
        manifest=ModelOverlayManifest(
            name="renamed-kimi-opaque",
            provider=Provider.HUGGINGFACE,
            model="acme/kimi-serving-v1",
            profile="moonshotai/kimi-k2.5",
            connection=ModelOverlayConnection(
                base_url="https://router.example.com/v1",
                auth="none",
            ),
        ),
        manifest_path=Path("renamed-kimi-opaque.yaml"),
        preserve_wire_model_name=True,
    )
    non_kimi = LoadedModelOverlay(
        manifest=ModelOverlayManifest(
            name="non-kimi-opaque",
            provider=Provider.HUGGINGFACE,
            model="acme/custom-inkling:fp8",
            profile="thinkingmachines/inkling-2-small",
            connection=ModelOverlayConnection(
                base_url="https://router.example.com/v1",
                auth="none",
            ),
        ),
        manifest_path=Path("non-kimi-opaque.yaml"),
        preserve_wire_model_name=True,
    )
    register_ephemeral_model_overlay(direct_kimi)
    register_ephemeral_model_overlay(renamed_kimi)
    register_ephemeral_model_overlay(non_kimi)

    resolved_direct = ModelFactory.resolve_model_spec(f"{direct_kimi.name}?instant=on")
    assert resolved_direct.wire_model_name == "moonshotai/Kimi-K2.5"
    assert resolved_direct.model_config.reasoning_effort == ReasoningEffortSetting(
        kind="toggle", value=False
    )

    resolved_renamed = ModelFactory.resolve_model_spec(f"{renamed_kimi.name}?instant=on")
    assert resolved_renamed.wire_model_name == "acme/kimi-serving-v1"
    assert resolved_renamed.model_config.reasoning_effort == ReasoningEffortSetting(
        kind="toggle", value=False
    )

    with pytest.raises(ModelConfigError, match="Instant mode is only supported"):
        ModelFactory.resolve_model_spec(f"{non_kimi.name}?instant=on")
    with pytest.raises(
        ModelConfigError, match="Multiple reasoning settings provided for 'renamed-kimi-opaque'"
    ):
        ModelFactory.resolve_model_spec(f"{renamed_kimi.name}?instant=on&reasoning=off")


@pytest.mark.asyncio
@pytest.mark.parametrize("provider", [Provider.GENERIC, Provider.OPENRESPONSES])
@pytest.mark.parametrize(("choice", "expected"), [("low", "low"), ("off", "none"), (None, None)])
async def test_saved_llama_effort_reaches_request_independently_of_output_format(
    provider: Provider, choice: str | None, expected: str | None
) -> None:
    # This profile uses a template toggle, but the live endpoint can have
    # different controls and can still return reasoning_content either way.
    enabled = choice is not None
    wire_id = "google/gemma-4-31b-it"
    transport, _ = _mock_transport(
        {
            "/v1/models": (200, {"data": [{"id": wire_id, "owned_by": "llamacpp"}]}),
            "/props": (
                200,
                {
                    "default_generation_settings": {"n_ctx": 16384},
                    "chat_template_caps": {
                        "supports_reasoning_effort": enabled,
                        "reasoning_effort_levels": ["none", "low", "high"] if enabled else [],
                    },
                },
            ),
        }
    )
    catalog = await discover_model_url_catalog(
        "http://localhost:9931", allow_implicit_auth=False, transport=transport
    )
    discovered = await interrogate_model_url_model(
        catalog=catalog, model_id=wire_id, transport=transport
    )
    route = build_ephemeral_model_url_overlay(discovered=discovered, catalog=catalog)
    # Use only the saved metadata, without the ephemeral runtime overrides.
    manifest = route.manifest.model_copy(update={"provider": provider})
    register_ephemeral_model_overlay(LoadedModelOverlay(manifest, Path("saved.yaml")))
    agent = LlmAgent(AgentConfig("endpoint"), context=Context(config=Settings()))
    with pytest.raises(ModelConfigError):
        ModelFactory.resolve_model_spec(manifest.name + "?reasoning=medium")
    spec = manifest.name + (f"?reasoning={choice}" if choice else "")
    llm = ModelFactory.create_factory(spec)(agent)
    if isinstance(llm, GenericLLM):
        args = llm._prepare_api_request([], None, llm.default_request_params)
        assert args.get("reasoning_effort") == expected
    else:
        assert isinstance(llm, OpenResponsesLLM)
        args = llm._build_response_args([], llm.default_request_params, None)
        assert args.get("reasoning") == ({"effort": expected} if expected else None)
    assert "chat_template_kwargs" not in args.get("extra_body", {})
