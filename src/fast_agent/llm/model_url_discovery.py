"""Unified endpoint discovery for `--model-url` (vLLM, llama.cpp, generic OpenAI-compatible)."""

from __future__ import annotations

import asyncio
import json
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal
from urllib.parse import urlsplit
from uuid import uuid4

import httpx

from fast_agent.cli.commands.url_parser import normalize_auth_token
from fast_agent.llm.llamacpp_discovery import (
    DEFAULT_DISCOVERY_TIMEOUT_SECONDS,
    LLAMA_CPP_READY_STATES,
    LlamaCppChatTemplateCaps,
    LlamaCppDiscoveryError,
    LlamaCppServerEndpoints,
    llamacpp_input_tokenizes,
    match_llamacpp_model_database_entry,
    normalize_llamacpp_url,
    parse_llamacpp_props_details,
    resolve_live_reasoning_effort_spec,
)
from fast_agent.llm.model_database import ModelDatabase, ModelParameters
from fast_agent.llm.model_overlays import (
    LoadedModelOverlay,
    ModelOverlayConnection,
    ModelOverlayDefaults,
    ModelOverlayManifest,
    ModelOverlayMetadata,
    ModelOverlayPicker,
    model_url_fallback_output_tokens,
)
from fast_agent.llm.provider_key_manager import ProviderKeyManager
from fast_agent.llm.provider_types import Provider
from fast_agent.utils.numeric import positive_int_or_none
from fast_agent.utils.text import strip_casefold, strip_to_none

if TYPE_CHECKING:
    from fast_agent.llm.llamacpp_discovery import LlamaCppPropsDetails

_MAX_PROBE_BYTES: Final[int] = 2 * 1024 * 1024
_HF_ENDPOINT_HOST_SUFFIX: Final[str] = ".endpoints.huggingface.cloud"
_LOOPBACK_HOSTS: Final[frozenset[str]] = frozenset({"localhost", "127.0.0.1", "::1"})
_LLAMACPP_PROPS_MARKER_KEYS: Final[frozenset[str]] = frozenset(
    {
        "default_generation_settings",
        "chat_template_caps",
        "total_slots",
    }
)

type EndpointServerKind = Literal["vllm", "llamacpp", "generic"]
type EndpointAuthSource = Literal[
    "model_auth",
    "api_key_env",
    "hf_token_env",
    "hf_secrets_file",
    "generic_api_key_env",
    "none",
]


class ModelUrlDiscoveryError(RuntimeError):
    """Raised when `--model-url` endpoint discovery or authentication fails."""


class ModelUrlAccessDenied(ModelUrlDiscoveryError):
    """The endpoint rejected catalog access (HTTP 401 or 403)."""


class ModelUrlEmptyCatalog(ModelUrlDiscoveryError):
    """The endpoint returned a catalog with no selectable models."""


@dataclass(frozen=True, slots=True)
class ModelUrlAuth:
    """Resolved provider and credential source for a `--model-url` endpoint."""

    provider: Provider
    source: EndpointAuthSource
    token: str | None = field(default=None, repr=False)
    api_key_env: str | None = None
    is_hf_endpoint: bool = False

    def headers(self) -> dict[str, str]:
        if not self.token:
            return {}
        _validate_header_token(self.token, source_label=self.source)
        return {"Authorization": f"Bearer {self.token}"}

    def overlay_connection_auth(
        self,
    ) -> tuple[Literal["none", "env"] | None, str | None, str | None]:
        """Return `(connection.auth, connection.api_key_env, override_api_key)`."""
        if self.source in {"model_auth", "hf_secrets_file"}:
            return None, None, self.token
        if self.source in {"api_key_env", "hf_token_env", "generic_api_key_env"}:
            return "env", self.api_key_env, None
        return "none", None, None


@dataclass(frozen=True, slots=True)
class ModelUrlModelListing:
    """A model entry discovered from an OpenAI-compatible `/v1/models` endpoint."""

    model_id: str
    owned_by: str | None = None
    root: str | None = None
    max_model_len: int | None = None
    training_context_window: int | None = None
    aliases: tuple[str, ...] = ()
    status: str | None = None
    configured_context_window: int | None = None
    input_modalities: tuple[str, ...] | None = None
    parent: str | None = None


@dataclass(frozen=True, slots=True)
class _LlamaCppProps:
    details: LlamaCppPropsDetails | None
    is_router: bool
    version: str | None
    model_path: str | None = None


@dataclass(frozen=True, slots=True)
class ModelUrlDiscoveryCatalog:
    """Discovered endpoint catalog and detected backend kind."""

    endpoints: LlamaCppServerEndpoints
    server_kind: EndpointServerKind
    server_version: str | None
    models_url: str
    models: tuple[ModelUrlModelListing, ...]
    auth: ModelUrlAuth
    llama_props: _LlamaCppProps | None = None

    @property
    def server_label(self) -> str:
        return {"llamacpp": "llama.cpp", "vllm": "vLLM", "generic": "Compatible"}[self.server_kind]


@dataclass(frozen=True, slots=True)
class ModelUrlDiscoveredModel:
    """Resolved model metadata merged with live endpoint discovery truth."""

    listing: ModelUrlModelListing
    server_kind: EndpointServerKind
    server_version: str | None = None
    runtime_context_window: int | None = None
    max_output_tokens: int | None = None
    tokenizes: tuple[str, ...] | None = None
    model_alias: str | None = None
    chat_template_caps: LlamaCppChatTemplateCaps | None = None
    matched_database_model: str | None = None

    @property
    def effective_context_window(self) -> int | None:
        return (
            self.runtime_context_window
            or self.listing.max_model_len
            or self.listing.configured_context_window
            or self.listing.training_context_window
        )


def _normalized_hostname(url: str) -> str | None:
    raw = url.strip()
    if not raw:
        return None
    candidate = raw if "://" in raw else f"https://{raw}"
    try:
        parsed = urlsplit(candidate)
    except ValueError:
        return None
    hostname = parsed.hostname
    if not hostname:
        return None
    return hostname.rstrip(".").lower()


def _validate_header_token(token: str, *, source_label: str) -> str:
    if any(ord(ch) < 0x20 or ord(ch) == 0x7F for ch in token):
        raise ModelUrlDiscoveryError(
            f"Invalid credential from {source_label}: header values cannot contain control characters."
        )
    return token


def is_huggingface_endpoint_url(url: str) -> bool:
    """Return True when `url` targets a Hugging Face Inference Endpoint host."""
    hostname = _normalized_hostname(url)
    if not hostname:
        return False
    return hostname.endswith(_HF_ENDPOINT_HOST_SUFFIX)


def normalize_model_url(url: str) -> LlamaCppServerEndpoints:
    """Normalize a server URL, OpenAI base URL, or pasted model-listing URL."""
    raw = url.strip()
    if not raw:
        raise ModelUrlDiscoveryError("Model URL cannot be empty.")

    if "://" not in raw:
        default_scheme = "https" if is_huggingface_endpoint_url(raw) else "http"
        raw = f"{default_scheme}://{raw}"

    try:
        parsed = urlsplit(raw)
        _ = parsed.port
    except ValueError:
        raise ModelUrlDiscoveryError(
            "Invalid model URL. Check the scheme, host, and port (and do not embed credentials)."
        ) from None

    scheme = parsed.scheme.lower()
    if scheme not in {"http", "https"}:
        raise ModelUrlDiscoveryError(
            f"Unsupported model URL scheme {parsed.scheme!r}; expected http or https."
        )

    if parsed.username is not None or parsed.password is not None:
        raise ModelUrlDiscoveryError(
            "Model URL must not contain embedded credentials (userinfo). "
            "Use --model-api-key-env or --model-auth instead."
        )

    if not parsed.hostname:
        raise ModelUrlDiscoveryError("Model URL must include a valid host.")

    try:
        endpoints = normalize_llamacpp_url(raw)
        httpx.URL(endpoints.request_base_url)
        httpx.URL(endpoints.server_url)
    except (LlamaCppDiscoveryError, ValueError, httpx.InvalidURL):
        raise ModelUrlDiscoveryError(
            "Invalid model URL. Check the scheme, host, and port."
        ) from None
    return endpoints


def resolve_model_url_auth(
    url: str,
    *,
    model_auth: str | None = None,
    api_key_env: str | None = None,
    config: object | None = None,
    allow_implicit_auth: bool = True,
) -> ModelUrlAuth:
    """Resolve provider and fail-closed credentials for `--model-url`.

    Precedence:
    1. Explicit `--model-auth <token>` (in-memory only, optional `Bearer ` prefix).
    2. Explicit `--model-api-key-env <VAR>` (fails closed if unset/empty).
    3. For `*.endpoints.huggingface.cloud`: `Provider.HUGGINGFACE` (requires `https://`),
       using `HF_TOKEN` (unless a profile is selected) then `hf.api_key` in config/secrets.
       Never forward cached Hub credentials, including named profiles, to custom endpoints.
    4. For non-HF hosts: `Provider.GENERIC`, using `GENERIC_API_KEY` only for `https://`
       or loopback (`localhost` / `127.0.0.1` / `::1`) URLs, else unauthenticated.

    With `allow_implicit_auth=False`, only the two explicit credential sources are used.
    """
    endpoints = normalize_model_url(url)
    parsed = urlsplit(endpoints.request_base_url)
    scheme = parsed.scheme.lower()
    hostname = _normalized_hostname(endpoints.request_base_url)
    is_hf = bool(hostname and hostname.endswith(_HF_ENDPOINT_HOST_SUFFIX))
    is_loopback = bool(hostname and hostname in _LOOPBACK_HOSTS)
    provider = Provider.HUGGINGFACE if is_hf else Provider.GENERIC

    if is_hf and scheme != "https":
        raise ModelUrlDiscoveryError(
            "Hugging Face Inference Endpoints require https://; refusing cleartext http:// URL."
        )

    if model_auth is not None:
        try:
            normalized_token = normalize_auth_token(model_auth)
        except ValueError as exc:
            raise ModelUrlDiscoveryError(f"Invalid --model-auth value: {exc}") from exc
        _validate_header_token(normalized_token, source_label="--model-auth")
        return ModelUrlAuth(
            provider=provider,
            source="model_auth",
            token=normalized_token,
            is_hf_endpoint=is_hf,
        )

    if api_key_env is not None:
        env_name = strip_to_none(api_key_env)
        if env_name is None:
            raise ModelUrlDiscoveryError("--model-api-key-env cannot be empty.")
        env_value = os.getenv(env_name)
        if not env_value:
            raise ModelUrlDiscoveryError(
                f"Environment variable '{env_name}' is not set or empty for --model-url. "
                f"Export {env_name} or pass --model-auth."
            )
        _validate_header_token(env_value, source_label=f"environment variable '{env_name}'")
        return ModelUrlAuth(
            provider=provider,
            source="api_key_env",
            token=env_value,
            api_key_env=env_name,
            is_hf_endpoint=is_hf,
        )

    if not allow_implicit_auth:
        return ModelUrlAuth(provider=provider, source="none", is_hf_endpoint=is_hf)

    if is_hf:
        hf_env_token = ProviderKeyManager.get_env_var("hf")
        if hf_env_token:
            _validate_header_token(hf_env_token, source_label="HF_TOKEN")
            return ModelUrlAuth(
                provider=Provider.HUGGINGFACE,
                source="hf_token_env",
                token=hf_env_token,
                api_key_env="HF_TOKEN",
                is_hf_endpoint=True,
            )
        if config is not None:
            hf_config_token = ProviderKeyManager.get_config_file_key("hf", config)
            if hf_config_token:
                _validate_header_token(hf_config_token, source_label="hf.api_key")
                return ModelUrlAuth(
                    provider=Provider.HUGGINGFACE,
                    source="hf_secrets_file",
                    token=hf_config_token,
                    is_hf_endpoint=True,
                )
        return ModelUrlAuth(
            provider=Provider.HUGGINGFACE,
            source="none",
            token=None,
            is_hf_endpoint=True,
        )

    if scheme == "https" or is_loopback:
        generic_env_token = ProviderKeyManager.get_env_var("generic")
        if generic_env_token:
            _validate_header_token(generic_env_token, source_label="GENERIC_API_KEY")
            return ModelUrlAuth(
                provider=Provider.GENERIC,
                source="generic_api_key_env",
                token=generic_env_token,
                api_key_env="GENERIC_API_KEY",
                is_hf_endpoint=False,
            )
    return ModelUrlAuth(
        provider=Provider.GENERIC,
        source="none",
        token=None,
        is_hf_endpoint=False,
    )


def _probe_client(
    auth: ModelUrlAuth, timeout_seconds: float, transport: httpx.AsyncBaseTransport | None
) -> httpx.AsyncClient:
    return httpx.AsyncClient(
        headers={**auth.headers(), "Accept-Encoding": "identity"},
        timeout=timeout_seconds,
        transport=transport,
        follow_redirects=False,
    )


async def _probe_json(client: httpx.AsyncClient, url: str, deadline: float) -> object:
    # HTTPX's read timeout restarts for each chunk. All requests count against one
    # wall-clock budget, but optional probes must not discard an already valid list.
    if asyncio.get_running_loop().time() >= deadline:
        raise TimeoutError
    async with asyncio.timeout_at(deadline):
        return await _read_probe_json(client, url)


async def _read_probe_json(client: httpx.AsyncClient, url: str) -> object:
    async with client.stream("GET", url) as response:
        response.raise_for_status()
        # Avoid expanding compressed data before enforcing the byte limit.
        if response.headers.get("Content-Encoding", "identity").strip().lower() != "identity":
            raise ModelUrlDiscoveryError("Unexpected compressed model endpoint response.")
        body = bytearray()
        async for chunk in response.aiter_bytes():
            if len(body) + len(chunk) > _MAX_PROBE_BYTES:
                raise ModelUrlDiscoveryError(
                    f"Model endpoint response exceeds {_MAX_PROBE_BYTES} bytes."
                )
            body.extend(chunk)
        return json.loads(body)


async def _optional_probe_json(
    client: httpx.AsyncClient, url: str, deadline: float
) -> dict[str, object] | None:
    try:
        payload = await _probe_json(client, url, deadline)
    except (httpx.HTTPError, TimeoutError, ValueError, RecursionError, ModelUrlDiscoveryError):
        return None
    return payload if isinstance(payload, dict) else None


async def discover_model_url_catalog(
    url: str,
    *,
    model_auth: str | None = None,
    api_key_env: str | None = None,
    config: object | None = None,
    allow_implicit_auth: bool = True,
    timeout_seconds: float = DEFAULT_DISCOVERY_TIMEOUT_SECONDS,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ModelUrlDiscoveryCatalog:
    """Probe `<base_url>/models` and auto-detect vLLM, llama.cpp, or generic endpoints."""
    endpoints = normalize_model_url(url)
    resolved_auth = resolve_model_url_auth(
        endpoints.request_base_url,
        model_auth=model_auth,
        api_key_env=api_key_env,
        config=config,
        allow_implicit_auth=allow_implicit_auth,
    )
    deadline = asyncio.get_running_loop().time() + timeout_seconds
    async with _probe_client(resolved_auth, timeout_seconds, transport) as client:
        models, models_url = await _discover_endpoint_models(
            client, endpoints, auth=resolved_auth, deadline=deadline
        )
        has_llamacpp_owner = any(
            strip_casefold(item.owned_by or "") == "llamacpp" for item in models
        )
        has_vllm_owner = any(strip_casefold(item.owned_by or "") == "vllm" for item in models)
        server_kind: EndpointServerKind
        server_version: str | None = None
        llama_props: _LlamaCppProps | None = None

        if has_llamacpp_owner or not has_vllm_owner:
            props_url = endpoints.props_urls()[0]
            llama_props = _parse_llamacpp_props(
                await _optional_probe_json(client, props_url, deadline),
                known_llamacpp=has_llamacpp_owner,
            )

        if has_llamacpp_owner or llama_props is not None:
            server_kind = "llamacpp"
            server_version = llama_props.version if llama_props is not None else None
        elif has_vllm_owner:
            server_kind = "vllm"
            version_url = f"{endpoints.server_url.rstrip('/')}/version"
            version_payload = await _optional_probe_json(client, version_url, deadline)
            if version_payload is not None:
                server_version = _endpoint_text(version_payload.get("version"))
        else:
            server_kind = "generic"

    # Show the same available runtime limit when browsing as when opening Tune.
    if server_kind == "vllm":
        limits = {m.model_id: m.max_model_len for m in models if not m.parent}
        models = tuple(
            replace(m, max_model_len=limits[m.parent])
            if not m.max_model_len and m.parent and m.parent in limits
            else m
            for m in models
        )
    elif (
        llama_props
        and not llama_props.is_router
        and len(models) == 1
        and models[0].status is None
        and llama_props.details
        and llama_props.details.runtime_context_window
    ):
        models = (replace(models[0], max_model_len=llama_props.details.runtime_context_window),)

    return ModelUrlDiscoveryCatalog(
        endpoints=endpoints,
        server_kind=server_kind,
        server_version=server_version,
        models_url=models_url,
        models=models,
        auth=resolved_auth,
        llama_props=llama_props,
    )


async def _discover_endpoint_models(
    client: httpx.AsyncClient,
    endpoints: LlamaCppServerEndpoints,
    *,
    auth: ModelUrlAuth,
    deadline: float,
) -> tuple[tuple[ModelUrlModelListing, ...], str]:
    models_url, legacy_url = endpoints.models_urls()
    try:
        try:
            payload = await _probe_json(client, models_url, deadline)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in {404, 405} or models_url == legacy_url:
                raise
            # llama.cpp also registers the unversioned alias. Do not fall back
            # after access denial, redirects, malformed responses, or timeouts.
            models_url = legacy_url
            payload = await _probe_json(client, models_url, deadline)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        if status in {401, 403}:
            raise ModelUrlAccessDenied(
                _format_unauthorized_error(models_url, auth=auth, status_code=status)
            ) from None
        raise ModelUrlDiscoveryError(
            f"Model endpoint {models_url} returned HTTP {status}."
        ) from None
    except (TimeoutError, httpx.TimeoutException):
        raise ModelUrlDiscoveryError("Model endpoint discovery timed out.") from None
    except httpx.HTTPError as exc:
        raise ModelUrlDiscoveryError(
            f"Unable to reach model endpoint {models_url} ({type(exc).__name__})."
        ) from None
    except (ValueError, RecursionError):
        raise ModelUrlDiscoveryError(
            f"Model endpoint {models_url} returned invalid JSON."
        ) from None

    models = _parse_models_payload(payload)
    if not models:
        raise ModelUrlEmptyCatalog(f"Model endpoint {models_url} returned no models.")
    return models, models_url


async def interrogate_model_url_model(
    *,
    catalog: ModelUrlDiscoveryCatalog,
    model_id: str,
    timeout_seconds: float = DEFAULT_DISCOVERY_TIMEOUT_SECONDS,
    transport: httpx.AsyncBaseTransport | None = None,
) -> ModelUrlDiscoveredModel:
    """Resolve runtime limits, modalities, and ModelDatabase match for a discovered model."""
    listing = next((item for item in catalog.models if item.model_id == model_id), None)
    if listing is None:
        raise ModelUrlDiscoveryError(
            f"Model {model_id!r} was not present in the discovered catalog for "
            f"{catalog.endpoints.request_base_url}."
        )

    runtime_context_window = listing.max_model_len
    max_output_tokens: int | None = None
    tokenizes: tuple[str, ...] | None = None
    model_alias: str | None = None
    model_root = listing.root
    chat_template_caps: LlamaCppChatTemplateCaps | None = None

    if catalog.server_kind == "llamacpp":
        props = catalog.llama_props
        # A router with one model still returns router-wide (dummy) props.
        # A status-bearing model card also identifies older routers.
        is_router = (
            (props is not None and props.is_router)
            or len(catalog.models) > 1
            or listing.status is not None
        )
        if is_router:
            props = None
            if listing.status in LLAMA_CPP_READY_STATES:
                props_url = catalog.endpoints.props_urls(model_id=model_id, autoload=False)[0]
                deadline = asyncio.get_running_loop().time() + timeout_seconds
                async with _probe_client(catalog.auth, timeout_seconds, transport) as client:
                    props = _parse_llamacpp_props(
                        await _optional_probe_json(client, props_url, deadline),
                        known_llamacpp=True,
                    )
                # Upstream launches the child using the canonical ID as its
                # alias. A proxy that ignores `model` can return another model.
                if props is not None and props.details is not None:
                    alias = props.details.model_alias
                    if alias is not None and alias != model_id and alias not in listing.aliases:
                        props = None
        # Older servers expose capabilities in props only. Prefer current slot
        # metadata when available, but don't replace known modalities with default
        # text-only values if the optional props response omits them.
        if props is not None and props.details is not None:
            details = props.details
            runtime_context_window = details.runtime_context_window or runtime_context_window
            max_output_tokens = details.max_output_tokens
            if details.has_modalities:
                tokenizes = details.tokenizes
            model_alias = details.model_alias
            model_root = model_root or props.model_path
            chat_template_caps = details.chat_template_caps

    # Some gateways augment the standard vLLM model card with input modalities.
    if (
        catalog.server_kind in {"llamacpp", "vllm"}
        and tokenizes is None
        and listing.input_modalities is not None
    ):
        tokenizes = llamacpp_input_tokenizes(listing.input_modalities)
    parent = _vllm_base_listing(catalog, listing)
    if parent is not None:
        runtime_context_window = runtime_context_window or parent.max_model_len

    matched = match_llamacpp_model_database_entry(
        listing.model_id,
        root=model_root,
        model_alias=model_alias,
        aliases=listing.aliases,
    )
    if matched is None and parent is not None:
        matched = match_llamacpp_model_database_entry(parent.model_id, root=parent.root)

    return ModelUrlDiscoveredModel(
        listing=listing,
        server_kind=catalog.server_kind,
        server_version=catalog.server_version,
        runtime_context_window=runtime_context_window,
        max_output_tokens=max_output_tokens,
        tokenizes=tokenizes,
        model_alias=model_alias,
        chat_template_caps=chat_template_caps,
        matched_database_model=matched[0] if matched is not None else None,
    )


def build_model_url_runtime_model_parameters(
    discovered: ModelUrlDiscoveredModel,
    *,
    provider: Provider,
) -> ModelParameters:
    """Merge matched ModelDatabase entry with live endpoint limits."""
    base_params = (
        ModelDatabase.MODELS.get(discovered.matched_database_model)
        if discovered.matched_database_model is not None
        else None
    )

    context_window = (
        discovered.effective_context_window
        or (base_params.context_window if base_params is not None else None)
        or 32768
    )
    if discovered.max_output_tokens is not None:
        max_output_tokens = min(discovered.max_output_tokens, context_window)
    elif base_params is not None:
        max_output_tokens = min(base_params.max_output_tokens, context_window)
    else:
        max_output_tokens = model_url_fallback_output_tokens(context_window)

    if discovered.tokenizes is not None:
        tokenizes = list(discovered.tokenizes)
    elif base_params is not None:
        tokenizes = list(base_params.tokenizes)
    else:
        tokenizes = list(ModelDatabase.TEXT_ONLY)

    live_reasoning_spec = resolve_live_reasoning_effort_spec(
        base_spec=base_params.reasoning_effort_spec if base_params is not None else None,
        caps=discovered.chat_template_caps,
    )

    if base_params is not None:
        return base_params.model_copy(
            update={
                "context_window": context_window,
                "max_output_tokens": max_output_tokens,
                "tokenizes": tokenizes,
                "reasoning_effort_spec": live_reasoning_spec,
                "openresponses_plain_reasoning": (
                    base_params.model_url_plain_reasoning()
                    if provider == Provider.OPENRESPONSES
                    else base_params.openresponses_plain_reasoning
                ),
                "default_provider": provider,
            }
        )

    reasoning_mode: Literal["reasoning_content"] | None = (
        "reasoning_content"
        if (
            discovered.chat_template_caps is not None
            and discovered.chat_template_caps.supports_reasoning_effort
        )
        else None
    )
    return ModelParameters(
        context_window=context_window,
        max_output_tokens=max_output_tokens,
        tokenizes=tokenizes,
        json_mode="schema",
        reasoning=reasoning_mode,
        reasoning_effort_spec=live_reasoning_spec,
        openresponses_plain_reasoning=provider == Provider.OPENRESPONSES,
        default_provider=provider,
    )


def default_model_url_overlay_name(
    model_id: str,
    *,
    server_kind: EndpointServerKind,
) -> str:
    """Return a readable ephemeral overlay name for a `--model-url` model."""
    leaf = model_id.rsplit("/", 1)[-1].strip() or model_id.strip()
    slug_chars: list[str] = []
    last_was_dash = False
    for char in strip_casefold(leaf):
        if char.isalnum():
            slug_chars.append(char)
            last_was_dash = False
            continue
        if last_was_dash:
            continue
        slug_chars.append("-")
        last_was_dash = True
    slug = "".join(slug_chars).strip("-") or "model"
    return f"{server_kind}-{slug}"


def build_ephemeral_model_url_overlay(
    *,
    discovered: ModelUrlDiscoveredModel,
    catalog: ModelUrlDiscoveryCatalog,
    overlay_name: str | None = None,
    unique_route: bool = False,
    use_responses: bool = False,
) -> LoadedModelOverlay:
    """Build an in-memory runnable overlay for `fast-agent --model-url`."""
    resolved_name = overlay_name or default_model_url_overlay_name(
        discovered.listing.model_id,
        server_kind=catalog.server_kind,
    )
    if unique_route and not overlay_name:
        # Keep picker routes distinct without treating their keys as user-chosen aliases.
        resolved_name = f"{resolved_name[:48]}-{uuid4().hex[:16]}"
    provider = Provider.OPENRESPONSES if use_responses else catalog.auth.provider
    runtime_params = build_model_url_runtime_model_parameters(discovered, provider=provider)
    conn_auth, conn_api_key_env, override_api_key = catalog.auth.overlay_connection_auth()
    model_leaf = discovered.listing.model_id.rsplit("/", 1)[-1] or discovered.listing.model_id
    label = discovered.model_alias or model_leaf
    caps = discovered.chat_template_caps
    metadata = ModelOverlayMetadata(
        model_url_defaults=(
            "reported_context"
            if discovered.effective_context_window is not None
            else "profile_context"
            if discovered.matched_database_model is not None
            else "fallback_context"
        ),
        context_window=runtime_params.context_window,
        max_output_tokens=(
            runtime_params.max_output_tokens
            if (
                discovered.max_output_tokens is not None
                or (
                    discovered.server_kind == "llamacpp"
                    and discovered.matched_database_model is None
                )
            )
            else None
        ),
        # Only live modalities should override an explicit --model-profile.
        tokenizes=list(discovered.tokenizes) if discovered.tokenizes is not None else None,
        reasoning_effort_spec=(
            caps.reasoning_effort_override(runtime_params.reasoning_effort_spec)
            if caps is not None
            else None
        ),
    )
    if (
        caps is not None
        and discovered.matched_database_model is None
        and runtime_params.reasoning == "reasoning_content"
    ):
        metadata.reasoning = "reasoning_content"
    default_max_tokens = (
        discovered.max_output_tokens
        if (
            discovered.server_kind == "llamacpp"
            and discovered.max_output_tokens is not None
            and 0 < discovered.max_output_tokens < runtime_params.context_window
        )
        else None
    )
    manifest = ModelOverlayManifest(
        name=resolved_name,
        provider=provider,
        model=discovered.listing.model_id,
        profile=discovered.matched_database_model,
        connection=ModelOverlayConnection(
            base_url=catalog.endpoints.request_base_url,
            auth=conn_auth,
            api_key_env=conn_api_key_env,
        ),
        defaults=ModelOverlayDefaults(max_tokens=default_max_tokens),
        metadata=metadata,
        picker=ModelOverlayPicker(
            label=label,
            description=f"{catalog.server_label} endpoint",
            current=True,
        ),
    )
    return LoadedModelOverlay(
        manifest=manifest,
        manifest_path=Path("<model-url>"),
        secret_entry=None,
        override_model_parameters=runtime_params,
        override_api_key=override_api_key,
        preserve_wire_model_name=True,
        isolate_origin_headers=True,
        # Generated names are lookup keys, not user-facing aliases.
        display_name_override=None if overlay_name else model_leaf,
    )


def _format_unauthorized_error(
    url: str,
    *,
    auth: ModelUrlAuth,
    status_code: int,
) -> str:
    env_hint = (
        f" Check that {auth.api_key_env} holds a valid token, or pass --model-auth."
        if auth.api_key_env is not None
        else ""
    )
    if auth.is_hf_endpoint:
        return (
            f"Authentication failed (HTTP {status_code}) querying {url}. "
            "Set HF_TOKEN (without a Hub profile), configure hf.api_key in fastagent.secrets.yaml, "
            f"pass --model-auth <token>, or pass --model-api-key-env <ENV_VAR>.{env_hint}"
        )
    return (
        f"Authentication failed (HTTP {status_code}) querying {url}. "
        "Set GENERIC_API_KEY, pass --model-auth <token>, "
        f"or pass --model-api-key-env <ENV_VAR>.{env_hint}"
    )


def _endpoint_text(value: object) -> str | None:
    return strip_to_none(value) if isinstance(value, str) else None


def _endpoint_dict(value: object) -> dict[str, object]:
    return value if isinstance(value, dict) else {}


def _endpoint_strings(value: object) -> tuple[str, ...]:
    if not isinstance(value, list):
        return ()
    return tuple(text for item in value if (text := _endpoint_text(item)) is not None)


def _parse_models_payload(payload: object) -> tuple[ModelUrlModelListing, ...]:
    raw_items: object = payload
    if isinstance(payload, dict):
        raw_items = payload.get("data")
        if not isinstance(raw_items, list):
            raw_items = payload.get("models")

    if not isinstance(raw_items, list):
        raise ModelUrlDiscoveryError(
            "Model endpoint returned an unexpected /models payload (expected a 'data' list)."
        )

    models: list[ModelUrlModelListing] = []
    seen: set[str] = set()
    for raw_item in raw_items:
        item = _endpoint_dict(raw_item)
        model_id = _endpoint_text(item.get("id"))
        if model_id is None or model_id in seen:
            continue
        seen.add(model_id)

        owner = _endpoint_text(item.get("owned_by"))
        normalized_owner = strip_casefold(owner) if owner is not None else None
        raw_status = item.get("status")
        status = _endpoint_text(raw_status) or _endpoint_text(
            _endpoint_dict(raw_status).get("value")
        )
        status = strip_casefold(status) if status is not None else None
        meta = _endpoint_dict(item.get("meta"))
        arch = _endpoint_dict(item.get("architecture"))
        input_modalities = tuple(
            modality.lower() for modality in _endpoint_strings(arch.get("input_modalities"))
        )

        slot_ctx = positive_int_or_none(meta.get("n_ctx")) or positive_int_or_none(
            item.get("n_ctx")
        )
        context_length = positive_int_or_none(item.get("context_length"))
        served_max = positive_int_or_none(item.get("max_model_len"))
        # A stopped llama.cpp model's context_length is computed from its
        # configuration. It can still change at load time (e.g. --fit).
        configured_ctx: int | None = None
        if normalized_owner == "llamacpp":
            if status is not None and status not in LLAMA_CPP_READY_STATES:
                configured_ctx = context_length
                served_max = None
            else:
                served_max = slot_ctx or context_length or served_max
        else:
            advertised_input = positive_int_or_none(
                item.get("max_input_tokens")
            ) or positive_int_or_none(item.get("max_prompt_tokens"))
            if normalized_owner == "vllm":
                served_max = served_max or advertised_input
            else:
                served_max = advertised_input or served_max
            served_max = served_max or slot_ctx or context_length

        models.append(
            ModelUrlModelListing(
                model_id=model_id,
                owned_by=owner,
                root=_endpoint_text(item.get("root")),
                max_model_len=served_max,
                training_context_window=positive_int_or_none(meta.get("n_ctx_train")),
                aliases=_endpoint_strings(item.get("aliases")),
                status=status,
                configured_context_window=configured_ctx,
                input_modalities=input_modalities or None,
                parent=_endpoint_text(item.get("parent")),
            )
        )
    return tuple(models)


def _parse_llamacpp_props(
    payload: dict[str, object] | None, *, known_llamacpp: bool
) -> _LlamaCppProps | None:
    if payload is None:
        return None
    is_router = payload.get("role") == "router"
    has_router_markers = is_router and isinstance(payload.get("models_autoload"), bool)
    if not (
        known_llamacpp or has_router_markers or _LLAMACPP_PROPS_MARKER_KEYS.intersection(payload)
    ):
        return None
    version = _endpoint_text(payload.get("build_info"))
    if is_router:
        return _LlamaCppProps(details=None, is_router=True, version=version)
    try:
        details = parse_llamacpp_props_details(payload)
    except LlamaCppDiscoveryError:
        details = None
    return _LlamaCppProps(
        details=details,
        is_router=False,
        version=version,
        model_path=_endpoint_text(payload.get("model_path")),
    )


def _vllm_base_listing(
    catalog: ModelUrlDiscoveryCatalog, listing: ModelUrlModelListing
) -> ModelUrlModelListing | None:
    # vLLM serves aliases as independent base cards. Adapter cards instead link
    # to a base card via parent and omit the engine's max_model_len.
    if catalog.server_kind != "vllm" or listing.parent is None:
        return None
    return next(
        (
            item
            for item in catalog.models
            if item.model_id == listing.parent and item.parent is None
        ),
        None,
    )
