"""Restore a session's in-memory model route without selecting a different model."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import httpx

from fast_agent.core.exceptions import AgentConfigError
from fast_agent.llm import llamacpp_discovery as llama
from fast_agent.llm import model_url_discovery as endpoint
from fast_agent.llm.model_overlays import register_ephemeral_model_overlay

from .run_request import ResumeEndpoint

if TYPE_CHECKING:
    from fast_agent.llm.model_overlays import LoadedModelOverlay
    from fast_agent.session.snapshot import SessionAgentSnapshot, SessionModelOverlayRef

    from .run_request import AgentRunRequest


async def _local_overlay(model_id: str, alias: str, url: str | None) -> LoadedModelOverlay:
    # Legacy sessions have no URL. A responding server on the first port
    # doesn't mean it's the one hosting the saved model.
    failures = []
    for candidate in llama.candidate_local_llamacpp_urls(url):
        base_url = endpoint.normalize_model_url(candidate).request_base_url
        try:
            catalog = await llama.discover_llamacpp_models(
                url=base_url, timeout_seconds=llama.DEFAULT_LOCAL_PROBE_TIMEOUT_SECONDS
            )
        except llama.LlamaCppDiscoveryError:
            failures.append(f"{base_url}: no llama.cpp catalog")
            continue
        ids = [item.model_id for item in catalog.models]
        if model_id not in ids:
            failures.append(f"{base_url}: available models: {', '.join(ids)}")
            continue
        discovered = await llama.interrogate_llamacpp_model(catalog=catalog, model_id=model_id)
        return llama.build_ephemeral_llamacpp_overlay(
            discovered_model=discovered,
            base_url=catalog.endpoints.request_base_url,
            overlay_name=alias,
        )
    raise llama.LlamaCppDiscoveryError("Tried " + "; ".join(failures))


async def _url_overlay(
    request: AgentRunRequest,
    options: ResumeEndpoint,
    url: str,
    model_id: str,
    alias: str,
    *,
    responses: bool,
) -> LoadedModelOverlay:
    from .model_bootstrap import load_request_settings

    # A URL read from a session must not gain access to ambient provider keys.
    explicit = options.model_url is not None
    catalog = await endpoint.discover_model_url_catalog(
        url=url,
        model_auth=options.model_auth,
        api_key_env=options.model_api_key_env,
        config=load_request_settings(request) if explicit else None,
        allow_implicit_auth=explicit,
    )
    ids = [item.model_id for item in catalog.models]
    if model_id not in ids:
        raise endpoint.ModelUrlDiscoveryError(
            f"{catalog.endpoints.request_base_url}: available models: {', '.join(ids)}"
        )
    discovered = await endpoint.interrogate_model_url_model(catalog=catalog, model_id=model_id)
    return endpoint.build_ephemeral_model_url_overlay(
        discovered=discovered, catalog=catalog, overlay_name=alias, use_responses=responses
    )


async def reconnect_endpoint(
    request: AgentRunRequest, agent: SessionAgentSnapshot, ref: SessionModelOverlayRef
) -> str:
    """Register the original alias so bootstrap and hydration use the same route."""
    options = request.resume_endpoint or ResumeEndpoint()
    local = ref.ephemeral_source == "<local>"
    flag = "--base-url" if local else "--model-url"
    retry = f"fast-agent --resume {request.resume} {flag} <url>"
    model_id = agent.model
    spec = agent.model_spec
    if not model_id or not spec:
        raise AgentConfigError("Cannot reconnect: the session is missing its model ID or alias.")
    alias = spec.partition("?")[0]
    requested = options.requested_model if request.resume_endpoint else request.model
    if requested and requested.partition("?")[0].strip() not in ("", model_id, alias):
        if request.resume_endpoint is None:
            # An explicit replacement, not a selector for endpoint discovery.
            # Don't probe the old server or restore its settings during hydration.
            request.resume_model_override = requested
            return requested
        raise AgentConfigError(
            f"This session uses {model_id!r}. Omit --model to resume it without changing models."
        )
    if (local and options.model_url) or (not local and (options.local or options.base_url)):
        raise AgentConfigError(f"This session uses a different connector. Retry with: {retry}")

    url = options.base_url or options.model_url or ref.endpoint_url
    if ref.requires_auth and not (options.base_url or options.model_url):
        if not local:
            retry += " --model-api-key-env <ENV_VAR>"
        raise AgentConfigError(f"Credentials for {model_id!r} were not saved. Retry with: {retry}")
    try:
        if local:
            overlay = await _local_overlay(model_id, alias, url)
        elif url:
            responses = (
                agent.provider == "openresponses"
                if options.model_api is None
                else options.model_api == "responses"
            )
            overlay = await _url_overlay(
                request, options, url, model_id, alias, responses=responses
            )
        else:
            raise AgentConfigError(
                f"The custom endpoint for {model_id!r} was not saved. Retry with: {retry}"
            )
    except (
        llama.LlamaCppDiscoveryError,
        endpoint.ModelUrlDiscoveryError,
        httpx.HTTPError,
        httpx.InvalidURL,
        ValueError,
    ) as exc:
        connector = "llama.cpp" if local else "custom endpoint"
        raise AgentConfigError(
            f"Cannot reconnect to {connector} model {model_id!r}. {exc}",
            f"Check the server or specify the endpoint: {retry}",
        ) from exc

    # The saved alias is an internal lookup key, not a user-selected name.
    register_ephemeral_model_overlay(
        replace(overlay, display_name_override=model_id.rsplit("/", 1)[-1] or model_id)
    )
    return spec
