from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

from fast_agent.llm.model_database import DEFAULT_PTC_ENABLED, ModelDatabase, ModelParameters
from fast_agent.llm.model_display_name import resolve_resolved_model_display_name
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.request_params import RequestParams

if TYPE_CHECKING:
    from fast_agent.llm.model_factory import ModelConfig
    from fast_agent.llm.model_info import ModelInfo
    from fast_agent.llm.model_overlays import LoadedModelOverlay
    from fast_agent.llm.reasoning_effort import ReasoningEffortSpec
    from fast_agent.llm.text_verbosity import TextVerbositySpec


ModelResolutionSource = Literal["overlay", "preset", "direct"]
_ANTHROPIC_WEB_SEARCH_PROVIDERS = frozenset({Provider.ANTHROPIC, Provider.ANTHROPIC_VERTEX})


@dataclass(frozen=True, slots=True)
class ResolvedModelSpec:
    """Hydrated model selection with dispatch, display, and metadata details."""

    raw_input: str
    selected_model_name: str
    source: ModelResolutionSource
    model_config: "ModelConfig"
    provider: Provider
    wire_model_name: str
    overlay: "LoadedModelOverlay | None" = None
    model_params: ModelParameters | None = None

    @property
    def overlay_name(self) -> str | None:
        overlay = self.overlay
        if overlay is None:
            return None
        return overlay.name

    @property
    def profile_name(self) -> str | None:
        return self.model_config.profile or (
            self.overlay.manifest.profile if self.overlay is not None else None
        )

    @property
    def display_name(self) -> str:
        return resolve_resolved_model_display_name(self) or self.wire_model_name

    @property
    def llm_init_kwargs(self) -> dict[str, object]:
        overlay = self.overlay
        if overlay is None:
            return {}
        return overlay.llm_init_kwargs()

    @property
    def context_window(self) -> int | None:
        model_info = self.build_model_info()
        return None if model_info is None else model_info.context_window

    @property
    def max_output_tokens(self) -> int | None:
        if self.provider == Provider.CODEX_RESPONSES:
            return None
        model_info = self.build_model_info()
        return None if model_info is None else model_info.max_output_tokens

    @property
    def default_max_tokens(self) -> int | None:
        if self.provider == Provider.CODEX_RESPONSES:
            return None
        overlay = self.overlay
        if overlay is None:
            return None
        return overlay.manifest.defaults.max_tokens

    @property
    def json_mode(self) -> str | None:
        model_params = self.model_params
        return model_params.json_mode if model_params is not None else None

    @property
    def structured_tool_policy(self) -> Literal["always", "defer", "no_tools"] | None:
        model_params = self.model_params
        return model_params.structured_tool_policy if model_params is not None else None

    def resolve_ptc_enabled(self, configured: bool | None = None) -> bool:
        """Apply a model-string override, then config, then the catalog default."""
        if self.model_config.ptc is not None:
            return self.model_config.ptc
        if configured is not None:
            return configured
        if self.model_params is not None:
            return self.model_params.ptc_enabled
        return DEFAULT_PTC_ENABLED

    @property
    def reasoning_mode(self) -> str | None:
        model_params = self.model_params
        return model_params.reasoning if model_params is not None else None

    @property
    def reasoning_effort_spec(self) -> ReasoningEffortSpec | None:
        model_params = self.model_params
        return model_params.reasoning_effort_spec if model_params is not None else None

    @property
    def text_verbosity_spec(self) -> TextVerbositySpec | None:
        model_params = self.model_params
        return model_params.text_verbosity_spec if model_params is not None else None

    @property
    def long_context_window(self) -> int | None:
        model_params = self.model_params
        return model_params.long_context_window if model_params is not None else None

    @property
    def response_transports(self) -> tuple[Literal["sse", "websocket"], ...] | None:
        model_params = self.model_params
        return model_params.response_transports if model_params is not None else None

    @property
    def response_websocket_providers(self) -> tuple[Provider, ...] | None:
        model_params = self.model_params
        return model_params.response_websocket_providers if model_params is not None else None

    @property
    def response_service_tiers(self) -> tuple[Literal["fast", "flex", "ultrafast"], ...] | None:
        model_params = self.model_params
        return model_params.response_service_tiers if model_params is not None else None

    @property
    def google_service_tiers(self) -> tuple[Literal["flex"], ...]:
        if self.provider == Provider.GOOGLE_VERTEX:
            return ModelDatabase.get_google_service_tiers(self.wire_model_name, vertex=True)
        model_params = self.model_params
        return model_params.google_service_tiers if model_params is not None else ()

    @property
    def stream_mode(self) -> Literal["openai", "manual"]:
        model_params = self.model_params
        if model_params is None:
            return "openai"
        return model_params.stream_mode

    @property
    def cache_ttl(self) -> Literal["5m", "1h"] | None:
        model_params = self.model_params
        return model_params.cache_ttl if model_params is not None else None

    @property
    def process_poll_default_wait_seconds(self) -> int:
        configured = self.model_config.process_poll_default_wait_seconds
        if configured is not None:
            return configured
        model_params = self.model_params
        return model_params.process_poll_default_wait_seconds if model_params is not None else 0

    @property
    def anthropic_web_search_version(self) -> str | None:
        model_params = self.model_params
        return model_params.anthropic_web_search_version if model_params is not None else None

    @property
    def anthropic_web_fetch_version(self) -> str | None:
        model_params = self.model_params
        return model_params.anthropic_web_fetch_version if model_params is not None else None

    @property
    def anthropic_required_betas(self) -> tuple[str, ...] | None:
        model_params = self.model_params
        return model_params.anthropic_required_betas if model_params is not None else None

    def apply_request_defaults(
        self,
        request_params: RequestParams | None,
    ) -> RequestParams | None:
        """Apply model-selection defaults to the provided request params."""
        effective_request_params = request_params
        config = self.model_config

        if config.max_tokens is not None:
            target = effective_request_params or RequestParams()
            effective_request_params = target.model_copy(update={"max_tokens": config.max_tokens})

        sampling_updates = {
            field_name: value
            for field_name, value in {
                "temperature": config.temperature,
                "top_p": config.top_p,
                "top_k": config.top_k,
                "min_p": config.min_p,
                "presence_penalty": config.presence_penalty,
                "repetition_penalty": config.repetition_penalty,
            }.items()
            if value is not None
        }
        if sampling_updates:
            target = effective_request_params or RequestParams()
            effective_request_params = target.model_copy(update=sampling_updates)

        if config.streaming_timeout_configured:
            target = effective_request_params or RequestParams()
            if "streaming_timeout" not in target.model_fields_set:
                effective_request_params = target.model_copy(
                    update={"streaming_timeout": config.streaming_timeout}
                )

        return _apply_unset_request_defaults(
            effective_request_params,
            {
                "service_tier": config.service_tier,
                "structured_tool_policy": config.structured_tool_policy,
                "max_tokens": self.default_max_tokens,
            },
        )

    def build_llm_kwargs(self) -> dict[str, object]:
        """Build constructor kwargs implied by the resolved model selection."""
        config = self.model_config
        kwargs: dict[str, object] = {}

        if config.reasoning_effort:
            kwargs["reasoning_effort"] = config.reasoning_effort
        if config.text_verbosity:
            kwargs["text_verbosity"] = config.text_verbosity
        if config.structured_output_mode:
            kwargs["structured_output_mode"] = config.structured_output_mode
        if config.replay_reasoning is not None:
            kwargs["replay_reasoning"] = config.replay_reasoning
        if config.long_context:
            kwargs["long_context"] = True
        if config.transport:
            kwargs["transport"] = config.transport
        if config.lite is not None and self.provider == Provider.CODEX_RESPONSES:
            kwargs["lite"] = config.lite
        if config.compaction is not None:
            kwargs["compaction"] = config.compaction
        if config.compact_at is not None:
            kwargs["compact_at"] = config.compact_at
        if config.context_window is not None:
            kwargs["context_window"] = config.context_window
        if config.web_search is not None and self.provider in {
            *_ANTHROPIC_WEB_SEARCH_PROVIDERS,
            Provider.RESPONSES,
            Provider.OPENRESPONSES,
            Provider.CODEX_RESPONSES,
            Provider.COPILOT,
            Provider.XAI,
            Provider.META_AI,
            Provider.DEEPSEEK,
            Provider.GOOGLE,
            Provider.GOOGLE_VERTEX,
        }:
            kwargs["web_search"] = config.web_search
        if config.x_search is not None and self.provider == Provider.XAI:
            kwargs["x_search"] = config.x_search
        if config.web_fetch is not None and self.provider in {Provider.ANTHROPIC, Provider.COPILOT}:
            kwargs["web_fetch"] = config.web_fetch
        if config.task_budget_configured and self.provider in {
            Provider.ANTHROPIC,
            Provider.ANTHROPIC_VERTEX,
        }:
            kwargs["task_budget_tokens"] = config.task_budget_tokens

        return kwargs

    def build_model_info(self, *, context_window_override: int | None = None) -> "ModelInfo | None":
        """Return effective model info for UI/reporting."""
        from fast_agent.llm.model_info import ModelInfo

        if context_window_override is None and self.model_config.context_window is not None:
            context_window_override = self.model_config.context_window
        if context_window_override is None and self.model_config.long_context:
            context_window_override = self.long_context_window

        model_params = self.model_params
        if model_params is None:
            info = ModelInfo.from_name(self.wire_model_name, self.provider)
            overlay_metadata = self.overlay.manifest.metadata if self.overlay is not None else None
            if info is None and overlay_metadata is None:
                return None
            if info is not None and context_window_override is None and overlay_metadata is None:
                return info

            context_window = context_window_override
            if context_window is None and overlay_metadata is not None:
                context_window = overlay_metadata.context_window
            if context_window is None and info is not None:
                context_window = info.context_window

            max_output_tokens = None
            if overlay_metadata is not None:
                max_output_tokens = overlay_metadata.max_output_tokens
            if max_output_tokens is None and info is not None:
                max_output_tokens = info.max_output_tokens

            tokenizes = None
            if overlay_metadata is not None:
                tokenizes = overlay_metadata.tokenizes
            if tokenizes is None and info is not None:
                tokenizes = info.tokenizes

            return ModelInfo(
                name=info.name if info is not None else self.wire_model_name,
                provider=info.provider if info is not None else self.provider,
                context_window=context_window,
                max_output_tokens=(
                    None if self.provider == Provider.CODEX_RESPONSES else max_output_tokens
                ),
                tokenizes=tokenizes or ["text/plain"],
                json_mode=info.json_mode if info is not None else None,
                reasoning=info.reasoning if info is not None else None,
            )

        context_window = (
            context_window_override
            if context_window_override is not None
            else model_params.context_window
        )
        return ModelInfo(
            name=self.wire_model_name,
            provider=self.provider,
            context_window=context_window,
            max_output_tokens=(
                None
                if self.provider == Provider.CODEX_RESPONSES
                else model_params.max_output_tokens
            ),
            tokenizes=model_params.tokenizes,
            json_mode=model_params.json_mode,
            reasoning=model_params.reasoning,
            fallback_to_model_database=False,
        )


def _apply_unset_request_defaults(
    request_params: RequestParams | None,
    defaults: dict[str, object | None],
) -> RequestParams | None:
    updates = _unset_request_defaults(request_params, defaults)
    if not updates:
        return request_params

    target = request_params if request_params is not None else RequestParams()
    return target.model_copy(update=updates)


def _unset_request_defaults(
    request_params: RequestParams | None,
    defaults: dict[str, object | None],
) -> dict[str, object]:
    explicit_fields = request_params.model_fields_set if request_params is not None else frozenset()
    return {
        field_name: value
        for field_name, value in defaults.items()
        if value is not None and field_name not in explicit_fields
    }


_GGUF_QUANT_TAG_RE = re.compile(
    r":(?:iq[1-4]|q[2-8]|bf16|f16|f32|mxfp4|fp8|ud-)",
    re.IGNORECASE,
)


def _looks_like_local_model_path(value: str) -> bool:
    stripped = value.strip()
    if not stripped:
        return False
    if stripped.startswith(("/", "./", "../", "~/")):
        return True
    if len(stripped) >= 3 and stripped[1] == ":" and stripped[2] in ("/", "\\"):
        return True
    return stripped.lower().endswith(".gguf")


def _looks_like_gguf_model_ref(value: str) -> bool:
    stripped = value.strip()
    if not stripped:
        return False
    lower = stripped.lower()
    if "-gguf" in lower or "_gguf" in lower or lower.endswith(".gguf"):
        return True
    return bool(_GGUF_QUANT_TAG_RE.search(stripped))


def resolve_base_model_params(
    *,
    provider: Provider,
    model_name: str,
) -> ModelParameters | None:
    """Resolve base model metadata without preferring overlay runtime mutations."""
    if provider == Provider.HUGGINGFACE and ":" in model_name:
        # A pinned backend is already known to the picker, before LLM creation.
        from fast_agent.llm.provider.openai.huggingface_router_profiles import (
            HUGGINGFACE_ROUTE_PROFILES,
        )
        from fast_agent.llm.router_profiles import RouterRoute

        model_name, backend = model_name.rsplit(":", 1)
        params = ModelDatabase.get_model_params(model_name, provider=provider)
        route = RouterRoute(model=ModelDatabase.normalize_model_name(model_name), backend=backend)
        profile = HUGGINGFACE_ROUTE_PROFILES.resolve(route)
        return profile.limit_model_params(params) if profile and params else params
    params = ModelDatabase.get_model_params(model_name, provider=provider)
    if (
        params is None
        and provider in {Provider.GENERIC, Provider.OPENRESPONSES}
        and (_looks_like_local_model_path(model_name) or _looks_like_gguf_model_ref(model_name))
    ):
        from fast_agent.llm.llamacpp_discovery import match_llamacpp_model_database_entry

        matched = match_llamacpp_model_database_entry(model_name.replace("\\", "/"))
        if matched is not None:
            return matched[1]
    return params
