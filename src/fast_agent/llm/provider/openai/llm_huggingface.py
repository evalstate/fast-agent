import json
import math
import os
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal
from urllib.parse import urlsplit

from openai import APIStatusError, AsyncOpenAI, BadRequestError

from fast_agent.config import HUGGINGFACE_DEFAULT_MODEL as DEFAULT_HUGGINGFACE_MODEL
from fast_agent.config import HuggingFaceSettings
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.provider.openai.huggingface_router_profiles import (
    GENERIC_REASONING_TOGGLE,
    HUGGINGFACE_CUSTOM_ENDPOINT_BACKEND,
    HUGGINGFACE_ROUTE_PROFILES,
    HuggingFaceRouteProfile,
)
from fast_agent.llm.provider.openai.llm_openai import (
    _OpenAICompletionRequest,
    _OpenAICompletionResponse,
)
from fast_agent.llm.provider.openai.llm_openai_compatible import OpenAICompatibleLLM
from fast_agent.llm.provider.openai.provider_profiles import move_sampling_fields_to_extra_body
from fast_agent.llm.provider.request_images import (
    ChatRequestImageFitter,
    ImageBudget,
    ImageFitReport,
    request_bytes,
)
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import EFFORT_LEVELS, ReasoningEffortSetting
from fast_agent.llm.router_profiles import RouterRoute
from fast_agent.types import RequestParams

if TYPE_CHECKING:
    from openai.types.completion_usage import CompletionUsage

HUGGINGFACE_BASE_URL = "https://router.huggingface.co/v1"


def _openrouter_upstream_detail(error: APIStatusError) -> str | None:
    """Read only upstream diagnostic fields, never the full router/account envelope."""
    if error.response.headers.get("x-inference-provider") != "openrouter":
        return None
    body = error.body
    metadata = body.get("metadata") if isinstance(body, dict) else None
    if not isinstance(metadata, dict):
        return None
    raw = metadata.get("raw")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        detail = raw
    except Exception:
        # Optional diagnostics must never replace the original fatal HTTP 400,
        # including parser recursion or integer-conversion failures.
        return None
    else:
        # OpenRouter wraps the upstream JSON in a string. Do not dump arbitrary
        # fields: the response can contain account identifiers and request data.
        upstream = payload.get("error", payload) if isinstance(payload, dict) else payload
        detail = upstream.get("message") if isinstance(upstream, dict) else upstream
        if not isinstance(detail, str):
            return None
    if not detail.strip():
        return None
    provider = metadata.get("provider_name")
    if isinstance(provider, str) and provider.strip():
        detail = f"{provider.strip()}: {detail.strip()}"
    detail = " ".join(detail.split())
    return detail if len(detail) <= 400 else f"{detail[:399]}…"


class HuggingFaceLLM(OpenAICompatibleLLM):
    _HF_EXTRA_BODY_SAMPLING_KEYS = (
        "top_k",
        "min_p",
        "repetition_penalty",
    )

    def __init__(self, **kwargs) -> None:
        explicit_reasoning_effort = "reasoning_effort" in kwargs
        self._reasoning_disable_warning_emitted = False
        self._hf_provider_suffix: str | None = None
        self._image_fitter = ChatRequestImageFitter()
        kwargs.pop("provider", None)
        super().__init__(provider=Provider.HUGGINGFACE, **kwargs)
        self._apply_prompt_context_window()
        if not explicit_reasoning_effort:
            # HuggingFace inherits the OpenAI-compatible transport, but not the
            # OpenAI provider's default reasoning_effort. When no HF model query
            # or preset supplied reasoning explicitly, use the model metadata
            # default during request shaping.
            self.set_reasoning_effort(None)

    def clear(self, *, clear_prompts: bool = False) -> None:
        super().clear(clear_prompts=clear_prompts)
        self._image_fitter.reset_watermark()

    def set_reasoning_effort(self, setting: ReasoningEffortSetting | None) -> None:
        spec = self.reasoning_effort_spec
        if (
            setting is not None
            and spec is not None
            and (setting.value == "none" or setting.value is False)
        ):
            if spec.kind == "toggle" or spec.allow_toggle_disable:
                setting = ReasoningEffortSetting(kind="toggle", value=False)
            elif spec.kind == "effort" and "none" not in (spec.allowed_efforts or []):
                lowest = next(
                    (
                        effort
                        for effort in EFFORT_LEVELS[2:]
                        if effort in (spec.allowed_efforts or [])
                    ),
                    None,
                )
                if lowest is not None:
                    setting = ReasoningEffortSetting(kind="effort", value=lowest)
                    if not self._reasoning_disable_warning_emitted:
                        self.logger.warning(
                            f"Reasoning cannot be disabled for '{self._model_name}'; "
                            f"using lowest supported effort '{lowest}'."
                        )
                        self._reasoning_disable_warning_emitted = True
        super().set_reasoning_effort(setting)

    def _ensure_resolved_model_spec(self, provider: Provider) -> None:
        super()._ensure_resolved_model_spec(provider)
        # Direct construction and hf.default_provider can select the route at bind time.
        spec = self._resolved_model_spec
        profile = self._route_profile(self._model_name)
        if profile and spec.model_params is not None:
            params = profile.limit_model_params(spec.model_params)
            if params is not spec.model_params:
                self._resolved_model_spec = replace(spec, model_params=params)

    def _apply_prompt_context_window(self) -> None:
        if self._explicit_context_window is not None:
            return
        profile = self._route_profile(self.default_request_params.model)
        if profile is None or profile.prompt_context_window is None:
            return
        prompt_context_window = profile.prompt_context_window
        max_tokens = self.default_request_params.max_tokens
        # Reserve output for compaction only. The outbound clamp subtracts the
        # prompt itself and needs the full window, not the remaining prompt budget.
        model_context_window = self._resolved_model_spec.context_window
        self._context_window_override = model_context_window
        if max_tokens is not None and model_context_window is not None:
            if profile.max_output_tokens is not None:
                max_tokens = min(max_tokens, profile.max_output_tokens)
            prompt_context_window = max(model_context_window - max_tokens, 1)
        self._usage_accumulator.set_context_window_size(prompt_context_window)

    def _initialize_default_params(self, kwargs: dict) -> RequestParams:
        """Initialize HuggingFace-specific default parameters"""
        kwargs = kwargs.copy()
        requested_model = self._resolve_default_model_name(
            kwargs.get("model"),
            DEFAULT_HUGGINGFACE_MODEL,
        )
        if self._preserves_opaque_wire_model_name():
            base_model, explicit_provider = requested_model, None
        else:
            base_model, explicit_provider = self._split_provider_suffix(requested_model)
        base_model = base_model or requested_model
        kwargs["model"] = base_model

        # Determine which provider suffix to use
        provider_suffix = explicit_provider or self._resolve_default_provider()
        self._hf_provider_suffix = provider_suffix

        # Get base defaults from parent (includes ModelDatabase lookup)
        base_params = super()._initialize_default_params(kwargs)
        profile = self._route_profile(base_model)
        if profile and profile.omit_default_max_tokens:
            base_params.max_tokens = None
        elif profile and profile.default_max_tokens is not None:
            base_params.max_tokens = profile.default_max_tokens
        elif profile and profile.max_output_tokens is not None:
            if base_params.max_tokens is not None:
                base_params.max_tokens = min(base_params.max_tokens, profile.max_output_tokens)

        # Override with HuggingFace-specific settings
        base_params.model = base_model
        base_params.parallel_tool_calls = True

        return base_params

    def _hf_settings(self) -> HuggingFaceSettings:
        config = self.context.config
        return config.hf if config and config.hf else HuggingFaceSettings()

    def _image_budget(self) -> ImageBudget:
        settings = self._hf_settings()
        return ImageBudget(
            max_dimension=settings.image_max_dimension,
            reencode_min_bytes=settings.image_reencode_min_bytes,
            max_request_bytes=settings.max_request_bytes,
        )

    def _fit_request_images(
        self, request: _OpenAICompletionRequest, budget: ImageBudget
    ) -> tuple[_OpenAICompletionRequest, ImageFitReport]:
        arguments, report = self._image_fitter.fit(request.arguments, budget)
        if report.changed:
            self.logger.info(
                "Fitted inline images to the HuggingFace request limits",
                data={
                    "model": request.model_name,
                    "images": report.images,
                    "resized": report.resized,
                    "reencoded": report.reencoded,
                    "omitted": report.omitted,
                    "request_bytes_before": report.request_bytes_before,
                    "request_bytes_after": report.request_bytes_after,
                    "max_request_bytes": budget.max_request_bytes,
                    "dimensions": report.dimensions,
                },
            )
        return replace(request, arguments=arguments), report

    async def _create_openai_streaming_response(
        self,
        client: AsyncOpenAI,
        request: _OpenAICompletionRequest,
        capture_filename: Path | None,
    ) -> _OpenAICompletionResponse:
        try:
            return await super()._create_openai_streaming_response(
                client, request, capture_filename
            )
        except BadRequestError as error:
            if self._uses_huggingface_router():
                detail = _openrouter_upstream_detail(error)
                if detail:
                    # Fatal 400s bypass _handle_retry_failure. Keep the same SDK
                    # exception and retry classification, but make its message useful.
                    error.message = f"{error.message} — {detail}"
                    error.args = (error.message,)
            raise

    async def _run_openai_completion_request(
        self, request: _OpenAICompletionRequest
    ) -> _OpenAICompletionResponse:
        if not self._uses_huggingface_router():
            # Custom endpoints use only the shared Chat image-count policy.
            return await super()._run_openai_completion_request(request)
        budget = self._image_budget()
        fitted, report = self._fit_request_images(request, budget)
        self._record_image_fit(report, wire_format="chat_completions")
        try:
            return await super()._run_openai_completion_request(fitted)
        except APIStatusError as error:
            if error.status_code != 413 or not report.images:
                raise
            # Shrink the body by dropping older images, without re-encoding survivors.
            sent = request_bytes(fitted.arguments)
            retry_budget = ImageBudget(
                max_dimension=None,
                reencode_min_bytes=None,
                max_request_bytes=sent // 2,
                soft_request_limit=True,
            )
            retry_args, retry_report = self._image_fitter.fit(
                fitted.arguments, retry_budget, update_watermark=False
            )
            if not retry_report.changed or retry_report.request_bytes_after >= sent:
                raise
            self._image_fitter.record_retry(retry_report)
            retry = replace(fitted, arguments=retry_args)
            self.logger.warning(
                "HuggingFace rejected the request as too large (413); resending with fewer images",
                data={
                    "model": request.model_name,
                    "request_bytes": sent,
                    "retry_request_bytes": retry_report.request_bytes_after,
                    "omitted": retry_report.omitted,
                },
            )
            self._record_provider_retry(error)
            self._record_image_fit(
                retry_report, wire_format="chat_completions", trigger="http_413", previous=report
            )
            return await super()._run_openai_completion_request(retry)

    def _provider_base_url(self) -> str:
        base_url = None
        if self.context.config and self.context.config.hf:
            base_url = self.context.config.hf.base_url

        return base_url if base_url else HUGGINGFACE_BASE_URL

    def _prepare_api_request(
        self, messages, tools: list | None, request_params: RequestParams
    ) -> dict[str, Any]:
        arguments = super()._prepare_api_request(messages, tools, request_params)
        self._omit_empty_tools(arguments)
        move_sampling_fields_to_extra_body(arguments, self._HF_EXTRA_BODY_SAMPLING_KEYS)
        self._apply_reasoning_toggle(arguments)
        profile = self._route_profile(arguments.get("model"))
        if profile and profile.use_legacy_json_schema and self._uses_huggingface_router():
            self._use_legacy_json_schema(arguments)
        if profile and profile.max_output_tokens is not None:
            max_tokens = arguments.get("max_tokens")
            if isinstance(max_tokens, int):
                arguments["max_tokens"] = min(max_tokens, profile.max_output_tokens)
        model_name = arguments.get("model")
        base_model, explicit_provider = self._split_provider_suffix(model_name)
        base_model = base_model or model_name
        if not base_model:
            return arguments

        provider_suffix = explicit_provider or self._hf_provider_suffix
        if provider_suffix:
            arguments["model"] = f"{base_model}:{provider_suffix}"
        else:
            arguments["model"] = base_model
        return arguments

    def _resolve_usage_attribution(
        self,
        model_name: str,
        arguments: dict[str, Any],
    ) -> tuple[str, str | None]:
        wire_model = arguments.get("model")
        if not isinstance(wire_model, str):
            return model_name, None
        base_model, upstream_provider = self._split_provider_suffix(wire_model)
        return base_model or model_name, upstream_provider

    def _reported_chat_cost_usd(self, usage: "CompletionUsage") -> float | None:
        if not self._uses_huggingface_router():
            return None
        cost = (usage.model_extra or {}).get("cost")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool) and 0 <= cost < math.inf:
            return cost
        return None

    @staticmethod
    def _omit_empty_tools(arguments: dict[str, Any]) -> None:
        if arguments.get("tools") == []:
            arguments.pop("tools")
            if arguments.get("tool_choice") == "none":
                arguments.pop("tool_choice")

    @staticmethod
    def _use_legacy_json_schema(arguments: dict[str, Any]) -> None:
        response_format = arguments.get("response_format")
        if not isinstance(response_format, dict) or response_format.get("type") != "json_schema":
            return
        json_schema = response_format.get("json_schema")
        if not isinstance(json_schema, dict) or "schema" not in json_schema:
            return
        # HF's Together adapter flattens json_schema to {type: json_schema, schema: ...},
        # which this route rejects. Together's legacy json_object + schema envelope
        # avoids that translation. Retain the schema; this is NOT bare JSON-object mode.
        arguments["response_format"] = {"type": "json_object", "schema": json_schema["schema"]}

    def _apply_reasoning_toggle(self, arguments: dict[str, Any]) -> None:
        spec = self.reasoning_effort_spec
        profile = self._route_profile(arguments.get("model"))
        reasoning_profile = profile.reasoning if profile else None
        if reasoning_profile is None:
            if spec is None or spec.kind != "toggle":
                return
            reasoning_profile = GENERIC_REASONING_TOGGLE
        reasoning_profile.apply(
            arguments,
            setting=self.reasoning_effort,
            spec=spec,
        )

    def _get_model_stream_mode(self, model_name: str | None) -> Literal["openai", "manual"]:
        profile = self._route_profile(model_name)
        if profile and profile.stream_mode:
            return profile.stream_mode
        return super()._get_model_stream_mode(model_name)

    def _preserves_raw_reasoning_history(self, model: str) -> bool:
        profile = self._route_profile(model)
        return profile is not None and profile.preserve_raw_reasoning

    def _should_emit_reasoning_stream(self, reasoning_mode: str | None) -> bool:
        if reasoning_mode not in {"stream", "reasoning_content", "tags", "gpt_oss"}:
            return True
        return self._reasoning_display_enabled()

    def _structured_json_mode(self, request_params: RequestParams | None = None) -> str | None:
        model_name = (
            request_params.model
            if request_params and request_params.model
            else self.default_request_params.model
        )
        profile = self._route_profile(model_name)
        if profile and profile.structured_json_mode:
            return profile.structured_json_mode
        return super()._structured_json_mode(request_params)

    def _reasoning_display_enabled(self) -> bool:
        spec = self.reasoning_effort_spec
        if spec is None or spec.kind != "toggle":
            return True

        effective = self.reasoning_effort or spec.default
        if effective is None:
            return True
        if isinstance(effective, ReasoningEffortSetting) and effective.kind == "toggle":
            return bool(effective.value)
        return True

    def _route_profile(self, model: str | None) -> HuggingFaceRouteProfile | None:
        route = self._router_route(model)
        if route is None:
            return None
        profile_spec = (
            self._resolved_model_spec.profile_name
            if self._resolved_model_spec is not None and self._resolved_model_matches(model)
            else None
        )
        if profile_spec is not None:
            profile_model = ModelDatabase.normalize_model_name(profile_spec)
            if profile_model:
                return HUGGINGFACE_ROUTE_PROFILES.resolve(
                    RouterRoute(model=profile_model, backend=route.backend)
                )
        return HUGGINGFACE_ROUTE_PROFILES.resolve(route)

    def _preserves_opaque_wire_model_name(self) -> bool:
        overlay = self._resolved_model_spec.overlay if self._resolved_model_spec else None
        return bool(overlay is not None and overlay.preserve_wire_model_name)

    def _router_route(self, model: str | None) -> RouterRoute | None:
        if not model:
            return None
        if self._preserves_opaque_wire_model_name():
            base_model, explicit_provider = model, None
        else:
            base_model, explicit_provider = self._split_provider_suffix(model)
        normalized_model = ModelDatabase.normalize_model_name(base_model or model)
        if not normalized_model:
            return None
        backend = explicit_provider or self._hf_provider_suffix
        if backend is None and not self._uses_huggingface_router():
            # A dedicated HF endpoint does not use a router-provider suffix in
            # its wire model. Use an internal marker solely for route-profile
            # selection so known model contracts still apply.
            backend = HUGGINGFACE_CUSTOM_ENDPOINT_BACKEND
        return RouterRoute(
            model=normalized_model,
            backend=backend,
        )

    def _uses_prompt_image_limits(self) -> bool:
        return not self._uses_huggingface_router()

    def _uses_extended_stream_timeouts(self) -> bool:
        return not self._uses_huggingface_router()

    def _should_probe_runtime_context_window(self) -> bool:
        if getattr(self, "_runtime_context_window_probed", False):
            return False
        if self._explicit_context_window is not None:
            return False
        overlay = self._resolved_model_spec.overlay
        if overlay is not None and overlay.manifest.metadata.context_window is not None:
            return False
        return not self._uses_huggingface_router() and bool(self._base_url())

    def _uses_huggingface_router(self) -> bool:
        effective = urlsplit(self._base_url() or "")
        default = urlsplit(HUGGINGFACE_BASE_URL)
        effective_port = effective.port or (443 if effective.scheme.casefold() == "https" else 80)
        default_port = default.port or (443 if default.scheme.casefold() == "https" else 80)
        return (
            effective.scheme.casefold() == default.scheme.casefold()
            and effective.hostname == default.hostname
            and effective_port == default_port
            and effective.path.rstrip("/") == default.path.rstrip("/")
            and effective.query == default.query
        )

    def _resolve_default_provider(self) -> str | None:
        if not self._uses_huggingface_router():
            return None
        config_provider = None
        if self.context and self.context.config and self.context.config.hf:
            config_provider = self.context.config.hf.default_provider
        env_provider = os.getenv("HF_DEFAULT_PROVIDER")
        return config_provider or env_provider

    @staticmethod
    def _split_provider_suffix(model: str | None) -> tuple[str | None, str | None]:
        if not model or ":" not in model:
            return model, None
        base, suffix = model.rsplit(":", 1)
        if not base:
            return model, None
        return base, suffix or None

    def get_hf_display_info(self) -> dict[str, str]:
        """Return display information for HuggingFace model and provider.

        Returns:
            dict with 'model' and 'provider' keys
        """
        model = self.default_request_params.model if self.default_request_params else None
        provider = self._hf_provider_suffix or "auto-routing"
        return {"model": model or DEFAULT_HUGGINGFACE_MODEL, "provider": provider}
