from __future__ import annotations

import base64
import os
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import replace
from typing import TYPE_CHECKING, Any

from openai import BadRequestError

from fast_agent.llm.provider.image_observations import combine_image_fits
from fast_agent.llm.provider.openai.openresponses_streaming import OpenResponsesStreamingMixin
from fast_agent.llm.provider.openai.provider_profiles import (
    apply_endpoint_effort,
    move_sampling_fields_to_extra_body,
)
from fast_agent.llm.provider.openai.responses import ResponsesLLM
from fast_agent.llm.provider.openai.responses_files import read_local_response_image
from fast_agent.llm.provider.openai.responses_raw_stream import open_raw_responses_stream
from fast_agent.llm.provider.prompt_image_limits import (
    count_budget,
    rejected_image_limit,
)
from fast_agent.llm.provider.request_images import image_slots
from fast_agent.llm.provider_types import Provider

if TYPE_CHECKING:
    from openai import AsyncOpenAI

    from fast_agent.llm.provider.openai.responses import _ResponsesSseRequest
    from fast_agent.types import RequestParams

DEFAULT_OPENRESPONSES_API_KEY = ""
DEFAULT_OPENRESPONSES_BASE_URL = "http://localhost:8080/v1"


class OpenResponsesLLM(OpenResponsesStreamingMixin, ResponsesLLM):
    """LLM implementation for Open Responses-compatible APIs."""

    config_section: str | None = "openresponses"
    _OPENRESPONSES_EXTRA_BODY_SAMPLING_KEYS = (
        "top_k",
        "min_p",
        "repetition_penalty",
    )

    def __init__(self, provider: Provider = Provider.OPENRESPONSES, **kwargs: Any) -> None:
        kwargs.pop("provider", None)
        super().__init__(provider=provider, **kwargs)

    _compatible_usage_payload = True

    def _uses_extended_stream_timeouts(self) -> bool:
        return True

    def _provider_api_key(self) -> str:
        from fast_agent.llm.provider_key_manager import ProviderKeyManager

        api_key = ProviderKeyManager.get_config_file_key(
            self.provider.config_name,
            self.context.config,
        )
        if api_key is not None:
            return api_key

        env_key = ProviderKeyManager.get_env_var(self.provider.config_name)
        if env_key is not None:
            return env_key

        return DEFAULT_OPENRESPONSES_API_KEY

    def _openresponses_settings(self) -> Any | None:
        config = getattr(self.context, "config", None)
        return getattr(config, "openresponses", None) if config is not None else None

    def _provider_config_fallback_sections(self) -> tuple[str, ...]:
        """OpenResponses settings should not inherit OpenAI provider defaults."""
        return ()

    @property
    def web_search_supported(self) -> bool:
        """OpenResponses backends vary; don't advertise interactive web search controls."""
        return False

    @property
    def service_tier_supported(self) -> bool:
        """OpenResponses backends vary; don't advertise interactive service-tier controls."""
        return False

    def _provider_base_url(self) -> str | None:
        base_url = os.getenv("OPENRESPONSES_BASE_URL", DEFAULT_OPENRESPONSES_BASE_URL)
        settings = self._openresponses_settings()
        if settings and settings.base_url:
            return settings.base_url
        return base_url

    def _responses_client(self) -> AsyncOpenAI:
        if self._uses_explicit_no_auth():
            return super()._responses_client()
        api_key = self._api_key()
        if api_key:
            return super()._responses_client()

        original_api_key = self._init_api_key
        self._init_api_key = DEFAULT_OPENRESPONSES_API_KEY or "openresponses-local"
        try:
            return super()._responses_client()
        finally:
            self._init_api_key = original_api_key

    def _apply_response_reasoning(self, base_args: dict[str, Any]) -> None:
        if not apply_endpoint_effort(self, base_args):
            super()._apply_response_reasoning(base_args)

    def _build_response_args(
        self,
        input_items: list[dict[str, Any]],
        request_params: RequestParams,
        tools: list | None,
    ) -> dict[str, Any]:
        arguments = super()._build_response_args(input_items, request_params, tools)
        move_sampling_fields_to_extra_body(
            arguments, self._OPENRESPONSES_EXTRA_BODY_SAMPLING_KEYS, copy_body=False
        )
        return arguments

    async def _normalize_input_image_part(
        self,
        client: AsyncOpenAI,
        part: dict[str, Any],
    ) -> tuple[dict[str, Any], bool]:
        """Inline local file:// images as data URIs rather than calling /v1/files.

        OpenResponses backends such as llama.cpp accept data: image URLs on
        /v1/responses but do not implement OpenAI's /v1/files upload API.
        """
        del client
        local_image = read_local_response_image(part.get("image_url"))
        if local_image is None:
            return part, False
        data_bytes, _, mime_type = local_image
        mime_type = mime_type or "application/octet-stream"
        encoded = base64.b64encode(data_bytes).decode("ascii")
        new_part = dict(part)
        new_part["image_url"] = f"data:{mime_type};base64,{encoded}"
        return new_part, True

    def _fit_prompt_images(
        self, request: _ResponsesSseRequest, limit: int, trigger: str
    ) -> _ResponsesSseRequest:
        fitted, report = self._image_fitter.fit(
            {"input": request.arguments["input"]}, count_budget(limit), update_watermark=False
        )
        if request.image_report is not None:
            # Retain file:// provenance, but measure the normalized input we actually fit.
            report = replace(
                combine_image_fits(request.image_report, report),
                max_images=limit,
                request_bytes_before=report.request_bytes_before,
            )
        return replace(
            request,
            arguments={**request.arguments, **fitted},
            image_report=report,
            image_trigger=trigger,
        )

    @asynccontextmanager
    async def _open_responses_sse_request(self, client: AsyncOpenAI, request: _ResponsesSseRequest):
        resolved = self._prompt_image_limits.for_request(self, request.arguments, key="input")
        if resolved is None:
            # Do not attribute an earlier file rewrite to a replacement payload.
            async with super()._open_responses_sse_request(
                client, replace(request, image_report=None)
            ) as stream:
                yield stream
            return

        model, policy = resolved
        attempt = request
        if policy.limit is not None:
            attempt = self._fit_prompt_images(request, policy.limit, "budget")

        # Only stream creation can be retried. Never replay a stream once yielded,
        # and learn the limit only after the retry stream has completed successfully.
        learned = None
        async with AsyncExitStack() as stack:
            try:
                stream = await stack.enter_async_context(
                    super()._open_responses_sse_request(client, attempt)
                )
            except BadRequestError as error:
                if not policy.adaptive:
                    raise
                sent = len(image_slots(attempt.arguments["input"], "responses"))
                learned = rejected_image_limit(error, sent=sent)
                if learned is None:
                    raise
                # A stricter cap must also replace any notices from the learned budget.
                retry = self._fit_prompt_images(request, learned, "http_400_image_count")
                self.logger.warning(
                    f"OpenResponses rejected {sent} images; retrying with a limit of {learned}."
                )
                self._record_provider_retry(error)
                stream = await stack.enter_async_context(
                    super()._open_responses_sse_request(client, retry)
                )
            yield stream
        if learned is not None:
            self._prompt_image_limits.remember(self, model, learned)

    def _response_sse_stream(
        self,
        *,
        client: AsyncOpenAI,
        arguments: dict[str, Any],
        timeout_seconds: float | None = None,
    ):
        return open_raw_responses_stream(
            client=client,
            arguments=arguments,
            timeout_seconds=timeout_seconds,
            label="OpenResponses",
        )
