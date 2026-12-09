from fast_agent.constants import (
    DEFAULT_GENERIC_STREAM_START_TIMEOUT,
    DEFAULT_GENERIC_STREAMING_TIMEOUT,
)
from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.provider.openai.provider_profiles import OpenAIProviderProfile
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.request_params import RequestParams

DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434/v1"
DEFAULT_OLLAMA_MODEL = "llama3.2:latest"


class GenericLLM(OpenAILLM):
    _EXTRA_BODY_SAMPLING_KEYS = ("top_k", "min_p", "repetition_penalty")
    provider_profile = OpenAIProviderProfile(
        provider=Provider.GENERIC,
        default_model=DEFAULT_OLLAMA_MODEL,
        default_base_url=DEFAULT_OLLAMA_BASE_URL,
        base_url_env="GENERIC_BASE_URL",
        parallel_tool_calls=True,
        use_model_db_max_tokens=False,
        extra_body_sampling_keys=_EXTRA_BODY_SAMPLING_KEYS,
    )

    def _default_unknown_model_reasoning_mode(self) -> str | None:
        return "reasoning_content"

    def get_request_params(self, request_params: RequestParams | None = None) -> RequestParams:
        resolved = super().get_request_params(request_params)
        if (
            "streaming_timeout" not in resolved.model_fields_set
            and resolved.streaming_timeout is not None
            and resolved.streaming_timeout < DEFAULT_GENERIC_STREAMING_TIMEOUT
        ):
            updated = resolved.model_copy(
                update={"streaming_timeout": DEFAULT_GENERIC_STREAMING_TIMEOUT}
            )
            updated.model_fields_set.discard("streaming_timeout")
            return updated
        return resolved

    def _stream_start_timeout(self, request_params: RequestParams) -> float | None:
        timeout = request_params.streaming_timeout
        if (
            "streaming_timeout" not in request_params.model_fields_set
            and timeout is not None
            and timeout < DEFAULT_GENERIC_STREAM_START_TIMEOUT
        ):
            return DEFAULT_GENERIC_STREAM_START_TIMEOUT
        return timeout

    def _provider_base_url(self) -> str | None:
        if self.context.config and self.context.config.generic:
            return self.context.config.generic.base_url
        return super()._provider_base_url()
