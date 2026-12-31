from fast_agent.core.exceptions import ProviderKeyError
from fast_agent.llm.model_database import ModelDatabase
from fast_agent.llm.openrouter_model_lookup import discover_openrouter_models_sync
from fast_agent.llm.provider.openai.llm_openai import DEFAULT_OPENAI_MODEL, OpenAILLM
from fast_agent.llm.provider.openai.provider_profiles import OpenAIProviderProfile
from fast_agent.llm.provider_types import Provider
from fast_agent.types import RequestParams

DEFAULT_OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# No single default model for OpenRouter, users must specify full path
DEFAULT_OPENROUTER_MODEL = None


class OpenRouterLLM(OpenAILLM):
    """Augmented LLM provider for OpenRouter, using an OpenAI-compatible API."""

    provider_profile = OpenAIProviderProfile(
        provider=Provider.OPENROUTER,
        default_model=DEFAULT_OPENROUTER_MODEL,
        default_base_url=DEFAULT_OPENROUTER_BASE_URL,
        base_url_env="OPENROUTER_BASE_URL",
    )

    def _initialize_default_params(self, kwargs: dict) -> RequestParams:
        """Initialize OpenRouter-specific default parameters."""
        chosen_model = self._resolve_default_model_name(
            kwargs.get("model"),
            DEFAULT_OPENROUTER_MODEL,
        )
        self._ensure_model_metadata(chosen_model)

        resolved_kwargs = dict(kwargs)
        if chosen_model is not None:
            # The shared fallback uses provider-less catalog lookup unless
            # given a matching resolved spec. Qualify the lookup, not the wire ID.
            spec = self._resolved_model_spec
            resolved_kwargs["model"] = (
                chosen_model
                if spec is not None and spec.wire_model_name == chosen_model
                else f"openrouter.{chosen_model}"
            )

        base_params = self._initialize_default_params_with_model_fallback(
            resolved_kwargs,
            DEFAULT_OPENAI_MODEL,
        )
        if chosen_model:
            base_params.model = chosen_model
        return base_params

    def _resolved_model_matches(self, model_name: str | None) -> bool:
        # Namespaces are part of the wire ID, not provider prefixes to normalize away.
        return model_name == self._resolved_model_spec.wire_model_name

    def _ensure_model_metadata(self, model_name: str | None) -> None:
        """Populate runtime model metadata for OpenRouter-discovered models."""
        if not model_name:
            return

        if ModelDatabase.get_model_params(model_name, provider=Provider.OPENROUTER) is not None:
            return

        try:
            api_key = self._api_key()
        except ProviderKeyError:
            return

        try:
            discover_openrouter_models_sync(api_key=api_key, base_url=self._base_url())
        except Exception:
            # Non-fatal: unknown models fall back to conservative defaults.
            return
