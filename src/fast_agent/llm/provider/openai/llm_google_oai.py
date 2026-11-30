from fast_agent.llm.provider.openai.llm_openai import OpenAILLM
from fast_agent.llm.provider.openai.provider_profiles import OpenAIProviderProfile
from fast_agent.llm.provider_types import Provider

GOOGLE_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
DEFAULT_GOOGLE_MODEL = "gemini3"


class GoogleOaiLLM(OpenAILLM):
    provider_profile = OpenAIProviderProfile(
        provider=Provider.GOOGLE_OAI,
        config_section="google",
        default_model=DEFAULT_GOOGLE_MODEL,
        default_base_url=GOOGLE_BASE_URL,
        parallel_tool_calls=False,
        use_model_db_max_tokens=False,
    )
