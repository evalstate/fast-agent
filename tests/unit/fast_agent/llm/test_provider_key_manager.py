import pytest

from fast_agent.config import Settings
from fast_agent.config.providers import OpenAISettings
from fast_agent.core.exceptions import ProviderKeyError
from fast_agent.llm.provider_key_manager import ProviderKeyManager


def test_invalid_provider_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FOO_API_KEY", raising=False)

    with pytest.raises(ProviderKeyError, match="Invalid provider: foo"):
        ProviderKeyManager.get_api_key("foo", Settings.model_construct())


def test_missing_provider_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)

    with pytest.raises(ProviderKeyError, match="DeepSeek API key not configured"):
        ProviderKeyManager.get_api_key("deepseek", Settings.model_construct())


def test_placeholder_provider_key_is_not_a_credential(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    config = Settings.model_construct(openai=OpenAISettings(api_key="<your-api-key-here>"))

    with pytest.raises(ProviderKeyError, match="OpenAI API key not configured"):
        ProviderKeyManager.get_api_key("openai", config)


def test_generic_provider_key_falls_back_to_ollama(monkeypatch: pytest.MonkeyPatch) -> None:
    config = Settings.model_construct()
    monkeypatch.delenv("GENERIC_API_KEY", raising=False)
    assert ProviderKeyManager.get_api_key("generic", config) == "ollama"

    monkeypatch.setenv("GENERIC_API_KEY", "test-key")
    assert ProviderKeyManager.get_api_key("generic", config) == "test-key"
