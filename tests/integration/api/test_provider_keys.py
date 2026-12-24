import pytest

from fast_agent.core.exceptions import ProviderKeyError
from fast_agent.llm.fastagent_llm import FastAgentLLM
from fast_agent.llm.provider_key_manager import ProviderKeyManager


@pytest.mark.integration
@pytest.mark.asyncio
async def test_error_for_bad_provider_or_not_set(fast_agent, monkeypatch):
    fast = fast_agent

    @fast.agent()
    async def agent_function():
        async with fast.run():
            assert fast.config

            monkeypatch.delenv("FOO_API_KEY", raising=False)
            monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
            monkeypatch.delenv("OPENAI_API_KEY", raising=False)

            with pytest.raises(ProviderKeyError):  # invalid provider
                ProviderKeyManager.get_api_key("foo", fast.config)

            with pytest.raises(ProviderKeyError):  # not supplied
                ProviderKeyManager.get_api_key("deepseek", fast.config)

            with pytest.raises(ProviderKeyError):  # default string in secrets file
                ProviderKeyManager.get_api_key("openai", fast.config)

    await agent_function()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_reads_keys_and_prioritises_config_file(fast_agent, monkeypatch):
    fast = fast_agent

    @fast.agent()
    async def agent_function():
        async with fast.run():
            assert fast.config

            assert "test-key-anth" == ProviderKeyManager.get_api_key("anthropic", fast.config)

            monkeypatch.setenv("OPENAI_API_KEY", "test-key")
            monkeypatch.setenv("ANTHROPIC_API_KEY", "override")
            assert "test-key" == ProviderKeyManager.get_api_key("openai", fast.config)
            assert "test-key-anth" == ProviderKeyManager.get_api_key("anthropic", fast.config), (
                "config file > environment variable"
            )

    await agent_function()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_ollama_generic_api_key(fast_agent, monkeypatch):
    fast = fast_agent

    @fast.agent()
    async def agent_function():
        async with fast.run():
            assert fast.config

            monkeypatch.delenv("GENERIC_API_KEY", raising=False)
            assert "ollama" == ProviderKeyManager.get_api_key("generic", fast.config)

            monkeypatch.setenv("GENERIC_API_KEY", "test-key")
            assert "test-key" == ProviderKeyManager.get_api_key("generic", fast.config)

    await agent_function()


@pytest.mark.integration
@pytest.mark.asyncio
async def test_programmatic_api_key(fast_agent):
    fast = fast_agent

    @fast.agent(model="haiku", api_key="programmatic-api-key")
    async def agent_function():
        async with fast.run() as agent:
            assert fast.config
            assert "test-key-anth" == ProviderKeyManager.get_api_key("anthropic", fast.config)
            assert "programmatic-api-key" == agent.default.config.api_key
            assert isinstance(agent.default._llm, FastAgentLLM)
            assert "programmatic-api-key" == agent.default._llm._api_key(), (
                "api_key arg > config file"
            )

    await agent_function()
