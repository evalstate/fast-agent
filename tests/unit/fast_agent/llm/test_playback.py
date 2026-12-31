import pytest
from mcp_types import CallToolRequest, CallToolRequestParams, CallToolResult, ImageContent
from pydantic import BaseModel

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.interfaces import FastAgentLLMProtocol
from fast_agent.llm.internal.playback import PlaybackLLM
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.mcp.prompt import Prompt


class FormattedResponse(BaseModel):
    thinking: str
    message: str


sample_json = '{"thinking":"The user wants to have a conversation about guitars, which are a broad...","message":"Sure! I love talking about guitars."}'


@pytest.fixture
def llm() -> FastAgentLLMProtocol:
    return PlaybackLLM()


@pytest.mark.asyncio
async def test_model_factory_creates_playback():
    """Test that ModelFactory correctly creates a PlaybackLLM instance"""
    # Create a factory for the playback model
    factory = ModelFactory.create_factory("playback")

    # Verify the factory is callable
    assert callable(factory)

    # Create an instance using the factory

    instance = factory(
        LlmAgent(
            AgentConfig(name="playback_agent", instruction="Helpful AI Agent", servers=[]),
            context=None,
        )
    )

    assert isinstance(instance, PlaybackLLM)


@pytest.mark.asyncio
async def test_basic_playback_function(llm):
    """Test that ModelFactory correctly creates a PlaybackLLM instance"""
    result = await llm.generate([Prompt.user("hello, world!")])
    assert "HISTORY LOADED (1) messages" == result.first_text()


@pytest.mark.asyncio
async def test_simple_playback_functionality(llm):
    await llm.generate(
        [
            Prompt.user("message 1"),
            Prompt.assistant("response 1"),
            Prompt.user("message 2"),
            Prompt.assistant("response 2"),
        ],
    )
    response1 = await llm.generate([Prompt.user("evalstate")])
    response2 = await llm.generate([Prompt.user("llmindset")])
    assert "response 1" == response1.first_text()
    assert "response 2" == response2.first_text()


@pytest.mark.asyncio
async def test_exhaustion_behaviour(llm):
    await llm.generate(
        [
            Prompt.user("message 1"),
            Prompt.assistant("response 1"),
        ],
    )
    response1 = await llm.generate([Prompt.user("evalstate")])
    response2 = await llm.generate([Prompt.user("llmindset")])
    assert "response 1" == response1.first_text()
    assert "MESSAGES EXHAUSTED" in response2.first_text()
    assert "(0 overage)" in response2.first_text()

    for _ in range(3):
        overage = await llm.generate([Prompt.user("overage?")])
        assert f"({_ + 1} overage)" in overage.first_text()


@pytest.mark.asyncio
async def test_cannot_load_history_with_structured(llm):
    with pytest.raises(ModelConfigError):
        await llm.structured(
            [Prompt.user("use generate to load messages")], FormattedResponse, None
        )


@pytest.mark.asyncio
async def test_generates_structured(llm):
    await llm.generate([Prompt.user("jlyst guitars"), Prompt.assistant(sample_json)])
    model, response = await llm.structured(
        [Prompt.user("use generate to load messages")], FormattedResponse
    )
    assert (
        model.thinking
        == "The user wants to have a conversation about guitars, which are a broad..."
    )


@pytest.mark.asyncio
async def test_generates_structured_exhaustion_behaves(llm):
    # this is the same as the "bad JSON" scenario
    await llm.generate([Prompt.user("jlyst guitars"), Prompt.assistant(sample_json)])
    await llm.structured([Prompt.user("pop the stack")], FormattedResponse)

    model, response = await llm.structured([Prompt.user("exhausted stack")], FormattedResponse)
    assert model is None
    assert "MESSAGES EXHAUSTED" in response.first_text()


@pytest.mark.asyncio
async def test_playback_does_not_report_character_counts_as_tokens(llm):
    response1 = await llm.generate([Prompt.user("test"), Prompt.assistant("response1")])
    assert "HISTORY LOADED" in response1.first_text()
    await llm.generate([Prompt.user("next message")])

    assert llm.usage_accumulator.turns == []
    assert llm.usage_accumulator.summary.total is None


class Invoice(BaseModel):
    invoice: str
    total: int


@pytest.mark.asyncio
async def test_strict_playback_retries_across_agent_calls():
    agent = LlmAgent(AgentConfig(name="invoice", use_history=True))
    await agent.attach_llm(ModelFactory.create_factory("playback-strict"))
    await agent.generate(
        [
            Prompt.user("Load invoice Q-18"),
            Prompt.assistant("Invoice Q-18 loaded."),
            Prompt.user("Show its amount"),
            Prompt.assistant('{"invoice":"Q-18","total":420}'),
        ]
    )

    with pytest.raises(ModelConfigError, match="turn 1") as exc:
        await agent.send("Load invoice Q-99")
    error_text = str(exc.value)
    assert "Q-18" not in error_text
    assert "Q-99" not in error_text

    image = ImageContent(type="image", data="AA==", mime_type="image/png")
    with pytest.raises(ModelConfigError, match="turn 1"):
        await agent.send(Prompt.user("Load invoice Q-18", image))

    assert await agent.send("Load invoice Q-18") == "Invoice Q-18 loaded."

    with pytest.raises(ModelConfigError, match="turn 2"):
        await agent.structured([Prompt.user("Show its amount ")], Invoice)

    invoice, _ = await agent.structured([Prompt.user("Show its amount")], Invoice)
    assert invoice == Invoice(invoice="Q-18", total=420)

    with pytest.raises(ModelConfigError, match="exhausted"):
        await agent.send("Load invoice Q-18")


@pytest.mark.asyncio
async def test_strict_playback_rejects_invalid_history():
    agent = LlmAgent(AgentConfig(name="check"))
    llm = await agent.attach_llm(ModelFactory.create_factory("playback-strict"))
    user = Prompt.user("expected")
    reply = Prompt.assistant("recorded")
    multipart = Prompt.user("expected", "extra")
    tool_calls = {
        "1": CallToolRequest(method="tools/call", params=CallToolRequestParams(name="read"))
    }
    tool_results = {"1": CallToolResult(content=[])}

    invalid_recordings = [
        [],
        [user],
        [reply, user],
        [multipart, reply],
        [user, reply, user, user],
        [user, reply.model_copy(update={"tool_calls": tool_calls})],
        [user, reply.model_copy(update={"tool_results": tool_results})],
    ]
    for recording in invalid_recordings:
        with pytest.raises(ModelConfigError):
            await llm.generate(recording)

    loaded = await llm.generate([user, reply])
    assert loaded.first_text() == "HISTORY LOADED (2) messages"

    response = await llm.generate([user])
    assert response.first_text() == "recorded"


@pytest.mark.asyncio
async def test_strict_playback_rejects_invalid_input_without_advancing():
    agent = LlmAgent(AgentConfig(name="check"))
    llm = await agent.attach_llm(ModelFactory.create_factory("playback-strict"))
    user = Prompt.user("expected")
    reply = Prompt.assistant("recorded")
    multipart = Prompt.user("expected", "extra")
    tool_calls = {
        "1": CallToolRequest(method="tools/call", params=CallToolRequestParams(name="read"))
    }
    tool_results = {"1": CallToolResult(content=[])}

    await llm.generate([user, reply])

    invalid_inputs = [
        [],
        [reply],
        [multipart],
        [Prompt.user("extra"), user],
        [user.model_copy(update={"channels": {"extra": []}})],
        [user.model_copy(update={"tool_calls": tool_calls})],
        [user.model_copy(update={"tool_results": tool_results})],
    ]
    for messages in invalid_inputs:
        with pytest.raises(ModelConfigError, match="turn 1"):
            await llm.generate(messages)

    response = await llm.generate([user])
    assert response.first_text() == "recorded"


@pytest.mark.asyncio
async def test_strict_playback_structured_consumes_turn_on_parse_failure():
    agent = LlmAgent(AgentConfig(name="structured"))
    llm = await agent.attach_llm(ModelFactory.create_factory("playback-strict"))
    user = Prompt.user("expected")

    await llm.generate([user, Prompt.assistant("not JSON")])

    result, raw = await llm.structured([user], Invoice)
    assert result is None
    assert raw.first_text() == "not JSON"

    with pytest.raises(ModelConfigError, match="exhausted"):
        await llm.structured([user], Invoice)


@pytest.mark.asyncio
async def test_strict_playback_keeps_the_validated_recording():
    agent = LlmAgent(AgentConfig(name="snapshot"))
    llm = await agent.attach_llm(ModelFactory.create_factory("fast-agent.playback-strict"))
    user = Prompt.user("original")
    reply = Prompt.assistant("recorded")

    await llm.generate([user, reply])
    user.content.clear()
    reply.content.clear()

    with pytest.raises(ModelConfigError, match="turn 1"):
        await llm.generate([Prompt.assistant("not a user turn")])

    response = await llm.generate([Prompt.user("original")])
    assert response.first_text() == "recorded"
