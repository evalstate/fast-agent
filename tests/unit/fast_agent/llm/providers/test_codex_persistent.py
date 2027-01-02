"""Codex OAuth Persistent mode, including the provider request across session replay."""

from datetime import UTC, datetime, timedelta
from typing import Any

import pytest
from mcp_types import CallToolResult, TextContent, Tool

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.config import CodexResponsesSettings, Settings
from fast_agent.context import Context
from fast_agent.core.exceptions import ModelConfigError
from fast_agent.history.turns import tool_loop_message
from fast_agent.llm.model_factory import ModelFactory
from fast_agent.llm.provider.openai import codex_persistent
from fast_agent.llm.provider.openai.codex_responses import CodexResponsesLLM
from fast_agent.llm.provider.openai.responses_cache import prepare_cached_request
from fast_agent.llm.provider_types import Provider
from fast_agent.llm.reasoning_effort import parse_reasoning_setting
from fast_agent.llm.request_params import RequestParams
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.prompt_message_extended import PromptMessageExtended
from fast_agent.mcp.prompt_serialization import from_json, to_json
from fast_agent.types.llm_stop_reason import LlmStopReason
from fast_agent.ui.model_picker_common import model_capabilities
from fast_agent.ui.model_shortcuts import cycle_reasoning_setting

MODEL = "gpt-6.3-astra"


def test_persistent_is_selectable_on_both_astra_routes() -> None:
    public = ModelFactory.resolve_model_spec(f"responses.{MODEL}?reasoning=persistent")
    assert public.model_config.reasoning_effort == parse_reasoning_setting("persistent")
    assert model_capabilities("gpt63astra").default_reasoning == "effort=medium"
    assert "persistent" in model_capabilities("gpt63astra").reasoning_values
    assert (
        cycle_reasoning_setting(parse_reasoning_setting("max"), public.reasoning_effort_spec)
        == public.model_config.reasoning_effort
    )
    assert model_capabilities("astra").default_reasoning == "effort=high"
    assert "persistent" in model_capabilities("astra").reasoning_values
    spec = ModelFactory.resolve_model_spec("persistent")
    assert spec.model_config == ModelFactory.parse_model_string("astra?reasoning=persistent")
    assert (
        cycle_reasoning_setting(parse_reasoning_setting("max"), spec.reasoning_effort_spec)
        == spec.model_config.reasoning_effort
    )
    for other in (
        "responses.gpt-6.2-astra",
        "copilot.astra",
        "astra62",
        "sol",
        "openai.gpt-6.3-astra",
    ):
        assert "persistent" not in model_capabilities(other).reasoning_values
        with pytest.raises(ModelConfigError, match="Persistent"):
            ModelFactory.parse_model_string(f"{other}?reasoning=persistent")


@pytest.fixture
def llm() -> CodexResponsesLLM:
    config = Settings(codexresponses=CodexResponsesSettings(reasoning="persistent"))
    return CodexResponsesLLM(context=Context(config=config), model=MODEL)


@pytest.mark.asyncio
async def test_model_selection_overrides_persistent_provider_default() -> None:
    config = Settings(codexresponses=CodexResponsesSettings(reasoning="persistent"))
    agent = LlmAgent(AgentConfig(name="test"), context=Context(config=config))
    bare = await agent.attach_llm(ModelFactory.create_factory(f"codexresponses.{MODEL}"))
    assert bare.reasoning_effort == parse_reasoning_setting("persistent")
    alias = await agent.attach_llm(ModelFactory.create_factory("astra"))
    assert alias.reasoning_effort == parse_reasoning_setting("high")


def test_persistent_timeout_and_conflicts(llm: CodexResponsesLLM) -> None:
    assert llm.get_request_params().streaming_timeout == 300
    assert llm.get_request_params(RequestParams(streaming_timeout=16)).streaming_timeout == 16
    for override in ({"effort": "low"}, {"experimental": {"persistent": {"deadline": "24h"}}}):
        with pytest.raises(ModelConfigError, match="Persistent"):
            prepare_cached_request(
                [Prompt.user("Start")],
                RequestParams(model=MODEL, metadata={"reasoning": override}),
                key="test",
                default_effort="persistent",
                provider=Provider.CODEX_RESPONSES,
                convert=llm._convert_message_to_items,
            )


def _result() -> PromptMessageExtended:
    return PromptMessageExtended(
        role="user",
        tool_results={"call_test": CallToolResult(content=[TextContent(type="text", text="done")])},
    )


def _developer_text(items: list[dict[str, Any]]) -> str:
    return "\n".join(
        item["content"][0]["text"] for item in items if item.get("role") == "developer"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_persistent_tool_replay_and_rolling_deadline(
    llm: CodexResponsesLLM, monkeypatch: pytest.MonkeyPatch, failed: bool
) -> None:
    now = datetime(2026, 12, 29, 23, 30, tzinfo=UTC)

    class Clock:
        @staticmethod
        def now(tz: object) -> datetime:
            return now

    monkeypatch.setattr(codex_persistent, "datetime", Clock)
    calls: list[dict[str, Any]] = []

    async def complete(items: list[dict[str, Any]], params: RequestParams, tools: list[Tool]):
        calls.append(llm._build_response_args(items, params, tools))
        return Prompt.assistant("Step completed")

    monkeypatch.setattr(llm, "_responses_completion", complete)
    tools = [Tool(name="lookup", input_schema={"type": "object", "properties": {}})]
    history = [Prompt.user("Verify this change")]
    first = await llm.generate(history, tools=tools)
    assert calls[0]["reasoning"]["effort"] == "disabled"
    assert [tool["name"] for tool in calls[0]["tools"]] == ["lookup"]
    assert calls[0]["store"] is False
    start = calls[0]["input"]
    assert "<persistent_mode>" in _developer_text(start)
    assert "deadline is 2026-12-30 23:30:00 UTC" in _developer_text(start)

    now += timedelta(hours=11)
    steering = tool_loop_message(Prompt.user("Also verify docs"))
    history = from_json(to_json([*history, first, _result(), steering]))
    second = await llm.generate(history, tools=tools)
    resumed = calls[1]["input"]
    assert resumed[: len(start)] == start
    assert "2026-12-30 10:30:00 UTC" in _developer_text(resumed)
    assert _developer_text(resumed).count("deadline is") == 1

    now += timedelta(hours=1)
    history.extend([second, _result()])
    third = await llm.generate(history, tools=tools)
    renewed = calls[2]["input"]
    assert renewed[: len(resumed)] == resumed
    assert "deadline is 2026-12-31 11:30:00 UTC" in _developer_text(renewed)

    # An unmarked prompt starts a new task even if a tool loop was interrupted.
    now += timedelta(hours=6)
    history.extend([third, _result()])
    if failed:
        error = Prompt.assistant("Failed")
        error.stop_reason = LlmStopReason.ERROR
        history.append(error)
    history.append(Prompt.user("Next task"))
    fourth = await llm.generate(history, tools=tools)
    assert "deadline is 2026-12-31 17:30:00 UTC" in _developer_text(calls[3]["input"])

    llm.set_reasoning_effort(parse_reasoning_setting("high"))
    history.extend([fourth, Prompt.user("Quick question")])
    await llm.generate(history, tools=tools)
    tail = calls[4]["input"][len(calls[3]["input"]) :]
    assert {"type": "configuration_update", "reasoning": {"effort": "high"}} in tail
    assert "Persistent mode has ended" in _developer_text(tail)
    assert "current_time_reminder" not in _developer_text(tail)

    # Reuse the saved transcript on a different route to the same model.
    items, _, params = prepare_cached_request(
        history,
        RequestParams(model=MODEL),
        key="new",
        default_effort="medium",
        convert=llm._convert_message_to_items,
    )
    assert params.metadata and params.metadata["reasoning"]["effort"] == "medium"
    assert "persistent_mode" not in _developer_text(items)
    assert "disabled" not in str(items)


@pytest.mark.parametrize(
    "start,change,wire", [("high", "persistent", "disabled"), ("persistent", "high", "high")]
)
@pytest.mark.parametrize("finalizing", [False, True])
def test_mode_change_during_a_tool_wait_survives_replay(
    llm: CodexResponsesLLM, start: str, change: str, wire: str, finalizing: bool
) -> None:
    history = [Prompt.user("Work")]

    def step(effort: str, text_format: dict[str, Any] | None = None) -> list[dict[str, Any]]:
        items, state, _ = prepare_cached_request(
            history,
            RequestParams(model=MODEL),
            key="key",
            default_effort=effort,
            text_format=text_format,
            provider=Provider.CODEX_RESPONSES,
            convert=llm._convert_message_to_items,
        )
        answer = Prompt.assistant("One step")
        state.attach(answer)
        history.extend([answer, _result()])
        return items

    first = step(start)
    schema = None
    if finalizing:
        history.append(tool_loop_message(Prompt.user("Return JSON")))
        schema = {"type": "json_schema", "name": "answer", "schema": {"type": "object"}}
    switched = step(change, schema)
    assert switched[: len(first)] == first
    result, update, developer = switched[-3:]
    assert result["type"] == ("message" if finalizing else "function_call_output")
    assert update["type"] == "configuration_update"
    assert update["reasoning"] == {"effort": wire}
    if finalizing:
        assert update["text"] == {"format": schema}
    announcement = "<persistent_mode>" if change == "persistent" else "Persistent mode has ended"
    assert announcement in _developer_text([developer])
    replay = step(change, schema)
    assert replay[: len(switched)] == switched
    assert sum(item.get("type") == "configuration_update" for item in replay) == 1


def test_persistent_rejects_unsupported_config_and_per_call_overrides(
    llm: CodexResponsesLLM,
) -> None:
    with pytest.raises(ModelConfigError, match="Persistent"):
        CodexResponsesLLM(model="gpt-6.2-astra", reasoning_effort="persistent")
    with pytest.raises(ModelConfigError, match="Persistent"):
        prepare_cached_request(
            [Prompt.user("Start")],
            RequestParams(model=MODEL, metadata={"model": "gpt-6.2-astra"}),
            key="key",
            default_effort="persistent",
            provider=Provider.CODEX_RESPONSES,
            convert=llm._convert_message_to_items,
        )
