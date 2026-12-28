"""Turn boundaries and delegation in real, offline agent execution."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.llm_agent import LlmAgent
from fast_agent.agents.subagent_tool import SUBAGENT_TOOL_NAME, install_subagent_tool
from fast_agent.agents.tool_agent import ToolAgent
from fast_agent.agents.tool_runner import ToolRunnerHooks
from fast_agent.agents.workflow.agents_as_tools_agent import AgentsAsToolsAgent
from fast_agent.agents.workflow.parallel_agent import ParallelAgent
from fast_agent.core.queued_input import queued_input_source
from fast_agent.llm.internal.passthrough import PassthroughLLM
from fast_agent.mcp.helpers.content_helpers import text_content
from fast_agent.mcp.prompt import Prompt
from fast_agent.trace import capture_run
from fast_agent.trace.writer import journal_path
from fast_agent.types import RequestParams
from fast_agent.types.llm_stop_reason import LlmStopReason

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.agents.tool_runner import ToolRunner
    from fast_agent.interfaces import AgentProtocol
    from fast_agent.types import PromptMessageExtended

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


def _offline(agent: AgentProtocol, **kwargs: Any) -> PassthroughLLM:
    return PassthroughLLM(name=agent.name, **kwargs)


def _records(output: Path, kind: str) -> list[dict[str, Any]]:
    records = (json.loads(line) for line in output.read_text().splitlines())
    return [row[kind] for row in records if row["type"] == kind]


def _notes(output: Path, kind: str) -> list[dict[str, Any]]:
    return [ext["data"] for ext in _records(output, "extension") if ext["data"]["kind"] == kind]


def lookup() -> str:
    return "original receipt"


async def test_initial_resolved_instructions_are_recorded_once(tmp_path: Path) -> None:
    agent = LlmAgent(AgentConfig("worker", instruction="Workspace: {{workspaceRoot}}"))
    agent.set_instruction_context({"workspaceRoot": "demo-fixture"})
    await agent.attach_llm(_offline)
    output = tmp_path / "instructions.atif.jsonl"
    async with capture_run(output):
        await agent.send("go")
        assert "Workspace: demo-fixture" in journal_path(output).read_text()
        agent.set_instruction("Replacement instructions")
        await agent.send("continue")

    (trajectory,) = _records(output, "trajectory")
    assert trajectory["agent"]["role"] == "worker"
    assert trajectory["agent"]["system_instructions"] == "Workspace: demo-fixture"
    assert journal_path(output).read_text().count("Workspace: demo-fixture") == 1
    assert [s["source"] for s in _records(output, "step")] == ["user", "agent"] * 2


async def test_turn_only_records_new_input_including_repeated_interventions(tmp_path: Path) -> None:
    agent = ToolAgent(AgentConfig("worker"), [lookup])
    await agent.attach_llm(_offline)
    agent.load_message_history([Prompt.user("old prompt"), Prompt.assistant("old answer")])
    output = tmp_path / "turn.atif.jsonl"

    async with capture_run(output):
        with queued_input_source(agent, lambda: ["again", "again"]):
            await agent.send("***CALL_TOOL lookup {}")
        await agent.send("new turn")

    steps = _records(output, "step")
    inputs = [step["content"][0]["text"] for step in steps if step["source"] == "user"]
    assert inputs == ["***CALL_TOOL lookup {}", "again", "again", "new turn"]
    assert "old prompt" not in output.read_text()
    assert not _notes(output, "tool_observation")


async def test_passthrough_preserves_receipt_and_records_edited_observation(tmp_path: Path) -> None:
    async def edit(_runner: ToolRunner, message: PromptMessageExtended) -> None:
        assert message.tool_results
        result = next(iter(message.tool_results.values()))
        result.content[:] = [text_content("edited observation")]

    agent = ToolAgent(AgentConfig("worker"), [lookup])
    await agent.attach_llm(_offline)
    agent.tool_runner_hooks = ToolRunnerHooks(after_tool_call=edit)
    output = tmp_path / "edited.atif.jsonl"

    async with capture_run(output):
        result = await agent.generate(
            "***CALL_TOOL lookup {}", RequestParams(tool_result_mode="passthrough")
        )

    assert result.last_text() == "edited observation"
    user, model = _records(output, "step")
    assert (user["source"], model["source"]) == ("user", "agent")
    (action,) = model["actions"]
    assert action["output"][0]["text"] == "original receipt"
    (observation,) = _notes(output, "tool_observation")
    (edited,) = observation["results"].values()
    assert edited["output"][0]["text"] == "edited observation"
    (terminal,) = _notes(output, "synthetic_final")
    assert terminal["content"][0]["text"] == result.last_text()


@pytest.mark.parametrize(
    ("reason", "status"),
    [(LlmStopReason.CANCELLED, "cancelled"), (LlmStopReason.ERROR, "failed")],
)
async def test_returned_outcome_after_hook(
    tmp_path: Path, reason: LlmStopReason, status: str
) -> None:
    async def stop(_runner: ToolRunner, message: PromptMessageExtended) -> None:
        message.stop_reason = reason

    agent = ToolAgent(AgentConfig("worker"), [])
    await agent.attach_llm(_offline)
    agent.tool_runner_hooks = ToolRunnerHooks(after_llm_call=stop)
    output = tmp_path / "returned.atif.jsonl"
    async with capture_run(output):
        assert (await agent.generate("go")).stop_reason == reason

    (trajectory,) = _records(output, "trajectory")
    assert trajectory["status"] == status


async def test_tool_budget_exhaustion_is_not_a_success(tmp_path: Path) -> None:
    agent = ToolAgent(AgentConfig("worker"), [lookup])
    await agent.attach_llm(_offline)
    output = tmp_path / "limit.atif.jsonl"
    async with capture_run(output):
        result = await agent.generate("***CALL_TOOL lookup {}", RequestParams(max_iterations=0))
    assert result.stop_reason == LlmStopReason.MAX_ITERATIONS
    (trajectory,) = _records(output, "trajectory")
    assert trajectory["status"] == "max_steps"


@pytest.mark.parametrize("builtin", [True, False])
async def test_unsaved_clone_links_to_the_declaring_action(tmp_path: Path, builtin: bool) -> None:
    agent: ToolAgent
    if builtin:
        agent = ToolAgent(AgentConfig("parent", subagents=True), [])
        assert install_subagent_tool(agent)
        name = SUBAGENT_TOOL_NAME
    else:
        child = LlmAgent(AgentConfig("worker", instruction="Inspect", save_trajectory=False))
        await child.attach_llm(_offline)
        agent = AgentsAsToolsAgent(AgentConfig("parent", instruction="Delegate"), [child])
        name = "agent__worker"
    await agent.attach_llm(_offline)
    output = tmp_path / "child.atif.jsonl"
    try:
        async with capture_run(output):
            await agent.send(f'***CALL_TOOL {name} {{"message": "delegated"}}')
    finally:
        await agent.shutdown()

    parent, clone = _records(output, "trajectory")
    assert parent["agent"]["name"] == clone["agent"]["name"] == "fast-agent"
    assert parent["agent"]["role"] == "parent"
    if not builtin:
        assert parent["agent"]["system_instructions"] == "Delegate"
        assert clone["agent"]["system_instructions"] == "Inspect"
    assert clone["status"] == "completed"
    assert clone["parent_reason"] == "subagent"
    steps = _records(output, "step")
    (action,) = [act for step in steps for act in step.get("actions", [])]
    assert clone["parent_action_id"] == action["action_id"]
    assert action["name"] == name
    assert action["canonical"]["type"] == "subagent"
    assert action["canonical"]["subagent"]["agent_name"] == clone["agent"]["role"]
    if builtin:
        assert action["canonical"]["subagent"]["prompt"] == "delegated"
    assert action["output"][0]["text"] == "delegated"
    assert sum(step["source"] == "user" for step in steps) == 2


async def test_failed_spawn_still_has_a_child_without_exporting_the_exception(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def fail(*, name: str) -> None:
        raise RuntimeError(f"{name}: internal fault details")

    child = LlmAgent(AgentConfig("worker"))
    monkeypatch.setattr(child, "spawn_detached_instance", fail)
    parent = AgentsAsToolsAgent(AgentConfig("parent"), [child])
    await parent.attach_llm(_offline)
    output = tmp_path / "failed.atif.jsonl"
    try:
        async with capture_run(output, exclude_tool_errors=True):
            await parent.generate(
                '***CALL_TOOL agent__worker {"message": "delegated"}',
                RequestParams(tool_result_mode="passthrough"),
            )
    finally:
        await parent.shutdown()

    _, clone = _records(output, "trajectory")
    assert clone["status"] == "failed"
    _, model = _records(output, "step")
    (action,) = model["actions"]
    assert action["errored"] and clone["parent_action_id"] == action["action_id"]
    assert "internal fault details" not in output.read_text()
    assert "internal fault details" not in (tmp_path / "failed.atif-e.jsonl").read_text()


async def test_parallel_branches_share_one_intent_not_action_ids(tmp_path: Path) -> None:
    branches = [ToolAgent(AgentConfig(name), [lookup]) for name in ("one", "two")]
    aggregate = LlmAgent(AgentConfig("aggregate"))
    for agent in [*branches, aggregate]:
        await agent.attach_llm(_offline)
    parallel = ParallelAgent(AgentConfig("parallel"), aggregate, [*branches])
    output = tmp_path / "parallel.atif.jsonl"
    async with capture_run(output):
        await parallel.send("***CALL_TOOL lookup {}")

    trajectories = _records(output, "trajectory")
    routes = {t["agent"]["role"]: t for t in trajectories}
    assert set(routes) == {"parallel", "one", "two", "aggregate"}
    assert routes["parallel"]["step_count"] == 1
    steps = _records(output, "step")
    (intent,) = [step for step in steps if step["source"] == "user"]
    for name in ("one", "two", "aggregate"):
        assert routes[name]["parent_event_id"] in intent["event_ids"]
    actions = [act for step in steps for act in step.get("actions", [])]
    assert len({act["action_id"] for act in actions}) == 2
    assert all(act["output"][0]["text"] == "original receipt" for act in actions)


async def test_structured_schema_tool_delegation_is_one_turn(tmp_path: Path) -> None:
    agent = ToolAgent(AgentConfig("worker"), [])
    await agent.attach_llm(_offline)
    output = tmp_path / "structured.atif.jsonl"
    async with capture_run(output):
        parsed, _ = await agent.structured_schema('{"ok":true}', {"type": "object"})
    assert parsed == {"ok": True}
    assert [step["source"] for step in _records(output, "step")] == ["user", "agent"]
