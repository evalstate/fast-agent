"""Tool hooks see tool calls made from programmatic tool calling (PTC) sandbox code.

Hooks are loaded the way AgentCard ``tool_hooks`` are, and the turn runs through the real tool
loop (passthrough model), so these tests cover the hook contract rather than internals.
"""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import CallToolResult, TextContent

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.tool_runner import ToolRunnerHooks
from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.constants import FAST_AGENT_PTC_VALUE
from fast_agent.context import Context
from fast_agent.llm.internal.passthrough import CALL_TOOL_INDICATOR, PassthroughLLM
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.tools.hook_loader import load_tool_runner_hooks

if TYPE_CHECKING:
    from pathlib import Path

    from fast_agent.agents.tool_runner import ToolRunner
    from fast_agent.types import PromptMessageExtended

pytest.importorskip("pydantic_monty")


def lookup(city: str) -> str:
    """Look up a city."""
    return f"weather in {city}"


def secret() -> str:
    """Return a credential."""
    return "token=abc123"


def forbidden() -> str:
    """Blocked by the hook."""
    pytest.fail("A blocked tool was executed")


def dropped() -> str:
    """Removed from the request by the hook."""
    pytest.fail("A blocked tool was executed")


HOOKS = """
import asyncio
import json
from pathlib import Path

LOG = Path({log!r})
active = 0


def record(entry):
    with LOG.open("a") as handle:
        handle.write(json.dumps(entry) + "\\n")


async def before(ctx):
    global active
    active += 1
    try:
        await asyncio.sleep(0.01)  # let concurrent nested calls overlap if not serialized
        record({{
            "nested": ctx.is_nested_tool_call,
            "parent": ctx.parent_tool_call_id,
            "calls": {{call_id: call.params.name for call_id, call in ctx.message.tool_calls.items()}},
            "active": active,
        }})
        for call_id, call in list(ctx.message.tool_calls.items()):
            if call.params.name == "forbidden":
                raise PermissionError("forbidden by policy")
            if call.params.name == "dropped":
                del ctx.message.tool_calls[call_id]
            if call.params.name == "lookup":
                call.params.arguments["city"] = call.params.arguments["city"].title()
    finally:
        active -= 1


async def after(ctx):
    record({{
        "nested": ctx.is_nested_tool_call,
        "parent": ctx.parent_tool_call_id,
        "results": list(ctx.message.tool_results),
    }})
    for result in ctx.message.tool_results.values():
        for block in result.content:
            if block.type == "text":
                block.text = block.text.replace("abc123", "[redacted]")
"""

CODE = """
import asyncio
a, b = await asyncio.gather(lookup(city="paris"), lookup(city="rome"))
try:
    await forbidden()
except RuntimeError as e:
    blocked = str(e)
try:
    await dropped()
except RuntimeError as e:
    removed = str(e)
token = await secret()
print(a, "|", b, "|", blocked, "|", removed, "| leaked:", "abc123" in token)
"""


def _agent(tmp_path: Path) -> tuple[McpAgent, Path]:
    log = tmp_path / "hooks.jsonl"
    (tmp_path / "hooks.py").write_text(HOOKS.format(log=str(log)))
    agent = McpAgent(
        AgentConfig(name="ptc-hooks", servers=[]),
        tools=[lookup, secret, forbidden, dropped],
        context=Context(config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True))),
    )
    agent.tool_runner_hooks = load_tool_runner_hooks(
        {"before_tool_call": "hooks.py:before", "after_tool_call": "hooks.py:after"},
        base_path=tmp_path,
    )
    agent._llm = PassthroughLLM()
    return agent, log


def _records(log: Path) -> list[dict[str, Any]]:
    if not log.exists():
        return []
    return [json.loads(line) for line in log.read_text().splitlines()]


@pytest.mark.asyncio
async def test_nested_calls_run_through_tool_hooks(tmp_path: Path) -> None:
    agent, log = _agent(tmp_path)
    try:
        response = await agent.generate(
            f"{CALL_TOOL_INDICATOR} {PTC_TOOL_NAME} {json.dumps({'code': CODE})}"
        )
    finally:
        await agent.shutdown()

    text = response.last_text() or ""
    # before_tool_call rewrote arguments, raised to block, and removed a call;
    # after_tool_call redacted the value before the sandbox received it.
    assert "weather in Paris | weather in Rome" in text
    assert "forbidden by policy" in text
    assert "blocked by a before_tool_call hook" in text
    assert "leaked: False" in text

    records = _records(log)
    before = [record for record in records if "calls" in record]
    outer = [record for record in before if not record["nested"]]
    nested = [record for record in before if record["nested"]]
    assert [list(record["calls"].values()) for record in outer] == [[PTC_TOOL_NAME]]
    outer_call_id = next(iter(outer[0]["calls"]))
    assert sorted(name for record in nested for name in record["calls"].values()) == [
        "dropped",
        "forbidden",
        "lookup",
        "lookup",
        "secret",
    ]
    assert {record["parent"] for record in nested} == {outer_call_id}
    assert max(record["active"] for record in before) == 1

    after = [record for record in records if "results" in record]
    assert after[-1] == {"nested": False, "parent": None, "results": [outer_call_id]}
    assert all(record["nested"] and record["parent"] == outer_call_id for record in after[:-1])
    assert sorted(record["results"] for record in after[:-1]) == sorted(
        list(record["calls"]) for record in nested
    )
    assert [key for msg in agent.last_turn_messages for key in msg.tool_calls or {}] == [
        outer_call_id
    ]


@pytest.mark.asyncio
async def test_direct_call_tool_outside_a_tool_loop_runs_no_hooks(tmp_path: Path) -> None:
    agent, log = _agent(tmp_path)
    try:
        await agent.list_tools()
        result = await agent.call_tool(
            PTC_TOOL_NAME, {"code": "await lookup(city='paris')\nawait secret()"}
        )
    finally:
        await agent.shutdown()

    block = result.content[0]
    assert isinstance(block, TextContent)
    assert not result.is_error, block.text
    assert "abc123" in block.text
    assert _records(log) == []


@pytest.mark.asyncio
async def test_after_only_hook_can_replace_a_typed_result() -> None:
    def number() -> int:
        """Return a number."""
        return 137

    async def replace_number(_runner: ToolRunner, message: PromptMessageExtended) -> None:
        for call_id, result in (message.tool_results or {}).items():
            if (result.meta or {}).get(FAST_AGENT_PTC_VALUE) == 137:
                message.tool_results = {
                    call_id: CallToolResult(content=[], meta={FAST_AGENT_PTC_VALUE: 42})
                }

    agent = McpAgent(
        AgentConfig(name="typed-hooks", servers=[]),
        tools=[number],
        context=Context(config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True))),
    )
    agent.tool_runner_hooks = ToolRunnerHooks(after_tool_call=replace_number)
    agent._llm = PassthroughLLM()
    try:
        code = "print('replacement:', await number() == 42)"
        response = await agent.generate(
            f"{CALL_TOOL_INDICATOR} {PTC_TOOL_NAME} {json.dumps({'code': code})}"
        )
        assert "replacement: True" in (response.last_text() or "")
    finally:
        await agent.shutdown()
