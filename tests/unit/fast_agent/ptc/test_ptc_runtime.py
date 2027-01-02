"""Contract tests for programmatic tool calling running in a real Monty sandbox."""

from __future__ import annotations

import asyncio
import base64
import json
import os
import random
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio
from mcp_types import (
    AudioContent,
    BlobResourceContents,
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ContentBlock,
    EmbeddedResource,
    ImageContent,
    ResourceLink,
    TextContent,
    TextResourceContents,
    Tool,
)
from PIL import Image as PILImage
from rich.console import Console
from typer._click.utils import strip_ansi

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.agents.tool_result_channels import build_tool_result_message
from fast_agent.agents.tool_runner import ToolRunner
from fast_agent.config import ProgrammaticToolCallingSettings, Settings, ShellSettings
from fast_agent.constants import (
    FAST_AGENT_PENDING_MEDIA_ATTACHMENTS,
    FAST_AGENT_PTC_CALLS,
    FAST_AGENT_PTC_VALUE,
    FAST_AGENT_URL_ELICITATION_CHANNEL,
)
from fast_agent.context import Context
from fast_agent.core.logging.logger import get_logger
from fast_agent.mcp.prompt import Prompt
from fast_agent.mcp.tool_result_metadata import set_url_elicitation_required_payload
from fast_agent.mcp.url_elicitation_required import (
    URLElicitationDisplayItem,
    URLElicitationRequiredDisplayPayload,
)
from fast_agent.ptc import PTC_TOOL_NAME, ProgrammaticToolRuntime
from fast_agent.ptc.definitions import definition_version
from fast_agent.ptc.runtime import _ExecutionStats, _NestedCalls
from fast_agent.ptc.stubs import _MAX_RETURNS_CHARS, build_functions
from fast_agent.ptc.values import MediaStore
from fast_agent.tools.invocation_context import is_programmatic_tool_call, outer_tool_call_id
from fast_agent.tools.local_shell_executor import LocalEnvironment
from fast_agent.tools.shell_program_value import programmatic_shell_tool
from fast_agent.types import PromptMessageExtended
from fast_agent.ui import console

if TYPE_CHECKING:
    from fast_agent.ptc.runtime import PtcToolFormat

pytest.importorskip("pydantic_monty")

TOOLS = [
    Tool(
        name="orders__get_orders",
        description="Get orders for a customer.",
        input_schema={
            "type": "object",
            "properties": {
                "customer_id": {"type": "string"},
                "status": {"type": "string", "enum": ["open", "closed"]},
            },
            "required": ["customer_id"],
        },
    ),
    Tool(
        name="list",
        description="A tool whose name shadows a builtin and has a keyword parameter.",
        input_schema={"type": "object", "properties": {"from": {"type": "string"}}},
    ),
    Tool(
        name="delete_everything",
        description="Always fails.",
        input_schema={"type": "object", "properties": {}},
    ),
    Tool(name="execute", description="Shell", input_schema={"type": "object"}),
]
_RECORD = Tool(name="record", input_schema={"type": "object"}, output_schema={"type": "object"})
_TAKE = Tool(
    name="take",
    input_schema={
        "type": "object",
        "properties": {
            "n": {"type": "integer"},
            "mode": {"type": "string", "enum": ["small", "large"]},
        },
        "required": ["n"],
    },
)


class RecordingDispatcher:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    async def __call__(self, name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        self.calls.append((name, arguments))
        await asyncio.sleep(0)
        if name == "delete_everything":
            return CallToolResult(content=[TextContent(type="text", text="denied")], is_error=True)
        payload = {"tool": name, "arguments": arguments, "call_id": call_id}
        return CallToolResult(content=[TextContent(type="text", text=json.dumps(payload))])


@pytest_asyncio.fixture
async def runtime():
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True, direct_tools=["execute"])
    )
    runtime.model_tools(TOOLS)
    yield runtime
    await runtime.close()


def _text(result: CallToolResult) -> str:
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


def test_model_sees_code_tool_plus_direct_tools_only() -> None:
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True, direct_tools=["execute"])
    )

    tools = runtime.model_tools(TOOLS)

    assert [tool.name for tool in tools] == [PTC_TOOL_NAME, "execute"]
    description = tools[0].description or ""
    assert "async def orders__get_orders(*, customer_id: str" in description
    assert "async def list_tool(*, from_: str = ...)" in description


@pytest.mark.parametrize("tool_format", ["json", "freeform"])
@pytest.mark.parametrize("exposure", ["nested", "direct", "both", "configured_direct"])
@pytest.mark.parametrize(
    ("tool_name", "expect_hint"),
    [
        ("shell", True),
        ("runtime__Shell", True),
        ("run_command", True),
        ("exec", True),
        ("process", False),
        ("read_text_file", False),
        (None, False),
    ],
)
def test_cpython_guidance_requires_a_shell_command_tool(
    tool_format: PtcToolFormat, exposure: str, tool_name: str | None, expect_hint: bool
) -> None:
    """Only available command tools justify suggesting Python outside Monty."""
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(
            enabled=True,
            direct_tools=[tool_name] if exposure == "configured_direct" and tool_name else [],
        )
    )
    available = (
        [
            Tool(
                name=tool_name,
                input_schema={"type": "object"},
                meta={"fast_agent": {"ptc": {"expose": exposure}}}
                if exposure != "configured_direct"
                else None,
            )
        ]
        if tool_name
        else []
    )

    if expect_hint:
        tool = programmatic_shell_tool(available[0])
        assert tool.meta is not None
        tool.meta["fast_agent"]["ptc"]["expose"] = (
            exposure if exposure != "configured_direct" else "nested"
        )
        available = [tool]
    tools = runtime.model_tools(available, tool_format=tool_format)
    surface = runtime.surface(tools)

    assert surface.programmatic is not None
    for instructions in [tools[0].description or "", surface.programmatic.instructions]:
        hints = [
            line for line in instructions.splitlines() if line.startswith("- For other modules")
        ]
        assert len(hints) == (1 if expect_hint else 0)
        assert ("- Run independent shell commands" in instructions) is (
            expect_hint and exposure in ("nested", "both")
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_settle_helper_and_tool_are_both_callable(type_check: bool) -> None:
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True, type_check=type_check)
    )
    tools = runtime.model_tools(
        [
            Tool(
                name="settle",
                input_schema={
                    "type": "object",
                    "properties": {"invoice_id": {"type": "string"}},
                    "required": ["invoice_id"],
                },
            )
        ]
    )
    function_name = next(iter(runtime.functions))
    assert function_name != "settle"
    assert f"async def {function_name}(*, invoice_id: str)" in (tools[0].description or "")
    dispatch = RecordingDispatcher()
    try:
        result = await runtime.execute(
            {"code": f"await settle({function_name}(invoice_id='123'))"}, dispatch
        )
        assert not result.is_error, _text(result)
        assert dispatch.calls == [("settle", {"invoice_id": "123"})]
        assert json.loads(_text(result).split("Result:\n", 1)[1])["tool"] == "settle"
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_removed_function_is_explained_with_or_without_type_checking(
    type_check: bool,
) -> None:
    """Removed functions raise at the call site, so a script can recover in place."""
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True, type_check=type_check)
    )
    kept = Tool(name="kept", input_schema={"type": "object"})
    runtime.model_tools([kept, Tool(name="gone", input_schema={"type": "object"})])
    runtime.model_tools([kept])
    programmatic = runtime.surface([]).programmatic
    assert programmatic is not None and programmatic.retired == {"gone"}
    try:
        result = await runtime.execute({"code": "await gone()"}, RecordingDispatcher())
        assert result.is_error
        assert "RuntimeError: `gone` is no longer available" in _text(result)
        dispatch = RecordingDispatcher()
        recovered = await runtime.execute(
            {"code": "try:\n    await gone(old_arg=42)\nexcept RuntimeError:\n    await kept()"},
            dispatch,
        )
        assert not recovered.is_error, _text(recovered)
        assert dispatch.calls == [("kept", {})]
        runtime.reset_conversation()
        assert runtime.catalog.retired == frozenset()
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_settle_gathers_every_result_and_survives_conversation_reset(runtime) -> None:
    """``settle`` is the allSettled pattern: Monty's gather() has no return_exceptions.

    asyncio is pre-imported along with it, so the snippet needs no import.
    """
    dispatch = RecordingDispatcher()
    code = (
        "rs = await asyncio.gather(settle(orders__get_orders(customer_id='a')), "
        "settle(delete_everything()), settle(orders__get_orders(customer_id='b')))\n"
        "[type(r).__name__ for r in rs]"
    )

    first = await runtime.execute({"code": code}, dispatch)
    runtime.reset_conversation()
    after_reset = await runtime.execute({"code": code}, dispatch)

    for result in (first, after_reset):
        assert not result.is_error, _text(result)
        assert _text(result).endswith('Result:\n["dict", "RuntimeError", "dict"]')


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_settled_batch_survives_json_failure_and_resume(type_check: bool) -> None:
    settings = ProgrammaticToolCallingSettings(enabled=True, type_check=type_check)
    dispatch = RecordingDispatcher()
    runtime = ProgrammaticToolRuntime(settings)
    runtime.model_tools(TOOLS)
    try:
        failed = await runtime.execute(
            {
                "code": """
rows = await asyncio.gather(settle(orders__get_orders(customer_id="a")),
                            settle(delete_everything()),
                            settle(orders__get_orders(customer_id="b")))
await store("batch", rows)
json.dumps(rows)
"""
            },
            dispatch,
        )
        assert failed.is_error
        assert "RuntimeError is not JSON serializable" in _text(failed)
        assert "orders__get_orders ×2" in _text(failed)
        assert len((failed.meta or {})[FAST_AGENT_PTC_CALLS]) == 3
        state = runtime.store.to_state()
    finally:
        await runtime.close()

    resumed = ProgrammaticToolRuntime(settings)
    resumed.model_tools(TOOLS)
    try:
        resumed.store.restore(state)
        recovered = await resumed.execute(
            {
                "code": """
a, err, b = await load("batch")
[a["arguments"]["customer_id"], isinstance(err, RuntimeError),
 json.loads(json.dumps([err], default=str))[0], b["arguments"]["customer_id"]]
"""
            },
            dispatch,
        )
        assert not recovered.is_error, _text(recovered)
        assert _text(recovered).endswith('Result:\n["a", true, "delete_everything: denied", "b"]')
        assert len(dispatch.calls) == 3
    finally:
        await resumed.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_gather_generator_hint_preserves_prior_calls(type_check: bool) -> None:
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True, type_check=type_check)
    )
    runtime.model_tools(TOOLS)
    dispatch = RecordingDispatcher()
    try:
        failed = await runtime.execute(
            {
                "code": """
await orders__get_orders(customer_id="prior")
await asyncio.gather(*(orders__get_orders(customer_id=i) for i in ["a", "b"]))
"""
            },
            dispatch,
        )
        assert failed.is_error
        detail = _text(failed)
        assert "Calls that completed (avoid repeating side effects): orders__get_orders" in detail
        assert "asyncio.gather(*[f(x) for x in items])" in detail
        assert "do not repeat" in detail
        assert dispatch.calls == [("orders__get_orders", {"customer_id": "prior"})]

        gen = "def gen():\n    yield orders__get_orders(customer_id='next')\n"
        failed = await runtime.execute({"code": gen + "await asyncio.gather(*gen())"}, dispatch)
        assert failed.is_error and "asyncio.gather(*list(gen()))" in _text(failed)
        assert dispatch.calls == [("orders__get_orders", {"customer_id": "prior"})]

        fixed = await runtime.execute(
            {"code": gen + "await asyncio.gather(*list(gen()))"}, dispatch
        )
        assert not fixed.is_error, _text(fixed)
        assert dispatch.calls[-1] == ("orders__get_orders", {"customer_id": "next"})

        result = await runtime.execute(
            {
                "code": """
rs = await asyncio.gather(*[settle(delete_everything() if i == "bad"
                                    else orders__get_orders(customer_id=i))
                            for i in ["a", "bad", "b"]])
[type(r).__name__ for r in rs]
"""
            },
            dispatch,
        )
        assert not result.is_error, _text(result)
        assert _text(result).endswith('Result:\n["dict", "RuntimeError", "dict"]')
        assert len(dispatch.calls) == 5
        assert ("delete_everything", {}) in dispatch.calls
        for customer in ("a", "b"):
            assert ("orders__get_orders", {"customer_id": customer}) in dispatch.calls
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_prelude_preimports_os_and_pathlib(runtime) -> None:
    """``os`` and ``pathlib`` are pre-imported so fresh runs can use them without importing."""
    dispatch = RecordingDispatcher()
    code = "[os.path.join('a', 'b'), str(pathlib.Path('a') / 'b')]"

    result = await runtime.execute({"code": code}, dispatch)

    assert not result.is_error, _text(result)
    assert _text(result).endswith('Result:\n["a/b", "a/b"]')


def test_cpython_guidance_is_removed_when_shell_tool_is_removed() -> None:
    """Refreshing the tool list must not retain guidance for an unavailable shell."""
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    initial = runtime.model_tools([])
    runtime.model_tools([Tool(name="shell", input_schema={"type": "object"})])

    assert runtime.model_tools([]) == initial


@pytest.mark.asyncio
async def test_runs_start_fresh_and_share_only_what_they_store(runtime) -> None:
    dispatch = RecordingDispatcher()

    first = await runtime.execute(
        {
            "code": (
                "rs = await asyncio.gather("
                "*[orders__get_orders(customer_id=c) for c in ['a', 'b', 'c']])\n"
                "await store('ids', [r['call_id'] for r in rs])\n"
                "print(len(rs))\n"
                "[r['arguments']['customer_id'] for r in rs]"
            )
        },
        dispatch,
    )
    variable = await runtime.execute({"code": "rs[0]['call_id']"}, dispatch)
    stored = await runtime.execute({"code": "(await load('ids'))[0]"}, dispatch)
    # Nothing pins a name's type across runs: each run type-checks on its own.
    rebound = await runtime.execute({"code": "rs = 'now a string'\nrs"}, dispatch)

    assert not first.is_error, _text(first)
    assert "3" in _text(first) and '["a", "b", "c"]' in _text(first)
    assert len(dispatch.calls) == 3
    assert variable.is_error and "`rs` used when not defined" in _text(variable)
    assert not stored.is_error and "ptc-1-" in _text(stored)
    assert not rebound.is_error, _text(rebound)


def test_reordered_properties_keep_the_same_version_and_keyword_bindings() -> None:
    properties = {"a-b": {"type": "string"}, "a_b": {"type": "integer"}}
    original = Tool(name="lookup", input_schema={"properties": properties})
    reordered = Tool(name="lookup", input_schema={"properties": dict(reversed(properties.items()))})

    assert definition_version(original) == definition_version(reordered)
    for tool in (original, reordered):
        function = build_functions([tool])["lookup"]
        assert function.bind_arguments({"a_b": 42, "a_b_": "x"}) == {"a-b": "x", "a_b": 42}
        assert [p.schema_name for p in function.parameters] == list(tool.input_schema["properties"])


def test_colliding_aliases_preserve_existing_suffixed_keywords() -> None:
    properties = {name: {"type": "string"} for name in ("a-b", "a+b", "a_b_")}
    tool = Tool(name="lookup", input_schema={"properties": properties})

    function = build_functions([tool])["lookup"]
    assert function.bind_arguments({"a_b": "+", "a_b_": "_", "a_b__": "-"}) == {
        "a+b": "+",
        "a_b_": "_",
        "a-b": "-",
    }


@pytest.mark.asyncio
async def test_sanitized_names_map_back_and_unset_optionals_are_dropped(runtime) -> None:
    dispatch = RecordingDispatcher()

    result = await runtime.execute(
        {"code": "await list_tool(from_='x')\nawait orders__get_orders(customer_id='a')"},
        dispatch,
    )

    assert not result.is_error, _text(result)
    assert dispatch.calls == [("list", {"from": "x"}), ("orders__get_orders", {"customer_id": "a"})]


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_every_generated_function_resolves_and_dispatches_to_its_tool(
    type_check: bool,
) -> None:
    tool_names = [
        "127_0_0_1_3317_mcp__hf_models_search",
        "_private_search",
        "tool_private_search",
        "1-a",
        "1_a",
        "print",
        "class",
        "",
    ]
    schema = {"type": "object", "properties": {"_cursor": {"type": "string"}}}
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True, type_check=type_check)
    )
    runtime.model_tools([Tool(name=name, input_schema=schema) for name in tool_names])
    dispatch = RecordingDispatcher()
    code = "\n".join(f"await {name}(_cursor='c')" for name in runtime.functions)
    try:
        result = await runtime.execute({"code": code}, dispatch)
    finally:
        await runtime.close()

    assert not result.is_error, _text(result)
    assert sorted(name for name, _ in dispatch.calls) == sorted(tool_names)
    assert all(arguments == {"_cursor": "c"} for _, arguments in dispatch.calls)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code, diagnostic",
    [
        ("await list_tool(from_='x')\nawait orders__get_orders(status='bogus')", "customer_id"),
        ("await record()\nawait orders__get_orders(customer_id=123)", "orders__get_orders"),
        ("await record()\nawait orders__get_orders(customer_id=None)", "orders__get_orders"),
        ("await record()\nawait orders__get_orders(customer_id='c', status='bogus')", "bogus"),
        (
            "x = await record()\nx.get('s').upper()\nawait orders__get_orders(customer_id=None)",
            "orders__get_orders",
        ),
        ("await record()\nawait 1", "not awaitable"),
        ("await record()\nimport struct", "struct"),
        ("await record()\nmissing_name()", "missing_name"),
    ],
)
async def test_type_errors_reject_code_before_any_tool_runs(runtime, code, diagnostic) -> None:
    runtime.model_tools([*TOOLS, _RECORD])
    dispatch = RecordingDispatcher()

    result = await runtime.execute({"code": code}, dispatch)

    assert result.is_error
    assert "NOT executed" in _text(result)
    assert diagnostic in _text(result)
    assert dispatch.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code",
    [
        "print(open('/app/main.py').read())",
        "import os\nprint(os.listdir('/app'))",
        "from pathlib import Path\nPath('/app/x').read_text()",
        "import subprocess",
    ],
)
async def test_direct_io_attempts_are_redirected_to_tool_functions(runtime, code) -> None:
    """Weaker models read a bare PermissionError as "no file access" and give up."""
    result = await runtime.execute({"code": code}, RecordingDispatcher())

    assert result.is_error
    assert "await orders__get_orders(customer_id=...)" in _text(result)


@pytest.mark.asyncio
async def test_unawaited_tool_calls_are_flagged(runtime) -> None:
    result = await runtime.execute(
        {"code": "print(orders__get_orders(customer_id='c1'))"}, RecordingDispatcher()
    )

    assert "not awaited" in _text(result)


@pytest.mark.asyncio
async def test_finished_nested_calls_are_not_retained() -> None:
    calls = _NestedCalls(RecordingDispatcher(), _ExecutionStats(), call_prefix="ptc-1-")

    for customer in ("a", "b", "c"):
        await calls.call("orders__get_orders", {"customer_id": customer})
    await asyncio.sleep(0)

    assert not calls.tasks


def test_media_handles_from_another_store_do_not_resolve() -> None:
    image = ImageContent(type="image", data=_PIXEL, mime_type="image/png")
    restored = MediaStore().handle(image)
    current = MediaStore()
    fetched = current.handle(image)

    assert restored["media_id"] != fetched["media_id"]
    assert current.referenced({"old": restored}) == []
    assert current.referenced({"new": fetched}) == [image]


@pytest.mark.asyncio
async def test_printed_coroutine_text_is_not_mistaken_for_an_unawaited_call(runtime) -> None:
    result = await runtime.execute(
        {"code": "print('if \"<coroutine \" in text: <coroutine object f at 0x1>')"},
        RecordingDispatcher(),
    )

    assert "not awaited" not in _text(result)


@pytest.mark.asyncio
async def test_map_iterates_with_type_checking(runtime) -> None:
    result = await runtime.execute({"code": "list(map(str, [1, 2]))"}, RecordingDispatcher())

    assert not result.is_error, _text(result)
    assert _text(result).endswith('Result:\n["1", "2"]')


class ProcessDispatcher:
    """A shell whose commands outlive the foreground limit until a wait sees them finish."""

    async def __call__(self, name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        process_id = arguments.get("process_id") or f"process-{call_id[-1]}"
        status = "completed" if name == "process" else "running"
        value = {
            "stdout": "",
            "stderr": "",
            "exit_code": 0 if status == "completed" else None,
            "status": status,
            "process_id": process_id,
            "truncated": False,
        }
        return CallToolResult(
            content=[TextContent(type="text", text=status)], meta={FAST_AGENT_PTC_VALUE: value}
        )


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
async def test_commands_still_running_at_the_end_are_reported(fails: bool) -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    runtime.model_tools(
        [
            Tool(
                name="execute",
                description="Shell",
                input_schema={"type": "object", "properties": {"command": {"type": "string"}}},
            ),
            Tool(
                name="process",
                description="Processes",
                input_schema={
                    "type": "object",
                    "properties": {"action": {"type": "string"}, "process_id": {"type": "string"}},
                },
            ),
        ]
    )
    code = (
        "a = await execute(command='apt-get install -y r-base-core')\n"
        "b = await execute(command='make')\n"
        "await process(action='wait', process_id=b['process_id'])\n"
        + ("1 / 0" if fails else "print(a['stdout'])")
    )
    try:
        result = await runtime.execute({"code": code}, ProcessDispatcher(), parent_call_id="c")
    finally:
        await runtime.close()

    text = _text(result)
    assert result.is_error is fails
    assert "1 command returned while still running" in text
    assert "- process-1: `apt-get install -y r-base-core`" in text
    assert 'await process(action="wait", process_id="process-1")' in text
    assert "Foreground commands still running when the session ends are terminated" in text
    assert "background=True" in text
    assert "process-2" not in text


def test_direct_calls_to_code_only_tools_point_back_into_the_sandbox(runtime) -> None:
    hint = runtime.unavailable_tool_hint("orders__get_orders")

    assert hint is not None
    assert PTC_TOOL_NAME in hint
    assert "await orders__get_orders(customer_id=...)" in hint
    assert runtime.unavailable_tool_hint("execute") is None
    assert runtime.unavailable_tool_hint("no_such_tool") is None


def test_instructions_call_sandbox_callables_functions_not_tools() -> None:
    """Models answer "tool" with a direct tool call, so only the bridging sentence may say it."""
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    bash = Tool(
        name="bash",
        input_schema={
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    )

    code_tool, *_ = runtime.model_tools([TOOLS[0], programmatic_shell_tool(bash)])
    instructions = (code_tool.description or "").split("Available functions:")[0]
    mentions = [line for line in instructions.splitlines() if re.search(r"\btools?\b", line, re.I)]

    assert len(mentions) == 1
    assert "use a tool of the same name" in mentions[0]
    assert "gathered `bash` calls" in instructions
    assert 'run it with `await bash(command="python3 script.py")`' in instructions


def test_instructions_show_a_concrete_tool_call_for_io() -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    shell = Tool(
        name="bash",
        input_schema={
            "type": "object",
            "properties": {"command": {"type": "string"}},
            "required": ["command"],
        },
    )

    code_tool, *_ = runtime.model_tools([TOOLS[0], programmatic_shell_tool(shell)])
    assert "e.g. `r = await bash(command=...)`" in (code_tool.description or "")

    # An arbitrary first function, even one named like a shell, isn't an I/O example.
    code_tool, *_ = runtime.model_tools([TOOLS[0], shell])
    prose = (code_tool.description or "").split("Available functions:")[0]
    assert "await bash(" not in prose and "await orders__get_orders(" not in prose


@pytest.mark.asyncio
@pytest.mark.parametrize("read,write", [(True, False), (False, True), (True, True), (False, False)])
async def test_io_guidance_follows_file_access(tmp_path: Path, read: bool, write: bool) -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    tool = runtime.model_tools([], file_read=read, file_write=write)[0]
    prose = (tool.description or "").split("Available functions:")[0]
    files = prose.partition("`os` for ")[2].partition(".")[0]
    (tmp_path / "in").write_text("test")
    try:
        for code, advertised in [
            ('open("in").read()', "reading" in files),
            ('open("out", "w").write("ok")', "writing" in files),
            ('slice_file("in")', "slice_file(" in prose),
        ]:
            result = await runtime.execute({"code": code}, RecordingDispatcher(), cwd=str(tmp_path))
            assert advertised == (not result.is_error), (code, _text(result))
        assert ("read(n)" in prose) is (read and os.name == "posix")
    finally:
        await runtime.close()


def test_instructions_point_runs_at_the_store_for_shared_state() -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    code_tool, *_ = runtime.model_tools([TOOLS[0]])
    description = code_tool.description or ""

    assert "Each cell starts fresh" in description and "@persist" in description
    assert 'rows = await load("rows")' in description
    for stub in ("async def store(", "async def load(", "async def stored("):
        assert stub in description.split("Available functions:")[1]


def test_instructions_state_that_sandbox_reads_load_whole_files() -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    shell = programmatic_shell_tool(
        Tool(
            name="bash",
            input_schema={
                "type": "object",
                "properties": {"command": {"type": "string"}},
                "required": ["command"],
            },
        )
    )

    code_tool, *_ = runtime.model_tools([TOOLS[0], shell], file_read=True, file_write=True)
    if os.name == "nt":
        assert "no direct access to files" in (code_tool.description or "")
        return
    line = next(
        line
        for line in (code_tool.description or "").splitlines()
        if line.startswith("- A read loads the whole file")
    )

    assert "(at most 512 KB binary or 4 MB text), even for `read(n)` or `seek()`" in line
    assert "`head -c` or `xxd` via `bash`" in line


@pytest.mark.asyncio
async def test_tool_errors_are_catchable_and_failures_report_completed_calls(runtime) -> None:
    dispatch = RecordingDispatcher()

    caught = await runtime.execute(
        {"code": "try:\n    await delete_everything()\nexcept RuntimeError as e:\n    print(e)"},
        dispatch,
    )
    failed = await runtime.execute(
        {"code": "await orders__get_orders(customer_id='a')\nawait delete_everything()"},
        dispatch,
    )

    assert not caught.is_error and "denied" in _text(caught)
    assert failed.is_error
    assert "orders__get_orders" in _text(failed) and "denied" in _text(failed)


@pytest.mark.asyncio
@pytest.mark.parametrize("catch_error", [False, True])
async def test_gather_settles_sibling_side_effects_before_reporting(runtime, catch_error) -> None:
    write_started = asyncio.Event()
    failure_returned = asyncio.Event()
    release_write = asyncio.Event()
    writes: list[str] = []

    async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        if name == "delete_everything":
            await write_started.wait()
            failure_returned.set()
            return CallToolResult(content=[TextContent(type="text", text="denied")], is_error=True)
        write_started.set()
        await release_write.wait()
        writes.append(call_id)
        return CallToolResult(content=[TextContent(type="text", text="written")])

    expression = "await asyncio.gather(orders__get_orders(customer_id='a'), delete_everything())"
    code = "import asyncio\n" + (
        f"try:\n    {expression}\nexcept RuntimeError:\n    pass" if catch_error else expression
    )
    execution = asyncio.create_task(runtime.execute({"code": code}, dispatch))
    try:
        await asyncio.wait_for(failure_returned.wait(), timeout=5)
        done, _ = await asyncio.wait({execution}, timeout=0.05)
        assert not done, "Execution returned while a sibling write was still pending"
        release_write.set()
        result = await asyncio.wait_for(execution, timeout=5)

        assert bool(result.is_error) is not catch_error
        assert len(writes) == 1
        assert "2 calls, 1 failed" in _text(result)
        records = (result.meta or {})[FAST_AGENT_PTC_CALLS]
        # The failed call returns first, but the ledger remains in dispatch order.
        assert [record["tool"] for record in records] == [
            "orders__get_orders",
            "delete_everything",
        ]
        assert [record["arguments"] for record in records] == [{"customer_id": "a"}, {}]
        assert [record["is_error"] for record in records] == [False, True]
        assert all(record["status"] == "completed" for record in records)
        if not catch_error:
            assert "avoid repeating side effects" in _text(result)
            assert "orders__get_orders" in _text(result)
    finally:
        release_write.set()
        await execution


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_during_drain", [False, True])
async def test_cancelled_execution_settles_tools_and_can_run_again(
    runtime, cancel_during_drain
) -> None:
    write_started = asyncio.Event()
    failure_returned = asyncio.Event()
    write_settled = asyncio.Event()

    async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        if name == "delete_everything":
            await write_started.wait()
            failure_returned.set()
            return CallToolResult(content=[TextContent(type="text", text="denied")], is_error=True)
        write_started.set()
        try:
            await asyncio.Event().wait()
        finally:
            write_settled.set()
        return CallToolResult(content=[])

    code = "await orders__get_orders(customer_id='a')"
    if cancel_during_drain:
        code = f"import asyncio\nawait asyncio.gather({code.removeprefix('await ')}, delete_everything())"
    execution = asyncio.create_task(runtime.execute({"code": code}, dispatch))
    try:
        await asyncio.wait_for(write_started.wait(), timeout=5)
        if cancel_during_drain:
            await asyncio.wait_for(failure_returned.wait(), timeout=5)
            await asyncio.wait({execution}, timeout=0.05)
    finally:
        execution.cancel()
        with pytest.raises(asyncio.CancelledError):
            await asyncio.wait_for(execution, timeout=5)

    assert write_settled.is_set()
    dispatch_again = RecordingDispatcher()
    recovered = await runtime.execute(
        {"code": "await store('saved', 42)\nawait load('saved')"}, dispatch_again
    )
    reused = await runtime.execute({"code": "await load('saved') + 1"}, dispatch_again)
    assert not recovered.is_error and _text(recovered).endswith("Result:\n42")
    assert not reused.is_error and _text(reused).endswith("Result:\n43")


@pytest.mark.asyncio
@pytest.mark.parametrize("raise_in_context", [False, True])
async def test_agent_context_exit_closes_ptc_resources(raise_in_context) -> None:
    agent = McpAgent(
        AgentConfig(name="ptc-lifecycle", servers=[]),
        connection_persistence=False,
        context=Context(config=Settings(ptc=ProgrammaticToolCallingSettings(enabled=True))),
    )
    try:
        try:
            async with agent:
                await agent.list_tools()
                result = await agent.call_tool(PTC_TOOL_NAME, {"code": "42"}, "call-1")
                assert not result.is_error, _text(result)
                runtime = agent._ptc.current_runtime
                assert runtime is not None
                assert runtime._pool is not None
                if raise_in_context:
                    raise ValueError("context failed")
        except ValueError as exc:
            assert raise_in_context and str(exc) == "context failed"
        runtime = agent._ptc.current_runtime
        assert runtime is not None
        assert runtime._pool is None
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
async def test_print_capture_is_bounded_on_success_and_failure(runtime, monkeypatch, fails) -> None:
    monkeypatch.setattr("fast_agent.ptc.runtime._MAX_PRINT_CHARS", 128)
    dispatch = RecordingDispatcher()
    code = "for i in range(1000):\n    print('α' * 100, end='')\n"
    code += "raise ValueError('failed after printing')" if fails else "'finished'"

    result = await runtime.execute({"code": code}, dispatch)

    assert bool(result.is_error) == fails, _text(result)
    text = _text(result)
    assert "α" * 128 in text
    assert "α" * 129 not in text
    assert text.count("[Printed output truncated]") == 1
    assert "failed after printing" in text if fails else "finished" in text
    assert len(text) < 1000

    next_result = await runtime.execute({"code": "print('fresh output')"}, dispatch)
    assert not next_result.is_error, _text(next_result)
    assert "fresh output" in _text(next_result)
    assert "truncated" not in _text(next_result)


@pytest.mark.asyncio
async def test_tool_documentation_is_safe_python_source(runtime) -> None:
    runtime.model_tools(
        [
            Tool(
                name="documented",
                description='Read C:\\Users\\name, """quoted""" and \'\'\'quoted\'\'\'.\nNext line.\x00 "end"',
                input_schema={
                    "type": "object",
                    "properties": {
                        "path": {"type": "string", "description": "Use C:\\Users\\name"}
                    },
                },
            )
        ]
    )
    dispatch = RecordingDispatcher()

    result = await runtime.execute({"code": "1 + 1"}, dispatch)
    called = await runtime.execute({"code": "await documented(path='example')"}, dispatch)

    assert not result.is_error, _text(result)
    assert not called.is_error, _text(called)
    assert dispatch.calls == [("documented", {"path": "example"})]


@pytest.mark.asyncio
async def test_optional_nullable_argument_distinguishes_omission_from_explicit_null(
    runtime,
) -> None:
    runtime.model_tools(
        [
            Tool(
                name="update",
                input_schema={
                    "type": "object",
                    "properties": {"from": {"type": ["string", "null"], "default": "default"}},
                },
            )
        ]
    )
    dispatch = RecordingDispatcher()

    result = await runtime.execute(
        {"code": "await update()\nawait update(from_=None)\nawait update(from_='new')"}, dispatch
    )

    assert not result.is_error, _text(result)
    assert dispatch.calls == [
        ("update", {}),
        ("update", {"from": None}),
        ("update", {"from": "new"}),
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize("additional", [True, {}, {"type": "integer"}, False, None])
async def test_named_properties_respect_additional_properties(runtime, additional) -> None:
    schema = {
        "type": "object",
        "properties": {"id": {"type": "string"}, "kwargs": {"type": "string"}},
        "required": ["id"],
    }
    if additional is not None:
        schema["additionalProperties"] = additional
    runtime.model_tools([Tool(name="update", input_schema=schema)])
    dispatch = RecordingDispatcher()

    result = await runtime.execute(
        {"code": "await update(id='x', kwargs='named', value=1)"}, dispatch
    )

    if additional in (False, None):
        # Absent additionalProperties is treated as closed so misspelled arguments are caught.
        assert result.is_error
        assert "NOT executed" in _text(result)
        assert dispatch.calls == []
    else:
        assert not result.is_error, _text(result)
        assert dispatch.calls == [("update", {"id": "x", "kwargs": "named", "value": 1})]


@pytest.mark.asyncio
@pytest.mark.parametrize("reset", ["clear", "clear_prompts", "load_history"])
@pytest.mark.parametrize("type_check", [True, False])
async def test_conversation_resets_discard_sandbox_state(reset, type_check) -> None:
    agent = McpAgent(
        AgentConfig(name="ptc-reset", servers=[]),
        context=Context(
            config=Settings(
                ptc=ProgrammaticToolCallingSettings(enabled=True, type_check=type_check)
            )
        ),
    )
    try:
        await agent.list_tools()
        seeded = await agent.call_tool(PTC_TOOL_NAME, {"code": "await store('saved', 42)"})
        assert not seeded.is_error, _text(seeded)
        load_saved = {"code": "await load('saved', 'gone')"}

        # Ordinary history replacement (including compaction) keeps the store.
        agent.load_message_history([Prompt.user("updated history")])
        await agent.list_tools()
        retained = await agent.call_tool(PTC_TOOL_NAME, load_saved)
        assert _text(retained).endswith("Result:\n42"), _text(retained)

        if reset == "load_history":
            agent.load_message_history([Prompt.user("new conversation")], clear_state=True)
        else:
            agent.clear(clear_prompts=reset == "clear_prompts")
        await agent.list_tools()
        cleared = await agent.call_tool(PTC_TOOL_NAME, load_saved)
        assert _text(cleared).endswith("Result:\ngone"), _text(cleared)
    finally:
        await agent.shutdown()


def _url_payload(server_name: str, url: str) -> URLElicitationRequiredDisplayPayload:
    return URLElicitationRequiredDisplayPayload(
        server_name=server_name,
        request_method="tools/call",
        elicitations=[URLElicitationDisplayItem(message="Sign in", url=url, elicitation_id=url)],
        issues=[],
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("fails", [False, True])
async def test_nested_url_elicitations_reach_the_tool_result_message(runtime, fails) -> None:
    async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        del arguments, call_id
        is_error = name == "delete_everything"
        result = CallToolResult(content=[TextContent(type="text", text="{}")], is_error=is_error)
        set_url_elicitation_required_payload(result, _url_payload(name, f"https://{name}.test"))
        return result

    tail = "await delete_everything()" if fails else "None"
    code = (
        "try:\n    await delete_everything()\nexcept RuntimeError:\n    pass\n"
        f"await orders__get_orders(customer_id='c1')\n{tail}"
    )
    result = await runtime.execute({"code": code}, dispatch)
    assert result.is_error is fails

    message = build_tool_result_message({"call-1": result})
    assert message.channels is not None
    [block] = message.channels[FAST_AGENT_URL_ELICITATION_CHANNEL]
    assert isinstance(block, TextContent)
    urls = [item["url"] for payload in json.loads(block.text) for item in payload["elicitations"]]
    expected = ["https://delete_everything.test", "https://orders__get_orders.test"]
    assert urls == expected + (["https://delete_everything.test"] if fails else [])


@pytest.mark.asyncio
async def test_misspelled_optional_argument_is_rejected_without_open_schema(runtime) -> None:
    runtime.model_tools(
        [
            Tool(
                name="search",
                input_schema={
                    "type": "object",
                    "properties": {"query": {"type": "string"}, "limit": {"type": "integer"}},
                    "required": ["query"],
                },
            )
        ]
    )
    dispatch = RecordingDispatcher()

    typo = await runtime.execute({"code": "await search(query='x', limt=5)"}, dispatch)
    valid = await runtime.execute({"code": "await search(query='x', limit=5)"}, dispatch)

    assert typo.is_error and "NOT executed" in _text(typo)
    assert not valid.is_error, _text(valid)
    assert dispatch.calls == [("search", {"query": "x", "limit": 5})]


@pytest.mark.asyncio
async def test_explicit_none_is_only_accepted_for_nullable_optionals(runtime) -> None:
    runtime.model_tools(
        [
            Tool(
                name="filter",
                input_schema={
                    "type": "object",
                    "properties": {
                        "region": {"type": "string"},
                        "status": {"anyOf": [{"enum": ["open", "closed"]}, {"type": "null"}]},
                    },
                },
            )
        ]
    )
    dispatch = RecordingDispatcher()

    rejected = await runtime.execute({"code": "await filter_tool(region=None)"}, dispatch)
    accepted = await runtime.execute(
        {"code": "await filter_tool()\nawait filter_tool(status=None)"}, dispatch
    )

    assert rejected.is_error and "NOT executed" in _text(rejected)
    assert not accepted.is_error, _text(accepted)
    assert dispatch.calls == [("filter", {}), ("filter", {"status": None})]


def test_nullable_unions_render_each_member_once() -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    schema = {
        "type": "object",
        "properties": {
            "region": {"anyOf": [{"enum": ["EMEA", "AMER"]}, {"type": "null"}]},
            "tags": {"type": ["array", "null"], "items": {"type": ["string", "null"]}},
        },
    }

    description = runtime.model_tools([Tool(name="lookup", input_schema=schema)])[0].description

    assert 'region: Literal["EMEA", "AMER"] | None = ...' in (description or "")
    assert "tags: list[str | None] | None = ..." in (description or "")


_PIXEL = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYPgPAAEDAQAIicLsAAAAAElFTkSuQmCC"
)


@pytest.mark.asyncio
async def test_referenced_definitions_are_typed_and_checked(runtime) -> None:
    runtime.model_tools(
        [
            Tool(
                name="label_run",
                input_schema={
                    "type": "object",
                    "$defs": {
                        "Colour": {"enum": ["red", "blue"]},
                        "Label": {"type": "string", "maxLength": 32},
                    },
                    "properties": {
                        "colour": {"$ref": "#/$defs/Colour"},
                        "label": {"anyOf": [{"$ref": "#/$defs/Label"}, {"type": "null"}]},
                    },
                    "required": ["colour"],
                },
            )
        ]
    )
    dispatch = RecordingDispatcher()

    description = runtime.tool().description or ""
    rejected = await runtime.execute({"code": "await label_run(colour='green')"}, dispatch)
    accepted = await runtime.execute(
        {"code": "await label_run(colour='red', label=None)"}, dispatch
    )

    assert 'colour: Literal["red", "blue"], label: str | None = ...' in description
    assert rejected.is_error and "NOT executed" in _text(rejected)
    assert not accepted.is_error, _text(accepted)


def test_return_shape_documents_fields_compactly() -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    returns = {
        "type": "object",
        "properties": {
            "items": {"type": "array", "items": {"$ref": "#/$defs/Item"}},
            "next": {"type": ["string", "null"]},
        },
        "required": ["items"],
        "$defs": {
            "Item": {
                "type": "object",
                "properties": {"id": {"type": "string"}, "kind": {"enum": ["a", "b"]}},
                "required": ["id", "kind"],
            }
        },
    }
    described = {
        "type": "object",
        "properties": {"code": {"type": "integer", "description": "Exit code."}},
        "required": ["code"],
    }
    tools = [
        Tool(name="page", input_schema={"type": "object"}, output_schema=returns),
        Tool(name="run", input_schema={"type": "object"}, output_schema=described),
    ]

    description = runtime.model_tools(tools)[0].description or ""

    assert 'Returns: {items: list[{id: str, kind: "a" | "b"}], next?: str | None}' in description
    assert "Returns: {\n        code: int,  # Exit code.\n    }" in description
    assert "JSON schema" not in description


_RANGE = {
    "type": "object",
    "properties": {"gte": {"type": "string"}, "lte": {"type": "string"}},
    "additionalProperties": False,
}
_OBJECT_ARGUMENTS = {
    "type": "object",
    "properties": {
        "created": _RANGE,
        "filters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"from": {"type": "string"}, "window": _RANGE},
                "required": ["from"],
            },
        },
        "labels": {
            "type": "object",
            "properties": {"team": {"type": "string"}},
            "additionalProperties": True,
        },
    },
}


@pytest.mark.asyncio
async def test_closed_object_arguments_show_their_keys_and_reject_unknown_ones(runtime) -> None:
    runtime.model_tools([Tool(name="find", input_schema=_OBJECT_ARGUMENTS)])
    dispatch = RecordingDispatcher()

    description = runtime.tool().description or ""
    unknown = await runtime.execute({"code": "await find(created={'from': '2026'})"}, dispatch)
    nested = await runtime.execute(
        {"code": "await find(filters=[{'from': 'a', 'window': {'after': 'x'}}])"}, dispatch
    )
    missing = await runtime.execute({"code": "await find(filters=[{'window': {}}])"}, dispatch)
    valid = await runtime.execute(
        {
            "code": "await find(created={'gte': '2026'}, "
            "filters=[{'from': 'a', 'window': {'lte': 'b'}}], labels={'any': 1})"
        },
        dispatch,
    )

    assert "created: {gte?: str, lte?: str} = ..." in description
    assert "filters: list[{from: str, window?: {gte?: str, lte?: str}}] = ..." in description
    assert "labels: dict[str, Any] = ..." in description
    for rejected in (unknown, nested, missing):
        assert rejected.is_error and "NOT executed" in _text(rejected)
        assert "inline in the call" not in _text(rejected)
    assert "Hint: `created` of `find` takes {gte?: str, lte?: str}." in _text(unknown)
    assert "Hint: `filters[].window` of `find` takes {gte?: str, lte?: str}." in _text(nested)
    assert not valid.is_error, _text(valid)
    assert dispatch.calls == [
        (
            "find",
            {
                "created": {"gte": "2026"},
                "filters": [{"from": "a", "window": {"lte": "b"}}],
                "labels": {"any": 1},
            },
        )
    ]


@pytest.mark.asyncio
async def test_typed_arguments_built_outside_the_call_get_a_hint(runtime) -> None:
    runtime.model_tools([*TOOLS, Tool(name="find", input_schema=_OBJECT_ARGUMENTS)])
    dispatch = RecordingDispatcher()
    setup = "created = {'gte': '2026'}\n"

    result = await runtime.execute({"code": setup + "await find(created=created)"}, dispatch)
    fixed = await runtime.execute(
        {"code": setup + "await find(created={'gte': created['gte']})"}, dispatch
    )

    assert result.is_error and "NOT executed" in _text(result)
    assert "explicit dict keys" in _text(result)
    assert not fixed.is_error, _text(fixed)
    assert dispatch.calls == [("find", {"created": {"gte": "2026"}})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code",
    [
        "await take(n='Any')",
        "await take(n='a | b')",
        """await take(n='"Unknown"')""",
        "await take(n=('Any',))",
        "await take(n='error[not-iterable]')",
        "await take(**{'n': 'bad'})",
        "await take(**({'n': None}))",
        "x = '☃'; await take(**\n    {'n': 'bad'})",
        "await take(** {'n': 1, 'mode': 'unlisted'})",
        "await take(n=r.get('n'))\nawait take(n='Any')",
    ],
)
async def test_bad_literal_arguments_prevent_all_dispatch(runtime, code) -> None:
    runtime.model_tools([_RECORD, _TAKE])
    dispatch = RecordingDispatcher()

    result = await runtime.execute({"code": "r = await record()\n" + code}, dispatch)

    assert result.is_error and "NOT executed" in _text(result)
    assert "error[invalid-argument-type]" in _text(result)
    assert dispatch.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize("argument", ["kwargs", "{'n': None}"])
async def test_nullable_unpacked_argument_with_omitted_enum(runtime, argument) -> None:
    nullable = Tool(
        name="nullable",
        input_schema={
            "type": "object",
            "properties": {
                "n": {"type": ["integer", "null"]},
                "mode": {"type": "string", "enum": ["small", "large"]},
            },
            "required": ["n"],
        },
    )
    runtime.model_tools([nullable])
    dispatch = RecordingDispatcher()
    result = await runtime.execute(
        {"code": "kwargs = {'n': None}\n" + f"await nullable(**{argument})"}, dispatch
    )

    assert not result.is_error, _text(result)
    assert dispatch.calls == [("nullable", {"n": None})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code, expected_call",
    [
        ("kwargs = {'n': 1}\nawait take(**kwargs)", ("take", {"n": 1})),
        (
            # Monty checks the customer ID against the omitted status parameter too.
            (
                "from typing import Literal\nv: Literal['c'] = 'c'\n"
                "kwargs = {'customer_id': v}\nawait orders__get_orders(**kwargs)"
            ),
            ("orders__get_orders", {"customer_id": "c"}),
        ),
        (
            (
                "from typing import Literal\nv: Literal['c'] = 'c'\n"
                "kwargs = {'customer_id': v}\nawait orders__get_orders(**{**kwargs})"
            ),
            ("orders__get_orders", {"customer_id": "c"}),
        ),
        (
            "statuses = ['open']\nfor status in statuses:\n    await orders__get_orders(customer_id='c', status=status)",
            ("orders__get_orders", {"customer_id": "c", "status": "open"}),
        ),
        (
            "kwargs = {'customer_id': 'c', 'status': 'open'}\nawait orders__get_orders(**kwargs)",
            ("orders__get_orders", {"customer_id": "c", "status": "open"}),
        ),
        (
            "kwargs = {'created': {'gte': '2026'}, 'filters': []}\nawait find(**kwargs)",
            ("find", {"created": {"gte": "2026"}, "filters": []}),
        ),
    ],
)
async def test_arguments_the_checker_cannot_type_still_run(runtime, code, expected_call) -> None:
    """Widened Literal strings and inferred ``**dict`` shapes can still be valid."""
    runtime.model_tools([*TOOLS, _TAKE, Tool(name="find", input_schema=_OBJECT_ARGUMENTS)])
    dispatch = RecordingDispatcher()

    result = await runtime.execute({"code": code}, dispatch)

    assert not result.is_error, _text(result)
    assert dispatch.calls == [expected_call]


@pytest.mark.asyncio
async def test_unknowable_argument_types_do_not_hide_real_errors(runtime) -> None:
    dispatch = RecordingDispatcher()

    result = await runtime.execute(
        {"code": "kwargs = {'status': 'open'}\nawait orders__get_orders(**kwargs, customer=1)"},
        dispatch,
    )

    assert result.is_error and "NOT executed" in _text(result)
    assert dispatch.calls == []


def _member_schema(*, handle_note: str, profile_fields: int) -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "id": {"type": "string", "description": handle_note},
            "orgs": {
                "type": "array",
                "description": "Organizations the member belongs to (first 100).",
                "items": {"type": "object", "properties": {"name": {"type": "string"}}},
            },
            "profile": {
                "type": "object",
                "properties": {f"attr_{n}": {"type": "string"} for n in range(profile_fields)},
            },
        },
        "required": ["id"],
    }


def test_return_shapes_keep_nested_descriptions_and_degrade_at_field_boundaries() -> None:
    # Fixtures scale with the safety net so every degradation level is exercised.
    over = _MAX_RETURNS_CHARS // 10
    long_note = "Member handle. " + "Background detail. " * over
    schemas = {
        "small": _member_schema(handle_note="Member handle.", profile_fields=1),
        "verbose": _member_schema(handle_note=long_note, profile_fields=1),
        "deep": _member_schema(handle_note=long_note, profile_fields=over),
        "flat": {
            "type": "object",
            "properties": {f"f_{n}": {"type": "string"} for n in range(over)},
        },
    }
    tools = [
        Tool(
            name=name,
            input_schema={"type": "object"},
            output_schema={
                "type": "object",
                "properties": {"members": {"type": "array", "items": schema}},
            }
            if name != "flat"
            else schema,
        )
        for name, schema in schemas.items()
    ]

    functions = build_functions(tools)
    shapes = {name: functions[name].returns_shape or "" for name in schemas}

    assert shapes["small"] == (
        "{\n"
        "    members?: list[{\n"
        "        id: str,  # Member handle.\n"
        "        orgs?: list[{name?: str}],  # Organizations the member belongs to (first 100).\n"
        "        profile?: {attr_0?: str},\n"
        "    }],\n"
        "}"
    )
    # Over budget, nested descriptions with a number (usually a limit) are kept longest...
    assert "# Organizations the member belongs to (first 100)." in shapes["verbose"]
    assert "Background detail" not in shapes["verbose"]
    # ...then the deepest objects collapse, keeping the fields around them...
    assert "{members?: list[{id: str, orgs?: list[{...}], profile?: {...}}]}" == shapes["deep"]
    # ...and a shape that still cannot fit is cut after a whole field.
    assert re.search(r", f_\d+\?: str, …$", shapes["flat"])
    assert all(len(shape) <= _MAX_RETURNS_CHARS for shape in shapes.values())


def test_tools_declare_their_exposure_and_program_return_type() -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    control = Tool(
        name="slash_command",
        input_schema={"type": "object", "properties": {"command": {"type": "string"}}},
        meta={"fast_agent": {"ptc": {"expose": "direct"}}},
    )
    returns = {"type": "object", "properties": {"answer": {"type": "string"}}}
    delegate = Tool(
        name="delegate",
        input_schema={"type": "object", "properties": {}},
        meta={"fast_agent": {"ptc": {"returns": returns}}},
    )

    code_tool, *direct = runtime.model_tools([control, delegate])

    assert [tool.name for tool in direct] == ["slash_command"]
    assert "async def delegate() -> dict[str, Any]:" in (code_tool.description or "")
    assert "Returns: {answer?: str}" in (code_tool.description or "")
    assert "slash_command" not in (code_tool.description or "")


@pytest.mark.asyncio
async def test_media_reaches_the_model_only_when_the_script_returns_its_handle(runtime) -> None:
    async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        del name, arguments, call_id
        return CallToolResult(
            content=[
                TextContent(type="text", text="screenshot"),
                ImageContent(type="image", data=_PIXEL, mime_type="image/png"),
            ]
        )

    printed = await runtime.execute(
        {
            "code": (
                "caption, shot = await orders__get_orders(customer_id='a')\n"
                "await store('shot', [caption, shot])\n"
                "print(shot)"
            )
        },
        dispatch,
    )
    # A stored handle still brings its media back from a later run.
    returned = await runtime.execute(
        {"code": "caption, shot = await load('shot')\n{'caption': caption, 'image': shot}"},
        dispatch,
    )

    assert not printed.is_error, _text(printed)
    assert "media_id" in _text(printed)
    assert "Media:" not in _text(printed)
    assert "Media:" not in _text(returned)
    assert [block.type for block in printed.content] == ["text"]
    assert not returned.is_error, _text(returned)
    assert [block.type for block in returned.content] == ["text", "image"]
    image = returned.content[1]
    assert isinstance(image, ImageContent) and image.data == _PIXEL


@pytest.mark.asyncio
@pytest.mark.parametrize("extra_kind", [None, "image", "audio", "blob", "text_resource"])
@pytest.mark.parametrize(
    "payload",
    [{}, {"media": {"caption": "important"}, "content": "original", "structured_content": 42}],
)
async def test_structured_results_preserve_payload_and_artifacts(
    runtime, extra_kind: str | None, payload: dict[str, Any]
) -> None:
    link = ResourceLink(type="resource_link", uri="https://example.com/report.csv", name="report")
    blocks: list[ContentBlock] = [
        TextContent(type="text", text="Superseded by structured content"),
        link,
    ]
    match extra_kind:
        case "image":
            blocks.append(ImageContent(type="image", data=_PIXEL, mime_type="image/png"))
        case "audio":
            blocks.append(AudioContent(type="audio", data="AA==", mime_type="audio/wav"))
        case "blob":
            blocks.append(
                EmbeddedResource(
                    type="resource",
                    resource=BlobResourceContents(
                        uri="file:///report.pdf", blob="AA==", mime_type="application/pdf"
                    ),
                )
            )
        case "text_resource":
            blocks.append(
                EmbeddedResource(
                    type="resource",
                    resource=TextResourceContents(uri="file:///notes.txt", text="Artifact notes"),
                )
            )
    tool_result = CallToolResult(content=blocks, structured_content=payload)

    async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        return tool_result

    result = await runtime.execute({"code": "await orders__get_orders(customer_id='a')"}, dispatch)

    assert not result.is_error, _text(result)
    value = json.loads(_text(result).split("Result:\n", 1)[1].splitlines()[0])
    assert value["structured_content"] == payload
    assert value["content"][0] == {
        "type": "resource_link",
        "uri": str(link.uri),
        "name": link.name,
    }
    assert len(value["content"]) == len(blocks) - 1
    if extra_kind in ("image", "audio", "blob"):
        assert value["content"][1]["media_id"]
        assert result.content[1:] == blocks[2:]
    else:
        assert len(result.content) == 1
        if extra_kind == "text_resource":
            assert value["content"][1] == "Artifact notes"
    assert tool_result.structured_content == payload


@pytest.mark.asyncio
@pytest.mark.parametrize("payload", [{}, {"media": {"caption": "important"}}])
async def test_structured_results_without_artifacts_keep_their_shape(runtime, payload) -> None:
    async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        return CallToolResult(
            content=[TextContent(type="text", text="Superseded by structured content")],
            structured_content=payload,
        )

    result = await runtime.execute({"code": "await orders__get_orders(customer_id='a')"}, dispatch)

    assert not result.is_error, _text(result)
    assert json.loads(_text(result).split("Result:\n", 1)[1]) == payload


@pytest.mark.asyncio
async def test_program_values_replace_model_text_only_for_the_sandbox_caller(runtime) -> None:
    seen_ids: list[str] = []

    async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        del name, arguments
        seen_ids.append(call_id)
        result = CallToolResult(content=[TextContent(type="text", text="answer + notice")])
        if is_programmatic_tool_call(call_id):
            result.meta = {FAST_AGENT_PTC_VALUE: {"answer": "answer"}}
        return result

    result = await runtime.execute(
        {"code": "(await orders__get_orders(customer_id='a'))['answer']"},
        dispatch,
        parent_call_id="call-7",
    )

    assert not result.is_error, _text(result)
    assert _text(result).endswith("Result:\nanswer")
    assert [outer_tool_call_id(call_id) for call_id in seen_ids] == ["call-7"]
    assert not is_programmatic_tool_call(seen_ids[0])


@pytest.mark.asyncio
async def test_stored_values_survive_tool_surface_changes(runtime) -> None:
    dispatch = RecordingDispatcher()
    seeded = await runtime.execute({"code": "await store('saved', 1)"}, dispatch)

    runtime.model_tools([*TOOLS, Tool(name="extra", input_schema={"type": "object"})])
    loaded = await runtime.execute({"code": "await extra()\nawait load('saved')"}, dispatch)

    assert not seeded.is_error, _text(seeded)
    assert _text(loaded).endswith("Result:\n1"), _text(loaded)


@pytest_asyncio.fixture
async def media_agent(tmp_path: Path):
    PILImage.new("RGB", (4, 4), (0, 0, 255)).save(tmp_path / "pixel.png")
    (tmp_path / "sample.pdf").write_bytes(b"%PDF-1.4\n")
    environment = LocalEnvironment(logger=get_logger(__name__), working_directory=tmp_path)
    agent = McpAgent(
        AgentConfig(name="ptc-attach", servers=[], shell=True),
        shell_environment=environment,
        context=Context(
            config=Settings(
                ptc=ProgrammaticToolCallingSettings(enabled=True),
                shell_execution=ShellSettings(enable_attach_media="on"),
            )
        ),
    )
    try:
        yield agent
    finally:
        await agent.shutdown()
        await environment.close()


@pytest.mark.asyncio
async def test_attach_media_from_code_stages_media_and_returns_a_handle_free_value(
    media_agent: McpAgent,
) -> None:
    agent = media_agent
    tools = await agent.list_tools()
    sandbox = next(tool for tool in tools.tools if tool.name == PTC_TOOL_NAME)
    assert "await attach_media(source=...)" in (sandbox.description or "")
    assert "receipt, not a media handle" in (sandbox.description or "")
    from_code = await agent.call_tool(
        PTC_TOOL_NAME, {"code": "await attach_media(source='pixel.png')"}, "call-1"
    )
    staged_from_code = agent._consume_pending_media_attachments()
    direct = await agent.call_tool("attach_media", {"source": "pixel.png"}, "call-2")

    assert not from_code.is_error, _text(from_code)
    assert '"staged": true' in _text(from_code)
    assert "Media: 1 staged for next turn." in _text(from_code)
    assert [block.type for block in from_code.content] == ["text"]
    assert [block.type for block in staged_from_code] == ["image"]
    assert FAST_AGENT_PTC_VALUE not in (direct.meta or {})
    assert "Staged pixel.png" in _text(direct)


@pytest.mark.asyncio
async def test_media_feedback_tracks_each_script_and_outbound_blocks(media_agent: McpAgent) -> None:
    agent = media_agent
    await agent.list_tools()
    assigned = await agent.call_tool(
        PTC_TOOL_NAME, {"code": "receipt = await attach_media(source='pixel.png')"}, "one"
    )
    assert "Media: 1 staged for next turn." in _text(assigned)
    assert "no output" not in _text(assigned)

    # Another script in the same turn must not count the first script's pending image.
    mixed = await agent.call_tool(
        PTC_TOOL_NAME,
        {
            "code": (
                "results = await asyncio.gather(*[settle(attach_media(source=f)) "
                "for f in ['pixel.png', 'sample.pdf', 'missing.png']])\n"
                "raise RuntimeError('later error')"
            )
        },
        "two",
    )
    assert mixed.is_error and "later error" in _text(mixed), _text(mixed)
    assert "Media: 2 staged for next turn; 1 failed." in _text(mixed), _text(mixed)
    runner = ToolRunner(agent=agent, messages=[])
    runner._stage_tool_response(agent._finalize_tool_results({"one": assigned, "two": mixed}))
    media = runner.delta_messages[-1]
    assert media.role == "user"
    assert sorted(block.type for block in media.content) == ["image", "image", "resource"]
    assert not agent._consume_pending_media_attachments()

    failed = await agent.call_tool(
        PTC_TOOL_NAME, {"code": "await attach_media(source='missing.png')"}, "three"
    )
    assert failed.is_error
    assert "Media: 0 staged for next turn; 1 failed." in _text(failed)
    assert not agent._consume_pending_media_attachments()


@pytest.mark.asyncio
@pytest.mark.parametrize("padding", [5, 9000], ids=["short", "oversized"])
async def test_ptc_budgets_printed_text_without_losing_staged_pngs(
    media_agent: McpAgent, tmp_path: Path, padding: int
) -> None:
    # Use a distinct PNG larger than the default text budget.
    second = tmp_path / "another.png"
    pixels = random.Random(0).randbytes(96 * 96 * 3)
    PILImage.frombytes("RGB", (96, 96), pixels).save(second)

    async def run_code(call_id: str, code: str) -> PromptMessageExtended:
        return await media_agent.run_tools(
            PromptMessageExtended(
                role="assistant",
                tool_calls={
                    call_id: CallToolRequest(
                        params=CallToolRequestParams(name=PTC_TOOL_NAME, arguments={"code": code})
                    ),
                },
            )
        )

    runner = ToolRunner(agent=media_agent, messages=[])
    runner._stage_tool_response(
        await run_code(
            "budget",
            "print('OUTPUT_HEAD_SENTINEL')\n"
            f"print('a' * {padding})\n"
            "await attach_media(source='pixel.png')\n"
            "print('OUTPUT_MIDDLE_SENTINEL')\n"
            "await attach_media(source='another.png')\n"
            f"print('z' * {padding})\n"
            "print('OUTPUT_TAIL_SENTINEL')",
        )
    )

    tool_message, media_message = runner.delta_messages
    assert tool_message.content == []
    assert FAST_AGENT_PENDING_MEDIA_ATTACHMENTS not in (tool_message.channels or {})
    assert tool_message.tool_results is not None
    assert list(tool_message.tool_results) == ["budget"]
    result = tool_message.tool_results["budget"]
    assert not result.is_error, _text(result)
    assert [block.type for block in result.content] == ["text"]
    text = _text(result)
    assert media_message.role == "user"
    assert not media_message.tool_results
    assert len(media_message.content) == 2
    for block, path in zip(media_message.content, [tmp_path / "pixel.png", second], strict=True):
        assert isinstance(block, ImageContent)
        assert block.mime_type == "image/png"
        assert base64.b64decode(block.data, validate=True) == path.read_bytes()

    assert "Media: 2 staged for next turn." in text
    assert "[Printed output truncated]" not in text
    if padding == 5:
        assert "OUTPUT_MIDDLE_SENTINEL" in text
        assert "[Tool result truncated:" not in text
        assert not media_agent._consume_pending_media_attachments()
        return

    head, notice, tail = text.partition("[Tool result truncated:")
    assert notice and text.count(notice) == 1
    assert "OUTPUT_HEAD_SENTINEL" in head
    assert "OUTPUT_TAIL_SENTINEL" in tail
    assert "OUTPUT_MIDDLE_SENTINEL" not in text
    locator = re.search(r"available during this session at ([^\n]+?\.txt)\.", tail)
    assert locator is not None, text
    retained_bytes = Path(locator[1]).stat().st_size
    assert retained_bytes < second.stat().st_size
    assert f"of {retained_bytes} bytes" in tail

    read = (
        f"(await read_text_file(path={locator[1]!r}))"
        if os.name == "nt"
        else f"open({locator[1]!r}).read()"
    )
    runner._stage_tool_response(
        await run_code(
            "recover",
            f"lines = {read}.splitlines()\n"
            "print([line for line in lines if line.startswith('OUTPUT_MIDDLE_')])",
        )
    )
    (recovery_message,) = runner.delta_messages
    assert recovery_message.content == []
    assert recovery_message.tool_results is not None
    recovery = recovery_message.tool_results["recover"]
    assert not recovery.is_error, _text(recovery)
    assert [block.type for block in recovery.content] == ["text"]
    assert "OUTPUT_MIDDLE_SENTINEL" in _text(recovery)
    assert "[Tool result truncated:" not in _text(recovery)
    assert not media_agent._consume_pending_media_attachments()


@pytest.mark.asyncio
async def test_printed_receipt_does_not_duplicate_attachment(media_agent: McpAgent) -> None:
    await media_agent.list_tools()
    result = await media_agent.call_tool(
        PTC_TOOL_NAME, {"code": "print(await attach_media(source='pixel.png'))"}, "print"
    )
    assert not result.is_error, _text(result)
    assert "Media: 1 staged for next turn." in _text(result)
    assert "media_id" not in _text(result)
    assert [block.type for block in result.content] == ["text"]
    assert len(media_agent._consume_pending_media_attachments()) == 1


@pytest.mark.asyncio
async def test_same_named_user_tool_cannot_report_built_in_staging(runtime) -> None:
    runtime.model_tools([Tool(name="attach_media", input_schema={"type": "object"})])
    assert "automatically stages media" not in runtime.tool().description

    async def dispatch(name, arguments, call_id):
        return CallToolResult(content=[], meta={FAST_AGENT_PTC_VALUE: {"staged": True}})

    result = await runtime.execute({"code": "print(await attach_media())"}, dispatch)
    assert not result.is_error, _text(result)
    assert "staged" in _text(result)
    assert "Media:" not in _text(result)


@pytest.mark.asyncio
async def test_shell_from_code_returns_streams_and_exit_code_instead_of_raising(tmp_path) -> None:
    environment = LocalEnvironment(logger=get_logger(__name__), working_directory=tmp_path)
    agent = McpAgent(
        AgentConfig(name="ptc-shell", servers=[], shell=True),
        shell_environment=environment,
        context=Context(
            config=Settings(
                ptc=ProgrammaticToolCallingSettings(enabled=True),
                shell_execution=ShellSettings(tool_profile="freeform_shell", show_bash=False),
            )
        ),
    )
    try:
        model_tools = {tool.name for tool in (await agent.list_tools()).tools}
        runtime = agent._ptc.runtime()
        assert runtime is not None
        shell = next(name for name, f in runtime.functions.items() if f.tool_name == "shell")
        # PTC is not optional: shell and process are reachable only through code.
        assert model_tools == {PTC_TOOL_NAME}
        assert {"shell", "process"} <= {f.tool_name for f in runtime.functions.values()}
        command = (
            "[Console]::Write('1.5'); [Console]::Error.Write(\"oops`n\"); exit 4"
            if os.name == "nt"
            else "printf '1.5'; echo oops >&2; exit 4"
        )
        code = (
            f"r = await {shell}(command={command!r})\n"
            "try:\n"
            f"    await {shell}(command='exit 1', check=True)\n"
            "    checked = 'not raised'\n"
            "except RuntimeError as exc:\n"
            "    checked = 'failed with exit code 1' in str(exc)\n"
            "[float(r['stdout']) * 2, r['stderr'], r['exit_code'], checked]"
        )

        result = await agent.call_tool(PTC_TOOL_NAME, {"code": code}, "call-1")

        assert not result.is_error, _text(result)
        assert _text(result).endswith('Result:\n[3.0, "oops\\n", 4, true]')
    finally:
        await agent.shutdown()
        await environment.close()


@pytest.mark.asyncio
async def test_ptc_shell_fanout_folds_fast_successes_but_keeps_inverse_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    terminal = Console(width=120, force_terminal=True, color_system="standard")
    monkeypatch.setattr(console, "console", terminal)
    # The renderer's timing behavior is tested separately; host scheduling can vary.
    monkeypatch.setattr("fast_agent.ui.ptc_tool_display._SLOW_CALL_SECONDS", 60)
    environment = LocalEnvironment(logger=get_logger(__name__), working_directory=tmp_path)
    agent = McpAgent(
        AgentConfig(name="ptc-shell", servers=[], shell=True),
        shell_environment=environment,
        context=Context(
            config=Settings(
                ptc=ProgrammaticToolCallingSettings(enabled=True),
                shell_execution=ShellSettings(tool_profile="freeform_shell"),
            )
        ),
    )
    try:
        await agent.list_tools()
        runtime = agent._ptc.runtime()
        assert runtime is not None and runtime.catalog.shell_function is not None
        shell = runtime.catalog.shell_function.python_name
        commands = (
            ["[Console]::Write('a')"] * 24 + ["[Console]::Write('b'); exit 2"]
            if os.name == "nt"
            else ["printf a"] * 24 + ["printf b; exit 2"]
        )
        calls = ", ".join(f"{shell}(command={command!r})" for command in commands)
        code = (
            f"import asyncio\nresults = await asyncio.gather({calls})\n"
            "[results[0]['stdout'], results[-1]['stdout'], results[-1]['exit_code']]"
        )
        with terminal.capture() as capture:
            result = await agent.call_tool(PTC_TOOL_NAME, {"code": code}, "call_parent")
        output = capture.get()
        assert not result.is_error, _text(result)
        assert _text(result).endswith('Result:\n["a", "b", 2]')
        assert len((result.meta or {})[FAST_AGENT_PTC_CALLS]) == 25
        assert strip_ansi(output).count("24× bash · exited 0") == 1
        assert "bash · id:" not in strip_ansi(output)
        assert "exit code 0" not in strip_ansi(output)
        assert "\x1b[1;7;31m exit code 2 " in output  # bold, inverse red
        assert "ptc-25" in strip_ansi(output)
    finally:
        await agent.shutdown()
        await environment.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("call", "expected"),
    [
        (
            "await SHELL(command=\"[Console]::Error.Write('bad'); exit 3\", check=True)"
            if os.name == "nt"
            else "await SHELL(command='echo bad >&2; exit 3', check=True)",
            "SHELL: command failed with exit code 3\nstderr (tail):\nbad",
        ),
        ("await SHELL(command='sleep 5', timeout=1, check=True)", "SHELL: command timed out"),
        (
            "await process(action='status', process_id='process-999')",
            "process: managed shell process 'process-999' was not found",
        ),
        (
            (
                "await write_text_file(path='a.txt', content='hi')\n"
                "    await edit_file(path='a.txt', old_string='zzz', new_string='y')"
            ),
            (
                "edit_file: old_string was not found in the file. "
                "Re-read the file and use the exact current text. [no_match]"
            ),
        ),
    ],
)
async def test_failed_nested_calls_raise_short_messages_not_display_text(
    tmp_path, call: str, expected: str
) -> None:
    """Exceptions name the function and the failure, without shell trailers or JSON bodies."""
    environment = LocalEnvironment(logger=get_logger(__name__), working_directory=tmp_path)
    agent = McpAgent(
        AgentConfig(name="ptc-errors", servers=[], shell=True),
        shell_environment=environment,
        context=Context(
            config=Settings(
                ptc=ProgrammaticToolCallingSettings(enabled=True),
                shell_execution=ShellSettings(tool_profile="freeform_shell", show_bash=False),
            )
        ),
    )
    try:
        await agent.list_tools()
        runtime = agent._ptc.runtime()
        assert runtime is not None
        shell = next(name for name, f in runtime.functions.items() if f.tool_name == "shell")
        code = (
            f"try:\n    {call.replace('SHELL', shell)}\n    message = None\n"
            "except RuntimeError as exc:\n    message = str(exc)\nmessage"
        )
        result = await agent.call_tool(PTC_TOOL_NAME, {"code": code})
    finally:
        await agent.shutdown()
        await environment.close()

    assert not result.is_error, _text(result)
    assert _text(result).endswith(f"Result:\n{expected.replace('SHELL', shell)}")


def test_tools_declared_for_both_surfaces_are_direct_and_callable_from_code() -> None:
    shared = Tool(
        name="shell",
        input_schema={"type": "object", "properties": {"command": {"type": "string"}}},
        meta={"fast_agent": {"ptc": {"expose": "both"}}},
    )
    default = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    pinned = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True, direct_tools=["shell"])
    )

    code_tool, *direct = default.model_tools([shared])
    pinned_code_tool, *pinned_direct = pinned.model_tools([shared])

    assert [tool.name for tool in direct] == ["shell"]
    assert "async def shell(*, command: str" in (code_tool.description or "")
    assert "`shell` can also be called directly" in (code_tool.description or "")
    assert [tool.name for tool in pinned_direct] == ["shell"]
    assert "async def shell" not in (pinned_code_tool.description or "")


@pytest.mark.parametrize(
    ("nested_tools", "direct_tools", "expected_direct"),
    [
        (["shell"], [], ["control"]),
        (["*"], [], []),
        (["*"], ["control"], ["control"]),
    ],
)
def test_nested_tools_setting_overrides_declared_direct_exposure(
    nested_tools: list[str], direct_tools: list[str], expected_direct: list[str]
) -> None:
    """Code-only runs must be configurable even for tools that declare direct access."""
    tools = [
        Tool(
            name="shell",
            input_schema={"type": "object"},
            meta={"fast_agent": {"ptc": {"expose": "both"}}},
        ),
        Tool(
            name="control",
            input_schema={"type": "object"},
            meta={"fast_agent": {"ptc": {"expose": "direct"}}},
        ),
    ]
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(
            enabled=True, nested_tools=nested_tools, direct_tools=direct_tools
        )
    )

    _code_tool, *direct = runtime.model_tools(tools)

    assert [tool.name for tool in direct] == expected_direct
    assert "shell" in runtime.functions
    assert ("control" in runtime.functions) is (expected_direct == [])


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_syntax_errors_are_explained_with_a_nested_quote_hint(type_check) -> None:
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(enabled=True, type_check=type_check)
    )
    runtime.model_tools(TOOLS)
    dispatch = RecordingDispatcher()
    code = 'source = """def f():\n    """Docstring."""\n    return 1\n"""\nsource'
    try:
        result = await runtime.execute({"code": code}, dispatch)
        unsupported = await runtime.execute({"code": "class A(B): pass"}, dispatch)
    finally:
        await runtime.close()

    text = _text(result)
    assert result.is_error and not dispatch.calls
    assert 'File "ptc.py", line 2' in text
    assert "SyntaxError:" in text
    assert "delimited with ''' instead" in text
    assert "unresolved-reference" not in text
    assert unsupported.is_error and "SyntaxError:" not in _text(unsupported)


@pytest.mark.asyncio
async def test_deep_expression_hint_does_not_invent_a_file_tool(runtime) -> None:
    code = " + ".join(["1"] * 500)
    result = await runtime.execute({"code": code}, RecordingDispatcher())

    assert result.is_error and "smaller steps" in _text(result)
    assert "write_text_file" not in _text(result)


@pytest.mark.asyncio
async def test_syntax_errors_explain_backtick_string_delimiters() -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    runtime.model_tools(TOOLS)
    dispatch = RecordingDispatcher()
    try:
        result = await runtime.execute({"code": "x = `hello`"}, dispatch)
    finally:
        await runtime.close()

    text = _text(result)
    assert result.is_error and not dispatch.calls
    assert "SyntaxError:" in text
    assert "backticks" in text


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_documented_sandbox_modules_match_the_installed_monty(type_check: bool) -> None:
    """Run every advertised import and check the stated Python version."""
    from pydantic_monty import AsyncMonty, MontyRuntimeError, MontyTypingError

    from fast_agent.ptc.stubs import SANDBOX_MODULES

    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    instructions = runtime.model_tools([])[0].description or ""
    listed = instructions.split("- Sandbox imports: ", 1)[1].split(". Partial APIs", 1)[0]
    available = listed.split(", ")
    assert {"os.path", "io", "difflib", "string", "shlex"} <= set(available)
    assert {name.split(".")[0] for name in available} == SANDBOX_MODULES

    async with AsyncMonty(min_processes=1, max_processes=1) as pool:
        async with pool.checkout(type_check=type_check) as session:
            version = await session.feed_run(
                "import " + ", ".join(available) + "\nsys.version.split('.')[0:2]"
            )
            assert f"Python {'.'.join(version)} interpreter" in instructions
        for module in ("struct", "glob", "subprocess"):
            async with pool.checkout(type_check=type_check) as session:
                with pytest.raises((MontyTypingError, MontyRuntimeError), match=module):
                    await session.feed_run(f"import {module}")
        async with pool.checkout(script_name="fnmatch_probe.py") as session:
            matches = await session.feed_run(
                "import fnmatch\n"
                '(fnmatch.filter(["agent.py", "README.md", "AGENT.PY"], "*.py"), '
                'fnmatch.fnmatchcase("AGENT.PY", "*.py"), '
                'fnmatch.fnmatchcase("AGENT.PY", "*.PY"))'
            )

    assert matches == (["agent.py"], False, True)


@pytest.mark.asyncio
async def test_call_ledger_snapshots_nested_arguments_before_dispatch() -> None:
    arguments = {"payload": {"values": ["original"], "optional": None}}

    async def dispatch(name: str, args: dict[str, Any], call_id: str) -> CallToolResult:
        args["payload"]["values"].append("mutated")
        return CallToolResult(content=[])

    stats = _ExecutionStats()
    calls = _NestedCalls(dispatch, stats, call_prefix="snapshot-")
    await calls.call("write", arguments)

    assert arguments["payload"]["values"] == ["original", "mutated"]
    assert stats.calls[0]["arguments"] == {"payload": {"values": ["original"], "optional": None}}
    assert json.loads(json.dumps(stats.calls)) == stats.calls


@pytest.mark.asyncio
@pytest.mark.parametrize("value", [b"binary", {"set"}, float("nan")])
async def test_unserializable_arguments_do_not_block_dispatch(value: object) -> None:
    dispatch = RecordingDispatcher()

    async def accept(name: str, args: dict[str, Any], call_id: str) -> CallToolResult:
        # The dispatcher accepts non-JSON Python values; audit capture must not reject them.
        dispatch.calls.append((name, args))
        return CallToolResult(content=[])

    stats = _ExecutionStats()
    await _NestedCalls(accept, stats, call_prefix="non-json-").call("accept", {"value": value})

    assert dispatch.calls == [("accept", {"value": value})]
    [record] = json.loads(json.dumps(stats.calls, allow_nan=False))
    assert record["arguments"] is None
    assert record["arguments_error"] == "not_json_serializable"
    assert record["status"] == "completed"
    assert record["is_error"] is False


@pytest.mark.asyncio
async def test_unsupported_settled_error_can_be_converted_without_replay(runtime) -> None:
    calls = []

    async def dispatch(name: str, args: dict[str, Any], call_id: str) -> CallToolResult:
        calls.append(args["customer_id"])
        if args["customer_id"] == "b":
            raise ValueError("transport failed")
        return CallToolResult(content=[TextContent(type="text", text="ok")])

    code = """
rows = await asyncio.gather(*[settle(orders__get_orders(customer_id=i)) for i in ["a", "b"]])
try:
    await store("batch", rows)
except TypeError as exc:
    print(str(exc))
    await store("batch", [str(x) if isinstance(x, Exception) else x for x in rows])
await load("batch")
"""
    result = await runtime.execute({"code": code}, dispatch)
    assert not result.is_error, _text(result)
    assert "convert it with str(exc)" in _text(result)
    assert _text(result).endswith('Result:\n["ok", "transport failed"]')
    assert sorted(calls) == ["a", "b"]


@pytest.mark.asyncio
async def test_dispatch_exception_is_in_call_ledger(runtime) -> None:
    async def dispatch(name: str, args: dict[str, Any], call_id: str) -> CallToolResult:
        raise ValueError("transport failed")

    result = await runtime.execute(
        {"code": "await orders__get_orders(customer_id='failed')"}, dispatch
    )

    assert result.is_error
    [record] = (result.meta or {})[FAST_AGENT_PTC_CALLS]
    assert record["arguments"] == {"customer_id": "failed"}
    assert record["status"] == "raised"
    assert record["is_error"] is True


@pytest.mark.asyncio
async def test_pending_and_cancelled_dispatch_do_not_claim_success() -> None:
    started = asyncio.Event()

    async def dispatch(name: str, args: dict[str, Any], call_id: str) -> CallToolResult:
        started.set()
        await asyncio.Event().wait()
        return CallToolResult(content=[])

    stats = _ExecutionStats()
    calls = _NestedCalls(dispatch, stats, call_prefix="cancel-")
    task = asyncio.create_task(calls.call("write", {"path": "pending"}))
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        [record] = stats.calls
        assert record["status"] == "in_flight"
        assert record["is_error"] is None
    finally:
        for pending in list(calls.tasks):
            pending.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert record["status"] == "cancelled"
    assert record["is_error"] is None


@pytest.mark.asyncio
async def test_preimported_stdlib_modules_work_without_import() -> None:
    async def noop(name: str, args: dict[str, Any], call_id: str) -> CallToolResult:
        return CallToolResult(content=[])

    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())
    runtime.model_tools([])
    try:
        result = await runtime.execute(
            {
                "code": (
                    "data = json.loads('{\"a\": [1, 2, 2]}')\n"
                    "c = collections.Counter(data['a'])\n"
                    "m = re.search(r'(\\d+)', 'v42')\n"
                    "print(c[2], m.group(1), math.ceil(1.2), len(list(itertools.islice(range(10), 3))), datetime.date(2026, 1, 1).year)"
                )
            },
            noop,
        )
    finally:
        await runtime.close()
    assert not result.is_error
    text = "\n".join(b.text for b in result.content if isinstance(b, TextContent))
    assert "2 42 2 3 2026" in text


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "guard, expected",
    [
        ("m = re.search('a', 'abc')\nassert m\nm.group()", "a"),
        ("m = re.search('z', 'abc')\nm.group() if m else 'none'", "none"),
    ],
)
async def test_guarded_regex_after_tool_call(runtime, guard, expected) -> None:
    dispatch = RecordingDispatcher()
    result = await runtime.execute({"code": f"await list_tool(from_='x')\n{guard}"}, dispatch)

    assert not result.is_error, _text(result)
    assert _text(result).endswith(f"Result:\n{expected}")
    assert dispatch.calls == [("list", {"from": "x"})]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "code, expected, calls",
    [
        ("x = await record()\nx.get('s').upper()", "ABC", [("record", {})]),
        ("x = await record()\nx.get('rows')[0]['k']", "ok", [("record", {})]),
        ("x = await record()\n[r['k'] for r in x.get('rows')]", '["ok"]', [("record", {})]),
        ("x = await record()\nx.get('n') + 1", "3", [("record", {})]),
        (
            "x = await record()\nawait orders__get_orders(customer_id=x.get('s'))",
            "done",
            [("record", {}), ("orders__get_orders", {"customer_id": "abc"})],
        ),
        (
            "x = await record()\nawait orders__get_orders(**{'customer_id': x.get('s')})",
            "done",
            [("record", {}), ("orders__get_orders", {"customer_id": "abc"})],
        ),
        (
            "x = await record()\nawait orders__get_orders(customer_id='c' if x else None)",
            "done",
            [("record", {}), ("orders__get_orders", {"customer_id": "c"})],
        ),
        ("(await label()).upper()", "ABC", [("label", {})]),
        ("(await label())[0]", "a", [("label", {})]),
    ],
    ids=[
        "optional_attr",
        "optional_sub",
        "optional_iter",
        "optional_op",
        "optional_arg",
        "optional_unpack",
        "optional_literal",
        "wrapped_attr",
        "wrapped_sub",
    ],
)
async def test_checked_dynamic_tool_results(runtime, code, expected, calls) -> None:
    wrapped = {
        "type": "object",
        "x-fastmcp-wrap-result": True,
        "properties": {"result": {"type": "string"}},
    }
    label = Tool(name="label", input_schema={"type": "object"}, output_schema=wrapped)
    runtime.model_tools([*TOOLS, _RECORD, label])
    seen: list[tuple[str, dict[str, Any]]] = []

    async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        seen.append((name, arguments))
        if name == "orders__get_orders":
            return CallToolResult(content=[TextContent(type="text", text="done")])
        record = {"s": "abc", "n": 2, "rows": [{"k": "ok"}]}
        payload = record if name == "record" else {"result": "abc"}
        return CallToolResult(content=[], structured_content=payload)

    result = await runtime.execute({"code": code}, dispatch)

    assert seen == calls, _text(result)
    assert not result.is_error, _text(result)
    assert _text(result).endswith(f"Result:\n{expected}")


@pytest.mark.asyncio
async def test_inferred_shape_type_check_false_positives_fall_through() -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())
    runtime.model_tools(
        [Tool(name="fetch", description="Fetch record.", input_schema={"type": "object"})]
    )

    async def dispatch(name: str, args: dict[str, Any], call_id: str) -> CallToolResult:
        return CallToolResult(content=[TextContent(type="text", text='{"items": [{"k": "ok"}]}')])

    try:
        result = await runtime.execute(
            {
                "code": (
                    "res = await fetch()\n"
                    "rows = res.get('items', []) if isinstance(res, dict) else []\n"
                    "print([r['k'] for r in rows])"
                )
            },
            dispatch,
        )
    finally:
        await runtime.close()
    assert not result.is_error
    text = "\n".join(b.text for b in result.content if isinstance(b, TextContent))
    assert "['ok']" in text


@pytest.mark.asyncio
async def test_importing_tool_source_gives_targeted_hint() -> None:
    async def noop(name: str, args: dict[str, Any], call_id: str) -> CallToolResult:
        return CallToolResult(content=[])

    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())
    runtime.search_forced = True
    runtime.model_tools(
        [
            Tool(
                name="huggingface__hf_whoami",
                description="Who am I.",
                input_schema={"type": "object"},
            )
        ]
    )
    try:
        result = await runtime.execute({"code": "import huggingface"}, noop)
    finally:
        await runtime.close()
    assert result.is_error
    text = "\n".join(b.text for b in result.content if isinstance(b, TextContent))
    assert "`huggingface` is a tool source, not an importable module" in text
    assert 'await search_tools(server="huggingface")' in text


def test_only_false_positives_allows_inferred_union_and_operator_diagnostics() -> None:
    from fast_agent.ptc.runtime import _only_false_positives

    code = "x = d.get('n')\nprint(len(x), x > 0)\nawait f(q=x)\n"
    assert _only_false_positives(
        "ptc.py:2:7: error[invalid-argument-type] Argument to function `len` is incorrect: Expected `Sized`, found `Any | None`\n"
        "ptc.py:2:15: error[unsupported-operator] Operator `>` is not supported between objects of type `Any | int | None` and `Literal[0]`\n"
        "ptc.py:3:9: error[invalid-argument-type] Argument to function `f` is incorrect: Expected `str`, found `Unknown | str`",
        code,
    )
    # Concrete wrong-type arguments must still be rejected pre-execution.
    assert not _only_false_positives(
        "ptc.py:3:9: error[invalid-argument-type] Argument to function `f` is incorrect: Expected `int`, found `None`",
        code,
    )
    assert not _only_false_positives(
        'ptc.py:3:9: error[invalid-argument-type] Argument to function `f` is incorrect: Expected `Literal["a", "b"]`, found `Literal["c"]`',
        code,
    )


@pytest.mark.parametrize(
    "extra",
    [
        "ptc.py:2:1: error[unknown] error[not-iterable]",
        "ptc.py:2:1: error[missing-union-attribute] Attribute `upper` is not defined",
        "... more diagnostics omitted",
    ],
)
def test_unknown_or_incomplete_diagnostic_prevents_retry(extra: str) -> None:
    from fast_agent.ptc.runtime import _only_false_positives

    eligible = (
        "ptc.py:1:1: error[missing-union-attribute] Attribute `upper` is not defined "
        "on `None` in union `str | None`"
    )
    assert _only_false_positives(eligible, "x.upper()")
    assert not _only_false_positives(f"{eligible}\n{extra}", "x.upper()\ny.upper()")


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_gather_return_exceptions_and_semaphore_give_targeted_hints(type_check) -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(type_check=type_check))
    runtime.model_tools([Tool(name="ping", input_schema={"type": "object"})])
    dispatch = RecordingDispatcher()
    try:
        gather = await runtime.execute(
            {"code": "await asyncio.gather(ping(), return_exceptions=True)"},
            dispatch,
        )
        sem = await runtime.execute({"code": "asyncio.Semaphore(5)"}, dispatch)
    finally:
        await runtime.close()

    assert gather.is_error and "settle(...)" in _text(gather)
    assert sem.is_error and "batching calls into chunks" in _text(sem)
    if type_check:
        assert "NOT executed" in _text(gather)
        assert dispatch.calls == []
    else:
        assert dispatch.calls == [("ping", {})]


@pytest.mark.asyncio
async def test_return_exceptions_on_an_unrelated_function_does_not_suggest_settle(runtime) -> None:
    dispatch = RecordingDispatcher()
    result = await runtime.execute({"code": "await list_tool(return_exceptions=True)"}, dispatch)
    assert result.is_error and "NOT executed" in _text(result)
    assert "settle" not in _text(result)
    assert dispatch.calls == []


@pytest.mark.asyncio
async def test_nested_ptc_calls_record_start_offset_and_timing_ms(runtime) -> None:
    async def dispatch(name: str, args: dict[str, Any], call_id: str) -> CallToolResult:
        if args.get("customer_id") == "slow":
            await asyncio.sleep(0.03)
        if args.get("customer_id") == "boom":
            await asyncio.sleep(0.01)
            raise RuntimeError("boom")
        return CallToolResult(content=[TextContent(type="text", text="ok")])

    result = await runtime.execute(
        {
            "code": (
                "await orders__get_orders(customer_id='slow')\n"
                "await orders__get_orders(customer_id='fast')\n"
            )
        },
        dispatch,
    )
    assert not result.is_error
    records = (result.meta or {})[FAST_AGENT_PTC_CALLS]
    assert len(records) == 2
    first, second = records
    assert isinstance(first["start_offset_ms"], float) and first["start_offset_ms"] >= 0.0
    assert isinstance(first["timing_ms"], float) and first["timing_ms"] >= 20.0
    assert isinstance(second["start_offset_ms"], float)
    assert second["start_offset_ms"] >= first["start_offset_ms"] + 20.0
    assert isinstance(second["timing_ms"], float) and second["timing_ms"] >= 0.0

    err_result = await runtime.execute(
        {"code": "await orders__get_orders(customer_id='boom')"},
        dispatch,
    )
    assert err_result.is_error
    [err_record] = (err_result.meta or {})[FAST_AGENT_PTC_CALLS]
    assert err_record["status"] == "raised"
    assert isinstance(err_record["timing_ms"], float) and err_record["timing_ms"] >= 5.0


@pytest.mark.asyncio
async def test_exclusive_creation_hint_requires_builtin_editor(runtime) -> None:
    user_tool = Tool(name="edit_file", input_schema={"type": "object"})
    for tools in ([], [user_tool]):
        sandbox = runtime.model_tools(tools, file_write=True)[0]
        assert "create-if-absent" not in (sandbox.description or "")
        result = await runtime.execute({"code": "open('file.txt', 'x')"}, RecordingDispatcher())
        assert result.is_error
        assert "exclusive creation mode is not supported" in _text(result)
        assert "edit_file" not in _text(result)
        assert "os.path.exists" not in _text(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
@pytest.mark.parametrize(
    ("code", "expected"),
    [
        (
            """def nums():
    yield 1
    yield from [2, 3]

xs = list(nums())
del xs[1]
print(xs)""",
            "[1, 3]",
        ),
        (
            """class Base:
    def value(self):
        return 10

class Child(Base):
    @classmethod
    def create(cls):
        return cls()

    @staticmethod
    def double(x):
        return x * 2

    @property
    def result(self):
        return self.double(super().value())

print(Child.create().result)""",
            "20",
        ),
        ("print(next(csv.reader(['\"a,b\",c']))[0])", "a,b"),
        ("print(re.sub(b'a+', b'X', b'a baaa').decode())", "X bX"),
        (r"print(b'caf\xe9'.decode('latin1'))", "café"),
        ("import io\nprint(io.StringIO('abc').read(2), io.BytesIO(b'123').read(2))", "ab b'12'"),
        ("import heapq, string\nprint(heapq.nlargest(2, string.ascii_lowercase))", "['z', 'y']"),
        ("import difflib\nprint(difflib.SequenceMatcher(None, 'abcd', 'abxy').ratio())", "0.5"),
        ("print('abc'.translate(str.maketrans('ab', 'ba')))", "bac"),
        ("print((258).to_bytes(2, 'big').hex())", "0102"),
    ],
)
async def test_sandbox_python_features(type_check: bool, code: str, expected: str) -> None:
    rt = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(type_check=type_check))
    rt.model_tools([])
    try:
        result = await rt.execute({"code": code}, RecordingDispatcher())
        assert not result.is_error, _text(result)
        assert _text(result).endswith(f"Output:\n{expected}")
    finally:
        await rt.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
@pytest.mark.parametrize("with_shell", [True, False])
async def test_sandbox_error_hints_match_available_tools(
    type_check: bool, with_shell: bool
) -> None:
    from fast_agent.tools.shell_tool_definitions import build_ptc_shell_tool

    shell = programmatic_shell_tool(build_ptc_shell_tool(shell_name="bash"))
    rt = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(type_check=type_check))
    rt.model_tools([shell] if with_shell else [], file_read=True)
    dispatcher = RecordingDispatcher()

    async def hint_for(code: str) -> str:
        result = await rt.execute({"code": code}, dispatcher)
        assert result.is_error, code
        _, marker, guidance = _text(result).partition("Hint:")
        assert marker, _text(result)
        if not with_shell:
            assert "shell(" not in guidance
        return guidance

    try:
        # A pre-bound shell needs no subprocess import, even with file access enabled.
        code = "import subprocess, textwrap"
        if with_shell:
            code += '\nawait shell(command="true")'
        guidance = await hint_for(code)
        assert "Remove the `subprocess` import" in guidance
        assert ("await shell(command=...)" in guidance) == with_shell
        assert "open()" not in guidance

        for code in ("os.system('true')", "from os import system"):
            guidance = await hint_for(code)
            assert ("await shell(command=...)" in guidance) == with_shell
            assert "open()" not in guidance
        assert ("pathlib.Path" in await hint_for("import shutil")) is (os.name == "posix")
        assert not dispatcher.calls

        for code, hint in [
            ("import struct", "the sandbox's Python lacks this"),
            ("b'abc'.decode('missing-codec')", "Check the encoding name"),
            ("async def f(xs):\n    async for x in xs:\n        pass", "async for loops"),
            ("try:\n    pass\nexcept* ValueError:\n    pass", "exception groups"),
            ("class Sub(list):\n    pass", "inheriting from user-defined classes"),
            ("class Sub(Exception):\n    pass", "inheriting from user-defined classes"),
        ]:
            guidance = await hint_for(code)
            assert hint in guidance, (code, guidance)
            if with_shell:
                assert 'await shell(command="python3 script.py")' in guidance

        # These limits have sandbox-specific guidance, not a system Python fallback.
        for code, hint in [
            ("async def f(xs):\n    async with xs:\n        pass", "batching calls"),
            ("pathlib.Path.home()", 'os.path.expanduser("~")'),
            ("open('file.txt', 'x')", '`open(..., "x")` is not supported'),
        ]:
            guidance = await hint_for(code)
            assert hint in guidance, (code, guidance)
            assert "shell(" not in guidance
    finally:
        await rt.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_hint_respects_write_only_access_and_direct_shell(type_check: bool) -> None:
    from fast_agent.tools.shell_tool_definitions import build_ptc_shell_tool

    shell = programmatic_shell_tool(build_ptc_shell_tool(shell_name="bash"))
    rt = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(type_check=type_check, direct_tools=[shell.name])
    )
    try:
        rt.model_tools([], file_write=True)
        result = await rt.execute({"code": "import glob"}, RecordingDispatcher())
        assert result.is_error and ("write-only" in _text(result)) is (os.name == "posix")
        assert "Path.glob" not in _text(result)

        rt.model_tools([shell])
        for code in ("import subprocess", "os.system('true')"):
            result = await rt.execute({"code": code}, RecordingDispatcher())
            assert result.is_error and f"`{shell.name}` tool" in _text(result)
            assert f"await {shell.name}(" not in _text(result)
    finally:
        await rt.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_sandbox_rejects_unsupported_file_options(type_check: bool) -> None:
    rt = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(type_check=type_check))
    rt.model_tools([], file_read=True)
    try:
        for code, error in [
            ("open('f', 'r+')", "update modes"),
            ("pathlib.Path('f').read_text(encoding='utf-8')", "takes no keyword arguments"),
            ("pathlib.Path('f').write_text('x', encoding='utf-8')", "takes no keyword arguments"),
        ]:
            result = await rt.execute({"code": code}, RecordingDispatcher())
            assert result.is_error and error in _text(result), (code, _text(result))
    finally:
        await rt.close()


@pytest.mark.asyncio
async def test_ptc_background_true_processes_are_not_flagged_as_incomplete_foreground_work() -> (
    None
):
    from fast_agent.constants import FAST_AGENT_PTC_VALUE, FAST_AGENT_SHELL_PROCESS_METADATA

    class _BgDispatcher:
        async def __call__(
            self, name: str, arguments: dict[str, Any], call_id: str | None = None
        ) -> CallToolResult:
            del name, call_id
            is_bg = bool(arguments.get("background"))
            return CallToolResult(
                content=[TextContent(type="text", text="started")],
                meta={
                    FAST_AGENT_PTC_VALUE: {
                        "stdout": "",
                        "stderr": "",
                        "exit_code": None,
                        "status": "running",
                        "process_id": "process-bg" if is_bg else "process-fg",
                        "truncated": False,
                    },
                    FAST_AGENT_SHELL_PROCESS_METADATA: {
                        "process_id": "process-bg" if is_bg else "process-fg",
                        "lifecycle": "persistent" if is_bg else "session",
                        "process_status": "running",
                    },
                },
            )

    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    runtime.model_tools(
        [
            Tool(
                name="shell",
                description="Run shell",
                input_schema={
                    "type": "object",
                    "properties": {
                        "command": {"type": "string"},
                        "background": {"type": "boolean"},
                    },
                },
            )
        ]
    )
    try:
        bg_only = await runtime.execute(
            {
                "code": "r = await shell(command='qemu-system-x86_64 -daemonize', background=True)\nprint(r['status'])"
            },
            _BgDispatcher(),
        )
        bg_text = _text(bg_only)
        assert not bg_only.is_error
        assert "returned while still running" not in bg_text
    finally:
        await runtime.close()
