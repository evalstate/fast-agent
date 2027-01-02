"""Shell output guidance and the sandbox helpers it describes, run in the real Monty sandbox."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
from typing import TYPE_CHECKING, Any, cast

import pytest
import pytest_asyncio
from mcp_types import (
    CallToolRequest,
    CallToolRequestParams,
    CallToolResult,
    ListToolsResult,
    TextContent,
    Tool,
)
from pydantic import ValidationError

from fast_agent.agents.agent_types import AgentConfig
from fast_agent.agents.mcp_agent import McpAgent
from fast_agent.config import (
    ProgrammaticToolCallingSettings,
    Settings,
    ShellSettings,
    ShellToolProfile,
)
from fast_agent.constants import DEFAULT_PTC_OUTPUT_BYTE_LIMIT, DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT
from fast_agent.context import Context
from fast_agent.mcp.tool_result_truncation import bound_tool_result_for_llm
from fast_agent.ptc import PTC_TOOL_NAME
from fast_agent.ptc.runtime import ProgrammaticToolRuntime
from fast_agent.tools.shell_runtime import ShellRuntime
from fast_agent.types import PromptMessageExtended
from fast_agent.utils.tool_names import is_shell_command_tool_name

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

    from fast_agent.ptc.output import PtcOutputGuidance
    from fast_agent.ptc.runtime import PtcToolFormat
    from fast_agent.ptc.stubs import PtcFunction

pytest.importorskip("pydantic_monty")

PRINT_MARKER = "print(r['stderr'][-3000:], r['stdout'][-3000:])"
HELPERS_MARKER = "`print(show(r))` previews"


def _text(result: CallToolResult) -> str:
    return "\n".join(block.text for block in result.content if isinstance(block, TextContent))


def _shell(
    tmp_path: Path, profile: ShellToolProfile = "minimal_process", **kwargs: Any
) -> ShellRuntime:
    return ShellRuntime(
        activation_reason="test",
        logger=logging.getLogger(__name__),
        model_shell_tool_name="shell",
        config=Settings(shell_execution=ShellSettings(tool_profile=profile, show_bash=False)),
        working_directory=tmp_path,
        **kwargs,
    )


def _shell_function(runtime: ProgrammaticToolRuntime) -> PtcFunction:
    return next(
        function
        for function in runtime.functions.values()
        if is_shell_command_tool_name(function.tool_name)
    )


def _description(runtime: ProgrammaticToolRuntime, tools: list[Tool], **kwargs: Any) -> str:
    description = runtime.model_tools(tools, **kwargs)[0].description
    assert description is not None
    return description


async def _no_tools(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
    raise AssertionError(f"Unexpected tool call: {name}")


@pytest.mark.parametrize("guidance", ["auto", "off", "print", "helpers"])
def test_output_guidance_setting(guidance: str) -> None:
    assert ProgrammaticToolCallingSettings().output_guidance == "auto"
    settings = Settings.model_validate({"ptc": {"output_guidance": guidance}})
    assert settings.ptc.output_guidance == guidance
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from fast_agent.config import Settings; print(Settings().ptc.output_guidance)",
        ],
        env={**os.environ, "PTC__OUTPUT_GUIDANCE": guidance},
        capture_output=True,
        text=True,
        check=True,
    )
    assert result.stdout.strip() == guidance
    with pytest.raises(ValidationError):
        ProgrammaticToolCallingSettings.model_validate({"output_guidance": "unknown"})


@pytest.mark.parametrize(
    ("setting", "model_default", "expected"),
    [
        ("auto", None, "helpers"),
        ("auto", "print", "print"),
        ("auto", "helpers", "helpers"),
        ("off", "helpers", "off"),
        ("helpers", None, "helpers"),
        ("print", "helpers", "print"),
    ],
)
def test_output_guidance_resolution(
    setting: Any, model_default: PtcOutputGuidance | None, expected: str
) -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(output_guidance=setting))
    assert runtime.resolve_output_guidance(model_default) == expected


@pytest.mark.parametrize("profile", ["minimal_process", "luna_exec", "native"])
@pytest.mark.parametrize("guidance", ["print", "helpers"])
@pytest.mark.parametrize("tool_format", ["json", "freeform"])
def test_shell_and_helper_guidance_follow_capabilities(
    tmp_path: Path,
    profile: ShellToolProfile,
    guidance: PtcOutputGuidance,
    tool_format: PtcToolFormat,
) -> None:
    tools = _shell(tmp_path, profile).tools
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())
    off = _description(
        runtime, tools, tool_format=tool_format, output_guidance="off", result_byte_limit=33_000
    )
    on = _description(
        runtime, tools, tool_format=tool_format, output_guidance=guidance, result_byte_limit=33_000
    )
    shell = _shell_function(runtime)
    note = on[on.index("- Shell:") :].partition("\n- ")[0]
    helpers = on.split("Predefined helpers:")[1].split("Available functions:")[0]
    assert "- Shell:" not in off and "show(r)" not in off
    assert (PRINT_MARKER in helpers) is (guidance == "print")
    assert (HELPERS_MARKER in helpers) is (guidance == "helpers")
    assert "await settle(" in helpers and "slice_file(" not in helpers
    assert f"`r = {shell.example_call()}`" in note
    assert on.count("about 33 KB") == 1
    assert "print(show(r))" in helpers
    assert "r['truncated']" in note and "1M" in note
    assert "pattern='error|fail'" in helpers and "{label: r}" in helpers
    assert "recheck status" in note and "'running'" in note
    assert "stdout" in helpers and "stderr" in helpers
    assert 'await store("r", r)' in note
    if profile == "native":
        assert "r = await poll_process(process_id=r['process_id']); print(show(r))" in note
        assert "read_output" not in note
    else:
        assert (
            "r = await process(action='wait', process_id=r['process_id']); print(show(r))" in note
        )
        assert "process(action='read_output', process_id=..., query='error')" in note
        assert "retained output" in note


def test_guidance_needs_a_local_shell_in_code(tmp_path: Path) -> None:
    lookup = Tool(name="lookup", input_schema={"type": "object"})
    mcp_bash = Tool(
        name="server__bash",
        input_schema={"type": "object", "properties": {"command": {"type": "string"}}},
    )
    direct = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(direct_tools=["shell"]))
    for runtime, tools in [
        (ProgrammaticToolRuntime(ProgrammaticToolCallingSettings()), [lookup, mcp_bash]),
        (direct, _shell(tmp_path, "luna_exec").tools),
    ]:
        guided = _description(runtime, tools, output_guidance="helpers")
        assert guided == _description(runtime, tools, output_guidance="off")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("model", "settings", "marker"),
    [
        ("gpt-6-astra", {}, HELPERS_MARKER),
        ("gpt-5.6", {}, HELPERS_MARKER),
        ("claude-sonnet-4-6", {}, HELPERS_MARKER),
        ("gpt-6-astra", {"output_guidance": "print"}, PRINT_MARKER),
        ("gpt-5.6", {"output_guidance": "off"}, None),
    ],
)
async def test_agent_guidance_follows_model_default_and_setting(
    model: str, settings: dict[str, Any], marker: str | None
) -> None:
    agent = McpAgent(
        AgentConfig(name="ptc-output", servers=[], shell=True),
        context=Context(
            config=Settings(
                default_model=model,
                ptc=ProgrammaticToolCallingSettings(enabled=True, **settings),
                shell_execution=ShellSettings(show_bash=False),
            )
        ),
    )
    try:
        tools = (await agent.list_tools()).tools
        description = next(tool for tool in tools if tool.name == PTC_TOOL_NAME).description or ""
        for candidate in (PRINT_MARKER, HELPERS_MARKER):
            assert (candidate in description) is (candidate == marker)
    finally:
        await agent.shutdown()


@pytest_asyncio.fixture
async def helpers(tmp_path: Path) -> AsyncIterator[ProgrammaticToolRuntime]:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())
    runtime.model_tools(_shell(tmp_path).tools, output_guidance="print")
    try:
        yield runtime
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        (
            (
                "show({'stdout': 'a\\nb\\nc\\n', 'stderr': 'warn\\nbad\\n', "
                "'exit_code': 1, 'status': 'failed', 'process_id': 'p1'}, n=1)"
            ),
            (
                "exit_code=1 status=failed process_id=p1\n--- stderr\nwarn\nbad\n--- stdout\n"
                "a\n[... 1 of 3 lines omitted; print the stream or use show(r, pattern=...) to see them ...]\nc"
            ),
        ),
        (
            (
                "show({'stdout': 'a\\nb\\nc\\n', 'stderr': 'warn\\n', "
                "'exit_code': 1, 'status': 'failed'}, n=0)"
            ),
            (
                "exit_code=1 status=failed\n--- stderr\n"
                "[... 1 of 1 lines omitted; print the stream or use show(r, pattern=...) to see them ...]\n"
                "--- stdout\n"
                "[... 3 of 3 lines omitted; print the stream or use show(r, pattern=...) to see them ...]"
            ),
        ),
        (
            "show({'stdout': 'a\\nb\\nc\\n', 'exit_code': 0, 'status': 'completed'}, n=-2)",
            (
                "exit_code=0 status=completed\n--- stdout\n"
                "[... 3 of 3 lines omitted; print the stream or use show(r, pattern=...) to see them ...]"
            ),
        ),
        (
            "show({'stdout': '', 'exit_code': 0, 'status': 'completed'}, n=0)",
            "exit_code=0 status=completed\n--- stdout\n",
        ),
        (
            (
                "show({'stdout': 'ok\\nERROR bad\\n', 'stderr': '', "
                "'exit_code': None, 'status': 'running', 'process_id': 'p2'}, pattern='error')"
            ),
            "status=running process_id=p2\n--- stdout\n2: ERROR bad",
        ),
        (
            "show({'stdout': '', 'exit_code': 0, 'status': 'completed', 'process_id': None})",
            "exit_code=0 status=completed\n--- stdout\n",
        ),
        (
            (
                "show([{'stdout': 'a\\nb\\nc\\n', 'exit_code': 0, 'status': 'completed'}, "
                "RuntimeError('boom')], n=1)"
            ),
            (
                "=== [0] ===\nexit_code=0 status=completed\n--- stdout\n"
                "a\n[... 1 of 3 lines omitted; print the stream or use show(r, pattern=...) to see them ...]\nc\n"
                "=== [1] ===\nRuntimeError: boom"
            ),
        ),
        (
            (
                "show({'first': {'stdout': 'ok\\nERR one\\n', 'exit_code': 0, 'status': 'completed'}, "
                "'second': {'stdout': 'ERR two\\n', 'exit_code': 1, 'status': 'failed'}}, pattern='err')"
            ),
            (
                "=== first ===\nexit_code=0 status=completed\n--- stdout\n2: ERR one\n"
                "=== second ===\nexit_code=1 status=failed\n--- stdout\n1: ERR two"
            ),
        ),
        (
            "show((({'stdout': 'hi', 'exit_code': 0, 'status': 'completed'}),))",
            "=== [0] ===\nexit_code=0 status=completed\n--- stdout\nhi",
        ),
        (
            "show([])",
            "",
        ),
    ],
)
async def test_helpers_in_monty(
    helpers: ProgrammaticToolRuntime, expression: str, expected: str
) -> None:
    result = await helpers.execute(
        {"code": f"print('BEGIN'); print({expression}); print('END')"}, _no_tools
    )
    assert not result.is_error, _text(result)
    assert _text(result).endswith(f"Output:\nBEGIN\n{expected}\nEND")


@pytest.mark.asyncio
async def test_helpers_are_only_defined_with_guidance(tmp_path: Path) -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())
    runtime.model_tools(_shell(tmp_path).tools, output_guidance="off")
    try:
        result = await runtime.execute({"code": "print(show({}))"}, _no_tools)
        assert result.is_error
        assert "Type check failed" in _text(result)
    finally:
        await runtime.close()


@pytest.mark.asyncio
async def test_helper_names_win_over_tools(tmp_path: Path) -> None:
    tools = [
        *_shell(tmp_path).tools,
        Tool(name="show", input_schema={"type": "object"}),
        Tool(name="grep", input_schema={"type": "object"}),
    ]
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())

    async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        return CallToolResult(content=[TextContent(type="text", text=name)])

    try:
        runtime.model_tools(tools, output_guidance="off")
        assert {f.python_name for f in runtime.functions.values()} >= {"show", "grep"}
        runtime.model_tools(tools, output_guidance="helpers")
        show_fn = next(f for f in runtime.functions.values() if f.tool_name == "show")
        grep_fn = next(f for f in runtime.functions.values() if f.tool_name == "grep")
        assert show_fn.python_name == "show_tool"
        assert grep_fn.python_name == "grep"
        result = await runtime.execute(
            {
                "code": (
                    "print(await show_tool())\n"
                    "print(await grep())\n"
                    "print(show({'stdout': 'ok', 'exit_code': 0, 'status': 'completed'}))"
                )
            },
            dispatch,
        )
        assert not result.is_error, _text(result)
        assert _text(result).endswith("show\ngrep\nexit_code=0 status=completed\n--- stdout\nok")
    finally:
        await runtime.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("profile", ["minimal_process", "luna_exec", "native"])
async def test_described_calls_run(tmp_path: Path, profile: ShellToolProfile) -> None:
    """The calls the guidance shows type-check and run against the real shell tools."""
    shell = _shell(tmp_path, profile)
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())
    runtime.model_tools(shell.tools, output_guidance="helpers")
    function = _shell_function(runtime)
    process = "poll_process" if profile == "native" else "process"
    wait = (
        "(process_id=r['process_id'])"
        if profile == "native"
        else ("(action='wait', process_id=r['process_id'])")
    )

    async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        return await shell.call_tool(name, arguments, call_id)

    try:
        result = await runtime.execute(
            {
                "code": f"r = await {function.python_name}(command='seq 1 500; echo boom >&2; exit 3')\n"
                "print(show(r, n=3))\n"
                f"print(show(r, pattern='^25$'))\n"
                f"cmds = ['echo alpha', 'echo beta']\n"
                f"rs = await asyncio.gather(*[{function.python_name}(command=c) for c in cmds])\n"
                "print(show(rs))\n"
                "print(show(dict(zip(cmds, rs))))\n"
                f"if r['status'] == 'running':\n    print(show(await {process}{wait}))"
            },
            dispatch,
        )
        text = _text(result)
        assert not result.is_error, text
        assert "exit_code=3 status=failed" in text
        assert "--- stderr\nboom" in text
        assert "498\n499\n500" in text
        assert "25: 25" in text
        assert "=== [0] ===" in text
        assert "=== echo beta ===" in text
    finally:
        await runtime.close()
        await shell.close()


@pytest.mark.asyncio
async def test_retained_output_can_be_read_back(tmp_path: Path) -> None:
    """Shell preview truncation retains output independently of the outer print limit."""
    shell = _shell(tmp_path, "luna_exec", output_byte_limit=1024)
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())
    runtime.model_tools(shell.tools, output_guidance="print")
    function = _shell_function(runtime)

    async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        return await shell.call_tool(name, arguments, call_id)

    async def retain() -> str | None:
        return None

    try:
        result = await runtime.execute(
            {
                "code": f'r = await {function.python_name}(command="seq 1 10000; '
                'echo error-middle; seq 1 10000")\n'
                "await store('pid', r['process_id'])\nprint(r['stdout'])"
            },
            dispatch,
        )
        assert not result.is_error, _text(result)
        preview = await bound_tool_result_for_llm(result, byte_limit=16_000, retain=retain)
        assert "error-middle" not in _text(preview)
        readback = await runtime.execute(
            {
                "code": "r = await process(action='read_output', process_id=await load('pid'), "
                "query='error-middle')\nprint(r['content'])"
            },
            dispatch,
        )
        assert not readback.is_error, _text(readback)
        assert "error-middle" in _text(readback)
        assert len(_text(readback)) < 200
    finally:
        await runtime.close()
        await shell.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("pattern", [None, "error|Traceback"])
async def test_show_preserves_capture_loss_and_searches_both_streams(
    helpers: ProgrammaticToolRuntime, pattern: str | None
) -> None:
    result = await helpers.execute(
        {
            "code": (
                "r = {'stdout': 'ERROR stdout detail\\n' + 'out noise\\n' * 50, "
                "'stderr': 'Traceback stderr detail\\n' + 'err noise\\n' * 50, "
                "'exit_code': 1, 'status': 'failed', 'process_id': 'p1', 'truncated': True}\n"
                f"print(show(r, n=2, pattern={pattern!r}))"
            )
        },
        _no_tools,
    )
    rendered = _text(result)
    assert not result.is_error, rendered
    assert "truncated=True" in rendered
    assert "exit_code=1 status=failed process_id=p1" in rendered
    if pattern is None:
        # Long streams keep their first line and tail around an explicit omission marker.
        assert "out noise" in rendered and "err noise" in rendered
        assert "--- stdout\nERROR stdout detail\n[... 48 of 51 lines omitted" in rendered
        assert "--- stderr\nTraceback stderr detail\n[... 48 of 51 lines omitted" in rendered
    else:
        assert "--- stderr\n1: Traceback stderr detail" in rendered
        assert "--- stdout\n1: ERROR stdout detail" in rendered
        assert "noise" not in rendered


@pytest.mark.asyncio
async def test_show_limits_numbered_matches_per_stream(helpers: ProgrammaticToolRuntime) -> None:
    result = await helpers.execute(
        {
            "code": (
                "r = {'stdout': 'skip\\n' + 'ERROR\\n' * 52, 'stderr': 'fail\\n' * 50}\n"
                "print(show(r, pattern='error|fail'))"
            )
        },
        _no_tools,
    )
    rendered = _text(result)
    assert not result.is_error, rendered
    assert "50: fail\n--- stdout\n2: ERROR" in rendered
    assert rendered.endswith("51: ERROR\n[2 more matches]")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("lines", "omitted"),
    [(80, None), (81, "[... 31 of 81 lines omitted"), (500, "[... 450 of 500")],
)
async def test_show_prints_short_output_in_full_and_marks_omissions(
    helpers: ProgrammaticToolRuntime, lines: int, omitted: str | None
) -> None:
    result = await helpers.execute(
        {"code": f"print(show({{'stdout': '\\n'.join(str(i) for i in range(1, {lines} + 1))}}))"},
        _no_tools,
    )
    rendered = _text(result)
    assert not result.is_error, rendered
    shown = [line for line in rendered.split("--- stdout\n", 1)[1].splitlines() if line.isdigit()]
    if omitted is None:
        assert shown == [str(i) for i in range(1, lines + 1)]
        assert "omitted" not in rendered
    else:
        assert omitted in rendered
        assert shown == [str(i) for i in [*range(1, 11), *range(lines - 39, lines + 1)]]


@pytest.mark.asyncio
async def test_store_recovers_short_output_that_show_omits(tmp_path: Path) -> None:
    shell = _shell(tmp_path)
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())
    runtime.model_tools(shell.tools, output_guidance="helpers")
    function = _shell_function(runtime)

    async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        return await shell.call_tool(name, arguments, call_id)

    try:
        summary = await runtime.execute(
            {
                "code": (
                    f"r = await {function.python_name}(command='seq 1 20; echo earlier-detail; seq 1 100')\n"
                    "await store('result', r)\nprint(show(r))"
                )
            },
            dispatch,
        )
        assert not summary.is_error, _text(summary)
        assert "earlier-detail" not in _text(summary)
        unavailable = await runtime.execute(
            {
                "code": (
                    "r = await load('result')\n"
                    "await process(action='read_output', process_id=r['process_id'])"
                )
            },
            dispatch,
        )
        assert unavailable.is_error
        assert "retained_output: unavailable" in _text(unavailable)
        recovered = await runtime.execute(
            {"code": "r = await load('result')\nprint(show(r, pattern='earlier'))"}, dispatch
        )
        assert not recovered.is_error, _text(recovered)
        assert _text(recovered).endswith("21: earlier-detail")
    finally:
        await runtime.close()
        await shell.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("ptc_limit", "expected_label"),
    [
        (None, f"about {round(DEFAULT_PTC_OUTPUT_BYTE_LIMIT / 1000)} KB"),
        (64_000, "about 64 KB"),
        (24_000, "about 24 KB"),
    ],
)
async def test_ptc_description_reflects_active_ptc_output_cap(
    ptc_limit: int | None, expected_label: str
) -> None:
    ptc_kwargs: dict[str, Any] = {"enabled": True}
    if ptc_limit is not None:
        ptc_kwargs["output_byte_limit"] = ptc_limit
    agent = McpAgent(
        AgentConfig(name="ptc-cap-desc", servers=[], shell=True),
        context=Context(
            config=Settings(
                default_model="gpt-6-astra",
                ptc=ProgrammaticToolCallingSettings(**ptc_kwargs),
                shell_execution=ShellSettings(
                    show_bash=False, output_byte_limit=DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT
                ),
            )
        ),
    )
    try:
        tools = (await agent.list_tools()).tools
        description = next(tool for tool in tools if tool.name == PTC_TOOL_NAME).description or ""
        assert expected_label in description
        if ptc_limit is not None:
            assert "about 16 KB" not in description
    finally:
        await agent.shutdown()


@pytest.mark.asyncio
async def test_ptc_exec_sandbox_uses_ptc_cap_while_non_ptc_keeps_16kb() -> None:
    payload_30k = "x" * 30_000
    payload_55k = "y" * 55_000

    # 1. PTC agent with explicit 48 KB cap: 30 KB passes through untouched; 55 KB is truncated at 48 KB.
    ptc_agent = McpAgent(
        AgentConfig(name="ptc-cap-run", servers=[], shell=True),
        context=Context(
            config=Settings(
                default_model="gpt-6-astra",
                ptc=ProgrammaticToolCallingSettings(enabled=True, output_byte_limit=48_000),
                shell_execution=ShellSettings(
                    show_bash=False,
                    output_byte_limit=DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT,
                    retain_truncated_output=False,
                ),
            )
        ),
    )
    try:
        await ptc_agent.list_tools()
        req_30k = PromptMessageExtended(
            role="assistant",
            content=[],
            tool_calls={
                "c1": CallToolRequest(
                    params=CallToolRequestParams(
                        name=PTC_TOOL_NAME,
                        arguments={"code": f"print({payload_30k!r})"},
                    )
                )
            },
        )
        res_30k = await ptc_agent.run_tools(req_30k)
        assert res_30k.tool_results is not None
        text_30k = _text(res_30k.tool_results["c1"])
        assert payload_30k in text_30k
        assert "Tool result truncated" not in text_30k

        req_55k = PromptMessageExtended(
            role="assistant",
            content=[],
            tool_calls={
                "c2": CallToolRequest(
                    params=CallToolRequestParams(
                        name=PTC_TOOL_NAME,
                        arguments={"code": f"print({payload_55k!r})"},
                    )
                )
            },
        )
        res_55k = await ptc_agent.run_tools(req_55k)
        assert res_55k.tool_results is not None
        text_55k = _text(res_55k.tool_results["c2"])
        assert "Tool result truncated" in text_55k
        assert len(text_55k.encode()) < len(payload_55k.encode())
    finally:
        await ptc_agent.shutdown()

    # 2. Explicit ptc.output_byte_limit override is respected.
    override_agent = McpAgent(
        AgentConfig(name="ptc-cap-override", servers=[], shell=True),
        context=Context(
            config=Settings(
                default_model="gpt-6-astra",
                ptc=ProgrammaticToolCallingSettings(enabled=True, output_byte_limit=20_000),
                shell_execution=ShellSettings(
                    show_bash=False,
                    output_byte_limit=DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT,
                    retain_truncated_output=False,
                ),
            )
        ),
    )
    try:
        await override_agent.list_tools()
        req_override = PromptMessageExtended(
            role="assistant",
            content=[],
            tool_calls={
                "c3": CallToolRequest(
                    params=CallToolRequestParams(
                        name=PTC_TOOL_NAME,
                        arguments={"code": f"print({payload_30k!r})"},
                    )
                )
            },
        )
        res_override = await override_agent.run_tools(req_override)
        assert res_override.tool_results is not None
        text_override = _text(res_override.tool_results["c3"])
        assert "Tool result truncated" in text_override
    finally:
        await override_agent.shutdown()

    # 3. Non-PTC MCP tool still truncates at 16 KB (DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT).
    direct_agent = McpAgent(
        AgentConfig(name="non-ptc-cap", servers=[]),
        context=Context(
            config=Settings(
                ptc=ProgrammaticToolCallingSettings(enabled=False),
                shell_execution=ShellSettings(
                    show_bash=False,
                    output_byte_limit=DEFAULT_TERMINAL_OUTPUT_BYTE_LIMIT,
                    retain_truncated_output=False,
                ),
            )
        ),
    )
    try:

        async def fake_list_tools() -> ListToolsResult:
            return ListToolsResult(tools=[Tool(name="demo__dump", input_schema={"type": "object"})])

        async def fake_call_tool(name: str, *args: object, **kwargs: object) -> CallToolResult:
            del name, args, kwargs
            return CallToolResult(content=[TextContent(type="text", text=payload_30k)])

        async def fake_app_config(server_name: str) -> None:
            del server_name

        direct_agent._aggregator.list_tools = cast("Any", fake_list_tools)
        direct_agent._aggregator.call_tool = cast("Any", fake_call_tool)
        direct_agent._aggregator.get_app_integration_config = cast("Any", fake_app_config)

        req_direct = PromptMessageExtended(
            role="assistant",
            content=[],
            tool_calls={
                "c4": CallToolRequest(params=CallToolRequestParams(name="demo__dump", arguments={}))
            },
        )
        res_direct = await direct_agent.run_tools(req_direct)
        assert res_direct.tool_results is not None
        text_direct = _text(res_direct.tool_results["c4"])
        assert "Tool result truncated" in text_direct
        assert f"of {len(payload_30k)} bytes" in text_direct
    finally:
        await direct_agent.shutdown()
