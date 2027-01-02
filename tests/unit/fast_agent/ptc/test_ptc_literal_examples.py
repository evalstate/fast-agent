"""The example is an actual sandbox input. Check the bytes reaching an inert tool."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import CallToolResult, Tool
from pydantic import ValidationError

from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.ptc import ProgrammaticToolRuntime
from fast_agent.tools.filesystem_tool_definitions import build_write_text_file_tool
from fast_agent.tools.shell_program_value import programmatic_shell_tool, with_program_value
from fast_agent.tools.shell_tool_definitions import build_ptc_shell_tool
from fast_agent.tools.tool_sources import SHELL_TOOL_SOURCE, set_tool_source

if TYPE_CHECKING:
    from fast_agent.ptc import PtcToolFormat
    from fast_agent.ptc.output import PtcOutputGuidance

pytest.importorskip("pydantic_monty")


def _shell(name: str = "bash") -> Tool:
    tool = programmatic_shell_tool(build_ptc_shell_tool(shell_name=name))
    return set_tool_source(tool, SHELL_TOOL_SOURCE)


def _writer() -> Tool:
    return set_tool_source(build_write_text_file_tool(), SHELL_TOOL_SOURCE)


def test_experiment_is_opt_in_and_does_not_enable_ptc(monkeypatch: pytest.MonkeyPatch) -> None:
    assert ProgrammaticToolCallingSettings().literal_example == "file"
    monkeypatch.setenv("PTC__LITERAL_EXAMPLE", "shell")
    settings = Settings().ptc
    assert settings.literal_example == "shell"
    assert settings.enabled is None and settings.tool_format == "auto"
    monkeypatch.setenv("PTC__LITERAL_EXAMPLE", "typo")
    with pytest.raises(ValidationError, match="literal_example"):
        Settings()


@pytest.mark.asyncio
@pytest.mark.parametrize("fmt", ["json", "freeform"])
@pytest.mark.parametrize("guidance", ["helpers", "off"])
@pytest.mark.parametrize("mode", ["shell", "multiline"])
async def test_multiline_command_is_one_argument(
    fmt: PtcToolFormat, guidance: PtcOutputGuidance, mode: str
) -> None:
    settings = ProgrammaticToolCallingSettings.model_validate({"literal_example": mode})
    runtime = ProgrammaticToolRuntime(settings)
    calls = []

    async def sink(name: str, args: dict[str, Any], call_id: str) -> CallToolResult:
        calls.append((name, args))
        return with_program_value(
            CallToolResult(content=[]),
            {
                "status": "completed",
                "stdout": "",
                "stderr": "",
                "exit_code": 0,
                "process_id": None,
                "truncated": False,
            },
        )

    try:
        tool = runtime.model_tools(
            [_shell(), _writer()], tool_format=fmt, output_guidance=guidance
        )[0]
        desc = tool.description or ""
        assert ("EVERY multiline" in desc) is (mode == "multiline")
        if fmt == "json":
            assert "# %% literal:" not in desc
            args = json.loads(
                next(line for line in desc.splitlines() if line.startswith('{"code":'))
            )
        else:
            assert "literals['src']" in desc
            lines = desc.splitlines(keepends=True)
            start = next(i for i, line in enumerate(lines) if line.startswith("print("))
            args = {"input": "".join(lines[start : start + 4])}
        result = await runtime.execute(args, sink)
        assert not result.is_error, result
        assert calls == [
            (
                "shell",
                {"command": "printf '%s\\n' \"first line\"\nprintf '%s\\n' 'C:\\tmp\\demo'\n"},
            )
        ]
        runtime.mark_description_sent()
        removed = runtime.model_tools([_writer()], tool_format=fmt, output_guidance=guidance)[0]
        assert "printf" not in (removed.description or "")
        assert "await write_text_file(" in (removed.description or "")
    finally:
        await runtime.close()


def test_prompt_control_and_shell_example_differ_only_in_the_example() -> None:
    control = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings())
    treatment = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(literal_example="shell"))
    tools = [_shell(), _writer()]
    a = control.model_tools(tools)[0]
    b = treatment.model_tools(tools)[0]
    assert a.input_schema == b.input_schema and a.meta == b.meta
    pairs = zip((a.description or "").splitlines(), (b.description or "").splitlines(), strict=True)
    (changed,) = [(old, new) for old, new in pairs if old != new]
    assert "write_text_file(" in json.loads(changed[0])["code"]
    assert "shell(" in json.loads(changed[1])["code"]


def test_no_shell_example_for_unavailable_or_non_shell_routes() -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(literal_example="shell"))
    fake = Tool(name="shell", input_schema={"type": "object"})
    for tools in ([], [fake], [_shell("pwsh")]):
        desc = runtime.model_tools(tools)[0].description or ""
        assert "printf" not in desc
    disabled = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(literal_example="multiline", literal_blocks="off")
    )
    desc = disabled.model_tools([_shell()])[0].description or ""
    assert "printf" not in desc and "literals[" not in desc


@pytest.mark.asyncio
async def test_json_edit_example_dispatches_two_named_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from fast_agent.tools.edit_file_tool import build_edit_file_tool

    monkeypatch.setenv("PTC__LITERAL_EXAMPLE", "multiline_edit")
    monkeypatch.setenv("PTC__LITERAL_BLOCKS", "on")
    runtime = ProgrammaticToolRuntime(Settings().ptc)
    calls = []

    async def sink(name: str, args: dict[str, Any], call_id: str) -> CallToolResult:
        calls.append((name, args))
        return CallToolResult(content=[])

    try:
        editor = set_tool_source(build_edit_file_tool(), SHELL_TOOL_SOURCE)
        tools = [_shell(), _writer(), editor]
        desc = runtime.model_tools(tools, tool_format="json")[0].description or ""
        shell, edit = [
            json.loads(line) for line in desc.splitlines() if line.startswith('{"code":')
        ]
        assert "await shell(" in shell["code"]
        result = await runtime.execute(edit, sink)
        assert not result.is_error
        assert calls == [
            (
                "edit_file",
                {
                    "path": "/app/site.ini",
                    "old_string": "[site]\nport=8000",
                    "new_string": "[site]\nport=8080",
                },
            )
        ]
        runtime.mark_description_sent()
        for fmt, available in (("json", tools[:-1]), ("freeform", tools)):
            other = runtime.model_tools(available, tool_format=fmt)[0]
            assert "Edit example arguments:" not in (other.description or "")
    finally:
        await runtime.close()
