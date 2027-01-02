"""Only explicit arguments may carry call-local text into reusable helper code."""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from mcp_types import CallToolResult, TextContent, Tool

from fast_agent.config import ProgrammaticToolCallingSettings
from fast_agent.ptc import ProgrammaticToolRuntime

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator

pytest.importorskip("pydantic_monty")
pytestmark = pytest.mark.asyncio


@asynccontextmanager
async def _runtime(
    *tools: Tool, session: bool = True, literals: bool = True
) -> AsyncGenerator[ProgrammaticToolRuntime]:
    runtime = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(
            enabled=True,
            function_persistence="session" if session else "off",
            literal_blocks="on" if literals else "off",
        )
    )
    try:
        runtime.model_tools(tools)
        yield runtime
    finally:
        await runtime.close()


async def _cell(runtime: ProgrammaticToolRuntime, *, error: bool = False, **args: Any) -> str:
    async def no_dispatch(*_args: Any) -> CallToolResult:
        pytest.fail("unexpected tool dispatch")

    result = await runtime.execute(args, no_dispatch)
    block = result.content[0]
    assert isinstance(block, TextContent)
    assert result.is_error == error, block.text
    return block.text


@pytest.mark.parametrize(
    ("definition", "reason"),
    [
        ("def literal(): return 1", "reserved"),
        ("async def literals(): return 2", "reserved"),
        ("def read(): return literals['src']", "argument"),
        ("def read(): return literal('src')", "argument"),
        ("def read(): return (lambda: literals)()", "argument"),
        ("def read():\n    def inner(x=literal): return x\n    return inner()", "argument"),
    ],
)
async def test_persist_rejects_either_binding_before_effects(definition: str, reason: str) -> None:
    async with _runtime() as runtime:
        text = await _cell(
            runtime,
            code=f'@persist\n{definition}\nawait store("effect", 1)',
            literals={"src": "not-in-the-error"},
            error=True,
        )
        assert "NOT executed" in text and reason in text and "not-in-the-error" not in text
        assert not runtime.store.keys() and runtime.store.function_state is None


async def test_explicit_text_and_lexical_shadows_are_not_captures() -> None:
    async with _runtime() as runtime:
        text = await _cell(
            runtime,
            code="""@persist
def echo(literal: str):
    literals = [literal]
    return "".join([literal for literal in literals])
echo(literals["src"])""",
            literals={"src": "first payload"},
        )
        assert "first payload" in text
        state = runtime.store.function_state
        assert state is not None and "first payload" not in state
        text = await _cell(runtime, input='echo(literals["src"])\n# %% literal:src\nsecond payload')
        assert "second payload" in text


async def test_opt_out_keeps_legacy_names_but_cannot_reassign_them_on_resume() -> None:
    async with _runtime(literals=False) as legacy:
        text = await _cell(
            legacy,
            code="""@persist
def literal(): return 21
@persist
def literals(): return 2 * literal()
literals()""",
        )
        assert "Result:\n42" in text
        state = legacy.store.function_state
        assert state is not None

    async with _runtime() as resumed:
        with pytest.raises(ValueError, match="literal"):
            resumed.store.restore_verified_functions(state)
        assert resumed.store.function_state is None
        assert "Result:\n{}" in await _cell(resumed, code="await helpers()")


async def test_legacy_tool_capture_blocks_only_its_dependents_on_restore() -> None:
    tool = Tool(name="literal", input_schema={"type": "object", "properties": {}})
    async with _runtime(tool, literals=False) as runtime:
        await _cell(
            runtime,
            code="""@persist
async def old(): return await literal()
@persist
async def caller(): return await old()
@persist
def safe(): return 42""",
        )
        state = runtime.store.function_state
        assert state is not None

    async with _runtime() as resumed:
        resumed.store.restore_verified_functions(state)
        text = await _cell(resumed, input="await old()\n# %% literal:src\nhello", error=True)
        assert "blocked" in text and "call-local" in text
        assert "blocked" in await _cell(resumed, code="await caller()", error=True)
        assert "Result:\n42" in await _cell(resumed, code="safe()")


@pytest.mark.parametrize("session", [False, True])
@pytest.mark.parametrize(
    "source",
    [
        "def read(): return literals['src']",
        "def read(): return literal('src')",
        "def read():\n    global literals\n    literals = {}",
        "def literal(): return 1",
    ],
)
async def test_recognized_reload_rejects_captures_with_or_without_persistence(
    session: bool, source: str
) -> None:
    save = f'await store("k", {source!r})'
    reload = 'exec(await load("k"))\nawait store("effect", 1)'
    async with _runtime(session=session) as runtime:
        text = await _cell(runtime, code=f"{save}\n{reload}", error=True)
        assert "NOT executed" in text and "literal" in text
        assert not runtime.store.keys()
        await _cell(runtime, code=save)
        text = await _cell(runtime, input=f"{reload}\n# %% literal:src\ndata", error=True)
        assert "NOT executed" in text and "literal" in text
        assert runtime.store.keys() == ("k",)


async def test_reload_does_not_reserve_persist_when_session_helpers_are_off() -> None:
    tool = Tool(name="persist", input_schema={"type": "object", "properties": {}})
    async with _runtime(tool, session=False) as runtime:
        text = await _cell(
            runtime,
            code="""await store("k", "async def read(): return await persist()")
exec(await load("k"))
read is not None""",
        )
        assert "Result:\ntrue" in text


async def test_recognized_reload_allows_shadowing_and_explicit_argument() -> None:
    async with _runtime(session=False) as runtime:
        text = await _cell(
            runtime,
            code="""await store("k", "def read(literals: str): return literals")
exec(await load("k"))
read(literals["src"])""",
            literals={"src": "from caller"},
        )
        assert "Result:\nfrom caller" in text
