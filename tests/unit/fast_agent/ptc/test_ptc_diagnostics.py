"""Checked Monty scripts must preserve outputs and side effects across diagnostic changes."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import pytest_asyncio
from mcp_types import CallToolResult, ImageContent, TextContent, Tool

from fast_agent.config import ProgrammaticToolCallingSettings
from fast_agent.ptc import ProgrammaticToolRuntime

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.asyncio

_WRAPPED = {
    "type": "object",
    "x-fastmcp-wrap-result": True,
    "properties": {"result": {"type": "string"}},
}
_PIXEL = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGNgYGBgAAAABQABpfZFQAAAAABJRU5ErkJggg=="


@pytest.fixture
def journal(tmp_path: Path) -> Path:
    path = tmp_path / "actions"
    path.touch()
    return path


@pytest_asyncio.fixture
async def run(journal: Path):
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(type_check=True))
    runtime.model_tools(
        [
            Tool(name="title", input_schema={"type": "object"}, output_schema=_WRAPPED),
            Tool(name="label", input_schema={"type": "object"}, output_schema=_WRAPPED),
            Tool(name="record", input_schema={"type": "object"}, output_schema={"type": "object"}),
            Tool(
                name="take",
                input_schema={
                    "type": "object",
                    "properties": {"n": {"type": "integer"}},
                    "required": ["n"],
                },
            ),
        ]
    )

    async def execute(
        code: str,
        expected_calls: list[tuple[str, dict[str, Any]]],
        *,
        error: bool = False,
        media: bool = False,
    ) -> str:
        calls = []

        async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
            calls.append((name, arguments))
            if name == "record":
                with journal.open("a") as log:
                    log.write("saved\n")
                return CallToolResult(content=[], structured_content={"s": "Abc", "n": 42})
            if name == "take":
                return CallToolResult(content=[])
            return CallToolResult(
                content=[ImageContent(type="image", data=_PIXEL, mime_type="image/png")]
                if media
                else [],
                structured_content={"result": "  April: draft  " if name == "title" else "abc"},
            )

        result = await runtime.execute({"code": code}, dispatch)
        block = result.content[0]
        assert isinstance(block, TextContent)
        assert calls == expected_calls, block.text
        assert result.is_error == error, block.text
        return block.text

    yield execute
    await runtime.close()


@pytest.mark.parametrize("media", [False, True])
async def test_wrapped_title_sol_script(run, media: bool) -> None:
    code = "r = await title()\nprint(r.strip().upper())"
    text = await run(code, [("title", {})], error=media, media=media)
    if media:
        assert "AttributeError" in text and "'strip'" in text
    else:
        assert text.endswith("Output:\nAPRIL: DRAFT")


@pytest.mark.parametrize("media", [True, False])
async def test_wrapped_result_has_envelope_only_with_media(run, media: bool) -> None:
    code = 'r = await label(); print(r.get("structured_content"))'
    text = await run(code, [("label", {})], error=not media, media=media)
    if media:
        assert text.endswith("Output:\nabc")
    else:
        assert "AttributeError" in text and "'get'" in text


@pytest.mark.parametrize("present", [True, False])
async def test_typed_optional_lookup(run, present: bool) -> None:
    data = {"s": "abc"} if present else {}
    text = await run(f'x: dict[str, str] = {data!r}\nx.get("s").upper()', [], error=not present)
    if present:
        assert text.endswith("Result:\nABC")
    else:
        assert "AttributeError" in text and "NoneType" in text


@pytest.mark.parametrize("version", ["v42", "dev"])
async def test_regex_after_mutation_never_replays(run, journal, version: str) -> None:
    code = f'await record()\nre.search("v([0-9]+)", "{version}").group(1)'
    text = await run(code, [("record", {})], error=version == "dev")
    assert journal.read_text() == "saved\n"
    if version == "v42":
        assert text.endswith("Result:\n42")
    else:
        assert "AttributeError" in text and "NoneType" in text
        assert any(
            "Calls that completed" in line and line.endswith(": record")
            for line in text.splitlines()
        )


@pytest.mark.parametrize("value", ["'v42'", "b'v42'"])
async def test_match_methods_work_without_guards(run, value: str) -> None:
    pattern = "b'v([0-9]+)'" if value.startswith("b") else "'v([0-9]+)'"
    code = f"m = re.search({pattern}, {value})\nprint(m.start(), m.span(), int(m.groups()[0]))"
    text = await run(code, [])
    assert text.endswith("Output:\n0 (0, 3) 42")


async def test_late_blocker_still_prevents_dispatch(run, journal) -> None:
    code = "x = await record()\n" + "x.get('s').strip()\n" * 60 + "await take(n='bad')"
    text = await run(code, [], error=True)
    assert "NOT executed" in text and "invalid-argument-type" in text
    assert journal.read_text() == ""


_ATTRIBUTE = 'print(x.get("s").lower())'
_ARGUMENT = 'await take(n=x.get("n"))'


@pytest.mark.parametrize("steps", [(_ATTRIBUTE, _ARGUMENT), (_ARGUMENT, _ATTRIBUTE)])
async def test_dynamic_argument_and_attribute_run_once_in_either_order(run, steps) -> None:
    code = "\n".join(("x = await record()", *steps))
    text = await run(code, [("record", {}), ("take", {"n": 42})])
    assert text.endswith("Output:\nabc")


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize(
    "blocker, diagnostic",
    [
        ('await take(n="error[missing-union-attribute]")', "invalid-argument-type"),
        ("await 1", "not awaitable"),
        ("import struct", "struct"),
        ("missing_name()", "missing_name"),
        ("(1).upper()", "upper"),
        ("(await label()).bogus()", "bogus"),
    ],
)
async def test_blocker_prevents_mutation_in_either_order(
    run, journal, first, blocker, diagnostic
) -> None:
    steps = (blocker, _ATTRIBUTE) if first else (_ATTRIBUTE, blocker)
    text = await run("\n".join(("x = await record()", *steps)), [], error=True)
    assert "NOT executed" in text and diagnostic in text
    assert journal.read_text() == ""
