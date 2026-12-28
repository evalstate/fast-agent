"""Argument contracts across the model-facing signatures, Monty and tool dispatch."""

from typing import Any

import pytest
import pytest_asyncio
from mcp_types import CallToolResult, TextContent, Tool

from fast_agent.config import ProgrammaticToolCallingSettings
from fast_agent.ptc import ProgrammaticToolRuntime

pytest.importorskip("pydantic_monty")


def _lookup(additional: Any, **schema: Any) -> Tool:
    return Tool(
        name="lookup",
        description="Look up the requested records.",
        input_schema={"type": "object", "additionalProperties": additional, **schema},
    )


@pytest_asyncio.fixture
async def runtime(request: pytest.FixtureRequest):
    settings = ProgrammaticToolCallingSettings(type_check=getattr(request, "param", True))
    sandbox = ProgrammaticToolRuntime(settings)
    try:
        yield sandbox
    finally:
        await sandbox.close()


async def _run(
    runtime: ProgrammaticToolRuntime, code: str
) -> tuple[CallToolResult, list[dict[str, Any]]]:
    calls = []

    async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        calls.append(arguments)
        return CallToolResult(content=[])

    result = await runtime.execute({"code": code}, dispatch)
    return result, calls


def _text(result: CallToolResult) -> str:
    return "\n".join(block.text for block in result.content if isinstance(block, TextContent))


@pytest.mark.asyncio
@pytest.mark.parametrize("argument", ["count='bad'", "count=None", "**{'count': 'bad'}"])
async def test_bad_extra_blocks_the_whole_cell(runtime, argument: str) -> None:
    description = runtime.model_tools([_lookup({"type": "integer"})])[0].description or ""
    assert "async def lookup(**kwargs: int) -> str | Any" in description
    assert "Look up the requested records." in description
    checker = runtime.catalog.type_check_stubs
    assert "Look up the requested records." not in checker
    assert "async def lookup(**kwargs: int) -> Any" in checker

    result, calls = await _run(runtime, f"await lookup(ok=1)\nawait lookup({argument})")

    assert result.is_error and "NOT executed" in _text(result)
    assert "Expected `int`" in _text(result)
    assert calls == []


@pytest.mark.asyncio
async def test_named_and_unpacked_extras_keep_nulls_and_declared_types(runtime) -> None:
    tool = _lookup({"type": ["integer", "null"]}, properties={"kwargs": {"type": "string"}})
    description = runtime.model_tools([tool])[0].description or ""
    assert "kwargs: str = ..., **kwargs_: int | None" in description

    result, calls = await _run(
        runtime,
        "await lookup(kwargs='named', count=1, **{'limit': None})\n"
        "options = {'count': 2}\nawait lookup(**options)",
    )

    assert not result.is_error, _text(result)
    assert calls == [{"kwargs": "named", "count": 1, "limit": None}, {"count": 2}]


@pytest.mark.asyncio
async def test_deferred_extra_objects_show_fields_and_accept_computed_records(runtime) -> None:
    runtime.search_forced = True
    record = {"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]}
    tool = _lookup({"$ref": "#/definitions/record"}, definitions={"record": record})
    description = runtime.model_tools([tool])[0].description or ""
    assert "async def lookup(" not in description

    result, calls = await _run(
        runtime, "print(await search_tools(query='lookup'))\nawait lookup(first={'id': 1})"
    )
    assert not result.is_error, _text(result)
    assert "async def lookup(**kwargs: {id: int}) -> str | Any" in _text(result)
    assert "Look up the requested records." in _text(result)
    assert calls == [{"first": {"id": 1}}]

    result, calls = await _run(runtime, "rec = {'id': 1}\nawait lookup(first=rec)")
    assert not result.is_error, _text(result)
    assert calls == [{"first": {"id": 1}}]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("extra", "code", "expected"),
    [
        (
            {"type": "array", "items": {"type": "number"}},
            "values = [1, 2]\nawait lookup(first=values)",
            {"first": [1, 2]},
        ),
        (
            {"enum": ["asc", "desc"]},
            "await lookup(**{key: 'asc' for key in ['a', 'b']})",
            {"a": "asc", "b": "asc"},
        ),
    ],
)
async def test_computed_extras_keep_valid_values(runtime, extra, code, expected) -> None:
    runtime.model_tools([_lookup(extra)])
    result, calls = await _run(runtime, code)
    assert not result.is_error, _text(result)
    assert calls == [expected]


@pytest.mark.asyncio
async def test_pattern_keys_do_not_use_the_fallback_value_type(runtime) -> None:
    record = {
        "type": "object",
        "properties": {"id": {"type": "integer"}},
        "patternProperties": {"^tag_": {"type": "string"}},
        "additionalProperties": False,
    }
    description = runtime.model_tools([_lookup(record)])[0].description or ""
    assert "**kwargs: dict[str, Any]" in description
    result, calls = await _run(runtime, "await lookup(a={'id': 1, 'tag_name': 'x'})")
    assert not result.is_error, _text(result)
    assert calls == [{"a": {"id": 1, "tag_name": "x"}}]


@pytest.mark.asyncio
async def test_raw_schema_key_is_not_a_typed_extra(runtime) -> None:
    tool = _lookup({"type": "integer"}, properties={"from": {"type": "string"}})
    runtime.model_tools([tool])
    result, calls = await _run(runtime, "await lookup(**{'from': 'A'}, count=1)")
    assert not result.is_error, _text(result)
    assert calls == [{"from": "A", "count": 1}]


@pytest.mark.asyncio
@pytest.mark.parametrize("additional", [True, {}])
async def test_unrestricted_extras_and_mixed_objects(runtime, additional: Any) -> None:
    mixed = {
        "type": "object",
        "properties": {"label": {"type": "string"}},
        "additionalProperties": {"type": "integer"},
    }
    runtime.model_tools([_lookup(additional, properties={"data": mixed})])
    result, calls = await _run(runtime, "await lookup(data={'label':'x','n':1}, flag=None)")
    assert not result.is_error, _text(result)
    assert calls == [{"data": {"label": "x", "n": 1}, "flag": None}]


@pytest.mark.asyncio
async def test_pattern_keys_are_not_constrained_by_extra_value_type(runtime) -> None:
    tool = _lookup({"type": "integer"}, patternProperties={"^tag_": {"type": "string"}})
    runtime.model_tools([tool])
    result, calls = await _run(runtime, "await lookup(tag_label='x', count=1)")
    assert not result.is_error, _text(result)
    assert calls == [{"tag_label": "x", "count": 1}]


@pytest.mark.asyncio
@pytest.mark.parametrize("runtime", [True, False], indirect=True)
@pytest.mark.parametrize("arguments", ["from_='A', **{'from':'B'}", "**{'from':'B'}, from_='A'"])
async def test_keyword_alias_collision_never_dispatches(runtime, arguments: str) -> None:
    runtime.model_tools([_lookup(True, properties={"from": {"type": "string"}})])

    result, calls = await _run(runtime, f"await lookup({arguments})")

    assert result.is_error and "multiple values for keyword argument 'from'" in _text(result)
    assert calls == []


@pytest.mark.asyncio
async def test_profile_preserves_untyped_extras() -> None:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(function_names="profile"))
    try:
        description = runtime.model_tools([_lookup({"type": "integer"})])[0].description or ""
        assert "async def lookup(**kwargs: Any) -> Any" in description
        result, calls = await _run(runtime, "await lookup(count='any')")
        assert not result.is_error and calls == [{"count": "any"}]
    finally:
        await runtime.close()
