"""Contract for text carried beside (never inside) a checked sandbox program."""

from __future__ import annotations

import asyncio
import json
import re
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
import yaml
from mcp_types import CallToolResult, TextContent, Tool
from pydantic import ValidationError

from fast_agent.config import ProgrammaticToolCallingSettings, Settings
from fast_agent.ptc import ProgrammaticToolRuntime
from fast_agent.ptc.catalog import PtcNameLedger
from fast_agent.ptc.literals import decode_literals
from fast_agent.tools.filesystem_tool_definitions import build_write_text_file_tool
from fast_agent.tools.tool_sources import SHELL_TOOL_SOURCE, set_tool_source

if TYPE_CHECKING:
    from collections.abc import AsyncGenerator
    from pathlib import Path

    from fast_agent.ptc import PtcToolFormat

pytest.importorskip("pydantic_monty")

SINK = Tool(
    name="sink",
    input_schema={
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
    },
)


class Sink:
    def __init__(self) -> None:
        self.received: list[str] = []

    async def __call__(self, name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        assert name == "sink"
        self.received.append(arguments["text"])
        return CallToolResult(content=[])


@asynccontextmanager
async def _runtime(**settings: Any) -> AsyncGenerator[ProgrammaticToolRuntime]:
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True, **settings))
    try:
        runtime.model_tools([SINK])
        yield runtime
    finally:
        await runtime.close()


def _text(result: CallToolResult) -> str:
    block = result.content[0]
    assert isinstance(block, TextContent)
    return block.text


def test_yaml_and_benchmark_switch_do_not_enable_ptc_or_persistence(monkeypatch) -> None:
    for value, mode in [("on", "on"), ("off", "off"), ('"on"', "on"), ('"off"', "off")]:
        settings = ProgrammaticToolCallingSettings(**yaml.safe_load(f"literal_blocks: {value}"))
        assert settings.literal_blocks == mode
        assert settings.enabled is None and settings.function_persistence == "off"
        monkeypatch.setenv("PTC__LITERAL_BLOCKS", mode)
        assert Settings().ptc.literal_blocks == mode
    with pytest.raises(ValidationError):
        ProgrammaticToolCallingSettings.model_validate({"literal_blocks": "maybe"})


def test_exact_framing() -> None:
    program, values = decode_literals(
        {
            "input": "pass\r\n# %% literal:a\r\nfirst\r\n# %% literal:b\n# %% literal:c\n"
            "\\# %% literal:x\ntail "
        }
    )
    assert program == "pass\r\n"
    assert values == {"a": "first\r\n", "b": "", "c": "# %% literal:x\ntail "}
    assert decode_literals(
        {"input": "pass\n # %% literal:not_a_header\n# %% literal:A\n# %% literal:a"}
    ) == ("pass\n # %% literal:not_a_header\n", {"A": "", "a": ""})
    assert decode_literals({"input": "s = '''\n# %% literal:x\n'''"}) == ("s = '''\n", {"x": "'''"})
    # The same line in the JSON form is ordinary Python, not a framing boundary.
    python = "s = '''\n# %% literal:x\n'''"
    assert decode_literals({"code": python}) == (python, {})


@pytest.mark.parametrize("form", ["input", "code"])
def test_inclusive_decoded_limits(form: str) -> None:
    def arguments(count: int, last: str) -> dict[str, Any]:
        keys = ["_" * 64] + [f"a{i}" for i in range(1, count)]
        if form == "input":
            return {"input": "pass\n" + "".join(f"# %% literal:{k}\n" for k in keys) + last}
        return {"code": "pass", "literals": {**dict.fromkeys(keys, ""), keys[-1]: last}}

    value = "😀" * (1024 * 1024)
    assert len(decode_literals(arguments(64, value))[1]) == 64
    with pytest.raises(ValueError, match="64"):
        decode_literals(arguments(65, ""))
    with pytest.raises(ValueError, match="4 MiB"):
        decode_literals(arguments(1, value + "!"))
    with pytest.raises(ValueError, match="4 MiB"):
        decode_literals(
            {"input": "pass\n# %% literal:x\n#\n# %% literal:y\n" + value}
            if form == "input"
            else {"code": "pass", "literals": {"x": "#\n", "y": value}}
        )
    if form == "input":
        # Escaping a marker adds a wire byte, not a decoded byte.
        suffix = "# %% literal:"
        exact = suffix + "a" * (4 * 1024 * 1024 - len(suffix))
        assert decode_literals(arguments(1, "\\" + exact))[1]["_" * 64] == exact


@pytest.mark.parametrize(
    "name", ["", "1src", "ï", "x ", "a-b", "a.b", "a:b", "\tname", "a" * 65, "x\r"]
)
def test_malformed_names_in_either_form(name: str) -> None:
    for args in (
        {"input": "pass\n# %% literal:" + name},
        {"code": "pass", "literals": {name: "x"}},
    ):
        with pytest.raises(ValueError, match="Literal names"):
            decode_literals(args)


@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["code", "input"])
async def test_real_file_hostile_round_trip(tmp_path: Path, form: str) -> None:
    # Reading a file that contains the delimiter must not start a second framing pass.
    text = (
        '""" \'quoted\' `ticks` ' + "'" * 3 + "  \r\n"
        "```python\ncat <<'END'\nC:\\foo\\bar\\\nEND\n```\n"
        "🐍 e\u0301 中文 \u2028# %% literal:not_a_line\r# %% literal:or_this\n"
        " # %% literal:indented\n# %% literal:empty\n# %% literal:empty\n"
        "\\# %% literal:looks_escaped\n\\\\# %% literal:\n# %% literal:bad-name\n"
        "@persist\ndef bogus(): raise RuntimeError('no')\nawait store('no', 1)\n"
        "await sink(text='extra')\n\nlast line, no LF  "
    )
    fixture = tmp_path / "payload.md"
    fixture.write_bytes(text.encode())
    program = (
        "with open('payload.md', 'rb') as f:\n"
        "    disk = f.read().decode('utf-8')\n"
        "assert disk == value\n"
        "await sink(text=value)\n"
    )
    program = "value = literals['src']\n" + program
    if form == "code":
        args = {
            "code": program,
            "literals": {"src": fixture.read_bytes().decode()},
        }
    else:
        wire = re.sub(r"(?m)^(?=\\*# %% literal:)", r"\\", fixture.read_bytes().decode())
        args = {"input": program + "# %% literal:src\n" + wire}
    sink = Sink()
    async with _runtime(function_persistence="session") as runtime:
        runtime.model_tools([SINK], file_read=True)
        result = await runtime.execute(args, sink, cwd=str(tmp_path))
        assert not result.is_error, _text(result)
        assert sink.received == [text]
        assert not runtime.store.keys() and runtime.store.function_state is None
        assert "(1 call)" in _text(result)
        assert "last line" not in _text(result)


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_invalid_input_is_inert_and_errors_never_copy_data(type_check: bool) -> None:
    program = "await store('effect', 1)\nawait sink(text='effect')\n"
    raw = program + "# %% literal:src\nPRIVATE\n"
    invalid = [
        {},
        {"input": None},
        {"code": 2},
        {"code": " \t"},
        {"input": "# %% literal:x"},
        {"input": " \r\n# %% literal:x\nPRIVATE"},
        {"code": program, "input": raw},
        {"input": raw, "literals": {}},
        {"code": program, "other": True},
        {"input": raw + "# %% literal:src\nagain"},
        {"input": raw + "# %% literal:PRIVATE \n"},
        {"input": raw + "\udfff"},
        {"code": program + "\ud800"},
        *(
            {"code": program, "literals": bad}
            for bad in [
                None,
                [],
                "PRIVATE",
                {1: "PRIVATE"},
                {"src": 1},
                {"src": []},
                {"src": None},
                {"src": {"a": "PRIVATE"}},
                {"src": "PRIVATE\ud800"},
            ]
        ),
    ]
    sink = Sink()
    async with _runtime(type_check=type_check) as runtime:
        for args in invalid:
            result = await runtime.execute(args, sink)
            assert result.is_error and "NOT executed" in _text(result)
            assert "PRIVATE" not in _text(result) and len(_text(result)) < 256
        assert not sink.received and not runtime.store.keys()


@pytest.mark.asyncio
@pytest.mark.parametrize("type_check", [True, False])
async def test_lookups_are_per_call_even_without_checking(type_check: bool) -> None:
    args = {
        "code": "await sink(text=literals['sink'] * 2 + literals['empty'])\n"
        "literals['sink'] = 'changed'\nawait sink(text=literals['sink'])",
        "literals": {"sink": "a", "empty": ""},
    }
    sink = Sink()
    async with _runtime(type_check=type_check) as runtime:
        assert not (await runtime.execute(args, sink)).is_error
        assert args["literals"] == {"sink": "a", "empty": ""}
        assert _text(await runtime.execute({"code": "literals"}, sink)).endswith("{}")
        raw = (
            "await sink(text=literals['src'] + literals['src'] + literals['empty'])\n"
            "# %% literal:src\nb\n# %% literal:empty"
        )
        assert not (await runtime.execute({"input": raw}, sink)).is_error
        missing = await runtime.execute({"input": "literals['src']"}, sink)
        assert missing.is_error and "KeyError" in _text(missing)
        absent = await runtime.execute({"code": "literals['sink']"}, sink)
        assert absent.is_error and "KeyError" in _text(absent)
        assert sink.received == ["aa", "changed", "b\nb\n"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("args", "hint"),
    [
        ({"code": "await sink(text=src)", "literals": {"src": "x"}}, "literals['src']"),
        ({"code": "literal('src')"}, "literals['src']"),
        ({"input": "literal('src')"}, "literals['src']"),
        ({"input": "await sink(text=src)\n# %% literal:src\nx"}, "literals['src']"),
        ({"input": "x = `hello`"}, "# %% literal:src"),
        ({"code": "x = 'unfinished"}, "literals['src']"),
        ({"code": 'print(1)"}'}, "extra JSON ending"),
        ({"code": "x = 1}"}, "unmatched"),
        ({"input": "literals['a'] = 1"}, "str"),
        ({"code": "literals['a'] = 1"}, "str"),
    ],
)
async def test_actionable_errors_before_any_dispatch(args: dict[str, Any], hint: str) -> None:
    field = "input" if "input" in args else "code"
    args[field] = "await sink(text='not reached')\n" + args[field]
    sink = Sink()
    async with _runtime() as runtime:
        result = await runtime.execute(args, sink)
        assert result.is_error and hint in _text(result), _text(result)
        if hint in ("extra JSON ending", "unmatched"):
            assert "literals[" not in _text(result)
        assert sink.received == []


@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["input", "code"])
async def test_nesting_guard_on_embedded_text_has_a_working_escape(form: str) -> None:
    # Shallow, balanced text can still trip Monty's nesting guard *inside* a
    # Python string. The guard must not see the same data sent beside the code.
    text = ";" * 1024 + "\n" + "(define (ok x) (if x #t #f))\n" * 400
    sink = Sink()
    async with _runtime() as runtime:
        inline = f'await sink(text=r"""{text}""")'
        failed = await runtime.execute({form: inline}, sink)
        assert failed.is_error and not sink.received
        report = _text(failed)
        assert "Source is too deeply nested" in report and len(report) < 512
        assert "Split deeply nested expressions" in report
        if form == "input":
            assert "# %% literal:src" in report
            args = {"input": "await sink(text=literals['src'])\n# %% literal:src\n" + text}
        else:
            assert "literals['src']" in report
            args = {"code": "await sink(text=literals['src'])", "literals": {"src": text}}
        result = await runtime.execute(args, sink)
        assert not result.is_error and sink.received == [text]


@pytest.mark.asyncio
async def test_keys_do_not_bind_or_hide_variables() -> None:
    sink = Sink()
    async with _runtime() as runtime:
        for code in ("src = 'local'\nawait sink(text=src)", "other"):
            result = await runtime.execute({"code": code, "literals": {"src": "PRIVATE"}}, sink)
            assert "Literal keys" not in _text(result) and "PRIVATE" not in _text(result)
        assert sink.received == ["local"]


@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["json", "freeform"])
async def test_description_examples_really_write_once(form: PtcToolFormat) -> None:
    writer = set_tool_source(build_write_text_file_tool(), SHELL_TOOL_SOURCE)
    ledger = PtcNameLedger()
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(), ledger=ledger)
    # This name used to belong to a different route. Use the actual allocated
    # name in the example, never an arbitrary user function called write_text_file.
    runtime.model_tools([Tool(name=writer.name, input_schema={"type": "object"})])
    unrelated = runtime.unavailable_tool_hint(writer.name)
    assert unrelated and "literal" not in unrelated
    tool = runtime.model_tools([writer], tool_format=form)[0]
    allocated = runtime.catalog.builtin_function_name(writer.name)
    assert allocated and allocated != writer.name
    description = tool.description or ""
    properties = tool.input_schema["properties"]
    assert tool.input_schema["additionalProperties"] is False
    lines = description.splitlines(keepends=True)
    # Direct attempts stay blocked. The error must steer the model to a
    # working example, even after the built-in has been disambiguated.
    hint = runtime.unavailable_tool_hint(writer.name)
    assert hint and "not a direct tool" in hint and "exec_sandbox" in hint
    if form == "json":
        assert set(properties) == {"code", "literals"}
        assert properties["literals"]["additionalProperties"] == {"type": "string"}
        assert "# %% literal:" not in description
        args = json.loads(next(line for line in lines if line.startswith('{"code":')))
        assert json.loads(hint.splitlines()[-1]) == args
    else:
        assert set(properties) == {"input"}
        assert "literals['src']" in description
        start = next(i for i, line in enumerate(lines) if line.startswith(f"await {allocated}("))
        args = {"input": "".join(lines[start : start + 3])}
        assert hint.endswith(args["input"])
    assert allocated in (args.get("code") or args["input"])
    calls = []

    async def dispatch(name: str, data: dict[str, Any], call_id: str) -> CallToolResult:
        calls.append((name, data))
        return CallToolResult(content=[])

    try:
        result = await runtime.execute(args, dispatch)
        assert not result.is_error, _text(result)
        assert calls == [(writer.name, {"path": "/app/main.py", "content": 'print("hello")\n'})]
        runtime.mark_description_sent()
        # The next turn must not keep an example naming a removed writer.
        changed = runtime.model_tools([], tool_format=form)[0]
        assert allocated not in (changed.description or "")
        assert "text = literals['src']" in (changed.description or "")
    finally:
        await runtime.close()


def test_colliding_tools_and_restored_reservations() -> None:
    tools = [Tool(name=name, input_schema={"type": "object"}) for name in ("literal", "literals")]
    ledger = PtcNameLedger()
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(), ledger=ledger)
    runtime.model_tools(tools)
    names = set(runtime.functions)
    assert names.isdisjoint({"literal", "literals"})
    assert {fn.tool_name for fn in runtime.functions.values()} == {"literal", "literals"}
    runtime.model_tools(tools, literal_blocks_default=False)
    assert set(runtime.functions) == names

    legacy = PtcNameLedger()
    original = ProgrammaticToolRuntime(
        ProgrammaticToolCallingSettings(literal_blocks="off"), ledger=legacy
    )
    original.model_tools(tools)
    assert set(original.functions) == {"literal", "literals"}
    restored = PtcNameLedger()
    restored.restore(legacy.snapshot())
    resumed = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(), ledger=restored)
    resumed.model_tools(tools)
    assert not resumed.catalog.literal_blocks
    assert set(resumed.functions) == {"literal", "literals"}
    with pytest.raises(ValueError, match="already assigned"):
        ProgrammaticToolRuntime(
            ProgrammaticToolCallingSettings(literal_blocks="on"), ledger=restored
        )
    assert restored.snapshot() == legacy.snapshot()


@pytest.mark.asyncio
async def test_switch_and_opt_out_preserve_old_contract() -> None:
    sink = Sink()
    async with _runtime() as runtime:
        for form in ("json", "freeform"):
            for enabled in (True, False, True):
                tool = runtime.model_tools(
                    [SINK], tool_format=form, literal_blocks_default=enabled
                )[0]
                desc = tool.description or ""
                assert ("# %% literal:" in desc) == (enabled and form == "freeform")
                assert ("literals[" in desc) == enabled
                assert ("literals" in tool.input_schema["properties"]) == (
                    enabled and form == "json"
                )
                assert ("literal_blocks" in (tool.meta or {})) == enabled
                runtime.mark_description_sent()

    async with _runtime(literal_blocks="off") as legacy:
        raw = "pass\n# %% literal:data\nawait sink(text='legacy')"
        assert not (await legacy.execute({"input": raw}, sink)).is_error
        assert sink.received == ["legacy"]
        for args in ({"code": "literals"}, {"input": "literals['src']"}):
            error = await legacy.execute(args, sink)
            assert error.is_error and "not defined" in _text(error)


@pytest.mark.asyncio
@pytest.mark.parametrize("enabled", [True, False])
async def test_queue_cancellation_and_cross_format_isolation(enabled: bool) -> None:
    started = asyncio.Event()
    sink = Sink()

    async def block(name: str, args: dict[str, Any], call_id: str) -> CallToolResult:
        assert args == {"text": "cancelled"}
        started.set()
        await asyncio.Event().wait()
        raise AssertionError("unexpected release")

    async with _runtime() as runtime:
        runtime.model_tools([SINK], literal_blocks_default=enabled)
        first = (
            {"input": "await sink(text=literals['src'])\n# %% literal:src\ncancelled"}
            if enabled
            else {"code": "await sink(text='cancelled')"}
        )
        second = (
            {"code": "await sink(text=literals['src'])", "literals": {"src": "queued"}}
            if enabled
            # This is still Python in the queued legacy call, not literal data.
            else {"input": "pass\n# %% literal:src\nawait sink(text='queued')"}
        )
        active = asyncio.create_task(runtime.execute(first, block))
        await asyncio.wait_for(started.wait(), timeout=5)
        queued = asyncio.create_task(runtime.execute(second, sink))
        await asyncio.sleep(0)
        runtime.model_tools([SINK], tool_format="freeform", literal_blocks_default=not enabled)
        active.cancel()
        with pytest.raises(asyncio.CancelledError):
            await active
        result = await queued
        assert not result.is_error, _text(result)
        assert sink.received == ["queued"]
        runtime.model_tools([SINK], tool_format="freeform")
        assert (await runtime.execute({"input": "literals['src']"}, sink)).is_error
        assert _text(await runtime.execute({"code": "literals"}, sink)).endswith("{}")
        assert not runtime.store.keys()


@pytest.mark.asyncio
async def test_explicit_effects_and_restricted_io_are_unchanged() -> None:
    sink = Sink()
    async with _runtime() as runtime:
        args = {
            "code": "await store('explicit', literals['save'])\n"
            "await sink(text=literals['save'])\n"
            "literals['missing']",
            "literals": {"save": "saved", "data": "not saved"},
        }
        result = await runtime.execute(args, sink)
        assert result.is_error and "KeyError" in _text(result)
        assert sink.received == ["saved"]
        assert runtime.store.keys() == ("explicit",)
        assert _text(await runtime.execute({"code": "await load('explicit')"}, sink)).endswith(
            "saved"
        )
        # No I/O capability comes with a path stored in a literal.
        denied = await runtime.execute(
            {"input": "open(literals['path'])\n# %% literal:path\n/denied"}, sink
        )
        assert denied.is_error and "PermissionError" in _text(denied)
