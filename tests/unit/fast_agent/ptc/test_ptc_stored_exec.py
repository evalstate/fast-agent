"""The model can explicitly reload a literal function in a fresh checked sandbox."""

from __future__ import annotations

import json
import warnings
from typing import Any

import pytest
import pytest_asyncio
from mcp_types import CallToolResult, TextContent, Tool

from fast_agent.config import ProgrammaticToolCallingSettings
from fast_agent.constants import FAST_AGENT_PTC_CALLS
from fast_agent.ptc import ProgrammaticToolRuntime

pytestmark = pytest.mark.asyncio

_REPORT = Tool(
    name="report",
    input_schema={
        "type": "object",
        "properties": {"day": {"type": "integer"}},
        "required": ["day"],
    },
)
_SOURCE = "async def run(day: int):\n    return await report(day=day)"
_LOAD = 'exec(await load("helper"))'


def _save(source: str = _SOURCE) -> str:
    return f'await store("helper", {source!r})'


@pytest_asyncio.fixture
async def runtime():
    runtime = ProgrammaticToolRuntime(ProgrammaticToolCallingSettings(enabled=True))
    runtime.model_tools([_REPORT])
    try:
        yield runtime
    finally:
        await runtime.close()


@pytest.fixture
def calls() -> list[int]:
    return []


@pytest.fixture
def run(runtime, calls):
    async def dispatch(name: str, arguments: dict[str, Any], call_id: str) -> CallToolResult:
        assert name == "report"
        calls.append(arguments["day"])
        return CallToolResult(content=[TextContent(type="text", text=f"day {arguments['day']}")])

    async def execute(code: str, *, error: bool = False, arg: str = "code") -> str:
        before = len(calls)
        result = await runtime.execute({arg: code}, dispatch, parent_call_id="parent")
        text = result.content[0].text
        assert result.is_error == error, text
        assert len((result.meta or {}).get(FAST_AGENT_PTC_CALLS, [])) == len(calls) - before
        return text

    return execute


@pytest.mark.parametrize("arg", ["input", "code"])
async def test_store_run_reload_without_leaking_names(runtime, run, calls, arg) -> None:
    first = await run(f'{_save()}\n{_LOAD}\nprint("starting")\nawait run(7)', arg=arg)
    assert "Output:\nstarting" in first and first.endswith("Result:\nday 7")
    assert runtime.store.revision == 1
    assert "not defined" in await run("await run(8)", error=True)
    later = await run(f"{_LOAD}\nawait run(8)", arg=arg)
    assert later.endswith("Result:\nday 8")
    assert calls == [7, 8]
    assert runtime.store.revision == 1
    assert (await run(f'await load("helper") == {_SOURCE!r}')).endswith("true")


async def test_store_only_then_load_sync_helper(run, calls) -> None:
    await run("""await store("λ", '''
def label(n: int, prefix="café"):
    return f"{prefix}: {n}"
''')""")
    result = await run('exec(await load("λ"))  # reuse\nlabel(5)')
    assert result.endswith("Result:\ncafé: 5")
    assert calls == []


async def test_sandbox_source_does_not_warn_in_the_host(run) -> None:
    # Monty accepts this regex string; CPython warns even when only building its AST.
    source = r'def pattern(): return "\d+"'
    with warnings.catch_warnings(record=True, action="always", category=SyntaxWarning) as captured:
        await run(_save(source))
        result = await run(f"{_LOAD}\npattern()")
    assert result.endswith(r"\d+")
    assert not [w for w in captured if w.category is SyntaxWarning]


async def test_whitespace_between_exec_and_load(run) -> None:
    await run(_save("def run(x): return x * 2"))
    result = await run('exec (await load("helper"))\nrun(21)')
    assert result.endswith("Result:\n42")


async def test_crlf_definition_keeps_original_text_and_reloads(run, calls) -> None:
    source = "\r\n" + _SOURCE.replace("\n", "\r\n") + "\r\n"
    save = f'await store("helper", """{source}""")'
    await run(f"{save}\r\n{_LOAD}\r\nawait run(4)")
    assert (await run(f'await load("helper") == {source!r}')).endswith("true")
    await run(f"{_LOAD}\r\nawait run(5)")
    assert calls == [4, 5]


async def test_ambiguous_crlf_source_does_not_run_the_store(runtime, run, calls) -> None:
    # A physical CRLF mixed with an escaped newline isn't a verbatim triple-quoted literal.
    code = 'await store("helper", """\r\ndef run():\\n    return 5""")'
    text = await run(f"{code}\r\n{_LOAD}\r\nrun()", error=True)
    assert "NOT executed" in text and runtime.store.revision == 0 and calls == []


@pytest.mark.parametrize(
    "source",
    [
        "def run(n): return n" + "+1" * 400,  # Monty parser depth limit, not CPython's
        "def run(n):\n    try: pass\n    except* Exception: pass",  # unsupported by Monty
    ],
)
async def test_stored_definition_errors_identify_the_helper(runtime, run, calls, source) -> None:
    text = await run(f"{_save(source)}\n{_LOAD}\nrun(1)", error=True)
    assert "In stored definition of `run`" in text
    assert runtime.store.revision == 0 and calls == []


@pytest.mark.parametrize("mode", ["profile", "unchecked"])
async def test_only_checked_canonical_cells_mark_a_literal_for_recovery(mode) -> None:
    settings = ProgrammaticToolCallingSettings(enabled=True, type_check=mode != "unchecked")
    sandbox = ProgrammaticToolRuntime(settings)

    async def no_tools(*_args: Any) -> CallToolResult:
        pytest.fail("unexpected tool dispatch")

    try:
        if mode == "profile":
            sandbox.function_names = "profile"
        sandbox.model_tools([])
        saved = await sandbox.execute({"code": _save("def run(): return 42")}, no_tools)
        assert not saved.is_error
        settings.type_check = True
        sandbox.function_names = "canonical"
        sandbox.model_tools([])
        result = await sandbox.execute({"code": f"{_LOAD}\nrun()"}, no_tools)
        block = result.content[0]
        assert isinstance(block, TextContent)
        assert result.is_error and "not defined" in block.text
    finally:
        await sandbox.close()


async def test_literal_replacement_and_failed_replacement(runtime, run, calls) -> None:
    await run(_save())
    updated = _SOURCE.replace("day=day", "day=day + 1")
    await run(f"{_save(updated + '  # ✓')}; {_LOAD}; await run(1)")
    error = await run(f'{_save()}\n{_LOAD}\nawait run("bad")', error=True)
    assert "ptc.py:3:" in error and "invalid-argument-type" in error
    await run(f"{_LOAD}\nawait run(2)")
    assert calls == [2, 3] and runtime.store.revision == 2


async def test_gather_and_later_loads_in_same_cell(run, calls) -> None:
    source = """async def batch(*days):
    return await asyncio.gather(*[report(day=d) for d in days])"""
    await run('await store("days", [3, 4])')
    result = await run(f'{_save(source)}\n{_LOAD}\nawait batch(*(await load("days")))')
    assert "day 3" in result and "day 4" in result
    assert sorted(calls) == [3, 4]


@pytest.mark.parametrize(
    ("source", "caller", "detail"),
    [
        (_SOURCE, 'await run("bad")', "invalid-argument-type"),
        (_SOURCE.replace("day=day", 'day="bad"'), "await run(1)", "invalid-argument-type"),
        (_SOURCE.replace("report(", "absent("), "await run(1)", "absent"),
        (_SOURCE, 'await run(1)\nawait report(day="bad")', "invalid-argument-type"),
    ],
)
async def test_both_feeds_checked_before_side_effects(
    runtime, run, calls, source, caller, detail
) -> None:
    text = await run(f"{_save(source)}\n{_LOAD}\nawait report(day=9)\n{caller}", error=True)
    assert "NOT executed" in text and detail in text
    if source != _SOURCE:
        assert "In stored definition of `run`" in text
    assert calls == [] and runtime.store.revision == 0


async def test_recovered_caller_cannot_take_the_ordinary_unchecked_retry(
    runtime, run, calls
) -> None:
    # A missing-union-attribute diagnostic can normally be retried without checking.
    code = f'{_save()}\n{_LOAD}\nawait run(1)\nre.search("x", "x").group(0)'
    text = await run(code, error=True)
    assert "missing-union-attribute" in text and "NOT executed" in text
    assert calls == [] and runtime.store.revision == 0


async def test_runtime_error_never_replays_or_rolls_back_the_store(runtime, run, calls) -> None:
    text = await run(f"{_save()}\n{_LOAD}\nawait run(1)\n1 / 0", error=True)
    assert "ZeroDivisionError" in text
    assert "Calls that completed" in text
    assert calls == [1] and runtime.store.revision == 1
    await run(f"{_LOAD}\nawait run(2)")
    assert calls == [1, 2]


@pytest.mark.parametrize(
    "source",
    [
        "print('extra')\n" + _SOURCE,
        "@dec\n" + _SOURCE,
        _SOURCE.replace("day: int", "day=print(1)"),
        _SOURCE.replace("day: int", "day: print(1)"),
        _SOURCE.replace("day: int", "day: list[dict]"),
        _SOURCE.replace("day: int", "day=-1"),
        _SOURCE + "\n" + _SOURCE.replace("run", "other"),
        "invalid python !",
        _SOURCE + "\n#" + "x" * 8192,
    ],
)
async def test_not_general_dynamic_execution(runtime, run, calls, source) -> None:
    text = await run(f"{_save(source)}\n{_LOAD}\nawait run(1)", error=True)
    assert "NOT executed" in text
    assert runtime.store.revision == 0 and calls == []


async def test_only_literal_provenance_in_the_live_store(runtime, run, calls) -> None:
    await run(_save())
    state = runtime.store.to_state()
    await run('await store("helper", await load("helper"))')
    # Even an identical dynamic rewrite invalidates the literal provenance.
    assert "NOT executed" in await run(f"{_LOAD}\nawait run(1)", error=True)
    await run(_save())
    runtime.store.restore(state)
    assert "NOT executed" in await run(f"{_LOAD}\nawait run(2)", error=True)
    assert (await run(f'await load("helper") == {_SOURCE!r}')).endswith("true")
    await run(_save())
    runtime.reset_conversation()
    assert "NOT executed" in await run(f"{_LOAD}\nawait run(3)", error=True)
    assert calls == []


async def test_same_cell_overwrite_drops_literal_provenance(run, calls) -> None:
    await run(f'{_save()}\nawait store("helper", await load("helper"))')
    assert "NOT executed" in await run(f"{_LOAD}\nawait run(1)", error=True)
    assert calls == []


async def test_in_flight_load_rejects_changed_data(runtime, run) -> None:
    await run(_save())
    load = runtime.store.checked_loader("helper", _SOURCE)
    await run(_save(_SOURCE.replace("day=day", "day=42")))
    with pytest.raises(RuntimeError, match="changed"):
        await load("helper")


async def test_already_valid_dynamic_script_runs_as_before(run, calls) -> None:
    await run(_save("print('plain script')"))
    result = await run(f"{_LOAD}\nawait report(day=7)")
    assert "plain script" in result and calls == [7]


async def test_previous_source_never_used_for_computed_or_mismatched_prefix(run, calls) -> None:
    await run(_save())
    for prefix in [
        'key = "helper"\nexec(await load(key))',
        "await report(day=9)\n" + _LOAD,
        _save().replace("helper", "elsewhere") + "\n" + _LOAD,
        'await store("helper", await load("helper"))\n' + _LOAD,
        'exec(await load("helper"), {})',
        "if True:\n    " + _LOAD,
        _LOAD + '\nexec("async def run(n): pass")',
    ]:
        text = await run(f"{prefix}\nawait run(1)", error=True)
        assert "NOT executed" in text
    assert calls == []


async def test_reload_uses_current_tool_signature(runtime, run, calls) -> None:
    await run(_save())
    changed = _REPORT.model_copy(
        update={
            "input_schema": {
                "type": "object",
                "properties": {"other": {"type": "integer"}},
                "required": ["other"],
            }
        }
    )
    runtime.model_tools([changed])
    text = await run(f"{_LOAD}\nawait run(9)", error=True)
    assert "NOT executed" in text and "other" in text
    assert calls == []


async def test_observation_tracks_real_checked_loads_not_failed_checks(runtime, run, calls) -> None:
    await run(f"{_save()}\n{_LOAD}\nawait run(1)")
    first_state = runtime.store.to_state()
    await run(
        f'{_save(_SOURCE.replace("day=day", "day=5"))}\n{_LOAD}\nawait run("bad")', error=True
    )
    assert runtime.store.to_state() == first_state
    (initial,) = runtime.store.helpers.summaries()
    assert initial.checked and not initial.reloads
    assert runtime.store.helpers.previous(initial.key) is None

    # The checked load completed before the later exception. Do not lose or replay it.
    await run(f"{_LOAD}\nawait run(2)\n1 / 0", error=True)
    (summary,) = runtime.store.helpers.summaries()
    assert summary.reloads == 1 and calls == [1, 2]
    assert first_state == runtime.store.to_state()
    assert runtime.store.revision == 1


async def test_forget_removes_checked_source_and_previous_revisions(runtime, run) -> None:
    await run(_save())
    await run(_save(_SOURCE.replace("day=day", "day=5")))
    history = runtime.store.helpers
    assert history.previous("helper") is not None
    assert runtime.store.literal_source("helper") is not None

    await run('await forget("helper")\n1 / 0', error=True)
    assert runtime.store.literal_source("helper") is None
    assert history.previous("helper") is None
    assert not history.current()
    assert history.events[-1].action == "forgotten"
    assert "'helper' was not stored" in await run(_LOAD, error=True)


async def test_invalid_or_missing_inspector_hints_do_not_change_plain_data(runtime, run) -> None:
    await run(_save())
    original = json.loads(runtime.store.to_state())
    for hints in [None, [], "bad", {"helper": {}}, {"helper": {"revision": "wrong"}}]:
        runtime.store.restore(json.dumps({**original, "helper_index": hints}))
        assert not runtime.store.helpers.summaries()
        assert (await run(f'await load("helper") == {_SOURCE!r}')).endswith("true")
    original["values"]["helper"] = "def changed(): return 1"
    runtime.store.restore(json.dumps(original))
    assert not runtime.store.helpers.summaries()
    assert "not defined" in await run(f"{_LOAD}\nchanged()", error=True)


async def test_inspection_bounds_do_not_evict_real_store_data(runtime, run, monkeypatch) -> None:
    from fast_agent.ptc import helper_history

    monkeypatch.setattr(helper_history, "_MAX_CURRENT", 1)
    await run(_save())
    await run('await store("second", "def twice(n): return n * 2")')
    assert runtime.store.helpers.truncated
    assert len(runtime.store.helpers.summaries()) == 1
    assert (await run(f"{_LOAD}\nawait run(6)")).endswith("day 6")
    runtime.reset_conversation()
    assert not runtime.store.helpers.truncated and not runtime.store.helpers.events
